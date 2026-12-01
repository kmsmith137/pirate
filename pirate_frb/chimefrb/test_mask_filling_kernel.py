"""Randomized unit tests for GpuMaskFillingKernel, and the data generators they share with
misc/chimefrb/spot_checks/rfi_mask_fill/.

Dispatched from ``python -m pirate_frb test --cfrb``.

The kernel is compared with ReferenceMaskFillingKernel, in every element of the state and of
the output, including the filled samples, since the two use the same random numbers.

Beyond the comparison with the reference, several properties hold BITWISE and are tested as
such: the result does not depend on how the time axis is split into launches, on
``warps_per_block``, on the frequency strides, on whether the kernel runs in place, on what the
intensity holds under the mask, or on how a masked weight is represented (zero, negative, NaN).

WHAT THE COMPARISON WITH THE REFERENCE CANNOT ESTABLISH:

  - That the reference is right. It is compared with the old code by the spot check.
  - That the random numbers are random. Suppose the counter left out the channel, in the kernel
    and in the reference. Every comparison would pass, so there is a separate test of their
    statistics (_check_fill_statistics()).

TOLERANCES, for a float32 mask filler (the kernel, or the old code) against the float64
reference, after N blocks, with EPS = 2^-23::

    V, D:   |error| <= TOL_VD * EPS * (1+N) * |value|
    W:      |error| <= TOL_W * EPS * (1+N) * Wmax,   where Wmax is the largest W so far

V and D are weighted averages of nonnegative numbers, so a roundoff error never grows by
cancellation. One block contributes at most about 12 EPS, nearly all of it from the two block
sums (6 roundings each), the approximate division of one by the other (2 ulp), and the division
in the update. Errors from different blocks add, at worst linearly. The tolerance TOL_VD = 4 is
a third of this worst case, since the roundings do not all have the same sign. (Old blocks are
forgotten after 1/var_weight blocks, so the true growth stops there, but not in a masked run,
and with N <= 128 it would make little difference.)

W is built from sums, min and max, none of which amplifies an error. Each block adds one rounding
and the representation error of float32(w_clamp), at most EPS/2 each, and wbar has 5 roundings.
The sum is (N + 5/2) EPS * Wmax, so the tolerance TOL_W = 3 is a strict bound.

The tolerance in 'out' follows from these: see _check_reference().

MEASURED for the kernel, over 11000 draws of _check_random(): the largest error in (V, D, W, out)
was (0.17, 0.16, 0.16, 0.16) of its tolerance, so the margin is a factor 6. The median over
draws was 0.03 for each of the four.
"""

import numpy as np

from . import GpuMaskFillingKernel
from .ReferenceMaskFillingKernel import ReferenceMaskFillingKernel, fill_uniform, philox4x32_10
from ..utils import atomic_print
from .test_assembled_chunk import _expect_raise
from .testutils import BASE_KINDS, default_rng as _default_rng, random_weight_base


WARP_COUNTS = [4, 8, 16, 32]

# The tolerances: see the module docstring, and state_tolerance().
TOL_VD = 4.0
TOL_W = 3.0
EPS = 2.0**-23


# Known answers for Philox4x32-10, from the Random123 distribution: (counter, key, output).
PHILOX_KNOWN_ANSWERS = [
    ([0x00000000] * 4, [0x00000000] * 2,
     [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]),
    ([0xffffffff] * 4, [0xffffffff] * 2,
     [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]),
    ([0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344], [0xa4093822, 0x299f31d0],
     [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]),
]


def random_stream(rng):
    """Draw (seed, beam_id, t0), with t0 a multiple of 128.

    Every word of the Philox counter and key is nonzero an order-one fraction of the time:
    the seed has 64 bits, and half of the draws of t0 are above 2^34, where the 64-bit time
    count overflows its low word.
    """
    seed = int(rng.integers(1 << 32)) + (int(rng.integers(1 << 32)) << 32)
    beam_id = int(rng.integers(1 << 32)) if (rng.uniform() < 0.3) else int(rng.integers(2000))
    t0 = 128 * int(rng.integers(1 << 40 if (rng.uniform() < 0.5) else 1 << 24))
    return (seed, beam_id, t0)


def random_config(rng):
    """Draw (nfreq, nt, var_weight, w_clamp, w_cutoff).

    One w_cutoff in three is a random float64, and not representable in float32, which
    matters because the comparison with a weight is made in float32.
    """
    nfreq = int(rng.integers(1, 41))
    nt = 128 * int(rng.integers(1, 9))
    var_weight = float(np.exp(rng.uniform(np.log(1.0e-3), np.log(0.19))))
    w_clamp = float(np.exp(rng.uniform(np.log(1.0e-6), np.log(1.0))))
    w_cutoff = [0.0, 0.5, float(rng.uniform(0.0, 1.5))][int(rng.integers(3))]
    return (nfreq, nt, var_weight, w_clamp, w_cutoff)


# The patterns random_weights() draws from, one per channel, with their probabilities.
WEIGHT_PATTERNS = {
    'plain': 0.30,      # no structure
    'masked': 0.10,     # the whole channel is masked
    'blocks': 0.25,     # whole blocks masked, at a random rate per channel
    'run': 0.20,        # one masked run, 0.2-0.9 of the launch, with any alignment
    'comeback': 0.15,   # masked from the start, up to a random time
}


def random_weights(rng, nfreq, nt, w_cutoff, binary=False):
    """(nfreq, nt) float32 weights, with an independent pattern (WEIGHT_PATTERNS) per channel.

    The weights under the pattern are from one of the families of random_weight_base(). With
    binary=True they are 0 or 1, as they are after the production chain. Otherwise half of
    the channels are rescaled, and a few percent of the weights are set to exactly
    float32(w_cutoff), or to one of its two neighbors: 'w > w_cutoff' is the only sharp
    decision that the mask filler makes.
    """
    w = np.empty((nfreq, nt), dtype=np.float32)
    names = list(WEIGHT_PATTERNS)
    probs = list(WEIGHT_PATTERNS.values())

    for f in range(nfreq):
        kind = 'binary' if binary else BASE_KINDS[int(rng.integers(len(BASE_KINDS)))]
        c = random_weight_base(rng, nt, kind)
        if (not binary) and (rng.uniform() < 0.5):
            c *= 10.0 ** rng.uniform(-2.0, 2.0)
        w[f] = c

        if (not binary) and (w_cutoff > 0):
            cut = np.float32(w_cutoff)
            near = np.array([cut, np.nextafter(cut, np.float32(0)), np.nextafter(cut, np.float32(9))])
            pick = (rng.uniform(size=nt) < 0.05)
            w[f, pick] = near[rng.integers(3, size=int(pick.sum()))]

        pattern = names[rng.choice(len(names), p=probs)]
        if pattern == 'masked':
            w[f] = 0.0
        elif pattern == 'blocks':
            dead = (rng.uniform(size=nt//32) < rng.uniform(0.1, 0.9))
            w[f, np.repeat(dead, 32)] = 0.0
        elif pattern == 'run':
            n = int(rng.uniform(0.2, 0.9) * nt)
            t = int(rng.integers(0, nt - n + 1))
            w[f, t:t+n] = 0.0
        elif pattern == 'comeback':
            w[f, :int(rng.integers(1, nt))] = 0.0

    return w


def random_intensity(rng, nfreq, nt):
    """(intensity, scale): an (nfreq, nt) float32 array, and the rms per channel, which spans
    twelve decades. Half of the channels have an offset of a few rms: the mask filler assumes
    a zero mean, and the variance it estimates is a second moment."""
    scale = 10.0 ** rng.uniform(-6.0, 6.0, size=nfreq)
    offset = 3.0 * rng.normal(size=nfreq) * (rng.uniform(size=nfreq) < 0.5)
    intensity = scale[:, None] * (offset[:, None] + rng.normal(size=(nfreq, nt)))
    return (intensity.astype(np.float32), scale)


def random_state(rng, scale):
    """(3, nfreq) float32 initial state: zeros half of the time.

    Otherwise V is drawn around the channel's variance scale**2, so that neither term of the
    update is negligible, D is in [0, 1] and W in [0, 2]. Each of the three is exactly zero
    in some channels. (D = 0 with V > 0 is a channel that has been masked for minutes.)
    """
    n = len(scale)
    if rng.uniform() < 0.5:
        return np.zeros((3, n), dtype=np.float32)

    V = scale**2 * 10.0 ** rng.uniform(-2.0, 2.0, size=n)
    D = rng.uniform(0.0, 1.0, size=n)
    W = rng.uniform(0.0, 2.0, size=n)
    state = np.stack([V, D, W])
    state[rng.uniform(size=(3, n)) < 0.15] = 0.0
    return state.astype(np.float32)


def state_tolerance(weights, state0, want, w_clamp):
    """Absolute tolerances for V, D and W, stacked into shape (3, nfreq), in a float32 state
    that should agree with the reference state 'want', after processing 'weights' (nfreq, nt)
    from 'state0'. See the module docstring."""
    w = np.asarray(weights, dtype=np.float64)
    w = np.where(w > 0, w, 0.0)
    nblocks = w.shape[1] // 32
    wbar = w.reshape(len(w), nblocks, 32).mean(axis=2)

    # An upper bound on Wmax, which needs no history of W.
    wmax = np.minimum(np.maximum(wbar.max(axis=1), state0[2]), state0[2] + nblocks * w_clamp)
    (tv, td) = TOL_VD * EPS * (1 + nblocks) * np.abs(want[:2])
    tw = TOL_W * EPS * (1 + nblocks) * wmax
    return np.stack([tv, td, tw])


def reference_history(ref1, state0, intensity, weights, beam_id, t0):
    """Runs the reference block by block. 'ref1' is a ReferenceMaskFillingKernel with nt=32,
    and the arrays have any number of blocks.

    Returns (out, hist), both float64: the output (nfreq, nt), and the state after every block,
    (3, nfreq, nt/32)."""
    (nfreq, nt) = intensity.shape
    (out, hist) = (np.empty((nfreq, nt)), np.empty((3, nfreq, nt//32)))
    state = state0
    for b in range(nt//32):
        s = slice(32*b, 32*(b+1))
        (out[:, s], state) = ref1.apply(state, intensity[:, s], weights[:, s], beam_id, t0 + 32*b)
        hist[:, :, b] = state
    return (out, hist)


def uniform_sigmas(u, valid=None):
    """Checks that the elements of u, shape (nfreq, nt), are independent and uniform on
    (-1, 1), as far as four statistics can say. Returns a dict with one number per statistic:
    its deviation from the expected value, in standard deviations. Elements where 'valid' is
    False are left out (by default, none)."""
    u = np.asarray(u, dtype=np.float64)
    v = np.ones(u.shape, dtype=bool) if (valid is None) else valid
    x = u[v]
    n = len(x)
    return {'mean': np.mean(x) / np.sqrt(1/3 / n),
            'variance': (np.mean(x**2) - 1/3) / np.sqrt(4/45 / n),
            'time neighbors': correlation_sigma(u[:, :-1], u[:, 1:], v[:, :-1] & v[:, 1:]),
            'freq neighbors': correlation_sigma(u[:-1], u[1:], v[:-1] & v[1:])}


def correlation_sigma(a, b, valid=None):
    """The correlation of two arrays of uniform random numbers on (-1, 1), in units of its
    standard deviation if they are independent."""
    x = (a * b) if (valid is None) else (a[valid] * b[valid])
    return float(np.mean(x, dtype=np.float64) / (1/3 / np.sqrt(x.size)))


def _check_philox():
    """Philox4x32-10 known answers. No parameters, so it runs on iteration 0 only."""
    (ctr, key, want) = (np.array(x, dtype=np.uint32) for x in zip(*PHILOX_KNOWN_ANSWERS))
    got = philox4x32_10(ctr, key)
    assert np.array_equal(got, want), f'philox4x32_10: got {got}, want {want}'


def _check_fill_uniform(rng):
    """fill_uniform() against its definition, sample by sample, in python integers."""

    (seed, beam_id, t0) = random_stream(rng)
    t0 += int(rng.integers(128))          # fill_uniform() has no alignment rule
    nt = int(rng.integers(1, 400))
    freqs = rng.integers(0, 16384, size=3)
    u = fill_uniform(seed, beam_id, freqs, t0, nt)
    assert (u.shape == (3, nt)) and (u.dtype == np.float32)

    for _ in range(10):
        (f, i) = (int(rng.integers(3)), int(rng.integers(nt)))
        t = t0 + i
        c = 32 * (t // 128) + (t % 32)
        ctr = [c & 0xffffffff, c >> 32, int(freqs[f]), beam_id]
        key = [seed & 0xffffffff, seed >> 32]
        r = int(philox4x32_10(ctr, key)[(t // 32) % 4])
        r -= (1 << 32) if (r >= (1 << 31)) else 0
        want = np.float32(r) * np.float32(2.0**-31)
        assert u[f, i] == want, \
            f'fill_uniform: got {u[f, i]}, want {want} (seed={seed}, beam_id={beam_id}, F={freqs[f]}, t={t})'


def _launch(cp, k, state, intensity, weights, beam_id, t0):
    """Launches the kernel on numpy arrays, out of place, with contiguous arrays on the GPU.
    Returns numpy arrays (out, new_state)."""
    (gs, gi, gw) = (cp.array(x, order='C') for x in (state, intensity, weights))
    go = cp.full(gi.shape, np.nan, dtype=cp.float32)
    k.launch(go, gs, gi, gw, beam_id, t0)
    cp.cuda.get_current_stream().synchronize()
    return (cp.asnumpy(go), cp.asnumpy(gs))


def _strided(cp, rng, arr):
    """Copies a 2-d numpy array to a column window of a wider GPU array, at a random offset.
    Returns (window, full array). The other columns are guards, which hold 137."""
    (nfreq, nt) = arr.shape
    (n0, n1) = (int(n) for n in rng.integers(0, 100, size=2))
    full = cp.full((nfreq, n0 + nt + n1), 137.0, dtype=cp.float32)
    window = full[:, n0:n0+nt]
    window[:] = cp.asarray(arr)
    return (window, full)


def _assert_equal(got, want, what, tag):
    """Bitwise comparison of two (out, state) pairs. (Except for the sign of a zero: 'out' is
    +0.0 or -0.0 in a channel that has never been unmasked, depending on the random number.)"""
    for (g, w, name) in zip(got, want, ('out', 'state')):
        bad = ~(g == w)        # true for NaN
        if bad.any():
            i = tuple(int(n) for n in np.argwhere(bad)[0])
            raise AssertionError(f'test_mask_filling_kernel: {what}: {name} differs in {int(bad.sum())} of'
                                 f' {bad.size} elements, first at {i}: {g[i]} vs {w[i]} {tag}')


def _check_reference(got, k, state0, intensity, weights, beam_id, t0, tag):
    """Compares (out, state) with the reference. Returns the largest error in each of
    (V, D, W, out), as a fraction of its tolerance."""

    (got_out, got_state) = got
    (nfreq, nt) = intensity.shape
    nblocks = nt // 32

    ref1 = ReferenceMaskFillingKernel(nfreq, 32, k.var_weight, k.w_clamp, k.w_cutoff, k.seed)
    (want_out, hist) = reference_history(ref1, state0, intensity, weights, beam_id, t0)
    want_state = hist[:, :, -1]

    assert np.isfinite(got_out).all() and np.isfinite(got_state).all(), f'non-finite output {tag}'

    # The output is out = W*x, where x is either the intensity or sqrt(3V)*u. The tolerance in
    # 'out' follows from the tolerances in W and V, plus a few roundings. (The square root and
    # the conversion of u to float32 each contribute at most EPS.)
    tol_state = state_tolerance(weights, state0, want_state, k.w_clamp)
    (V, _, W) = np.repeat(hist, 32, axis=2)
    u = fill_uniform(k.seed, beam_id, np.arange(nfreq), t0, nt)
    keep = weights > np.float32(k.w_cutoff)
    absx = np.where(keep, np.abs(intensity), np.sqrt(3*V) * np.abs(u))
    tol_out = absx * tol_state[2][:, None]
    tol_out += absx * W * EPS * (4 + np.where(keep, 0.0, 0.5 * TOL_VD * (1 + nblocks)))

    ret = []
    for (name, g, w, tol) in (('V', got_state[0], want_state[0], tol_state[0]),
                              ('D', got_state[1], want_state[1], tol_state[1]),
                              ('W', got_state[2], want_state[2], tol_state[2]),
                              ('out', got_out, want_out, tol_out)):
        err = np.abs(g - w)
        bad = err > tol
        if bad.any():
            i = tuple(int(n) for n in np.argwhere(bad)[0])
            raise AssertionError(f'test_mask_filling_kernel: {name} disagrees with the reference in'
                                 f' {int(bad.sum())} of {bad.size} elements, first at {i}: got {g[i]},'
                                 f' want {w[i]}, tolerance {tol[i]:.3g} {tag}')
        ret.append(float(np.max(err / np.where(tol > 0, tol, 1.0))))

    return ret


def _check_random(cp, rng, verbose):
    """One random draw: comparison with the reference, and everything that holds bitwise."""

    (nfreq, nt, var_weight, w_clamp, w_cutoff) = random_config(rng)
    (seed, beam_id, t0) = random_stream(rng)
    weights = random_weights(rng, nfreq, nt, w_cutoff)
    (intensity, scale) = random_intensity(rng, nfreq, nt)
    state0 = random_state(rng, scale)
    warps = int(rng.choice(WARP_COUNTS))

    tag = (f'(nfreq={nfreq}, nt={nt}, var_weight={var_weight:.4g}, w_clamp={w_clamp:.4g},'
           f' w_cutoff={w_cutoff:.4g}, seed={seed}, beam_id={beam_id}, t0={t0}, warps={warps})')

    def kernel(nt_, warps_):
        return GpuMaskFillingKernel(nfreq, nt_, var_weight, w_clamp, w_cutoff, seed, warps_)

    k = kernel(nt, warps)
    base = _launch(cp, k, state0, intensity, weights, beam_id, t0)
    errs = _check_reference(base, k, state0, intensity, weights, beam_id, t0, tag)

    # ---- Splitting the time axis into launches, at random multiples of 128.

    n = nt // 128
    cuts = rng.permutation(np.arange(1, n))[:int(rng.integers(0, n))]
    edges = [0] + sorted(128 * int(i) for i in cuts) + [nt]
    (outs, state) = ([], state0)
    for (ta, tb) in zip(edges[:-1], edges[1:]):
        (o, state) = _launch(cp, kernel(tb-ta, warps), state, intensity[:, ta:tb], weights[:, ta:tb], beam_id, t0+ta)
        outs.append(o)
    _assert_equal((np.concatenate(outs, axis=1), state), base, f'launches split at {edges}', tag)

    # ---- Another warps_per_block.

    w2 = int(rng.choice(WARP_COUNTS))
    got = _launch(cp, kernel(nt, w2), state0, intensity, weights, beam_id, t0)
    _assert_equal(got, base, f'warps_per_block={w2}', tag)

    # ---- Arbitrary frequency strides, in or out of place.

    in_place = (rng.uniform() < 0.5)
    (gi, gi_full) = _strided(cp, rng, intensity)
    (gw, gw_full) = _strided(cp, rng, weights)
    (go, go_full) = (gi, gi_full) if in_place else _strided(cp, rng, np.zeros_like(intensity))
    gs = cp.array(state0)
    k.launch(go, gs, gi, gw, beam_id, t0)
    cp.cuda.get_current_stream().synchronize()
    _assert_equal((cp.asnumpy(go), cp.asnumpy(gs)), base, f'strided arrays, in_place={in_place}', tag)
    assert np.array_equal(cp.asnumpy(gw), weights), f'weights were modified {tag}'
    assert in_place or np.array_equal(cp.asnumpy(gi), intensity), f'intensity was modified {tag}'
    for (window, full) in ((go, go_full), (gi, gi_full), (gw, gw_full)):
        window[:] = 137.0
        assert bool((full == 137.0).all()), f'a guard column was written {tag}'

    # ---- Permuting the channels permutes the state, and everything in 'out' that does not
    # depend on the random numbers.

    p = rng.permutation(nfreq)
    args = (state0[:, p], intensity[p], weights[p], beam_id, t0)
    got = _launch(cp, k, *args)
    keep = weights > np.float32(w_cutoff)
    _assert_equal((got[0][keep[p]], got[1]), (base[0][p][keep[p]], base[1][:, p]), 'permuted channels', tag)
    _check_reference(got, k, *args, tag)

    # ---- The intensity under the mask is ignored, whatever it holds, and so is the
    # difference between a weight that is zero, negative, or NaN.

    masked = ~(weights > 0)
    junk = rng.choice(np.array([np.nan, np.inf, -np.inf, 1.0e30, -1.0, 0.0], dtype=np.float32), size=weights.shape)
    i2 = np.where(masked, junk, intensity)
    got = _launch(cp, k, state0, i2, weights, beam_id, t0)
    _assert_equal(got, base, 'junk intensity under the mask', tag)

    junk = rng.choice(np.array([np.nan, -np.inf, -1.0, -1.0e-30, -0.0], dtype=np.float32), size=weights.shape)
    w2 = np.where(masked, junk, weights)
    got = _launch(cp, k, state0, i2, w2, beam_id, t0)
    _assert_equal(got, base, 'negative or NaN weights', tag)

    if verbose:
        atomic_print(f'    test_mask_filling_kernel: {tag}: max error in (V,D,W,out), as a fraction of the'
                     f' tolerance: ' + ', '.join('%.3g' % e for e in errs))
    return errs


def _check_fill_statistics(cp, rng):
    """The fill is uniform, uncorrelated between neighbors in time, frequency and beam, and
    has the right variance. Uses about 10^6 samples, and 6-sigma thresholds."""

    (nfreq, nt) = (256, 4096)
    (seed, beam_id, t0) = random_stream(rng)
    beam_id = min(beam_id, 2**32 - 2)
    sigma = 10.0 ** rng.uniform(-6.0, 6.0)

    # Everything is masked, so V stays at its initial value. The weight stays at W=1, since
    # w_clamp is far below the spacing of float32 numbers near 1.
    state0 = np.ones((3, nfreq), dtype=np.float32)
    state0[0] = sigma**2
    intensity = np.full((nfreq, nt), np.nan, dtype=np.float32)
    weights = np.zeros((nfreq, nt), dtype=np.float32)
    k = GpuMaskFillingKernel(nfreq, nt, 0.01, 1.0e-12, 0.5, seed)

    u = []
    for b in (beam_id, beam_id + 1):
        (out, state) = _launch(cp, k, state0, intensity, weights, b, t0)
        assert np.array_equal(state[0], state0[0]) and np.array_equal(state[2], state0[2])
        u.append(out / np.sqrt(3 * state0[0].astype(np.float64))[:, None])

    sigmas = uniform_sigmas(u[0])
    sigmas['128 samples apart'] = correlation_sigma(u[0][:, 128:], u[0][:, :-128])
    sigmas['beam neighbors'] = correlation_sigma(u[0], u[1])

    tag = f'(seed={seed}, beam_id={beam_id}, t0={t0}, sigma={sigma:.4g})'
    assert np.abs(u[0]).max() <= 1.0 + 8*EPS, f'fill is out of range {tag}'
    for (name, s) in sigmas.items():
        assert abs(s) < 6.0, f'test_mask_filling_kernel: fill statistics: {name} is {s:.3g} sigma off {tag}'


def _check_production_size(cp, rng):
    """One launch at (nfreq, nt) = (16384, 4096), with production parameters. Compared with the
    reference in full. Runs on iteration 0 only, since the reference takes a few seconds."""

    (nfreq, nt) = (16384, 4096)
    (seed, beam_id, t0) = random_stream(rng)
    k = GpuMaskFillingKernel.from_timescales(nfreq, nt, 0.00098304, 200.0, 400.0, seed)

    gi = cp.random.RandomState(int(rng.integers(1 << 31))).normal(size=(nfreq, nt), dtype=cp.float32)
    weights = random_weights(rng, 512, nt, k.w_cutoff, binary=True)
    weights = weights[rng.integers(512, size=nfreq)]
    intensity = cp.asnumpy(gi)
    state = cp.asnumpy(k.make_state())

    (out, new_state) = _launch(cp, k, state, intensity, weights, beam_id, t0)

    # In pieces, since the reference is slow if its arrays do not fit in cache.
    n = 128
    ref = ReferenceMaskFillingKernel(nfreq, n, k.var_weight, k.w_clamp, k.w_cutoff, seed)
    for t in range(0, nt, n):
        s = slice(t, t+n)
        (want, state) = ref.apply(state, intensity[:, s], weights[:, s], beam_id, t0+t)

        # In the notation of _check_reference(): x is of order 1 and at most about 10, and
        # 0 <= W <= 0.01 after 128 blocks, so the tolerance in 'out' is at most 5e-6.
        assert np.abs(out[:, s] - want).max() < 1.0e-5

    tol = state_tolerance(weights, np.zeros((3, nfreq)), state, k.w_clamp)
    assert (np.abs(new_state - state) <= tol).all()


def _check_arguments(cp):
    """Constructor and launch() arguments. Runs on iteration 0 only."""

    k = GpuMaskFillingKernel.from_timescales(8, 256, 0.00098304, 200.0, 400.0, 2**63 + 137)
    assert (k.nfreq, k.nt, k.w_cutoff, k.seed, k.warps_per_block) == (8, 256, 0.5, 2**63 + 137, 32)
    assert np.allclose([k.var_weight, k.w_clamp], [0.0092508, 7.86432e-5], rtol=1.0e-5)

    good = dict(nfreq=8, nt=256, var_weight=0.01, w_clamp=0.1, w_cutoff=0.5, seed=0, warps_per_block=8)
    GpuMaskFillingKernel(**good)
    for (key, values) in (('nfreq', [0, -1]), ('nt', [0, 64, 192, -128]),
                          ('var_weight', [0.0, -0.1, 0.2, np.nan]),
                          ('w_clamp', [0.0, -0.1, np.nan, np.inf]),
                          ('w_cutoff', [-0.1, np.nan, np.inf]),
                          ('warps_per_block', [0, 2, 5, 64])):
        for v in values:
            _expect_raise(f'{key} = {v}', lambda: GpuMaskFillingKernel(**{**good, key: v}))

    (nfreq, nt) = (k.nfreq, k.nt)

    def zeros(*shape):
        return cp.zeros(shape, dtype=cp.float32)

    def launch(**kw):
        args = dict(out=zeros(nfreq, nt), state=k.make_state(), intensity=zeros(nfreq, nt),
                    weights=zeros(nfreq, nt), beam_id=0, t0=0)
        args.update(kw)
        return lambda: k.launch(**args)

    launch()()
    launch(beam_id=2**32 - 1, t0=2**62)()

    for name in ('out', 'intensity', 'weights'):
        _expect_raise(f'{name} has the wrong shape', launch(**{name: zeros(nfreq, nt+1)}))
        _expect_raise(f'{name} has a noncontiguous time axis', launch(**{name: zeros(nfreq, 2*nt)[:, ::2]}))
        _expect_raise(f'{name} is transposed', launch(**{name: zeros(nt, nfreq).T}))
        _expect_raise(f'{name} is on the host', launch(**{name: np.zeros((nfreq, nt), dtype=np.float32)}))

    _expect_raise('state has the wrong shape', launch(state=zeros(2, nfreq)))
    _expect_raise('state is not contiguous', launch(state=zeros(3, 2*nfreq)[:, ::2]))
    _expect_raise('state is on the host', launch(state=np.zeros((3, nfreq), dtype=np.float32)))
    _expect_raise('beam_id < 0', launch(beam_id=-1))
    _expect_raise('beam_id = 2^32', launch(beam_id=2**32))
    _expect_raise('t0 < 0', launch(t0=-128))
    _expect_raise('t0 is not a multiple of 128', launch(t0=32))

    # Overlapping arrays. Running in place is allowed, but only with equal strides.
    a = zeros(nfreq, nt)
    launch(out=a, intensity=a)()
    buf = zeros(2 * nfreq * nt)
    _expect_raise('out is intensity, with a different stride',
                  launch(out=buf[:nfreq*nt].reshape(nfreq, nt), intensity=buf.reshape(nfreq, 2*nt)[:, :nt]))
    _expect_raise('out is weights', launch(out=a, weights=a))
    s = buf[:3*nfreq].reshape(3, nfreq)
    for name in ('out', 'intensity', 'weights'):
        _expect_raise(f'{name} is state', launch(**{'state': s, name: buf[:nfreq*nt].reshape(nfreq, nt)}))


def test_mask_filling_kernel(iteration=0, rng=None, verbose=False):
    import cupy as cp

    rng = _default_rng(rng)

    if iteration == 0:
        _check_philox()
        _check_arguments(cp)
        _check_production_size(cp, rng)
        atomic_print('    test_mask_filling_kernel: production (16384 x 4096) draw passed')

    _check_fill_uniform(rng)
    _check_fill_statistics(cp, rng)
    _check_random(cp, rng, verbose)
