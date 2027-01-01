"""Randomized unit tests for BonsaiMaskFillingKernel.

The data generators are shared with misc/chimefrb/spot_checks/rfi_mask_fill/.

Dispatched from ``python -m pirate_frb test --cfrb``.

The kernel is compared with ReferenceBonsaiMaskFillingKernel, in every element of the state and of
the output, including the filled samples, since the two use the same random numbers. The
kernel takes an RFI mask with nfreq_coarse channels, each covering r = nfreq/nfreq_coarse channels of
the intensity (r is drawn from 1 to 16), and the reference takes float32 weights: it gets weight
1 at a good sample and 0 at a masked one, repeated over the r channels, and a cutoff in [0, 1)
(which is the same for every such cutoff).

Beyond the comparison with the reference, several properties hold BITWISE and are tested as
such: the result does not depend on how the time axis is split into launches, on
``warps_per_block``, on the frequency strides of the three arrays (each can be a window of a
larger one, and nothing outside the window is written), on whether the kernel runs in place,
on what the intensity holds under the mask, or on whether the optional outputs V and W are wanted. These
have the state after every vbin (32 samples). They are compared with the reference's, with the same tolerance.

WHAT THE COMPARISON WITH THE REFERENCE CANNOT ESTABLISH:

  - That the reference is right. It is compared with the old code by the spot check.
  - That the random numbers are random. Suppose the counter left out the channel, in the kernel
    and in the reference. Every comparison would pass, so there is a separate test of their
    statistics (_check_fill_statistics()).

TOLERANCES, for a float32 mask filler (the kernel, or the old code) against the float64
reference, after N vbins, with EPS = 2^-23::

    V, D:   |error| <= TOL_VD * EPS * (1+N) * |value|
    W:      |error| <= TOL_W * EPS * (1+N) * Wmax,   where Wmax is the largest W so far

V and D are weighted averages of nonnegative numbers, so a roundoff error never grows by
cancellation. One vbin contributes at most about 12 EPS, nearly all of it from the two sums
over the vbin (6 roundings each), the approximate division of one by the other (2 ulp), and the
division in the update. Errors from different vbins add, at worst linearly. The tolerance TOL_VD = 4 is
a third of this worst case, since the roundings do not all have the same sign. (Old vbins are
forgotten after 1/var_weight vbins, so the true growth stops there, but not in a masked run,
and with N <= 128 it would make little difference.)

W is built from sums, min and max, none of which amplifies an error. Each vbin adds one rounding
and the representation error of float32(w_clamp), at most EPS/2 each, and wbar has 5 roundings.
The sum is (N + 5/2) EPS * Wmax, so the tolerance TOL_W = 3 is a strict bound.

The tolerance in 'out' follows from these: see _check_reference().

MEASURED for the kernel, over 11000 draws of _check_random(): the largest error in (V, D, W, out)
was (0.21, 0.16, 0.16, 0.16) of its tolerance, so the margin is a factor 5. The median over
draws was 0.02 to 0.04 for each of the four.
"""

import numpy as np

from . import BonsaiMaskFillingKernel
from .ReferenceBonsaiMaskFillingKernel import ReferenceBonsaiMaskFillingKernel
from ..vibe_coded.reference_inlines import fill_uniform, philox4x32_10
from ..utils import atomic_print
from .test_msgpack_file import _expect_raise
from ..vibe_coded.testutils import BASE_KINDS, assert_same_bits, default_rng as _default_rng, fill_masked_samples, random_good, random_weight_base
from ..vibe_coded.utils import pack_rfi_mask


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
    'vbins': 0.25,      # whole vbins masked, at a random rate per channel
    'run': 0.20,        # one masked run, 0.2-0.9 of the launch, with any alignment
    'comeback': 0.15,   # masked from the start, up to a random time
}


def random_weights(rng, nfreq, nt, w_cutoff, binary=False):
    """(nfreq, nt) float32 weights, with an independent pattern (WEIGHT_PATTERNS) per channel.

    The weights under the pattern are from one of the families of random_weight_base(). With
    binary=True they are 0 or 1, as they are after the production chain, from the families
    'ones' and 'binary', so that many vbins have no masked sample, as in real data.
    Otherwise half of the channels are rescaled, and a few percent of the weights are set to
    exactly float32(w_cutoff), or to one of its two neighbors: 'w > w_cutoff' is the only sharp
    decision that ReferenceBonsaiMaskFillingKernel makes. (The unit tests use binary=True, since
    BonsaiMaskFillingKernel takes a mask; the spot check rfi_mask_fill uses both.)
    """
    w = np.empty((nfreq, nt), dtype=np.float32)
    names = list(WEIGHT_PATTERNS)
    probs = list(WEIGHT_PATTERNS.values())

    for f in range(nfreq):
        kinds = ('ones', 'binary') if binary else BASE_KINDS
        kind = kinds[int(rng.integers(len(kinds)))]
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
        elif pattern == 'vbins':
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
    """A random intensity: returns (intensity, scale).

    These are an (nfreq, nt) float32 array, and the rms per channel, which spans twelve decades. Half of
    the channels have an offset of a few rms: the mask filler assumes a zero mean, and the variance
    it estimates is a second moment."""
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
    """Absolute tolerances for V, D and W, stacked into shape (3, nfreq), in a float32 state.

    The state should agree with the reference state 'want', after processing 'weights' (nfreq, nt)
    from 'state0'. See the module docstring."""
    w = np.asarray(weights, dtype=np.float64)
    w = np.where(w > 0, w, 0.0)
    nvbin = w.shape[1] // 32
    wbar = w.reshape(len(w), nvbin, 32).mean(axis=2)

    # An upper bound on Wmax, which needs no history of W.
    wmax = np.minimum(np.maximum(wbar.max(axis=1), state0[2]), state0[2] + nvbin * w_clamp)
    (tv, td) = TOL_VD * EPS * (1 + nvbin) * np.abs(want[:2])
    tw = TOL_W * EPS * (1 + nvbin) * wmax
    return np.stack([tv, td, tw])


def reference_history(ref1, state0, intensity, weights, beam_id, t0):
    """Runs the reference vbin by vbin.

    'ref1' is a ReferenceBonsaiMaskFillingKernel with nt=32, and the arrays have any number of vbins.

    Returns (out, hist), both float64: the output (nfreq, nt), and the state after every vbin,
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
    """Checks that the elements of u, shape (nfreq, nt), are independent and uniform on (-1, 1).

    This is checked as far as four statistics can say. Returns a dict with one number per statistic:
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
    """The correlation of two arrays of uniform random numbers on (-1, 1), in standard deviations.

    The standard deviation is the one that the correlation has if the arrays are independent."""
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


def _launch(cp, k, state, intensity, good, beam_id, t0):
    """Launches the kernel on numpy arrays, out of place, with contiguous arrays on the GPU.

    'good' is a bool mask with k.nfreq_coarse channels. Returns numpy arrays (out, new_state)."""
    (gs, gi) = (cp.array(x, order='C') for x in (state, intensity))
    gm = cp.asarray(pack_rfi_mask(good))
    go = cp.full(gi.shape, np.nan, dtype=cp.float32)
    k.launch(go, gs, gi, gm, beam_id, t0)
    cp.cuda.get_current_stream().synchronize()
    return (cp.asnumpy(go), cp.asnumpy(gs))


def _launch_history(cp, rng, k, state, intensity, good, beam_id, t0):
    """Like _launch(), with the optional outputs V and W.

    These are longer than the launch in half of the calls. Returns numpy arrays (out, new_state, V, W),
    with V and W cut to the launch's vbins, after checking that the final values are repeated in
    the rest, and that nothing is written outside of the arrays."""
    nvbin = k.nt // 32
    nout = nvbin + (int(rng.integers(1, 70)) if (rng.uniform() < 0.5) else 0)
    (gs, gi) = (cp.array(x, order='C') for x in (state, intensity))
    gm = cp.asarray(pack_rfi_mask(good))
    go = cp.full(gi.shape, np.nan, dtype=cp.float32)

    # V and W are in the middle of larger arrays. (NaN is what a missing value would be.)
    n = k.nfreq * nout
    bufs = [cp.full(n + 200, np.nan, dtype=cp.float32) for _ in range(2)]
    for b in bufs:
        b[:100] = b[-100:] = 137.0
    (gV, gW) = (b[100:-100].reshape(k.nfreq, nout) for b in bufs)
    k.launch(go, gs, gi, gm, beam_id, t0, V=gV, W=gW)
    cp.cuda.get_current_stream().synchronize()

    assert all(bool((b[:100] == 137).all() & (b[-100:] == 137).all()) for b in bufs), 'wrote outside V or W'
    (out, new_state, V, W) = (cp.asnumpy(x) for x in (go, gs, gV, gW))
    for (name, x, last) in (('V', V, new_state[0]), ('W', W, new_state[2])):
        assert_same_bits(x[:, nvbin-1:], np.repeat(last[:, None], nout - nvbin + 1, axis=1),
                         f'{name}: the last vbin of {nvbin}, and the {nout - nvbin} elements after it')
    return (out, new_state, V[:, :nvbin], W[:, :nvbin])


def _random_window(cp, rng, arr):
    """Copies a 2-d numpy array (float32 or uint32) to a window of a larger GPU array.

    The window is at a random position, with random rows and columns around it (sometimes none).
    Returns (window, full array, mask of the elements outside the window)."""
    (n0, n1) = arr.shape
    (p, q) = (int(x) for x in rng.integers(0, 40, size=2)) if (rng.uniform() < 0.8) else (0, 0)
    (r0, r1) = (int(x) for x in rng.integers(0, 3, size=2))
    full = cp.asarray(rng.integers(0, 1 << 32, size=(r0+n0+r1, p+n1+q), dtype=np.uint32)).view(arr.dtype)
    outside = np.ones(full.shape, dtype=bool)
    outside[r0:r0+n0, p:p+n1] = False
    window = full[r0:r0+n0, p:p+n1]
    window[...] = cp.asarray(arr)
    return (window, full, outside)


def launch_windows(cp, rng, k, state, intensity, good, beam_id, t0, edges, in_place):
    """Runs k, a BonsaiMaskFillingKernel with any nt, on numpy arrays, in pieces of the time axis.

    The pieces are between consecutive elements of 'edges'. The arrays are windows of larger arrays
    (_random_window()), and 'out' is the intensity if 'in_place'. Returns numpy arrays (out,
    state), and checks that nothing else is written."""

    (gi, gi_full, i_outside) = _random_window(cp, rng, intensity)
    (gm, gm_full, _) = _random_window(cp, rng, pack_rfi_mask(good))
    (go, go_full, o_outside) = (gi, gi_full, i_outside) if in_place else _random_window(cp, rng, np.zeros_like(intensity))
    (i_before, m_before, o_before) = (cp.asnumpy(x).view(np.uint32) for x in (gi_full, gm_full, go_full))
    big_state = cp.full((5, state.shape[1]), 137.0, dtype=cp.float32)
    big_state[1:4] = cp.asarray(state)

    for (a, b) in zip(edges[:-1], edges[1:]):
        kab = BonsaiMaskFillingKernel(k.nfreq, k.nfreq_coarse, b-a, k.var_weight, k.w_clamp, k.seed, k.warps_per_block)
        kab.launch(go[:, a:b], big_state[1:4], gi[:, a:b], gm[:, a//32:b//32], beam_id, t0+a)
    cp.cuda.get_current_stream().synchronize()

    bits = lambda x: cp.asnumpy(x).view(np.uint32)
    assert np.array_equal(bits(gm_full), m_before), 'the mask was modified'
    assert in_place or np.array_equal(bits(gi_full), i_before), 'the intensity was modified'
    assert np.array_equal(bits(go_full)[o_outside], o_before[o_outside]), 'wrote outside the output'
    assert bool((big_state[0] == 137).all() & (big_state[4] == 137).all()), 'wrote outside the state'
    return (cp.asnumpy(go), cp.asnumpy(big_state[1:4]))


def _assert_equal(got, want, what, tag):
    """Bitwise comparison of two (out, state) pairs, except for the sign of a zero.

    ('out' is +0.0 or -0.0 in a channel that has never been unmasked, depending on the random number.)"""
    for (g, w, name) in zip(got, want, ('out', 'state')):
        bad = ~(g == w)        # true for NaN
        if bad.any():
            i = tuple(int(n) for n in np.argwhere(bad)[0])
            raise AssertionError(f'test_bonsai_mask_filling_kernel: {what}: {name} differs in {int(bad.sum())} of'
                                 f' {bad.size} elements, first at {i}: {g[i]} vs {w[i]} {tag}')


def _check_reference(got, k, state0, intensity, weights, w_cutoff, beam_id, t0, tag):
    """Compares (out, state) with the reference.

    The reference runs on 'weights' (0 or 1, at the resolution of the intensity) with the cutoff
    'w_cutoff' (in [0,1)). Returns the largest error in each of (V, D, W, out), as a fraction of its
    tolerance."""

    (got_out, got_state) = got
    (nfreq, nt) = intensity.shape
    nvbin = nt // 32

    ref1 = ReferenceBonsaiMaskFillingKernel(nfreq, 32, k.var_weight, k.w_clamp, w_cutoff, k.seed)
    (want_out, hist) = reference_history(ref1, state0, intensity, weights, beam_id, t0)
    want_state = hist[:, :, -1]

    assert np.isfinite(got_out).all() and np.isfinite(got_state).all(), f'non-finite output {tag}'

    # The output is out = W*x, where x is either the intensity or sqrt(3V)*u. The tolerance in
    # 'out' follows from the tolerances in W and V, plus a few roundings. (The square root and
    # the conversion of u to float32 each contribute at most EPS.)
    tol_state = state_tolerance(weights, state0, want_state, k.w_clamp)
    (V, _, W) = np.repeat(hist, 32, axis=2)
    u = fill_uniform(k.seed, beam_id, np.arange(nfreq), t0, nt)
    keep = weights > np.float32(w_cutoff)
    absx = np.where(keep, np.abs(intensity), np.sqrt(3*V) * np.abs(u))
    tol_out = absx * tol_state[2][:, None]
    tol_out += absx * W * EPS * (4 + np.where(keep, 0.0, 0.5 * TOL_VD * (1 + nvbin)))

    ret = []
    for (name, g, w, tol) in (('V', got_state[0], want_state[0], tol_state[0]),
                              ('D', got_state[1], want_state[1], tol_state[1]),
                              ('W', got_state[2], want_state[2], tol_state[2]),
                              ('out', got_out, want_out, tol_out)):
        err = np.abs(g - w)
        bad = err > tol
        if bad.any():
            i = tuple(int(n) for n in np.argwhere(bad)[0])
            raise AssertionError(f'test_bonsai_mask_filling_kernel: {name} disagrees with the reference in'
                                 f' {int(bad.sum())} of {bad.size} elements, first at {i}: got {g[i]},'
                                 f' want {w[i]}, tolerance {tol[i]:.3g} {tag}')
        ret.append(float(np.max(err / np.where(tol > 0, tol, 1.0))))

    return ret


def _check_history(V, W, k, state0, intensity, weights, w_cutoff, beam_id, t0, tag):
    """Compares V and W after every vbin with the reference (arguments as in _check_reference()).

    The tolerances are those of the module docstring, with N = the number of vbins so far."""
    ref1 = ReferenceBonsaiMaskFillingKernel(k.nfreq, 32, k.var_weight, k.w_clamp, w_cutoff, k.seed)
    (_, hist) = reference_history(ref1, state0, intensity, weights, beam_id, t0)
    (Vr, _, Wr) = hist
    n = 1 + np.arange(1, V.shape[1] + 1)
    wmax = np.maximum(np.maximum.accumulate(Wr, axis=1), state0[2][:, None])
    for (name, got, want, tol) in (('V', V, Vr, TOL_VD * EPS * n * np.abs(Vr)), ('W', W, Wr, TOL_W * EPS * n * wmax)):
        bad = ~(np.abs(got - want) <= tol)
        if bad.any():
            i = tuple(int(x) for x in np.argwhere(bad)[0])
            raise AssertionError(f'test_bonsai_mask_filling_kernel: {name} per vbin disagrees with the reference in'
                                 f' {int(bad.sum())} of {bad.size} elements, first at {i}: got {got[i]}, want {want[i]},'
                                 f' tolerance {tol[i]:.3g} {tag}')


def random_r(rng):
    """r = nfreq/nfreq_coarse for a test: 1, 16 (as in the production chain), or anything between."""
    return int(rng.choice([1, 16, int(rng.integers(2, 16))]))


def _check_random(cp, rng, verbose):
    """One random draw: comparison with the reference, and everything that holds bitwise."""

    (nfreq_coarse, nt, var_weight, w_clamp, _) = random_config(rng)
    r = random_r(rng)
    nfreq = r * nfreq_coarse
    (seed, beam_id, t0) = random_stream(rng)
    good = random_good(rng, random_weights(rng, nfreq_coarse, nt, 0.5, binary=True)[None] > 0)[0]
    fine = np.repeat(good, r, axis=0)
    weights = fine.astype(np.float32)
    (intensity, scale) = random_intensity(rng, nfreq, nt)
    state0 = random_state(rng, scale)
    warps = int(rng.choice(WARP_COUNTS))

    # The reference's cutoff: any value in [0,1) has the same effect on weights 0 and 1.
    w_cutoff = float(rng.choice([0.0, 0.5, rng.uniform(0.0, 0.999)]))

    tag = (f'(nfreq={nfreq}, nfreq_coarse={nfreq_coarse}, nt={nt}, var_weight={var_weight:.4g}, w_clamp={w_clamp:.4g},'
           f' seed={seed}, beam_id={beam_id}, t0={t0}, warps={warps})')

    def kernel(nt_, warps_):
        return BonsaiMaskFillingKernel(nfreq, nfreq_coarse, nt_, var_weight, w_clamp, seed, warps_)

    k = kernel(nt, warps)
    base = _launch(cp, k, state0, intensity, good, beam_id, t0)
    errs = _check_reference(base, k, state0, intensity, weights, w_cutoff, beam_id, t0, tag)

    # ---- The optional outputs: V and W after every vbin.

    (o, s, V, W) = _launch_history(cp, rng, k, state0, intensity, good, beam_id, t0)
    assert_same_bits(o, base[0], f'with the outputs V and W: out {tag}')
    assert_same_bits(s, base[1], f'with the outputs V and W: state {tag}')
    _check_history(V, W, k, state0, intensity, weights, w_cutoff, beam_id, t0, tag)

    # ---- Splitting the time axis into launches, at random multiples of 128.

    n = nt // 128
    cuts = rng.permutation(np.arange(1, n))[:int(rng.integers(0, n))]
    edges = [0] + sorted(128 * int(i) for i in cuts) + [nt]
    (pieces, state) = ([], state0)
    for (ta, tb) in zip(edges[:-1], edges[1:]):
        (o, state, v, w) = _launch_history(cp, rng, kernel(tb-ta, warps), state, intensity[:, ta:tb], good[:, ta:tb], beam_id, t0+ta)
        pieces.append((o, v, w))
    (o, v, w) = (np.concatenate(x, axis=1) for x in zip(*pieces))
    _assert_equal((o, state), base, f'launches split at {edges}', tag)
    assert_same_bits(v, V, f'launches split at {edges}: V {tag}')
    assert_same_bits(w, W, f'launches split at {edges}: W {tag}')

    # ---- Another warps_per_block.

    w2 = int(rng.choice(WARP_COUNTS))
    got = _launch(cp, kernel(nt, w2), state0, intensity, good, beam_id, t0)
    _assert_equal(got, base, f'warps_per_block={w2}', tag)

    # ---- The three arrays are windows of larger ones, in or out of place, split in time, and
    # with NaN, infinities or large numbers at the masked samples half of the time. Bitwise,
    # since the intensity of a masked sample is not read.

    cuts = rng.permutation(np.arange(1, n))[:int(rng.integers(0, n))] if (rng.uniform() < 0.5) else []
    edges = [0] + sorted(128 * int(i) for i in cuts) + [nt]
    (in_place, junk) = (bool(x) for x in (rng.uniform(size=2) < 0.5))
    in_i = fill_masked_samples(rng, intensity, fine) if junk else intensity
    got = launch_windows(cp, rng, k, state0, in_i, good, beam_id, t0, edges, in_place)
    what = f'windows, edges={edges}, in_place={in_place}, junk={junk}'
    assert_same_bits(got[0], base[0], f'{what}: output {tag}')
    assert_same_bits(got[1], base[1], f'{what}: state {tag}')

    # ---- Permuting the mask channels, with their r channels of the intensity, permutes the
    # state, and everything in 'out' that does not depend on the random numbers.

    pm = rng.permutation(nfreq_coarse)
    p = (r * pm[:, None] + np.arange(r)).reshape(-1)
    args = (state0[:, p], intensity[p], good[pm], beam_id, t0)
    got = _launch(cp, k, *args)
    _assert_equal((got[0][fine[p]], got[1]), (base[0][p][fine[p]], base[1][:, p]), 'permuted channels', tag)
    _check_reference(got, k, state0[:, p], intensity[p], weights[p], w_cutoff, beam_id, t0, tag)

    if verbose:
        atomic_print(f'    test_bonsai_mask_filling_kernel: {tag}: max error in (V,D,W,out), as a fraction of the'
                     f' tolerance: ' + ', '.join('%.3g' % e for e in errs))
    return errs


def _check_fill_statistics(cp, rng):
    """The fill is uniform, uncorrelated between neighbors, and has the right variance.

    The neighbors are in time, frequency and beam. Uses about 10^6 samples, and 6-sigma thresholds."""

    (nfreq, nt) = (256, 4096)
    nfreq_coarse = nfreq // int(rng.choice([1, 16]))
    (seed, beam_id, t0) = random_stream(rng)
    beam_id = min(beam_id, 2**32 - 2)
    sigma = 10.0 ** rng.uniform(-6.0, 6.0)

    # Everything is masked, so V stays at its initial value. The weight stays at W=1, since
    # w_clamp is far below the spacing of float32 numbers near 1.
    state0 = np.ones((3, nfreq), dtype=np.float32)
    state0[0] = sigma**2
    intensity = np.full((nfreq, nt), np.nan, dtype=np.float32)
    good = np.zeros((nfreq_coarse, nt), dtype=bool)
    k = BonsaiMaskFillingKernel(nfreq, nfreq_coarse, nt, 0.01, 1.0e-12, seed)

    u = []
    for b in (beam_id, beam_id + 1):
        (out, state) = _launch(cp, k, state0, intensity, good, b, t0)
        assert np.array_equal(state[0], state0[0]) and np.array_equal(state[2], state0[2])
        u.append(out / np.sqrt(3 * state0[0].astype(np.float64))[:, None])

    sigmas = uniform_sigmas(u[0])
    sigmas['128 samples apart'] = correlation_sigma(u[0][:, 128:], u[0][:, :-128])
    sigmas['beam neighbors'] = correlation_sigma(u[0], u[1])

    tag = f'(seed={seed}, beam_id={beam_id}, t0={t0}, sigma={sigma:.4g})'
    assert np.abs(u[0]).max() <= 1.0 + 8*EPS, f'fill is out of range {tag}'
    for (name, s) in sigmas.items():
        assert abs(s) < 6.0, f'test_bonsai_mask_filling_kernel: fill statistics: {name} is {s:.3g} sigma off {tag}'


def _check_production_size(cp, rng):
    """One launch at (nfreq, nt) = (16384, 4096), with production parameters.

    Compared with the reference in full. Runs on iteration 0 only, since the reference takes a few
    seconds."""

    (nfreq, nfreq_coarse, nt) = (16384, 1024, 4096)
    (seed, beam_id, t0) = random_stream(rng)
    k = BonsaiMaskFillingKernel.from_timescales(nfreq, nfreq_coarse, nt, 0.00098304, 200.0, 400.0, seed)

    gi = cp.random.RandomState(int(rng.integers(1 << 31))).normal(size=(nfreq, nt), dtype=cp.float32)
    good = random_weights(rng, nfreq_coarse, nt, 0.5, binary=True) > 0
    weights = np.repeat(good, nfreq // nfreq_coarse, axis=0).astype(np.float32)
    intensity = cp.asnumpy(gi)
    state = cp.asnumpy(k.make_state())

    (out, new_state) = _launch(cp, k, state, intensity, good, beam_id, t0)

    # In pieces, since the reference is slow if its arrays do not fit in cache. Its cutoff is
    # bonsai's (any value in [0,1) has the same effect on weights 0 and 1).
    n = 128
    ref = ReferenceBonsaiMaskFillingKernel(nfreq, n, k.var_weight, k.w_clamp, 0.5, seed)
    for t in range(0, nt, n):
        s = slice(t, t+n)
        (want, state) = ref.apply(state, intensity[:, s], weights[:, s], beam_id, t0+t)

        # In the notation of _check_reference(): x is of order 1 and at most about 10, and
        # 0 <= W <= 0.01 after 128 vbins, so the tolerance in 'out' is at most 5e-6.
        assert np.abs(out[:, s] - want).max() < 1.0e-5

    tol = state_tolerance(weights, np.zeros((3, nfreq)), state, k.w_clamp)
    assert (np.abs(new_state - state) <= tol).all()


def _check_arguments(cp):
    """Constructor and launch() arguments. Runs on iteration 0 only."""

    k = BonsaiMaskFillingKernel.from_timescales(8, 4, 256, 0.00098304, 200.0, 400.0, 2**63 + 137)
    assert (k.nfreq, k.nfreq_coarse, k.nt, k.seed, k.warps_per_block) == (8, 4, 256, 2**63 + 137, 32)
    assert np.allclose([k.var_weight, k.w_clamp], [0.0092508, 7.86432e-5], rtol=1.0e-5)

    good = dict(nfreq=8, nfreq_coarse=4, nt=256, var_weight=0.01, w_clamp=0.1, seed=0, warps_per_block=8)
    BonsaiMaskFillingKernel(**good)
    for (key, values) in (('nfreq', [0, -1, 6]), ('nfreq_coarse', [0, -1, 3, 16]), ('nt', [0, 64, 192, -128]),
                          ('var_weight', [0.0, -0.1, 0.2, np.nan]),
                          ('w_clamp', [0.0, -0.1, np.nan, np.inf]),
                          ('warps_per_block', [0, 2, 5, 64])):
        for v in values:
            _expect_raise(f'{key} = {v}', lambda: BonsaiMaskFillingKernel(**{**good, key: v}))

    (F, nt) = (12, 256)

    def zeros(*shape, dtype=cp.float32):
        return cp.zeros(shape, dtype=dtype)

    for nfreq_coarse in (1, 2, 3, 4, 6, 12):
        k = BonsaiMaskFillingKernel(F, nfreq_coarse, nt, 0.01, 0.1, 0)
        k.launch(zeros(F, nt), k.make_state(), zeros(F, nt), zeros(nfreq_coarse, nt//32, dtype=cp.uint32), 0, 0)

    k = BonsaiMaskFillingKernel(F, 4, nt, 0.01, 0.1, 0)

    def launch(**kw):
        args = dict(out=zeros(F, nt), state=k.make_state(), intensity=zeros(F, nt),
                    rfi_mask=zeros(4, nt//32, dtype=cp.uint32), beam_id=0, t0=0)
        args.update(kw)
        return lambda: k.launch(**args)

    launch()()
    launch(beam_id=2**32 - 1, t0=2**62)()

    for name in ('out', 'intensity'):
        _expect_raise(f'{name} has the wrong shape', launch(**{name: zeros(F, nt+1)}))
        _expect_raise(f'{name} has a noncontiguous time axis', launch(**{name: zeros(F, 2*nt)[:, ::2]}))
        _expect_raise(f'{name} is transposed', launch(**{name: zeros(nt, F).T}))
        _expect_raise(f'{name} is on the host', launch(**{name: np.zeros((F, nt), dtype=np.float32)}))

    for (what, shape) in [('channels, another divisor of nfreq', (6, nt//32)), ('channels, zero', (0, nt//32)),
                          ('words', (4, nt//32 + 1)), ('axes', (1, 4, nt//32))]:
        _expect_raise(f'the mask has the wrong number of {what}', launch(rfi_mask=zeros(*shape, dtype=cp.uint32)))
    _expect_raise('the mask has a noncontiguous time axis', launch(rfi_mask=zeros(4, nt//16, dtype=cp.uint32)[:, ::2]))
    _expect_raise('the mask is on the host', launch(rfi_mask=np.zeros((4, nt//32), dtype=np.uint32)))
    try:
        launch(rfi_mask=zeros(4, nt//32))()
    except TypeError:
        pass
    else:
        raise AssertionError('expected float32 weights in place of the mask to raise TypeError')

    _expect_raise('state has the wrong shape', launch(state=zeros(2, F)))
    _expect_raise('state is not contiguous', launch(state=zeros(3, 2*F)[:, ::2]))
    _expect_raise('state is on the host', launch(state=np.zeros((3, F), dtype=np.float32)))
    _expect_raise('beam_id < 0', launch(beam_id=-1))
    _expect_raise('beam_id = 2^32', launch(beam_id=2**32))
    _expect_raise('t0 < 0', launch(t0=-128))
    _expect_raise('t0 is not a multiple of 128', launch(t0=32))

    # The optional outputs: both or neither, of the same shape (F, nout), nout >= nt/32, contiguous, on the GPU.
    ns = nt // 32
    launch(V=zeros(F, ns), W=zeros(F, ns))()
    launch(V=zeros(F, ns+5), W=zeros(F, ns+5))()
    for (what, V, W) in [('W is missing', zeros(F, ns), None), ('V is missing', None, zeros(F, ns)),
                         ('V and W have different shapes', zeros(F, ns), zeros(F, ns+1)),
                         ('V and W are too short', zeros(F, ns-1), zeros(F, ns-1)),
                         ('V and W have the wrong number of channels', zeros(4, ns), zeros(4, ns)),
                         ('V and W are 1-d', zeros(F*ns), zeros(F*ns)),
                         ('V is not contiguous', zeros(F, ns+1)[:, :ns], zeros(F, ns)),
                         ('W is on the host', zeros(F, ns), np.zeros((F, ns), dtype=np.float32))]:
        _expect_raise(what, launch(V=V, W=W))
    same = zeros(F, ns)
    _expect_raise('V is W', launch(V=same, W=same))

    # Overlapping arrays. Running in place is allowed, but only with equal strides.
    a = zeros(F, nt)
    launch(out=a, intensity=a)()
    buf = zeros(2*F, nt)
    _expect_raise('out is intensity, with a different stride',
                  launch(out=buf[:F], intensity=buf.reshape(F, 2*nt)[:, :nt]))
    overlap = a.ravel()[:4*(nt//32)].view(cp.uint32).reshape(4, nt//32)
    _expect_raise('the mask is out', launch(out=a, rfi_mask=overlap))
    s = buf.ravel()[:3*F].reshape(3, F)
    overlap = buf.ravel()[:4*(nt//32)].view(cp.uint32).reshape(4, nt//32)
    _expect_raise('the mask is the state', launch(state=s, rfi_mask=overlap))
    for name in ('out', 'intensity'):
        _expect_raise(f'{name} is the state', launch(**{'state': s, name: buf[:F]}))


def test_bonsai_mask_filling_kernel(iteration=0, rng=None, verbose=False):
    import cupy as cp

    rng = _default_rng(rng)

    if iteration == 0:
        _check_philox()
        _check_arguments(cp)
        _check_production_size(cp, rng)
        atomic_print('    test_bonsai_mask_filling_kernel: production (16384 x 4096) draw passed')

    _check_fill_uniform(rng)
    _check_fill_statistics(cp, rng)
    _check_random(cp, rng, verbose)
