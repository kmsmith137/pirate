"""Randomized unit tests for the mask filler's numpy reference, and the data generators they
share with misc/chimefrb/spot_checks/rfi_mask_fill/.

Dispatched from ``python -m pirate_frb test --cfrb``.
"""

import numpy as np

from .ReferenceMaskFillingKernel import fill_uniform, philox4x32_10
from ..utils import atomic_print
from .testutils import BASE_KINDS, default_rng as _default_rng, random_weight_base


# Tolerances for a float32 mask filler (the GPU kernel, or the old code) against the float64
# reference, after it has processed N blocks, in units of EPS = 2^-23:
#
#     V, D:   |error| <= TOL_VD * EPS * (1+N) * |value|
#     W:      |error| <= TOL_W  * EPS * (1+N) * Wmax,    Wmax = the largest W so far
#
# V and D are weighted averages of nonnegative numbers, so a roundoff error never grows by
# cancellation. One block contributes at most about 12 EPS, nearly all of it from the two
# sums (6 roundings each), the approximate division of one by the other (2 ulp), and the
# quotient in the update. Errors from different blocks add at worst linearly. (The old blocks
# are forgotten over 1/var_weight blocks, so the true growth stops there, except in a masked
# run. With N <= 128, keeping track of this would gain little.)
#
# W is built from sums, min and max, none of which amplifies an error. Each block adds one
# rounding and the representation error of float32(w_clamp), which is at most EPS/2 each, and
# wbar itself has 5 roundings, so the bound is (N+5)/2 + N/2 < 3*(1+N), with no estimates in
# it. state_tolerance() uses an upper bound on Wmax.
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
    from 'state0'. See TOL_VD above."""
    w = np.asarray(weights, dtype=np.float64)
    w = np.where(w > 0, w, 0.0)
    nblocks = w.shape[1] // 32
    wbar = w.reshape(len(w), nblocks, 32).mean(axis=2)
    wmax = np.minimum(np.maximum(wbar.max(axis=1), state0[2]), state0[2] + nblocks * w_clamp)
    (tv, td) = TOL_VD * EPS * (1 + nblocks) * np.abs(want[:2])
    tw = TOL_W * EPS * (1 + nblocks) * wmax
    return np.stack([tv, td, tw])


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


def test_mask_filling_kernel(iteration=0, rng=None, verbose=False):
    rng = _default_rng(rng)

    if iteration == 0:
        _check_philox()
        if verbose:
            atomic_print('    test_mask_filling_kernel: Philox known answers passed')

    _check_fill_uniform(rng)
