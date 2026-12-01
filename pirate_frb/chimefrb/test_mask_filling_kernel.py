"""Randomized unit tests for the mask filler's numpy reference.

Dispatched from ``python -m pirate_frb test --cfrb``.
"""

import numpy as np

from .ReferenceMaskFillingKernel import fill_uniform, philox4x32_10
from ..utils import atomic_print
from .testutils import default_rng as _default_rng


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
