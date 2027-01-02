"""Randomized unit test for the two functions that convert a bit-packed RFI mask.

The functions are pack_rfi_mask() and unpack_rfi_mask() in utils.py.

Dispatched from ``python -m pirate_frb test --pipe``.

The functions are compared with the definition of the format, bit by bit, rather than with
np.packbits(), which is how they are implemented. The C++ side of the format, rfi_mask_good() in
rfi_mask_inlines.hpp, is tested through the kernels that take an RFI mask.
"""

import numpy as np

from ..utils import atomic_print
from .pipeline_testutils import default_rng as _default_rng, random_good_samples
from ..pipeline.utils import pack_rfi_mask, unpack_rfi_mask


def _expect(exc, what, f, *args):
    """Call f(*args), asserting that it raises 'exc'."""
    try:
        f(*args)
    except exc:
        return
    raise AssertionError(f'expected {what} to raise {exc.__name__}')


def _check_arguments():
    """Argument errors. Runs on iteration 0 only."""

    good = np.ones((2, 3, 64), dtype=bool)
    mask = pack_rfi_mask(good)

    _expect(TypeError, 'packing a list', pack_rfi_mask, [True] * 32)
    _expect(TypeError, 'packing float32 weights', pack_rfi_mask, good.astype(np.float32))
    _expect(ValueError, 'packing 48 time samples', pack_rfi_mask, good[:, :, :48])
    _expect(TypeError, 'unpacking a uint8 mask', unpack_rfi_mask, mask.view(np.uint8))
    _expect(ValueError, 'nfreq not a multiple of nfreq_coarse', unpack_rfi_mask, mask, 4)
    _expect(ValueError, 'nfreq = 0', unpack_rfi_mask, mask, 0)
    _expect(ValueError, 'nfreq with no frequency axis', unpack_rfi_mask, mask[0, 0], 4)


def test_rfi_mask(iteration=0, rng=None, verbose=False):
    import cupy as cp

    rng = _default_rng(rng)

    if iteration == 0:
        _check_arguments()

    nbeams = int(rng.integers(1, 4))
    nfreq_coarse = int(rng.integers(1, 40))
    ntime = 32 * int(rng.integers(1, 20))
    r = int(rng.choice([1, 2, 3, 16]))
    tag = f'(nbeams, nfreq_coarse, ntime, r) = {(nbeams, nfreq_coarse, ntime, r)}'

    good = random_good_samples(rng, nbeams, nfreq_coarse, ntime)
    mask = pack_rfi_mask(good)

    assert mask.dtype == np.uint32 and mask.flags.c_contiguous
    assert mask.shape == (nbeams, nfreq_coarse, ntime // 32)

    # The definition: sample t is bit (t % 32) of word t//32.
    t = np.arange(ntime)
    bits = (mask[:, :, t // 32] >> (t % 32).astype(np.uint32)) & 1
    assert np.array_equal(bits, good), f'pack_rfi_mask() disagrees with the definition: {tag}'

    # The layout of the mask in a CHIME data file: sample t is bit (t % 8) of byte t//8.
    data = mask.view(np.uint8)
    bits = (data[:, :, t // 8] >> (t % 8).astype(np.uint8)) & 1
    assert np.array_equal(bits, good), f'the bytes of the mask are not those of a data file: {tag}'

    # unpack_rfi_mask(): channel f of the result is mask channel f//r.
    f = np.arange(r * nfreq_coarse)
    fine = unpack_rfi_mask(mask, r * nfreq_coarse)
    for (got, want) in [(unpack_rfi_mask(mask), good), (fine, good[:, f // r, :])]:
        assert (got.dtype == bool) and np.array_equal(got, want), f'unpack_rfi_mask() is wrong: {tag}'

    # Views whose elements are not contiguous, and one (time,) row.
    (df, dw) = (int(rng.integers(1, 4)), int(rng.integers(1, 3)))
    assert np.array_equal(pack_rfi_mask(good[:, ::df]), mask[:, ::df]), tag
    assert np.array_equal(pack_rfi_mask(np.asfortranarray(good)), mask), tag
    want = good.reshape(nbeams, nfreq_coarse, -1, 32)[:, ::df, ::dw].reshape(nbeams, -1, 32 * len(range(0, ntime//32, dw)))
    assert np.array_equal(unpack_rfi_mask(mask[:, ::df, ::dw]), want), tag
    assert np.array_equal(pack_rfi_mask(good[0, 0]), mask[0, 0]), tag

    # cupy arrays give cupy arrays, with the same contents.
    (g_good, g_mask) = (cp.asarray(good), cp.asarray(mask))
    for (got, want) in [(pack_rfi_mask(g_good), mask),
                        (pack_rfi_mask(g_good[:, ::df]), mask[:, ::df]),
                        (unpack_rfi_mask(g_mask), good),
                        (unpack_rfi_mask(g_mask, r * nfreq_coarse), fine),
                        (unpack_rfi_mask(g_mask[:, ::df, ::dw]), unpack_rfi_mask(mask[:, ::df, ::dw]))]:
        assert isinstance(got, cp.ndarray) and got.flags.c_contiguous
        assert (got.dtype == want.dtype) and np.array_equal(cp.asnumpy(got), want), \
            f'the cupy and numpy results differ: {tag}'

    if verbose:
        atomic_print(f'    test_rfi_mask: {tag}: ok')
