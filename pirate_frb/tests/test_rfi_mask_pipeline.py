"""Randomized test of the downsampling in RfiMaskPipeline. (Everything else about this class is in test_pipeline.py.)

Dispatched from ``python -m pirate_frb test --pipe``.

The downsampling kernel has no python binding. But the transforms inside the RfiMaskPipeline get its output as their intensity. So the test
puts a toy transform there, which keeps a copy, and compares this with :func:`reference_downsample`."""

import numpy as np

from ..pipeline import PythonTransform, RfiMaskPipeline
from ..utils import atomic_print
from .pipeline_testutils import (assert_same_bits, default_rng, fill_masked_samples, make_context, make_params, make_plan, random_good_samples,
                                 random_nt_postpadding, run_batch)
from ..pipeline.utils import pack_rfi_mask


def reference_downsample(intensity, good, dtype):
    """What the transforms inside an RfiMaskPipeline see: the mean of the channels behind each mask channel, or 0 where masked.

    'intensity' is a numpy array of shape (nbeams, nfreq, nt), and 'good' a bool array of shape (nbeams, nfreq_coarse, nt). The result has the shape
    of 'good', and the given dtype, in which the channels are added in order. (With float32 and a power-of-two nfreq/nfreq_coarse, this is exactly what the GPU kernel does.)"""

    (B, C, T) = good.shape
    r = intensity.shape[1] // C
    x = np.where(good[:, :, None, :], intensity.reshape(B, C, r, T), 0).astype(dtype)
    ret = np.zeros(good.shape, dtype=dtype)
    for i in range(r):
        ret += x[:, :, i, :]
    return ret / dtype(r)


class _ToyKeepIntensity(PythonTransform):
    """Keeps a copy of the intensity that it gets, in the attribute 'seen'."""

    def launch_inner(self, ctx):
        self.seen = ctx.intensity.copy()


def test_rfi_mask_pipeline(iteration=0, rng=None):
    """One random intensity and RFI mask, downsampled by an RfiMaskPipeline and by :func:`reference_downsample`."""

    try:
        import cupy as cp
    except ImportError:
        if iteration == 0:
            atomic_print('    test_rfi_mask_pipeline: cupy not available, skipped')
        return

    rng = default_rng(rng)
    B = int(rng.integers(1, 4))
    C = int(rng.integers(1, 101))       # often not a multiple of 32, the number of channels in one thread block
    r = int(rng.integers(2, 21))
    (U, P) = (32 * int(rng.integers(1, 9)), random_nt_postpadding(rng, max_words=4))
    tag = f'test_rfi_mask_pipeline(nbeams={B}, nfreq_coarse={C}, r={r}, nt_unpadded={U}, nt_postpadding={P})'

    intensity = rng.normal(rng.uniform(-100, 100), rng.uniform(1, 20), size=(B, C*r, U+P)).astype(np.float32)
    good = random_good_samples(rng, B, C, U+P)
    if rng.uniform() < 0.8:
        intensity = fill_masked_samples(rng, intensity, np.repeat(good, r, axis=1))

    t = _ToyKeepIntensity(make_params(U, P))
    p = RfiMaskPipeline([t])
    ctx = make_context(p, make_plan(B, C*r, C, U))
    mask = pack_rfi_mask(good)
    with run_batch(ctx, intensity, mask, ichunk=0) as b:
        p.launch(ctx)
        (got, i_after, m_after) = (t.seen.get(), b.intensity.get(), b.rfi_mask.get())

    assert_same_bits(i_after, intensity, f'{tag}: the intensity at full resolution was modified')
    assert np.array_equal(m_after, mask), f'{tag}: the RFI mask was modified'

    # The bound on the rounding error of a sum of r numbers, plus 3 units in the last place for the division. It is zero at masked samples.
    eps = (r + 3) * 2.0**(-24) * reference_downsample(np.abs(intensity), good, np.float64)
    want = reference_downsample(intensity, good, np.float64)
    bad = ~(np.abs(got - want) <= eps)      # true for NaN
    if bad.any():
        i = tuple(int(x) for x in np.argwhere(bad)[0])
        raise AssertionError(f'{tag}: {int(bad.sum())} of {bad.size} samples are wrong, first at (beam, channel, time) = {i}: got {got[i]}, want {want[i]},'
                             f' good={good[i]}')
