"""Test of the python bindings of GpuPeakFindingKernel and GpuPfWeightLayout.

Dispatched from ``python -m pirate_frb test --gpfk``.

GpuPeakFindingKernel.test_random() (C++) already checks the kernel against
ReferencePeakFindingKernel. This test exists to catch BINDING mistakes -- shapes, strides,
dtypes, the stream pointer, the ibatch sequence, and the documented weights layout -- so it
drives the kernel the way a python caller would: from a plan's stage2_pf_params, with weights
reordered by GpuPfWeightLayout.launch_reordering_kernel(), on a cupy stream. It is small on purpose.
"""

import random

import numpy as np

import ksgpu

from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan, ReferencePeakFindingKernel
from ..core import BumpAllocator
from ..kernels import GpuPeakFindingKernel
from ..utils import atomic_print


def _check_reordered_weights(wt_reordered, wt, layout):
    """Checks the output of GpuPfWeightLayout.launch_reordering_kernel(), following the docstring of GpuPfWeightLayout.

    The array 'wt' has shape (B, D, T, N, P), and 'wt_reordered' is one-dimensional. Both are on the host.
    """

    B, D, T, N, P = wt.shape
    Pi, Po, Ti = layout.Pinner, layout.Pouter, layout.Tinner
    assert (N, P) == (layout.N, layout.P)

    nblocks = B * D * (T // Ti)
    S = layout.touter_byte_stride // wt_reordered.itemsize
    assert wt_reordered.shape == (nblocks * S,)

    x = wt.astype(wt_reordered.dtype)
    x = x[..., np.minimum(np.arange(Po * Pi), P-1)]     # (B, D, T, N, Po*Pi), repeats profile P-1
    x = x.reshape(nblocks, Ti, N, Po, Pi)
    x = x.transpose(0, 3, 2, 1, 4)                      # (nblocks, Po, N, Ti, Pi)

    # Ignores the padding at the end of each block.
    y = wt_reordered.reshape(nblocks, S)[:, :(Po*N*Ti*Pi)]
    assert np.array_equal(x.reshape(nblocks, -1), y)


def _random_weights(shape):
    """Random weights in [0,1), of which a random fraction (sometimes none) is zero."""

    p0 = np.random.uniform(0.2, 1.1)
    wt = np.random.uniform(size=shape) * (np.random.uniform(size=shape) < p0)
    return wt.astype(np.float32)


def test_gpu_pf_kernel_bindings():
    """One random tree of a random config: GPU vs reference, over a few chunks.

    The reference kernel computes in float32. For a float16 kernel it is given the same
    input, rounded to float16, and the comparison uses float16 tolerances.
    """

    import cupy as cp

    # make_random(gpu_valid=True) draws its cdd2 keys from the registry, and every cdd2 kernel
    # compiles its peak-finding half standalone, so every tree has a GpuPeakFindingKernel.
    config = DedispersionConfig.make_random()
    plan = DedispersionPlan(config)
    itree = random.randrange(plan.ntrees)
    pf = plan.stage2_pf_params[itree]

    kernel = GpuPeakFindingKernel(pf)
    layout = kernel.pf_weight_layout
    fs = kernel.fs

    B = pf.beams_per_batch
    nbatches = pf.total_beams // B
    nt_in = pf.nt_out * pf.time_downsampling
    nchunks = random.randint(1, 3)

    ref = ReferencePeakFindingKernel(
        subband_counts=pf.subband_counts, max_kernel_width=pf.max_kernel_width,
        beams_per_batch=B, total_beams=pf.total_beams,
        dm_downsampling=pf.dm_downsampling, time_downsampling=pf.time_downsampling,
        ndm_out=pf.ndm_out, ndm_wt=pf.ndm_wt, nt_out=pf.nt_out, nt_wt=pf.nt_wt,
        Dcore=kernel.Dcore)

    dtype = np.dtype(pf.dtype)
    atomic_print(f'test_gpu_pf_kernel_bindings: {dtype}, itree={itree}/{plan.ntrees},'
                 f' subbands={list(pf.subband_counts)}, Wmax={pf.max_kernel_width},'
                 f' Dcore={kernel.Dcore}, Dout={kernel.Dout}, K={kernel.K}, M={fs.M},'
                 f' B={B}, nbatches={nbatches}, ndm_out={pf.ndm_out}, nt_out={pf.nt_out},'
                 f' ndm_wt={pf.ndm_wt}, nt_wt={pf.nt_wt}, nchunks={nchunks}')

    # Read-only members, against the params and the reference kernel.
    assert kernel.nbatches == nbatches
    assert kernel.Dout == pf.time_downsampling
    assert (kernel.nprofiles, fs.M, fs.N, kernel.K) == (ref.P, ref.M, ref.N, ref.xdm_rank)
    assert (layout.N, layout.P) == (fs.N, kernel.nprofiles)
    assert list(kernel.params.subband_counts) == list(pf.subband_counts)
    assert kernel.wt_reordered_nelts == layout.get_nelts_reordered(B, pf.ndm_wt, pf.nt_wt)
    assert not kernel.is_allocated

    kernel.allocate(BumpAllocator('af_gpu | af_zero', -1))
    assert kernel.is_allocated

    in_shape = (B, pf.ndm_out << kernel.K, fs.M, nt_in)
    out_shape = (B, pf.ndm_out, pf.nt_out)
    wt_shape = (B, pf.ndm_wt, pf.nt_wt, fs.N, kernel.nprofiles)
    stream = cp.cuda.Stream()

    for ichunk in range(nchunks):
        for ibatch in range(nbatches):
            x = np.random.uniform(-1.0, 1.0, size=in_shape).astype(dtype)
            wt = _random_weights(wt_shape)

            with stream:
                wt_reordered = cp.empty(kernel.wt_reordered_nelts, dtype=dtype)
                layout.launch_reordering_kernel(wt_reordered, cp.asarray(wt), stream.ptr)
                _check_reordered_weights(wt_reordered.get(), wt, layout)

                x_gpu = cp.asarray(x)
                coarse_snr_gpu = cp.zeros(out_shape, dtype=dtype)
                argmax_token_gpu = cp.zeros(out_shape, dtype=np.uint32)
                kernel.launch(coarse_snr_gpu, argmax_token_gpu, x_gpu, wt_reordered, ibatch, stream.ptr)
                coarse_snr_gpu, argmax_token_gpu = coarse_snr_gpu.get(), argmax_token_gpu.get()

            coarse_snr_ref = np.zeros(out_shape, dtype=np.float32)
            argmax_token_ref = np.zeros(out_shape, dtype=np.uint32)
            ref.apply(coarse_snr_ref, argmax_token_ref, x.astype(np.float32), wt, ibatch)
            ksgpu.assert_arrays_equal(coarse_snr_ref, coarse_snr_gpu, 'coarse_snr_ref',
                                      'coarse_snr_gpu', ['b','d','t'])

            # Argmax tokens can differ at near-ties, so evaluate the GPU's tokens on the
            # reference kernel instead of comparing them (see PeakFindingKernel.hpp).
            coarse_snr_x = np.zeros(out_shape, dtype=np.float32)
            ref.eval_tokens(coarse_snr_x, argmax_token_gpu, wt)
            eps = 5 * np.finfo(dtype).eps
            ksgpu.assert_arrays_equal(coarse_snr_ref, coarse_snr_x, 'coarse_snr_ref',
                                      'eval_tokens(argmax_token_gpu)', ['b','d','t'],
                                      epsabs=eps, epsrel=eps)
