"""Randomized unit tests for ChimeDequantizationKernel.

Dispatched from ``python -m pirate_frb test --cfrb``.

The oracle is ``AssembledChunk.decode_intensity()`` / ``decode_weights()`` with
``apply_rfimask=False`` -- the CPU implementation of the same decode -- and the comparison is
BITWISE, with no tolerance. That is not optimism: the intensity is one fused multiply-add on both
sides (AVX2's ``_mm256_fmadd_ps`` and the GPU's FFMA both round once), preceded on both sides by
the same two float32 products with ``scale`` (drawn at random here, including the production
1e-4). The RFI mask must be the one in which a coarse channel is masked if any of its fine
channels has weight 0 (data 0 or 255): here that rule is applied in numpy, to the CPU's weights.
The chunks are drawn so that none, one, some or all of the fine channels are missing, each an
order-one fraction of the time. The intensity of a missing sample is its decoded value, which the
bitwise comparison checks too.

Both outputs are windows of larger arrays, at random positions, and nothing outside the windows
may be written: a chunk is decoded into a quarter of a pipeline block's time axis.

The one way bit-exactness could fail legitimately is a denormal intensity: the GPU build
uses --use_fast_math, which flushes denormals to zero, and the CPU does not. It takes
|scale*data + offset| < 1.2e-38 from inputs of order 100, which these draws do not produce.

WHAT THIS FILE CANNOT ESTABLISH: that the CPU decode itself is right. That is
misc/chimefrb/spot_checks/assembled_chunk_decode, which runs the real ch_frb_io decode, and
test_assembled_chunk.py, which compares the CPU decode with an independent numpy reference
every iteration. This test inherits both.
"""

import numpy as np

from . import AssembledChunk, ChimeDequantizationKernel
from ..utils import atomic_print
from .test_assembled_chunk import (TempChunkFile, _expect_raise, make_random_chunk, random_scale)
from .testutils import assert_same_bits, default_rng as _default_rng
from .utils import pack_rfi_mask, unpack_rfi_mask


WARP_COUNTS = [4, 8, 16, 32]


def _read_chunk(chunk, rng):
    """Write 'chunk' to a scratch file and read it back as an AssembledChunk.

    The round trip through the file is what supplies the oracle: the AssembledChunk carries
    both the arrays the kernel consumes and the decode methods it is compared against.
    """

    with TempChunkFile(chunk.to_msgpack(rng=rng)) as fn:
        return AssembledChunk.from_msgpack(fn)


def _gpu_inputs(cp, c):
    """The kernel's three input arrays, on the GPU."""
    return (cp.asarray(np.asarray(c.scales)), cp.asarray(np.asarray(c.offsets)), cp.asarray(np.asarray(c.data)))


def _random_window(cp, rng, shape, dtype):
    """A window of a larger GPU array of random bits.

    The position of the window and the size of the larger array are random. Returns (window, full array,
    rows, columns), the last two as slices."""

    (pad, off) = ([], [])
    for _ in range(2):
        pad.append(int(rng.integers(0, 40)) if (rng.uniform() < 0.7) else 0)
        off.append(int(rng.integers(0, pad[-1] + 1)))

    (rows, cols) = (slice(o, o+n) for (o, n) in zip(off, shape))
    bits = rng.integers(0, 1 << 32, size=(shape[0] + pad[0], shape[1] + pad[1]), dtype=np.uint32)
    full = cp.asarray(bits).view(dtype)
    return (full[rows, cols], full, rows, cols)


def _check_kernel(cp, rng, c, verbose, warp_counts=WARP_COUNTS):
    """The kernel against the CPU decode, at every warps_per_block.

    Both outputs are windows of larger arrays, which must not change outside the window."""

    (scales, offsets, data) = _gpu_inputs(cp, c)
    scale = random_scale()

    want_i = np.asarray(c.decode_intensity(apply_rfimask=False, scale=scale))
    present = np.asarray(c.decode_weights(apply_rfimask=False)) > 0
    good = present.reshape(c.nfreq_coarse, c.nupfreq, c.nt).all(axis=1)      # the any-rule
    want_m = pack_rfi_mask(good)

    for warps in warp_counts:
        (win_i, full_i, *where_i) = _random_window(cp, rng, want_i.shape, cp.float32)
        (win_m, full_m, *where_m) = _random_window(cp, rng, want_m.shape, cp.uint32)

        # The expected larger arrays: unchanged outside the window.
        (all_i, all_m) = (cp.asnumpy(full_i), cp.asnumpy(full_m))
        all_i[tuple(where_i)] = want_i
        all_m[tuple(where_m)] = want_m

        k = ChimeDequantizationKernel(c.nfreq, c.nt, c.nfreq_coarse, c.nt_coarse, warps)
        k.launch(win_i, win_m, scales, offsets, data, scale=scale)
        cp.cuda.get_current_stream().synchronize()

        tag = (f'test_chime_dequantization_kernel: (nfreq,nt)=({c.nfreq},{c.nt})'
               f' nupfreq={c.nupfreq} warps={warps} scale={scale:g} windows={where_i},{where_m}')
        assert_same_bits(cp.asnumpy(full_i), all_i, f'{tag}: intensity')

        got_m = cp.asnumpy(full_m)
        if not np.array_equal(got_m, all_m):
            bad = np.argwhere(unpack_rfi_mask(got_m) != unpack_rfi_mask(all_m))
            (f, t) = (int(bad[0][0]) - where_m[0].start, int(bad[0][1]) - 32*where_m[1].start)
            raise AssertionError(f'{tag}: {len(bad)} mask samples differ, first at (coarse channel, time) ='
                                 f' ({f}, {t}) relative to the window')

    if verbose:
        nmiss = c.nupfreq - present.reshape(c.nfreq_coarse, c.nupfreq, c.nt).sum(axis=1)
        atomic_print(f'    {tag}: ok. Coarse samples with 0, 1, some, all'
                     f' fine channels missing: {np.mean(nmiss == 0):.2f}, {np.mean(nmiss == 1):.2f},'
                     f' {np.mean((nmiss > 1) & (nmiss < c.nupfreq)):.2f}, {np.mean(nmiss == c.nupfreq):.2f}')


def _check_arguments(cp):
    """Every argument error raises. Runs on iteration 0 only."""

    # The constructor's geometry rules.
    _expect_raise('nfreq = 0', lambda: ChimeDequantizationKernel(0, 32, 1, 2))
    _expect_raise('nt_coarse = 0', lambda: ChimeDequantizationKernel(4, 32, 2, 0))
    _expect_raise('nfreq_coarse does not divide nfreq', lambda: ChimeDequantizationKernel(4, 32, 3, 2))
    _expect_raise('nt != 16*nt_coarse (nt_per_packet = 32)', lambda: ChimeDequantizationKernel(4, 64, 2, 2))
    _expect_raise('nt is not a multiple of 32', lambda: ChimeDequantizationKernel(4, 48, 2, 3))
    _expect_raise('warps_per_block = 5', lambda: ChimeDequantizationKernel(4, 32, 2, 2, 5))

    (nfreq, nt, nfreq_coarse, nt_coarse) = (4, 64, 2, 4)
    k = ChimeDequantizationKernel(nfreq, nt, nfreq_coarse, nt_coarse)

    def zeros(*shape, dtype=cp.float32):
        return cp.zeros(shape, dtype=dtype)

    def launch(**kw):
        args = dict(intensity=zeros(nfreq, nt), rfi_mask=zeros(nfreq_coarse, nt//32, dtype=cp.uint32),
                    scales=zeros(nfreq_coarse, nt_coarse), offsets=zeros(nfreq_coarse, nt_coarse),
                    data=zeros(nfreq, nt, dtype=cp.uint8))
        args.update(kw)
        return lambda: k.launch(**args)

    launch()()      # these arguments are fine

    for (what, shape) in [('rows', (nfreq, nt//32)), ('words', (nfreq_coarse, nt//32 + 1)),
                          ('axes', (1, nfreq_coarse, nt//32))]:
        _expect_raise(f'rfi_mask has the wrong number of {what}', launch(rfi_mask=zeros(*shape, dtype=cp.uint32)))

    _expect_raise('the time axis of rfi_mask is not contiguous',
                  launch(rfi_mask=zeros(nfreq_coarse, nt//16, dtype=cp.uint32)[:, ::2]))
    _expect_raise('rfi_mask is on the host', launch(rfi_mask=np.zeros((nfreq_coarse, nt//32), dtype=np.uint32)))
    _expect_raise('intensity has the wrong shape', launch(intensity=zeros(nfreq, nt//2)))
    _expect_raise('the time axis of intensity is not contiguous', launch(intensity=zeros(nfreq, 2*nt)[:, ::2]))
    _expect_raise('intensity is transposed (time stride != 1)', launch(intensity=zeros(nt, nfreq).T))
    _expect_raise('intensity is on the host', launch(intensity=np.zeros((nfreq, nt), dtype=np.float32)))
    _expect_raise('scales has the wrong shape', launch(scales=zeros(nfreq_coarse, nt_coarse+1)))
    _expect_raise('offsets is on the host', launch(offsets=np.zeros((nfreq_coarse, nt_coarse), dtype=np.float32)))
    _expect_raise('data is on the host', launch(data=np.zeros((nfreq, nt), dtype=np.uint8)))
    _expect_raise('data is not contiguous', launch(data=zeros(nfreq, 2*nt, dtype=cp.uint8)[:, ::2]))

    buf = zeros(nfreq, nt)
    _expect_raise('intensity and rfi_mask are the same memory',
                  launch(intensity=buf, rfi_mask=buf.ravel()[:nfreq_coarse*(nt//32)].view(cp.uint32).reshape(-1, nt//32)))


def test_chime_dequantization_kernel(iteration=0, rng=None, verbose=False):
    import cupy as cp

    rng = _default_rng(rng)

    if iteration == 0:
        _check_arguments(cp)

        # The production CHIME geometry (16384 x 1024, nupfreq = 16), once: the random draws
        # below are small, and this is the shape the kernel will actually run on. Costs a
        # 17 MB file and 70 MB of GPU output, the same reason test_assembled_chunk() gates
        # its own full-size draw on iteration 0.
        big = _read_chunk(make_random_chunk(full_size=True, coarse_missing=True), rng)
        _check_kernel(cp, rng, big, verbose, warp_counts=[32])
        atomic_print('    test_chime_dequantization_kernel: full-size (16384 x 1024) draw passed')

    c = _read_chunk(make_random_chunk(coarse_missing=True), rng)
    _check_kernel(cp, rng, c, verbose)
