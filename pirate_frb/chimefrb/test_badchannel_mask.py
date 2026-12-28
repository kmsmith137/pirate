"""Randomized unit tests for GpuBadChannelMask and badchannel_keep(), and the random draws
they share with misc/chimefrb/spot_checks/rfi_badchannel_mask/.

Dispatched from ``python -m pirate_frb test --cfrb``.

Three things are tested. The kernel does no arithmetic, so it is compared with
ReferenceBadChannelMask BITWISE: no tolerance, no bracket. The kernel masks channels of the RFI
mask, which can be coarser than the intensity (r = nfreq/nfreq_rfi channels of the intensity per
mask channel), so the reference runs at nfreq_rfi channels, on the mask as weights. badchannel_keep(), which turns MHz
ranges into channels, is all arithmetic but integer-valued, so it is compared EXACTLY with
keep_by_rule(), a second statement of the same rule written a different way. And the C++
port of that conversion in GpuBadChannelMask's constructor is compared EXACTLY with
badchannel_keep(), through the 'keep' array it exposes.

The kernel cases draw a keep pattern and hand it to the constructor as MHz ranges, through
ranges_for_keep() -- the inverse of the conversion, one range per masked run -- so that the
kernel is still tested on masks of every shape. Half of them draw the pattern at the
resolution of the intensity, so that a range can cover a mask channel only in part (which masks
it).

WHAT THIS FILE CANNOT ESTABLISH: that badchannel_keep() matches the old code. Both it and
keep_by_rule() come from one reading of rf_pipelines' _bind_transform(), so a misreading
would pass here. That is what misc/chimefrb/spot_checks/rfi_badchannel_mask/ is for.
"""

import numpy as np

from . import GpuBadChannelMask, ReferenceBadChannelMask
from .ReferenceBadChannelMask import FUDGE, badchannel_keep
from ..utils import atomic_print
from .testutils import (default_rng as _default_rng, assert_same_bits, fill_masked_samples,
                        random_good_samples)
from .utils import pack_rfi_mask, unpack_rfi_mask


# The production config's mask ranges, in MHz: the badchannel_mask node of
# misc/chimefrb/configs/21-03-07-low-latency-uniform-badchannel-mask-noplot.json (the spot
# check re-reads the file to confirm this copy). Every endpoint is a 16K channel edge.
PRODUCTION_MASK_RANGES = [
    (440.2099609375, 440.4052734375),
    (417.1630859375, 417.626953125),
    (418.310546875, 419.2138671875),
    (781.8115234375, 786.6943359375),
    (627.1728515625, 641.40625),
    (449.9755859375, 450.4150390625),
    (453.2470703125, 453.3203125),
    (730.078125, 755.859375),
]

# What those ranges mask in the production chain, where badchannel_mask runs at 1024 channels
# over 400-800 MHz: 129 channels, as half-open index runs, one per range. Confirmed against
# rf_pipelines::badchannel_mask by the spot check.
PRODUCTION_MASKED_RUNS_1024 = [
    (920, 922), (978, 981), (974, 978), (34, 47),
    (406, 443), (894, 897), (887, 888), (113, 179),
]

WARP_COUNTS = [4, 8, 16, 32]

# See random_range().
RANGE_KINDS = ('inside', 'aligned', 'straddle_bottom', 'straddle_top',
               'touch_bottom', 'touch_top', 'edge_inside', 'grid')


# -------------------------------------------------------------------------------------------------
#
# The kernel.


def random_geometry(rng):
    """Draw (B, F, nfreq_rfi, T), with r = F/nfreq_rfi in {1, 2, 3, 16}, and with the production
    geometry some of the time.

    The kernel has no divisibility rule of its own, so nfreq_rfi is drawn freely -- including
    values that are not multiples of 32, and nfreq_rfi = 1 -- and T is any multiple of 32 (the
    words of the mask), including 32.
    """

    if rng.uniform() < 0.1:
        return (1, 16384, 1024, 4096)

    B = int(rng.integers(1, 5))
    r = int(rng.choice([1, 2, 3, 16]))

    while True:
        nfreq_rfi = int(rng.integers(1, 32)) if (rng.uniform() < 0.2) else int(rng.integers(32, 2049))
        T = 32 * (1 if (rng.uniform() < 0.2) else int(rng.integers(1, 20)))
        if rng.uniform() < 0.3:
            nfreq_rfi = 32 * max(nfreq_rfi // 32, 1)
        if B * r * nfreq_rfi * T <= 2**21:
            return (B, r * nfreq_rfi, nfreq_rfi, T)


def random_keep(rng, F):
    """Draw a bool 'keep' array of length F, and a label for coverage.

    A mixture: all kept (launch() then returns without launching), all masked, channels
    masked independently at a random rate, and a few random contiguous runs -- the shape of
    the production mask.
    """

    x = rng.uniform()

    if x < 0.05:
        return (np.ones(F, dtype=bool), 'all kept')
    if x < 0.10:
        return (np.zeros(F, dtype=bool), 'all masked')
    if x < 0.55:
        return (rng.uniform(size=F) >= rng.uniform(), 'independent')

    keep = np.ones(F, dtype=bool)
    for _ in range(int(rng.integers(1, 9))):
        start = int(rng.integers(F))
        keep[start:start + 1 + int(rng.exponential(F/16))] = False
    return (keep, 'runs')


def ranges_for_keep(keep, freq_range):
    """MHz ranges that badchannel_keep() converts back to exactly this keep array.

    One range per masked run [a, b), spanning channel edges b and a, where edge i sits at
    fhi - i*(fhi-flo)/F. The conversion's 1e-3-channel fudge absorbs the roundoff in the edge
    positions, so the round trip is exact (asserted by every caller). An all-masked array
    becomes the band itself, the one spelling of "everything" the old code accepts; an
    all-kept one becomes no ranges at all.
    """

    keep = np.asarray(keep, dtype=bool)
    F = keep.size
    (flo, fhi) = (float(freq_range[0]), float(freq_range[1]))

    if not keep.any():
        return [(flo, fhi)]

    def edge(i):
        return fhi - i * (fhi - flo) / F

    masked = np.flatnonzero(~keep)
    ranges = []
    for run in np.split(masked, np.flatnonzero(np.diff(masked) > 1) + 1):
        if run.size > 0:
            (a, b) = (int(run[0]), int(run[-1]) + 1)
            ranges.append((edge(b), edge(a)))
    return ranges


def random_kernel_case(rng):
    """Draw one kernel test case, as a dict.

    Holds the geometry, the MHz ranges and band, the keep array at nfreq_rfi that they convert
    to, warps_per_block, and how the ranges were drawn: from a keep array at nfreq_rfi, through
    ranges_for_keep() ('mask channels', which round-trips exactly), or from one at the
    resolution of the intensity ('intensity channels', where a range can cover a mask channel
    in part). The mask itself is drawn by _check_kernel(), so that coverage can draw cases
    without allocating it.
    """

    (B, F, nfreq_rfi, T) = random_geometry(rng)
    band = random_band(rng)

    if (F > nfreq_rfi) and (rng.uniform() < 0.5):
        (keep_fine, kind) = random_keep(rng, F)
        ranges = ranges_for_keep(keep_fine, band)
        where = 'intensity channels'
    else:
        (keep, kind) = random_keep(rng, nfreq_rfi)
        ranges = ranges_for_keep(keep, band)
        where = 'mask channels'

    keep = badchannel_keep(ranges, nfreq_rfi, *band) != 0
    return dict(B=B, F=F, nfreq_rfi=nfreq_rfi, T=T, keep=keep, keep_kind=kind, ranges=ranges,
                band=band, where=where, warps=int(rng.choice(WARP_COUNTS)))


def _check_kernel(cp, rng, verbose):
    """GpuBadChannelMask against ReferenceBadChannelMask, bitwise."""

    c = random_kernel_case(rng)
    (B, F, nfreq_rfi, T) = (c['B'], c['F'], c['nfreq_rfi'], c['T'])
    r = F // nfreq_rfi

    g = GpuBadChannelMask(B, F, nfreq_rfi, T, 0, c['ranges'], c['band'], c['warps'])
    assert (g.nbeams, g.nfreq, g.nfreq_rfi, g.nt_unpadded, g.nt_postpadding, g.nt_padded, g.scratch_nelts) \
        == (B, F, nfreq_rfi, T, 0, T, 0)
    assert g.nmasked == int((~c['keep']).sum())
    assert np.array_equal(cp.asnumpy(g.keep), c['keep'].astype(np.uint8)), \
        'GpuBadChannelMask.keep differs from the conversion of its ranges at nfreq_rfi channels'

    # The intensity is checked and never touched, even where it is NaN; the scratch is unused.
    good = random_good_samples(rng, B, nfreq_rfi, T)
    intensity = fill_masked_samples(rng, rng.standard_normal(size=(B, F, T)).astype(np.float32),
                                    np.repeat(good, r, axis=1))
    i_gpu = cp.asarray(intensity)
    m_gpu = cp.asarray(pack_rfi_mask(good))
    g.launch(i_gpu, m_gpu, scratch=None)

    got = cp.asnumpy(m_gpu)
    want = pack_rfi_mask(ReferenceBadChannelMask(c['keep']).apply(good.astype(np.float32)) != 0)
    assert_same_bits(cp.asnumpy(i_gpu), intensity, 'GpuBadChannelMask modified the intensity')

    if not np.array_equal(got, want):
        (b, f, t) = np.argwhere(unpack_rfi_mask(got) != unpack_rfi_mask(want))[0]
        raise AssertionError(
            f'test_badchannel_mask: GPU and reference masks differ at (b, mask channel, t) = ({b},{f},{t}),'
            f' keep[f] = {bool(c["keep"][f])}; (B, F, nfreq_rfi, T) = {(B, F, nfreq_rfi, T)}')

    if verbose:
        atomic_print(f'    test_badchannel_mask: kernel (B,F,nfreq_rfi,T)=({B},{F},{nfreq_rfi},{T}),'
                     f' keep={c["keep_kind"]} at the {c["where"]} ({g.nmasked} masked, {len(c["ranges"])}'
                     f' range(s)), warps_per_block={c["warps"]}: ok')


# -------------------------------------------------------------------------------------------------
#
# badchannel_keep().


def random_nfreq(rng):
    x = rng.uniform()
    if x < 0.3:
        return 1024
    if x < 0.5:
        return 16384
    return int(rng.integers(1, 5001))


def random_band(rng):
    if rng.uniform() < 0.7:
        return (400.0, 800.0)
    lo = float(rng.uniform(100.0, 1000.0))
    return (lo, lo + float(rng.uniform(1.0, 1000.0)))


def random_range(rng, kind, nfreq, freq_lo_MHz, freq_hi_MHz):
    """One (lo, hi) MHz pair of the given kind. Every kind is one that badchannel_keep()
    accepts; the refused ones are tested separately.

      'inside'           in the band, anywhere from 1/100 of a channel to 1/4 of the band wide
      'aligned'          both ends on channel edges (up to roundoff), which is what FUDGE is for
      'straddle_bottom'  crosses the bottom of the band, and is clipped to it
      'straddle_top'     crosses the top of the band
      'touch_bottom'     ends exactly at the bottom: clips to zero width, masks channel nfreq-1
      'touch_top'        starts exactly at the top: clips to zero width, masks nothing
      'edge_inside'      inside, with one end exactly on a band edge
      'grid'             both ends on 16K channel edges, where the production ranges sit
    """

    (flo, fhi) = (freq_lo_MHz, freq_hi_MHz)
    bw = fhi - flo
    chan = bw / nfreq

    if kind == 'inside':
        w = float(np.exp(rng.uniform(np.log(0.01*chan), np.log(max(0.25*bw, 0.02*chan)))))
        lo = float(rng.uniform(flo, fhi - w))
        return (lo, lo + w)
    if kind == 'aligned':
        (k1, k2) = sorted(int(k) for k in rng.choice(nfreq + 1, size=2, replace=False))
        return (fhi - k2*chan, fhi - k1*chan)
    if kind == 'straddle_bottom':
        return (flo - float(rng.uniform(0.001, 0.3))*bw, flo + float(rng.uniform(0.001, 0.3))*bw)
    if kind == 'straddle_top':
        return (fhi - float(rng.uniform(0.001, 0.3))*bw, fhi + float(rng.uniform(0.001, 0.3))*bw)
    if kind == 'touch_bottom':
        return (flo - float(rng.uniform(0.001, 0.3))*bw, flo)
    if kind == 'touch_top':
        return (fhi, fhi + float(rng.uniform(0.001, 0.3))*bw)
    if kind == 'edge_inside':
        w = float(rng.uniform(0.001, 0.3))*bw
        return (flo, flo + w) if (rng.uniform() < 0.5) else (fhi - w, fhi)
    if kind == 'grid':
        g = bw / 16384
        (k1, k2) = sorted(int(k) for k in rng.choice(16385, size=2, replace=False))
        return (flo + k1*g, flo + k2*g)

    raise ValueError(f'random_range: unknown kind {kind!r}')


def random_range_case(rng, nmax=10):
    """Draw (mask_ranges, kinds, nfreq, freq_lo_MHz, freq_hi_MHz), with 0 to nmax ranges."""

    nfreq = random_nfreq(rng)
    (flo, fhi) = random_band(rng)
    kinds = [RANGE_KINDS[int(rng.integers(len(RANGE_KINDS)))]
             for _ in range(int(rng.integers(0, nmax + 1)))]
    ranges = [random_range(rng, k, nfreq, flo, fhi) for k in kinds]
    return (ranges, kinds, nfreq, flo, fhi)


def keep_by_rule(mask_ranges, nfreq, freq_lo_MHz, freq_hi_MHz, bottom_clamp=True):
    """badchannel_keep(), restated per channel: channel i is masked by a range iff

        u(lo) > i + FUDGE   and   (u(hi) + FUDGE < i + 1   or   i == nfreq - 1)

    with the range clipped to the band by max/min, and u(x) the channel coordinate of
    frequency x. A second formulation of the same rule -- per channel rather than per range,
    comparisons rather than floor() and ceil(), max/min rather than three branches -- so that
    a slip in either is caught.

    Valid only for ranges that badchannel_keep() accepts (random_range_case() draws no others),
    and only away from the roundoff boundaries that near_fudge_boundary() flags.
    'bottom_clamp=False' drops the 'i == nfreq - 1' clause, which lets coverage measure how
    often that quirk decides the answer.
    """

    (flo, fhi) = (float(freq_lo_MHz), float(freq_hi_MHz))
    scale = nfreq / (fhi - flo)
    factor = scale * fhi

    i = np.arange(nfreq, dtype=np.float64)
    last = (i == nfreq - 1) if bottom_clamp else np.zeros(nfreq, dtype=bool)
    masked = np.zeros(nfreq, dtype=bool)

    for (lo, hi) in mask_ranges:
        (lo, hi) = (max(lo, flo), min(hi, fhi))
        (u_lo, u_hi) = (factor - lo*scale, factor - hi*scale)
        masked |= (u_lo > i + FUDGE) & ((u_hi + FUDGE < i + 1) | last)

    return (~masked).astype(np.uint8)


def near_fudge_boundary(mask_ranges, nfreq, freq_lo_MHz, freq_hi_MHz, tol=1.0e-9):
    """True if some range end lands within 'tol' channels of an integer +/- FUDGE.

    There, badchannel_keep()'s floor()/ceil() and keep_by_rule()'s comparisons round
    differently, and so may the old code, which is built with -ffast-math and may evaluate
    'factor - x*scale' as a fused multiply-add. The disagreement would be roundoff, not a bug,
    so such draws are skipped -- as the clippers' tests never put an outlier at the threshold.
    It takes an end within about 1e-13 channels to matter, so 1e-9 is generous, and a draw
    this flags should essentially never happen (coverage reports the rate).
    """

    (flo, fhi) = (float(freq_lo_MHz), float(freq_hi_MHz))
    scale = nfreq / (fhi - flo)
    factor = scale * fhi

    for (lo, hi) in mask_ranges:
        (lo, hi) = (max(lo, flo), min(hi, fhi))
        for v in ((factor - hi*scale) + FUDGE, (factor - lo*scale) - FUDGE):
            if abs(v - round(v)) < tol:
                return True

    return False


def _check_keep(cp, rng, verbose):
    """badchannel_keep() against keep_by_rule(), exactly; and the C++ conversion in
    GpuBadChannelMask's constructor against badchannel_keep(), exactly."""

    (ranges, kinds, nfreq, flo, fhi) = random_range_case(rng)

    if near_fudge_boundary(ranges, nfreq, flo, fhi):
        atomic_print('    test_badchannel_mask: a range end within 1e-9 of a fudge boundary, skipped')
        return

    got = badchannel_keep(ranges, nfreq, flo, fhi)
    want = keep_by_rule(ranges, nfreq, flo, fhi)

    assert (got.dtype == np.uint8) and (got.shape == (nfreq,))
    if not np.array_equal(got, want):
        f = int(np.flatnonzero(got != want)[0])
        raise AssertionError(
            f'test_badchannel_mask: badchannel_keep() and keep_by_rule() disagree at'
            f' {int((got != want).sum())} channel(s), first at {f} (got keep={got[f]}); nfreq={nfreq},'
            f' band=({flo!r}, {fhi!r}), ranges={ranges!r}, kinds={kinds}')

    # The C++ port of the same arithmetic, read back through the 'keep' member. Exact: the
    # C++ forces the same two roundings the python does (see BadChannelMask.cu). The keep array
    # is at the resolution of the mask, which is all that matters here.
    cxx = cp.asnumpy(GpuBadChannelMask(1, nfreq, nfreq, 32, 0, ranges, (flo, fhi)).keep)
    if not np.array_equal(cxx, got):
        f = int(np.flatnonzero(cxx != got)[0])
        raise AssertionError(
            f'test_badchannel_mask: the C++ conversion and badchannel_keep() disagree at'
            f' {int((cxx != got).sum())} channel(s), first at {f} (C++ keep={cxx[f]}); nfreq={nfreq},'
            f' band=({flo!r}, {fhi!r}), ranges={ranges!r}, kinds={kinds}')

    if verbose:
        atomic_print(f'    test_badchannel_mask: badchannel_keep nfreq={nfreq},'
                     f' band=({flo:.6g}, {fhi:.6g}), {len(ranges)} range(s): ok')


# -------------------------------------------------------------------------------------------------
#
# Deterministic checks, run on iteration 0 only.


def _expect_raise(exc, f, *args, match=None, **kwargs):
    """f(*args, **kwargs) must raise 'exc', with 'match' in its message if given. ('match' is
    this helper's own keyword: every other keyword goes to f.)"""
    try:
        f(*args, **kwargs)
    except exc as e:
        if (match is not None) and (match not in str(e)):
            raise AssertionError(f'test_badchannel_mask: expected the {exc.__name__} from {f.__name__}'
                                 f' to mention {match!r}, got: {e}')
        return
    raise AssertionError(f'test_badchannel_mask: expected {exc.__name__} from {f.__name__}{args!r}')


def _check_production(cp):
    """The production mask, pinned, and the documented quirks, as named cases."""

    expected = np.ones(1024, dtype=np.uint8)
    for (a, b) in PRODUCTION_MASKED_RUNS_1024:
        expected[a:b] = 0

    keep = badchannel_keep(PRODUCTION_MASK_RANGES, 1024, 400.0, 800.0)
    assert np.array_equal(keep, expected), 'the production mask at 1024 channels has changed'
    assert int((keep == 0).sum()) == 129

    g = GpuBadChannelMask(1, 16384, 1024, 64, 0, PRODUCTION_MASK_RANGES, (400.0, 800.0))
    assert (g.nfreq, g.nfreq_rfi, g.nmasked) == (16384, 1024, 129)
    assert np.array_equal(cp.asnumpy(g.keep), expected), 'the C++ conversion of the production mask differs'
    assert g.mask_ranges == [tuple(r) for r in PRODUCTION_MASK_RANGES]
    assert g.freq_range == (400.0, 800.0)

    # The production chain: 16384 channels of intensity and 1024 of the mask, which is masked
    # in exactly those 129 channels.
    m = cp.full((1, 1024, 2), 0xffffffff, dtype=cp.uint32)
    g.launch(cp.zeros((1, 16384, 64), dtype=cp.float32), m, scratch=None)
    good = np.ones((1, 1024, 64), dtype=bool)
    good[:, expected == 0] = False
    assert np.array_equal(cp.asnumpy(m), pack_rfi_mask(good)), 'the production bad-channel mask has changed'

    def masked(ranges):
        return list(np.flatnonzero(badchannel_keep(ranges, 1024, 400.0, 800.0) == 0))

    assert masked([(390.0, 400.0)]) == [1023], 'a range ending at the bottom of the band'
    assert masked([(800.0, 810.0)]) == [], 'a range starting at the top of the band'
    assert masked([(400.0, 800.0)]) == list(range(1024)), 'the whole band, written as "inside"'
    assert masked([(800.0 - 7*400.0/1024, 800.0)]) == list(range(7)), 'a channel-aligned range'


def _check_raises():
    """The inputs the old code refuses, plus the two it does not check."""

    for ranges in ([(500.0, 500.0)], [(501.0, 500.0)], [(300.0, 350.0)], [(850.0, 900.0)],
                   [(390.0, 810.0)], [(410.0, 420.0), (300.0, 350.0)], [(410.0,)]):
        _expect_raise(ValueError, badchannel_keep, ranges, 1024, 400.0, 800.0)

    _expect_raise(ValueError, badchannel_keep, [], 0, 400.0, 800.0)
    _expect_raise(ValueError, badchannel_keep, [], 1024, 800.0, 400.0)

    # The C++ conversion refuses the same inputs (a C++ exception arrives as RuntimeError);
    # a malformed range is caught by the python __init__ first.
    for ranges in ([(500.0, 500.0)], [(501.0, 500.0)], [(300.0, 350.0)], [(850.0, 900.0)],
                   [(390.0, 810.0)], [(410.0, 420.0), (300.0, 350.0)]):
        _expect_raise(RuntimeError, GpuBadChannelMask, 1, 1024, 1024, 64, 0, ranges, (400.0, 800.0))
    _expect_raise(RuntimeError, GpuBadChannelMask, 1, 1024, 1024, 64, 0, [], (800.0, 400.0))
    _expect_raise(ValueError, GpuBadChannelMask, 1, 1024, 1024, 64, 0, [(410.0,)], (400.0, 800.0))


def _check_arguments(cp):
    """Geometry and launch() argument checks: at 8 mask channels over 400-800 MHz, (500, 510)
    masks channel 5 and nothing else."""

    ranges = [(500.0, 510.0)]
    band = (400.0, 800.0)

    _expect_raise(RuntimeError, GpuBadChannelMask, 0, 16, 8, 32, 0, ranges, band)      # nbeams
    _expect_raise(RuntimeError, GpuBadChannelMask, 1, 0, 8, 32, 0, ranges, band)       # nfreq
    _expect_raise(RuntimeError, GpuBadChannelMask, 1, 16, 0, 32, 0, ranges, band)      # nfreq_rfi
    _expect_raise(RuntimeError, GpuBadChannelMask, 1, 12, 8, 32, 0, ranges, band)      # nfreq_rfi does not divide nfreq
    _expect_raise(RuntimeError, GpuBadChannelMask, 1, 16, 8, 0, 0, ranges, band)       # nt_unpadded
    _expect_raise(RuntimeError, GpuBadChannelMask, 1, 16, 8, 48, 0, ranges, band)      # nt_unpadded not a multiple of 32
    _expect_raise(RuntimeError, GpuBadChannelMask, 1, 16, 8, 32, -32, ranges, band)    # nt_postpadding < 0
    _expect_raise(RuntimeError, GpuBadChannelMask, 1, 16, 8, 32, 16, ranges, band)     # nt_postpadding not a multiple of 32
    _expect_raise(RuntimeError, GpuBadChannelMask, 1, 16, 8, 32, 0, ranges, band, 5)   # warps_per_block

    g = GpuBadChannelMask(2, 16, 8, 64, 0, ranges, band)
    assert g.nmasked == 1 and np.array_equal(cp.asnumpy(g.keep), [1, 1, 1, 1, 1, 0, 1, 1])

    i = cp.zeros((2, 16, 64), dtype=cp.float32)
    m = cp.zeros((2, 8, 2), dtype=cp.uint32)
    # Everything after rfi_mask is keyword-only: a positional scratch is a TypeError.
    _expect_raise(TypeError, g.launch, i, m, None, match='positional')
    s = dict(scratch=None)
    _expect_raise(RuntimeError, g.launch, i, cp.zeros((2, 9, 2), dtype=cp.uint32), **s)     # wrong nfreq_rfi
    _expect_raise(RuntimeError, g.launch, i, cp.zeros((2, 8, 3), dtype=cp.uint32), **s)     # wrong nt_padded/32
    _expect_raise(RuntimeError, g.launch, i, cp.zeros((16, 2), dtype=cp.uint32), **s)       # 2-d
    _expect_raise(RuntimeError, g.launch, i, cp.zeros((2, 8, 4), dtype=cp.uint32)[:, :, ::2], **s)
    _expect_raise(RuntimeError, g.launch, cp.zeros((3, 16, 64), dtype=cp.float32), m, **s)  # wrong nbeams
    _expect_raise(RuntimeError, g.launch, i, cp.asnumpy(m), **s)                            # host
    _expect_raise(TypeError, g.launch, i, cp.zeros((2, 8, 64), dtype=cp.float32), **s,      # float32 weights
                  match='expects dtype uint32')
    _expect_raise(RuntimeError, g.launch, i, i.ravel()[:m.size].view(cp.uint32).reshape(m.shape), **s)   # overlap
    _expect_raise(RuntimeError, g.launch, i, m, **s, bonsai_varest=cp.zeros((2, 3, 16), dtype=cp.float32),
                  match="'bonsai_varest' must be empty")                                         # not a user of bonsai_varest
    g.launch(i, m, scratch=cp.empty(0, dtype=cp.float32))                                   # empty scratch is fine
    g.launch(i, m, scratch=None)


# -------------------------------------------------------------------------------------------------


def test_badchannel_mask(iteration=0, rng=None, verbose=False):
    """One randomized kernel comparison and one randomized badchannel_keep() comparison; on
    iteration 0, also the production mask, the refused inputs and the argument checks."""

    try:
        import cupy as cp
    except ImportError:
        if verbose:
            atomic_print('    test_badchannel_mask: cupy not available, skipped')
        return

    rng = _default_rng(rng)

    _check_kernel(cp, rng, verbose)
    _check_keep(cp, rng, verbose)

    if iteration == 0:
        _check_production(cp)
        _check_raises()
        _check_arguments(cp)
