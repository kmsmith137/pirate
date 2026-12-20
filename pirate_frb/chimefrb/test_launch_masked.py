"""INTERIM: randomized tests of GpuTransform.launch_masked(), which takes a bit-packed RFI mask,
against launch(), which takes float32 weights.

Dispatched from ``python -m pirate_frb test --cfrb``.

For any mask, launch_masked() must give exactly the mask that launch() gives on the
corresponding {0,1} weights, with no tolerance. If the mask is coarser in frequency than the
intensity, then the weights are the mask repeated over the channels that share a mask channel.

The clippers and the bad-channel mask must leave the intensity alone. The detrenders must give the
same intensity as launch(), bit for bit, at every sample, since both versions subtract the fit from
masked samples too. Then the masked samples are replaced by NaN, infinities and large numbers, and
launch_masked() must give the same mask, and the same intensity at the good samples.

The configurations, shapes and intensities come from the generators of each transform's own test,
which inject outliers, so that the clippers have something to clip.
"""

import numpy as np

from . import (ExamplePythonTransform, GpuBadChannelMask, GpuIntensityClipper, GpuPolynomialDetrender,
               GpuSplineDetrender, GpuStdDevClipper, ReferenceBadChannelMask, ReferencePolynomialDetrender)
from . import test_badchannel_mask as bct
from . import test_intensity_clipper as ict
from . import test_polynomial_detrender as pdt
from . import test_spline_detrender as spt
from . import test_std_dev_clipper as sdt
from ..utils import atomic_print, random_nfreq
from .testutils import (default_rng as _default_rng, assert_same_bits, draw_within_budget, fill_masked_samples,
                        random_good_samples)
from .utils import pack_rfi_mask, unpack_rfi_mask


WARP_COUNTS = [4, 8, 16, 32]


def random_good(rng, in_w):
    """A bool mask for a test of a transform (True = good), from the weights that the transform's
    own generator made. One third of the time these are used as they are, since they have the
    transform's special cases (for example, a beam with only one good row). One third of the time
    the mask is from random_good_samples(), and one third of the time it is both."""

    u = rng.uniform()
    good = (in_w > 0) if (u < 2/3) else np.ones(in_w.shape, dtype=bool)
    return (good & random_good_samples(rng, *in_w.shape)) if (u > 1/3) else good


def launch_masked(cp, t, in_i, good):
    """Runs t.launch_masked() on numpy inputs, where 'good' is a bool array of shape
    (nbeams, nfreq_rfi, ntime). Returns (intensity, mask) after the launch, float32 and uint32.
    Checks that nothing is written outside the three arrays."""

    mask = pack_rfi_mask(good)
    (B, nfreq_rfi, nw) = mask.shape
    fence = 0xa5a5a5a5

    # One extra beam on each side of the mask and the intensity, and 32 extra elements on each
    # side of the scratch. Except for the mask these are NaN, and so is the scratch itself, so
    # that a wrong read shows up.
    big_mask = cp.full((B+2, nfreq_rfi, nw), fence, dtype=cp.uint32)
    big_mask[1:-1] = cp.asarray(mask)
    big_i = cp.full((B+2,) + in_i.shape[1:], cp.nan, dtype=cp.float32)
    big_i[1:-1] = cp.asarray(in_i)
    nscr = t.masked_scratch_nelts(nfreq_rfi)
    big_scratch = cp.full(nscr + 64, cp.nan, dtype=cp.float32)

    t.launch_masked(big_i[1:-1], big_mask[1:-1], big_scratch[32:32+nscr])

    for (name, x, ok) in [('mask', big_mask, lambda e: e == fence), ('intensity', big_i, cp.isnan)]:
        assert bool(ok(x[0]).all() & ok(x[-1]).all()), f'{t}: wrote outside the {name}'
    assert bool(cp.isnan(big_scratch[:32]).all() & cp.isnan(big_scratch[-32:]).all()), f'{t}: wrote outside the scratch'
    return (cp.asnumpy(big_i[1:-1]), cp.asnumpy(big_mask[1:-1]))


def launch_masked_readonly(cp, t, in_i, good):
    """launch_masked(), for a transform which must not change the intensity. Returns the mask."""

    (out_i, mask) = launch_masked(cp, t, in_i, good)
    assert_same_bits(out_i, in_i, f'{t}: intensity after launch_masked()')
    return mask


def launch_float(cp, t, in_i, good):
    """Runs t.launch() on {0,1} weights, with 'good' as in launch_masked(). Returns
    (intensity, mask) after the launch, where the mask has the nonzero weights, uint32."""

    r = in_i.shape[1] // good.shape[1]
    (g_i, g_w) = (cp.asarray(in_i), cp.asarray(np.repeat(good, r, axis=1).astype(np.float32)))
    t.launch(g_i, g_w, None)

    w = cp.asnumpy(g_w)
    assert np.all((w == 0) | (w == 1))
    assert np.array_equal(w, np.repeat(w[:, ::r], r, axis=1)), f'{t}: channels with the same weights were masked differently'
    return (cp.asnumpy(g_i), pack_rfi_mask(w[:, ::r] != 0))


def assert_same_mask(got, want, what):
    if not np.array_equal(got, want):
        (g, w) = (unpack_rfi_mask(got), unpack_rfi_mask(want))
        (b, f, t) = (int(x) for x in np.argwhere(g != w)[0])
        raise AssertionError(f'{what}: {int((g != w).sum())} of {g.size} mask samples differ, first at'
                             f' (beam, channel, time) = ({b}, {f}, {t}): got {g[b,f,t]}, want {w[b,f,t]}')


def compare_clipper(cp, rng, make, in_i, good, tag):
    """launch_masked() against launch(), at every warps_per_block. 'make' constructs the clipper,
    given warps_per_block. Returns the number of samples that the clipper masks."""

    (_, want) = launch_float(cp, make(16), in_i, good)
    junk = fill_masked_samples(rng, in_i, good)

    for W in WARP_COUNTS:
        got = launch_masked_readonly(cp, make(W), junk, good)
        assert_same_mask(got, want, f'{tag} warps_per_block={W}')

    return int(good.sum()) - int(np.bitwise_count(want).sum())


def _check_intensity_clipper(cp, rng, verbose):
    (axis, Df, Dt, niter, sigma, iter_sigma, two_pass, _) = ict.random_config(rng)
    (B, F, T) = ict.random_geometry(rng, axis, Df, Dt)
    (in_i, in_w) = ict.random_arrays(rng, B, F, T)
    good = random_good(rng, in_w)

    tag = (f'GpuIntensityClipper({B=}, {F=}, {T=}, axis={axis}, {Df=}, {Dt=}, {niter=}, sigma={sigma:.2f},'
           f' iter_sigma={iter_sigma:.2f}, {two_pass=})')
    nclip = compare_clipper(
        cp, rng, lambda W: GpuIntensityClipper(B, F, T, T, axis, sigma, Df, Dt, niter, iter_sigma, two_pass, W),
        in_i, good, tag)

    if verbose:
        atomic_print(f'    test_launch_masked: {tag}: {nclip} of {int(good.sum())} good samples clipped')


def _check_std_dev_clipper(cp, rng, verbose):
    (axis, Df, Dt, sigma, two_pass, _) = sdt.random_config(rng)
    (B, F, T) = sdt.random_geometry(rng, axis, Df, Dt)
    (in_i, in_w) = sdt.random_arrays(rng, B, F, T, axis, Df, Dt)
    good = random_good(rng, in_w)

    tag = f'GpuStdDevClipper({B=}, {F=}, {T=}, axis={axis}, {Df=}, {Dt=}, sigma={sigma:.2f}, {two_pass=})'
    nclip = compare_clipper(
        cp, rng, lambda W: GpuStdDevClipper(B, F, T, T, axis, sigma, Df, Dt, two_pass, W),
        in_i, good, tag)

    if verbose:
        atomic_print(f'    test_launch_masked: {tag}: {nclip} of {int(good.sum())} good samples clipped')


def _check_badchannel_mask(cp, rng, verbose):
    """GpuBadChannelMask, with r = nfreq/nfreq_rfi in {1, 2, 3, 16}: against the numpy reference
    at nfreq_rfi channels, and at r = 1 also against launch()."""

    r = int(rng.choice([1, 2, 3, 16]))
    B = int(rng.integers(1, 4))
    nfreq_rfi = int(rng.integers(1, 200))
    F = r * nfreq_rfi
    T = 32 * int(rng.integers(1, 80))        # the kernel loops over 32 words at a time
    band = bct.random_band(rng)

    # Half of the time, the ranges are an arbitrary mask of the fine channels. Otherwise they are
    # arbitrary frequency ranges. In either case a range can cover only part of a mask channel.
    if rng.uniform() < 0.5:
        ranges = bct.ranges_for_keep(bct.random_keep(rng, F)[0], band)
    else:
        kinds = rng.choice(bct.RANGE_KINDS, size=int(rng.integers(0, 6)))
        ranges = [bct.random_range(rng, k, F, *band) for k in kinds]

    in_i = rng.standard_normal(size=(B, F, T)).astype(np.float32)
    good = random_good_samples(rng, B, nfreq_rfi, T)
    junk = fill_masked_samples(rng, in_i, np.repeat(good, r, axis=1))

    ref = ReferenceBadChannelMask.from_mask_ranges(ranges, nfreq_rfi, *band)
    want = pack_rfi_mask(ref.apply(good))
    tag = f'GpuBadChannelMask({B=}, {F=}, {T=}, {band=}, {ranges=}), {nfreq_rfi=}'

    for W in WARP_COUNTS:
        t = GpuBadChannelMask(B, F, T, ranges, band, W)
        assert_same_mask(launch_masked_readonly(cp, t, junk, good), want, f'{tag} warps_per_block={W}')
        if r == 1:
            assert_same_mask(launch_float(cp, t, in_i, good)[1], want, f'launch(): {tag} warps_per_block={W}')

    if verbose:
        atomic_print(f'    test_launch_masked: GpuBadChannelMask({B=}, {F=}, {T=}), {nfreq_rfi=}:'
                     f' {int((~ref.keep).sum())} mask channels masked')


def _check_production_badchannel_mask(cp):
    """The production ranges give the production mask, at 1024 mask channels and 16384 intensity
    channels."""

    t = GpuBadChannelMask(1, 16384, 32, bct.PRODUCTION_MASK_RANGES, (400.0, 800.0))
    good = np.ones((1, 1024, 32), dtype=bool)
    got = launch_masked_readonly(cp, t, np.zeros((1, 16384, 32), dtype=np.float32), good)
    for (a, b) in bct.PRODUCTION_MASKED_RUNS_1024:
        good[:, a:b] = False
    assert_same_mask(got, pack_rfi_mask(good), 'the production bad-channel mask')


def compare_detrender(cp, rng, transforms, in_i, good, tag):
    """launch_masked() against launch(), for detrenders that should all give the same result (the
    same parameters, but different warps_per_block). Returns the mask after the launch."""

    (want_i, want_m) = launch_float(cp, transforms[0], in_i, good)
    fine_good = np.repeat(good, in_i.shape[1] // good.shape[1], axis=1)
    junk = fill_masked_samples(rng, in_i, fine_good)

    for (k, t) in enumerate(transforms):
        what = f'{type(t).__name__}({tag}), instance {k}'
        (got_i, got_m) = launch_masked(cp, t, in_i, good)
        assert_same_mask(got_m, want_m, what)
        assert_same_bits(got_i, want_i, f'{what}: intensity')

        (got_i, got_m) = launch_masked(cp, t, junk, good)
        assert_same_mask(got_m, want_m, f'{what}, junk at the masked samples')
        assert_same_bits(np.where(fine_good, got_i, np.float32(0)), np.where(fine_good, want_i, np.float32(0)),
                         f'{what}, junk at the masked samples: intensity at the good samples')

    return want_m


def _check_polynomial_detrender(cp, rng, verbose):
    """GpuPolynomialDetrender, with r = nfreq/nfreq_rfi in {1, 2, 3, 16}.

    Half of the time, epsilon is the smallest pivot of one of the rows, computed in float64. Then
    the decision whether to fit this row depends on the float32 roundoff, so it only agrees if the
    two versions do the same arithmetic."""

    r = int(rng.choice([1, 2, 3, 16]))
    (polydeg, epsilon, nt_chunk, kind, _) = pdt.random_config(rng)
    (B, nfreq_rfi, nchunk) = pdt.random_geometry(rng)
    F = r * nfreq_rfi
    T = nchunk * nt_chunk

    ref = ReferencePolynomialDetrender(polydeg, epsilon, nt_chunk)
    good = random_good(rng, pdt.random_weights(rng, ref, (B, nfreq_rfi, T), kind))
    in_i = pdt.random_intensity(rng, ref, (B, F, T), pdt.random_noise_level(rng))

    pivots = ref.gate_pivots(good.astype(np.float32)).min(axis=-1)
    pivots = pivots[(pivots > 1.0e-4) & (pivots < 0.9)]
    at_threshold = (rng.uniform() < 0.5) and (len(pivots) > 0)
    if at_threshold:
        epsilon = float(rng.choice(pivots))

    tag = f'{B=}, {F=}, {nfreq_rfi=}, {T=}, {polydeg=}, {epsilon=}, {nt_chunk=}'
    ts = [GpuPolynomialDetrender(B, F, T, polydeg, epsilon, nt_chunk, W) for W in pdt.WARP_COUNTS]
    mask = compare_detrender(cp, rng, ts, in_i, good, tag)

    had_data = good.reshape(B, nfreq_rfi, nchunk, nt_chunk).any(axis=-1)
    has_data = unpack_rfi_mask(mask).reshape(B, nfreq_rfi, nchunk, nt_chunk).any(axis=-1)
    if verbose:
        atomic_print(f'    test_launch_masked: GpuPolynomialDetrender({tag}), {at_threshold=}:'
                     f' {int((had_data & ~has_data).sum())} of {int(had_data.sum())} rows masked')
    return (at_threshold, int(had_data.sum()), int(has_data.sum()))


def _check_spline_detrender(cp, rng, verbose):
    """GpuSplineDetrender, with r = nfreq/nfreq_rfi in {1, 2, 3, 16}. The chunk can be longer than
    the 256 samples that one block of its kernels handles."""

    if rng.uniform() < 0.3:
        (F, nbins, epsilon, _) = spt.PRODUCTION_CONFIGS[rng.integers(len(spt.PRODUCTION_CONFIGS))]
        r = F // 1024
    else:
        r = int(rng.choice([1, 2, 3, 16]))
        nbins = int(rng.integers(1, 9))
        F = r * random_nfreq(rng, 16384//r, lo=(max(nbins, 8) + r-1)//r)
        epsilon = float(10.0 ** rng.uniform(-6.0, -2.0))

    nfreq_rfi = F // r
    (B, T) = draw_within_budget(rng, [(b, t) for b in (1, 2, 3) for t in (32, 96, 256, 320, 1024)],
                                lambda bt: F * bt[0] * bt[1], spt.COST_BUDGET)

    good = random_good(rng, spt.random_weights(rng, B, nfreq_rfi, min(nbins, nfreq_rfi), T))
    in_i = spt.random_intensity(rng, B, F, nbins, T)
    tag = f'{B=}, {F=}, {nfreq_rfi=}, {T=}, {nbins=}, {epsilon=}'
    mask = compare_detrender(cp, rng, [GpuSplineDetrender(B, F, T, nbins, epsilon)], in_i, good, tag)
    assert_same_mask(mask, pack_rfi_mask(good), f'{tag}: the mask must not change')

    if verbose:
        atomic_print(f'    test_launch_masked: GpuSplineDetrender({tag}): {good.mean():.3f} of the samples are good')


def _check_arguments(cp):
    """Argument errors of launch_masked()."""

    def expect(what, f, exc=RuntimeError):
        try:
            f()
        except exc:
            return
        raise AssertionError(f'launch_masked(): expected {exc.__name__}: {what}')

    (B, F, T) = (2, 64, 64)
    ic = GpuIntensityClipper(B, F, T, T, 'freq', 5.0, 1, 1, 1, 5.0, True)
    i = cp.zeros((B, F, T), dtype=cp.float32)
    m = cp.zeros((B, F, T//32), dtype=cp.uint32)
    s = cp.zeros(ic.masked_scratch_nelts(F), dtype=cp.float32)

    ic.launch_masked(i, m, s)      # these arguments are fine
    ic.launch_masked(i, m, None)

    for (what, shape) in [('beams', (B+1, F, T//32)), ('words', (B, F, T//32 + 1)), ('axes', (B*F, T//32)),
                          ('channels, not a divisor of nfreq', (B, 48, T//32)),
                          ('channels, zero', (B, 0, T//32)),
                          ('channels, and a clipper needs nfreq', (B, F//2, T//32))]:
        expect(f'mask with the wrong number of {what}',
               lambda: ic.launch_masked(i, cp.zeros(shape, dtype=cp.uint32), s))

    expect('float32 weights', lambda: ic.launch_masked(i, i, s), TypeError)
    expect('mask not contiguous', lambda: ic.launch_masked(i, cp.zeros((B, 2*F, T//32), dtype=cp.uint32)[:, ::2], s))
    expect('mask on the host', lambda: ic.launch_masked(i, cp.asnumpy(m), s))
    expect('intensity with the wrong shape', lambda: ic.launch_masked(i[:1], m, s))
    expect('mask overlaps the intensity', lambda: ic.launch_masked(
        i, i.ravel()[F*T:F*T + m.size].view(cp.uint32).reshape(m.shape), s))
    expect('scratch too small', lambda: ic.launch_masked(i, m, s[:-1]))
    expect('scratch overlaps the intensity', lambda: ic.launch_masked(
        s[-i.size:].reshape(i.shape), m, s))
    big = cp.zeros(s.size, dtype=cp.float32)
    expect('scratch overlaps the mask', lambda: ic.launch_masked(
        i, big[-m.size:].view(cp.uint32).reshape(m.shape), big))

    bcm = GpuBadChannelMask(1, 8, 48, [(500.0, 510.0)], (400.0, 800.0))
    expect('ntime not a multiple of 32', lambda: bcm.launch_masked(
        cp.zeros((1, 8, 48), dtype=cp.float32), cp.zeros((1, 8, 1), dtype=cp.uint32), None))
    expect('a transform that does not implement it', lambda: ExamplePythonTransform(B, F, T).launch_masked(i, m, None))


def test_launch_masked(iteration=0, rng=None, verbose=False):
    import cupy as cp

    rng = _default_rng(rng)

    if iteration == 0:
        _check_arguments(cp)
        _check_production_badchannel_mask(cp)

    _check_intensity_clipper(cp, rng, verbose)
    _check_std_dev_clipper(cp, rng, verbose)
    _check_badchannel_mask(cp, rng, verbose)
    _check_polynomial_detrender(cp, rng, verbose)
    _check_spline_detrender(cp, rng, verbose)
