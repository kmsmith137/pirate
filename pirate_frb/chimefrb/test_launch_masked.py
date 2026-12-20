"""INTERIM: randomized tests of GpuTransform.launch_masked(), which takes a bit-packed RFI mask,
against launch(), which takes float32 weights.

Dispatched from ``python -m pirate_frb test --cfrb``.

For any mask, launch_masked() must give exactly the mask that launch() gives on the
corresponding {0,1} weights, with no tolerance, and must leave the intensity alone. The masked
samples hold NaN, infinities and large numbers in launch_masked()'s input, and ordinary values in
launch()'s, which multiplies them by zero.

The configurations, shapes and intensities come from the generators of each transform's own test,
which inject outliers, so that the clippers have something to clip.
"""

import numpy as np

from . import GpuBadChannelMask, GpuIntensityClipper, GpuPolynomialDetrender, GpuStdDevClipper, ReferenceBadChannelMask
from . import test_badchannel_mask as bct
from . import test_intensity_clipper as ict
from . import test_std_dev_clipper as sdt
from ..utils import atomic_print
from .testutils import default_rng as _default_rng, assert_same_bits, fill_masked_samples, random_good_samples
from .utils import pack_rfi_mask, unpack_rfi_mask


WARP_COUNTS = [4, 8, 16, 32]


def random_good(rng, in_w):
    """A bool mask for a test of a clipper (True = good), from the weights that the clipper's own
    generator made. One third of the time these are used as they are, since they have the
    clipper's special cases (for example, a beam with only one good row). One third of the time
    the mask is from random_good_samples(), and one third of the time it is both."""

    u = rng.uniform()
    good = (in_w > 0) if (u < 2/3) else np.ones(in_w.shape, dtype=bool)
    return (good & random_good_samples(rng, *in_w.shape)) if (u > 1/3) else good


def launch_masked(cp, t, in_i, good):
    """Runs t.launch_masked() on numpy inputs, where 'good' is a bool array of shape
    (nbeams, nfreq_rfi, ntime). Returns the new mask, uint32. Checks that the intensity does not
    change, and that nothing is written outside the mask and the scratch array."""

    mask = pack_rfi_mask(good)
    (B, nfreq_rfi, nw) = mask.shape
    fence = 0xa5a5a5a5

    # One extra beam on each side of the mask, and 32 extra elements on each side of the scratch.
    # The scratch starts as NaN, so that a read before the first write shows up.
    big_mask = cp.full((B+2, nfreq_rfi, nw), fence, dtype=cp.uint32)
    big_mask[1:-1] = cp.asarray(mask)
    nscr = t.masked_scratch_nelts(nfreq_rfi)
    big_scratch = cp.full(nscr + 64, cp.nan, dtype=cp.float32)
    g_i = cp.asarray(in_i)

    t.launch_masked(g_i, big_mask[1:-1], big_scratch[32:32+nscr])

    assert_same_bits(cp.asnumpy(g_i), in_i, f'{t}: intensity after launch_masked()')
    assert bool((big_mask[0] == fence).all() & (big_mask[-1] == fence).all()), f'{t}: wrote outside the mask'
    assert bool(cp.isnan(big_scratch[:32]).all() & cp.isnan(big_scratch[-32:]).all()), f'{t}: wrote outside the scratch'
    return cp.asnumpy(big_mask[1:-1])


def launch_float(cp, t, in_i, good):
    """Runs t.launch() on {0,1} weights. Returns the mask of nonzero weights, uint32."""

    g_w = cp.asarray(good.astype(np.float32))
    t.launch(cp.asarray(in_i), g_w, None)
    w = cp.asnumpy(g_w)
    assert np.all((w == 0) | (w == 1))
    return pack_rfi_mask(w != 0)


def assert_same_mask(got, want, what):
    if not np.array_equal(got, want):
        (g, w) = (unpack_rfi_mask(got), unpack_rfi_mask(want))
        (b, f, t) = (int(x) for x in np.argwhere(g != w)[0])
        raise AssertionError(f'{what}: {int((g != w).sum())} of {g.size} mask samples differ, first at'
                             f' (beam, channel, time) = ({b}, {f}, {t}): got {g[b,f,t]}, want {w[b,f,t]}')


def compare_clipper(cp, rng, make, in_i, good, tag):
    """launch_masked() against launch(), at every warps_per_block. 'make' constructs the clipper,
    given warps_per_block. Returns the number of samples that the clipper masks."""

    want = launch_float(cp, make(16), in_i, good)
    junk = fill_masked_samples(rng, in_i, good)

    for W in WARP_COUNTS:
        got = launch_masked(cp, make(W), junk, good)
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
        assert_same_mask(launch_masked(cp, t, junk, good), want, f'{tag} warps_per_block={W}')
        if r == 1:
            assert_same_mask(launch_float(cp, t, in_i, good), want, f'launch(): {tag} warps_per_block={W}')

    if verbose:
        atomic_print(f'    test_launch_masked: GpuBadChannelMask({B=}, {F=}, {T=}), {nfreq_rfi=}:'
                     f' {int((~ref.keep).sum())} mask channels masked')


def _check_production_badchannel_mask(cp):
    """The production ranges give the production mask, at 1024 mask channels and 16384 intensity
    channels."""

    t = GpuBadChannelMask(1, 16384, 32, bct.PRODUCTION_MASK_RANGES, (400.0, 800.0))
    good = np.ones((1, 1024, 32), dtype=bool)
    got = launch_masked(cp, t, np.zeros((1, 16384, 32), dtype=np.float32), good)
    for (a, b) in bct.PRODUCTION_MASKED_RUNS_1024:
        good[:, a:b] = False
    assert_same_mask(got, pack_rfi_mask(good), 'the production bad-channel mask')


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
    expect('a transform that does not implement it', lambda: GpuPolynomialDetrender(B, F, T, 4, 0.01, T).launch_masked(
        i, m, None))


def test_launch_masked(iteration=0, rng=None, verbose=False):
    import cupy as cp

    rng = _default_rng(rng)

    if iteration == 0:
        _check_arguments(cp)
        _check_production_badchannel_mask(cp)

    _check_intensity_clipper(cp, rng, verbose)
    _check_std_dev_clipper(cp, rng, verbose)
    _check_badchannel_mask(cp, rng, verbose)
