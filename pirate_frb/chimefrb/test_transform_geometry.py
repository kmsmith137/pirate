"""Tests of the time geometry that every chimefrb transform shares: ``nt_unpadded``,
``nt_postpadding``, and ``nt_padded = nt_unpadded + nt_postpadding`` (see GpuTransform).

Dispatched from ``python -m pirate_frb test --cfrb``.

1. (U, P) AGAINST (U+P, 0), every iteration. Every leaf transform except RfiMaskExtractor
   (whose unpadded windows test_rfi_mask_extractor checks) treats all nt_padded samples of a
   block alike, and so do the two containers. So the same transform built at (U, P) and at
   (U+P, 0) is the same computation on the same arrays, and the outputs must agree bit for
   bit. This is bitwise BY CONSTRUCTION: one build, one process, the same kernels at the same
   nt_padded. What it catches is code that sizes something by nt_unpadded where nt_padded is
   meant: a word count, a scratch array, a kernel grid, a statistic's row length.

2. KEYWORD CONSTRUCTION, every iteration: every bound transform built by keyword with distinct
   U and P (and the base classes with distinct scratch_nelts and pstate_nelts), and its
   attributes read back. A pybind11 ``py::arg`` name is free text: a list whose names do not
   match the constructor's slots compiles, and a caller writing that keyword would set the wrong
   number. The python base class GpuPythonTransform is included.

3. THE CONSTRUCTORS' GEOMETRY CHECKS, at iteration 0: nt_unpadded a positive multiple of 32,
   nt_postpadding a multiple of 32 (0 accepted), no default for nt_postpadding, and a call in
   the old form without it refused rather than read with shifted meanings.
"""

import numpy as np

from . import (ExamplePythonTransform, GpuBadChannelMask, GpuIntensityClipper, GpuNestedBoxClipper,
               GpuPolynomialDetrender, GpuPythonTransform, GpuSplineDetrender, GpuStdDevClipper,
               GpuTransform, Pipeline, RfiMaskPipeline)
from ..utils import atomic_print
from .testutils import (assert_same_bits, default_rng as _default_rng, fill_masked_samples,
                        random_good_samples)
from .utils import pack_rfi_mask, unpack_rfi_mask


def _expect_raise(exc, f, *args, **kwds):
    try:
        f(*args, **kwds)
    except exc:
        return
    raise AssertionError(f'test_transform_geometry: expected {exc.__name__} from {f} with {args} {kwds}')


def random_geometry(rng):
    """(B, F, C, U, P): beams, channels of the intensity and of the mask, and a time geometry
    with P > 0 and U != P. nt_padded = U + P is a multiple of 64, so that the polynomial
    detrender's nt_chunk (a multiple of 64) can divide it, and C is a multiple of 32, so that a
    clipper can run at nfreq = C, inside an RfiMaskPipeline whose intensity has F = r*C channels.
    U < P is drawn too: the postpadding can be longer than the block."""
    B = int(rng.integers(1, 3))
    C = int(rng.choice([32, 64]))
    F = C * int(rng.choice([2, 3, 4]))
    while True:
        T = 64 * int(rng.integers(1, 9))
        U = 32 * int(rng.integers(1, T // 32))
        P = T - U
        if U != P:
            return (B, F, C, U, P)


def _random_leaves(rng, B, C, T):
    """One factory per leaf transform at nfreq = nfreq_rfi = C: each takes (U, P) and returns a
    transform with the same random parameters every time, so that the two geometries build two
    copies of one transform."""

    def divisors_64(T):
        return [d for d in range(64, T + 1, 64) if T % d == 0]

    ic_axis = str(rng.choice(['freq', 'time', 'none']))
    ic_Df = int(rng.choice([1, 2])) if (C % 64 == 0) else 1
    ic_Dt = int(rng.choice([d for d in (1, 2, 4) if T % (32 * d) == 0]))
    sd_axis = str(rng.choice(['freq', 'time']))
    poly_chunk = int(rng.choice(divisors_64(T)))
    nbins = int(rng.integers(1, 5))
    ranges = [(500.0, 520.0), (650.0 + 10.0 * rng.uniform(), 700.0)]
    (nb_Fo, nb_Fi, nb_Ti) = (int(rng.choice([8, 16, 32])), int(rng.choice([1, 4, 8])), int(rng.choice([1, 8, 32])))

    return [
        ('GpuBadChannelMask', lambda U, P: GpuBadChannelMask(B, C, C, U, P, ranges, (400.0, 800.0))),
        ('GpuIntensityClipper', lambda U, P: GpuIntensityClipper(B, C, U, P, ic_axis, 3.0, ic_Df, ic_Dt, 2, 3.0, True)),
        ('GpuStdDevClipper', lambda U, P: GpuStdDevClipper(B, C, U, P, sd_axis, 2.0, 1, 1, True)),
        ('GpuNestedBoxClipper', lambda U, P: GpuNestedBoxClipper(B, C, U, P, (nb_Fo, 32), (nb_Fi, nb_Ti), 1.0, None, None)),
        ('GpuPolynomialDetrender', lambda U, P: GpuPolynomialDetrender(B, C, C, U, P, 2, 0.01, poly_chunk)),
        ('GpuSplineDetrender', lambda U, P: GpuSplineDetrender(B, C, C, U, P, nbins, 3.0e-4)),
        ('ExamplePythonTransform', lambda U, P: ExamplePythonTransform(B, C, C, U, P, sigma=2.0)),
    ]


def _launch(cp, t, intensity, good):
    """Launch 't' on numpy inputs; returns (intensity, good) after the launch."""
    gi = cp.asarray(intensity)
    gm = cp.asarray(pack_rfi_mask(good))
    t.launch(gi, gm, scratch=None)
    cp.cuda.get_current_stream().synchronize()
    return (cp.asnumpy(gi), unpack_rfi_mask(cp.asnumpy(gm)))


def _random_data(rng, B, F, C, T):
    """Noisy intensity with a few outliers, so that the clippers clip something, junk at the
    masked samples, and a random mask at C channels."""
    intensity = (100.0 + rng.standard_normal((B, F, T))).astype(np.float32)
    intensity[rng.uniform(size=intensity.shape) < 0.01] += 30.0
    good = random_good_samples(rng, B, C, T)
    intensity = fill_masked_samples(rng, intensity, np.repeat(good, F // C, axis=1))
    return (intensity, good)


def _check_padded_against_unpadded(cp, rng, verbose):
    """Check 1 of the module docstring, on every leaf and on a production-shaped container."""

    (B, F, C, U, P) = random_geometry(rng)
    T = U + P
    tag = f'(B,F,C,U,P)=({B},{F},{C},{U},{P})'

    # The leaves, at the mask's resolution.
    (intensity, good) = _random_data(rng, B, C, C, T)
    for (name, make) in _random_leaves(rng, B, C, T):
        (t_pad, t_flat) = (make(U, P), make(T, 0))
        assert (t_pad.nt_padded, t_flat.nt_padded) == (T, T), f'{name} {tag}'
        assert t_pad.scratch_nelts == t_flat.scratch_nelts, f'{name} {tag}: scratch_nelts differs'
        for attr in ('T_ds', 'wrms_L', 'wrms_R', 'channels_per_range', 'solve_threads'):
            if hasattr(t_pad, attr):
                assert getattr(t_pad, attr) == getattr(t_flat, attr), f'{name} {tag}: {attr} differs'
        (i1, g1) = _launch(cp, t_pad, intensity, good)
        (i2, g2) = _launch(cp, t_flat, intensity, good)
        assert_same_bits(i1, i2, f'{name} {tag}: intensity at (U, P) vs (U+P, 0)')
        assert np.array_equal(g1, g2), f'{name} {tag}: mask at (U, P) vs (U+P, 0)'

    # A Pipeline holding a GpuBadChannelMask, an RfiMaskPipeline of every leaf (whose
    # downsampled intensity lives in scratch, sized by nt_padded), and a full-resolution
    # detrender: the containers' plumbing of the two numbers.
    def chain(U, P):
        inner = [make(U, P) for (_, make) in _random_leaves(np.random.default_rng(seed), B, C, T)]
        return Pipeline([GpuBadChannelMask(B, F, C, U, P, [(600.0, 610.0)], (400.0, 800.0)),
                         RfiMaskPipeline(inner, F),
                         GpuSplineDetrender(B, F, C, U, P, 2, 3.0e-4)])

    seed = int(rng.integers(0, 2**31))
    (intensity, good) = _random_data(rng, B, F, C, T)
    (p_pad, p_flat) = (chain(U, P), chain(T, 0))
    assert p_pad.scratch_nelts == p_flat.scratch_nelts, f'Pipeline {tag}: scratch_nelts differs'
    (i1, g1) = _launch(cp, p_pad, intensity, good)
    (i2, g2) = _launch(cp, p_flat, intensity, good)
    assert_same_bits(i1, i2, f'Pipeline {tag}: intensity at (U, P) vs (U+P, 0)')
    assert np.array_equal(g1, g2), f'Pipeline {tag}: mask at (U, P) vs (U+P, 0)'

    # GpuSplineDetrender derives its launch geometry from nt_padded (channels_per_range, which
    # fixes the frequency summation order, and solve_threads), and at the sizes above
    # channels_per_range sits at its floor whatever the time length. So it is compared again,
    # by construction alone, at a channel count and time length where it moves: at 16384
    # channels, CHIME's full band, it grows with every 256 samples of nt_padded.
    nfreq = int(rng.choice([1024, 4096, 16384]))
    (U2, P2) = (32 * int(rng.integers(1, 257)), 32 * int(rng.integers(1, 129)))
    (s_pad, s_flat) = (GpuSplineDetrender(1, nfreq, nfreq, U2, P2, 6, 3.0e-4),
                       GpuSplineDetrender(1, nfreq, nfreq, U2 + P2, 0, 6, 3.0e-4))
    for attr in ('channels_per_range', 'nfrange', 'solve_threads', 'scratch_nelts'):
        assert getattr(s_pad, attr) == getattr(s_flat, attr), \
            f'GpuSplineDetrender at (nfreq, U, P) = ({nfreq}, {U2}, {P2}): {attr} differs from (U+P, 0)'

    if verbose:
        atomic_print(f'    test_transform_geometry: (U, P) against (U+P, 0) at {tag}: ok')


def _check_keyword_construction(rng):
    """Check 2 of the module docstring."""

    (B, F, C, U, P) = random_geometry(rng)
    T = U + P
    want = (B, C, C, U, P, T)

    def geometry(t):
        return (t.nbeams, t.nfreq, t.nfreq_rfi, t.nt_unpadded, t.nt_postpadding, t.nt_padded)

    common = dict(nbeams=B, nfreq=C, nt_unpadded=U, nt_postpadding=P)
    made = [
        GpuTransform('Bare', nfreq_rfi=C, scratch_nelts=7, pstate_nelts=11, **common),
        GpuPythonTransform(nfreq_rfi=C, scratch_nelts=7, pstate_nelts=11, **common),
        GpuBadChannelMask(nfreq_rfi=C, mask_ranges=[(500.0, 520.0)], freq_range=(400.0, 800.0), **common),
        GpuIntensityClipper(axis='time', sigma=3.0, Df=1, Dt=1, niter=2, iter_sigma=3.0, two_pass=True, **common),
        GpuStdDevClipper(axis='freq', sigma=3.0, Df=1, Dt=1, two_pass=True, **common),
        GpuPolynomialDetrender(nfreq_rfi=C, polydeg=2, epsilon=0.01, nt_chunk=64, **common),
        GpuSplineDetrender(nfreq_rfi=C, nbins=3, epsilon=3.0e-4, **common),
        ExamplePythonTransform(nfreq_rfi=C, sigma=2.0, **common),
        GpuNestedBoxClipper(outer=(8, 32), inner=(4, 8), sigma=4.0, lags=None, memory=None, **common),
    ]
    for t in made:
        assert geometry(t) == want, f'{type(t).__name__} built by keyword: geometry {geometry(t)}, want {want}'
    assert (made[0].scratch_nelts, made[1].scratch_nelts) == (7, 7)
    assert (made[0].pstate_nelts, made[1].pstate_nelts) == (11, 11)
    assert all(t.pstate_nelts == 0 for t in made[2:]), 'every transform here keeps no state between blocks'
    assert made[5].nt_chunk == 64


def _check_constructor_args():
    """Check 3 of the module docstring, for every leaf and the base classes. Each factory takes
    (U, P) and the other arguments fixed; a bad geometry is a RuntimeError from C++, and a
    call without nt_postpadding a TypeError."""

    (B, C) = (1, 64)
    ranges = [(500.0, 520.0)]
    makers = {
        'GpuTransform': lambda *g: GpuTransform('GpuTransform', B, C, C, *g, 0, 0),
        'GpuPythonTransform': lambda *g: GpuPythonTransform(B, C, C, *g),
        'GpuBadChannelMask': lambda *g: GpuBadChannelMask(B, C, C, *g, ranges, (400.0, 800.0)),
        'GpuIntensityClipper': lambda *g: GpuIntensityClipper(B, C, *g, 'time', 3.0, 1, 1, 2, 3.0, True),
        'GpuStdDevClipper': lambda *g: GpuStdDevClipper(B, C, *g, 'time', 3.0, 1, 1, True),
        'GpuNestedBoxClipper': lambda *g: GpuNestedBoxClipper(B, C, *g, (8, 32), (4, 8), 4.0, None, None),
        'GpuPolynomialDetrender': lambda *g: GpuPolynomialDetrender(B, C, C, *g, 2, 0.01, 64),
        'GpuSplineDetrender': lambda *g: GpuSplineDetrender(B, C, C, *g, 3, 3.0e-4),
        'ExamplePythonTransform': lambda *g: ExamplePythonTransform(B, C, C, *g, 2.0),
    }

    for (name, make) in makers.items():
        for (U, P) in ((64, 0), (64, 64), (128, 64), (64, 192)):
            t = make(U, P)
            assert (t.nt_unpadded, t.nt_postpadding, t.nt_padded) == (U, P, U + P), name
        for (U, P) in ((0, 64), (-64, 128), (48, 16), (96, -32), (64, -64), (64, 16)):
            try:
                make(U, P)
            except RuntimeError as e:
                assert name in str(e), f'{name}: the message does not name the class: {e}'
                assert ('nt_unpadded' in str(e)) or ('nt_postpadding' in str(e)), f'{name}: {e}'
            else:
                raise AssertionError(f'{name} accepted (nt_unpadded, nt_postpadding) = ({U}, {P})')

    # No default for nt_postpadding: a call in the old form, with one time number, is refused
    # rather than read with every later argument shifted by one slot.
    _expect_raise(TypeError, GpuPythonTransform, B, C, C, 64)
    _expect_raise(TypeError, GpuTransform, 'Bare', B, C, C, 64, 0)
    _expect_raise(TypeError, GpuBadChannelMask, B, C, C, 64, ranges, (400.0, 800.0))
    _expect_raise(TypeError, GpuNestedBoxClipper, B, C, 64, (8, 32), (4, 8), 4.0, None, None)
    _expect_raise(TypeError, GpuPolynomialDetrender, B, C, C, 64, 2, 0.01, 64)
    _expect_raise(TypeError, GpuSplineDetrender, B, C, C, 64, 3, 3.0e-4)
    _expect_raise(TypeError, ExamplePythonTransform, B, C, C, 64)
    _expect_raise(TypeError, GpuPythonTransform, B, C, C, 64, 0, 16)    # scratch_nelts is keyword-only
    _expect_raise(TypeError, GpuPythonTransform, B, C, C, 64, 0, 16, 16)    # and pstate_nelts

    # The clippers take no nt_chunk: a call that passes one lands it in the axis slot, which
    # refuses an integer. (Note that a call with the block length in the nt_postpadding slot,
    # (B, F, T, T, axis, ...), is a valid call, which no check can refuse.)
    _expect_raise(RuntimeError, GpuStdDevClipper, B, C, 64, 0, 64, 'time', 3.0, 1, 1, True)
    _expect_raise(RuntimeError, GpuIntensityClipper, B, C, 64, 0, 64, 'time', 3.0, 1, 1, 2, 3.0, True)
    # The polynomial detrender's nt_chunk must divide the padded block.
    _expect_raise(RuntimeError, GpuPolynomialDetrender, B, C, C, 128, 64, 2, 0.01, 128)


# -------------------------------------------------------------------------------------------------


def test_transform_geometry(iteration=0, rng=None, verbose=False):
    """Every leaf transform and a production-shaped container at (U, P) against (U+P, 0),
    bitwise, and every bound transform built by keyword; on iteration 0, also the constructors'
    geometry checks."""

    try:
        import cupy as cp
    except ImportError:
        if verbose:
            atomic_print('    test_transform_geometry: cupy not available, skipped')
        return

    rng = _default_rng(rng)

    _check_padded_against_unpadded(cp, rng, verbose)
    _check_keyword_construction(rng)

    if iteration == 0:
        _check_constructor_args()
