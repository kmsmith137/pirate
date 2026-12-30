"""Tests of the time geometry that every chimefrb transform shares.

The geometry is ``nt_unpadded``, ``nt_postpadding``, and
``nt_padded = nt_unpadded + nt_postpadding`` (see GpuTransform).

Dispatched from ``python -m pirate_frb test --cfrb``.

1. (U, P) AGAINST (U+P, 0), every iteration. Every leaf transform except RfiMaskExtractor
   (which copies the unpadded part, see test_rfi_mask_extractor) treats all nt_padded samples of a
   block alike, and so do the two containers. So the same transform built at (U, P) and at
   (U+P, 0) is the same computation on the same arrays, and the outputs must agree bit for
   bit. This is bitwise BY CONSTRUCTION: one build, one process, the same kernels at the same
   nt_padded. What it catches is code that sizes something by nt_unpadded where nt_padded is
   meant: a word count, a scratch array, a kernel grid, a statistic's row length.

2. KEYWORD CONSTRUCTION, every iteration: every bound transform built by keyword, from GpuTransformParams
   with distinct U and P, and its
   attributes read back. A pybind11 ``py::arg`` name is free text: a list whose names do not
   match the constructor's slots compiles, and a caller writing that keyword would set the wrong
   number. The python base class GpuPythonTransform is included.

3. THE CONSTRUCTORS' GEOMETRY CHECKS, at iteration 0: nt_unpadded a positive multiple of 32,
   nt_postpadding a multiple of 32 (0 accepted), and no default for nt_postpadding. The clippers
   refuse a mask that is coarser than the intensity.
"""

import numpy as np

from . import (ExamplePythonTransform, GpuBadChannelMask, GpuIntensityClipper, GpuNestedBoxClipper,
               GpuPolynomialDetrender, GpuPythonTransform, GpuSplineDetrender, GpuStdDevClipper,
               GpuTransform, GpuTransformParams, Pipeline, PipelineContext, RfiMaskPipeline)
from ..utils import atomic_print
from .testutils import (assert_same_bits, default_rng as _default_rng, fill_masked_samples,
                        make_context, make_params, random_good_samples)
from .utils import pack_rfi_mask, unpack_rfi_mask


def _expect_raise(exc, f, *args, **kwds):
    try:
        f(*args, **kwds)
    except exc:
        return
    raise AssertionError(f'test_transform_geometry: expected {exc.__name__} from {f} with {args} {kwds}')


def random_geometry(rng):
    """A random (B, F, C, U, P), with P > 0 and U != P.

    These are beams, channels of the intensity and of the mask, and a time geometry. nt_padded = U + P is
    a multiple of 64, so that the polynomial detrender's nt_chunk (a multiple of 64) can divide it, and
    C is a multiple of 32, so that a clipper can run at nfreq = C, inside an RfiMaskPipeline whose
    intensity has F = r*C channels. U < P is drawn too: the postpadding can be longer than the block."""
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
    """One factory per leaf transform at nfreq = nfreq_coarse = C.

    Each takes (U, P) and returns a transform with the same random parameters every time, so that the two
    geometries build two copies of one transform."""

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
        ('GpuBadChannelMask', lambda U, P: GpuBadChannelMask(make_params(B, C, C, U, P), ranges)),
        ('GpuIntensityClipper', lambda U, P: GpuIntensityClipper(make_params(B, C, C, U, P), ic_axis, 3.0, ic_Df, ic_Dt, 2, 3.0, True)),
        ('GpuStdDevClipper', lambda U, P: GpuStdDevClipper(make_params(B, C, C, U, P), sd_axis, 2.0, 1, 1, True)),
        ('GpuNestedBoxClipper', lambda U, P: GpuNestedBoxClipper(make_params(B, C, C, U, P), (nb_Fo, 32), (nb_Fi, nb_Ti), 1.0, None, None)),
        ('GpuPolynomialDetrender', lambda U, P: GpuPolynomialDetrender(make_params(B, C, C, U, P), 2, 0.01, poly_chunk)),
        ('GpuSplineDetrender', lambda U, P: GpuSplineDetrender(make_params(B, C, C, U, P), nbins, 3.0e-4)),
        ('ExamplePythonTransform', lambda U, P: ExamplePythonTransform(make_params(B, C, C, U, P), sigma=2.0)),
    ]


def _launch(cp, t, ctx, intensity, good):
    """Launch 't' on numpy inputs; returns (intensity, good) after the launch."""
    gi = cp.asarray(intensity)
    gm = cp.asarray(pack_rfi_mask(good))
    t.launch(gi, gm, ctx)
    cp.cuda.get_current_stream().synchronize()
    return (cp.asnumpy(gi), unpack_rfi_mask(cp.asnumpy(gm)))


def _random_data(rng, B, F, C, T):
    """Noisy intensity with a few outliers, and a random mask at C channels.

    The outliers are there so that the clippers clip something. There is junk at the masked samples."""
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
        (c_pad, c_flat) = (make_context(t_pad), make_context(t_flat))
        assert c_pad.scratch_nbytes == c_flat.scratch_nbytes, f'{name} {tag}: scratch_nbytes differs'
        for attr in ('T_ds', 'wrms_L', 'wrms_R', 'channels_per_range', 'solve_threads'):
            if hasattr(t_pad, attr):
                assert getattr(t_pad, attr) == getattr(t_flat, attr), f'{name} {tag}: {attr} differs'
        (i1, g1) = _launch(cp, t_pad, c_pad, intensity, good)
        (i2, g2) = _launch(cp, t_flat, c_flat, intensity, good)
        assert_same_bits(i1, i2, f'{name} {tag}: intensity at (U, P) vs (U+P, 0)')
        assert np.array_equal(g1, g2), f'{name} {tag}: mask at (U, P) vs (U+P, 0)'

    # A Pipeline holding a GpuBadChannelMask, an RfiMaskPipeline of every leaf (whose
    # downsampled intensity lives in scratch, sized by nt_padded), and a full-resolution
    # detrender: the containers' plumbing of the two numbers.
    def chain(U, P):
        inner = [make(U, P) for (_, make) in _random_leaves(np.random.default_rng(seed), B, C, T)]
        return Pipeline([GpuBadChannelMask(make_params(B, F, C, U, P), [(600.0, 610.0)]),
                         RfiMaskPipeline(inner, F),
                         GpuSplineDetrender(make_params(B, F, C, U, P), 2, 3.0e-4)])

    seed = int(rng.integers(0, 2**31))
    (intensity, good) = _random_data(rng, B, F, C, T)
    (p_pad, p_flat) = (chain(U, P), chain(T, 0))
    (c_pad, c_flat) = (make_context(p_pad), make_context(p_flat))
    assert c_pad.scratch_nbytes == c_flat.scratch_nbytes, f'Pipeline {tag}: scratch_nbytes differs'
    (i1, g1) = _launch(cp, p_pad, c_pad, intensity, good)
    (i2, g2) = _launch(cp, p_flat, c_flat, intensity, good)
    assert_same_bits(i1, i2, f'Pipeline {tag}: intensity at (U, P) vs (U+P, 0)')
    assert np.array_equal(g1, g2), f'Pipeline {tag}: mask at (U, P) vs (U+P, 0)'

    # GpuSplineDetrender derives its launch geometry from nt_padded (channels_per_range, which
    # fixes the frequency summation order, and solve_threads), and at the sizes above
    # channels_per_range sits at its floor whatever the time length. So it is compared again,
    # by construction alone, at a channel count and time length where it moves: at 16384
    # channels, CHIME's full band, it grows with every 256 samples of nt_padded.
    nfreq = int(rng.choice([1024, 4096, 16384]))
    (U2, P2) = (32 * int(rng.integers(1, 257)), 32 * int(rng.integers(1, 129)))
    (s_pad, s_flat) = (GpuSplineDetrender(make_params(1, nfreq, nfreq, U2, P2), 6, 3.0e-4),
                       GpuSplineDetrender(make_params(1, nfreq, nfreq, U2 + P2, 0), 6, 3.0e-4))
    for attr in ('channels_per_range', 'nfrange', 'solve_threads'):
        assert getattr(s_pad, attr) == getattr(s_flat, attr), \
            f'GpuSplineDetrender at (nfreq, U, P) = ({nfreq}, {U2}, {P2}): {attr} differs from (U+P, 0)'
    assert PipelineContext(s_pad).scratch_nbytes == PipelineContext(s_flat).scratch_nbytes

    if verbose:
        atomic_print(f'    test_transform_geometry: (U, P) against (U+P, 0) at {tag}: ok')


def _check_keyword_construction(rng):
    """Check 2 of the module docstring."""

    (B, F, C, U, P) = random_geometry(rng)
    T = U + P
    want = (B, C, C, U, P, T)

    def geometry(t):
        return (t.nbeams, t.nfreq, t.nfreq_coarse, t.nt_unpadded, t.nt_postpadding, t.nt_padded)

    common = dict(params=make_params(B, C, C, U, P))
    made = [
        GpuTransform(class_name='Bare', **common),
        GpuPythonTransform(**common),
        GpuBadChannelMask(mask_ranges=[(500.0, 520.0)], **common),
        GpuIntensityClipper(axis='time', sigma=3.0, Df=1, Dt=1, niter=2, iter_sigma=3.0, two_pass=True, **common),
        GpuStdDevClipper(axis='freq', sigma=3.0, Df=1, Dt=1, two_pass=True, **common),
        GpuPolynomialDetrender(polydeg=2, epsilon=0.01, nt_chunk=64, **common),
        GpuSplineDetrender(nbins=3, epsilon=3.0e-4, **common),
        ExamplePythonTransform(sigma=2.0, **common),
        GpuNestedBoxClipper(outer=(8, 32), inner=(4, 8), sigma=4.0, lags=None, memory=None, **common),
    ]
    for t in made:
        assert geometry(t) == want, f'{type(t).__name__} built by keyword: geometry {geometry(t)}, want {want}'
    assert all(PipelineContext(t).pstate_nbytes == 0 for t in made), 'every transform here keeps no state between blocks'
    assert made[5].nt_chunk == 64


def _check_constructor_args():
    """Check 3 of the module docstring, for every leaf and the base classes.

    Each factory takes a GpuTransformParams, and the other arguments are fixed. Bad parameters are a RuntimeError from C++."""

    (B, C) = (1, 64)
    ranges = [(500.0, 520.0)]
    makers = {
        'GpuTransform': lambda p: GpuTransform('GpuTransform', p),
        'GpuPythonTransform': lambda p: GpuPythonTransform(p),
        'GpuBadChannelMask': lambda p: GpuBadChannelMask(p, ranges),
        'GpuIntensityClipper': lambda p: GpuIntensityClipper(p, 'time', 3.0, 1, 1, 2, 3.0, True),
        'GpuStdDevClipper': lambda p: GpuStdDevClipper(p, 'time', 3.0, 1, 1, True),
        'GpuNestedBoxClipper': lambda p: GpuNestedBoxClipper(p, (8, 32), (4, 8), 4.0, None, None),
        'GpuPolynomialDetrender': lambda p: GpuPolynomialDetrender(p, 2, 0.01, 64),
        'GpuSplineDetrender': lambda p: GpuSplineDetrender(p, 3, 3.0e-4),
        'ExamplePythonTransform': lambda p: ExamplePythonTransform(p, 2.0),
    }

    for (name, make) in makers.items():
        for (U, P) in ((64, 0), (64, 64), (128, 64), (64, 192)):
            t = make(make_params(B, C, C, U, P))
            assert (t.nt_unpadded, t.nt_postpadding, t.nt_padded) == (U, P, U + P), name
        for (U, P) in ((0, 64), (-64, 128), (48, 16), (96, -32), (64, -64), (64, 16)):
            # (There is no dedispersion config with a bad U.)
            p = make_params(B, C, C, (96 if (U == 96) else 64), 0).replace(nt_unpadded=U, nt_postpadding=P)
            try:
                make(p)
            except RuntimeError as e:
                assert name in str(e), f'{name}: the message does not name the class: {e}'
                assert ('nt_unpadded' in str(e)) or ('nt_postpadding' in str(e)), f'{name}: {e}'
            else:
                raise AssertionError(f'{name} accepted (nt_unpadded, nt_postpadding) = ({U}, {P})')

        # A mask that is coarser than the intensity.
        if name in ('GpuIntensityClipper', 'GpuStdDevClipper', 'GpuNestedBoxClipper', 'ExamplePythonTransform'):
            _expect_raise(RuntimeError, make, make_params(B, C, C // 2, 64, 0))
        else:
            make(make_params(B, C, C // 2, 64, 0))

    plan = make_params(B, C, C, 64, 0).dedispersion_plan
    _expect_raise(TypeError, GpuTransformParams, dedispersion_plan=plan, nt_unpadded=64)                # no default for nt_postpadding
    _expect_raise(TypeError, GpuTransformParams, nt_unpadded=64, nt_postpadding=0)                      # nor for the plan
    _expect_raise(TypeError, GpuTransformParams, plan, 64, 0)                                           # keywords only
    _expect_raise(TypeError, GpuTransformParams, dedispersion_plan=plan.config, nt_unpadded=64, nt_postpadding=0)
    # The polynomial detrender's nt_chunk must divide the padded block.
    _expect_raise(RuntimeError, GpuPolynomialDetrender, make_params(B, C, C, 128, 64), 2, 0.01, 128)


# -------------------------------------------------------------------------------------------------


def test_transform_geometry(iteration=0, rng=None, verbose=False):
    """Every leaf transform and a production-shaped container at (U, P) against (U+P, 0), bitwise.

    Also every bound transform built by keyword; on iteration 0, also the constructors' geometry
    checks."""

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
