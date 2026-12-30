"""Randomized unit tests of what all transforms with a joint spline fit share (the C++ class JointFitTransform).

Dispatched from ``python -m pirate_frb test --cfrb``.

``test_joint_fit_transform()`` runs every subclass of JointFitTransform through the same checks: the arguments that they
share, the settings of the solver, the counters, and launch_timed(). What a transform computes is tested in its own file
(test_joint_detrender.py, test_weighted_joint_detrender.py, test_mask_filling_joint_detrender.py,
test_cautious_variance_estimator.py, test_cautious_detrender.py), and the fit in test_joint_spline_fit.py.

``time_selected()`` times every subclass, for ``python -m pirate_frb time --cfrb``.
"""

import numpy as np

from ..utils import atomic_print
from . import (CautiousDetrender, CautiousVarianceEstimator, JointDetrender, JointFitTransform, JointSplineFitSettings, MaskFillingJointDetrender,
               Pipeline)
from .test_pipeline import _expect_raise
from .testutils import ToyGlobalSource, default_rng as _default_rng, make_context
from .utils import CHIME_DT_SAMPLE, CHIME_FREQ_RANGE, pack_rfi_mask


# The transforms: {name: (class, arguments, nfits, limit, globals)}, where
#
#   arguments   of the constructor, besides the geometry, nt_node, nfreq_intervals and settings
#   nfits       number of joint fits per launch
#   limit       the default limit on the solver's iterations
#   globals     the names of the globals that the transform reads. They have one value per channel and 32 samples. (W starts nt_node samples
#               before the block.)
TRANSFORMS = {
    'JointDetrender': (JointDetrender, dict(), 1, 16, ()),
    'JointDetrender with weights': (JointDetrender, dict(weights='W'), 1, 64, ('W',)),
    'MaskFillingJointDetrender': (MaskFillingJointDetrender, dict(dt_sample=CHIME_DT_SAMPLE, variance_timescale=200.0, reweighting_timescale=400.0,
                                                                  prelude_timescale=400.0, mask_fill_variance_floor=0.02, seed=137), 2, 16, ()),
    'CautiousVarianceEstimator': (CautiousVarianceEstimator, dict(dt_sample=CHIME_DT_SAMPLE, variance_timescale=200.0, variance_correction=1.0044,
                                                                  prelude_timescale=60.0), 1, 16, ()),
    'CautiousDetrender': (CautiousDetrender, dict(dt_sample=CHIME_DT_SAMPLE, n_out_timescale=8.0, mask_fill_variance_floor=0.02, spectral_index=0.0,
                                                  freq_range=CHIME_FREQ_RANGE, seed=137), 1, 16, ('V',)),
}


def _make(name, geometry, nt_node, nfreq_intervals, **kwargs):
    """The transform ``name`` of TRANSFORMS. ``kwargs`` replaces some of its arguments there, or is ``settings``."""
    (cls, args, *_) = TRANSFORMS[name]
    return cls(*geometry, nt_node=nt_node, nfreq_intervals=nfreq_intervals, **{**args, **kwargs})


def _make_source(name, geometry, nt_node):
    """A list with a transform that creates the globals which the transform ``name`` reads, with the value 1. Empty if there are none."""
    (B, F, C, U, P) = geometry
    shapes = {'V': (B, F, (U + P) // 32), 'W': (B, F, (nt_node + U + P) // 32)}
    inputs = TRANSFORMS[name][4]
    if not inputs:
        return []
    source = ToyGlobalSource(*geometry, {x: (shapes[x], 'float32') for x in inputs})
    source.values.update({x: np.float32(1.0) for x in inputs})
    return [source]


def _check_arguments(name):
    """The arguments that all transforms share: what the constructor refuses, and a boolean in the yaml form."""
    g = dict(nbeams=2, nfreq=64, nfreq_rfi=64, nt_unpadded=128, nt_postpadding=64)

    def refused(exc, match, **bad):
        geometry = [bad.pop(k, v) for (k, v) in g.items()]
        args = {**dict(nt_node=64, nfreq_intervals=2), **bad}
        _expect_raise(exc, lambda: _make(name, geometry, **args), match=match)

    (cls, own_args, *_) = TRANSFORMS[name]
    for nt_node in (0, -32, 16, 48, 96):
        refused(RuntimeError, f'{cls.__name__}: expected nt_node', nt_node=nt_node)
    refused(RuntimeError, f'{cls.__name__}: expected nt_unpadded and nt_postpadding', nt_node=128)
    refused(RuntimeError, f'{cls.__name__}: expected nt_unpadded and nt_postpadding', nt_unpadded=96)
    for nt_postpadding in (0, 32, 96):
        refused(RuntimeError, f'{cls.__name__}: expected nt_unpadded and nt_postpadding', nt_postpadding=nt_postpadding)
    refused(RuntimeError, 'at most 15', nt_unpadded=16 * 64)
    for nfreq_intervals in (-1, 0, 5, 8):                    # 64 channels are enough for 4 intervals
        refused(RuntimeError, 'nfreq_intervals', nfreq_intervals=nfreq_intervals)
    refused(RuntimeError, '16 or 1', nfreq_rfi=32)
    refused(RuntimeError, 'multiple of 16', nfreq=72, nfreq_rfi=72)
    refused(RuntimeError, 'nbeams', nbeams=0)
    for (k, v) in (('nt_node', 64.0), ('nfreq_intervals', 2.0), ('nt_node', '64'), ('nt_node', None), ('settings', 16)):
        refused(TypeError, 'incompatible', **{k: v})

    # With simulated noise, nt_unpadded must be a multiple of 128.
    has_noise = 'seed' in own_args
    geometry = (2, 64, 64, 64, 64)
    if has_noise:
        _expect_raise(RuntimeError, _make, name, geometry, 64, 2, match='multiple of 128')
        for seed in (-1, 2**64, 1.5):
            refused(TypeError, 'incompatible', seed=seed)
    else:
        _make(name, geometry, 64, 2)
    for (k, v) in own_args.items():
        if isinstance(v, float):
            refused(TypeError, 'incompatible', **{k: str(v)})

    # In C++, true would be 1.
    t = _make(name, list(g.values()), 64, 2)
    assert isinstance(t, JointFitTransform) and ((t.seed == 137) if has_noise else (t.seed is None))
    for k in cls.yaml_keys:
        _expect_raise(TypeError, cls.from_yaml_dict, dict(t.to_yaml_dict(), **{k: True}), *g.values(), match=k)


def _check_settings(name):
    """The default iteration limit of the transform, and that the settings can be changed, one by one."""
    (g, limit) = ((1, 64, 64, 128, 64), TRANSFORMS[name][3])
    default = JointSplineFitSettings()
    (t, t2, t3) = (_make(name, g, 64, 2, **kwargs) for kwargs in ({}, dict(settings=JointSplineFitSettings(tolerance=1.0e-3)),
                                                                dict(settings=JointSplineFitSettings(max_iterations=100))))
    get = lambda s: (s.max_iterations, s.tolerance, s.guard, s.failed_residual, s.drop_time, s.drop_freq, s.nothing_to_solve)
    assert get(t.settings) == (limit,) + get(default)[1:], f'{name}: {t.settings}'
    assert get(t2.settings) == (limit, 1.0e-3) + get(default)[2:], f'{name}: {t2.settings}'
    assert get(t3.settings) == (100,) + get(default)[1:], f'{name}: {t3.settings}'

    t.settings.tolerance = 0.5             # this is a copy
    assert t.settings.tolerance == default.tolerance
    _expect_raise(RuntimeError, _make, name, g, 64, 2, settings=JointSplineFitSettings(max_iterations=-1), match='max_iterations')
    _expect_raise(RuntimeError, _make, name, g, 64, 2, settings=JointSplineFitSettings(guard=1.0), match='guard')


# Largest difference between two launches with the same input, relative to the largest number. They differ by float32 rounding, since the
# fit adds floats in random order.
SAME_LAUNCH_TOL = 1.0e-3


def _check_launch_timed(rng, name):
    """launch_timed() against launch(): the same output, and the same counts, for two blocks. And which stages it times."""
    import cupy as cp

    (nt_node, nf, B) = (32 * int(rng.integers(1, 3)), int(rng.integers(1, 4)), int(rng.integers(1, 4)))
    (F, U, P) = (16 * int(rng.integers(3, 9)), 128 * int(rng.integers(1, 3)), nt_node * int(rng.integers(1, 3)))
    g = (B, F, F // int(rng.choice([1, 16])), U, P)
    nfits = TRANSFORMS[name][2]
    runs = []
    for _ in range(2):
        t = _make(name, g, nt_node, nf)
        source = _make_source(name, g, nt_node)
        ctx = make_context(Pipeline(source + [t]))
        ctx.beam_ids = [7 + b for b in range(B)]
        runs.append((t, source, ctx))

    for k in range(2):
        x0 = cp.asarray(rng.normal(size=(B, F, U + P)) + rng.uniform(-5, 5, size=(B, F, 1)), dtype=cp.float32)
        m0 = cp.asarray(pack_rfi_mask(rng.uniform(size=(B, g[2], U + P)) < 0.9))
        out = []
        for ((t, source, ctx), timed) in zip(runs, (False, True)):
            (x, m) = (x0.copy(), m0.copy())
            ctx.t0 = k * U
            for s in source:
                s.launch(x, m, ctx)
            if timed:
                stages = t.launch_timed(x, m, ctx)
            else:
                t.launch(x, m, ctx)
            out.append((cp.asnumpy(x), cp.asnumpy(m)))
        where = f'{name}: launch_timed(), block {k}, {g}, nt_node={nt_node}, nfreq_intervals={nf}'
        ((x, m), (x2, m2)) = out
        assert np.array_equal(m, m2) and (np.abs(x - x2).max() <= SAME_LAUNCH_TOL * max(np.abs(x).max(), 1.0)), \
            f'{where}: the output is off by {np.abs(x - x2).max():.3g}'

        # (There can be more stages, among them those of a fit without iterations.)
        for i in range(1, nfits + 1):
            assert {f'fit{i}.{s}' for s in ('prologue', 'setup', 'factor', 'pass1', 'solve')} <= set(stages), f'{where}: {list(stages)}'
        assert (list(stages)[-1] == 'finish') and all(0 <= ms < 1000 for ms in stages.values()), f'{where}: {stages}'

    for counter in ('flag_counts', 'iteration_counts', 'failed_counts', 'limit_counts'):
        (n, n2) = (cp.asnumpy(getattr(t, counter)) for (t, _, _) in runs)
        assert (n.shape == n2.shape == (B, nfits)) and (n.dtype == np.int64) and (n >= 0).all(), f'{where}: {counter}: {n.shape}, {n.dtype}'
        assert (counter == 'iteration_counts') or (n == n2).all(), f'{where}: {counter}: {n.tolist()}, {n2.tolist()}'
    assert (cp.asnumpy(runs[0][0].iteration_counts) > 0).any(), f'{where}: no iterations'


def test_joint_fit_transform(iteration=0, rng=None):
    """All subclasses of JointFitTransform. The checks of arguments and settings have no random numbers, and run on iteration 0 only."""
    rng = _default_rng(rng)
    for name in TRANSFORMS:
        if iteration == 0:
            _check_arguments(name)
            _check_settings(name)
        _check_launch_timed(rng, name)


# ------------------------------------------------------------------------------------------------


def time_selected():
    """The time per launch of every transform with a joint spline fit, in total and per stage, for one beam of CHIME data.

    JointDetrender is also timed with 1024 channels, as in the RFI removal. The input is noise. There are three kinds of masks:
    all samples good; 10% of the mask channels dead, and 90% of the rest good, at random; and 10% dead, and long gaps at random times
    in the others, for which the solver needs more iterations."""
    import cupy as cp

    (C, U, P, nt_node, nf, niter, nwarmup) = (1024, 4096, 1024, 512, 6, 20, 4)
    T = U + P
    rng = np.random.default_rng(137)
    alive = rng.uniform(size=(1, C, 1)) > 0.1
    masks = {'all good': np.ones((1, C, T), dtype=bool),
             '90% good': alive & np.repeat(rng.uniform(size=(1, C, T // 16)) < 0.9, 16, axis=2),
             'long gaps': alive & np.repeat(rng.uniform(size=(1, C, T // 1024)) < 0.3, 1024, axis=2)}
    masks = {what: cp.asarray(pack_rfi_mask(good)) for (what, good) in masks.items()}
    noise = cp.random.RandomState(137).standard_normal((1, 16384, T), dtype=cp.float32)
    variance = 10**rng.uniform(size=(1, 16384, 1))                    # of each channel
    noise *= cp.asarray(np.sqrt(variance), dtype=cp.float32)

    lines = [f'\nTransforms with a joint spline fit: 1 beam, (nfreq_rfi, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals) = {(C, U, P, nt_node, nf)}']
    for (name, F) in [('JointDetrender', 1024)] + [(name, 16384) for name in TRANSFORMS]:
        g = (1, F, C, U, P)
        for (what, good) in masks.items():
            t = _make(name, g, nt_node, nf)
            source = _make_source(name, g, nt_node)
            for s in source:
                s.values.update({x: (variance if (x == 'V') else 1 / variance) for x in s.values})
            ctx = make_context(Pipeline(source + [t]))
            ctx.beam_ids = [0]
            times = []
            for i in range(niter):
                (x, m) = (noise[:, :F].copy(), good.copy())
                ctx.t0 = i * U
                for s in source:
                    s.launch(x, m, ctx)
                times.append(t.launch_timed(x, m, ctx))
            ms = {stage: float(np.median([dt[stage] for dt in times[nwarmup:]])) for stage in times[0]}
            iterations = ', '.join(f'{n / niter:.1f}' for n in cp.asnumpy(t.iteration_counts)[0])
            lines.append(f'  {name}, {F} channels, mask {what}: {sum(ms.values()):.2f} ms per launch, {iterations} iterations')
            lines.append('      ' + ', '.join(f'{stage} {x:.2f}' for (stage, x) in ms.items()))
    atomic_print('\n'.join(lines))
