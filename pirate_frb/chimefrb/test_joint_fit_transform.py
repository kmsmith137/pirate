"""Randomized unit tests of what all transforms with a joint spline fit share (the C++ class JointFitTransform).

Dispatched from ``python -m pirate_frb test --cfrb``.

``test_joint_fit_transform()`` runs every subclass of JointFitTransform through the same checks:

  - the arguments: what the constructor refuses (_check_arguments());
  - the settings of the solver (_check_settings());
  - the yaml form, and what the reader refuses (_check_yaml());
  - the globals that the transform reads and creates (_check_globals());
  - launch(), launch_timed() and launch_for_test() do the same, and the counters (_check_launches());
  - a launch that is refused changes nothing (_check_refused_launches()).

A new subclass is added to the table TRANSFORMS. What a transform computes is tested in its own file (test_joint_detrender.py,
test_mask_filling_joint_detrender.py, test_cautious_variance_estimator.py, test_cautious_detrender.py), and the fit in test_joint_spline_fit.py.

``time_selected()`` times every subclass, for ``python -m pirate_frb time --cfrb``.
"""

import numpy as np
import yaml

from ..pirate_pybind11 import DedispersionConfig
from ..utils import atomic_print
from . import (CautiousDetrender, CautiousVarianceEstimator, JointDetrender, JointFitTransform, JointSplineFitSettings, MaskFillingJointDetrender,
               Pipeline, PipelineContext)
from .test_pipeline import _expect_raise
from .testutils import ToyGlobalSource, default_rng as _default_rng, make_context
from .utils import CHIME_DT_SAMPLE, CHIME_FREQ_RANGE, pack_rfi_mask, transform_from_yaml_dict, yaml_string


(NAN, INF) = (float('nan'), float('inf'))

# The transforms, with
#
#   cls       the class
#   args      the arguments of the constructor, besides the geometry, nt_node, nfreq_intervals and settings
#   nfits     number of joint fits per launch
#   limit     the default limit on the solver's iterations
#   reads     the names of the globals that the transform reads. They have one value per channel and 32 samples. (W starts nt_node samples
#             before the block.)
#   creates   the names of the globals that it creates
#   refused   (argument, value) for its own arguments: values that the constructor must refuse
TRANSFORMS = {
    'JointDetrender': dict(cls=JointDetrender, args=dict(weights=None), nfits=1, limit=16, reads=(), creates=(), refused=[]),
    'JointDetrender with weights': dict(cls=JointDetrender, args=dict(weights='W'), nfits=1, limit=64, reads=('W',), creates=(), refused=[]),
    'MaskFillingJointDetrender': dict(
        cls=MaskFillingJointDetrender, nfits=2, limit=16, reads=(), creates=('V', 'W'),
        args=dict(dt_sample=CHIME_DT_SAMPLE, variance_timescale=200.0, reweighting_timescale=400.0, prelude_timescale=400.0, mask_fill_variance_floor=0.02,
                  seed=137),
        refused=[('dt_sample', 0.0), ('variance_timescale', -1.0), ('reweighting_timescale', INF), ('prelude_timescale', -1.0),
                 ('mask_fill_variance_floor', 0.0), ('mask_fill_variance_floor', 1.01), ('mask_fill_variance_floor', NAN)]),
    'CautiousVarianceEstimator': dict(
        cls=CautiousVarianceEstimator, nfits=1, limit=16, reads=(), creates=('V',),
        args=dict(dt_sample=CHIME_DT_SAMPLE, variance_timescale=200.0, variance_correction=1.0044, prelude_timescale=60.0),
        refused=[('dt_sample', 0.0), ('variance_timescale', -1.0), ('variance_correction', 0.0), ('variance_correction', NAN), ('variance_correction', INF),
                 ('prelude_timescale', -1.0)]),
    'CautiousDetrender': dict(
        cls=CautiousDetrender, nfits=1, limit=16, reads=('V',), creates=('N_out',),
        args=dict(dt_sample=CHIME_DT_SAMPLE, n_out_timescale=8.0, mask_fill_variance_floor=0.02, spectral_index=-1.0, freq_range=CHIME_FREQ_RANGE, seed=137),
        refused=[('dt_sample', 0.0), ('dt_sample', NAN), ('n_out_timescale', 0.0), ('n_out_timescale', INF), ('mask_fill_variance_floor', 0.0),
                 ('mask_fill_variance_floor', 1.01), ('mask_fill_variance_floor', NAN), ('spectral_index', NAN), ('freq_range', (800.0, 400.0)),
                 ('freq_range', (0.0, 400.0))]),
}


def _make(name, geometry, nt_node, nfreq_intervals, **kwargs):
    """The transform ``name`` of TRANSFORMS. ``kwargs`` replaces some of its arguments there, or is ``settings``."""
    return TRANSFORMS[name]['cls'](*geometry, nt_node=nt_node, nfreq_intervals=nfreq_intervals, **{**TRANSFORMS[name]['args'], **kwargs})


def _make_source(name, geometry, nt_node):
    """A list with a transform that creates the globals which the transform ``name`` reads, with the value 1. Empty if there are none."""
    (B, F, C, U, P) = geometry
    shapes = {'V': (B, F, (U + P) // 32), 'W': (B, F, (nt_node + U + P) // 32)}
    inputs = TRANSFORMS[name]['reads']
    if not inputs:
        return []
    source = ToyGlobalSource(*geometry, {x: (shapes[x], 'float32') for x in inputs})
    source.values.update({x: np.float32(1.0) for x in inputs})
    return [source]


def _check_arguments(name):
    """What the constructor refuses: first the arguments that all transforms share, then those of its own. And a boolean in the yaml form."""
    g = dict(nbeams=2, nfreq=64, nfreq_rfi=64, nt_unpadded=128, nt_postpadding=64)

    def refused(exc, match, **bad):
        geometry = [bad.pop(k, v) for (k, v) in g.items()]
        args = {**dict(nt_node=64, nfreq_intervals=2), **bad}
        _expect_raise(exc, lambda: _make(name, geometry, **args), match=match)

    (cls, own_args) = (TRANSFORMS[name]['cls'], TRANSFORMS[name]['args'])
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
    for (k, bad) in TRANSFORMS[name]['refused']:
        refused(RuntimeError, k, **{k: bad})
    if 'variance_timescale' in own_args:
        refused(RuntimeError, 'var_weight', variance_timescale=0.1)
    if 'freq_range' in own_args:
        refused(TypeError, 'incompatible', freq_range=(400.0,))
    allowed = {k: v for (k, v) in dict(mask_fill_variance_floor=1.0, prelude_timescale=0.0).items() if k in own_args}      # these are at the limit
    _make(name, list(g.values()), 64, 2, **allowed)

    # In C++, true would be 1.
    t = _make(name, list(g.values()), 64, 2)
    assert isinstance(t, JointFitTransform) and ((t.seed == 137) if has_noise else (t.seed is None))
    for k in cls.yaml_keys:
        _expect_raise(TypeError, cls.from_yaml_dict, dict(t.to_yaml_dict(), **{k: True}), *g.values(), match=k)


def _check_settings(name):
    """The default iteration limit of the transform, and that the settings can be changed, one by one."""
    (g, limit) = ((1, 64, 64, 128, 64), TRANSFORMS[name]['limit'])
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


def _config(nfreq, edges):
    """A dedispersion config with nothing but the band: one or more zones of equal numbers of channels."""
    config = DedispersionConfig()
    nzones = len(edges) - 1
    (config.zone_nfreq, config.zone_freq_edges) = ([nfreq // nzones] * nzones, list(edges))
    return config


def _check_yaml(rng, name):
    """The yaml form: a round trip through text, with random parameters, and what the reader refuses.

    The reader supplies dt_sample, the seed and the band (from the dedispersion config), and refuses the yaml form without one that the transform
    needs."""
    g = (int(rng.integers(1, 3)), 64, int(rng.choice([4, 64])), 128, 64)
    lo = float(rng.uniform(300, 600))
    context = dict(dt_sample=float(rng.uniform(0.5e-3, 1.5e-3)), seed=int(rng.integers(0, 1 << 62)), dedispersion_config=_config(64, (lo, 2 * lo)))
    (cls, args) = (TRANSFORMS[name]['cls'], TRANSFORMS[name]['args'])
    params = {k: (v * float(rng.uniform(0.5, 1.0)) if isinstance(v, float) else v) for (k, v) in args.items() if k in cls.yaml_keys}
    d = {'class_name': cls.__name__, 'nt_node': int(rng.choice([32, 64])), 'nfreq_intervals': int(rng.integers(1, 5)), **params}
    assert set(d) == {'class_name', *cls.yaml_keys} and (yaml.safe_load(yaml_string(d)) == d)

    t = transform_from_yaml_dict(d, *g, **context)
    assert isinstance(t, cls) and (t.to_yaml_dict() == d), f'{name}: {t.to_yaml_dict()}, not {d}'
    values = dict(dt_sample=context['dt_sample'], seed=context['seed'], freq_range=(lo, 2 * lo), **{k: d[k] for k in cls.yaml_keys})
    for k in ('nt_node', 'nfreq_intervals', *args):
        assert getattr(t, k) == values[k], f'{name}: {k} = {getattr(t, k)}, not {values[k]}'

    def refused(d, match, **changed):
        _expect_raise(ValueError, transform_from_yaml_dict, d, *g, **{**context, **changed}, match=match)

    for k in cls.yaml_keys:
        refused({q: v for (q, v) in d.items() if q != k}, k)
    refused(dict(d, max_iterations=100), 'max_iterations')
    refused(dict(d, mask_if_unconverged=False), 'please delete this line')        # a key of older files
    for (k, match) in (('dt_sample', 'dt_sample='), ('seed', "root key 'seed'"), ('dedispersion_config', 'dedispersion_config=')):
        if k in cls.yaml_context_keys:
            refused(d, match, **{k: None})
    if 'dedispersion_config' in cls.yaml_context_keys:
        for config in (_config(64, (lo, 1.5 * lo, 2 * lo)), _config(128, (lo, 2 * lo))):
            refused(d, 'single frequency zone', dedispersion_config=config)


def _check_old_class_names():
    """Older yaml files are refused, with a message that says what to write instead."""
    for (name, weights) in (('GpuJointDetrender', 'null'), ('WeightedJointDetrender', 'W')):
        _expect_raise(ValueError, transform_from_yaml_dict, {'class_name': name, 'nt_node': 32, 'nfreq_intervals': 2}, 1, 64, 64, 128, 64,
                      match=f"Write 'class_name: JointDetrender', and add the key 'weights: {weights}'")


def _check_globals(name):
    """The globals that the transform reads and creates: it is refused if an input is missing, or if another transform has created an output.

    And what a pipeline takes from its transforms: the seed, and the length of the prelude."""
    (g, args) = ((1, 64, 64, 128, 64), TRANSFORMS[name]['args'])
    make_chain = lambda n: Pipeline(_make_source(name, g, 64) + [_make(name, g, 64, 2) for _ in range(n)])
    for x in TRANSFORMS[name]['reads']:
        _expect_raise(RuntimeError, PipelineContext, _make(name, g, 64, 2), match=f"global '{x}'")
    chain = make_chain(1)
    ctx = PipelineContext(chain)
    for x in TRANSFORMS[name]['creates']:
        assert ctx.has_global(x), f'{name}: no global {x}'
        _expect_raise(RuntimeError, PipelineContext, make_chain(2), match="can't create global")
    assert (chain.seed == args.get('seed')) and (chain.prelude_timescale == args.get('prelude_timescale', 0.0)), f'{name}: {chain.seed}, {chain.prelude_timescale}'


# Largest difference between two launches with the same input, relative to the largest number. They differ by float32 rounding, since the
# fit adds floats in random order.
SAME_LAUNCH_TOL = 1.0e-3


def _check_launches(rng, name):
    """launch(), launch_timed() and launch_for_test() give the same output and the same counts, for two blocks. And which stages are timed."""
    import cupy as cp

    (nt_node, nf, B) = (32 * int(rng.integers(1, 3)), int(rng.integers(1, 4)), int(rng.integers(1, 4)))
    (F, U, P) = (16 * int(rng.integers(3, 9)), 128 * int(rng.integers(1, 3)), nt_node * int(rng.integers(1, 3)))
    g = (B, F, F // int(rng.choice([1, 16])), U, P)
    nfits = TRANSFORMS[name]['nfits']
    runs = []
    for method in ('launch', 'launch_timed', 'launch_for_test'):
        t = _make(name, g, nt_node, nf)
        source = _make_source(name, g, nt_node)
        ctx = make_context(Pipeline(source + [t]))
        ctx.beam_ids = [7 + b for b in range(B)]
        runs.append((method, t, source, ctx))

    for k in range(2):
        x0 = cp.asarray(rng.normal(size=(B, F, U + P)) + rng.uniform(-5, 5, size=(B, F, 1)), dtype=cp.float32)
        m0 = cp.asarray(pack_rfi_mask(rng.uniform(size=(B, g[2], U + P)) < 0.9))
        where = f'{name}: block {k}, {g}, nt_node={nt_node}, nfreq_intervals={nf}'
        for (method, t, source, ctx) in runs:
            (x, m) = (x0.copy(), m0.copy())
            ctx.t0 = k * U
            for s in source:
                s.launch(x, m, ctx)
            ret = getattr(t, method)(x, m, ctx)
            (x, m) = (cp.asnumpy(x), cp.asnumpy(m))
            if method == 'launch':
                (x1, m1) = (x, m)
            assert np.array_equal(m, m1) and (np.abs(x - x1).max() <= SAME_LAUNCH_TOL * max(np.abs(x1).max(), 1.0)), \
                f'{where}: the output of {method}() is off by {np.abs(x - x1).max():.3g}'
            if method == 'launch_timed':
                # (There can be more stages, among them those of a fit without iterations.)
                for i in range(1, nfits + 1):
                    assert {f'fit{i}.{s}' for s in ('prologue', 'setup', 'factor', 'pass1', 'solve')} <= set(ret), f'{where}: {list(ret)}'
                assert (list(ret)[-1] == 'finish') and all(0 <= ms < 1000 for ms in ret.values()), f'{where}: {ret}'

    for counter in ('flag_counts', 'iteration_counts', 'failed_counts', 'limit_counts'):
        n = [cp.asnumpy(getattr(t, counter)) for (_, t, _, _) in runs]
        assert all((a.shape == (B, nfits)) and (a.dtype == np.int64) and (a >= 0).all() for a in n), f'{where}: {counter}: {n[0].shape}, {n[0].dtype}'
        assert (counter == 'iteration_counts') or all((a == n[0]).all() for a in n), f'{where}: {counter}: {n}'
    assert (cp.asnumpy(runs[0][1].iteration_counts) > 0).any(), f'{where}: no iterations'


def _check_refused_launches(rng, name):
    """For a transform that makes simulated noise: a launch that is refused, since the context doesn't say which block it is, changes neither its
    arguments nor the state."""
    import cupy as cp

    g = (B, F, C, U, P) = (2, 64, int(rng.choice([4, 64])), 128, 32)
    runs = []
    for _ in range(2):
        chain = Pipeline(_make_source(name, g, 32) + [_make(name, g, 32, 1)])
        runs.append((chain, make_context(chain)))
    refused = ((dict(beam_ids=[], t0=0), 'expected known'), (dict(beam_ids=[0, 1], t0=-1), 'expected known'),
               (dict(beam_ids=[0, 1], t0=64), 'multiple of 128'), (dict(beam_ids=[0, 2], t0=0), 'consecutive'))
    for k in range(2):
        x0 = cp.asarray(rng.normal(size=(B, F, U + P)) + rng.uniform(-10, 10, size=(B, F, 1)), dtype=cp.float32)
        m0 = cp.asarray(pack_rfi_mask(rng.uniform(size=(B, C, U + P)) < 0.9))
        out = []
        for ((chain, ctx), refuse) in zip(runs, (True, False)):
            (x, m) = (x0.copy(), m0.copy())
            for (bad, match) in (refused if refuse else ()):
                (ctx.beam_ids, ctx.t0) = (bad['beam_ids'], bad['t0'])
                _expect_raise(RuntimeError, chain.launch, x, m, ctx, match=match)
                assert (x == x0).all() and (m == m0).all(), f'{name}: a refused launch has changed its arguments, {bad}, {g}'
            (ctx.beam_ids, ctx.t0) = ([0, 1], 128 * k)
            chain.launch(x, m, ctx)
            out.append((x, m))
        ((x, m), (x2, m2)) = out
        err = float(cp.abs(x - x2).max() / cp.abs(x2).max())
        assert (m == m2).all() and (err < 1.0e-4), f'{name}: refused launches have changed the state: block {k} is off by {err:.3g}, {g}'


def test_joint_fit_transform(iteration=0, rng=None):
    """All subclasses of JointFitTransform. The checks without random numbers run on iteration 0 only."""
    rng = _default_rng(rng)
    if iteration == 0:
        _check_old_class_names()
    for name in TRANSFORMS:
        if iteration == 0:
            _check_arguments(name)
            _check_settings(name)
            _check_globals(name)
        _check_yaml(rng, name)
        _check_launches(rng, name)
        if 'seed' in TRANSFORMS[name]['args']:
            _check_refused_launches(rng, name)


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
