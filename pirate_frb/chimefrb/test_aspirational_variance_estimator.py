"""Randomized unit tests for AspirationalVarianceEstimator.

Dispatched from ``python -m pirate_frb test --cfrb``.

``test_aspirational_variance_estimator()`` runs a random stream of blocks through the CUDA kernels, and compares every
block with ReferenceAspirationalVarianceEstimator: see the comment above check_estimator_stream().

``test_aspirational_variance_estimator_yaml()`` checks the yaml form, the order of the channels, and the refusals.
"""

import numpy as np
import yaml

from ..pirate_pybind11 import DedispersionConfig
from . import (AspirationalVarianceEstimator, CautiousVarianceEstimator, Pipeline, PipelineContext,
               ReferenceAspirationalVarianceEstimator)
from .ReferenceAspirationalVarianceEstimator import lower_median
from .test_pipeline import _expect_raise
from .testutils import default_rng as _default_rng, fill_masked_samples, make_context, make_params, make_transform
from .utils import CHIME_DT_SAMPLE, CHIME_FREQ_RANGE, channel_frequencies, pack_rfi_mask, transform_from_yaml_dict, yaml_string


EPS32 = float(np.finfo(np.float32).eps)

# The largest error of V, in units of EPS32 times the amplification factor of the reference. (In 600 streams, it was at most 3.1.)
TOL_V = 10


# ------------------------------------------------------------------------------------------------
#
# The random stream


def random_mask(rng, nfreq_rfi, nt):
    """A random RFI mask (True = good), shape (nfreq_rfi, nt), for one beam.

    It has what the estimator treats in a special way: vbins with 0, 1 or 2 good samples, short runs of good
    vbins in a gap, and channels that are masked all the time. In a few percent of the draws, everything is masked."""
    nvbin = nt // 32
    p = np.clip(rng.uniform(-0.05, 1.5), 0.0, 1.0)
    good = rng.uniform(size=(nfreq_rfi, nt)) < p

    # In some vbins, only 0 to 3 good samples.
    few = rng.uniform(size=(nfreq_rfi, nvbin)) < rng.choice([0.0, 0.1, 0.5])
    keep = rng.uniform(size=(nfreq_rfi, nt)) < (rng.uniform(0, 3) / 32)
    good &= keep | ~np.repeat(few, 32, axis=1)

    # Gaps, in one channel or in all channels: whole vbins, with a random duty cycle.
    if rng.uniform() < 0.6:
        n = 1 if (rng.uniform() < 0.3) else nfreq_rfi
        length = int(rng.integers(1, 40))
        on = rng.uniform(size=(n, nvbin // length + 2)) < rng.uniform(0.2, 0.9)
        shift = int(rng.integers(0, length))
        good &= np.repeat(np.repeat(on, length, axis=1)[:, shift:(shift + nvbin)], 32, axis=1)

    return good & (rng.uniform(size=(nfreq_rfi, 1)) >= rng.choice([0.0, 0.3]))


def random_estimator_stream(rng):
    """A random transform and a random stream of blocks, for check_estimator_stream(), as a dict.

    - ``geometry``: (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding).
    - ``args``: the other constructor arguments.
    - ``intensity``: float32, shape (nbeams, nfreq, nblocks*nt_unpadded + nt_postpadding), the whole stream.
    - ``masks``: one array (nbeams, nfreq_rfi, nt_padded) per block, bool (True = good). Where two blocks overlap (the postpadding
      of the first), their masks are different, as in a real chain.

    The noise of each channel has a random rms, which drifts and can jump. Some channels are dead: their noise is much lower, or
    exactly zero. In some streams, a few good samples are NaN or infinite."""
    dt = float(rng.uniform(0.5e-3, 2.0e-3))
    max_drift = float(rng.uniform(0.5, 2.0))
    halfwidth = round(0.4 / (max_drift * 32 * dt))

    nbeams = int(rng.integers(1, 3))
    nfreq = 64 * int(rng.integers(1, 9))
    nfreq_rfi = nfreq // int(rng.choice([1, 4, 16, 64]))
    nlook = int(rng.integers(0, 17))
    nblock = nlook + halfwidth + int(rng.integers(0, 40)) * int(rng.integers(0, 2))      # often the shortest that is allowed
    npost = int(rng.integers(0, 33)) * int(rng.uniform() < 0.8)
    (U, P) = (32 * nblock, 32 * npost)

    # The local median covers between 1/2 and 40 times nfreq_per_group channels. (Less than 1 is increased to 1.)
    channel_MHz = 25.0 / (64 * 2.0**rng.uniform(-1.0, 5.3))
    lo = float(rng.uniform(300, 600))
    args = dict(dt_sample=dt, nt_lookback=32*nlook, max_drift=max_drift, max_sigma=float(rng.uniform(0.08, 0.5)),
                min_V_local=float(rng.uniform(0.01, 0.6)) * int(rng.uniform() < 0.8),
                min_V_band=float(10**rng.uniform(-4, -0.3)) * int(rng.uniform() < 0.8),
                alpha=float(rng.uniform(-3, 2)), freq_range=(lo, lo + nfreq * channel_MHz))

    nblocks = 3
    T = nblocks * U + P
    rms = 10.0**rng.uniform(-1, 1, size=(nbeams, nfreq, 1)) * np.exp(rng.uniform(-1, 1) * np.linspace(-1, 1, T))
    rms = np.where(np.arange(T) < rng.integers(0, T), rms, rms * rng.choice([1.0, 0.3, 3.0], size=(nbeams, nfreq, 1)))
    dead = rng.uniform(size=(nbeams, nfreq, 1)) < rng.choice([0.0, 0.2, 0.7, 1.0], p=[0.3, 0.3, 0.3, 0.1])
    rms = np.where(dead, rms * 10.0**rng.uniform(-3, 0, size=(nbeams, nfreq, 1)), rms)
    intensity = rms * (rng.normal(size=(nbeams, nfreq, T)) + rng.uniform(-50, 50, size=(nbeams, nfreq, 1)))
    intensity = np.where(dead & (rng.uniform(size=dead.shape) < 0.3), 0.0, intensity).astype(np.float32)

    # The final mask of the whole stream, and other masks for the postpadding.
    final = np.stack([random_mask(rng, nfreq_rfi, T) for _ in range(nbeams)])
    masks = []
    for k in range(nblocks):
        m = final[:, :, (k*U):((k+1)*U + P)].copy()
        m[:, :, U:] &= (rng.uniform(size=m[:, :, U:].shape) < 0.9)
        masks.append(m)

    if rng.uniform() < 0.3:
        bad = rng.uniform(size=intensity.shape) < 1.0e-4
        intensity[bad] = rng.choice(np.array([np.nan, np.inf, -np.inf], dtype=np.float32), size=int(bad.sum()))

    return dict(geometry=(nbeams, nfreq, nfreq_rfi, U, P), args=args, intensity=intensity, masks=masks)


# ------------------------------------------------------------------------------------------------
#
# check_estimator_stream(): the kernels on a stream of blocks, against the reference on one long array.
#
# The reference's S and nu of block k are computed from all of the data from the start of the stream to the end of the
# block's postpadding, with the mask that each block had at the end. So a transform that keeps the wrong state fails.
#
#   - V agrees within the rounding errors of float32. (The reference says how much they are amplified.)
#   - The medians are EXACTLY those that sorting gives for the kernels' V.
#   - W agrees, and is 0 at the same vbins.
#
# A vbin whose sigma, or V, is so close to a threshold that rounding decides is not compared. If such a V is 0 in one of the
# two and not in the other, then this also changes the medians, so nothing is compared at its time in the beam.


def check_estimator_stream(prob, measure=None):
    """Run one random_estimator_stream() through AspirationalVarianceEstimator, and check it.

    See the section comment. With ``measure`` (a list), append a record per (block, beam) instead of asserting the
    tolerance of V."""
    import cupy as cp

    (B, F, C, U, P) = g = prob['geometry']
    args = prob['args']
    refargs = [args[k] for k in ('dt_sample', 'nt_lookback', 'max_drift', 'max_sigma', 'min_V_local', 'min_V_band', 'alpha', 'freq_range')]
    t = make_transform(AspirationalVarianceEstimator, g, prelude_timescale=0.0, nt_node=args['nt_lookback'], nfreq_intervals=int(args['nt_lookback'] > 0),
                       **{k: v for (k, v) in args.items() if k != 'nt_lookback'})
    ref = ReferenceAspirationalVarianceEstimator(F, U, P, *refargs)
    assert (t.line_halfwidth, t.nfreq_local) == (ref.line_halfwidth, min(ref.nfreq_local, 2*F))
    ctx = make_context(t)
    pstate = ref.initial_pstate()

    for (k, good) in enumerate(prob['masks']):
        intensity = prob['intensity'][:, :, (k*U):((k+1)*U + P)]
        x = cp.asarray(fill_masked_samples(_default_rng(), intensity, np.repeat(good, F//C, axis=1)))
        m = cp.asarray(pack_rfi_mask(good))
        (x0, m0) = (x.copy(), m.copy())
        t.launch(x, m, ctx)
        assert (x.view(cp.uint32) == x0.view(cp.uint32)).all() and (m == m0).all(), f'aspirational estimator: the input has changed, {g}'
        (V, W, local, band) = (cp.asnumpy(a) for a in (ctx.get_global('V'), ctx.get_global('W'), ctx[t.pa_local_median], ctx[t.pa_band_median]))
        ctx.poison_for_test()

        for b in range(B):
            where = f'block {k}, beam {b}, geometry={g}, args={args}'

            # The reference, on the whole stream so far. Before the stream, S = nu = 0.
            long_good = np.concatenate([q[b, :, :U] for q in prob['masks'][:k]] + [good[b]], axis=1)
            Snu = np.stack(ref.powers(prob['intensity'][b, :, :((k+1)*U + P)], long_good))
            Snu = np.concatenate([ref.initial_pstate(), Snu], axis=2)[:, :, (k * ref.nblock):]
            (Vr, sigma, limited, amplification) = ref.line(*Snu)
            Wr = ref.weights(Vr, *ref.medians(Vr))
            if b == 0:      # ReferenceAspirationalVarianceEstimator.apply() is the same, block by block
                (V1, W1, pstate) = ref.apply(intensity[b], good[b], pstate)
                assert np.array_equal(V1, Vr) and np.array_equal(W1, Wr), f'aspirational estimator: the reference disagrees with itself, {where}'

            tol = TOL_V * EPS32 * amplification
            at_sigma = np.abs(sigma / t.max_sigma - 1) < TOL_V * EPS32 * 100
            skip = at_sigma.any(axis=0)                       # times that are not compared

            assert np.array_equal((V[b] > 0)[:, ~skip], (Vr > 0)[:, ~skip]), f'aspirational estimator: V is 0 at the wrong vbins, {where}'
            err = np.abs(V[b] - Vr) / np.where(Vr > 0, Vr, 1.0) * ~skip
            if measure is None:
                assert (err <= tol).all(), f'aspirational estimator: V: error {err.max():.3g}, {(err / np.maximum(tol, EPS32)).max():.3g} times the tolerance, {where}'

            # The medians of the kernels' V.
            want = ref.medians(V[b])
            assert np.array_equal(local[b], want[0]) and np.array_equal(band[b, 0], want[1]), f'aspirational estimator: wrong median, {where}'

            # W. An error of V moves the medians by at most the largest error at that time.
            (lr, br) = ref.medians(Vr)
            lr = np.repeat(lr, 64, axis=0)
            tol2 = tol + tol.max(axis=0)
            near = np.zeros(Vr.shape, dtype=bool)
            for threshold in (t.min_V_local * lr, t.min_V_band * br):
                near |= np.abs(Vr - threshold) <= tol2 * threshold
            compare = ~(skip | near)
            assert np.array_equal((W[b] > 0)[compare], (Wr > 0)[compare]), f'aspirational estimator: W is 0 at the wrong vbins, {where}'
            err2 = np.abs(W[b] - Wr) / np.where(Wr > 0, Wr, 1.0) * compare
            if measure is None:
                assert (err2 <= tol + 4*EPS32).all(), f'aspirational estimator: W: error {err2.max():.3g}, {where}'
            else:
                nu = Snu[1][:, ref.line_halfwidth:]
                measure.append(dict(
                    k=k, beam=b, err=float((err / np.maximum(EPS32 * amplification, EPS32)).max()), amplification=float(amplification.max()),
                    usable=(Vr > 0).mean(), empty=not (Vr > 0).any(), skipped=skip.mean(), near=float(near[Vr > 0].mean()) if (Vr > 0).any() else 0.0,
                    sigma_rule=((nu > 0) & (Vr == 0)).any(), local_rule=((Vr > 0) & (Vr < t.min_V_local * lr)).any(),
                    band_rule=((Vr > 0) & (Vr < t.min_V_band * br) & (Vr >= t.min_V_local * lr)).any(),
                    limited=limited.any()))


def test_aspirational_variance_estimator(iteration=0, rng=None):
    """One random stream of blocks through the kernels, against the reference."""
    check_estimator_stream(random_estimator_stream(_default_rng(rng)))


# ------------------------------------------------------------------------------------------------
#
# The yaml form, and the refusals.


def _config(zone_nfreq, edges):
    """A dedispersion config with nothing but CHIME's sample length and the given band."""
    config = DedispersionConfig()
    config.time_sample_ms = 1.0e3 * CHIME_DT_SAMPLE
    (config.zone_nfreq, config.zone_freq_edges) = (list(zone_nfreq), list(edges))
    return config


def _check_yaml(rng):
    """The yaml form: a round trip through text, and what the reader refuses.

    The params supply dt_sample, the band and nt_lookback. Also: in a pipeline, the prelude's length, and the refusal of a second
    transform that creates 'V'. And the factor (f/f_mid)^alpha of W, against channel_frequencies()."""
    import cupy as cp

    F = 64 * int(rng.integers(1, 9))
    g = (int(rng.integers(1, 3)), F, F // int(rng.choice([1, 16])), 32 * int(rng.integers(42, 80)), 32)
    nt_lookback = 32 * int(rng.integers(0, 17))
    d = {'class_name': 'AspirationalVarianceEstimator', 'max_drift': float(rng.uniform(0.5, 1.0)),
         'max_sigma': float(rng.uniform(0.1, 0.3)), 'min_V_local': float(rng.uniform(0, 0.1)), 'min_V_band': float(rng.uniform(0, 0.1)),
         'alpha': float(rng.uniform(-3, 2)), 'prelude_timescale': float(rng.uniform(0, 100))}
    assert yaml.safe_load(yaml_string(d)) == d

    lo = float(rng.uniform(300, 600))
    config = _config([F], [lo, 2*lo])
    params = lambda config=config: make_params(*g, config=config, nt_node=nt_lookback, nfreq_intervals=int(nt_lookback > 0))
    t = transform_from_yaml_dict(d, params())
    assert isinstance(t, AspirationalVarianceEstimator) and (t.to_yaml_dict() == d)
    assert np.isclose(t.dt_sample, CHIME_DT_SAMPLE, rtol=1.0e-12, atol=0) and ((t.freq_range, t.nt_lookback) == ((lo, 2*lo), nt_lookback))

    _expect_raise(RuntimeError, transform_from_yaml_dict, d, params().replace(dedispersion_config=None), match='dedispersion_config')
    _expect_raise(RuntimeError, transform_from_yaml_dict, d, params().replace(dt_sample=0), match='dt_sample')
    for bad in (_config([F//2, F//2], [lo, 1.5*lo, 2*lo]), _config([2*F], [lo, 2*lo])):
        _expect_raise(RuntimeError, transform_from_yaml_dict, d, params(bad), match='single frequency zone')
    k = str(rng.choice([k for k in d if k != 'class_name']))
    _expect_raise(ValueError, transform_from_yaml_dict, {q: v for (q, v) in d.items() if q != k}, params(), match=k)

    chain = Pipeline([t])
    assert chain.prelude_timescale == t.prelude_timescale == d['prelude_timescale']
    ctx = make_context(chain)
    x = cp.asarray(rng.normal(size=(g[0], F, g[3] + g[4])), dtype=cp.float32)
    chain.launch(x, cp.full((g[0], g[2], (g[3] + g[4]) // 32), 0xffffffff, dtype=cp.uint32), ctx)
    (V, W) = (cp.asnumpy(ctx.get_global(name)).astype(np.float64) for name in ('V', 'W'))
    assert V.shape == W.shape == (g[0], F, (nt_lookback + g[3] + g[4]) // 32)
    (freqs, i) = (channel_frequencies(config), V.shape[2] // 2)
    assert (freqs.shape == (F,)) and (np.diff(freqs) < 0).all() and np.isclose(freqs.mean(), 1.5*lo, rtol=1.0e-12)
    assert (W[:, :, i] > 0).all() and np.allclose(V[:, :, i] * W[:, :, i], (freqs / (lo * np.sqrt(2)))**d['alpha'], rtol=1.0e-5, atol=0)

    other = CautiousVarianceEstimator(make_params(1, 64, 64, 1024, 128, dt_sample=CHIME_DT_SAMPLE, nt_node=128, nfreq_intervals=1), 200.0, 1.0, 0.0)
    chain = Pipeline([other, AspirationalVarianceEstimator(make_params(1, 64, 64, 1024, 128, dt_sample=CHIME_DT_SAMPLE), 0.5, 0.15, 0.1, 0.0, 0.0, 0.0)])
    _expect_raise(RuntimeError, PipelineContext, chain, match="AspirationalVarianceEstimator: can't create global 'V', since CautiousVarianceEstimator")


def _check_channel_frequencies(rng):
    """channel_frequencies() with several frequency zones, against a loop, and at CHIME's band."""
    zone_nfreq = [int(n) for n in rng.integers(1, 50, size=int(rng.integers(1, 5)))]
    edges = np.sort(rng.uniform(300, 1500, size=len(zone_nfreq) + 1))
    want = [lo + (i + 0.5) * (hi - lo) / n for (n, lo, hi) in zip(zone_nfreq, edges[:-1], edges[1:]) for i in range(n)]
    assert np.allclose(channel_frequencies(_config(zone_nfreq, edges)), want[::-1], rtol=1.0e-12, atol=0)
    chime = channel_frequencies(_config([16384], CHIME_FREQ_RANGE))
    assert np.allclose(chime[[0, 1, 16383]], [800 - 400/32768, 800 - 3*400/32768, 400 + 400/32768], rtol=1.0e-12, atol=0)


def _check_refusals():
    """The constructor's refusals, on fixed small cases."""
    g = (2, 128, 8, 32*41, 32)
    ok = dict(dt_sample=CHIME_DT_SAMPLE, nt_node=512, nfreq_intervals=1, max_drift=0.5, max_sigma=0.15, min_V_local=0.1, min_V_band=3.0e-4, alpha=-1.0,
              prelude_timescale=60.0, freq_range=CHIME_FREQ_RANGE)
    make = lambda g=g, **kw: (lambda: make_transform(AspirationalVarianceEstimator, g, **{**ok, **kw}))
    assert make()().line_halfwidth == 25
    make(min_V_local=0.0, min_V_band=0.0, prelude_timescale=0.0, nt_node=0, nfreq_intervals=0)()
    (nan, inf) = (float('nan'), float('inf'))
    for (k, bad) in (('dt_sample', 0.0), ('dt_sample', nan), ('max_drift', 0.0), ('max_drift', inf), ('max_sigma', 0.0), ('min_V_local', 1.0),
                     ('min_V_local', -0.1), ('min_V_band', nan), ('alpha', nan), ('prelude_timescale', -1.0), ('nt_node', 48),
                     ('nt_node', -32), ('max_drift', 30.0), ('freq_range', (800.0, 400.0)), ('freq_range', (0.0, 400.0))):
        what = {'freq_range': 'zone_freq_edges', 'nt_node': 'nt_'}.get(k, k)
        _expect_raise(RuntimeError, make(**{k: bad}), match=what)
    _expect_raise(RuntimeError, make(nt_node=544), match='too short')                 # one vbin more than the block has
    _expect_raise(RuntimeError, make(max_drift=0.1), match='too short')
    _expect_raise(RuntimeError, make((2, 96, 6, 32*41, 32)), match='nfreq')
    _expect_raise(RuntimeError, make((2, 1088, 68, 32*41, 32), freq_range=(400.0, 426.0)), match='too narrow')
    _expect_raise(TypeError, make(alpha='-1'))


def test_aspirational_variance_estimator_yaml(iteration=0, rng=None):
    """The yaml form, with random parameters, and the order of the channels. On iteration 0 also the refusals."""
    rng = _default_rng(rng)
    _check_yaml(rng)
    _check_channel_frequencies(rng)
    if iteration == 0:
        _check_refusals()
