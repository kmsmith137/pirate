"""Randomized unit tests for IntensityVarianceEstimator.

Dispatched from ``python -m pirate_frb test --vibe``.

``test_intensity_variance_estimator()`` runs a random stream of chunks through the CUDA kernels, and compares every
chunk with ReferenceIntensityVarianceEstimator: see the comment above check_estimator_stream().

``test_intensity_variance_estimator_yaml()`` checks the yaml form, and the refusals.
"""

import numpy as np
import yaml

from ..pipeline import Pipeline
from . import IntensityVarianceEstimator, ReferenceIntensityVarianceEstimator
from ..tests.pipeline_testutils import (ToyGlobalSource, default_rng as _default_rng, expect_raise, fill_masked_samples, init_context, make_context,
                                        make_params, make_plan, run_batch)
from .testutils import make_transform
from ..pipeline.utils import pack_rfi_mask, transform_from_yaml_dict, yaml_string
from .utils import CHIME_DT_SAMPLE


EPS32 = float(np.finfo(np.float32).eps)

# The largest error of line_V, in units of EPS32 times the amplification factor of the reference. (In 600 streams, it was at most 3.1.)
TOL_V = 10


# ------------------------------------------------------------------------------------------------
#
# The random stream


def random_mask(rng, nfreq_coarse, nt):
    """A random RFI mask (True = good), shape (nfreq_coarse, nt), for one beam.

    It has what the estimator treats in a special way: vbins (32 samples) with 0, 1 or 2 good samples, short runs of good
    vbins in a gap, and channels that are masked all the time. In a few percent of the draws, everything is masked."""
    nvbin = nt // 32
    p = np.clip(rng.uniform(-0.05, 1.5), 0.0, 1.0)
    good = rng.uniform(size=(nfreq_coarse, nt)) < p

    # In some vbins, only 0 to 3 good samples.
    few = rng.uniform(size=(nfreq_coarse, nvbin)) < rng.choice([0.0, 0.1, 0.5])
    keep = rng.uniform(size=(nfreq_coarse, nt)) < (rng.uniform(0, 3) / 32)
    good &= keep | ~np.repeat(few, 32, axis=1)

    # Gaps, in one channel or in all channels: whole vbins, with a random duty cycle.
    if rng.uniform() < 0.6:
        n = 1 if (rng.uniform() < 0.3) else nfreq_coarse
        length = int(rng.integers(1, 40))
        on = rng.uniform(size=(n, nvbin // length + 2)) < rng.uniform(0.2, 0.9)
        shift = int(rng.integers(0, length))
        good &= np.repeat(np.repeat(on, length, axis=1)[:, shift:(shift + nvbin)], 32, axis=1)

    return good & (rng.uniform(size=(nfreq_coarse, 1)) >= rng.choice([0.0, 0.3]))


def random_estimator_stream(rng):
    """A random transform and a random stream of chunks, for check_estimator_stream(), as a dict.

    - ``geometry``: (nbeams, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding).
    - ``args``: the other constructor arguments.
    - ``intensity``: float32, shape (nbeams, nfreq, nchunks*nt_unpadded + nt_postpadding), the whole stream.
    - ``masks``: one array (nbeams, nfreq_coarse, nt_padded) per chunk, bool (True = good). Where the arrays of two chunks overlap (the
      postpadding of the first), their masks are different, as in a real chain.

    The noise of each channel has a random rms, which drifts and can jump. Some channels are dead: their noise is much lower, or
    exactly zero. In some streams, a few good samples are NaN or infinite."""
    dt = float(rng.uniform(0.5e-3, 2.0e-3))
    max_drift = float(rng.uniform(0.5, 2.0))
    halfwidth = round(0.4 / (max_drift * 32 * dt))

    nbeams = int(rng.integers(1, 3))
    nfreq = 64 * int(rng.integers(1, 9))
    nfreq_coarse = nfreq // int(rng.choice([1, 4, 16, 64]))
    nlook = int(rng.integers(0, 17))
    nvbin = nlook + halfwidth + int(rng.integers(0, 40)) * int(rng.integers(0, 2))       # often the shortest that is allowed
    npost = int(rng.integers(0, 33)) * int(rng.uniform() < 0.8)
    (U, P) = (32 * nvbin, 32 * npost)

    # The local median covers between 1/2 and 40 times nfreq_per_group channels. (Less than 1 is increased to 1.)
    channel_MHz = 25.0 / (64 * 2.0**rng.uniform(-1.0, 5.3))
    lo = float(rng.uniform(300, 600))
    args = dict(dt_sample=dt, nt_lookback=32*nlook, max_drift=max_drift, max_sigma=float(rng.uniform(0.08, 0.5)),
                min_V_local=float(rng.uniform(0.01, 0.6)) * int(rng.uniform() < 0.8),
                min_V_band=float(10**rng.uniform(-4, -0.3)) * int(rng.uniform() < 0.8),
                freq_range=(lo, lo + nfreq * channel_MHz))

    nchunks = 3
    T = nchunks * U + P
    rms = 10.0**rng.uniform(-1, 1, size=(nbeams, nfreq, 1)) * np.exp(rng.uniform(-1, 1) * np.linspace(-1, 1, T))
    rms = np.where(np.arange(T) < rng.integers(0, T), rms, rms * rng.choice([1.0, 0.3, 3.0], size=(nbeams, nfreq, 1)))
    dead = rng.uniform(size=(nbeams, nfreq, 1)) < rng.choice([0.0, 0.2, 0.7, 1.0], p=[0.3, 0.3, 0.3, 0.1])
    rms = np.where(dead, rms * 10.0**rng.uniform(-3, 0, size=(nbeams, nfreq, 1)), rms)
    intensity = rms * (rng.normal(size=(nbeams, nfreq, T)) + rng.uniform(-50, 50, size=(nbeams, nfreq, 1)))
    intensity = np.where(dead & (rng.uniform(size=dead.shape) < 0.3), 0.0, intensity).astype(np.float32)

    # The final mask of the whole stream, and other masks for the postpadding.
    final = np.stack([random_mask(rng, nfreq_coarse, T) for _ in range(nbeams)])
    masks = []
    for k in range(nchunks):
        m = final[:, :, (k*U):((k+1)*U + P)].copy()
        m[:, :, U:] &= (rng.uniform(size=m[:, :, U:].shape) < 0.9)
        masks.append(m)

    if rng.uniform() < 0.3:
        bad = rng.uniform(size=intensity.shape) < 1.0e-4
        intensity[bad] = rng.choice(np.array([np.nan, np.inf, -np.inf], dtype=np.float32), size=int(bad.sum()))

    return dict(geometry=(nbeams, nfreq, nfreq_coarse, U, P), args=args, intensity=intensity, masks=masks)


# ------------------------------------------------------------------------------------------------
#
# check_estimator_stream(): the kernels on a stream of chunks, against the reference on one long array.
#
# The reference's S and nu of chunk k are computed from all of the data from the start of the stream to the end of the
# chunk's postpadding, with the mask that each chunk had at the end. So a transform that keeps the wrong state fails.
#
#   - line_V, which is V before the test for dead channels, agrees within the rounding errors of float32. (The reference says how much
#     they are amplified.)
#   - The medians are EXACTLY those that sorting gives for the kernels' line_V.
#   - V is EXACTLY what the reference gives for the kernels' line_V.
#
# A vbin whose sigma, or line_V, is so close to a threshold that rounding decides is not compared.


def _launch(t, ctx, intensity, rfi_mask, ichunk):
    """One chunk. The arguments are cupy arrays. Checks that the launch doesn't change them. Returns (V, line_V, local median, band median) as numpy arrays."""
    import cupy as cp

    with run_batch(ctx, intensity, rfi_mask, ichunk=ichunk) as b:
        t.launch(ctx)
        ret = [cp.asnumpy(a) for a in (ctx.get_global('V'), ctx[t.pa_line_V], ctx[t.pa_local_median], ctx[t.pa_band_median])]
    assert (b.intensity.view(cp.uint32) == intensity.view(cp.uint32)).all() and (b.rfi_mask == rfi_mask).all(), \
        f'intensity variance estimator: the input has changed, chunk {ichunk}, shape {intensity.shape}'
    return ret


def check_estimator_stream(prob, measure=None):
    """Run one random_estimator_stream() through IntensityVarianceEstimator, and check it.

    See the section comment. With ``measure`` (a list), append a record per (chunk, beam) instead of asserting the
    tolerance of line_V."""
    import cupy as cp

    (B, F, C, U, P) = g = prob['geometry']
    args = prob['args']
    refargs = [args[k] for k in ('dt_sample', 'nt_lookback', 'max_drift', 'max_sigma', 'min_V_local', 'min_V_band', 'freq_range')]
    (t, plan) = make_transform(IntensityVarianceEstimator, g, nt_node=args['nt_lookback'], nfreq_intervals=int(args['nt_lookback'] > 0),
                               **{k: v for (k, v) in args.items() if k != 'nt_lookback'})
    ref = ReferenceIntensityVarianceEstimator(F, U, P, *refargs)
    ctx = make_context(t, plan)
    assert (t.line_halfwidth, t.nfreq_local) == (ref.line_halfwidth, min(ref.nfreq_local, 2*F))
    pstate = ref.initial_pstate()

    for (k, good) in enumerate(prob['masks']):
        intensity = prob['intensity'][:, :, (k*U):((k+1)*U + P)]
        x = cp.asarray(fill_masked_samples(_default_rng(), intensity, np.repeat(good, F//C, axis=1)))
        (V, line_V, local, band) = _launch(t, ctx, x, cp.asarray(pack_rfi_mask(good)), k)

        for b in range(B):
            where = f'chunk {k}, beam {b}, geometry={g}, args={args}'

            # The reference, on the whole stream so far. Before the stream, S = nu = 0.
            long_good = np.concatenate([q[b, :, :U] for q in prob['masks'][:k]] + [good[b]], axis=1)
            Snu = np.stack(ref.powers(prob['intensity'][b, :, :((k+1)*U + P)], long_good))
            Snu = np.concatenate([ref.initial_pstate(), Snu], axis=2)[:, :, (k * ref.nvbin_unpadded):]
            (Vr, sigma, limited, amplification) = ref.line(*Snu)
            if b == 0:      # ReferenceIntensityVarianceEstimator.apply() is the same, chunk by chunk
                (V1, pstate) = ref.apply(intensity[b], good[b], pstate)
                assert np.array_equal(V1, ref.select(Vr, *ref.medians(Vr))), f'intensity variance estimator: the reference disagrees with itself, {where}'

            tol = TOL_V * EPS32 * amplification
            skip = np.abs(sigma / t.max_sigma - 1) < TOL_V * EPS32 * 100          # not compared

            v = line_V[b]
            assert np.array_equal((v > 0)[~skip], (Vr > 0)[~skip]), f'intensity variance estimator: line_V is 0 at the wrong vbins, {where}'
            err = np.abs(v - Vr) / np.where(Vr > 0, Vr, 1.0) * ~skip
            if measure is None:
                assert (err <= tol).all(), f'intensity variance estimator: line_V: error {err.max():.3g}, {(err / np.maximum(tol, EPS32)).max():.3g} times the tolerance, {where}'

            # The medians of the kernels' line_V, and the test for dead channels.
            (lr, br) = ref.medians(v)
            assert np.array_equal(local[b], lr) and np.array_equal(band[b, 0], br), f'intensity variance estimator: wrong median, {where}'
            want = ref.select(v, lr, br)
            lr = np.repeat(lr, 64, axis=0)
            near = np.zeros(v.shape, dtype=bool)
            for threshold in (t.min_V_local * lr, t.min_V_band * br):
                near |= (v > 0) & (np.abs(v - threshold) <= 4 * EPS32 * threshold)
            assert np.array_equal(V[b][~near], want[~near]), f'intensity variance estimator: wrong V, {where}'
            assert ((V[b] == v) | (V[b] == 0))[near].all(), f'intensity variance estimator: wrong V at a threshold, {where}'

            if measure is not None:
                nu = Snu[1][:, ref.line_halfwidth:]
                measure.append(dict(
                    k=k, beam=b, err=float((err / np.maximum(EPS32 * amplification, EPS32)).max()), amplification=float(amplification.max()),
                    usable=(v > 0).mean(), empty=not (v > 0).any(), skipped=skip.mean(), near=near.mean(),
                    sigma_rule=((nu > 0) & (v == 0)).any(), local_rule=((v > 0) & (v < t.min_V_local * lr)).any(),
                    band_rule=((v > 0) & (v < t.min_V_band * br) & (v >= t.min_V_local * lr)).any(),
                    limited=limited.any()))


def test_intensity_variance_estimator(iteration=0, rng=None):
    """One random stream of chunks through the kernels, against the reference."""
    check_estimator_stream(random_estimator_stream(_default_rng(rng)))


# ------------------------------------------------------------------------------------------------
#
# The yaml form, and the refusals.


def _check_yaml(rng):
    """The yaml form: a round trip through text, and what the reader refuses.

    The params supply nt_lookback. Also: in a pipeline, the prelude's length, the shape of V, and the refusal of a second
    transform that creates 'V'."""
    import cupy as cp

    F = 64 * int(rng.integers(1, 9))
    g = (int(rng.integers(1, 3)), F, F // int(rng.choice([1, 16])), 32 * int(rng.integers(42, 80)), 32)
    nt_lookback = 32 * int(rng.integers(0, 17))
    d = {'class_name': 'IntensityVarianceEstimator', 'max_drift': float(rng.uniform(0.5, 1.0)),
         'max_sigma': float(rng.uniform(0.1, 0.3)), 'min_V_local': float(rng.uniform(0, 0.1)), 'min_V_band': float(rng.uniform(0, 0.1))}
    assert yaml.safe_load(yaml_string(d)) == d

    lo = float(rng.uniform(300, 600))
    params = make_params(*g[3:], nt_node=nt_lookback, nfreq_intervals=int(nt_lookback > 0))
    t = transform_from_yaml_dict(d, params)
    assert isinstance(t, IntensityVarianceEstimator) and (t.to_yaml_dict() == d)
    assert t.nt_lookback == nt_lookback

    k = str(rng.choice([k for k in d if k != 'class_name']))
    expect_raise(ValueError, transform_from_yaml_dict, {q: v for (q, v) in d.items() if q != k}, params, match=k)

    chain = Pipeline([t])
    plan = make_plan(*g, freq_range=(lo, 2*lo))
    ctx = make_context(chain, plan)
    assert chain.prelude_timescale == t.prelude_timescale == 0
    assert (t.dt_sample, t.freq_range) == (CHIME_DT_SAMPLE, (lo, 2*lo))
    x = rng.normal(size=(g[0], F, g[3] + g[4])).astype(np.float32)
    with run_batch(ctx, x, np.full((g[0], g[2], (g[3] + g[4]) // 32), 0xffffffff, dtype=np.uint32), ichunk=0) as b:
        chain.launch(ctx)
        V = cp.asnumpy(ctx.get_global('V'))
    assert V.shape == (g[0], F, (nt_lookback + g[3] + g[4]) // 32)
    assert (np.abs(V[:, :, V.shape[2] // 2] - 1) < 0.5).all()                 # noise with variance 1, and 800 or more samples per channel

    other = ToyGlobalSource(make_params(1024, 128), {'V': ((64, 36), 'float32')})
    chain = Pipeline([other, IntensityVarianceEstimator(make_params(1024, 128), 0.5, 0.15, 0.1, 0.0)])
    expect_raise(RuntimeError, init_context, chain, make_plan(1, 64, 64, 1024), match="IntensityVarianceEstimator: can't create global 'V', since ToyGlobalSource")


def _check_refusals():
    """What the constructor and the second stage of the initialization refuse, on fixed small cases."""
    g = (2, 128, 8, 32*41, 32)
    ok = dict(nt_node=512, nfreq_intervals=1, max_drift=0.5, max_sigma=0.15, min_V_local=0.1, min_V_band=3.0e-4)
    make = lambda g=g, **kw: (lambda: make_transform(IntensityVarianceEstimator, g, **{**ok, **kw}))
    (t, plan) = make()()
    init_context(t, plan)
    assert t.line_halfwidth == 25
    init_context(*make(min_V_local=0.0, min_V_band=0.0, nt_node=0, nfreq_intervals=0)())
    (nan, inf) = (float('nan'), float('inf'))
    for (k, bad) in (('max_drift', 0.0), ('max_drift', inf), ('max_sigma', 0.0), ('min_V_local', 1.0),
                     ('min_V_local', -0.1), ('min_V_band', nan), ('nt_node', 48),
                     ('nt_node', -32)):
        what = 'nt_' if (k == 'nt_node') else k
        expect_raise(RuntimeError, make(**{k: bad}), match=what)
    for (args, match) in ((make(max_drift=30.0), 'max_drift'), (make(nt_node=544), 'too short'),       # one vbin more than the chunk has
                          (make(max_drift=0.1), 'too short'), (make((2, 96, 6, 32*41, 32)), 'nfreq'),
                          (make((2, 1088, 68, 32*41, 32), freq_range=(400.0, 426.0)), 'too narrow')):
        expect_raise(RuntimeError, init_context, *args(), match=match)
    expect_raise(TypeError, make(max_drift='0.5'))


def test_intensity_variance_estimator_yaml(iteration=0, rng=None):
    """The yaml form, with random parameters. On iteration 0 also the refusals."""
    rng = _default_rng(rng)
    _check_yaml(rng)
    if iteration == 0:
        _check_refusals()
