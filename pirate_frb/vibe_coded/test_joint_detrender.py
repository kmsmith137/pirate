"""Randomized unit tests for JointDetrender, with and without weights, and for its numpy reference.

Dispatched from ``python -m pirate_frb test --vibe``.

- check_reference(): ReferenceJointDetrender on a stream of chunks, against exact fits to windows that the test cuts out of the whole stream.
  So the lookback, and what follows from a failed fit, are tested here for all references, since they have the same base class.
- check_kernels(): the CUDA kernels against the reference, on a random stream (check_stream() in joint_fit_testutils.py).
- check_iteration_limit(): with weights, the solver goes on after 16 iterations.
- check_noise(): the variance of the output for noise and weights 1/variance (Monte Carlo).
- check_in_rfi_removal(): inside an RfiMaskPipeline, a failed fit clears the RFI mask of the whole chain.
- check_with_variance_estimator(): the chain with IntensityVarianceEstimator and AspirationalDataWeights, which make the weights.

The fit is tested in test_joint_spline_fit.py, and the yaml form and the arguments in test_joint_fit_transform.py.
"""

import numpy as np

from ..pipeline import Pipeline, RfiMaskPipeline
from . import AspirationalDataWeights, IntensityVarianceEstimator, JointDetrender, JointSplineFitSettings, ReferenceJointDetrender
from .joint_fit_testutils import (LARGE_EVERY, NUM_STREAMS, STREAM_NCHUNKS, ExactFit, check_stream, exact_tolerance, geometry_params, geometry_plan, random_mask,
                                  random_stream, random_weights, read_counters, variance_bound)
from .ReferenceJointSplineFit import RCOND, joint_detrend, per_sample
from ..tests.pipeline_testutils import (assert_same_bits, default_rng, expect_raise, fill_masked_samples, init_context, make_context, make_plan,
                                        run_batch, ToyGlobalSource)
from ..pipeline.utils import pack_rfi_mask


def check_reference(rng):
    """ReferenceJointDetrender on a random stream, with and without weights, and with failed fits.

    The window of chunk k consists of samples k*U - h to (k+1)*U + P of the stream (U = nt_unpadded, P = nt_postpadding, h = nt_node). In its first
    h samples, the mask is that of chunk k-1, or 0 if the fit has failed there."""
    (h, F, nf) = (32, int(rng.integers(1, 13)), int(rng.integers(1, 3)))
    (U, P, nchunks) = (h * int(rng.integers(1, 3)), h * int(rng.integers(0, 3)), 3)
    C = F // int(rng.choice([r for r in (1, 2, 3) if F % r == 0]))
    T = nchunks * U + P
    d = rng.normal(size=(F, h + T)) + rng.uniform(-10, 10, size=(F, 1))                                   # starts h samples before the stream
    masks = [random_mask(rng, str(rng.choice(['well', 'random'])), C, U + P) for _ in range(nchunks)]
    weights = random_weights(rng, nchunks, F, (h + U + P) // 32).astype(np.float64) if (rng.uniform() < 0.7) else [None] * nchunks
    failed = rng.uniform(size=nchunks) < 0.2

    ref = ReferenceJointDetrender(F, U, P, h, nf)
    pstate = ref.initial_pstate()
    m = np.zeros((F, h + T), dtype=bool)                  # the mask of the stream, as far as the chunks are processed
    for k in range(nchunks):
        where = f'ReferenceJointDetrender: chunk {k}, (nfreq, nfreq_coarse, nt_unpadded, nt_postpadding, nfreq_intervals) = {(F, C, U, P, nf)}, failed={failed}'
        (good, W) = (np.repeat(masks[k], F // C, axis=0), weights[k])
        # In the stream d: the window, and the chunk with its postpadding.
        (window, chunk) = (slice(k*U, k*U + h + U + P), slice(k*U + h, k*U + h + U + P))
        m[:, chunk] = good
        x = m[:, window] * (1.0 if (W is None) else per_sample(W))
        (want, lam) = joint_detrend(d[:, window], x, h, nf)
        want = (want * x if (W is not None) else want)[:, h:] * (not failed[k])

        intensity = fill_masked_samples(rng, d[:, chunk].astype(np.float32), good).astype(np.float64)     # junk at the bad samples
        out = ref.apply(np.where(good, d[:, chunk], intensity), masks[k], pstate, W=W, fail=[failed[k]])
        pstate = out['pstate']
        if failed[k]:
            m[:, chunk] = False
        assert np.array_equal(out['good'], masks[k] & (not failed[k])), f'{where}: RFI mask'
        assert (out['x'][x[:, h:] == 0] == 0).all(), f'{where}: not 0 at a bad sample'
        tol = exact_tolerance(lam)
        if tol is not None:
            err = np.abs(out['x'] - want).max() / max(np.abs(x * d[:, window]).max(), 1.0e-300)
            assert err <= tol, f'{where}: error {err:.3g} > {tol:.3g}'


def check_kernels(rng, large=False, measure=None):
    """A random stream, in half of the cases with weights. Its data have an arbitrary unit.

    Where the arrays of two chunks overlap, their weights are different, but 0 at the same places. Before the start of the stream, W isn't 0."""
    s = random_stream(rng, large=large)
    (B, F, C, U, P, h, nf) = s.geometry
    s.data *= 10.0**rng.uniform(-3, 3)

    arrays = {}
    if rng.uniform() < 0.5:
        W = random_weights(rng, B, F, (h + STREAM_NCHUNKS*U + P) // 32)
        arrays['W'] = []
        for k in range(STREAM_NCHUNKS):
            w = W[:, :, (k*U // 32):((h + (k+1)*U + P) // 32)]
            arrays['W'].append((w * np.where(rng.uniform(size=w.shape) < 0.1, rng.uniform(0.5, 2.0), 1.0)).astype(np.float32))

    t = JointDetrender(geometry_params(s.geometry), weights=('W' if arrays else None), settings=JointSplineFitSettings(max_iterations=s.max_iterations))
    check_stream(rng, s, t, lambda joint_fit: ReferenceJointDetrender(F, U, P, h, nf, joint_fit), arrays=arrays, measure=measure)


def _launch_with_weights(x, good, W, geometry, **kwargs):
    """One launch of a JointDetrender with the weights W (.., nfreq, nt_window/32), or without weights if W is None. Returns (output, counters), where the
    counters are from read_counters().

    The global with the weights can have any name."""
    (B, F, C, U, P, h, nf) = geometry
    params = geometry_params(geometry)
    source = ToyGlobalSource(params, {'my_weights': ((F, (h + U + P) // 32), 'float32')})
    source.values['my_weights'] = np.float32(1.0) if (W is None) else W
    t = JointDetrender(params, weights=(None if (W is None) else 'my_weights'), **kwargs)
    chain = Pipeline([source, t])
    ctx = make_context(chain, geometry_plan(geometry))
    with run_batch(ctx, x.astype(np.float32), pack_rfi_mask(good), ichunk=0) as b:
        chain.launch(ctx)
        return (b.intensity.get(), read_counters(t, ctx))


def check_iteration_limit(rng):
    """With few good samples in some mask channels, many fits need more than 16 iterations.

    With weights, the solver goes on, and many converge. Without weights, it stops. Many beams with different masks."""
    (B, h, nf) = (256, int(rng.choice([32, 64])), int(rng.integers(1, 5)))
    (F, U, P) = (16 * int(rng.integers(4, 9)), h * int(rng.integers(2, 6)), h * int(rng.integers(1, 3)))
    g = (B, F, F // 16, U, P, h, nf)
    good = np.stack([random_mask(rng, 'few', F // 16, U + P) for _ in range(B)])
    x = rng.normal(size=(B, F, U + P))
    W = random_weights(rng, B, F, (h + U + P) // 32)
    (_, counts16) = _launch_with_weights(x, good, W, g, settings=JointSplineFitSettings(max_iterations=16))
    (_, counts) = _launch_with_weights(x, good, W, g)
    (_, counts_unweighted) = _launch_with_weights(x, good, None, g)
    assert all(n['iteration_counts'].max() <= 16 for n in (counts16, counts_unweighted)), f'JointDetrender: more than 16 iterations, {g}'
    slow = counts16['limit_counts'] > 0
    if slow.sum() >= 8:                         # (150 draws: 6 to 256 beams, on average 58, and at least one of them goes on to iteration 18)
        assert (counts['iteration_counts'][slow] > 16).any(), f"JointDetrender: at most {counts['iteration_counts'].max()} iterations with weights, {g}"


NOISE_NBEAMS = 192        # beams with the same V, W and mask, and different noise


def check_noise(rng, measure=None):
    """The variance of the output, if the input is noise of variance V, and W = 1/V.

    At a good sample, it is (W^2 V) (1 - P), where P, the leverage, is the part of the noise in this sample that the fit removes.
    It is between 0 and 1, and its sum over all good samples is the number of free parameters of the fit. So

      - the sum of x^2 / (W^2 V) over the good samples of one beam has the chi^2 distribution, with (number of good samples) -
        (number of free parameters) degrees of freedom;
      - the variance of x is at most W^2 V, at every sample.

    The number of free parameters is from the spectrum of the exact fit, whose cost limits the size of the window. One chunk at the start of a stream,
    so the window is just the chunk and its postpadding."""
    (h, nf, B) = (32, int(rng.integers(1, 3)), NOISE_NBEAMS)
    (F, U, P) = (16 * int(rng.integers(nf, 4)), h * int(rng.integers(1, 4)), h)
    (T, C) = (U + P, F // int(rng.choice([1, 16])))
    g = (B, F, C, U, P, h, nf)
    good = rng.uniform(size=(C, T)) < rng.uniform(0.7, 1.0)
    W = random_weights(rng, 1, F, (h + T) // 32)[0]
    x = np.repeat(good, F // C, axis=0) * per_sample(W[:, h//32:].astype(np.float64))
    if not ExactFit(np.zeros((F, T)), x, h, nf, joint=False).well:
        return
    valid = x > 0
    sigma = np.where(valid, 1 / np.sqrt(np.where(valid, x, 1.0)), 0.0)        # sqrt(V)

    (out, counts) = _launch_with_weights(sigma * rng.normal(size=(B, F, T)), np.broadcast_to(good, (B, C, T)), W, g)
    use = (counts['flag_counts'][:, 0] == 0)
    n = int(use.sum())
    if n < 64:
        return
    ratio = (out[use].astype(np.float64)[:, valid] * sigma[valid])**2                     # x^2 / (W^2 V), since W = 1/V

    (_, lam) = joint_detrend(np.zeros((F, T)), x, h, nf)
    (mean, want) = (float(ratio.sum(axis=1).mean()), int(valid.sum()) - int((lam > RCOND).sum()))
    z = (mean - want) / np.sqrt(2 * max(want, 1) / n)
    (largest, bound) = (float(ratio.mean(axis=0).max()), variance_bound(n, int(valid.sum())))
    if measure is not None:
        measure.append(dict(z=float(z), want=want, largest=largest, bound=bound))
        return
    assert abs(z) < 6.5, f'JointDetrender: noise: {mean:.1f} instead of {want} degrees of freedom ({z:.1f} sigma), {g}'
    assert largest < bound, f'JointDetrender: noise: variance {largest:.3g} times W^2 V at a sample, bound {bound:.3g}, {g}'


def check_in_rfi_removal(rng):
    """Inside an RfiMaskPipeline, as in the RFI removal, JointDetrender works on a downsampled copy of the intensity.

    A failed fit then clears the RFI mask of the surrounding chain, and the intensity there is unchanged."""
    (B, C, h) = (3, int(rng.choice([32, 64])), 32)
    (F, U, P) = (C * int(rng.choice([2, 16])), h * int(rng.integers(1, 4)), h)
    t = JointDetrender(geometry_params((B, C, C, U, P, h, int(rng.integers(1, 3)))), settings=JointSplineFitSettings(max_iterations=1))
    chain = RfiMaskPipeline([t])
    good = rng.uniform(size=(B, C, U + P)) >= rng.uniform(0.2, 0.5, size=(B, 1, 1))
    good[0] = True                                         # for this mask, one iteration is enough. For the others it isn't
    d = rng.normal(size=(B, F, U + P)) + rng.uniform(-10, 10, size=(B, F, 1))
    x0 = fill_masked_samples(rng, d.astype(np.float32), np.repeat(good, F // C, axis=1))
    ctx = make_context(chain, make_plan(B, F, C, U))
    with run_batch(ctx, x0, pack_rfi_mask(good), ichunk=0) as b:
        chain.launch(ctx)
        failed = (read_counters(t, ctx)['failed_counts'][:, 0] > 0)
    where = f'JointDetrender in an RfiMaskPipeline, {(B, F, C, U, P)}'
    assert not failed[0] and failed[1:].any(), f'{where}: failed={failed}'
    assert np.array_equal(b.rfi_mask.get(), pack_rfi_mask(good & ~failed[:, None, None])), f'{where}: RFI mask'
    assert_same_bits(b.intensity.get(), x0, f'{where}: the intensity has changed')


def check_with_variance_estimator(rng):
    """The chain of IntensityVarianceEstimator, AspirationalDataWeights and JointDetrender, on two chunks of noise.

    It is refused if the weights are missing, or if the transforms have different splines: the weights must start with the detrender's window. The noise has a different rms and offset in every
    channel. Some channels are dead, and there is a NaN: there, W = 0."""
    (h, F) = (int(rng.choice([128, 256])), 64 * int(rng.integers(2, 5)))
    (B, F, C, U, P) = (int(rng.integers(1, 3)), F, F // int(rng.choice([1, 16])), 1280, 256)
    g = (B, F, C, U, P, h, int(rng.integers(1, 7)))
    (params, plan) = (geometry_params(g), geometry_plan(g))
    make_weights = lambda params: [IntensityVarianceEstimator(params, max_drift=1.0, max_sigma=0.2, min_V_local=0.1, min_V_band=0.0003),
                                   AspirationalDataWeights(params, spectral_index=-1.0)]
    detrender = lambda: JointDetrender(params, weights='W')
    expect_raise(RuntimeError, init_context, detrender(), plan, match="global 'W'")
    expect_raise(RuntimeError, Pipeline, [*make_weights(params.replace(detrender_nt_node=h + 32)), detrender()], match='detrender_nt_node')
    # Without splines, the weights start with the chunk.
    no_splines = params.replace(detrender_nt_node=0, detrender_nfreq_intervals=0)
    expect_raise(RuntimeError, init_context, Pipeline([*make_weights(no_splines), detrender()]), plan, match="global 'W'")

    t = detrender()
    chain = Pipeline([*make_weights(params), t])
    ctx = make_context(chain, plan)
    (rms, offset) = (10.0**rng.uniform(-1, 1, size=(B, F, 1)), rng.uniform(-20, 20, size=(B, F, 1)))
    rms[rng.uniform(size=rms.shape) < 0.1] = 0.0
    where = f'JointDetrender with weights from the variance, geometry={g}'
    for k in range(2):
        x = (rms * rng.normal(size=(B, F, U + P)) + offset).astype(np.float32)
        x[0, int(rng.integers(0, F)), int(rng.integers(0, U))] = np.nan
        good = rng.uniform(size=(B, C, U + P)) < 0.8
        with run_batch(ctx, x, pack_rfi_mask(good), ichunk=k) as b:
            before = read_counters(t, ctx)
            chain.launch(ctx)
            counts = read_counters(t, ctx)
            (x, V, W) = (a.get().astype(np.float64) for a in (b.intensity, ctx.get_global('V'), ctx.get_global('W')))
        flagged = counts['flag_counts'] > before['flag_counts']             # (nbeams, 1): fits that have not converged in this chunk
        (V, W) = (per_sample(a[:, :, h//32:]) for a in (V, W))
        X = W * np.repeat(good, F // C, axis=1)
        assert (x[X == 0] == 0).all() and (np.mean(x[X > 0] != 0) > 0.999), where          # (a residual can be exactly 0 by chance)
        assert (counts['failed_counts'] == 0).all(), f'{where}: a fit has failed'
        n = np.sqrt((X**2 * V).sum(axis=1))                  # the noise of the sum over channels, if there were no fit
        # MEASURED (9000 chunks): at most 8e-4 sigma, and 0.04 in the 0.3% of the chunks where the fit has not converged.
        assert (np.abs(x.sum(axis=1)) <= 3.0e-3 * n)[~flagged[:, 0]].all(), f'{where}: sum over channels {np.abs(x.sum(axis=1)).max(axis=1)} (per beam)'
        r = (x**2).sum() / (X**2 * V).sum()                  # less than 1: with few channels, the fit removes a good part of the noise
        assert 0.1 < r < 1.1, f'{where}: the variance of the output is {r:.3g} times W^2 V'


def test_joint_detrender(iteration=0, rng=None):
    """One random draw of every check (see the module docstring)."""
    rng = default_rng(rng)
    check_reference(rng)
    for _ in range(NUM_STREAMS):
        check_kernels(rng)
    if iteration % LARGE_EVERY == 0:
        check_kernels(rng, large=True)
    check_iteration_limit(rng)
    check_noise(rng)
    check_in_rfi_removal(rng)
    check_with_variance_estimator(rng)
