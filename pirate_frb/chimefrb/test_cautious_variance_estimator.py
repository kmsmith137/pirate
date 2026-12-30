"""Randomized unit tests for CautiousVarianceEstimator.

Dispatched from ``python -m pirate_frb test --cfrb``.

``test_cautious_variance_estimator()`` runs random chains of blocks through the CUDA kernels, and compares every block
with ReferenceCautiousVarianceEstimator: see the comment above check_estimator_chain(). The chains contain what the
estimator must survive: NaN and infinity under the mask, and fits that fail, for one of three reasons.

``test_cautious_variance_estimator_yaml()`` checks the yaml form, the refusals, and how the transform behaves in a
pipeline.
"""

import numpy as np
import yaml

from . import CautiousVarianceEstimator, MaskFillingJointDetrender, Pipeline, PipelineContext, ReferenceCautiousVarianceEstimator
from .test_bonsai_mask_filling_kernel import TOL_VD, random_state
from .test_joint_detrender import (EPS32, LARGE_EVERY, KernelWindow, LargeKernelWindow, kernel_tolerance,
                                   random_kernel_problem, random_large_shape)
from .test_mask_filling_joint_detrender import random_rates
from .test_pipeline import _expect_raise
from .testutils import default_rng as _default_rng, make_context
from .utils import CHIME_DT_SAMPLE, pack_rfi_mask, transform_from_yaml_dict, yaml_string


# ------------------------------------------------------------------------------------------------
#
# The kernels against the reference.
#
# check_estimator_chain() checks three things, for every block and beam of a random_estimator_problem():
#
#   - THE SUMS OF SQUARES, against those of the reference's exact fit, on well-constrained windows (KernelWindow). The
#     kernels' residual differs from the exact one by a vector e, whose length is at most kernel_tolerance() of
#     test_joint_detrender.py. The square root of a sum of squares is the length of a vector, too. So if q is the square
#     root of the sum of one (channel, segment), and q' that of the reference, then the sum of (q - q')^2 is at most |e|^2.
#
#   - THE RUNNING VARIANCE V, against the reference's recursion on the KERNELS' sums, within float32 rounding. This is
#     done for all windows.
#
#   - THE TWO TOGETHER: V at the end of the block, against a reference that has seen only the input since the first
#     block. V is a weighted mean of squares, so sqrt(V) is the length of a vector as well, and the same argument
#     gives a bound (see the code). A window that is not well constrained has no reference: then the reference's V is set
#     to the kernels'. (The same with OVERFLOW_CORRECTION, where a tiny error of a sum can decide whether it counts.)
#
# And in every launch: intensity and mask are unchanged, bit for bit; V is repeated in the postpadding.
#
# A fit FAILS because the test says so (force_fail), because a good sample is NaN or infinite, or because the solver doesn't
# converge (in some chains it may do one iteration only). In all cases the sums must be 0, V must be held, and the next block
# must be fitted without a lookback. The reference works with the test's own copy of the lookback, so a wrong one shows in the sums.


# A corrected sum of squares that overflows float32 counts as masked. With this correction, and noise of rms 1, that
# happens in about half of the segments without masked samples: a sum of 34 or more overflows.
OVERFLOW_CORRECTION = 1.0e37


def random_estimator_problem(rng, shape=None):
    """A random chain of blocks for check_estimator_chain().

    It is a random_kernel_problem() of test_joint_detrender.py, which has NaN, infinity and 1e30 under
    the mask, with these additions:

    - ``var_weight``; ``variance_correction``, in [0.5, 2], or OVERFLOW_CORRECTION in a tenth of the draws; ``maxiter``, 1 in
      some draws;
    - ``state``, the initial V and D (zero or random), shape (nbeams, 2, nfreq);
    - ``force_fail``, bool (nblocks, nbeams), the fits to treat as failed; and ``bad``, the same shape, the beams that got
      a NaN or infinity at a good sample."""
    prob = random_kernel_problem(rng, shape)
    (B, F) = (prob['nbeams'], prob['nfreq'])
    n = len(prob['blocks'])
    prob['var_weight'] = random_rates(rng)[0]
    prob['variance_correction'] = float(rng.uniform(0.5, 2.0)) if (rng.uniform() < 0.9) else OVERFLOW_CORRECTION
    prob['maxiter'] = 1 if (rng.uniform() < 0.15) else None
    prob['state'] = np.stack([random_state(rng, np.ones(F))[:2] for _ in range(B)])
    prob['force_fail'] = (rng.uniform(size=(n, B)) < 0.15) & (rng.uniform() < 0.5)

    bad = (rng.uniform(size=(n, B)) < 0.15) & (rng.uniform() < 0.5)
    for (k, (intensity, good)) in enumerate(prob['blocks']):
        for b in range(B):
            bad[k, b] = bad[k, b] and good[b].any()
            if bad[k, b]:
                (c, t) = np.argwhere(good[b])[int(rng.integers(0, good[b].sum()))]
                rf = F // good.shape[1]
                intensity[b, c*rf + int(rng.integers(0, rf)), t] = rng.choice([np.nan, np.inf, -np.inf])
    prob['bad'] = bad
    return prob


def estimator_from_rate(geom, var_weight, variance_correction, maxiter=None):
    """A CautiousVarianceEstimator with the given rate per segment.

    It is constructed from the timescale that gives this rate; geom = (nbeams, nfreq, nfreq_rfi,
    nt_unpadded, nt_postpadding, nt_node, nfreq_intervals)."""
    dt = 1.0e-3
    t = CautiousVarianceEstimator(*geom[:5], dt, *geom[5:], dt * (32.0 / var_weight)**1.5, variance_correction, 0.0, maxiter=maxiter)
    assert np.isclose(t.var_weight, var_weight, rtol=1.0e-12)
    return t


def check_estimator_chain(prob, window=KernelWindow, measure=None):
    """Run one random_estimator_problem() through CautiousVarianceEstimator, and check it.

    It is checked against the reference (see the section comment). ``window``: KernelWindow, or
    LargeKernelWindow for a problem of one of LARGE_SHAPES. With ``measure`` (a list), append a
    record per (block, beam) instead of asserting the tolerances."""
    import cupy as cp

    (B, F, C, U, P, h, nf) = geom = tuple(prob[k] for k in ('nbeams', 'nfreq', 'nfreq_rfi', 'nt_unpadded', 'nt_postpadding',
                                                           'nt_node', 'nfreq_intervals'))
    (nu, vw, corr) = (U // 32, prob['var_weight'], prob['variance_correction'])
    t = estimator_from_rate(geom, vw, corr, prob['maxiter'])
    ref = ReferenceCautiousVarianceEstimator(F, U, P, h, nf, vw, corr, joint_fit=window.joint_fit)
    ctx = make_context(t)
    ctx[t.pa_state][...] = cp.asarray(prob['state'])
    look = [ref.initial_pstate()['look'] for _ in range(B)]
    state = prob['state'].astype(np.float64)           # the reference's V and D since the first block
    err2 = np.zeros(B)                                 # the bound for the squared distance from the kernels' (third check)
    counts = lambda: [cp.asnumpy(c) for c in (t.flag_counts, t.iteration_counts, t.failed_counts)]

    for (k, (intensity, good)) in enumerate(prob['blocks']):
        (x, m) = (cp.asarray(intensity), cp.asarray(pack_rfi_mask(good)))
        (x0, m0, ve0, c0) = (x.copy(), m.copy(), cp.asnumpy(ctx[t.pa_state]).astype(np.float64), counts())
        force = prob['force_fail'][k]
        sums = cp.asnumpy(t.launch_for_test(x, m, ctx, force_fail=(force if force.any() else None))).astype(np.float64)
        (flags, iters, failed) = [c1 - c for (c1, c) in zip(counts(), c0)]
        (V, ve) = (cp.asnumpy(a).astype(np.float64) for a in (ctx.get_global('V'), ctx[t.pa_state]))
        assert (x.view(cp.uint32) == x0.view(cp.uint32)).all() and (m == m0).all(), f'variance estimator: the input has changed, {geom}'
        assert (V[:, :, nu:] == ve[:, 0, :, None]).all() and (V[:, :, nu-1] == ve[:, 0]).all(), \
            f'variance estimator: V in the postpadding or at the block end is not the state, {geom}'

        for b in range(B):
            bad = prob['bad'][k, b]
            fail = bool(force[b] or failed[b])
            where = (f"block {k}, beam {b} ({prob['kinds'][b]}), geom={geom}, var_weight={vw:.3g}, maxiter={prob['maxiter']},"
                     f' force_fail={force[b]}, NaN or infinity: {bad}, failed={failed[b]}')
            rec = dict(k=k, beam=b, bad=bad, forced=force[b], failed=failed[b], fail=fail)
            assert failed[b] <= flags[b], f'variance estimator: an unflagged fit failed, {where}'
            assert failed[b] or not bad, f'variance estimator: the fit of bad data has not failed, {where}'

            def compare(name, err, tol):
                rec[name] = err / tol
                if measure is None:
                    assert err <= tol, f'variance estimator: {name}: error {err:.3g} > tolerance {tol:.3g}, {where}'

            rec['look_dropped'] = (k > 0) and not look[b][1].any()
            (d, w) = ref.jd.window(intensity[b], good[b], look[b])
            look[b] = ref.next_look(d, w, fail)
            (_, ngood) = ref.squares(0*w, w)

            # The running variance.
            (Vr, ver) = ref.running_variance(sums[b], ngood, ve0[b], fail)
            rec['overflow'] = (not fail) and bool((sums[b] * corr > np.finfo(np.float32).max).any())
            tol = TOL_VD * EPS32 * (1 + nu)
            compare('V from the sums', float((np.abs(V[b] - Vr) / np.maximum(Vr, 1.0e-300)).max()), tol)
            compare('D', float((np.abs(ve[b, 1] - ver[1]) / np.maximum(ver[1], 1.0e-300)).max()), tol)
            if fail:
                assert (V[b] == ve0[b, 0][:, None]).all(), f'variance estimator: V has changed although the fit failed, {where}'
                assert (sums[b] == 0).all(), f'variance estimator: the sums of squares are not 0 although the fit failed, {where}'

            # The sums, and everything together. After a failure the reference doesn't need its fit.
            win = None if fail else window(d, w, h, nf)
            rec['well'] = well = (win is not None) and win.well
            sums_r = np.zeros((F, nu))
            if well:
                (sums_r, _) = ref.squares(win.out, w)
                etol = kernel_tolerance(win, bool(flags[b]), int(iters[b]))
                compare('sums of squares', float(np.sqrt(((np.sqrt(sums[b]) - np.sqrt(sums_r))**2).sum())), etol)
            if (well or fail) and (corr < OVERFLOW_CORRECTION):
                state0 = state[b].copy()
                (_, state[b]) = ref.running_variance(sums_r, ngood, state0, fail)
                if (k == 0) and (b == 0) and not bad:       # ReferenceCautiousVarianceEstimator.apply() is these steps
                    (_, pstate) = ref.apply(intensity[b], good[b], dict(ref.initial_pstate(), state=state0), fail)
                    assert np.array_equal(pstate['look'], look[b]) and np.allclose(pstate['state'], state[b], rtol=1.0e-9, atol=0)
                err2[b] += 0.0 if fail else etol**2
                # c V = (the squares r^2 since the first block, each times a factor between 0 and 1) + (a term from the initial V)
                c = 32 * state[b, 1] / (corr * vw)
                err = np.sqrt((c * (np.sqrt(ve[b, 0]) - np.sqrt(state[b, 0]))**2).sum())
                compare('V since the first block', float(err), float(np.sqrt(err2[b]) + (k+1) * tol * np.sqrt((c * state[b, 0]).sum()) + 1.0e-300))
            else:
                (state[b], err2[b]) = (ve[b], 0.0)
            if measure is not None:
                measure.append(rec)


def test_cautious_variance_estimator(iteration=0, rng=None):
    """One random chain of blocks through the kernels, against the reference.

    On one iteration in LARGE_EVERY, also one of LARGE_SHAPES."""
    rng = _default_rng(rng)
    check_estimator_chain(random_estimator_problem(rng))
    if (iteration % LARGE_EVERY) == 0:
        check_estimator_chain(random_estimator_problem(rng, random_large_shape(rng)), window=LargeKernelWindow)


# ------------------------------------------------------------------------------------------------
#
# The yaml form, the refusals, and the transform in a pipeline.


def _check_yaml(rng):
    """The yaml form: a round trip through text, and what the reader refuses.

    The reader supplies dt_sample, and refuses the dict without it, or with a missing key. In a
    pipeline: the prelude's length, and the refusal of a second transform that creates 'V'."""
    g = (int(rng.integers(1, 3)), 64, int(rng.choice([4, 64])), 32 * int(rng.integers(1, 5)), 32)
    dt = float(rng.uniform(0.5e-3, 1.5e-3))
    d = {'class_name': 'CautiousVarianceEstimator', 'nt_node': 32, 'nfreq_intervals': int(rng.integers(1, 4)),
         'variance_timescale': float(rng.uniform(100.0, 500.0)), 'variance_correction': float(rng.uniform(0.9, 1.1)),
         'prelude_timescale': float(rng.uniform(0.0, 500.0))}
    assert yaml.safe_load(yaml_string(d)) == d

    t = transform_from_yaml_dict(d, *g, dt_sample=dt)
    assert isinstance(t, CautiousVarianceEstimator) and (t.to_yaml_dict() == d) and (t.dt_sample == dt) and (t.seed is None)
    _expect_raise(ValueError, transform_from_yaml_dict, d, *g, match='dt_sample=')
    k = str(rng.choice([k for k in d if k != 'class_name']))
    _expect_raise(ValueError, transform_from_yaml_dict, {q: v for (q, v) in d.items() if q != k}, *g, dt_sample=dt, match=k)

    chain = Pipeline([t])
    assert chain.prelude_timescale == t.prelude_timescale == d['prelude_timescale']
    assert PipelineContext(chain).has_global('V')

    g = (1, 64, 64, 128, 32)
    filler = MaskFillingJointDetrender(*g, dt, 32, 1, 200.0, 400.0, 400.0, 0.02, 0)
    chain = Pipeline([filler, transform_from_yaml_dict(d, *g, dt_sample=dt)])
    _expect_raise(RuntimeError, PipelineContext, chain, match="CautiousVarianceEstimator: can't create global 'V', since MaskFillingJointDetrender")


def _check_refusals():
    """The constructor's refusals, on fixed small cases."""
    g = (2, 64, 64, 96, 32)
    ok = dict(dt_sample=CHIME_DT_SAMPLE, nt_node=32, nfreq_intervals=1, variance_timescale=200.0, variance_correction=1.0, prelude_timescale=60.0)
    make = lambda g=g, **kw: (lambda: CautiousVarianceEstimator(*g, **{**ok, **kw}))
    make(prelude_timescale=0.0)()
    for (k, bad) in (('dt_sample', 0.0), ('variance_timescale', -1.0), ('variance_correction', 0.0), ('variance_correction', float('nan')),
                     ('variance_correction', float('inf')), ('prelude_timescale', -1.0)):
        _expect_raise(RuntimeError, make(**{k: bad}), match=k)
    _expect_raise(RuntimeError, make(variance_timescale=0.1), match='var_weight')
    _expect_raise(RuntimeError, make((2, 64, 32, 96, 32)), match='16 or 1')
    for (k, bad) in (('nt_node', 48), ('nt_node', 64), ('nfreq_intervals', 0), ('maxiter', 0)):
        _expect_raise(ValueError, make(**{k: bad}), match=k)
    _expect_raise(TypeError, make(variance_correction='1.0'))


def test_cautious_variance_estimator_yaml(iteration=0, rng=None):
    """The yaml form, with random parameters. On iteration 0 also the refusals."""
    _check_yaml(_default_rng(rng))
    if iteration == 0:
        _check_refusals()
