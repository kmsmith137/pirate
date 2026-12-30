"""Randomized unit tests for the mask-filling joint detrender.

Dispatched from ``python -m pirate_frb test --cfrb``.

``test_mask_filling_recipe()`` checks the numpy reference, ReferenceMaskFillingJointDetrender, against
the theory (notes/detrending.tex, "Mask filling"): for a random mask, variances V and weights W, it forms
the exact covariance matrix of the filled data z and of the output x, by applying the reference's
fits to every unit vector, and compares it with what the theorems say, with projections computed
independently of the reference. This checks every sign, weight and noise variance of the recipe, to
float64 precision and without a simulation.

``test_mask_filling_kernels()`` checks MaskFillingJointDetrender's CUDA kernels against the reference,
stage by stage, on random chains of blocks: see the comment above check_filling_chain().

``test_mask_filling_large()`` does the same at LARGE_SHAPES of test_joint_detrender.py, windows of thousands of
samples and up to about 1000 channels, which reach code paths that small windows do not.

``test_mask_filling_properties()`` checks what follows from the design: the estimator against
BonsaiMaskFillingKernel, real failed fits, and, by a Monte Carlo on the GPU, that the mask is invisible in
the output's variance.

``test_mask_filling_yaml()`` checks the yaml form and the refusals.
"""

import numpy as np
import yaml

from . import BonsaiMaskFillingKernel, MaskFillingJointDetrender
from .ReferenceJointDetrender import RCOND, basis_matrix, gram_matrices, joint_detrend
from .ReferenceMaskFillingJointDetrender import ReferenceMaskFillingJointDetrender, per_sample
from .testutils import (default_rng as _default_rng, draw_within_budget, fill_masked_samples, make_context,
                        random_good_samples)
from .test_bonsai_mask_filling_kernel import random_state, random_stream, state_tolerance
from .test_joint_detrender import (DOCUMENTED_RCOND, EPS, EPS32, KERNEL_MASK_KINDS, LARGE_EVERY, WELL_SPECTRUM_MIN,
                                   DenseProjection, KernelWindow, LargeKernelWindow, _kernel_mask, _unit_diagonal, _unknowns,
                                   float32_tolerance, kernel_mask_probs, kernel_tolerance, random_large_shape)
from .test_pipeline import _expect_raise
from .utils import CHIME_DT_SAMPLE, pack_rfi_mask, transform_from_yaml_dict, unpack_rfi_mask, yaml_string


# ------------------------------------------------------------------------------------------------
#
# The recipe: the exact covariance of the reference's output.


def random_recipe_problem(rng):
    """A random (reference, m, V, W) for check_recipe().

    m is the mask (nfreq, nt_window), bool; V and W are the per-segment variances and weights
    (nfreq, nt_window/32), taken as given. nt_node is 32, with 2 or 3 intervals; at most 1024 samples,
    since the check works with matrices over them.

    V: a level per channel, log-uniform over a factor of 10 to 1e4 (so that a floor drawn in [0.01, 1]
    binds in most draws), times a variation in time of up to a factor of 2; 0 in one channel, one time
    in four (no estimate). W: random in [0, 1] and unrelated from segment to segment, so that the order
    of the two fits of the outer operator matters; a dead channel (0 everywhere) half of the time."""
    nf = int(rng.integers(1, 3))
    F = 4 * int(rng.integers(nf + 1, 4)) if (nf == 1) else 12
    P = 32 * int(rng.integers(0, 2)) if (F <= 8) else 0
    floor = float(np.exp(rng.uniform(np.log(0.01), 0)))
    ref = ReferenceMaskFillingJointDetrender(F, 32, P, 32, nf, var_weight=0.1, w_clamp=0.1, variance_floor=floor)
    nseg = ref.nt_window // 32

    m = random_good_samples(rng, 1, F, ref.nt_window)[0] if (rng.uniform() < 0.3) \
        else (rng.uniform(size=(F, ref.nt_window)) > rng.uniform(0, 0.4))
    V = np.exp(rng.uniform(0, rng.uniform(np.log(10), np.log(1.0e4)), size=(F, 1))) * np.exp(rng.uniform(0, np.log(2), size=(F, nseg)))
    if rng.uniform() < 0.25:
        V[int(rng.integers(0, F))] = 0.0
    W = rng.uniform(0.02, 1, size=(F, nseg))
    if rng.uniform() < 0.5:
        W[int(rng.integers(0, F))] = 0.0
    return (ref, m, V, W)


def _row_projections(x, A):
    """The matrices (nrows, n, n) that fit each row by the columns of A with weights x (nrows, n).

    They come from an SVD per row (independent of ReferenceJointDetrender.row_fits())."""
    out = np.zeros(x.shape + (x.shape[1],))
    for (r, w) in enumerate(np.sqrt(x)):
        B = w[:, None] * A
        norms = np.sqrt((B * B).sum(axis=0))
        ok = (norms > 0)
        if not ok.any():
            continue
        (U, s, Vt) = np.linalg.svd(B[:, ok] / norms[ok], full_matrices=False)
        k = s**2 > DOCUMENTED_RCOND * s[0]**2
        out[r] = (A[:, ok] / norms[ok]) @ (Vt[k].T / s[k]) @ (U[:, k].T * w)
    return out


def _outer_matrix(w, h, nf):
    """The outer operator W D_W^(f) D_W^(t), as a dense matrix over the samples (f, t), f major.

    This is the time fit, then the frequency fit of what it leaves, for weights w (nfreq, nt)."""
    (F, T) = w.shape
    Bt = _row_projections(w, basis_matrix(T, T // h))         # B_W^(t), per channel: (F, T, T)
    Bf = _row_projections(w.T, basis_matrix(F, nf))           # B_W^(f), per sample: (T, F, F)
    (i, j) = (np.arange(F), np.arange(T))
    Dt = np.zeros((F, T, F, T))
    Dt[i, :, i, :] = np.eye(T) - Bt
    Df = np.zeros((F, T, F, T))
    Df[:, j, :, j] = np.eye(F) - Bf
    n = F * T
    left = (w > 0).reshape(n, 1) * Dt.reshape(n, n)           # what the time fit leaves; 0 where w is 0
    return w.reshape(n, 1) * (Df.reshape(n, n) @ left)


# Tolerances of check_recipe(): errors of covariances of order 1 (see there), in float64. The pseudo-
# inverses amplify rounding by the inverse of the smallest eigenvalue they keep, which matters for the
# covariances. MEASURED (400 draws): at most 0.15 of the tolerance, 1e-12 in the median.
RECIPE_TOL = 1.0e-9
RECIPE_KAPPA = 10.0


def check_recipe(ref, m, V, W, failed=False, measure=None):
    """Check the exact covariances of z and x against the notes.

    The data are d = (spline baseline) + noise of variance V. The checks:

      - Proposition R(b): Cov(z) = N + M Delta P^T + P Delta M, with N = diag(V), Delta = Nhat - N, and P
        the masked fit with weights M/Nhat. Where no floor binds, this is N (Theorem E): the mask is
        invisible;
      - Cov(x) = O Cov(z) O^T, for O = W D_W^(f) D_W^(t), a fixed linear map;
      - Theorem E: a spline baseline in d does not reach z;
      - A_f^T x = 0 at every sample, which holds because the frequency fit of O comes last.

    After a failure (``failed``), Cov(z) = N exactly. With ``measure`` (a dict), record each check's (error,
    tolerance) under its name instead of asserting it."""
    (F, T, h, nf) = (ref.nfreq, ref.nt_window, ref.nt_node, ref.nfreq_intervals)
    n = F * T
    state = np.stack([V[:, -1], np.ones(F), W[:, -1]])
    (vbar, w2, var2) = ref.noise_model(V, state)
    zero = np.zeros((F, T))

    # z = Zd d + Zu u: row i of the arrays below is the response to unit vector i.
    e = np.eye(n).reshape(n, F, T)
    zd = ref.fill(ref.fit1(e, m), m, w2, var2, V, zero, failed)
    zu = ref.fill(zero, m, w2, var2, V, e, failed)
    (xd, xu) = (ref.outer(zd, W), ref.outer(zu, W))
    N = per_sample(V).ravel()
    cov = lambda a, b: (a.reshape(n, -1).T * N) @ a.reshape(n, -1) + (b.reshape(n, -1).T @ b.reshape(n, -1)) / 3   # Var(u) = 1/3
    (cov_z, cov_x) = (cov(zd, zu), cov(xd, xu))

    # What it should be. Channels with V = 0 get Nhat = Vbar.
    nhat = per_sample(np.where(V > 0, np.maximum(V, ref.variance_floor * vbar), vbar)).ravel()
    (mv, delta) = (m.ravel(), nhat - N)
    want_z = np.diag(N)
    x2 = np.where(m, (vbar / nhat).reshape(F, T), 0.0)
    if not failed:
        proj = DenseProjection(x2, h, nf)
        P = np.zeros((n, n))
        P[np.ix_(proj.valid, proj.valid)] = (proj.Uk @ proj.Uk.T) * proj.sw[None, :] / proj.sw[:, None]
        cross = P * (delta * mv)[None, :]
        want_z = want_z + cross + cross.T
    O = _outer_matrix(per_sample(W), h, nf)[per_sample(np.arange(T // 32) >= h // 32)[None, :].repeat(F, axis=0).ravel()]
    want_x = O @ want_z @ O.T

    # The conditioning: the smallest eigenvalue kept by any of the fits (relative, unit diagonal).
    lams = [joint_detrend(zero, x, h, nf)[1] for x in (m.astype(float), x2, per_sample(W))]
    kept = [lam[lam > RCOND].min() for lam in lams if lam.size]
    tol = max(RECIPE_TOL, RECIPE_KAPPA * EPS / min(kept, default=1.0))
    if any(((lam > 1.0e-14) & (lam < 1.0e-9)).any() for lam in lams):
        return False              # a direction near the pseudo-inverse's cutoff: which fits keep it is arbitrary

    def check(name, err, tol):
        if measure is not None:
            measure.setdefault(name, []).append((err, tol))
        else:
            assert err <= tol, (f'mask filling recipe: {name}: error {err:.3g} > {tol:.3g} (nfreq={F}, nt_window={T},'
                                f' nfreq_intervals={nf}, variance_floor={ref.variance_floor:.3g}, failed={failed})')

    # Errors relative to the standard deviations, for z those of the noise model; for x, the largest
    # variance, since its frequency fit mixes the channels.
    check('Cov(z)', float((np.abs(cov_z - want_z) / np.sqrt(nhat[:, None] * nhat[None, :])).max()), tol)
    check('Cov(x)', float(np.abs(cov_x - want_x).max() / max(nhat.max(), 1.0e-300)), tol)

    At = basis_matrix(T, T // h)
    Af = basis_matrix(F, nf)
    rng = np.random.default_rng(0)
    base = rng.normal(size=(F, At.shape[1])) @ At.T + Af @ rng.normal(size=(Af.shape[1], T))
    if not failed:
        base = base - ref.fit1(base, m)              # the part in the retained span
        z = ref.fill(ref.fit1(base, m), m, w2, var2, V, zero)
        check('a baseline in z', float(np.abs(z).max() / np.abs(base).max()), RECIPE_TOL)
    scale = np.sqrt(np.abs(want_x.diagonal()).max())
    for (x, sigma) in ((xd, np.sqrt(N)), (xu, np.sqrt(1/3))):
        a = np.einsum('nft,fk->ntk', x, Af) * np.reshape(sigma, (-1, 1, 1))
        check('A_f^T x', float(np.abs(a).max() / max(scale, 1.0e-300)), RECIPE_TOL)
    return True


def test_mask_filling_recipe(iteration=0, rng=None):
    """One random_recipe_problem() through check_recipe(), and one with a failed fit in ten."""
    rng = _default_rng(rng)
    check_recipe(*random_recipe_problem(rng), failed=(rng.uniform() < 0.1))


# ------------------------------------------------------------------------------------------------
#
# MaskFillingJointDetrender against the reference, stage by stage.
#
# check_filling_chain() runs a random chain of blocks (random_filling_problem()) through the kernels,
# with launch_for_test(), which returns what the stages hand to each other. Each stage of the
# reference gets the kernels' output of the stage before, so errors do not pile up, and every beam of
# every block is checked:
#
#   - fit 1's residual, and the filled data at the valid samples (fit 2), within kernel_tolerance() of
#     test_joint_detrender.py, in the norm of the fit's own weights;
#   - V, W and the estimator's state within a few float32 roundings (state_tolerance() of
#     test_bonsai_mask_filling_kernel.py); Vbar exactly; the weights of fit 2 to rounding;
#   - the filled data at the other samples: the noise, to rounding, from fill_uniform();
#   - the output within float32_tolerance(), since fit 3 does not iterate; exactly 0 where W = 0;
#   - A_f^T x = 0 at the samples whose frequency fit is well constrained;
#   - the RFI mask: cleared for a failed beam, otherwise unchanged; the counters.
#
# The comparisons of fits are made on WELL-CONSTRAINED windows only (KernelWindow); the others get the
# other checks. The lookback that the reference works with is the test's own copy of the previous
# block, never the kernels' pstate, so that a wrong pstate shows.


def _filling_shapes():
    """Every shape that random_filling_shape() draws from.

    A shape is (rf, nt_node, nt_unpadded, nt_postpadding, nfreq, nfreq_intervals, nbeams), with
    nt_unpadded a multiple of 128, both mask tiles (rf), nt_node 32 and 64 (a warp of 128 samples then
    holds lookback and block, or several time intervals); and nt_node 128, the kernels' path for
    production's node spacings, in the two smallest windows."""
    shapes = []
    for rf in (16, 1):
        for h in (32, 64):
            for P in (h, 2*h):
                for m in (1, 2, 3, 4):
                    for nf in range(1, m + 1):
                        for nbeams in (1, 2, 3):
                            shapes.append((rf, h, 128, P, 16*m, nf, nbeams))
        for m in (1, 2):
            shapes.append((rf, 128, 128, 128, 16*m, 1, 1))
    return shapes


FILLING_SHAPES = _filling_shapes()
FILLING_NBLOCKS = 3


def _filling_cost(shape):
    """Time of one draw, in arbitrary units: about three dense eigendecompositions per beam and block."""
    (rf, h, U, P, F, nf, B) = shape
    return 3 * B * FILLING_NBLOCKS * _unknowns(F, h, h + U + P, nf)**3


# MEASURED: test_mask_filling_kernels() takes about 1.5 s per iteration (8 BLAS threads, cf00). The
# windows with nt_node 128 cost more than the budget, so they are drawn separately, with probability
# FILLING_P128.
FILLING_COST_BUDGET = 4.0e10
FILLING_P128 = 0.15


def random_filling_shape(rng):
    """A random member of FILLING_SHAPES (see the comment above)."""
    if rng.uniform() < FILLING_P128:
        cands = [x for x in FILLING_SHAPES if x[1] == 128]
        return cands[int(rng.integers(0, len(cands)))]
    return draw_within_budget(rng, [x for x in FILLING_SHAPES if x[1] < 128], _filling_cost, FILLING_COST_BUDGET)


def random_rates(rng):
    """Random rates (var_weight, w_clamp) of the estimator.

    Half of the time large, so that V and W change a lot from segment to segment (var_weight in
    [0.05, 0.19], w_clamp in [0.05, 1]); otherwise small, like production's (0.009 and 8e-5). At
    production's rates W is almost constant in time, and then the order of the two parts of fit 3, for
    example, makes no visible difference."""
    if rng.uniform() < 0.5:
        return (float(rng.uniform(0.05, 0.19)), float(np.exp(rng.uniform(np.log(0.05), 0))))
    return (float(np.exp(rng.uniform(np.log(5.0e-3), np.log(0.05)))), float(np.exp(rng.uniform(np.log(5.0e-5), np.log(0.01)))))


def filler_from_rates(geom, var_weight, w_clamp, floor, seed, maxiter=None):
    """A MaskFillingJointDetrender with the given rates per segment.

    It is built from the timescales that give these rates.
    geom = (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals)."""
    dt = 1.0e-3
    t = MaskFillingJointDetrender(*geom[:5], dt, geom[5], geom[6], dt * (32.0 / var_weight)**1.5, 32 * dt / w_clamp,
                                  0.0, floor, seed, maxiter=maxiter)
    assert np.allclose([t.var_weight, t.w_clamp], [var_weight, w_clamp], rtol=1.0e-12)
    return t


# What a beam's data are (random_filling_problem()): noise, or one of two edge cases with nothing to
# solve, which must not count as failures.
BEAM_KINDS = ('noise', 'masked', 'zero')
BEAM_KIND_PROBS = (0.86, 0.07, 0.07)


def random_filling_problem(rng, shape=None):
    """A random chain of FILLING_NBLOCKS consecutive blocks for MaskFillingJointDetrender, as a dict.

    The chain has the given shape (as in FILLING_SHAPES), or that of a random_filling_shape(). The dict
    has ``geom`` (see filler_from_rates()), ``rates``, ``floor`` (log-uniform in [0.01, 1]),
    ``seed``, ``beam_id``, ``t0``, ``state`` (the estimator's initial state:
    zero, or random), ``kinds`` (BEAM_KINDS per beam), ``sigma`` (nbeams, nfreq: the rms of the
    noise), ``fail`` (nblocks, nbeams, 2: which fits to treat as failed, each with probability 0.12,
    in half of the draws) and ``blocks``, a list of (intensity, good) as in random_kernel_problem().

    The channels' variances span a factor of 1e3 to 1e5 within a beam (so that the floor binds in most
    draws). Data: noise, an offset per channel, and a spline baseline in half of the draws. Special
    channels: one of zeros, in a quarter of the draws; and one that is masked until the postpadding of
    the first block, in a quarter of the draws that start from zero, so that it has valid samples but
    no variance estimate."""
    (rf, h, U, P, F, nf, B) = random_filling_shape(rng) if (shape is None) else shape
    (C, T) = (F // rf, U + P)
    kinds = [str(rng.choice(BEAM_KINDS, p=BEAM_KIND_PROBS)) for _ in range(B)]
    masks = [str(rng.choice(KERNEL_MASK_KINDS, p=kernel_mask_probs(shape))) for _ in range(B)]
    sigma = np.exp(0.5 * rng.uniform(0, rng.uniform(np.log(1.0e3), np.log(1.0e5)), size=(B, F)))
    zero_start = bool(rng.uniform() < 0.5)
    if zero_start:
        state = np.zeros((B, 3, F), dtype=np.float32)
    else:
        state = np.stack([random_state(rng, s) for s in sigma])
        state[:, 2] = np.minimum(state[:, 2], 1.0)
    (seed, beam_id, t0) = random_stream(rng)
    if zero_start and (rng.uniform() < 0.3):
        t0 = 0                                 # the lookback of the first block is before the time origin
    zero_channel = int(rng.integers(0, F)) if (rng.uniform() < 0.25) else None
    late_channel = int(rng.integers(0, C)) if (zero_start and (rng.uniform() < 0.25)) else None

    (At, Af) = (basis_matrix(T, T // h), basis_matrix(F, nf))
    amp = rng.uniform(0, 3) if (rng.uniform() < 0.5) else 0.0
    blocks = []
    for k in range(FILLING_NBLOCKS):
        d = rng.normal(size=(B, F, T)) + rng.uniform(-10, 10, size=(B, F, 1))
        d += amp * (rng.normal(size=(B, F, At.shape[1])) @ At.T)
        d *= sigma[:, :, None]
        d += amp * np.einsum('fk,bkt->bft', Af, rng.normal(size=(B, Af.shape[1], T)))
        good = np.stack([_kernel_mask(rng, m, C, T) for m in masks])
        if zero_channel is not None:
            d[:, zero_channel] = 0.0
        if (late_channel is not None) and (k == 0):
            good[:, late_channel, :U] = False
            good[:, late_channel, U:] = True
        for b in range(B):
            if kinds[b] == 'masked':
                good[b] = False
            elif kinds[b] == 'zero':
                d[b] = 0.0
        blocks.append((fill_masked_samples(rng, d.astype(np.float32), np.repeat(good, rf, axis=1)), good))

    fail = (rng.uniform(size=(FILLING_NBLOCKS, B, 2)) < 0.12) & (rng.uniform() < 0.5)
    return dict(geom=(B, F, C, U, P, h, nf), rates=random_rates(rng), floor=float(np.exp(rng.uniform(np.log(0.01), 0))),
                seed=seed, beam_id=min(beam_id, 2**32 - B), t0=t0, state=state,
                kinds=kinds, masks=masks, sigma=sigma, fail=fail, blocks=blocks)


# Tolerances of check_filling_chain() that are not those of the joint detrender's tests.
#
# F32_ROUNDINGS: relative error, in units of EPS32, of quantities that are a few float32 operations
# (the noise, fit 2's weights) on inputs that the reference shares.
F32_ROUNDINGS = 8.0
# A_f^T x at one sample, relative to EPS32 sqrt(sum_f W y^2 sum_f W phi^2) / (the smallest eigenvalue of
# the sample's frequency Gram matrix, unit diagonal), the largest over the modes phi, where y^2 = z^2 +
# (x/W)^2: the time fit can be much larger than the data of one sample. MEASURED (360 draws): at most 0.9.
AFTX_ROUNDINGS = 5.0


def _sample_spectrum_min(W, Af):
    """The smallest eigenvalue of each sample's frequency Gram matrix with weights W (nfreq, nt).

    The matrix is scaled to unit diagonal. The result is 0 where a spline has no weight at all (it is
    dropped, and A_f^T x = 0 then need not hold for its neighbors)."""
    G = gram_matrices(W.T, Af)
    lam = np.linalg.eigvalsh(_unit_diagonal(G))[:, 0]
    return np.where((np.einsum('tii->ti', G) > 0).all(axis=1), lam, 0.0)


def check_filling_chain(prob, measure=None, window=KernelWindow):
    """Run one random_filling_problem() through MaskFillingJointDetrender, and check every stage.

    Every stage of every beam and block is checked against the reference (see the section comment).
    ``window``: KernelWindow, or LargeKernelWindow for a problem of one of LARGE_SHAPES. With ``measure``
    (a list), append a record per (block, beam) instead of asserting the tolerances of the fits."""
    import cupy as cp

    (B, F, C, U, P, h, nf) = prob['geom']
    (rf, T, H) = (F // C, U + P, h // 32)
    (vw, wc) = prob['rates']
    (beam_id, t0) = (prob['beam_id'], prob['t0'])
    t = filler_from_rates(prob['geom'], vw, wc, prob['floor'], prob['seed'])
    ref = ReferenceMaskFillingJointDetrender(F, U, P, h, nf, t.var_weight, t.w_clamp, prob['floor'], window.joint_fit)
    Af = basis_matrix(F, nf)
    tag = (f"(geom={prob['geom']}, rates=({vw:.3g}, {wc:.3g}), floor={prob['floor']:.3g}, kinds={prob['kinds']},"
           f" masks={prob['masks']}, t0={t0})")

    ctx = make_context(t)
    ctx[t.pa_state][...] = cp.asarray(prob['state'])
    ctx.beam_ids = [beam_id + b for b in range(B)]
    look = [ref.initial_pstate() for _ in range(B)]
    counts = lambda: [cp.asnumpy(c) for c in (t.flag_counts, t.iteration_counts, t.failed_counts)] + [cp.asnumpy(t.floored_counts)]

    for (k, (intensity, good)) in enumerate(prob['blocks']):
        ve0 = cp.asnumpy(ctx[t.pa_state]).astype(np.float64)
        (gx, gm) = (cp.asarray(intensity), cp.asarray(pack_rfi_mask(good)))
        c0 = counts()
        fail = prob['fail'][k]
        ctx.t0 = t0 + k*U
        out = t.launch_for_test(gx, gm, ctx, force_fail=(fail if fail.any() else None))
        (flags, iters, failed, floored) = [c1 - c for (c1, c) in zip(counts(), c0)]
        out = {key: cp.asnumpy(v).astype(np.float64) for (key, v) in out.items()}
        (x, mask) = (cp.asnumpy(gx).astype(np.float64), unpack_rfi_mask(cp.asnumpy(gm)))
        ve = cp.asnumpy(ctx[t.pa_state]).astype(np.float64)

        # The globals are the block's part of V and W, without the lookback. (float32 -> float64 is exact.)
        for name in ('V', 'W'):
            assert np.array_equal(cp.asnumpy(ctx.get_global(name)), out[name][:, :, H:]), f'mask filling: the global {name}, block {k} {tag}'

        for b in range(B):
            where = f'block {k}, beam {b} {tag}'
            (r, V, W, w2, z) = (out[key][b] for key in ('r', 'V', 'W', 'w2', 'z'))
            rec = dict(k=k, beam=b, kind=prob['kinds'][b])

            def compare(name, err, tol):
                rec[name] = err / tol
                if measure is None:
                    assert err <= tol, f'mask filling: {name}: error {err:.3g} > tolerance {tol:.3g}, {where}'

            # A failure is a real one, or made up.
            (fail1, fail2) = [bool(fail[b, i] or failed[b, i]) for i in range(2)]
            assert (failed[b] <= flags[b]).all(), f'mask filling: an unflagged fit failed, {where}'
            # Nothing to solve (no valid sample, or no data) must not be flagged. A beam of zeros can still have
            # n'' to fit, if the estimator's state did not start from zero.
            if (prob['kinds'][b] == 'masked') or ((prob['kinds'][b] == 'zero') and (out['vbar'][b] == 0)):
                assert not flags[b].any(), f"mask filling: flags {flags[b]} on a beam with nothing to solve, {where}"

            # Fit 1.
            (d, m) = ref.window(np.where(np.repeat(good[b], rf, axis=0), intensity[b], 0.0), good[b], look[b])
            assert (r[~m] == 0).all() and np.isfinite(r).all(), f'mask filling: fit 1 at masked samples, {where}'
            win = window(d, m.astype(np.float64), h, nf)
            rec['well1'] = win.well and not fail1
            if fail1:
                assert (r == 0).all(), f'mask filling: the residual of fit 1 after a failure, {where}'
            elif win.well:
                compare('fit 1', float(np.sqrt(((r - win.out)**2).sum())), kernel_tolerance(win, bool(flags[b, 0]), int(iters[b, 0])))

            # The estimator.
            (Vr, Wr, ver) = ref.estimate(r, m, look[b], ve0[b], fail1)
            tol = state_tolerance(m[:, h:h+U].astype(np.float32), ve0[b], ver, t.w_clamp)
            compare('state', float((np.abs(ve[b] - ver) / np.maximum(tol, 1.0e-300)).max()), 1.0)
            # Every segment's V and W, within the tolerance at the largest value that they take.
            (Vtol, Wtol) = ((tol[0] / np.maximum(ver[0], 1.0e-300) * Vr.max(axis=1))[:, None] + 1.0e-300, tol[2][:, None] + 1.0e-300)
            compare('V per segment', float((np.abs(V - Vr) / Vtol).max()), 1.0)
            compare('W per segment', float((np.abs(W - Wr) / Wtol).max()), 1.0)
            assert (V[:, H + U//32:] == ve[b, 0][:, None]).all() and (W[:, H + U//32:] == ve[b, 2][:, None]).all(), \
                f'mask filling: V and W over the postpadding are not the block-end values, {where}'

            # The noise model, from the kernels' V.
            (vbar, w2r, var2) = ref.noise_model(V, ve[b])
            assert out['vbar'][b] == vbar, f"mask filling: Vbar {out['vbar'][b]!r}, not the median {vbar!r}, {where}"
            assert np.allclose(w2, w2r, rtol=F32_ROUNDINGS*EPS32, atol=0), f'mask filling: the weights of fit 2, {where}'
            nfloor = int(((ve[b, 0] > 0) & (ve[b, 0] < np.float32(prob['floor']) * np.float32(vbar))).sum())
            assert abs(int(floored[b]) - nfloor) <= 1, f'mask filling: floored_counts {floored[b]}, not {nfloor}, {where}'

            # Fit 2 and the fill.
            u = ref.uniform(prob['seed'], beam_id + b, t0 + k*U)
            zr = ref.fill(r, m, w2, var2, V, u, fail1 or fail2)
            x2 = np.where(m, np.repeat(w2, 32, axis=1), 0.0) * (not (fail1 or fail2))
            v = (x2 > 0)
            assert np.allclose(z[~v], zr[~v], rtol=F32_ROUNDINGS*EPS32, atol=0), f"mask filling: the noise n', {where}"
            rec['well2'] = False
            if v.any():
                n2 = np.where(v, np.sqrt(3 * np.repeat(var2, 32, axis=1)) * u, 0.0)
                win = window(r + n2, x2, h, nf)
                rec['well2'] = win.well
                if win.well:
                    compare('fit 2', float(np.sqrt((x2 * (z - zr)**2).sum())), kernel_tolerance(win, bool(flags[b, 1]), int(iters[b, 1])))

            # Fit 3.
            w = np.repeat(W, 32, axis=1)
            wb = w[:, h:]
            assert np.isfinite(x[b]).all() and (x[b][wb == 0] == 0).all(), f'mask filling: the output where W = 0, {where}'
            win = window(z, w, h, nf, joint=False)
            rec['well3'] = win.well
            if win.well and (np.abs(z).max() > 0):
                xr = ref.outer(z, W)
                compare('fit 3', float(np.sqrt((np.where(wb > 0, x[b] - xr, 0.0)**2 / np.where(wb > 0, wb, 1.0)).sum())), float32_tolerance(win))
            elif np.abs(z).max() == 0:
                assert (x[b] == 0).all(), f'mask filling: nonzero output from z = 0, {where}'
            lam = _sample_spectrum_min(wb, Af)
            ok = (lam >= WELL_SPECTRUM_MIN)
            if ok.any():
                y2 = z[:, h:]**2 + (x[b] / np.where(wb > 0, wb, 1.0))**2
                scale = np.sqrt((wb * y2).sum(axis=0))[None, :] * np.sqrt((Af**2).T @ wb) / np.where(ok, lam, 1.0)[None, :]
                a = np.abs(Af.T @ x[b]) / np.maximum(EPS32 * scale, 1.0e-300)
                compare('A_f^T x', float(a[:, ok].max()) if (np.abs(z).max() > 0) else 0.0, AFTX_ROUNDINGS)

            # The mask, and the test's own copy of the next lookback.
            cleared = fail1 or fail2
            assert np.array_equal(mask[b], good[b] & (not cleared)), f'mask filling: the RFI mask (failed: {cleared}), {where}'
            seg = slice(U // 32, U // 32 + H)
            look[b] = dict(d=d[:, U:U+h], m=m[:, U:U+h] & (not cleared), V=V[:, seg], W=W[:, seg])
            rec.update(fail1=fail1, fail2=fail2, flags=flags[b].tolist(), failed=failed[b].tolist(), floored=nfloor,
                       vbar=float(vbar), iterations=iters[b].tolist())
            if measure is not None:
                measure.append(rec)


def test_mask_filling_kernels(iteration=0, rng=None):
    """One random chain of blocks through MaskFillingJointDetrender, against the reference.

    See the section comment."""
    rng = _default_rng(rng)
    check_filling_chain(random_filling_problem(rng))


def test_mask_filling_large(iteration=0, rng=None):
    """MaskFillingJointDetrender against the reference on a large shape.

    On one iteration in LARGE_EVERY, runs one random chain of blocks of one of LARGE_SHAPES."""
    if iteration % LARGE_EVERY:
        return
    rng = _default_rng(rng)
    check_filling_chain(random_filling_problem(rng, random_large_shape(rng)), window=LargeKernelWindow)


# ------------------------------------------------------------------------------------------------
#
# Properties, failures, and the point of it all.


def check_estimator_against_bonsai(rng):
    """The estimator of MaskFillingJointDetrender against BonsaiMaskFillingKernel on the same input.

    The input is the residual of fit 1. V, D and W at the block end must agree to a relative 1e-6 (the
    arithmetic is shared, but the compiler may fuse multiplications and additions differently in the
    two kernels). Returns whether the two are bitwise equal, which is a diagnostic only. After a failure of
    fit 1, the kernel gets a mask without good samples."""
    import cupy as cp

    prob = random_filling_problem(rng)
    (B, F, C, U, P, h, nf) = prob['geom']
    t = filler_from_rates(prob['geom'], *prob['rates'], prob['floor'], prob['seed'])
    k = BonsaiMaskFillingKernel(F, C, U, t.var_weight, t.w_clamp, prob['seed'])
    ctx = make_context(t)
    ctx[t.pa_state][...] = cp.asarray(prob['state'])
    ctx.beam_ids = [prob['beam_id'] + b for b in range(B)]
    same = True
    for (i, (intensity, good)) in enumerate(prob['blocks']):
        want = ctx[t.pa_state].copy()
        t0 = prob['t0'] + i*U
        ctx.t0 = t0
        before = cp.asnumpy(t.failed_counts)
        out = t.launch_for_test(cp.asarray(intensity), cp.asarray(pack_rfi_mask(good)), ctx)
        failed = cp.asnumpy(t.failed_counts) > before
        for b in range(B):
            r = cp.ascontiguousarray(out['r'][b, :, h:h+U])
            m = good[b, :, :U] & (not failed[b, 0])
            k.launch(cp.empty((F, U), dtype=cp.float32), want[b], r, cp.asarray(pack_rfi_mask(m)), prob['beam_id'] + b, t0)
        (got, want) = (cp.asnumpy(ctx[t.pa_state]), cp.asnumpy(want))
        same = same and np.array_equal(got, want)
        assert np.allclose(got, want, rtol=1.0e-6, atol=0), f"mask filling: the state against BonsaiMaskFillingKernel, block {i} {prob['geom']}"
    return same


# check_failures(): what a beam's data are. In all of them, the noise has rms 1 (except for 'jump').
#   good   a good sample everywhere
#   nan    many masked samples, and in the first block one NaN or infinity at a good sample: fit 1 fails, whatever the limit
#   slow   many masked samples at random: fit 1 needs more than one iteration
#   jump   a good sample everywhere, but in each channel the noise becomes 30 times larger at some time. So the weights of fit 2 are not a
#          product of a function of time and one of the channel, and fit 2 needs more than one iteration. Fit 1, whose weights are 1, doesn't.
FAILURE_KINDS = ('good', 'nan', 'slow', 'jump')


def check_failures(rng, measure=None):
    """What follows from real failures, in a launch in which the fits of some beams fail and those of others don't.

    (check_filling_chain() makes failures up, and checks everything that follows from one.) A chain of two blocks, with a beam of each of
    the FAILURE_KINDS, and with the default limit on the iterations, or with only one. With one iteration, fit 1 fails in the beam
    'slow', and fit 2 alone often fails in the beam 'jump' (MEASURED: in the first block, 76% of the draws).

    After a failure of fit 1 or 2, the output is finite and the mask is cleared. If fit 1 has failed, then V is unchanged, and W smaller by
    at most the clamp. Otherwise V is updated. A beam's failure does not touch the other beams."""
    import cupy as cp

    (B, rf, C, h) = (len(FAILURE_KINDS), int(rng.choice([1, 16])), 32, 32)
    geom = (B, C * rf, C, 128, int(rng.choice([32, 64])), h, int(rng.integers(1, 3)))
    (F, U, T) = (geom[1], 128, 128 + geom[4])
    maxiter = 1 if (rng.uniform() < 0.5) else None
    (vw, wc) = (float(rng.uniform(0.1, 0.19)), random_rates(rng)[1])
    t = filler_from_rates(geom, vw, wc, 0.02, 1, maxiter=maxiter)
    ctx = make_context(t)
    ctx[t.pa_state][...] = cp.asarray(np.stack([np.ones(F), np.ones(F), np.full(F, 0.7)]), dtype=cp.float32)
    ctx.beam_ids = [3 + b for b in range(B)]
    kinds = [str(k) for k in rng.permutation(FAILURE_KINDS)]

    for block in range(2):
        d = rng.normal(size=(B, F, T)).astype(np.float32)
        good = rng.uniform(size=(B, C, T)) > rng.uniform(0.2, 0.5, size=(B, 1, 1))
        for (b, kind) in enumerate(kinds):
            if kind in ('good', 'jump'):
                good[b] = True
            if kind == 'jump':
                d[b] *= np.where(np.arange(T) < rng.integers(0, U, size=(F, 1)), 1.0, 30.0)
            if (kind == 'nan') and (block == 0):
                (c, s) = np.argwhere(good[b])[int(rng.integers(0, good[b].sum()))]
                d[b, c*rf + int(rng.integers(0, rf)), s] = rng.choice([np.nan, np.inf, -np.inf])
        (x, m) = (cp.asarray(d), cp.asarray(pack_rfi_mask(good)))
        (ve0, f0) = (cp.asnumpy(ctx[t.pa_state]), cp.asnumpy(t.failed_counts))
        ctx.t0 = 128 * (7 + block)
        t.launch(x, m, ctx)
        (ve, failed) = (cp.asnumpy(ctx[t.pa_state]), cp.asnumpy(t.failed_counts) - f0)
        (x, mask) = (cp.asnumpy(x), unpack_rfi_mask(cp.asnumpy(m)))
        if measure is not None:
            measure.append(dict(block=block, maxiter=maxiter, **{k: failed[b].tolist() for (b, k) in enumerate(kinds)}))
        tag = f'block {block} (geom={geom}, maxiter={maxiter}, kinds={kinds}, failed={failed.tolist()})'
        for (name, i) in (('V', 0), ('W', 2)):
            last = cp.asnumpy(ctx.get_global(name))[:, :, U//32 - 1]
            assert np.array_equal(last, ve[:, i]), f'mask filling: {name} at the block end is not the state, {tag}'
        assert np.isfinite(x).all() and np.isfinite(ve).all(), f'mask filling: failures: non-finite output or state, {tag}'

        for (b, kind) in enumerate(kinds):
            (fail1, fail2) = [bool(q) for q in failed[b]]
            if (kind == 'nan') and (block == 0):
                assert fail1 and not fail2, f'mask filling: failures: a NaN at a good sample, {tag}'
            elif maxiter is None:
                assert not (fail1 or fail2), f'mask filling: failures: beam {b} should not fail, {tag}'
            else:
                assert (fail1 == (kind in ('slow', 'nan'))) and not (fail2 and (kind != 'jump')), f'mask filling: failures: one iteration, beam {b}, {tag}'
            assert np.array_equal(mask[b], good[b] & (not (fail1 or fail2))), f'mask filling: failures: the mask of beam {b}, {tag}'
            if fail1:
                dw = ve0[b, 2] - ve[b, 2]
                assert np.array_equal(ve[b, 0], ve0[b, 0]) and (dw >= 0).all() and (dw <= 1.001 * (U // 32) * t.w_clamp).all(), \
                    f'mask filling: failures: V or W of beam {b} after a failure of fit 1, {tag}'
            else:
                # An updated V can have its old float32 value by chance, in a channel or two.
                nsame = int((ve[b, 0] == ve0[b, 0]).sum())
                assert nsame <= 2, f'mask filling: failures: V of beam {b} was not updated in {nsame} of {F} channels, {tag}'


def check_refused_launches(rng, name, make_chain):
    """A launch that is refused, since the context doesn't say which block it is, changes neither its arguments nor the state.

    ``make_chain(geometry)`` returns the chain to launch, with a transform of the class ``name`` that makes simulated noise, for
    geometry = (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding). It must accept nt_node = 32."""
    import cupy as cp

    g = (2, 64, int(rng.choice([4, 64])), 128, 32)
    (chain1, chain2) = (make_chain(g), make_chain(g))
    (ctx1, ctx2) = (make_context(chain1), make_context(chain2))
    refused = ((dict(beam_ids=[], t0=0), 'expected known'), (dict(beam_ids=[0, 1], t0=-1), 'expected known'),
               (dict(beam_ids=[0, 1], t0=64), 'multiple of 128'), (dict(beam_ids=[0, 2], t0=0), 'consecutive'))
    for k in range(2):
        x = cp.asarray(rng.normal(size=(g[0], g[1], g[3] + g[4])) + rng.uniform(-10, 10, size=(g[0], g[1], 1)), dtype=cp.float32)
        m = cp.asarray(pack_rfi_mask(rng.uniform(size=(g[0], g[2], g[3] + g[4])) < 0.9))
        (x1, m1, x2, m2) = (x.copy(), m.copy(), x.copy(), m.copy())
        for (bad, match) in refused:
            (ctx1.beam_ids, ctx1.t0) = (bad['beam_ids'], bad['t0'])
            _expect_raise(RuntimeError, chain1.launch, x1, m1, ctx1, match=match)
            assert (x1 == x).all() and (m1 == m).all(), f'{name}: a refused launch has changed its arguments, {bad}, {g}'
        for (chain, ctx, *args) in ((chain1, ctx1, x1, m1), (chain2, ctx2, x2, m2)):
            (ctx.beam_ids, ctx.t0) = ([0, 1], 128 * k)
            chain.launch(*args, ctx)
        err = float(cp.abs(x1 - x2).max() / cp.abs(x2).max())
        assert (m1 == m2).all() and (err < 1.0e-4), f'{name}: refused launches have changed the state: block {k} is off by {err:.3g}, {g}'


# check_invisibility(): beams (realizations of the noise), and the largest deviation, in standard
# deviations, of the statistics that should be 0. MEASURED (800 draws): their rms is 1.0, the largest 4.1,
# and 5.8 for the largest single boxcar of a draw.
INVISIBILITY_NBEAMS = 1024
INVISIBILITY_NSIGMA = 6.0


def check_invisibility(rng, measure=None):
    """THE POINT OF THE CLASS: the variance of the output's boxcar averages is independent of the mask.

    A Monte Carlo on the GPU: the same random mask in every beam, against no mask, with independent noise
    of the same variances, and with V, W fixed (very long timescales). The second of two blocks is
    compared, so the mask of the lookback matters too.

    For boxcars of a few widths in time, tiling the block, at every channel: the mean over boxcars of the
    ratio (variance with the mask) / (variance without) is 1, within its error from splitting the beams
    into groups; the mean over the boxcars that contain a masked sample, too; and no single ratio is
    off by more than the error of a ratio of two estimates of a variance.

    LEFT OUT: samples whose frequency fit is close to dropping a mode. Fit 2 works on the residual of fit
    1, which is equivalent to fitting the data as long as fit 2 keeps every mode that fit 1 has
    removed. The two have different weights, so at a sample where a mode is near the cutoff of the
    factorization (here, one with a single valid mask channel out of four), fit 1 may keep it and fit 2 drop it. The
    variance at that sample is then wrong by up to a factor of 2."""
    import cupy as cp

    B = INVISIBILITY_NBEAMS
    (rf, h) = (int(rng.choice([1, 16])), int(rng.choice([32, 64])))
    (F, nf) = (64 if (rf == 16) else 16, 1)
    geom = (B, F, F // rf, 128, h, h, nf)
    (C, U, T) = (F // rf, 128, 128 + h)
    kind = str(rng.choice(('well', 'gap', 'runs')))
    floor = 0.01
    seed = int(rng.integers(0, 2**63))
    var = np.exp(rng.uniform(0, np.log(30), size=F))               # within the floor: the recipe is then exact
    state = np.stack([var, np.ones(F), rng.uniform(0.3, 1, size=F)]).astype(np.float32)

    def mask():
        if kind == 'runs':                                         # masked runs of 8 to 40 samples in each mask channel
            good = np.ones((C, T), dtype=bool)
            for c in range(C):
                for _ in range(int(rng.integers(1, 4))):
                    s = int(rng.integers(0, T))
                    good[c, s:s + int(rng.integers(8, 41))] = False
            return good
        return _kernel_mask(rng, kind, C, T) if (kind == 'gap') else (rng.uniform(size=(C, T)) > 0.3)

    masks = [mask() for _ in range(2)]
    if not all(m.any() for m in masks):
        return
    gen = cp.random.RandomState(int(rng.integers(0, 2**32)))

    def run(goods):
        """The output of the second block, on its unpadded part; and per beam, whether a fit failed."""
        t = filler_from_rates(geom, 1.0e-9, 1.0e-9, floor, seed)
        ctx = make_context(t)
        ctx[t.pa_state][...] = cp.asarray(state)
        ctx.beam_ids = list(range(B))
        tail = None
        t0 = 128 * int(rng.integers(1, 2**30))
        for (k, good) in enumerate(goods):
            d = gen.standard_normal((B, F, T), dtype=cp.float32) * cp.asarray(np.sqrt(var), dtype=cp.float32)[None, :, None]
            if tail is not None:
                d[:, :, :T-U] = tail          # consecutive blocks share data: this block's start was the last one's postpadding
            tail = d[:, :, U:].copy()
            m = cp.asarray(pack_rfi_mask(np.broadcast_to(good, (B, C, T))))
            ctx.t0 = t0 + k*U
            t.launch(d, m, ctx)
        return (d[:, :, :U].astype(cp.float64), cp.asnumpy(t.failed_counts).any(axis=1))

    # Consecutive blocks share samples, so their masks must agree there.
    masks[1][:, :T-U] = masks[0][:, U:]
    (x, failed_x) = run(masks)
    (y, failed_y) = run([np.ones((C, T), dtype=bool)] * 2)
    # (A failed fit is no exception to the claim: that beam is treated as fully masked.)
    nfailed = int((failed_x | failed_y).sum())

    fine = np.repeat(masks[1], rf, axis=0)[:, :U]
    Af = basis_matrix(F, nf)
    safe = np.minimum(_sample_spectrum_min(fine.astype(np.float64), Af), _sample_spectrum_min(fine / var[:, None], Af)) >= WELL_SPECTRUM_MIN
    ngroups = 128
    for width in (1, 8, 32):
        ok = np.broadcast_to(safe.reshape(U // width, width).all(axis=1), (F, U // width))
        touched = ok & ~fine.reshape(F, U // width, width).all(axis=2)
        if not ok.any():
            continue
        (vx, vy) = [cp.asnumpy((a.reshape(ngroups, B // ngroups, F, U // width, width).mean(axis=4)**2).mean(axis=1)) for a in (x, y)]
        # Per boxcar: ratio of variances over all beams; per group of beams: its mean over boxcars.
        ratio = vx.mean(axis=0) / vy.mean(axis=0) - 1
        z1 = float(np.abs(ratio[ok]).max() / np.sqrt(4 / B))
        rec = dict(kind=kind, width=width, max_single=z1, failed=nfailed / B, safe=float(ok.mean()))
        for (name, sel) in (('all', ok), ('masked', touched)):
            if sel.sum() == 0:
                continue
            g = (vx[:, sel] / vx.mean(axis=0)[sel] - vy[:, sel] / vy.mean(axis=0)[sel]).mean(axis=1)     # its scatter gives the error
            err = float(np.sqrt(g.var(ddof=1) / ngroups))
            # Bias of a ratio of estimates: E[1/vy] = 1 + 2/B.
            rec[name] = float((ratio[sel].mean() - 2 / B) / err)
            rec['err_' + name] = err
        if measure is not None:
            measure.append(rec)
            continue
        for name in ('all', 'masked'):
            assert abs(rec.get(name, 0.0)) <= INVISIBILITY_NSIGMA, \
                (f'mask filling: the mask is visible: boxcars of {width} samples ({name}): the variance ratio is off by {rec[name]:.1f} standard'
                 f" deviations ({rec['err_' + name]:.2g}), geom={geom}, mask {kind}")
        assert z1 <= INVISIBILITY_NSIGMA + 1, \
            f'mask filling: the mask is visible: a boxcar of {width} samples has a variance ratio off by {z1:.1f} standard deviations, geom={geom}, mask {kind}'


def test_mask_filling_properties(iteration=0, rng=None):
    """Properties of MaskFillingJointDetrender that need no reference.

    They are: the estimator against BonsaiMaskFillingKernel's, real failures, and the mask's invisibility
    (every fifth iteration)."""
    rng = _default_rng(rng)
    check_estimator_against_bonsai(rng)
    check_failures(rng)
    if (iteration % 5) == 0:
        check_invisibility(rng)


# ------------------------------------------------------------------------------------------------
#
# The yaml form and the refusals.


def _check_refusals():
    """The constructor's refusals, on fixed small cases."""
    g = (2, 64, 64, 128, 32)
    ok = dict(dt_sample=CHIME_DT_SAMPLE, nt_node=32, nfreq_intervals=1, variance_timescale=200.0, reweighting_timescale=400.0,
              prelude_timescale=400.0, mask_fill_variance_floor=0.02, seed=0)
    make = lambda g=g, **kw: (lambda: MaskFillingJointDetrender(*g, **{**ok, **kw}))
    make(mask_fill_variance_floor=1.0)()
    for bad in (0.0, -0.1, 1.01, float('nan')):
        _expect_raise(RuntimeError, make(mask_fill_variance_floor=bad), match='mask_fill_variance_floor')
    _expect_raise(RuntimeError, make((2, 64, 64, 96, 32)), match='multiple of 128')
    _expect_raise(RuntimeError, make((2, 64, 32, 128, 32)), match='16 or 1')
    _expect_raise(RuntimeError, make(variance_timescale=0.1), match='var_weight')
    for (k, bad) in (('dt_sample', 0.0), ('variance_timescale', -1.0), ('reweighting_timescale', float('inf')), ('prelude_timescale', -1.0)):
        _expect_raise(RuntimeError, make(**{k: bad}), match=k)
    for (k, bad) in (('nt_node', 48), ('nt_node', 64), ('nfreq_intervals', 0), ('seed', -1), ('maxiter', 0)):
        _expect_raise(ValueError, make(**{k: bad}), match=k)

    t = make()()
    assert (t.prelude_timescale == 400.0) and (t.seed == 0)
    ctx = make_context(t)
    assert ctx.has_global('V') and ctx.has_global('W')


def _check_yaml(rng):
    """The yaml form: a round trip through text, with dt_sample and the seed from the reader.

    The reader refuses the dict without one of the two, or with a missing key."""
    g = (int(rng.integers(1, 3)), 64, int(rng.choice([4, 64])), 128, 32)
    (dt, seed) = (float(rng.uniform(0.5e-3, 1.5e-3)), int(rng.integers(0, 1 << 62)))
    timescales = {k: float(rng.uniform(100.0, 500.0)) for k in ('variance_timescale', 'reweighting_timescale', 'prelude_timescale')}
    d = {'class_name': 'MaskFillingJointDetrender', 'nt_node': 32, 'nfreq_intervals': int(rng.integers(1, 4)), **timescales,
         'mask_fill_variance_floor': float(rng.uniform(0.001, 1.0))}
    assert yaml.safe_load(yaml_string(d)) == d

    t = transform_from_yaml_dict(d, *g, dt_sample=dt, seed=seed)
    assert isinstance(t, MaskFillingJointDetrender) and (t.to_yaml_dict() == d)
    assert (t.dt_sample, t.seed, t.prelude_timescale) == (dt, seed, d['prelude_timescale'])

    _expect_raise(ValueError, transform_from_yaml_dict, d, *g, seed=seed, match='dt_sample=')
    _expect_raise(ValueError, transform_from_yaml_dict, d, *g, dt_sample=dt, match="root key 'seed'")
    k = str(rng.choice([k for k in d if k != 'class_name']))
    _expect_raise(ValueError, transform_from_yaml_dict, {q: v for (q, v) in d.items() if q != k}, *g, dt_sample=dt, seed=seed, match=k)

    # A key of older files is refused with a message that says what to do.
    _expect_raise(ValueError, transform_from_yaml_dict, dict(d, mask_if_unconverged=True), *g, dt_sample=dt, seed=seed, match='please delete this line')


def test_mask_filling_yaml(iteration=0, rng=None):
    """The yaml form, with random parameters, and the refusals of launch(). On iteration 0 also those of the constructor."""
    rng = _default_rng(rng)
    _check_yaml(rng)
    check_refused_launches(rng, 'MaskFillingJointDetrender', lambda g: filler_from_rates(g + (32, 1), 0.1, 0.1, 0.02, 0))
    if iteration == 0:
        _check_refusals()
