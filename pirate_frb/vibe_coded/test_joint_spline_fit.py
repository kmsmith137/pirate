"""Randomized unit tests of the joint spline fit: the exact fits in numpy, and the CUDA kernels through the function joint_spline_fit().

Dispatched from ``python -m pirate_frb test --cfrb``. The transforms that are built on this fit have tests of
their own, which check what they do with it. Here, one array at a time is fitted, without a stream of chunks.

The numpy code (ReferenceJointSplineFit.py), in float64:

  - check_basis(): the splines;
  - check_exact_fits(): joint_detrend() against an independent projection, and joint_detrend_cg(), which is what the kernels are compared
    with, against joint_detrend().

The kernels:

  - check_against_exact_fit(): with and without weights, jointly and sequentially, with one mask channel per
    channel or per 16 channels, and windows of 3 to 15 node intervals;
  - check_hard_masks(): masks for which the kernels leave out some splines, so that there is no exact fit to compare with. The test checks
    what holds whatever splines are left out: a baseline is removed, the variance of noise doesn't grow, a second fit changes little;
  - check_solver_info(): what the function says about a fit, and that it returns the residual of a fit that has failed: against the
    same solver in float64, stopped after the same number of iterations;
  - check_settings(), check_cutoffs(), _check_defaults(): that every number in JointSplineFitSettings reaches the kernels, and has the
    documented default;
  - _check_refusals(): the arguments that are refused.

test_fit_window() tests the C++ class FitWindow, which all transforms with a joint fit use: the forms in which it can
write its result, and what follows from a failed fit. It is written in C++ (FitWindow::test() in JointSplineFit.cu).
"""

import numpy as np

from ..pirate_pybind11 import test_fit_window as cpp_test_fit_window
from . import JointSplineFitSettings, joint_spline_fit
from .joint_fit_testutils import (DOCUMENTED_RCOND, EPS64, WELL_SPECTRUM_MIN, DenseProjection, ExactFit, random_baseline, random_geometry,
                                  random_mask, random_weights, unit_diagonal, variance_bound)
from .ReferenceJointSplineFit import (basis, basis_matrix, gram_matrices, gram_pinv, hermite, joint_detrend, joint_detrend_cg, one_pass_detrend,
                                      per_sample)
from .test_pipeline import _expect_raise
from .testutils import default_rng, fill_masked_samples
from .utils import pack_rfi_mask


# The documented defaults, ON PURPOSE not read from the class: the tolerances of other tests are, and would follow a
# wrong default.
DOCUMENTED_SETTINGS = dict(max_iterations=0, tolerance=3.0e-5, guard=3.0e-2, failed_residual=1.0e-2,
                           drop_time=1.0e-6, drop_freq=3.0e-6, nothing_to_solve=1.0e-4)


# ------------------------------------------------------------------------------------------------
#
# The numpy code


def check_basis(rng):
    """The spline basis (basis_matrix()) on its own.

    A random global cubic is reproduced exactly from its values and (node spacing) x slopes at the
    nodes; a random spline is C^1 at the interior nodes; and every sample is assigned the interval it
    lies in."""
    n = int(rng.integers(1, 200))
    nint = int(rng.integers(1, 9))
    A = basis_matrix(n, nint)
    assert A.shape == (n, 2 * (nint + 1))

    hnode = n / nint
    nodes = np.arange(nint + 1) * hnode
    x = np.arange(n) + 0.5
    p = np.polynomial.Polynomial(rng.normal(size=4), domain=[0, n], window=[-1, 1])
    c = np.empty(2 * (nint + 1))
    (c[0::2], c[1::2]) = (p(nodes), hnode * p.deriv()(nodes))
    assert np.abs(A @ c - p(x)).max() < 1e-12 * max(1.0, np.abs(p(x)).max()), 'basis_matrix: a cubic is not reproduced'

    # Continuity of value and slope at interior nodes, from the Hermite functions themselves.
    c = rng.normal(size=c.size)
    e = 1.0e-7
    (H_left, H_right) = (hermite(np.array([1.0 - e, 1.0])), hermite(np.array([0.0, e])))
    for i in range(nint - 1):
        left = c[2*i:2*i+4] @ H_left
        right = c[2*i+2:2*i+6] @ H_right
        assert abs(left[1] - right[0]) < 1e-12 and abs((left[1] - left[0]) - (right[1] - right[0])) / e < 1e-5, \
            'hermite: a spline is not C^1 at a node'

    (iv, _) = basis(n, nint)
    assert ((iv >= 0) & (iv < nint)).all() and (np.diff(iv) >= 0).all()
    assert ((iv * hnode <= x) & (x <= (iv + 1) * hnode)).all(), 'basis: a sample outside its interval'


# The largest number of unknowns in check_exact_fits(), which works with dense matrices of this size.
EXACT_MAX_UNKNOWNS = 1500

# joint_detrend_cg() against joint_detrend(), relative to the largest |d|, on well-constrained windows. MEASURED (500 windows): at most 5e-11.
CG_TOL = 1.0e-9


def check_exact_fits(rng, measure=None):
    """joint_detrend() against a projection that is computed with an SVD of the design matrix, and joint_detrend_cg() against joint_detrend().

    One small window, with weights for every sample in half of the draws, and junk (NaN, infinity) at bad samples. (An orthogonal
    projection has all the properties one could test: it removes what the splines can describe, and applying it twice changes nothing.)

    With ``measure`` (a dict), record each check's (error, tolerance) under its name instead of asserting it."""
    while True:
        (F, h, nf) = (int(rng.integers(1, 65)), int(rng.choice([8, 16, 32])), int(rng.integers(1, 7)))
        nt = h * int(rng.integers(1, 8))
        if F * 2 * (nt // h + 1) + nt * 2 * (nf + 1) <= EXACT_MAX_UNKNOWNS:
            break
    d = rng.normal(size=(F, nt)) + rng.uniform(-10, 10, size=(F, 1)) + sum(random_baseline(rng, 1, F, nt, h, nf))[0]
    x = random_mask(rng, str(rng.choice(['well', 'random', 'few', 'gap'])), F, nt).astype(np.float64)
    if rng.uniform() < 0.5:
        x *= rng.uniform(0, 2, size=(F, nt)) * (rng.uniform(size=(F, nt)) >= 0.1)
    d = np.where(x > 0, d, fill_masked_samples(rng, d.astype(np.float32), x > 0))
    where = f'(nfreq, nt, nt_node, nfreq_intervals) = {(F, nt, h, nf)}'

    def check(name, err, tol):
        if measure is not None:
            measure.setdefault(name, []).append((err, tol))
        else:
            assert err <= tol, f'{name}: error {err:.3g} > {tol:.3g}, {where}'

    (out, lam) = joint_detrend(d, x, h, nf)
    assert (out[x == 0] == 0).all(), f'joint_detrend: not 0 at a bad sample, {where}'
    if lam.size == 0:
        return
    size = np.abs(d[x > 0]).max()
    if not (np.abs(np.log(np.maximum(lam, 1.0e-300) / DOCUMENTED_RCOND)) < 0.01).any():        # no eigenvalue at the cutoff itself
        tol = max(1.0e-10, 10 * EPS64 / lam[lam > DOCUMENTED_RCOND].min())
        check('joint_detrend', float(np.abs(out - DenseProjection(x, h, nf).residual(d)).max()) / size, tol)
    fit = ExactFit(d, x, h, nf)
    if fit.well:
        check('joint_detrend_cg', float(np.abs(out - fit.residual).max()) / size, CG_TOL)


# ------------------------------------------------------------------------------------------------
#
# The kernels


def random_window(rng, weighted):
    """Random data for joint_spline_fit(), as a dict.

    ``geometry`` = (nbeams, nfreq, nfreq_coarse, nt, nt_node, nfreq_intervals); ``d``, the data, float32 (nbeams, nfreq, nt), with junk at masked
    samples; ``good``, the mask, bool (nbeams, nfreq_coarse, nt); and ``w``, the weights, float32 (nbeams, nfreq, nt/32), or None if not ``weighted``.

    After the first nt_node samples, the mask and the offsets of the channels have a jump. (A transform sees the same after a gap in the data.) A quarter
    of the windows are long, with 7 to 15 node intervals."""
    (B, F, C, U, P, h, nf) = random_geometry(rng)
    nt = h + U + P
    is_long = (rng.uniform() < 0.25)
    if is_long:
        nt = h * int(rng.integers(7, 16))
    kinds = [str(x) for x in rng.choice(['well', 'random', 'dead', 'gap', 'stair', 'few'], size=B, p=[0.5, 0.2, 0.075, 0.075, 0.075, 0.075])]
    good = np.stack([np.concatenate([random_mask(rng, kind, C, nt)[:, :h], random_mask(rng, kind, C, nt - h)], axis=1) for kind in kinds])
    a = 10.0**rng.uniform(0, 2)
    d = rng.normal(size=(B, F, nt)) + np.where(np.arange(nt) < h, *rng.uniform(-a, a, size=(2, B, F, 1)))
    if rng.uniform() < 0.75:
        d += rng.uniform(0, 3) * sum(random_baseline(rng, B, F, nt, h, nf))
    d = fill_masked_samples(rng, d.astype(np.float32), np.repeat(good, F // C, axis=1))
    return dict(geometry=(B, F, C, nt, h, nf), kinds=kinds, is_long=is_long, d=d, good=good, w=random_weights(rng, B, F, nt // 32) if weighted else None)


def _fit(d, good, w, *args, **kwargs):
    """joint_spline_fit() on numpy arrays. Returns a float64 residual, and the info."""
    import cupy as cp
    (d_gpu, mask) = (cp.asarray(d), cp.asarray(pack_rfi_mask(good)))
    (r, info) = joint_spline_fit(d_gpu, mask, *args, weights=(None if (w is None) else cp.asarray(w)), **kwargs)
    assert np.array_equal(cp.asnumpy(d_gpu), d, equal_nan=True), 'joint_spline_fit() changed its input'
    return (cp.asnumpy(r).astype(np.float64), info)


# The largest result of _not_orthogonal() for a fit that has converged. The solver stops at 3e-5, or, if the time fit alone leaves
# less than 1e-4 (JointSplineFitSettings::nothing_to_solve), at once. The rest is rounding. MEASURED (1000 windows): at most 1e-4.
ORTHOGONAL_TOL = 1.0e-3


def _not_orthogonal(r, d, x, nfreq_intervals):
    """How well a residual r is orthogonal to the frequency splines at every sample: sum_f x r phi = 0.

    The return value is the norm of the part of r that the frequency fit would still remove, relative to the norm of the data d, both
    with weights x. Only over samples where the good channels constrain all frequency splines: at others, the
    kernels leave out some of the splines."""
    A = basis_matrix(x.shape[0], nfreq_intervals)
    G = gram_matrices(x.T, A)
    use = (np.linalg.eigvalsh(unit_diagonal(G))[:, 0] >= WELL_SPECTRUM_MIN) & (x > 0).any(axis=0)
    if not use.any():
        return 0.0
    v = ((x * r).T @ A)[use]
    return float(np.sqrt(max(np.einsum('ti,tij,tj->', v, gram_pinv(G[use]), v), 0.0) / max((x * d**2).sum(), 1.0e-300)))


def check_against_exact_fit(rng, weighted, measure=None):
    """The joint and the sequential fit of the same random window, against joint_detrend_cg() and one_pass_detrend().

    Windows where the good samples hardly constrain a spline can't be compared (ExactFit.well). There, a joint fit that has converged must at
    least be orthogonal to the frequency splines. With ``measure`` (a list), append a record per beam, instead of asserting the tolerance."""
    s = random_window(rng, weighted)
    (B, F, C, nt, h, nf) = s['geometry']
    (d, good, w) = (s['d'], s['good'], s['w'])
    x = np.repeat(good, F // C, axis=1).astype(np.float64)
    if weighted:
        x *= per_sample(w.astype(np.float64))
    (joint, info) = _fit(d, good, w, h, nf)
    (seq, seq_info) = _fit(d, good, w, h, nf, sequential=True)
    assert (seq_info['reason'] == ['sequential'] * B) and not seq_info['failed'].any() and not seq_info['iterations'].any()

    for b in range(B):
        where = f"beam {b} (mask {s['kinds'][b]}), {weighted=}, (nbeams, nfreq, nfreq_coarse, nt, nt_node, nfreq_intervals) = {s['geometry']}"
        for (what, r) in (('joint', joint), ('sequential', seq)):
            assert np.isfinite(r[b]).all(), f'{what} fit: residual is not finite, {where}'
            assert (r[b][x[b] == 0] == 0).all(), f'{what} fit: residual is not 0 at a bad sample, {where}'

        (reason, relres, niter) = (info['reason'][b], info['relative_residual'][b], int(info['iterations'][b]))
        flagged = reason not in ('converged', 'nothing_to_solve')
        assert (reason != 'converged') or (relres <= 1.0001 * DOCUMENTED_SETTINGS['tolerance']), f'{reason} at {relres}, {where}'
        assert info['failed'][b] == (flagged and not (relres <= DOCUMENTED_SETTINGS['failed_residual'])), f'{reason}, {relres}, {where}'

        d64 = np.where(x[b] > 0, d[b], 0.0).astype(np.float64)
        fit = ExactFit(d64, x[b], h, nf)
        rec = dict(well=fit.well, is_long=s['is_long'], flagged=flagged, reason=reason)
        if measure is not None:
            measure.append(rec)
        if fit.well:
            seq_exact = one_pass_detrend(d64, x[b], h, nf)
            norm = lambda a: float(np.sqrt((x[b] * a**2).sum()))
            (err, tol) = (norm(joint[b] - fit.residual), fit.tolerance(flagged, niter))
            (seq_err, seq_tol) = (norm(seq[b] - seq_exact), fit.float32_tolerance())
            rec.update(err=err, tol=tol, seq_err=seq_err, seq_tol=seq_tol, difference=norm(fit.residual - seq_exact))
            if measure is None:
                assert not (flagged and fit.must_converge(64)), f'joint fit: {reason} after {niter} iterations, but it should converge, {where}'
                assert not (info['failed'][b] and fit.must_not_fail(64)), f'joint fit: failed without a reason: {reason}, {relres}, {where}'
                assert err <= tol, f'joint fit: differs from the exact fit by {err:.3g} > {tol:.3g} ({reason}, {niter} iterations), {where}'
                assert seq_err <= seq_tol, f'sequential fit: differs from the exact one by {seq_err:.3g} > {seq_tol:.3g}, {where}'
        elif not flagged:
            rec['orthogonal'] = _not_orthogonal(joint[b], d64, x[b], nf)
            assert (measure is not None) or (rec['orthogonal'] <= ORTHOGONAL_TOL), \
                f"joint fit: {reason}, but the residual is not orthogonal to the frequency splines: {rec['orthogonal']:.3g}, {where}"


# check_hard_masks(): the masks, and the numbers of beams with a baseline and no noise, and with white noise.
HARD_MASK_KINDS = ('dead', 'gap', 'stair', 'few', 'random', 'band', 'linked')
HARD_NBASE = 32
HARD_NNOISE = 256

# The largest rest of a baseline, relative to its largest |value| at a good sample, if the fit has converged. A spline that is left out
# leaves at most about sqrt(p eps) ~ 0.7% of its scaled coefficient, and the stopping tolerance adds what CG leaves. MEASURED (3000 windows): at most
# 0.008.
LEAK_TOL = 0.05

# The change of noise by a second fit, relative to the 2-norm of the input, if the first one has converged and the second one hasn't
# failed. That is what the two solves left of their stopping tolerance. (The second one works near the float32 floor: its right-hand side is the
# first one's residual.) If the fit weren't a projection, it would be of order 1. MEASURED (3000 windows): at most 8e-3.
IDEMPOTENCE_TOL = 2.0e-2


def random_hard_mask(rng, kind, nfreq_coarse, nt):
    """A mask of one of the HARD_MASK_KINDS. These are the hard ones of random_mask(), and two more:

    'band' (good samples only in a narrow diagonal band) and 'linked' (two halves of the channels have good samples in the two halves of the
    window, linked by two short runs: the mask for which the precision of the matrices per channel matters most)."""
    (c, t) = (np.arange(nfreq_coarse)[:, None], np.arange(nt)[None, :])
    if kind == 'band':
        return np.abs(t - nt * (c + 0.5) / nfreq_coarse) < rng.uniform(0.05, 0.15) * nt
    if kind == 'linked':
        half = nfreq_coarse // 2
        good = ((c < half) & (t < nt // 2)) | ((c >= half) & (t >= nt // 2))
        n = max(4, nt // 16)
        good[int(rng.integers(0, max(1, half))), nt//2:nt//2 + n] = True
        good[int(rng.integers(half, nfreq_coarse)), nt//2 - n:nt//2] = True
        return good
    return random_mask(rng, kind, nfreq_coarse, nt)


def check_hard_masks(rng, measure=None):
    """What holds for the kernels' fit whatever splines they leave out, on one window with a hard mask that all beams share:

      - a baseline that consists of splines is removed, if the fit has converged;
      - the 2-norm of the residual is at most that of the data, if the fit hasn't failed. In exact arithmetic every CG iterate has this
        property. (A failed fit can amplify, on extreme masks.) MEASURED (3000 windows): at most a factor 0.96;
      - the fit changes its own residual very little;
      - the variance of the residual, over beams of white noise of variance 1, is at most 1 at every sample.

    With ``measure`` (a list), append a record instead of asserting the bounds."""
    (h, nf) = (int(rng.choice([32, 64])), int(rng.integers(1, 5)))
    (F, nt) = (16 * int(rng.integers(nf, 5)), h * int(rng.integers(3, 7)))
    C = F // int(rng.choice([1, 16]))
    kind = str(rng.choice(HARD_MASK_KINDS))
    good = random_hard_mask(rng, kind, C, nt)
    fine = np.repeat(good, F // C, axis=0)
    if not fine.any():
        return
    base = rng.uniform(-1, 1, size=(HARD_NBASE, F, 1)) * 10.0**rng.uniform(0, 2, size=(HARD_NBASE, 1, 1))
    base = base + rng.uniform(0, 3, size=(HARD_NBASE, 1, 1)) * sum(random_baseline(rng, HARD_NBASE, F, nt, h, nf))
    d = np.concatenate([base, rng.normal(size=(HARD_NNOISE, F, nt))]).astype(np.float32)
    where = f'mask {kind}, (nfreq, nfreq_coarse, nt, nt_node, nfreq_intervals) = {(F, C, nt, h, nf)}'

    (r, info) = _fit(fill_masked_samples(rng, d, np.broadcast_to(fine, d.shape)), np.broadcast_to(good, (len(d), C, nt)), None, h, nf)
    (r2, info2) = _fit(r[HARD_NBASE:].astype(np.float32), np.broadcast_to(good, (HARD_NNOISE, C, nt)), None, h, nf)
    assert np.isfinite(r).all() and np.isfinite(r2).all(), f'joint fit: residual is not finite, {where}'
    assert (r[:, ~fine] == 0).all(), f'joint fit: residual is not 0 at a bad sample, {where}'

    norm = lambda a: np.sqrt((a[:, fine].astype(np.float64)**2).sum(axis=1))
    converged = np.isin(info['reason'], ('converged', 'nothing_to_solve'))
    leak = np.where(converged[:HARD_NBASE], np.abs(r[:HARD_NBASE, fine]).max(axis=1) / np.abs(base[:, fine]).max(axis=1), 0.0).max()
    growth = np.where(info['failed'], 0.0, norm(r) / norm(d)).max()
    noise_ok = converged[HARD_NBASE:]
    change = np.where(noise_ok & ~info2['failed'], norm(r2 - r[HARD_NBASE:]) / norm(d[HARD_NBASE:]), 0.0).max()
    (n, variance, bound) = (int(noise_ok.sum()), 0.0, 1.0)
    if n >= 64:
        (variance, bound) = ((r[HARD_NBASE:][noise_ok][:, fine]**2).mean(axis=0).max(), variance_bound(n, int(fine.sum())))
    if measure is not None:
        measure.append(dict(kind=kind, leak=leak, growth=growth, change=change, nconverged=n, variance=variance, bound=bound,
                            flagged=not converged.all(), failed=info['failed'].any()))
        return
    assert leak <= LEAK_TOL, f'joint fit: a fraction {leak:.3g} of a baseline is left, although the fit has converged, {where}'
    assert growth <= 1.0, f"joint fit: the residual has {growth:.3g} times the data's 2-norm, although the fit has not failed, {where}"
    assert change <= IDEMPOTENCE_TOL, f'joint fit: a second fit changes the residual of noise by {change:.3g} of its norm, {where}'
    assert variance <= bound, f'joint fit: variance {variance:.3g} > {bound:.3g} at a sample, over {n} beams of white noise, {where}'


# The difference between the kernels and the same solver in float64, after the same 1 or 2 iterations, relative to the
# 2-norm of the residual. (An iteration more or less changes it by about the relative residual, 1e-3 to 0.1.)
# MEASURED (75 draws): at most 5e-6, and the relative residuals agree to 1.2e-5.
SAME_ITERATIONS_TOL = 1.0e-4


# The relative residual after 1 or 2 iterations, relative to that of the same solver in float64.
RELATIVE_RESIDUAL_TOL = 0.01


def _small_geometry(rng):
    """A random (nfreq, nfreq_coarse, nt, nt_node, nfreq_intervals) with 32 or 64 mask channels.

    With so many, a fit with a random mask needs more than two iterations."""
    C = int(rng.choice([32, 64]))
    h = 32 * int(rng.integers(1, 3))
    return (C * int(rng.choice([1, 16])), C, h * int(rng.integers(3, 7)), h, int(rng.integers(1, C // 16 + 1)))


def _info_problem(rng):
    """One beam for every reason why the solver can stop early. Returns (geom, d, good, reasons)."""
    (F, C, nt, h, nf) = g = _small_geometry(rng)
    reasons = ['limit', 'converged', 'nothing_to_solve', 'nothing_to_solve', 'nothing_to_solve', 'nan']
    B = len(reasons)
    d = rng.normal(size=(B, F, nt)) + rng.uniform(-10, 10, size=(B, F, 1))
    good = rng.uniform(size=(B, C, nt)) >= rng.uniform(0.2, 0.5, size=(B, 1, 1))
    good[1] = True                                         # one iteration is enough for this mask
    d[2] = 0.0
    d[3] = random_baseline(rng, 1, F, nt, h, nf)[0]        # the time splines alone explain these data
    good[4] = False
    fine = np.repeat(good, F // C, axis=1)
    d = fill_masked_samples(rng, d.astype(np.float32), fine)
    (f, t) = rng.choice(np.argwhere(fine[5]))
    d[5, f, t] = rng.choice([np.nan, np.inf, -np.inf])     # at a good sample
    return (g, d, good, reasons)


def check_solver_info(rng, measure=None):
    """joint_spline_fit() with a limit of 1 or 2 iterations: the info, and the residual of a fit that did not converge."""
    (geom, d, good, reasons) = _info_problem(rng)
    (F, C, nt, h, nf) = geom
    n = int(rng.integers(1, 3))
    (r, info) = _fit(d, good, None, h, nf, settings=JointSplineFitSettings(max_iterations=n))
    where = f'max_iterations={n}, (nfreq, nfreq_coarse, nt, nt_node, nfreq_intervals) = {geom}: {info}'
    assert info['reason'] == reasons, where
    assert list(info['iterations'][[0, 2, 3, 4]]) == [n, 0, 0, 0] and (1 <= info['iterations'][1] <= n), where
    assert list(np.isnan(info['relative_residual'][2:5])) == [True] * 3, where
    assert list(info['failed'][1:]) == [False] * 4 + [True], where
    assert (r[2] == 0).all() and (r[4] == 0).all(), where
    assert np.abs(r[3]).max() <= 1.0e-4 * np.abs(d[3][np.isfinite(d[3])]).clip(0, 100).max(), where

    # Beam 0: the same iterations in float64. With one iteration it has failed, with two sometimes.
    x = np.repeat(good[0], F // C, axis=0).astype(np.float64)
    d64 = np.where(x > 0, d[0], 0.0).astype(np.float64)
    (want, info64) = joint_detrend_cg(d64, x, h, nf, tol=0.0, maxiter=n)
    (rel, rel64) = (info['relative_residual'][0], info64['history'][-1])
    err = float(np.sqrt(((r[0] - want)**2).sum() / (want**2).sum()))
    if measure is not None:
        measure.append(dict(n=n, rel=rel64, rel_err=abs(rel/rel64 - 1), err=err, failed=bool(info['failed'][0])))
        return
    assert abs(rel / rel64 - 1.0) <= RELATIVE_RESIDUAL_TOL, f'relative residual {rel}, expected {rel64}, {where}'
    assert info['failed'][0] == (rel > DOCUMENTED_SETTINGS['failed_residual']), where
    assert err <= SAME_ITERATIONS_TOL, f'residual after {n} iterations differs by {err:.3g} (relative), {where}'
    check_settings(d[:1], good[:1], h, nf, n, rel, where)


def check_settings(d, good, nt_node, nfreq_intervals, n, rel, where):
    """The settings that decide when the solver stops, and when a fit has failed.

    One beam, which has the relative residual ``rel`` after ``n`` iterations with the default settings."""
    def fit(**kwargs):
        (_, info) = _fit(d, good, None, nt_node, nfreq_intervals, settings=JointSplineFitSettings(**kwargs))
        return (info['reason'][0], bool(info['failed'][0]), int(info['iterations'][0]))

    (lo, hi) = (0.98 * rel, 1.02 * rel)
    assert fit(max_iterations=n, failed_residual=lo) == ('limit', True, n), where
    assert fit(max_iterations=n, failed_residual=hi) == ('limit', False, n), where
    assert fit(tolerance=hi)[0:2] == ('converged', False) and (fit(tolerance=hi)[2] <= n), where
    assert fit(guard=0.9999) == ('guard', True, 0), where
    assert fit(nothing_to_solve=0.9999) == ('nothing_to_solve', False, 0), where


def check_cutoffs(rng):
    """The settings drop_time and drop_freq: the sequential fit of splines in time, or in frequency, without noise.

    All samples are good. With the default cutoffs, nothing is left. With a cutoff of 0.5, many splines of one
    family are left out of the fit, so data made of the other family are still removed, but not of this one.
    (In a mask that is the same in all channels, the time fit turns splines in frequency into such splines.)"""
    (F, C, nt, h, nf) = _small_geometry(rng)
    d = np.concatenate(random_baseline(rng, 1, F, nt, h, nf)).astype(np.float32)               # splines in time, splines in frequency
    good = np.ones((2, C, nt), dtype=bool)
    for (kwargs, removed) in ((dict(), (True, True)), (dict(drop_time=0.5), (False, True)), (dict(drop_freq=0.5), (True, False))):
        (r, _) = _fit(d, good, None, h, nf, sequential=True, settings=JointSplineFitSettings(**kwargs))
        left = np.sqrt((r**2).mean(axis=(1, 2)) / (d**2).mean(axis=(1, 2)))
        for i in range(2):
            assert (left[i] < 1.0e-4) if removed[i] else (left[i] > 1.0e-2), \
                (f'{kwargs}: a fraction {left[i]:.3g} is left of splines in {("time", "frequency")[i]}, (nfreq, nt, nt_node,'
                 f' nfreq_intervals) = {(F, nt, h, nf)}')


def _check_defaults(rng):
    """The documented defaults of the settings, and that max_iterations = 0 means at most 64 iterations."""
    s = JointSplineFitSettings()
    for (k, v) in DOCUMENTED_SETTINGS.items():
        assert getattr(s, k) == v, f'JointSplineFitSettings: default {k} = {getattr(s, k)}, documented: {v}'
        setattr(s, k, 0)
        assert getattr(s, k) == 0

    # With a tolerance of 0, most fits stop when float32 rounding makes the guard fire. MEASURED: 5% go on to the limit.
    (B, F, nt) = (512, 32, 96)
    good = rng.uniform(size=(B, F, nt)) >= 0.6
    d = rng.normal(size=(B, F, nt)).astype(np.float32)
    (_, info) = _fit(d, good, None, 32, 1, settings=JointSplineFitSettings(tolerance=0.0, guard=0.0))
    assert info['iterations'].max() == 64, f"joint_spline_fit(): at most {info['iterations'].max()} iterations, expected 64"


def _check_refusals():
    """The arguments that joint_spline_fit() refuses, each with a RuntimeError."""
    import cupy as cp

    def arrays(nt=160, nfreq=64, nfreq_coarse=4, nt_mask=None):
        return (cp.zeros((2, nfreq, nt), dtype=cp.float32), cp.zeros((2, nfreq_coarse, (nt_mask or nt)//32), dtype=cp.uint32))
    def refused(args, match, **kwargs):
        _expect_raise(RuntimeError, joint_spline_fit, *args, match=match, **{**dict(nt_node=32, nfreq_intervals=2), **kwargs})

    for nt in (3*32, 15*32):
        joint_spline_fit(*arrays(nt), 32, 2)
    for nt in (0, 32, 64, 16*32, 5*32 + 16):
        refused(arrays(nt), 'number of time samples')
    for h in (0, -32, 16, 96, 160):
        refused(arrays(max(3*h, 96)), 'nt_node', nt_node=h)
    for nf in (0, 5, 8):
        refused(arrays(), 'nfreq_intervals', nfreq_intervals=nf)
    for (F, C) in ((64, 8), (64, 128), (60, 60)):
        refused(arrays(nfreq=F, nfreq_coarse=C), 'nfreq_coarse')
    refused(arrays(nt_mask=192), 'rfi_mask')
    refused((arrays()[0][:1], arrays()[1]), 'rfi_mask')
    for shape in ((2, 64, 4), (1, 64, 5), (64, 5)):
        refused(arrays(), 'weights', weights=cp.ones(shape, dtype=cp.float32))
    refused(arrays(), 'max_iterations', settings=JointSplineFitSettings(max_iterations=-1))
    for k in DOCUMENTED_SETTINGS:
        for bad in (-1.0e-3, 1.0, np.nan):
            if k != 'max_iterations':
                refused(arrays(), k, settings=JointSplineFitSettings(**{k: bad}))


def test_joint_spline_fit(iteration=0, rng=None):
    """One random draw of every check, see the module docstring."""
    rng = default_rng(rng)
    if iteration == 0:
        _check_defaults(rng)
        _check_refusals()
    check_basis(rng)
    check_exact_fits(rng)
    for weighted in (False, True):
        check_against_exact_fit(rng, weighted)
    check_hard_masks(rng)
    check_solver_info(rng)
    check_cutoffs(rng)


def test_fit_window(iteration=0):
    """Three random draws of the C++ test (see the module docstring)."""
    for _ in range(3):
        cpp_test_fit_window()
