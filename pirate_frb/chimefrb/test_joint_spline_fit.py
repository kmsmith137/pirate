"""Randomized unit test of the joint spline fit, through the function joint_spline_fit().

Dispatched from ``python -m pirate_frb test --cfrb``. The transforms that are built on this fit have tests of
their own, which check what they do with it. Here, one array at a time is fitted, without a stream of blocks:

  - against the exact fit in float64, with and without weights, jointly and sequentially, with one mask channel per
    channel or per 16 channels, and windows of 3 to 15 node intervals (check_against_exact_fit());
  - what the function says about a fit, and that it returns the residual of a fit that has failed: against the
    same solver in float64, stopped after the same number of iterations (check_solver_info());
  - that every number in JointSplineFitSettings reaches the kernels, and has the documented default
    (check_settings(), check_cutoffs(), _check_defaults());
  - the arguments that are refused (_check_refusals()).
"""

import numpy as np

from . import JointSplineFitSettings, joint_spline_fit
from .ReferenceJointDetrender import basis_matrix, joint_detrend_cg, one_pass_detrend
from .test_joint_detrender import (FAILED_MARGIN, KernelWindow, LargeKernelWindow, float32_tolerance, kernel_must_converge,
                                   kernel_tolerance, random_fit_weights, random_gpu_geometry, random_kernel_problem)
from .test_pipeline import _expect_raise
from .testutils import default_rng, fill_masked_samples
from .utils import pack_rfi_mask


# The documented defaults, ON PURPOSE not read from the class: the tolerances of other tests are, and would follow a
# wrong default.
DOCUMENTED_SETTINGS = dict(max_iterations=0, tolerance=3.0e-5, guard=3.0e-2, failed_residual=1.0e-2,
                           drop_time=1.0e-6, drop_freq=3.0e-6, nothing_to_solve=1.0e-4)


def _long_shapes():
    """Shapes, in the format of KERNEL_SHAPES (test_joint_detrender.py), with windows of 7 to 15 node intervals.

    They are too long for KernelWindow's dense linear algebra, but not for LargeKernelWindow."""
    return [(rf, 32, (n - 2) * 32, 32, 16*m, nf, 1) for rf in (16, 1) for n in range(7, 16) for m in (2, 3, 4)
            for nf in range(1, m + 1)]


LONG_SHAPES = _long_shapes()
LONG_FRACTION = 0.25       # how often random_windows() draws one of them


def random_windows(rng, weighted):
    """Random data for joint_spline_fit(), as a dict.

    ``geom`` = (nbeams, nfreq, nfreq_rfi, nt, nt_node, nfreq_intervals). ``windows`` is a list of (d, good, w): the
    data, float32 (nbeams, nfreq, nt), with junk at masked samples; the mask, bool (nbeams, nfreq_rfi, nt); and the
    weights, float32 (nbeams, nfreq, nt/32), or None if not ``weighted``.

    The data are the blocks of a random_kernel_problem(). Every window is a block, and before it the last samples of
    another one, so that its mask, offsets and baseline have a jump. (A transform sees the same after a gap.)"""
    is_long = (rng.uniform() < LONG_FRACTION)
    prob = random_kernel_problem(rng, LONG_SHAPES[int(rng.integers(len(LONG_SHAPES)))] if is_long else None)
    (B, F, C, h) = (prob['nbeams'], prob['nfreq'], prob['nfreq_rfi'], prob['nt_node'])
    nt = h + prob['nt_unpadded'] + prob['nt_postpadding']
    windows = []
    for ((d0, g0), (d1, g1)) in zip(prob['blocks'][:-1], prob['blocks'][1:]):
        d = np.concatenate([d0[:, :, -h:], d1], axis=2)
        good = np.concatenate([g0[:, :, -h:], g1], axis=2)
        windows.append((d, good, random_fit_weights(rng, B, F, nt // 32) if weighted else None))
    return dict(geom=(B, F, C, nt, h, prob['nfreq_intervals']), kinds=prob['kinds'], windows=windows, is_long=is_long)


def _fit(d, good, w, *args, **kwargs):
    """joint_spline_fit() on numpy arrays. Returns a float64 residual, and the info."""
    import cupy as cp
    (d_gpu, mask) = (cp.asarray(d), cp.asarray(pack_rfi_mask(good)))
    (r, info) = joint_spline_fit(d_gpu, mask, *args, weights=(None if (w is None) else cp.asarray(w)), **kwargs)
    assert np.array_equal(cp.asnumpy(d_gpu), d, equal_nan=True), 'joint_spline_fit() changed its input'
    return (cp.asnumpy(r).astype(np.float64), info)


def check_against_exact_fit(rng, weighted, measure=None):
    """The joint and the sequential fit of the same random windows, against joint_detrend() and one_pass_detrend().

    The tolerances are those of the transforms' tests (kernel_tolerance()), and the same windows are left out: those
    where the good samples hardly constrain a spline. With ``measure`` (a list), append a record per window and
    beam, instead of asserting the tolerance."""
    prob = random_windows(rng, weighted)
    (B, F, C, nt, h, nf) = prob['geom']
    for (iw, (d, good, w)) in enumerate(prob['windows']):
        x = np.repeat(good, F // C, axis=1).astype(np.float64)
        if weighted:
            x *= np.repeat(w.astype(np.float64), 32, axis=2)
        (joint, info) = _fit(d, good, w, h, nf)
        (seq, seq_info) = _fit(d, good, w, h, nf, sequential=True)
        assert (seq_info['reason'] == ['sequential'] * B) and not seq_info['failed'].any() and not seq_info['iterations'].any()

        for b in range(B):
            where = (f"window {iw}, beam {b} ({prob['kinds'][b]}), weighted={weighted}, (nbeams, nfreq, nfreq_rfi, nt, nt_node,"
                     f" nfreq_intervals) = {prob['geom']}")
            for (what, r) in (('joint', joint), ('sequential', seq)):
                assert np.isfinite(r[b]).all(), f'{what} fit: residual is not finite, {where}'
                assert (r[b][x[b] == 0] == 0).all(), f'{what} fit: residual is not 0 at a bad sample, {where}'

            (reason, relres) = (info['reason'][b], info['relative_residual'][b])
            flagged = reason not in ('converged', 'nothing_to_solve')
            assert (reason != 'converged') or (relres <= 1.0001 * DOCUMENTED_SETTINGS['tolerance']), f'{reason} at {relres}, {where}'
            assert info['failed'][b] == (flagged and not (relres <= DOCUMENTED_SETTINGS['failed_residual'])), f'{reason}, {relres}, {where}'

            d64 = np.where(x[b] > 0, d[b], 0.0).astype(np.float64)
            win = (LargeKernelWindow if prob['is_long'] else KernelWindow)(d64, x[b], h, nf)
            if win.well:
                seq_exact = one_pass_detrend(d64, x[b], h, nf)
                norm = lambda a: float(np.sqrt((x[b] * a**2).sum()))
                (err, tol) = (norm(joint[b] - win.out), kernel_tolerance(win, flagged, int(info['iterations'][b])))
                (seq_err, seq_tol) = (norm(seq[b] - seq_exact), float32_tolerance(win))
            if measure is not None:
                rec = dict(well=win.well, is_long=prob['is_long'], rf=F//C, flagged=flagged, reason=reason)
                if win.well:
                    rec.update(err=err, tol=tol, seq_err=seq_err, seq_tol=seq_tol, difference=norm(win.out - seq_exact))
                measure.append(rec)
            elif win.well:
                assert not (flagged and kernel_must_converge(win)), f'joint fit: {reason}, but it should converge, {where}'
                assert err <= tol, f'joint fit: differs from the exact fit by {err:.3g} > {tol:.3g} ({reason}), {where}'
                assert seq_err <= seq_tol, f'sequential fit: differs from the exact one by {seq_err:.3g} > {seq_tol:.3g}, {where}'


# The difference between the kernels and the same solver in float64, after the same 1 or 2 iterations, relative to the
# 2-norm of the residual. (An iteration more or less changes it by about the relative residual, 1e-3 to 0.1.)
# MEASURED (75 draws): at most 5e-6, and the relative residuals agree to 1.2e-5.
SAME_ITERATIONS_TOL = 1.0e-4


def _info_problem(rng):
    """One beam for every reason why the solver can stop early. Returns (geom, d, good, reasons)."""
    (_, F, C, U, P, h, nf) = random_gpu_geometry(rng)
    nt = h + U + P
    reasons = ['limit', 'converged', 'nothing_to_solve', 'nothing_to_solve', 'nothing_to_solve', 'nan']
    B = len(reasons)
    d = rng.normal(size=(B, F, nt)) + rng.uniform(-10, 10, size=(B, F, 1))
    good = rng.uniform(size=(B, C, nt)) >= rng.uniform(0.2, 0.5, size=(B, 1, 1))
    good[1] = True                                         # one iteration is enough for this mask
    d[2] = 0.0
    At = basis_matrix(nt, nt // h)
    d[3] = rng.normal(size=(F, At.shape[1])) @ At.T        # the time splines alone explain these data
    good[4] = False
    fine = np.repeat(good, F // C, axis=1)
    d = fill_masked_samples(rng, d.astype(np.float32), fine)
    (f, t) = rng.choice(np.argwhere(fine[5]))
    d[5, f, t] = rng.choice([np.nan, np.inf, -np.inf])     # at a good sample
    return ((F, C, nt, h, nf), d, good, reasons)


def check_solver_info(rng, measure=None):
    """joint_spline_fit() with a limit of 1 or 2 iterations: the info, and the residual of a fit that did not converge."""
    (geom, d, good, reasons) = _info_problem(rng)
    (F, C, nt, h, nf) = geom
    n = int(rng.integers(1, 3))
    (r, info) = _fit(d, good, None, h, nf, settings=JointSplineFitSettings(max_iterations=n))
    where = f'max_iterations={n}, (nfreq, nfreq_rfi, nt, nt_node, nfreq_intervals) = {geom}: {info}'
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
    assert abs(rel / rel64 - 1.0) <= FAILED_MARGIN, f'relative residual {rel}, expected {rel64}, {where}'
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
    (_, F, C, U, P, h, nf) = random_gpu_geometry(rng)
    nt = h + U + P
    (At, Af) = (basis_matrix(nt, nt // h), basis_matrix(F, nf))
    d = np.stack([rng.normal(size=(F, At.shape[1])) @ At.T, Af @ rng.normal(size=(Af.shape[1], nt))]).astype(np.float32)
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

    def arrays(nt=160, nfreq=64, nfreq_rfi=4, nt_mask=None):
        return (cp.zeros((2, nfreq, nt), dtype=cp.float32), cp.zeros((2, nfreq_rfi, (nt_mask or nt)//32), dtype=cp.uint32))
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
        refused(arrays(nfreq=F, nfreq_rfi=C), 'nfreq_rfi')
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
    for weighted in (False, True):
        check_against_exact_fit(rng, weighted)
    check_solver_info(rng)
    check_cutoffs(rng)
