"""Randomized unit tests for the joint time + frequency spline detrender.

Dispatched from ``python -m pirate_frb test --cfrb``.

``test_reference_joint_detrender()`` checks ReferenceJointDetrender, the numpy oracle, on small
random problems: a chain of blocks of one beam, with random masks (nfreq == nfreq_rfi and
nfreq/nfreq_rfi > 1), weights W (often None, i.e. 1), and intensity. It checks

  - each block's output against the same projection on the EXPLICIT window (the previous
    block's last unpadded node interval, then the block): the lookback carried in pstate is
    the right data. The first block starts from the zero pstate, and its explicit window is
    the block alone, so this also checks that a zero pstate means "no lookback";
    The explicit windows are built by the test, not by the reference;
  - one window against an INDEPENDENT dense solve: an SVD of the explicit weighted design
    matrix (rows: the valid samples; columns: every spline), with the documented cutoff;
  - the normal equations A^T X out = 0, idempotence, and that an in-model baseline is removed,
    the first and last in the span the cutoff retains (DenseProjection says why);
  - that the intensity at masked samples (NaN, infinities, 1e30) changes nothing;
  - the spline basis on its own (cubics reproduced exactly, C^1 at the nodes), which the dense
    solve shares with the reference.

All comparisons are float64 roundoff, relative to the largest |intensity| at a valid sample,
with a tolerance that grows with the conditioning of the fit (see _tolerance()): 1e-10 when the
valid samples constrain every retained spline well, larger where the random mask leaves a
direction nearly unconstrained, as dense linear algebra must.

``test_gpu_joint_detrender()`` checks what GpuJointDetrender promises whatever computes it: the
yaml round trip and the keys it refuses, the constructor's checks, a forced convergence flag
(``maxiter=1``) and ``mask_if_unconverged``, and running inside a Pipeline and an
RfiMaskPipeline. GpuJointDetrender is never put in the random chains of the container and driver
tests (test_pipeline, test_chime_pre_dedisperser), whose comparisons are bitwise.

``test_joint_chain()`` checks joint_chain_file_dict(), the conversion behind ``pirate_frb cfrb
joint_chain``, on random chain dicts whose expected conversion the test builds independently (see
random_joint_chain_case()): the dict it returns, its refusal of a broken or missing detrender
pair, and that the result builds.
"""

import copy

import numpy as np
import yaml

from . import GpuJointDetrender, Pipeline, RfiMaskPipeline
from .ReferenceJointDetrender import RCOND, ReferenceJointDetrender, basis, basis_matrix, hermite, joint_detrend
from .testutils import default_rng as _default_rng, draw_within_budget, fill_masked_samples, random_good_samples
from .utils import (chain_yaml_file_dict, joint_chain_file_dict, pack_rfi_mask, transform_from_yaml_dict,
                    yaml_root_geometry, yaml_string)


# Tolerances of the reference's tests (_tolerance()). A comparison of two float64 projections
# of the same data agrees to about eps/lam_min, where lam_min is the smallest eigenvalue the
# pseudo-inverse keeps (relative to the largest, of the Gram matrix scaled to unit diagonal).
# And where an eigenvalue was dropped that is above the roundoff level of an exact null
# direction (ROUNDOFF_NULL), the normal equations and the removal of an in-model baseline only
# hold to about sqrt(lam) in that direction: the cutoff left it out of the fit.
#
# MEASURED over 4500 draws (about 11000 block windows): the errors of the comparisons are at most
# about eps/lam_min where that exceeds 1e-10. With the constants below, the largest error is 0.22
# of its tolerance (a block against its explicit window), and 0.12 among the two thirds of checks
# held to TOL itself; a wrong window, basis or Gram matrix errs by 1e-3 or more. (The normal
# equations and the in-model baseline are checked in the span the cutoff retains, so a direction
# dropped below ROUNDOFF_NULL does not reach them: see DenseProjection.)
TOL = 1.0e-10
C_KAPPA = 10.0
C_DROP = 10.0
ROUNDOFF_NULL = 1.0e-14
EPS = float(np.finfo(np.float64).eps)


def _tolerance(lam):
    """The tolerance of a comparison on one window, from the reference's spectrum ``lam`` (see
    joint_detrend()): TOL, or more on a poorly constrained window (see the constants above)."""
    if lam.size == 0:
        return TOL
    tol = max(TOL, C_KAPPA * EPS / lam[lam > RCOND].min())
    dropped = lam[(lam <= RCOND) & (lam > ROUNDOFF_NULL)]
    if dropped.size > 0:
        tol = max(tol, C_DROP * np.sqrt(dropped.max()))
    return tol


# ------------------------------------------------------------------------------------------------
#
# Random problems for the reference.


def _reference_shapes():
    """Every (nfreq, nt_node, nt_unpadded, nt_postpadding, nfreq_intervals, nblocks) the reference
    test draws from: small windows, the real shapes' structure (several time intervals, up to the
    production's 6 frequency intervals, postpadding of 0, 1 or 2 intervals)."""
    shapes = []
    for nfreq in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
        for h in (8, 16, 32):
            for ku in (1, 2, 3):
                for kp in (0, 1, 2):
                    for nf in range(1, 7):
                        for nblocks in (1, 2, 3, 4):
                            shapes.append((nfreq, h, ku*h, kp*h, nf, nblocks))
    return shapes


REFERENCE_SHAPES = _reference_shapes()


def _unknowns(nfreq, nt_node, nt_window, nfreq_intervals):
    """Rows of the reference's Gram matrix on a window of nt_window samples."""
    return nfreq * 2 * (nt_window // nt_node + 1) + nt_window * 2 * (nfreq_intervals + 1)


def _reference_cost(shape):
    """Time of one draw, in arbitrary units: an eigendecomposition per block and a few more for
    the checks (n^3 each), plus the dense SVD of the explicit design matrix (rows * n^2)."""
    (nfreq, h, U, P, nf, nblocks) = shape
    n = _unknowns(nfreq, h, h + U + P, nf)
    return (2 * nblocks + 3) * n**3 + nfreq * (h + U + P) * n**2


# MEASURED: about 0.2 s per draw on average (16 BLAS threads, cf06), the most expensive allowed
# shape about 1 s.
REFERENCE_COST_BUDGET = 2.0e10


def random_reference_problem(rng):
    """A random chain of blocks for ReferenceJointDetrender: a dict with the geometry (``nfreq``,
    ``nfreq_rfi``, ``nt_node``, ``nt_unpadded``, ``nt_postpadding``, ``nfreq_intervals``) and
    ``blocks``, a list of (intensity, good, weights) per block, independent of each other (so
    that a block's lookback must come from the previous block, not from its own postpadding).

    Intensity: white noise of rms 1, plus an offset per channel of up to 10, plus an in-model
    baseline half of the time. Mask: in half of the draws scattered at a rate of up to 50%, in
    the other half testutils.random_good_samples() (runs, dead rows and columns, all masked,
    all good). Weights: None (W = 1) half of the time, else uniform in [0, 2] with exact zeros.
    """
    shape = draw_within_budget(rng, REFERENCE_SHAPES, _reference_cost, REFERENCE_COST_BUDGET)
    (nfreq, h, U, P, nf, nblocks) = shape
    T = U + P
    r = int(rng.choice([d for d in (1, 1, 2, 3, 4, 16) if nfreq % d == 0]))
    nfreq_rfi = nfreq // r

    At = basis_matrix(T, T // h)
    Af = basis_matrix(nfreq, nf)
    blocks = []
    for _ in range(nblocks):
        d = rng.normal(size=(nfreq, T)) + rng.uniform(-10, 10, size=(nfreq, 1))
        if rng.uniform() < 0.5:
            d += rng.normal(size=(nfreq, At.shape[1])) @ At.T + Af @ rng.normal(size=(Af.shape[1], T))

        if rng.uniform() < 0.5:
            good = rng.uniform(size=(nfreq_rfi, T)) >= rng.uniform(0, 0.5)
        else:
            good = random_good_samples(rng, 1, nfreq_rfi, T)[0]

        weights = None
        if rng.uniform() < 0.5:
            weights = rng.uniform(0, 2, size=(nfreq, T)) * (rng.uniform(size=(nfreq, T)) >= 0.1)

        blocks.append((d, good, weights))

    return dict(nfreq=nfreq, nfreq_rfi=nfreq_rfi, nt_node=h, nt_unpadded=U, nt_postpadding=P,
                nfreq_intervals=nf, blocks=blocks)


# ------------------------------------------------------------------------------------------------
#
# Independent checks.


# The cutoff of the pseudo-inverse that ReferenceJointDetrender documents (its RCOND), restated
# here, so that the dense solve checks the documented operator rather than whatever RCOND is.
DOCUMENTED_RCOND = 1.0e-12


class DenseProjection:
    """The joint detrender's projection on one window, computed independently of
    ReferenceJointDetrender: an SVD of the explicit design matrix, weighted by sqrt(x) and
    restricted to the valid samples, with each column scaled to unit norm and the singular
    directions with s^2 <= rcond * max(s^2) dropped (the reference's cutoff, by its definition).
    Shares only basis_matrix() with the reference.

    ``Uk`` is an orthonormal basis of the RETAINED span, sqrt(x) times the splines at the valid
    samples (``valid``, flat). The projection is exact in that span only: a direction the cutoff
    drops is left in the output, and some are dropped below the roundoff level of the Gram
    matrix's exact null directions, where no spectrum can tell them apart."""

    def __init__(self, x, nt_node, nfreq_intervals, rcond=DOCUMENTED_RCOND):
        (F, T) = x.shape
        At = basis_matrix(T, T // nt_node)
        Af = basis_matrix(F, nfreq_intervals)

        # Rows are samples (f, t), f major; columns the time splines of every channel, then the
        # frequency splines of every sample.
        A = np.concatenate([np.kron(np.eye(F), At), np.kron(Af, np.eye(T))], axis=1)
        self.shape = (F, T)
        self.valid = (x.ravel() > 0)
        self.sw = np.sqrt(x.ravel()[self.valid])
        B = self.sw[:, None] * A[self.valid]
        norms = np.sqrt((B * B).sum(axis=0))
        B = B[:, norms > 0] / norms[norms > 0]

        self.Uk = np.zeros((B.shape[0], 0))
        if B.shape[1] > 0:
            (U, s, _) = np.linalg.svd(B, full_matrices=False)
            self.Uk = U[:, s**2 > rcond * s[0]**2]

    def apply(self, d):
        """The output for intensity d: d minus its fit at valid samples, 0 elsewhere."""
        y = self.sw * d.ravel()[self.valid]
        out = np.zeros(self.valid.size)
        out[self.valid] = (y - self.Uk @ (self.Uk.T @ y)) / self.sw
        return out.reshape(self.shape)

    def retained(self, d):
        """The part of d in the retained span (at valid samples; 0 elsewhere): d minus apply(d)."""
        return np.where(self.valid.reshape(self.shape), d, 0.0) - self.apply(d)

    def normal_residual(self, out, d):
        """The normal equations in the retained span, Uk^T sqrt(x) out = 0, relative to the norm
        of sqrt(x) d."""
        y = self.sw * d.ravel()[self.valid]
        r = self.Uk.T @ (self.sw * out.ravel()[self.valid])
        return float(np.abs(r).max() / max(np.linalg.norm(y), 1.0e-300)) if r.size else 0.0


def _window_scale(d, x):
    """The largest |d| at a valid sample of a window (1 if none): what errors are relative to."""
    a = np.abs(np.where(x > 0, d, 0.0))
    return max(float(a.max()), 1.0e-300) if (x > 0).any() else 1.0


# ------------------------------------------------------------------------------------------------
#
# The test.


def check_basis(rng):
    """The spline basis (basis_matrix()), on its own: a random global cubic is reproduced
    exactly from its values and (node spacing) x slopes at the nodes; a random spline is C^1 at
    the interior nodes; and every sample is assigned the interval it lies in."""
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


def check_reference_joint_detrender(prob, rng, measure=None):
    """Run every check of the reference on one problem from random_reference_problem(), drawing
    the junk and the in-model baseline from ``rng``. With ``measure`` (a dict), record each
    check's (error, tolerance, smallest kept eigenvalue, largest eigenvalue dropped above
    ROUNDOFF_NULL) under its name instead of asserting it: how the constants above were
    calibrated."""
    (F, h, U, P, nf) = (prob['nfreq'], prob['nt_node'], prob['nt_unpadded'], prob['nt_postpadding'],
                        prob['nfreq_intervals'])
    blocks = prob['blocks']
    tag = (f"(nfreq={F}, nfreq_rfi={prob['nfreq_rfi']}, nt_node={h}, nt_unpadded={U}, nt_postpadding={P},"
           f" nfreq_intervals={nf}, nblocks={len(blocks)})")
    ref = ReferenceJointDetrender(F, U, P, h, nf)

    def check(name, err, lam):
        tol = _tolerance(lam)
        if measure is not None:
            kept = lam[lam > RCOND]
            drop = lam[(lam <= RCOND) & (lam > ROUNDOFF_NULL)]
            measure.setdefault(name, []).append((err, tol, float(kept.min()) if kept.size else 1.0,
                                                 float(drop.max()) if drop.size else 0.0))
            return
        assert err <= tol, f'ReferenceJointDetrender {name}: error {err:.3g} > tolerance {tol:.3g} {tag}'

    def explicit(block, lo, hi):
        """Samples [lo, hi) of a block as (d, x), built here rather than by the reference: x = M W,
        with the mask repeated over each mask channel's channels, and d = 0 where x is."""
        (d, good, weights) = block
        x = np.repeat(good, F // good.shape[0], axis=0)[:, lo:hi].astype(np.float64)
        if weights is not None:
            x = np.where(x > 0, weights[:, lo:hi], 0.0)
        return (np.where(x > 0, d[:, lo:hi], 0.0), x)

    pstate = ref.initial_pstate()
    for (k, (d, good, weights)) in enumerate(blocks):
        (out, new_pstate) = ref.apply(d, good, pstate, weights)
        assert out.shape == (F, U + P) and new_pstate.shape == (2, F, h)

        # The explicit window: the previous block's last unpadded interval, then this block. For
        # the first block there is no lookback (a zero pstate), and the window is the block alone.
        (dw, xw) = explicit(blocks[k], 0, U + P)
        if k > 0:
            (dl, xl) = explicit(blocks[k-1], U - h, U)
            (dw, xw) = (np.concatenate([dl, dw], axis=1), np.concatenate([xl, xw], axis=1))

        (out_w, lam) = joint_detrend(dw, xw, h, nf)
        scale = _window_scale(dw, xw)
        out_w_blk = out_w[:, -(U+P):]
        check('pstate window', float(np.abs(out - out_w_blk).max()) / scale, lam)
        assert np.isfinite(out).all(), f'ReferenceJointDetrender: non-finite output {tag}'

        # Junk under the mask (NaN, infinities, 1e30) changes nothing. The mask here is the
        # beam's, at nfreq_rfi channels, repeated over each mask channel's channels.
        fine = np.repeat(good, F // good.shape[0], axis=0)
        junk = fill_masked_samples(rng, d.astype(np.float32), fine).astype(np.float64)
        junk = np.where(fine, d, junk)
        (out_j, _) = ref.apply(junk, good, pstate, weights)
        check('junk under the mask', float(np.abs(out_j - out).max()) / scale, lam)

        # Exactly 0 at invalid samples.
        valid = xw[:, -(U+P):] > 0
        assert (out[~valid] == 0).all(), f'ReferenceJointDetrender: nonzero output at an invalid sample {tag}'

        pstate = new_pstate

    # The last window: the independent dense solve, the normal equations, idempotence, and an
    # in-model baseline.
    dense = DenseProjection(xw, h, nf)
    if not (np.abs(np.log(lam[lam > 0] / DOCUMENTED_RCOND)) < 0.01).any():   # no eigenvalue at the cutoff itself
        check('dense solve', float(np.abs(out_w - dense.apply(dw)).max()) / scale, lam)
    check('normal equations', dense.normal_residual(out_w, dw), lam)

    (out2, _) = joint_detrend(out_w, xw, h, nf)
    check('idempotence', float(np.abs(out2 - out_w).max()) / scale, lam)

    # Junk under the mask, handed to joint_detrend() directly (apply() zeroes it first).
    junk = fill_masked_samples(rng, dw.astype(np.float32), xw > 0).astype(np.float64)
    (out4, _) = joint_detrend(np.where(xw > 0, dw, junk), xw, h, nf)
    check('junk in the window', float(np.abs(out4 - out_w).max()) / scale, lam)

    # A random in-model baseline, in the retained span (see DenseProjection), is removed.
    At = basis_matrix(dw.shape[1], dw.shape[1] // h)
    Af = basis_matrix(F, nf)
    base = rng.normal(size=(F, At.shape[1])) @ At.T + Af @ rng.normal(size=(Af.shape[1], dw.shape[1]))
    base = dense.retained(base)
    (out3, _) = joint_detrend(base, xw, h, nf)
    check('in-model baseline', float(np.abs(out3).max()) / _window_scale(base, xw), lam)


def test_reference_joint_detrender(iteration=0, rng=None):
    """One random chain of blocks through ReferenceJointDetrender (see the module docstring)."""
    rng = _default_rng(rng)
    check_basis(rng)
    check_reference_joint_detrender(random_reference_problem(rng), rng)


# ------------------------------------------------------------------------------------------------
#
# GpuJointDetrender: checks that do not depend on how it computes (they hold for any
# implementation behind the class). Its output against ReferenceJointDetrender is checked
# where the implementation is: there is no such check here.


def random_gpu_geometry(rng):
    """(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals) for the
    GpuJointDetrender tests: small, valid, with at least 2 beams and 32 mask channels (so that a
    beam with a random mask needs several solver iterations)."""
    nbeams = int(rng.integers(2, 4))
    nfreq_rfi = int(rng.choice([32, 64]))
    nfreq = nfreq_rfi * int(rng.choice([1, 2, 4]))
    nt_node = 32 * int(rng.integers(1, 3))
    nt_unpadded = nt_node * int(rng.integers(1, 4))
    nt_postpadding = nt_node * int(rng.integers(1, 3))
    nfreq_intervals = int(rng.integers(1, 7))
    return (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals)


def _expect_value_error(f, *args, **kwargs):
    try:
        f(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f'expected ValueError from {f.__name__}{args} {kwargs}')


def _check_yaml_and_arguments(rng, geom):
    """The yaml round trip, the yaml keys refused, and the constructor's argument checks."""
    (B, F, C, U, P, h, nf) = geom
    flag = bool(rng.uniform() < 0.5)
    t = GpuJointDetrender(B, F, C, U, P, h, nf, flag)
    d = t.to_yaml_dict()
    assert d == {'class_name': 'GpuJointDetrender', 'nt_node': h, 'nfreq_intervals': nf, 'mask_if_unconverged': flag}, d

    # Through yaml text and back: the bool stays a bool.
    d2 = yaml.safe_load(yaml_string(d))
    t2 = transform_from_yaml_dict(d2, B, F, C, U, P)
    assert isinstance(t2, GpuJointDetrender) and (t2.to_yaml_dict() == d) and (t2.pstate_nelts == t.pstate_nelts)

    # Every key is required, and nothing else is allowed (maxiter is not a yaml key).
    for k in ('nt_node', 'nfreq_intervals', 'mask_if_unconverged'):
        _expect_value_error(GpuJointDetrender.from_yaml_dict, {x: v for (x, v) in d.items() if x != k}, B, F, C, U, P)
    _expect_value_error(GpuJointDetrender.from_yaml_dict, dict(d, maxiter=1), B, F, C, U, P)
    for bad in ('false', 0, 1, None):
        _expect_value_error(GpuJointDetrender.from_yaml_dict, dict(d, mask_if_unconverged=bad), B, F, C, U, P)

    # The constructor's rules: nt_node a positive multiple of 32; nt_unpadded and nt_postpadding
    # multiples of nt_node, nt_postpadding >= nt_node; nfreq_intervals >= 1; a bool flag; maxiter >= 1.
    for bad in (0, 16, 48, -32, 32.0, True):
        _expect_value_error(GpuJointDetrender, B, F, C, U, P, bad, nf, flag)
    _expect_value_error(GpuJointDetrender, B, F, C, 64 * 3 + 32, 64, 64, nf, flag)       # nt_unpadded
    for bad_p in (0, 32, 96):
        _expect_value_error(GpuJointDetrender, B, F, C, 64, bad_p, 64, nf, flag)         # nt_postpadding
    for bad in (0, -1, 2.0, True):
        _expect_value_error(GpuJointDetrender, B, F, C, U, P, h, bad, flag)
    for bad in (0, 1, 'true', None):
        _expect_value_error(GpuJointDetrender, B, F, C, U, P, h, nf, bad)
    _expect_value_error(GpuJointDetrender, B, F, C, U, P, h, nf, flag, maxiter=0)


def _random_block(cp, rng, geom, good_beam0=True):
    """A random (intensity, rfi_mask, good) block of 'geom': noise plus offsets; beam 0 all good
    (if 'good_beam0'), the other beams masked at random at a rate of 20-50%, which no single
    solver iteration can fit."""
    (B, F, C, U, P, h, nf) = geom
    T = U + P
    intensity = (rng.normal(size=(B, F, T)) + rng.uniform(-10, 10, size=(B, F, 1))).astype(np.float32)
    good = rng.uniform(size=(B, C, T)) >= rng.uniform(0.2, 0.5, size=(B, 1, 1))
    if good_beam0:
        good[0] = True
    intensity = fill_masked_samples(rng, intensity, np.repeat(good, F // C, axis=1))
    return (cp.asarray(intensity), cp.asarray(pack_rfi_mask(good)), good)


def _close(cp, a, b, what):
    """Equal to float32 rounding (a different implementation may round differently)."""
    (a, b) = (cp.asnumpy(a), cp.asnumpy(b))
    scale = max(float(np.abs(b).max()), 1.0)
    err = float(np.abs(a - b).max())
    assert err <= 1.0e-5 * scale, f'GpuJointDetrender {what}: max difference {err:.3g}, scale {scale:.3g}'


def _check_forced_flag(cp, rng, geom):
    """maxiter=1 flags every beam with a random mask, and not the all-good beam 0 (one iteration
    solves a mask that is a product of a channel and a time pattern). With mask_if_unconverged
    the flagged beams' masks are cleared, and so is the lookback they save: the next block then
    sees no history. The unflagged beam's lookback does change the next block's output."""
    (B, F, C, U, P, h, nf) = geom
    flag = bool(rng.uniform() < 0.5)
    t1 = GpuJointDetrender(B, F, C, U, P, h, nf, flag, maxiter=1)
    pstate = cp.zeros(t1.pstate_nelts, dtype=cp.float32)

    (intensity, rfi_mask, good) = _random_block(cp, rng, geom)
    mask_in = rfi_mask.copy()
    t1.launch(intensity, rfi_mask, None, pstate)
    flags = cp.asnumpy(t1.flag_counts)
    assert list(flags) == [0] + [1] * (B - 1), f'GpuJointDetrender forced flag: flag_counts {flags}'
    assert (cp.asnumpy(t1.iteration_counts) <= 1).all()
    want = cp.asnumpy(mask_in)
    if flag:
        want[1:] = 0
    assert np.array_equal(cp.asnumpy(rfi_mask), want), f'GpuJointDetrender forced flag: mask (mask_if_unconverged={flag})'

    # The next block, at the default iteration cap: from t1's pstate, and from a zero pstate.
    # With the flagged beams' lookback saved with a cleared mask, the two agree there.
    t2 = GpuJointDetrender(B, F, C, U, P, h, nf, flag)
    (intensity, rfi_mask, good) = _random_block(cp, rng, geom)
    (i_zero, m_zero) = (intensity.copy(), rfi_mask.copy())
    t2.launch(intensity, rfi_mask, None, pstate)
    t2.launch(i_zero, m_zero, None, cp.zeros(t2.pstate_nelts, dtype=cp.float32))
    if flag:
        _close(cp, intensity[1:], i_zero[1:], 'after a cleared mask, against a zero pstate')

    # Beam 0 was not flagged, so its lookback (all good data) is in the fit: the state persists.
    diff = float(cp.abs(intensity[0] - i_zero[0]).max())
    assert diff > 1.0e-3 * max(float(cp.abs(i_zero[0]).max()), 1.0), \
        f'GpuJointDetrender: the lookback in pstate made no difference ({diff:.3g})'


def _check_containers(cp, rng, geom):
    """Inside a Pipeline, block after block, it gives what it gives alone (its pstate slice
    persists); inside an RfiMaskPipeline, at the mask's resolution, a forced flag clears the
    caller's mask and leaves the full-resolution intensity alone."""
    (B, F, C, U, P, h, nf) = geom

    t = GpuJointDetrender(B, F, C, U, P, h, nf, False)
    chain = Pipeline([GpuJointDetrender(B, F, C, U, P, h, nf, False)])
    assert chain.pstate_nelts >= t.pstate_nelts
    (ps, pc) = (cp.zeros(t.pstate_nelts, dtype=cp.float32), cp.zeros(chain.pstate_nelts, dtype=cp.float32))
    for k in range(2):
        (intensity, rfi_mask, _) = _random_block(cp, rng, geom, good_beam0=False)
        (i2, m2) = (intensity.copy(), rfi_mask.copy())
        t.launch(intensity, rfi_mask, None, ps)
        chain.launch(i2, m2, None, pc)
        _close(cp, i2, intensity, f'in a Pipeline, block {k}')
        assert np.array_equal(cp.asnumpy(m2), cp.asnumpy(rfi_mask)), f'GpuJointDetrender in a Pipeline, block {k}: mask'

    # An RfiMaskPipeline downsamples by at least 2.
    Ff = 2 * F if (F == C) else F
    inner = GpuJointDetrender(B, C, C, U, P, h, nf, True, maxiter=1)
    sub = RfiMaskPipeline([inner], Ff)
    assert sub.pstate_nelts >= inner.pstate_nelts
    (intensity, rfi_mask, _) = _random_block(cp, rng, (B, Ff, C, U, P, h, nf))
    (i_in, m_in) = (intensity.copy(), cp.asnumpy(rfi_mask))
    sub.launch(intensity, rfi_mask, None, cp.zeros(sub.pstate_nelts, dtype=cp.float32))
    assert list(cp.asnumpy(inner.flag_counts)) == [0] + [1] * (B - 1)
    m_in[1:] = 0
    assert np.array_equal(cp.asnumpy(rfi_mask), m_in), 'GpuJointDetrender in an RfiMaskPipeline: mask'
    assert np.array_equal(cp.asnumpy(intensity), cp.asnumpy(i_in), equal_nan=True), \
        'RfiMaskPipeline changed the full-resolution intensity'


def test_gpu_joint_detrender(iteration=0, rng=None):
    """One random geometry through the implementation-independent GpuJointDetrender checks
    (see the comment above random_gpu_geometry())."""
    import cupy as cp

    rng = _default_rng(rng)
    geom = random_gpu_geometry(rng)
    _check_yaml_and_arguments(rng, geom)
    _check_forced_flag(cp, rng, geom)
    _check_containers(cp, rng, geom)


# ------------------------------------------------------------------------------------------------
#
# joint_chain_file_dict() (pirate_frb cfrb joint_chain): replacing the detrender pairs of a chain.


_JOINT_FAULTS = ('lone polynomial', 'lone spline', 'pair swapped', 'polynomial axis', 'spline axis', 'pair split')


def random_joint_chain_case(rng):
    """A random chain FILE dict with detrender pairs, and what joint_chain_file_dict() must make
    of it, built independently: a random TEMPLATE tree (Pipelines, RfiMaskPipelines,
    GpuBadChannelMask and GpuStdDevClipper leaves, and placeholders) is expanded twice, each
    placeholder becoming a (GpuPolynomialDetrender, GpuSplineDetrender) pair in the input and one
    GpuJointDetrender in the expected output.

    In about a third of the cases one pair is broken in one of the ways of _JOINT_FAULTS, and the
    conversion must raise; in a few the template has no placeholder at all ('no pair'), which must
    raise too. Returns a dict: geom (nbeams, nfreq, nfreq_rfi, nt_unpadded) for building the
    output; params (nt_postpadding, nt_node, nfreq_intervals, mask_if_unconverged); d_in;
    d_out (None if it must raise); fault (None, a name from _JOINT_FAULTS, or 'no pair');
    npairs; deep (a pair inside a nested container)."""

    # A geometry that GpuJointDetrender and the leaves accept; nfreq > nfreq_rfi so that an
    # RfiMaskPipeline can downsample.
    nfreq_rfi = 32
    nfreq = nfreq_rfi * int(rng.choice([2, 4]))
    nbeams = int(rng.integers(1, 3))
    nt_node = 32 * int(rng.integers(1, 3))
    nt_unpadded = nt_node * int(rng.integers(1, 4))
    params = (nt_node * int(rng.integers(1, 3)), nt_node, int(rng.integers(1, 7)), bool(rng.uniform() < 0.5))

    JOINT = object()   # the placeholder

    def leaf(level):
        if (level == 'rfi') and (rng.uniform() < 0.5):
            return {'class_name': 'GpuStdDevClipper', 'axis': str(rng.choice(['time', 'freq'])), 'sigma': 3.0,
                    'Df': 1, 'Dt': 1, 'two_pass': bool(rng.uniform() < 0.5)}
        lo = float(rng.integers(400, 790)) + 0.25
        return {'class_name': 'GpuBadChannelMask', 'freq_range': [400.0, 800.0], 'mask_ranges': [[lo, lo + 5.5]]}

    def template(level, depth):
        # 'level' is 'full' (nfreq channels) or 'rfi' (nfreq_rfi channels, inside an RfiMaskPipeline).
        items = []
        for _ in range(int(rng.integers(1, 5))):
            r = rng.uniform()
            if r < 0.4:
                items.append(JOINT)
            elif (r < 0.65) and (depth < 2):
                cls = 'RfiMaskPipeline' if ((level == 'full') and (rng.uniform() < 0.6)) else 'Pipeline'
                items.append((cls, template('rfi' if (cls == 'RfiMaskPipeline') else level, depth + 1)))
            else:
                items.append(leaf(level))
        return items

    tmpl = template('full', 0)

    def has_joint(items):
        return any((x is JOINT) or (isinstance(x, tuple) and has_joint(x[1])) for x in items)

    # Most templates have a placeholder; make the 'no pair' case about 5%.
    if (not has_joint(tmpl)) and (rng.uniform() < 0.8):
        tmpl.insert(int(rng.integers(0, len(tmpl) + 1)), JOINT)

    (h, nf, flag) = params[1:]
    joint = {'class_name': 'GpuJointDetrender', 'nt_node': h, 'nfreq_intervals': nf, 'mask_if_unconverged': flag}
    pairs = []     # (the input list holding the pair, the index of its polynomial, depth)

    def expand(items, depth, as_input):
        out = []
        for x in items:
            if x is JOINT and as_input:
                pairs.append((out, len(out), depth))
                out.append({'class_name': 'GpuPolynomialDetrender', 'polydeg': int(rng.integers(0, 6)),
                            'epsilon': 0.01, 'nt_chunk': 1024, 'axis': 'time'})
                out.append({'class_name': 'GpuSplineDetrender', 'nbins': int(rng.integers(1, 9)), 'epsilon': 3.0e-4,
                            'axis': 'freq'})
            elif x is JOINT:
                out.append(dict(joint))
            elif isinstance(x, tuple):
                out.append({'class_name': x[0], 'transforms': expand(x[1], depth + 1, as_input)})
            else:
                out.append(dict(x))
        return out

    # The input's root nt_postpadding: absent, or any value (the conversion replaces it).
    d_in = {'class_name': 'Pipeline', 'nt_unpadded': nt_unpadded}
    if rng.uniform() < 0.7:
        d_in['nt_postpadding'] = int(rng.choice([0, 32, 1024]))
    d_in['transforms'] = expand(tmpl, 0, True)
    d_out = {'class_name': 'Pipeline', 'nt_unpadded': nt_unpadded, 'nt_postpadding': params[0],
             'transforms': expand(tmpl, 0, False)}

    fault = None if pairs else 'no pair'
    if pairs and (rng.uniform() < 0.35):
        fault = str(rng.choice(_JOINT_FAULTS))
        (ts, i, _) = pairs[int(rng.integers(0, len(pairs)))]
        if fault == 'lone polynomial':
            del ts[i+1]
        elif fault == 'lone spline':
            del ts[i]
        elif fault == 'pair swapped':
            (ts[i], ts[i+1]) = (ts[i+1], ts[i])
        elif fault == 'polynomial axis':
            ts[i]['axis'] = str(rng.choice(['freq', 'none']))
        elif fault == 'spline axis':
            ts[i+1]['axis'] = str(rng.choice(['time', 'none']))
        else:
            ts.insert(i + 1, leaf('full'))

    return dict(geom=(nbeams, nfreq, nfreq_rfi, nt_unpadded), params=params, d_in=d_in,
                d_out=(None if fault else d_out), fault=fault, npairs=len(pairs),
                deep=any(depth > 0 for (_, _, depth) in pairs))


def _joint_detrenders(t):
    """The GpuJointDetrender instances in a built chain, in chain order."""
    if isinstance(t, GpuJointDetrender):
        return [t]
    return [j for s in getattr(t, 'transforms', ()) for j in _joint_detrenders(s)]


def test_joint_chain(iteration=0, rng=None):
    """joint_chain_file_dict() on one random_joint_chain_case(): the expected dict (and the input
    untouched), or ValueError on a broken or missing pair; and the expected chain builds, with its
    GpuJointDetrenders where the pairs were, and writes back the same file dict."""
    rng = _default_rng(rng)
    case = random_joint_chain_case(rng)
    (d_in, d_out, fault) = (case['d_in'], case['d_out'], case['fault'])
    (P, h, nf, flag) = case['params']
    saved = copy.deepcopy(d_in)

    if fault is not None:
        try:
            joint_chain_file_dict(d_in, P, h, nf, flag)
        except ValueError:
            assert d_in == saved, 'joint_chain_file_dict modified its argument'
            return
        raise AssertionError(f'joint_chain_file_dict: expected ValueError ({fault})')

    out = joint_chain_file_dict(d_in, P, h, nf, flag)
    assert d_in == saved, 'joint_chain_file_dict modified its argument'
    assert out == d_out, f'joint_chain_file_dict:\n got {out}\n expected {d_out}'
    assert list(out) == ['class_name', 'nt_unpadded', 'nt_postpadding', 'transforms'], list(out)
    assert yaml.safe_load(yaml_string(out)) == out

    (B, F, C, U) = case['geom']
    (d, U2, P2) = yaml_root_geometry(out)
    chain = transform_from_yaml_dict(d, B, F, C, U2, P2)
    assert (chain.nt_unpadded, chain.nt_postpadding) == (U, P)
    joints = _joint_detrenders(chain)
    assert len(joints) == case['npairs']
    assert all((j.nt_node, j.nfreq_intervals, j.mask_if_unconverged) == (h, nf, flag) for j in joints)
    assert chain_yaml_file_dict(chain) == out
