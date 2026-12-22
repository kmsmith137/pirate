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
  - joint_detrend_cg(), the reference for windows too large for a dense solve, against it;
  - the spline basis on its own (cubics reproduced exactly, C^1 at the nodes), which the dense
    solve shares with the reference.

All comparisons are float64 roundoff, relative to the largest |intensity| at a valid sample,
with a tolerance that grows with the conditioning of the fit (see _tolerance()): 1e-10 when the
valid samples constrain every retained spline well, larger where the random mask leaves a
direction nearly unconstrained, as dense linear algebra must.

``test_gpu_joint_detrender()`` checks what GpuJointDetrender promises whatever computes it: the
yaml round trip and the keys it refuses, the constructor's checks, a forced convergence flag
(a small ``maxiter``), which flagged solves have failed (against the solver run in float64) and
``mask_if_unconverged``, and running inside a Pipeline and an RfiMaskPipeline. GpuJointDetrender is
never put in the random chains of the container and driver tests (test_pipeline,
test_chime_pre_dedisperser), whose comparisons are bitwise.

``test_joint_detrender_kernels()`` checks GpuJointDetrender's CUDA kernels against the
reference: random chains of blocks with the kernels' pstate carried, compared block by block
with the projection on the explicit window, within a tolerance derived from the kernels'
stopping rule and float32 rounding (kernel_tolerance()); and, on hard masks where the kernels drop
modes and the reference is no oracle, the properties that still hold (an in-model baseline
removed, output variance not above 1, idempotence, mask_if_unconverged). The section comment
above check_kernels_against_reference() has the details.

``test_joint_detrender_large()`` repeats the comparison with the reference on windows of thousands of
samples and up to about 1000 channels (LARGE_SHAPES). The kernels split their work into blocks of 512
samples or 256 channels, and have loops over 32 mask words or segments, which the small windows never leave.

``test_weighted_joint_fits()`` checks the options of the same kernels that GpuJointDetrender does not
use but MaskFillingJointDetrender does (through launch_weighted_for_test()): weights that differ
per beam, channel and 32-sample segment, and the one-pass fit.

``test_joint_chain()`` checks joint_chain_file_dict(), the conversion behind ``pirate_frb cfrb
joint_chain``, on random chain dicts whose expected conversion the test builds independently (see
random_joint_chain_case()): the dict it returns, its refusal of a broken or missing detrender
pair, and that the result builds.
"""

import copy

import numpy as np
import yaml

from . import GpuJointDetrender, Pipeline, RfiMaskPipeline
from .ReferenceJointDetrender import (RCOND, ReferenceJointDetrender, basis, basis_matrix, gram_matrices, hermite,
                                      joint_detrend, joint_detrend_cg, one_pass_detrend)
from .testutils import default_rng as _default_rng, draw_within_budget, fill_masked_samples, random_good_samples
from .utils import (chain_from_yaml_file_dict, chain_yaml_file_dict, joint_chain_file_dict, pack_rfi_mask,
                    transform_from_yaml_dict, unpack_rfi_mask, yaml_string)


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


# joint_detrend_cg() must agree with joint_detrend() on a window whose spectrum_min (KernelWindow) is at
# least WELL_SPECTRUM_MIN, below, and whose joint spectrum has no eigenvalue between ROUNDOFF_NULL and
# CG_JOINT_MIN. On others, rounding can stop it early (LargeKernelWindow then does not use the result), and
# which directions the two drop is arbitrary. CG_RELRES: the relative residual that it must reach (3e-5
# is the kernels'). CG_TOL: the largest difference of the outputs, relative to _window_scale().
# MEASURED (263 windows of 2000 draws): at most 1.2e-11 and 2.3e-11.
CG_JOINT_MIN = 1.0e-5
CG_RELRES = 1.0e-8
CG_TOL = 1.0e-9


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

    if KernelWindow(dw, xw, h, nf, joint=False).well and not ((lam > ROUNDOFF_NULL) & (lam < CG_JOINT_MIN)).any():
        (out_cg, info) = joint_detrend_cg(dw, xw, h, nf)
        err = float(np.abs(out_cg - out_w).max()) / scale
        if measure is not None:
            measure.setdefault('conjugate gradients', []).append((err, CG_TOL, info['relres'], len(info['history'])))
        else:
            assert (info['relres'] <= CG_RELRES) and (err <= CG_TOL), \
                f"joint_detrend_cg: error {err:.3g} > {CG_TOL:.3g}, relative residual {info['relres']:.3g} {tag}"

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
# implementation behind the class). The CUDA kernels' output against ReferenceJointDetrender is
# checked by test_joint_detrender_kernels() below.


def random_gpu_geometry(rng):
    """(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals) for the
    GpuJointDetrender tests: small, valid, with at least 2 beams and 32 mask channels (so that a
    beam with a random mask needs several solver iterations). Within the sizes the kernels are
    compiled for (nfreq/nfreq_rfi 16 or 1), and with nfreq_rfi >= 16 nfreq_intervals, so that the
    class also runs at nfreq_rfi channels (inside an RfiMaskPipeline)."""
    nbeams = int(rng.integers(2, 4))
    nfreq_rfi = int(rng.choice([32, 64]))
    nfreq = nfreq_rfi * int(rng.choice([1, 16]))
    nt_node = 32 * int(rng.integers(1, 3))
    nt_unpadded = nt_node * int(rng.integers(1, 4))
    nt_postpadding = nt_node * int(rng.integers(1, 3))
    nfreq_intervals = int(rng.integers(1, nfreq_rfi // 16 + 1))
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


def solver_relative_residual(d, x, nt_node, nfreq_intervals, niter):
    """The relative residual sqrt(r.z / r0.z0) that GpuJointDetrender's solver reaches after
    'niter' iterations on the window (d, x), from the same conjugate gradients in float64: on the
    frequency coefficients, with the time coefficients eliminated, and the per-sample Gram
    matrices as preconditioner (KernelWindow has the notation)."""
    return float(joint_detrend_cg(d, x, nt_node, nfreq_intervals, tol=0.0, maxiter=niter)[1]['history'][-1])


# A flagged solve has failed if its final relative residual is above this (jd_failed_relres2, the
# square, in JointDetrenderKernels.hpp). Keep in sync. The kernels compute the residual in
# float32: a solve within FAILED_MARGIN of the threshold (relative) may go either way. MEASURED
# (3400 beams, the closest 4e-4 from the threshold): no disagreement at all.
KERNEL_FAILED_RELRES = 1.0e-2
FAILED_MARGIN = 0.01


def random_forced_maxiter(rng):
    """The maxiter of _check_forced_flag(), 1 or 2. MEASURED (450 beams with a random mask): after 1
    iteration the relative residual is 0.02 to 0.12, so every beam fails; after 2 it is 1e-3 to
    0.06, and about half fail; every one is flagged (above 3e-5) either way."""
    return int(rng.integers(1, 3))


def _check_forced_flag(cp, rng, geom):
    """A small maxiter flags every beam with a random mask, and not the all-good beam 0 (one
    iteration solves a mask that is a product of a channel and a time pattern). The flagged beams
    that have FAILED are the ones whose residual is still above the threshold, as the same solver in
    float64 says. With mask_if_unconverged the failed beams' masks are cleared, and so is the
    lookback they save: the next block then sees no history. The other beams keep their mask, and
    beam 0's lookback does change the next block's output."""
    (B, F, C, U, P, h, nf) = geom
    flag = bool(rng.uniform() < 0.5)
    maxiter = random_forced_maxiter(rng)
    t1 = GpuJointDetrender(B, F, C, U, P, h, nf, flag, maxiter=maxiter)
    pstate = cp.zeros(t1.pstate_nelts, dtype=cp.float32)

    (intensity, rfi_mask, good) = _random_block(cp, rng, geom)
    (mask_in, d_in) = (rfi_mask.copy(), cp.asnumpy(intensity).astype(np.float64))
    t1.launch(intensity, rfi_mask, scratch=None, pstate=pstate)
    (flags, failed) = (cp.asnumpy(t1.flag_counts), cp.asnumpy(t1.failed_counts))
    assert list(flags) == [0] + [1] * (B - 1), f'GpuJointDetrender forced flag: flag_counts {flags} (maxiter {maxiter})'
    assert (cp.asnumpy(t1.iteration_counts) <= maxiter).all()
    assert failed[0] == 0, 'GpuJointDetrender forced flag: an unflagged beam failed'
    for b in range(1, B):
        x = np.repeat(good[b], F // C, axis=0).astype(np.float64)       # the lookback is empty
        rel = solver_relative_residual(d_in[b], x, h, nf, maxiter)
        if abs(rel / KERNEL_FAILED_RELRES - 1.0) > FAILED_MARGIN:
            assert failed[b] == (rel > KERNEL_FAILED_RELRES), \
                f'GpuJointDetrender: failed_counts {failed[b]} at relative residual {rel:.3g} (maxiter {maxiter})'
    failed = failed.astype(bool)

    want = cp.asnumpy(mask_in)
    if flag:
        want[failed] = 0
    assert np.array_equal(cp.asnumpy(rfi_mask), want), \
        f'GpuJointDetrender forced flag: mask (mask_if_unconverged={flag}, failed {failed})'

    # The next block, at the default iteration cap: from t1's pstate, and from a zero pstate.
    # With the failed beams' lookback saved with a cleared mask, the two agree there.
    t2 = GpuJointDetrender(B, F, C, U, P, h, nf, flag)
    (intensity, rfi_mask, good) = _random_block(cp, rng, geom)
    (i_zero, m_zero) = (intensity.copy(), rfi_mask.copy())
    t2.launch(intensity, rfi_mask, scratch=None, pstate=pstate)
    t2.launch(i_zero, m_zero, scratch=None, pstate=cp.zeros(t2.pstate_nelts, dtype=cp.float32))
    if flag and failed.any():
        _close(cp, intensity[failed], i_zero[failed], 'after a cleared mask, against a zero pstate')

    # Beam 0 was not flagged, so its lookback (all good data) is in the fit: the state persists.
    diff = float(cp.abs(intensity[0] - i_zero[0]).max())
    assert diff > 1.0e-3 * max(float(cp.abs(i_zero[0]).max()), 1.0), \
        f'GpuJointDetrender: the lookback in pstate made no difference ({diff:.3g})'


def _check_containers(cp, rng, geom):
    """Inside a Pipeline, block after block, it gives what it gives alone (its pstate slice
    persists); inside an RfiMaskPipeline, at the mask's resolution, a failed solve clears the
    caller's mask and leaves the full-resolution intensity alone."""
    (B, F, C, U, P, h, nf) = geom

    t = GpuJointDetrender(B, F, C, U, P, h, nf, False)
    chain = Pipeline([GpuJointDetrender(B, F, C, U, P, h, nf, False)])
    assert chain.pstate_nelts >= t.pstate_nelts
    (ps, pc) = (cp.zeros(t.pstate_nelts, dtype=cp.float32), cp.zeros(chain.pstate_nelts, dtype=cp.float32))
    for k in range(2):
        (intensity, rfi_mask, _) = _random_block(cp, rng, geom, good_beam0=False)
        (i2, m2) = (intensity.copy(), rfi_mask.copy())
        t.launch(intensity, rfi_mask, scratch=None, pstate=ps)
        chain.launch(i2, m2, scratch=None, pstate=pc)
        _close(cp, i2, intensity, f'in a Pipeline, block {k}')
        assert np.array_equal(cp.asnumpy(m2), cp.asnumpy(rfi_mask)), f'GpuJointDetrender in a Pipeline, block {k}: mask'

    # An RfiMaskPipeline downsamples by at least 2.
    Ff = 2 * F if (F == C) else F
    inner = GpuJointDetrender(B, C, C, U, P, h, nf, True, maxiter=1)
    sub = RfiMaskPipeline([inner], Ff)
    assert sub.pstate_nelts >= inner.pstate_nelts
    (intensity, rfi_mask, _) = _random_block(cp, rng, (B, Ff, C, U, P, h, nf))
    (i_in, m_in) = (intensity.copy(), cp.asnumpy(rfi_mask))
    sub.launch(intensity, rfi_mask, scratch=None, pstate=cp.zeros(sub.pstate_nelts, dtype=cp.float32))
    assert list(cp.asnumpy(inner.flag_counts)) == [0] + [1] * (B - 1)
    m_in[cp.asnumpy(inner.failed_counts) > 0] = 0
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
# GpuJointDetrender's CUDA kernels against the reference, and their properties where the
# reference is not the oracle.
#
# check_kernels_against_reference() runs a random chain of blocks (random_kernel_problem())
# through the kernels, carrying their pstate (the lookback), and checks every block and beam:
#
#   - always: the output is finite and exactly 0 at masked samples; only a flagged solve can have
#     failed; the mask is unchanged, except that with mask_if_unconverged a failed beam's mask is
#     cleared (and only its own);
#   - on a WELL-CONSTRAINED window (KernelWindow), against joint_detrend() on the explicit window
#     that the test builds (the previous block's input at its last unpadded node interval, then
#     the block; no lookback at the start of the chain, or after a cleared mask): the 2-norm of
#     the difference within kernel_tolerance(), a bound derived from the kernels' stopping rule
#     plus a float32 rounding term. A beam the kernels did NOT flag must meet the stopping
#     tolerance's bound, so a slow window (the 'stair' masks) that is not flagged fails here:
#     this is how the flag is checked on the families that do not converge in 16 iterations.
#     Conversely, a window where CG converges fast and float32 rounding is no obstacle must not
#     be flagged (kernel_must_converge());
#   - two runs (two instances; the kernels' sums use atomics) agree within twice that.
#
# check_kernel_properties() takes one window with a hard mask (dead channels, long gaps,
# staircases, diagonal bands, few valid samples, two halves linked by short runs), where the
# kernels drop modes and the reference is no oracle, shared by many beams, and checks what holds
# whatever modes are dropped, for the beams the kernels did not flag: an in-model baseline is
# removed (the leak bound below); the output's 2-norm is not above the input's (this for every beam
# that has not failed); the output variance per sample, over beams of white noise, is not above 1 (Monte Carlo, with a bound for
# the number of beams); the detrender applied twice changes little (idempotence). For every
# beam: finite output, 0 at masked samples, mask_if_unconverged as above.


# The kernels' constants that the tolerances below derive from (JointSplineFit.cu). Keep in sync.
KERNEL_CG_TOL = 3.0e-5          # cg_tol: CG stops once sqrt(r.G_b^- r) <= this * sqrt(rz0)
KERNEL_NOTHING_REL = 1.0e-4     # cg_nothing_rel: no iteration if sqrt(rz0) <= this * sqrt(v.G_b^- v)
EPS32 = float(np.finfo(np.float32).eps)

# A window is WELL CONSTRAINED (KernelWindow.well) if
#   - every channel's time Gram matrix and every sample's frequency Gram matrix, scaled to unit
#     diagonal and restricted to the splines with a valid sample, has smallest eigenvalue >=
#     WELL_SPECTRUM_MIN. The kernels drop a mode only below 1e-6 (time) and 3e-6 (frequency) of
#     that scale, so they drop none, and compute the reference's projection up to the stopping
#     tolerance and float32 rounding;
#   - and the reference's spectrum has no eigenvalue between ROUNDOFF_NULL and WELL_JOINT_MIN
#     (relative): its exact null directions are told apart from the rest with a wide margin, and
#     the reference keeps every direction the kernels' CG works on.
WELL_SPECTRUM_MIN = 1.0e-5
WELL_JOINT_MIN = 1.0e-8

# KernelWindow's computation of mu: a squared singular value of K within MU_NULL of 1 is a null
# direction (see KernelWindow).
MU_NULL = 1.0e-6

# The tolerance's two constants (kernel_tolerance()). K_CG is a margin on a bound that holds in
# exact arithmetic (the kernels evaluate the stopping test in float32); C_32 scales the rounding
# term, which is a model. MEASURED on 1800 draws (6400 well-constrained windows), with the
# kernels' algorithm also run in float64 to split the error: the stopping part reaches 0.96 of
# its exact-arithmetic bound, never more; the float32 part at most 0.15 of the rounding term
# (0.33 where the float32 iterations wander as far as the stopping tolerance allows); the whole
# error at most 0.30 of the tolerance (p99 0.21) unflagged, 0.05 flagged.
K_CG = 2.0
C_32 = 1.0

# A well-constrained window that the kernels must NOT flag (kernel_must_converge()): exact CG
# reaches KERNEL_CG_TOL/10 within 16 iterations by CG's bound, and the float32 rounding term is
# at most MUST_CONVERGE_F32 times the stopping tolerance's term (the kernels' float32 residual
# then reaches the tolerance). MEASURED (6400 windows): no window that meets this was flagged
# (half of them do); every flagged window whose CG converges fast had the rounding term above 460
# times the other, the float32 floor.
MUST_CONVERGE_F32 = 10.0


def _kernel_shapes():
    """Every (rf, nt_node, nt_unpadded, nt_postpadding, nfreq, nfreq_intervals, nbeams) the
    GpuJointDetrender tests draw from: both compiled mask tiles (rf = nfreq/nfreq_rfi, 16 or
    1), nt_node 32 or 64 with windows of 3 to 6 time intervals, up to 128 channels (64 with
    rf = 1), up to 7 frequency intervals (and nfreq >= 16 nfreq_intervals), 1 to 3 beams; and
    nt_node 128, the kernels' path for production's node spacings (multiples of 128), in the
    smallest windows (3 intervals, 384 samples) with up to 32 channels and 2 frequency
    intervals, one beam."""
    shapes = []
    for rf in (16, 1):
        for h in (32, 64):
            for ku in (1, 2, 3):
                for kp in (1, 2):
                    for m in (range(1, 9) if (rf == 16) else range(1, 5)):
                        for nf in range(1, min(7, m) + 1):
                            for nbeams in (1, 2, 3):
                                shapes.append((rf, h, ku*h, kp*h, 16*m, nf, nbeams))
        for m in (1, 2):
            for nf in range(1, m + 1):
                shapes.append((rf, 128, 128, 128, 16*m, nf, 1))
    return shapes


KERNEL_SHAPES = _kernel_shapes()
KERNEL_NBLOCKS = 3


def _kernel_cost(shape):
    """Time of one draw, in arbitrary units: per window of each beam, the reference's
    eigendecomposition (n^3 for n unknowns)."""
    (rf, h, U, P, F, nf, B) = shape
    return B * KERNEL_NBLOCKS * _unknowns(F, h, h + U + P, nf)**3


# MEASURED: test_joint_detrender_kernels() takes about 0.7 s per iteration on average (16 BLAS
# threads, cf06), its most expensive shapes (nfreq_intervals 7, or nt_node 64 with 3 beams)
# about 3 s.
KERNEL_COST_BUDGET = 8.0e9

# How the factors of a shape are drawn (random_kernel_shape()): nt_node 128 with probability
# KERNEL_P128 (in its few small shapes); otherwise nt_node 64 with probability KERNEL_P64, else
# 32; nfreq_intervals from KERNEL_NF_PROBS (1 .. 7, the kernels' maximum; production has 6),
# at most 4 with nt_node 64; nbeams from KERNEL_NBEAMS_PROBS. The reference's cost grows fast
# with nfreq_intervals and the window, so the rarer factors come at the cheapest shapes that
# have them.
KERNEL_P128 = 0.1
KERNEL_P64 = 0.35
KERNEL_NF_PROBS = (0.2125, 0.2125, 0.2125, 0.2125, 0.05, 0.05, 0.05)
KERNEL_NBEAMS_PROBS = (0.5, 0.25, 0.25)


def random_kernel_shape(rng):
    """A random (rf, nt_node, nt_unpadded, nt_postpadding, nfreq, nfreq_intervals, nbeams) from
    KERNEL_SHAPES, its factors drawn as the comment above says, then the rest within
    KERNEL_COST_BUDGET (or 1.5 times the cheapest candidate, if that is more; and one beam if
    even the cheapest with the drawn nbeams costs more than twice the budget)."""
    if rng.uniform() < KERNEL_P128:
        cands = [x for x in KERNEL_SHAPES if x[1] == 128]
    else:
        h = 64 if (rng.uniform() < KERNEL_P64) else 32
        p = np.array(KERNEL_NF_PROBS[:4] if (h == 64) else KERNEL_NF_PROBS)
        nf = 1 + int(rng.choice(len(p), p=p/p.sum()))
        nbeams = 1 + int(rng.choice(3, p=KERNEL_NBEAMS_PROBS))
        cands = [x for x in KERNEL_SHAPES if (x[1], x[5], x[6]) == (h, nf, nbeams)]
        if min(_kernel_cost(x) for x in cands) > 2 * KERNEL_COST_BUDGET:
            cands = [x for x in KERNEL_SHAPES if (x[1], x[5], x[6]) == (h, nf, 1)]
    budget = max(KERNEL_COST_BUDGET, 1.5 * min(_kernel_cost(x) for x in cands))
    return draw_within_budget(rng, cands, _kernel_cost, budget)

# The mask families of random_kernel_problem(), per beam, and how often each is drawn. 'well'
# masks are almost always well constrained; 'random' (testutils.random_good_samples()) covers
# dead rows, runs, all good and all masked; the others are the hard families of the edge test.
KERNEL_MASK_KINDS = ('well', 'random', 'dead', 'gap', 'stair', 'few')
KERNEL_MASK_PROBS = (0.5, 0.2, 0.075, 0.075, 0.075, 0.075)
# The same for LARGE_SHAPES, where a 'random' or 'stair' mask is never well constrained.
LARGE_MASK_PROBS = (0.6, 0.05, 0.1, 0.1, 0.05, 0.1)


def kernel_mask_probs(shape):
    """The probabilities of KERNEL_MASK_KINDS for a problem of this shape (None: a small one)."""
    return LARGE_MASK_PROBS if (shape in LARGE_SHAPES) else KERNEL_MASK_PROBS


def _kernel_mask(rng, kind, nfreq_rfi, nt):
    """A random mask (nfreq_rfi, nt), True = good, of one of KERNEL_MASK_KINDS."""
    if kind == 'well':
        return rng.uniform(size=(nfreq_rfi, nt)) < rng.uniform(0.8, 1.0)
    if kind == 'random':
        return random_good_samples(rng, 1, nfreq_rfi, nt)[0]

    good = rng.uniform(size=(nfreq_rfi, nt)) < 0.9
    if kind == 'dead':
        good[rng.uniform(size=nfreq_rfi) < 0.3] = False
    elif kind == 'gap':
        t0 = int(rng.integers(0, nt))
        good[:, t0:t0 + int(rng.integers(nt // 4, nt // 2))] = False
    elif kind == 'stair':
        # A diagonal band masked, a third of the block wide: CG's slowest family.
        for c in range(nfreq_rfi):
            t = int(nt * (c + 0.5) / nfreq_rfi)
            good[c, max(0, t - nt // 6):t + nt // 6] = False
    elif kind == 'few':
        rows = rng.uniform(size=nfreq_rfi) < 0.3
        good[rows] = rng.uniform(size=(int(rows.sum()), nt)) < 0.03
    return good


# Shapes far beyond the smallest code paths, in the format of KERNEL_SHAPES, for the tests that use
# LargeKernelWindow (here and in test_mask_filling_joint_detrender.py): windows of 1536 to 2560 samples (the
# kernels' blocks have 512, a warp's 32 mask words or segments cover 1024), 272 to 1040 channels (blocks of
# 256, not always filled), nt_node 256 to 512 as in production, both mask tiles, nt_unpadded a multiple of 128.
LARGE_SHAPES = [(rf, h, U, P, F, nf, B)
                for (rf, F) in ((16, 272), (16, 528), (16, 1040), (1, 272), (1, 528))
                for (h, U, P) in ((256, 1024, 256), (256, 1280, 512), (384, 1152, 384), (384, 1536, 384), (512, 1536, 512))
                for nf in (2, 3, 4, 6) for B in (1, 2)]

# The tests at LARGE_SHAPES run on one iteration in this many, since they are slow. MEASURED (8 BLAS threads,
# cf00): test_joint_detrender_large() takes 0.6 s per draw, test_mask_filling_large() 1.8 s.
LARGE_EVERY = 5


def random_large_shape(rng):
    return LARGE_SHAPES[int(rng.integers(0, len(LARGE_SHAPES)))]


def random_kernel_problem(rng, shape=None):
    """A random chain of KERNEL_NBLOCKS blocks for GpuJointDetrender, of the given shape (as in
    KERNEL_SHAPES) or of a random_kernel_shape(): a dict with the geometry
    (``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_node``, ``nt_unpadded``, ``nt_postpadding``,
    ``nfreq_intervals``), ``kinds`` (each beam's mask family, from KERNEL_MASK_KINDS),
    ``mask_if_unconverged``, and ``blocks``, a list of (intensity, good) per block: float32
    (nbeams, nfreq, nt_padded) with junk (NaN, infinities, 1e30) at masked samples, and bool
    (nbeams, nfreq_rfi, nt_padded). The blocks are independent draws, so that a block's lookback
    must come from the previous block.

    Intensity: white noise of rms 1; plus an offset per channel, uniform in [-A, A] with A
    log-uniform in [1, 100] (the float32 rounding scales with it); plus, in 3/4 of the blocks, a
    baseline in the splines (time splines per channel and frequency splines per sample, random
    coefficients of rms up to 3).
    """
    (rf, h, U, P, F, nf, B) = random_kernel_shape(rng) if (shape is None) else shape
    (C, T) = (F // rf, U + P)
    kinds = [str(rng.choice(KERNEL_MASK_KINDS, p=kernel_mask_probs(shape))) for _ in range(B)]

    At = basis_matrix(T, T // h)
    Af = basis_matrix(F, nf)
    blocks = []
    for _ in range(KERNEL_NBLOCKS):
        a = 10.0 ** rng.uniform(0, 2)
        d = rng.normal(size=(B, F, T)) + rng.uniform(-a, a, size=(B, F, 1))
        if rng.uniform() < 0.75:
            amp = rng.uniform(0, 3)
            d += amp * (rng.normal(size=(B, F, At.shape[1])) @ At.T)
            d += amp * np.einsum('fk,bkt->bft', Af, rng.normal(size=(B, Af.shape[1], T)))
        good = np.stack([_kernel_mask(rng, k, C, T) for k in kinds])
        intensity = fill_masked_samples(rng, d.astype(np.float32), np.repeat(good, rf, axis=1))
        blocks.append((intensity, good))

    return dict(nbeams=B, nfreq=F, nfreq_rfi=C, nt_node=h, nt_unpadded=U, nt_postpadding=P, nfreq_intervals=nf,
                kinds=kinds, mask_if_unconverged=bool(rng.uniform() < 0.5), blocks=blocks)


def _launch_counted(t, x, m, scratch, pstate):
    """t.launch() on cupy arrays, and the launch's flags, iterations and failures per beam (numpy),
    from the differences of the cumulative counters."""
    import cupy as cp
    counts = lambda: [cp.asnumpy(c) for c in (t.flag_counts, t.iteration_counts, t.failed_counts)]
    c0 = counts()
    t.launch(x, m, scratch=scratch, pstate=pstate)
    return tuple(c1 - c for (c1, c) in zip(counts(), c0))


def run_kernel_chain(prob, mask_if_unconverged):
    """Launch a fresh GpuJointDetrender on the problem's blocks in order, carrying one pstate.
    Returns a list per block of (intensity out, mask out (unpacked, bool), flags, iterations,
    failures), numpy arrays, the last three per beam."""
    import cupy as cp

    (B, F, C, U, P, h, nf) = (prob['nbeams'], prob['nfreq'], prob['nfreq_rfi'], prob['nt_unpadded'],
                              prob['nt_postpadding'], prob['nt_node'], prob['nfreq_intervals'])
    t = GpuJointDetrender(B, F, C, U, P, h, nf, mask_if_unconverged)
    scratch = cp.zeros(t.scratch_nelts, dtype=cp.float32)
    pstate = cp.zeros(t.pstate_nelts, dtype=cp.float32)
    res = []
    for (intensity, good) in prob['blocks']:
        (x, m) = (cp.asarray(intensity), cp.asarray(pack_rfi_mask(good)))
        counts = _launch_counted(t, x, m, scratch, pstate)
        res.append((cp.asnumpy(x), unpack_rfi_mask(cp.asnumpy(m))) + counts)
    return res


def _unit_diagonal(G):
    """G (n, p, p) scaled to unit diagonal, rows and columns with a zero diagonal (a spline with
    no valid sample, which every solver drops exactly) replaced by those of the identity."""
    p = G.shape[-1]
    g = np.einsum('nii->ni', G)
    s = np.where(g > 0, 1.0 / np.sqrt(np.where(g > 0, g, 1.0)), 0.0)
    Gs = G * s[:, :, None] * s[:, None, :]
    Gs[:, np.arange(p), np.arange(p)] += (g <= 0)
    return Gs


def _pinv_sqrt(G):
    """G^(-1/2) of each symmetric (p, p) matrix in G (n, p, p), 0 on the null space (the
    splines with no valid sample)."""
    (lam, V) = np.linalg.eigh(G)
    big = lam > 1.0e-14 * np.maximum(lam[..., -1:], 1.0e-300)
    inv = np.where(big, 1.0 / np.sqrt(np.where(big, lam, 1.0)), 0.0)
    return np.einsum('nij,nj,nkj->nik', V, inv, V)


class KernelWindow:
    """One beam's window (d, x), float64 (nfreq, nt_window), built by the test, with what
    check_kernels_against_reference() needs to know about it.

    ``well``: whether it is well constrained (see WELL_SPECTRUM_MIN); ``spectrum_min``, the
    smallest eigenvalue of its per-channel and per-sample Gram matrices (unit diagonal);
    ``dmax``, the largest sqrt(x) |d|; ``nvalid``, the number of valid samples. (x is 1 at the valid
    samples of GpuJointDetrender's windows. With other weights, every norm here and in
    kernel_tolerance() is the weighted one.)

    For a well-constrained window, also ``out`` and ``lam``, joint_detrend()'s output (on the
    window) and spectrum, and the quantities of the kernels' CG, in float64. With u = A_t^T X d
    per channel and v = A_f^T X d per sample, the kernels first fit the time splines alone,
    a0 = G_a^- u, then run CG on the Schur complement S = G_b - C^T G_a^- C (C = A_t^T X A_f,
    the coupling) for the frequency coefficients, from the residual r0 = v - C^T a0, with the
    per-sample G_b^- as preconditioner:

    - ``rz0`` = r0.G_b^- r0, and ``vv`` = v.G_b^- v, which the "nothing to solve" rule compares
      it with;
    - ``mu``: a lower bound for the smallest nonzero eigenvalue of S relative to G_b (of
      G_b^-1/2 S G_b^-1/2), which sets how slowly CG converges. With K = G_a^-1/2 C G_b^-1/2,
      that eigenvalue is 1 - s^2 for s the largest singular value of K below 1 (s = 1 in the null
      directions: products of a time and a frequency spline, which both families contain). It is
      at least ``lam_min``, the smallest eigenvalue the reference keeps (kernel_tolerance() says
      why).
    """

    # The reference's joint fit, for windows of the size that this class is meant for.
    joint_fit = staticmethod(joint_detrend)

    def __init__(self, d, x, nt_node, nfreq_intervals, joint=True):
        """With joint=False, stop before the joint fit's quantities, which are slow: enough for
        float32_tolerance()."""
        (F, T) = x.shape
        At = basis_matrix(T, T // nt_node)
        Af = basis_matrix(F, nfreq_intervals)
        Ga = gram_matrices(x, At)
        Gb = gram_matrices(x.T, Af)
        self.spectrum_min = min(float(np.linalg.eigvalsh(_unit_diagonal(Ga))[:, 0].min()),
                                float(np.linalg.eigvalsh(_unit_diagonal(Gb))[:, 0].min()))
        self.dmax = max(float((np.sqrt(x) * np.abs(np.where(x > 0, d, 0.0))).max()), 1.0e-300)
        self.nvalid = int((x > 0).sum())
        self.well = (self.nvalid > 0) and (self.spectrum_min >= WELL_SPECTRUM_MIN)
        if self.well and joint:
            self._solve(d, x, nt_node, nfreq_intervals, At, Af, Ga, Gb)

    def _solve(self, d, x, nt_node, nfreq_intervals, At, Af, Ga, Gb):
        """The reference's output, and what kernel_tolerance() needs; may clear ``well``."""
        (F, T) = x.shape
        (self.out, self.lam) = joint_detrend(d, x, nt_node, nfreq_intervals)
        self.lam_min = float(self.lam[self.lam > RCOND].min())
        self.well = not ((self.lam > ROUNDOFF_NULL) & (self.lam < WELL_JOINT_MIN)).any()
        if not self.well:
            return

        xd = np.where(x > 0, x * d, 0.0)
        Gbi = np.linalg.pinv(Gb)
        a0 = np.einsum('fij,fj->fi', np.linalg.pinv(Ga), xd @ At)
        r0 = (x * np.where(x > 0, d - a0 @ At.T, 0.0)).T @ Af
        v = xd.T @ Af
        self.rz0 = float(np.einsum('ti,tij,tj->', r0, Gbi, r0))
        self.vv = float(np.einsum('ti,tij,tj->', v, Gbi, v))

        # K = G_a^-1/2 C G_b^-1/2, rows (f, j) and columns (t, k); its squared singular values are
        # the eigenvalues of K K^T or K^T K, whichever is smaller. The null directions come out at
        # 1 - s^2 of up to about 1e-7 (rounding, amplified by the conditioning of G_a and G_b), so
        # they are told apart from the rest only where lam_min, a lower bound for mu, is above
        # MU_NULL; elsewhere mu is taken as lam_min itself. Either way mu is not overestimated:
        # a null direction mistaken for a genuine one can only make it smaller.
        (pt, pf) = (At.shape[1], Af.shape[1])
        self.mu = self.lam_min
        if self.lam_min >= MU_NULL:
            K = np.einsum('ft,ti,fk->fitk', x, At, Af)
            K = np.einsum('fji,fitk->fjtk', _pinv_sqrt(Ga), K)
            K = np.einsum('fjtk,tkl->fjtl', K, _pinv_sqrt(Gb)).reshape(F * pt, T * pf)
            s2 = np.linalg.eigvalsh(K @ K.T if (F * pt <= T * pf) else K.T @ K)
            s2 = s2[s2 < 1.0 - MU_NULL]
            self.mu = max(self.lam_min, float(1.0 - s2.max()) if s2.size else 1.0)


class LargeKernelWindow(KernelWindow):
    """KernelWindow for windows that are too large for its dense linear algebra (LARGE_SHAPES): the reference
    is joint_detrend_cg(), and ``mu`` is the smallest eigenvalue that its iterations saw. That is an upper
    bound for the mu of KernelWindow, but close to it (or to the part of the spectrum that the data excite,
    which is what the kernels' error depends on). ``well`` also requires that the reference converged."""

    joint_fit = staticmethod(joint_detrend_cg)

    def _solve(self, d, x, nt_node, nfreq_intervals, At, Af, Ga, Gb):
        (self.out, info) = joint_detrend_cg(d, x, nt_node, nfreq_intervals)
        (self.rz0, self.vv, self.mu) = (info['rz0'], info['vv'], info['mu'])
        self.well = (info['relres'] <= CG_RELRES)


def kernel_tolerance(w, flagged, niter):
    """The largest 2-norm (over the block's valid samples, weighted by x) of the kernels' output minus
    the reference's, on a well-constrained KernelWindow w, given the kernels' flag and iteration
    count. Two terms:

    - CG'S STOPPING ERROR, a bound that holds in exact arithmetic. The time coefficients are
      eliminated exactly, so the error is a baseline whose 2-norm squared is db.S db = r.S^- r,
      for db the error of the frequency coefficients and r the final residual. And r.S^- r <=
      r.G_b^- r / mu. Unflagged, the kernels stopped at sqrt(r.G_b^- r) <= KERNEL_CG_TOL
      sqrt(rz0), so the error is at most KERNEL_CG_TOL sqrt(rz0 / mu); if they skipped CG
      ("nothing to solve"), at most sqrt(rz0 / mu), the whole frequency fit. Flagged, after
      'niter' iterations, CG's bound 2 rho^niter sqrt(rz0 / mu), rho = (1 - sqrt(mu)) /
      (1 + sqrt(mu)), since the preconditioned S has eigenvalues in [mu, 1].
      (Why mu >= lam_min: mu is the smallest nonzero eigenvalue of the reference's Gram matrix
      relative to its block diagonal (blocks G_a, G_b); scaled to unit diagonal, those blocks
      are principal submatrices of the reference's scaled matrix, so their largest eigenvalue is
      at most its largest one, and lam_min is relative to that.)
    - FLOAT32 ROUNDING: EPS32 dmax sqrt(nvalid) / spectrum_min. The kernels store the factors of
      the per-channel and per-sample Gram matrices in float32, a relative error of EPS32 times
      their condition number (at most 7/spectrum_min: unit diagonal, 7 entries of at most 1 per
      row), and the coefficients they act on are of the size of the data (dmax).

    times the constants K_CG and C_32 (see above)."""
    scale = np.sqrt(w.rz0 / w.mu)
    if flagged:
        rho = (1.0 - np.sqrt(w.mu)) / (1.0 + np.sqrt(w.mu))
        cg = 2.0 * rho**niter
    elif w.rz0 <= 4 * KERNEL_NOTHING_REL**2 * w.vv:      # near or below the threshold: CG may be skipped
        cg = 1.0
    else:
        cg = KERNEL_CG_TOL
    return (K_CG * cg * scale) + float32_tolerance(w)


def float32_tolerance(w):
    """The second term of kernel_tolerance(), the only one for a fit without iteration."""
    return C_32 * EPS32 * w.dmax * np.sqrt(w.nvalid) / w.spectrum_min


def kernel_must_converge(w):
    """Whether the kernels must converge (not flag) on a well-constrained KernelWindow w: see
    MUST_CONVERGE_F32. CG's bound for the relative residual after k iterations, in the norm the
    kernels test, is 2 rho^k / sqrt(mu) (rho as in kernel_tolerance())."""
    rho = (1.0 - np.sqrt(w.mu)) / (1.0 + np.sqrt(w.mu))
    cg16 = 2.0 * rho**16 / np.sqrt(w.mu)
    f32 = float32_tolerance(w) / C_32
    return (cg16 <= 0.1 * KERNEL_CG_TOL) and (f32 <= MUST_CONVERGE_F32 * KERNEL_CG_TOL * np.sqrt(w.rz0 / w.mu))


def check_kernels_against_reference(prob, measure=None, window=KernelWindow):
    """Run one random_kernel_problem() through GpuJointDetrender twice (two instances), and check
    every block and beam (see the section comment). ``window``: KernelWindow, or LargeKernelWindow for a
    problem of one of LARGE_SHAPES. With ``measure`` (a list), append a record
    per (block, beam) instead of asserting the tolerances: how the constants were calibrated."""
    (B, F, C, U, P, h, nf) = (prob['nbeams'], prob['nfreq'], prob['nfreq_rfi'], prob['nt_unpadded'],
                              prob['nt_postpadding'], prob['nt_node'], prob['nfreq_intervals'])
    rf = F // C
    miu = prob['mask_if_unconverged']
    tag = (f"(nbeams={B}, nfreq={F}, nfreq_rfi={C}, nt_node={h}, nt_unpadded={U}, nt_postpadding={P},"
           f" nfreq_intervals={nf}, kinds={prob['kinds']}, mask_if_unconverged={miu})")

    runs = [run_kernel_chain(prob, miu), run_kernel_chain(prob, miu)]

    # Each beam's lookback for the next block, as (d, x): the input at the last unpadded node
    # interval; none (x = 0) at the start, and after a failure that cleared the mask (the kernels
    # then keep the lookback with the cleared mask).
    look = [(np.zeros((F, h)), np.zeros((F, h))) for _ in range(B)]
    same_flags = np.ones(B, dtype=bool)     # the two runs flagged (and failed) the same blocks so far

    for (k, (intensity, good)) in enumerate(prob['blocks']):
        (out, mask, flags, iters, failed) = runs[0][k]
        (out2, _, flags2, _, failed2) = runs[1][k]
        fine = np.repeat(good, rf, axis=1)

        for b in range(B):
            where = f'block {k}, beam {b} ({prob["kinds"][b]}) {tag}'
            assert np.isfinite(out[b]).all(), f'GpuJointDetrender: non-finite output, {where}'
            assert (out[b][~fine[b]] == 0).all(), f'GpuJointDetrender: nonzero output at a masked sample, {where}'
            assert failed[b] <= flags[b], f'GpuJointDetrender: an unflagged solve failed, {where}'
            cleared = bool(miu and failed[b])
            want = np.zeros_like(good[b]) if cleared else good[b]
            assert np.array_equal(mask[b], want), f'GpuJointDetrender: mask (failed {failed[b]}), {where}'

            # The explicit window: the lookback, then the block.
            dw = np.concatenate([look[b][0], np.where(fine[b], intensity[b], 0.0)], axis=1)
            xw = np.concatenate([look[b][1], fine[b].astype(np.float64)], axis=1)
            look[b] = (dw[:, U:U+h].copy(), (0.0 if cleared else 1.0) * xw[:, U:U+h])

            w = window(dw, xw, h, nf)
            same_flags[b] &= (flags[b] == flags2[b]) and (failed[b] == failed2[b])
            rec = dict(k=k, beam=b, kind=prob['kinds'][b], rf=rf, nfreq=F, nt_node=h, nt_unpadded=U,
                       nt_postpadding=P, nfreq_intervals=nf, nbeams=B, well=w.well, spectrum_min=w.spectrum_min,
                       flag=int(flags[b]), flag2=int(flags2[b]), failed=int(failed[b]), iterations=int(iters[b]),
                       dmax=w.dmax, nvalid=w.nvalid)
            if w.well:
                err = out[b].astype(np.float64) - w.out[:, h:]
                e = float(np.sqrt((err**2).sum()))
                e2 = float(np.sqrt(((out2[b].astype(np.float64) - out[b])**2).sum()))
                tol = kernel_tolerance(w, bool(flags[b]), int(iters[b]))
                must = kernel_must_converge(w)
                rec.update(err=e, err_max=float(np.abs(err).max()), run2=e2, tol=tol, rz0=w.rz0, vv=w.vv, mu=w.mu,
                           must_converge=bool(must))
                if measure is None:
                    assert not (must and flags[b]), (f'GpuJointDetrender: flagged a window that converges in a few'
                                                     f' iterations ({iters[b]} done), {where}')
                    assert e <= tol, (f'GpuJointDetrender: output differs from the reference by {e:.3g} (2-norm;'
                                      f' max {rec["err_max"]:.3g}) > tolerance {tol:.3g} (flag {flags[b]},'
                                      f' {iters[b]} iterations), {where}')
                    assert (e2 <= 2 * tol) or not same_flags[b], \
                        f'GpuJointDetrender: two runs differ by {e2:.3g} (2-norm) > {2*tol:.3g}, {where}'
            if measure is not None:
                measure.append(rec)


# ------------------------------------------------------------------------------------------------
#
# Weighted fits, and the one-pass fit (launch_weighted_for_test()): what MaskFillingJointDetrender
# asks of the kernels.


def random_fit_weights(rng, nbeams, nfreq, nseg):
    """Weights of shape (nbeams, nfreq, nseg), one per 32-sample segment of the window, float32,
    different in every beam: a level per channel, log-uniform over a factor of up to 100 (the range
    of fit 2's weights at mask_fill_variance_floor = 0.01); times a random walk in time with steps of
    up to 30%; 0 in some channels, and in runs of segments of others."""
    level = np.exp(rng.uniform(0, rng.uniform(0, np.log(100)), size=(nbeams, nfreq, 1)))
    step = rng.uniform(0, 0.3)
    w = level * np.exp(np.cumsum(rng.uniform(-step, step, size=(nbeams, nfreq, nseg)), axis=2))
    w[rng.uniform(size=(nbeams, nfreq)) < 0.05] = 0.0
    for b in range(nbeams):
        for f in np.nonzero(rng.uniform(size=nfreq) < 0.1)[0]:
            s = int(rng.integers(0, nseg))
            w[b, f, s:s + int(rng.integers(1, nseg + 1))] = 0.0
    return w.astype(np.float32)


def check_weighted_kernels(prob, rng, one_pass, measure=None):
    """The blocks of one random_kernel_problem() through launch_weighted_for_test() with
    random_fit_weights(), the lookback carried in pstate: the joint fit against joint_detrend(), or
    the one-pass fit against one_pass_detrend(), on the explicit window. Every norm is weighted. With
    ``measure`` (a list), append a record per window instead of asserting the tolerance."""
    import cupy as cp

    (B, F, C, U, P, h, nf) = (prob['nbeams'], prob['nfreq'], prob['nfreq_rfi'], prob['nt_unpadded'],
                              prob['nt_postpadding'], prob['nt_node'], prob['nfreq_intervals'])
    rf = F // C
    t = GpuJointDetrender(B, F, C, U, P, h, nf, False)
    scratch = cp.zeros(t.scratch_nelts, dtype=cp.float32)
    pstate = cp.zeros(t.pstate_nelts, dtype=cp.float32)
    look = np.zeros((2, B, F, h))         # the lookback's data and mask, from the test's own copy of the last block

    for (k, (intensity, good)) in enumerate(prob['blocks']):
        w = random_fit_weights(rng, B, F, (h + U + P) // 32)
        fine = np.repeat(good, rf, axis=1)
        (x, m) = (cp.asarray(intensity), cp.asarray(pack_rfi_mask(good)))
        counts = lambda: [cp.asnumpy(c) for c in (t.flag_counts, t.iteration_counts)]
        c0 = counts()
        t.launch_weighted_for_test(x, m, cp.asarray(w), pstate=pstate, scratch=scratch,
                                   stream_ptr=cp.cuda.get_current_stream().ptr, one_pass=one_pass)
        (flags, iters) = [c1 - c for (c1, c) in zip(counts(), c0)]
        out = cp.asnumpy(x).astype(np.float64)

        d = np.where(fine, intensity, 0.0).astype(np.float64)
        dw = np.concatenate([look[0], d], axis=2)
        xw = np.concatenate([look[1], fine], axis=2) * np.repeat(w.astype(np.float64), 32, axis=2)
        look = np.stack([d[:, :, U-h:U], fine[:, :, U-h:U].astype(np.float64)])

        for b in range(B):
            where = (f'block {k}, beam {b} ({prob["kinds"][b]}), one_pass={one_pass} (nbeams={B}, nfreq={F}, nfreq_rfi={C},'
                     f' nt_node={h}, nt_unpadded={U}, nt_postpadding={P}, nfreq_intervals={nf})')
            assert np.isfinite(out[b]).all(), f'weighted fit: non-finite output, {where}'
            assert (out[b][xw[b, :, h:] == 0] == 0).all(), f'weighted fit: nonzero output where the weight is 0, {where}'
            win = KernelWindow(dw[b], xw[b], h, nf)
            if not win.well:
                if measure is not None:
                    measure.append(dict(well=False))
                continue
            if one_pass:
                want = one_pass_detrend(dw[b], xw[b], h, nf)
                tol = float32_tolerance(win)
            else:
                want = win.out
                tol = kernel_tolerance(win, bool(flags[b]), int(iters[b]))
            err = float(np.sqrt((xw[b, :, h:] * (out[b] - want[:, h:])**2).sum()))
            if measure is not None:
                measure.append(dict(well=True, k=k, one_pass=one_pass, err=err, tol=tol, flag=int(flags[b]), iterations=int(iters[b]),
                                    joint_minus_one_pass=float(np.sqrt((xw[b] * (win.out - one_pass_detrend(
                                        dw[b], xw[b], h, nf))**2).sum()))))
                continue
            assert err <= tol, f'weighted fit: output differs from the reference by {err:.3g} > tolerance {tol:.3g}, {where}'


def test_weighted_joint_fits(iteration=0, rng=None):
    """One random chain of blocks with random weights, fitted jointly, and one in one pass."""
    rng = _default_rng(rng)
    for one_pass in (False, True):
        check_weighted_kernels(random_kernel_problem(rng), rng, one_pass)


# ------------------------------------------------------------------------------------------------
#
# The edge test (check_kernel_properties()).
EDGE_MASK_KINDS = ('dead', 'gap', 'stair', 'few', 'random', 'band', 'linked')
EDGE_NBASE = 32      # beams with an in-model baseline and no noise: the leak
EDGE_NNOISE = 256    # beams of white noise: the variance (Monte Carlo over beams), idempotence

# The leak bound of an unflagged beam, relative to the baseline's largest |value| at a valid
# sample. A dropped mode leaks at most about sqrt(p eps) ~ 0.7% of its scaled coefficient (the
# factorization's rule), and the stopping tolerance adds what CG leaves; the proof of concept's
# hardest unflagged masks at full size leaked 2-3% of the baseline (solver study, 2026-12-19).
# MEASURED here (4000 windows): at most 0.008.
LEAK_CONVERGED = 0.05

# An unflagged beam's output has a 2-norm at most its input's: in exact arithmetic every CG
# iterate does (the error decreases in the energy norm, which here is the 2-norm of the output's
# error, starting from the time fit alone, whose output is a projection of the input), whatever
# modes are dropped. MEASURED (2000 windows, 357000 unflagged beams): at most 0.94. The same holds
# for a flagged beam that has not failed (175000 beams: at most 1). A FAILED beam has no such
# bound: on extreme masks (a narrow diagonal band, 7 frequency intervals over 7 mask channels) the
# float32 iterations can amplify before they stop (measured: 97 of 64000 failed beams above 1, up
# to 7.5).
NONEXPANSIVE_TOL = 1.0

# Idempotence: the change of a noise beam's output when it goes through the detrender again,
# relative to the input's 2-norm, for beams the first launch did not flag. That is what the two
# solves left of their stopping tolerance (the second one works near the float32 floor: its
# right-hand side is the first one's residual, and it may flag). A detrender that is not a
# projection changes it by order 1. MEASURED (4000 windows): at most 2.4e-3.
IDEMPOTENCE_TOL = 2.0e-2


def _variance_bound(n, nsamples, pfail=1.0e-9):
    """A bound B for the per-sample output variance over n beams of white noise: for a sample
    whose true variance is at most 1, the estimate (a mean of n squares) exceeds B with
    probability below pfail/nsamples (Chernoff: P(chi2_n/n > 1+x) <= exp(-n (x - log(1+x)) / 2))."""
    if n < 1:
        return np.inf
    target = np.log(nsamples / pfail) * 2.0 / n
    (lo, hi) = (0.0, 100.0)
    for _ in range(100):
        x = 0.5 * (lo + hi)
        (lo, hi) = (lo, x) if (x - np.log1p(x) >= target) else (x, hi)
    return 1.0 + hi


def _edge_mask(rng, kind, nfreq_rfi, nt):
    """A hard mask for the edge test: KERNEL_MASK_KINDS' hard families, plus 'band' (valid only in
    a narrow diagonal band) and 'linked' (two halves of the channels valid in disjoint halves of
    the block, linked by two short runs: the mask that the per-channel factorization's precision
    matters most for)."""
    if kind in KERNEL_MASK_KINDS:
        return _kernel_mask(rng, kind, nfreq_rfi, nt)
    (c, t) = (np.arange(nfreq_rfi)[:, None], np.arange(nt)[None, :])
    if kind == 'band':
        return np.abs(t - nt * (c + 0.5) / nfreq_rfi) < rng.uniform(0.05, 0.15) * nt
    good = ((c < nfreq_rfi // 2) & (t < nt // 2)) | ((c >= nfreq_rfi // 2) & (t >= nt // 2))
    n = max(4, nt // 16)
    good[int(rng.integers(0, max(1, nfreq_rfi // 2))), nt//2:nt//2 + n] = True
    good[int(rng.integers(nfreq_rfi // 2, nfreq_rfi)), nt//2 - n:nt//2] = True
    return good


def check_kernel_properties(rng, measure=None):
    """The properties that hold where the reference is not the oracle, on one random window
    (zero pstate) whose mask, one of EDGE_MASK_KINDS, is shared by every beam (see the section
    comment). With ``measure`` (a list), append a record instead of asserting the bounds."""
    import cupy as cp

    shape = random_kernel_shape(rng)
    (rf, h, U, P, F, nf, _) = shape
    (C, T) = (F // rf, U + P)
    (NB, NN) = (EDGE_NBASE, EDGE_NNOISE)
    B = NB + NN
    kind = str(rng.choice(EDGE_MASK_KINDS))
    miu = bool(rng.uniform() < 0.5)
    good = _edge_mask(rng, kind, C, T)
    fine = np.repeat(good, rf, axis=0)
    tag = (f'(nfreq={F}, nfreq_rfi={C}, nt_node={h}, nt_unpadded={U}, nt_postpadding={P}, nfreq_intervals={nf},'
           f' mask {kind}, mask_if_unconverged={miu})')

    # The window is the block (the lookback is empty): the baseline is drawn on the block's nodes.
    At = basis_matrix(T, T // h)
    Af = basis_matrix(F, nf)
    amp = rng.uniform(0, 3, size=(NB, 1, 1))
    base = rng.uniform(-1, 1, size=(NB, F, 1)) * 10.0 ** rng.uniform(0, 2, size=(NB, 1, 1))
    base = base + amp * (rng.normal(size=(NB, F, At.shape[1])) @ At.T)
    base = base + amp * np.einsum('fk,bkt->bft', Af, rng.normal(size=(NB, Af.shape[1], T)))
    d = np.concatenate([base, rng.normal(size=(NN, F, T))]).astype(np.float32)
    d_in = d.astype(np.float64)

    t = GpuJointDetrender(B, F, C, U, P, h, nf, miu)
    scratch = cp.zeros(t.scratch_nelts, dtype=cp.float32)
    pstate = cp.zeros(t.pstate_nelts, dtype=cp.float32)
    mbits = pack_rfi_mask(np.broadcast_to(good, (B, C, T)))
    (x, m) = (cp.asarray(fill_masked_samples(rng, d, np.broadcast_to(fine, d.shape))), cp.asarray(mbits))
    (flags, iters, failed) = _launch_counted(t, x, m, scratch, pstate)
    out = cp.asnumpy(x).astype(np.float64)
    mask = unpack_rfi_mask(cp.asnumpy(m))

    # Idempotence: the output through the detrender again, from a zero pstate and the input mask.
    pstate[:] = 0
    (flags2, _, _) = _launch_counted(t, x, cp.asarray(mbits), scratch, pstate)
    out2 = cp.asnumpy(x).astype(np.float64)

    assert np.isfinite(out).all() and np.isfinite(out2).all(), f'GpuJointDetrender: non-finite output {tag}'
    assert (out[:, ~fine] == 0).all(), f'GpuJointDetrender: nonzero output at a masked sample {tag}'
    assert (failed <= flags).all(), f'GpuJointDetrender: an unflagged solve failed {tag}'
    for b in range(B):
        want = np.zeros_like(good) if (miu and failed[b]) else good
        assert np.array_equal(mask[b], want), f'GpuJointDetrender: mask of beam {b} (failed {failed[b]}) {tag}'

    def norm(a):
        return np.sqrt((a[..., fine]**2).sum(axis=-1)) if fine.any() else np.zeros(a.shape[:-2])

    leak = np.abs(out[:NB, fine]).max(axis=-1) / np.maximum(np.abs(base[:, fine]).max(axis=-1), 1e-30) \
        if fine.any() else np.zeros(NB)
    expand = norm(out) / np.maximum(norm(d_in), 1e-30)
    idem = norm(out2[NB:] - out[NB:]) / np.maximum(norm(d_in[NB:]), 1e-30)
    # The variance is checked over the unflagged noise beams, if there are enough of them.
    conv = (flags[NB:] == 0)
    var = (out[NB:][conv][:, fine]**2).mean(axis=0) if (fine.any() and (conv.sum() >= 64)) else np.zeros(0)
    var_bound = _variance_bound(int(conv.sum()), max(int(fine.sum()), 1))

    if measure is not None:
        measure.append(dict(kind=kind, rf=rf, nfreq=F, nt_node=h, nt_unpadded=U, nt_postpadding=P,
                            nfreq_intervals=nf, miu=miu, valid=float(good.mean()), flags=flags.tolist(),
                            failed=failed.tolist(), flags2=flags2.tolist(), iterations=iters.tolist(), leak=leak.tolist(),
                            expand=expand.tolist(), idem=idem.tolist(), nconv=int(conv.sum()),
                            var_max=(float(var.max()) if var.size else 0.0), var_bound=var_bound))
        return

    unflagged = (flags[:NB] == 0)
    if unflagged.any():
        i = int(np.argmax(np.where(unflagged, leak, 0.0)))
        assert leak[i] <= LEAK_CONVERGED, \
            f'GpuJointDetrender: beam {i} leaks {leak[i]:.3g} of an in-model baseline {tag}'
    i = int(np.argmax(np.where(failed == 0, expand, 0.0)))
    assert (failed[i] > 0) or (expand[i] <= NONEXPANSIVE_TOL), \
        f'GpuJointDetrender: beam {i} (not failed)\'s output has {expand[i]:.3g} times its input\'s 2-norm {tag}'
    if conv.any():
        i = int(np.argmax(np.where(conv, idem, 0.0)))
        assert idem[i] <= IDEMPOTENCE_TOL, \
            f'GpuJointDetrender: applied twice, a noise beam changes by {idem[i]:.3g} of its norm {tag}'
    if var.size:
        assert var.max() <= var_bound, (f'GpuJointDetrender: output variance {var.max():.3g} > {var_bound:.3g}'
                                        f' at a sample, over {conv.sum()} beams of white noise {tag}')


def test_joint_detrender_kernels(iteration=0, rng=None):
    """One random chain of blocks through GpuJointDetrender, against the reference, and one
    random window with a hard mask through the property checks (see the section comment)."""
    rng = _default_rng(rng)
    check_kernels_against_reference(random_kernel_problem(rng))
    check_kernel_properties(rng)


def test_joint_detrender_large(iteration=0, rng=None):
    """On one iteration in LARGE_EVERY, one random chain of blocks of one of LARGE_SHAPES through
    GpuJointDetrender, against the reference (see the module docstring)."""
    if iteration % LARGE_EVERY:
        return
    rng = _default_rng(rng)
    check_kernels_against_reference(random_kernel_problem(rng, random_large_shape(rng)), window=LargeKernelWindow)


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

    # A geometry that GpuJointDetrender and the leaves accept at both levels, nfreq and (inside an
    # RfiMaskPipeline, which downsamples) nfreq_rfi: nfreq/nfreq_rfi = 16, one of the kernels'
    # compiled ratios, and nfreq_rfi >= 16 nfreq_intervals.
    nfreq_rfi = int(rng.choice([32, 64]))
    nfreq = 16 * nfreq_rfi
    nbeams = int(rng.integers(1, 3))
    nt_node = 32 * int(rng.integers(1, 3))
    nt_unpadded = nt_node * int(rng.integers(1, 4))
    params = (nt_node * int(rng.integers(1, 3)), nt_node, int(rng.integers(1, nfreq_rfi // 16 + 1)),
              bool(rng.uniform() < 0.5))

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
    chain = chain_from_yaml_file_dict(out, B, F, C)
    assert (chain.nt_unpadded, chain.nt_postpadding) == (U, P)
    joints = _joint_detrenders(chain)
    assert len(joints) == case['npairs']
    assert all((j.nt_node, j.nfreq_intervals, j.mask_if_unconverged) == (h, nf, flag) for j in joints)
    assert chain_yaml_file_dict(chain) == out
