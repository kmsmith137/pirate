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
  - the normal equations A^T X out = 0, idempotence, and that an in-model baseline is removed;
  - that the intensity at masked samples (NaN, infinities, 1e30) changes nothing;
  - the spline basis on its own (cubics reproduced exactly, C^1 at the nodes), which the dense
    solve shares with the reference.

All comparisons are float64 roundoff, relative to the largest |intensity| at a valid sample,
with a tolerance that grows with the conditioning of the fit (see _tolerance()): 1e-10 when the
valid samples constrain every retained spline well, larger where the random mask leaves a
direction nearly unconstrained, as dense linear algebra must.
"""

import numpy as np

from .ReferenceJointDetrender import RCOND, ReferenceJointDetrender, basis, basis_matrix, hermite, joint_detrend
from .testutils import default_rng as _default_rng, draw_within_budget, fill_masked_samples, random_good_samples


# Tolerances of the reference's tests (_tolerance()). A comparison of two float64 projections
# of the same data agrees to about eps/lam_min, where lam_min is the smallest eigenvalue the
# pseudo-inverse keeps (relative to the largest, of the Gram matrix scaled to unit diagonal).
# And where an eigenvalue was dropped that is above the roundoff level of an exact null
# direction (ROUNDOFF_NULL), the normal equations and the removal of an in-model baseline only
# hold to about sqrt(lam) in that direction: the cutoff left it out of the fit.
#
# MEASURED over 3000 draws (6000 block windows; constants 1 in the units below): the errors of
# the comparisons are at most about eps/lam_min where that exceeds 1e-10, and in-model baselines
# leave at most 5.5 sqrt(lam) where a direction was dropped. With the constants below, the
# largest error is 0.3 of its tolerance (in-model baseline), and 0.15 among the two thirds of
# checks held to TOL itself; a wrong window, basis or Gram matrix errs by 1e-3 or more.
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


def dense_projection(d, x, nt_node, nfreq_intervals, rcond=DOCUMENTED_RCOND):
    """The joint detrender's output on one window, computed independently of
    ReferenceJointDetrender: an SVD of the explicit design matrix, weighted by sqrt(x) and
    restricted to the valid samples, with each column scaled to unit norm and the singular
    directions with s^2 <= rcond * max(s^2) dropped (the reference's cutoff, by its definition).
    Shares only basis_matrix() with the reference."""
    (F, T) = d.shape
    At = basis_matrix(T, T // nt_node)
    Af = basis_matrix(F, nfreq_intervals)

    # Rows are samples (f, t), f major; columns the time splines of every channel, then the
    # frequency splines of every sample.
    A = np.concatenate([np.kron(np.eye(F), At), np.kron(Af, np.eye(T))], axis=1)
    v = (x.ravel() > 0)
    sw = np.sqrt(x.ravel()[v])
    B = sw[:, None] * A[v]
    norms = np.sqrt((B * B).sum(axis=0))
    B = B[:, norms > 0] / norms[norms > 0]

    out = np.zeros(F * T)
    if B.shape[1] == 0:
        return out.reshape(F, T)
    (U, s, _) = np.linalg.svd(B, full_matrices=False)
    Uk = U[:, s**2 > rcond * s[0]**2]
    y = sw * d.ravel()[v]
    out[v] = (y - Uk @ (Uk.T @ y)) / sw
    return out.reshape(F, T)


def normal_residual(out, d, x, nt_node, nfreq_intervals):
    """The largest violation of the normal equations A^T X out = 0, per spline, relative to
    the spline's weighted norm times that of the data on its row (the channel of a time spline,
    the sample of a frequency spline); 0 for an exact projection."""
    (F, T) = d.shape
    At = basis_matrix(T, T // nt_node)
    Af = basis_matrix(F, nfreq_intervals)
    dv = np.where(x > 0, d, 0.0)

    u = (x * out) @ At                                # (F, pt)
    v = (x * out).T @ Af                              # (T, pf)
    ua = np.sqrt(x @ (At * At))                       # spline norms, (F, pt)
    va = np.sqrt(x.T @ (Af * Af))                     # (T, pf)
    ud = np.sqrt((x * dv * dv).sum(axis=1))[:, None]  # data norm per channel
    vd = np.sqrt((x * dv * dv).sum(axis=0))[:, None]  # per sample

    worst = 0.0
    for (r, n, s) in ((u, ua, ud), (v, va, vd)):
        den = n * s
        ok = (den > 0)
        if ok.any():
            worst = max(worst, float((np.abs(r[ok]) / den[ok]).max()))
    return worst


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
    if not (np.abs(np.log(lam[lam > 0] / DOCUMENTED_RCOND)) < 0.01).any():   # no eigenvalue at the cutoff itself
        check('dense solve', float(np.abs(out_w - dense_projection(dw, xw, h, nf)).max()) / scale, lam)
    check('normal equations', normal_residual(out_w, dw, xw, h, nf), lam)

    (out2, _) = joint_detrend(out_w, xw, h, nf)
    check('idempotence', float(np.abs(out2 - out_w).max()) / scale, lam)

    # Junk under the mask, handed to joint_detrend() directly (apply() zeroes it first).
    junk = fill_masked_samples(rng, dw.astype(np.float32), xw > 0).astype(np.float64)
    (out4, _) = joint_detrend(np.where(xw > 0, dw, junk), xw, h, nf)
    check('junk in the window', float(np.abs(out4 - out_w).max()) / scale, lam)

    At = basis_matrix(dw.shape[1], dw.shape[1] // h)
    Af = basis_matrix(F, nf)
    base = rng.normal(size=(F, At.shape[1])) @ At.T + Af @ rng.normal(size=(Af.shape[1], dw.shape[1]))
    (out3, _) = joint_detrend(base, xw, h, nf)
    check('in-model baseline', float(np.abs(out3).max()) / _window_scale(base, xw), lam)


def test_reference_joint_detrender(iteration=0, rng=None):
    """One random chain of blocks through ReferenceJointDetrender (see the module docstring)."""
    rng = _default_rng(rng)
    check_basis(rng)
    check_reference_joint_detrender(random_reference_problem(rng), rng)
