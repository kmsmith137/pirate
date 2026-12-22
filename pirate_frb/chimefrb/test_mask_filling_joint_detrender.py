"""Randomized unit tests for the mask-filling joint detrender.

Dispatched from ``python -m pirate_frb test --cfrb``.

``test_mask_filling_recipe()`` checks the numpy reference, ReferenceMaskFillingJointDetrender, against
the theory (notes/detrending.tex, section 1): for a random mask, variances V and weights W, it forms
the exact covariance matrix of the filled data z and of the output x, by applying the reference's
fits to every unit vector, and compares it with what the theorems say, with projections computed
independently of the reference. This checks every sign, weight and noise variance of the recipe, to
float64 precision and without a simulation.
"""

import numpy as np

from .ReferenceJointDetrender import RCOND, basis_matrix, joint_detrend
from .ReferenceMaskFillingJointDetrender import ReferenceMaskFillingJointDetrender, per_sample
from .testutils import default_rng as _default_rng, random_good_samples
from .test_joint_detrender import DOCUMENTED_RCOND, EPS, DenseProjection


# ------------------------------------------------------------------------------------------------
#
# The recipe: the exact covariance of the reference's output.


def random_recipe_problem(rng):
    """A random (reference, m, V, W) for check_recipe(): the mask m (nfreq, nt_window), bool, and
    the per-segment variances and weights (nfreq, nt_window/32), taken as given. nt_node is 32, with
    2 or 3 intervals; at most 1024 samples, since the check works with matrices over them.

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
    """The matrices (nrows, n, n) that fit each row by the columns of A with weights x (nrows, n), from an
    SVD per row (independent of ReferenceJointDetrender.row_fits())."""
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
    """W (1 - P_f)(1 - P_t) as a dense matrix over the samples (f, t), f major, for weights w (nfreq, nt)."""
    (F, T) = w.shape
    Pt = _row_projections(w, basis_matrix(T, T // h))         # (F, T, T)
    Pf = _row_projections(w.T, basis_matrix(F, nf))           # (T, F, F)
    (i, j) = (np.arange(F), np.arange(T))
    Qt = np.zeros((F, T, F, T))
    Qt[i, :, i, :] = np.eye(T) - Pt
    Qf = np.zeros((F, T, F, T))
    Qf[:, j, :, j] = np.eye(F) - Pf
    n = F * T
    left = (w > 0).reshape(n, 1) * Qt.reshape(n, n)           # what the time fit leaves; 0 where w is 0
    return w.reshape(n, 1) * (Qf.reshape(n, n) @ left)


# Tolerances of check_recipe(): errors of covariances of order 1 (see there), in float64. The pseudo-
# inverses amplify rounding by the inverse of the smallest eigenvalue they keep, which matters for the
# covariances. MEASURED (400 draws): at most 0.15 of the tolerance, 1e-12 in the median.
RECIPE_TOL = 1.0e-9
RECIPE_KAPPA = 10.0


def check_recipe(ref, m, V, W, failed=False, measure=None):
    """The exact covariances of z and x, for data d = (spline baseline) + noise of variance V, against
    the notes:

      - Proposition R(b): Cov(z) = N + M Delta P^T + P Delta M, with N = diag(V), Delta = Nhat - N, and P
        the masked fit with weights M/Nhat. Where no floor binds, this is N (Theorem E): the mask is
        invisible;
      - Theorem E(ii): Cov(x) = O Cov(z) O^T, for O = W (1 - P_f)(1 - P_t);
      - Theorem E(iii): a spline baseline in d does not reach z;
      - A_f^T x = 0 at every sample, which holds because the frequency fit of O comes last.

    After a failure (``failed``), Cov(z) = N exactly. With ``measure`` (a dict), record each check's (error,
    tolerance) under its name instead of asserting it."""
    (F, T, h, nf) = (ref.nfreq, ref.nt_window, ref.nt_node, ref.nfreq_intervals)
    n = F * T
    var_est = np.stack([V[:, -1], np.ones(F), W[:, -1]])
    (vbar, w2, var2) = ref.noise_model(V, var_est)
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
