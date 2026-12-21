"""FastPythonJointDetrender: the TEMPORARY float64 cupy solver behind GpuJointDetrender, until
GpuJointDetrender's CUDA kernels replace it. It computes the operator that ReferenceJointDetrender
defines (see its class docstring), on one explicit window, fast enough for whole CHIME blocks
(about a second per beam at 16384 channels), and reports whether its iterative solve converged.

It synchronizes (part of each solve runs on the CPU), so a chain that contains it does not run
asynchronously. It is a solver, not a transform: GpuJointDetrender assembles the windows and
keeps the lookback.
"""

import numpy as np
import cupy as cp

from .ReferenceJointDetrender import basis_matrix


# "Unconverged" means the same for this solver and for the CUDA kernels: a final relative residual
# above the kernels' stopping tolerance (a CG breakdown before reaching it leaves the residual
# above it too). The kernels stop after KERNEL_MAX_ITERATIONS; this solver iterates further, to
# a relative residual of 1e-12, and records when it passed the tolerance.
UNCONVERGED_RELRES = 3.0e-5
KERNEL_MAX_ITERATIONS = 16

# The CG right-hand side, relative to what it would be without the time fit, below which there
# is nothing to solve. Data with noise give 1e-3 and more (0.1 to 1 typically); a window whose
# time fit already explains its frequency splines' share of the data (nearly empty windows)
# gives roundoff: 1e-16 to 1e-9, the per-channel factors' precision (see the class docstring).
NOTHING_TO_SOLVE = 1.0e-8


def _unit_factor(G, sqrtX_row, A, rcond, eig_switch=1e-7):
    """For a batch of small Gram matrices G (n, p, p), a batch E (n, p, p) with E^T G E = 1 on the
    retained modes (the columns of dropped modes are 0), so that E E^T is a pseudo-inverse of G.

    From an eigendecomposition of G scaled to unit diagonal, on the CPU. Where the smallest
    relative eigenvalue is below 'eig_switch', from an SVD of X^{1/2} A instead, which resolves
    eigenvalues far below float64's 1e-16; 'sqrtX_row(i)' gives X^{1/2} (numpy) for row i, and A is
    the (m, p) basis matrix. Modes with relative eigenvalue below 'rcond' are dropped.

    Returns (E as cupy, retained modes per row, number of rows done by SVD)."""
    G = cp.asnumpy(G)
    (n, p) = G.shape[:2]
    dg = np.sqrt(np.maximum(np.einsum('ipp->ip', G), 0))
    s = np.where(dg > 0, 1 / np.where(dg > 0, dg, 1), 0)            # unit-diagonal scaling
    (lam, V) = np.linalg.eigh(G * s[:, :, None] * s[:, None, :])
    top = np.maximum(lam[:, -1:], 1e-300)

    # Rows with weakly constrained modes (beyond the exactly empty basis functions): SVD.
    low = np.where((lam / top < eig_switch) & (lam / top > -1), 1, 0)
    nzero = (dg == 0).sum(axis=1)
    todo = np.flatnonzero((low.sum(axis=1) > nzero) & (dg.max(axis=1) > 0))
    for i in todo:
        q = sqrtX_row(i)
        k = np.flatnonzero(q > 0)
        (_, sv, Vt) = np.linalg.svd((q[k, None] * A[k]) * s[i], full_matrices=(k.size < p))
        lam[i] = 0
        lam[i, :sv.size] = sv**2
        V[i] = Vt.T
        top[i] = lam[i].max()

    keep = (lam > rcond * top) & (top > 1e-290)
    E = s[:, :, None] * V * np.where(keep, 1 / np.sqrt(np.where(keep, lam, 1)), 0)[:, None, :]
    return (cp.asarray(E), keep.sum(axis=1), todo.size)


class _Window:
    """The solver's state for one window: the weighting X, and the per-channel and per-sample
    Gram matrices of the two families of splines, factored."""

    def __init__(self, At, Af, At_np, Af_np, X, rcond):
        (self.At, self.Af, self.X) = (At, Af, X)
        self.valid = (X > 0)
        (nt, pt) = At.shape
        (nf, pf) = Af.shape
        Ga = (X @ (At[:, :, None] * At[:, None, :]).reshape(nt, -1)).reshape(nf, pt, pt)
        Gb = (X.T @ (Af[:, :, None] * Af[:, None, :]).reshape(nf, -1)).reshape(nt, pf, pf)
        (self.Ea, self.rank_a, self.nsvd_a) = _unit_factor(Ga, lambda i: np.sqrt(cp.asnumpy(X[i])), At_np, rcond)
        (self.Eb, self.rank_b, self.nsvd_b) = _unit_factor(Gb, lambda i: np.sqrt(cp.asnumpy(X[:, i])), Af_np, rcond)

    def sel(self, d):
        return cp.where(self.valid, d, 0.0).astype(cp.float64)

    def At_proj(self, r):                  # A_t^T X r, per channel: (nfreq, pt)
        return (self.X * r) @ self.At

    def Af_proj(self, r):                  # A_f^T X r, per sample: (nt, pf)
        return (self.X * r).T @ self.Af

    def solve_a(self, u):                  # G_a^+ u, per channel
        return cp.einsum('fij,fj->fi', self.Ea, cp.einsum('fji,fj->fi', self.Ea, u))

    def base_a(self, a):
        return a @ self.At.T

    def base_b(self, b):
        return self.Af @ b.T

    def Eb_T(self, z):
        return cp.einsum('tji,tj->ti', self.Eb, z)

    def Eb_(self, y):
        return cp.einsum('tij,tj->ti', self.Eb, y)

    def schur(self, b):
        """(G_b - C^T G_a^+ C) b, with C the coupling A_t^T X A_f; both terms in one residual."""
        r = self.base_b(b)
        r -= self.base_a(self.solve_a(self.At_proj(r)))
        return self.Af_proj(r)


class FastPythonJointDetrender:
    """TEMPORARY float64 cupy solver for GpuJointDetrender (see the module docstring): the
    projection of ReferenceJointDetrender on one explicit window, by an iterative method.

    The method (adapted from the float64 reference of the detrender's GPU proof of concept):

    1. Per channel, the Gram matrix of the time splines, and per time sample that of the
       frequency splines, each factored on the CPU with weakly constrained modes dropped
       (relative eigenvalue below 1e-13; an SVD where an eigenvalue falls below 1e-7).
    2. The time coefficients are eliminated exactly, and conjugate gradients, preconditioned by
       the per-sample factors and fully reorthogonalized, solve for the frequency coefficients,
       to a relative residual of 1e-12 or ``maxiter`` iterations.
    3. The output is the data minus both fits at valid samples, 0 elsewhere.

    The system is singular (products of a time and a frequency spline belong to both families)
    but consistent, so CG converges on it; the fitted baseline is unique, the coefficients are
    not. On a well-constrained window the result equals ReferenceJointDetrender's to float64
    roundoff.

    **Convergence.** A window is "unconverged" (``info['flagged']``) if the relative residual
    never falls to 3e-5 (UNCONVERGED_RELRES, the CUDA kernels' stopping tolerance), or is not
    finite. The result is the iterate with the smallest residual. ``info['niter_tol']`` is the iteration at which it first fell below 3e-5: the
    kernels stop there, and flag a window that needs more than 16 (KERNEL_MAX_ITERATIONS). A
    window with nothing to solve (the time fit alone explains the data's frequency content, to
    roundoff: see NOTHING_TO_SOLVE) takes no iteration and is not flagged.

    **Precision.** Where every per-channel and per-sample Gram matrix is well conditioned, the
    output agrees with ReferenceJointDetrender's to about 1e-12 of the data. A per-channel or
    per-sample matrix whose smallest relative eigenvalue lies between 1e-7 and about 1e-5 is
    factored by eigendecomposition, which limits the output to about 1e-16 divided by that
    eigenvalue (1e-9 at worst); one below 1e-7 goes to the SVD, which is accurate.

    The eigendecompositions and SVDs run in numpy: set OMP_NUM_THREADS / OPENBLAS_NUM_THREADS
    (8 is plenty) on a shared machine.
    """

    def __init__(self, nfreq, nt_window, nt_node, nfreq_intervals, maxiter=None):
        """
        Parameters
        ----------
        nfreq, nt_window : int
            The window's shape: channels, and samples (a multiple of ``nt_node``).
        nt_node : int
            The time node spacing; the time splines have ``nt_window/nt_node`` intervals.
        nfreq_intervals : int
            Equal frequency intervals of the frequency splines.
        maxiter : int or None, optional
            The most CG iterations per window (>= 1); None means 400.
        """
        if (nt_node < 1) or (nt_window < nt_node) or (nt_window % nt_node) or (nfreq < 1) or (nfreq_intervals < 1):
            raise ValueError(f'FastPythonJointDetrender: bad geometry nfreq={nfreq}, nt_window={nt_window},'
                             f' nt_node={nt_node}, nfreq_intervals={nfreq_intervals}')
        maxiter = 400 if (maxiter is None) else int(maxiter)
        if maxiter < 1:
            raise ValueError(f'FastPythonJointDetrender: expected maxiter >= 1, got {maxiter}')

        self.nfreq = int(nfreq)
        self.nt_window = int(nt_window)
        self.nt_node = int(nt_node)
        self.nfreq_intervals = int(nfreq_intervals)
        self.maxiter = maxiter
        self.tol = 1.0e-12
        self.rcond = 1.0e-13

        self.At_np = basis_matrix(self.nt_window, self.nt_window // self.nt_node)
        self.Af_np = basis_matrix(self.nfreq, self.nfreq_intervals)
        self.At = cp.asarray(self.At_np)
        self.Af = cp.asarray(self.Af_np)

    def detrend(self, d, good, weights=None):
        """The detrender's output on one window.

        Parameters
        ----------
        d : cupy.ndarray
            Intensity, shape (nfreq, nt_window), float32 or float64. Not used where invalid
            (NaN allowed there).
        good : cupy.ndarray
            Bool, shape (nfreq_rfi, nt_window), True = good; ``nfreq_rfi`` divides ``nfreq``, and
            each mask channel covers ``nfreq/nfreq_rfi`` consecutive channels.
        weights : cupy.ndarray or None, optional
            W, shape (nfreq, nt_window), >= 0; None means 1 (GpuJointDetrender's case).

        Returns
        -------
        (out, info)
            ``out``: cupy float64 (nfreq, nt_window), the detrended intensity, 0 at invalid
            samples. ``info``: a dict with ``niter`` (CG iterations done), ``niter_tol`` (the
            first iteration with relative residual <= 3e-5, or ``niter`` if none), ``relres``
            (the relative residual of the result, the smallest reached), ``breakdown`` (CG
            stopped on a non-positive curvature), ``flagged`` (unconverged, see the class
            docstring), ``nsvd`` (rows of the per-channel and per-sample factorizations done by
            SVD), ``c0_rel`` (the CG right-hand side relative to its size without the time fit;
            below 1e-8 there is nothing to solve, and ``niter`` is 0).
        """
        (F, T) = (self.nfreq, self.nt_window)
        if (d.shape != (F, T)) or (good.ndim != 2) or (good.shape[1] != T) or (F % good.shape[0]):
            raise ValueError(f'FastPythonJointDetrender.detrend: expected d {(F, T)} and good (nfreq_rfi, {T}),'
                             f' got {d.shape} and {good.shape}')

        X = cp.repeat(good, F // good.shape[0], axis=0).astype(cp.float64)
        if weights is not None:
            X *= cp.asarray(weights, dtype=cp.float64)
        w = _Window(self.At, self.Af, self.At_np, self.Af_np, X, self.rcond)

        (a, b, info) = self._solve(w, d)
        out = w.sel(d)
        out -= w.base_a(a)
        out -= w.base_b(b)
        out = cp.where(w.valid, out, 0.0)
        info['nsvd'] = (int(w.nsvd_a), int(w.nsvd_b))
        return (out, info)

    def _solve(self, w, d):
        """-> (a, b, info): coefficients of the time and frequency splines (cupy float64)."""
        d = w.sel(d)
        r = d - w.base_a(w.solve_a(w.At_proj(d)))
        c = w.Eb_T(w.Af_proj(r))
        del r
        c0 = float(cp.linalg.norm(c))
        c_scale = float(cp.linalg.norm(w.Eb_T(w.Af_proj(d))))
        y = cp.zeros_like(c)
        res = c.copy()
        hist = [1.0]
        breakdown = False
        (y_best, best) = (y, 0)     # the iterate with the smallest residual so far, and its index

        if not np.isfinite(c0):
            hist = [np.inf]
        elif c0 <= NOTHING_TO_SOLVE * c_scale:
            # The time fit already explains the frequency splines' share of the data (or no
            # sample is valid). CG would iterate on roundoff, break down, and flag a window
            # whose output is right.
            hist = [0.0]
        else:
            p = res.copy()
            rr = float((res * res).sum())
            Q = cp.zeros((min(self.maxiter, 64),) + c.shape)
            for it in range(self.maxiter):
                if it == Q.shape[0]:
                    Q = cp.concatenate([Q, cp.zeros_like(Q)])
                Q[it] = res / np.sqrt(rr)
                Kp = w.Eb_T(w.schur(w.Eb_(p)))
                pKp = float((p * Kp).sum())
                if not pKp > 0:
                    breakdown = True
                    break
                alpha = rr / pKp
                y += alpha * p
                res -= alpha * Kp
                # Full reorthogonalization against every earlier residual, twice: without it,
                # roundoff stalls CG on this singular system long before 1e-12.
                q = Q[:it+1].reshape(it + 1, -1)
                for _ in range(2):
                    res -= (q.T @ (q @ res.ravel())).reshape(res.shape)
                rn = float((res * res).sum())
                hist.append(np.sqrt(rn) / c0)
                if hist[-1] < hist[best]:
                    (y_best, best) = (y.copy(), it + 1)
                if hist[-1] < self.tol:
                    break
                p = res + (rn / rr) * p
                rr = rn

        # The result is the iterate with the smallest residual. CG's residual need not decrease
        # monotonically, and on a nearly singular window it can rise again after passing 3e-5,
        # until a breakdown (seen on a real CHIME block): the CUDA kernels stop at 3e-5 and do
        # not flag such a window, and neither does this solver.
        b = w.Eb_(y_best)
        d -= w.base_b(b)
        a = w.solve_a(w.At_proj(d))

        hist = np.array(hist)
        niter = len(hist) - 1
        below = np.flatnonzero(hist <= UNCONVERGED_RELRES)
        info = dict(niter=niter, niter_tol=(int(below[0]) if below.size else niter), relres=float(hist[best]),
                    breakdown=breakdown, flagged=not (hist[best] <= UNCONVERGED_RELRES),
                    c0_rel=(c0 / c_scale if c_scale > 0 else 0.0))
        return (a, b, info)
