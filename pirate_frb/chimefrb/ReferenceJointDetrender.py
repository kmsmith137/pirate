"""Numpy reference for JointDetrender without weights: the joint time + frequency spline detrender.

It is computed as an exact weighted least-squares projection, in float64, and written for clarity
rather than speed. It is the oracle that JointDetrender's implementations are tested against.
The theory is in notes/detrending.tex.

The spline basis (``hermite()``, ``basis()``, ``basis_matrix()``) is defined here, and every
implementation of the detrender imports it from this file, so that they all fit the same
functions.
"""

import numpy as np

from .utils import _array_module


# The relative cutoff of the pseudo-inverse: eigenvalues of the Gram matrix (scaled to unit
# diagonal) below RCOND times the largest are dropped. The Gram matrix is always singular (see
# the class docstring), and its exact null directions come out of the eigendecomposition at
# about 1e-16 of the largest eigenvalue; 1e-12 is well above that and well below what a
# reasonably constrained mask produces.
RCOND = 1.0e-12


def hermite(u):
    """The four cubic Hermite functions at u in [0, 1]: a float64 array of shape (4,) + u.shape.

    On an interval between two nodes, with u the position in units of the node spacing h, a
    spline is ``c0 H0(u) + c1 H1(u) + c2 H2(u) + c3 H3(u)``, where c0 and c2 are its VALUES at
    the left and right node, and c1 and c3 are h times its SLOPES there:

        H0 = 2u^3 - 3u^2 + 1,   H1 = u^3 - 2u^2 + u,   H2 = -2u^3 + 3u^2,   H3 = u^3 - u^2.
    """
    u = np.asarray(u, dtype=np.float64)
    u2 = u * u
    u3 = u2 * u
    return np.stack([2*u3 - 3*u2 + 1, u3 - 2*u2 + u, -2*u3 + 3*u2, u3 - u2])


def basis(n, nint):
    """The spline basis on n samples and nint equal intervals, in compact form.

    The samples sit at positions i + 1/2 (i = 0 .. n-1) on [0, n], and node k at n*k/nint, which
    need not be an integer (a sample exactly on a node is in the interval to its right, where
    only that node's value function is nonzero). There are 2*(nint+1) basis
    functions, the value and h times the slope at each node (h = n/nint), so a spline is
    continuous with a continuous first derivative.

    Returns (iv, H): ``iv`` (n,) int, the interval of each sample; ``H`` (4, n) float64, the four
    basis functions that are nonzero at each sample, which belong to coefficients 2*iv .. 2*iv+3.
    """
    # 2*n*x/h for x = i + 1/2, as exact integers, so that the interval index is exact.
    x2 = (2 * np.arange(n, dtype=np.int64) + 1) * nint
    iv = x2 // (2 * n)
    u = (x2 - 2 * n * iv) / (2.0 * n)
    return (iv, hermite(u))


def basis_matrix(n, nint):
    """The spline basis on n samples and nint equal intervals, as a dense matrix.

    The matrix is float64, of shape (n, 2*(nint+1)): entry (i, j) is basis function j (see
    :func:`basis`) at sample i."""
    (iv, H) = basis(n, nint)
    A = np.zeros((n, 2 * (nint + 1)))
    for j in range(4):
        A[np.arange(n), 2*iv + j] = H[j]
    return A


def block_diagonal(blocks):
    """The dense (n*p, n*p) block-diagonal matrix with the n (p, p) matrices in ``blocks``."""
    (n, p, _) = blocks.shape
    out = np.zeros((n, p, n, p))
    i = np.arange(n)
    out[i, :, i, :] = blocks
    return out.reshape(n * p, n * p)


def joint_detrend(d, x, nt_node, nfreq_intervals):
    """The joint detrender on one explicit window.

    This is the projection that :class:`ReferenceJointDetrender` applies, without the lookback
    bookkeeping.

    Parameters
    ----------
    d : numpy.ndarray
        Intensity, shape (..., nfreq, nt), float64: one or many fits with the same weights. Its values
        where ``x == 0`` are not used, and may be anything (NaN included).
    x : numpy.ndarray
        The weighting X = M W, shape (nfreq, nt), float64, >= 0. A sample is valid where x > 0.
    nt_node : int
        Time node spacing, a divisor of nt: the time splines have nt/nt_node intervals.
    nfreq_intervals : int
        Number of equal frequency intervals.

    Returns
    -------
    (out, lam) : (numpy.ndarray, numpy.ndarray)
        ``out``, the shape of ``d``: ``d`` minus the fitted baseline at valid samples, 0 elsewhere.
        ``lam``: the eigenvalues of the Gram matrix scaled to unit diagonal, divided by the
        largest, in ascending order; those above :data:`RCOND` were kept. They tell how well the
        valid samples constrain the fit: the smallest kept one sets the precision of ``out``
        (about float64 epsilon divided by it). Empty if no sample is valid.
    """
    (nfreq, nt) = x.shape
    assert d.shape[-2:] == x.shape
    assert (nt_node >= 1) and (nt % nt_node == 0)
    assert nfreq_intervals >= 1

    valid = (x > 0)
    if not valid.any():
        return (np.zeros(d.shape), np.zeros(0))

    # Select, never multiply: 0 * NaN is NaN.
    xd = np.where(valid, x * np.where(valid, d, 0.0), 0.0)

    At = basis_matrix(nt, nt // nt_node)          # (nt, pt): time splines, the same for every channel
    Af = basis_matrix(nfreq, nfreq_intervals)     # (nfreq, pf): frequency splines, the same at every sample
    (pt, pf) = (At.shape[1], Af.shape[1])

    # The unknowns, in this order: a[f, j], the coefficient of time spline j in channel f, then
    # b[t, k], the coefficient of frequency spline k at sample t. The baseline is
    #
    #     baseline[f, t] = sum_j a[f, j] At[t, j]  +  sum_k b[t, k] Af[f, k],
    #
    # and the fit minimizes sum_{f,t} x[f, t] (d[f, t] - baseline[f, t])^2. Its Gram matrix
    # G = A^T X A has four blocks: block diagonal over channels (time splines with each other),
    # block diagonal over samples (frequency splines with each other), and the coupling.
    Gaa = np.einsum('ft,tj,ti->fji', x, At, At)          # (nfreq, pt, pt)
    Gbb = np.einsum('ft,fk,fl->tkl', x, Af, Af)          # (nt, pf, pf)
    Gab = np.einsum('ft,tj,fk->fjtk', x, At, Af)         # (nfreq, pt, nt, pf)
    na = nfreq * pt
    G = np.zeros((na + nt * pf, na + nt * pf))
    G[:na, :na] = block_diagonal(Gaa)
    G[na:, na:] = block_diagonal(Gbb)
    G[:na, na:] = Gab.reshape(na, nt * pf)
    G[na:, :na] = G[:na, na:].T

    # The right-hand side A^T X d, in the same order.
    lead = d.shape[:-2]
    rhs = np.concatenate([(xd @ At).reshape(lead + (na,)), (np.swapaxes(xd, -1, -2) @ Af).reshape(lead + (nt * pf,))], axis=-1)

    # Pseudo-inverse. Scaling to unit diagonal first puts the two families of splines, whose
    # norms differ a lot, on the same footing; a column with no valid sample (diagonal 0) gets
    # scale 0, and drops out. The baseline at valid samples does not depend on the scaling.
    g = np.diag(G)
    s = np.where(g > 0, 1.0 / np.sqrt(np.where(g > 0, g, 1.0)), 0.0)
    (lam, V) = np.linalg.eigh(s[:, None] * G * s[None, :])
    keep = (lam > RCOND * lam[-1])
    Vk = V[:, keep]
    coeffs = s * ((((s * rhs) @ Vk) / lam[keep]) @ Vk.T)
    lam = lam / lam[-1]

    a = coeffs[..., :na].reshape(lead + (nfreq, pt))
    b = coeffs[..., na:].reshape(lead + (nt, pf))
    baseline = a @ At.T + Af @ np.swapaxes(b, -1, -2)
    out = np.where(valid, np.where(valid, d, 0.0) - baseline, 0.0)
    return (out, lam)


def gram_matrices(x, A):
    """The weighted Gram matrices A^T diag(x[r]) A, for every row r of the weights ``x``.

    ``x`` has shape (nrows, n), and ``A`` shape (n, p). Returns an array of shape (nrows, p, p)."""
    (n, p) = A.shape
    return (x @ (A[:, :, None] * A[:, None, :]).reshape(n, p*p)).reshape(-1, p, p)


def gram_pinv(G):
    """The pseudo-inverse of each symmetric matrix of ``G`` (n, p, p).

    By :func:`joint_detrend`'s rule: eigenvalues of the matrix scaled to unit diagonal, dropped
    below :data:`RCOND` times the largest. ``G`` can be a numpy or a cupy array."""
    xp = _array_module(G, 'G')
    g = xp.einsum('rii->ri', G)
    s = xp.where(g > 0, 1.0 / xp.sqrt(xp.where(g > 0, g, 1.0)), 0.0)
    (lam, V) = xp.linalg.eigh(s[:, :, None] * G * s[:, None, :])
    keep = lam > RCOND * xp.maximum(lam[:, -1:], 1.0e-300)
    inv = xp.where(keep, 1.0 / xp.where(keep, lam, 1.0), 0.0)
    return s[:, :, None] * ((V * inv[:, None, :]) @ xp.swapaxes(V, 1, 2)) * s[:, None, :]


def row_fits(y, x, A):
    """The weighted least-squares fit of each row of ``y`` by the columns of ``A``, row by row.

    ``y`` has shape (..., nrows, n), ``x`` (the weights, >= 0) shape (nrows, n), ``A`` shape (n, p). Returns
    the fits, the shape of ``y``, defined at every sample. ``y`` is not used where x == 0. A direction
    that the weights do not constrain is dropped (:func:`gram_pinv`)."""
    xy = np.where(x > 0, x * np.where(x > 0, y, 0.0), 0.0)
    coeffs = np.einsum('rij,...rj->...ri', gram_pinv(gram_matrices(x, A)), xy @ A, optimize=True)
    return coeffs @ A.T


def one_pass_detrend(d, x, nt_node, nfreq_intervals):
    """The two families of splines fitted ONE AFTER THE OTHER, in one pass.

    First the time fit of ``d``, per channel, then the frequency fit, per sample, of what the time
    fit leaves. The arguments are :func:`joint_detrend`'s. Returns ``d`` minus both fits
    where x > 0, and 0 elsewhere.

    In the notation of notes/detrending.tex this is ``D_X^(f) D_X^(t) d``, where ``D_X^(t)`` subtracts the
    time fit alone, ``D_X^(f)`` the frequency fit alone, and X is the diagonal matrix of the weights x. The
    frequency fit comes last, so its normal equations hold exactly at every sample: A_f^T (x out) = 0. If x
    is a function of channel times a function of time, the result is the joint fit's."""
    At = basis_matrix(x.shape[1], x.shape[1] // nt_node)
    Af = basis_matrix(x.shape[0], nfreq_intervals)
    valid = (x > 0)
    r = np.where(valid, np.where(valid, d, 0.0) - row_fits(d, x, At), 0.0)
    return np.where(valid, r - np.swapaxes(row_fits(np.swapaxes(r, -1, -2), x.T, Af), -1, -2), 0.0)


def joint_detrend_cg(d, x, nt_node, nfreq_intervals, tol=1.0e-11, maxiter=200):
    """:func:`joint_detrend` by conjugate gradients in float64, for large windows.

    It is for windows that are too large for the dense Gram matrix of :func:`joint_detrend`
    (thousands of samples, 1000 channels).

    The time coefficients are eliminated, ``a = G_a^+ A_t^T X (d - A_f b)``, which leaves the linear system
    ``S b = A_f^T X D_X^(t) d`` for the frequency coefficients, with ``S = A_f^T X D_X^(t) A_f``, where
    ``D_X^(t)`` subtracts the time fit alone (:func:`one_pass_detrend`). It is solved with the per-sample Gram
    matrices G_b as preconditioner, until the relative residual, in the norm of ``G_b^+``, is at most ``tol``.
    S is singular, but the right-hand side has no part in its null space, so the fitted baseline at valid
    samples is the projection's. (Rounding puts a little there, on which the iterations diverge in the end:
    the best iterate is kept.)

    The arguments are :func:`joint_detrend`'s, for one fit (``d`` of shape (nfreq, nt)). ``d`` and ``x`` can also be
    cupy arrays, and then ``out`` is one, too. Returns ``(out, info)``: ``out`` as there, and a dict with

    - ``relres``: the relative residual of the result, 0 if there was nothing to solve. It can be above
      ``tol`` on a poorly constrained window: the caller must check;
    - ``history``: the relative residual after each iteration;
    - ``rz0``, ``vv``: the squared norms, r.G_b^+ r, of the right-hand side, and of A_f^T X d;
    - ``mu``: the smallest eigenvalue of ``G_b^+ S`` that the iterations saw (a Ritz value: an upper bound
      for the smallest nonzero one, and close to it if the data excite it); 1 without iterations.
    """
    xp = _array_module(x, 'x')
    valid = (x > 0)
    At = xp.asarray(basis_matrix(x.shape[1], x.shape[1] // nt_node))
    Af = xp.asarray(basis_matrix(x.shape[0], nfreq_intervals))
    Gb = gram_matrices(x.T, Af)
    (Gai, Gbi) = (gram_pinv(gram_matrices(x, At)), gram_pinv(Gb))
    d = xp.where(valid, d, 0.0)

    def time_fit(y):             # of data that the weights have been applied to: y = x * data
        return xp.einsum('fij,fj->fi', Gai, y @ At) @ At.T
    def precondition(r):
        return xp.einsum('tij,tj->ti', Gbi, r)

    v = (x * d).T @ Af
    vv = float(xp.sum(v * precondition(v)))
    r = v - (x * time_fit(x * d)).T @ Af
    z = precondition(r)
    (b, p, rz0) = (xp.zeros_like(r), z, float(xp.sum(r * z)))
    (rz, best) = (rz0, (rz0, b, 0))                    # best: its residual, coefficients and iteration count
    (alphas, betas) = ([], [])
    # If the time fit explains the data, the right-hand side is rounding (a relative 1e-13 at most, here
    # squared): nothing to solve.
    floor = 1.0e-26 * vv
    while (rz > tol**2 * rz0 + floor) and (len(alphas) < maxiter) and (rz < 1.0e4 * best[0]):
        q = xp.einsum('tij,tj->ti', Gb, p) - (x * time_fit(x * (Af @ p.T))).T @ Af
        pq = float(xp.sum(p * q))
        if pq <= 0:
            break
        alphas.append(rz / pq)
        b = b + alphas[-1] * p
        r = r - alphas[-1] * q
        z = precondition(r)
        rz_new = float(xp.sum(r * z))
        betas.append(rz_new / rz)
        p = z + betas[-1] * p
        rz = rz_new
        if rz < best[0]:
            best = (rz, b, len(alphas))

    (rz, b, n) = best
    freq = Af @ b.T
    out = xp.where(valid, d - freq - time_fit(x * (d - freq)), 0.0)

    # The tridiagonal (Lanczos) matrix of the first n iterations, whose eigenvalues are the Ritz values.
    (al, be) = (np.array(alphas), np.maximum(betas, 0.0))
    ritz = np.diag(1/al[:n] + np.append(0.0, be[:n-1] / al[:n-1])) if (n > 0) else np.eye(1)
    off = np.sqrt(be[:max(n-1, 0)]) / al[:max(n-1, 0)]
    mu = float(np.linalg.eigvalsh(ritz + np.diag(off, 1) + np.diag(off, -1))[0])
    relres = float(np.sqrt(max(rz, 0.0) / rz0)) if (rz > floor) else 0.0
    return (out, dict(relres=relres, history=np.sqrt(np.cumprod(be)), rz0=rz0, vv=vv, mu=mu))


class ReferenceJointDetrender:
    """Numpy reference for JointDetrender without weights: one beam, float64, the exact projection.

    **The operator.** Per beam, the detrender fits a WINDOW of ``nt_node + nt_padded`` samples:
    the ``nt_node`` samples before the block (its "lookback", kept from the previous block in
    the persistent state), then the block's ``nt_padded`` samples, postpadding included. With
    ``d`` the intensity on the window, ``X = M W`` its weighting (the RFI mask M times the
    weights W, which are 1 for JointDetrender without weights), and ``A`` the splines, the output on the
    block is::

        out = V (d - A G^+ A^T X d),      G = A^T X A,

    where V is 1 at valid samples (X > 0) and 0 elsewhere, and ``G^+`` is a pseudo-inverse.
    So ``out`` is the data minus its X-weighted least-squares fit by the splines, at valid
    samples, and 0 at the others; a sample with W = 0 counts as masked. The output covers all
    ``nt_padded`` samples of the block, and the lookback's output is discarded.

    **The splines** (:func:`basis_matrix`), fitted jointly, not one family after the other:

    - in time, per channel: piecewise cubic, C^1, nodes every ``nt_node`` samples of the
      window (sample t at position t + 1/2): ``2*(nint_t+1)`` per channel, with ``nint_t =
      1 + nt_padded/nt_node`` intervals;
    - in frequency, per time sample: piecewise cubic, C^1, ``nfreq_intervals`` equal intervals
      over the channels (node i at ``nfreq*i/nfreq_intervals``, channel f at f + 1/2):
      ``2*(nfreq_intervals+1)`` per sample.

    Products of a time spline and a frequency spline belong to both families, so ``G`` is
    always singular and the coefficients are not unique; the fitted baseline at valid samples
    is (it is a projection). ``G^+`` is taken from an eigendecomposition of ``G`` scaled to unit
    diagonal, dropping eigenvalues below :data:`RCOND` (1e-12) times the largest. A spline with
    no valid sample, or a direction the valid samples do not constrain, is dropped that way,
    which leaves the rest of the fit an exact projection.

    **Persistent state.** :meth:`apply` takes the lookback from ``pstate`` and returns the
    next block's: the INPUT intensity and weighting at the block's samples ``nt_unpadded -
    nt_node .. nt_unpadded - 1``, the last node interval before the next block starts (the
    next block begins at this block's sample ``nt_unpadded``). A ``pstate`` of all zeros means
    "no history": a fully masked lookback, whose splines the pseudo-inverse drops, so that the
    result is the fit of the block alone. ``pstate`` is a float64 array of shape (2, nfreq,
    nt_node): ``pstate[0]`` the lookback's intensity (0 where masked), ``pstate[1]`` its
    weighting X. (JointDetrender keeps the same data in a layout of its own.)

    Unlike JointDetrender, the reference has no convergence flag: the projection is computed
    exactly. It forms the whole Gram matrix, of ``nfreq*2*(nint_t+1) + (nt_node+nt_padded)*
    2*(nfreq_intervals+1)`` rows, so it is meant for small problems: up to a few thousand rows
    (for example 64 channels and a 256-sample window), where it takes seconds.

    Attributes (read-only): ``nfreq``, ``nt_unpadded``, ``nt_postpadding``, ``nt_node``,
    ``nfreq_intervals`` (the constructor arguments); ``nt_padded``; ``nt_window`` (``nt_node +
    nt_padded``).
    """

    def __init__(self, nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals):
        """Create a ReferenceJointDetrender.

        The geometry is JointDetrender's, without the beams and the mask's resolution
        (both are free in :meth:`apply`): ``nt_unpadded`` and ``nt_postpadding`` are multiples
        of ``nt_node``, ``nt_unpadded >= nt_node``. JointDetrender also requires
        ``nt_postpadding >= nt_node``, which the reference does not need."""
        (nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals) = \
            (int(nfreq), int(nt_unpadded), int(nt_postpadding), int(nt_node), int(nfreq_intervals))

        if (nfreq < 1) or (nfreq_intervals < 1) or (nt_node < 1):
            raise ValueError(f'ReferenceJointDetrender: expected nfreq, nfreq_intervals, nt_node >= 1, got'
                             f' {nfreq}, {nfreq_intervals}, {nt_node}')
        if (nt_unpadded < nt_node) or (nt_unpadded % nt_node) or (nt_postpadding < 0) or (nt_postpadding % nt_node):
            raise ValueError(f'ReferenceJointDetrender: expected nt_unpadded (a positive multiple) and'
                             f' nt_postpadding (a multiple) of nt_node={nt_node}, got {nt_unpadded}, {nt_postpadding}')

        self.nfreq = nfreq
        self.nt_unpadded = nt_unpadded
        self.nt_postpadding = nt_postpadding
        self.nt_padded = nt_unpadded + nt_postpadding
        self.nt_node = nt_node
        self.nfreq_intervals = nfreq_intervals
        self.nt_window = nt_node + self.nt_padded

    def initial_pstate(self):
        """The persistent state at the start of a stream of blocks: all zeros, "no history"."""
        return np.zeros((2, self.nfreq, self.nt_node))

    def window(self, intensity, good, pstate, weights=None):
        """The window that :meth:`apply` fits, as two float64 arrays (d, x).

        Their shape is (nfreq, nt_window): the lookback from ``pstate``, then the block. Arguments
        as for :meth:`apply`. ``d`` is 0 where ``x`` is."""
        (F, T, h) = (self.nfreq, self.nt_padded, self.nt_node)

        d = np.asarray(intensity, dtype=np.float64)
        good = np.asarray(good)
        pstate = np.asarray(pstate, dtype=np.float64)
        if d.shape != (F, T):
            raise ValueError(f'ReferenceJointDetrender: expected intensity of shape {(F, T)}, got {d.shape}')
        if (good.dtype != bool) or (good.ndim != 2) or (good.shape[1] != T) or (good.shape[0] < 1) or (F % good.shape[0]):
            raise ValueError(f'ReferenceJointDetrender: expected a bool mask of shape (nfreq_rfi, {T}) with'
                             f' nfreq_rfi dividing {F}, got {good.dtype} {good.shape}')
        if pstate.shape != (2, F, h):
            raise ValueError(f'ReferenceJointDetrender: expected pstate of shape {(2, F, h)}, got {pstate.shape}')

        # The mask covers nfreq/nfreq_rfi consecutive channels per mask channel.
        m = np.repeat(good, F // good.shape[0], axis=0)
        if weights is None:
            x = m.astype(np.float64)
        else:
            w = np.asarray(weights, dtype=np.float64)
            if w.shape != (F, T):
                raise ValueError(f'ReferenceJointDetrender: expected weights of shape {(F, T)}, got {w.shape}')
            x = np.where(m, w, 0.0)
            if not (np.isfinite(x).all() and (x >= 0).all()):
                raise ValueError('ReferenceJointDetrender: expected finite, nonnegative weights at the good samples')

        d = np.where(x > 0, d, 0.0)
        return (np.concatenate([pstate[0], d], axis=1), np.concatenate([pstate[1], x], axis=1))

    def apply(self, intensity, good, pstate, weights=None):
        """Detrend one block of one beam.

        Parameters
        ----------
        intensity : numpy.ndarray
            Shape (nfreq, nt_padded). Its values at masked samples are not used (NaN allowed).
        good : numpy.ndarray
            The RFI mask, unpacked: bool, shape (nfreq_rfi, nt_padded), True = good data, where
            ``nfreq_rfi`` divides ``nfreq`` and each mask channel covers ``nfreq/nfreq_rfi``
            consecutive channels (``utils.unpack_rfi_mask()`` of one beam gives it).
        pstate : numpy.ndarray
            The lookback (see the class docstring): :meth:`initial_pstate` at the start of a
            stream, then what the previous call returned. Not modified.
        weights : numpy.ndarray or None, optional
            W, shape (nfreq, nt_padded), finite and >= 0 at the good samples; None means 1
            (JointDetrender's case).

        Returns
        -------
        (out, new_pstate) : (numpy.ndarray, numpy.ndarray)
            ``out``, float64 (nfreq, nt_padded): the detrended intensity, 0 at invalid samples.
            ``new_pstate``: the next block's lookback.
        """
        (d, x) = self.window(intensity, good, pstate, weights)
        (out, _) = joint_detrend(d, x, self.nt_node, self.nfreq_intervals)

        # The next lookback: the input at the last node interval of the unpadded part.
        (h, U) = (self.nt_node, self.nt_unpadded)
        new_pstate = np.stack([d[:, U:U+h], x[:, U:U+h]])    # window samples h + (U-h .. U-1)
        return (out[:, h:], new_pstate)
