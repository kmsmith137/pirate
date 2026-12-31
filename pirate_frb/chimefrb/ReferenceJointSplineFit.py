"""The joint fit of splines in time and in frequency, in numpy: exact, in float64, and written for clarity rather than speed.

With the reference classes that are built on it, this file defines what the subclasses of :class:`JointFitTransform` compute. It has

- the splines: :func:`hermite`, :func:`basis`, :func:`basis_matrix`. The C++ code fits the same functions;
- the fits: :func:`joint_detrend` (both families of splines together, with a dense matrix), :func:`joint_detrend_cg` (the same by
  iteration, for large windows), and :func:`one_pass_detrend` (one family after the other);
- :class:`ReferenceFitWindow`, one chunk of one beam: fits, and what is made of them. It has the methods of the C++ class ``FitWindow``;
- :class:`ReferenceJointFitTransform`, the base class of the numpy references of the transforms with a joint fit.

The theory is in notes/tex_sections/detrending_joint_spline_fit.tex.
"""

import numpy as np

from .ReferenceBonsaiMaskFillingKernel import VBIN, fill_uniform
from .utils import _array_module


# The relative cutoff of the pseudo-inverse: eigenvalues of the Gram matrix (scaled to unit
# diagonal) below RCOND times the largest are dropped. The Gram matrix is always singular (see
# joint_detrend()), and its exact null directions come out of the eigendecomposition at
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
    """The joint fit on one window: ``d`` minus its weighted least-squares fit by both families of splines.

    The splines (:func:`basis_matrix`) are cubic, with a continuous slope: in time, ``2*(nt/nt_node + 1)`` for every channel; in
    frequency, ``2*(nfreq_intervals + 1)`` for every sample. Products of a time spline and a frequency spline belong to both families. So
    the Gram matrix is always singular, and the coefficients are not unique, but the fitted baseline at the valid samples is. A
    spline without a valid sample, or a direction that the valid samples do not constrain, is dropped by the
    pseudo-inverse (:data:`RCOND`), and the rest of the fit is still an exact projection.

    The Gram matrix has ``nfreq*2*(nt/nt_node + 1) + nt*2*(nfreq_intervals + 1)`` rows, so this is for small problems: with a few
    thousand rows it takes seconds.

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

    In the notation of notes/tex_sections/detrending_projection.tex this is ``D_X^(f) D_X^(t) d``, where ``D_X^(t)`` subtracts the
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


def per_sample(x):
    """An array with one value per vbin (32 samples) on its last axis, repeated to one value per sample."""
    return np.repeat(x, VBIN, axis=-1)


class ReferenceFitWindow:
    """One chunk of one beam: joint fits, and what is made of them. The numpy version of the C++ class ``FitWindow`` (JointSplineFit.hpp).

    It has the same methods, so a reference class reads like the C++ code of its transform. The fits are exact.

    **The window** is the ``nt_node`` samples before the chunk (the "lookback"), then the chunk and its postpadding. Attributes:

    - ``data`` -- float64, shape (.., nfreq, nt_window). It starts as the raw data, and :meth:`write` replaces it. It can have
      any number of leading axes, and so can the random numbers ``u``: all steps are linear in the two. So one window can
      transform many data sets with the same mask, for example all unit vectors.
    - ``mask`` -- bool, shape (nfreq, nt_window), True = good. A copy, which starts as the RFI mask.
    - ``x`` -- mask times weights of the last fit, one value per sample. The GOOD SAMPLES are those with x > 0.
    - ``residual`` -- data minus the last fit at good samples, 0 at the others.
    - ``fit_input``, ``sequential``, ``scale`` -- for tests: the data of the last fit, its noise included; which kind of fit it was; and
      the last ``scale`` of :meth:`write`.

    "Vbin array" means shape (nfreq, nt_window/32): one value per channel and vbin (32 samples in time) of the window.

    **Failed fits.** The fits here are exact and can't fail, so the caller says which ones to treat as failed. If the chunk or its
    postpadding has a NaN or infinity at a good sample, the caller must do so. If a fit fails, then the beam has no good samples in
    this window: ``mask`` is cleared, and ``x`` and ``residual`` are 0. So :meth:`write` gives 0 or noise, and a later joint fit
    has nothing to do. :meth:`finish` says what follows for the RFI mask and for the next chunk.
    """

    def __init__(self, pstate, intensity, good, nt_unpadded, nfreq_intervals, u=None, fail=(False, False), joint_fit=joint_detrend, keep=None):
        """Create a ReferenceFitWindow.

        Parameters
        ----------
        pstate : dict
            The lookback: ``d``, the intensity, shape (.., nfreq, nt_node), and ``m``, its mask, bool, shape (nfreq, nt_node).
        intensity : numpy.ndarray
            The chunk and its postpadding, shape (.., nfreq, nt_padded). The values at masked samples are not used (NaN allowed).
        good : numpy.ndarray
            The RFI mask, unpacked: bool, shape (nfreq_coarse, nt_padded), where ``nfreq_coarse`` divides ``nfreq``.
        nt_unpadded, nfreq_intervals : int
            Samples of the chunk, and intervals of the splines in frequency.
        u : numpy.ndarray or None
            Random numbers for simulated noise, uniform in [-1, 1], shape (.., nfreq, nt_window).
        fail : sequence of bool
            For every joint fit, whether to treat it as failed.
        joint_fit : callable
            :func:`joint_detrend`, or a function with the same arguments, for example :func:`joint_detrend_cg`.
        keep : callable or None
            For tests: see :meth:`keep`.
        """
        (self.nt_node, self.nt_unpadded, self.nfreq_intervals) = (pstate['d'].shape[-1], nt_unpadded, nfreq_intervals)
        (self.good, self.u, self.joint_fit) = (good, u, joint_fit)
        (self._fail, self._keep) = (list(fail), keep)

        fine = np.repeat(good, intensity.shape[-2] // len(good), axis=0)
        self.mask = np.concatenate([pstate['m'], fine], axis=1)
        data = np.concatenate([pstate['d'], np.asarray(intensity, dtype=np.float64)], axis=-1)
        self.data = np.where(self.mask, data, 0.0)            # select, never multiply: 0 * NaN is NaN

        # The next chunk's lookback is the raw data at the end of this chunk, here as samples of the window.
        t = slice(nt_unpadded, nt_unpadded + self.nt_node)
        self._next_lookback = dict(d=self.data[..., t], m=self.mask[:, t])
        (self.njoint, self.failed, self.written) = (0, False, False)

    def _start_fit(self, weights, noise, sequential):
        self.x = np.where(self.mask, 1.0 if (weights is None) else per_sample(weights), 0.0)
        noise = 0.0 if (noise is None) else np.where(self.x > 0, per_sample(noise) * self.u, 0.0)
        (self.fit_input, self.sequential) = (self.data + noise, sequential)
        return noise

    def fit(self, weights=None, noise_amplitude=None):
        """The joint fit. Both arguments are vbin arrays, or None.

        ``weights`` are finite and >= 0 (None: 1). With ``noise_amplitude``, the noise ``noise_amplitude * u`` is added to the data during
        the fit, but not to the output."""
        noise = self._start_fit(weights, noise_amplitude, sequential=False)
        with np.errstate(invalid='ignore'):                   # a NaN at a good sample is a failure, so the result will be discarded
            self.residual = self.joint_fit(self.fit_input, self.x, self.nt_node, self.nfreq_intervals)[0] - noise
        if self._fail[self.njoint]:
            # The failure rule: from here on, there are no good samples.
            self.failed = True
            (self.mask, self.x, self.residual) = (np.zeros_like(self.mask), np.zeros_like(self.x), np.zeros_like(self.residual))
        self.njoint += 1

    def fit_sequential(self, weights=None):
        """The time fit, then the frequency fit of what is left. It can't fail."""
        self._start_fit(weights, None, sequential=True)
        self.residual = one_pass_detrend(self.fit_input, self.x, self.nt_node, self.nfreq_intervals)

    def write(self, scale=None, fill_variance=None):
        """Replaces the data by ``scale * residual`` at good samples, and ``scale * (noise of variance fill_variance)`` at the others.

        Both arguments are vbin arrays, or None (scale 1, no noise)."""
        noise = 0.0 if (fill_variance is None) else np.sqrt(3 * per_sample(fill_variance)) * self.u       # u has the variance 1/3
        self.data = np.where(self.x > 0, self.residual, noise)
        if scale is not None:
            self.data = per_sample(scale) * self.data
        (self.scale, self.written) = (scale, True)

    def sum_squares(self):
        """The sum of residual^2 for every channel and vbin of the chunk: shape (nfreq, nt_unpadded/32)."""
        return self.per_vbin(self.residual**2).sum(axis=-1)

    def use_all_samples(self):
        """From now on, all samples of the window are good."""
        self.mask = np.ones_like(self.mask)

    def per_vbin(self, x):
        """The chunk's part of an array (nfreq, nt_window), as shape (nfreq, nt_unpadded/32, 32)."""
        return x[:, self.nt_node:(self.nt_node + self.nt_unpadded)].reshape(len(x), -1, VBIN)

    def chunk(self):
        """The data of the chunk and its postpadding, without the lookback."""
        return self.data[..., self.nt_node:]

    def keep(self, name, x):
        """Shows an intermediate result to a test, and returns what the caller must go on with.

        That is x itself, or what the test's function ``keep(window, name, x)`` returns. In C++, ``FitWindow::keep()`` copies the array for
        ``launch_for_test()``, under the same name."""
        return x if (self._keep is None) else self._keep(self, name, x)

    def keep_data(self, name):
        """The same for ``data``."""
        self.data = self.keep(name, self.data)

    def finish(self):
        """The end of the launch. Returns (good, lookback): the RFI mask of the chunk and its postpadding, and the lookback for the next chunk.

        After a failed fit, the lookback is masked, and so are the chunk and its postpadding if :meth:`write` was called."""
        (good, look) = (self.good, self._next_lookback)
        if self.failed:
            look = dict(look, m=np.zeros_like(look['m']))
            good = np.zeros_like(good) if self.written else good
        return (good, look)


class ReferenceJointFitTransform:
    """Base class of the numpy references of the transforms with joint spline fits (the C++ class ``JointFitTransform``).

    A reference processes one beam, chunk after chunk, in float64. A subclass has the method :meth:`launch_fits`, as in C++, and methods for
    the steps of its own.

    **Persistent state** (``pstate``): a dict. ``d`` and ``m`` are the lookback, the raw intensity and the RFI mask (bool) at the last
    ``nt_node`` samples of the chunk, shape (nfreq, nt_node). A subclass can add more. A stream starts with :meth:`initial_pstate`.

    Attributes: the geometry ``nfreq``, ``nt_unpadded``, ``nt_padded``, ``nt_node``, ``nt_window`` (= nt_node + nt_padded), ``nfreq_intervals``;
    the same in vbins (32 samples in time): ``nvbin_look``, ``nvbin_unpadded``, ``nvbin_padded``, ``nvbin_window``; and ``joint_fit``.
    """

    def __init__(self, nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals, joint_fit=joint_detrend):
        """The geometry is that of the transform, without the beams and the mask's resolution. Smaller sizes are allowed.

        ``nt_node`` is a multiple of 32, and ``nt_unpadded`` (>= nt_node) and ``nt_postpadding`` (>= 0) are multiples of ``nt_node``. ``joint_fit``
        computes the joint fits (see :class:`ReferenceFitWindow`)."""
        name = type(self).__name__
        if (nfreq < 1) or (nfreq_intervals < 1) or (nt_node < 1) or (nt_node % VBIN):
            raise ValueError(f'{name}: expected nfreq, nfreq_intervals >= 1, and nt_node to be a multiple of {VBIN}, got {nfreq=}, {nfreq_intervals=}, {nt_node=}')
        if (nt_unpadded < nt_node) or (nt_unpadded % nt_node) or (nt_postpadding < 0) or (nt_postpadding % nt_node):
            raise ValueError(f'{name}: expected nt_unpadded (a positive multiple) and nt_postpadding (a multiple) of {nt_node=}, got {nt_unpadded=}, {nt_postpadding=}')

        (self.nfreq, self.nt_node, self.nfreq_intervals, self.joint_fit) = (nfreq, nt_node, nfreq_intervals, joint_fit)
        (self.nt_unpadded, self.nt_padded, self.nt_window) = (nt_unpadded, nt_unpadded + nt_postpadding, nt_node + nt_unpadded + nt_postpadding)
        (self.nvbin_look, self.nvbin_unpadded) = (nt_node // VBIN, nt_unpadded // VBIN)
        (self.nvbin_padded, self.nvbin_window) = (self.nt_padded // VBIN, self.nt_window // VBIN)

    def initial_pstate(self):
        """The persistent state at the start of a stream. The lookback is masked."""
        shape = (self.nfreq, self.nt_node)
        return dict(d=np.zeros(shape), m=np.zeros(shape, dtype=bool))

    def uniform(self, seed, beam_id, t0):
        """The random numbers u on the window of the chunk whose first sample is ``t0``: shape (nfreq, nt_window).

        They are a function of absolute time (:func:`fill_uniform`), so a lookback sample gets the same number as in the chunk before. Samples
        before the time origin get 0. (They are in the lookback at the start of a stream.)"""
        s0 = t0 - self.nt_node
        skip = max(0, -s0)
        u = np.zeros((self.nfreq, self.nt_window))
        u[:, skip:] = fill_uniform(seed, beam_id, np.arange(self.nfreq), s0 + skip, self.nt_window - skip)
        return u

    def launch_fits(self, w, pstate, **arrays):
        """The computation: the fits of the :class:`ReferenceFitWindow` ``w``, and what is made of them. To be defined by the subclass.

        Returns two dicts: the globals that the transform creates, and what the subclass adds to ``pstate``."""
        raise NotImplementedError

    def apply(self, intensity, good, pstate, u=None, fail=(False, False), keep=None, **arrays):
        """One chunk of one beam.

        Parameters
        ----------
        intensity, good, u, fail, keep
            See :class:`ReferenceFitWindow`. ``u`` is only needed by transforms that make noise; :meth:`uniform` gives it.
        pstate : dict
            From :meth:`initial_pstate` at the start of a stream, then what the previous call returned. Not modified.
        arrays
            The globals that the transform reads, by name (see the subclass).

        Returns
        -------
        dict
            ``good``, the RFI mask, cleared if a fit has failed; ``pstate``, the new state; ``x``, the output, shape (nfreq, nt_padded), if the
            transform changes the intensity; and the globals that the transform creates.
        """
        w = ReferenceFitWindow(pstate, intensity, good, self.nt_unpadded, self.nfreq_intervals, u, fail, self.joint_fit, keep)
        (created, state) = self.launch_fits(w, pstate, **arrays)
        (good, look) = w.finish()
        output = dict(x=w.keep('x', w.chunk())) if w.written else {}
        return dict(output, good=good, pstate=dict(look, **state), **created)
