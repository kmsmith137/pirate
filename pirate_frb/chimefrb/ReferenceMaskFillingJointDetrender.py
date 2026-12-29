"""Numpy reference for MaskFillingJointDetrender.

Three joint spline fits, bonsai's variance estimator and the posterior-sample mask fill, in
float64, written for clarity rather than speed. It is the oracle that the CUDA implementation is
tested against. The theory is in notes/detrending.tex.
"""

import numpy as np

from .ReferenceBonsaiMaskFillingKernel import BLOCK, ReferenceBonsaiMaskFillingKernel, fill_uniform
from .ReferenceJointDetrender import ReferenceJointDetrender, joint_detrend, one_pass_detrend


def per_sample(x):
    """An array with one value per 32-sample segment on its last axis, repeated to one per sample."""
    return np.repeat(x, BLOCK, axis=-1)


class ReferenceMaskFillingJointDetrender:
    """Numpy reference for MaskFillingJointDetrender: one beam, float64, exact fits.

    **What it computes.** On the window of :class:`ReferenceJointDetrender` (``nt_node`` samples of
    lookback, then the padded block), with d the intensity and M the RFI mask:

    1. :meth:`fit1`: the joint fit with weights M, and its residual ``r``.
    2. :meth:`estimate`: bonsai's running estimates of ``r``'s variance V and of the unmasked
       fraction W, one value per channel and 32-sample segment (:class:`ReferenceBonsaiMaskFillingKernel`).
    3. :meth:`noise_model`: the floored variance ``Nhat = max(V, variance_floor * Vbar)``, with Vbar
       the median of V over channels, and from it the weights of the second fit and the variance of
       the noise it needs.
    4. :meth:`fill`: the joint fit with weights M/Nhat, on ``r`` plus noise ``n''`` of variance ``2 Nhat -
       V``. At valid samples ``z = r - fit``; at masked ones ``z`` is noise ``n'`` of variance V. If V is
       the true variance, z has the covariance of unmasked, detrended noise, whatever the mask.
    5. :meth:`outer`: ``x = W D_W^(f) D_W^(t) z``, where ``D_W^(t)`` subtracts the time fit alone and ``D_W^(f)``
       the frequency fit alone, both weighted by W (never by the mask). x on the padded block is the output.

    :meth:`apply` runs them on one block. Each can also be called on its own; :meth:`fit1`, :meth:`fill`
    and :meth:`outer` are linear in the data and the noise, and take any number of leading axes there.

    **Noise.** Both kinds are ``sqrt(3 * variance) * u``, from one field u of uniform random numbers in
    [-1, 1] on the window (:meth:`uniform`). The caller passes u, so a test can pass any field.

    **Failed fits.** The fits here are exact and cannot fail, so the caller says which of the first two
    to treat as failed. After any failure the block's output is that of a fully masked block (z = n'
    everywhere), its mask is cleared and the next block gets no lookback. If fit 1 failed, the
    estimator, too, sees a fully masked block.

    **Persistent state.** ``pstate`` is a dict: ``d`` and ``m`` (bool), the input intensity and mask at the
    last ``nt_node`` samples of the unpadded block, shape (nfreq, nt_node); ``V`` and ``W``, the estimates
    there, shape (nfreq, nt_node/32). ``state`` (3, nfreq), rows V, D, W, is the estimator's own state.
    """

    def __init__(self, nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals, var_weight, w_clamp,
                 variance_floor, joint_fit=joint_detrend):
        """Create a ReferenceMaskFillingJointDetrender.

        The geometry is :class:`ReferenceJointDetrender`'s, with every length a multiple of 32.
        ``var_weight`` and ``w_clamp`` are the estimator's rates per segment (BonsaiMaskFiller has
        the formulas from the timescales); ``variance_floor`` is in (0, 1]. ``joint_fit`` computes
        the first two fits: :func:`joint_detrend`, or :func:`joint_detrend_cg` for windows too
        large for it (which takes no leading axes)."""
        # Checks the geometry, and builds the window.
        self.jd = ReferenceJointDetrender(nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals)
        if any(n % BLOCK for n in (nt_unpadded, nt_postpadding, nt_node)):
            raise ValueError(f'ReferenceMaskFillingJointDetrender: expected multiples of {BLOCK}, got nt_unpadded='
                             f'{nt_unpadded}, nt_postpadding={nt_postpadding}, nt_node={nt_node}')
        if not (0 < variance_floor <= 1):
            raise ValueError(f'ReferenceMaskFillingJointDetrender: expected 0 < variance_floor <= 1, got {variance_floor}')
        (self.nfreq, self.nt_node, self.nfreq_intervals) = (self.jd.nfreq, self.jd.nt_node, self.jd.nfreq_intervals)
        (self.nt_unpadded, self.nt_padded, self.nt_window) = (self.jd.nt_unpadded, self.jd.nt_padded, self.jd.nt_window)
        self.variance_floor = float(variance_floor)
        self.joint_fit = joint_fit
        # Only its running estimates are used: its fill, and so its seed, do not matter.
        self.estimator = ReferenceBonsaiMaskFillingKernel(self.nfreq, BLOCK, var_weight, w_clamp, 0.5, seed=0)

    def initial_pstate(self):
        """The persistent state at the start of a stream: "no history"."""
        (F, h) = (self.nfreq, self.nt_node)
        return dict(d=np.zeros((F, h)), m=np.zeros((F, h), dtype=bool), V=np.zeros((F, h//BLOCK)), W=np.zeros((F, h//BLOCK)))

    def uniform(self, seed, beam_id, t0):
        """The noise field u on the window of the block whose first sample is ``t0``.

        It is the same function of absolute time as :class:`BonsaiMaskFillingKernel`'s
        (:func:`fill_uniform`). Samples before the time origin (the lookback, at the start of a
        stream) get 0: V is 0 there."""
        s0 = t0 - self.nt_node
        skip = max(0, -s0)
        u = np.zeros((self.nfreq, self.nt_window))
        u[:, skip:] = fill_uniform(seed, beam_id, np.arange(self.nfreq), s0 + skip, self.nt_window - skip)
        return u

    # ---- The stages. Arrays on the window: shape (nfreq, nt_window), or per segment (nfreq, nt_window/32).

    def window(self, intensity, good, pstate):
        """The window's data and mask (bool), from one block and the lookback.

        The block is ``intensity`` (nfreq, nt_padded) and ``good`` (nfreq_rfi, nt_padded). The data
        are 0 where masked."""
        m = np.repeat(good, self.nfreq // good.shape[0], axis=0)
        m = np.concatenate([pstate['m'], m], axis=1)
        d = np.concatenate([pstate['d'], np.asarray(intensity, dtype=np.float64)], axis=1)
        return (np.where(m, d, 0.0), m)

    def fit1(self, d, m):
        """The residual of the first fit: 0 at masked samples."""
        return self.joint_fit(d, m.astype(np.float64), self.nt_node, self.nfreq_intervals)[0]

    def estimate(self, r, m, pstate, state, failed1=False):
        """Bonsai's estimator over the unpadded block.

        Returns (V, W, new_state), V and W per segment of the window: the lookback's from pstate, then the
        running values, then the final ones over the postpadding. A segment whose mean square
        overflows float32 counts as masked."""
        (h, U) = (self.nt_node // BLOCK, self.nt_unpadded // BLOCK)
        (V, W) = (np.empty((self.nfreq, self.nt_window // BLOCK)) for _ in range(2))
        (V[:, :h], W[:, :h]) = (pstate['V'], pstate['W'])
        state = np.array(state, dtype=np.float64)
        for s in range(h, h + U):
            t = slice(s*BLOCK, (s+1)*BLOCK)
            x = np.where(m[:, t], r[:, t], 0.0)
            with np.errstate(over='ignore'):
                finite = np.isfinite((x**2).sum(axis=1).astype(np.float32))
            w = m[:, t] & finite[:, None] & (not failed1)
            (_, state) = self.estimator.apply(state, x, w.astype(np.float64), beam_id=0, t0=0)
            (V[:, s], W[:, s]) = (state[0], state[2])
        (V[:, h+U:], W[:, h+U:]) = (state[0][:, None], state[2][:, None])
        return (V, W, state)

    def noise_model(self, V, state, failed1=False):
        """The noise model of the second fit, (Vbar, w2, var2).

        Computed from V per segment and the block-end ``state``. Vbar is the lower median of the positive
        block-end V, or 0 if there is none. ``w2`` = Vbar/Nhat, the second fit's weights before the
        mask, and ``var2`` = 2 Nhat - V, the variance of n''. A channel with V = 0 has no estimate,
        and gets Nhat = Vbar. Without a Vbar, or after a failure of fit 1, w2 is 0."""
        v = np.sort(state[0][state[0] > 0])
        vbar = v[(len(v) - 1) // 2] if len(v) else 0.0
        if failed1 or (vbar == 0):
            return (vbar, np.zeros(V.shape), np.zeros(V.shape))
        nhat = np.where(V > 0, np.maximum(V, self.variance_floor * vbar), vbar)
        return (vbar, vbar / nhat, 2 * nhat - V)

    def fill(self, r, m, w2, var2, V, u, failed=False):
        """The second fit and the fill: ``z`` on the window."""
        n1 = np.sqrt(3 * per_sample(V)) * u
        if failed:
            return n1 + 0 * r
        x2 = np.where(m, per_sample(w2), 0.0)
        n2 = np.where(m, np.sqrt(3 * per_sample(var2)) * u, 0.0)
        # joint_fit() returns r + n2 - fit at valid samples.
        (res, _) = self.joint_fit(r + n2, x2, self.nt_node, self.nfreq_intervals)
        return np.where(x2 > 0, res - n2, n1)

    def outer(self, z, W):
        """The output on the padded block: ``x``, shape (nfreq, nt_padded)."""
        w = per_sample(W)
        return (w * one_pass_detrend(z, w, self.nt_node, self.nfreq_intervals))[..., self.nt_node:]

    # ---- One block.

    def apply(self, intensity, good, pstate, state, u, fail=(False, False)):
        """One block of one beam.

        Parameters
        ----------
        intensity : numpy.ndarray
            Shape (nfreq, nt_padded). Its values at masked samples are not used (NaN allowed).
        good : numpy.ndarray
            The RFI mask, unpacked: bool, shape (nfreq_rfi, nt_padded).
        pstate, state
            From :meth:`initial_pstate` and zeros of shape (3, nfreq) at the start of a stream, then what
            the previous call returned. Not modified.
        u : numpy.ndarray
            The noise field on the window, shape (nfreq, nt_window) (:meth:`uniform`).
        fail : (bool, bool)
            Whether to treat fit 1 and fit 2 as failed.

        Returns
        -------
        (x, new_good, new_pstate, new_state) : tuple
            The output, shape (nfreq, nt_padded); the RFI mask, cleared after a failure; the states.
        """
        (d, m) = self.window(intensity, good, pstate)
        r = self.fit1(d, m)
        (V, W, new_state) = self.estimate(r, m, pstate, state, fail[0])
        (_, w2, var2) = self.noise_model(V, new_state, fail[0])
        z = self.fill(r, m, w2, var2, V, u, fail[0] or fail[1])
        x = self.outer(z, W)

        failed = fail[0] or fail[1]
        (U, h) = (self.nt_unpadded, self.nt_node)          # the next lookback: window samples U .. U+h-1
        seg = slice(U // BLOCK, (U + h) // BLOCK)
        new_pstate = dict(d=d[:, U:U+h], m=m[:, U:U+h] & (not failed), V=V[:, seg], W=W[:, seg])
        return (x, good & (not failed), new_pstate, new_state)
