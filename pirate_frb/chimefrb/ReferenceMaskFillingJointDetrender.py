"""Numpy reference for MaskFillingJointDetrender.

Three spline fits, bonsai's variance estimator and the posterior-sample mask fill, in
float64, written for clarity rather than speed. It is the oracle that the CUDA implementation is
tested against. The theory is in notes/detrending.tex.
"""

import numpy as np

from .ReferenceBonsaiMaskFillingKernel import BLOCK, ReferenceBonsaiMaskFillingKernel
from .ReferenceJointSplineFit import ReferenceJointFitTransform, joint_detrend


def noise_model(V, V_end, variance_floor):
    """The noise model of the fit that comes before a mask fill, ``(vbar, w2, amplitude)``.

    ``V`` is the noise variance of every channel and segment, and ``V_end`` (nfreq,) its values at the end of the unpadded block. 0
    means that there is no estimate. ``vbar`` is the lower median of the positive values in ``V_end``. The fit works with the
    variance ``Nhat = max(V, variance_floor * vbar)``, or ``Nhat = vbar`` where V = 0. The other two have the shape of V:

    - ``w2 = vbar/Nhat``, the weights of the fit, before the mask;
    - ``amplitude = sqrt(3 (2 Nhat - V))``. The noise n'' that is added to the fit's input is this times a random number in [-1, 1], so
      its variance is ``2 Nhat - V``.

    All are 0 if no channel has an estimate."""
    v = np.sort(V_end[V_end > 0])
    vbar = v[(len(v) - 1) // 2] if len(v) else 0.0
    if vbar == 0:
        return (vbar, np.zeros(V.shape), np.zeros(V.shape))
    nhat = np.where(V > 0, np.maximum(V, variance_floor * vbar), vbar)
    return (vbar, vbar / nhat, np.sqrt(3 * (2 * nhat - V)))


class ReferenceMaskFillingJointDetrender(ReferenceJointFitTransform):
    """Numpy reference for MaskFillingJointDetrender: one beam, float64, exact fits.

    **What it computes.** On the window (``nt_node`` samples of lookback, then the padded block), with d the
    intensity and M the RFI mask:

    1. The joint fit with weights M, and its residual ``r``.
    2. :meth:`estimate`: bonsai's running estimates of ``r``'s variance V and of the unmasked
       fraction W, one value per channel and 32-sample segment (:class:`ReferenceBonsaiMaskFillingKernel`).
    3. :func:`noise_model`: the floored variance ``Nhat = max(V, variance_floor * Vbar)``, with Vbar
       the median of V over channels, and from it the weights of the second fit and the variance of
       the noise it needs.
    4. The joint fit with weights M/Nhat, on ``r`` plus noise ``n''`` of variance ``2 Nhat -
       V``. At valid samples ``z = r - fit``; at masked ones ``z`` is noise ``n'`` of variance V. If V is
       the true variance, z has the covariance of unmasked, detrended noise, whatever the mask.
    5. ``x = W D_W^(f) D_W^(t) z``, where ``D_W^(t)`` subtracts the time fit alone and ``D_W^(f)``
       the frequency fit alone, both weighted by W (never by the mask). x on the padded block is the output.

    Both kinds of noise are made from one field u of random numbers.

    After a failed fit, the block's output is that of a fully masked block (z = n' everywhere), its mask is cleared and the next
    block gets no lookback. If the first fit failed, the estimator, too, sees a fully masked block.

    :meth:`~pirate_frb.chimefrb.ReferenceJointSplineFit.ReferenceJointFitTransform.apply` also returns ``V`` and ``W`` on the padded
    block, shape (nfreq, nt_padded/32), and ``floored``, the number of channels whose V is below the floor at the end of the unpadded block.

    **Persistent state**, besides the lookback: ``V`` and ``W``, the estimates on the lookback, shape (nfreq, nt_node/32); and ``state``
    (3, nfreq), rows V, D, W, the estimator's own state.
    """

    def __init__(self, nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals, var_weight, w_clamp, variance_floor, joint_fit=joint_detrend):
        """Create a ReferenceMaskFillingJointDetrender.

        ``var_weight`` and ``w_clamp`` are the estimator's rates per segment (BonsaiMaskFiller has the formulas from the timescales);
        ``variance_floor`` is in (0, 1]. The other arguments are those of the base class."""
        super().__init__(nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals, joint_fit)
        if not (0 < variance_floor <= 1):
            raise ValueError(f'ReferenceMaskFillingJointDetrender: expected 0 < variance_floor <= 1, got {variance_floor}')
        self.variance_floor = variance_floor
        # Only its running estimates are used: its fill, and so its seed, do not matter.
        self.estimator = ReferenceBonsaiMaskFillingKernel(nfreq, BLOCK, var_weight, w_clamp, 0.5, seed=0)

    def initial_pstate(self):
        look = np.zeros((self.nfreq, self.nseg_look))
        return dict(super().initial_pstate(), V=look, W=look, state=np.zeros((3, self.nfreq)))

    def estimate(self, w, pstate):
        """Bonsai's estimator over the unpadded block, for the data and the mask of the window ``w``.

        Returns (V, W, new_state), V and W per segment of the window: the lookback's from pstate, then the
        running values, then the final ones over the postpadding. A segment whose mean square
        overflows float32 counts as masked."""
        (h, U) = (self.nseg_look, self.nseg_unpadded)
        (V, W) = (np.empty((self.nfreq, self.nseg_window)) for _ in range(2))
        (V[:, :h], W[:, :h], state) = (pstate['V'], pstate['W'], pstate['state'])
        for s in range(h, h + U):
            t = slice(s*BLOCK, (s+1)*BLOCK)
            with np.errstate(over='ignore'):
                finite = np.isfinite((w.data[:, t]**2).sum(axis=1).astype(np.float32))
            good = w.mask[:, t] & finite[:, None]
            (_, state) = self.estimator.apply(state, w.data[:, t], good.astype(np.float64), beam_id=0, t0=0)
            (V[:, s], W[:, s]) = (state[0], state[2])
        (V[:, h+U:], W[:, h+U:]) = (state[0][:, None], state[2][:, None])
        return (V, W, state)

    def launch_fits(self, w, pstate):
        # Fit 1: weights 1. The residual replaces the data.
        w.fit()
        w.write()
        w.keep_data('r')

        (V, W, state) = (w.keep(name, x) for (name, x) in zip(('V', 'W', 'state'), self.estimate(w, pstate)))
        (vbar, w2, amplitude) = noise_model(V, state[0], self.variance_floor)
        vbar = w.keep('vbar', vbar)
        w2 = w.keep('w2', w2)

        # Fit 2, on the residual plus n''.
        w.fit(w2, amplitude)
        w.write(fill_variance=V)
        w.keep_data('z')

        # Fit 3: weights W, and no mask.
        w.use_all_samples()
        w.fit_sequential(W)
        w.write(scale=W)

        (h, look) = (self.nseg_look, slice(self.nseg_unpadded, self.nseg_unpadded + self.nseg_look))
        created = dict(V=V[:, h:], W=W[:, h:], floored=np.sum((state[0] > 0) & (state[0] < self.variance_floor * vbar)))
        return (created, dict(V=V[:, look], W=W[:, look], state=state))
