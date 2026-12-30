"""Numpy reference for JointDetrender, in float64, written for clarity rather than speed.

It is the oracle that the CUDA implementation is tested against."""

from .ReferenceJointSplineFit import ReferenceJointFitTransform


class ReferenceJointDetrender(ReferenceJointFitTransform):
    """Numpy reference for JointDetrender: one beam, float64, exact fits.

    It works on a window: ``nt_node`` samples before the block (the lookback), then the padded block. On this window, let d be the raw
    intensity, M the RFI mask (1 = good), W the weights (1 for a JointDetrender without weights), and ``X = M W``. Then the output is::

        x = X (d - fit)        (on the block)

    where ``fit`` is the sum of splines in time (for each channel) and in frequency (for each sample) that minimizes ``sum X (d - fit)^2``.
    :func:`~pirate_frb.chimefrb.ReferenceJointSplineFit.joint_detrend` has the splines, and what happens to those that the good samples do
    not constrain. The normal equations of the fit say that ``sum_f phi(f) x[f,t] = 0`` at every sample t, for every frequency spline phi.

    After a failed fit, the block counts as masked: x = 0, the RFI mask is cleared, and the next block gets no lookback.

    :meth:`~pirate_frb.chimefrb.ReferenceJointSplineFit.ReferenceJointFitTransform.apply` processes a block. It takes ``W``, shape
    (nfreq, nt_window/32), finite and >= 0, or None for no weights. W starts ``nt_node`` samples before the block: the weights of the lookback are
    given anew for each block, and are not part of the persistent state.
    """

    def launch_fits(self, w, pstate, W=None):
        w.fit(W)
        w.write(scale=W)
        return ({}, {})
