"""Numpy reference for JointDetrender, in float64, written for clarity rather than speed."""

from .ReferenceJointSplineFit import ReferenceJointFitTransform


class ReferenceJointDetrender(ReferenceJointFitTransform):
    """Defines the operation of :class:`JointDetrender`: one beam, float64, exact fits.

    With d the raw intensity, M the RFI mask (1 = good), W the weights (1 without weights), and ``X = M W``, the output is::

        x = X (d - fit)        (on the chunk and its postpadding)

    where ``fit`` is the sum of splines that minimizes ``sum X (d - fit)^2`` over the window. So ``sum_f phi(f) x[f,t] = 0`` at every
    sample t, for every frequency spline phi.

    :meth:`~pirate_frb.vibe_coded.ReferenceJointSplineFit.ReferenceJointFitTransform.apply` takes ``W``, shape (nfreq, nt_window/32), or None. It starts
    ``nt_node`` samples before the chunk: the weights of the lookback are given anew for each chunk, and are not part of the persistent state.
    """

    def launch_fits(self, w, pstate, W=None):
        w.fit(W)
        w.write(scale=W)
        return ({}, {})
