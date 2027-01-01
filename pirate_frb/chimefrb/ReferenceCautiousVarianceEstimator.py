"""Numpy reference for CautiousVarianceEstimator, in float64, written for clarity rather than speed."""

import numpy as np

from .ReferenceBonsaiMaskFillingKernel import ReferenceBonsaiMaskFillingKernel
from ..vibe_coded.ReferenceJointSplineFit import ReferenceJointFitTransform, joint_detrend
from ..vibe_coded.reference_inlines import VBIN


class ReferenceCautiousVarianceEstimator(ReferenceJointFitTransform):
    """Defines the operation of :class:`CautiousVarianceEstimator`: one beam, float64, an exact fit.

    :meth:`launch_fits` and :meth:`running_variance` show the steps.

    :meth:`~pirate_frb.vibe_coded.ReferenceJointSplineFit.ReferenceJointFitTransform.apply` returns ``V``, shape (nfreq, nt_padded/32).

    **Persistent state**, besides the lookback: ``state``, shape (2, nfreq), the running mean V and its denominator D.
    """

    def __init__(self, nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals, var_weight, variance_correction, joint_fit=joint_detrend):
        """``var_weight`` is the running mean's rate per vbin of 32 samples (BonsaiMaskFiller has the formula). The other arguments are those of the
        base class."""
        super().__init__(nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals, joint_fit)
        self.variance_correction = variance_correction
        # Called for one vbin at a time, and only for its running variance. The other arguments don't matter.
        self.estimator = ReferenceBonsaiMaskFillingKernel(nfreq, VBIN, var_weight, w_clamp=1.0, w_cutoff=0.5, seed=0)

    def initial_pstate(self):
        return dict(super().initial_pstate(), state=np.zeros((2, self.nfreq)))

    def running_variance(self, squares, ngood, state):
        """The running mean V, from the sums of squares and the numbers of good samples, both of shape (nfreq, nt_unpadded/32).

        Returns (V, new_state): V has shape (nfreq, nt_padded/32), with the last value of the chunk
        repeated in the postpadding. In each channel, a vbin whose corrected sum overflows float32
        counts as masked."""
        with np.errstate(over='ignore'):
            s = self.variance_correction * squares
            ok = np.isfinite(s.astype(np.float32))
        V = np.empty((self.nfreq, self.nvbin_padded))
        vdw = np.stack([*state, np.zeros(self.nfreq)])       # rows V, D, W
        for i in range(self.nvbin_unpadded):
            # A vbin in which every good sample has the vbin's mean square. (The positions don't matter.)
            n = np.where(ok[:, i], ngood[:, i], 0)
            w = (np.arange(VBIN) < n[:, None]).astype(np.float64)
            x = np.sqrt(np.where(n > 0, s[:, i], 0.0) / np.maximum(n, 1))
            (_, vdw) = self.estimator.apply(vdw, x[:, None] * w, w, beam_id=0, t0=0)
            V[:, i] = vdw[0]
        V[:, self.nvbin_unpadded:] = vdw[0][:, None]
        return (V, vdw[:2])

    def launch_fits(self, w, pstate):
        w.fit()
        squares = w.keep('squares', w.sum_squares())
        ngood = w.per_vbin(w.mask).sum(axis=-1)
        (V, state) = self.running_variance(squares, ngood, pstate['state'])
        return (dict(V=V), dict(state=state))
