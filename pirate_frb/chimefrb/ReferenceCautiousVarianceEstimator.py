"""Numpy reference for CautiousVarianceEstimator, in float64.

The estimator is a joint spline fit, and bonsai's running variance of what it leaves. The reference
is written for clarity rather than speed. It is the oracle that the CUDA implementation is tested
against."""

import numpy as np

from .ReferenceBonsaiMaskFillingKernel import BLOCK, ReferenceBonsaiMaskFillingKernel
from .ReferenceJointDetrender import ReferenceJointDetrender, joint_detrend


class ReferenceCautiousVarianceEstimator:
    """Numpy reference for CautiousVarianceEstimator: one beam, float64, an exact fit.

    :meth:`apply` processes one block, in three steps:

    1. The fit of :class:`ReferenceJointDetrender`, with weight 1 at good samples.
    2. :meth:`squares`: for every channel and 32-sample segment of the unpadded block, the sum of squares of the
       fit's residual over the good samples, and their number.
    3. :meth:`running_variance`: these sums, times ``variance_correction``, go into the running mean V of
       :class:`ReferenceBonsaiMaskFillingKernel`.

    The fit is exact and can't fail, so the caller says whether to treat it as failed. Then the block counts as masked in
    step 3, and the next block gets no lookback.

    **Persistent state.** ``pstate`` is a dict: ``look``, the lookback, is the ``pstate`` of
    :class:`ReferenceJointDetrender`, and ``state``, shape (2, nfreq), has the running mean V and its denominator D.
    """

    def __init__(self, nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals, var_weight, variance_correction,
                 joint_fit=joint_detrend):
        """The geometry is :class:`ReferenceJointDetrender`'s, with every length a multiple of 32.

        ``var_weight`` is the running mean's rate per segment (BonsaiMaskFiller has the formula).
        ``joint_fit`` computes the fit: :func:`joint_detrend`, or :func:`joint_detrend_cg` for
        windows too large for it."""
        self.jd = ReferenceJointDetrender(nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals)
        if any(n % BLOCK for n in (nt_unpadded, nt_postpadding, nt_node)):
            raise ValueError(f'ReferenceCautiousVarianceEstimator: expected multiples of {BLOCK}, got nt_unpadded={nt_unpadded},'
                             f' nt_postpadding={nt_postpadding}, nt_node={nt_node}')
        (self.nfreq, self.nseg, self.nseg_padded) = (self.jd.nfreq, self.jd.nt_unpadded // BLOCK, self.jd.nt_padded // BLOCK)
        self.variance_correction = float(variance_correction)
        self.joint_fit = joint_fit
        # Called for one segment at a time, and only for its running variance. The other arguments don't matter.
        self.estimator = ReferenceBonsaiMaskFillingKernel(self.nfreq, BLOCK, var_weight, w_clamp=1.0, w_cutoff=0.5, seed=0)

    def initial_pstate(self):
        """The persistent state at the start of a stream: "no history"."""
        return dict(look=self.jd.initial_pstate(), state=np.zeros((2, self.nfreq)))

    def squares(self, r, x):
        """Step 2: the sum of squares of the residual, and the number of good samples, per segment.

        Returns (sums, ngood), both of shape (nfreq, nt_unpadded/32), from the residual r (0 at masked
        samples) and the mask x (1 at good samples, 0 at masked ones) on the fit's window, shape
        (nfreq, nt_window)."""
        block = slice(self.jd.nt_node, self.jd.nt_node + self.jd.nt_unpadded)
        per_segment = lambda y: y[:, block].reshape(self.nfreq, self.nseg, BLOCK).sum(axis=2)
        return (per_segment(r**2), per_segment(x))

    def running_variance(self, sums, ngood, state, failed=False):
        """Step 3: bonsai's running variance, per segment.

        Returns (V, new_state): V has shape (nfreq, nt_padded/32), with the last value of the unpadded part
        repeated in the postpadding. A segment whose corrected sum overflows float32 counts as
        masked."""
        with np.errstate(over='ignore'):
            s = self.variance_correction * np.asarray(sums, dtype=np.float64)
            ok = np.isfinite(s.astype(np.float32)) & (not failed)
        V = np.empty((self.nfreq, self.nseg_padded))
        vdw = np.stack([*np.asarray(state, dtype=np.float64), np.zeros(self.nfreq)])       # rows V, D, W
        for i in range(self.nseg):
            # A segment in which every good sample has the segment's mean square. (The positions don't matter.)
            n = np.where(ok[:, i], ngood[:, i], 0.0)
            w = (np.arange(BLOCK) < n[:, None]).astype(np.float64)
            x = np.sqrt(np.where(n > 0, s[:, i], 0.0) / np.maximum(n, 1.0))
            (_, vdw) = self.estimator.apply(vdw, x[:, None] * w, w, beam_id=0, t0=0)
            V[:, i] = vdw[0]
        V[:, self.nseg:] = vdw[0][:, None]
        return (V, vdw[:2])

    def apply(self, intensity, good, pstate, failed=False):
        """One block of one beam.

        Parameters
        ----------
        intensity : numpy.ndarray
            Shape (nfreq, nt_padded). Its values at masked samples are not used (NaN allowed).
        good : numpy.ndarray
            The RFI mask, unpacked: bool, shape (nfreq_rfi, nt_padded).
        pstate : dict
            From :meth:`initial_pstate` at the start of a stream, then what the previous call returned. Not modified.
        failed : bool
            Whether to treat the fit as failed.

        Returns
        -------
        (V, new_pstate) : tuple
            The global ``V`` of the class, shape (nfreq, nt_padded/32), and the state for the next block.
        """
        (d, x) = self.jd.window(intensity, good, pstate['look'])
        (r, _) = self.joint_fit(d, x, self.jd.nt_node, self.jd.nfreq_intervals)
        (V, state) = self.running_variance(*self.squares(r, x), pstate['state'], failed)
        return (V, dict(look=self.next_look(d, x, failed), state=state))

    def next_look(self, d, x, failed=False):
        """The lookback of the next block, from the window's data and mask.

        It has samples nt_unpadded - nt_node to nt_unpadded - 1 of the block. All zeros (no history) after a
        failure."""
        t = slice(self.jd.nt_unpadded, self.jd.nt_unpadded + self.jd.nt_node)      # the same, as samples of the window
        look = np.stack([d[:, t], x[:, t]])
        return np.zeros_like(look) if failed else look
