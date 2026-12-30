"""Numpy reference for WeightedJointDetrender, in float64.

The reference is written for clarity rather than speed. It is the oracle that the CUDA implementation is
tested against."""

import numpy as np

from .ReferenceJointDetrender import joint_detrend


BLOCK = 32       # samples per value of W


class ReferenceWeightedJointDetrender:
    """Numpy reference for WeightedJointDetrender: one beam, float64, exact fits.

    :meth:`apply` processes one block. It works on a window: ``nt_node`` samples before the block (the lookback), then the
    padded block. On this window, let d be the raw intensity, M the RFI mask (1 = good), W the weights, and ``X = M W``. Then the
    output is::

        x = X (d - fit)        (on the block)

    where ``fit`` is the sum of splines in time (for each channel) and in frequency (for each sample) that minimizes
    ``sum X (d - fit)^2``. The splines, and the rule for those that the good samples do not constrain, are those of
    :class:`ReferenceJointDetrender`. The normal equations of the fit say that ``sum_f phi(f) x[f,t] = 0`` at
    every sample t, for every frequency spline phi.

    W has one value for every channel and 32 samples of the window, lookback included.

    **Failed fits.** The fit here is exact and cannot fail, so the caller says whether to treat it as failed. Then the block counts as
    masked: x = 0, and the next block gets no lookback. (WeightedJointDetrender also clears the RFI mask.)

    **Persistent state.** A dict with the raw data of the lookback: ``d``, the intensity (0 where it is masked), and ``m`` (bool), the
    mask. The weights of the lookback are not part of it: they are given anew for each block.
    """

    def __init__(self, nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals):
        """The arguments are those of WeightedJointDetrender, without the beams and the mask's resolution."""
        if any((n % BLOCK) or (n < 0) for n in (nt_unpadded, nt_postpadding, nt_node)) or (nt_unpadded % nt_node) or (nt_postpadding % nt_node):
            raise ValueError(f'ReferenceWeightedJointDetrender: bad geometry: nt_unpadded={nt_unpadded}, nt_postpadding={nt_postpadding},'
                             f' nt_node={nt_node}')
        self.nfreq = nfreq
        self.nt_unpadded = nt_unpadded
        self.nt_padded = nt_unpadded + nt_postpadding
        self.nt_node = nt_node
        self.nfreq_intervals = nfreq_intervals
        self.nt_window = nt_node + self.nt_padded

    def initial_pstate(self):
        """The persistent state at the start of a stream: a lookback that is masked."""
        shape = (self.nfreq, self.nt_node)
        return dict(d=np.zeros(shape), m=np.zeros(shape, dtype=bool))

    def window(self, intensity, good, W, pstate):
        """d (0 where it is masked), M and X on the window. The arguments are those of :meth:`apply`."""
        (F, T) = (self.nfreq, self.nt_padded)
        W = np.asarray(W, dtype=np.float64)
        if (intensity.shape != (F, T)) or (W.shape != (F, self.nt_window // BLOCK)) or (good.dtype != bool) or (good.shape[1] != T):
            raise ValueError(f'ReferenceWeightedJointDetrender: bad argument: shapes {intensity.shape}, {good.shape}, {W.shape}')
        if not (np.isfinite(W).all() and (W >= 0).all()):
            raise ValueError('ReferenceWeightedJointDetrender: expected finite weights >= 0')
        m = np.repeat(good, F // good.shape[0], axis=0)
        d = np.where(m, np.asarray(intensity, dtype=np.float64), 0.0)
        (d, m) = (np.concatenate([pstate['d'], d], axis=1), np.concatenate([pstate['m'], m], axis=1))
        return (d, m, m * np.repeat(W, BLOCK, axis=1))

    def next_pstate(self, d, m, failed=False):
        """The state for the next block, from d and M on the window of this one: its last ``nt_node`` samples, without the postpadding.

        The mask is all False if the fit has failed."""
        look = slice(self.nt_unpadded, self.nt_unpadded + self.nt_node)
        return dict(d=d[:, look], m=m[:, look] & (not failed))

    def apply(self, intensity, good, W, pstate, failed=False):
        """One block of one beam.

        Parameters
        ----------
        intensity : numpy.ndarray
            The raw data, shape (nfreq, nt_padded). The values at masked samples, and where W = 0, are not used (NaN allowed).
        good : numpy.ndarray
            The RFI mask, unpacked: bool, shape (nfreq_rfi, nt_padded), where ``nfreq_rfi`` divides ``nfreq``.
        W : numpy.ndarray
            The weights, shape (nfreq, nt_window/32), finite and >= 0. They start ``nt_node`` samples before the block.
        pstate : dict
            From :meth:`initial_pstate` at the start of a stream, then what the previous call returned. Not modified.
        failed : bool
            Whether to treat the fit as failed.

        Returns
        -------
        (x, new_pstate) : (numpy.ndarray, dict)
            The output, shape (nfreq, nt_padded), and the state for the next block.
        """
        (d, m, X) = self.window(intensity, good, W, pstate)
        x = np.zeros(d.shape)
        if not failed:
            (residual, _) = joint_detrend(d, X, self.nt_node, self.nfreq_intervals)      # 0 where X = 0
            x = X * residual
        return (x[:, self.nt_node:], self.next_pstate(d, m, failed))
