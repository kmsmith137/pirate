"""Numpy reference for CautiousDetrender, in float64, written for clarity rather than speed.

It is the oracle that the CUDA implementation is tested against.
"""

import numpy as np

from .ReferenceBonsaiMaskFillingKernel import BLOCK
from .ReferenceJointSplineFit import ReferenceJointFitTransform, joint_detrend
from .ReferenceMaskFillingJointDetrender import noise_model


class ReferenceCautiousDetrender(ReferenceJointFitTransform):
    """Numpy reference for CautiousDetrender: one beam, float64, exact fits.

    The input is raw intensity, an RFI mask, and the noise variance V of every channel, estimated by an earlier
    transform. The output x is ready for dedispersion: the baseline is subtracted, masked samples are filled
    with simulated noise, and every channel is scaled to a variance ``N_out`` that is chosen here, and that
    changes slowly in time. The last step is a detrender with equal weights in all channels and no mask. It is
    the same linear operation in every block, so the variance of the dedispersed data can be predicted from
    ``N_out`` alone. Theory: notes/detrending.tex, "Introduction" and "Mask filling".

    **Steps.** The arrays cover a window: ``nt_node`` samples before the block (the lookback, kept from the
    previous block), then the padded block. V and ``N_out`` have one value per channel and segment of 32 samples.

    1. :func:`~pirate_frb.chimefrb.ReferenceMaskFillingJointDetrender.noise_model`: ``Nhat = max(V, mask_fill_variance_floor * Vbar)``, where Vbar is the median of V over
       channels at the end of the block. Where V = 0 (no estimate yet), ``Nhat = Vbar``.
    2. A joint spline fit to the raw data with weights mask/Nhat, and the mask fill. The result z has
       no baseline, and variance V at every sample, masked or not.
    3. :meth:`output_variance`: ``N_out``, from the mask and Nhat, and the factor ``a = sqrt(N_out/Nhat)``, or 0 where V = 0.
    4. ``scaled = a * z``.
    5. The final detrend: the time fit, then the frequency fit, with weights 1 at every sample. A dead
       channel, which is 0 at this point, counts like any other. (If the fit left it out, the operation would
       depend on the mask.)

    :meth:`~pirate_frb.chimefrb.ReferenceJointSplineFit.ReferenceJointFitTransform.apply` runs them on one block. It takes ``V``, the noise
    variances, shape (nfreq, nt_padded/32), finite and >= 0, where 0 means no estimate yet. It also returns ``N_out``, shape (nfreq,
    nt_padded/32), and ``floored``, the number of channels whose V is below the floor at the end of the unpadded block.

    **The choice of N_out.** Let g be the unmasked fraction of a segment, or 0 if V = 0 there. Two running averages per
    channel, ``fbar`` of g and ``hbar`` of g/Nhat, have the time constant ``n_out_timescale``. Then::

        N_out = fbar * hbar * (nu / nu_mid)^(2 * spectral_index)

    with nu the center frequency of the channel, and ``nu_mid`` the geometric mean of the band's edges. If a
    fraction f of the data is unmasked all the time, this is f^2/V, the variance after weighting with f/V. A
    channel that gets masked fades out, and one that comes back fades in.

    **After a failed fit,** the block counts as fully masked: z is simulated noise, g = 0, the RFI mask is cleared, and the next block
    gets no lookback.

    **Below the floor,** where V < Nhat, the variance of the scaled data is not ``N_out``. It is ``N_out V/Nhat`` at a masked
    sample, and ``N_out (V/Nhat + 2 P (1 - V/Nhat))`` at an unmasked one. P is the leverage of the sample in the fit, between 0
    and 1: about (number of modes) / (number of samples) in ordinary data, and nearly 1 if only a few samples of the
    channel are unmasked. So the variance is usually smaller than ``N_out``, and never more than twice as large. (With V in
    place of Nhat in the factor a, there would be no such limit.) See notes/detrending.tex, "A regularized noise model",
    Proposition R.

    **Persistent state**, besides the lookback. On the last ``nt_node`` samples of the unpadded block: ``V``; and ``scale``, the factor a. The
    factor itself is kept, since Vbar, and so Nhat, changes from block to block, but a sample must be scaled by the same factor in both
    blocks whose window contains it. Per channel: ``averages``, shape (2, nfreq), the running averages
    ``fbar`` and ``hbar``.
    """

    def __init__(self, nfreq, nt_unpadded, nt_postpadding, dt_sample, nt_node, nfreq_intervals, n_out_timescale,
                 mask_fill_variance_floor, spectral_index, freq_range, joint_fit=joint_detrend):
        """``dt_sample`` and ``n_out_timescale`` are in seconds. ``freq_range`` is the band (lowest, highest) in MHz, divided into
        ``nfreq`` equal channels, and channel 0 is the one with the HIGHEST frequency. The geometry and ``joint_fit`` are those of the base class."""
        super().__init__(nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals, joint_fit)
        (lo, hi) = freq_range
        if not (dt_sample > 0 and 0 < n_out_timescale < np.inf and 0 < mask_fill_variance_floor <= 1 and 0 < lo < hi and np.isfinite(spectral_index)):
            raise ValueError(f'ReferenceCautiousDetrender: bad argument: {dt_sample=}, {n_out_timescale=}, {mask_fill_variance_floor=}, {freq_range=}, {spectral_index=}')

        self.variance_floor = mask_fill_variance_floor
        self.kappa = 1 - np.exp(-BLOCK * dt_sample / n_out_timescale)      # rate of the running averages, per segment
        nu = hi - (np.arange(nfreq) + 0.5) * (hi - lo) / nfreq
        self.spectral_factor = (nu / np.sqrt(lo * hi))**(2 * spectral_index)

    def initial_pstate(self):
        look = np.zeros((self.nfreq, self.nseg_look))
        return dict(super().initial_pstate(), V=look, scale=look, averages=np.zeros((2, self.nfreq)))

    def output_variance(self, mask, V, vbar, w2, pstate):
        """Step 3, from the mask (nfreq, nt_window), V per segment of the window, and the noise model.

        Returns ``(N_out, a, averages)``: ``N_out`` on the padded block; the factor a on the window; and the running averages at the
        end of the unpadded block. In the postpadding, ``N_out`` keeps its last value."""
        (h, U) = (self.nseg_look, self.nseg_unpadded)
        g = mask.reshape(self.nfreq, -1, BLOCK).mean(axis=2) * (V > 0)
        inv_nhat = w2 / vbar if (vbar > 0) else np.zeros(V.shape)

        (fbar, hbar) = pstate['averages']
        N_out = np.empty((self.nfreq, self.nseg_padded))
        for s in range(U):
            fbar = fbar + self.kappa * (g[:, h+s] - fbar)
            hbar = hbar + self.kappa * (g[:, h+s] * inv_nhat[:, h+s] - hbar)
            N_out[:, s] = fbar * hbar * self.spectral_factor
        N_out[:, U:] = N_out[:, U-1:U]

        a = np.concatenate([pstate['scale'], np.sqrt(N_out * inv_nhat[:, h:]) * (V[:, h:] > 0)], axis=1)
        return (N_out, a, np.stack([fbar, hbar]))

    def launch_fits(self, w, pstate, V):
        V = np.asarray(V, dtype=np.float64)
        if (V.shape != (self.nfreq, self.nseg_padded)) or not (np.isfinite(V).all() and (V >= 0).all()):
            raise ValueError(f'ReferenceCautiousDetrender: expected finite V >= 0 of shape {(self.nfreq, self.nseg_padded)}, got shape {V.shape}')
        V_end = V[:, self.nseg_unpadded - 1]                       # at the end of the unpadded block
        V = np.concatenate([pstate['V'], V], axis=1)               # now on the window

        # The fit to the raw data (plus noise).
        (vbar, w2, amplitude) = noise_model(V, V_end, self.variance_floor)
        vbar = w.keep('vbar', vbar)
        w2 = w.keep('w2', w2)
        w.fit(w2, amplitude)

        # The mask fill, times the factor a.
        (N_out, a, averages) = self.output_variance(w.mask, V, vbar, w2, pstate)
        a = w.keep('scale', a)
        w.write(scale=a, fill_variance=V)
        w.keep_data('scaled')

        # The final detrend: weights 1, and all samples, dead channels included. It may not depend on the RFI mask.
        w.use_all_samples()
        w.fit_sequential()
        w.write()

        look = slice(self.nseg_unpadded, self.nseg_unpadded + self.nseg_look)
        created = dict(N_out=N_out, floored=np.sum((V_end > 0) & (V_end < self.variance_floor * vbar)))
        return (created, dict(V=V[:, look], scale=a[:, look], averages=averages))
