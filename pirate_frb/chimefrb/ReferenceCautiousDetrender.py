"""Numpy reference for CautiousDetrender, in float64, written for clarity rather than speed.

It is the oracle that the CUDA implementation is tested against.
"""

import numpy as np

from .ReferenceBonsaiMaskFillingKernel import BLOCK
from .ReferenceJointDetrender import joint_detrend, one_pass_detrend
from .ReferenceMaskFillingJointDetrender import ReferenceMaskFillingJointDetrender, per_sample


class ReferenceCautiousDetrender:
    """Numpy reference for CautiousDetrender: one beam, float64, exact fits.

    The input is raw intensity, an RFI mask, and the noise variance V of every channel, estimated by an earlier
    transform. The output x is ready for dedispersion: the baseline is subtracted, masked samples are filled
    with simulated noise, and every channel is scaled to a variance ``N_out`` that is chosen here, and that
    changes slowly in time. The last step is a detrender with equal weights in all channels and no mask. It is
    the same linear operation in every block, so the variance of the dedispersed data can be predicted from
    ``N_out`` alone. Theory: notes/detrending.tex, "Introduction" and "Mask filling".

    **Steps.** The arrays cover a window: ``nt_node`` samples before the block (the lookback, kept from the
    previous block), then the padded block. V and ``N_out`` have one value per channel and segment of 32 samples.

    1. :meth:`noise_model`: ``Nhat = max(V, mask_fill_variance_floor * Vbar)``, where Vbar is the median of V over
       channels at the end of the block. Where V = 0 (no estimate yet), ``Nhat = Vbar``.
    2. :meth:`fill`: a joint spline fit to the raw data with weights mask/Nhat, and the mask fill. The result z has
       no baseline, and variance V at every sample, masked or not.
    3. :meth:`output_variance`: ``N_out``, from the mask and Nhat, and the factor ``a = sqrt(N_out/Nhat)``, or 0 where V = 0.
    4. ``scaled = a * z``.
    5. :meth:`final_detrend`: the time fit, then the frequency fit, with weights 1 at every sample. A dead
       channel, which is 0 at this point, counts like any other. (If the fit left it out, the operation would
       depend on the mask.)

    :meth:`apply` runs them on one block, and a caller makes a chain by passing on the state that it returns.
    The steps can also be called on their own. :meth:`fill` and :meth:`final_detrend` are linear in the data and the
    random numbers, and take any number of leading axes there.

    **The choice of N_out.** Let g be the unmasked fraction of a segment, or 0 if V = 0 there. Two running averages per
    channel, ``fbar`` of g and ``hbar`` of g/Nhat, have the time constant ``n_out_timescale``. Then::

        N_out = fbar * hbar * (nu / nu_mid)^(2 * spectral_index)

    with nu the center frequency of the channel, and ``nu_mid`` the geometric mean of the band's edges. If a
    fraction f of the data is unmasked all the time, this is f^2/V, the variance after weighting with f/V. A
    channel that gets masked fades out, and one that comes back fades in.

    **Failed fits.** The fit here is exact and cannot fail, so the caller says whether to treat it as failed. Then the
    block counts as fully masked: z is simulated noise, g = 0, the RFI mask is cleared, and the next block gets no
    lookback. In a block with a NaN or infinity at an unmasked sample, the caller must do this.

    **Below the floor,** where V < Nhat, the variance of the scaled data is not ``N_out``. It is ``N_out V/Nhat`` at a masked
    sample, and ``N_out (V/Nhat + 2 P (1 - V/Nhat))`` at an unmasked one. P is the leverage of the sample in the fit, between 0
    and 1: about (number of modes) / (number of samples) in ordinary data, and nearly 1 if only a few samples of the
    channel are unmasked. So the variance is usually smaller than ``N_out``, and never more than twice as large. (With V in
    place of Nhat in the factor a, there would be no such limit.) See notes/detrending.tex, "A regularized noise model",
    Proposition R.

    **Persistent state.** A dict. On the last ``nt_node`` samples of the unpadded block: ``d``, the raw intensity; ``m`` (bool), the
    mask; ``V``; and ``scale``, the factor a. The factor itself is kept, since Vbar, and so Nhat, changes from block to block, but a
    sample must be scaled by the same factor in both blocks whose window contains it. Per channel: ``fbar`` and ``hbar``.
    """

    def __init__(self, nfreq, nt_unpadded, nt_postpadding, dt_sample, nt_node, nfreq_intervals, n_out_timescale,
                 mask_fill_variance_floor, spectral_index, freq_range, joint_fit=joint_detrend):
        """The geometry is :class:`ReferenceJointDetrender`'s, with every length a multiple of 32.

        ``dt_sample`` and ``n_out_timescale`` are in seconds. ``freq_range`` is the band (lowest, highest) in MHz, divided into
        ``nfreq`` equal channels, and channel 0 is the one with the HIGHEST frequency. ``joint_fit`` as in
        :class:`ReferenceMaskFillingJointDetrender`."""
        # The mask fill is the same operation as in ReferenceMaskFillingJointDetrender, which also checks the geometry
        # and the floor. Its variance estimator is not used, so the two rates that it needs do not matter.
        self.filler = f = ReferenceMaskFillingJointDetrender(nfreq, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals, 0.1, 0.1,
                                                             mask_fill_variance_floor, joint_fit)
        (self.nfreq, self.nt_node, self.nfreq_intervals) = (f.nfreq, f.nt_node, f.nfreq_intervals)
        (self.nt_unpadded, self.nt_padded, self.nt_window) = (f.nt_unpadded, f.nt_padded, f.nt_window)

        if not (dt_sample > 0 and 0 < n_out_timescale < np.inf):
            raise ValueError(f'ReferenceCautiousDetrender: expected positive times, got {dt_sample=}, {n_out_timescale=}')
        (lo, hi) = freq_range
        if not (0 < lo < hi) or not np.isfinite(spectral_index):
            raise ValueError(f'ReferenceCautiousDetrender: bad {freq_range=} or {spectral_index=}')

        self.kappa = 1 - np.exp(-BLOCK * dt_sample / n_out_timescale)      # rate of the running averages, per segment
        nu = hi - (np.arange(self.nfreq) + 0.5) * (hi - lo) / self.nfreq
        self.spectral_factor = (nu / np.sqrt(lo * hi))**(2 * spectral_index)

    def initial_pstate(self):
        """The persistent state at the start of a stream: all zeros."""
        (F, h) = (self.nfreq, self.nt_node)
        return dict(d=np.zeros((F, h)), m=np.zeros((F, h), dtype=bool), V=np.zeros((F, h//BLOCK)), scale=np.zeros((F, h//BLOCK)),
                    fbar=np.zeros(F), hbar=np.zeros(F))

    def uniform(self, seed, beam_id, t0):
        """The field of random numbers u on a block's window.

        The block is the one whose first sample is ``t0``
        (:meth:`ReferenceMaskFillingJointDetrender.uniform`)."""
        return self.filler.uniform(seed, beam_id, t0)

    # ---- The steps. Arrays on the window: shape (nfreq, nt_window), or per segment (nfreq, nt_window/32).

    def window(self, intensity, good, V, pstate):
        """The window's data (0 where masked), mask (bool) and V, from the lookback and the arguments of :meth:`apply`."""
        V = np.asarray(V, dtype=np.float64)
        if V.shape != (self.nfreq, self.nt_padded // BLOCK) or not (np.isfinite(V).all() and (V >= 0).all()):
            raise ValueError(f'ReferenceCautiousDetrender: expected finite V >= 0 of shape {(self.nfreq, self.nt_padded // BLOCK)}')
        (d, m) = self.filler.window(intensity, good, pstate)
        return (d, m, np.concatenate([pstate['V'], V], axis=1))

    def noise_model(self, V):
        """The noise model of the fit, ``(vbar, w, var2)``.

        Returns Vbar, the weights ``Vbar/Nhat`` of the fit (before the mask), and the variance ``2 Nhat -
        V`` of the noise that is added to its input. All are 0 if no channel has an estimate."""
        end = (self.nt_node + self.nt_unpadded) // BLOCK - 1
        return self.filler.noise_model(V, V[None, :, end])

    def fill(self, d, m, V, w, var2, u, failed=False):
        """The joint fit and the mask fill: z. (:meth:`ReferenceMaskFillingJointDetrender.fill`, but on the raw data.)"""
        return self.filler.fill(np.zeros_like(d) if failed else d, m, w, var2, V, u, failed)

    def output_variance(self, m, V, vbar, w, pstate, failed=False):
        """The output variance and the scale factor, ``(N_out, a, fbar, hbar)``.

        Returns ``N_out`` on the padded block; the factor a on the window; and the running averages at the
        end of the unpadded block. In the postpadding, ``N_out`` keeps its last value."""
        (h, U) = (self.nt_node // BLOCK, self.nt_unpadded // BLOCK)
        g = m.reshape(self.nfreq, -1, BLOCK).mean(axis=2) * (V > 0) * (not failed)
        inv_nhat = w / vbar if (vbar > 0) else np.zeros(V.shape)

        (fbar, hbar) = (pstate['fbar'], pstate['hbar'])
        N_out = np.empty((self.nfreq, self.nt_padded // BLOCK))
        for s in range(U):
            fbar = fbar + self.kappa * (g[:, h+s] - fbar)
            hbar = hbar + self.kappa * (g[:, h+s] * inv_nhat[:, h+s] - hbar)
            N_out[:, s] = fbar * hbar * self.spectral_factor
        N_out[:, U:] = N_out[:, U-1:U]

        a = np.concatenate([pstate['scale'], np.sqrt(N_out * inv_nhat[:, h:]) * (V[:, h:] > 0)], axis=1)
        return (N_out, a, fbar, hbar)

    def final_detrend(self, scaled):
        """The time fit, then the frequency fit, with weights 1 on the whole window. The result covers the padded block."""
        ones = np.ones((self.nfreq, self.nt_window))
        return one_pass_detrend(scaled, ones, self.nt_node, self.nfreq_intervals)[..., self.nt_node:]

    # ---- One block.

    def apply(self, intensity, good, V, pstate, u, failed=False):
        """One block of one beam.

        Parameters
        ----------
        intensity : numpy.ndarray
            Shape (nfreq, nt_padded). Its values at masked samples are not used (NaN allowed).
        good : numpy.ndarray
            The RFI mask, unpacked: bool, shape (nfreq_rfi, nt_padded), where ``nfreq_rfi`` divides ``nfreq``.
        V : numpy.ndarray
            The noise variances, shape (nfreq, nt_padded/32), finite and >= 0. 0 means no estimate yet.
        pstate : dict
            From :meth:`initial_pstate` at the start of a stream, then what the previous call returned. Not modified.
        u : numpy.ndarray
            Random numbers with the uniform distribution on [-1, 1], shape (nfreq, nt_window), for example from
            :meth:`uniform`. A lookback sample must get the same number as in the previous block.
        failed : bool
            Whether to treat the fit as failed.

        Returns
        -------
        dict
            ``x``, the output, shape (nfreq, nt_padded); ``N_out``, shape (nfreq, nt_padded/32); ``scaled``, the data before
            the final detrend, shape (nfreq, nt_window); ``good``, the RFI mask, all False after a failure; ``pstate``, the
            new state.
        """
        (d, m, V) = self.window(intensity, good, V, pstate)
        (vbar, w, var2) = self.noise_model(V)
        z = self.fill(d, m, V, w, var2, u, failed)
        (N_out, a, fbar, hbar) = self.output_variance(m, V, vbar, w, pstate, failed)
        scaled = per_sample(a) * z

        (h, U) = (self.nt_node, self.nt_unpadded)
        look = slice(U, U + h)                               # the next lookback, in samples and in segments of the window
        seg = slice(U // BLOCK, (U + h) // BLOCK)
        new_pstate = dict(d=d[:, look], m=m[:, look] & (not failed), V=V[:, seg], scale=a[:, seg], fbar=fbar, hbar=hbar)
        return dict(x=self.final_detrend(scaled), N_out=N_out, scaled=scaled, good=good & (not failed), pstate=new_pstate)
