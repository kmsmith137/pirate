"""Numpy reference for CautiousDetrender, in float64, written for clarity rather than speed.

Also :func:`noise_model`, which chimefrb/ReferenceMaskFillingJointDetrender.py uses, too.
"""

import numpy as np

from .ReferenceJointSplineFit import ReferenceJointFitTransform, joint_detrend
from .reference_inlines import VBIN


def noise_model(V, V_end, variance_floor):
    """The noise model of the fit that comes before a mask fill, ``(vbar, w2, amplitude)``.

    ``V`` is the noise variance of every channel and vbin (32 samples in time), and ``V_end`` (nfreq,) its values at the end of the chunk. 0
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


class ReferenceCautiousDetrender(ReferenceJointFitTransform):
    """Defines the operation of :class:`CautiousDetrender`: one beam, float64, exact fits.

    The docstring of CautiousDetrender says what the steps are for. :meth:`launch_fits` shows them, with
    :func:`~pirate_frb.vibe_coded.ReferenceCautiousDetrender.noise_model` and :meth:`output_variance`.

    :meth:`~pirate_frb.vibe_coded.ReferenceJointSplineFit.ReferenceJointFitTransform.apply` takes ``V``, the noise variances, shape (nfreq,
    nt_padded/32), finite and >= 0, where 0 means no estimate yet. It also returns ``N_out``, shape (nfreq, nt_padded/32), and ``floored``, the
    number of channels whose V is below the floor at the end of the chunk.

    **Below the floor,** where V < Nhat, the variance of the scaled data is not ``N_out``. It is ``N_out V/Nhat`` at a masked
    sample, and ``N_out (V/Nhat + 2 P (1 - V/Nhat))`` at a good one. P is the leverage of the sample in the fit, between 0
    and 1: about (number of modes) / (number of samples) in ordinary data, and nearly 1 if only a few samples of the
    channel are good. See notes/tex_sections/detrending_projection.tex, Proposition R.

    **Persistent state**, besides the lookback. On the last ``nt_node`` samples of the chunk: ``V``; and ``scale``, the factor a of
    :meth:`output_variance`. The factor itself is kept, since Vbar, and so Nhat, changes from chunk to chunk, but a sample must be
    scaled by the same factor in both chunks whose window contains it. Per channel: ``averages``, shape (2, nfreq), the running averages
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
        self.kappa = 1 - np.exp(-VBIN * dt_sample / n_out_timescale)      # rate of the running averages, per vbin
        nu = hi - (np.arange(nfreq) + 0.5) * (hi - lo) / nfreq
        self.spectral_factor = (nu / np.sqrt(lo * hi))**(2 * spectral_index)

    def initial_pstate(self):
        look = np.zeros((self.nfreq, self.nvbin_look))
        return dict(super().initial_pstate(), V=look, scale=look, averages=np.zeros((2, self.nfreq)))

    def output_variance(self, mask, V, vbar, w2, pstate):
        """``N_out``, and the factor ``a = sqrt(N_out/Nhat)``, from the mask (nfreq, nt_window), V per vbin (32 samples) of the window, and the noise model.

        Returns ``(N_out, a, averages)``: ``N_out`` on the chunk and its postpadding; the factor a on the window; and the running averages
        at the end of the chunk. In the postpadding, ``N_out`` keeps its last value."""
        (h, U) = (self.nvbin_look, self.nvbin_unpadded)
        g = mask.reshape(self.nfreq, -1, VBIN).mean(axis=2) * (V > 0)
        inv_nhat = w2 / vbar if (vbar > 0) else np.zeros(V.shape)

        (fbar, hbar) = pstate['averages']
        N_out = np.empty((self.nfreq, self.nvbin_padded))
        for s in range(U):
            fbar = fbar + self.kappa * (g[:, h+s] - fbar)
            hbar = hbar + self.kappa * (g[:, h+s] * inv_nhat[:, h+s] - hbar)
            N_out[:, s] = fbar * hbar * self.spectral_factor
        N_out[:, U:] = N_out[:, U-1:U]

        a = np.concatenate([pstate['scale'], np.sqrt(N_out * inv_nhat[:, h:]) * (V[:, h:] > 0)], axis=1)
        return (N_out, a, np.stack([fbar, hbar]))

    def launch_fits(self, w, pstate, V):
        V = np.asarray(V, dtype=np.float64)
        if (V.shape != (self.nfreq, self.nvbin_padded)) or not (np.isfinite(V).all() and (V >= 0).all()):
            raise ValueError(f'ReferenceCautiousDetrender: expected finite V >= 0 of shape {(self.nfreq, self.nvbin_padded)}, got shape {V.shape}')
        V_end = V[:, self.nvbin_unpadded - 1]                      # at the end of the chunk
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

        look = slice(self.nvbin_unpadded, self.nvbin_unpadded + self.nvbin_look)
        created = dict(N_out=N_out, floored=np.sum((V_end > 0) & (V_end < self.variance_floor * vbar)))
        return (created, dict(V=V[:, look], scale=a[:, look], averages=averages))
