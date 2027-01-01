"""Numpy reference for CautiousDetrender, in float64, written for clarity rather than speed.

Also :func:`noise_model`, which chimefrb/ReferenceMaskFillingJointDetrender.py uses, too.
"""

import numpy as np

from .ReferenceJointSplineFit import ReferenceJointFitTransform, joint_detrend
from .reference_inlines import VBIN


def noise_model(V, V_end, variance_floor, *, zero_V_is_masked):
    """The noise model of the fit that comes before a mask fill, ``(vbar, w2, amplitude)``.

    ``V`` is the noise variance of every channel and vbin (32 samples in time), and ``V_end`` (nfreq,) has one value for each channel, from the
    end of the chunk, or 0. ``vbar`` is the lower median of the positive values in ``V_end``. The fit works with the
    variance ``Nhat = max(V, variance_floor * vbar)``. The other two have the shape of V:

    - ``w2 = vbar/Nhat``, the weights of the fit, before the mask;
    - ``amplitude = sqrt(3 (2 Nhat - V))``. The noise n'' that is added to the fit's input is this times a random number in [-1, 1], so
      its variance is ``2 Nhat - V``.

    Where V = 0, both are 0 if ``zero_V_is_masked`` is true. Then all samples of the vbin count as masked. If it is false, then there is no estimate
    yet, but the data are used, with ``Nhat = vbar``. And all are 0 if there is no positive value in ``V_end``."""
    v = np.sort(V_end[V_end > 0])
    vbar = v[(len(v) - 1) // 2] if len(v) else 0.0
    if vbar == 0:
        return (vbar, np.zeros(V.shape), np.zeros(V.shape))
    nhat = np.where(V > 0, np.maximum(V, variance_floor * vbar), vbar)
    used = (V > 0) | (not zero_V_is_masked)
    return (vbar, used * vbar / nhat, used * np.sqrt(3 * (2 * nhat - V)))


def last_positive(V):
    """The last positive value in every row of a 2-d array, or 0 if there is none."""
    last = V.shape[1] - 1 - np.argmax(V[:, ::-1] > 0, axis=1)
    return V[np.arange(len(V)), last]


class ReferenceCautiousDetrender(ReferenceJointFitTransform):
    """Defines the operation of :class:`CautiousDetrender`: one beam, float64, exact fits.

    The docstring of CautiousDetrender says what the steps are for. :meth:`launch_fits` shows them, with
    :func:`~pirate_frb.vibe_coded.ReferenceCautiousDetrender.noise_model` and :meth:`output_variance`.

    :meth:`~pirate_frb.vibe_coded.ReferenceJointSplineFit.ReferenceJointFitTransform.apply` takes ``V``, the noise variances, shape (nfreq,
    (nt_node + nt_padded)/32), finite and >= 0. V = 0 means that all samples of the vbin count as masked. V starts ``nt_node`` samples before
    the chunk, but this part is not used. ``apply`` also returns ``N_out``, shape (nfreq, nt_padded/32), and ``floored``, the
    number of channels whose last V > 0 in the chunk is below the floor.

    **Below the floor,** where 0 < V < Nhat, the variance of the scaled data is not ``N_out``. It is ``N_out V/Nhat`` at a masked
    sample, and ``N_out (V/Nhat + 2 P (1 - V/Nhat))`` at a good one. P is the leverage of the sample in the fit, between 0
    and 1: about (number of modes) / (number of samples) in ordinary data, and nearly 1 if only a few samples of the
    channel are good. See notes/tex_sections/detrending_projection.tex, Proposition R.

    **Persistent state**, besides the lookback. On the last ``nt_node`` samples of the chunk: ``V``; and ``scale``, the factor a of
    :meth:`output_variance`. Both are kept, since a sample must get the same factor and the same noise in both chunks whose window
    contains it. (Vbar, and so Nhat, changes from chunk to chunk, and the argument ``V`` has new estimates for the lookback.) Per
    channel: ``averages``, shape (2, nfreq), the running averages ``fbar`` and ``hbar``.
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
        """``N_out``, and the factor a, from the mask (nfreq, nt_window), V per vbin (32 samples) of the window, and the noise model.

        Returns ``(N_out, a, fill_variance, averages)``: ``N_out`` on the chunk and its postpadding; on the window, the factor and the variance
        of the noise at masked samples, before it is multiplied by the factor; and the running averages at the end of the
        chunk. In the postpadding, ``N_out`` keeps its last value.

        A vbin is used if its weight w2 is > 0. Then ``a = sqrt(N_out/Nhat)``, and the noise has variance V. In other vbins, all samples are masked, so V
        is not needed: ``a = sqrt(N_out)``, and the noise has variance 1."""
        (h, U) = (self.nvbin_look, self.nvbin_unpadded)
        used = (w2 > 0)                                        # also false in the postpadding, if V = 0 in the whole chunk
        g = mask.reshape(self.nfreq, -1, VBIN).mean(axis=2) * used
        inv_nhat = w2 / vbar if (vbar > 0) else np.zeros(V.shape)

        (fbar, hbar) = pstate['averages']
        N_out = np.empty((self.nfreq, self.nvbin_padded))
        for s in range(U):
            fbar = fbar + self.kappa * (g[:, h+s] - fbar)
            hbar = hbar + self.kappa * (g[:, h+s] * inv_nhat[:, h+s] - hbar)
            N_out[:, s] = fbar * hbar * self.spectral_factor
        N_out[:, U:] = N_out[:, U-1:U]

        a = np.concatenate([pstate['scale'], np.sqrt(np.where(used[:, h:], N_out * inv_nhat[:, h:], N_out))], axis=1)
        used = np.concatenate([V[:, :h] > 0, used[:, h:]], axis=1)          # on the lookback, the noise of the chunk before
        return (N_out, a, np.where(used, V, 1.0), np.stack([fbar, hbar]))

    def launch_fits(self, w, pstate, V):
        V = np.asarray(V, dtype=np.float64)
        if (V.shape != (self.nfreq, self.nvbin_window)) or not (np.isfinite(V).all() and (V >= 0).all()):
            raise ValueError(f'ReferenceCautiousDetrender: expected finite V >= 0 of shape {(self.nfreq, self.nvbin_window)}, got shape {V.shape}')
        (h, U) = (self.nvbin_look, self.nvbin_unpadded)
        V = np.concatenate([pstate['V'], V[:, h:]], axis=1)        # on the lookback, the values of the chunk before

        # The fit to the raw data (plus noise).
        last_V = last_positive(V[:, h:h+U])
        (vbar, w2, amplitude) = noise_model(V, last_V, self.variance_floor, zero_V_is_masked=True)
        vbar = w.keep('vbar', vbar)
        w2 = w.keep('w2', w2)
        w.fit(w2, amplitude)

        # The mask fill, times the factor a.
        (N_out, a, fill_variance, averages) = self.output_variance(w.mask, V, vbar, w2, pstate)
        a = w.keep('scale', a)
        w.write(scale=a, fill_variance=fill_variance)
        w.keep_data('scaled')

        # The final detrend: weights 1, and all samples, dead channels included. It may not depend on the RFI mask.
        w.use_all_samples()
        w.fit_sequential()
        w.write()

        created = dict(N_out=N_out, floored=np.sum((last_V > 0) & (last_V < self.variance_floor * vbar)))
        return (created, dict(V=V[:, U:U+h], scale=a[:, U:U+h], averages=averages))
