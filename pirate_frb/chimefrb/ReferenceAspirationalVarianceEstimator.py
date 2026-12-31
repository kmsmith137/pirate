"""Numpy reference for AspirationalVarianceEstimator, in float64.

The reference is written for clarity rather than speed. It is the oracle that the CUDA implementation is
tested against."""

import numpy as np

VBIN = 32                    # samples per vbin
NFREQ_PER_GROUP = 64         # channels that share a local median


def lower_median(x):
    """The median of the positive values in a 1-d array, or 0 if there are none.

    It is one of the values: the lower of the two in the middle, if their number is even."""
    x = np.sort(x[x > 0])
    return x[(len(x) - 1) // 2] if (len(x) > 0) else 0.0


class ReferenceAspirationalVarianceEstimator:
    """Numpy reference for AspirationalVarianceEstimator: one beam, float64.

    :meth:`apply` processes one chunk, in four steps. A *vbin* is 32 samples in time. Below, i and j are vbins of the
    same channel.

    1. :meth:`powers`. From the n good samples of each channel and vbin, ``S = sum (I - mean)^2`` and ``nu = n - 1``. If n is 0 or
       1, then S = nu = 0. So S/nu is an estimate of the variance, with relative error ``sqrt(2/nu)``.
    2. :meth:`line`. V at vbin i is from the vbins j with ``|j-i| <= line_halfwidth``. With ``z = max_drift * (time from i to
       j)``, let::

           G0 = sum nu      G1 = sum nu z     G2 = sum nu z^2     Y0 = sum S     Y1 = sum S z
           E = sum nu exp(|z|)                det = G0 G2 - G1^2

       The least-squares line through the values S/nu, with weights nu, has the value ``b = (G2 Y0 - G1 Y1) / det`` at i, and
       its relative error is ``sigma = sqrt(2 G2 / det)``, if the noise is Gaussian. If the variance changes by at
       most a factor ``exp(|z|)`` between i and j, then it can't be lower than ``Y0/E`` at i. So::

           V = max(b, Y0/E) * exp(sigma^2)

       The last factor is for the search. Its weights are 1/V, and V has an error, so the noise of its output is not exactly
       what V predicts. For short pulses the prediction is right without a factor, for long ones with ``1 + 2 sigma^2``. This is
       halfway. V is 0 (not usable) if vbin i has nu = 0, if sigma >= ``max_sigma``, and if ``det <= 1e-5 G0 G2`` (then i is
       the only vbin with data).
    3. :meth:`medians`. For each vbin, the :func:`lower_median` of V over the band, and over ``nfreq_local`` channels around
       the center of each group of 64 channels (fewer at the edges of the band).
    4. :meth:`weights`. ``W = (f/f_mid)^alpha / V``. But W = 0 if V = 0, or V < ``min_V_local`` * (local median), or
       V < ``min_V_band`` * (median of the band). ``f_mid`` is the geometric mean of the band's edges.

    ``line_halfwidth`` is ``0.4/max_drift`` seconds, rounded to vbins, and ``nfreq_local`` is 25 MHz, but at least 64 channels.

    **Persistent state.** ``pstate`` is an array of shape (2, nfreq, nvbin_saved): S and nu of the last vbins before the
    chunk. All zeros at the start of a stream.
    """

    def __init__(self, nfreq, nt_unpadded, nt_postpadding, dt_sample, nt_lookback, max_drift, max_sigma, min_V_local,
                 min_V_band, alpha, freq_range):
        """The arguments are those of AspirationalVarianceEstimator."""
        if any(n % VBIN for n in (nt_unpadded, nt_postpadding, nt_lookback)) or (nfreq % NFREQ_PER_GROUP):
            raise ValueError(f'ReferenceAspirationalVarianceEstimator: bad geometry: nfreq={nfreq}, nt_unpadded={nt_unpadded},'
                             f' nt_postpadding={nt_postpadding}, nt_lookback={nt_lookback}')
        (lo, hi) = freq_range
        self.nfreq = nfreq
        self.nvbin_unpadded = nt_unpadded // VBIN                   # lengths in vbins
        self.nvbin_padded = (nt_unpadded + nt_postpadding) // VBIN
        self.nlook = nt_lookback // VBIN
        self.dz = max_drift * VBIN * dt_sample
        self.line_halfwidth = round(0.4 / self.dz)
        self.nvbin_saved = self.nlook + self.line_halfwidth
        self.nfreq_local = max(round(25.0 / ((hi - lo) / nfreq)), NFREQ_PER_GROUP)
        (self.max_sigma, self.min_V_local, self.min_V_band) = (max_sigma, min_V_local, min_V_band)
        freqs = hi - (np.arange(nfreq) + 0.5) * (hi - lo) / nfreq   # channel 0 has the highest frequency
        self.spectral_factor = (freqs / np.sqrt(lo * hi))**alpha

    def initial_pstate(self):
        """The persistent state at the start of a stream: "no history"."""
        return np.zeros((2, self.nfreq, self.nvbin_saved))

    def powers(self, intensity, good):
        """Step 1: returns S and nu, shape (nfreq, nt/32).

        ``intensity`` has shape (nfreq, nt), and ``good`` (bool) has shape (nfreq_coarse, nt). In each
        channel, a vbin with a NaN or infinity at a good sample counts as masked."""
        good = np.repeat(good, self.nfreq // len(good), axis=0).reshape(self.nfreq, -1, VBIN)
        x = np.where(good, intensity.reshape(good.shape), 0.0).astype(np.float64)
        n = good.sum(axis=2)
        with np.errstate(invalid='ignore'):                          # NaN and infinity
            mean = x.sum(axis=2) / np.maximum(n, 1)
            S = (np.where(good, x - mean[:, :, None], 0.0)**2).sum(axis=2)
        ok = (n > 1) & np.isfinite(S)
        return (np.where(ok, S, 0.0), np.where(ok, n - 1.0, 0.0))

    def line(self, S, nu):
        """Step 2: returns (V, sigma, limited, amplification).

        The input arrays start ``line_halfwidth`` vbins before the output arrays. ``sigma`` is infinite where the line can't be
        computed. The last two are for tests: ``limited`` (bool) says where V is the lowest possible value ``Y0/E`` and not the
        line, and ``amplification`` is, roughly, how much larger the relative rounding error of V is than those of the sums."""
        nout = S.shape[1] - self.line_halfwidth
        V = np.zeros((self.nfreq, nout))
        sigma = np.full((self.nfreq, nout), np.inf)
        limited = np.zeros((self.nfreq, nout), dtype=bool)
        amplification = np.zeros((self.nfreq, nout))

        for iout in range(nout):
            i = iout + self.line_halfwidth
            j = np.arange(i - self.line_halfwidth, min(i + self.line_halfwidth + 1, S.shape[1]))
            z = (j - i) * self.dz
            (Sj, nuj) = (S[:, j], nu[:, j])
            (G0, G1, G2) = (nuj.sum(axis=1), nuj @ z, nuj @ z**2)
            (Y0, Y1) = (Sj.sum(axis=1), Sj @ z)
            E = nuj @ np.exp(np.abs(z))
            det = G0*G2 - G1**2

            ok = (nu[:, i] > 0) & (det > 1.0e-5 * G0 * G2)
            det1 = np.where(ok, det, 1.0)
            b = (G2*Y0 - G1*Y1) / det1
            sigma2 = 2.0 * G2 / det1
            sigma[ok, iout] = np.sqrt(sigma2[ok])
            ok = ok & (sigma[:, iout] < self.max_sigma)
            lowest = Y0 / np.where(ok, E, 1.0)
            v = np.maximum(b, lowest) * np.exp(np.where(ok, sigma2, 0.0))
            V[:, iout] = np.where(ok, v, 0.0)
            limited[:, iout] = ok & (v > 0) & (b < lowest)
            v1 = np.where(ok & (v > 0), v, np.inf)
            amplification[:, iout] = np.where(ok, G0*G2/det1 + (G2*Y0 + np.abs(G1*Y1)) / det1 / v1, 0.0)

        return (V, sigma, limited, amplification)

    def medians(self, V):
        """Step 3: returns the local medians, shape (nfreq/64, nt), and the band's, shape (nt,)."""
        nt = V.shape[1]
        local = np.zeros((self.nfreq // NFREQ_PER_GROUP, nt))
        for g in range(len(local)):
            f0 = g * NFREQ_PER_GROUP + NFREQ_PER_GROUP//2 - self.nfreq_local//2
            local[g] = [lower_median(V[max(f0, 0):(f0 + self.nfreq_local), i]) for i in range(nt)]
        return (local, np.array([lower_median(V[:, i]) for i in range(nt)]))

    def weights(self, V, local, band):
        """Step 4: returns W, from V and the medians."""
        local = np.repeat(local, NFREQ_PER_GROUP, axis=0)
        ok = (V > 0) & (V >= self.min_V_local * local) & (V >= self.min_V_band * band)
        return np.where(ok, self.spectral_factor[:, None] / np.where(ok, V, 1.0), 0.0)

    def apply(self, intensity, good, pstate):
        """One chunk of one beam.

        Parameters
        ----------
        intensity : numpy.ndarray
            Shape (nfreq, nt_padded). Its values at masked samples are not used (NaN allowed).
        good : numpy.ndarray
            The RFI mask, unpacked: bool, shape (nfreq_coarse, nt_padded).
        pstate : numpy.ndarray
            From :meth:`initial_pstate` at the start of a stream, then what the previous call returned. Not modified.

        Returns
        -------
        (V, W, new_pstate) : tuple
            The globals of the class, shape (nfreq, (nt_lookback + nt_padded)/32), and the state for the next chunk.
        """
        chunk = np.stack(self.powers(intensity, good))
        (S, nu) = np.concatenate([pstate, chunk], axis=2)
        V = self.line(S, nu)[0]
        W = self.weights(V, *self.medians(V))
        return (V, W, chunk[:, :, (self.nvbin_unpadded - self.nvbin_saved):self.nvbin_unpadded].copy())
