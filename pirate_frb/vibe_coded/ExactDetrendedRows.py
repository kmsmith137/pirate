"""class ExactDetrendedRows: the variance of single outputs of the dedisperser, with a detrender, exactly.

For tests only: it is what DetrendedVarianceMap is compared with, and too slow for a whole map.
Notation and formulas: notes/tex_sections/cautious_variance_map.tex, section "The exact variance,
averaged over the chunk".
"""

import numpy as np
import scipy.fft
import scipy.sparse

from .DetrendedResponse import lag_function


class ExactDetrendedRows:
    """Single rows A_F of the variance map with a detrender (or without one), without approximation.

    If the detrender's input is independent noise with variance v_F in channel F, then the variance
    of an output is sum_F A_F v_F, averaged over the position of the output in the detrender's chunk.
    See DetrendedResponse for the operator, and for how an output is specified: ``(gamma, n, delta, p)``.
    Each method returns all kernels p at once, as an array of shape (nprofiles[gamma], nfreq).

    At CHIME's size, one call takes 10 to 150 ms, depending on the DM.
    """

    def __init__(self, response):
        """'response' is a DetrendedResponse."""
        self.response = response
        self._phi_bar = response.w @ response.phi_hat    # (ntree, nsplines): the splines on the tree-freq axis
        self._a_tilde = [response.a_tilde(gamma) for gamma in range(len(response.nprofiles))]


    def rows(self, gamma, n, delta):
        """The rows A_F with the detrender."""
        (own, cross, fit) = self.terms(gamma, n, delta)
        return (own - 2*cross + fit) / 2.0**self.response.c[n]


    def free_rows(self, gamma, n, delta):
        """The rows A_F without the detrender: those of VarianceMap(coarse=False)."""
        lags = self._lags(gamma, n, delta)
        return self._own_term(n, lags, self.response.A[:self.response.nprofiles[gamma]]) / 2.0**self.response.c[n]


    def terms(self, gamma, n, delta):
        """The three terms (T_own, T_cross, T_fit) of the row: A_F = 2^(-c_n) (T_own - 2 T_cross + T_fit).

        The first two are 0 outside the subband. T_fit is not: it is the noise that the frequency
        fit carries from all channels into the subband.
        """

        r = self.response
        lags = self._lags(gamma, n, delta)
        band = slice(r.flo[n], r.fhi[n])
        own = self._own_term(n, lags, self._a_tilde[gamma])

        # The response of the output to spline k, as a function of lag: eta[lag, k].
        nf = len(lags)
        eta = scipy.sparse.csr_matrix((np.ones(nf), (lags, np.arange(nf))), shape=(delta+1, nf)) @ self._phi_bar[band]

        (cross, fit) = (np.zeros_like(own), np.zeros_like(own))
        for (p, zeta) in enumerate(self._convolve(self._a_tilde[gamma], eta)):
            cross[p] = np.sum(r.phi_hat * (r.w[band].T @ zeta[lags]), axis=1)
            fit[p] = np.sum((r.phi_hat @ (eta.T @ zeta)) * r.phi_hat, axis=1)

        return (own, cross, fit)


    def _lags(self, gamma, n, delta):
        """Error-check the arguments, and return the lag of each tree-freq channel of the subband."""

        r = self.response
        if not (0 <= gamma < len(r.nprofiles)) or not (0 <= n < len(r.c)) or not (0 <= delta < (1 << r.c[n])):
            raise RuntimeError(f'ExactDetrendedRows: (gamma, n, delta) = {(gamma, n, delta)} is out of range')
        return lag_function(int(r.c[n]), np.arange(1 << r.c[n]), int(delta))


    def _own_term(self, n, lags, acf):
        """For each kernel and channel F, the sum of w_fF w_f'F acf_p(lag_f - lag_f') over f, f' in the subband."""

        r = self.response
        (f1, f2, F, ww) = r.pairs
        in_band = (f1 >= r.flo[n]) & (f1 < r.fhi[n]) & (f2 >= r.flo[n]) & (f2 < r.fhi[n])
        (f1, f2, F, ww) = (x[in_band] for x in r.pairs)

        dlag = np.abs(lags[f1 - r.flo[n]] - lags[f2 - r.flo[n]])
        keep = dlag < acf.shape[1]    # acf_p is 0 beyond
        weight = scipy.sparse.csr_matrix((ww[keep], (F[keep], dlag[keep])), shape=(r.nfreq, acf.shape[1]))
        return (weight @ acf.T).T


    @staticmethod
    def _convolve(acf, x):
        """Yields the convolution of each row of 'acf' with the columns of x.

        For each row acf_p of 'acf' (an even function, at lags 0, 1, ...), this is its convolution with the
        columns of x, at the times 0 <= t < len(x)."""

        nt = len(x)
        nlag = min(nt, acf.shape[1])
        nfft = scipy.fft.next_fast_len(nt + nlag, real=True)
        xf = scipy.fft.rfft(x, nfft, axis=0)
        for a in acf:
            kernel = np.zeros(nfft)
            kernel[:nlag] = a[:nlag]
            kernel[nfft-nlag+1:] = a[nlag-1:0:-1]
            yield scipy.fft.irfft(xf * scipy.fft.rfft(kernel)[:, None], nfft, axis=0)[:nt]
