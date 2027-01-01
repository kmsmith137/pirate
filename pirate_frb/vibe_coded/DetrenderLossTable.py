"""class DetrenderLossTable: how much noise a weighted detrender removes from each output of the dedisperser.

DetrendedVarianceMap.py answers this question for a detrender with equal weights in all channels, which is a fixed
operator. Here the weights W_F of the detrender's fit can be different in each channel, and can change from chunk to
chunk. The answer depends on the weights, so it can't be computed in advance. This file splits it into a table that
depends on the config only, and a small amount of work for each set of weights.

THE FORMULA. The detrender computes x = W * (z - baseline). The baseline is a sum of smooth splines in time and in
frequency (the same as in DetrendedResponse.py), fitted to z with the weights W_F. If z is independent noise, let v_F be
the variance of W_F z_F, i.e. the variance of x if nothing were subtracted. Then an output of the dedisperser has the
variance (averaged over the position of the output in the detrender's chunk)

  y  =  sum_F Xi_FF v_F  -  sum_FF' Xi_FF' [ 2 (v phi)_F G^-1 (W phi)_F'  -  (W phi)_F G^-1 B G^-1 (W phi)_F' ]

  phi_F     the frequency splines, a vector for each channel
  G, B      sum_F W_F phi_F phi_F^T,  sum_F v_F phi_F phi_F^T:  small matrices
  Xi_FF'    overlap of the output's responses to the channels F and F', after the time fit. It does not depend on
            the noise or on the weights. See notes/tex_sections/cautious_variance_map.tex, Eq. (lr_xi), here with the factor 2^(-k_n).

The first sum is what the time fit leaves, and the second is what the frequency fit takes away.

THE TABLE. Xi has (number of channels)^2 elements for every output. But the detrender's effect on a channel depends
smoothly on the time when the pulse crosses it. So Xi is replaced by its projection on 144 triangular functions of the
delay, H_Fk, with the dual functions H_dual = H (H^T H)^-1:

  S_kk'  =  sum_FF' H_dual_Fk Xi_FF' H_dual_F'k'       for the frequency fit
  K_k    =  sum_F H_dual_Fk Xi_FF                      for the time fit
  K0_k   =  the same as K_k, without any fit

These are stored for a grid of delays ("nodes") in every subband, and for all peak-finding kernels. The result is
q = (variance with the detrender) / (variance without), which is interpolated between the nodes.

The derivation is in notes/tex_sections/aspirational_snrmap_weights.tex, in the subsection about q.
"""

import copy
from types import SimpleNamespace

import numpy as np
import scipy.fft
import scipy.sparse

from .DetrendedResponse import DetrendedResponse, lag_function


# The triangular functions: the band is cut into segments of equal delay, and each segment into _NINTERVALS equal
# intervals. A linear combination of the functions is linear in each interval, and continuous inside a segment, but it can
# jump from one segment to the next. All subbands consist of whole segments, so noise that ends at the edge of the subband
# can be represented.
_NSEGMENTS = 16
_NINTERVALS = 8

# In max_over_cells(), q is evaluated at the ends of this many equal intervals of each DM cell.
_NSTEPS_PER_CELL = 4

# Added to the diagonal of G, relative to its trace. It only matters if some of the frequency splines are not
# constrained by any channel with W > 0.
_RIDGE = 1.0e-9

# A subband has no noise if the variance of an output, without the detrender, is less than this times the largest one of the tree.
_MIN_FREE_VARIANCE = 1.0e-7

# correction_factors() makes no correction where q is smaller than this.
_MIN_Q_CORRECTED = 1.0e-4


def _fft_length(acf, delta):
    """A transform length for lags up to 'delta', and autocorrelations acf[p,lag]. See _kernel_spectra().

    It is long enough that no lag difference (at most delta) is confused with another one where the autocorrelation is nonzero. It is a power
    of 2, because each new length costs several milliseconds (for cuFFT's plan), more than the longer transform."""

    nfft = 64
    while nfft < delta + min(delta, acf.shape[1]):
        nfft *= 2
    return nfft


def _kernel_spectra(acf, nfft):
    """The Fourier transforms of the autocorrelations acf[p,lag], where lag = 0, 1, ..., shape (nprofiles, nfft//2 + 1).

    The normalization is such that sum_tt' x_t acf_p(t-t') y_t' = sum_k spectrum[p,k] Re(X_k^* Y_k), where X, Y = rfft(x), rfft(y)."""

    nlag = min(nfft//2 + 1, acf.shape[1])
    kernel = np.zeros((len(acf), nfft))
    kernel[:, :nlag] = acf[:, :nlag]
    kernel[:, nfft-nlag+1:] = acf[:, nlag-1:0:-1]
    out = scipy.fft.rfft(kernel, axis=1).real / nfft
    out[:, 1:nfft//2] *= 2                                           # frequencies that also stand for their negatives
    return out


class DetrenderLossTable:
    """The share q of the output noise that survives a detrender, for any weights of the detrender's fit.

    The detrender subtracts smooth splines in time and in frequency, fitted with a weight ``W_F`` in each channel,
    and multiplies by ``W_F``. The dedisperser comes next. For each of its outputs, q is the variance of the output,
    divided by the variance that it would have if the splines were not subtracted::

        t = DetrenderLossTable(config, nt_node=512, nfreq_intervals=6, nt_unpadded=4096, nt_postpadding=1024)
        state = t.noise_state(W, v)               # W and v have shape (nfreq, nstates)
        q = t.surviving_share(gamma, state)       # at the delay nodes: (nnodes[gamma], nprofiles[gamma], nstates)
        q = t.max_over_cells(itree, q, 16)        # largest value in each cell of 16 trial DMs: (ncells, N, P, nstates)

        # Optional, for a better accuracy with noise similar to (W0, v0):
        c = t.correction_factors(W0, v0)          # W0 and v0 have shape (nfreq,)
        q = t.surviving_share(gamma, state, c[gamma])

    Here ``v_F`` is the noise variance of channel F after the multiplication by ``W_F``, but before the fit is
    subtracted. ``nstates`` is the number of different cases to be computed at once. The first method is for all trees,
    and the other two are for one tree, where ``gamma`` is its ``primary_tree_index``. A tree with early triggers has the
    same outputs as the tree without them (in fewer subbands), so there is one table per gamma.

    ``W`` and ``v`` are constant in time, and there is no mask. If the weight or the mask changes within the detrender's
    chunk, use the mean of (mask * weight), and the mean of the variance.

    The arrays of the class are numpy arrays in host memory, and the arguments must be too. To work on the GPU, use
    :meth:`to_cupy`.

    **Accuracy** at CHIME's size, for the noise of 16 real beams, with weights that are proportional to the inverse of the
    noise variance: compared with the exact q at the delay nodes, 1/sqrt(q) is between 2% too low and 0.5% too high in
    90% of the cases, and between 7% too low and 2% too high in all cases. If large parts of the band have no
    noise, it can be 25% too low, but not more than 4% too high. With the correction factors of one beam, the errors for that beam are 0
    at the delay nodes.

    Attributes (read-only). ``[gamma]`` means a list with one element per primary tree:

    - ``response`` -- the DetrendedResponse, i.e. the splines and the dedisperser.
    - ``H`` (nfreq, nfunc) -- the triangular functions, a scipy.sparse matrix. Each row has the sum 1.
      ``nfunc`` is 144.
    - ``H_dual`` (nfreq, nfunc) -- the dual functions, float64.
    - ``node_subband[gamma]``, ``node_delay[gamma]`` (nnodes,) -- the delay nodes, i.e. the outputs for which there is a
      table: subband, in the numbering of the tree without early triggers, and delay across this subband, in samples of
      the tree. Sorted by subband, then by delay.
    - ``S[gamma]`` (nnodes, nprofiles, nfunc*(nfunc+1)/2) -- float32. Pairs k <= k' in the order of
      ``np.triu_indices()``. The elements with k < k' are multiplied by 2, so that a sum over all k, k' is a sum over
      the stored elements. At CHIME's size, 0.56 GB for gamma=0, and 0.06 GB for the others together.
    - ``K[gamma]``, ``K0[gamma]`` (nnodes, nprofiles, nfunc) -- float32.
    - ``unresolved[gamma]`` (nnodes, nprofiles) -- float32, see surviving_share().
    """

    def __init__(self, config, *, nt_node, nfreq_intervals, nt_unpadded, nt_postpadding, input_freq_descending=False):
        """Compute the table. This takes a few seconds at CHIME's size, on the current GPU.

        Parameters
        ----------
        config : DedispersionConfig
            With ``toplevel_tree_rank >= 4``.
        nt_node, nfreq_intervals, nt_unpadded, nt_postpadding : int
            The geometry of the detrender, see DetrendedResponse.
        input_freq_descending : bool
            Whether channel F=0 is the highest frequency, otherwise the lowest. This is the order of ``W`` and ``v``.
        """

        self.response = r = DetrendedResponse(config, nt_node=nt_node, nfreq_intervals=nfreq_intervals, nt_unpadded=nt_unpadded,
                                              nt_postpadding=nt_postpadding, input_freq_descending=input_freq_descending)

        if r.ntree % _NSEGMENTS:
            raise RuntimeError(f'DetrenderLossTable: toplevel_tree_rank={r.rank}, expected >= 4')
        assert np.all(r.c >= 2)      # always true, see DedispersionConfig.validate(). Then each subband has at least two delay nodes.

        self._xp = np
        self._interp = {}
        self._init_functions()

        self._trees = r.plan.trees                                   # plan.trees builds a new list on each access
        self.node_subband, self.node_delay, self.S, self.K, self.K0 = [], [], [], [], []
        for gamma in range(len(r.nprofiles)):
            self._compute_table(gamma)

        # The share of the variance that S does not contain, if all channels have the same noise.
        flat = np.ones((r.nfreq, 1))
        (m, L) = ((x @ flat).astype(np.float32) for x in (self._HT, self._HH))      # not float64, which would copy S
        self.unresolved = []
        for (S, K) in zip(self.S, self.K):
            total = K @ m
            self.unresolved.append(np.clip(1 - (S @ L) / total, 0, 1)[:, :, 0].astype(np.float32))


    def to_cupy(self, gammas=None):
        """A copy of this object with its arrays on the current GPU. Its arguments and results are cupy arrays.

        'gammas' is a list of the primary trees for which it can be used. The default is all of them."""

        import cupy
        import cupyx.scipy.sparse

        out = copy.copy(self)
        out._xp = cupy
        out._interp = {}
        out._phi = cupy.asarray(self._phi)
        out._i, out._j = cupy.asarray(self._i), cupy.asarray(self._j)
        for name in ['_HT', '_HH']:
            setattr(out, name, cupyx.scipy.sparse.csr_matrix(getattr(self, name)))
        for name in ['S', 'K', 'K0', 'unresolved']:
            setattr(out, name, [cupy.asarray(x) if ((gammas is None) or (gamma in gammas)) else None
                                for (gamma, x) in enumerate(getattr(self, name))])
        return out


    # ---------------- constructor ----------------


    def _init_functions(self):
        """The triangular functions, and what noise_state() needs."""

        r = self.response
        width = r.ntree // _NSEGMENTS
        w = r.w.tocoo()

        def sum_over_segments(x):
            return scipy.sparse.csr_matrix((x, (w.col, w.row // width)), shape=(r.nfreq, _NSEGMENTS)).toarray()

        # share[F,s] is the part of channel F that is in segment s. There, the triangular functions are taken at its center.
        share = sum_over_segments(w.data)
        center = sum_over_segments(w.data * (w.row + 0.5))
        (F, s) = np.nonzero(share)
        share = share[F, s]
        x = np.clip((center[F, s] / share / width - s) * _NINTERVALS, 0, _NINTERVALS)
        i = np.minimum(x.astype(np.int64), _NINTERVALS - 1)
        k = s * (_NINTERVALS + 1) + i
        nfunc = _NSEGMENTS * (_NINTERVALS + 1)
        values = np.concatenate([share * (1 - (x-i)), share * (x-i)])
        self.H = scipy.sparse.csr_matrix((values, (np.tile(F, 2), np.concatenate([k, k+1]))), shape=(r.nfreq, nfunc))

        # With few channels, H^T H is singular, and the pseudo-inverse is needed.
        H = self.H.toarray()
        self.H_dual = H @ np.linalg.pinv(H.T @ H, hermitian=True, rcond=1.0e-6)

        # HH[ij,F] = H_Fi H_Fj, for the pairs i <= j.
        (self._i, self._j) = np.triu_indices(nfunc)
        H = self.H.tocsc()
        self._HT = self.H.T.tocsr()
        self._HH = H[:, self._i].multiply(H[:, self._j]).T.tocsr()
        self._phi = r.phi_hat


    def _delay_nodes(self, gamma, n):
        """The nodes of subband n: delays across the subband, in samples of the tree."""

        # First in terms of the delay over the full band. The detrender's effect changes fast at low DM.
        ntree = self.response.ntree
        if gamma == 0:
            nodes = [np.arange(0, 16, 2), np.arange(16, 64, 4), np.arange(64, 256, 16), [ntree-1]]
            if ntree > 256:
                nodes.append(np.geomspace(256, ntree-1, 1 + int(np.ceil(25/7 * np.log2(ntree/256)))))
        else:
            nodes = [np.linspace(ntree//2, ntree-1, 3)]              # the tree has only the upper half of the delays
        nodes = np.round(np.concatenate(nodes)).astype(np.int64)
        return np.unique(nodes[nodes < ntree] >> (self.response.rank - self.response.c[n]))


    def _compute_table(self, gamma):
        """Appends the arrays of one gamma to node_subband, node_delay, S, K, K0."""

        import cupy as cp

        r = self.response
        nodes = [self._delay_nodes(gamma, n) for n in range(len(r.c))]
        self.node_subband.append(np.repeat(np.arange(len(r.c)), [len(d) for d in nodes]))
        self.node_delay.append(np.concatenate(nodes))

        nfunc = self.H.shape[1]
        shape = (len(self.node_delay[gamma]), r.nprofiles[gamma])
        S = np.zeros(shape + (len(self._i),), dtype=np.float32)
        (K, K0) = (np.zeros(shape + (nfunc,), dtype=np.float32) for _ in range(2))

        # The autocorrelation of each kernel with the time fit (as in Xi), and without. The latter is shorter.
        acf = r.a_tilde(gamma)
        A = np.zeros_like(acf)
        nlag = min(r.A.shape[1], acf.shape[1])
        A[:, :nlag] = r.A[:len(A), :nlag]

        H_dual = cp.asarray(self.H_dual)
        H_tree = cp.asarray(r.w @ self.H_dual)                       # (ntree, nfunc): the dual functions on the tree-freq axis
        (i, j) = (cp.asarray(self._i), cp.asarray(self._j))
        multiplicity = cp.where(i == j, 1, 2).astype(cp.float32)
        spectra = {}
        start = 0

        for (n, delays) in enumerate(nodes):
            here = slice(start, start + len(delays))
            start += len(delays)
            norm = 0.5**r.c[n]
            lags = np.array([lag_function(int(r.c[n]), np.arange(1 << r.c[n]), int(delta)) for delta in delays])
            lags = cp.asarray(lags, dtype=cp.int32)                  # (number of nodes, tree-freq channel in the subband)

            S_n = cp.empty((len(delays),) + S.shape[1:], dtype=cp.float32)
            for (inode, delta) in enumerate(delays):
                overlaps = self._overlaps(acf, spectra, lags[inode], int(delta), H_tree[r.flo[n]:r.fhi[n]])
                S_n[inode] = norm * multiplicity * overlaps[:, i, j]
            S[here] = S_n.get()

            # Xi_FF is a sum over pairs of tree-freq channels in the channel F. All pairs with the same lag difference are
            # added up first.
            (f1, f2, F, ww) = r.pairs
            in_band = (f1 >= r.flo[n]) & (f1 < r.fhi[n]) & (f2 >= r.flo[n]) & (f2 < r.fhi[n])
            (f1, f2, F, ww) = (cp.asarray(x[in_band]) for x in (f1, f2, F, ww))
            dlag = cp.abs(lags[:, f1 - r.flo[n]] - lags[:, f2 - r.flo[n]])
            shape = (len(delays), int(dlag.max()) + 1, r.nfreq)
            bins = (cp.arange(shape[0])[:, None] * shape[1] + dlag) * shape[2] + F
            weight = cp.bincount(bins.ravel(), cp.tile(ww, shape[0]), minlength=int(np.prod(shape))).reshape(shape)
            weight = norm * (weight @ H_dual).get()                  # (number of nodes, lag difference, k)

            nlag = min(shape[1], acf.shape[1])                       # both autocorrelations are 0 beyond
            K[here] = acf[:, :nlag] @ weight[:, :nlag]
            K0[here] = A[:, :nlag] @ weight[:, :nlag]

        self.S.append(S)
        self.K.append(K)
        self.K0.append(K0)


    @staticmethod
    def _overlaps(acf, spectra, lags, delta, H_tree):
        """sum_ff' H_tree[f,k] H_tree[f',k'] acf_p(lags[f] - lags[f']), as a cupy array of shape (nprofiles, nfunc, nfunc).

        The lags are between 0 and delta. 'acf' is a numpy array, 'lags' and 'H_tree' are cupy arrays. 'spectra' is a dict
        that keeps the Fourier transforms of 'acf' for the next call."""

        import cupy as cp
        import cupyx

        # The sum is computed in Fourier space. Short transforms are done in double precision, since at low DM the detrender removes
        # almost everything.
        nfft = _fft_length(acf, delta)
        dtype = cp.float64 if (nfft <= 1024) else cp.float32
        if nfft not in spectra:
            spectra[nfft] = cp.asarray(np.tile(_kernel_spectra(acf, nfft), 2), dtype=dtype)

        eta = cp.zeros((delta + 1, H_tree.shape[1]))
        cupyx.scatter_add(eta, lags, H_tree)
        eta = cp.fft.rfft(eta.astype(dtype), nfft, axis=0)
        eta = cp.concatenate([eta.real, eta.imag])
        return cp.stack([eta.T @ (x[:, None] * eta) for x in spectra[nfft]])


    # ---------------- evaluation ----------------


    def noise_state(self, W, v):
        """Everything that surviving_share() needs to know about the noise and the weights.

        Parameters
        ----------
        W : array of shape (nfreq, nstates)
            The weights of the detrender's fit. Only ratios matter. 0 means that the channel is not used.
        v : array of shape (nfreq, nstates)
            Noise variance of each channel after the multiplication by W, before anything is subtracted. Only ratios
            matter. It must be 0 where W = 0.

        Returns
        -------
        SimpleNamespace
            float32 arrays whose last axis is the state: ``m[k]`` = sum_F H_Fk v_F, and for the pairs k <= k' of ``S``, ``L`` =
            sum_F H_Fk H_Fk' v_F and ``L_minus_Z``, where Z is the bracket in the formula at the top of this file,
            projected on H.
        """

        xp = self._xp
        (nfreq, nphi) = self._phi.shape
        (W, v) = (xp.asarray(x, dtype=xp.float64) for x in (W, v))
        if (W.ndim != 2) or (W.shape[0] != nfreq) or (v.shape != W.shape):
            raise ValueError(f'DetrenderLossTable.noise_state: expected two arrays of shape ({nfreq}, nstates), got'
                             f' {W.shape}, {v.shape}')

        tiny = 1.0e-300                                              # all channels can have W = 0
        W = W / xp.maximum(W.max(axis=0), tiny)
        v = v / xp.maximum(v.sum(axis=0), tiny)

        def with_splines(x):
            """sum_F x_F phi_F phi_F^T, shape (nstates, nphi, nphi), and sum_F H_Fk x_F phi_F, shape (nstates, nfunc, nphi)."""
            x_phi = (self._phi[:, :, None] * x[:, None, :]).reshape(nfreq, -1)
            return tuple(y.reshape(-1, nphi, x.shape[1]).transpose(2, 0, 1) for y in (self._phi.T @ x_phi, self._HT @ x_phi))

        (G, P) = with_splines(W)
        (B, Q) = with_splines(v)
        ridge = _RIDGE * xp.trace(G, axis1=1, axis2=2) + 1.0e-30
        P_Ginv = P @ xp.linalg.inv(G + ridge[:, None, None] * xp.eye(nphi))
        P_Ginv_T = P_Ginv.transpose(0, 2, 1)
        QP = Q @ P_Ginv_T
        Z = QP + QP.transpose(0, 2, 1) - P_Ginv @ B @ P_Ginv_T

        L = self._HH @ v
        (m, L, L_minus_Z) = (x.astype(xp.float32) for x in (self._HT @ v, L, L - Z[:, self._i, self._j].T))
        return SimpleNamespace(m=m, L=L, L_minus_Z=L_minus_Z)


    def surviving_share(self, gamma, state, correction=None):
        """q at the delay nodes of one primary tree, shape (nnodes, nprofiles, nstates). 'state' is from :meth:`noise_state`.

        q is not negative, and can be larger than 1: the detrender carries noise from other channels into a subband. It
        is 1 where the subband has no noise.

        'correction' is an optional array of shape (nnodes, nprofiles), from :meth:`correction_factors`. It multiplies q, except
        where the subband has no noise."""

        xp = self._xp
        S = self.S[gamma]
        if S is None:
            raise RuntimeError(f'DetrenderLossTable.surviving_share: this copy has no arrays for {gamma=}, see to_cupy()')

        nstates = state.m.shape[1]
        y = S.reshape(-1, S.shape[2]) @ xp.concatenate([state.L_minus_Z, state.L], axis=1)      # one matrix product: faster on the GPU
        y = y.reshape(S.shape[:2] + (-1,))
        (resolved, resolved_before_fit) = (y[:, :, :nstates], y[:, :, nstates:])
        total = self.K[gamma] @ state.m
        free = self.K0[gamma] @ state.m

        # The variance is the sum of two parts: the noise that can be represented by the triangular functions, and the
        # rest, which is not affected by the frequency fit. Neither can be negative. The first part is a sum of squares, up to
        # rounding errors. But the second is only approximate, and can come out much too small if the noise is distributed
        # unevenly inside the intervals of the triangular functions. So it has a lower limit: half of its share for equal noise.
        rest = xp.maximum(total - resolved_before_fit, 0.5 * self.unresolved[gamma][:, :, None] * total)
        good = (free > _MIN_FREE_VARIANCE * free.max(axis=(0, 1)))
        q = (xp.maximum(resolved, 0) + rest) / xp.where(good, free, 1)
        if correction is not None:
            q = q * correction[:, :, None]
        return xp.where(good, q, 1)


    def exact_share(self, W, v):
        """The exact q at the delay nodes, for one noise state. It takes two seconds at CHIME's size, on the current GPU.

        W and v are numpy arrays of shape (nfreq,), otherwise as in :meth:`noise_state`. Returns a list with one numpy array of shape
        (nnodes[gamma], nprofiles[gamma]) per primary tree. q is 1 where the subband has no noise."""

        import cupy as cp
        import cupyx

        r = self.response
        (W, v) = (np.asarray(x, dtype=np.float64) for x in (W, v))
        if (W.shape != (r.nfreq,)) or (v.shape != W.shape):
            raise ValueError(f'DetrenderLossTable.exact_share: expected two arrays of shape ({r.nfreq},), got {W.shape}, {v.shape}')
        W = W / max(W.max(), 1.0e-300)                               # all channels can have W = 0
        v = v / max(v.sum(), 1.0e-300)

        # The frequency fit replaces x (which is W times the data) by x - fit @ phi^T @ x.
        phi = r.phi_hat
        G = (phi.T * W) @ phi
        fit = (W[:, None] * phi) @ np.linalg.inv(G + (_RIDGE * np.trace(G) + 1.0e-30) * np.eye(len(G)))
        B = cp.asarray((phi.T * v) @ phi)
        (fit_tree, v_phi_tree) = (cp.asarray(r.w @ x) for x in (fit, v[:, None] * phi))         # on the tree-freq axis
        (f1, f2, F, ww) = r.pairs
        out = []

        for (gamma, nprofiles) in enumerate(r.nprofiles):
            acf = r.a_tilde(gamma)
            spectra = {}
            (own, free, removed) = ([], [], [])

            for (n, delta) in zip(self.node_subband[gamma], self.node_delay[gamma]):
                (flo, fhi) = (r.flo[n], r.fhi[n])
                lags = lag_function(int(r.c[n]), np.arange(fhi - flo), int(delta))

                # sum_F Xi_FF v_F, with and without the time fit. See _compute_table().
                in_band = (f1 >= flo) & (f1 < fhi) & (f2 >= flo) & (f2 < fhi)
                dlag = np.abs(lags[f1[in_band] - flo] - lags[f2[in_band] - flo])
                weight = np.bincount(dlag, ww[in_band] * v[F[in_band]])
                own.append(acf[:, :len(weight)] @ weight[:acf.shape[1]])
                free.append(r.A[:nprofiles, :len(weight)] @ weight[:r.A.shape[1]])

                # What the frequency fit removes, in Fourier space. Double precision is needed at low DM, where almost nothing is left.
                nfft = _fft_length(acf, int(delta))
                if nfft not in spectra:
                    spectra[nfft] = cp.asarray(_kernel_spectra(acf, nfft))
                (x, y) = (cp.zeros((nfft, phi.shape[1])) for _ in range(2))
                lags = cp.asarray(lags)
                cupyx.scatter_add(x, lags, fit_tree[flo:fhi])
                cupyx.scatter_add(y, lags, v_phi_tree[flo:fhi])
                (x, y) = (cp.fft.rfft(a, axis=0) for a in (x, y))
                power = cp.sum((x.conj() * (2*y - x @ B)).real, axis=1)
                removed.append(spectra[nfft] @ power)

            (own, free, removed) = (np.array(own), np.array(free), cp.stack(removed).get())
            good = (free > _MIN_FREE_VARIANCE * free.max())
            out.append(np.where(good, (own - removed) / np.where(good, free, 1), 1))

        return out


    def correction_factors(self, W, v):
        """The ratio (exact q) / (q from :meth:`surviving_share`) for one noise state, to be used for others that are similar.

        The arguments are as in :meth:`exact_share`. Returns a list with one float32 array of shape (nnodes[gamma], nprofiles[gamma]) per primary
        tree, for the argument ``correction`` of :meth:`surviving_share`. The factor is 1 where q is less than 0.0001, since a ratio of
        two such numbers says little about other noise."""

        (W, v) = (np.asarray(x, dtype=np.float64) for x in (W, v))
        exact = self.exact_share(W, v)
        state = self.noise_state(W[:, None], v[:, None])
        out = []
        for (gamma, q) in enumerate(exact):
            q0 = self.surviving_share(gamma, state)[:, :, 0]
            good = (q > _MIN_Q_CORRECTED) & (q0 > _MIN_Q_CORRECTED)
            out.append(np.where(good, q / np.where(good, q0, 1), 1).astype(np.float32))
        return out


    def max_over_cells(self, itree, q, ndm_cell):
        """The largest value of q in each DM cell, shape (ncells, nsubbands, nprofiles, nstates).

        Parameters
        ----------
        itree : int
            The dedispersion tree, in the order of ``plan.trees``. The subbands are those of this tree.
        q : array of shape (nnodes, nprofiles, nstates)
            From :meth:`surviving_share`, for the ``primary_tree_index`` of the tree. It is interpolated linearly in
            log(1 + delay).
        ndm_cell : int
            How many trial DMs of the tree a cell has: a multiple of 4. The tree has ``2^tree_rank`` trial DMs.
        """

        xp = self._xp
        self.prepare_cells(itree, ndm_cell)
        (inode, x) = self._interp[itree, ndm_cell]

        y = q[inode]                                                 # [n, position in the tree, p, state]
        y = y + x * (q[inode+1] - y)
        ncells = y.shape[1] // _NSTEPS_PER_CELL
        out = y[:, :-1].reshape(len(y), ncells, _NSTEPS_PER_CELL, *y.shape[2:]).max(axis=2)
        return xp.maximum(out, y[:, _NSTEPS_PER_CELL::_NSTEPS_PER_CELL]).transpose(1, 0, 2, 3)


    def prepare_cells(self, itree, ndm_cell):
        """Makes the tables that :meth:`max_over_cells` needs for these arguments, unless they exist already.

        Calling this is optional, since max_over_cells() does it. But on the GPU, the tables are then only there when the current stream gets
        to them. So if max_over_cells() will be used on several streams, call this first, and synchronize."""

        if (itree, ndm_cell) not in self._interp:
            self._interp[itree, ndm_cell] = tuple(self._xp.asarray(x) for x in self._find_cells(itree, ndm_cell))


    def _find_cells(self, itree, ndm_cell):
        """How max_over_cells() interpolates. For each subband of the tree, and each delay where it needs q: the node before
        this delay, and the weight of the next node."""

        (r, tree) = (self.response, self._trees[itree])
        (gamma, e, rank) = (int(tree.primary_tree_index), int(tree.early_trigger_level), int(tree.tree_rank))
        step = ndm_cell // _NSTEPS_PER_CELL
        if (step < 1) or (ndm_cell % _NSTEPS_PER_CELL) or ((1 << rank) % ndm_cell):
            raise ValueError(f'DetrenderLossTable.max_over_cells: {ndm_cell=} must be a multiple of {_NSTEPS_PER_CELL}, and a divisor'
                             f' of the number of trial DMs of tree {itree}, {1 << rank}')

        # Delays over the full band. A tree with gamma > 0 has the upper half of the delays.
        delay = (np.arange(0, (1 << rank) + 1, step) + ((1 << rank) if (gamma > 0) else 0)) << e
        delay = np.log1p(delay)
        (inode, x) = ([], [])

        for n in r.plan.n_index_mapping(r.plan.dedispersion_tree_index(gamma, 0), itree):
            i = np.flatnonzero(self.node_subband[gamma] == n)
            nodes = np.log1p(self.node_delay[gamma][i] << (r.rank - r.c[n]))
            k = np.clip(np.searchsorted(nodes, delay) - 1, 0, len(nodes) - 2)
            inode.append(i[0] + k)
            x.append(np.clip((delay - nodes[k]) / (nodes[k+1] - nodes[k]), 0, 1))

        return np.array(inode), np.array(x, dtype=np.float32)[:, :, None, None]
