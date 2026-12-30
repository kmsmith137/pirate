"""class DetrendedResponse: how the dedisperser responds to noise that has been detrended first.

The operator in this file is a detrender with equal weights in all channels and no mask, followed
by the dedisperser of a DedispersionConfig. The detrender subtracts from each channel a fit by
smooth splines in time, and then from each time sample a fit by smooth splines in frequency. This
is a fixed linear operator, so if its input is independent noise with variance v_F in channel F,
then the variance of every output is sum_F A_F v_F with fixed coefficients A_F.

There are two ways to get the A_F, and both start from the arrays of this class:

  ExactDetrendedRows.py      a few outputs, exactly
  DetrendedVarianceMap.py    all outputs, approximately, in a few seconds

Notation and derivation: notes/variance_map.tex, section "Variance map part 2: including a
detrender", called "the notes" in these three files.
"""

import numpy as np
import scipy.fft
import scipy.signal
import scipy.sparse

from .PfVarianceConvolver import PfVarianceConvolver


def lag_function(r, f, delta):
    """The lag L_r(f, delta) at which rank-r tree dedispersion with delay 'delta' reads tree-freq channel f.

    Both arguments are integers or integer arrays, 0 <= f, delta < 2^r. The lag is ``delta`` at
    f = 0 (the highest frequency), and 0 at f = 2^r - 1. This is Lemma 2 of the appendix
    "Monotonicity of the variance map in the DM bits" of the notes.
    """
    return sum((1 - ((f >> (r-1-m)) & 1)) * ((delta >> (m+1)) + ((delta >> m) & 1)) for m in range(r))


def _orthonormal_splines(n, nintervals):
    """An orthonormal basis of the detrender's splines on n samples, shape (n, 2*(nintervals+1))."""

    from ..chimefrb.ReferenceJointDetrender import basis_matrix    # lazy: chimefrb imports this package

    (q, r) = np.linalg.qr(basis_matrix(n, nintervals))
    d = np.abs(np.diag(r))
    if (q.shape[1] < 2*(nintervals+1)) or (d.min() < 1.0e-8 * d.max()):
        raise RuntimeError(f'DetrendedResponse: {n} samples are too few for splines with {nintervals} intervals')
    return q


class DetrendedResponse:
    """The detrender and the dedisperser, as the few arrays that determine the variance of every output.

    An output is specified by ``(gamma, n, delta, p)``: the primary tree (its input is downsampled
    in time by 2^gamma), the frequency subband, the delay across the subband in samples of the
    tree, and the peak-finding kernel. Early-trigger trees need no arrays of their own, because
    each of their outputs is an output of the tree without early trigger that has the same gamma.

    Attributes (read-only). The first group is about frequency:

    - ``plan`` -- a "minimal" DedispersionPlan of the config (no GPU).
    - ``nfreq``, ``rank``, ``ntree`` (int) -- number of channels, toplevel tree rank, and number of
      tree-freq channels (2^rank).
    - ``channel_map`` (ntree+1,) -- position on the channel axis of the boundaries between tree-freq
      channels (channel F is the interval from F to F+1).
    - ``w`` -- the gridding weights w_fF, a scipy.sparse CSR matrix of shape (ntree, nfreq).
    - ``pairs`` -- all pairs of tree-freq channels that share a channel, as four arrays
      ``(f1, f2, F, w_f1F * w_f2F)``. Both orders are listed, and also f1 = f2.
    - ``flo``, ``fhi``, ``c`` (nsubbands,) -- subband n has the 2^c[n] tree-freq channels
      ``flo[n] <= f < fhi[n]``. The same for all gamma.
    - ``phi_hat`` (nfreq, 2*(nfreq_intervals+1)) -- orthonormal basis of the frequency splines.

    The second group is about time. Lags are in samples of the tree, and all autocorrelations are
    even functions, given at the lags 0, 1, 2, ...

    - ``nt_node``, ``nt_unpadded``, ``nt_window`` (int) -- the detrender's node spacing, block and
      fit window, in input samples.
    - ``nprofiles`` (list of int) -- the number of peak-finding kernels for each gamma.
    - ``A`` (nprofiles[0], 2*max_width) -- autocorrelation A_p of each kernel h_p.
    """

    def __init__(self, config, *, nt_node, nfreq_intervals, nt_unpadded, nt_postpadding, input_freq_descending=False):
        """Set the detrender's geometry, which is that of GpuJointDetrender.

        The detrender fits a window of ``nt_node`` samples before the block, the block (``nt_unpadded``),
        and ``nt_postpadding`` samples after it. The time splines have a node every ``nt_node``
        samples, the frequency splines have ``nfreq_intervals`` equal intervals.

        If ``input_freq_descending`` is True, then channel F=0 is the highest frequency, otherwise
        the lowest. (As in DedispersionPlan. The tree-freq channel f=0 is always the highest.)

        """

        from ..pirate_pybind11 import DedispersionPlan    # lazy, as elsewhere in this package

        self.plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
        npri = int(config.num_primary_trees)

        (nt_node, nt_unpadded, nt_postpadding) = (int(nt_node), int(nt_unpadded), int(nt_postpadding))
        if (nt_node < 1) or (nt_node % (1 << (npri-1))):
            raise RuntimeError(f'DetrendedResponse: nt_node={nt_node} must be a positive multiple of {1 << (npri-1)},'
                               ' the downsampling factor of the last primary tree')
        if (nt_unpadded < nt_node) or (nt_unpadded % nt_node) or (nt_postpadding < 0) or (nt_postpadding % nt_node):
            raise RuntimeError(f'DetrendedResponse: expected nt_unpadded (a positive multiple) and nt_postpadding'
                               f' (a multiple) of nt_node={nt_node}, got {nt_unpadded}, {nt_postpadding}')
        if int(nfreq_intervals) < 1:
            raise RuntimeError(f'DetrendedResponse: nfreq_intervals={nfreq_intervals}, expected >= 1')

        self.nt_node = nt_node
        self.nt_unpadded = nt_unpadded
        self.nt_window = nt_node + nt_unpadded + nt_postpadding

        self._init_trees(npri)
        self._init_gridding(config, bool(input_freq_descending))
        self.phi_hat = _orthonormal_splines(self.nfreq, int(nfreq_intervals))


    def _init_trees(self, npri):
        """Subbands and kernels, from the trees without early trigger."""

        trees = [self.plan.trees[self.plan.dedispersion_tree_index(gamma, 0)] for gamma in range(npri)]
        bands = [[(t.n_to_toplevel_flo(n), t.n_to_toplevel_fhi(n)) for n in range(t.frequency_subbands.N)] for t in trees]
        assert all(b == bands[0] for b in bands)    # fact (F2) of the notes' appendix on row-restrictions

        self.rank = int(trees[0].toplevel_tree_rank)
        self.ntree = 1 << self.rank
        (self.flo, self.fhi) = np.array(bands[0], dtype=np.int64).T
        self.c = np.round(np.log2(self.fhi - self.flo)).astype(np.int64)

        self.nprofiles = [int(t.nprofiles) for t in trees]
        self.A = PfVarianceConvolver().A[:self.nprofiles[0], :2*int(trees[0].primary_tree.max_width)]


    def _init_gridding(self, config, descending):
        """The channel map, the gridding weights, and the pairs."""

        cmap = np.asarray(config.make_channel_map(), dtype=np.float64)    # decreasing, F=0 is the lowest frequency
        self.nfreq = nfreq = int(config.get_total_nfreq())

        # Cut the channel axis at all boundaries, of both kinds. Each piece belongs to one channel
        # and one tree-freq channel, and its length is the weight. (Pieces of length ~1e-13 are
        # boundaries that coincide, up to rounding.)
        cuts = np.unique(np.concatenate([cmap, np.arange(nfreq + 1)]))
        (mid, length) = (0.5 * (cuts[1:] + cuts[:-1]), np.diff(cuts))
        (mid, length) = (mid[length > 1.0e-10], length[length > 1.0e-10])
        f = self.ntree - np.searchsorted(cmap[::-1], mid)
        F = np.floor(mid).astype(np.int64)

        if descending:
            (F, cmap) = (nfreq - 1 - F, nfreq - cmap)

        self.channel_map = cmap
        self.w = scipy.sparse.csr_matrix((length, (f, F)), shape=(self.ntree, nfreq))

        # The pieces are sorted along the channel axis, so those of one channel are consecutive.
        (i1, i2, k) = ([np.arange(len(F))], [np.arange(len(F))], 1)
        while len(i := np.flatnonzero(F[k:] == F[:-k])) > 0:
            i1 += [i, i+k]
            i2 += [i+k, i]
            k += 1
        (i1, i2) = (np.concatenate(i1), np.concatenate(i2))
        self.pairs = (f[i1], f[i2], F[i1], length[i1] * length[i2])


    def group_share(self, ngroups):
        """g_jF: the share of channel F in group j, as a sparse matrix of shape (ngroups, nfreq).

        Group j consists of the ``ntree/ngroups`` consecutive tree-freq channels from ``j*ntree/ngroups`` on, so all groups have
        the same dispersion delay. j=0 is the highest frequency."""

        if (ngroups < 1) or (self.ntree % ngroups):
            raise RuntimeError(f'DetrendedResponse.group_share: {ngroups=} must be a divisor of ntree={self.ntree}')
        f = np.arange(self.ntree)
        blocks = scipy.sparse.csr_matrix((np.ones(self.ntree), (f // (self.ntree // ngroups), f)), shape=(ngroups, self.ntree))
        share = blocks @ self.w
        share.sort_indices()
        return share


    def theta(self, gamma):
        """Theta_gamma: the autocorrelation of white noise with variance 1 after the time fit.

        It is averaged over the block, in samples of the tree. It is 0 beyond the lags that are returned.

        The computation: let psi_b be the orthonormal time splines on the window of block b, and u_b
        the same functions, but only on the block itself. The time fit is D = 1 - sum_b u_b psi_b^T.
        Multiply out D D^T, and sum along a diagonal. The contribution of one block is then

            nt_unpadded * (1 at lag 0)  -  (cross-correlation of u_0 with psi_0 + D psi_0),

        symmetrized in the lag.

        """

        (Nh, Nu, Nw, ds) = (self.nt_node, self.nt_unpadded, self.nt_window, 1 << gamma)
        psi = _orthonormal_splines(Nw, Nw // Nh)
        u = psi[Nh:Nh+Nu]

        # The windows of the blocks -B, ..., B overlap with window 0. On the time axis of these
        # arrays, window 0 starts at B*Nu.
        B = (Nw - 1) // Nu
        u0 = np.zeros((Nw + 2*B*Nu, psi.shape[1]))
        y0 = np.zeros_like(u0)
        u0[B*Nu + Nh : B*Nu + Nh + Nu] = u
        y0[B*Nu : B*Nu + Nw] = 2 * psi
        for b in range(-B, B+1):
            overlap = psi[max(-b*Nu, 0) : Nw - max(b*Nu, 0)].T @ psi[max(b*Nu, 0) : Nw - max(-b*Nu, 0)]
            i = (B+b)*Nu + Nh
            y0[i:i+Nu] -= u @ overlap

        (u0, y0) = (x.reshape(-1, ds, x.shape[1]).sum(axis=1) / ds**0.5 for x in (u0, y0))
        nfft = scipy.fft.next_fast_len(2 * len(u0), real=True)
        spectrum = np.sum(scipy.fft.rfft(u0, nfft, axis=0) * scipy.fft.rfft(y0, nfft, axis=0).conj(), axis=1)

        nt_block = Nu // ds
        out = -scipy.fft.irfft(spectrum.real, nfft)[:(B+1)*nt_block] / nt_block    # .real symmetrizes
        out[0] += 1.0
        return out


    def a_tilde(self, gamma):
        """The autocorrelation of each kernel after the time fit, shape (nprofiles[gamma], nlags). It is 0 beyond nlags."""

        theta = self.theta(gamma)
        nprof = self.nprofiles[gamma]
        nlags = np.flatnonzero(self.A[nprof-1])[-1] + 1    # the last kernel is the longest
        A = self.A[:nprof, :nlags]
        (theta, A) = (np.concatenate([x[..., :0:-1], x], axis=-1) for x in (theta, A))    # all lags, also negative
        full = scipy.signal.fftconvolve(A, theta[None, :], axes=1)
        return full[:, full.shape[1] // 2:]
