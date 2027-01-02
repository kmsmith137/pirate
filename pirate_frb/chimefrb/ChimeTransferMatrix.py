"""ChimeTransferMatrix: the transfer matrix T of pirate's trees, and the mean square it predicts.

T is in the conventions of ChimeVarianceEstimator, and what it predicts is the binned mean square
m (notes/chimefrb.tex, section 8.1).

The spot check misc/chimefrb/spot_checks/transfer_matrix/ compares T with bonsai's on a tree
that both codes can build, and the noise test in test_chime_transfer_matrix.py checks that
E[m] = T V on Gaussian noise.
"""

import numpy as np

from .ChimeVarianceRingbuf import make_delim


def average_rows(tree, x):
    """The mean of ``x`` over the rows of the dedispersed array that share a peak-finding weight.

    The dedispersed array has ``Dpf`` coarse DMs, and ``M`` pairs (subband, fine DM). A row is one time series: row ``c*M + m`` has coarse
    DM ``c`` and pair ``m``. The rows of one subband, in ``Dpf / ndm_wt`` consecutive coarse DMs, share their weights.

    Parameters
    ----------
    tree : DedispersionTree
        From ``DedispersionPlan.trees``.
    x : numpy.ndarray
        Shape (Dpf*M, P): one value per row and peak-finding profile.

    Returns
    -------
    numpy.ndarray
        Float64, shape (ndm_wt, N, P), where N is the number of subbands.
    """

    fs = tree.frequency_subbands
    (M, N, P, ndm_wt) = (int(fs.M), int(fs.N), int(tree.nprofiles), int(tree.ndm_wt))
    Dpf = 1 << (int(tree.tree_rank) - int(fs.pf_rank))
    if x.shape != (Dpf*M, P):
        raise ValueError(f'average_rows: expected x of shape ({Dpf*M}, {P}), got {x.shape}')

    # The values of m are ordered by subband: subband n is the range from mbase[n] to mbase[n+1].
    m_to_n = np.asarray(fs.m_to_n, dtype=np.int64)
    assert (Dpf % ndm_wt == 0) and np.all(np.diff(m_to_n) >= 0) and (m_to_n[-1] == N-1), (Dpf, ndm_wt, m_to_n)
    mbase = np.searchsorted(m_to_n, np.arange(N + 1))

    nc = Dpf // ndm_wt
    a = x.reshape(ndm_wt, nc, M, P).sum(axis=1, dtype=np.float64)           # (ndm_wt, M, P)
    return np.stack([a[:, m0:m1].sum(axis=1) / (nc * (m1-m0)) for (m0, m1) in zip(mbase[:-1], mbase[1:])], axis=1)


class ChimeTransferMatrix:
    """The transfer matrix T of every tree of a DedispersionConfig, and the mean square it predicts.

    T is in the conventions that :class:`ChimeVarianceEstimator` expects, and what it predicts is
    the binned mean square m of a tree's output (notes/chimefrb.tex, section 8.1).

    Constructed as ``ChimeTransferMatrix(config, nclip=adapter.nclip)``, with ``adapter`` the config's
    :class:`ChimeTreeAdapter`. A :class:`BonsaiSnrmapWeights` holds one, as ``transfer_matrix``.

    T relates the noise in the dedisperser's input to the noise in its output. If the input is
    independent noise, with variance ``V[fbar]`` in every channel of frequency bin ``fbar``,
    then the mean square m that :meth:`binned_mean_square` computes from the measured variance
    (the global ``unweighted_dd_variance_{i}`` of :class:`~pirate_frb.pipeline.PipelineDedisperser`) has expectation::

        E[m[dbar, n, p]] = sum_fbar T[itree][fbar, dbar, n, p] * V[fbar]

    exactly, for every DM bin ``dbar``, subband ``n`` and peak-finding profile ``p``. (The
    estimator's ``nspec`` axis is the subband, and its ``nprof`` axis the profile.) The
    output here is pirate's: the tree normalizes by 1/sqrt(2) at each merge, and the profiles
    peak at 1, so T is not bonsai's T even for the same tree.

    **The binning**, shared by T and m:

    - Frequency bins: ``freq_bin_edges = make_delim(0, nfreq, nfreq_bins)``, over channels
      in the variance record's order, HIGHEST frequency first, as in
      :func:`variance_record` and bonsai. (Pirate's own channel order is lowest
      first; the conversion is done here.)
    - DM bins: ``dm_bin_edges[itree] = make_delim(nclip, ndm, nbins)``, over the tree's own
      fine DM index ``0 <= d < ndm = 2^tree_rank``.
    - A DM bin consists of whole weight cells. A weight cell is ``k = ndm // ndm_wt`` consecutive
      fine DMs, whose outputs share their peak-finding weights: cell ``i`` starts at ``i*k``. It goes in
      the DM bin that holds its center, ``i*k + (k-1)/2``. So a bin can have fine DMs up to ``k/2``
      outside of its edges.
    - A weight cell whose center is below ``nclip`` belongs to no bin. Every DM bin must hold at
      least one weight cell, or the constructor raises.
    - T and m are both MEANS OVER THE ROWS of a (DM bin, subband) pair, where a row is one time
      series of the dedispersed array. They are computed in two steps, first over the rows of each
      weight cell (:func:`~pirate_frb.chimefrb.ChimeTransferMatrix.average_rows`), then over the weight cells of the bin,
      which all have the same number of rows of a given subband. For the full band, there is one row
      per fine DM, so this is bonsai's mean over DM indices. A lower subband has fewer, coarser rows.

    The DM bins are over each tree's own DM index, as bonsai's are. Pirate's downsampled
    trees keep only the upper half of their DM range, so index ``d`` of such a tree is a sweep
    of ``ndm + d`` tree samples, not ``d``. :class:`ChimeTreeAdapter` maps that, and the rest of
    a tree's geometry, onto the estimator's arguments, and its ``nclip`` is the one to pass
    here.

    T is computed in the constructor, from ``nfreq_bins`` calls to the C++
    ``compute_detrender_free_varfine()`` (one or two seconds at CHIME's size). It is exact for
    a dedisperser with no detrender in front, and has zeros where a subband does not see a
    frequency bin.

    Attributes (read-only):

    - ``config`` -- the DedispersionConfig.
    - ``ntrees`` (int) -- trees in the config, indexed as in its ``DedispersionPlan``.
    - ``nfreq`` (int) -- input channels.
    - ``nfreq_bins``, ``nbins`` (int) -- the constructor arguments.
    - ``freq_bin_edges`` -- shape ``(nfreq_bins+1,)``, int64, in the record's channel order.
    - ``T`` -- list of ``ntrees`` arrays, ``T[itree]`` of shape ``(nfreq_bins, nbins, N,
      P)``, float64. N and P are the tree's subbands and profiles.
    - ``ndm`` -- list of ``ntrees`` ints, the fine DMs ``2^tree_rank`` of each tree.
    - ``nclip`` -- list of ``ntrees`` ints.
    - ``dm_bin_edges`` -- list of ``ntrees`` arrays, each of shape ``(nbins+1,)``, int64.
    - ``wt_bin`` -- list of ``ntrees`` arrays, each of shape ``(ndm_wt,)``, int64: the DM bin of each weight
      cell, or -1 if it belongs to none.

    """

    def __init__(self, config, *, nfreq_bins=16, nbins=8, nclip=32):
        """Compute T for every tree of 'config'.

        Parameters
        ----------
        config : DedispersionConfig
            Any valid config; only its geometry matters (not its dtype, beams or chunk size).
        nfreq_bins : int, optional
            Frequency bins (bonsai's ``variance_nfreq_bins``), ``1 <= nfreq_bins <= nfreq``.
            Must match the variance record's.
        nbins : int, optional
            DM bins per tree (``variance_ndm_bins``). In every tree, each bin must hold at least one
            weight cell (class docstring), so a small tree or large weight cells need few bins.
        nclip : int or sequence of int, optional
            The fine DM at which the DM bins of a tree start (``variance_est_nclip``). Weight cells whose
            center is below it are in no bin. One value for every tree, or one per tree. Each tree
            needs ``ndm - nclip >= nbins``.
        """
        from ..fast_varmap import compute_detrender_free_varfine
        from ..pirate_pybind11 import DedispersionPlan

        config.validate()
        # The minimal plan: no ring buffer, no kernels, no GPU.
        plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
        trees = plan.trees         # plan.trees builds a new list on each access

        nfreq = int(config.get_total_nfreq())
        ntrees = len(trees)
        (nfreq_bins, nbins) = (int(nfreq_bins), int(nbins))

        if not (1 <= nfreq_bins <= nfreq):
            raise ValueError(f'ChimeTransferMatrix: expected 1 <= nfreq_bins <= nfreq={nfreq}, got {nfreq_bins}')
        if nbins < 1:
            raise ValueError(f'ChimeTransferMatrix: expected nbins >= 1, got {nbins}')

        nclip = [int(nclip)] * ntrees if np.ndim(nclip) == 0 else [int(x) for x in nclip]
        if len(nclip) != ntrees:
            raise ValueError(f'ChimeTransferMatrix: expected one nclip, or one per tree ({ntrees}), got {len(nclip)}')

        self.config = config
        self.ntrees = ntrees
        self.nfreq = nfreq
        self.nfreq_bins = nfreq_bins
        self.nbins = nbins
        self.freq_bin_edges = make_delim(0, nfreq, nfreq_bins)
        self.nclip = nclip
        self.ndm = []
        self.dm_bin_edges = []
        self.wt_bin = []
        self._cell_shapes = []         # (ndm_wt, N, P) per tree

        for (itree, tree) in enumerate(trees):
            ndm = 1 << int(tree.tree_rank)
            ndm_wt = int(tree.ndm_wt)
            k = ndm // ndm_wt          # fine DMs per weight cell

            if not (0 <= nclip[itree] <= ndm - nbins):
                raise ValueError(f'ChimeTransferMatrix: tree {itree} has ndm={ndm}, so it needs'
                                 f' 0 <= nclip <= ndm - nbins = {ndm - nbins}, got nclip={nclip[itree]}')
            edges = make_delim(nclip[itree], ndm, nbins)

            # The DM bin that holds the center of each weight cell, or -1 if it is below the first bin.
            center = np.arange(ndm_wt) * k + 0.5 * (k - 1)
            wt_bin = np.searchsorted(edges, center, side='right') - 1             # (ndm_wt,)

            empty = np.setdiff1d(np.arange(nbins), wt_bin)
            if len(empty) > 0:
                b = int(empty[0])
                raise ValueError(f'ChimeTransferMatrix: in tree {itree}, DM bin {b} of {nbins} (fine DMs {edges[b]} to'
                                 f' {edges[b+1]}) does not hold the center of any weight cell. The tree has {ndm_wt} weight'
                                 f' cells of {k} fine DMs, and nclip={nclip[itree]}. Use fewer DM bins (nbins), or a smaller'
                                 f' wt_dm_downsampling in the dedispersion config.')

            self.ndm.append(ndm)
            self.dm_bin_edges.append(edges)
            self.wt_bin.append(wt_bin)
            self._cell_shapes.append((ndm_wt, int(tree.frequency_subbands.N), int(tree.nprofiles)))

        # T, one frequency bin at a time: varfine() with unit variance in the bin's channels
        # and zero elsewhere gives each row's variance (the sum over the bin's channels), and
        # the means over rows finish the job. The bins are in the record's order, highest frequency
        # first, and varfine() takes pirate's, lowest first, so record channels [lo, hi) are
        # pirate channels [nfreq-hi, nfreq-lo).
        self.T = [np.zeros((nfreq_bins, nbins, N, P)) for (_, N, P) in self._cell_shapes]
        e = self.freq_bin_edges

        for fbar in range(nfreq_bins):
            v = np.zeros(nfreq)
            v[nfreq - e[fbar+1] : nfreq - e[fbar]] = 1.0
            varfine = compute_detrender_free_varfine(plan, v)

            for (itree, tree) in enumerate(trees):
                y = np.asarray(varfine[itree]).reshape(-1, int(tree.nprofiles))         # (rows, P)
                self.T[itree][fbar] = self._average_cells(itree, average_rows(tree, y))

    def binned_mean_square(self, itree, variance):
        """The binned mean square m of one tree's output, in the units that ``T[itree]`` predicts.

        This is the argument of :meth:`ChimeVarianceEstimator.update`: the mean of ``variance`` over the weight cells
        of each DM bin (class docstring), and over time.

        A cupy array is averaged over time on the GPU, with the current stream, and only the small
        result is copied to the host (which synchronizes). The result is deterministic, but
        numpy and cupy sum in different orders, so they agree only to float64 roundoff.

        Parameters
        ----------
        itree : int
            The tree.
        variance : numpy.ndarray or cupy.ndarray
            The global ``unweighted_dd_variance_{i}`` of :class:`~pirate_frb.pipeline.PipelineDedisperser`, shape ``(1, ndm_wt, nt_wt, N, P)``.
            Its time axis can have any length.

        Returns
        -------
        numpy.ndarray
            Shape ``(nbins, N, P)``, float64.
        """
        (ndm_wt, N, P) = self._cell_shapes[itree]
        s = tuple(variance.shape)
        if (len(s) != 5) or (s[2] < 1) or (s != (1, ndm_wt, s[2], N, P)):
            raise ValueError(f'ChimeTransferMatrix.binned_mean_square(): tree {itree} expects an array of shape'
                             f' (1, {ndm_wt}, nt_wt, {N}, {P}), got {s}')

        x = variance[0].mean(axis=1, dtype=np.float64)              # (ndm_wt, N, P)
        return self._average_cells(itree, x if isinstance(x, np.ndarray) else x.get())

    def _average_cells(self, itree, x):
        """The mean over the weight cells of each DM bin: (ndm_wt, N, P) -> (nbins, N, P), numpy arrays.

        Used for both T and m."""
        return np.stack([x[self.wt_bin[itree] == b].mean(axis=0) for b in range(self.nbins)])
