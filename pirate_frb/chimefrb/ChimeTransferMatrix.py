"""ChimeTransferMatrix: the transfer matrix T of pirate's trees, and the mean square it predicts.

T is in the conventions of ChimeVarianceEstimator, and what it predicts is the binned mean square
m (notes/chimefrb.tex, section 8.1).

The spot check misc/chimefrb/spot_checks/transfer_matrix/ compares T with bonsai's on a tree
that both codes can build, and the noise test in test_chime_transfer_matrix.py checks that
E[m] = T V on Gaussian noise.
"""

import numpy as np

from .ChimeVarianceRingbuf import make_delim


class ChimeTransferMatrix:
    """The transfer matrix T of every tree of a DedispersionConfig, and the mean square it predicts.

    T is in the conventions that :class:`ChimeVarianceEstimator` expects, and what it predicts is
    the binned mean square m of a tree's output (notes/chimefrb.tex, section 8.1).

    Constructed as ``ChimeTransferMatrix(config, nclip=adapter.nclip)``, with ``adapter`` the config's
    :class:`ChimeTreeAdapter`. A :class:`BonsaiSnrmapWeights` holds one, as ``transfer_matrix``.

    T relates the noise in the dedisperser's input to the noise in its output. If the input is
    independent noise, with variance ``V[fbar]`` in every channel of frequency bin ``fbar``,
    then the mean square m that :meth:`binned_mean_square` computes from ``GpuPfSquare``'s
    accumulator has expectation::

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
    - Each row of the subband array is one output time series. ``GpuSbDedispersionKernel``
      writes the array with shape ``(Dpf, M, nt)`` per beam, where ``Dpf = 2^(r-R)``, ``r``
      is the tree's rank and ``R = fs.pf_rank``, with ``fs`` the tree's
      ``frequency_subbands``. ``GpuPfSquare``'s accumulator has one row per ``(c, mult)``
      pair, row ``c*M + mult``. A row belongs to subband ``n = fs.m_to_n[mult]``. For the
      full band its fine DM is ``c * 2^R + fs.m_to_d[mult]``. A subband at a lower level
      ``l`` has coarser DM resolution: one of its rows covers ``2^(R-l)`` fine DMs, starting
      at ``c * 2^R + fs.m_to_d[mult] * 2^(R-l)``.
    - A DM bin consists of whole weight cells. A weight cell is ``k = ndm // ndm_wt``
      consecutive fine DMs, whose rows share their peak-finding weights: cell ``i`` starts at ``i*k``. (A row never extends over two weight cells.) A weight
      cell, with all its rows, goes in the DM bin that holds its center, ``i*k + (k-1)/2``. So a bin
      can have rows up to ``k/2`` fine DMs outside of its edges.
    - A weight cell whose center is below ``nclip`` belongs to no bin. Every DM bin must hold at
      least one weight cell, or the constructor raises.
    - T and m are both MEANS OVER THE ROWS of a (DM bin, subband) pair. For the full band that is
      bonsai's mean over DM indices. For a lower subband it is a mean over fewer, coarser rows.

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
    - ``nrows`` -- list of ``ntrees`` ints, the rows ``Dpf*M`` of each tree's accumulator.
    - ``nclip`` -- list of ``ntrees`` ints.
    - ``dm_bin_edges`` -- list of ``ntrees`` arrays, each of shape ``(nbins+1,)``, int64.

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
        self.nrows = []
        self.dm_bin_edges = []

        # Per tree: the shape (D, M, N, P) of its subband array and accumulator, the (DM bin b,
        # subband n) cell of every accumulator row, as b*N + n, and the number of rows in each cell.
        # Rows that belong to no cell are sent to one extra cell (index nbins*N), which _cell_means()
        # discards; that keeps the host reduction a single scatter, with no gather of the rows to keep.
        self._shapes = []
        self._row_cell = []
        self._cell_count = []
        self._cell_rows_gpu = {}   # (itree, cuda device id) -> cupy arrays for _cell_means()

        for (itree, tree) in enumerate(trees):
            fs = tree.frequency_subbands
            (r, R) = (int(tree.tree_rank), int(fs.pf_rank))
            (M, N, P) = (int(fs.M), int(fs.N), int(tree.nprofiles))
            D = 1 << (r - R)
            ndm = 1 << r

            if not (0 <= nclip[itree] <= ndm - nbins):
                raise ValueError(f'ChimeTransferMatrix: tree {itree} has ndm={ndm}, so it needs'
                                 f' 0 <= nclip <= ndm - nbins = {ndm - nbins}, got nclip={nclip[itree]}')
            edges = make_delim(nclip[itree], ndm, nbins)

            # The fine DM of each row, as in the class docstring.
            m_to_n = np.asarray(fs.m_to_n, dtype=np.int64)
            m_to_d = np.asarray(fs.m_to_d, dtype=np.int64)
            n_to_level = np.asarray(fs.n_to_level, dtype=np.int64)
            d_first = m_to_d << (R - n_to_level[m_to_n])                         # (M,)
            dm = (np.arange(D, dtype=np.int64)[:, None] << R) + d_first[None, :]  # (D, M)

            # A weight cell is k fine DMs, a multiple of 2^R. So it consists of all rows of one or more
            # coarse DMs c, and has rows of every subband.
            ndm_wt = int(tree.ndm_wt)
            k = ndm // ndm_wt
            assert (ndm == k * ndm_wt) and (k % (1 << R) == 0), (ndm, ndm_wt, R)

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

            dbin = wt_bin[dm // k]                                                # (D, M)
            cell = np.where(dbin >= 0, dbin * N + m_to_n[None, :], nbins * N).reshape(-1)     # (D*M,)
            count = np.bincount(cell, minlength=nbins*N + 1)[:nbins*N]

            self.ndm.append(ndm)
            self.nrows.append(D * M)
            self.dm_bin_edges.append(edges)
            self._shapes.append((D, M, N, P))
            self._row_cell.append(cell)
            self._cell_count.append(count.astype(np.float64))

        # T, one frequency bin at a time: varfine() with unit variance in the bin's channels
        # and zero elsewhere gives each row's variance (the sum over the bin's channels), and
        # the cell mean finishes the job. The bins are in the record's order, highest frequency
        # first, and varfine() takes pirate's, lowest first, so record channels [lo, hi) are
        # pirate channels [nfreq-hi, nfreq-lo).
        self.T = [np.zeros((nfreq_bins, nbins, N, P)) for (D, M, N, P) in self._shapes]
        e = self.freq_bin_edges

        for fbar in range(nfreq_bins):
            v = np.zeros(nfreq)
            v[nfreq - e[fbar+1] : nfreq - e[fbar]] = 1.0
            varfine = compute_detrender_free_varfine(plan, v)

            for itree in range(ntrees):
                (D, M, N, P) = self._shapes[itree]
                y = np.asarray(varfine[itree]).reshape(D*M, P)
                self.T[itree][fbar] = self._cell_means(itree, y)

    def binned_mean_square(self, itree, acc, nsamples):
        """The binned mean square m of one tree's output, in the units that ``T[itree]`` predicts.

        This is the argument of :meth:`ChimeVarianceEstimator.update`.

        Each element is the mean, over the rows of one (DM bin, subband) cell and over
        ``nsamples`` time samples, of ``(h_p * y)^2``, where y is the subband array and
        ``h_p`` a peak-finding profile. The binning is T's (class docstring).

        A cupy ``acc`` is reduced on the GPU, with the current stream, and only the small
        result is copied to the host (which synchronizes). Either way the result is
        deterministic, but the two reductions sum in different orders, so they agree only to
        float64 roundoff.

        Parameters
        ----------
        itree : int
            The tree.
        acc : numpy.ndarray or cupy.ndarray
            ``GpuPfSquare``'s (or ``ReferencePfSquare``'s) accumulator for ONE beam, shape
            ``(Dpf*M, P)`` or ``(1, Dpf*M, P)``: the sum over time of ``(h_p * y)^2``, for a
            ``GpuPfSquare`` whose rows are the tree's subband array, ``(Dpf, M)`` flattened.
        nsamples : int
            The number of tree time samples accumulated into ``acc`` (the tree's ``nt_ds``
            per chunk, times the number of chunks).

        Returns
        -------
        numpy.ndarray
            Shape ``(nbins, N, P)``, float64.
        """
        (D, M, N, P) = self._shapes[itree]
        if int(nsamples) < 1:
            raise ValueError(f'ChimeTransferMatrix.binned_mean_square(): expected nsamples >= 1, got {nsamples}')

        if tuple(acc.shape) not in ((D*M, P), (1, D*M, P)):
            raise ValueError(f'ChimeTransferMatrix.binned_mean_square(): tree {itree} expects acc of shape'
                             f' ({D*M}, {P}) or (1, {D*M}, {P}), got {tuple(acc.shape)}')

        m = self._cell_means(itree, acc.reshape(D*M, P)) / int(nsamples)
        return m if isinstance(m, np.ndarray) else m.get()

    def _cell_means(self, itree, x):
        """The mean over the rows of each (DM bin, subband) cell.

        'x' is a ``(Dpf*M, P)`` array of numpy or cupy. Returns an array of the same module, shape
        ``(nbins, N, P)``, float64.

        The one implementation of the binning, used for both T and m.
        """
        (D, M, N, P) = self._shapes[itree]
        ncell = self.nbins * N

        if type(x).__module__.split('.')[0] == 'cupy':
            import cupy as cp

            # A gather into a (cell, row) table padded to the largest cell, then a plain sum
            # over rows. Not a scatter with atomic adds (cupyx.scatter_add), whose order of
            # summation varies from call to call: the running weights depend on m, and a run
            # should give the same weights, bit for bit, every time.
            key = (itree, cp.cuda.Device().id)
            if key not in self._cell_rows_gpu:
                self._cell_rows_gpu[key] = self._make_cell_table(itree)
            (rows, pad, count) = self._cell_rows_gpu[key]

            x = x.astype(cp.float64, copy=False)
            sums = (x[rows] * pad).sum(axis=1)                    # (ncell, P)
            return (sums / count[:, None]).reshape(self.nbins, N, P)
        else:
            (cell, count) = (self._row_cell[itree], self._cell_count[itree])
            x = np.asarray(x, dtype=np.float64)
            sums = np.zeros((ncell + 1, P))
            np.add.at(sums, cell, x)
            return (sums[:ncell] / count[:, None]).reshape(self.nbins, N, P)

    def _make_cell_table(self, itree):
        """The arrays that the GPU path of _cell_means() uses, on the current device.

        Returns 'rows', shape (ncell, maxcount), the accumulator rows of each cell padded with row
        0; 'pad', shape (ncell, maxcount, 1), float64, 1 for a real row and 0 for padding (a
        multiplication by 0 or 1 is exact); and the row count of each cell."""
        import cupy as cp

        ncell = self.nbins * self._shapes[itree][2]
        cell = self._row_cell[itree]
        count = self._cell_count[itree].astype(np.int64)
        order = np.argsort(cell, kind='stable')[:int(count.sum())]       # the rows of cells 0..ncell-1
        start = np.concatenate([[0], np.cumsum(count)[:-1]])

        maxcount = int(count.max())
        j = np.arange(maxcount)
        real = j[None, :] < count[:, None]                                # (ncell, maxcount)
        rows = np.where(real, order[np.minimum(start[:, None] + j[None, :], order.size - 1)], 0)
        assert rows.shape == (ncell, maxcount)
        return (cp.asarray(rows), cp.asarray(real[:, :, None].astype(np.float64)),
                cp.asarray(self._cell_count[itree]))
