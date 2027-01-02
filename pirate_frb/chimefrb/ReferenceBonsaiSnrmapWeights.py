"""ReferenceBonsaiSnrmapWeights: what BonsaiSnrmapWeights computes, outside of a chain.

It works in bonsai's order: one update after each chunk.

Used by test_chime_offline_dedisperser.py.
"""

import numpy as np

from .ChimeTransferMatrix import ChimeTransferMatrix
from .ChimeTreeAdapter import ChimeTreeAdapter
from .ChimeVarianceEstimator import ChimeVarianceEstimator
from .ChimeVarianceRingbuf import ChimeVarianceRingbuf


class ReferenceBonsaiSnrmapWeights:
    """The reference for :class:`BonsaiSnrmapWeights`, for tests.

    Bonsai's running normalization for one beam of
    :class:`~pirate_frb.pipeline.PipelineDedisperser` (notes/chimefrb.tex, sections 8 and 9): once per chunk, from the variance record and the
    measured variance of the dedisperser's output, the peak-finding weights for the NEXT chunk, and the rows of THIS
    chunk's ``coarse_snr`` to zero (the trigger mask). Usage::

        rw = ReferenceBonsaiSnrmapWeights(config)
        for each chunk:
            ... dedisperse, with the weights rw.weights[itree] (for the first chunk: zeros)
            vbar = variance_record(V, W, rw.nfreq_bins)    # the mask filler's V and W after the chunk
            rw.update(vbar, unweighted_dd_variance)        # the dedisperser's unweighted_dd_variance_{i}
            ... this chunk's triggers: coarse_snr_{i}, with rows rw.mask_rows[itree] zeroed

    It holds the pieces, and applies nothing: a :class:`ChimeTreeAdapter` (the conventions
    that map pirate's trees onto the estimator's), a :class:`ChimeTransferMatrix`, the beam's
    variance record (a :class:`ChimeVarianceRingbuf`), and one :class:`ChimeVarianceEstimator`
    per tree. One update is one estimator iteration and one record entry, so the record and the
    estimators count chunks from the first update: the first update must be for the first
    chunk the dedisperser processes, since a sweep reaching back before it is incomplete.

    The weights start at zero, so a run has a startup: a DM bin gets its first prediction in
    the chunk in which its outputs become steady (up to 36 s in tree 0, 262 s in tree 3 at
    CHIME's size), and its first weights after ``nt_min`` stable chunks. The estimator's
    tuning is bonsai's production values (the defaults of :class:`ChimeVarianceEstimator`).

    Attributes (read-only). The per-tree ones are lists of length ``ntrees``, with tree
    ``itree`` having ``P`` profiles and ``N`` subbands:

    - ``config`` -- the DedispersionConfig.
    - ``ntrees``, ``nfreq_bins``, ``nbins`` (int) -- trees, the record's frequency bins, and DM
      bins per tree.
    - ``adapter`` (:class:`ChimeTreeAdapter`), ``transfer_matrix``
      (:class:`ChimeTransferMatrix`), ``vrb`` (:class:`ChimeVarianceRingbuf`), ``estimators``
      (list of :class:`ChimeVarianceEstimator`) -- the pieces. ``estimators[itree].omega`` and
      ``.vhat`` are the bin weights and the prediction of the last update.
    - ``nchunks`` (int) -- updates so far.
    - ``weights`` -- per tree, ``(1, ndm_wt, nt_wt, N, P)`` float32, read-only: the dedisperser's weights
      (``snrmap_weights_{i}``) for the next chunk. All zero before the first update.
    - ``mask_rows`` -- per tree, ``(ndm_out,)`` bool: the rows of the last updated chunk's
      ``coarse_snr`` to zero. All True before the first update.
    - ``m`` -- per tree, ``(nbins, N, P)`` float64: the last update's binned mean square of the
      unweighted output (:meth:`ChimeTransferMatrix.binned_mean_square`). Zero before the
      first update.

    Every update replaces these arrays with new ones, so references to an earlier chunk's stay
    valid.

    One difference from BonsaiSnrmapWeights: a row is also masked where the measured variance is exactly 0. (The transform
    computes the trigger mask before the chunk is dedispersed, when this is not known yet.)

    """

    def __init__(self, config, *, nfreq_bins=16, nbins=8, nclip0=32):
        """Build the pieces for every tree of 'config'.

        Needs no GPU. Computing the transfer matrix takes one or two seconds at CHIME's size.

        Parameters
        ----------
        config : DedispersionConfig
            The dedisperser's: one frequency zone, and no early triggers
            (:class:`ChimeTreeAdapter`).
        nfreq_bins : int, optional
            Frequency bins of the variance record, which ``update()``'s ``vbar`` must have.
        nbins : int, optional
            DM bins per tree. Each one must hold a weight cell (:class:`ChimeTransferMatrix`).
        nclip0 : int, optional
            The DM index at which the DM bins start, in the tree that starts at DM 0 (see
            :class:`ChimeTreeAdapter`).

        The defaults are bonsai's production values.
        """
        ad = ChimeTreeAdapter(config, nclip0=nclip0)
        ctm = ChimeTransferMatrix(config, nfreq_bins=nfreq_bins, nbins=nbins, nclip=ad.nclip)
        vrb = ChimeVarianceRingbuf(ad.freq_lo, ad.freq_hi, ctm.nfreq_bins, nt_chunk=ad.nt_chunk, max_delay=ad.max_delay)

        self.config = config
        self.ntrees = ad.ntrees
        self.nfreq_bins = ctm.nfreq_bins
        self.nbins = ctm.nbins
        self.adapter = ad
        self.transfer_matrix = ctm
        self.vrb = vrb
        self.estimators = [ChimeVarianceEstimator(ctm.T[i], vrb, **ad.estimator_kwargs(i)) for i in range(ad.ntrees)]
        self.nchunks = 0
        self._set_outputs([np.zeros(est.omega.shape) for est in self.estimators])

    def update(self, vbar, unweighted_dd_variance):
        """Update with one chunk.

        Push the record entry, compute each tree's ``m`` from its ``unweighted_dd_variance``, update the
        estimators, and replace ``weights``, ``mask_rows`` and ``m``.

        The arguments are checked before anything changes. With cupy arrays, the reduction
        runs on the current stream, and the small result is copied to the host (which
        synchronizes).

        Parameters
        ----------
        vbar : array_like
            Shape ``(nfreq_bins,)``, finite and ``>= 0``: the record entry for the chunk,
            :func:`variance_record` of the mask filler's V and W after it.
        unweighted_dd_variance : list of numpy.ndarray or cupy.ndarray
            One per tree: the measured variance of the unweighted peak-finder output, shape ``(1, ndm_wt, nt_wt, N, P)``
            (the global ``unweighted_dd_variance_{i}`` of :class:`~pirate_frb.pipeline.PipelineDedisperser`).

        """
        vbar = np.asarray(vbar, dtype=np.float64)
        if vbar.shape != (self.nfreq_bins,):
            raise ValueError(f'ReferenceBonsaiSnrmapWeights.update(): expected vbar of shape ({self.nfreq_bins},), got {vbar.shape}')
        if not np.all(np.isfinite(vbar) & (vbar >= 0)):
            raise ValueError('ReferenceBonsaiSnrmapWeights.update(): expected vbar to be finite and >= 0')
        if len(unweighted_dd_variance) != self.ntrees:
            raise ValueError(f'ReferenceBonsaiSnrmapWeights.update(): expected {self.ntrees} unweighted_dd_variance arrays (one per tree),'
                             f' got {len(unweighted_dd_variance)}')

        m = [self.transfer_matrix.binned_mean_square(i, x) for (i, x) in enumerate(unweighted_dd_variance)]
        for (i, x) in enumerate(m):
            if not np.all(np.isfinite(x) & (x >= 0)):
                raise ValueError(f'ReferenceBonsaiSnrmapWeights.update(): tree {i}\'s unweighted_dd_variance has values that are negative, inf or nan')

        self.vrb.push(vbar)
        for (est, x) in zip(self.estimators, m):
            est.update(x)
        self.nchunks += 1
        self._set_outputs(m)

    def _set_outputs(self, m):
        ad = self.adapter
        self.m = m
        self.weights = [ad.weights(i, est) for (i, est) in enumerate(self.estimators)]
        self.mask_rows = [ad.mask_rows(i, est) for (i, est) in enumerate(self.estimators)]
