"""ChimeTreeAdapter: the conventions that connect ChimeVarianceEstimator to pirate's trees.

(ChimeVarianceEstimator is a port of bonsai's running variance estimator, and the trees are
pirate's dedispersion trees.)

The test is test_chime_tree_adapter.py, which checks the conventions against
ReferenceDedisperser and DedispersionPlan.compute_steady_state_it0(). The spot check
misc/chimefrb/spot_checks/pulse_localization/ compares where a pulse comes out in pirate and in
bonsai.
"""

import numpy as np

from .ChimeVarianceEstimator import ChimeVarianceEstimator


class ChimeTreeAdapter:
    """Maps pirate's trees onto the conventions of :class:`ChimeVarianceEstimator`, and back.

    The estimator's conventions are bonsai's. The adapter maps each tree of a pirate DedispersionConfig
    onto them, and maps the estimator's results back onto the tree: the peak-finding weights of
    :class:`~pirate_frb.vibe_coded.ChimeDedisperser`, and the rows of ``coarse_snr`` to zero.

    Constructed from the config, ``ChimeTreeAdapter(config)``. A :class:`BonsaiSnrmapWeights` holds one,
    as ``adapter``.

    It builds nothing itself: :class:`BonsaiSnrmapWeights` builds the transfer matrix, the variance
    record and one estimator per tree from its outputs, and runs the per-chunk loop (``weights()``
    for the next chunk, ``mask_rows()`` for this one's triggers). So does
    :class:`ReferenceBonsaiSnrmapWeights`, outside of a chain.

    **The conventions.** One estimator iteration is one chunk, so ``nt_iter`` is the tree's
    samples per chunk, and the record gets one entry per chunk.

    - Output time: pirate's tree output at tree sample T is a pulse that reaches the BOTTOM of
      the band (the lowest radio frequency) at T, with no latency. Its profiles are causal: the
      peak-finder's output at T reaches back up to ``2*Wmax - 1`` samples, where ``Wmax`` is
      the tree's ``max_width``. So ``t_pad = 4*Wmax``, the padding that
      ``DedispersionPlan.compute_steady_state_it0()`` uses. With it, a DM bin gets its first
      prediction in the chunk in which the DM indices below its upper edge become steady. (Two
      small errors are ignored. The bin's measured variance can include DM indices up to half a weight
      cell above this edge, see :class:`ChimeTransferMatrix`, which become steady as many tree samples
      later. And the record is evaluated up to ``4*Wmax`` tree samples earlier than the outputs'
      own sweeps. Both are negligible next to a chunk.)
    - DM offset: a downsampled tree (``primary_tree_index > 0``) searches the upper half of a
      tree one rank larger, so its DM index ``d`` is a delay of ``ndm + d`` tree samples:
      ``dm_offset = ndm``.
    - ``nclip``: ``nclip0`` in the tree with ``primary_tree_index = 0``, which starts at DM 0 as
      every bonsai tree does, and 0 in the downsampled trees, which have no low DMs to leave
      out.
    - Weights (:meth:`weights`): weight cell ``i`` covers the DM indices ``[i*k, (i+1)*k)``,
      ``k = ndm // ndm_wt``. Its weight is the estimator's at the cell's centre, interpolated
      between the centres of the DM bins, and 0 if any DM index of the cell would get 0 from
      :meth:`ChimeVarianceEstimator.interpolate`. Constant over a chunk, as bonsai's are over
      an iteration. One departure from bonsai: a negative weight is set to 0. Bonsai's
      extrapolation below the first bin's centre goes negative when the first bin's weight is
      less than a third of the second's (bonsai then applies the negative weight), and the
      peak finder needs weights ``>= 0``.
    - Trigger mask (:meth:`mask_rows`): ``coarse_snr`` is a max over subbands and profiles, so a
      row is masked if any (subband, profile) of any DM bin that its DM indices interpolate
      from has weight 0. As in bonsai, the mask from a chunk's update applies to that chunk's
      own triggers.

    Configs with early triggers, or with more than one frequency zone, are rejected. An
    early-trigger tree's output time refers to the bottom of its own, higher, band, and the
    record's frequency bins assume bonsai's single linear band.

    Attributes (read-only):

    - ``config`` -- the DedispersionConfig.
    - ``ntrees`` (int) -- trees, indexed as in the config's ``DedispersionPlan``.
    - ``nclip`` -- list of ``ntrees`` ints: pass to :class:`ChimeTransferMatrix`.
    - ``freq_lo``, ``freq_hi`` (float) -- the band, in MHz: pass to
      :class:`ChimeVarianceRingbuf`.
    - ``nt_chunk`` (int) -- data samples per chunk (``time_samples_per_chunk``): the record's
      ``nt_chunk``.
    - ``max_delay`` (int) -- the longest sweep the estimators evaluate, in data samples, the
      largest ``(t_pad + dm_offset + ndm) * dsfac``: the record's ``max_delay``.
    - ``wt_shapes`` -- list of ``ntrees`` tuples, ``(1, ndm_wt, nt_wt, N, P)``: the shape of
      :meth:`weights`, which is ``ChimeDedisperser.wt_shapes``.
    - ``ndm_out`` -- list of ``ntrees`` ints: the rows of ``coarse_snr``, and of :meth:`mask_rows`.


    """

    def __init__(self, config, *, nclip0=32):
        """Read the geometry of every tree of 'config'. Needs no GPU.

        Parameters
        ----------
        config : DedispersionConfig
            One frequency zone, and no early triggers. Only its geometry matters.
        nclip0 : int, optional
            ``nclip`` of the tree with ``primary_tree_index = 0`` (bonsai's
            ``variance_est_nclip``). The downsampled trees get 0.
        """
        from ..pirate_pybind11 import DedispersionPlan

        config.validate()

        if len(config.zone_nfreq) != 1:
            raise ValueError(f'ChimeTreeAdapter: expected one frequency zone, got {len(config.zone_nfreq)}'
                             f' (the variance record assumes a single linear band)')
        net = [int(pt.num_early_triggers) for pt in config.primary_trees]
        if any(net):
            raise ValueError(f'ChimeTreeAdapter: expected no early triggers, got num_early_triggers={net}'
                             f' (an early-trigger tree\'s output time refers to the bottom of its own band)')

        # The minimal plan: no ring buffer, no kernels, no GPU.
        plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
        trees = plan.trees           # plan.trees builds a new list on each access
        nclip0 = int(nclip0)

        self.config = config
        self.ntrees = len(trees)
        self.freq_lo = float(config.zone_freq_edges[0])
        self.freq_hi = float(config.zone_freq_edges[-1])
        self.nt_chunk = int(config.time_samples_per_chunk)
        self.nclip = []
        self.wt_shapes = []
        self._kwargs = []
        self.ndm_out = []

        for (itree, tree) in enumerate(trees):
            g = int(tree.primary_tree_index)
            ndm = 1 << int(tree.tree_rank)
            nclip = nclip0 if (g == 0) else 0

            if not (0 <= nclip < ndm):
                raise ValueError(f'ChimeTreeAdapter: tree {itree} has ndm={ndm}, so it needs 0 <= nclip0 < {ndm},'
                                 f' got nclip0={nclip0}')

            # The downsampled tree's offset is the 'dhi += ndm_out * 2^K' of
            # DedispersionPlan::decode_argmax(), and the 'd0' of compute_steady_state_it0().
            self._kwargs.append(dict(ndm=ndm, nt_iter=int(tree.nt_ds), t_pad=4 * int(tree.primary_tree.max_width),
                                     dsfac=float(1 << g), nclip=nclip, dm_offset=(ndm if (g > 0) else 0)))
            self.nclip.append(nclip)
            self.wt_shapes.append((1, int(tree.ndm_wt), int(tree.nt_wt), int(tree.frequency_subbands.N),
                                   int(tree.nprofiles)))
            self.ndm_out.append(int(tree.ndm_out))

        self.max_delay = max(int((kw['t_pad'] + kw['dm_offset'] + kw['ndm']) * kw['dsfac']) for kw in self._kwargs)

    def estimator_kwargs(self, itree):
        """The :class:`ChimeVarianceEstimator` arguments for tree 'itree', but T and the record.

        A new dict with keys ``ndm``, ``nt_iter``, ``t_pad``, ``dsfac``, ``nclip`` and
        ``dm_offset``. The estimator's tuning arguments keep their defaults."""
        return dict(self._kwargs[self._check_itree(itree, 'estimator_kwargs')])

    def weights(self, itree, est):
        """The peak-finding weights of tree 'itree', from the estimator's last update.

        They are for the next chunk.

        Weight cell ``i`` gets ``est.interpolate()`` at its centre, ``i*k + (k-1)/2`` with
        ``k = ndm // ndm_wt``, for each (subband, profile); and 0 where ``est.interpolate()``
        is 0 at any DM index of the cell, or where the centre's value is negative (see the
        class docstring). The same over the chunk's ``nt_wt`` time cells.

        Parameters
        ----------
        itree : int
            The tree.
        est : ChimeVarianceEstimator
            Its estimator, built with :meth:`estimator_kwargs` and a T of the tree's shape.

        Returns
        -------
        numpy.ndarray
            Shape ``wt_shapes[itree]``, i.e. ``(1, ndm_wt, nt_wt, N, P)``, float32. A
            read-only view (``np.broadcast_to``) over the time axis.

        """
        itree = self._check_estimator(itree, est, 'weights')
        (_, ndm_wt, nt_wt, N, P) = self.wt_shapes[itree]
        k = est.ndm // ndm_wt

        w = est.interpolate(np.arange(ndm_wt) * k + 0.5 * (k - 1))     # (ndm_wt, N, P)

        # interpolate() gives 0 at a DM index where either bin it interpolates from has a zero
        # weight. Over a cell, those bins are the range that trigger_mask() maps the cell to.
        flags = (est.omega > 0).reshape(est.nbins, N * P)
        w[est.trigger_mask(ndm_wt, flags=flags).reshape(ndm_wt, N, P)] = 0.0

        # The extrapolation below the first bin's centre can be negative (class docstring).
        np.maximum(w, 0.0, out=w)

        w = w.astype(np.float32)
        return np.broadcast_to(w[None, :, None], self.wt_shapes[itree])

    def mask_rows(self, itree, est, flags=None):
        """The rows of tree 'itree''s ``coarse_snr`` to zero, from the estimator's last update.

        For this chunk: True where any (subband, profile) of a DM bin that the row's DM indices interpolate
        from has weight 0. Or, with ``flags``, before the update is finished.

        Parameters
        ----------
        itree : int
            The tree.
        est : ChimeVarianceEstimator
            Its estimator, as in :meth:`weights`.
        flags : array_like, optional
            What :meth:`ChimeVarianceEstimator.predict` has returned for this chunk: which (DM bin, subband,
            profile) have a stable prediction. The result is then the same as after
            :meth:`ChimeVarianceEstimator.finish`, unless the measured variance ``m`` is exactly 0
            somewhere: the weight is then 0, and more rows can be masked.

        Returns
        -------
        numpy.ndarray
            Shape ``(ndm_out,)``, bool, True = zero the row.
        """
        itree = self._check_estimator(itree, est, 'mask_rows')
        flags = (est.omega > 0) if (flags is None) else np.asarray(flags, dtype=bool)
        if flags.shape != est.omega.shape:
            raise ValueError(f'ChimeTreeAdapter.mask_rows(): expected flags of shape {est.omega.shape}, got {flags.shape}')
        flags = flags.all(axis=(1, 2))[:, None]
        return est.trigger_mask(self.ndm_out[itree], flags=flags)[:, 0]

    def _check_itree(self, itree, where):
        itree = int(itree)
        if not (0 <= itree < self.ntrees):
            raise ValueError(f'ChimeTreeAdapter.{where}(): expected 0 <= itree < {self.ntrees}, got {itree}')
        return itree

    def _check_estimator(self, itree, est, where):
        """Raises unless 'est' is an estimator for tree 'itree'. Returns itree as an int."""
        itree = self._check_itree(itree, where)
        if not isinstance(est, ChimeVarianceEstimator):
            raise TypeError(f'ChimeTreeAdapter.{where}(): expected a ChimeVarianceEstimator, got {type(est).__name__}')

        kw = self._kwargs[itree]
        (_, _, _, N, P) = self.wt_shapes[itree]
        want = dict(ndm=kw['ndm'], nclip=kw['nclip'], dm_offset=kw['dm_offset'], nspec=N, nprof=P)
        got = {key: getattr(est, key) for key in want}
        if got != want:
            raise ValueError(f'ChimeTreeAdapter.{where}(): the estimator does not match tree {itree}: expected'
                             f' {want}, got {got}')
        return itree
