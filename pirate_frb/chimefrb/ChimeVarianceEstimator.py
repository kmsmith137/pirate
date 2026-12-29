"""ChimeVarianceEstimator: the running variance estimator of the old CHIME search, for one tree.

Also the trigger mask that comes with it. A port of the running-variance path of bonsai's
``fine_grained_trigger_state`` (../../extern/bonsai/fine_grained_trigger_state.cpp), described
in notes/chimefrb.tex, sections 8 (normalization) and 9 (the trigger mask).

Three spot checks compare this file with bonsai: estimator_steps/ (one helper at a time),
trigger_mask/, and running_estimator/ (the whole loop), in misc/chimefrb/spot_checks/.
"""

import numpy as np

from .ChimeVarianceRingbuf import ChimeVarianceRingbuf, make_delim


class ChimeVarianceEstimator:
    """Bonsai's running variance estimator, for one tree (notes/chimefrb.tex, section 8).

    Once per tree iteration, it turns the measured mean square of the unnormalized peak-finder output
    into weights Omega that normalize it to unit variance.

    The weights live on a grid of DM bins (``bin_edges``), a spectator axis and a profile axis,
    shape ``(nbins, nspec, nprof)``. Every element is estimated independently. The two last
    axes differ only in the trigger mask, which reduces over profiles and keeps the spectator
    axis. In bonsai, ``nspec`` is the spectral index and ``nprof`` the peak-finding profile.

    In each iteration (:meth:`update`), the estimator predicts the variance in each DM bin from
    the variance record (a :class:`ChimeVarianceRingbuf`, shared by the beam's trees) and the
    transfer matrix T, compares the prediction with the measurement, and takes the median of
    the ratio over the recent iterations in which the prediction was stable. Where it was not
    stable for long enough, or there is no prediction yet (startup), or no data, the weight is
    0, meaning "no reliable estimate". Unlike bonsai, the class applies nothing: the caller
    multiplies by the weights (:meth:`interpolate` gives them per DM) and zeroes the masked
    triggers (:meth:`trigger_mask`).

    An iteration can be done in two parts, :meth:`predict` and :meth:`finish`, if something must be known
    before the measurement is there: which predictions are stable.

    The weights from iteration ``l`` are meant for iteration ``l+1``'s peak finding, since
    ``l``'s outputs were computed before its measurement. The trigger mask from iteration ``l``
    applies to iteration ``l``'s own triggers, which closes that gap.

    Timing, in bonsai's convention: iteration ``l`` dedisperses the tree samples
    ``[l*nt_iter, (l+1)*nt_iter)``, and since the tree's output lags its input by ``t_pad``
    samples, its outputs are pulses that reach the bottom of the band at times
    ``[l*nt_iter - t_pad, (l+1)*nt_iter - t_pad)``. One tree sample is ``dsfac`` data samples.
    DM index ``d`` is a delay of ``dm_offset + d`` tree samples across the band. ``dm_offset``
    is 0 in bonsai, whose trees all start at DM 0, but not in pirate's downsampled trees
    (:class:`ChimeTreeAdapter` gives each tree's arguments).

    Typically one of the ``estimators`` of a :class:`BonsaiSnrmapWeights`. To construct one for
    tree ``i`` of a config::

        est = ChimeVarianceEstimator(ctm.T[i], vrb, **adapter.estimator_kwargs(i))

    with ``ctm`` a :class:`ChimeTransferMatrix`, ``vrb`` a :class:`ChimeVarianceRingbuf` and
    ``adapter`` a :class:`ChimeTreeAdapter`.

    Attributes (read-only):

    - ``T`` -- the transfer matrix, shape ``(nfreq_bins, nbins, nspec, nprof)``, float64.
    - ``vrb`` -- the :class:`ChimeVarianceRingbuf`.
    - ``ndm``, ``nt_iter``, ``t_pad``, ``dsfac``, ``nclip``, ``dm_offset``, ``nt_min``,
      ``nt_max``, ``stability_threshold`` -- the constructor arguments.
    - ``nbins``, ``nspec``, ``nprof`` (int) -- read from the shape of T.
    - ``bin_edges`` -- shape ``(nbins+1,)``, int64: DM bin ``b`` is the DM indices
      ``bin_edges[b] <= d < bin_edges[b+1]``. Equal-sized bins covering ``[nclip, ndm)``
      (bonsai's ``make_delim``).
    - ``niter`` (int) -- finished iterations so far (bonsai's ``ntransforms_so_far``).
    - ``omega`` -- shape ``(nbins, nspec, nprof)``, float64: the weights from the last
      :meth:`update`, initially zero.
    - ``vhat`` -- shape ``(nbins, nspec, nprof, 2)``, float64: the last update's prediction of
      the variance, ``(vhat^-, vhat^+)`` in the last axis (notes/chimefrb.tex, section 8.2).
      Zero where there was no prediction: the bin's sweeps reach back past the start of the
      stream, or ``m`` was 0. Initially zero.

    ``omega`` and ``vhat`` are new arrays at every update, so a reference to one stays valid.

    """

    def __init__(self, T, vrb, ndm, *, nt_iter, t_pad, dsfac, nclip=32, dm_offset=0, nt_min=5,
                 nt_max=11, stability_threshold=0.2):
        """Create an estimator for one tree, with all weights zero.

        The defaults are CHIME's production values, and the bonsai config parameter is named in
        parentheses.

        Parameters
        ----------
        T : array_like
            The transfer matrix (``rv_transfer``), shape ``(nfreq_bins, nbins, nspec, nprof)``,
            finite and ``>= 0``: the predicted variance in each DM bin is ``T`` contracted with
            the variance record over its first axis (notes/chimefrb.tex, section 8.1). The
            first axis must match ``vrb.nfreq_bins``, and the others set ``nbins``, ``nspec``
            and ``nprof``.
        vrb : ChimeVarianceRingbuf
            The beam's variance record (bonsai's ``rfi_mask_filler``).
        ndm : int
            DM indices in the tree (``tree_size``).
        nt_iter : int
            Tree samples per iteration (``nt_tree``).
        t_pad : int
            Tree samples by which the tree's output lags its input (``nt_ftree_pad``).
        dsfac : float
            Data samples per tree sample (``nds / nups``).
        nclip : int, optional
            The lowest ``nclip`` DM indices are left out of the bins (``variance_est_nclip``).
            Needs ``ndm - nclip >= nbins``.
        dm_offset : int, optional
            DM index ``d`` sweeps ``dm_offset + d`` tree samples across the band (``>= 0``).
            Bonsai has no such parameter: its trees all start at DM 0. Only the sweeps and the
            startup rule use it; :meth:`interpolate`, :meth:`bin_flags` and
            :meth:`trigger_mask` take the tree's own DM index.
        nt_min, nt_max : int, optional
            Fewest and most iterations in the median (``variance_nt_min``,
            ``variance_nt_max``), with ``1 <= nt_min <= nt_max``. An even ``nt_min == nt_max``
            is an error, as in bonsai: the run length is rounded down to an odd number, so it
            could never reach ``nt_min``.
        stability_threshold : float, optional
            The prediction is stable over a run of iterations if its largest value is less
            than ``1 + stability_threshold`` times its smallest
            (``variance_stability_threshold``).
        """
        if not isinstance(vrb, ChimeVarianceRingbuf):
            raise TypeError(f'ChimeVarianceEstimator: expected vrb to be a ChimeVarianceRingbuf, got {type(vrb).__name__}')

        T = np.array(T, dtype=np.float64)    # a copy
        if (T.ndim != 4) or (T.shape[0] != vrb.nfreq_bins) or (min(T.shape) < 1):
            raise ValueError(f'ChimeVarianceEstimator: expected T of shape (nfreq_bins={vrb.nfreq_bins}, nbins,'
                             f' nspec, nprof), got {T.shape}')
        if not np.all(np.isfinite(T) & (T >= 0)):
            raise ValueError('ChimeVarianceEstimator: expected T to be finite and >= 0')

        (ndm, nt_iter, t_pad, nclip, dm_offset) = (int(ndm), int(nt_iter), int(t_pad), int(nclip), int(dm_offset))
        (nt_min, nt_max) = (int(nt_min), int(nt_max))
        (dsfac, stability_threshold) = (float(dsfac), float(stability_threshold))
        nbins = T.shape[1]

        if (nclip < 0) or (ndm - nclip < nbins):
            raise ValueError(f'ChimeVarianceEstimator: expected 0 <= nclip and ndm - nclip >= nbins, got'
                             f' ndm={ndm}, nclip={nclip}, nbins={nbins}')
        if (nt_iter < 1) or (t_pad < 0) or (dm_offset < 0) or not (0 < dsfac < np.inf):
            raise ValueError(f'ChimeVarianceEstimator: expected nt_iter >= 1, t_pad >= 0, dm_offset >= 0 and'
                             f' dsfac > 0, got nt_iter={nt_iter}, t_pad={t_pad}, dm_offset={dm_offset},'
                             f' dsfac={dsfac}')
        if not (1 <= nt_min <= nt_max):
            raise ValueError(f'ChimeVarianceEstimator: expected 1 <= nt_min <= nt_max, got nt_min={nt_min}, nt_max={nt_max}')
        if (nt_min == nt_max) and (nt_max % 2 == 0):
            raise ValueError(f'ChimeVarianceEstimator: nt_min == nt_max must be odd, got {nt_max} (the run length'
                             f' is rounded down to an odd number, so it could never reach nt_min)')
        if not (0 < stability_threshold < np.inf):
            raise ValueError(f'ChimeVarianceEstimator: expected stability_threshold > 0, got {stability_threshold}')

        self.T = T
        self.vrb = vrb
        self.ndm = ndm
        self.nt_iter = nt_iter
        self.t_pad = t_pad
        self.dsfac = dsfac
        self.nclip = nclip
        self.dm_offset = dm_offset
        self.nt_min = nt_min
        self.nt_max = nt_max
        self.stability_threshold = stability_threshold
        (self.nbins, self.nspec, self.nprof) = T.shape[1:]
        self.bin_edges = make_delim(nclip, ndm, nbins)
        self.niter = 0

        shape = (self.nbins, self.nspec, self.nprof)
        self.omega = np.zeros(shape)
        self.vhat = np.zeros(shape + (2,))

        # Ring buffers over the last nt_max iterations, iteration l in row (l % nt_max). As
        # in notes/chimefrb.tex, section 8: _vbuf holds the predictions (vhat^-, vhat^+) in its
        # last axis, and _wbuf the ratio r = sqrt(vhat/m). Rows not yet written are zero.
        self._vbuf = np.zeros((nt_max,) + shape + (2,))
        self._wbuf = np.zeros((nt_max,) + shape)
        self._predicted = False       # True between predict() and finish()

    def update(self, m):
        """One iteration of the estimator (bonsai's ``process_variance()``).

        This is :meth:`predict`, then :meth:`finish`. Returns the new weights, which are also stored as
        ``omega``.

        Before the call, the variance record must cover this iteration's outputs: it must hold
        every chunk up to the one that contains data sample
        ``dsfac * ((niter+1) * nt_iter - t_pad)``. In bonsai's cadence, where a chunk holds a
        whole number of iterations, that is the chunk containing this iteration. The record
        must also still hold the oldest chunk the sweeps reach (see the
        :class:`ChimeVarianceRingbuf` constructor). Otherwise
        :meth:`ChimeVarianceRingbuf.eval` raises, and the estimator is left unchanged.

        Parameters
        ----------
        m : array_like
            Shape ``(nbins, nspec, nprof)``, finite and ``>= 0``: the measured mean square of
            the unnormalized peak-finder output in this iteration, in the units that T
            predicts. For each DM bin it is the mean over the bin's DM indices of the mean over
            the iteration's output samples. (In bonsai, ``wtmp / ndm``.) Where ``m`` is 0 (no
            data), the iteration counts as unstable.

        Returns
        -------
        numpy.ndarray
            ``omega``, shape ``(nbins, nspec, nprof)``.

        """
        m = self._checked_m(m)
        self.predict()
        return self.finish(m)

    def predict(self):
        """The first part of an iteration: predicts the variance of its outputs.

        The prediction uses the variance record only. See :meth:`update` for what the record must cover. If
        this raises, then the estimator is left unchanged.

        Returns
        -------
        numpy.ndarray
            Shape ``(nbins, nspec, nprof)``, bool: True where the predictions have been stable for at least
            ``nt_min`` iterations, this one included. Where ``m`` is positive, this is where
            :meth:`finish` will give a nonzero weight. (Where ``m`` is 0, the weight will be 0.)

        """
        if self._predicted:
            raise RuntimeError('ChimeVarianceEstimator.predict(): called twice, without finish() in between')
        self._update_vbuf()
        self._predicted = True
        return self._stable_run() >= self.nt_min

    def finish(self, m):
        """The second part of an iteration: compares the measurement with the prediction.

        Compares the measurement ``m`` (see :meth:`update`) with the prediction from :meth:`predict`, and
        moves on to the next iteration. Returns the new weights, which are also stored as
        ``omega``."""
        m = self._checked_m(m)
        if not self._predicted:
            raise RuntimeError('ChimeVarianceEstimator.finish(): predict() must be called first')

        # (Bonsai does an iteration's three steps, _update_vbuf() in predict() and the two here, bin by
        # bin. The bins are independent, so the order does not matter.)
        self._update_wbuf(m)
        self.omega = self._median_weights()
        self.vhat = self._vbuf[self.niter % self.nt_max].copy()
        self.niter += 1
        self._predicted = False
        return self.omega

    def _checked_m(self, m):
        m = np.asarray(m, dtype=np.float64)
        if m.shape != self.omega.shape:
            raise ValueError(f'ChimeVarianceEstimator: expected m of shape {self.omega.shape}, got {m.shape}')
        if not np.all(np.isfinite(m) & (m >= 0)):
            raise ValueError('ChimeVarianceEstimator: expected m to be finite and >= 0')
        return m

    def interpolate(self, dm):
        """The weights at arbitrary DM positions, interpolated linearly from the bins.

        (Bonsai's ``_rv_update_wt()``, which evaluates this at every integer DM index.)

        The bin values sit at the bin centers. A DM position gets weight 0 if either of the two
        bins it interpolates from has weight 0. Below the center of the first bin, the line
        through the first two bins is extrapolated, but only down to the bin's lower edge,
        ``nclip``: the positions below ``nclip`` get the value at ``nclip``. Above the center
        of the last bin, the weight is the last bin's.

        Parameters
        ----------
        dm : array_like
            DM positions in units of the tree's DM index, ``0 <= dm <= ndm``, any shape.

        Returns
        -------
        numpy.ndarray
            Shape ``dm.shape + (nspec, nprof)``, float64.
        """
        dm = np.asarray(dm, dtype=np.float64)
        if not np.all((dm >= 0) & (dm <= self.ndm)):
            raise ValueError(f'ChimeVarianceEstimator.interpolate(): expected 0 <= dm <= ndm={self.ndm}')

        x = self._bin_coordinate(dm)
        b0 = self._lower_bin(x)
        b1 = np.minimum(b0 + 1, self.nbins - 1)
        dx = (x - b0)[..., None, None]

        (w0, w1) = (self.omega[b0], self.omega[b1])
        return np.where((w0 > 0) & (w1 > 0), (1.0 - dx) * w0 + dx * w1, 0.0)

    def bin_flags(self):
        """Which bins have a reliable estimate, per spectator index.

        Shape ``(nbins, nspec)``, True if ``omega > 0`` for every profile. This is the intended rule
        of notes/chimefrb.tex, section 9, not the one bonsai implements (see :meth:`trigger_mask`).
        """
        return np.all(self.omega > 0, axis=2)

    def trigger_mask(self, ndm_coarse, flags=None):
        """The coarse trigger cells to zero in this iteration (notes/chimefrb.tex, section 9).

        A cell is masked if any DM bin that its DM indices interpolate from
        (:meth:`interpolate`) is flagged as unreliable.

        Coarse cell ``i`` holds the DM indices ``i*k <= d < (i+1)*k``, with ``k = ndm //
        ndm_coarse``. The mask applies to the triggers of the iteration of the last
        :meth:`update`.

        Bonsai's ``_rv_mask_triggers()`` makes the same bin-range mapping, but reads its flags
        with the wrong stride (section 9 of the note), so its mask differs. Pass ``flags`` to
        apply the mapping to flags of your own, e.g. bonsai's for a comparison, or
        ``bin_flags().all(axis=1, keepdims=True)`` to mask a cell for all spectator indices
        together.

        Parameters
        ----------
        ndm_coarse : int
            Coarse DM cells, a divisor of ``ndm``.
        flags : array_like, optional
            Shape ``(nbins, n)``, bool, True where the bin is reliable. The default is
            :meth:`bin_flags`.

        Returns
        -------
        numpy.ndarray
            Shape ``(ndm_coarse, n)``, bool, True where the cell is masked.
        """
        ndm_coarse = int(ndm_coarse)
        if (ndm_coarse < 1) or (self.ndm % ndm_coarse != 0):
            raise ValueError(f'ChimeVarianceEstimator.trigger_mask(): expected ndm_coarse to divide ndm={self.ndm},'
                             f' got {ndm_coarse}')

        flags = self.bin_flags() if (flags is None) else np.asarray(flags, dtype=bool)
        if (flags.ndim != 2) or (flags.shape[0] != self.nbins):
            raise ValueError(f'ChimeVarianceEstimator.trigger_mask(): expected flags of shape (nbins={self.nbins}, n),'
                             f' got {flags.shape}')

        # The DM indices of a cell interpolate from the bins [bmin, bmax]: from the lower bin
        # of its first index to the upper bin of its last.
        k = self.ndm // ndm_coarse
        d0 = np.arange(ndm_coarse) * k
        bmin = self._lower_bin(self._bin_coordinate(d0))
        bmax = np.minimum(self._lower_bin(self._bin_coordinate(d0 + k - 1)) + 1, self.nbins - 1)

        # Count the unreliable bins in [bmin, bmax] with a cumulative sum over bins.
        nbad = np.concatenate([np.zeros((1, flags.shape[1]), dtype=np.int64),
                               np.cumsum(~flags, axis=0)])
        return (nbad[bmax + 1] - nbad[bmin]) > 0

    def _bin_coordinate(self, dm):
        """The position of DM 'dm' on the axis of bins, on which bin b's center is at b.

        As in bonsai, positions below nclip are moved up to nclip (where x = -0.5).

        For an integer 'dm', the result is exact whenever it is an integer or a half-integer,
        so a DM index exactly at a bin center is assigned to the bins on the same side as in
        exact arithmetic. (Bonsai computes it in float32, and can land on either side.)"""
        return np.maximum(dm - self.nclip, 0) * self.nbins / (self.ndm - self.nclip) - 0.5

    def _lower_bin(self, x):
        """The lower of the two bins that position 'x' interpolates from.

        0 below the first bin's center (bonsai's int(x), for x >= -0.5)."""
        return np.floor(np.maximum(x, 0)).astype(np.int64)

    # The three steps of an iteration, split so that the spot check estimator_steps/ can run each
    # one on a state of its own choosing (bonsai's _rv_update_vbuf(), _rv_update_wbuf() and
    # _rv_update_wmedian()). Each works on ring-buffer row (niter % nt_max).

    def _update_vbuf(self):
        """The predictions (vhat^-, vhat^+) for this iteration.

        They are the transfer matrix, applied to the smallest and largest record values that the
        bin's sweeps cross. Zero for a bin whose sweeps reach back past the start of the stream."""

        # The DM indices that are complete, i.e. whose sweeps for this iteration's first output
        # sample start at or after time 0. Index d sweeps (dm_offset + d) tree samples.
        ndm_valid = np.clip(self.niter * self.nt_iter - self.t_pad + 1 - self.dm_offset, 0, self.ndm)
        valid = (self.bin_edges[1:] <= ndm_valid)
        vbuf = np.zeros(self.omega.shape + (2,))

        if np.any(valid):
            # Four sweeps per bin bracket the outputs: the bin's two DM edges (bin_edges[b],
            # and bin_edges[b+1], which is the next bin's first index), at the iteration's
            # first output sample and one past its last.
            edges = self.dm_offset + self.bin_edges
            ns_d = self.dsfac * np.stack([edges[:-1][valid], edges[1:][valid]], axis=1)
            ns_f = self.dsfac * (self.niter * self.nt_iter - self.t_pad + np.array([0, self.nt_iter]))
            v = self.vrb.eval_sweep(ns_d[:, :, None], ns_f)       # (nvalid, 2, 2, nfreq_bins, 2)
            vmin = np.min(v[..., 0], axis=(1, 2))                 # (nvalid, nfreq_bins)
            vmax = np.max(v[..., 1], axis=(1, 2))

            T = self.T[:, valid]                                  # (nfreq_bins, nvalid, nspec, nprof)
            vbuf[valid, ..., 0] = np.einsum('fbsp,bf->bsp', T, vmin)
            vbuf[valid, ..., 1] = np.einsum('fbsp,bf->bsp', T, vmax)

        self._vbuf[self.niter % self.nt_max] = vbuf

    def _update_wbuf(self, m):
        """The ratio r = sqrt(vhat/m), with vhat = (vhat^- + vhat^+)/2.

        Where m = 0, r = 0 and the predictions are zeroed too, which makes the iteration
        unstable."""

        slot = self.niter % self.nt_max
        live = (m > 0)
        self._vbuf[slot][~live] = 0.0

        vhat = 0.5 * (self._vbuf[slot, ..., 0] + self._vbuf[slot, ..., 1])
        self._wbuf[slot] = np.sqrt(np.divide(vhat, m, out=np.zeros_like(m), where=live))

    def _recent_rows(self):
        """The ring-buffer rows written so far, the current iteration's included, most recent first."""
        nt = min(self.niter + 1, self.nt_max)
        return (self.niter - np.arange(nt)) % self.nt_max

    def _stable_run(self):
        """The length of the current run of iterations with a stable prediction.

        That is, of the longest run of iterations, ending at the current one, in which the prediction was
        stable: shape (nbins, nspec, nprof), int. It is rounded down to an odd number."""

        v = self._vbuf[self._recent_rows()]           # (nt, nbins, nspec, nprof, 2)

        # The run of length k+1 is stable if max(vhat^+) < (1 + threshold) * min(vhat^-) over
        # it. The test is strict, so it fails where both are zero (no prediction, or no data).
        vmin = np.minimum.accumulate(v[..., 0], axis=0)
        vmax = np.maximum.accumulate(v[..., 1], axis=0)
        stable = np.logical_and.accumulate(vmax < (1.0 + self.stability_threshold) * vmin, axis=0)
        nstable = np.sum(stable, axis=0)

        # Rounded down to an odd length, so that the median is one of the values.
        nstable -= ((nstable > 0) & (nstable % 2 == 0))
        return nstable

    def _median_weights(self):
        """The weights from the ring buffers: Omega = median(r) / sqrt(vhat).

        The median is over the longest stable run of iterations ending at the current one. Omega is
        0 if the run is too short."""

        rows = self._recent_rows()
        nt = len(rows)
        w = self._wbuf[rows]                          # (nt, nbins, nspec, nprof)
        v = self._vbuf[rows[0]]                       # (nbins, nspec, nprof, 2)
        nstable = self._stable_run()
        ok = (nstable >= self.nt_min)

        # Median of the first 'nstable' values of r: the others are replaced by +inf, which
        # sorts them to the end.
        w = np.where(np.arange(nt).reshape(-1, 1, 1, 1) < nstable, w, np.inf)
        w = np.sort(w, axis=0)
        med = np.take_along_axis(w, (nstable // 2)[None], axis=0)[0]

        vhat = 0.5 * (v[..., 0] + v[..., 1])
        omega = np.zeros(self.omega.shape)
        omega[ok] = med[ok] / np.sqrt(vhat[ok])
        return omega
