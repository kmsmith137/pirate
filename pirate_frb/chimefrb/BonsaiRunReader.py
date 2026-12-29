"""BonsaiRunReader: reads a run directory of misc/chimefrb/02-run-oldpipe.py.

That script runs the old CHIME search (its RFI chain and bonsai) offline.

Needs only numpy: reading a run does not need the old pipeline built. The module function
trigger_mask_percentage() is bonsai's trigger-mask statistic, which 02-run-oldpipe.py also
saves in the run's manifest.
"""

import copy
import json
import os

import numpy as np

from .ChimeRunReader import _first_chunks, _read_files_txt
from .TreeGeometry import TreeGeometry


# Bonsai's peak-finding kernels (bonsai/peak_finders.cpp, peak_finder_params), in the tree's
# samples. A profile's effective width is its area over its peak. The run directory does not
# record the kernel's name, so it is inferred from the number of profiles (npf); "ab4" is
# bonsai's default, and the only 4-profile kernel any of our configs has used.
_BONSAI_PEAK_FINDERS = {4: ('ab4', ((1,), (1, 1), (1, 3, 1), (1, 2, 2, 1))),
                        2: ('boxcar2', ((1,), (1, 1))),
                        1: ('raw', ((1,),))}


def trigger_mask_percentage(triggers, cell_dt, tmin=0.0):
    """Bonsai's trigger mask after the burn-in, as percentages of coarse trigger cells.

    Computed from its triggers: bonsai sets a trigger to exactly zero where its trigger mask zeroes
    it (and where it has no estimate yet).

    'triggers' has one array per tree, as :meth:`BonsaiRunReader.triggers` gives it, and
    'cell_dt' each tree's COARSE_TRIGGER_DT in seconds; only the time samples whose cell centre
    is at least 'tmin' seconds into the run are counted. Bonsai masks each spectral-index trial
    separately, so the result (a dict) has two counts, each with 'trees' (one percentage per
    tree) and 'all' (over every tree's cells):

    - 'any_trial': the (DM row, time) cells where some trial is zero, each row counted from the
      time every trial has had a nonzero trigger. This is the counterpart of pirate's rule
      (:meth:`ChimeRunReader.trigger_mask_percentage`), which zeroes a row if any subband has
      no estimate.
    - 'per_trial': the (DM row, trial, time) cells that are zero, each (row, trial) counted from
      its own first nonzero trigger (the trials can start at different times).

    'rows_never_live' counts the rows with no nonzero trigger in any trial, which are left out.
    A percentage is None where nothing is counted.
    """
    pct = lambda m, n: (100.0 * m / n) if n else None
    tot = {'any_trial': [0, 0], 'per_trial': [0, 0]}
    per_tree = {'any_trial': [], 'per_trial': []}
    never = 0
    for (a, dt) in zip(triggers, cell_dt):
        (nchunks, ndm, nsm, nbeta, ntc) = a.shape
        ntime = nchunks * ntc
        late = (np.arange(ntime) + 0.5) * dt >= tmin                     # (ntime,)
        counts = {'any_trial': [0, 0], 'per_trial': [0, 0]}
        for d0 in range(0, ndm, 256):                                    # blocks of rows, to bound memory
            z = np.asarray(a[:, d0:d0+256]) == 0                         # (nchunks, nd, nsm, nbeta, ntc)
            z = np.moveaxis(z, 0, 3).reshape(z.shape[1], nsm * nbeta, ntime)    # (nd, ntrials, ntime)
            t = np.arange(ntime)
            first = np.where((~z).any(axis=2), (~z).argmax(axis=2), ntime)    # (nd, ntrials)
            after = (t[None, None, :] >= first[:, :, None]) & late[None, None, :]
            both = (t[None, :] >= first.max(axis=1)[:, None]) & late[None, :]
            counts['per_trial'][0] += int(np.count_nonzero(z & after))
            counts['per_trial'][1] += int(np.count_nonzero(after))
            counts['any_trial'][0] += int(np.count_nonzero(z.any(axis=1) & both))
            counts['any_trial'][1] += int(np.count_nonzero(both))
            never += int(np.count_nonzero((first == ntime).all(axis=1)))
        for k in counts:
            per_tree[k].append(pct(*counts[k]))
            tot[k][0] += counts[k][0]
            tot[k][1] += counts[k][1]
    ret = {k: {'trees': per_tree[k], 'all': pct(*tot[k])} for k in tot}
    ret['rows_never_live'] = never
    return ret


class BonsaiRunReader:
    """Reads a run directory of the old pipeline's search of one beam of saved data.

    The run directory is written by misc/chimefrb/02-run-oldpipe.py. The arrays are memory-mapped,
    so opening a run is cheap; the trigger files are 3.8 GB per 13-minute beam. Usage::

        run = BonsaiRunReader('/scratch/oldpipe_runs/frb_B0458+46_2026-07-08-10-56/beam_0121')
        tm = run.triggers(0)                  # (nchunks, ndm_coarse, nsm, nbeta, nt_coarse_per_chunk)
        t = run.trigger_time(0, c, j)         # arrival time of chunk c's coarse time sample j
        dm = run.trigger_dm(0, idm)           # centre of coarse DM cell idm
        pct = run.trigger_mask_percentage()   # also in run.manifest['trigger_mask_percentage']

    Times are in seconds after FPGA count 0, as in
    ``manifest['time_reference']``; add ``frame0_nano / 1e9`` for a unix time. Chunk c is
    bonsai's c-th chunk of ``nt_chunk`` (4096) samples, and covers the samples
    ``nt_chunk * c, ..., nt_chunk * (c+1) - 1`` of the run; it is pirate's chunk c of the same
    files (:class:`ChimeRunReader`). The README in misc/chimefrb describes the run directory.

    THE COMMON INTERFACE. The accessors that :class:`ChimeRunReader` also has, with the same
    contracts (its docstring lists them), describe bonsai in pirate's terms:

    - Bonsai's trees all start at DM 0, and overlap. A tree's coarse DM cells cover
      ``ndm_coarse * COARSE_TRIGGER_DM`` (slightly more than ``MAX_DM``, the DM of its last fine
      DM index), and its coarse time cells are reported ``trigger_lag_dt`` late (the
      :class:`TreeGeometry`'s ``lag``).
    - A tree's spectral trials are bonsai's spectral-index trials (``nbeta``; the old runner
      requires ``nsm = 1``), each searching the full band. Its profiles are those of bonsai's
      peak finder, downsampled by the tree's ``nds``.
    - Bonsai's triggers are already zero wherever it produces none (its trigger mask, its
      startup), so :meth:`live_triggers` reduces them over the spectral trials and nothing
      else. A trigger's winning profile is not saved.
    - The weights are saved after each chunk, so those in force for chunk c are the saved ones
      of chunk c - 1 (zero for chunk 0). Bonsai interpolates them linearly in DM between its
      weight entries, and zeroes a trigger where either entry is zero; :meth:`weights_at` and
      :meth:`trial_live` follow that rule. The trigger mask is not saved, so :meth:`trial_live`
      reads it from the triggers.

    Attributes (read-only):

    - ``rundir`` -- the directory, and ``manifest`` (dict) -- manifest.json.
    - ``code`` (str) -- ``'bonsai'``.
    - ``deterministic`` (bool) -- False: the mask filler fills masked samples from an
      unseeded generator, so two runs of the same files differ.
    - ``nchunks``, ``nt_chunk``, ``nfreq``, ``ntrees``, ``dt_sample`` -- from the manifest
      (``nchunks`` fewer in a reader made by :meth:`first_chunks`).
    - ``t0`` (float) -- the time of the run's first sample.
    - ``trees`` (list of dict) -- bonsai's own parameters for each tree: ``COARSE_TRIGGER_DT``,
      ``COARSE_TRIGGER_DM``, ``trigger_lag_dt``, ``nt_coarse_per_chunk``, ``ndm_coarse``, ...
    """

    code = 'bonsai'
    deterministic = False

    def __init__(self, rundir):
        self.rundir = os.path.abspath(rundir)
        with open(os.path.join(self.rundir, 'manifest.json')) as f:
            self.manifest = json.load(f)

        m = self.manifest
        self.nchunks = int(m['nchunks'])
        self.nt_chunk = int(m['nt_chunk'])
        self.nfreq = int(m['nfreq'])
        self.ntrees = int(m['ntrees'])
        self.dt_sample = float(m['dt_sample'])
        self.t0 = float(m['time_reference']['t0'])
        self.trees = m['trees']
        self._nchunks_run = self.nchunks  # first_chunks() can make self.nchunks smaller
        self._geometry = [self._make_geometry(i) for i in range(self.ntrees)]

    def _load(self, filename):
        """An npy file of the run directory, memory-mapped, or None if there is no such file.

        Only its first chunks' rows, if the reader reads only those (:meth:`first_chunks`)."""
        path = os.path.join(self.rundir, filename)
        if not os.path.exists(path):
            return None
        return _first_chunks(np.load(path, mmap_mode='r'), self.nchunks, self._nchunks_run, path)

    def _make_geometry(self, itree):
        t = self.trees[itree]
        where = f'BonsaiRunReader: {self.rundir}: tree {itree}'
        if int(t['nsm']) != 1:
            raise ValueError(f'{where}: nsm = {t["nsm"]}, but the old runner saves weights for nsm = 1 only')
        nt_cell = int(round(t['COARSE_TRIGGER_DT'] / self.dt_sample))
        if abs(nt_cell * self.dt_sample - t['COARSE_TRIGGER_DT']) > 1e-6 * t['COARSE_TRIGGER_DT']:
            raise ValueError(f'{where}: COARSE_TRIGGER_DT = {t["COARSE_TRIGGER_DT"]} is not a whole number of samples')
        if nt_cell * int(t['nt_coarse_per_chunk']) != self.nt_chunk:
            raise ValueError(f'{where}: {t["nt_coarse_per_chunk"]} coarse cells of {nt_cell} samples per chunk,'
                             f' but a chunk is {self.nt_chunk} samples')
        npf = int(t['npf'])
        if npf not in _BONSAI_PEAK_FINDERS:
            raise ValueError(f'{where}: npf = {npf}, which is none of the peak finders the reader knows')
        nds = float(t['nds'])
        widths = tuple(nds * sum(h) / max(h) for h in _BONSAI_PEAK_FINDERS[npf][1])
        band = (float(self.manifest['freq_lo_MHz']), float(self.manifest['freq_hi_MHz']))
        nbeta = int(t['nbeta'])
        return TreeGeometry(dm_min=0.0, dm_max=float(t['ndm_coarse'] * t['COARSE_TRIGGER_DM']), ndm=int(t['ndm_coarse']),
                            nt_cell=nt_cell, nt_per_chunk=int(t['nt_coarse_per_chunk']),
                            lag=float(t['trigger_lag_dt'] / t['COARSE_TRIGGER_DT']), widths=widths,
                            bands=(band,) * nbeta, spectral_index=tuple(range(nbeta)))

    # ------------------------------------------------------------------------------------------
    #
    # The common interface (see the class docstring, and ChimeRunReader's).

    def label(self):
        """One line saying what the run is.

        Gives the code, the bonsai config file, and (to set it beside pirate's labels) that bonsai
        starts cold, has no subbands, and is unseeded."""
        cfg = (self.manifest.get('inputs') or {}).get('bonsai_config') or {}
        name = os.path.basename(cfg['path']) if cfg.get('path') else None
        return ', '.join(['bonsai'] + ([name] if name else []) + ['no prelude', 'no subbands', 'unseeded'])

    def files(self):
        """The data files, in order, as a list of str; None if the run has no ``files.txt``."""
        f = _read_files_txt(self.rundir)
        return None if (f is None) else _first_chunks(f, self.nchunks, self._nchunks_run, f'{self.rundir}/files.txt')

    def freq_range(self):
        """``(freq_lo, freq_hi)``, the band in MHz, from the manifest."""
        return (float(self.manifest['freq_lo_MHz']), float(self.manifest['freq_hi_MHz']))

    def tree_geometry(self, itree):
        """A :class:`TreeGeometry` (see the class docstring)."""
        return self._geometry[itree]

    def live_triggers(self, itree, rows=None):
        """The triggers that bonsai produced, and the spectral-index trial that won each.

        Returns ``(triggers, trial)``: the maximum over the spectral-index trials, ``(nchunks,
        ndm_coarse, nt_coarse_per_chunk)`` float32, and the trial that won, uint8 of the same
        shape. 'rows', a slice of coarse DM rows, reads only those."""
        rows = slice(None) if (rows is None) else rows
        x = np.asarray(self.triggers(itree)[:, rows, 0])                   # (nchunks, nr, nbeta, ntc)
        s = x.argmax(axis=2)
        return (np.take_along_axis(x, s[:, :, None, :], axis=2)[:, :, 0, :], s.astype(np.uint8))

    def winner(self, itree, ichunk, idm, it, s=0):
        """What the run knows about the trial that won one coarse trigger.

        's' is the winning spectral-index trial, from :meth:`live_triggers`. Returns a dict with

        - ``tree``, and ``dm`` and ``time`` (:meth:`trigger_dm`, :meth:`trigger_time`; bonsai
          saves no finer position);
        - ``trials``, the (spectral trial, profile) it may be: trial 's', with every profile of
          the tree, since bonsai saves the maximum over its profiles;
        - ``band``, ``(freq_lo, freq_hi)`` in MHz, the full band.
        """
        g = self._geometry[itree]
        return {'tree': int(itree), 'dm': float(self.trigger_dm(itree, idm)), 'time': float(self.trigger_time(itree, ichunk, it)),
                'trials': [(int(s), p) for p in range(g.nprofiles)], 'band': g.bands[int(s)]}

    def weight_dms(self, itree):
        """The DM of each weight entry of the tree, ``(nent,)``.

        Entry k is at fine DM index ``weight_dm_stride * k + weight_dm_offset``, and fine index j
        is at DM ``j * COARSE_TRIGGER_DM / dm_coarse_graining_factor``."""
        t = self.trees[itree]
        nent = int(self.weights(itree).shape[1])
        j = t['weight_dm_stride'] * np.arange(nent) + t['weight_dm_offset']
        return j * (t['COARSE_TRIGGER_DM'] / t['dm_coarse_graining_factor'])

    def weights_in_force(self, itree):
        """The weights in force for each chunk, ``(nchunks, nent, nbeta, npf)`` float32.

        They are at the DMs :meth:`weight_dms`, and are the saved weights of the previous chunk, zero
        for chunk 0."""
        w = np.asarray(self.weights(itree))                               # (nchunks, nent, nbeta, npf)
        return np.concatenate([np.zeros_like(w[:1]), w[:-1]])

    def _around(self, itree, dms):
        """For each DM, the two weight entries bonsai interpolates between, and the fraction.

        Returns (k0, k1, frac), with the entries clamped at the ends of the tree."""
        e = self.weight_dms(itree)
        k = np.clip(np.searchsorted(e, dms), 1, len(e) - 1)
        frac = np.clip((dms - e[k - 1]) / (e[k] - e[k - 1]), 0.0, 1.0)
        return (k - 1, k, frac)

    def weights_at(self, itree, dms):
        """The weights in force at the given DMs, ``(nchunks, len(dms), nbeta, npf)`` float64.

        By bonsai's rule: linear interpolation between the two weight entries around the DM,
        and zero if either entry is zero. Zero at a DM outside the tree's range."""
        g = self._geometry[itree]
        dms = np.asarray(dms, dtype=np.float64)
        w = self.weights_in_force(itree).astype(np.float64)
        (k0, k1, f) = self._around(itree, dms)
        (x0, x1) = (w[:, k0], w[:, k1])
        f = f[None, :, None, None]
        out = np.where((x0 > 0) & (x1 > 0), (1 - f) * x0 + f * x1, 0.0)
        out[:, (dms < g.dm_min) | (dms >= g.dm_max)] = 0.0
        return out

    def trial_live(self, itree):
        """Where each trial (spectral-index trial, profile) produces triggers, per chunk and DM row.

        ``(nchunks, ndm_coarse, nbeta, npf)`` bool. For True in a coarse DM row and a chunk, two
        things are needed:

        - its weights in force at both weight entries around the row's DM are nonzero (bonsai's
          rule, see :meth:`weights_at`);
        - bonsai's trigger mask leaves the row's triggers for that spectral-index trial: some
          trigger of the row and trial is nonzero in the chunk. The mask of chunk c comes from
          the estimator's update in chunk c, which the weights in force for chunk c (from the
          update in chunk c-1) do not show yet, so it is read from the triggers, which bonsai
          zeroes exactly there (a trigger that is not masked is never exactly zero)."""
        g = self._geometry[itree]
        w = self.weights_in_force(itree) > 0
        (k0, k1, _) = self._around(itree, self.trigger_dm(itree, np.arange(g.ndm)))
        live = w[:, k0] & w[:, k1]                                         # (nchunks, ndm, nbeta, npf)
        tr = self.triggers(itree)
        for d0 in range(0, g.ndm, 256):                                    # blocks of rows, to bound memory
            nz = (np.asarray(tr[:, d0:d0+256, 0]) != 0).any(axis=3)        # (nchunks, nd, nbeta)
            live[:, d0:d0+256] &= nz[:, :, :, None]
        return live

    def live(self, itree):
        """Where every trial of the tree produces triggers (:meth:`trial_live`).

        ``(nchunks, ndm_coarse)`` bool, per chunk and coarse DM row."""
        return self.trial_live(itree).all(axis=(2, 3))

    def record(self):
        """The variance record after each chunk, or None if the run has no ``filler.npy``.

        ``(nchunks, nfreq_bins)`` float64, computed from :meth:`filler` (W and V) by
        :func:`variance_record`, with the run's ``variance_nfreq_bins``."""
        from .ChimeVarianceRingbuf import variance_record
        f = self.filler()
        if f is None:
            return None
        nbins = int(self.manifest['variance_nfreq_bins'])
        return np.stack([variance_record(f[c, 1], f[c, 0], nbins) for c in range(self.nchunks)])

    def trigger_mask_percentage(self, tmin=0.0):
        """Bonsai's trigger mask after the burn-in, as percentages of coarse trigger cells.

        The module function ``trigger_mask_percentage()`` of pirate_frb/chimefrb/BonsaiRunReader.py
        (whose docstring defines them) on this run's triggers. 02-run-oldpipe.py saves the value
        for tmin=0 in ``manifest['trigger_mask_percentage']``."""
        return trigger_mask_percentage([self.triggers(i) for i in range(self.ntrees)],
                                       [t['COARSE_TRIGGER_DT'] for t in self.trees], tmin)

    def first_chunks(self, nchunks):
        """A reader of the same run that reads only its first 'nchunks' chunks and their files.

        It is as if the run had stopped there (:meth:`ChimeRunReader.first_chunks`). Raises
        ValueError unless ``1 <= nchunks <= self.nchunks``."""
        if not (1 <= nchunks <= self.nchunks):
            raise ValueError(f'BonsaiRunReader.first_chunks(): nchunks={nchunks}, expected 1 <= nchunks <= {self.nchunks}')
        ret = copy.copy(self)
        ret.nchunks = int(nchunks)
        return ret

    def filler(self):
        """The mask filler's state after each chunk, or None if the run has no ``filler.npy``.

        Float32, memory-mapped, shape (nchunks, 2, nfreq): the running weight [:, 0] and variance
        [:, 1] of each channel, highest frequency first.
        """
        return self._load('filler.npy')

    def rfimask(self):
        """The old RFI chain's mask for each file, or None for a run made before the runner saved it.

        Uint8, memory-mapped, shape (nfiles, nrfifreq, nt_file // 8), with nfiles = 4 * nchunks: for
        each file, the mask the L1 server would have saved in it, bit-packed the same way (bit i of
        byte j of a row is sample 8j+i, set where unmasked). So a file's ``AssembledChunk.rfi_mask``
        and its row here can be compared byte for byte, as can :meth:`ChimeRunReader.rfimask`.
        """
        return self._load('rfimask.npy')

    # ------------------------------------------------------------------------------------------
    #
    # Bonsai's own.

    def triggers(self, itree):
        """Bonsai's coarse triggers for one tree, float32, memory-mapped.

        Shape (nchunks, ndm_coarse, nsm, nbeta, nt_coarse_per_chunk): bonsai's trigger array for
        each chunk (bonsai::coarse_trigger_set), after the trigger mask. To put time on one axis,
        np.moveaxis(a, 0, -2).reshape(ndm_coarse, nsm, nbeta, -1) (which makes a copy).
        """
        return self._load(f'triggers_tree{itree}.npy')

    def weights(self, itree):
        """Bonsai's trigger weights for one tree after each chunk, float32, memory-mapped.

        Shape (nchunks, tree_size // 64, nbeta, npf). Entry [c, k] is the weight at fine DM index
        64*k + 32 after chunk c (``weight_dm_stride`` and ``weight_dm_offset`` in the tree's
        parameters), so the weight in force for chunk c + 1 (:meth:`weights_in_force`). Zero
        where bonsai's normalization is not ready or not stable.
        """
        return self._load(f'weights_tree{itree}.npy')

    def trigger_time(self, itree, ichunk, it):
        """The arrival time of a pulse at the bottom of the band (400 MHz), from its trigger's indices.

        The trigger is at coarse time index 'it' of chunk 'ichunk', in tree 'itree'. Works on arrays.

        The time is the centre of the coarse time cell, minus bonsai's trigger lag, as in bonsai.hpp
        (the comment above coarse_trigger_set) and bonsai::global_max_tracker.
        """
        t = self.trees[itree]
        n = t['nt_coarse_per_chunk']
        return self.t0 + (np.asarray(ichunk) * n + np.asarray(it) + 0.5) * t['COARSE_TRIGGER_DT'] - t['trigger_lag_dt']

    def trigger_dm(self, itree, idm):
        """The DM at the centre of coarse DM cell 'idm' of tree 'itree'.

        As bonsai::global_max_tracker reports it. Works on arrays."""
        return (np.asarray(idm) + 0.5) * self.trees[itree]['COARSE_TRIGGER_DM']
