"""Reading a run directory of misc/chimefrb/02-run-oldpipe.py: the old CHIME search, run offline.

    import sys; sys.path.insert(0, '<pirate>/misc/chimefrb/oldpipe_runner')
    from read_run import OldpipeRun

    run = OldpipeRun('/scratch/oldpipe_runs/frb_B0458+46_2026-07-08-10-56/beam_0121')
    tm = run.triggers(0)                  # (nchunks, ndm_coarse, nsm, nbeta, nt_coarse_per_chunk)
    t = run.trigger_time(0, c, j)         # arrival time of chunk c's coarse time sample j
    dm = run.trigger_dm(0, idm)           # centre of coarse DM cell idm
    pct = run.trigger_mask_percentage()   # also in run.manifest['trigger_mask_percentage']

Needs only numpy. The arrays are memory-mapped, so opening a run is cheap; the trigger files
are 3.8 GB per 13-minute beam.

Times are in seconds after FPGA count 0 (for a noise run, after its first sample), as in
manifest['time_reference']; add frame0_nano / 1e9 for a unix time. Chunk c is bonsai's c-th
chunk of nt_chunk (4096) samples, and covers the samples nt_chunk * c, ..., nt_chunk * (c+1) - 1
of the run.
"""

import json
import os

import numpy as np


def trigger_mask_percentage(triggers, cell_dt, tmin=0.0):
    """Bonsai's trigger mask after the burn-in, as percentages of coarse trigger cells, from
    its triggers: bonsai sets a trigger to exactly zero where its trigger mask zeroes it (and
    where it has no estimate yet).

    'triggers' has one array per tree, as OldpipeRun.triggers() gives it, and 'cell_dt' each
    tree's COARSE_TRIGGER_DT in seconds; only the time samples whose cell centre is at least
    'tmin' seconds into the run are counted. Bonsai masks each spectral-index trial separately,
    so the result (a dict) has two counts, each with 'trees' (one percentage per tree) and 'all'
    (over every tree's cells):

    - 'any_trial': the (DM row, time) cells where some trial is zero, each row counted from the
      time every trial has had a nonzero trigger. This is the counterpart of pirate's rule
      (ChimeOfflineRun.trigger_mask_percentage()), which zeroes a row if any subband has no
      estimate.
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


class OldpipeRun:
    """One run directory. Attributes (read-only):

    - ``rundir`` -- the directory.
    - ``manifest`` (dict) -- manifest.json.
    - ``nchunks``, ``nt_chunk``, ``nfreq``, ``ntrees``, ``dt_sample`` -- from the manifest.
    - ``t0`` (float) -- the time of the run's first sample (see the module docstring).
    - ``trees`` (list of dict) -- bonsai's parameters for each tree: ``COARSE_TRIGGER_DT``,
      ``COARSE_TRIGGER_DM``, ``trigger_lag_dt``, ``nt_coarse_per_chunk``, ``ndm_coarse``, ...
    """

    def __init__(self, rundir):
        self.rundir = os.path.abspath(rundir)
        with open(os.path.join(self.rundir, 'manifest.json')) as f:
            self.manifest = json.load(f)

        m = self.manifest
        self.nchunks = m['nchunks']
        self.nt_chunk = m['nt_chunk']
        self.nfreq = m['nfreq']
        self.ntrees = m['ntrees']
        self.dt_sample = m['dt_sample']
        self.t0 = m['time_reference']['t0']
        self.trees = m['trees']

    def _load(self, filename):
        return np.load(os.path.join(self.rundir, filename), mmap_mode='r')

    def triggers(self, itree):
        """Bonsai's coarse triggers for one tree, float32, memory-mapped.

        Shape (nchunks, ndm_coarse, nsm, nbeta, nt_coarse_per_chunk): bonsai's trigger array for
        each chunk (bonsai::coarse_trigger_set), after the trigger mask. To put time on one axis,
        np.moveaxis(a, 0, -2).reshape(ndm_coarse, nsm, nbeta, -1) (which makes a copy).
        """
        return self._load(f'triggers_tree{itree}.npy')

    def trigger_mask_percentage(self, tmin=0.0):
        """Bonsai's trigger mask after the burn-in, as percentages of coarse trigger cells
        (see the module function trigger_mask_percentage()). 02-run-oldpipe.py saves the value
        for tmin=0 in manifest['trigger_mask_percentage']."""
        return trigger_mask_percentage([self.triggers(i) for i in range(self.ntrees)],
                                       [t['COARSE_TRIGGER_DT'] for t in self.trees], tmin)

    def weights(self, itree):
        """Bonsai's trigger weights for one tree after each chunk, float32, memory-mapped.

        Shape (nchunks, tree_size // 64, nbeta, npf). Entry [c, k] is the weight at fine DM index
        64*k + 32 after chunk c (``weight_dm_stride`` and ``weight_dm_offset`` in the tree's
        parameters), so the weight in force for chunk c + 1. Zero where bonsai's normalization
        is not ready or not stable.
        """
        return self._load(f'weights_tree{itree}.npy')

    def filler(self):
        """The mask filler's state after each chunk, float32, memory-mapped.

        Shape (nchunks, 2, nfreq): the running weight [:, 0] and variance [:, 1] of each channel,
        highest frequency first.
        """
        return self._load('filler.npy')

    def rfimask(self):
        """The old RFI chain's mask for each file, uint8, memory-mapped, or None for a run made
        before the runner saved it (or on noise).

        Shape (nfiles, nrfifreq, nt_file // 8), with nfiles = 4 * nchunks: for each file, the
        mask the L1 server would have saved in it, bit-packed the same way (bit i of byte j of a
        row is sample 8j+i, set where unmasked). So a file's ``AssembledChunk.rfi_mask`` and its
        row here can be compared byte for byte.
        """
        path = os.path.join(self.rundir, 'rfimask.npy')
        return np.load(path, mmap_mode='r') if os.path.exists(path) else None

    def dump(self, kind, ichunk):
        """A chunk's data, written with --dump-chunks, as (2, nfreq, nt_chunk) float32 (intensity,
        weights), memory-mapped. 'kind' is 'raw' (after the prescale, before the RFI chain) or
        'input' (bonsai's input, after the chain)."""
        if kind not in ('raw', 'input'):
            raise ValueError(f"dump(): 'kind' must be 'raw' or 'input', got {kind!r}")
        return self._load(f'{kind}_c{ichunk}.npy')

    def trigger_time(self, itree, ichunk, it):
        """The arrival time at 400 MHz (the bottom of the band) of a pulse whose trigger is at
        coarse time index 'it' of chunk 'ichunk', in tree 'itree'. Works on arrays.

        The centre of the coarse time cell, minus bonsai's trigger lag, as in bonsai.hpp (the
        comment above coarse_trigger_set) and bonsai::global_max_tracker.
        """
        t = self.trees[itree]
        n = t['nt_coarse_per_chunk']
        return self.t0 + (np.asarray(ichunk) * n + np.asarray(it) + 0.5) * t['COARSE_TRIGGER_DT'] - t['trigger_lag_dt']

    def trigger_dm(self, itree, idm):
        """The DM at the centre of coarse DM cell 'idm' of tree 'itree', as bonsai::global_max_tracker
        reports it. Works on arrays."""
        return (np.asarray(idm) + 0.5) * self.trees[itree]['COARSE_TRIGGER_DM']
