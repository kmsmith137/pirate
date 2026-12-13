#!/usr/bin/env python3
"""Compares two offline searches of the same CHIME data: pirate's ('pirate_frb cfrb
offline_dedisperser', read by ChimeOfflineRun) and the old pipeline's (02-run-oldpipe.py, read by
OldpipeRun), or two runs of one code (the floors).

    05-compare-oldpipe.py grid      RUNSET ... --cache DIR
    05-compare-oldpipe.py selfcheck RUNSET ...
    05-compare-oldpipe.py cells     A B [--label OLDSET]
    05-compare-oldpipe.py floor     A B [--thresholds T ...]
    05-compare-oldpipe.py events    A B --floor A1 B1 [--floor A2 B2] [--thresholds T ...] [--csv DIR]
    05-compare-oldpipe.py pulsar    A B --dm DM --period P [--floor A1 B1 ...]
    05-compare-oldpipe.py startup   A B
    05-compare-oldpipe.py weights   A B [--floor A1 B1 ...] [--windows T0-T1 ...]

    common options: [--beams NAME ...] [--cache DIR] [-j N]

A RUNSET (and A, B, A1, ...) is a directory of run directories, one per beam under the beam's name
(beam_2121, ...), or one run directory. Each run is pirate's or the old pipeline's; the script tells
them apart (an old run has runner.json). Two runsets are compared beam by beam, over the beams both
have, and must hold runs of the same files. Every comparison is a function of two runs of either
code: given two runs of the same code, the same subcommand measures a floor. Times are in seconds
after the run's first sample. "Bonsai" is the old pipeline's dedisperser.

The common grid. Each run's coarse triggers are reduced to their maximum over cells of 6.47 DM x 128
samples (126 ms), over all trees, profiles, spectral-index trials and subbands: (2048, 32 * nchunks)
per beam. Every coarse cell of either code nests in one grid cell. A cell's time is the arrival time
at 400 MHz that the code reports (bonsai: its cell centre minus the tree's lag, a whole number of its
cells; pirate: its cell centre). A grid cell is zero where the run has no live trigger: masked by the
trigger mask, before the estimator's startup, or (pirate) not yet steady. The grid also keeps, per
cell, the winning tree, spectral-index trial (bonsai) and position inside the cell, so that the
winning native trigger can be looked up. A grid takes 2-5 s to build (13-minute beam), and is cached
in --cache DIR (about 100 MB per run) if given; 'grid' builds them in parallel (-j). Without --cache,
every subcommand rebuilds the grids it needs.

DM ranges: the four ranges of pirate's trees, 0-1656, 1656-3313, 3313-6625 and 6625-13251.

Bonsai's trees for a width. Pirate's profile p of tree i has the shape and width of bonsai's profile
of tree gamma = i + lambda, with lambda = (p - 1) // 3 (gamma = i for p = 0). So at every DM the two
codes search the same effective widths (1 to 48 samples at DMs up to 1656, 2 to 48 up to 3313, and
so on; 48 samples is the effective width of the widest profile of both, 64 samples long), but
pirate searches them all in one tree, and bonsai in trees that start at different times. Bonsai's
tree gamma is "running" at a DM from the first chunk where its weights at the two weight entries
around that DM are nonzero for every profile and spectral-index trial; a grid cell is "bonsai fully
running" when every bonsai tree that covers its DM is running.

selfcheck  On each run: the grid keeps the run's largest live trigger (for pirate, as
           ChimeOfflineRun.global_max() finds it); the run compared with itself gives zero
           differences and matches every event; the masked fractions of 'weights' reproduce the
           run's trigger-mask percentage (bonsai's manifest['trigger_mask_percentage'], and
           pirate's ChimeOfflineRun.trigger_mask_percentage(), recomputed from its files).

cells      Cell by cell, per DM range: over the cells live in both runs, and among them those where
           bonsai is fully running (when one run, or --label, is bonsai's), the median of A/B,
           rms(A - B) / rms(A) (stage 6's measure) and the correlation; for all such cells and for
           those above 6 in either run.

floor      For two runs of one code: 'cells'; at each threshold, the fraction of events matched and
           the percentiles of |SNR difference| of matched events; the q floor of 'weights'; and
           whether the mask filler's state (filler.npy) is identical in the two runs.

events     An event is a connected group of grid cells at or above the threshold (diagonal
           neighbours included); its SNR is the group's maximum, its position that of the maximum.
           Events of A and B match if they overlap once each is widened by one cell, i.e. if a cell
           of one is within 2 cells of a cell of the other. For an unmatched event, "the other's
           maximum" is the other run's largest value within 2 cells of the event (so below the
           threshold), and the cause is the first of these that applies:
             near threshold  the event's SNR exceeds the other's maximum by less than the floor
                             (the 95th percentile of |SNR difference| of matched events in the
                             --floor pairs, the larger one): the two runs agree within the floor,
                             on either side of the threshold. ('near_literal' in the CSV marks the
                             events whose other maximum is merely within the floor of the
                             threshold, a looser rule: with a floor of 2, nearly every live noise
                             cell is within it of 7.);
             startup         the other code has not started there: bonsai's tree for the width of
                             pirate's winning profile is not running at the event's DM and chunk;
                             or none of pirate's rows in the event's grid cell has been live yet;
             trigger mask    the other code has started there but has no live trigger in the
                             event's grid cell (bonsai's tree for the width; pirate's rows);
             normalization   at the event's DM and chunk, q (see 'weights') of the winning profile
                             differs from 1 by more than the weight floor (the 95th percentile of
                             |q - 1| in the --floor pairs), in the direction that explains the
                             miss (the event's code relatively higher), for both of bonsai's trials;
             front end       a chunk under the event's sweep (from the arrival at 800 MHz at its
                             highest DM to its last cell) where the two RFI chains' masks differ
                             (both runs' rfimask.npy; for a pirate run made before pirate saved
                             it, the chunks where either chain's mask differs from the one saved
                             in the files, a superset);
             spectrum        pirate only, won by a half-band (configs with subbands);
             unexplained.
           Per beam and in total: events, matched, and unmatched by cause; rates per hour; the
           totals also for the events whose peak cell has bonsai fully running, and the rest; the 10
           largest unmatched events; each beam's global maximum. --csv DIR writes every event, one
           file per beam (DIR/<beam>.csv). The causes need A pirate and B bonsai.

pulsar     At tree 0's time resolution (15.7 ms). Each run's series is its largest live trigger
           within 2 DM of the pulsar's DM, over all trees. A run's pulses are the maxima of its
           series above 6, at most one per half period (brightest first). A pulse of one run is
           matched if the other has a pulse within 50 ms. For matched pulses: the SNR ratio A/B,
           and where both winners are in 0.81 DM x 15.7 ms cells (pirate's tree 0, bonsai's trees
           0 and 1), the DM and time cell offsets. Twice: "width-aware", only the pulses where
           bonsai's tree for the width of pirate's winning profile is running (the rest are
           listed as pirate-only, with that cause); and "all matched", every pulse both found
           (bonsai's value may then come from a narrower tree than pirate's). Also pirate's decoded
           DM against the given DM, and the pulses pirate finds before any bonsai tree has started
           at that DM. With --floor, the ratio's spread in those pairs. -v lists the matched pulses.

startup    At each of pirate's weight DMs (bonsai's weight DMs, to within one DM step), the first
           chunk from which a pulse there can be found: pirate, the out_max row is live (unmasked,
           which needs every weight of its DM bin); bonsai, some tree and spectral-index trial has
           all four profiles' weights nonzero at the entries around that DM. Per DM bin (8 per
           tree), in seconds: each code's start and pirate's minus bonsai's, over DMs and beams;
           and bonsai's start if one nonzero weight sufficed ("any profile").

weights    At pirate's weight DMs, for each pirate profile and the bonsai profile of the same shape
           and width (bonsai's weights interpolated linearly in DM, as bonsai interpolates them;
           pirate's full band), per bonsai trial: the ratio of the weights in force for the same
           chunk, divided by its median over the 21 chunks around it (85 s), q. After both codes
           have started at that DM: the rms and 95th percentile of q - 1, per pirate tree and
           profile; the fraction of chunks where one weight is zero and the other is not. The same
           inside each --windows range. Then the trigger mask of each run, per DM range: the
           percentage of coarse trigger cells masked, each DM row counted from its first live
           trigger on (bonsai: cells where either trial is masked, from when both have started).
"""

import argparse
import csv
import hashlib
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'oldpipe_runner'))
from read_run import OldpipeRun

from pirate_frb.chimefrb import ChimeOfflineRun

# The grid's time cell, in samples: bonsai's tree-4 cell and pirate's tree-3 cell.
GRID_NT = 128

THRESHOLDS = (7.0, 8.5, 10.0)

# Events match if a cell of one is within this many grid cells of a cell of the other (each
# widened by one cell).
MATCH_RADIUS = 2

# 'weights': q is the weight ratio over its median in this many chunks around it.
RATIO_WINDOW = 21

# 'pulsar'.
PULSAR_MIN_SNR = 6.0
PULSAR_DM_WINDOW = 2.0
PULSAR_TIME_WINDOW = 0.05
PULSAR_NT = 16          # the series' time cell, in samples (bonsai's and pirate's tree-0 cell)

# Dispersion delay, in seconds, is K_DM * DM * (f_lo^-2 - f_hi^-2) with f in MHz.
K_DM = 4148.808
(FREQ_LO, FREQ_HI) = (400.0, 800.0)

CAUSES = ('near threshold', 'startup', 'trigger mask', 'normalization', 'front end', 'spectrum', 'unexplained')


def first_true(x, axis=0):
    """The first index along 'axis' where x is True, or its length if never."""
    x = np.asarray(x)
    return np.where(x.any(axis=axis), x.argmax(axis=axis), x.shape[axis])


def sweep_seconds(dm):
    return K_DM * dm * (FREQ_LO**-2 - FREQ_HI**-2)


# -------------------------------------------------------------------------------------------------
#
# Runs of either code


class Side:
    """One beam's run, of either code, with its geometry on the common grid.

    Attributes (read-only):

    - ``rundir``, ``beam`` (the directory's name), ``code`` ('pirate' or 'bonsai'), ``run`` (the
      ChimeOfflineRun or OldpipeRun).
    - ``t0``, ``nchunks``, ``nt_chunk``, ``dt_sample``, ``chunk_seconds``.
    - ``dm_step`` (DM per grid row), ``ngrow``, ``ngcol``, ``ncpc`` (grid columns per chunk),
      ``ranges`` (the grid rows of pirate's four tree DM ranges, as (lo, hi)).
    - ``geom`` -- per tree, how its coarse cells map to grid cells (see grid_pirate(), grid_bonsai()).
    """

    def __init__(self, rundir):
        self.rundir = os.path.abspath(rundir.rstrip('/'))
        self.beam = os.path.basename(self.rundir)
        if os.path.exists(os.path.join(self.rundir, 'runner.json')):
            (self.code, self.run) = ('bonsai', OldpipeRun(self.rundir))
        else:
            (self.code, self.run) = ('pirate', ChimeOfflineRun(self.rundir))
        r = self.run
        (self.t0, self.nchunks, self.nt_chunk, self.dt_sample) = (r.t0, r.nchunks, r.nt_chunk, r.dt_sample)
        self.chunk_seconds = self.nt_chunk * self.dt_sample
        self.ncpc = self.nt_chunk // GRID_NT
        self.ngcol = self.nchunks * self.ncpc
        if self.code == 'pirate':
            self.trees = list(r.plan.trees)
            last = self.trees[-1]
            self.dm_step = (float(last.dm_max) - float(last.dm_min)) / int(last.ndm_out)
            self.ngrow = int(round(float(last.dm_max) / self.dm_step))
            edges = [float(t.dm_min) for t in self.trees] + [float(last.dm_max)]
        else:
            self.dm_step = float(r.trees[-1]['COARSE_TRIGGER_DM'])
            self.ngrow = int(round(r.trees[-1]['MAX_DM'] / self.dm_step))
            edges = [0.0] + [t['MAX_DM'] for t in r.trees[:4]]
        rows = [int(round(e / self.dm_step)) for e in edges]
        self.ranges = list(zip(rows[:-1], rows[1:]))
        self.geom = self._pirate_geom() if (self.code == 'pirate') else self._bonsai_geom()
        with open(os.path.join(self.rundir, 'files.txt')) as f:
            self.files = f.read().split()

    def _pirate_geom(self):
        ret = []
        for t in self.trees:
            (dm_min, dm_max, ndm_out, nt_out) = (float(t.dm_min), float(t.dm_max), int(t.ndm_out), int(t.nt_out))
            ng = int(round((dm_max - dm_min) / self.dm_step))
            r0 = int(round(dm_min / self.dm_step))
            check(ndm_out % ng == 0 and nt_out % self.ncpc == 0, f'{self.rundir}: tree cells do not nest in the grid')
            check(abs((dm_max - dm_min) / ng - self.dm_step) < 1e-6 * self.dm_step, f'{self.rundir}: tree DM range is not a whole number of grid rows')
            ret.append(dict(r0=r0, ng=ng, kd=ndm_out // ng, kt=nt_out // self.ncpc, nt_out=nt_out, ndm_out=ndm_out,
                            dm_min=dm_min, dm_max=dm_max, ndm_wt=int(t.ndm_wt), P=int(t.nprofiles)))
        return ret

    def _bonsai_geom(self):
        ret = []
        for t in self.run.trees:
            kd = int(round(self.dm_step / t['COARSE_TRIGGER_DM']))
            kt = int(round(GRID_NT * self.dt_sample / t['COARSE_TRIGGER_DT']))
            lag = int(round(t['trigger_lag_dt'] / t['COARSE_TRIGGER_DT']))
            check(abs(kd * t['COARSE_TRIGGER_DM'] - self.dm_step) < 1e-6 * self.dm_step, f'{self.rundir}: DM cells do not nest')
            check(abs(kt * t['COARSE_TRIGGER_DT'] - GRID_NT * self.dt_sample) < 1e-9, f'{self.rundir}: time cells do not nest')
            check(abs(lag * t['COARSE_TRIGGER_DT'] - t['trigger_lag_dt']) < 1e-9, f'{self.rundir}: lag is not a whole cell')
            check(t['ndm_coarse'] % kd == 0 and t['nt_coarse_per_chunk'] == kt * self.ncpc, f'{self.rundir}: tree cells do not nest')
            ret.append(dict(kd=kd, kt=kt, lag=lag, ng=t['ndm_coarse'] // kd, ntc=t['nt_coarse_per_chunk'],
                            dt=t['COARSE_TRIGGER_DT'], max_dm=t['MAX_DM']))
        return ret

    def col_time(self, col):
        """The time (after the run's first sample) of grid column 'col''s centre."""
        return (np.asarray(col) + 0.5) * GRID_NT * self.dt_sample

    def row_dm(self, row):
        return (np.asarray(row) + 0.5) * self.dm_step

    def range_of_row(self, row):
        return next(i for (i, (lo, hi)) in enumerate(self.ranges) if lo <= row < hi)

    def label(self):
        if self.code == 'bonsai':
            return 'bonsai'
        r = self.run
        nsub = int(self.trees[0].frequency_subbands.N)
        return f'pirate {r.weights_mode}{"" if r.has_prelude else " no prelude"}{" sb" if nsub > 1 else ""} seed {r.manifest["inputs"].get("seed", "?")}'


def check(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def runset_dirs(root):
    """{beam name: run directory} for a runset: a run directory, or a directory of them."""
    root = os.path.abspath(root.rstrip('/'))
    if os.path.exists(os.path.join(root, 'manifest.json')):
        return {os.path.basename(root): root}
    ret = {d: os.path.join(root, d) for d in sorted(os.listdir(root))
           if os.path.exists(os.path.join(root, d, 'manifest.json'))}
    check(ret, f'{root}: no run directories')
    return ret


def pair_dirs(a, b, beams=None):
    """[(beam, dir_a, dir_b)] over the beams both runsets have (and in 'beams', if given)."""
    (da, db) = (runset_dirs(a), runset_dirs(b))
    names = [nm for nm in da if (nm in db) and ((not beams) or (nm in beams))]
    if (len(da) == 1) and (len(db) == 1) and not names:
        names = [next(iter(da))]
        db = {names[0]: next(iter(db.values()))}
    check(names, f'{a} and {b} have no beam in common')
    return [(nm, da[nm], db[nm]) for nm in names]


def check_pair(sa, sb):
    """The two runs are of the same files, and their grids coincide."""
    check(sa.files == sb.files, f'{sa.rundir} and {sb.rundir} are not runs of the same files')
    check(sa.t0 == sb.t0 and sa.nchunks == sb.nchunks and sa.nt_chunk == sb.nt_chunk, f'{sa.rundir}, {sb.rundir}: different time axes')
    check(sa.ngrow == sb.ngrow and abs(sa.dm_step - sb.dm_step) < 1e-3 * sa.dm_step, f'{sa.rundir}, {sb.rundir}: different DM grids')
    check(sa.ranges == sb.ranges, f'{sa.rundir}, {sb.rundir}: different DM ranges')


# -------------------------------------------------------------------------------------------------
#
# The common grid


def grid_pirate(side):
    """Pirate's live triggers on the common grid: a dict of (ngrow, ngcol) arrays 'val' (float32),
    'tree' (uint8), 'beta' (uint8, all 0) and 'sub' (uint16: the winner's position inside the grid
    cell, row offset * kt + time offset, in the tree's coarse cells). Pirate's trees cover disjoint
    DM ranges, so each grid row has one tree."""
    run = side.run
    val = np.zeros((side.ngrow, side.ngcol), dtype=np.float32)
    tree = np.zeros(val.shape, dtype=np.uint8)
    sub = np.zeros(val.shape, dtype=np.uint16)
    for (i, g) in enumerate(side.geom):
        a = np.asarray(run.out_max(i, masked=True))
        a = np.where(run.steady(i), a, np.float32(0))
        x = a.reshape(side.nchunks, g['ng'], g['kd'], side.ncpc, g['kt']).transpose(1, 0, 3, 2, 4)
        x = x.reshape(g['ng'], side.ngcol, g['kd'] * g['kt'])
        j = x.argmax(axis=2)
        rows = slice(g['r0'], g['r0'] + g['ng'])
        val[rows] = np.take_along_axis(x, j[:, :, None], axis=2)[:, :, 0]
        tree[rows] = i
        sub[rows] = j
    return dict(val=val, tree=tree, beta=np.zeros(val.shape, dtype=np.uint8), sub=sub)


def grid_bonsai(side):
    """Bonsai's triggers on the common grid (zero where masked or starting up), as grid_pirate()
    gives pirate's, with 'beta' the winning spectral-index trial and 'sub' the winner's position
    inside the grid cell, row offset * kt + time offset, in the tree's coarse cells. Bonsai's coarse
    time index T of a tree reports the time (T - lag + 1/2) cells, so its grid column is
    (T - lag) // kt; the first 'lag' cells of the run fall before it, and are dropped (they are in
    the startup, where all triggers are zero)."""
    run = side.run
    val = np.zeros((side.ngrow, side.ngcol), dtype=np.float32)
    tree = np.zeros(val.shape, dtype=np.uint8)
    beta = np.zeros(val.shape, dtype=np.uint8)
    sub = np.zeros(val.shape, dtype=np.uint16)
    for (gam, g) in enumerate(side.geom):
        tr = run.triggers(gam)              # (nchunks, ndm_coarse, 1, 2, ntc)
        (kd, kt, lag) = (g['kd'], g['kt'], g['lag'])
        T = side.nchunks * g['ntc']
        for r0 in range(0, g['ng'], 128):
            r1 = min(r0 + 128, g['ng'])
            x = np.asarray(tr[:, r0 * kd:r1 * kd, 0])                       # (nchunks, nr, 2, ntc)
            x = np.moveaxis(x, 0, 2).reshape(x.shape[1], 2, T)              # (nr, 2, T)
            x = np.concatenate([x[:, :, lag:], np.zeros((x.shape[0], 2, lag), dtype=x.dtype)], axis=2)
            x = x.reshape(r1 - r0, kd, 2, side.ngcol, kt).transpose(0, 3, 2, 1, 4).reshape(r1 - r0, side.ngcol, 2 * kd * kt)
            j = x.argmax(axis=2)
            m = np.take_along_axis(x, j[:, :, None], axis=2)[:, :, 0]
            upd = m > val[r0:r1]
            val[r0:r1][upd] = m[upd]
            tree[r0:r1][upd] = gam
            beta[r0:r1][upd] = (j // (kd * kt))[upd]
            sub[r0:r1][upd] = (j % (kd * kt))[upd]
    return dict(val=val, tree=tree, beta=beta, sub=sub)


def native_max(side):
    """The run's largest live trigger, computed without the grid (for the self-check)."""
    run = side.run
    if side.code == 'pirate':
        g = run.global_max(steady=True, masked=True)
        return 0.0 if (g is None) else g['snr']
    return float(max(np.max(np.asarray(run.triggers(i))) for i in range(run.ntrees)))


def _cache_path(side, cache):
    st = os.stat(os.path.join(side.rundir, 'manifest.json'))
    key = hashlib.sha1(f'{side.rundir} {st.st_mtime_ns}'.encode()).hexdigest()[:12]
    return os.path.join(cache, f'{side.beam}-{key}.npz')


def load_grid(side, cache=None):
    """The run's grid (see grid_pirate()), from the cache if it is there; saved there if not."""
    path = _cache_path(side, cache) if cache else None
    if path and os.path.exists(path):
        with np.load(path) as f:
            check(str(f['source']) == side.rundir, f'{path}: a grid of {f["source"]}, not of {side.rundir}')
            return {k: f[k] for k in ('val', 'tree', 'beta', 'sub')}
    g = grid_pirate(side) if (side.code == 'pirate') else grid_bonsai(side)
    if path:
        os.makedirs(cache, exist_ok=True)
        tmp = path + '.tmp.npz'
        np.savez(tmp, source=side.rundir, **g)
        os.replace(tmp, path)
    return g


def _build_one(rundir, cache):
    side = Side(rundir)
    path = _cache_path(side, cache)
    if not os.path.exists(path):
        load_grid(side, cache)
    return path


def prebuild(rundirs, cache, nproc):
    """Builds the grids of 'rundirs' into the cache, nproc at a time."""
    if (not cache) or (nproc <= 1) or (len(rundirs) <= 1):
        return
    todo = [d for d in rundirs if not os.path.exists(_cache_path(Side(d), cache))]
    if todo:
        with ProcessPoolExecutor(min(nproc, len(todo))) as ex:
            list(ex.map(_build_one, todo, [cache] * len(todo)))


def native_cell(side, grid, row, col):
    """The native coarse trigger that won grid cell (row, col): (tree, beta, chunk, idm, it), with
    'it' the time index inside the chunk."""
    (i, b, s) = (int(grid['tree'][row, col]), int(grid['beta'][row, col]), int(grid['sub'][row, col]))
    g = side.geom[i]
    (kd, kt) = (g['kd'], g['kt'])
    if side.code == 'pirate':
        idm = (row - g['r0']) * kd + s // kt
        (c, it) = divmod(col * kt + s % kt, g['nt_out'])
    else:
        idm = row * kd + s // kt
        (c, it) = divmod(col * kt + s % kt + g['lag'], g['ntc'])
    return (i, b, int(c), int(idm), int(it))


# -------------------------------------------------------------------------------------------------
#
# Per-run status: where each code produces triggers


def pirate_live_rows(side):
    """(nchunks, ngrow) bool: some out_max row inside the grid row is live in the chunk
    (ChimeOfflineRun.live(): not masked, and its weights in force nonzero) and steady for part of
    the chunk."""
    run = side.run
    ret = np.zeros((side.nchunks, side.ngrow), dtype=bool)
    c = np.arange(side.nchunks)[:, None]
    for (i, g) in enumerate(side.geom):
        live = ((c + 1) * g['nt_out'] > run.steady_it0(i)[None, :]) & run.live(i)
        ret[:, g['r0']:g['r0'] + g['ng']] = live.reshape(side.nchunks, g['ng'], g['kd']).any(axis=2)
    return ret


def bonsai_weight_dms(side, gam):
    t = side.run.trees[gam]
    nent = side.run.weights(gam).shape[1]
    return t['MAX_DM'] * (t['weight_dm_stride'] * np.arange(nent) + t['weight_dm_offset']) / t['tree_size']


def bonsai_entry_starts(side, gam, rule):
    """Per weight entry of bonsai's tree gamma, the first chunk for which the weights in force are
    nonzero (the saved weights after chunk c are in force for chunk c + 1). rule 'all': every profile
    and trial, (nent,). rule 'trial': every profile, per trial, (nent, nbeta)."""
    w = np.asarray(side.run.weights(gam)) > 0                       # (nchunks, nent, nbeta, npf)
    ok = w.all(axis=(2, 3)) if (rule == 'all') else w.all(axis=3)
    return first_true(ok) + 1


def around(dms_entries, dms):
    """For each DM in 'dms', the indices of the two entries of the sorted 'dms_entries' around it
    (the entries bonsai interpolates from), and the interpolation fraction."""
    k = np.clip(np.searchsorted(dms_entries, dms), 1, len(dms_entries) - 1)
    frac = np.clip((dms - dms_entries[k - 1]) / (dms_entries[k] - dms_entries[k - 1]), 0.0, 1.0)
    return (k - 1, k, frac)


def bonsai_tree_starts(side):
    """(ntrees, ngrow): the chunk from which bonsai's tree gamma is running at the grid row's DM
    (its weights at the two entries around the DM nonzero for every profile and trial), and a bool
    of the same shape, whether the tree covers that DM."""
    dms = side.row_dm(np.arange(side.ngrow))
    starts = np.zeros((side.run.ntrees, side.ngrow), dtype=np.int64)
    covered = np.zeros(starts.shape, dtype=bool)
    for (gam, g) in enumerate(side.geom):
        s = bonsai_entry_starts(side, gam, 'all')
        (k0, k1, _) = around(bonsai_weight_dms(side, gam), dms)
        starts[gam] = np.maximum(s[k0], s[k1])
        covered[gam] = dms < g['max_dm']
    return (starts, covered)


def bonsai_fully_running(side):
    """(ngrow, ngcol) bool: every bonsai tree that covers the cell's DM is running in its chunk."""
    (starts, covered) = bonsai_tree_starts(side)
    full = np.where(covered, starts, 0).max(axis=0)
    return (np.arange(side.ngcol) // side.ncpc)[None, :] >= full[:, None]


def bonsai_tree_cell(side, gam, row, col):
    """Bonsai's tree gamma's largest trigger (over trials) inside grid cell (row, col)."""
    g = side.geom[gam]
    tr = side.run.triggers(gam)
    best = 0.0
    for s in range(g['kt']):
        (c, it) = divmod(col * g['kt'] + s + g['lag'], g['ntc'])
        if c < side.nchunks:
            best = max(best, float(np.max(tr[c, row * g['kd']:(row + 1) * g['kd'], 0, :, it])))
    return best


def bonsai_profile(itree, p):
    """(bonsai tree, bonsai profile) with the shape and width of pirate's profile p of tree itree
    (notes/dedispersion.tex, peak-finding kernels; bonsai's h_0..h_3 = [1], [1,1], [1,3,1], [1,2,2,1]
    in its tree's samples)."""
    if p == 0:
        return (itree, 0)
    (lam, q) = divmod(p - 1, 3)
    return (itree + lam, q + 1)


def frontend_differences(sa, sb, cache=None):
    """The chunks where the two runs' RFI chains may have masked differently, as a set. If both runs
    saved their chains' masks (rfimask.npy), exactly the chunks where those differ; otherwise the
    chunks where either chain's mask differs from the one saved in the files (frontend_chunks()), a
    superset."""
    (ma, mb) = (sa.run.rfimask(), sb.run.rfimask())
    if (ma is not None) and (mb is not None) and (ma.shape == mb.shape):
        nfpb = ma.shape[0] // sa.nchunks
        diff = [np.any(np.asarray(ma[k*nfpb:(k+1)*nfpb]) != np.asarray(mb[k*nfpb:(k+1)*nfpb])) for k in range(sa.nchunks)]
        return set(np.flatnonzero(diff).tolist())
    (fa, fb) = (frontend_chunks(sa, cache), frontend_chunks(sb, cache))
    return (fa or set()) | (fb or set())


def frontend_chunks(side, cache=None):
    """The chunks where the run's RFI chain's mask differs from the one saved in the files, as a set,
    or None if unknown (an old run without rfimask.npy). For bonsai this reads every file, so the
    result is cached."""
    if side.code == 'pirate':
        return {k for (k, x) in enumerate(side.run.manifest['data']['mask_mismatch_samples']) if x}
    path = (_cache_path(side, cache)[:-4] + '-frontend.npy') if cache else None
    if path and os.path.exists(path):
        return set(np.flatnonzero(np.load(path)).tolist())
    masks = side.run.rfimask()
    if masks is None:
        return None
    from pirate_frb.chimefrb import AssembledChunkReader
    nfpb = len(side.files) // side.nchunks
    counts = np.zeros(side.nchunks, dtype=np.int64)
    with AssembledChunkReader(side.files, 8) as reader:
        for (i, chunk) in enumerate(reader):
            counts[i // nfpb] += int(np.bitwise_count(np.bitwise_xor(np.asarray(chunk.rfi_mask), masks[i])).sum())
    if path:
        np.save(path, counts)
    return set(np.flatnonzero(counts).tolist())


# -------------------------------------------------------------------------------------------------
#
# Events


class Event:
    """A connected group of grid cells at or above a threshold, in one run."""

    def __init__(self, lab, idx, sl, snr, pos, ncells):
        (self.lab, self.id, self.sl, self.snr, self.row, self.col, self.ncells) = (lab, idx, sl, snr, pos[0], pos[1], ncells)
        self.matched = False
        (self.other_max, self.other_row, self.other_col) = (0.0, -1, -1)
        self.cause = ''

    def footprint(self, radius):
        """(region, mask): the event's cells widened by 'radius' grid cells, as a bool mask of a
        region (a pair of slices) of the grid."""
        (sr, sc) = self.sl
        (nr, nc) = self.lab.shape
        region = (slice(max(sr.start - radius, 0), min(sr.stop + radius, nr)),
                  slice(max(sc.start - radius, 0), min(sc.stop + radius, nc)))
        m = self.lab[region] == self.id
        if radius > 0:
            m = ndimage.binary_dilation(m, structure=np.ones((3, 3), dtype=bool), iterations=radius)
        return (region, m)


def find_events(val, thresh):
    """The events of a grid at 'thresh': (label array, [Event])."""
    (lab, n) = ndimage.label(val >= thresh, structure=np.ones((3, 3), dtype=bool))
    events = []
    for (k, sl) in enumerate(ndimage.find_objects(lab)):
        m = lab[sl] == k + 1
        v = np.where(m, val[sl], -np.inf)
        (dr, dc) = np.unravel_index(int(np.argmax(v)), v.shape)
        pos = (sl[0].start + int(dr), sl[1].start + int(dc))
        events.append(Event(lab, k + 1, sl, float(v[dr, dc]), pos, int(np.count_nonzero(m))))
    return (lab, events)


def match_events(ga, gb, thresh):
    """The events of two grids at 'thresh', each marked matched or not, with the other grid's
    maximum within MATCH_RADIUS cells of it: (events of A, events of B)."""
    out = []
    for (gx, gy) in ((ga, gb), (gb, ga)):
        (_, evx) = find_events(gx['val'], thresh)
        out.append(evx)
    (lab_a, lab_b) = (out[0][0].lab if out[0] else None, out[1][0].lab if out[1] else None)
    for (evx, gy, lab_y) in ((out[0], gb, lab_b), (out[1], ga, lab_a)):
        for e in evx:
            (region, m) = e.footprint(MATCH_RADIUS)
            v = np.where(m, gy['val'][region], -np.inf)
            j = int(np.argmax(v))
            (dr, dc) = np.unravel_index(j, v.shape)
            (e.other_max, e.other_row, e.other_col) = (float(max(v.flat[j], 0.0)), region[0].start + int(dr), region[1].start + int(dc))
            e.matched = (lab_y is not None) and bool(np.any(lab_y[region][m]))
    return (out[0], out[1])


def floor_snr(pairs, thresholds, cache):
    """For floor pairs [(runset A, runset B)]: per threshold, the 95th percentile of |SNR
    difference| of matched events over all beams of all pairs, per pair; and the fraction matched."""
    ret = []
    for (a, b) in pairs:
        per = {t: ([], [0, 0]) for t in thresholds}
        for (_, da, db) in pair_dirs(a, b):
            (sa, sb) = (Side(da), Side(db))
            check_pair(sa, sb)
            (ga, gb) = (load_grid(sa, cache), load_grid(sb, cache))
            for t in thresholds:
                (ea, eb) = match_events(ga, gb, t)
                for e in ea + eb:
                    per[t][1][1] += 1
                    if e.matched:
                        per[t][1][0] += 1
                        per[t][0].append(abs(e.other_max - e.snr))
        ret.append({t: dict(p95=float(np.percentile(d, 95)) if d else np.nan,
                            p50=float(np.percentile(d, 50)) if d else np.nan,
                            p99=float(np.percentile(d, 99)) if d else np.nan,
                            matched=n[0], events=n[1]) for (t, (d, n)) in per.items()})
    return ret


# -------------------------------------------------------------------------------------------------
#
# Weights


def pirate_weight_dms(side, itree):
    g = side.geom[itree]
    return g['dm_min'] + (64 * np.arange(g['ndm_wt']) + 31.5) / (64 * g['ndm_wt']) * (g['dm_max'] - g['dm_min'])


def pirate_weight_cell(side, itree, dm):
    """The index of the weight DM cell of pirate's tree itree that contains DM 'dm'."""
    g = side.geom[itree]
    k = int(np.floor((dm - g['dm_min']) / (g['dm_max'] - g['dm_min']) * g['ndm_wt']))
    return min(max(k, 0), g['ndm_wt'] - 1)


def full_band(side, itree):
    """The index of pirate's full-band subband in tree itree's weights."""
    t = side.trees[itree]
    n = int(t.frequency_subbands.N)
    top = max(int(t.n_to_toplevel_fhi(j)) for j in range(n))      # the subbands' edges are toplevel channels
    full = [j for j in range(n) if t.n_to_toplevel_flo(j) == 0 and t.n_to_toplevel_fhi(j) == top]
    check(len(full) == 1, f'{side.rundir}: no full-band subband in tree {itree}')
    return full[0]


def bonsai_in_force(side, gam):
    """Bonsai's weights in force for each chunk, (nchunks, nent, nbeta, npf): the saved weights
    after chunk c - 1, and zero for chunk 0."""
    w = np.asarray(side.run.weights(gam), dtype=np.float64)
    return np.concatenate([np.zeros_like(w[:1]), w[:-1]])


def weight_pairs(sa, sb):
    """The weights of A and B in force for each chunk, for the trials both have, at the same DMs:
    a list of dicts with 'key' (pirate tree and profile, or bonsai tree and profile; and the trial:
    bonsai's spectral-index trial, or pirate's subband), 'tree' (pirate's tree, or bonsai's),
    'width' (samples), 'dm' (ndm,), and 'wa', 'wb' (nchunks, ndm).

    Pirate against bonsai: at pirate's weight DMs, pirate's full band against each of bonsai's
    trials, with bonsai's weights interpolated linearly in DM. Two pirate runs: every subband. Two
    bonsai runs: every entry, profile and trial."""
    if sa.code == 'bonsai' and sb.code == 'pirate':
        return [dict(d, wa=d['wb'], wb=d['wa']) for d in weight_pairs(sb, sa)]
    ret = []
    if sa.code == 'pirate':
        for (i, g) in enumerate(sa.geom):
            wa = np.asarray(sa.run.weights(i), dtype=np.float64)       # (nchunks, ndm_wt, P, N)
            widths = [sa.run.plan.decode_argmax2(i, 0, 1, 0, 1, p)[4] for p in range(g['P'])]
            dms = pirate_weight_dms(sa, i)
            if sb.code == 'pirate':
                wb = np.asarray(sb.run.weights(i), dtype=np.float64)
                for p in range(g['P']):
                    for n in range(wa.shape[3]):
                        ret.append(dict(key=(i, p, n), tree=i, width=widths[p], dm=dms, wa=wa[:, :, p, n], wb=wb[:, :, p, n]))
                continue
            n = full_band(sa, i)
            for p in range(g['P']):
                (gam, bpf) = bonsai_profile(i, p)
                wb = bonsai_in_force(sb, gam)
                (k0, k1, f) = around(bonsai_weight_dms(sb, gam), dms)
                for beta in range(wb.shape[2]):
                    (x0, x1) = (wb[:, k0, beta, bpf], wb[:, k1, beta, bpf])
                    # Where either entry is zero, bonsai's trigger mask zeroes the trigger: the
                    # interpolated weight counts as zero.
                    wbi = np.where((x0 > 0) & (x1 > 0), (1 - f) * x0 + f * x1, 0.0)
                    ret.append(dict(key=(i, p, beta), tree=i, width=widths[p], dm=dms, wa=wa[:, :, p, n], wb=wbi))
        return ret
    for (gam, g) in enumerate(sa.geom):
        (wa, wb) = (bonsai_in_force(sa, gam), bonsai_in_force(sb, gam))
        dms = bonsai_weight_dms(sa, gam)
        for bpf in range(wa.shape[3]):
            width = (1, 2, 5 / 3, 3)[bpf] * 2**gam
            for beta in range(wa.shape[2]):
                ret.append(dict(key=(gam, bpf, beta), tree=gam, width=width, dm=dms, wa=wa[:, :, beta, bpf], wb=wb[:, :, beta, bpf]))
    return ret


def normalized_ratio(wa, wb):
    """q = (wa / wb) / (its median over the RATIO_WINDOW chunks around), (nchunks, ndm), NaN where
    either weight is zero; and a bool of the same shape: after both have started at that DM (from
    the later of the two first nonzero weights on)."""
    both = (wa > 0) & (wb > 0)
    r = np.where(both, wa / np.where(both, wb, 1.0), np.nan)
    h = RATIO_WINDOW // 2
    pad = np.concatenate([np.full((h,) + r.shape[1:], np.nan), r, np.full((h,) + r.shape[1:], np.nan)])
    win = np.lib.stride_tricks.sliding_window_view(pad, RATIO_WINDOW, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(win, axis=-1)
    start = np.maximum(first_true(wa > 0), first_true(wb > 0))
    started = np.arange(wa.shape[0])[:, None] >= start[None, :]
    return (r / med, started)


def weight_floor(pairs, beams=None):
    """For floor pairs: per pair, the 95th percentile of |q - 1| over all beams, trials, DMs and
    chunks after both runs have started (pirate: the full band only)."""
    ret = []
    for (a, b) in pairs:
        dev = []
        for (_, da, db) in pair_dirs(a, b, beams):
            (sa, sb) = (Side(da), Side(db))
            for d in weight_pairs(sa, sb):
                if sa.code == 'pirate' and d['key'][2] != full_band(sa, d['tree']):
                    continue
                (q, started) = normalized_ratio(d['wa'], d['wb'])
                x = q[started & np.isfinite(q)]
                dev.append(np.abs(x - 1))
        dev = np.concatenate(dev) if dev else np.zeros(0)
        ret.append(float(np.percentile(dev, 95)) if dev.size else np.nan)
    return ret


# -------------------------------------------------------------------------------------------------
#
# selfcheck


def cmd_selfcheck(args):
    dirs = [d for rs in args.runsets for d in runset_dirs(rs).values() if (not args.beams) or (os.path.basename(d) in args.beams)]
    prebuild(dirs, args.cache, args.j)
    nfail = 0
    for d in dirs:
        s = Side(d)
        g = load_grid(s, args.cache)
        (gm, nm) = (float(g['val'].max()), native_max(s))
        ok1 = (gm == nm)
        st = cell_stats(g['val'], g['val'], g['val'] != 0)
        ok2 = (st['rms'] == 0.0) and (st['n'] == 0 or st['median_ratio'] == 1.0)
        ok3 = True
        for t in THRESHOLDS:
            (ea, eb) = match_events(g, g, t)
            # other_max can exceed the event's SNR: a separate, brighter event can lie within
            # MATCH_RADIUS cells.
            ok3 &= all(e.matched and e.other_max >= e.snr for e in ea + eb) and len(ea) == len(eb)
        mc = masked_cells(s, [])
        (m, n) = (sum(v[0] for v in mc.values()), sum(v[1] for v in mc.values()))
        mine = (100.0 * m / n) if n else None
        # Pirate's reference is the library's own count, recomputed from the run's files: the
        # manifests of runs made before ChimeOfflineRun.live() count from the first unmasked chunk.
        man = s.run.manifest.get('trigger_mask_percentage')
        if (s.code == 'pirate') and (man is not None):
            man = s.run.trigger_mask_percentage()
        if man is None:
            ok4 = True
            mtxt = 'no manifest value'
        else:
            ref = man['all'] if (s.code == 'pirate') else man['any_trial']['all']
            ok4 = (ref is None and mine is None) or (ref is not None and mine is not None and abs(ref - mine) < 1e-9)
            mtxt = f'{mine} vs manifest {ref}'
        ok = ok1 and ok2 and ok3 and ok4
        nfail += not ok
        print(f'  {"ok  " if ok else "FAIL"} {d} ({s.label()}): grid max {gm:.4f} vs native {nm:.4f}; itself: rms {st["rms"]:.1e},'
              f' events all matched {ok3}; mask % {mtxt}')
    print(f'{nfail} failure(s)')
    return 1 if nfail else 0


# -------------------------------------------------------------------------------------------------
#
# cells, floor


def cell_stats(a, b, sel):
    """Over the cells 'sel': median of a/b, rms(a - b) / rms(a), correlation, count."""
    (x, y) = (a[sel].astype(np.float64), b[sel].astype(np.float64))
    if x.size < 2:
        return dict(n=int(x.size), median_ratio=np.nan, rms=np.nan, corr=np.nan)
    return dict(n=int(x.size), median_ratio=float(np.median(x / y)), rms=float(np.sqrt(np.mean((x - y)**2) / np.mean(x**2))),
                corr=float(np.corrcoef(x, y)[0, 1]))


def label_side(sa, sb, label_dirs, beam):
    for s in (sa, sb):
        if s.code == 'bonsai':
            return s
    if label_dirs and beam in label_dirs:
        return Side(label_dirs[beam])
    return None


def print_cells(args, pairs_dirs, label_root=None):
    label_dirs = runset_dirs(label_root) if label_root else None
    acc = {}
    for (beam, da, db) in pairs_dirs:
        (sa, sb) = (Side(da), Side(db))
        check_pair(sa, sb)
        (ga, gb) = (load_grid(sa, args.cache), load_grid(sb, args.cache))
        lab = label_side(sa, sb, label_dirs, beam)
        full = bonsai_fully_running(lab) if lab else None
        (a, b) = (ga['val'], gb['val'])
        live = (a != 0) & (b != 0)
        hi = (a > 6) | (b > 6)
        for (ir, (lo, hi_r)) in enumerate(sa.ranges):
            rows = np.zeros(a.shape[0], dtype=bool)
            rows[lo:hi_r] = True
            sels = {'live in both': live & rows[:, None]}
            if full is not None:
                sels['bonsai fully running'] = sels['live in both'] & full
                sels['bonsai partly running'] = sels['live in both'] & ~full
            for (nm, s) in sels.items():
                for (sub, ss) in (('all', s), ('above 6', s & hi)):
                    acc.setdefault((ir, nm, sub), []).append((a[ss], b[ss]))
    print(f'  {"DM range":>14s}  {"cells":24s} {"":8s} {"n":>10s} {"median A/B":>10s} {"rms(A-B)/rms(A)":>15s} {"corr":>6s}')
    for (key, lst) in acc.items():
        (ir, nm, sub) = key
        x = np.concatenate([u for (u, _) in lst])
        y = np.concatenate([v for (_, v) in lst])
        st = cell_stats(x, y, np.ones(x.shape, dtype=bool))
        (lo, hi_r) = sa.ranges[ir]
        print(f'  {sa.row_dm(lo) - sa.dm_step / 2:6.0f}-{sa.row_dm(hi_r - 1) + sa.dm_step / 2:6.0f}  {nm:24s} {sub:8s} {st["n"]:10d}'
              f' {st["median_ratio"]:10.4f} {st["rms"]:15.4f} {st["corr"]:6.3f}')


def cmd_cells(args):
    pd = pair_dirs(args.a, args.b, args.beams)
    prebuild([d for (_, da, db) in pd for d in (da, db)], args.cache, args.j)
    (sa, sb) = (Side(pd[0][1]), Side(pd[0][2]))
    print(f'Cell by cell on the common grid: A = {args.a} ({sa.label()}), B = {args.b} ({sb.label()}), {len(pd)} beams.')
    print_cells(args, pd, args.label)
    return 0


def cmd_floor(args):
    pd = pair_dirs(args.a, args.b, args.beams)
    prebuild([d for (_, da, db) in pd for d in (da, db)], args.cache, args.j)
    (sa, sb) = (Side(pd[0][1]), Side(pd[0][2]))
    print(f'Floor: A = {args.a} ({sa.label()}), B = {args.b} ({sb.label()}), {len(pd)} beams.')
    if sa.code != sb.code:
        print('  (not two runs of one code)')
    print_cells(args, pd, args.label)
    print('\n  Events: the fraction matched, and |SNR difference| of matched events (percentiles 50, 95, 99):')
    fl = floor_snr([(args.a, args.b)], args.thresholds, args.cache)[0]
    for (t, d) in fl.items():
        print(f'    threshold {t:4.1f}: {d["matched"]} of {d["events"]} events matched ({d["matched"] / max(d["events"], 1):.4f});'
              f' |dSNR| {d["p50"]:.3f} / {d["p95"]:.3f} / {d["p99"]:.3f}')
    wf = weight_floor([(args.a, args.b)], args.beams)[0]
    print(f'\n  Weights: 95th percentile of |q - 1| (see weights): {wf:.4f}')
    print('\n  The mask filler\'s state (filler.npy):')
    for (beam, da, db) in pd:
        (fa, fb) = (Side(da).run.filler(), Side(db).run.filler())
        if fa is None or fb is None:
            print(f'    {beam}: no filler.npy')
            continue
        same = np.array_equal(np.asarray(fa), np.asarray(fb))
        print(f'    {beam}: {"identical" if same else "DIFFERENT, max |difference| %.3g" % np.max(np.abs(np.asarray(fa) - np.asarray(fb)))}')
    return 0


# -------------------------------------------------------------------------------------------------
#
# events


class PairContext:
    """The per-beam state that the causes of unmatched events need, computed when first needed."""

    def __init__(self, sp, sbon, gp, gb, cache, nsub):
        (self.sp, self.sb, self.gp, self.gb, self.cache, self.nsub) = (sp, sbon, gp, gb, cache, nsub)
        self._live = self._starts = self._q = self._fe = None

    def pirate_live(self):
        if self._live is None:
            live = pirate_live_rows(self.sp)
            self._live = (live, first_true(live))
        return self._live

    def bonsai_starts(self):
        if self._starts is None:
            self._starts = bonsai_tree_starts(self.sb)
        return self._starts

    def q(self):
        """{(pirate tree, profile, beta): (q, started)}"""
        if self._q is None:
            self._q = {d['key']: normalized_ratio(d['wa'], d['wb']) for d in weight_pairs(self.sp, self.sb)}
        return self._q

    def frontend(self):
        if self._fe is None:
            self._fe = frontend_differences(self.sp, self.sb, self.cache)
        return self._fe


def pirate_winner(sp, gp, row, col):
    (i, _, c, idm, it) = native_cell(sp, gp, row, col)
    d = sp.run.decode(i, c, idm, it)
    d.update(tree=i, chunk=c, gamma=bonsai_profile(i, d['profile'])[0])
    return d


def assign_cause(e, code, ctx, thresh, snr_floor, w_floor):
    """The cause of unmatched event e of run 'code' (see the module docstring)."""
    (sp, sb, gp, gb) = (ctx.sp, ctx.sb, ctx.gp, ctx.gb)
    (row, col) = (e.row, e.col)
    c = col // sp.ncpc
    if e.snr - e.other_max < snr_floor:
        return 'near threshold'
    if code == 'pirate':
        w = pirate_winner(sp, gp, row, col)
        (starts, _) = ctx.bonsai_starts()
        gam = w['gamma']
        if c < starts[gam, row]:
            return 'startup'
        if bonsai_tree_cell(sb, gam, row, col) == 0:
            return 'trigger mask'
        i = w['tree']
        k = pirate_weight_cell(sp, i, w['dm'])
        qs = [ctx.q()[(i, w['profile'], beta)][0][c, k] for beta in range(2)]
        if all(np.isfinite(x) and x > 1 + w_floor for x in qs):
            return 'normalization'
    else:
        (live, start) = ctx.pirate_live()
        if c < start[row]:
            return 'startup'
        if not live[c, row]:
            return 'trigger mask'
        (gam, beta, _, _, _) = native_cell(sb, gb, row, col)
        i = sp.range_of_row(row)
        k = pirate_weight_cell(sp, i, sp.row_dm(row))
        qs = [ctx.q()[(i, p, beta)][0][c, k] for p in range(sp.geom[i]['P']) if bonsai_profile(i, p)[0] == gam]
        qs = [x for x in qs if np.isfinite(x)]
        if qs and np.median(qs) < 1 / (1 + w_floor):
            return 'normalization'
    (sr, sc) = e.sl
    dm_hi = sp.row_dm(sr.stop - 1)
    (t_lo, t_hi) = (sp.col_time(sc.start) - sweep_seconds(dm_hi), sp.col_time(sc.stop - 1))
    chunks = set(range(max(int(t_lo // sp.chunk_seconds), 0), int(t_hi // sp.chunk_seconds) + 1))
    if chunks & ctx.frontend():
        return 'front end'
    if code == 'pirate' and ctx.nsub > 1:
        w = pirate_winner(sp, gp, row, col)
        if w['freq_hi'] - w['freq_lo'] < 0.99 * (FREQ_HI - FREQ_LO):
            return 'spectrum'
    return 'unexplained'


def event_row(beam, thresh, code, e, sp, sb, gp, gb, full, snr_floor):
    """One event, for the CSV and the tables: its position, the other run's maximum, whether bonsai
    is fully running in its peak cell ('full', from bonsai_fully_running()), the cause, the winners."""
    d = dict(beam=beam, threshold=thresh, code=code, snr=round(e.snr, 4), dm=round(float(sp.row_dm(e.row)), 2),
             time=round(float(sp.col_time(e.col)), 4), ncells=e.ncells, matched=int(e.matched),
             other_max=round(e.other_max, 4), bonsai_full=int(full[e.row, e.col]), cause=e.cause,
             near_literal=int((not e.matched) and e.other_max >= thresh - snr_floor))
    (gx, sx, gy, sy) = (gp, sp, gb, sb) if (code == 'pirate') else (gb, sb, gp, sp)
    for (pfx, s, g, r, cc) in (('', sx, gx, e.row, e.col), ('other_', sy, gy, e.other_row, e.other_col)):
        if r < 0 or g['val'][r, cc] == 0:
            d.update({pfx + 'tree': '', pfx + 'detail': ''})
            continue
        (i, beta, c, idm, it) = native_cell(s, g, r, cc)
        if s.code == 'pirate':
            w = s.run.decode(i, c, idm, it)
            detail = f'dm {w["dm"]:.2f} t {w["time"] - s.t0:.3f} width {w["width"] * 1e3:.1f} ms band {w["freq_lo"]:.0f}-{w["freq_hi"]:.0f}'
        else:
            detail = f'dm {float(s.run.trigger_dm(i, idm)):.2f} t {float(s.run.trigger_time(i, c, it)) - s.t0:.3f} beta {beta}'
        d.update({pfx + 'tree': i, pfx + 'detail': detail})
    return d


def cmd_events(args):
    pd = pair_dirs(args.a, args.b, args.beams)
    floors = args.floor or []
    prebuild([d for (_, da, db) in pd for d in (da, db)] + [d for (a, b) in floors for (_, da, db) in pair_dirs(a, b, args.beams) for d in (da, db)],
             args.cache, args.j)
    (sa0, sb0) = (Side(pd[0][1]), Side(pd[0][2]))
    check(sa0.code == 'pirate' and sb0.code == 'bonsai', 'events: A must be pirate\'s runs and B the old pipeline\'s')
    nsub = int(sa0.trees[0].frequency_subbands.N)

    fl = floor_snr(floors, args.thresholds, args.cache)
    snr_floor = {t: max([f[t]['p95'] for f in fl], default=0.0) for t in args.thresholds}
    wf = weight_floor(floors, args.beams)
    w_floor = max(wf, default=0.0)
    print(f'Events: A = {args.a} ({sa0.label()}), B = {args.b} ({sb0.label()}), {len(pd)} beams.')
    for ((a, b), f, w) in zip(floors, fl, wf):
        print(f'  floor pair {a} vs {b}: 95th percentile of |dSNR| of matched events '
              + ', '.join(f'{f[t]["p95"]:.3f} at {t}' for t in args.thresholds) + f'; of |q - 1|: {w:.4f}')
    print(f'  floors used: |dSNR| ' + ', '.join(f'{snr_floor[t]:.3f} at {t}' for t in args.thresholds) + f'; |q - 1| {w_floor:.4f}')

    rows = []
    hours = 0.0
    gmax = []
    for (beam, da, db) in pd:
        (sp, sb) = (Side(da), Side(db))
        check_pair(sp, sb)
        (gp, gb) = (load_grid(sp, args.cache), load_grid(sb, args.cache))
        ctx = PairContext(sp, sb, gp, gb, args.cache, nsub)
        full = bonsai_fully_running(sb)
        hours += sp.nchunks * sp.chunk_seconds / 3600.0
        for t in args.thresholds:
            (ep, eb) = match_events(gp, gb, t)
            for (code, evs) in (('pirate', ep), ('bonsai', eb)):
                for e in evs:
                    if not e.matched:
                        e.cause = assign_cause(e, code, ctx, t, snr_floor[t], w_floor)
                    rows.append(event_row(beam, t, code, e, sp, sb, gp, gb, full, snr_floor[t]))
        gm = []
        for (s, g) in ((sp, gp), (sb, gb)):
            j = int(np.argmax(g['val']))
            (r, cc) = np.unravel_index(j, g['val'].shape)
            gm.append((float(g['val'][r, cc]), float(s.row_dm(r)), float(s.col_time(cc)), int(g['tree'][r, cc])))
        gmax.append((beam, gm))
        if args.csv:
            os.makedirs(args.csv, exist_ok=True)
            mine = [x for x in rows if x['beam'] == beam]
            with open(os.path.join(args.csv, f'{beam}.csv'), 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(mine[0].keys()) if mine else ['beam'])
                w.writeheader()
                w.writerows(mine)

    for t in args.thresholds:
        print(f'\n  Threshold {t}: events, matched, and unmatched by cause (rates per hour of data, {hours:.3f} h):')
        hdr = f'    {"beam":10s} {"code":7s} {"events":>7s} {"matched":>7s} {"unmatch":>7s}  ' + ' '.join(f'{c[:12]:>12s}' for c in CAUSES)
        print(hdr)
        beams = [b for (b, _, _) in pd]
        for beam in beams + ['total']:
            for code in ('pirate', 'bonsai'):
                ev = [x for x in rows if x['threshold'] == t and x['code'] == code and (beam == 'total' or x['beam'] == beam)]
                um = [x for x in ev if not x['matched']]
                by = [sum(1 for x in um if x['cause'] == c) for c in CAUSES]
                print(f'    {beam:10s} {code:7s} {len(ev):7d} {len(ev) - len(um):7d} {len(um):7d}  ' + ' '.join(f'{n:12d}' for n in by))
            if beam == 'total':
                for code in ('pirate', 'bonsai'):
                    ev = [x for x in rows if x['threshold'] == t and x['code'] == code]
                    um = [x for x in ev if not x['matched']]
                    by = [sum(1 for x in um if x['cause'] == c) / hours for c in CAUSES]
                    print(f'    {"per hour":10s} {code:7s} {len(ev) / hours:7.1f} {(len(ev) - len(um)) / hours:7.1f} {len(um) / hours:7.1f}  '
                          + ' '.join(f'{n:12.1f}' for n in by))
                for (nm, fv) in (('full', 1), ('partly', 0)):
                    for code in ('pirate', 'bonsai'):
                        ev = [x for x in rows if x['threshold'] == t and x['code'] == code and x['bonsai_full'] == fv]
                        um = [x for x in ev if not x['matched']]
                        by = [sum(1 for x in um if x['cause'] == c) for c in CAUSES]
                        print(f'    {nm:10s} {code:7s} {len(ev):7d} {len(ev) - len(um):7d} {len(um):7d}  ' + ' '.join(f'{n:12d}' for n in by))
        nl = sum(x['near_literal'] for x in rows if x['threshold'] == t)
        print(f'    ("full": bonsai fully running in the event\'s peak cell, "partly": the rest. Under the looser rule, other maximum'
              f' within the floor of the threshold, {nl} unmatched events would be "near threshold".)')
        # Matched events: the ratio of the two codes' values.
        for fv in (None, 1):
            mp = [x for x in rows if x['threshold'] == t and x['code'] == 'pirate' and x['matched'] and (fv is None or x['bonsai_full'] == fv)]
            if mp:
                r = np.array([x['snr'] / x['other_max'] for x in mp])
                print(f'    matched pirate events{"" if fv is None else " (bonsai fully running)"}: pirate / bonsai max nearby, median'
                      f' {np.median(r):.3f}, 16-84% {np.percentile(r, 16):.3f}-{np.percentile(r, 84):.3f} ({len(mp)} events)')
        top = sorted([x for x in rows if x['threshold'] == t and not x['matched']], key=lambda x: -x['snr'])[:args.ntop]
        print(f'    The {len(top)} largest unmatched events:')
        for x in top:
            print(f'      {x["beam"]} {x["code"]:6s} SNR {x["snr"]:6.2f} (other {x["other_max"]:5.2f}) DM {x["dm"]:7.1f} t {x["time"]:7.2f}'
                  f' {x["cause"]:14s} | tree {x["tree"]} {x["detail"]} | other: tree {x["other_tree"]} {x["other_detail"]}')

    print('\n  Each beam\'s global maximum on the grid (SNR, DM, time, tree):')
    for (beam, ((s1, d1, t1, i1), (s2, d2, t2, i2))) in gmax:
        print(f'    {beam}: pirate {s1:6.2f} DM {d1:7.1f} t {t1:7.2f} tree {i1}   bonsai {s2:6.2f} DM {d2:7.1f} t {t2:7.2f} tree {i2}')
    return 0


# -------------------------------------------------------------------------------------------------
#
# pulsar


def pulsar_series(side, dm):
    """The run's largest live trigger within PULSAR_DM_WINDOW of 'dm' over all trees, per time cell
    of PULSAR_NT samples (indexed by the reported time): (series, winner), the winner per cell a
    tuple array (tree, beta, chunk, idm, it), -1 where nothing is live."""
    run = side.run
    U = side.nchunks * side.nt_chunk // PULSAR_NT
    best = np.full(U, -np.inf)
    win = np.full((U, 5), -1, dtype=np.int64)
    if side.code == 'pirate':
        for (i, g) in enumerate(side.geom):
            dms = run.trigger_dm(i, np.arange(g['ndm_out']))
            rows = np.flatnonzero(np.abs(dms - dm) <= PULSAR_DM_WINDOW)
            if rows.size == 0:
                continue
            a = np.asarray(run.out_max(i, masked=True))[:, rows, :]
            a = np.where(run.steady(i)[:, rows, :], a, 0)
            a = np.where(a != 0, a, -np.inf)
            j = a.argmax(axis=1)                                         # (nchunks, nt_out)
            v = np.take_along_axis(a, j[:, None, :], axis=1)[:, 0, :]
            k = side.nt_chunk // g['nt_out'] // PULSAR_NT
            (C, T) = np.meshgrid(np.arange(side.nchunks), np.arange(g['nt_out']), indexing='ij')
            info = np.stack([np.full(v.shape, i), np.zeros(v.shape, dtype=np.int64), C, rows[j], T], axis=-1).reshape(-1, 5)
            (v, info) = (np.repeat(v.ravel(), k), np.repeat(info, k, axis=0))
            upd = v > best
            best[upd] = v[upd]
            win[upd] = info[upd]
    else:
        for (gam, g) in enumerate(side.geom):
            dms = run.trigger_dm(gam, np.arange(run.trees[gam]['ndm_coarse']))
            rows = np.flatnonzero(np.abs(dms - dm) <= PULSAR_DM_WINDOW)
            if rows.size == 0:
                continue
            a = np.asarray(run.triggers(gam)[:, rows[0]:rows[-1] + 1, 0])   # (nchunks, nr, 2, ntc)
            a = np.moveaxis(a, 0, 2).reshape(rows.size * 2, -1)              # (nr * 2, T)
            a = np.where(a != 0, a, -np.inf)
            j = a.argmax(axis=0)
            v = a[j, np.arange(a.shape[1])]
            T = np.arange(a.shape[1])
            info = np.stack([np.full(T.shape, gam), j % 2, T // g['ntc'], rows[j // 2], T % g['ntc']], axis=-1)
            k = int(round(g['dt'] / (PULSAR_NT * side.dt_sample)))
            (v, info) = (v[g['lag']:], info[g['lag']:])
            (v, info) = (np.repeat(v, k)[:U], np.repeat(info, k, axis=0)[:U])
            upd = v > best[:v.size]
            best[:v.size][upd] = v[upd]
            win[:v.size][upd] = info[upd]
    return (best, win)


def find_pulses(series, cell_seconds, period):
    """The maxima of a pulsar series above PULSAR_MIN_SNR, brightest first, at most one per half
    period: a sorted array of cell indices."""
    order = np.argsort(-series)
    order = order[series[order] > PULSAR_MIN_SNR]
    blocked = np.zeros(series.size, dtype=bool)
    half = int(period / 2 / cell_seconds)
    out = []
    for u in order:
        if not blocked[u]:
            out.append(int(u))
            blocked[max(u - half, 0):u + half + 1] = True
    return np.array(sorted(out), dtype=np.int64)


def pulsar_compare(sa, sb, dm, period):
    """The pulses of two runs, matched: dict with 'a', 'b' (pulse cells), 'pairs' [(ua, ub)], and the
    series and winners."""
    cell = PULSAR_NT * sa.dt_sample
    (va, wa) = pulsar_series(sa, dm)
    (vb, wb) = pulsar_series(sb, dm)
    (pa, pb) = (find_pulses(va, cell, period), find_pulses(vb, cell, period))
    tol = int(round(PULSAR_TIME_WINDOW / cell))
    pairs = []
    for u in pa:
        if pb.size:
            k = int(np.argmin(np.abs(pb - u)))
            if abs(int(pb[k]) - int(u)) <= tol:
                pairs.append((int(u), int(pb[k])))
    return dict(a=pa, b=pb, pairs=pairs, va=va, vb=vb, wa=wa, wb=wb, cell=cell, tol=tol)


def fine_cell(side, w):
    """For a winner (tree, beta, chunk, idm, it): (DM index, time index) in 0.81 DM x 15.7 ms cells,
    or None if its tree's cells are coarser (pirate trees 1-3, bonsai trees 2-4)."""
    (i, beta, c, idm, it) = [int(x) for x in w]
    if side.code == 'pirate':
        g = side.geom[i]
        if i != 0:
            return None
        return (idm, c * g['nt_out'] + it)
    g = side.geom[i]
    if i > 1:
        return None
    return (idm, c * g['ntc'] + it - g['lag'])


def offsets_text(offs):
    (ddm, dt) = np.array(offs).T
    hd = {int(x): int(n) for (x, n) in zip(*np.unique(ddm, return_counts=True))}
    ht = {int(x): int(n) for (x, n) in zip(*np.unique(dt, return_counts=True))}
    return f'winning cells both in 0.81 DM x 15.7 ms cells: {len(offs)}, DM cell offset A-B {hd}, time cell offset A-B {ht}'


def cmd_pulsar(args):
    pd = pair_dirs(args.a, args.b, args.beams)
    (sa0, sb0) = (Side(pd[0][1]), Side(pd[0][2]))
    print(f'Pulsar at DM {args.dm}, period {args.period} s: A = {args.a} ({sa0.label()}), B = {args.b} ({sb0.label()}).')
    print(f'  Pulses: maxima above {PULSAR_MIN_SNR} within {PULSAR_DM_WINDOW} DM, at most one per half period; matched within'
          f' {PULSAR_TIME_WINDOW * 1e3:.0f} ms.')
    (allr, allo) = ({}, {})
    for (beam, da, db) in pd:
        (sa, sb) = (Side(da), Side(db))
        check_pair(sa, sb)
        r = pulsar_compare(sa, sb, args.dm, args.period)
        cell = r['cell']
        print(f'\n  {beam}: A {len(r["a"])} pulses, B {len(r["b"])}, matched {len(r["pairs"])}.')
        # Width-aware: pirate's pulses where bonsai's tree for the width is not running.
        sp = sa if (sa.code == 'pirate') else (sb if sb.code == 'pirate' else None)
        sbon = sb if (sb.code == 'bonsai') else (sa if sa.code == 'bonsai' else None)
        if sp is not None and sbon is not None:
            (wp, pulses_p, pulses_b, other) = (r['wa'], r['a'], r['b'], r['vb']) if sp is sa else (r['wb'], r['b'], r['a'], r['va'])
            (starts, covered) = bonsai_tree_starts(sbon)
            grow = int(args.dm / sbon.dm_step)
            first_any = int(np.where(covered[:, grow], starts[:, grow], 10**9).min())
            paired = {u for (u, v) in r['pairs']} if sp is sa else {v for (u, v) in r['pairs']}
            not_running = []
            before = []
            decoded = []
            comparable = []
            for u in pulses_p:
                (i, _, c, idm, it) = [int(x) for x in wp[u]]
                d = sp.run.decode(i, c, idm, it)
                decoded.append(d['dm'])
                gam = bonsai_profile(i, d['profile'])[0]
                if c < first_any:
                    before.append((u * cell, r['va' if sp is sa else 'vb'][u]))
                if c < starts[gam, grow]:
                    not_running.append((u * cell, float(r['va' if sp is sa else 'vb'][u]), gam, int(u in paired)))
                else:
                    comparable.append(u)
            if decoded:
                print(f'    pirate\'s decoded DM minus {args.dm}: median {np.median(np.array(decoded) - args.dm):+.3f} over {len(decoded)} pulses'
                      f' (pirate\'s tree-0 DM step {sp.geom[0]["dm_max"] / 32768:.4f})')
            print(f'    pirate\'s pulses before any bonsai tree has started at this DM (chunk {first_any}, {first_any * sp.chunk_seconds:.0f} s):'
                  f' {len(before)}' + (f', brightest {max(v for (_, v) in before):.2f}' if before else ''))
            print(f'    pirate\'s pulses where bonsai\'s tree for the width is not running (pirate only, cause startup): {len(not_running)}'
                  + (f' (of them matched anyway: {sum(m for (*_, m) in not_running)})' if not_running else ''))
            ok_pairs = [(u, v) for (u, v) in r['pairs'] if (u if sp is sa else v) in set(comparable)]
            unmatched_p = [u for u in comparable if u not in paired]
            unmatched_b = [v for v in pulses_b if v not in ({v for (u, v) in r['pairs']} if sp is sa else {u for (u, v) in r['pairs']})]
            print(f'    compared (bonsai running for the width): {len(comparable)} of pirate\'s pulses, {len(ok_pairs)} matched;'
                  f' pirate only {len(unmatched_p)}, bonsai only {len(unmatched_b)}')
        else:
            ok_pairs = r['pairs']
        for (nm, pairs) in (('width-aware', ok_pairs), ('all matched', r['pairs'])):
            if not pairs:
                continue
            ratio = np.array([r['va'][u] / r['vb'][v] for (u, v) in pairs])
            allr.setdefault(nm, []).append(ratio)
            offs = []
            for (u, v) in pairs:
                (fa, fb) = (fine_cell(sa, r['wa'][u]), fine_cell(sb, r['wb'][v]))
                if fa is not None and fb is not None:
                    offs.append((fa[0] - fb[0], fa[1] - fb[1]))
            allo.setdefault(nm, []).extend(offs)
            print(f'    {nm}: SNR ratio A/B median {np.median(ratio):.3f}, 16-84% {np.percentile(ratio, 16):.3f}-{np.percentile(ratio, 84):.3f}'
                  f' ({len(ratio)} pulses, brightest A {max(r["va"][u] for (u, _) in pairs):.2f})' + ('; ' + offsets_text(offs) if offs else ''))
        if args.verbose:
            for (u, v) in r['pairs']:
                print(f'      t {u * cell:8.3f} A {r["va"][u]:6.2f} (tree {r["wa"][u][0]})  B {r["vb"][v]:6.2f} (tree {r["wb"][v][0]})')
    for nm in ('width-aware', 'all matched'):
        if nm in allr:
            x = np.concatenate(allr[nm])
            print(f'\n  All beams, {nm}: SNR ratio A/B median {np.median(x):.3f}, 16-84% {np.percentile(x, 16):.3f}-{np.percentile(x, 84):.3f}'
                  f' ({x.size} pulses)' + ('; ' + offsets_text(allo[nm]) if allo.get(nm) else ''))
    for (a, b) in (args.floor or []):
        xs = []
        for (beam, da, db) in pair_dirs(a, b, args.beams):
            r = pulsar_compare(Side(da), Side(db), args.dm, args.period)
            xs += [r['va'][u] / r['vb'][v] for (u, v) in r['pairs']]
        if xs:
            xs = np.array(xs)
            print(f'  floor {a} vs {b}: SNR ratio median {np.median(xs):.3f}, 16-84% {np.percentile(xs, 16):.3f}-{np.percentile(xs, 84):.3f},'
                  f' std {np.std(xs):.3f} ({xs.size} pulses)')
    return 0


# -------------------------------------------------------------------------------------------------
#
# startup


def cmd_startup(args):
    pd = pair_dirs(args.a, args.b, args.beams)
    (sa0, sb0) = (Side(pd[0][1]), Side(pd[0][2]))
    check(sa0.code == 'pirate' and sb0.code == 'bonsai', 'startup: A must be pirate\'s runs and B the old pipeline\'s')
    tc = sa0.chunk_seconds
    print(f'Startup per DM: A = {args.a} ({sa0.label()}), B = {args.b} ({sb0.label()}), {len(pd)} beams. The first chunk from which'
          f' each code can trigger at pirate\'s weight DMs, in seconds (chunk c starts at c * {tc:.3f} s); median [min, max] over DMs'
          f' and beams, per DM bin (8 per pirate tree). "any profile": bonsai\'s start if one nonzero weight sufficed.')
    rows = []
    for (beam, da, db) in pd:
        (sp, sb) = (Side(da), Side(db))
        check_pair(sp, sb)
        live = pirate_live_rows(sp)
        first_grid = first_true(live)
        for (i, g) in enumerate(sp.geom):
            dms = pirate_weight_dms(sp, i)
            it0 = sp.run.steady_it0(i)
            r = ((dms - g['dm_min']) / (g['dm_max'] - g['dm_min']) * g['ndm_out']).astype(int)
            c = np.arange(sp.nchunks)[:, None]
            rl = ((c + 1) * g['nt_out'] > it0[None, r]) & sp.run.live(i)[:, r]
            p_start = first_true(rl)
            b_all = np.full(dms.shape, 10**9)
            b_any = np.full(dms.shape, 10**9)
            for (gam, gb) in enumerate(sb.geom):
                cov = dms < gb['max_dm']
                (k0, k1, _) = around(bonsai_weight_dms(sb, gam), dms)
                s = bonsai_entry_starts(sb, gam, 'trial')                    # (nent, nbeta)
                st = np.maximum(s[k0], s[k1]).min(axis=1)
                b_all = np.where(cov, np.minimum(b_all, st), b_all)
                w = np.asarray(sb.run.weights(gam)) > 0
                sany = first_true(w.any(axis=(2, 3))) + 1
                b_any = np.where(cov, np.minimum(b_any, np.maximum(sany[k0], sany[k1])), b_any)
            for (j, dm) in enumerate(dms):
                rows.append((beam, i, int(j * 8 // len(dms)), dm, int(p_start[j]), int(b_all[j]), int(b_any[j])))
    print(f'  {"tree":>4s} {"DM bin":>15s} {"pirate (s)":>24s} {"bonsai (s)":>24s} {"pirate - bonsai (s)":>26s} {"any profile":>12s}  never (p, b)')
    for i in range(sa0.run.ntrees):
        for b in range(8):
            sel = [x for x in rows if x[1] == i and x[2] == b]
            if not sel:
                continue
            p = np.array([x[4] for x in sel])
            q = np.array([x[5] for x in sel])
            qa = np.array([x[6] for x in sel])
            ok = (p < sa0.nchunks) & (q < sa0.nchunks)
            f = lambda v: f'{np.median(v) * tc:6.1f} [{v.min() * tc:6.1f}, {v.max() * tc:6.1f}]' if v.size else f'{"-":>24s}'
            (lo, hi) = (min(x[3] for x in sel), max(x[3] for x in sel))
            print(f'  {i:4d} {lo:7.1f}-{hi:7.1f} {f(p[p < sa0.nchunks]):>24s} {f(q[q < sa0.nchunks]):>24s} {f(p[ok] - q[ok]):>26s}'
                  f' {np.median(qa[qa < sa0.nchunks]) * tc if (qa < sa0.nchunks).any() else np.nan:12.1f}'
                  f'  {int((p >= sa0.nchunks).sum())}, {int((q >= sa0.nchunks).sum())}')
    return 0


# -------------------------------------------------------------------------------------------------
#
# weights


def parse_windows(ws):
    out = []
    for w in ws or []:
        (a, b) = w.split('-')
        out.append((float(a), float(b)))
    return out


def masked_cells(side, windows):
    """The trigger mask of one run, per DM range (pirate's tree ranges) and time selection (all
    times, and each window): {(range index, window or None): (cells masked, cells counted)}, each
    DM row counted from its first live trigger on. Pirate: the rows of its trigger mask, each row
    counted from its first live chunk (ChimeOfflineRun.live()). Bonsai:
    cells where either trial is zero, each row counted from when both
    trials have had a nonzero trigger (read_run.trigger_mask_percentage()'s 'any_trial'); a cell's
    time is its reported time."""
    sels = [None] + list(windows)
    acc = {}

    def add(ir, w, m, n):
        x = acc.setdefault((ir, w), [0, 0])
        x[0] += m
        x[1] += n

    if side.code == 'pirate':
        run = side.run
        if run.trigger_mask(0) is None:
            return {}
        for (i, g) in enumerate(side.geom):
            mask = np.asarray(run.trigger_mask(i))
            first = first_true(run.live(i))
            after = np.arange(side.nchunks)[:, None] >= first[None, :]
            tch = (np.arange(side.nchunks) + 0.5) * side.chunk_seconds
            for w in sels:
                ts = np.ones(side.nchunks, dtype=bool) if w is None else ((tch >= w[0]) & (tch < w[1]))
                a = after & ts[:, None]
                add(i, w, int(np.count_nonzero(mask & a)), int(np.count_nonzero(a)))
    else:
        run = side.run
        for (gam, g) in enumerate(side.geom):
            tr = run.triggers(gam)
            (ndm, ntc) = (tr.shape[1], g['ntc'])
            T = side.nchunks * ntc
            tcell = (np.arange(T) + 0.5) * g['dt'] - run.trees[gam]['trigger_lag_dt']
            dms = run.trigger_dm(gam, np.arange(ndm))
            rng = np.array([next((k for (k, (lo, hi)) in enumerate(side.ranges) if side.row_dm(lo) - side.dm_step / 2 <= d < side.row_dm(hi - 1) + side.dm_step / 2), -1) for d in dms])
            for d0 in range(0, ndm, 256):
                z = np.asarray(tr[:, d0:d0 + 256, 0]) == 0                        # (nchunks, nd, 2, ntc)
                z = np.moveaxis(z, 0, 2).reshape(z.shape[1], 2, T)              # (nd, 2, T)
                first = first_true(~z, axis=2).max(axis=1)                       # (nd,)
                both = np.arange(T)[None, :] >= first[:, None]
                zany = z.any(axis=1)
                for w in sels:
                    ts = np.ones(T, dtype=bool) if w is None else ((tcell >= w[0]) & (tcell < w[1]))
                    a = both & ts[None, :]
                    for k in np.unique(rng[d0:d0 + 256]):
                        rr = (rng[d0:d0 + 256] == k)[:, None]
                        add(int(k), w, int(np.count_nonzero(zany & a & rr)), int(np.count_nonzero(a & rr)))
    return {k: tuple(v) for (k, v) in acc.items()}


def cmd_weights(args):
    pd = pair_dirs(args.a, args.b, args.beams)
    (sa0, sb0) = (Side(pd[0][1]), Side(pd[0][2]))
    windows = parse_windows(args.windows)
    print(f'Weights chunk by chunk: A = {args.a} ({sa0.label()}), B = {args.b} ({sb0.label()}), {len(pd)} beams.')
    print(f'  q = (w_A / w_B) / (its median over {RATIO_WINDOW} chunks), after both have started at the DM; rms and 95th percentile'
          f' of q - 1, and the fraction of chunks where one weight is zero and the other not, over DMs, chunks and beams.')
    acc = {}
    for (beam, da, db) in pd:
        (sa, sb) = (Side(da), Side(db))
        check_pair(sa, sb)
        for d in weight_pairs(sa, sb):
            if sa.code == 'pirate' and sb.code == 'pirate' and d['key'][2] != full_band(sa, d['tree']):
                continue
            (q, started) = normalized_ratio(d['wa'], d['wb'])
            tch = (np.arange(sa.nchunks) + 0.5) * sa.chunk_seconds
            for w in [None] + windows:
                ts = np.ones(sa.nchunks, dtype=bool) if w is None else ((tch >= w[0]) & (tch < w[1]))
                s = started & ts[:, None]
                x = q[s & np.isfinite(q)] - 1
                dis = ((d['wa'] > 0) != (d['wb'] > 0))[s]
                e = acc.setdefault((d['key'], w), dict(tree=d['tree'], width=d['width'], dev=[], dis=[0, 0]))
                e['dev'].append(x)
                e['dis'][0] += int(dis.sum())
                e['dis'][1] += int(dis.size)
    for w in [None] + windows:
        print(f'\n  {"all chunks" if w is None else "inside %g-%g s" % w}:')
        print(f'    {"key (tree, profile, trial)":28s} {"width":>6s} {"n":>9s} {"rms(q-1)":>9s} {"p95|q-1|":>9s} {"zero/nonzero":>12s}')
        for ((key, ww), e) in sorted(acc.items(), key=lambda kv: kv[0][0]):
            if ww != w:
                continue
            x = np.concatenate(e['dev'])
            rms = float(np.sqrt(np.mean(x**2))) if x.size else np.nan
            p95 = float(np.percentile(np.abs(x), 95)) if x.size else np.nan
            print(f'    {str(key):28s} {e["width"]:6.2f} {x.size:9d} {rms:9.4f} {p95:9.4f} {e["dis"][0] / max(e["dis"][1], 1):12.5f}')

    for ((a, b), wf) in zip(args.floor or [], weight_floor(args.floor or [], args.beams)):
        print(f'\n  floor {a} vs {b}: 95th percentile of |q - 1| {wf:.4f}')

    print('\n  The trigger mask: percentage of coarse trigger cells masked, each DM row counted from its first live trigger on,'
          ' summed over beams; per DM range (pirate\'s trees), over all times and inside each window:')
    for (nm, root) in (('A', args.a), ('B', args.b)):
        acc2 = {}
        for (beam, da, db) in pd:
            s = Side(da if nm == 'A' else db)
            for (k, v) in masked_cells(s, windows).items():
                x = acc2.setdefault(k, [0, 0])
                x[0] += v[0]
                x[1] += v[1]
        label = Side(pd[0][1] if nm == 'A' else pd[0][2]).label()
        print(f'    {nm} ({label}):')
        for w in [None] + windows:
            vals = []
            for ir in range(len(sa0.ranges)):
                (m, n) = acc2.get((ir, w), (0, 0))
                vals.append(f'{100.0 * m / n:7.3f}' if n else '      -')
            (m, n) = [sum(acc2.get((ir, w), (0, 0))[j] for ir in range(len(sa0.ranges))) for j in (0, 1)]
            print(f'      {"all times" if w is None else "%g-%g s" % w:14s} ' + ' '.join(vals) + f'   all {100.0 * m / n if n else np.nan:7.3f}')
    return 0


# -------------------------------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--beams', nargs='+', default=None, help='only these beams (e.g. beam_2121)')
    common.add_argument('--cache', default=None, help='directory for the grids (about 100 MB per run)')
    common.add_argument('-j', type=int, default=12, help='grids built in parallel (default 12)')
    sub = p.add_subparsers(dest='cmd', required=True)

    s = sub.add_parser('grid', parents=[common])
    s.add_argument('runsets', nargs='+')
    s = sub.add_parser('selfcheck', parents=[common])
    s.add_argument('runsets', nargs='+')
    for nm in ('cells', 'floor', 'events', 'pulsar', 'startup', 'weights'):
        s = sub.add_parser(nm, parents=[common])
        s.add_argument('a')
        s.add_argument('b')
        if nm in ('cells', 'floor'):
            s.add_argument('--label', default=None, help='old-pipeline runset for the "bonsai fully running" label')
        if nm in ('floor', 'events'):
            s.add_argument('--thresholds', type=float, nargs='+', default=list(THRESHOLDS))
        if nm in ('events', 'pulsar', 'weights'):
            s.add_argument('--floor', nargs=2, action='append', metavar=('A', 'B'), default=None)
        if nm == 'events':
            s.add_argument('--csv', default=None)
            s.add_argument('--ntop', type=int, default=10)
        if nm == 'pulsar':
            s.add_argument('-v', '--verbose', action='store_true', help='list the matched pulses')
            s.add_argument('--dm', type=float, required=True)
            s.add_argument('--period', type=float, required=True)
        if nm == 'weights':
            s.add_argument('--windows', nargs='+', default=None, metavar='T0-T1')

    args = p.parse_args()
    if args.cmd == 'grid':
        dirs = [d for rs in args.runsets for d in runset_dirs(rs).values() if (not args.beams) or (os.path.basename(d) in args.beams)]
        check(args.cache, 'grid: --cache is required')
        prebuild(dirs, args.cache, max(args.j, 2))
        print(f'{len(dirs)} grids in {args.cache}')
        return 0
    return {'selfcheck': cmd_selfcheck, 'cells': cmd_cells, 'floor': cmd_floor, 'events': cmd_events, 'pulsar': cmd_pulsar,
            'startup': cmd_startup, 'weights': cmd_weights}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
