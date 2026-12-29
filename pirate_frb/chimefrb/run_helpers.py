"""Building blocks for 'pirate_frb cfrb show_run' and 'pirate_frb cfrb compare_runs'.

These two tools report on run directories of pirate's offline search (ChimeRunReader) or the old
CHIME pipeline (BonsaiRunReader): show_run on one run (show_run.py), and compare_runs on two
(compare_runs.py).

Everything here goes through the readers' common accessors (see ChimeRunReader's class
docstring), so nothing depends on which code made a run, or on its config. Each quantity is
defined once, here, and both commands use the same definition.

  - open_run(), run_dirs(): a run, and the run directories of a run set (one per beam).
  - Grid: the common grid of a set of runs (the coarsest DM and time cells of any of their
    trees, into which every tree's coarse cells nest), and RunView, one run on it: its live
    triggers reduced to the grid, with each cell's winner (native_cell(), winner(), describe()
    to go back to the run's own trigger), liveness at the grid's rows, and the weights there.
  - Per-run quantities on a RunView: startup() (per grid row, the first fully live and the
    first live chunk), grid_tmask_counts() (the trigger mask on the grid), global_max(), and
    the grid values that events are found in (RunView.common_values(), find_events()).
  - pulsar_series(), find_pulses(): a pulsar's pulses in one run.
  - Hist (percentiles of many values), dm_bins(), and small text helpers for the reports.
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .BonsaiRunReader import BonsaiRunReader
from .ChimeRunReader import ChimeRunReader


DEFAULT_THRESHOLDS = (7.0, 8.5, 10.0)

# Profiles of two runs (or a profile and a given width) are the same width if their widths
# agree to this fraction.
WIDTH_RTOL = 0.01

# Startup tables: DM bins per DM range of the grid.
NDM_BINS = 8

# A pulsar's pulses are maxima above PULSAR_MIN_SNR of the largest trigger within
# PULSAR_DM_WINDOW of the pulsar's DM.
PULSAR_MIN_SNR = 6.0
PULSAR_DM_WINDOW = 2.0


class RunError(Exception):
    """The inputs are unusable.

    That is: missing or unreadable runs, runs that cannot be compared (of different files or time
    axes), or trees that do not nest in a common grid. The commands built on this module exit with
    status 1."""


# -------------------------------------------------------------------------------------------------
#
# Small helpers


def first_true(x, axis=0):
    """The first index along 'axis' where x is True, or the axis length if never."""
    x = np.asarray(x)
    return np.where(x.any(axis=axis), x.argmax(axis=axis), x.shape[axis])


def same_width(a, b):
    """Two widths are the same to WIDTH_RTOL."""
    return abs(a - b) <= WIDTH_RTOL * max(a, b)


def ranges_text(ints):
    """'1-3, 7' for [1, 2, 3, 7]."""
    (ret, ints) = ([], sorted(int(i) for i in ints))
    for i in ints:
        if ret and (i == ret[-1][1] + 1):
            ret[-1][1] = i
        else:
            ret.append([i, i])
    return ', '.join(f'{a}' if (a == b) else f'{a}-{b}' for (a, b) in ret)


def med_range(x, scale=1.0):
    """'median [min, max]' of x times 'scale', to 0.1; '-' if x is empty."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return '-'
    return f'{np.median(x) * scale:.1f} [{x.min() * scale:.1f}, {x.max() * scale:.1f}]'


def pool_map(fn, jobs, nproc):
    """[fn(*job) for job in jobs], in up to nproc processes.

    'fn' must be a module-level function, and the jobs' arguments picklable: the workers are new
    processes, which import fn's module (about 1 s, for pirate_frb). They also import the caller's
    __main__ (not in a notebook), so a script that gets here needs an
    ``if __name__ == '__main__':`` guard; without one, the script runs again inside the worker
    server."""
    if (nproc <= 1) or (len(jobs) <= 1):
        return [fn(*job) for job in jobs]

    # Workers come from a 'forkserver' (a clean process started by exec), not from fork() of
    # this one. The caller may have used CUDA or started threads (any test process, or a
    # notebook), and a forked copy of such a process inherits driver state and locks it
    # cannot use: under 'python -m pirate_frb test --cfrb', forked workers segfaulted in np.load().
    ctx = multiprocessing.get_context('forkserver')
    with ProcessPoolExecutor(min(nproc, len(jobs)), mp_context=ctx) as ex:
        futs = [ex.submit(fn, *job) for job in jobs]
        return [f.result() for f in futs]


class Hist:
    """Percentiles of values that can be too many to keep.

    The values are accumulated in one process per beam, and merged. Up to NEXACT values are kept,
    and their percentiles are numpy's; beyond that, a histogram, with linear bins on [lo, hi), or
    logarithmic bins of |x| from 'lo' to 'hi' with ``log=True``. Values outside go to an underflow
    or overflow count (and, for log bins, exact zeros to their own count); the percentiles
    interpolate within a bin, so they are good to a fraction of a bin. Also keeps the count, the
    exact maximum, and the sum of squares.
    Two Hists of the same bins merge with '+='. With ``log=True``, the values are |x|."""

    NEXACT = 100000

    def __init__(self, lo, hi, nbins, log=False):
        (self.lo, self.hi, self.nbins, self.log) = (float(lo), float(hi), int(nbins), bool(log))
        self.counts = np.zeros(self.nbins + 2, dtype=np.int64)      # [underflow, bins..., overflow]
        self.nzero = 0
        self.n = 0
        self.max = -np.inf
        self.sumsq = 0.0
        self.exact = []           # the values while there are at most NEXACT, else None

    def _pos(self, x):
        if self.log:
            return (np.log(x) - np.log(self.lo)) / (np.log(self.hi) - np.log(self.lo)) * self.nbins
        return (x - self.lo) / (self.hi - self.lo) * self.nbins

    def add(self, x):
        x = np.asarray(x, dtype=np.float64).ravel()
        x = x[np.isfinite(x)]
        if self.log:
            x = np.abs(x)
        if x.size == 0:
            return
        self.n += x.size
        self.max = max(self.max, float(x.max()))
        self.sumsq += float(np.sum(x * x))
        if self.exact is not None:
            self.exact.append(x)
            if self.n > self.NEXACT:
                self.exact = None
        self._bin(x)

    def _bin(self, x):
        if self.log:
            z = (x == 0)
            self.nzero += int(np.count_nonzero(z))
            x = x[~z]
        k = np.floor(self._pos(x)).astype(np.int64)
        k = np.clip(k, -1, self.nbins) + 1
        self.counts += np.bincount(k, minlength=self.nbins + 2)

    def __iadd__(self, other):
        self.counts += other.counts
        self.nzero += other.nzero
        self.n += other.n
        self.max = max(self.max, other.max)
        self.sumsq += other.sumsq
        if (self.exact is not None) and (other.exact is not None) and (self.n <= self.NEXACT):
            self.exact = self.exact + other.exact
        else:
            self.exact = None
        return self

    def percentile(self, q):
        """The q-th percentile (0 <= q <= 100), NaN if empty."""
        if self.n == 0:
            return np.nan
        if self.exact is not None:
            return float(np.percentile(np.concatenate(self.exact), q))
        target = q / 100.0 * self.n
        cum = self.nzero
        if target <= cum:
            return 0.0
        for (k, c) in enumerate(self.counts):
            if c and (cum + c >= target):
                if k == 0:
                    return self.lo
                if k == self.nbins + 1:
                    return self.max
                frac = (target - cum) / c
                pos = (k - 1) + frac
                if self.log:
                    return float(np.exp(np.log(self.lo) + pos / self.nbins * (np.log(self.hi) - np.log(self.lo))))
                return self.lo + pos / self.nbins * (self.hi - self.lo)
            cum += c
        return self.max

    def rms(self):
        return np.sqrt(self.sumsq / self.n) if self.n else np.nan


# -------------------------------------------------------------------------------------------------
#
# Runs


def open_run(rundir):
    """The reader of a run directory, of either code.

    BonsaiRunReader for the old pipeline's (it has runner.json), ChimeRunReader otherwise. Raises
    RunError if it cannot be read."""
    rundir = os.path.abspath(str(rundir).rstrip('/'))
    try:
        if os.path.exists(os.path.join(rundir, 'runner.json')):
            return BonsaiRunReader(rundir)
        return ChimeRunReader(rundir)
    except (OSError, KeyError, ValueError) as e:
        raise RunError(f'{rundir}: not a readable run directory ({type(e).__name__}: {e})')


def run_dirs(root):
    """{beam name: run directory} for a run directory, or a directory of them."""
    root = os.path.abspath(str(root).rstrip('/'))
    if os.path.exists(os.path.join(root, 'manifest.json')):
        return {os.path.basename(root): root}
    if not os.path.isdir(root):
        raise RunError(f'{root}: no such directory')
    ret = {d: os.path.join(root, d) for d in sorted(os.listdir(root))
           if os.path.exists(os.path.join(root, d, 'manifest.json'))}
    if not ret:
        raise RunError(f'{root}: neither a run directory nor a directory of them')
    return ret


def tree_summary(run):
    """One string per tree: DM range, coarse cells, lag, widths and bands."""
    ret = []
    for i in range(run.ntrees):
        g = run.tree_geometry(i)
        nb = len({tuple(round(x, 3) for x in b) for b in g.bands})
        ret.append(f'{g.dm_min:.0f}-{g.dm_max:.0f}: {g.ndm} x {g.dm_cell:.3g} DM, {g.nt_cell} samples'
                   + (f', lag {g.lag:g}' if g.lag else '') + f', widths {min(g.widths):g}-{max(g.widths):g} ({g.nprofiles})'
                   + f', {nb} band(s)' + (f', {g.nspectral} spectral trials' if g.nspectral != nb else ''))
    return ret


# -------------------------------------------------------------------------------------------------
#
# The common grid


class Grid:
    """The common grid of a set of runs of the same files (or of one run).

    Its cells are ``dm_cell`` x ``nt_cell`` samples, the largest coarse DM cell and the largest
    coarse time cell of any tree of the runs. Grid row r covers DMs ``(r, r + 1) * dm_cell`` (the
    origin is DM 0), and grid column j the reported arrival times (at the bottom of the band)
    ``(j, j + 1) * nt_cell`` samples after the run's first sample.

    Every tree's coarse cells must nest in grid cells: whole ratios of the cell sizes, DM ranges
    that start and end on grid rows, and whole-cell reporting lags. The constructor raises
    RunError, naming the run and tree, if one does not.

    Attributes (read-only): ``dm_cell``, ``nt_cell``, ``ngrow``, ``ngcol``, ``ncpc`` (grid columns
    per chunk), ``nchunks``, ``chunk_seconds``, ``row_lo``, ``row_hi`` (the rows that every run
    searches), ``ranges`` (that span split at every tree's DM boundaries, as (lo, hi) rows).
    """

    def __init__(self, runs):
        trees = [(r, i, r.tree_geometry(i)) for r in runs for i in range(r.ntrees)]
        r0 = runs[0]
        self.dt_sample = r0.dt_sample
        self.nt_chunk = r0.nt_chunk
        self.nchunks = r0.nchunks
        self.chunk_seconds = r0.nt_chunk * r0.dt_sample
        self.dm_cell = max(g.dm_cell for (_, _, g) in trees)
        self.nt_cell = max(g.nt_cell for (_, _, g) in trees)
        if self.nt_chunk % self.nt_cell:
            raise RunError(f'the grid\'s time cell ({self.nt_cell} samples) does not divide a chunk ({self.nt_chunk})')
        self.ncpc = self.nt_chunk // self.nt_cell
        self.ngcol = self.nchunks * self.ncpc

        spans = {}
        for (r, i, g) in trees:
            (r0_, ng, _, _, _) = self.tree_map(g, f'{r.rundir}: tree {i}')
            spans.setdefault(id(r), []).append((r0_, r0_ + ng))
        self.ngrow = max(hi for s in spans.values() for (_, hi) in s)
        self.row_lo = max(min(lo for (lo, _) in s) for s in spans.values())
        self.row_hi = min(max(hi for (_, hi) in s) for s in spans.values())
        if self.row_lo >= self.row_hi:
            raise RunError('the runs search no DM range in common')
        edges = {self.row_lo, self.row_hi}
        for s in spans.values():
            edges |= {x for (lo, hi) in s for x in (lo, hi) if self.row_lo < x < self.row_hi}
        edges = sorted(edges)
        self.ranges = list(zip(edges[:-1], edges[1:]))

    def tree_map(self, g, where='a tree'):
        """How a tree's coarse cells map to the grid, checking that they nest.

        Returns (first grid row, grid rows, coarse DM cells per grid row, coarse time cells per grid
        column, lag in coarse cells)."""
        ratio = self.dm_cell / g.dm_cell
        kd = int(round(ratio))
        if abs(ratio - kd) > 1e-4 * ratio:
            raise RunError(f'{where}: its coarse DM cell ({g.dm_cell:.6g}) does not divide the grid\'s ({self.dm_cell:.6g})')
        if self.nt_cell % g.nt_cell:
            raise RunError(f'{where}: its coarse time cell ({g.nt_cell} samples) does not divide the grid\'s ({self.nt_cell})')
        x = g.dm_min / self.dm_cell
        if abs(x - round(x)) > 1e-3:
            raise RunError(f'{where}: its DM range starts at {g.dm_min:.6g}, inside a grid row of {self.dm_cell:.6g}')
        if g.ndm % kd:
            raise RunError(f'{where}: its {g.ndm} coarse DM cells are not whole grid rows of {kd}')
        if abs(g.lag - round(g.lag)) > 1e-6:
            raise RunError(f'{where}: its reporting lag ({g.lag:g} coarse cells) is not a whole number of cells')
        return (int(round(x)), g.ndm // kd, kd, self.nt_cell // g.nt_cell, int(round(g.lag)))

    def row_dm(self, row):
        """The DM at the centre of grid row 'row'."""
        return (np.asarray(row) + 0.5) * self.dm_cell

    def col_time(self, col):
        """The reported time at the centre of grid column 'col'.

        In seconds after the run's first sample."""
        return (np.asarray(col) + 0.5) * self.nt_cell * self.dt_sample

    def range_of_row(self, row):
        """The index of the DM range that holds 'row', or -1."""
        for (k, (lo, hi)) in enumerate(self.ranges):
            if lo <= row < hi:
                return k
        return -1

    def range_text(self, k):
        (lo, hi) = self.ranges[k]
        return f'{lo * self.dm_cell:.0f}-{hi * self.dm_cell:.0f}'


def dm_bins(G):
    """The DM bins of the startup tables, as [(range index, first row, end row)].

    Each DM range of the grid is split into NDM_BINS bins of whole grid rows; empty bins are left
    out."""
    out = []
    for (k, (lo, hi)) in enumerate(G.ranges):
        for b in range(NDM_BINS):
            r0 = lo + (hi - lo) * b // NDM_BINS
            r1 = lo + (hi - lo) * (b + 1) // NDM_BINS
            if r1 > r0:
                out.append((k, r0, r1))
    return out


class RunView:
    """One run on a Grid: its live triggers, liveness and weights.

    Holds its live triggers reduced to the grid, and what the reports need at the grid's rows
    (liveness, weights), each computed when first asked for. A grid row's DM is its centre, and a
    tree's value at a grid row is that of its coarse DM cell at that DM."""

    def __init__(self, run, grid):
        self.run = run
        self.grid = grid
        self.trees = []
        for i in range(run.ntrees):
            g = run.tree_geometry(i)
            (r0, ng, kd, kt, lag) = grid.tree_map(g, f'{run.rundir}: tree {i}')
            self.trees.append(dict(itree=i, g=g, r0=r0, ng=ng, kd=kd, kt=kt, lag=lag))
        self._grid = None
        self._tl = {}
        self._wt = {}
        self._full = self._any = None

    def covering(self, row):
        """The trees whose DM range holds grid row 'row'."""
        return [t for t in self.trees if t['r0'] <= row < t['r0'] + t['ng']]

    # -- the grid of live triggers

    def grid_values(self):
        """The run's live triggers on the grid (:meth:`build_grid`), computed once."""
        if self._grid is None:
            self._grid = self.build_grid()
        return self._grid

    def common_values(self):
        """The grid's values that events are found in: zero outside the grid's common DM range.

        A new array: ``grid_values()['val']``, zeroed outside rows ``row_lo`` to ``row_hi``."""
        G = self.grid
        rows_ok = np.zeros(G.ngrow, dtype=bool)
        rows_ok[G.row_lo:G.row_hi] = True
        return np.where(rows_ok[:, None], self.grid_values()['val'], 0)

    def build_grid(self, block_rows=128):
        """The run's live triggers (the readers' live_triggers()) reduced to the grid.

        The reduction is the maximum over trees, trials and the coarse cells inside each grid cell.
        A dict of (ngrow, ngcol) arrays: 'val' (float32, zero where the run has no live trigger),
        and the winner, 'tree' (uint8), 'spec' (uint8, the spectral trial live_triggers() reported,
        else 0) and 'sub' (int32, the winning coarse cell inside the grid cell, row offset * kt +
        time offset). A coarse cell with global time index T goes to column (T - lag) // kt; the
        cells of the first 'lag' indices report times before the run, and are dropped."""
        G = self.grid
        val = np.zeros((G.ngrow, G.ngcol), dtype=np.float32)
        tree = np.zeros(val.shape, dtype=np.uint8)
        spec = np.zeros(val.shape, dtype=np.uint8)
        sub = np.zeros(val.shape, dtype=np.int32)
        for t in self.trees:
            (i, g, kd, kt, lag) = (t['itree'], t['g'], t['kd'], t['kt'], t['lag'])
            T = G.nchunks * g.nt_per_chunk
            for b0 in range(0, t['ng'], block_rows):
                b1 = min(b0 + block_rows, t['ng'])
                (x, s) = self.run.live_triggers(i, slice(b0 * kd, b1 * kd))     # (nchunks, nr, ntc)
                nr = x.shape[1]
                x = x.transpose(1, 0, 2).reshape(nr, T)
                s = np.zeros(x.shape, dtype=np.uint8) if (s is None) else s.transpose(1, 0, 2).reshape(nr, T)
                (x, s) = (_shift_time(x, lag), _shift_time(s, lag))
                shape = (b1 - b0, kd, G.ngcol, kt)
                x = x.reshape(shape).transpose(0, 2, 1, 3).reshape(b1 - b0, G.ngcol, kd * kt)
                s = s.reshape(shape).transpose(0, 2, 1, 3).reshape(b1 - b0, G.ngcol, kd * kt)
                j = x.argmax(axis=2)
                m = np.take_along_axis(x, j[:, :, None], axis=2)[:, :, 0]
                rows = slice(t['r0'] + b0, t['r0'] + b1)
                upd = m > val[rows]
                val[rows][upd] = m[upd]
                tree[rows][upd] = i
                spec[rows][upd] = np.take_along_axis(s, j[:, :, None], axis=2)[:, :, 0][upd]
                sub[rows][upd] = j[upd]
        return dict(val=val, tree=tree, spec=spec, sub=sub)

    def native_cell(self, row, col):
        """The run's own coarse trigger that won grid cell (row, col).

        Returns (tree, spectral trial, chunk, coarse DM index, time index in the chunk)."""
        gv = self.grid_values()
        (i, s, j) = (int(gv['tree'][row, col]), int(gv['spec'][row, col]), int(gv['sub'][row, col]))
        t = self.trees[i]
        idm = (row - t['r0']) * t['kd'] + j // t['kt']
        (c, it) = divmod(col * t['kt'] + j % t['kt'] + t['lag'], t['g'].nt_per_chunk)
        return (i, s, int(c), int(idm), int(it))

    def winner(self, row, col):
        """The reader's winner() of grid cell (row, col), or None where the grid is zero."""
        if not (self.grid_values()['val'][row, col] > 0):
            return None
        (i, s, c, idm, it) = self.native_cell(row, col)
        return self.run.winner(i, c, idm, it, s)

    def describe(self, row, col):
        """One line about the winner of grid cell (row, col), for -v."""
        w = self.winner(row, col)
        if w is None:
            return 'nothing live'
        g = self.run.tree_geometry(w['tree'])
        ws = sorted({g.widths[p] for (_, p) in w['trials']})
        ms = 1e3 * self.run.dt_sample
        wtxt = f'{ws[0] * ms:.1f} ms' if (len(ws) == 1) else f'{ws[0] * ms:.1f}-{ws[-1] * ms:.1f} ms'
        spec = {g.spectral_index[s] for (s, _) in w['trials']} - {None}
        return (f'tree {w["tree"]} DM {w["dm"]:.2f} t {w["time"] - self.run.t0:.3f} width {wtxt}'
                f' band {w["band"][0]:.0f}-{w["band"][1]:.0f}' + (f' spectral trial {min(spec)}' if spec else ''))

    # -- liveness and weights at the grid's rows

    def _centre_rows(self, t):
        """For each grid row of tree t, the coarse DM cell at the row's centre."""
        return np.arange(t['ng']) * t['kd'] + t['kd'] // 2

    def trial_live(self, i):
        """(nchunks, ng, S, P) bool: the reader's trial_live() of tree i at its grid rows."""
        if i not in self._tl:
            t = self.trees[i]
            self._tl[i] = np.ascontiguousarray(self.run.trial_live(i)[:, self._centre_rows(t)])
        return self._tl[i]

    def weights(self, i):
        """(nchunks, ng, S, P) float64: the reader's weights_at() of tree i at its grid rows' DMs.

        None if the run has no weights."""
        if i not in self._wt:
            t = self.trees[i]
            self._wt[i] = self.run.weights_at(i, self.grid.row_dm(t['r0'] + np.arange(t['ng'])))
        return self._wt[i]

    def full_live(self):
        """(nchunks, ngrow) bool: every trial of every tree that searches the row's DM is live.

        False where no tree searches it."""
        if self._full is None:
            G = self.grid
            full = np.ones((G.nchunks, G.ngrow), dtype=bool)
            covered = np.zeros(G.ngrow, dtype=bool)
            for t in self.trees:
                rows = slice(t['r0'], t['r0'] + t['ng'])
                full[:, rows] &= self.trial_live(t['itree']).all(axis=(2, 3))
                covered[rows] = True
            self._full = full & covered[None, :]
        return self._full

    def any_live(self):
        """(nchunks, ngrow) bool: some trial of some tree that searches the row's DM is live."""
        if self._any is None:
            G = self.grid
            a = np.zeros((G.nchunks, G.ngrow), dtype=bool)
            for t in self.trees:
                a[:, t['r0']:t['r0'] + t['ng']] |= self.trial_live(t['itree']).any(axis=(2, 3))
            self._any = a
        return self._any

    def live_for_widths(self, row, widths):
        """(nchunks,) bool: some trial at grid row 'row' of a width in 'widths' is live.

        None if the run searches none of those widths there."""
        ret = None
        for t in self.covering(row):
            ps = [p for (p, w) in enumerate(t['g'].widths) if any(same_width(w, x) for x in widths)]
            if ps:
                x = self.trial_live(t['itree'])[:, row - t['r0']][..., ps].any(axis=(1, 2))
                ret = x if (ret is None) else (ret | x)
        return ret

    def bands_at(self, row):
        return [b for t in self.covering(row) for b in t['g'].bands]


def _shift_time(x, lag):
    """Shifts an (nrows, T) array left by 'lag' time indices (right if negative), zero-filled."""
    if lag == 0:
        return x
    z = np.zeros((x.shape[0], abs(lag)), dtype=x.dtype)
    return np.concatenate([x[:, lag:], z], axis=1) if (lag > 0) else np.concatenate([z, x[:, :lag]], axis=1)


# -------------------------------------------------------------------------------------------------
#
# Per-run quantities on the grid


def startup(view):
    """The first chunk in which the run is fully live, and in which it is live at all, per grid row.

    Over the grid's common DM range (rows ``row_lo`` to ``row_hi``): the first chunk in which every
    trial of every tree that searches the row's DM is live (RunView.full_live()), and the first in
    which some trial is live (RunView.any_live()), or nchunks if never. {'full': (nrows,) int,
    'any': (nrows,) int}."""
    G = view.grid
    rows = slice(G.row_lo, G.row_hi)
    return {'full': first_true(view.full_live()[:, rows]), 'any': first_true(view.any_live()[:, rows])}


def grid_tmask_counts(view):
    """The trigger mask on the grid, one measure for runs of either code.

    An (nranges, 2) int64 array: per DM range of the grid, (masked, counted) over the (tree, grid
    row, trial, chunk) where the trial is counted: from its own first live chunk at the row on,
    masked where it produces no triggers.

    Per trial, since a code's trials can start at different times (bonsai's trees overlap and
    start minutes apart), and a trial that has started and then stops producing triggers is
    masked, whatever the others do."""
    G = view.grid
    counts = np.zeros((len(G.ranges), 2), dtype=np.int64)
    for t in view.trees:
        tl = view.trial_live(t['itree'])                                       # (nchunks, ng, S, P)
        after = np.arange(G.nchunks)[:, None, None, None] >= first_true(tl)[None]
        rng = np.array([G.range_of_row(r) for r in t['r0'] + np.arange(t['ng'])])
        for k in range(len(G.ranges)):
            sel = (rng == k)
            counts[k] += (int(np.count_nonzero(~tl[:, sel] & after[:, sel])), int(np.count_nonzero(after[:, sel])))
    return counts


def tmask_own_text(owns):
    """The text of a run set's own trigger_mask_percentage(), averaged over beams.

    'owns' has one per beam. The mean is of 'all', and for bonsai of its two measures ('any_trial',
    'per_trial')."""

    def mean_pct(v):
        v = [x for x in v if x is not None]
        return f'{np.mean(v):.3f}%' if v else '- (nothing counted)'

    if 'any_trial' in owns[0]:
        return ', '.join(f'{k} {mean_pct([o[k]["all"] for o in owns])}' for k in ('any_trial', 'per_trial'))
    return mean_pct([o['all'] for o in owns])


def tmask_grid_text(G, counts):
    """The text of the trigger mask on the grid, per DM range, from grid_tmask_counts().

    The counts are of one beam, or summed over beams."""
    return ', '.join(f'{G.range_text(k)}: {100.0 * counts[k, 0] / counts[k, 1]:.3f}%' if counts[k, 1] else f'{G.range_text(k)}: -'
                     for k in range(len(G.ranges)))


def tmask_beam_text(own, counts):
    """One beam's trigger mask in a few words.

    Gives its own percentage (bonsai's 'any_trial'), and that on the grid over every DM range."""
    v = own['any_trial']['all'] if ('any_trial' in own) else own['all']
    (m, n) = counts.sum(axis=0)
    return f'own {"-" if v is None else "%.3f%%" % v}, grid {"-" if not n else "%.3f%%" % (100.0 * m / n)}'


def global_max(view):
    """The run's largest live trigger on the grid.

    A dict with 'snr', the grid cell ('row', 'col') and its centre ('dm', 'time' in seconds after
    the run's first sample), the winning 'tree', and 'winner', the reader's winner() of the trigger
    (None if nothing is live)."""
    gv = view.grid_values()['val']
    G = view.grid
    j = int(np.argmax(gv))
    (r, c) = np.unravel_index(j, gv.shape)
    return dict(snr=float(gv[r, c]), row=int(r), col=int(c), dm=float(G.row_dm(r)), time=float(G.col_time(c)),
                tree=int(view.grid_values()['tree'][r, c]), winner=view.winner(r, c))


# -------------------------------------------------------------------------------------------------
#
# Events


class Event:
    """A connected group of grid cells at or above a threshold (diagonal neighbours count).

    Attributes: ``rows``, ``cols`` (its cells, in row-major order), ``snr`` (the largest value),
    ``row``, ``col`` (where; the first such cell in row-major order), ``ncells``, ``rmin``,
    ``rmax``, ``cmin``, ``cmax`` (the bounding box, inclusive); after compare_runs.match_events():
    ``matched``, ``other_max`` (the other grid's largest value within MATCH_RADIUS cells of the
    event, at least 0) and ``other_row``, ``other_col`` (where).
    """

    def __init__(self, rows, cols, vals):
        (self.rows, self.cols) = (rows, cols)
        k = int(np.argmax(vals))
        (self.snr, self.row, self.col) = (float(vals[k]), int(rows[k]), int(cols[k]))
        self.ncells = len(rows)
        (self.rmin, self.rmax, self.cmin, self.cmax) = (int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max()))
        self.matched = False
        (self.other_max, self.other_row, self.other_col) = (0.0, -1, -1)


def _components(n, ei, ej):
    """Connected components of n nodes joined by edges (ei[k], ej[k]).

    Each node's label is the smallest node of its component (hooking and pointer jumping, all in
    numpy)."""
    lab = np.arange(n)
    while True:
        old = lab.copy()
        (ri, rj) = (lab[ei], lab[ej])
        np.minimum.at(lab, np.maximum(ri, rj), np.minimum(ri, rj))
        while True:
            nxt = lab[lab]
            if np.array_equal(nxt, lab):
                break
            lab = nxt
        if np.array_equal(lab, old):
            return lab


def find_events(val, thresh):
    """The events of a grid at a threshold, in the row-major order of their first cells."""
    (nrow, ncol) = val.shape
    (rows, cols) = np.nonzero(val >= thresh)
    n = rows.size
    if n == 0:
        return []
    flat = rows.astype(np.int64) * ncol + cols
    (ei, ej) = ([], [])
    for (dr, dc) in ((0, 1), (1, -1), (1, 0), (1, 1)):
        (r2, c2) = (rows + dr, cols + dc)
        ok = np.flatnonzero((r2 < nrow) & (c2 >= 0) & (c2 < ncol))
        f2 = r2[ok].astype(np.int64) * ncol + c2[ok]
        k = np.minimum(np.searchsorted(flat, f2), n - 1)
        hit = (flat[k] == f2)
        ei.append(ok[hit])
        ej.append(k[hit])
    lab = _components(n, np.concatenate(ei), np.concatenate(ej))
    order = np.argsort(lab, kind='stable')
    bounds = np.flatnonzero(np.diff(lab[order])) + 1
    vals = val[rows, cols]
    return [Event(rows[g], cols[g], vals[g]) for g in np.split(order, bounds)]


# -------------------------------------------------------------------------------------------------
#
# A pulsar


def pulsar_cell(views):
    """The time cell of pulsar_series(), in samples, for a set of runs on one grid.

    This is the finest tree resolution that every run has, i.e. the largest over the runs of
    their finest coarse time cell. Raises RunError if a tree's time cell does not nest with it."""
    nt_s = max(min(t['g'].nt_cell for t in v.trees) for v in views)
    for v in views:
        for t in v.trees:
            if (nt_s % t['g'].nt_cell) and (t['g'].nt_cell % nt_s):
                raise RunError(f'{v.run.rundir}: tree {t["itree"]}\'s time cell does not nest with the pulsar series\' ({nt_s} samples)')
    return nt_s


def pulsar_series(view, dm, nt_s):
    """A run's largest live trigger near a pulsar's DM, per time cell of nt_s samples.

    The maximum is within PULSAR_DM_WINDOW of 'dm', over every tree, and the cells are by reported
    time. Returns (series, winners), winners an (n, 5) int array of (tree, spectral trial, chunk,
    coarse DM index, time index), -1 where nothing is live. A tree's coarse time cell must divide
    nt_s or be a multiple of it."""
    run = view.run
    G = view.grid
    U = G.nchunks * G.nt_chunk // nt_s
    best = np.full(U, -np.inf)
    win = np.full((U, 5), -1, dtype=np.int64)
    for t in view.trees:
        (i, g) = (t['itree'], t['g'])
        centres = g.dm_min + (np.arange(g.ndm) + 0.5) * g.dm_cell
        rows = np.flatnonzero(np.abs(centres - dm) <= PULSAR_DM_WINDOW)
        if rows.size == 0:
            continue
        (x, s) = run.live_triggers(i, slice(int(rows[0]), int(rows[-1]) + 1))      # (nchunks, nr, ntc)
        ntc = x.shape[2]
        x = np.where(x != 0, x, -np.inf).transpose(1, 0, 2).reshape(x.shape[1], -1)  # (nr, T)
        s = np.zeros(x.shape, dtype=np.int64) if (s is None) else s.transpose(1, 0, 2).reshape(x.shape)
        j = x.argmax(axis=0)
        T = np.arange(x.shape[1])
        v = x[j, T]
        info = np.stack([np.full(T.shape, i), s[j, T], T // ntc, rows[0] + j, T % ntc], axis=-1)
        (v, info) = (v[t['lag']:], info[t['lag']:])               # reported time index T - lag
        if g.nt_cell <= nt_s:
            k = nt_s // g.nt_cell
            n = (v.size // k) * k
            vv = v[:n].reshape(-1, k)
            jj = vv.argmax(axis=1)
            v = vv[np.arange(vv.shape[0]), jj]
            info = info[:n].reshape(-1, k, 5)[np.arange(vv.shape[0]), jj]
        else:
            k = g.nt_cell // nt_s
            (v, info) = (np.repeat(v, k), np.repeat(info, k, axis=0))
        n = min(v.size, U)
        upd = v[:n] > best[:n]
        best[:n][upd] = v[:n][upd]
        win[:n][upd] = info[:n][upd]
    return (best, win)


def series_winner(view, w):
    """The reader's winner() of the trigger behind one entry of pulsar_series()'s winners."""
    return view.run.winner(int(w[0]), int(w[2]), int(w[3]), int(w[4]), int(w[1]))


def find_pulses(series, cell_seconds, period):
    """The pulses in a pulsar series: a sorted array of cell indices.

    They are the maxima above PULSAR_MIN_SNR, brightest first, at most one per half period."""
    order = np.argsort(-series, kind='stable')
    order = order[series[order] > PULSAR_MIN_SNR]
    blocked = np.zeros(series.size, dtype=bool)
    half = int(period / 2 / cell_seconds)
    out = []
    for u in order:
        if not blocked[u]:
            out.append(int(u))
            blocked[max(u - half, 0):u + half + 1] = True
    return np.array(sorted(out), dtype=np.int64)
