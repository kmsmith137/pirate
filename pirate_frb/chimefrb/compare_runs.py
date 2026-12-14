"""Compares two run directories of pirate's offline search or the old CHIME pipeline's.

The command line is 'pirate_frb cfrb compare_runs A B'; compare_runs() is what it calls. A and B
are run directories (ChimeRunReader's or BonsaiRunReader's), or directories of them, one per
beam, paired by name. Any pair works: the old pipeline against pirate, pirate against pirate
(other configs, flags or seeds), the old pipeline against itself. Everything here goes through
the readers' common accessors, so nothing depends on which code made a run, or on its config.

The report is a fixed list of sections, each with totals over beams first and then a short line
per beam: the header and checks, identity (two runs of a deterministic code), the front end
(RFI masks, mask filler, variance record), startup, triggers cell by cell and event by event,
the weights, the trigger mask, and (with a pulsar) its pulses. Differences are reported, not
judged: the exit status is 0 unless the inputs are unusable (CompareError).

The building blocks, for other tools that compare or explore runs:

  - open_run(), pair_runs(): runs, and the pairing of two run sets by beam.
  - Grid: the common grid of a set of runs (the coarsest DM and time cells of any of their trees,
    into which every tree's coarse cells nest), and RunView, one run on it: build_grid() (the
    run's live triggers reduced to the grid, with each cell's winner), liveness at the grid's
    rows, the weights there, and native_cell() / winner() to go back to the run's own trigger.
  - find_events(), match_events(): events (connected cells above a threshold) and their
    matching between two grids.
  - normalized_ratio(): the ratio of two weight series over its running median.
"""

import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .BonsaiRunReader import BonsaiRunReader
from .ChimeRunReader import ChimeRunReader


DEFAULT_THRESHOLDS = (7.0, 8.5, 10.0)

# Events of two runs match if a cell of one is within this many grid cells (in DM and in time)
# of a cell of the other above the threshold.
MATCH_RADIUS = 2

# The cells section shows all cells live in both runs, and those above this in either.
HIGH_SNR = 6.0

# Profiles of two runs are compared as the same width if their widths agree to this fraction.
WIDTH_RTOL = 0.01

# The weights' ratio is normalized by its running median over this long (in chunks, the nearest
# odd number; 21 chunks of CHIME's 4.03 s).
RATIO_WINDOW_SECONDS = 85.0

# Startup: DM bins per DM range.
NDM_BINS = 8

# The pulsar section: pulses are maxima above PULSAR_MIN_SNR of the largest trigger within
# PULSAR_DM_WINDOW of the pulsar's DM, and pulses of the two runs match within PULSAR_MATCH_SECONDS.
PULSAR_MIN_SNR = 6.0
PULSAR_DM_WINDOW = 2.0
PULSAR_MATCH_SECONDS = 0.05

# A scale for the mask filler's V, relative: a bound on the float32 roundoff that the RFI chain
# and the filler add where two chains make the same decisions. On CHIME data, the old chain's
# output and pirate's differ by at most 2.2e-4 of a channel's rms at an unmasked sample, so V, a
# running mean of squares, by at most 4.4e-4; the two fillers' own roundoff adds 5e-5. Printed
# beside the counts, as a scale; nothing is judged against it.
V_SCALE = 5.0e-4

CAUSES = ('near threshold', 'startup', 'trigger mask', 'normalization', 'front end', 'band', 'unexplained')


class CompareError(Exception):
    """The inputs cannot be compared: missing or unreadable runs, runs of different files or time
    axes, or trees that do not nest in a common grid. 'pirate_frb cfrb compare_runs' exits with
    status 1."""


# -------------------------------------------------------------------------------------------------
#
# Small helpers


def first_true(x, axis=0):
    """The first index along 'axis' where x is True, or the axis length if never."""
    x = np.asarray(x)
    return np.where(x.any(axis=axis), x.argmax(axis=axis), x.shape[axis])


def _same_band(a, b):
    return abs(a[0] - b[0]) < 1e-3 and abs(a[1] - b[1]) < 1e-3


def _same_width(a, b):
    return abs(a - b) <= WIDTH_RTOL * max(a, b)


def _spectral_match(a, b):
    """Two spectral trials of the same band correspond if their spectral-index trials do, or if
    either run has none (then its one trial is compared with each of the other's)."""
    return (a is None) or (b is None) or (a == b)


def _ranges_text(ints):
    """'1-3, 7' for [1, 2, 3, 7]."""
    (ret, ints) = ([], sorted(int(i) for i in ints))
    for i in ints:
        if ret and (i == ret[-1][1] + 1):
            ret[-1][1] = i
        else:
            ret.append([i, i])
    return ', '.join(f'{a}' if (a == b) else f'{a}-{b}' for (a, b) in ret)


class Hist:
    """Percentiles of values that can be too many to keep (they are accumulated in one process
    per beam, and merged): up to NEXACT values are kept, and their percentiles are numpy's;
    beyond that, a histogram, with linear bins on [lo, hi), or logarithmic bins of |x| from 'lo'
    to 'hi' with ``log=True``. Values outside go to an underflow or overflow count (and, for log
    bins, exact zeros to their own count); the percentiles interpolate within a bin, so they are
    good to a fraction of a bin. Also keeps the count, the exact maximum, and the sum of squares.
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


def _log_hist():
    """Relative differences and |q - 1|: log bins from 1e-9 to 1e3, 0.23% wide."""
    return Hist(1e-9, 1e3, 12000, log=True)


def _ratio_hist():
    """Ratios of two runs' triggers: linear bins of 2e-4 from -1 to 5."""
    return Hist(-1.0, 5.0, 30000)


class PairStats:
    """Cell-by-cell statistics of two runs' values (A, B), accumulated without keeping the cells:
    the count, the median of A/B (from a Hist), rms(A - B) / rms(A), and the correlation."""

    def __init__(self):
        self.s = np.zeros(6)        # sum x, y, xx, yy, xy, (x - y)^2
        self.n = 0
        self.ratio = _ratio_hist()

    def add(self, x, y):
        (x, y) = (np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        self.n += x.size
        self.s += [x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum(), ((x - y)**2).sum()]
        with np.errstate(divide='ignore', invalid='ignore'):
            self.ratio.add(x / y)

    def __iadd__(self, other):
        self.s += other.s
        self.n += other.n
        self.ratio += other.ratio
        return self

    def result(self):
        if self.n < 2:
            return dict(n=self.n, median_ratio=np.nan, rms=np.nan, corr=np.nan)
        (sx, sy, sxx, syy, sxy, sdd) = self.s
        n = self.n
        den = (n * sxx - sx * sx) * (n * syy - sy * sy)
        return dict(n=n, median_ratio=self.ratio.percentile(50), rms=np.sqrt(sdd / sxx) if sxx > 0 else np.nan,
                    corr=(n * sxy - sx * sy) / np.sqrt(den) if den > 0 else np.nan)


# -------------------------------------------------------------------------------------------------
#
# Runs, and pairing by beam


def open_run(rundir):
    """The reader of a run directory: BonsaiRunReader for the old pipeline's (it has
    runner.json), ChimeRunReader otherwise. Raises CompareError if it cannot be read."""
    rundir = os.path.abspath(str(rundir).rstrip('/'))
    try:
        if os.path.exists(os.path.join(rundir, 'runner.json')):
            return BonsaiRunReader(rundir)
        return ChimeRunReader(rundir)
    except (OSError, KeyError, ValueError) as e:
        raise CompareError(f'{rundir}: not a readable run directory ({type(e).__name__}: {e})')


def run_dirs(root):
    """{beam name: run directory} for a run directory, or a directory of them."""
    root = os.path.abspath(str(root).rstrip('/'))
    if os.path.exists(os.path.join(root, 'manifest.json')):
        return {os.path.basename(root): root}
    if not os.path.isdir(root):
        raise CompareError(f'{root}: no such directory')
    ret = {d: os.path.join(root, d) for d in sorted(os.listdir(root))
           if os.path.exists(os.path.join(root, d, 'manifest.json'))}
    if not ret:
        raise CompareError(f'{root}: neither a run directory nor a directory of them')
    return ret


def pair_runs(a, b, beams=None):
    """The beams of two run sets: ([(beam, dir_a, dir_b)], only in A, only in B), restricted to
    'beams' if given. Two single run directories are paired whatever their names."""
    (da, db) = (run_dirs(a), run_dirs(b))
    if beams:
        missing = [x for x in beams if (x not in da) and (x not in db)]
        if missing:
            raise CompareError(f'--beams: {", ".join(missing)} in neither {a} nor {b}')
        (da, db) = ({k: v for (k, v) in da.items() if k in beams}, {k: v for (k, v) in db.items() if k in beams})
    if (len(da) == 1) and (len(db) == 1) and (set(da) != set(db)) and not beams:
        ((na, pa), (nb, pb)) = (next(iter(da.items())), next(iter(db.items())))
        return ([(na if na == nb else f'{na}/{nb}', pa, pb)], [], [])
    names = [nm for nm in da if nm in db]
    if not names:
        raise CompareError(f'{a} and {b} have no beam in common')
    return ([(nm, da[nm], db[nm]) for nm in names], [nm for nm in da if nm not in db], [nm for nm in db if nm not in da])


def check_pair(ra, rb):
    """Raises CompareError unless the two runs are of the same files, on the same time axis."""
    if ra.files() != rb.files():
        raise CompareError(f'{ra.rundir} and {rb.rundir} are not runs of the same files (files.txt)')
    for key in ('t0', 'nchunks', 'nt_chunk', 'dt_sample'):
        if getattr(ra, key) != getattr(rb, key):
            raise CompareError(f'{ra.rundir} and {rb.rundir}: different time axes ({key} {getattr(ra, key)} and {getattr(rb, key)})')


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


def identical_runs(ra, rb):
    """For two runs of a deterministic code: whether every array file is byte-identical. Returns
    (identical, differing files, files in one run only)."""
    (fa, fb) = [sorted(f for f in os.listdir(r.rundir) if f.endswith('.npy')) for r in (ra, rb)]
    only = sorted(set(fa) ^ set(fb))
    differ = []
    for f in sorted(set(fa) & set(fb)):
        (pa, pb) = (os.path.join(ra.rundir, f), os.path.join(rb.rundir, f))
        if os.path.getsize(pa) != os.path.getsize(pb):
            differ.append(f)
            continue
        with open(pa, 'rb') as xa, open(pb, 'rb') as xb:
            while True:
                (ba, bb) = (xa.read(1 << 26), xb.read(1 << 26))
                if ba != bb:
                    differ.append(f)
                    break
                if not ba:
                    break
    return (not differ and not only, differ, only)


# -------------------------------------------------------------------------------------------------
#
# The common grid


class Grid:
    """The common grid of a set of runs of the same files: cells of ``dm_cell`` x ``nt_cell``
    samples, the largest coarse DM cell and the largest coarse time cell of any tree of the runs.
    Grid row r covers DMs ``(r, r + 1) * dm_cell`` (the origin is DM 0), and grid column j the
    reported arrival times (at the bottom of the band) ``(j, j + 1) * nt_cell`` samples after the
    run's first sample.

    Every tree's coarse cells must nest in grid cells: whole ratios of the cell sizes, DM ranges
    that start and end on grid rows, and whole-cell reporting lags. The constructor raises
    CompareError, naming the run and tree, if one does not.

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
            raise CompareError(f'the grid\'s time cell ({self.nt_cell} samples) does not divide a chunk ({self.nt_chunk})')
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
            raise CompareError('the runs search no DM range in common')
        edges = {self.row_lo, self.row_hi}
        for s in spans.values():
            edges |= {x for (lo, hi) in s for x in (lo, hi) if self.row_lo < x < self.row_hi}
        edges = sorted(edges)
        self.ranges = list(zip(edges[:-1], edges[1:]))

    def tree_map(self, g, where='a tree'):
        """How a tree's coarse cells map to the grid: (first grid row, grid rows, coarse DM cells
        per grid row, coarse time cells per grid column, lag in coarse cells), checking that they
        nest."""
        ratio = self.dm_cell / g.dm_cell
        kd = int(round(ratio))
        if abs(ratio - kd) > 1e-4 * ratio:
            raise CompareError(f'{where}: its coarse DM cell ({g.dm_cell:.6g}) does not divide the grid\'s ({self.dm_cell:.6g})')
        if self.nt_cell % g.nt_cell:
            raise CompareError(f'{where}: its coarse time cell ({g.nt_cell} samples) does not divide the grid\'s ({self.nt_cell})')
        x = g.dm_min / self.dm_cell
        if abs(x - round(x)) > 1e-3:
            raise CompareError(f'{where}: its DM range starts at {g.dm_min:.6g}, inside a grid row of {self.dm_cell:.6g}')
        if g.ndm % kd:
            raise CompareError(f'{where}: its {g.ndm} coarse DM cells are not whole grid rows of {kd}')
        if abs(g.lag - round(g.lag)) > 1e-6:
            raise CompareError(f'{where}: its reporting lag ({g.lag:g} coarse cells) is not a whole number of cells')
        return (int(round(x)), g.ndm // kd, kd, self.nt_cell // g.nt_cell, int(round(g.lag)))

    def row_dm(self, row):
        """The DM at the centre of grid row 'row'."""
        return (np.asarray(row) + 0.5) * self.dm_cell

    def col_time(self, col):
        """The reported time at the centre of grid column 'col', in seconds after the run's
        first sample."""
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


class RunView:
    """One run on a Grid: its live triggers reduced to the grid, and what the comparisons need at
    the grid's rows (liveness, weights), each computed when first asked for. A grid row's DM is
    its centre, and a tree's value at a grid row is that of its coarse DM cell at that DM."""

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

    def build_grid(self, block_rows=128):
        """The run's live triggers (the readers' live_triggers()) reduced to the grid: the maximum
        over trees, trials and the coarse cells inside each grid cell. A dict of (ngrow, ngcol)
        arrays: 'val' (float32, zero where the run has no live trigger), and the winner, 'tree'
        (uint8), 'spec' (uint8, the spectral trial live_triggers() reported, else 0) and 'sub'
        (int32, the winning coarse cell inside the grid cell, row offset * kt + time offset). A
        coarse cell with global time index T goes to column (T - lag) // kt; the cells of the first
        'lag' indices report times before the run, and are dropped."""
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
        """The run's own coarse trigger that won grid cell (row, col): (tree, spectral trial,
        chunk, coarse DM index, time index in the chunk)."""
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
        ws = sorted({g.widths[p] for (p, _) in w['trials']})
        ms = 1e3 * self.run.dt_sample
        wtxt = f'{ws[0] * ms:.1f} ms' if (len(ws) == 1) else f'{ws[0] * ms:.1f}-{ws[-1] * ms:.1f} ms'
        spec = {g.spectral_index[s] for (_, s) in w['trials']} - {None}
        return (f'tree {w["tree"]} DM {w["dm"]:.2f} t {w["time"] - self.run.t0:.3f} width {wtxt}'
                f' band {w["band"][0]:.0f}-{w["band"][1]:.0f}' + (f' spectral trial {min(spec)}' if spec else ''))

    # -- liveness and weights at the grid's rows

    def _centre_rows(self, t):
        """For each grid row of tree t, the coarse DM cell at the row's centre."""
        return np.arange(t['ng']) * t['kd'] + t['kd'] // 2

    def trial_live(self, i):
        """(nchunks, ng, P, S) bool: the reader's trial_live() of tree i at its grid rows."""
        if i not in self._tl:
            t = self.trees[i]
            self._tl[i] = np.ascontiguousarray(self.run.trial_live(i)[:, self._centre_rows(t)])
        return self._tl[i]

    def weights(self, i):
        """(nchunks, ng, P, S) float64: the reader's weights_at() of tree i at its grid rows' DMs."""
        if i not in self._wt:
            t = self.trees[i]
            self._wt[i] = self.run.weights_at(i, self.grid.row_dm(t['r0'] + np.arange(t['ng'])))
        return self._wt[i]

    def full_live(self):
        """(nchunks, ngrow) bool: every trial of every tree that searches the row's DM is live
        (False where no tree does)."""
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
        """(nchunks,) bool: some trial at grid row 'row' of a width in 'widths' is live; None if
        the run searches none of those widths there."""
        ret = None
        for t in self.covering(row):
            ps = [p for (p, w) in enumerate(t['g'].widths) if any(_same_width(w, x) for x in widths)]
            if ps:
                x = self.trial_live(t['itree'])[:, row - t['r0'], ps].any(axis=(1, 2))
                ret = x if (ret is None) else (ret | x)
        return ret

    def bands_at(self, row):
        return [b for t in self.covering(row) for b in t['g'].bands]

    def matching_trials(self, row, width, band, spectral, ref):
        """This run's trials at grid row 'row' that correspond to a trial of another run, of the
        given width, band and spectral-index trial, from a tree of TreeGeometry 'ref':
        [(tree, profile, spectral trial)] (see corresponding_trials())."""
        return corresponding_trials(self.covering(row), width, band, spectral, ref)


def corresponding_trials(trees, width, band, spectral, ref):
    """Among 'trees' (RunView tree dicts, those of one run that search a DM), the trials that
    correspond to a trial of another run with the given width, band and spectral-index trial,
    from a tree of TreeGeometry 'ref': [(tree, profile, spectral trial)].

    A trial corresponds if it has the same width (to WIDTH_RTOL), the same band, and a
    corresponding spectral-index trial (_spectral_match()). Several trees can have such a trial:
    in bonsai a width is profile [1, 1] of one tree and profile [1] of the next, which is
    downsampled twice as much. If one of them has ref's geometry (DM range and coarse cells),
    only it is kept, so that two runs of one config pair each tree with itself. Otherwise only
    the tree(s) with the finest coarse DM cell are kept, which is how bonsai's trees divide the
    widths among themselves.
    """
    found = []
    for t in trees:
        g = t['g']
        for (p, w) in enumerate(g.widths):
            if _same_width(w, width):
                found += [(t, p, s) for s in range(g.nspectral)
                          if _same_band(g.bands[s], band) and _spectral_match(g.spectral_index[s], spectral)]
    if not found:
        return []
    # Relative tolerances: pirate's and bonsai's DMs differ by 5e-7 (their dispersion constants).
    close = lambda x, y, scale: abs(x - y) <= 1e-5 * scale
    same = [x for x in found if close(x[0]['g'].dm_min, ref.dm_min, ref.dm_max) and close(x[0]['g'].dm_max, ref.dm_max, ref.dm_max)
            and close(x[0]['g'].dm_cell, ref.dm_cell, ref.dm_cell) and x[0]['g'].nt_cell == ref.nt_cell]
    if not same:
        fine = min(t['g'].dm_cell for (t, _, _) in found)
        same = [x for x in found if x[0]['g'].dm_cell <= fine * (1 + 1e-6)]
    return [(t['itree'], p, s) for (t, p, s) in same]


def _shift_time(x, lag):
    """Shifts an (nrows, T) array left by 'lag' time indices (right if negative), zero-filled."""
    if lag == 0:
        return x
    z = np.zeros((x.shape[0], abs(lag)), dtype=x.dtype)
    return np.concatenate([x[:, lag:], z], axis=1) if (lag > 0) else np.concatenate([z, x[:, :lag]], axis=1)


# -------------------------------------------------------------------------------------------------
#
# Events


class Event:
    """A connected group of grid cells at or above a threshold (diagonal neighbours count).

    Attributes: ``rows``, ``cols`` (its cells, in row-major order), ``snr`` (the largest value),
    ``row``, ``col`` (where; the first such cell in row-major order), ``ncells``, ``rmin``,
    ``rmax``, ``cmin``, ``cmax`` (the bounding box, inclusive); after match_events(): ``matched``,
    ``other_max`` (the other grid's largest value within MATCH_RADIUS cells of the event, at
    least 0) and ``other_row``, ``other_col`` (where).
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
    """Connected components of n nodes joined by edges (ei[k], ej[k]): each node's label is the
    smallest node of its component (hooking and pointer jumping, all in numpy)."""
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


def _dilate(mask, r):
    """Cells within r grid cells (in both directions) of a True cell."""
    (nr, nc) = mask.shape
    p = np.zeros((nr + 2 * r, nc + 2 * r), dtype=bool)
    p[r:r + nr, r:r + nc] = mask
    out = np.zeros_like(mask)
    for dr in range(2 * r + 1):
        for dc in range(2 * r + 1):
            out |= p[dr:dr + nr, dc:dc + nc]
    return out


def _max_filter(val, r):
    """The largest value within r grid cells of each cell."""
    (nr, nc) = val.shape
    p = np.full((nr + 2 * r, nc + 2 * r), -np.inf, dtype=np.float32)
    p[r:r + nr, r:r + nc] = val
    out = np.full(val.shape, -np.inf, dtype=np.float32)
    for dr in range(2 * r + 1):
        for dc in range(2 * r + 1):
            np.maximum(out, p[dr:dr + nr, dc:dc + nc], out=out)
    return out


def match_events(val_a, val_b, thresh, maxf_a=None, maxf_b=None):
    """The events of two grids at a threshold, each marked matched or not (an event matches if one
    of its cells is within MATCH_RADIUS cells of a cell of the other grid at or above the
    threshold), with the other grid's largest value near it: (events of A, events of B).
    'maxf_a', 'maxf_b' are _max_filter(val, MATCH_RADIUS) of the grids, if already computed."""
    R = MATCH_RADIUS
    out = []
    for (vx, vy, mf) in ((val_a, val_b, maxf_b), (val_b, val_a, maxf_a)):
        evs = find_events(vx, thresh)
        if evs:
            near = _dilate(vy >= thresh, R)
            mf = _max_filter(vy, R) if (mf is None) else mf
            for e in evs:
                e.matched = bool(near[e.rows, e.cols].any())
                m = mf[e.rows, e.cols]
                k = int(np.argmax(m))
                e.other_max = max(float(m[k]), 0.0)
                (r, c) = (int(e.rows[k]), int(e.cols[k]))
                (r0, c0) = (max(r - R, 0), max(c - R, 0))
                box = vy[r0:r + R + 1, c0:c + R + 1]
                (dr, dc) = np.unravel_index(int(np.argmax(box)), box.shape)
                (e.other_row, e.other_col) = (r0 + int(dr), c0 + int(dc))
        out.append(evs)
    return (out[0], out[1])


# -------------------------------------------------------------------------------------------------
#
# Weights


def ratio_window(chunk_seconds):
    """The running median's window in chunks: the odd number nearest RATIO_WINDOW_SECONDS, at
    least 3."""
    h = max(1, int(RATIO_WINDOW_SECONDS / 2 / chunk_seconds))
    return 2 * h + 1


def normalized_ratio(wa, wb, window):
    """q = (wa / wb) / (its median over the 'window' chunks around), along axis 0, NaN where
    either weight is zero; and a bool of the same shape, True from the chunk where both weights
    have become nonzero on."""
    (wa, wb) = (np.asarray(wa, dtype=np.float64), np.asarray(wb, dtype=np.float64))
    both = (wa > 0) & (wb > 0)
    r = np.where(both, wa / np.where(both, wb, 1.0), np.nan)
    h = window // 2
    pad = np.full((h,) + r.shape[1:], np.nan)
    win = np.lib.stride_tricks.sliding_window_view(np.concatenate([pad, r, pad]), window, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(win, axis=-1)
    start = np.maximum(first_true(wa > 0), first_true(wb > 0))
    started = np.arange(wa.shape[0]).reshape((-1,) + (1,) * (wa.ndim - 1)) >= start
    return (r / med, started)


def weight_pairs(va, vb):
    """The trials the two runs both have, at the DMs of A's weights inside the grid's common DM
    range: yields (DMs, grid rows, width, band, wa, wb), with wa, wb (nchunks, ndms) the weights in
    force of one trial of A (at its own weight DMs) and of a corresponding trial of B
    (weights_at(); corresponding_trials()), and the trial's width and band."""
    G = va.grid
    for ta in va.trees:
        (i, ga) = (ta['itree'], ta['g'])
        dms = np.asarray(va.run.weight_dms(i), dtype=np.float64)
        rows = np.floor(dms / G.dm_cell).astype(np.int64)
        keep = (rows >= G.row_lo) & (rows < G.row_hi)
        if not keep.any():
            continue
        wa_all = np.asarray(va.run.weights_in_force(i), dtype=np.float64)[:, keep]
        (dms, rows) = (dms[keep], rows[keep])
        # B's trees that search each DM; the DMs are grouped by that set, since the
        # corresponding trials depend on it.
        cover = [tuple(j for (j, tb) in enumerate(vb.trees) if tb['g'].dm_min <= dm < tb['g'].dm_max) for dm in dms]
        for key in sorted(set(cover)):
            sel = np.array([c == key for c in cover])
            trees_b = [vb.trees[j] for j in key]
            wb_cache = {}
            for p in range(ga.nprofiles):
                for s in range(ga.nspectral):
                    for (j, p2, s2) in corresponding_trials(trees_b, ga.widths[p], ga.bands[s], ga.spectral_index[s], ga):
                        if j not in wb_cache:
                            wb_cache[j] = vb.run.weights_at(j, dms[sel])
                        yield (dms[sel], rows[sel], ga.widths[p], ga.bands[s], wa_all[:, sel, p, s], wb_cache[j][:, :, p2, s2])


def _band_key(band):
    return (round(float(band[0]), 2), round(float(band[1]), 2))


def band_floor(w_floor, band):
    """The weight floor of a band, from {band: floor}: the floor of the same band, or the largest
    floor if the floor pairs did not have that band (0 if they had none at all)."""
    for (k, f) in w_floor.items():
        if _same_band(k, band):
            return f
    return max(w_floor.values(), default=0.0)


def weight_floor_hists(va, vb, window):
    """For a floor pair: {band: Hist of q - 1}, over every trial both runs have and the chunks
    after both have started (the values of weight_stats(), grouped by band rather than by DM
    range and width)."""
    out = {}
    for (dms, rows, width, band, wa, wb) in weight_pairs(va, vb):
        (q, started) = normalized_ratio(wa, wb, window)
        x = q[started]
        out.setdefault(_band_key(band), _log_hist()).add(x[np.isfinite(x)] - 1)
    return out


def weight_stats(va, vb, window):
    """The weights section of the report, for one beam: {(DM range, width): dict(hist, nzero_diff,
    nstarted)}, with hist a Hist of q - 1 over the chunks after both runs have started at the DM
    (normalized_ratio() of each pair of weight_pairs()), and the count of those chunks where one
    weight is zero and the other not."""
    G = va.grid
    acc = {}
    for (dms, rows, width, band, wa, wb) in weight_pairs(va, vb):
        (q, started) = normalized_ratio(wa, wb, window)
        rng = np.array([G.range_of_row(r) for r in rows])
        for k in np.unique(rng):
            if k < 0:
                continue
            sel = (rng == k)
            st = started[:, sel]
            e = acc.setdefault((int(k), round(float(width), 2)), dict(hist=_log_hist(), nzero_diff=0, nstarted=0))
            x = q[:, sel][st]
            e['hist'].add(x[np.isfinite(x)] - 1)
            e['nzero_diff'] += int(np.count_nonzero(((wa[:, sel] > 0) != (wb[:, sel] > 0))[st]))
            e['nstarted'] += int(np.count_nonzero(st))
    return acc


# -------------------------------------------------------------------------------------------------
#
# Causes of unmatched events


class _CauseContext:
    """What assigning causes to one beam's unmatched events needs: the two views, the floors, the
    chunks where the RFI masks differ (None if unknown), and a cache of weight ratios."""

    def __init__(self, vx, vy, snr_floor, w_floor, fe_chunks, window):
        (self.vx, self.vy, self.snr_floor, self.w_floor, self.fe_chunks, self.window) = (vx, vy, snr_floor, w_floor, fe_chunks, window)


def assign_cause(e, ctx):
    """The cause of an unmatched event of run X (ctx.vx) that run Y (ctx.vy) does not have: the
    first of CAUSES that applies (see the CLI help)."""
    (vx, vy) = (ctx.vx, ctx.vy)
    G = vx.grid
    (row, col) = (e.row, e.col)
    c = col // G.ncpc
    if (ctx.snr_floor is not None) and (e.snr - e.other_max < ctx.snr_floor):
        return 'near threshold'
    w = vx.winner(row, col)
    gx = vx.run.tree_geometry(w['tree'])
    widths = sorted({gx.widths[p] for (p, _) in w['trials']})
    ylive = vy.live_for_widths(row, widths)
    if ylive is not None:
        if c < first_true(ylive):
            return 'startup'
        if not ylive[c]:
            return 'trigger mask'
        if ctx.w_floor is not None:
            # The winning trials, and their counterparts in Y. If Y has none (a band Y does not
            # search), the other spectral trials of the winning profiles: the weights of the
            # winning width, in a band both runs search.
            tx = vx.trees[w['tree']]
            pairs = [(p, s, m) for (p, s) in w['trials']
                     for m in vy.matching_trials(row, gx.widths[p], gx.bands[s], gx.spectral_index[s], gx)]
            if not pairs:
                pairs = [(p, s, m) for p in sorted({p for (p, _) in w['trials']}) for s in range(gx.nspectral)
                         for m in vy.matching_trials(row, gx.widths[p], gx.bands[s], gx.spectral_index[s], gx)]
            # Y's trigger is a maximum over its corresponding trials, so Y misses the event through
            # normalization if every one of them is relatively weaker: the smallest q of each of
            # X's trials. Where the winning trial is ambiguous (bonsai saves only the maximum over
            # its profiles), the median of that over X's candidate trials.
            # Each q is judged against the weight floor of the band compared (band_floor()).
            qmin = {}
            for (p, s, (j, p2, s2)) in pairs:
                wx = vx.weights(w['tree'])[:, row - tx['r0'], p, s]
                ty = vy.trees[j]
                (q, _) = normalized_ratio(wx, vy.weights(j)[:, row - ty['r0'], p2, s2], ctx.window)
                qmin[(p, s)] = min(qmin.get((p, s), np.inf), q[c] if np.isfinite(q[c]) else np.inf)
            excess = [x - 1 - band_floor(ctx.w_floor, gx.bands[s]) for ((p, s), x) in qmin.items() if np.isfinite(x)]
            if excess and (np.median(excess) > 0):
                return 'normalization'
    if ctx.fe_chunks is not None:
        (flo, fhi) = vx.run.freq_range()
        from ..simpulse import dispersion_delay
        sweep = dispersion_delay(float(G.row_dm(e.rmax)), flo) - dispersion_delay(float(G.row_dm(e.rmax)), fhi)
        (t_lo, t_hi) = (float(G.col_time(e.cmin)) - sweep, float(G.col_time(e.cmax)))
        chunks = range(max(int(t_lo // G.chunk_seconds), 0), int(t_hi // G.chunk_seconds) + 1)
        if any(k in ctx.fe_chunks for k in chunks):
            return 'front end'
    if not any(_same_band(w['band'], b) for b in vy.bands_at(row)):
        return 'band'
    return 'unexplained'


# -------------------------------------------------------------------------------------------------
#
# One beam


def _open_pair(dir_a, dir_b):
    (ra, rb) = (open_run(dir_a), open_run(dir_b))
    check_pair(ra, rb)
    G = Grid([ra, rb])
    return (ra, rb, G, RunView(ra, G), RunView(rb, G))


def frontend_beam(ra, rb):
    """Section 'front end' for one beam: a dict of what the report needs, or {'missing': ...}."""
    nchunks = ra.nchunks
    (ma, mb) = (ra.rfimask(), rb.rfimask())
    ret = {}
    if (ma is None) or (mb is None):
        ret['masks'] = {'missing': [x for (x, m) in (('A', ma), ('B', mb)) if m is None]}
        touched_rows = None
    elif (ma.shape != mb.shape) or (ma.shape[0] % nchunks):
        ret['masks'] = {'missing': [], 'shapes': (ma.shape, mb.shape)}
        touched_rows = None
    else:
        fpc = ma.shape[0] // nchunks
        nrfi = ma.shape[1]
        counts = np.zeros(4, dtype=np.int64)            # A and B unmasked, A only, B only, both masked
        per_chunk = np.zeros(nchunks, dtype=np.int64)    # mask samples that differ
        touched_rows = np.zeros((nchunks, nrfi), dtype=bool)   # True from a row's first difference on
        t = np.zeros(nrfi, dtype=bool)
        for k in range(nchunks):
            (a, b) = (np.asarray(ma[k * fpc:(k + 1) * fpc]), np.asarray(mb[k * fpc:(k + 1) * fpc]))
            (na, nb, n11) = (int(np.bitwise_count(a).sum()), int(np.bitwise_count(b).sum()), int(np.bitwise_count(a & b).sum()))
            counts += [n11, na - n11, nb - n11, a.size * 8 - na - nb + n11]
            per_chunk[k] = na + nb - 2 * n11
            if per_chunk[k]:
                t |= (a != b).any(axis=(0, 2))
            touched_rows[k] = t
        ret['masks'] = {'counts': counts, 'per_chunk': per_chunk, 'nrfifreq': nrfi}

    (fa, fb) = (ra.filler(), rb.filler())
    if (fa is None) or (fb is None) or (fa.shape != fb.shape):
        ret['filler'] = {'missing': [x for (x, f) in (('A', fa), ('B', fb)) if f is None], 'shapes': None if (fa is None or fb is None) else (fa.shape, fb.shape)}
    else:
        nfreq = fa.shape[2]
        if touched_rows is None:
            touched = np.zeros((nchunks, nfreq), dtype=bool)
        else:
            touched = np.repeat(touched_rows, nfreq // touched_rows.shape[1], axis=1)
        (Wa, Va, Wb, Vb) = (np.asarray(fa[:, 0]), np.asarray(fa[:, 1]), np.asarray(fb[:, 0]), np.asarray(fb[:, 1]))
        Wsame = (Wa == Wb)
        dW = np.abs(Wa.astype(np.float64) - Wb)
        both = (Va != 0) & (Vb != 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            dV = np.where(both, np.abs(Va.astype(np.float64) - Vb) / np.maximum(np.abs(Va), np.abs(Vb)), np.nan)
        one = (Va == 0) != (Vb == 0)
        clean_ok = (Wsame | touched).all(axis=1)                  # W agrees in every clean channel
        w_from = int(nchunks - first_true(~clean_ok[::-1])) if not clean_ok.all() else 0
        out = {'w_from': w_from, 'nchunks': nchunks}
        for (name, sel) in (('clean', ~touched), ('touched', touched)):
            h = _log_hist()
            h.add(dV[sel & both])
            h2 = _log_hist()
            later = sel & both & (np.arange(nchunks)[:, None] >= w_from)
            h2.add(dV[later])
            out[name] = dict(ncells=int(np.count_nonzero(sel)), nw_differ=int(np.count_nonzero(~Wsame & sel)),
                             dw_max=float(dW[sel].max()) if sel.any() else 0.0, v_hist=h, v_hist_later=h2,
                             v_zero_one=int(np.count_nonzero(one & sel)),
                             v_chunks_above=_ranges_text(np.flatnonzero(((np.nan_to_num(dV) > V_SCALE) & sel).any(axis=1))))
        out['nchannels_touched'] = int(np.count_nonzero(touched[-1]))
        ret['filler'] = out

    (ca, cb) = (ra.record(), rb.record())
    if (ca is None) or (cb is None) or (np.shape(ca) != np.shape(cb)):
        ret['record'] = {'missing': [x for (x, c) in (('A', ca), ('B', cb)) if c is None],
                         'shapes': None if (ca is None or cb is None) else (np.shape(ca), np.shape(cb))}
    else:
        (ca, cb) = (np.asarray(ca, dtype=np.float64), np.asarray(cb, dtype=np.float64))
        nz = (ca != 0) | (cb != 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            rel = np.where(nz, np.abs(ca - cb) / np.maximum(np.abs(ca), np.abs(cb)), 0.0)
        h = _log_hist()
        h.add(rel[nz])
        ret['record'] = {'hist': h, 'chunks_above': _ranges_text(np.flatnonzero(rel.max(axis=1) > V_SCALE))}
    return ret


def _fe_chunks(fe):
    """The chunks where the two runs' RFI masks differ, from frontend_beam()'s result; None if
    unknown."""
    m = fe['masks']
    return None if ('per_chunk' not in m) else set(np.flatnonzero(m['per_chunk']).tolist())


def _events_beam(va, vb, thresholds, snr_floor, w_floor, fe_chunks, window, assign, verbose):
    """The events of one beam at each threshold, as records (dicts), and the global maxima."""
    G = va.grid
    (ga, gb) = (va.grid_values(), vb.grid_values())
    (mfa, mfb) = (_max_filter(ga['val'], MATCH_RADIUS), _max_filter(gb['val'], MATCH_RADIUS))
    full = va.full_live() & vb.full_live() if assign else None
    rows_ok = np.zeros(G.ngrow, dtype=bool)
    rows_ok[G.row_lo:G.row_hi] = True
    # Only the common DM range is compared: outside it, one run has nothing to compare with.
    (vala, valb) = (np.where(rows_ok[:, None], ga['val'], 0), np.where(rows_ok[:, None], gb['val'], 0))
    out = {}
    for th in thresholds:
        recs = []
        (ea, eb) = match_events(vala, valb, th, mfa, mfb)
        for (name, evs, vx, vy) in (('A', ea, va, vb), ('B', eb, vb, va)):
            ctx = _CauseContext(vx, vy, None if snr_floor is None else snr_floor.get(th), w_floor, fe_chunks, window)
            for e in evs:
                d = dict(run=name, snr=e.snr, row=e.row, col=e.col, ncells=e.ncells, matched=e.matched, other_max=e.other_max)
                if assign:
                    d['full'] = bool(full[e.col // G.ncpc, e.row])
                    (d['dm'], d['time']) = (float(G.row_dm(e.row)), float(G.col_time(e.col)))
                    d['cause'] = '' if e.matched else assign_cause(e, ctx)
                    if (not e.matched) and verbose:
                        d['winner'] = vx.describe(e.row, e.col)
                        d['other'] = vy.describe(e.other_row, e.other_col) if e.other_row >= 0 else 'nothing live'
                recs.append(d)
        out[th] = recs
    return out


def _gmax(view):
    gv = view.grid_values()['val']
    G = view.grid
    j = int(np.argmax(gv))
    (r, c) = np.unravel_index(j, gv.shape)
    return dict(snr=float(gv[r, c]), dm=float(G.row_dm(r)), time=float(G.col_time(c)), tree=int(view.grid_values()['tree'][r, c]))


def compare_beam(beam, dir_a, dir_b, opts):
    """Everything the report needs from one beam, as a dict of summaries (picklable, so that
    beams can be compared in parallel processes). 'opts' is a dict: thresholds, snr_floor
    ({threshold: floor} or None), w_floor ({band: floor} or None), pulsar ((dm, period) or None),
    verbose."""
    (ra, rb, G, va, vb) = _open_pair(dir_a, dir_b)
    window = ratio_window(G.chunk_seconds)
    res = dict(beam=beam, hours=ra.nchunks * G.chunk_seconds / 3600.0, nchunks=ra.nchunks, chunk_seconds=G.chunk_seconds)
    res['frontend'] = fe = frontend_beam(ra, rb)
    fe_chunks = _fe_chunks(fe)
    res['fe_unknown'] = (fe_chunks is None)

    # Startup, per grid row of the common range: the first chunk each run is fully live, or has
    # some trial live.
    rows = slice(G.row_lo, G.row_hi)
    res['startup'] = {k: (first_true(getattr(va, f)()[:, rows]), first_true(getattr(vb, f)()[:, rows]))
                      for (k, f) in (('full', 'full_live'), ('any', 'any_live'))}

    # Cells.
    (a, b) = (va.grid_values()['val'], vb.grid_values()['val'])
    full = va.full_live() & vb.full_live()                                       # (nchunks, ngrow)
    fullc = np.repeat(full.T, G.ncpc, axis=1)                                    # (ngrow, ngcol)
    cells = {}
    live = (a != 0) & (b != 0)
    hi = (a > HIGH_SNR) | (b > HIGH_SNR)
    for (k, (lo, hi_r)) in enumerate(G.ranges):
        sel = np.zeros(live.shape, dtype=bool)
        sel[lo:hi_r] = live[lo:hi_r]
        for (subset, s) in (('live in both', sel), ('both fully live', sel & fullc), ('the rest', sel & ~fullc)):
            for (sub, ss) in (('all', s), (f'above {HIGH_SNR:g}', s & hi)):
                st = PairStats()
                st.add(a[ss], b[ss])
                cells[(k, subset, sub)] = st
    res['cells'] = cells

    # Events.
    res['events'] = _events_beam(va, vb, opts['thresholds'], opts['snr_floor'], opts['w_floor'], fe_chunks, window, True, opts['verbose'])
    res['gmax'] = (_gmax(va), _gmax(vb))

    # Weights.
    res['weights'] = weight_stats(va, vb, window)

    # The trigger mask: each code's own measure, and a common one on the grid: per DM range, the
    # (tree, grid row, trial, chunk) where the trial produces no triggers, each trial counted from
    # its own first live chunk at the row on. Per trial, since a code's trials can start at
    # different times (bonsai's trees overlap and start minutes apart), and a trial that has
    # started and then stops producing triggers is masked, whatever the others do.
    res['tmask_own'] = (ra.trigger_mask_percentage(), rb.trigger_mask_percentage())
    tm = []
    for v in (va, vb):
        counts = np.zeros((len(G.ranges), 2), dtype=np.int64)
        for t in v.trees:
            tl = v.trial_live(t['itree'])                                          # (nchunks, ng, P, S)
            after = np.arange(G.nchunks)[:, None, None, None] >= first_true(tl)[None]
            rng = np.array([G.range_of_row(r) for r in t['r0'] + np.arange(t['ng'])])
            for k in range(len(G.ranges)):
                sel = (rng == k)
                counts[k] += (int(np.count_nonzero(~tl[:, sel] & after[:, sel])), int(np.count_nonzero(after[:, sel])))
        tm.append(counts)
    res['tmask_grid'] = tm

    if opts['pulsar'] is not None:
        res['pulsar'] = pulsar_beam(va, vb, *opts['pulsar'], verbose=opts['verbose'])
    return res


def identity_beam(beam, dir_a, dir_b):
    """identical_runs() of one beam, as a dict."""
    (same, differ, only) = identical_runs(open_run(dir_a), open_run(dir_b))
    return dict(beam=beam, identical=same, differ=differ, only=only)


def floor_beam(beam, dir_a, dir_b, opts):
    """What a floor pair gives from one beam: per threshold, the |SNR difference| of matched
    events and the counts; a Hist of |q - 1| over every trial both runs have; and with a pulsar,
    the SNR ratios of matched pulses."""
    (ra, rb, G, va, vb) = _open_pair(dir_a, dir_b)
    window = ratio_window(G.chunk_seconds)
    ev = _events_beam(va, vb, opts['thresholds'], None, None, None, window, False, False)
    res = dict(beam=beam, events={})
    for (th, recs) in ev.items():
        m = [abs(r['snr'] - r['other_max']) for r in recs if r['matched']]
        res['events'][th] = dict(dsnr=m, nmatched=len(m), nevents=len(recs))
    res['q'] = weight_floor_hists(va, vb, window)
    if opts['pulsar'] is not None:
        p = pulsar_beam(va, vb, *opts['pulsar'], verbose=False)
        res['pulsar_ratios'] = [x['ratio'] for x in p['pairs']]
    return res


# -------------------------------------------------------------------------------------------------
#
# The pulsar


def pulsar_series(view, dm, nt_s):
    """A run's largest live trigger within PULSAR_DM_WINDOW of 'dm', over every tree, per time cell
    of nt_s samples (by reported time): (series, winners), winners an (n, 5) int array of
    (tree, spectral trial, chunk, coarse DM index, time index), -1 where nothing is live. A tree's
    coarse time cell must divide nt_s or be a multiple of it."""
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


def find_pulses(series, cell_seconds, period):
    """The maxima of a pulsar series above PULSAR_MIN_SNR, brightest first, at most one per half
    period: a sorted array of cell indices."""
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


def pulsar_beam(va, vb, dm, period, verbose=False):
    """The pulsar section for one beam."""
    G = va.grid
    nt_s = max(min(t['g'].nt_cell for t in v.trees) for v in (va, vb))
    for v in (va, vb):
        for t in v.trees:
            if (nt_s % t['g'].nt_cell) and (t['g'].nt_cell % nt_s):
                raise CompareError(f'{v.run.rundir}: tree {t["itree"]}\'s time cell does not nest with the pulsar series\' ({nt_s} samples)')
    cell = nt_s * G.dt_sample
    ((sa, wa), (sb, wb)) = (pulsar_series(va, dm, nt_s), pulsar_series(vb, dm, nt_s))
    (pa, pb) = (find_pulses(sa, cell, period), find_pulses(sb, cell, period))
    tol = int(round(PULSAR_MATCH_SECONDS / cell))
    row = int(np.floor(dm / G.dm_cell))
    started = [first_true(v.any_live()[:, row]) if (0 <= row < G.ngrow) else G.nchunks for v in (va, vb)]

    def widths_of(view, w):
        g = view.run.tree_geometry(int(w[0]))
        win = view.run.winner(int(w[0]), int(w[2]), int(w[3]), int(w[4]), int(w[1]))
        return ([g.widths[p] for (p, _) in win['trials']], win)

    pairs = []
    used_b = set()
    for u in pa:
        if pb.size == 0:
            break
        k = int(np.argmin(np.abs(pb - u)))
        if abs(int(pb[k]) - int(u)) <= tol:
            (ub, xa, xb) = (int(pb[k]), wa[u], wb[pb[k]])
            used_b.add(ub)
            (wsa, win_a) = widths_of(va, xa)
            (wsb, win_b) = widths_of(vb, xb)
            ca = int(xa[2])
            cb = int(xb[2])
            lb = vb.live_for_widths(row, wsa) if (0 <= row < G.ngrow) else None
            la = va.live_for_widths(row, wsb) if (0 <= row < G.ngrow) else None
            aware = (lb is not None) and (la is not None) and bool(lb[ca]) and bool(la[cb])
            pairs.append(dict(ua=int(u), ub=ub, va=float(sa[u]), vb=float(sb[ub]), ratio=float(sa[u] / sb[ub]), aware=aware,
                              dm_a=win_a['dm'], dm_b=win_b['dm'], dt=int(ub) - int(u)))
    paired_a = {p['ua'] for p in pairs}
    res = dict(cell=cell, na=int(pa.size), nb=int(pb.size), pairs=pairs,
               only_a=[(float(u * cell), float(sa[u])) for u in pa if u not in paired_a],
               only_b=[(float(u * cell), float(sb[u])) for u in pb if u not in used_b],
               dm_a=[float(va.run.winner(int(wa[u][0]), int(wa[u][2]), int(wa[u][3]), int(wa[u][4]), int(wa[u][1]))['dm']) for u in pa],
               dm_b=[float(vb.run.winner(int(wb[u][0]), int(wb[u][2]), int(wb[u][3]), int(wb[u][4]), int(wb[u][1]))['dm']) for u in pb],
               # Pulses of one run in chunks before the other has any trial live at the pulsar's DM.
               before_b=[float(sa[u]) for u in pa if int(wa[u][2]) < started[1]],
               before_a=[float(sb[u]) for u in pb if int(wb[u][2]) < started[0]],
               started=(int(started[0]), int(started[1])))
    return res


# -------------------------------------------------------------------------------------------------
#
# The report


def _pool_map(fn, jobs, nproc):
    """[fn(*job) for job in jobs], in up to nproc processes."""
    if (nproc <= 1) or (len(jobs) <= 1):
        return [fn(*job) for job in jobs]
    with ProcessPoolExecutor(min(nproc, len(jobs))) as ex:
        futs = [ex.submit(fn, *job) for job in jobs]
        return [f.result() for f in futs]


def _med_range(x, scale=1.0):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return '-'
    return f'{np.median(x) * scale:.1f} [{x.min() * scale:.1f}, {x.max() * scale:.1f}]'


def compare_runs(a, b, *, floors=(), thresholds=DEFAULT_THRESHOLDS, pulsar=None, beams=None, nproc=4,
                 verbose=False, out=None):
    """Compares run set A with run set B, and prints the report (see the module docstring and the
    CLI's help). 'floors' is a list of (A1, B1) run sets of one code that differ only in their
    random fill; 'pulsar' is (DM, period) or None. Returns 0; raises CompareError if the inputs are
    unusable."""
    out = sys.stdout if (out is None) else out

    def say(*lines):
        for x in lines:
            print(x, file=out)
        out.flush()

    thresholds = tuple(float(t) for t in thresholds)
    (pairs, only_a, only_b) = pair_runs(a, b, beams)

    # The checks, in this process: they are cheap, and an error should come before any work.
    views = []
    for (beam, da, db) in pairs:
        (ra, rb, G, _, _) = _open_pair(da, db)
        views.append((ra, rb, G))
    (ra0, rb0, G0) = views[0]

    say(f'compare_runs: {len(pairs)} beam(s)',
        f'  A = {a}: {ra0.label()}',
        f'  B = {b}: {rb0.label()}')
    if only_a or only_b:
        say(f'  beams only in A: {", ".join(only_a) or "none"}; only in B: {", ".join(only_b) or "none"}')
    (sa, sb) = (tree_summary(ra0), tree_summary(rb0))
    if sa == sb:
        say(f'  trees: the same in both runs ({len(sa)}: ' + '; '.join(sa) + ')')
    else:
        say('  trees differ:', *[f'    A tree {i}: {x}' for (i, x) in enumerate(sa)], *[f'    B tree {i}: {x}' for (i, x) in enumerate(sb)])
    if ra0.freq_range() != rb0.freq_range():
        say(f'  bands differ: A {ra0.freq_range()}, B {rb0.freq_range()}')
    say(f'  common grid: {G0.dm_cell:.4g} DM x {G0.nt_cell} samples ({G0.nt_cell * G0.dt_sample * 1e3:.1f} ms);'
        f' compared over DM {G0.row_lo * G0.dm_cell:.0f}-{G0.row_hi * G0.dm_cell:.0f}, in DM ranges '
        + ', '.join(G0.range_text(k) for k in range(len(G0.ranges))))
    hours = sum(r.nchunks * G.chunk_seconds for (r, _, G) in views) / 3600.0
    say(f'  {hours:.3f} hours of data ({views[0][0].nchunks} chunks of {G0.chunk_seconds:.3f} s per beam)')

    # Identity: only two runs of a deterministic code can be identical.
    if all(ra.deterministic and rb.deterministic and (ra.code == rb.code) for (ra, rb, _) in views):
        ident = _pool_map(identity_beam, [(beam, da, db) for (beam, da, db) in pairs], nproc)
        if all(x['identical'] for x in ident):
            say('', f'IDENTICAL: the two runs are byte-identical (every .npy file) in every beam ({len(ident)}).')
            if not verbose:
                return 0
        else:
            nd = sum(1 for x in ident if not x['identical'])
            say('', f'Identity: the runs differ in {nd} of {len(ident)} beams.')
            for x in ident:
                if not x['identical']:
                    say(f'  {x["beam"]}: {len(x["differ"])} files differ ({", ".join(x["differ"][:5])}{" ..." if len(x["differ"]) > 5 else ""})'
                        + (f'; in one run only: {", ".join(x["only"])}' if x['only'] else ''))
    else:
        say('', 'Identity: not checked (only two runs of a deterministic code, pirate, can be identical).')

    # The floors: the causes of unmatched events use them.
    floor_res = []
    for (fa, fb) in floors:
        (fpairs, _, _) = pair_runs(fa, fb, beams)
        jobs = [(beam, da, db, dict(thresholds=thresholds, pulsar=pulsar)) for (beam, da, db) in fpairs]
        floor_res.append((fa, fb, _pool_map(floor_beam, jobs, nproc)))
    if floor_res:
        # The SNR floor per threshold, and the weight floor per band: the larger over the pairs.
        snr_floor = {}
        w_floor = {}
        for (fa, fb, rs) in floor_res:
            for th in thresholds:
                d = [x for r in rs for x in r['events'][th]['dsnr']]
                snr_floor[th] = max(snr_floor.get(th, 0.0), float(np.percentile(d, 95)) if d else 0.0)
            for (band, h) in _pool_floor_hists(rs).items():
                w_floor[band] = max(w_floor.get(band, 0.0), h.percentile(95))
    else:
        (snr_floor, w_floor) = (None, None)

    opts = dict(thresholds=thresholds, snr_floor=snr_floor, w_floor=w_floor, pulsar=pulsar, verbose=verbose)
    res = _pool_map(compare_beam, [(beam, da, db, opts) for (beam, da, db) in pairs], nproc)

    _report_frontend(say, res, verbose)
    _report_startup(say, res, G0)
    _report_cells(say, res, G0)
    _report_events(say, res, thresholds, floor_res, snr_floor, w_floor, verbose)
    _report_weights(say, res, G0, floor_res)
    _report_tmask(say, res, G0, ra0, rb0)
    if pulsar is not None:
        _report_pulsar(say, res, pulsar, floor_res, verbose)
    return 0


def _pool_floor_hists(rs):
    """{band: Hist} pooled over the beams of a floor pair (floor_beam() results)."""
    out = {}
    for r in rs:
        for (band, h) in r['q'].items():
            x = out.setdefault(band, _log_hist())
            x += h
    return out


def _floors_text(fl):
    """'400-800: 0.0039, ...' for {band: floor}."""
    return ', '.join(f'{k[0]:.0f}-{k[1]:.0f} MHz {v:.4f}' for (k, v) in sorted(fl.items(), key=lambda kv: (kv[0][0] - kv[0][1], kv[0])))


def _report_frontend(say, res, verbose):
    say('', 'Front end')
    m0 = res[0]['frontend']['masks']
    if 'per_chunk' not in m0:
        say(f'  RFI masks: not compared ({"no rfimask.npy in run " + " and ".join(m0["missing"]) if m0.get("missing") else "different shapes " + str(m0.get("shapes"))})')
    else:
        counts = sum(r['frontend']['masks']['counts'] for r in res)
        nch = sum(int(np.count_nonzero(r['frontend']['masks']['per_chunk'])) for r in res)
        ntot = sum(r['nchunks'] for r in res)
        tot = float(counts.sum())
        say(f'  RFI masks differ in {nch} of {ntot} chunks; of {int(tot)} mask samples:',
            f'    unmasked in both {100 * counts[0] / tot:.6f}%, masked in both {100 * counts[3] / tot:.6f}%,'
            f' masked in B only {counts[1]} samples, masked in A only {counts[2]}')
        for r in res:
            pc = r['frontend']['masks']['per_chunk']
            k = np.flatnonzero(pc)
            say(f'    {r["beam"]}: {k.size} chunks' + (f' ({_ranges_text(k)}), {int(pc.sum())} samples' if k.size else ''))
            if verbose and k.size:
                say('      samples per chunk: ' + ', '.join(f'{int(c)}: {int(pc[c])}' for c in k))
    f0 = res[0]['frontend']['filler']
    if 'w_from' not in f0:
        say(f'  Mask filler: not compared (' + (f'no filler.npy in run {" and ".join(f0["missing"])}' if f0['missing'] else f'shapes {f0["shapes"]}') + ')')
    else:
        say('  Mask filler (filler.npy), per (chunk, channel). "Touched": a channel whose RFI mask has differed between the runs,'
            ' from the chunk of the first difference on (the two fillers had different inputs from then on); "clean": the rest'
            ' (every channel, if a run has no rfimask.npy).')
        for name in ('clean', 'touched'):
            n = sum(r['frontend']['filler'][name]['ncells'] for r in res)
            if n == 0:
                continue
            h = _log_hist()
            hl = _log_hist()
            for r in res:
                h += r['frontend']['filler'][name]['v_hist']
                hl += r['frontend']['filler'][name]['v_hist_later']
            nwd = sum(r['frontend']['filler'][name]['nw_differ'] for r in res)
            dwm = max(r['frontend']['filler'][name]['dw_max'] for r in res)
            nz = sum(r['frontend']['filler'][name]['v_zero_one'] for r in res)
            later = (f'; from the chunk where W_f agrees on: median {hl.percentile(50):.2g}, 99th percentile'
                     f' {hl.percentile(99):.2g}, max {hl.max:.3g}') if hl.n else ''
            say(f'    {name} ({n}): W_f differs in {nwd} ({100.0 * nwd / n:.4f}%), largest difference {dwm:.3g};'
                f' V_f relative difference (where both are nonzero) median {h.percentile(50):.2g}, 99th percentile'
                f' {h.percentile(99):.2g}, max {h.max:.3g}, zero in one only {nz}' + later)
        say(f'    (V_SCALE = {V_SCALE:g}, the float32 roundoff that the chain and the filler add, as a scale)')
        for r in res:
            f = r['frontend']['filler']
            agree = (f'W_f agrees in every clean channel from chunk {f["w_from"]} ({f["w_from"] * r["chunk_seconds"]:.0f} s) on'
                     if f['w_from'] < r['nchunks'] else 'W_f differs in some clean channel up to the last chunk')
            say(f'    {r["beam"]}: {agree}; {f["nchannels_touched"]} channels touched;'
                f' clean V_f max {f["clean"]["v_hist"].max:.3g}'
                + (f', above {V_SCALE:g} in chunks {f["clean"]["v_chunks_above"]}' if f['clean']['v_chunks_above'] else ''))
    c0 = res[0]['frontend']['record']
    if 'hist' not in c0:
        say(f'  Variance record: not compared (' + (f'none in run {" and ".join(c0["missing"])}' if c0['missing'] else f'shapes {c0["shapes"]}') + ')')
    else:
        h = _log_hist()
        for r in res:
            h += r['frontend']['record']['hist']
        say(f'  Variance record: relative difference median {h.percentile(50):.2g}, 99th percentile {h.percentile(99):.2g}, max {h.max:.3g}')
        for r in res:
            x = r['frontend']['record']
            say(f'    {r["beam"]}: max {x["hist"].max:.3g}' + (f', above {V_SCALE:g} in chunks {x["chunks_above"]}' if x['chunks_above'] else ''))


def _report_startup(say, res, G):
    say('', f'Startup: per DM bin ({NDM_BINS} per DM range), the first chunk from which each run is live at the grid rows\' DMs,'
        f' in seconds (chunk c starts at c x {G.chunk_seconds:.3f} s): median [min, max] over the rows of the bin and the beams.'
        ' "Fully live": every trial the run has at the DM; "any trial": some trial.')
    nchunks = res[0]['nchunks']
    cs = res[0]['chunk_seconds']
    for key in ('full', 'any'):
        say(f'  {"fully live" if key == "full" else "any trial"}:')
        say(f'    {"DM bin":>15s} {"A (s)":>24s} {"B (s)":>24s} {"A - B (s)":>26s}  never (A, B)')
        for (k, (lo, hi)) in enumerate(G.ranges):
            for b in range(NDM_BINS):
                r0 = lo + (hi - lo) * b // NDM_BINS
                r1 = lo + (hi - lo) * (b + 1) // NDM_BINS
                if r1 <= r0:
                    continue
                (xa, xb) = ([], [])
                for r in res:
                    (sa, sb) = r['startup'][key]
                    xa.append(sa[r0 - G.row_lo:r1 - G.row_lo])
                    xb.append(sb[r0 - G.row_lo:r1 - G.row_lo])
                (xa, xb) = (np.concatenate(xa), np.concatenate(xb))
                ok = (xa < nchunks) & (xb < nchunks)
                say(f'    {r0 * G.dm_cell:7.0f}-{r1 * G.dm_cell:7.0f} {_med_range(xa[xa < nchunks], cs):>24s}'
                    f' {_med_range(xb[xb < nchunks], cs):>24s} {_med_range(xa[ok] - xb[ok], cs):>26s}'
                    f'  {int((xa >= nchunks).sum())}, {int((xb >= nchunks).sum())}')
    say('  per beam, A - B in seconds, median [min, max] over the rows of the common DM range (fully live; any trial):')
    for r in res:
        txt = []
        for key in ('full', 'any'):
            (sa, sb) = r['startup'][key]
            ok = (sa < nchunks) & (sb < nchunks)
            txt.append(_med_range(sa[ok] - sb[ok], cs))
        say(f'    {r["beam"]}: {txt[0]}; {txt[1]}')


def _report_cells(say, res, G):
    say('', 'Triggers, cell by cell: over grid cells live in both runs (both nonzero), per DM range;'
        ' "both fully live": every trial of both runs live at the cell\'s DM and chunk.')
    say(f'  {"DM range":>12s}  {"cells":18s} {"":9s} {"n":>10s} {"median A/B":>10s} {"rms(A-B)/rms(A)":>15s} {"corr":>6s}')
    keys = list(res[0]['cells'].keys())
    for key in keys:
        st = PairStats()
        for r in res:
            st += r['cells'][key]
        x = st.result()
        (k, subset, sub) = key
        say(f'  {G.range_text(k):>12s}  {subset:18s} {sub:9s} {x["n"]:10d} {x["median_ratio"]:10.4f} {x["rms"]:15.4f} {x["corr"]:6.3f}')
    say('  per beam, over every DM range, the cells live in both:')
    for r in res:
        st = PairStats()
        for (key, v) in r['cells'].items():
            if key[1:] == ('live in both', 'all'):
                st += v
        x = st.result()
        say(f'    {r["beam"]}: n {x["n"]}, median A/B {x["median_ratio"]:.4f}, rms(A-B)/rms(A) {x["rms"]:.4f}, corr {x["corr"]:.3f}')


def _report_events(say, res, thresholds, floor_res, snr_floor, w_floor, verbose):
    say('', f'Triggers, event by event: an event is a connected group of grid cells at or above the threshold; events of A and'
        f' B match if a cell of one is within {MATCH_RADIUS} cells of a cell of the other above it. Unmatched events get the first'
        ' cause that applies.')
    for (fa, fb, rs) in floor_res:
        parts = []
        for th in thresholds:
            d = [x for r in rs for x in r['events'][th]['dsnr']]
            (nm, ne) = (sum(r['events'][th]['nmatched'] for r in rs), sum(r['events'][th]['nevents'] for r in rs))
            parts.append(f'{np.percentile(d, 95) if d else np.nan:.3f} at {th:g} ({nm} of {ne} events matched)')
        fl = {band: h.percentile(95) for (band, h) in _pool_floor_hists(rs).items()}
        say(f'  floor pair {fa} vs {fb}: 95th percentile of |SNR difference| of matched events ' + ', '.join(parts)
            + f'; of |q - 1|, per band: {_floors_text(fl)}')
    if snr_floor is None:
        say('  no --floor: the causes "near threshold" and "normalization" are not assigned')
    else:
        say('  floors used (the larger over the pairs): |SNR difference| ' + ', '.join(f'{snr_floor[t]:.3f} at {t:g}' for t in thresholds)
            + f'; |q - 1| per band {_floors_text(w_floor)} (a band without a floor uses the largest)')
    if any(r['fe_unknown'] for r in res):
        say('  front end unknown (no rfimask.npy in a run): the cause "front end" is not assigned')
    hours = sum(r['hours'] for r in res)
    short = {'near threshold': 'near thresh', 'trigger mask': 'trig mask', 'normalization': 'normaliz', 'unexplained': 'unexplain'}
    for th in thresholds:
        say(f'  Threshold {th:g}: events, matched, and unmatched by cause ({hours:.3f} h of data)')
        say(f'    {"beam":12s} {"run":3s} {"events":>7s} {"matched":>7s} {"unmatch":>7s}  ' + ' '.join(f'{short.get(c, c):>11s}' for c in CAUSES))

        def row(label, recs, name, scale=None):
            ev = [x for x in recs if x['run'] == name]
            um = [x for x in ev if not x['matched']]
            by = [sum(1 for x in um if x['cause'] == c) for c in CAUSES]
            if scale is None:
                say(f'    {label:12s} {name:3s} {len(ev):7d} {len(ev) - len(um):7d} {len(um):7d}  ' + ' '.join(f'{n:11d}' for n in by))
            else:
                say(f'    {label:12s} {name:3s} {len(ev) / scale:7.1f} {(len(ev) - len(um)) / scale:7.1f} {len(um) / scale:7.1f}  '
                    + ' '.join(f'{n / scale:11.1f}' for n in by))

        allrecs = [x for r in res for x in r['events'][th]]
        for name in ('A', 'B'):
            row('total', allrecs, name)
        for name in ('A', 'B'):
            row('per hour', allrecs, name, hours)
        for name in ('A', 'B'):
            row('fully live', [x for x in allrecs if x['full']], name)
        for name in ('A', 'B'):
            row('the rest', [x for x in allrecs if not x['full']], name)
        for r in res:
            for name in ('A', 'B'):
                row(r['beam'], r['events'][th], name)
        for (nm, sel) in (('all', lambda x: True), ('both fully live', lambda x: x['full'])):
            for name in ('A', 'B'):
                m = [x['snr'] / x['other_max'] for x in allrecs if x['run'] == name and x['matched'] and sel(x) and x['other_max'] > 0]
                if m:
                    say(f'    matched events of {name} ({nm}): {name} / the other\'s maximum nearby, median {np.median(m):.3f},'
                        f' 16-84% {np.percentile(m, 16):.3f}-{np.percentile(m, 84):.3f} ({len(m)} events)')
        if verbose:
            top = sorted([(r['beam'], x) for r in res for x in r['events'][th] if not x['matched']], key=lambda bx: -bx[1]['snr'])[:10]
            say(f'    The {len(top)} largest unmatched events:')
            for (beam, x) in top:
                say(f'      {beam} {x["run"]} SNR {x["snr"]:6.2f} (other {x["other_max"]:5.2f}) DM {x["dm"]:7.1f} t {x["time"]:7.2f}'
                    f' {x["cause"]:14s} | {x.get("winner", "")} | other: {x.get("other", "")}')
    say('  Each beam\'s global maximum on the grid (SNR, DM, time in seconds, tree):')
    for r in res:
        (a, b) = r['gmax']
        say(f'    {r["beam"]}: A {a["snr"]:6.2f} DM {a["dm"]:7.1f} t {a["time"]:7.2f} tree {a["tree"]};'
            f'   B {b["snr"]:6.2f} DM {b["dm"]:7.1f} t {b["time"]:7.2f} tree {b["tree"]}')


def _report_weights(say, res, G, floor_res):
    say('', 'Weights: at the DMs of A\'s weights, for every trial both runs have (the same width, band and spectral-index trial),'
        ' q = (w_A / w_B) / (its running median), after both runs have started at the DM: rms and 95th percentile of'
        ' q - 1, and the fraction of those chunks where one weight is zero and the other not.')
    acc = {}
    for r in res:
        for (key, e) in r['weights'].items():
            x = acc.setdefault(key, dict(hist=_log_hist(), nzero_diff=0, nstarted=0))
            x['hist'] += e['hist']
            x['nzero_diff'] += e['nzero_diff']
            x['nstarted'] += e['nstarted']
    say(f'  {"DM range":>12s} {"width":>7s} {"n":>10s} {"rms(q-1)":>9s} {"p95|q-1|":>9s} {"zero/nonzero":>12s}')
    for key in sorted(acc):
        (k, w) = key
        x = acc[key]
        say(f'  {G.range_text(k):>12s} {w:7.2f} {x["hist"].n:10d} {x["hist"].rms():9.4f} {x["hist"].percentile(95):9.4f}'
            f' {x["nzero_diff"] / max(x["nstarted"], 1):12.5f}')
    h = _log_hist()
    for x in acc.values():
        h += x['hist']
    say(f'  all: rms(q-1) {h.rms():.4f}, 95th percentile of |q-1| {h.percentile(95):.4f} ({h.n} values)')
    for r in res:
        h = _log_hist()
        for e in r['weights'].values():
            h += e['hist']
        say(f'    {r["beam"]}: rms(q-1) {h.rms():.4f}, 95th percentile of |q-1| {h.percentile(95):.4f}')


def _report_tmask(say, res, G, ra0, rb0):
    say('', 'Trigger mask: each run\'s own trigger_mask_percentage() (the definitions differ; mean over beams), and on the grid,'
        ' per DM range, the percentage of (tree, grid row, trial, chunk) where the trial produces no triggers, each trial counted'
        ' from its own first live chunk at the row on.')
    for (j, name) in enumerate(('A', 'B')):
        own = [r['tmask_own'][j] for r in res]
        if own[0] is None:
            say(f'  {name}: no trigger mask (static weights)')
            continue
        def mean_pct(v):
            v = [x for x in v if x is not None]
            return f'{np.mean(v):.3f}%' if v else '- (nothing counted)'

        if 'any_trial' in own[0]:
            txt = ', '.join(f'{k} {mean_pct([o[k]["all"] for o in own])}' for k in ('any_trial', 'per_trial'))
        else:
            txt = mean_pct([o['all'] for o in own])
        tm = sum(r['tmask_grid'][j] for r in res)
        grid = ', '.join(f'{G.range_text(k)}: {100.0 * tm[k, 0] / tm[k, 1]:.3f}%' if tm[k, 1] else f'{G.range_text(k)}: -'
                         for k in range(len(G.ranges)))
        say(f'  {name} ({(ra0 if j == 0 else rb0).code}): own {txt}; on the grid {grid}')
    for r in res:
        parts = []
        for (j, name) in enumerate(('A', 'B')):
            o = r['tmask_own'][j]
            v = None if (o is None) else (o['any_trial']['all'] if ('any_trial' in o) else o['all'])
            (m, n) = r['tmask_grid'][j].sum(axis=0)
            parts.append(f'{name} own {"-" if v is None else "%.3f%%" % v}, grid {"-" if not n else "%.3f%%" % (100.0 * m / n)}')
        say(f'    {r["beam"]}: ' + '; '.join(parts))


def _report_pulsar(say, res, pulsar, floor_res, verbose):
    (dm, period) = pulsar
    say('', f'Pulsar at DM {dm:g}, period {period:g} s: the largest live trigger within {PULSAR_DM_WINDOW:g} DM, per time cell of'
        f' the finest tree resolution both runs share; pulses are its maxima above {PULSAR_MIN_SNR:g}, at most one per half period,'
        f' matched within {PULSAR_MATCH_SECONDS * 1e3:.0f} ms. "Width-aware": each run is live at the pulse for the other\'s'
        ' winning widths.')
    (alla, allw) = ([], [])
    for r in res:
        p = r['pulsar']
        rat = [x['ratio'] for x in p['pairs']]
        aw = [x['ratio'] for x in p['pairs'] if x['aware']]
        alla += rat
        allw += aw
        say(f'  {r["beam"]}: A {p["na"]} pulses, B {p["nb"]}, matched {len(rat)} ({len(aw)} width-aware); A only {len(p["only_a"])},'
            f' B only {len(p["only_b"])}' + (f'; SNR ratio A/B median {np.median(rat):.3f}' if rat else '')
            + (f', width-aware {np.median(aw):.3f}' if aw else ''))
        say(f'    winners\' DM minus {dm:g}: A median ' + (f'{np.median(np.array(p["dm_a"]) - dm):+.3f}' if p['dm_a'] else '-')
            + ', B ' + (f'{np.median(np.array(p["dm_b"]) - dm):+.3f}' if p['dm_b'] else '-')
            + f'; pulses of A before B has started at this DM (chunk {p["started"][1]}): {len(p["before_b"])}'
            + (f', brightest {max(p["before_b"]):.2f}' if p['before_b'] else '')
            + f'; of B before A has started (chunk {p["started"][0]}): {len(p["before_a"])}'
            + (f', brightest {max(p["before_a"]):.2f}' if p['before_a'] else ''))
        if verbose:
            for x in p['pairs']:
                say(f'      t {x["ua"] * p["cell"]:8.3f} A {x["va"]:6.2f} (DM {x["dm_a"]:.2f})  B {x["vb"]:6.2f} (DM {x["dm_b"]:.2f})'
                    f'  {"width-aware" if x["aware"] else ""}')
    for (nm, x) in (('all matched', alla), ('width-aware', allw)):
        if x:
            say(f'  All beams, {nm}: SNR ratio A/B median {np.median(x):.3f}, 16-84% {np.percentile(x, 16):.3f}-{np.percentile(x, 84):.3f}'
                f' ({len(x)} pulses)')
    for (fa, fb, rs) in floor_res:
        xs = [v for r in rs for v in r.get('pulsar_ratios', [])]
        if xs:
            say(f'  floor pair {fa} vs {fb}: SNR ratio median {np.median(xs):.3f}, 16-84% {np.percentile(xs, 16):.3f}-'
                f'{np.percentile(xs, 84):.3f}, std {np.std(xs):.3f} ({len(xs)} pulses)')
