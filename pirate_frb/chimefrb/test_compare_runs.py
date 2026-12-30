"""Tests of pirate_frb.chimefrb.compare_runs, and of what it is built on.

That is, the run readers' common interface, and the building blocks that compare_runs shares with
show_run (run_helpers: the grid, events).

Dispatched from ``python -m pirate_frb test --cfrb``. Each test draws its own random case:

  - test_bonsai_run_reader(): BonsaiRunReader on a synthetic run directory in the old
    pipeline's format (write_bonsai_run()), with a random small geometry: trees, DM and time
    cells, lags, profiles, spectral-index trials and weight entries. Its times and DMs, the
    TreeGeometry, the weights in force and at DMs, liveness, the live triggers and the RFI
    masks, against brute-force loops over the raw arrays.

  - test_grid(): the common grid of a synthetic old-format run with trees whose coarse cells
    nest (random cell sizes, DM ranges and lags), against a brute-force maximum: every coarse
    cell put by hand in the grid cell of its reported DM and time; and each grid cell's winner
    (native_cell()) maps back to that cell and value. A fifth of the draws break the nesting in
    one tree (a cell ratio, a range edge, a lag), which Grid must refuse.

  - test_events(): find_events() and match_events() on random grids with planted groups of
    cells, against a breadth-first search and a brute-force distance rule.

  - test_prefix_runs(): runs of different lengths, in the old format: a random run, and a run
    written from its first n chunks (n random, sometimes all). check_pair() gives n, and the
    long run's reader cut by first_chunks(n) gives the short run's values through every common
    accessor. check_pair() refuses the short run with a file renamed, a file more or fewer,
    another t0, or a dt_sample 1e-9 away (relative), and accepts one with a dt_sample 1 ulp away
    (a pirate run's dt_sample, from milliseconds, is 1 ulp from bonsai's). It also refuses a
    NaN dt_sample on either side, and an infinite one against a finite one.

  - test_end_to_end(): small pirate runs (test_chime_offline_dedisperser's case drawing) through
    compare_runs: a run against itself and against a rerun with the same seed is reported
    identical, and against a copy of the rerun with one byte of one snrmap array flipped, not
    (identical_runs() names snrmap.asdf); against a run with another seed, the report is
    produced, and compare_beam()'s events agree with a brute-force count on grids built by hand
    from coarse_snr. Then the first run is rewritten in the old format (to_bonsai_format(): each
    pirate tree as a tree from DM 0, zero below its range, with extra spectral-index trials that
    never win), and compared with the original: the two grids, built through the two readers,
    must be equal, the old format's winners must map back to their cells and spectral trials,
    and every event must match. A run with random weights that are not saved (a ToyCautiousWeights) is compared with the
    first run, and with a rerun with other weights: the report must say what it can't compare. And the first run against a run of the first k blocks of its
    files (runs of different lengths; with postpadding, both drop their last block): the report
    says how many chunks were left out, compare_beam() compares the common chunks, and when the
    two runs start from the same state (no prelude, or one of the same length), the short run
    is the long run's first chunks, bit for bit, through the readers, with no mask difference
    and every event matched.

(ChimeRunReader's common accessors are checked in test_chime_offline_dedisperser.py, on the
run directory that test makes.)
"""

import json
import math
import os
import shutil
import tempfile

import numpy as np

from .testutils import default_rng as _default_rng, make_params


# -------------------------------------------------------------------------------------------------
#
# Synthetic run directories in the old pipeline's format


def write_bonsai_run(rundir, *, nt_chunk, dt_sample, t0, trees, triggers, weights, filler=None, rfimask=None,
                     files=None, freq_range=(400.0, 800.0), nfreq=None, nfreq_bins=1):
    """Writes a run directory in the layout of misc/chimefrb/02-run-oldpipe.py, from arrays.

    'trees' are bonsai's per-tree parameter dicts (the keys BonsaiRunReader reads), 'triggers'
    and 'weights' one array per tree, shaped as BonsaiRunReader.triggers() and weights() give
    them. 'filler' and 'rfimask' are left out if None. 'files' is a list of names for
    files.txt, made up (four per chunk) if None: the readers only read the list."""
    os.makedirs(rundir, exist_ok=True)
    nchunks = int(triggers[0].shape[0])
    if nfreq is None:
        nfreq = int(filler.shape[2]) if (filler is not None) else 16
    if files is None:
        files = [f'chunk_{i:08d}.msg' for i in range(4 * nchunks)]
    m = {'nchunks': nchunks, 'nt_chunk': int(nt_chunk),
         'nfreq': int(nfreq), 'ntrees': len(trees), 'dt_sample': float(dt_sample),
         'time_reference': {'t0': float(t0), 'dt_sample': float(dt_sample)},
         'freq_lo_MHz': float(freq_range[0]), 'freq_hi_MHz': float(freq_range[1]),
         'variance_nfreq_bins': int(nfreq_bins), 'trees': trees,
         'inputs': {'bonsai_config': {'path': '/synthetic/bonsai_config.txt'}}}
    with open(os.path.join(rundir, 'manifest.json'), 'w') as f:
        json.dump(m, f)
    with open(os.path.join(rundir, 'runner.json'), 'w') as f:
        json.dump({'trees': trees}, f)
    for (i, (t, w)) in enumerate(zip(triggers, weights)):
        np.save(os.path.join(rundir, f'triggers_tree{i}.npy'), np.asarray(t, dtype=np.float32))
        np.save(os.path.join(rundir, f'weights_tree{i}.npy'), np.asarray(w, dtype=np.float32))
    if filler is not None:
        np.save(os.path.join(rundir, 'filler.npy'), np.asarray(filler, dtype=np.float32))
    if rfimask is not None:
        np.save(os.path.join(rundir, 'rfimask.npy'), np.asarray(rfimask, dtype=np.uint8))
    with open(os.path.join(rundir, 'files.txt'), 'w') as f:
        f.write(''.join(x + '\n' for x in files))


def bonsai_tree_params(*, tree_size, dm_per_index, f_dm, nt_cell, nt_chunk, dt_sample, lag, nds, npf, nbeta,
                       wt_stride, wt_offset):
    """Bonsai's per-tree parameter dict, as the old runner writes it.

    It is built from the few numbers that determine it: 'f_dm' fine DM indices per coarse DM cell,
    coarse time cells of 'nt_cell' samples, a reporting lag of 'lag' coarse cells, and weight
    entries at fine indices wt_stride * k + wt_offset."""
    cdt = nt_cell * dt_sample
    return {'tree_size': int(tree_size), 'nds': int(nds), 'nups': 1, 'nsm': 1, 'nbeta': int(nbeta), 'npf': int(npf),
            'ndm_coarse': int(tree_size // f_dm), 'nt_coarse_per_chunk': int(nt_chunk // nt_cell),
            'dm_coarse_graining_factor': int(f_dm), 'COARSE_TRIGGER_DT': cdt,
            'COARSE_TRIGGER_DM': f_dm * dm_per_index, 'MAX_DM': (tree_size - 1) * dm_per_index,
            'trigger_lag_dt': lag * cdt, 'weight_dm_stride': int(wt_stride), 'weight_dm_offset': int(wt_offset)}


def _random_bonsai_run(rng, rundir):
    """A random small run directory in the old format (write_bonsai_run()).

    Returns the dict of what was written: 'trees', 'triggers', 'weights', 'nt_chunk', 'dt_sample',
    't0', 'filler', 'nfreq_bins', 'rfimask', 'files'."""
    nchunks = int(rng.integers(2, 7))
    nt_chunk = int(2 ** rng.integers(5, 9))
    dt_sample = float(rng.uniform(1e-4, 2e-3))
    t0 = float(rng.uniform(0, 1e6))
    ntrees = int(rng.integers(1, 4))
    trees = []
    (triggers, weights) = ([], [])
    for _ in range(ntrees):
        tree_size = int(2 ** rng.integers(4, 9))
        f_dm = int(2 ** rng.integers(0, 3))
        nt_cell = int(2 ** rng.integers(0, int(np.log2(nt_chunk)) - 1))
        # Weight entries: at least 2 (the stride is at most half the tree), since bonsai
        # interpolates between two.
        wt_stride = int(2 ** rng.integers(0, int(np.log2(tree_size))))
        wt_offset = int(rng.integers(0, wt_stride))
        npf = int(rng.choice([1, 2, 4]))
        nbeta = int(rng.integers(1, 4))
        t = bonsai_tree_params(tree_size=tree_size, dm_per_index=float(rng.uniform(0.01, 2.0)), f_dm=f_dm, nt_cell=nt_cell,
                               nt_chunk=nt_chunk, dt_sample=dt_sample, lag=int(rng.integers(0, 4)),
                               nds=int(2 ** rng.integers(0, 4)), npf=npf, nbeta=nbeta, wt_stride=wt_stride,
                               wt_offset=wt_offset)
        trees.append(t)
        # Triggers and weights with zeros, with a probability that is sometimes 0 or 1.
        # Bonsai's trigger mask zeroes whole (chunk, row, spectral trial) blocks: so do some.
        shape = (nchunks, t['ndm_coarse'], 1, nbeta, t['nt_coarse_per_chunk'])
        p = np.clip(rng.uniform(-0.2, 1.2), 0, 1)
        x = rng.uniform(0, 10, size=shape) * (rng.uniform(size=shape) < p)
        x *= (rng.uniform(size=shape[:4] + (1,)) < rng.uniform(0.5, 1.0))
        triggers.append(x)
        shape = (nchunks, tree_size // wt_stride, nbeta, npf)
        p = np.clip(rng.uniform(-0.2, 1.2), 0, 1)
        weights.append(rng.uniform(0.1, 2, size=shape) * (rng.uniform(size=shape) < p))
    nfreq = int(rng.integers(1, 20))
    nfreq_bins = int(rng.integers(1, nfreq + 1))
    filler = rng.uniform(0, 2, size=(nchunks, 2, nfreq))
    rfimask = rng.integers(0, 256, size=(4 * nchunks, int(rng.integers(1, 5)), 2), dtype=np.uint8)
    files = [f'chunk_{i:08d}.msg' for i in range(4 * nchunks)]
    write_bonsai_run(rundir, nt_chunk=nt_chunk, dt_sample=dt_sample, t0=t0, trees=trees, triggers=triggers,
                     weights=weights, filler=filler, rfimask=rfimask, files=files, nfreq_bins=nfreq_bins)
    return dict(trees=trees, triggers=triggers, weights=weights, nt_chunk=nt_chunk, dt_sample=dt_sample, t0=t0,
                filler=filler, nfreq_bins=nfreq_bins, rfimask=rfimask, files=files)


def _scratch_dir(tag):
    from .test_assembled_chunk import _SCRATCH_DIR
    d = _SCRATCH_DIR if (_SCRATCH_DIR is not None) else tempfile.gettempdir()
    return tempfile.mkdtemp(prefix=f'pirate_{tag}_', dir=d)


# -------------------------------------------------------------------------------------------------
#
# Test 1: BonsaiRunReader


def _bonsai_entries_around(e, dm):
    """Brute force: the weight entries that bonsai interpolates between at a DM, and the fraction.

    The entries are the (k0, k1) with e[k0] < dm <= e[k1], clamped to the first and last pair, and
    the fraction is clamped to [0, 1]."""
    n = len(e)
    k1 = n - 1
    for k in range(1, n):
        if dm <= e[k]:
            k1 = k
            break
    k0 = k1 - 1
    frac = min(max((dm - e[k0]) / (e[k1] - e[k0]), 0.0), 1.0)
    return (k0, k1, frac)


def test_bonsai_run_reader(iteration=0, rng=None):
    """One random case of BonsaiRunReader against brute force (see the module docstring)."""
    from .BonsaiRunReader import BonsaiRunReader
    from .ChimeVarianceRingbuf import variance_record

    rng = _default_rng(rng)
    tmp = _scratch_dir('bonsai_reader')
    try:
        rundir = os.path.join(tmp, 'beam_0001')
        w = _random_bonsai_run(rng, rundir)
        r = BonsaiRunReader(rundir)
        (nchunks, nt_chunk, dt) = (w['triggers'][0].shape[0], w['nt_chunk'], w['dt_sample'])
        assert (r.code, r.deterministic, r.nchunks, r.nt_chunk, r.ntrees) == ('bonsai', False, nchunks, nt_chunk, len(w['trees']))
        assert r.files() == w['files']
        assert np.array_equal(r.rfimask(), w['rfimask'])
        assert r.freq_range() == (400.0, 800.0)
        assert 'bonsai' in r.label()

        for (i, t) in enumerate(w['trees']):
            tag = f'tree {i}: {t}'
            g = r.tree_geometry(i)
            (ndm, ntc, npf, nbeta) = (t['ndm_coarse'], t['nt_coarse_per_chunk'], t['npf'], t['nbeta'])
            assert (g.ndm, g.nt_per_chunk, g.nt_cell) == (ndm, ntc, nt_chunk // ntc), tag
            assert g.dm_min == 0.0 and np.isclose(g.dm_max, ndm * t['COARSE_TRIGGER_DM']), tag
            assert np.isclose(g.lag, t['trigger_lag_dt'] / t['COARSE_TRIGGER_DT']), tag
            # Bonsai's peak finders: ab4's profiles [1], [1,1], [1,3,1], [1,2,2,1] have widths
            # (area / peak) 1, 2, 5/3, 3 in the tree's samples, which are nds samples.
            want_w = {1: (1.0,), 2: (1.0, 2.0), 4: (1.0, 2.0, 5.0 / 3.0, 3.0)}[npf]
            assert np.allclose(g.widths, [x * t['nds'] for x in want_w]), tag
            assert g.bands == ((400.0, 800.0),) * nbeta and g.spectral_index == tuple(range(nbeta)), tag

            # Times and DMs: the reader's (from bonsai's parameters) against the TreeGeometry's
            # rule, at random cells.
            for _ in range(5):
                (c, it, idm) = (int(rng.integers(nchunks)), int(rng.integers(ntc)), int(rng.integers(ndm)))
                tt = w['t0'] + (c * ntc + it - g.lag + 0.5) * g.nt_cell * dt
                # To 1e-6 of a sample, plus float64 roundoff at t0 (up to 1e6 s).
                assert np.isclose(r.trigger_time(i, c, it), tt, rtol=0, atol=1e-6 * dt + 1e-14 * abs(w['t0'])), tag
                assert np.isclose(r.trigger_dm(i, idm), g.dm_min + (idm + 0.5) * g.dm_cell), tag

            # The weights in force: the saved weights of the chunk before, zero for chunk 0.
            raw = w['weights'][i]                                   # (nchunks, nent, nbeta, npf)
            nent = raw.shape[1]
            wif = np.zeros((nchunks, nent, nbeta, npf))
            wif[1:] = raw[:-1]
            assert np.array_equal(r.weights_in_force(i), wif.astype(np.float32)), tag
            e = (t['weight_dm_stride'] * np.arange(nent) + t['weight_dm_offset']) * t['COARSE_TRIGGER_DM'] / t['dm_coarse_graining_factor']
            assert np.allclose(r.weight_dms(i), e), tag

            # The weights at random DMs, some outside the tree, by bonsai's rule: interpolated
            # linearly between the two entries around the DM, zero if either is zero.
            dms = rng.uniform(-0.1 * g.dm_max, 1.1 * g.dm_max, size=6)
            got = r.weights_at(i, dms)
            assert got.shape == (nchunks, len(dms), nbeta, npf), tag
            for (j, dm) in enumerate(dms):
                inside = (0 <= dm < g.dm_max)
                (k0, k1, f) = _bonsai_entries_around(e, dm)
                for c in range(nchunks):
                    for p in range(npf):
                        for b in range(nbeta):
                            (x0, x1) = (wif[c, k0, b, p], wif[c, k1, b, p])
                            want = ((1 - f) * x0 + f * x1) if (inside and x0 > 0 and x1 > 0) else 0.0
                            assert np.isclose(got[c, j, b, p], want, rtol=1e-6, atol=0), (tag, dm, c, p, b, got[c, j, b, p], want)

            # Liveness: a trial is live in a row if its weights in force at both entries around
            # the row's DM are nonzero, and some trigger of the row and spectral trial is nonzero
            # in the chunk (bonsai's trigger mask).
            tl = r.trial_live(i)
            assert tl.shape == (nchunks, ndm, nbeta, npf), tag
            trig = w['triggers'][i]
            for idm in range(ndm):
                (k0, k1, _) = _bonsai_entries_around(e, (idm + 0.5) * t['COARSE_TRIGGER_DM'])
                for c in range(nchunks):
                    for b in range(nbeta):
                        unmasked = any(trig[c, idm, 0, b, it] != 0 for it in range(t['nt_coarse_per_chunk']))
                        for p in range(npf):
                            want = (wif[c, k0, b, p] > 0) and (wif[c, k1, b, p] > 0) and unmasked
                            assert tl[c, idm, b, p] == want, (tag, c, idm, p, b)
            assert np.array_equal(r.live(i), tl.all(axis=(2, 3))), tag

            # The live triggers: the maximum over the trials, and the first trial that has it.
            trig = w['triggers'][i].astype(np.float32)                # (nchunks, ndm, 1, nbeta, ntc)
            r0 = int(rng.integers(0, ndm))
            r1 = int(rng.integers(r0 + 1, ndm + 1))
            (v, s) = r.live_triggers(i, slice(r0, r1))
            assert v.shape == s.shape == (nchunks, r1 - r0, ntc), tag
            for c in range(nchunks):
                for idm in range(r0, r1):
                    for it in range(ntc):
                        x = trig[c, idm, 0, :, it]
                        b = 0
                        for k in range(1, nbeta):
                            if x[k] > x[b]:
                                b = k
                        assert (v[c, idm - r0, it], s[c, idm - r0, it]) == (x[b], b), (tag, c, idm, it)
            (c, idm, it) = (int(rng.integers(nchunks)), int(rng.integers(ndm)), int(rng.integers(ntc)))
            b = int(rng.integers(nbeta))
            win = r.winner(i, c, idm, it, b)
            assert win['trials'] == [(b, p) for p in range(npf)] and win['band'] == (400.0, 800.0), tag
            assert np.isclose(win['dm'], r.trigger_dm(i, idm)) and np.isclose(win['time'], r.trigger_time(i, c, it)), tag

        # The variance record, from W and V (filler.npy's rows 0 and 1).
        rec = r.record()
        f = w['filler'].astype(np.float32)
        c = int(rng.integers(nchunks))
        want = variance_record(f[c, 1], f[c, 0], w['nfreq_bins'])
        assert rec.shape == (nchunks, w['nfreq_bins']) and np.array_equal(rec[c], want)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# -------------------------------------------------------------------------------------------------
#
# Test 2: the grid


def _random_nesting_trees(rng, nt_chunk, dt_sample, min_trees=1):
    """Bonsai tree parameters whose coarse cells nest in a common grid.

    They have coarse DM cells of base * 2^a, time cells of 2^b samples, DM ranges [0, ndm * cell)
    with ndm a multiple of the cells per grid row, whole-cell lags."""
    ntrees = int(rng.integers(min_trees, 4))
    base = float(rng.uniform(0.1, 3.0))
    a = [int(x) for x in rng.integers(0, 3, size=ntrees)]
    b = [int(x) for x in rng.integers(0, int(np.log2(nt_chunk)) - 1, size=ntrees)]
    amax = max(a)
    trees = []
    for i in range(ntrees):
        kd = 2 ** (amax - a[i])
        ndm = kd * int(rng.integers(1, 9))
        f_dm = int(2 ** rng.integers(0, 3))
        tree_size = ndm * f_dm
        wt_stride = max(1, tree_size // int(2 ** rng.integers(1, 4)))
        wt_stride = min(wt_stride, tree_size // 2) if tree_size >= 2 else 1
        trees.append(bonsai_tree_params(tree_size=tree_size, dm_per_index=base * 2 ** a[i] / f_dm, f_dm=f_dm,
                                        nt_cell=2 ** b[i], nt_chunk=nt_chunk, dt_sample=dt_sample,
                                        lag=int(rng.integers(0, 4)), nds=1, npf=int(rng.choice([1, 2, 4])),
                                        nbeta=int(rng.integers(1, 4)), wt_stride=wt_stride, wt_offset=0))
    return trees


def _grid_by_hand(run, dm_cell, nt_cell, ngrow, ngcol):
    """The grid of a run's live triggers by brute force.

    Puts each coarse cell in the grid cell of its reported DM and time (a cell reported before the
    run's start is dropped)."""
    val = np.zeros((ngrow, ngcol), dtype=np.float32)
    for i in range(run.ntrees):
        g = run.tree_geometry(i)
        (x, _) = run.live_triggers(i)
        for (c, idm, it) in zip(*np.nonzero(x > 0)):
            dm = g.dm_min + (idm + 0.5) * g.dm_cell
            t = (c * g.nt_per_chunk + it - g.lag + 0.5) * g.nt_cell          # samples after the start
            (row, col) = (int(np.floor(dm / dm_cell)), int(np.floor(t / nt_cell)))
            if t >= 0:
                val[row, col] = max(val[row, col], x[c, idm, it])
    return val


def _check_grid_winners(view, val, rng, tag):
    """Checks the winner of each nonzero grid cell (RunView.native_cell()).

    It must be a coarse cell of the grid cell's value, reported in that grid cell."""
    G = view.grid
    (rows, cols) = np.nonzero(val > 0)
    for k in rng.permutation(len(rows))[:50]:
        (row, col) = (int(rows[k]), int(cols[k]))
        (i, s, c, idm, it) = view.native_cell(row, col)
        g = view.run.tree_geometry(i)
        (x, sp) = view.run.live_triggers(i)
        assert x[c, idm, it] == val[row, col], (tag, row, col, x[c, idm, it], val[row, col])
        assert (sp is None and s == 0) or (sp[c, idm, it] == s), tag
        assert int(np.floor((g.dm_min + (idm + 0.5) * g.dm_cell) / G.dm_cell)) == row, tag
        assert int(np.floor((c * g.nt_per_chunk + it - g.lag + 0.5) * g.nt_cell / G.nt_cell)) == col, tag


def test_grid(iteration=0, rng=None):
    """One random case of the common grid of a synthetic old-format run (module docstring)."""
    from .BonsaiRunReader import BonsaiRunReader
    from .run_helpers import Grid, RunError, RunView

    rng = _default_rng(rng)
    tmp = _scratch_dir('grid')
    try:
        # A fifth of the draws break the nesting in one tree, in one of four ways (where the
        # trees allow it; otherwise the draw stays a nesting one). A broken time cell needs a
        # chunk of 3 * 2^k samples, and two trees.
        broken = str(rng.choice(['dm cell', 'time cell', 'range', 'lag'])) if (rng.uniform() < 0.2) else None
        nchunks = int(rng.integers(1, 5))
        nt_chunk = int(2 ** rng.integers(4, 8)) * (3 if ((broken == 'time cell') or (rng.uniform() < 0.2)) else 1)
        dt = float(rng.uniform(1e-4, 2e-3))
        trees = _random_nesting_trees(rng, nt_chunk, dt, min_trees=(2 if broken in ('dm cell', 'time cell') else 1))

        if broken is not None:
            cells = [x['COARSE_TRIGGER_DM'] for x in trees]
            ntc = [int(round(x['COARSE_TRIGGER_DT'] / dt)) for x in trees]
            if (broken == 'dm cell') and (len(trees) > 1):
                # The smallest DM cell times 1.5: no longer a power-of-two fraction of the others.
                t = trees[int(np.argmin(cells))]
                t['COARSE_TRIGGER_DM'] *= 1.5
            elif broken == 'time cell':
                # Cells of 3 samples, beside another tree's cells of 2^b >= 2 samples.
                if ntc[1] < 2:
                    (trees[1]['COARSE_TRIGGER_DT'], trees[1]['nt_coarse_per_chunk']) = (2 * dt, nt_chunk // 2)
                    trees[1]['trigger_lag_dt'] = 0.0
                trees[0]['COARSE_TRIGGER_DT'] = 3 * dt
                trees[0]['nt_coarse_per_chunk'] = nt_chunk // 3
                trees[0]['trigger_lag_dt'] = 0.0
            elif broken == 'range':
                # A coarse row fewer than a whole number of grid rows.
                t = trees[int(np.argmin(cells))]
                if (max(cells) / t['COARSE_TRIGGER_DM'] > 1.5) and (t['ndm_coarse'] > 1):
                    t['ndm_coarse'] -= 1
                    t['tree_size'] = t['ndm_coarse'] * t['dm_coarse_graining_factor']
                else:
                    broken = None
            elif broken == 'lag':
                t = trees[int(rng.integers(len(trees)))]
                t['trigger_lag_dt'] += 0.5 * t['COARSE_TRIGGER_DT']
            else:
                broken = None

        triggers = []
        weights = []
        for t in trees:
            shape = (nchunks, t['ndm_coarse'], 1, t['nbeta'], t['nt_coarse_per_chunk'])
            p = np.clip(rng.uniform(-0.2, 1.2), 0, 1)
            triggers.append(rng.uniform(0, 10, size=shape) * (rng.uniform(size=shape) < p))
            weights.append(np.ones((nchunks, max(t['tree_size'] // t['weight_dm_stride'], 2), t['nbeta'], t['npf'])))
        rundir = os.path.join(tmp, 'beam_0002')
        write_bonsai_run(rundir, nt_chunk=nt_chunk, dt_sample=dt, t0=float(rng.uniform(0, 1e5)), trees=trees,
                         triggers=triggers, weights=weights)
        run = BonsaiRunReader(rundir)
        tag = f'trees {trees}, broken {broken}'

        try:
            G = Grid([run])
            view = RunView(run, G)
        except RunError:
            assert broken is not None, tag
            return
        assert broken is None, f'Grid accepted a tree that does not nest: {tag}'
        assert np.isclose(G.dm_cell, max(run.tree_geometry(i).dm_cell for i in range(run.ntrees))), tag
        assert G.nt_cell == max(run.tree_geometry(i).nt_cell for i in range(run.ntrees)), tag
        gv = view.build_grid(block_rows=int(rng.integers(1, 5)))
        want = _grid_by_hand(run, G.dm_cell, G.nt_cell, G.ngrow, G.ngcol)
        assert np.array_equal(gv['val'], want), (tag, int(np.count_nonzero(gv['val'] != want)))
        _check_grid_winners(view, want, rng, tag)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# -------------------------------------------------------------------------------------------------
#
# Test 3: events and matching


def _events_by_hand(val, thresh):
    """Connected groups (8-neighbour) of cells >= thresh by breadth-first search.

    Returns a list of sets of (row, col)."""
    (nr, nc) = val.shape
    seen = np.zeros(val.shape, dtype=bool)
    out = []
    for r in range(nr):
        for c in range(nc):
            if (val[r, c] >= thresh) and not seen[r, c]:
                group = set()
                stack = [(r, c)]
                seen[r, c] = True
                while stack:
                    (x, y) = stack.pop()
                    group.add((x, y))
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            (u, v) = (x + dx, y + dy)
                            if 0 <= u < nr and 0 <= v < nc and (val[u, v] >= thresh) and not seen[u, v]:
                                seen[u, v] = True
                                stack.append((u, v))
                out.append(group)
    return out


def _random_event_grids(rng):
    """Two random grids with planted groups of high cells.

    The second is a perturbed copy of the first: some groups moved by a few cells, some dropped,
    some added."""
    (nr, nc) = (int(rng.integers(5, 40)), int(rng.integers(5, 80)))
    a = rng.uniform(0, 6, size=(nr, nc)).astype(np.float32) * (rng.uniform(size=(nr, nc)) < 0.9)
    b = rng.uniform(0, 6, size=(nr, nc)).astype(np.float32) * (rng.uniform(size=(nr, nc)) < 0.9)
    for _ in range(int(rng.integers(0, 12))):
        (h, w) = (int(rng.integers(1, 5)), int(rng.integers(1, 7)))
        (r, c) = (int(rng.integers(0, nr)), int(rng.integers(0, nc)))
        blob = rng.uniform(6, 15, size=(h, w)).astype(np.float32) * (rng.uniform(size=(h, w)) < 0.8)
        hh = min(h, nr - r)
        ww = min(w, nc - c)
        a[r:r + hh, c:c + ww] = np.maximum(a[r:r + hh, c:c + ww], blob[:hh, :ww])
        u = rng.uniform()
        if u < 0.6:                     # in B too, moved by up to 3 cells
            (r2, c2) = (int(np.clip(r + rng.integers(-3, 4), 0, nr - 1)), int(np.clip(c + rng.integers(-3, 4), 0, nc - 1)))
            hh = min(h, nr - r2)
            ww = min(w, nc - c2)
            b[r2:r2 + hh, c2:c2 + ww] = np.maximum(b[r2:r2 + hh, c2:c2 + ww], blob[:hh, :ww] * rng.uniform(0.7, 1.3))
    for _ in range(int(rng.integers(0, 4))):     # B only
        (r, c) = (int(rng.integers(0, nr)), int(rng.integers(0, nc)))
        b[r, c] = rng.uniform(6, 15)
    return (a, b)


def test_events(iteration=0, rng=None):
    """One random case of find_events() and match_events() against brute force."""
    from .compare_runs import MATCH_RADIUS, match_events
    from .run_helpers import find_events

    rng = _default_rng(rng)
    (a, b) = _random_event_grids(rng)
    th = float(rng.uniform(5.5, 12.0))
    R = MATCH_RADIUS
    (ea, eb) = match_events(a, b, th)
    for (val, other, evs) in ((a, b, ea), (b, a, eb)):
        want = _events_by_hand(val, th)
        assert len(evs) == len(want), (th, len(evs), len(want))
        # Same groups, in the row-major order of their first cells.
        assert [set(zip(e.rows.tolist(), e.cols.tolist())) for e in evs] == want, th
        assert [len(e.rows) for e in find_events(val, th)] == [len(g) for g in want]
        high = set(zip(*[x.tolist() for x in np.nonzero(other >= th)]))
        for (e, g) in zip(evs, want):
            cells = sorted(g)
            vals = [val[x] for x in cells]
            k = int(np.argmax(vals))                      # the first maximum in row-major order
            assert (e.snr, e.row, e.col) == (float(vals[k]), cells[k][0], cells[k][1]), (th, e.snr, e.row, e.col)
            near = [(u, v) for (x, y) in cells for u in range(x - R, x + R + 1) for v in range(y - R, y + R + 1)
                    if 0 <= u < val.shape[0] and 0 <= v < val.shape[1]]
            assert e.matched == any(x in high for x in near), (th, cells)
            om = max(float(other[x]) for x in near)
            assert e.other_max == max(om, 0.0), (th, e.other_max, om)
            if e.other_max > 0:
                assert other[e.other_row, e.other_col] == e.other_max and (e.other_row, e.other_col) in set(near), th


# -------------------------------------------------------------------------------------------------
#
# Test 4: runs of different lengths


def _same_run_arrays(x, y, rng, tag):
    """Asserts that two readers of the old format give the same values.

    Compares every common accessor of per-chunk or per-file arrays (and bonsai's own triggers() and
    weights())."""
    assert (x.nchunks, x.files()) == (y.nchunks, y.files()), tag
    for (name, a, b) in (('filler', x.filler(), y.filler()), ('rfimask', x.rfimask(), y.rfimask()),
                         ('record', x.record(), y.record())):
        assert np.array_equal(a, b), (tag, name)
    tmin = float(rng.uniform(0, x.nchunks * x.nt_chunk * x.dt_sample))
    assert x.trigger_mask_percentage(tmin) == y.trigger_mask_percentage(tmin), (tag, tmin)
    for i in range(x.ntrees):
        dms = rng.uniform(-0.1, 1.1, size=5) * x.tree_geometry(i).dm_max
        pairs = [(f'{k}({i})', getattr(x, k)(i), getattr(y, k)(i))
                 for k in ('trial_live', 'live', 'weights_in_force', 'triggers', 'weights')]
        pairs += [(f'live_triggers({i})[{j}]', u, v) for (j, (u, v)) in enumerate(zip(x.live_triggers(i), y.live_triggers(i)))]
        pairs += [(f'weights_at({i})', x.weights_at(i, dms), y.weights_at(i, dms))]
        for (name, a, b) in pairs:
            assert np.array_equal(a, b), (tag, name)


def test_prefix_runs(iteration=0, rng=None):
    """One random case of runs of different lengths, in the old format.

    See the module docstring."""
    from .BonsaiRunReader import BonsaiRunReader
    from .compare_runs import check_pair
    from .run_helpers import RunError

    rng = _default_rng(rng)
    tmp = _scratch_dir('prefix_runs')
    try:
        dir_long = os.path.join(tmp, 'long', 'beam_0001')
        w = _random_bonsai_run(rng, dir_long)
        N = int(w['triggers'][0].shape[0])
        n = int(rng.integers(1, N + 1))            # n = N: runs of the same length
        dir_short = os.path.join(tmp, 'short', 'beam_0001')

        def write_short(files=w['files'][:4 * n], t0=w['t0'], dt_sample=w['dt_sample']):
            shutil.rmtree(dir_short, ignore_errors=True)
            write_bonsai_run(dir_short, nt_chunk=w['nt_chunk'], dt_sample=dt_sample, t0=t0, trees=w['trees'],
                             triggers=[x[:n] for x in w['triggers']], weights=[x[:n] for x in w['weights']],
                             filler=w['filler'][:n], rfimask=w['rfimask'][:4 * n], files=files,
                             nfreq_bins=w['nfreq_bins'])
            return BonsaiRunReader(dir_short)

        tag = f'N={N} n={n}'
        (rl, rs) = (BonsaiRunReader(dir_long), write_short())
        assert check_pair(rl, rs) == check_pair(rs, rl) == n, tag
        assert check_pair(rl, rl) == N, tag

        # The long run's first n chunks, through every accessor, are the short run.
        cut = rl.first_chunks(n)
        assert rl.nchunks == N, tag
        _same_run_arrays(cut, rs, rng, tag)
        for bad in (0, n + 1):
            try:
                cut.first_chunks(bad)
            except ValueError:
                continue
            raise AssertionError(f'{tag}: first_chunks({bad}) of a reader of {n} chunks did not raise')

        # A dt_sample 1 ulp away (either side) is the same time axis.
        one_ulp = float(np.nextafter(w['dt_sample'], rng.choice([0.0, 1.0])))
        assert check_pair(rl, write_short(dt_sample=one_ulp)) == n, tag

        # Pairs that check_pair() must refuse: a file of the short run renamed, one file more
        # or fewer than four per chunk, another t0, a dt_sample 1e-9 away.
        k = int(rng.integers(4 * n))
        d = int(rng.choice([-1, 1])) if (n < N) else -1     # n = N: no file after the short run's
        faults = {'renamed': dict(files=w['files'][:k] + ['other.msg'] + w['files'][k + 1:4 * n]),
                  'file count': dict(files=w['files'][:4 * n + d]),
                  't0': dict(t0=w['t0'] + float(rng.choice([-1, 1])) * w['dt_sample']),
                  'dt_sample': dict(dt_sample=w['dt_sample'] * (1 + float(rng.choice([-1e-9, 1e-9]))))}
        for (name, kw) in faults.items():
            bad = write_short(**kw)
            try:
                check_pair(rl, bad)
            except RunError:
                continue
            raise AssertionError(f'{tag}: check_pair() accepted a pair with the fault "{name}"')

        # A non-finite dt_sample on either side: a NaN, or an infinity against a finite value. The
        # reader itself fails on a NaN in the manifest, so the value is set on a constructed reader.
        for (name, val) in (('NaN dt_sample', math.nan), ('infinite dt_sample', float(rng.choice([-1, 1])) * math.inf)):
            bad = write_short()
            bad.dt_sample = val
            for pair in ((rl, bad), (bad, rl)):
                try:
                    check_pair(*pair)
                except RunError:
                    continue
                raise AssertionError(f'{tag}: check_pair() accepted a pair with the fault "{name}"'
                                     f' (dt_sample {pair[0].dt_sample!r} and {pair[1].dt_sample!r})')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# -------------------------------------------------------------------------------------------------
#
# Test 5 and 6: end to end on small pirate runs, and pirate against the old format


def to_bonsai_format(run, rundir, rng):
    """Rewrites a pirate run (ChimeRunReader) in the old pipeline's format.

    Each pirate tree becomes a bonsai tree from DM 0 to its dm_max, with its coarse cells, its live
    triggers in its own DM range and zero below; nbeta random spectral-index trials, the live
    triggers in one of them and smaller values in the others (so that they never win); weights of 1;
    the same filler, RFI masks and files."""
    trees = []
    (triggers, weights) = ([], [])
    for i in range(run.ntrees):
        g = run.tree_geometry(i)
        r0 = int(round(g.dm_min / g.dm_cell))
        ndm = r0 + g.ndm
        nbeta = int(rng.integers(1, 4))
        win = int(rng.integers(nbeta))
        trees.append(bonsai_tree_params(tree_size=ndm, dm_per_index=g.dm_cell, f_dm=1, nt_cell=g.nt_cell, nt_chunk=run.nt_chunk,
                                        dt_sample=run.dt_sample, lag=0, nds=1, npf=4, nbeta=nbeta,
                                        wt_stride=max(ndm // 4, 1), wt_offset=0))
        (x, _) = run.live_triggers(i)
        tr = np.zeros((run.nchunks, ndm, 1, nbeta, g.nt_per_chunk), dtype=np.float32)
        for b in range(nbeta):
            tr[:, r0:, 0, b] = x if (b == win) else x * np.float32(rng.uniform(0, 0.99))
        triggers.append(tr)
        weights.append(np.ones((run.nchunks, ndm // max(ndm // 4, 1), nbeta, 4), dtype=np.float32))
    f = run.filler()
    m = run.rfimask()
    write_bonsai_run(rundir, nt_chunk=run.nt_chunk, dt_sample=run.dt_sample, t0=run.t0, trees=trees, triggers=triggers,
                     weights=weights, filler=None if (f is None) else np.asarray(f),
                     rfimask=None if (m is None) else np.asarray(m), files=run.files(),
                     freq_range=run.freq_range(), nfreq=run.nfreq)


def test_end_to_end(iteration=0, rng=None):
    """One random case of compare_runs on small pirate runs (module docstring)."""
    import io
    from .ChimeOfflineDedisperser import ChimeOfflineDedisperser
    from .ChimeRunReader import ChimeRunReader
    from .BonsaiRunReader import BonsaiRunReader
    from .compare_runs import compare_beam, compare_runs, identical_runs, _events_beam, ratio_window
    from .run_helpers import Grid, RunView, open_run
    from ..SnrMapFile import SnrMapFile
    from .test_assembled_chunk_reader import TempChunkFiles
    from . import ChimePipelineConfig
    from .test_chime_offline_dedisperser import _bitwise_equal, _draw_case, search_config, with_filler
    from .test_chime_pipeline_config import TOY_CLASSES
    from .testutils import ToyCautiousWeights

    rng = _default_rng(rng)
    (config, chain, chunks, nblocks, prescale, seed) = _draw_case(rng)
    ntime = chain.nt_unpadded
    cpb = ntime // chunks[0].nt                              # files per block
    p = int(chain.nt_postpadding > 0)                        # with postpadding, the last block is not processed
    # A reweighting timescale of at most 2 blocks: the weights become nonzero within the run.
    tau = ntime * config.time_sample_ms * 1e-3 * rng.uniform(0.5, 2.0)
    prelude = (rng.uniform() < 0.5)
    nfreq_bins = int(rng.integers(1, min(16, chain.nfreq) + 1))
    # Run 'c' searches the first k blocks only (at least 2, which tau and postpadding need).
    k = int(rng.integers(2, nblocks))
    tmp = _scratch_dir('compare_runs')
    try:
        dirs = {}
        with TempChunkFiles(chunks, rng) as filenames:
            # One ChimeOfflineDedisperser for all runs, except for run 'b', which has another seed.
            pc = search_config(rng, config, with_filler(config, chain, tau, seed), nfreq_bins)
            pc_b = ChimePipelineConfig(pc.pipeline_yaml.replace(f'\nseed: {seed} ', f'\nseed: {seed + 1} '), pc.rfi_yaml, pc.dedispersion_yaml)
            assert (pc.seed, pc_b.seed) == (seed, seed + 1)
            (s, s_b) = (ChimeOfflineDedisperser(x, classes=TOY_CLASSES, prelude=prelude, prescale=prescale, nthreads=1) for x in (pc, pc_b))
            for (name, nb) in (('a', nblocks), ('a2', nblocks), ('b', nblocks), ('c', k)):
                dirs[name] = os.path.join(tmp, name, 'beam_0007')
                (s_b if (name == 'b') else s).run(filenames[:nb * cpb], dirs[name])
            # Two runs without files of the weights.
            for name in ('toy1', 'toy2'):
                dirs[name] = os.path.join(tmp, name, 'beam_0007')
                toy = ToyCautiousWeights(make_params(chain.nbeams, chain.nfreq, chain.nfreq_coarse, ntime, chain.nt_postpadding, config=config),
                                         toy_seed=int(rng.integers(0, 1 << 31)), trigger_mask=(rng.uniform() < 0.5))
                pc_toy = search_config(rng, config, with_filler(config, chain, tau, seed), nfreq_bins, toy)
                ChimeOfflineDedisperser(pc_toy, classes=TOY_CLASSES + [ToyCautiousWeights], prelude=prelude, prescale=prescale,
                                        nthreads=1).run(filenames, dirs[name])
        # Run 'c' is the first chunks of run 'a', bit for bit, if both start from the same state: the
        # same prelude (the first blocks of the data, played backwards), or none. Everything after
        # it is causal.
        c_is_prefix = (not prelude) or (s._prelude_blocks(k, tau) == s._prelude_blocks(nblocks, tau))
        tag = f'prelude={prelude} nblocks={nblocks} k={k} p={p} ntrees={config.num_primary_trees}'

        # A run against itself, and against a rerun with the same seed: identical.
        for other in ('a', 'a2'):
            buf = io.StringIO()
            assert compare_runs(dirs['a'], dirs[other], nproc=1, out=buf) == 0
            assert 'IDENTICAL' in buf.getvalue(), (tag, other, buf.getvalue())

        # A copy of the rerun with one byte flipped in one random snrmap array: identical_runs()
        # compares the arrays (not just the snrmap headers, which are unchanged).
        dirs['a3'] = os.path.join(tmp, 'a3', 'beam_0007')
        shutil.copytree(dirs['a2'], dirs['a3'])
        f = SnrMapFile(os.path.join(dirs['a3'], 'snrmap.asdf'))
        itree = int(rng.integers(f.ntrees))
        a = f.coarse_snr(itree) if (rng.uniform() < 0.5) else f.argmax_token(itree)
        pos = int(a.offset) + int(rng.integers(a.nbytes))
        del f, a
        with open(os.path.join(dirs['a3'], 'snrmap.asdf'), 'r+b') as fp:
            fp.seek(pos)
            b = fp.read(1)[0]
            fp.seek(pos)
            fp.write(bytes([b ^ int(rng.integers(1, 256))]))
        got = identical_runs(open_run(dirs['a']), open_run(dirs['a3']))
        assert got == (False, ['snrmap.asdf'], []), (tag, got)

        # The report says that they differ, and that this is normal if there is a joint spline fit. (These
        # runs have none, so its record is made up.)
        has_fit = (rng.uniform() < 0.5)
        if has_fit:
            path = os.path.join(dirs['a3'], 'manifest.json')
            with open(path) as fp:
                manifest = json.load(fp)
            manifest['fits'] = [dict(class_name='JointDetrender', nfreq=chain.nfreq, prelude_failed=0, prelude_flagged=0,
                                     failed_blocks=[], flagged_blocks=[], floored_channels=None)]
            with open(path, 'w') as fp:
                json.dump(manifest, fp)
        buf = io.StringIO()
        assert compare_runs(dirs['a'], dirs['a3'], nproc=1, out=buf) == 0
        text = buf.getvalue()
        assert ('the runs differ in 1 of 1 beams' in text) and (('joint spline fit' in text) == has_fit), (tag, has_fit, text[:2000])

        # Against another seed: the grids against brute force, then the whole report, and its
        # events against a brute-force count. The thresholds are drawn from the grid's own values
        # (these short runs reach SNR 2-3), so that there are events, some of them unmatched.
        (ra, rb) = (ChimeRunReader(dirs['a']), ChimeRunReader(dirs['b']))
        G = Grid([ra, rb])
        (va, vb) = (RunView(ra, G), RunView(rb, G))
        (ha, hb) = (_grid_by_hand(ra, G.dm_cell, G.nt_cell, G.ngrow, G.ngcol), _grid_by_hand(rb, G.dm_cell, G.nt_cell, G.ngrow, G.ngcol))
        assert np.array_equal(va.grid_values()['val'], ha) and np.array_equal(vb.grid_values()['val'], hb), tag
        _check_grid_winners(va, ha, rng, tag)
        nz = ha[ha > 0]
        th = tuple(float(x) for x in np.sort(np.quantile(nz, rng.uniform(0.9, 0.999, size=2)))) if nz.size else (1.0, 2.0)
        buf = io.StringIO()
        assert compare_runs(dirs['a'], dirs['b'], thresholds=th, nproc=1, verbose=True, out=buf) == 0
        text = buf.getvalue()
        assert 'IDENTICAL' not in text and 'Weights' in text and 'event by event' in text, (tag, text[:1000])
        res = compare_beam('beam_0007', dirs['a'], dirs['b'], dict(thresholds=th, snr_floor=None, w_floor=None, pulsar=None, verbose=False))
        for t in th:
            for (name, x, y) in (('A', ha, hb), ('B', hb, ha)):
                groups = _events_by_hand(x, t)
                high = set(zip(*[z.tolist() for z in np.nonzero(y >= t)]))
                nmatched = sum(1 for g in groups if any((u, v) in high for (r, c) in g for u in range(r - 2, r + 3) for v in range(c - 2, c + 3)))
                recs = [e for e in res['events'][t] if e['run'] == name]
                assert (len(recs), sum(e['matched'] for e in recs)) == (len(groups), nmatched), (tag, t, name)
                assert all(e['cause'] in ('startup', 'trigger mask', 'front end', 'band', 'unexplained') for e in recs if not e['matched'])

        # Runs without weights, against one with weights, and against each other. The floor pairs: with and without weights.
        for (x, y, no_weights) in (('a', 'toy1', 'B'), ('toy2', 'toy1', 'A and B')):
            for floors in ([], [(dirs['a'], dirs['b'])], [(dirs['toy1'], dirs['toy2'])]):
                buf = io.StringIO()
                assert compare_runs(dirs[x], dirs[y], floors=floors, thresholds=th, nproc=1, verbose=True, out=buf) == 0
                text = buf.getvalue()
                assert f'not compared: no weights in run {no_weights}' in text, (tag, text)
                assert f'Mask filler: not compared (no filler.npy in run {no_weights})' in text, (tag, text)
                for s in ('V: relative difference', 'N_out: relative difference'):
                    assert (s in text) == (x != 'a'), (tag, s, text)
                assert ('"normalization" is not assigned' in text) == (len(floors) > 0), (tag, text)
        # Runs with weights, but a floor pair without.
        buf = io.StringIO()
        assert compare_runs(dirs['a'], dirs['b'], floors=[(dirs['toy1'], dirs['toy2'])], thresholds=th, nproc=1, out=buf) == 0
        assert ('"normalization" is not assigned' in buf.getvalue()) and ('rms(q-1)' in buf.getvalue()), (tag, buf.getvalue())

        # Runs of different lengths, 'a' and 'c' (the first k blocks of the same files): compared
        # over the chunks both have, the report says how many of A's were left out. With the
        # same start, they are the same run there: every array, mask and event.
        (na, nc) = (nblocks - p, k - p)
        buf = io.StringIO()
        assert compare_runs(dirs['a'], dirs['c'], thresholds=th, nproc=1, out=buf) == 0
        text = buf.getvalue()
        assert (f'A {na} chunks, B {nc}: the last {na - nc} of A left out' in text) and ('Identity: not checked' in text), (tag, text[:2000])
        res = compare_beam('beam_0007', dirs['c'], dirs['a'], dict(thresholds=th, snr_floor=None, w_floor=None, pulsar=None, verbose=False))
        assert res['nchunks'] == nc, (tag, res['nchunks'])
        (rc, rcut) = (ChimeRunReader(dirs['c']), ChimeRunReader(dirs['a']).first_chunks(nc))
        assert rc.files() == rcut.files(), tag
        if c_is_prefix:
            for name in ('filler', 'record') + (() if (rc.rfimask() is None) else ('rfimask',)):
                _bitwise_equal(getattr(rc, name)(), getattr(rcut, name)(), f'{tag}: {name}')
            for itree in range(rc.ntrees):
                for name in ('trigger_mask', 'weights', 'nmsq', 'omega', 'm', 'vhat', 'argmax_token'):
                    _bitwise_equal(getattr(rc, name)(itree), getattr(rcut, name)(itree), f'{tag}: tree {itree}: {name}')
                _bitwise_equal(rc.coarse_snr(itree, masked=False), rcut.coarse_snr(itree, masked=False), f'{tag}: tree {itree}: coarse_snr')
            assert rc.trigger_mask_percentage() == rcut.trigger_mask_percentage(), tag
            masks = res['frontend']['masks']
            if rc.rfimask() is None:       # the chain has no RfiMaskExtractor
                assert masks['missing'] == ['A', 'B'], (tag, masks)
            else:
                assert list(masks['counts'][1:3]) == [0, 0], (tag, masks['counts'])
            assert all(e['matched'] for recs in res['events'].values() for e in recs), tag

        # Pirate against its own triggers in the old format: every event matches, with equal values.
        dirs['old'] = os.path.join(tmp, 'old', 'beam_0007')
        to_bonsai_format(ra, dirs['old'], rng)
        ro = BonsaiRunReader(dirs['old'])
        G2 = Grid([ra, ro])
        (va2, vo) = (RunView(ra, G2), RunView(ro, G2))
        assert np.array_equal(va2.grid_values()['val'], vo.grid_values()['val']), tag
        allv = va2.grid_values()['val']
        _check_grid_winners(vo, allv, rng, tag)
        # Equal grids: every event matches, and the other's maximum nearby is at least the
        # event's (a brighter event can be within MATCH_RADIUS).
        th2 = tuple(float(x) for x in rng.uniform(0.5, max(float(allv.max()), 1.0), size=3))
        ev = _events_beam(va2, vo, th2, None, None, None, ratio_window(G2.chunk_seconds), False, False)
        for t in th2:
            assert all(e['matched'] and e['other_max'] >= e['snr'] for e in ev[t]), (tag, t)
        buf = io.StringIO()
        assert compare_runs(dirs['a'], dirs['old'], thresholds=th2, nproc=1, out=buf) == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_compare_runs(iteration=0):
    """Every test in this file, one random case each.

    The end-to-end test, which makes four pirate runs on the GPU, runs in every other iteration."""
    test_bonsai_run_reader(iteration)
    test_grid(iteration)
    test_events(iteration)
    test_prefix_runs(iteration)
    if iteration % 2 == 0:
        test_end_to_end(iteration)
