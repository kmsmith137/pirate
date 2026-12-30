"""Tests of pirate_frb.chimefrb.show_run ('pirate_frb cfrb show_run').

Dispatched from ``python -m pirate_frb test --cfrb``. Each test draws its own random case, and
checks that the report runs (exit status 0, every section), and that two of its numbers equal
brute-force values:

  - the startup per DM bin: for each grid row of each beam, the first chunk in which every trial
    (and some trial) is live, from the reader's trial_live() at the coarse DM cell that holds the
    row's centre, in every tree whose DM range holds it;
  - the event rates: events found by a breadth-first search on a grid built by hand
    (test_compare_runs' helpers), counted in the DM range of their maximum, per hour of live data
    (the chunks in which some trial is live at a row, the mean over the rows of a DM range).

test_show_run_bonsai() does this on a synthetic run set in the old pipeline's format (1 to 3
beams, written with test_compare_runs.write_bonsai_run()): trees whose coarse cells nest in a
grid, weights that become nonzero at random chunks, and random trigger-mask blocks.
test_show_run_pirate() does it on a small pirate run (test_chime_offline_dedisperser's case
drawing; one GPU run), whose weights are those of a BonsaiSnrmapWeights, or of a ToySnrmapWeights or
ToyCautiousWeights: runs without some of the data, for which the report must say so. It also checks the means of nmsq in the
section "Normalization", by a loop over the elements.

test_report_fits() checks the lines about the spline fits, for made-up records of new and of older runs.
"""

import io
import os
import shutil

import numpy as np

from .testutils import default_rng as _default_rng


SECTIONS = ('show_run:', 'Cost', 'Front end', 'Startup', 'Normalization', 'Trigger mask', 'Triggers')


def _liveness_by_hand(run, dm_cell, row_lo, row_hi):
    """Which trials are live, per grid row from row_lo to row_hi and chunk.

    Returns (fully live, some trial live), two (nrows, nchunks) bool arrays (see the module
    docstring)."""
    tls = [np.asarray(run.trial_live(i)) for i in range(run.ntrees)]
    full = np.zeros((row_hi - row_lo, run.nchunks), dtype=bool)
    some = np.zeros((row_hi - row_lo, run.nchunks), dtype=bool)
    for row in range(row_lo, row_hi):
        dm = (row + 0.5) * dm_cell
        f = np.ones(run.nchunks, dtype=bool)
        covered = False
        for i in range(run.ntrees):
            g = run.tree_geometry(i)
            if g.dm_min <= dm < g.dm_max:
                # A row's centre is on a coarse cell's edge if a grid row holds an even number
                # of the tree's cells: the cell above the edge.
                idm = int(np.floor((dm - g.dm_min) / g.dm_cell + 1e-6))
                f &= tls[i][:, idm].all(axis=(1, 2))
                some[row - row_lo] |= tls[i][:, idm].any(axis=(1, 2))
                covered = True
        full[row - row_lo] = f & covered
    return (full, some)


def _first(x, n):
    """The first index where the bool array x is True, or n."""
    return int(np.argmax(x)) if x.any() else n


def _grid_ranges_by_hand(runs):
    """The grid of a run set of one config, from its trees.

    Returns (DM cell, time cell, first row, end row, DM ranges as (lo, hi) rows split at every
    tree's boundaries)."""
    geoms = [runs[0].tree_geometry(i) for i in range(runs[0].ntrees)]
    dm_cell = max(g.dm_cell for g in geoms)
    nt_cell = max(g.nt_cell for g in geoms)
    edges = {int(round(x / dm_cell)) for g in geoms for x in (g.dm_min, g.dm_max)}
    (lo, hi) = (min(edges), max(edges))
    edges = sorted(edges)
    return (dm_cell, nt_cell, lo, hi, list(zip(edges[:-1], edges[1:])))


def _check_report(runset, runs, rng, tag, pulsar=None):
    """Runs show_run on the run set, and checks its report against brute force.

    Checks the startup per DM bin and the event rates. 'runs' are the readers of its beams, in order.
    Returns the report."""
    from .run_helpers import NDM_BINS, Grid
    from .show_run import event_rates, show_beam, show_run, startup_bins
    from .test_compare_runs import _events_by_hand, _grid_by_hand

    (dm_cell, nt_cell, row_lo, row_hi, ranges) = _grid_ranges_by_hand(runs)
    G = Grid([runs[0]])
    assert np.isclose(G.dm_cell, dm_cell) and (G.nt_cell, G.row_lo, G.row_hi, G.ranges) == (nt_cell, row_lo, row_hi, ranges), tag

    # Thresholds from the grids' own values, so that there are events.
    vals = []
    for run in runs:
        ngcol = run.nchunks * run.nt_chunk // nt_cell
        val = _grid_by_hand(run, dm_cell, nt_cell, row_hi, ngcol)
        val[:row_lo] = 0
        vals.append(val)
    nz = np.concatenate([v[v > 0] for v in vals])
    th = tuple(sorted(float(x) for x in np.quantile(nz, rng.uniform(0.5, 0.999, size=int(rng.integers(1, 4)))))) if nz.size else (1.0,)

    verbose = bool(rng.uniform() < 0.5)
    buf = io.StringIO()
    assert show_run(runset, thresholds=th, pulsar=pulsar, nproc=int(rng.integers(1, 3)), verbose=verbose, out=buf) == 0
    text = buf.getvalue()
    assert all(s in text for s in SECTIONS) and (('Pulsar' in text) == (pulsar is not None)), (tag, text[:2000])

    opts = dict(thresholds=th, pulsar=None, verbose=False)
    res = [show_beam(os.path.basename(run.rundir), run.rundir, opts) for run in runs]

    # Startup per DM bin: each bin's rows, over the beams, in seconds (NaN if never).
    live = [_liveness_by_hand(run, dm_cell, row_lo, row_hi) for run in runs]
    bins = startup_bins(res, G)
    want_bins = [(lo + (hi - lo) * b // NDM_BINS, lo + (hi - lo) * (b + 1) // NDM_BINS) for (lo, hi) in ranges for b in range(NDM_BINS)]
    want_bins = [(r0, r1) for (r0, r1) in want_bins if r1 > r0]
    assert [(r0, r1) for (r0, r1, _) in bins] == want_bins, tag
    for (r0, r1, d) in bins:
        for (j, key) in enumerate(('full', 'any')):
            want = []
            for (lv, run) in zip(live, runs):
                for row in range(r0, r1):
                    c = _first(lv[j][row - row_lo], run.nchunks)
                    want.append(c * run.nt_chunk * run.dt_sample if (c < run.nchunks) else np.nan)
            assert np.allclose(np.sort(d[key]), np.sort(want), rtol=1e-12, atol=0, equal_nan=True), (tag, key, r0, r1, d[key], want)

    # Event rates: counts per DM range of the event's maximum, and hours of live data.
    rates = event_rates(res, G, th)
    hours = np.zeros(len(ranges))
    for ((_, some), run) in zip(live, runs):
        sec = some.sum(axis=1) * run.nt_chunk * run.dt_sample
        hours += [sec[lo - row_lo:hi - row_lo].sum() / (hi - lo) / 3600.0 for (lo, hi) in ranges]
    for t in th:
        counts = np.zeros(len(ranges), dtype=np.int64)
        for val in vals:
            for group in _events_by_hand(val, t):
                cells = sorted(group)
                peak = cells[int(np.argmax([val[x] for x in cells]))]
                counts[[k for (k, (lo, hi)) in enumerate(ranges) if lo <= peak[0] < hi][0]] += 1
        for k in range(len(ranges)):
            assert rates[(k, t)][0] == counts[k], (tag, t, k, rates[(k, t)], counts[k])
            assert np.isclose(rates[(k, t)][1], hours[k], rtol=1e-12, atol=0), (tag, t, k, rates[(k, t)], hours[k])
        hall = sum(h * (hi - lo) for (h, (lo, hi)) in zip(hours, ranges)) / (row_hi - row_lo)
        assert rates[(None, t)][0] == counts.sum() and np.isclose(rates[(None, t)][1], hall, rtol=1e-12, atol=0), tag
    return text


# -------------------------------------------------------------------------------------------------
#
# The old pipeline's format


def _random_bonsai_set(rng, root):
    """A random run set of 1 to 3 beams in the old format, under 'root'.

    The beams have the same trees (nesting in a grid), each with its own data and sometimes its own
    length. Returns the beams' directories."""
    from .test_compare_runs import _random_nesting_trees, write_bonsai_run

    nt_chunk = int(2 ** rng.integers(4, 8))
    dt = float(rng.uniform(1e-4, 2e-3))
    trees = _random_nesting_trees(rng, nt_chunk, dt)
    nchunks0 = int(rng.integers(1, 10))
    dirs = []
    for ibeam in range(int(rng.integers(1, 4))):
        nchunks = nchunks0 if (rng.uniform() < 0.7) else int(rng.integers(1, 10))
        (triggers, weights) = ([], [])
        for t in trees:
            # Triggers with zeros, and some whole (chunk, row, spectral trial) blocks zero, as
            # bonsai's trigger mask zeroes them.
            shape = (nchunks, t['ndm_coarse'], 1, t['nbeta'], t['nt_coarse_per_chunk'])
            p = np.clip(rng.uniform(-0.2, 1.2), 0, 1)
            x = rng.uniform(0, 10, size=shape) * (rng.uniform(size=shape) < p)
            x *= (rng.uniform(size=shape[:4] + (1,)) < rng.uniform(0.5, 1.0))
            triggers.append(x)
            # Weights that become nonzero at a random chunk per (entry, trial), in the first half
            # of the run; in half the draws, a tenth of them never.
            nent = max(t['tree_size'] // t['weight_dm_stride'], 2)
            start = rng.integers(0, nchunks // 2 + 1, size=(nent, t['nbeta'], t['npf']))
            if rng.uniform() < 0.5:
                start[rng.uniform(size=start.shape) < 0.1] = nchunks
            w = rng.uniform(0.1, 2, size=(nchunks, nent, t['nbeta'], t['npf']))
            weights.append(w * (np.arange(nchunks)[:, None, None, None] >= start[None]))
        d = os.path.join(root, f'beam_{ibeam:04d}')
        write_bonsai_run(d, nt_chunk=nt_chunk, dt_sample=dt, t0=float(rng.uniform(0, 1e5)), trees=trees, triggers=triggers,
                         weights=weights, filler=rng.uniform(0, 2, size=(nchunks, 2, 16)))
        dirs.append(d)
    return dirs


def test_show_run_bonsai(iteration=0, rng=None):
    """One random case on a synthetic old-format run set (module docstring)."""
    from .BonsaiRunReader import BonsaiRunReader
    from .test_compare_runs import _scratch_dir

    rng = _default_rng(rng)
    tmp = _scratch_dir('show_run_bonsai')
    try:
        root = os.path.join(tmp, 'set')
        dirs = _random_bonsai_set(rng, root)
        runs = [BonsaiRunReader(d) for d in dirs]
        g = runs[0].tree_geometry(0)
        pulsar = (float(rng.uniform(0, g.dm_max)), float(rng.uniform(0.01, 1.0))) if (rng.uniform() < 0.5) else None
        # The run set as a directory of beams, or one beam's directory.
        runset = root if (len(dirs) > 1 or rng.uniform() < 0.5) else dirs[0]
        _check_report(runset, runs, rng, f'{len(dirs)} beam(s), trees {runs[0].trees}', pulsar=pulsar)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# -------------------------------------------------------------------------------------------------
#
# Pirate


def _check_norm(run, tag):
    """The means of nmsq that show_run prints, against a loop over the elements."""
    from .show_run import _norm, _norm_start

    for (itree, r) in enumerate(_norm(run)):
        (s, g, tree) = (r['summary'], run.tree_geometry(itree), run.plan.trees[itree])
        nm = np.asarray(run.nmsq(itree))
        (nchunks, ndm_wt, N, P) = nm.shape
        nranges = len(s['dm_edges']) - 1
        (sums, counts) = (np.zeros((nranges, N, P)), np.zeros((nranges, N, P)))
        start = _norm_start(run, itree)
        for d in range(ndm_wt):
            dm = g.dm_min + (d + 0.5) * (g.dm_max - g.dm_min) / ndm_wt
            (k,) = [j for j in range(nranges) if s['dm_edges'][j] < dm < s['dm_edges'][j + 1]]
            for c in range(int(start[d]), nchunks):
                sums[k] += nm[c, d]
                counts[k] += (nm[c, d] > 0)
        assert np.array_equal(s['counts'], counts) and np.allclose(s['sums'], sums, rtol=1e-6, atol=0), (tag, itree)
        # The number of rows of the dedispersed array per subband, relative to the subbands with the fewest.
        rows = np.bincount(np.asarray(tree.frequency_subbands.m_to_n), minlength=N)
        assert np.array_equal(s['nrows'], rows / rows.min()), (tag, itree, s['nrows'], rows)


def test_show_run_pirate(iteration=0, rng=None):
    """One random case on a small pirate run (module docstring)."""
    from .ChimeOfflineDedisperser import ChimeOfflineDedisperser
    from .ChimeRunReader import ChimeRunReader
    from .test_assembled_chunk_reader import TempChunkFiles
    from .test_chime_offline_dedisperser import _draw_case, search_config, with_filler
    from .test_chime_pipeline_config import TOY_CLASSES
    from .test_compare_runs import _scratch_dir
    from .testutils import ToyCautiousWeights, ToySnrmapWeights

    rng = _default_rng(rng)
    (config, chain, chunks, nblocks, prescale, seed) = _draw_case(rng)
    # A reweighting timescale of at most 2 blocks: the weights become nonzero within the run.
    tau = chain.nt_unpadded * config.time_sample_ms * 1e-3 * rng.uniform(0.5, 2.0)
    chain = with_filler(config, chain, tau, seed)
    prelude = (rng.uniform() < 0.5)
    toy = None
    toy_class = [None, ToySnrmapWeights, ToyCautiousWeights][int(rng.integers(3))]
    if toy_class is not None:
        from ..pirate_pybind11 import DedispersionPlan
        toy = toy_class(chain.params.replace(dedispersion_plan=DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)),
                        toy_seed=int(rng.integers(0, 1 << 31)), trigger_mask=(rng.uniform() < 0.5))
    tmp = _scratch_dir('show_run_pirate')
    try:
        rundir = os.path.join(tmp, 'set', 'beam_0007')
        with TempChunkFiles(chunks, rng) as filenames:
            s = ChimeOfflineDedisperser(search_config(rng, config, chain, int(rng.integers(1, min(16, chain.nfreq) + 1)), toy),
                                        classes=TOY_CLASSES + [ToySnrmapWeights, ToyCautiousWeights], prelude=prelude, prescale=prescale,
                                        save_rfimask=bool(rng.uniform() < 0.8), nthreads=1)
            s.run(filenames, rundir)
        run = ChimeRunReader(rundir)
        dm = run.tree_geometry(0)
        pulsar = (float(rng.uniform(dm.dm_min, dm.dm_max)), float(rng.uniform(0.01, 1.0))) if (rng.uniform() < 0.5) else None
        tag = f'prelude={prelude} nblocks={nblocks} ntrees={config.num_primary_trees} toy={toy_class}'
        text = _check_report(rundir if (rng.uniform() < 0.5) else os.path.dirname(rundir), [run], rng, tag, pulsar=pulsar)
        # What is there, and what is not.
        for (s, there) in (('Normalization: nmsq', run.has_nmsq), ('Normalization: not recorded', not run.has_nmsq),
                           ('Omega', toy is None), ('N_out', run.has_group_sums)):
            assert (s in text) == there, (tag, s, text)
        if run.has_nmsq:
            _check_norm(run, tag)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_report_fits(iteration=0, rng=None):
    """What the report says about the spline fits, for a run with random records.

    Older runs don't say how many channels a transform has. In runs with the classes GpuJointDetrender and WeightedJointDetrender, a block
    with a failed fit was not always masked. And the oldest runs have no records."""
    from .show_run import _report_fits

    rng = _default_rng(rng)
    old_classes = {'GpuJointDetrender': 'the result of the failed fit was used', 'WeightedJointDetrender': 'the output is 0, but the RFI mask is unchanged',
                   'CautiousDetrender': None}
    (res, want) = ([], [])
    for b in range(4):
        fits = None if (rng.uniform() < 0.2) else []
        for _ in range(0 if (fits is None) else int(rng.integers(0, 4))):
            (new, failed) = (rng.uniform() < 0.5, sorted(rng.choice(np.arange(0, 100, 2), size=int(rng.integers(0, 3)), replace=False).tolist()))
            name = str(rng.choice(['JointDetrender', 'CautiousDetrender'] if new else list(old_classes)))
            fit = dict(class_name=name, prelude_failed=1, prelude_flagged=2, failed_blocks=failed, flagged_blocks=[], floored_channels=None)
            if new:
                fit['nfreq'] = int(rng.choice([1024, 16384]))
            fits.append(fit)
            note = None if new else old_classes[name]
            details = '; '.join([', '.join(map(str, failed))] + ([note] if note else []))
            want.append(f'beam {b}: {name}' + (f' ({fit["nfreq"]} channels)' if new else '') + f': failed in {len(failed)}' + (f' ({details})' if failed else '')
                        + ', not converged in 0 of 100 blocks (prelude: 1, 2)')
        if not fits:
            want.append(f'beam {b}: ' + ('not recorded' if (fits is None) else 'none'))
        res.append(dict(beam=f'beam {b}', nchunks=100, frontend=dict(fits=fits)))
    lines = []
    _report_fits(lines.append, res)
    assert [x.strip() for x in lines[1:]] == want, (lines[1:], want)


def test_show_run(iteration=0):
    """All tests, one random case each.

    test_show_run_pirate(), which makes a run on the GPU, runs in every other iteration."""
    test_report_fits(iteration)
    test_show_run_bonsai(iteration)
    if iteration % 2 == 1:
        test_show_run_pirate(iteration)
