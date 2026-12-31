"""Reports on one run of pirate's offline search or the old CHIME pipeline.

The command line is 'pirate_frb cfrb show_run RUNSET'; show_run() is what it calls. RUNSET is a
run directory (ChimeRunReader's or BonsaiRunReader's), or a directory of them, one per beam, all
of one code and config. It is the one-run counterpart of 'pirate_frb cfrb compare_runs A B'
(compare_runs.py), and both are built on run_helpers.py, so that what both print (the grid,
startup, the trigger mask on the grid, events, a pulsar's pulses) has one definition.

The report is a fixed list of sections, each with totals over beams first and then a short line
per beam: the header, cost, front end, startup, normalization, trigger mask, triggers, and (with
a pulsar) its pulses. A section, or a part of one, says so if the run has not recorded what it needs.
Numbers are reported, not judged: the exit status is 0 unless the inputs are unusable
(run_helpers.RunError).
"""

import sys
import warnings

import numpy as np

from .run_helpers import (DEFAULT_THRESHOLDS, PULSAR_DM_WINDOW, PULSAR_MIN_SNR, Grid, RunError, RunView, dm_bins,
                          find_events, find_pulses, first_true, global_max, grid_tmask_counts, med_range, open_run,
                          pool_map, pulsar_cell, pulsar_series, ranges_text, run_dirs, series_winner, startup, tmask_beam_text,
                          tmask_grid_text, tmask_own_text, tree_summary)


# Normalization: DM bins per tree, each a range of whole weight cells.
NORM_DM_BINS = 8

# The table of nmsq per subband has one line per subband and DM bin. If the trees have more subbands than this, all
# together, it is only printed with -v.
MAX_NORM_SUBBANDS = 20

# With -v, the largest events listed per threshold.
NTOP = 10


# -------------------------------------------------------------------------------------------------
#
# One beam


def _open(rundir):
    run = open_run(rundir)
    G = Grid([run])
    return (run, G, RunView(run, G))


def _cost(run):
    """What the run's manifest says about its cost (None where it does not say)."""
    m = run.manifest
    if run.code != 'pirate':
        return dict(wall=m.get('wall_time'), spch=m.get('seconds_per_chunk'), rss_gb=m.get('peak_rss_gb'))
    (p, q) = (m.get('prelude'), m.get('data') or {})
    disk = m.get('disk_bytes')
    return dict(prelude_chunks=(p['nchunks'] if p else 0), prelude_wall=(p['wall_time'] if p else None),
                prelude_spch=(p['seconds_per_chunk'] if p else None), data_wall=q.get('wall_time'),
                data_spch=q.get('seconds_per_chunk'), wall=m.get('wall_time'), gpu_gb=m.get('gpu_memory_gb'),
                disk_gb=(None if disk is None else disk / 1e9))


def _frontend(run):
    """The front end's masks: how much is masked, and how much differs from the saved masks.

    The percentage of mask samples masked in each chunk (rfimask.npy, None if the run has none);
    for pirate, the manifest's per-chunk counts of mask samples where the RFI chain's mask differs
    from the one saved in the files ('prelude' None without a prelude)."""
    out = dict(masked=None)
    m = run.rfimask()
    if (m is not None) and (m.shape[0] % run.nchunks == 0):
        fpch = m.shape[0] // run.nchunks
        masked = np.empty(run.nchunks)
        for k in range(run.nchunks):
            a = np.asarray(m[k * fpch:(k + 1) * fpch])
            masked[k] = 100.0 * (1.0 - int(np.bitwise_count(a).sum()) / (a.size * 8))   # a set bit is unmasked
        out['masked'] = masked
    if run.code == 'pirate':
        mf = run.manifest
        out['saved'] = dict(prelude=(mf.get('prelude') or {}).get('mask_mismatch_samples'),
                            data=(mf.get('data') or {}).get('mask_mismatch_samples'))
        out['fits'] = run.fits()
        out['noise'] = _noise(run) if run.has_group_sums else None
    return out


def _noise(run):
    """The noise variances of a run over time, from v_nout.npy.

    Returns the percentage of channels without a variance estimate (V = 0) in each chunk, and N_out,
    averaged over channels, in each chunk, relative to its median over the chunks."""
    (V, N_out) = np.moveaxis(np.asarray(run.v_nout(), dtype=np.float64), 1, 0)          # (nchunks, nfreq) each
    x = N_out.mean(axis=1)
    return dict(no_estimate=100.0 * np.mean(V == 0, axis=1), n_out=x / max(float(np.median(x)), 1e-300))


def _estimator_geometry(run, itree):
    """The geometry of pirate's running estimator of one tree.

    From the run's config and its manifest (the estimator's tuning, as the run used it), returns
    (the estimator's kwargs, its DM bin edges in DM indices, and the chunk of each bin's first
    prediction, which is where its sweeps lie inside the run; see
    ChimeVarianceEstimator._update_vbuf())."""
    from .ChimeTreeAdapter import ChimeTreeAdapter
    from .ChimeVarianceRingbuf import make_delim

    e = run.manifest['estimator']
    kw = ChimeTreeAdapter(run.config, nclip0=e['nclip'][0]).estimator_kwargs(itree)
    edges = make_delim(kw['nclip'], kw['ndm'], e['nbins'])
    c_pred = np.ceil((edges[1:] + kw['t_pad'] - 1 + kw['dm_offset']) / kw['nt_iter']).astype(int)
    return (kw, edges, c_pred)


def _estimator(run):
    """What the report says about pirate's running estimator, per tree.

    Its DM bins, the chunk of each bin's first prediction (computed, and seen in vhat), its first
    estimate (every Omega of the bin > 0); the scatter of Omega over the chunks after that, per
    (bin, subband, profile); and how often ChimeTreeAdapter.weights() set a negative extrapolation
    to 0."""
    from .ChimeVarianceEstimator import ChimeVarianceEstimator
    from .ChimeVarianceRingbuf import ChimeVarianceRingbuf

    out = []
    for itree in range(run.ntrees):
        g = run.tree_geometry(itree)
        (kw, edges, c_pred) = _estimator_geometry(run, itree)
        om = np.asarray(run.omega(itree))                                    # (nchunks, nbins, N, P)
        (nchunks, nbins, N, P) = om.shape
        first_est = first_true((om > 0).all(axis=(2, 3)))                    # (nbins,)
        first_pred = first_true((np.asarray(run.vhat(itree))[..., 1] > 0).any(axis=(2, 3)))

        scatter = np.full((nbins, N, P), np.nan)
        for b in range(nbins):
            x = om[first_est[b]:, b]
            if (x.shape[0] >= 2) and np.all(x > 0):
                scatter[b] = x.std(axis=0) / x.mean(axis=0)

        # ChimeTreeAdapter.weights(), redone at each chunk's Omega without its last step: a
        # weight cell's value at its centre, zero where trigger_mask() zeroes it, and then
        # clipped at 0. Keep in sync with ChimeTreeAdapter.weights().
        ndm_wt = int(run.weights(itree).shape[1])
        k = kw['ndm'] // ndm_wt
        centres = np.arange(ndm_wt) * k + 0.5 * (k - 1)
        est = ChimeVarianceEstimator(np.ones((1, nbins, N, P)), ChimeVarianceRingbuf(400.0, 800.0, 1, run.nt_chunk, capacity=3), **kw)
        (nclip, nlive) = (0, 0)
        for c in range(nchunks):
            est.omega = om[c]
            w = est.interpolate(centres)                                     # (ndm_wt, N, P)
            zero = est.trigger_mask(ndm_wt, flags=(om[c] > 0).reshape(nbins, N * P)).reshape(ndm_wt, N, P)
            nclip += int(np.count_nonzero((w < 0) & ~zero))
            nlive += int(np.count_nonzero(~zero))

        dms = g.dm_min + (g.dm_max - g.dm_min) * edges / kw['ndm']
        out.append(dict(dm_edges=dms, c_pred=c_pred, first_pred=first_pred, first_est=first_est, scatter=scatter,
                        nclip=nclip, nlive=nlive))
    return out


def _norm_start(run, itree):
    """The first chunk whose nmsq the normalization section counts, per weight cell of one tree.

    This chunk is steady from the chunk's first sample on (every row of the cell:
    ChimeRunReader.steady_it0()), and with bonsai's estimator, not before the cell's first live
    chunk (the first in which one of its rows of coarse_snr is live, ChimeRunReader.live()). Other
    weights don't depend on the output, so that they are right from the start, and some subbands of
    a cell may never have one."""
    g = run.tree_geometry(itree)
    ndm_wt = int(run.nmsq(itree).shape[1])
    # A weight cell holds ndm_out // ndm_wt consecutive rows of coarse_snr (pirate's weight cells
    # divide its coarse cells evenly).
    k = g.ndm // ndm_wt
    it0 = np.asarray(run.steady_it0(itree)).reshape(ndm_wt, k).max(axis=1)
    first_steady = -(-it0 // g.nt_per_chunk)                         # ceil: c * nt_out >= it0
    if not run.has_bonsai_diagnostics:
        return first_steady
    first_live = first_true(run.live(itree)).reshape(ndm_wt, k).min(axis=1)
    return np.maximum(first_live, first_steady)


def _norm_ranges(run, itree, ndm_wt):
    """The DM ranges of the summary of nmsq, as edges in weight cells.

    The ranges are factors of 2 for a tree that starts at DM 0, down to 1/64 of its largest DM (26 for
    CHIME), and the whole range for the others."""
    if run.tree_geometry(itree).dm_min > 0:
        return [0, ndm_wt]
    return [0] + sorted({ndm_wt >> j for j in range(7)} - {0})


def _norm_summary(run, itree, nm, sel):
    """Sums of the counted values of nmsq, per DM range, subband and profile.

    The values are 'nm', with the zeros left out, and only where 'sel', (nchunks, ndm_wt) bool, is True.
    Returns a dict with the DMs of the ranges' edges, and the sums and counts, shape (ranges, N, P).
    The mean over subbands is weighted with 'nrows', the number of outputs that a weight belongs to,
    relative to the narrowest subbands."""
    g = run.tree_geometry(itree)
    ndm_wt = nm.shape[1]
    edges = _norm_ranges(run, itree, ndm_wt)
    keep = sel[:, :, None, None] & (nm > 0)
    (x, n) = (np.where(keep, nm, 0).sum(axis=0, dtype=np.float64), keep.sum(axis=0))        # (ndm_wt, N, P)
    pool = lambda a: np.stack([a[lo:hi].sum(axis=0) for (lo, hi) in zip(edges[:-1], edges[1:])])
    level = np.asarray(run.plan.trees[itree].frequency_subbands.n_to_level)
    return dict(dm_edges=g.dm_min + (g.dm_max - g.dm_min) * np.array(edges) / ndm_wt, sums=pool(x), counts=pool(n),
                nrows=2.0**(level - level.min()))


def _norm(run):
    """Pirate's nmsq, per tree, grouped by DM bin, subband and profile.

    {(DM bin, subband, profile): the counted values} (_norm_start(), and only elements with a weight),
    and the DMs of the bins' edges; and _norm_summary()."""
    out = []
    for itree in range(run.ntrees):
        g = run.tree_geometry(itree)
        nm = np.asarray(run.nmsq(itree))                                     # (nchunks, ndm_wt, N, P)
        w = np.asarray(run.weights(itree)) if run.has_bonsai_diagnostics else nm        # nmsq is 0 if there is no weight
        (nchunks, ndm_wt, N, P) = nm.shape
        sel = np.arange(nchunks)[:, None] >= _norm_start(run, itree)[None, :]
        edges = [b * ndm_wt // NORM_DM_BINS for b in range(NORM_DM_BINS + 1)]
        vals = {}
        for b in range(NORM_DM_BINS):
            cells = slice(edges[b], edges[b + 1])
            for n in range(N):
                for p in range(P):
                    keep = sel[:, cells] & (w[:, cells, n, p] > 0)
                    vals[(b, n, p)] = nm[:, cells, n, p][keep]
        dms = g.dm_min + (g.dm_max - g.dm_min) * np.array(edges) / ndm_wt
        out.append(dict(vals=vals, dm_edges=dms, N=N, P=P, bands=g.bands, summary=_norm_summary(run, itree, nm, sel)))
    return out


def _events(view, thresholds, verbose):
    """The events of the run's grid in its common DM range, per threshold, and the live data.

    The events are given as counts per DM range of the grid (by the row of the event's maximum), and
    with 'verbose' the NTOP largest; the live data, per grid row of the common range, as the chunks
    in which some trial is live."""
    G = view.grid
    val = view.common_values()
    out = dict(live_chunks=view.any_live()[:, G.row_lo:G.row_hi].sum(axis=0), counts={}, top={})
    for th in thresholds:
        evs = find_events(val, th)
        rows = np.array([e.row for e in evs], dtype=np.int64)
        out['counts'][th] = np.array([np.count_nonzero((rows >= lo) & (rows < hi)) for (lo, hi) in G.ranges], dtype=np.int64)
        if verbose:
            top = sorted(evs, key=lambda e: -e.snr)[:NTOP]
            out['top'][th] = [dict(snr=e.snr, dm=float(G.row_dm(e.row)), time=float(G.col_time(e.col)), ncells=e.ncells,
                                   text=view.describe(e.row, e.col)) for e in top]
    return out


def _pulsar(view, dm, period):
    """A pulsar's pulses in the run (run_helpers.find_pulses()): times, SNRs, and decoded DMs.

    The DMs are the winners'."""
    nt_s = pulsar_cell([view])
    cell = nt_s * view.grid.dt_sample
    (s, w) = pulsar_series(view, dm, nt_s)
    p = find_pulses(s, cell, period)
    return dict(cell=cell, times=[float(u * cell) for u in p], snrs=[float(s[u]) for u in p],
                dms=[float(series_winner(view, w[u])['dm']) for u in p])


def show_beam(beam, rundir, opts):
    """Everything the report needs from one beam, as a dict of summaries.

    It is picklable, so that beams can be read in parallel processes. 'opts' is a dict: thresholds,
    pulsar ((dm, period) or None), verbose."""
    (run, G, view) = _open(rundir)
    files = run.files()
    res = dict(beam=beam, code=run.code, nchunks=run.nchunks, chunk_seconds=G.chunk_seconds,
               nfiles=(None if files is None else len(files)))
    # Pirate's RFI chain's postpadding, and the files of the last chunk, not processed with it.
    res['postpadding'] = (run.nt_postpadding, len(run.files_without_postpadding)) if (run.code == 'pirate') else (0, 0)
    res['cost'] = _cost(run)
    res['frontend'] = _frontend(run)
    res['startup'] = startup(view)
    res['estimator'] = _estimator(run) if ((run.code == 'pirate') and run.has_bonsai_diagnostics) else None
    res['norm'] = _norm(run) if ((run.code == 'pirate') and run.has_nmsq) else None
    res['tmask_own'] = run.trigger_mask_percentage()
    res['tmask_grid'] = grid_tmask_counts(view)
    res['events'] = _events(view, opts['thresholds'], opts['verbose'])
    res['gmax'] = gm = global_max(view)
    gm['text'] = view.describe(gm['row'], gm['col'])
    if opts['pulsar'] is not None:
        res['pulsar'] = _pulsar(view, *opts['pulsar'])
    return res


# -------------------------------------------------------------------------------------------------
#
# The report: what it computes from the beams' results (also used by the tests)


def startup_bins(res, G):
    """The startup table: a list of (first row, end row, dict), one per DM bin.

    The bins are run_helpers.dm_bins()'s. The dict is {'full': ..., 'any': ...}, the first live
    chunk of each grid row of the bin in each beam (run_helpers.startup()), in seconds, NaN where
    the row never is."""
    out = []
    for (_, r0, r1) in dm_bins(G):
        d = {}
        for key in ('full', 'any'):
            x = [r['startup'][key][r0 - G.row_lo:r1 - G.row_lo] for r in res]
            d[key] = np.concatenate([np.where(v < r['nchunks'], v * r['chunk_seconds'], np.nan) for (v, r) in zip(x, res)])
        out.append((r0, r1, d))
    return out


def event_rates(res, G, thresholds):
    """The events and the hours of live data, per DM range and threshold.

    For events per hour of live data: {(DM range index, or None for all, threshold): (events,
    hours)}. A grid row's live data are the chunks in which some trial is live at it
    (RunView.any_live()), and a DM range's hours are the mean over its rows, summed over beams."""
    out = {}
    nrow = G.row_hi - G.row_lo
    hours = np.zeros(len(G.ranges))
    for r in res:
        lc = r['events']['live_chunks'] * r['chunk_seconds'] / 3600.0
        hours += [lc[lo - G.row_lo:hi - G.row_lo].sum() / (hi - lo) for (lo, hi) in G.ranges]
    hall = sum(h * (hi - lo) for (h, (lo, hi)) in zip(hours, G.ranges)) / nrow
    for th in thresholds:
        counts = sum(r['events']['counts'][th] for r in res)
        for k in range(len(G.ranges)):
            out[(k, th)] = (int(counts[k]), float(hours[k]))
        out[(None, th)] = (int(counts.sum()), float(hall))
    return out


def _check_beams(views):
    """Raises RunError unless the beams are runs of one code and config.

    They must also have the same kinds of data (the report's per-tree and per-DM-bin tables pool
    them)."""
    kind = lambda r: (r.code,) + ((r.has_bonsai_diagnostics, r.has_nmsq, r.has_group_sums) if (r.code == 'pirate') else ())
    (b0, r0, G0) = views[0]
    t0 = tree_summary(r0)
    for (b, r, G) in views[1:]:
        if (kind(r) != kind(r0)) or (tree_summary(r) != t0) or not np.isclose(G.chunk_seconds, G0.chunk_seconds, rtol=1e-12):
            raise RunError(f'{b} and {b0}: not runs of one code and config (show_run reports on one run set at a time)')


def show_run(runset, *, thresholds=DEFAULT_THRESHOLDS, pulsar=None, beams=None, nproc=4, verbose=False, out=None):
    """Prints the report on run set 'runset' (see the module docstring and the CLI's help).

    'pulsar' is (DM, period) or None; 'beams' a list of beam names or None (all). Returns 0;
    raises RunError if the inputs are unusable.

    With nproc > 1, beams are read in new worker processes (see run_helpers.pool_map()), so a
    script that calls this needs the usual ``if __name__ == '__main__':`` guard."""
    out = sys.stdout if (out is None) else out

    def say(*lines):
        for x in lines:
            print(x, file=out)
        out.flush()

    thresholds = tuple(float(t) for t in thresholds)
    dirs = run_dirs(runset)
    if beams:
        missing = [x for x in beams if x not in dirs]
        if missing:
            raise RunError(f'--beams: {", ".join(missing)} not in {runset}')
        dirs = {k: v for (k, v) in dirs.items() if k in beams}

    # The checks, in this process: they are cheap, and an error should come before any work.
    views = []
    for (beam, d) in dirs.items():
        (run, G, _) = _open(d)
        views.append((beam, run, G))
    _check_beams(views)
    (_, run0, G0) = views[0]

    opts = dict(thresholds=thresholds, pulsar=pulsar, verbose=verbose)
    res = pool_map(show_beam, [(beam, d, opts) for (beam, d) in dirs.items()], nproc)

    _report_header(say, runset, res, run0, G0)
    _report_cost(say, res)
    _report_frontend(say, res, verbose)
    _report_startup(say, res, G0, verbose)
    _report_norm(say, res, verbose)
    _report_tmask(say, res, G0, run0)
    _report_triggers(say, res, G0, thresholds, verbose)
    if pulsar is not None:
        _report_pulsar(say, res, pulsar, verbose)
    return 0


def _fmt(x, spec, missing='-'):
    return missing if (x is None) else format(x, spec)


def _report_header(say, runset, res, run0, G):
    say(f'show_run: {len(res)} beam(s) of {runset}', f'  {run0.label()}')
    say(f'  trees ({run0.ntrees}): ' + '; '.join(tree_summary(run0)))
    say(f'  grid (the coarsest DM and time cells of the trees): {G.dm_cell:.4g} DM x {G.nt_cell} samples'
        f' ({G.nt_cell * G.dt_sample * 1e3:.1f} ms); DM {G.row_lo * G.dm_cell:.0f}-{G.row_hi * G.dm_cell:.0f}, in DM ranges '
        + ', '.join(G.range_text(k) for k in range(len(G.ranges))))
    hours = sum(r['nchunks'] * r['chunk_seconds'] for r in res) / 3600.0
    shapes = {(r['nchunks'], r['nfiles']) for r in res}
    if len(shapes) == 1:
        (n, nf) = next(iter(shapes))
        say(f'  {hours:.3f} hours of data: {n} chunks of {res[0]["chunk_seconds"]:.3f} s'
            + (f' ({nf} files)' if nf is not None else ' (no files.txt)') + (' in each beam' if len(res) > 1 else ''))
    else:
        say(f'  {hours:.3f} hours of data:')
        for r in res:
            say(f'    {r["beam"]}: {r["nchunks"]} chunks of {r["chunk_seconds"]:.3f} s' + (f' ({r["nfiles"]} files)' if r['nfiles'] is not None else ''))
    pads = {r['postpadding'] for r in res}
    if pads != {(0, 0)}:
        say('  postpadding: the RFI chain saw the samples after each chunk, and the last chunk of the files, which has'
            ' none, was not processed:')
        if len(pads) == 1:
            ((p, nw),) = pads
            say(f'    {p} samples; {nw} files not processed' + (' in each beam' if len(res) > 1 else ''))
        else:
            for r in res:
                say(f'    {r["beam"]}: {r["postpadding"][0]} samples; {r["postpadding"][1]} files not processed')


def _report_cost(say, res):
    cs = res[0]['chunk_seconds']
    if res[0]['code'] != 'pirate':
        say('', f'Cost (from the manifest): wall time, seconds per chunk and real-time factor (a chunk is {cs:.3f} s), peak RSS.')
        c = [r['cost'] for r in res]
        mean = lambda k: (np.mean([x[k] for x in c]) if all(x[k] is not None for x in c) else None)
        spch = mean('spch')
        say(f'  mean over beams: {_fmt(mean("wall"), ".1f")} s, {_fmt(spch, ".3f")} s per chunk'
            + (f' ({cs / spch:.1f}x real time)' if spch else '') + f', peak RSS {_fmt(mean("rss_gb"), ".2f")} GB;'
            f' all beams {sum(x["wall"] or 0.0 for x in c):.1f} s')
        for r in res:
            x = r['cost']
            say(f'    {r["beam"]}: {_fmt(x["wall"], ".1f")} s, {_fmt(x["spch"], ".3f")} s per chunk, peak RSS {_fmt(x["rss_gb"], ".2f")} GB')
        return
    say('', f'Cost (from the manifest), per beam: wall time of the prelude and of the data, and per chunk against the chunk\'s'
        f' {cs:.3f} s (real-time factor); the whole run; GPU memory and disk.')
    say(f'    {"beam":12s} {"prelude s":>9s} {"per chunk":>9s} {"data s":>7s} {"per chunk":>9s} {"x RT":>6s}'
        f' {"total s":>7s} {"GPU GB":>6s} {"disk GB":>7s}')

    def line(name, x):
        rt = (cs / x['data_spch']) if x['data_spch'] else None
        say(f'    {name:12s} {_fmt(x["prelude_wall"], "9.2f"):>9s} {_fmt(x["prelude_spch"], "9.4f"):>9s}'
            f' {_fmt(x["data_wall"], "7.2f"):>7s} {_fmt(x["data_spch"], "9.4f"):>9s} {_fmt(rt, "5.0f"):>5s}x'
            f' {_fmt(x["wall"], "7.2f"):>7s} {_fmt(x["gpu_gb"], "6.2f"):>6s} {_fmt(x["disk_gb"], "7.3f"):>7s}')

    c = [r['cost'] for r in res]
    keys = [k for k in c[0] if k != 'prelude_chunks']
    line('mean', {k: (float(np.mean([x[k] for x in c])) if all(x[k] is not None for x in c) else None) for k in keys})
    for r in res:
        line(r['beam'], r['cost'])
    say(f'    all beams: {sum(x["wall"] or 0.0 for x in c):.1f} s, {sum(x["disk_gb"] or 0.0 for x in c):.2f} GB')


def _report_frontend(say, res, verbose):
    say('', 'Front end: the percentage of mask samples that the RFI chain masks (rfimask.npy), per chunk: median and maximum'
        ' over chunks.')
    have = [r for r in res if r['frontend']['masked'] is not None]
    if not have:
        say('  no rfimask.npy (the run did not save the RFI chain\'s masks)')
    else:
        x = np.concatenate([r['frontend']['masked'] for r in have])
        say(f'  all beams: median {np.median(x):.3f}%, max {x.max():.3f}%' + (f' ({len(res) - len(have)} beam(s) without rfimask.npy)' if len(have) < len(res) else ''))
        for r in res:
            m = r['frontend']['masked']
            say(f'    {r["beam"]}: ' + ('no rfimask.npy' if m is None else f'median {np.median(m):.3f}%, max {m.max():.3f}% (chunk {int(np.argmax(m))})'))
    if res[0]['code'] != 'pirate':
        say('  The RFI chain\'s mask against the one saved in the files: not recorded by this code (01-reproduce-rfimask.py'
            ' compares them, reading the files).')
        return
    say('  The RFI chain\'s mask against the one saved in the files (the manifest): the chunks where they differ, and the mask'
        ' samples that differ; a prelude chunk is named by the data chunk it plays backwards.')

    def summary(xs):
        """(chunks that differ, samples, chunks with no saved mask, chunks) of a list of counts."""
        return (sum(1 for v in xs if v), sum(v for v in xs if v), sum(1 for v in xs if v is None), len(xs))

    tot = {}
    for r in res:
        for part in ('prelude', 'data'):
            xs = r['frontend']['saved'][part]
            if xs is not None:
                tot[part] = tuple(a + b for (a, b) in zip(tot.get(part, (0, 0, 0, 0)), summary(xs)))

    def text(part, s):
        return (f'{part}: {s[0]} of {s[3]} chunks, {s[1]} samples' + (f' ({s[2]} chunks with no saved mask to compare)' if s[2] else ''))

    say('  all beams: ' + '; '.join(text(part, tot[part]) if part in tot else f'{part}: none' for part in ('prelude', 'data')))
    for r in res:
        parts = []
        for part in ('prelude', 'data'):
            xs = r['frontend']['saved'][part]
            if xs is None:
                parts.append(f'no {part}')
                continue
            parts.append(text(part, summary(xs)))
            if verbose:
                n = len(xs)
                chunks = sorted((n - 1 - j) if (part == 'prelude') else j for (j, v) in enumerate(xs) if v)
                parts[-1] += f' [{", ".join(str(b) for b in chunks)}]'
        say(f'    {r["beam"]}: ' + '; '.join(parts))
    _report_fits(say, res)
    if res[0]['frontend']['noise'] is not None:
        say('  Noise variance (v_nout.npy), at the end of each chunk: the percentage of channels without an estimate (V = 0), median and'
            ' maximum over chunks; and N_out, the mean over channels, relative to its median over the chunks:')
        for r in res:
            x = r['frontend']['noise']
            q = np.percentile(x['n_out'], [0, 5, 95, 100])
            say(f'    {r["beam"]}: no estimate {np.median(x["no_estimate"]):.2f}%, {x["no_estimate"].max():.2f}%; N_out from {q[0]:.3f} to'
                f' {q[3]:.3f} (5th and 95th percentile {q[1]:.3f}, {q[2]:.3f})')


# What two classes, which only older runs have, did after a failed fit.
_OLD_FAILURES = {'GpuJointDetrender': 'the result of the failed fit was used', 'WeightedJointDetrender': 'the output is 0, but the RFI mask is unchanged'}


def _report_fits(say, res):
    """The part of the front end about the spline fits (ChimeRunReader.fits())."""
    say('  Spline fits: chunks in which a fit has failed (the chunk then counts as masked, unless the line says otherwise), and in which the solver has not converged; and'
        ' the channels below the lower limit of the variance, mean per chunk.')
    for r in res:
        fits = r['frontend']['fits']
        if not fits:
            say(f'    {r["beam"]}: ' + ('not recorded' if (fits is None) else 'none'))
        for x in fits or []:
            (bad, flagged) = (x['failed_chunks'], x['flagged_chunks'])
            name = x['class_name'] + (f' ({x["nfreq"]} channels)' if ('nfreq' in x) else '')
            bad_text = ranges_text(bad) + (f'; {_OLD_FAILURES[x["class_name"]]}' if (x['class_name'] in _OLD_FAILURES) else '')
            say(f'    {r["beam"]}: {name}: failed in {len(bad)}' + (f' ({bad_text})' if bad else '')
                + f', not converged in {len(flagged)}' + (f' ({ranges_text(flagged)})' if flagged else '') + f' of {r["nchunks"]} chunks'
                + f' (prelude: {x["prelude_failed"]}, {x["prelude_flagged"]})'
                + (f'; {np.mean(x["floored_channels"]):.1f} channels' if x['floored_channels'] else ''))


def _report_startup(say, res, G, verbose):
    cs = res[0]['chunk_seconds']
    say('', f'Startup: per DM bin (8 per DM range), the first chunk in which the run is live at the grid rows\' DMs, in seconds'
        f' (chunk c starts at c x {cs:.3f} s): median [min, max] over the rows of the bin and the beams. "Fully live": every'
        ' trial the run has at the DM; "any trial": some trial.')
    say(f'    {"DM bin":>15s} {"fully live (s)":>24s} {"any trial (s)":>24s}  never (fully, any)')
    for (r0, r1, d) in startup_bins(res, G):
        (xf, xa) = (d['full'], d['any'])
        say(f'    {r0 * G.dm_cell:7.0f}-{r1 * G.dm_cell:7.0f} {med_range(xf[np.isfinite(xf)]):>24s}'
            f' {med_range(xa[np.isfinite(xa)]):>24s}  {int(np.isnan(xf).sum())}, {int(np.isnan(xa).sum())}')
    say('  per beam, in seconds, median [min, max] over the rows of the common DM range (fully live; any trial):')
    for r in res:
        txt = []
        for key in ('full', 'any'):
            x = r['startup'][key]
            txt.append(med_range(x[x < r['nchunks']], r['chunk_seconds']))
        say(f'    {r["beam"]}: {txt[0]}; {txt[1]}')

    if res[0]['estimator'] is None:
        return
    say('  The running estimator, per tree and estimator DM bin: the chunk of the bin\'s first prediction as the config gives it'
        ' ("pred"), and in seconds, median [min, max] over beams, its first prediction seen in vhat and its first estimate'
        ' (every Omega of the bin > 0).')
    for itree in range(len(res[0]['estimator'])):
        e0 = res[0]['estimator'][itree]
        say(f'    tree {itree}:  {"DM bin":>17s} {"pred":>5s} {"first prediction (s)":>24s} {"first estimate (s)":>24s}')
        for b in range(len(e0['c_pred'])):
            fp = np.array([r['estimator'][itree]['first_pred'][b] for r in res])
            fe = np.array([r['estimator'][itree]['first_est'][b] for r in res])
            nc = np.array([r['nchunks'] for r in res])
            say(f'            {e0["dm_edges"][b]:8.1f}-{e0["dm_edges"][b + 1]:8.1f} {int(e0["c_pred"][b]):5d}'
                f' {med_range(fp[fp < nc], cs):>24s} {med_range(fe[fe < nc], cs):>24s}'
                + (f'  never: {int((fe >= nc).sum())} beam(s)' if (fe >= nc).any() else ''))
        if verbose:
            for r in res:
                e = r['estimator'][itree]
                say(f'      {r["beam"]}: first estimate per bin (chunks) {e["first_est"].tolist()}')


def _report_norm(say, res, verbose):
    if res[0]['norm'] is None:
        say('', 'Normalization: not recorded.')
        return
    say('', 'Normalization: nmsq, the variance of the SNR (1 = normalized on noise). Counted from the first chunk on in which the outputs'
        ' are steady (with bonsai\'s estimator, also from the first live chunk on), and only where there is a weight. Mean of nmsq - 1 over'
        ' beams, chunks, profiles and subbands, each output counting once; and the lowest and highest of the means per subband and profile:')
    for (itree, t0) in enumerate(res[0]['norm']):
        s0 = t0['summary']
        (sums, counts) = (sum(r['norm'][itree]['summary'][k] for r in res) for k in ('sums', 'counts'))
        for k in range(len(s0['dm_edges']) - 1):
            (x, n) = (sums[k], counts[k])                                    # (N, P)
            head = f'    tree {itree}  DM {s0["dm_edges"][k]:7.1f}-{s0["dm_edges"][k + 1]:7.1f}: '
            if not n.any():
                say(head + '--')
                continue
            w = s0['nrows'][:, None]
            means = x[n > 0] / n[n > 0]
            say(head + f'{100 * ((w * x).sum() / (w * n).sum() - 1):+6.2f}%  ({100 * (means.min() - 1):+.1f}% to {100 * (means.max() - 1):+.1f}%)')

    nsub = sum(t['N'] for t in res[0]['norm'])
    if (nsub <= MAX_NORM_SUBBANDS) or verbose:
        _report_norm_table(say, res, verbose)
    else:
        say(f'  (The table per subband, for {nsub} subbands in all trees, is only printed with -v.)')
    if res[0]['estimator'] is not None:
        _report_omega(say, res)


def _report_norm_table(say, res, verbose):
    """nmsq per tree, subband, DM bin and profile."""
    say('  nmsq, the variance of the SNR per weight element (1 = normalized on noise), per tree, DM bin'
        f' ({NORM_DM_BINS} per tree), subband and profile: the median' + (' [10th, 90th percentile]' if verbose else '')
        + ' over beams, chunks and weight cells.')
    for (itree, t0) in enumerate(res[0]['norm']):
        (N, P) = (t0['N'], t0['P'])
        say(f'  tree {itree} ({t0["dm_edges"][0]:.0f}-{t0["dm_edges"][-1]:.0f}), profiles in columns:')
        for n in range(N):
            (flo, fhi) = t0['bands'][n]
            say(f'    subband {n} ({flo:.0f}-{fhi:.0f} MHz):')
            for b in range(NORM_DM_BINS):
                cells = []
                for p in range(P):
                    x = np.concatenate([r['norm'][itree]['vals'][(b, n, p)] for r in res]).astype(np.float64)
                    if x.size == 0:
                        cells.append('    --         ' if verbose else '   -- ')
                    elif verbose:
                        cells.append(f'{np.median(x):.3f} [{np.percentile(x, 10):.3f},{np.percentile(x, 90):.3f}]')
                    else:
                        cells.append(f'{np.median(x):6.3f}')
                say(f'      DM {t0["dm_edges"][b]:7.1f}-{t0["dm_edges"][b + 1]:7.1f}: ' + ' '.join(cells))


def _report_omega(say, res):
    """The bin weights of bonsai's running estimator."""
    say('  The running estimator\'s bin weights Omega: their scatter over the chunks after the bin\'s first estimate (std / mean,'
        ' median over beams, DM bins and subbands), per profile; and the (chunk, weight element) where'
        ' ChimeTreeAdapter.weights() set a negative extrapolation to 0, of those with a weight.')
    for itree in range(len(res[0]['estimator'])):
        sc = np.stack([r['estimator'][itree]['scatter'] for r in res])          # (nbeams, nbins, N, P)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)                     # a profile with no estimate
            med = np.nanmedian(sc, axis=(0, 1, 2))
        (nclip, nlive) = (sum(r['estimator'][itree]['nclip'] for r in res), sum(r['estimator'][itree]['nlive'] for r in res))
        say(f'    tree {itree}: Omega scatter ' + ' '.join(f'{v:.3f}' for v in med) + f'; set to 0: {nclip} of {nlive}')


def _report_tmask(say, res, G, run0):
    say('', 'Trigger mask: the run\'s own trigger_mask_percentage() (mean over beams), and on the grid, per DM range, the'
        ' percentage of (tree, grid row, trial, chunk) where the trial produces no triggers, each trial counted from its own'
        ' first live chunk at the row on.')
    txt = tmask_own_text([r['tmask_own'] for r in res])
    tm = sum(r['tmask_grid'] for r in res)
    say(f'  {run0.code}: own {txt}; on the grid {tmask_grid_text(G, tm)}')
    for r in res:
        say(f'    {r["beam"]}: ' + tmask_beam_text(r['tmask_own'], r['tmask_grid']))


def _report_triggers(say, res, G, thresholds, verbose):
    say('', 'Triggers: events (connected groups of grid cells at or above the threshold) per hour of live data at their DM:'
        ' the hours in which some trial is live at a grid row, the mean over the rows of a DM range; an event is counted in'
        ' the DM range of its maximum. Events per hour (and counts).')
    rates = event_rates(res, G, thresholds)
    say(f'    {"DM range":>12s} {"live hours":>10s} ' + ' '.join(f'{">= " + format(th, "g"):>18s}' for th in thresholds))
    for k in list(range(len(G.ranges))) + [None]:
        say(f'    {"all" if k is None else G.range_text(k):>12s} {rates[(k, thresholds[0])][1]:10.3f} '
            + ' '.join(f'{_rate_text(*rates[(k, th)]):>18s}' for th in thresholds))
    say('  per beam, over every DM range: events per hour (and counts) at ' + ', '.join(f'{th:g}' for th in thresholds) + ':')
    for r in res:
        rr = event_rates([r], G, thresholds)
        say(f'    {r["beam"]}: ' + ', '.join(_rate_text(*rr[(None, th)]) for th in thresholds))
    if verbose:
        for th in thresholds:
            top = sorted([(r['beam'], x) for r in res for x in r['events']['top'][th]], key=lambda bx: -bx[1]['snr'])[:NTOP]
            say(f'  The {len(top)} largest events at {th:g} (SNR, grid cells, the grid cell\'s DM and time | the winner):')
            for (beam, x) in top:
                say(f'    {beam} SNR {x["snr"]:6.2f} ({x["ncells"]} cells) DM {x["dm"]:7.1f} t {x["time"]:7.2f} | {x["text"]}')
    say('  The global maximum on the grid (SNR, the grid cell\'s DM and time in seconds | the winner, decoded):')
    best = max(res, key=lambda r: r['gmax']['snr'])
    say(f'    all beams: {best["beam"]}, SNR {best["gmax"]["snr"]:.2f}')
    for r in res:
        g = r['gmax']
        say(f'    {r["beam"]}: SNR {g["snr"]:6.2f} DM {g["dm"]:7.1f} t {g["time"]:7.2f} | {g["text"]}')


def _rate_text(n, hours):
    """'rate (count)' for n events in 'hours' of live data."""
    return f'{n / hours:.2f} ({n})' if (hours > 0) else f'- ({n})'


def _report_pulsar(say, res, pulsar, verbose):
    (dm, period) = pulsar
    say('', f'Pulsar at DM {dm:g}, period {period:g} s: the largest live trigger within {PULSAR_DM_WINDOW:g} DM, per time cell of'
        f' the run\'s finest tree resolution; pulses are its maxima above {PULSAR_MIN_SNR:g}, at most one per half period.'
        f' The decoded DM is the winning trigger\'s.')

    def line(ps):
        snr = [x for p in ps for x in p['snrs']]
        dms = [x for p in ps for x in p['dms']]
        if not snr:
            return 'no pulses'
        k = int(np.argmax(snr))
        t = [x for p in ps for x in p['times']]
        return (f'{len(snr)} pulses, brightest {snr[k]:.2f} (t {t[k]:.2f} s), median SNR {np.median(snr):.2f},'
                f' median decoded DM minus {dm:g}: {np.median(np.array(dms) - dm):+.3f}')

    say(f'  all beams: {line([r["pulsar"] for r in res])}')
    for r in res:
        say(f'    {r["beam"]}: {line([r["pulsar"]])}')
        if verbose:
            p = r['pulsar']
            for (t, s, d) in zip(p['times'], p['snrs'], p['dms']):
                say(f'      t {t:8.3f} SNR {s:6.2f} DM {d:.2f}')
