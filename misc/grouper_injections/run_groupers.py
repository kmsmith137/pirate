"""Replays saved cells (from inject.py) through the groupers of common.ROWS, and saves their
events.

Usage: python run_groupers.py DIR [-g GPU] [--rows PATTERN] [--streams A,B,...] [--taus 8,10]

For each stream, row and threshold tau, writes two files to DIR/events. NAME is the row's name made
safe for a filename (e.g. 'fixed(16,2)' -> 'fixed_16_2').

  - NAME_tauT_STREAM.asdf: the events of every grouper call, in call order (one call per chunk of
    data, then the flush calls), as one FrbEventList (FrbEventList.write_asdf()).

  - NAME_tauT_STREAM.yml, a few facts about the run: the row's name ('row'), 'stream', 'cells_file'
    (which has the dedispersion config and the X-engine metadata), the 'grouper' block, the number
    of data calls ('ndata_calls'), 'flush_nchunks', for the GPU bowtie 'events_dropped' (the events
    that its per-chunk cap max_events_per_beam dropped, GpuBowtieGrouper.get_num_events_dropped()),
    the code version ('provenance'), and the time of the flush ('flush_time_s') and of each data
    call ('call_times_s').

PATTERN is a comma-separated list of shell-style patterns matched against row names (e.g.
'fixed*,two_stage'). The defaults are every row, every stream, and tau = 8 and 10.

Every grouper is built by pirate_frb.make_grouper() from its row's 'grouper:' block (importing
footprint_grouper registers the type 'footprint'). The replay drives each grouper as
pirate_frb.run_offline_grouper.run_segment() does: one call
per chunk (process_batch(), then get_events()), then flush(). Each chunk's maps are rebuilt on
the GPU from the cells: the S/N and token of each saved cell, and S/N 0 and token 0 elsewhere.
This is exact for every grouper here at tau >= tau_save: their events depend only on cells at or
above the threshold, and token 0 (Dcore 0) is never a candidate. The plan and the X-engine
metadata come from the cells file, so cells from any run replay with their own config.
"""

import argparse
import fnmatch
import os
import re
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import footprint_grouper   # noqa: F401  (registers the grouper type 'footprint')


def file_stem(name):
    """A row name made safe for a filename: 'fixed(16,2)' -> 'fixed_16_2'."""
    return re.sub(r'_+', '_', re.sub(r'[^A-Za-z0-9.]', '_', name)).strip('_')


def events_path(dirname, row_name, tau, stream):
    """The name of an event file. (Its yaml file has the same name, with '.yml' instead of '.asdf'.)"""
    return os.path.join(dirname, 'events', f'{file_stem(row_name)}_tau{tau:g}_{stream}.asdf')


def info_path(events_filename):
    """The name of the yaml file that belongs to an event file."""
    return os.path.splitext(events_filename)[0] + '.yml'


def run_stream(cells_file, rows, taus, out_dir, gpu, log=print):
    """Replays one cells file through every (row, tau), on GPU 'gpu' (which must be the current
    cupy device), and writes the two files of each (row, tau) to out_dir/events/. Returns a dict
    (row name, tau) -> (events, info): an FrbEventList and a dict, as written."""

    import cupy as cp
    from pirate_frb import FrbEventList, FrbSnrMap, make_grouper
    from pirate_frb.core import BumpAllocator, XEngineMetadata
    from pirate_frb.provenance import file_provenance

    (cells, truth, meta) = common.load_cells(cells_file)
    stream = meta['name']
    nchunks = int(meta['nchunks'])
    xmd = XEngineMetadata.from_yaml_string(meta['xmd_yaml'])
    plan = common.make_plan(meta['config_yaml'], xmd)
    dtype = np.dtype(plan.config.dtype)
    shapes = [(1, int(t.ndm_out), int(t.nt_out)) for t in plan.trees]
    for tau in taus:
        if tau < meta['tau_save']:
            raise ValueError(f'{cells_file}: tau = {tau} is below the cells\' tau_save {meta["tau_save"]}, so the'
                             f' rebuilt maps would not be exact')

    # Every grouper first (which checks every config), then the GPU work.
    jobs = []
    for row in rows:
        for tau in taus:
            g = make_grouper(row.grouper_config(tau), plan, gpu, 0, xmd)
            g.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost', -1))
            jobs.append(dict(row=row, tau=tau, grouper=g, lists=[], times=[],
                             zeroed=cp.zeros(g.zeroed_scratch_nelts, dtype=cp.uint64)))

    # The cells, sorted by chunk, on the GPU.
    order = np.lexsort((cells['tree'], cells['chunk']))
    bounds = np.searchsorted(cells['chunk'][order], np.arange(nchunks + 1))
    g_tree = cp.asarray(cells['tree'][order].astype(np.int64))
    g_row = cp.asarray(cells['row'][order].astype(np.int64))
    g_col = cp.asarray(cells['col'][order].astype(np.int64))
    g_snr = cp.asarray(cells['snr'][order].astype(dtype))
    g_tok = cp.asarray(cells['token'][order].astype(np.uint32))

    snr_maps = [cp.zeros(s, dtype=dtype) for s in shapes]
    tok_maps = [cp.zeros(s, dtype=cp.uint32) for s in shapes]
    stream_ = cp.cuda.Stream(non_blocking=True)

    # Wait for the copies to the GPU, and for the arrays that are set to zero. They are on the default stream, and
    # a non-blocking stream doesn't wait for it.
    cp.cuda.Device().synchronize()
    t0 = time.time()

    # The finally: every grouper's GPU work must finish before it is dropped.
    try:
        with stream_:
            for ich in range(nchunks):
                (a, b) = (bounds[ich], bounds[ich + 1])
                for t in range(len(shapes)):
                    snr_maps[t].fill(0)
                    tok_maps[t].fill(0)
                    if b > a:
                        sel = cp.nonzero(g_tree[a:b] == t)[0] + a
                        snr_maps[t][0, g_row[sel], g_col[sel]] = g_snr[sel]
                        tok_maps[t][0, g_row[sel], g_col[sel]] = g_tok[sel]

                # get_events() right after each process_batch() serializes the work, so the maps
                # can be reused by the next grouper and the next chunk.
                batch = FrbSnrMap.from_arrays(snr_maps, tok_maps, ich, ich, 0)
                for job in jobs:
                    ta = time.perf_counter()
                    job['grouper'].process_batch(batch, job['zeroed'], stream_)
                    job['lists'].append(job['grouper'].get_events())
                    job['times'].append(time.perf_counter() - ta)

                if (ich % 200 == 0) or (ich == nchunks - 1):
                    log(f'[{stream}] chunk {ich}/{nchunks}, {time.time() - t0:.1f} s')

            # flush() zeroes the scratch batch, and ignores its chunk and beam.
            scratch = FrbSnrMap.from_arrays([cp.empty(s, dtype=dtype) for s in shapes],
                                            [cp.empty(s, dtype=cp.uint32) for s in shapes], 0, 0, 0)
            for job in jobs:
                ta = time.perf_counter()
                job['grouper'].flush(scratch, job['zeroed'], stream_)
                while (ev := job['grouper'].get_events()) is not None:
                    job['lists'].append(ev)
                job['flush_time'] = time.perf_counter() - ta
    finally:
        stream_.synchronize()

    ret = {}
    for job in jobs:
        (row, tau, g) = (job['row'], job['tau'], job['grouper'])
        events = FrbEventList.concatenate(job['lists'], drop_coverage=True)
        info = dict(row=row.name, stream=stream, cells_file=os.path.abspath(cells_file),
                    grouper=yaml.safe_load(row.grouper_config(tau).to_yaml_string()),
                    ndata_calls=nchunks, flush_nchunks=int(g.flush_nchunks))
        if row.type == 'bowtie':
            info['events_dropped'] = int(g.get_num_events_dropped())
        info['provenance'] = file_provenance()
        info['flush_time_s'] = round(job['flush_time'], 6)
        info['call_times_s'] = [round(x, 6) for x in job['times']]

        path = events_path(out_dir, row.name, tau, stream)
        events.write_asdf(path)
        with open(info_path(path), 'w') as f:
            yaml.safe_dump(info, f, sort_keys=False, default_flow_style=None, width=120)

        ret[(row.name, tau)] = (events, info)
        drops = f", {info['events_dropped']} dropped by the event cap" if (row.type == 'bowtie') else ''
        log(f'[{stream}] {row.name} tau={tau:g}: {events.size} events{drops}, {sum(job["times"]):.1f} s in calls -> {path}')

    return ret


def main():
    ap = argparse.ArgumentParser(description='Replay cells through the groupers, and save their events (see README.md).')
    ap.add_argument('dir', help='the data directory (cells_STREAM.npz in, events/ out)')
    ap.add_argument('-g', '--gpu', type=int, default=0, help='GPU (default 0)')
    ap.add_argument('--rows', default='*', help="comma-separated row-name patterns (default '*': every row)")
    ap.add_argument('--streams', default=','.join(common.STREAMS), help='comma-separated streams (default: all six)')
    ap.add_argument('--taus', default='8,10', help='comma-separated thresholds (default 8,10)')
    args = ap.parse_args()

    pats = args.rows.split(',')
    rows = [r for r in common.ROWS if any(fnmatch.fnmatchcase(r.name, p) for p in pats)]
    streams = args.streams.split(',')
    taus = [float(x) for x in args.taus.split(',')]
    if not rows:
        raise SystemExit(f'run_groupers.py: no row matches {args.rows!r} (rows: {", ".join(r.name for r in common.ROWS)})')
    for s in streams:
        if s not in common.STREAMS:
            raise SystemExit(f'run_groupers.py: unknown stream {s!r} (streams: {", ".join(common.STREAMS)})')

    import cupy as cp
    cp.cuda.Device(args.gpu).use()
    os.makedirs(os.path.join(args.dir, 'events'), exist_ok=True)

    t0 = time.time()
    for s in streams:
        run_stream(common.cells_path(args.dir, s), rows, taus, args.dir, args.gpu, log=lambda x: print(x, flush=True))
    print(f'run_groupers.py: done in {time.time() - t0:.1f} s', flush=True)


if __name__ == '__main__':
    main()
