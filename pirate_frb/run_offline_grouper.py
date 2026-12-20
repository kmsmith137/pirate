"""
Replays saved S/N maps (snrmap files) through a grouper, and prints what it reports.

'run offline_dedisperser --snrmap-dir' and the CHIME runs save each beam's S/N maps (the
coarse_snr and argmax_token arrays of every tree and chunk) in snrmap files (pirate_frb.SnrMapFile).
This module runs a grouper on them, as the live server (or a grouper process) would have run it,
and prints what the grouper would have sent to the sifter: per chunk, the largest coarse_snr_max
over beams and the events. The grouper is the one that the files' config names (its 'grouper:'
block), or the one in a yaml file given with -c (any file with a 'grouper:' block, e.g.
configs/grouper/toy.yml): any grouper type, built with make_grouper().

What a "chunk" means in the output, and why events appear late:

  - A grouper may decide a cell (tree, DM row, time column) only after later data has arrived.
    The bowtie (GpuBowtieGrouper) waits until all of the cell's neighbours have arrived, i.e. a
    few chunks after the cell's own chunk: its "lag" (R + W columns, more near DM seams; see
    GpuBowtieGrouper.hpp). The two-stage grouper (TwoStageGrouper) reports a chunk's events one
    chunk late. The toy (ToyGrouper) decides each chunk as it arrives. So the grouper call for
    chunk C can report events, and coarse_snr_max, for cells a few chunks before C. An event's
    fpga timestamp gives its arrival time.

  - The output is organized by call chunk: chunk C's line summarizes every beam's call for
    chunk C, which is what the sifter would receive in chunk C's message.

  - After each beam's last chunk of data, the grouper is flushed: flush_nchunks more calls (0 for
    the toy), on zeros, decide the remaining cells. They are reported as the chunks after the
    data, marked "(flush)" with -v. The live server never flushes; it would report those cells in
    its next chunks. A gap in a beam's chunks is handled the same way: flush, then a new grouper.

  - coarse_snr_max is a beam's largest S/N, as the grouper reports it to the sifter (the bowtie:
    over the cells that one call decided). The sifter's proto calls it coarsegrain_snr.

Run via: python -m pirate_frb run offline_grouper PATH [PATH ...] [-c YAML] [--snr-threshold X]
         [-v] [-g GPU]
"""

import collections
import datetime
import fnmatch
import os

from .utils import atomic_print


_TIMING_KEYS = ('seq_per_frb_time_sample', 'dt_ns_per_seq', 'unix_ns_at_seq_0')


class Segment:
    """One beam's run of abutting snrmap files: one grouper (and one flush) processes them.

    Attributes (read-only):

    - ``files`` (list of SnrMapFile) -- in chunk order; each starts where the previous one ends.
    - ``beam_id`` (int) -- the beam's X-engine beam id.
    - ``ichunk_first`` (int) -- the absolute index of the first chunk.
    - ``nchunks`` (int) -- the number of chunks of data.
    - ``xmd`` (XEngineMetadata) -- the metadata that the grouper converts events with.
    """

    def __init__(self, files, xmd):
        self.files = files
        self.beam_id = files[0].beam_id
        self.ichunk_first = files[0].ichunk_first
        self.nchunks = sum(f.nchunks for f in files)
        self.xmd = xmd


def find_snrmap_files(paths):
    """The snrmap files named by 'paths', sorted. A file is used as given; a directory
    contributes every 'snrmap*.asdf' beneath it, recursively. Raises FileNotFoundError for a
    missing path, and ValueError if no files are found."""

    ret = set()
    for p in paths:
        if os.path.isdir(p):
            for (dirpath, dirnames, filenames) in os.walk(p):
                dirnames.sort()
                for name in fnmatch.filter(filenames, 'snrmap*.asdf'):
                    ret.add(os.path.realpath(os.path.join(dirpath, name)))
        elif os.path.exists(p):
            ret.add(os.path.realpath(p))
        else:
            raise FileNotFoundError(f'offline_grouper: {p!r} does not exist')

    if not ret:
        raise ValueError(f'offline_grouper: no snrmap files (snrmap*.asdf) found in {list(paths)}')
    return sorted(ret)


def make_plan(config):
    """The minimal plan that the replay's groupers use: 'config' with one beam per GPU and per
    batch. Checks the config, and its grouper against the plan (GrouperConfig.validate())."""

    from . import DedispersionPlan

    config = config.clone()
    config.beams_per_gpu = 1
    config.beams_per_batch = 1
    config.num_active_batches = 1
    config.validate()
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    plan.config.grouper.validate(plan)
    return plan


def _check_stored_xmd(f):
    """Parses and checks a file's stored X-engine metadata (CHORD files from offline_dedisperser:
    the first frame's metadata, projected to the one beam). Returns it, or None if there is none."""

    from .core import XEngineMetadata

    if f.xengine_metadata_yaml is None:
        return None

    xmd = XEngineMetadata.from_yaml_string(f.xengine_metadata_yaml)
    if list(xmd.beam_ids) != [f.beam_id]:
        raise ValueError(f'offline_grouper: {f.filename}: the stored xengine_metadata has beam_ids'
                         f' {list(xmd.beam_ids)}, expected [{f.beam_id}] (the file\'s beam_id)')
    for k in _TIMING_KEYS:
        if getattr(xmd, k) != f.timing[k]:
            raise ValueError(f'offline_grouper: {f.filename}: the stored xengine_metadata has {k}={getattr(xmd, k)},'
                             f' but the file\'s timing has {k}={f.timing[k]}')
    return xmd


def _synthesize_xmd(f, config):
    """X-engine metadata for a file with none stored (CHIME runs): only what the grouper reads
    (the beam id and the timing), plus the format version and the config's frequency zones. It
    holds no beam positions, telescope geometry or noise variance, so it would fail
    XEngineMetadata.validate(); it is never written anywhere."""

    from .core import XEngineMetadata

    xmd = XEngineMetadata()
    xmd.version = 2    # the format version that XEngineMetadata.validate() accepts
    xmd.zone_nfreq = list(config.zone_nfreq)
    xmd.zone_freq_edges = list(config.zone_freq_edges)
    xmd.beam_ids = [f.beam_id]
    for k in _TIMING_KEYS:
        setattr(xmd, k, f.timing[k])
    return xmd


def open_inputs(paths, grouper_config=None, snr_threshold=None):
    """Opens and checks the snrmap files named by 'paths' (see find_snrmap_files()), and the
    grouper, before any GPU work.

    The grouper is 'grouper_config' (a GrouperConfig), or if None, the files' own (their
    config's 'grouper:' block). If 'snr_threshold' is not None, it replaces the grouper's
    threshold. Every file must have the same config (ignoring their grouper blocks if
    'grouper_config' is given) and the same timing, and two files of one beam must not overlap
    in chunks. Each error raises ValueError, naming the files; so does a missing grouper.

    Returns (segments, plan, config): the segments (see Segment), sorted by beam id and then
    chunk; the plan for the groupers (see make_plan()), whose config's grouper is the one to
    run; and the files' config, with that grouper.
    """

    from .GrouperConfig import GrouperConfig
    from .SnrMapFile import SnrMapFile

    files = [SnrMapFile(fn) for fn in find_snrmap_files(paths)]
    f0 = files[0]

    if grouper_config is not None:
        gc = grouper_config.clone()
    elif f0.config.has_grouper():
        gc = f0.config.grouper.clone()
    else:
        raise ValueError(f"offline_grouper: the snrmap files' config has no grouper ('grouper:' block). Name one"
                         f" with -c YAML: any yaml file with a 'grouper:' block, e.g. configs/grouper/bowtie.yml"
                         f" (see configs/grouper/*.yml)")

    if snr_threshold is not None:
        gc.snr_threshold = float(snr_threshold)

    def config_key(c):
        # The files' configs must agree. With grouper_config, their grouper blocks are ignored.
        c = c.clone()
        if grouper_config is not None:
            c.grouper = GrouperConfig()
        return c.to_yaml_string()

    config_yaml = config_key(f0.config)
    for f in files[1:]:
        if config_key(f.config) != config_yaml:
            what = ' (ignoring their grouper blocks)' if (grouper_config is not None) else ''
            raise ValueError(f'offline_grouper: {f0.filename} and {f.filename} have different dedispersion'
                             f' configs{what}')
        if f.timing != f0.timing:
            raise ValueError(f'offline_grouper: {f0.filename} and {f.filename} have different timing'
                             f' ({f0.timing} and {f.timing})')

    # The trees don't depend on the beam counts that make_plan() changes, but check anyway.
    config = f0.config.clone()
    config.grouper = gc
    plan = make_plan(config)
    shapes = [(t.ndm_out, t.nt_out) for t in plan.trees]
    for f in files:
        if [(t.ndm_out, t.nt_out) for t in f.plan.trees] != shapes:
            raise ValueError(f"offline_grouper: {f.filename}: the file's tree shapes differ from the grouper plan's")

    by_beam = collections.defaultdict(list)
    for f in files:
        by_beam[f.beam_id].append(f)

    segments = []
    for beam_id in sorted(by_beam):
        bfiles = sorted(by_beam[beam_id], key=lambda f: f.ichunk_first)
        runs = [[bfiles[0]]]
        for (prev, f) in zip(bfiles[:-1], bfiles[1:]):
            prev_end = prev.ichunk_first + prev.nchunks
            if f.ichunk_first < prev_end:
                raise ValueError(f'offline_grouper: {prev.filename} (chunks {prev.ichunk_first}..{prev_end - 1}) and'
                                 f' {f.filename} (chunks {f.ichunk_first}..{f.ichunk_first + f.nchunks - 1})'
                                 f' overlap (beam {beam_id})')
            if f.ichunk_first == prev_end:
                runs[-1].append(f)     # abutting: same segment
            else:
                runs.append([f])       # gap: new segment

        for run in runs:
            xmds = [_check_stored_xmd(f) for f in run]
            xmd = xmds[0] if (xmds[0] is not None) else _synthesize_xmd(run[0], config)
            segments.append(Segment(run, xmd))

    return segments, plan, config


def run_segment(segment, plan):
    """Runs one segment through a new grouper on the current CUDA device, chunk by chunk, then
    flushes it. The grouper is the plan's (plan.config.grouper), built with make_grouper().

    Returns a list of FrbEventLists, one per grouper call, in call order: segment.nchunks data
    calls, then flush_nchunks flush calls. Each list has coverage: its 'ichunk' is the call's
    absolute chunk.
    """

    import cupy as cp
    import numpy as np
    from .core import BumpAllocator, FrbSnrMap
    from .make_grouper import make_grouper

    dtype = np.dtype(plan.config.dtype)
    shapes = [(1, t.ndm_out, t.nt_out) for t in plan.trees]
    first = segment.ichunk_first

    grouper = make_grouper(plan.config.grouper, plan, cp.cuda.runtime.getDevice(), first, segment.xmd)
    grouper.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost', -1))
    stream = cp.cuda.Stream(non_blocking=True)
    lists = []

    # The finally: the grouper's GPU work must finish before it is dropped (on a normal exit,
    # get_events() has already waited for it).
    try:
        with stream:
            zeroed_scratch = cp.zeros(grouper.zeroed_scratch_nelts, dtype=cp.uint64)

            # Calling get_events() right after each process_batch() serializes the work (offline,
            # speed is not the point), and guarantees that the grouper has finished reading the
            # uploaded arrays before the next chunk's are made.
            k = 0
            for f in segment.files:
                for c in range(f.nchunks):
                    coarse_snr = [cp.asarray(f.coarse_snr(itree)[c:c+1]) for itree in range(plan.ntrees)]
                    argmax_token = [cp.asarray(f.argmax_token(itree)[c:c+1]) for itree in range(plan.ntrees)]
                    batch = FrbSnrMap.from_arrays(coarse_snr, argmax_token, k, first + k, 0)
                    grouper.process_batch(batch, zeroed_scratch, stream)
                    lists.append(grouper.get_events())
                    k += 1

            # flush() zeroes the scratch batch, and ignores its chunk and beam.
            scratch_batch = FrbSnrMap.from_arrays([cp.empty(s, dtype=dtype) for s in shapes],
                                                  [cp.empty(s, dtype=cp.uint32) for s in shapes], 0, first, 0)
            grouper.flush(scratch_batch, zeroed_scratch, stream)
            while (events := grouper.get_events()) is not None:
                lists.append(events)
    finally:
        stream.synchronize()

    return lists


def coarse_snr_max(events):
    """The coarse_snr_max of a one-beam FrbEventList (a float), or None if it has none (e.g. the
    first call of the two-stage grouper, which reports one chunk late)."""
    return float(events.coarse_snr_max[0]) if (events.coarse_snr_max.size > 0) else None


def _fmt_cg(x):
    return ' none' if (x is None) else f'{x:5.2f}'


def _plural(n, noun):
    return f'{n} {noun}' + ('' if (n == 1) else 's')


def _utc(fpga, timing):
    """The UTC time (str, ms precision) of FPGA count 'fpga'."""
    ns = timing['unix_ns_at_seq_0'] + int(fpga) * timing['dt_ns_per_seq']
    (s, ns) = divmod(ns, 10**9)
    t = datetime.datetime.fromtimestamp(s, tz=datetime.timezone.utc)
    return t.strftime('%Y-%m-%dT%H:%M:%S') + f'.{ns // 10**6:03d}'


def _event_line(events, i, timing):
    return (f'snr {events.snrs[i]:5.2f}  dm {events.dms[i]:.2f}  width {events.widths_ms[i]:.2f} ms'
            f'  tree {events.tree_indices[i]}  band {events.subband_freqs_lo_MHz[i]:.1f}-{events.subband_freqs_hi_MHz[i]:.1f} MHz'
            f'  fpga {events.fpga_timestamps[i]}  utc {_utc(events.fpga_timestamps[i], timing)}')


def grouper_description(gc, source, threshold_flagged):
    """The grouper part of the header line: the type, every param, and where each came from
    ('source', e.g. 'the files'; the threshold may come from --snr-threshold instead)."""

    items = [f'snr_threshold {gc.snr_threshold}' + (' (from --snr-threshold)' if threshold_flagged else '')]
    items += [f'{k} {v}' for (k, v) in gc.params.items()]
    where = f'from {source}, except snr_threshold' if threshold_flagged else f'from {source}'
    return f"type {gc.type}, {', '.join(items)} ({where})"


def run_offline_grouper(paths, config_file=None, snr_threshold=None, verbose=False):
    """Replays snrmap files through a grouper, on the current CUDA device, and prints per chunk
    what it reports (see the module docstring).

    Parameters
    ----------
    paths : list of str
        snrmap files, and directories searched recursively for 'snrmap*.asdf'.
    config_file : str or None
        A yaml file with a 'grouper:' block (e.g. configs/grouper/toy.yml, or a dedispersion
        config), which names the grouper. If None, the files' own grouper (their config's block);
        if they have none, raises ValueError.
    snr_threshold : float or None
        If not None, replaces the grouper's threshold (for any grouper type).
    verbose : bool
        If True, also print each beam's coarse_snr_max and one line per event.
    """

    from .GrouperConfig import GrouperConfig

    gc = None if (config_file is None) else GrouperConfig.from_yaml_file(config_file)
    segments, plan, config = open_inputs(paths, gc, snr_threshold)
    source = 'the files' if (config_file is None) else config_file
    grouper_desc = grouper_description(plan.config.grouper, source, snr_threshold is not None)

    timing = segments[0].files[0].timing

    beam_ids = sorted(set(s.beam_id for s in segments))
    nfiles = sum(len(s.files) for s in segments)
    c0 = min(s.ichunk_first for s in segments)
    c1 = max(s.ichunk_first + s.nchunks - 1 for s in segments)
    nseg = f' in {len(segments)} segments' if (len(segments) > len(beam_ids)) else ''

    atomic_print(f"offline_grouper: {_plural(nfiles, 'file')}, {_plural(len(beam_ids), 'beam')}"
                 f" ({' '.join(map(str, beam_ids))}){nseg},"
                 f" chunks {c0}..{c1}; grouper: {grouper_desc}")

    # One record per grouper call: (ichunk, beam_id, is_flush, FrbEventList).
    records = []
    flush_nchunks = None
    for s in segments:
        lists = run_segment(s, plan)
        flush_nchunks = len(lists) - s.nchunks
        records += [(ev.ichunk, s.beam_id, (i >= s.nchunks), ev) for (i, ev) in enumerate(lists)]

    by_chunk = collections.defaultdict(list)
    for r in records:
        by_chunk[r[0]].append(r)

    nflush_chunks = 0
    for ichunk in sorted(by_chunk):
        calls = sorted(by_chunk[ichunk], key=lambda r: (r[1], r[2]))
        cg = [coarse_snr_max(r[3]) for r in calls]
        ibest = max(range(len(calls)), key=lambda i: -float('inf') if (cg[i] is None) else cg[i])
        nbeams = len(set(r[1] for r in calls))
        nevents = sum(r[3].size for r in calls)
        nflush_chunks += all(r[2] for r in calls)

        lines = [f'chunk {ichunk}  beams {nbeams}  max coarse_snr_max {_fmt_cg(cg[ibest])} (beam {calls[ibest][1]})'
                 f'  events {nevents}']
        if verbose:
            for (r, x) in zip(calls, cg):
                lines.append(f'    beam {r[1]}  coarse_snr_max {_fmt_cg(x)}  events {r[3].size}' + (' (flush)' if r[2] else ''))
                lines += [f'        {_event_line(r[3], i, timing)}' for i in range(r[3].size)]
        atomic_print('\n'.join(lines))

    nevents = sum(r[3].size for r in records)
    strongest = 'none'
    if nevents > 0:
        (r, i) = max(((r, i) for r in records for i in range(r[3].size)), key=lambda ri: ri[0][3].snrs[ri[1]])
        strongest = f'snr {r[3].snrs[i]:.2f}, dm {r[3].dms[i]:.2f}, beam {r[1]}, chunk {r[0]}'

    atomic_print(f'total: {len(by_chunk)} chunks ({nflush_chunks} flush; flush_nchunks {flush_nchunks}),'
                 f' {nevents} events; strongest: {strongest}')
