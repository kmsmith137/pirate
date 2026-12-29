"""
Replays saved S/N maps (snrmap files) through a grouper, and prints what it reports.

'run offline_dedisperser --snrmap-dir' and the CHIME runs save each beam's S/N maps (the
coarse_snr and argmax_token arrays of every tree and chunk) in snrmap files (pirate_frb.SnrMapFile).
This module runs a grouper on them, one beam at a time, as the live server (or a grouper process)
would have run it. The grouper is the one that the files' config names (its 'grouper:' block), or
the one in a yaml file given with -c (any file with a 'grouper:' block, e.g.
configs/grouper/toy.yml): any grouper type, built with make_grouper().

The output: a header, then per beam (per segment, see Segment) a line, followed by the grouper's
chunk lines (GpuGrouperBase's print_chunks; with -v, each followed by its events), then a totals
line. 'run offline_dedisperser' prints the same chunk lines, and on the same data and grouper,
the same lines. With -e, every list goes to an event file (pirate_frb.event_file).

What a "chunk" means in the output, and why events appear late:

  - A grouper may decide a cell (tree, DM row, time column) only after later data has arrived.
    The bowtie (GpuBowtieGrouper) waits until all of the cell's neighbours have arrived, i.e. a
    few chunks after the cell's own chunk: its "lag" (R + W columns, more near DM seams; see
    GpuBowtieGrouper.hpp). The two-stage grouper (TwoStageGrouper) reports a chunk's events one
    chunk late. The toy (ToyGrouper) decides each chunk as it arrives. So the grouper call for
    chunk C can report events, and coarse_snr_max, for cells a few chunks before C. An event's
    fpga timestamp gives its arrival time.

  - After each beam's last chunk of data, the grouper is flushed: flush_nchunks more calls (0 for
    the toy), on zeros, decide the remaining cells. They are reported as the chunks after the
    data, marked "(flush)". The live server never flushes; it would report those cells in its
    next chunks. A gap in a beam's chunks is handled the same way: flush, then a new grouper.

  - coarse_snr_max is a beam's largest S/N, as the grouper reports it to the sifter (the bowtie:
    over the cells that one call decided). The sifter's proto calls it coarsegrain_snr.

Run via: python -m pirate_frb run offline_grouper PATH [PATH ...] [-c YAML] [-t X] [-e NPZ]
         [-v] [-g GPU]
"""

import collections
import fnmatch
import os

from .offline_grouping import OfflineGrouperDriver, check_event_file_path, totals_line, write_offline_event_file
from .utils import atomic_print


class Segment:
    """One beam's run of abutting snrmap files: one grouper (and one flush) processes them.

    Attributes (read-only):

    - ``files`` (list of SnrMapFile) -- in chunk order; each starts where the previous one ends.
    - ``beam_id`` (int) -- the beam's X-engine beam id.
    - ``ichunk_first`` (int) -- the absolute index of the first chunk.
    - ``nchunks`` (int) -- the number of chunks of data.
    - ``xmd`` (XEngineMetadata) -- the metadata that the grouper converts events with.
    - ``xmd_stored`` (bool) -- True if ``xmd`` is the first file's stored X-engine metadata (CHORD
      files), False if it was made up from the file's beam id and timing (CHIME runs, see
      SnrMapFile.xengine_metadata()).
    - ``ichunk_producer_start`` (int) -- the first file's: where its dedisperser started.
    """

    def __init__(self, files, xmd, xmd_stored):
        self.files = files
        self.beam_id = files[0].beam_id
        self.ichunk_first = files[0].ichunk_first
        self.nchunks = sum(f.nchunks for f in files)
        self.xmd = xmd
        self.xmd_stored = bool(xmd_stored)
        self.ichunk_producer_start = files[0].ichunk_producer_start


def find_snrmap_files(paths):
    """The snrmap files named by 'paths', sorted.

    A file is used as given; a directory contributes every 'snrmap*.asdf' beneath it, recursively.
    Raises FileNotFoundError for a missing path, and ValueError if no files are found."""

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
    """The minimal plan that the replay's groupers use.

    It is the plan of 'config' with one beam per GPU and per batch. Checks the config, and its
    grouper against the plan (GrouperConfig.validate())."""

    from . import DedispersionPlan

    config = config.clone()
    config.beams_per_gpu = 1
    config.beams_per_batch = 1
    config.num_active_batches = 1
    config.validate()
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    plan.config.grouper.validate(plan)
    return plan


def open_inputs(paths, grouper_config=None, snr_threshold=None):
    """Opens and checks the snrmap files and the grouper, before any GPU work.

    The files are those named by 'paths' (see find_snrmap_files()).

    The grouper is 'grouper_config' (a GrouperConfig), or if None, the files' own (their
    config's 'grouper:' block). If 'snr_threshold' is not None, it replaces the grouper's
    threshold. (This is make_grouper.select_grouper()'s rule.) Every file must have the same config (ignoring their grouper blocks if
    'grouper_config' is given) and the same timing, and two files of one beam must not overlap
    in chunks. Each error raises ValueError, naming the files; so does a missing grouper.

    Returns (segments, plan, config): the segments (see Segment), sorted by beam id and then
    chunk; the plan for the groupers (see make_plan()), whose config's grouper is the one to
    run; and the files' config, with that grouper.
    """

    from .GrouperConfig import GrouperConfig
    from .make_grouper import select_grouper
    from .SnrMapFile import SnrMapFile

    files = [SnrMapFile(fn) for fn in find_snrmap_files(paths)]
    f0 = files[0]
    gc = select_grouper(f0.config.grouper, "the snrmap files' config", grouper_config, snr_threshold, who='offline_grouper')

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
            # Every file's stored metadata is checked; the segment converts events with the first's.
            xmds = [f.xengine_metadata() for f in run]
            segments.append(Segment(run, xmds[0], xmd_stored=(run[0].xengine_metadata_yaml is not None)))

    return segments, plan, config


def run_segment(segment, plan, print_chunks=False, verbose=False):
    """Runs one segment through a new grouper, chunk by chunk, then flushes it.

    Runs on the current CUDA device. The grouper is the plan's (plan.config.grouper), built
    with make_grouper().

    Returns the OfflineGrouperDriver, whose ``lists`` hold one FrbEventList per grouper call, in
    call order: segment.nchunks data calls, then flush_nchunks flush calls. Each list has coverage:
    its 'ichunk' is the call's absolute chunk. 'print_chunks' and 'verbose' are the driver's.
    """

    import cupy as cp
    from .core import FrbSnrMap

    stream = cp.cuda.Stream(non_blocking=True)
    first = segment.ichunk_first

    # The finally: the grouper's GPU work must finish before it is dropped (on a normal exit,
    # get_events() has already waited for it).
    try:
        with stream:
            driver = OfflineGrouperDriver(plan.config.grouper, plan, first, segment.xmd, xmd_stored=segment.xmd_stored,
                                          ichunk_producer_start=segment.ichunk_producer_start,
                                          print_chunks=print_chunks, verbose=verbose)
            k = 0
            for f in segment.files:
                for c in range(f.nchunks):
                    coarse_snr = [cp.asarray(f.coarse_snr(itree)[c:c+1]) for itree in range(plan.ntrees)]
                    argmax_token = [cp.asarray(f.argmax_token(itree)[c:c+1]) for itree in range(plan.ntrees)]
                    driver.process_batch(FrbSnrMap.from_arrays(coarse_snr, argmax_token, k, first + k, 0))
                    k += 1
            driver.flush()
    finally:
        stream.synchronize()

    return driver


def _plural(n, noun):
    return f'{n} {noun}' + ('' if (n == 1) else 's')


def run_offline_grouper(paths, grouper_file=None, snr_threshold=None, verbose=False, event_file=None):
    """Replays snrmap files through a grouper, and prints what it reports.

    Runs on the current CUDA device. See the module docstring.

    Parameters
    ----------
    paths : list of str
        snrmap files, and directories searched recursively for 'snrmap*.asdf'.
    grouper_file : str or None
        A yaml file with a 'grouper:' block (e.g. configs/grouper/toy.yml, or a dedispersion
        config), which names the grouper. If None, the files' own grouper (their config's block);
        if they have none, raises ValueError.
    snr_threshold : float or None
        If not None, replaces the grouper's threshold (for any grouper type).
    verbose : bool
        If True, print one line per event after each chunk line.
    event_file : str or None
        If given, write every list to this event file (see write_offline_event_file()), after
        the last segment. Checked before any work: it must not exist.
    """

    from .GrouperConfig import GrouperConfig
    from .make_grouper import grouper_description

    if event_file is not None:
        check_event_file_path(event_file)

    gc = None if (grouper_file is None) else GrouperConfig.from_yaml_file(grouper_file)
    segments, plan, config = open_inputs(paths, gc, snr_threshold)
    source = 'the files' if (grouper_file is None) else grouper_file
    grouper_desc = grouper_description(plan.config.grouper, source, snr_threshold is not None)

    beam_ids = sorted(set(s.beam_id for s in segments))
    nfiles = sum(len(s.files) for s in segments)
    c0 = min(s.ichunk_first for s in segments)
    c1 = max(s.ichunk_first + s.nchunks - 1 for s in segments)
    nseg = f' in {len(segments)} segments' if (len(segments) > len(beam_ids)) else ''

    atomic_print(f"offline_grouper: {_plural(nfiles, 'file')}, {_plural(len(beam_ids), 'beam')}"
                 f" ({' '.join(map(str, beam_ids))}){nseg},"
                 f" chunks {c0}..{c1}; grouper: {grouper_desc}")

    drivers = []
    for s in segments:
        atomic_print(f"beam {s.beam_id}: chunks {s.ichunk_first}..{s.ichunk_first + s.nchunks - 1}"
                     f" ({_plural(len(s.files), 'file')})")
        drivers.append(run_segment(s, plan, print_chunks=True, verbose=verbose))

    atomic_print(totals_line(drivers))

    if event_file is not None:
        n = write_offline_event_file(event_file, drivers, config.to_yaml_string())
        atomic_print(f'wrote {event_file} ({n} lists)')
