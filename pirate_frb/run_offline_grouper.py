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
    - ``xmd_stored`` (bool) -- True if ``xmd`` is the first file's stored X-engine metadata (CHORD
      files), False if it was made up from the file's beam id and timing (CHIME runs, see
      _synthesize_xmd()).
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
            segments.append(Segment(run, xmd, xmd_stored=(xmds[0] is not None)))

    return segments, plan, config


class OfflineGrouperDriver:
    """Runs one beam's grouper offline: the beam's chunks in order (``process_batch()``), then
    ``flush()``. Both offline tools ('run offline_grouper' and 'run offline_dedisperser') run each
    beam's grouper with one of these.

    The grouper is built with make_grouper(), on the current CUDA device, from a one-beam plan
    (``plan.beams_per_gpu == 1``). Every call runs on the current cupy stream, and waits for the
    grouper's list (``get_events()``), so the caller may overwrite the batch once the call
    returns. Before dropping the driver, synchronize the stream (the grouper's GPU work may write
    its memory).

    Constructor arguments:

    - ``grouper_config`` (GrouperConfig), ``plan`` (DedispersionPlan) -- the grouper, and its plan.
    - ``ichunk_first`` (int) -- the absolute index of the first chunk (the grouper's
      ``initial_chunk``).
    - ``xmd`` (XEngineMetadata) -- the beam's metadata, which converts events.
    - ``xmd_stored`` (bool) -- True if ``xmd`` is real X-engine metadata (False for the stub made
      for CHIME runs); see write_offline_event_file().
    - ``ichunk_producer_start`` (int or None) -- where the beam's dedisperser started.
    - ``print_chunks`` (bool) -- if True, the grouper prints its chunk lines (see
      GpuGrouperBase).
    - ``verbose`` (bool) -- if True, print one line per event after each chunk line.

    Attributes (read-only): the constructor arguments, plus

    - ``grouper`` (GpuGrouperBase) -- the grouper.
    - ``beam_id`` (int) -- the beam's id (``xmd.beam_ids[0]``).
    - ``nchunks`` (int) -- the chunks of data processed so far.
    - ``lists`` (list of FrbEventList) -- one per call, in call order: ``nchunks`` data calls,
      then (after ``flush()``) ``flush_nchunks`` flush calls. Each has coverage: the call's
      absolute chunk, and beam index 0.
    - ``flush_nchunks`` (int) -- the grouper's.
    - ``events_dropped`` (int or None) -- after ``flush()``, the bowtie's
      ``get_num_events_dropped()`` (events beyond its ``max_events_per_beam``); None for other
      groupers, or before ``flush()``.
    """

    def __init__(self, grouper_config, plan, ichunk_first, xmd, *, xmd_stored=True, ichunk_producer_start=None,
                 print_chunks=False, verbose=False):

        import cupy as cp
        from .core import BumpAllocator
        from .make_grouper import make_grouper

        if (plan.beams_per_gpu != 1) or (len(xmd.beam_ids) != 1):
            raise ValueError(f'OfflineGrouperDriver: expected a one-beam plan and metadata, got beams_per_gpu='
                             f'{plan.beams_per_gpu} and beam_ids {list(xmd.beam_ids)}')

        self.grouper_config = grouper_config
        self.plan = plan
        self.ichunk_first = int(ichunk_first)
        self.xmd = xmd
        self.xmd_stored = bool(xmd_stored)
        self.ichunk_producer_start = ichunk_producer_start
        self.print_chunks = bool(print_chunks)
        self.verbose = bool(verbose)
        self.beam_id = int(xmd.beam_ids[0])
        self.nchunks = 0
        self.lists = []
        self.events_dropped = None

        self.grouper = make_grouper(grouper_config, plan, cp.cuda.runtime.getDevice(), self.ichunk_first, xmd)
        self.grouper.print_chunks = self.print_chunks
        self.grouper.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost', -1))
        self.flush_nchunks = self.grouper.flush_nchunks
        self._zeroed_scratch = cp.zeros(self.grouper.zeroed_scratch_nelts, dtype=cp.uint64)

    def process_batch(self, batch):
        """Process the next chunk: a one-beam FrbSnrMap (see GpuGrouperBase.process_batch()).
        Returns the call's FrbEventList, after the grouper has finished with the batch."""
        self.grouper.process_batch(batch, self._zeroed_scratch)
        self.nchunks += 1
        return self._add(self.grouper.get_events())

    def flush(self):
        """Flush the grouper (``flush_nchunks`` calls on zeros), adding those calls' lists."""
        import cupy as cp
        from .core import FrbSnrMap

        # flush() zeroes the scratch batch, and ignores its chunk and beam.
        dtype = self.plan.config.dtype
        shapes = [(1, t.ndm_out, t.nt_out) for t in self.plan.trees]
        scratch = FrbSnrMap.from_arrays([cp.empty(s, dtype=dtype) for s in shapes],
                                        [cp.empty(s, dtype=cp.uint32) for s in shapes], 0, self.ichunk_first, 0)
        self.grouper.flush(scratch, self._zeroed_scratch)
        while (events := self.grouper.get_events()) is not None:
            self._add(events)

        if self.grouper_config.type == 'bowtie':
            self.events_dropped = int(self.grouper.get_num_events_dropped())

    def _add(self, events):
        self.lists.append(events)
        if self.verbose:
            lines = [f'    {_event_line(events, i, self.xmd)}' for i in range(events.size)]
            if lines:
                atomic_print('\n'.join(lines))
        return events


def run_segment(segment, plan, print_chunks=False, verbose=False):
    """Runs one segment through a new grouper on the current CUDA device, chunk by chunk, then
    flushes it. The grouper is the plan's (plan.config.grouper), built with make_grouper().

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


def coarse_snr_max(events):
    """The coarse_snr_max of a one-beam FrbEventList (a float), or None if it has none (e.g. the
    first call of the two-stage grouper, which reports one chunk late)."""
    return float(events.coarse_snr_max[0]) if (events.coarse_snr_max.size > 0) else None


def _plural(n, noun):
    return f'{n} {noun}' + ('' if (n == 1) else 's')


def _utc(fpga, xmd):
    """The UTC time (str, ms precision) of FPGA count 'fpga', with the timing of 'xmd'."""
    ns = xmd.unix_ns_at_seq_0 + int(fpga) * xmd.dt_ns_per_seq
    (s, ns) = divmod(ns, 10**9)
    t = datetime.datetime.fromtimestamp(s, tz=datetime.timezone.utc)
    return t.strftime('%Y-%m-%dT%H:%M:%S') + f'.{ns // 10**6:03d}'


def _event_line(events, i, xmd):
    return (f'snr {events.snrs[i]:5.2f}  dm {events.dms[i]:.2f}  width {events.widths_ms[i]:.2f} ms'
            f'  tree {events.tree_indices[i]}  band {events.subband_freqs_lo_MHz[i]:.1f}-{events.subband_freqs_hi_MHz[i]:.1f} MHz'
            f'  fpga {events.fpga_timestamps[i]}  utc {_utc(events.fpga_timestamps[i], xmd)}')


def grouper_description(gc, source, threshold_flagged):
    """The grouper part of the header line: the type, every param, and where each came from
    ('source', e.g. 'the files'; the threshold may come from --snr-threshold instead)."""

    items = [f'snr_threshold {gc.snr_threshold}' + (' (from --snr-threshold)' if threshold_flagged else '')]
    items += [f'{k} {v}' for (k, v) in gc.params.items()]
    where = f'from {source}, except snr_threshold' if threshold_flagged else f'from {source}'
    return f"type {gc.type}, {', '.join(items)} ({where})"


def totals_line(drivers):
    """The offline tools' last line: the chunk lines (one per list), the flush lines, the events
    (and the bowtie's dropped events), and the strongest event."""

    nlines = sum(len(d.lists) for d in drivers)
    nflush = sum(len(d.lists) - d.nchunks for d in drivers)
    nevents = sum(ev.size for d in drivers for ev in d.lists)
    dropped = [d.events_dropped for d in drivers if (d.events_dropped is not None)]
    dropped = f' ({sum(dropped)} dropped by max_events_per_beam)' if dropped else ''

    strongest = 'none'
    if nevents > 0:
        (d, ev, i) = max(((d, ev, i) for d in drivers for ev in d.lists for i in range(ev.size)), key=lambda x: x[1].snrs[x[2]])
        strongest = f'snr {ev.snrs[i]:.2f}, dm {ev.dms[i]:.1f}, beam {d.beam_id}, chunk {ev.ichunk}'

    return f'total: {nlines} chunk lines ({nflush} flush), {nevents} events{dropped}; strongest: {strongest}'


def check_event_file_path(filename, forbidden_dir=None):
    """Checks an event file name (-e) before any work: it must not exist (nor its '.tmp'), its
    directory must exist, and it must not be inside 'forbidden_dir' (e.g. an acqdir, which
    Acquisition() requires to hold only frame files). Raises FileExistsError or ValueError."""

    for f in (filename, filename + '.tmp'):
        if os.path.lexists(f):
            raise FileExistsError(f'event file {f!r} exists')

    d = os.path.dirname(os.path.abspath(filename))
    if not os.path.isdir(d):
        raise ValueError(f"event file {filename!r}: directory {d!r} doesn't exist")

    if forbidden_dir is not None:
        real = os.path.realpath(forbidden_dir)
        if os.path.commonpath([os.path.realpath(d), real]) == real:
            raise ValueError(f'event file {filename!r} must not be in {forbidden_dir!r} or below it')


def write_offline_event_file(filename, drivers, config_yaml):
    """Writes the lists of every driver (one per segment, in order) to one event file
    (pirate_frb.event_file), and returns the number of lists.

    Each driver's lists have beam index 0 (its grouper had one beam). In the file, beam index k
    is the k-th distinct beam of the drivers (the file's ``coverage_beam_ids``), and each list's
    coverage is remapped to its beam's index. The standard entries:

    - ``config_yaml`` -- as given.
    - ``xengine_metadata_yaml`` -- if every driver has real X-engine metadata, and the beams'
      metadata differ only in their beam fields (``beam_ids``, ``beam_positions_x``,
      ``beam_positions_y``): their combination, with every beam. Otherwise absent, and the file's
      ``coverage_beam_ids`` and ``timing`` are given directly.
    - ``ichunk_producer_start`` -- if the same for every driver.

    The caller's metadata is ``segments``: per driver, a dict with ``beam_id``, ``ichunk_first``,
    ``nchunks``, ``flush_nchunks``, ``ichunk_producer_start`` and, for the bowtie,
    ``events_dropped``. The file holds each driver's ``nchunks + flush_nchunks`` lists in turn
    (data calls, then flush calls). Raises ValueError if the drivers' timings differ.
    """

    from .event_file import write_event_lists

    if not drivers:
        write_event_lists(filename, [], dict(segments=[]), config_yaml=config_yaml)
        return 0

    beam_ids = list(dict.fromkeys(d.beam_id for d in drivers))
    index = {b: k for (k, b) in enumerate(beam_ids)}

    lists = []
    for d in drivers:
        k = index[d.beam_id]
        for ev in d.lists:
            ev2 = ev.without_coverage()     # a shallow copy: the driver's list keeps its coverage
            csm = ev.coarse_snr_max if (ev.coarse_snr_max.size > 0) else None
            ev2.set_coverage(ev.ichunk, k, k + 1, csm)
            lists.append(ev2)

    timings = [{k: int(getattr(d.xmd, k)) for k in _TIMING_KEYS} for d in drivers]
    if any(t != timings[0] for t in timings):
        raise ValueError(f'write_offline_event_file({filename!r}): the beams have different timings, {timings}')

    xmd_yaml = _combined_xmd_yaml(drivers, beam_ids) if all(d.xmd_stored for d in drivers) else None
    starts = set(d.ichunk_producer_start for d in drivers)

    segments = []
    for d in drivers:
        seg = dict(beam_id=d.beam_id, ichunk_first=d.ichunk_first, nchunks=d.nchunks,
                   flush_nchunks=len(d.lists) - d.nchunks, ichunk_producer_start=d.ichunk_producer_start)
        if d.events_dropped is not None:
            seg['events_dropped'] = d.events_dropped
        segments.append(seg)

    if xmd_yaml is not None:
        std = dict(xengine_metadata_yaml=xmd_yaml)
    else:
        std = dict(coverage_beam_ids=beam_ids, timing=timings[0])

    write_event_lists(filename, lists, dict(segments=segments), config_yaml=config_yaml,
                      ichunk_producer_start=(starts.pop() if (len(starts) == 1) else None), **std)
    return len(lists)


def _combined_xmd_yaml(drivers, beam_ids):
    """The drivers' one-beam X-engine metadata, combined into one with all of 'beam_ids', as a
    yaml string; or None if they differ in more than their beam fields."""

    import yaml
    from .core import XEngineMetadata

    beam_fields = ('beam_ids', 'beam_positions_x', 'beam_positions_y')
    per_beam = {}
    common = None

    for d in drivers:
        y = yaml.safe_load(d.xmd.to_yaml_string())
        rest = {k: v for (k, v) in y.items() if (k not in beam_fields)}
        if common is None:
            common = rest
        elif rest != common:
            return None
        b = {k: y[k] for k in beam_fields}
        if per_beam.setdefault(d.beam_id, b) != b:
            return None

    xmd = XEngineMetadata.from_yaml_string(drivers[0].xmd.to_yaml_string())
    xmd.beam_ids = beam_ids
    xmd.beam_positions_x = [per_beam[b]['beam_positions_x'][0] for b in beam_ids]
    xmd.beam_positions_y = [per_beam[b]['beam_positions_y'][0] for b in beam_ids]
    return xmd.to_yaml_string()


def run_offline_grouper(paths, config_file=None, snr_threshold=None, verbose=False, event_file=None):
    """Replays snrmap files through a grouper, on the current CUDA device, and prints what it
    reports (see the module docstring).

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
        If True, print one line per event after each chunk line.
    event_file : str or None
        If given, write every list to this event file (see write_offline_event_file()), after
        the last segment. Checked before any work: it must not exist.
    """

    from .GrouperConfig import GrouperConfig

    if event_file is not None:
        check_event_file_path(event_file)

    gc = None if (config_file is None) else GrouperConfig.from_yaml_file(config_file)
    segments, plan, config = open_inputs(paths, gc, snr_threshold)
    source = 'the files' if (config_file is None) else config_file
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
