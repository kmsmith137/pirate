"""
What the two offline tools ('run offline_grouper' and 'run offline_dedisperser') share.

The first tool replays snrmap files, and the second dedisperses an acqdir first. They share the
driver that runs one beam's grouper (OfflineGrouperDriver), their output lines (see the
run_offline_grouper module docstring for what they mean), and their event files and output-path
checks.
"""

import datetime
import os

from .utils import TIMING_KEYS, atomic_print


class OfflineGrouperDriver:
    """Runs one beam's grouper offline.

    The caller passes the beam's chunks in order (``process_batch()``), then calls ``flush()``.
    Both offline tools ('run offline_grouper' and 'run offline_dedisperser') run each beam's
    grouper with one of these.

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


def totals_line(drivers):
    """The offline tools' last line: the totals over all drivers.

    Counts the chunk lines (one per list), the flush lines and the events (and the bowtie's
    dropped events), and gives the strongest event."""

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


def check_new_file(filename, who):
    """Raises FileExistsError if 'filename', or its unfinished 'filename.tmp', exists.

    (pirate's file writers, SnrMapWriter and write_event_lists(), write NAME.tmp and then give it
    its name. write_event_lists() would overwrite either, so its callers check first.)
    'who' starts the message."""

    for f in (filename, filename + '.tmp'):
        if os.path.lexists(f):
            raise FileExistsError(f'{who}: {f!r} exists')


def check_outside(path, dirname, who):
    """Raises ValueError if 'path' is 'dirname' or inside it, after resolving symlinks.

    (An acqdir must hold only frame files: Acquisition() refuses anything else.) 'who' starts the
    message."""

    real = os.path.realpath(dirname)
    if os.path.commonpath([os.path.realpath(path), real]) == real:
        raise ValueError(f'{who}: {path!r} must not be in {dirname!r} or below it')


def check_event_file_path(filename, forbidden_dir=None):
    """Checks an event file name (-e) before any work.

    The file must not exist (nor its '.tmp'), its directory must exist, and it must not be inside
    'forbidden_dir' (e.g. an acqdir). Raises FileExistsError or ValueError."""

    check_new_file(filename, 'event file')

    d = os.path.dirname(os.path.abspath(filename))
    if not os.path.isdir(d):
        raise ValueError(f"event file {filename!r}: directory {d!r} doesn't exist")

    if forbidden_dir is not None:
        check_outside(d, forbidden_dir, f'event file {filename!r}')


def write_offline_event_file(filename, drivers, config_yaml):
    """Writes the lists of every driver to one event file, and returns the number of lists.

    There is one driver per segment, in order. The file format is pirate_frb.event_file's.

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

    timings = [{k: int(getattr(d.xmd, k)) for k in TIMING_KEYS} for d in drivers]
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
    """The drivers' one-beam X-engine metadata, combined into one with all of 'beam_ids'.

    Returns a yaml string, or None if they differ in more than their beam fields."""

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
