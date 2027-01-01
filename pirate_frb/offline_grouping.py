"""
What the two offline tools ('run offline_grouper' and 'run offline_dedisperser') share.

The first tool replays snrmap files, and the second dedisperses an acqdir first. They share the
driver that runs one beam's grouper (OfflineGrouperDriver), their output lines (see the
run_offline_grouper module docstring for what they mean), and their event files and output-path
checks.
"""

import os


class OfflineGrouperDriver:
    """Runs one beam's grouper offline.

    The caller passes the beam's chunks in order (``process_batch()``), then calls ``flush()``.
    Both offline tools ('run offline_grouper' and 'run offline_dedisperser') run each beam's
    grouper with one of these.

    The grouper is built with make_grouper(), on the current CUDA device, from a one-beam plan
    (``plan.beams_per_gpu == 1``). Every call runs on the current cupy stream, which must be the
    same in all calls and in the constructor. A call waits for the grouper's list
    (``get_events()``), so the caller may overwrite the batch once the call returns. Before dropping the driver, synchronize the stream (the grouper's GPU work may write
    its memory).

    Constructor arguments:

    - ``grouper_config`` (GrouperConfig), ``plan`` (DedispersionPlan) -- the grouper, and its plan.
    - ``ichunk_first`` (int) -- the absolute index of the first chunk (the grouper's
      ``initial_chunk``).
    - ``xmd`` (XEngineMetadata) -- the beam's metadata, which converts events.
    - ``print_chunks`` (bool) -- if True, the grouper prints its chunk lines (see
      GpuGrouperBase).
    - ``verbose`` (bool) -- if True, the chunk lines are followed by one line per event
      (GpuGrouperBase's ``print_events``).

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

    def __init__(self, grouper_config, plan, ichunk_first, xmd, *, print_chunks=False, verbose=False):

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
        self.print_chunks = bool(print_chunks)
        self.verbose = bool(verbose)
        self.beam_id = int(xmd.beam_ids[0])
        self.nchunks = 0
        self.lists = []
        self.events_dropped = None

        self.grouper = make_grouper(grouper_config, plan, cp.cuda.runtime.getDevice(), self.ichunk_first, xmd)
        self.grouper.print_chunks = self.print_chunks
        self.grouper.print_events = self.verbose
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
        return events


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


def check_outside(path, dirname, who):
    """Raises ValueError if 'path' is 'dirname' or inside it, after resolving symlinks.

    (An acqdir must hold only frame files: Acquisition() refuses anything else.) 'who' starts the
    message."""

    real = os.path.realpath(dirname)
    if os.path.commonpath([os.path.realpath(path), real]) == real:
        raise ValueError(f'{who}: {path!r} must not be in {dirname!r} or below it')


def check_event_file_path(filename, forbidden_dir=None):
    """Checks an event file name (-e) before any work.

    The file must not exist (write_event_file() would replace it), its directory must exist, and it
    must not be inside 'forbidden_dir' (e.g. an acqdir). Raises FileExistsError or ValueError."""

    if os.path.lexists(filename):
        raise FileExistsError(f'event file: {filename!r} exists')

    d = os.path.dirname(os.path.abspath(filename))
    if not os.path.isdir(d):
        raise ValueError(f"event file {filename!r}: directory {d!r} doesn't exist")

    if forbidden_dir is not None:
        check_outside(d, forbidden_dir, f'event file {filename!r}')


def write_event_file(filename, drivers):
    """Writes the events of all 'drivers' to one event file, and returns the number of events.

    The file holds one FrbEventList (``FrbEventList.write_asdf()``), without coverage. The events
    are in the order of the drivers, and of each driver's grouper calls."""

    from . import FrbEventList

    events = FrbEventList.concatenate([ev for d in drivers for ev in d.lists], drop_coverage=True)
    events.write_asdf(filename)
    return events.size
