"""TwoStageGrouper: Matteo Trudu's two-stage grouper, as a PythonGrouper.

The grouping is his code: the other modules of this package are lightly edited copies of his
modules in pirate_frb/python_grouper/ (from pull request kmsmith137/pirate#6), changed only
where pirate changed under them (the argmax token layout, the decoder's formulas, and the
removed Dcore plumbing and catalog output). This module adapts his code to pirate's grouper
interface: it feeds each batch to his StreamingGrouper, as his online driver
(python_grouper/OnlineGrouper.py) did, and turns each of his grouping windows into an
FrbEventList.
"""

import operator

import numpy as np

from ..kernels import PythonGrouper
from ..pirate_pybind11 import FrbEventList


class TwoStageGrouper(PythonGrouper):
    """Matteo Trudu's two-stage grouper (pirate_frb/two_stage_grouper/), a PythonGrouper.

    For each batch of beams, stage 1 finds peaks in each tree's S/N map with a "bowtie"
    maximum filter (a cell must beat its neighbours in a DM/time footprint), and stage 2
    decodes the peaks' argmax tokens and clusters the peaks of all trees into events (same
    beam, and DM and arrival time within tolerances). An event reports its loudest member.

    Latency: events are reported one chunk late. The call for chunk ``k`` returns the events
    that "belong" to chunk ``k-1`` (those with a member peak from chunk ``k-1``; deciding them
    takes the first columns of chunk ``k``). The list's coverage is the call's chunk ``k``, as
    for the other groupers' late events. ``flush_nchunks`` is 1. The first call returns no
    events, and no ``coarse_snr_max``.

    ``coarse_snr_max``: per beam, the largest S/N in the batch's maps over all trees, floored at
    0 (a NaN propagates). Like the events, it is reported one call late, with its chunk's events.

    The config is a GrouperConfig of type 'two_stage' (e.g. configs/grouper/two_stage.yml)::

        grouper:
            type: two_stage
            snr_threshold: 10.0     # stage 1: a peak's S/N is at least this
            dm_reach: 8             # stage 1: DM rows of the footprint, on either side
            waist_bins: 1           # stage 1: extra time columns at the footprint's waist
            halo_size: 2            # >= 2: next-chunk context, in footprint time radii
            dm_tolerance: 1.5       # stage 2: DM tolerance, in DM steps (alpha)
            time_tolerance: 1.5     # stage 2: time padding, in time steps (beta)
            timeout_ms: 400         # stage 2: deadline of the clustering kernel (0: none)
            timeout_policy: discard     # or emit_partial

    If clustering passes its deadline, the window's events are lost (``discard``), or only its
    committed events are kept (``emit_partial``); either way the call returns one list.

    His code JIT-compiles CUDA kernels on first use, and some of them (CuPy's ``maximum_filter``)
    are specific to the plan's trees and the grouper's params. With an empty CuPy kernel cache,
    the first chunk takes about 26 s on the toy config, or about 11 s for a new config or new
    params when the rest of the cache is warm. CuPy keeps the compiled kernels on disk
    (``CUPY_CACHE_DIR``), so a later run of the same config and params starts in about 0.1 s,
    whatever its beams per batch. Behind a real-time sender, that first-chunk stall stops the
    server: notes/grouper_interface.md ("Running a grouper process") says how to warm the cache
    first.

    Constructor::

        TwoStageGrouper(plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None,
                        grouper_config=None)

    The arguments are PythonGrouper's (``xmd`` is required). ``grouper_config=None`` means the
    plan's (``plan.config.grouper``).

    Credit: the grouping algorithm and its code are by Matteo Trudu (pull request
    kmsmith137/pirate#6). His original modules are in pirate_frb/python_grouper/, and
    ``diff pirate_frb/python_grouper/X.py pirate_frb/two_stage_grouper/X.py`` shows every change
    to them.

    Attributes (read-only): those of PythonGrouper.
    """

    # The keys of a 'two_stage' block, besides type and snr_threshold.
    _KEYS = ('dm_reach', 'waist_bins', 'halo_size', 'dm_tolerance', 'time_tolerance', 'timeout_ms', 'timeout_policy')

    def __init__(self, plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None, grouper_config=None):
        import cupy as cp
        from .GrouperPipeline import GrouperSetup

        super().__init__(plan, cuda_device_id, initial_chunk, xmd, sifter_client, grouper_config)

        # One chunk of zeros releases the last chunk's events (zero tokens are invalid, so they
        # compete as -inf, like his edge padding).
        self.flush_nchunks = 1

        if xmd is None:
            raise ValueError('TwoStageGrouper: xmd (the X-engine metadata) is required')

        # PythonGrouper has checked the config already; this call is for the object it returns.
        configuration = self.validate_config(self.grouper_config, plan)

        # His geometry and decoder upload tables to the current device.
        with cp.cuda.Device(cuda_device_id):
            self._setup = GrouperSetup(plan, configuration, cuda_device_id=cuda_device_id)

        # One StreamingGrouper per beam batch, created by the batch's first call. (His online
        # driver made one per batch too.) Tests reach them here.
        self._processors = [None] * self.nbatches

        # The window that the current call's StreamingGrouper.process_chunk() emitted (set by
        # its callback), and each (batch, chunk)'s per-beam maxima, kept until the call that
        # reports that chunk.
        self._window = None
        self._coarsegrain = {}

    @classmethod
    def validate_config(cls, grouper_config, plan=None):
        """Check a GrouperConfig of type 'two_stage', and return Matteo's config object.

        That is his ``GrouperConfig``, from his ``GrouperConfig.from_mapping()``, whose strict
        checks apply. Raises ValueError if the type or the keys are wrong, or if his checks fail.
        ``plan`` adds no checks."""

        from .GrouperConfig import GrouperConfig as TwoStageConfig

        gc = grouper_config
        if gc.type != 'two_stage':
            raise ValueError(f"TwoStageGrouper: expected a grouper config of type 'two_stage', got {gc.type!r}")

        p = gc.params
        missing = [k for k in cls._KEYS if k not in p]
        unknown = [k for k in p if k not in cls._KEYS]
        if missing or unknown:
            raise ValueError(f"TwoStageGrouper: the grouper config's keys must be type, snr_threshold, "
                             f"{', '.join(cls._KEYS)}; missing: {missing}, unknown: {unknown}")

        # His nested mapping (his example config, misc/python_grouper/grouper_example.yml).
        mapping = {
            'peakfinding': {'snr_threshold': gc.snr_threshold, 'dm_reach': p['dm_reach'], 'waist_bins': p['waist_bins']},
            'grouping': {'halo_size': p['halo_size'], 'dm_tolerance': p['dm_tolerance'],
                         'time_tolerance': p['time_tolerance']},
            'execution': {'timeout_ms': p['timeout_ms'], 'timeout_policy': p['timeout_policy']},
        }
        return TwoStageConfig.from_mapping(mapping)

    def _process_batch(self, batch):
        # The hook: see the PythonGrouper docstring. Feeds the batch to its StreamingGrouper,
        # which emits the window of the previous chunk (none on the first call).
        import cupy as cp

        bpb = self.beams_per_batch
        ibatch = batch.ibeam // bpb
        k = batch.ichunk_fpga_based     # absolute chunk: his "source chunk"

        processor = self._processors[ibatch]
        if processor is None:
            beam_ids = [int(b) for b in self.xmd.beam_ids[batch.ibeam:batch.ibeam + bpb]]
            processor = self._setup.processor(beam_ids, self.initial_chunk, self._consume_window)
            self._processors[ibatch] = processor

        # His per-beam maxima, as his online driver computed them.
        maxima = cp.zeros(bpb, dtype=cp.float64)
        for array in batch.coarse_snr:
            maxima = cp.maximum(maxima, cp.max(array, axis=(1, 2)))
        self._coarsegrain[(ibatch, k)] = cp.asnumpy(maxima)

        self._window = None
        processor.process_chunk(batch.coarse_snr, batch.argmax_token, k)
        (window, self._window) = (self._window, None)

        if window is None:
            return FrbEventList(), None

        owner = window.owner_source_chunk_index
        if owner != k - 1:
            raise RuntimeError(f'TwoStageGrouper: the window for chunk {k} has owner chunk {owner}, expected {k-1}')

        ev = window.grouped.events
        columns = {name: cp.asnumpy(getattr(ev, name)) for name in
                   ('beam_id', 'toa_sample_abs', 'dm', 'snr', 'width_ms', 'freq_lo_MHz', 'freq_hi_MHz', 'tree')}
        events = representative_events(columns, owner_source_chunk=owner, nt_in=self.plan.nt_in,
                                       seq_per_sample=self.xmd.seq_per_frb_time_sample)
        return events, self._coarsegrain.pop((ibatch, owner))

    def _consume_window(self, window):
        # His StreamingGrouper's callback: emitted at most once per process_chunk() call.
        self._window = window


def _exact_integer(value, name, *, minimum=0):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    result = int(operator.index(value))
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def representative_events(columns, *, owner_source_chunk, nt_in, seq_per_sample):
    """Convert common decoded host columns, including next-chunk representatives.

    Arrival samples already carry the representative's absolute source chunk;
    the grouping owner is used only for the message coverage window. Arrival at
    the full band's low edge may precede or follow that window for early trees.
    """
    # From Matteo's python_grouper/OnlineGrouper.py, where it filled the old FrbSifterEvents. It
    # fills an FrbEventList instead, whose coverage PythonGrouper sets. Its checks are his.
    owner = _exact_integer(owner_source_chunk, "owner_source_chunk")
    nt = _exact_integer(nt_in, "nt_in", minimum=1)
    seq = _exact_integer(seq_per_sample, "seq_per_sample", minimum=1)
    end = (owner + 1) * nt * seq
    limit = np.iinfo(np.int64).max
    if end > limit:
        raise OverflowError("FPGA message interval exceeds int64")
    samples = np.asarray(columns["toa_sample_abs"], dtype=np.float64)
    if samples.ndim != 1 or not np.all(np.isfinite(samples)):
        raise ValueError("arrival samples must be a finite one-dimensional array")
    # Carry out the unit conversion with extended precision where available;
    # no new scientific decoding is performed by this transport adapter.
    timestamps = np.maximum(np.rint(samples.astype(np.longdouble) * seq), 0)
    if np.any(timestamps > limit):
        raise OverflowError("event FPGA timestamp exceeds int64")

    f64 = lambda name: np.ascontiguousarray(columns[name], dtype=np.float64)
    events = FrbEventList(samples.size)
    events.beam_ids = np.ascontiguousarray(columns["beam_id"], dtype=np.int64)
    events.fpga_timestamps = timestamps.astype(np.int64)
    events.dms = f64("dm")
    events.snrs = f64("snr")
    events.rfi_probs = np.zeros(samples.size)
    events.widths_ms = f64("width_ms")
    events.subband_freqs_lo_MHz = f64("freq_lo_MHz")
    events.subband_freqs_hi_MHz = f64("freq_hi_MHz")
    events.tree_indices = np.ascontiguousarray(columns["tree"], dtype=np.int64)
    events.check()
    return events
