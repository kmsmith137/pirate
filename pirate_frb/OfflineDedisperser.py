"""Single-beam offline GPU tree-dedisperser (class OfflineDedisperser)."""

from contextlib import contextmanager

import numpy as np

import ksgpu
from .pirate_pybind11 import DedispersionPlan, GpuDedisperser
from .core import BumpAllocator, FrbSnrMap
from .fast_varmap import compute_detrender_free_weights
from .kernels import GpuDequantizationKernel


class OfflineDedisperser:
    """Single-beam GPU tree-dedisperser, driven one AssembledFrame at a time.

    Eventually, we'd like the entire real-time pipeline to be runnable in
    an offline mode (for visualization, debugging, or developing RFI-flagging
    logic). The OfflineDedisperser is a work in progress that will be expanded
    later. Currently, it just processes a single beam, and is "driven" by an
    externally-provided sequence of AssembledFrames (e.g. from class Acquisition).

    Usage is simple, but note warnings and stream semantics below::

        import cupy as cp

        # 'config' has type DedispersionConfig
        od = OfflineDedisperser(config)

        # loop over time chunks in single beam
        with cp.cuda.Stream():
            for frame in frames:
                # 'snrmap' has type FrbSnrMap.
                # WARNING: don't use output arrays outside their context manager, or
                # you'll get a silent race condition!! (The next call to dedisperse()
                # overwrites them.)
                with od.dedisperse(frame) as snrmap:
                    snr = max(float(cp.asarray(snrmap.coarse_snr[t]).max())
                              for t in range(od.ntrees))
                    print(f'max snr in chunk = {snr}')
    
    All calls to dedisperse() must be on the same cupy stream. The default stream also works,
    but then a chunk takes about 1.5 times as long (see :class:`GpuDedisperser`, "Speed").

    The first call to dedisperse() does a lot of initialization, including
    initializing attributes config / nfreq / nt_in / ntrees / trees / plan / dd.
    """

    def __init__(self, config, cuda_device_id=0):
        # Set by the first dedisperse() call: cupy's current stream, and the cupy.cuda.Device.
        # All later calls must be on the same stream. (As long as we keep the stream object,
        # no other stream can get the same handle.)
        self._stream = None
        self._device = None

        self.original_config = config
        self.config = None
        self.cuda_device_id = cuda_device_id
        self.dtype = config.dtype   # not metadata-dependent; known immediately

        # Pipeline objects: built lazily on the first dedisperse() (see _initialize).
        self.plan = None
        self.dd = None
        self.dqk = None
        self.nfreq = None
        self.nt_in = None
        self.ntrees = None
        self.trees = None

        # Metadata captured from the first frame + checked against later frames.
        self.zone_nfreq = None
        self.zone_nfreq_coarse = None
        self.zone_freq_edges = None
        self.dt_ns_per_seq = None
        self.seq_per_frb_time_sample = None
        self.time_sample_ms = None
        self.noise_variance = None
        self.unix_ns_at_seq_0 = None
        self.beamset = None

        # Per-frame invariants captured from the first frame (see dedisperse()).
        self._beam_id = None        # all frames must have this beam_id
        self._initial_tci = None    # time_chunk_index of the first frame

        self._seq_id = 0            # next chunk's seq_id (== chunk index)

        # Set (to the exception) when a dedisperse() call raises; all later
        # dedisperse() calls then fail fast -- see the latch in dedisperse().
        self._failed = None

    def __del__(self):
        # Our arrays must not be freed while the GPU still uses them, e.g. if the caller's
        # with-block raised an exception right after the launch.
        if self._device is not None:
            self._device.synchronize()

    def _initialize(self, md):
        """Build the plan + dedisperser from the first frame's metadata 'md' (an XEngineMetadata).

        The metadata is authoritative for the frequency-zone structure and time
        sampling, so those config fields are overwritten before the plan is built.
        """
        import cupy as cp

        self.config = self.original_config.clone()
        self.config.beams_per_gpu = 1
        self.config.beams_per_batch = 1
        self.config.num_active_batches = 1
        self.config.zone_nfreq = list(md.zone_nfreq)
        self.config.zone_nfreq_coarse = list(md.zone_nfreq_coarse)
        self.config.zone_freq_edges = list(md.zone_freq_edges)
        # FRB time-sample length (ms) implied by the metadata's seq timing.
        self.config.time_sample_ms = md.dt_ns_per_seq * md.seq_per_frb_time_sample / 1.0e6
        self.config.validate()

        self.plan = DedispersionPlan(self.config)
        self.nfreq = self.plan.nfreq
        self.nt_in = self.plan.nt_in
        self.ntrees = self.plan.ntrees
        self.trees = self.plan.trees

        self.dd = GpuDedisperser(self.plan, self.cuda_device_id)

        # Dummy-mode allocators (capacity < 0): each internal array gets its own
        # allocation. Simplest correct choice for an offline one-shot run.
        gpu_alloc = BumpAllocator(ksgpu.af_gpu | ksgpu.af_zero, -1)
        host_alloc = BumpAllocator(ksgpu.af_rhost | ksgpu.af_zero, -1)

        # One copy of each array is enough, since all chunks are on the same stream.
        self._input = gpu_alloc.allocate_array(self.dtype, (1, self.nfreq, self.nt_in))

        # Analytic peak-finding weights from the per-channel noise variances, so
        # coarse_snr comes out as an SNR.
        fv = np.ascontiguousarray(md.get_channel_variances(), dtype=np.float64)
        assert fv.shape == (self.nfreq,), (fv.shape, self.nfreq)
        self._weights = [cp.asarray(w) for w in compute_detrender_free_weights(self.plan, fv)]

        self._snrmap = FrbSnrMap.make_unallocated(self.plan, 1)
        self._snrmap.allocate(gpu_alloc)

        # Must come after the arrays above, since it waits until the GPU has zeroed them too, and until
        # the weights have been copied. (Otherwise, this could happen after the first chunk was launched.)
        self.dd.allocate(gpu_alloc, host_alloc)

        # int4 -> float16 dequantizer (single beam).
        self.dqk = GpuDequantizationKernel(self.dtype, 1, self.nfreq, self.nt_in)

        # Capture the metadata that later frames must match.
        self.zone_nfreq = list(md.zone_nfreq)
        self.zone_nfreq_coarse = list(md.zone_nfreq_coarse)
        self.zone_freq_edges = list(md.zone_freq_edges)
        self.dt_ns_per_seq = md.dt_ns_per_seq
        self.seq_per_frb_time_sample = md.seq_per_frb_time_sample
        self.time_sample_ms = self.config.time_sample_ms
        self.noise_variance = list(md.noise_variance)
        self.unix_ns_at_seq_0 = md.unix_ns_at_seq_0
        self.beamset = md.beamset

    def _check_metadata(self, md):
        """Check a subsequent frame's metadata against the first frame's."""
        assert list(md.zone_nfreq) == self.zone_nfreq, \
            (list(md.zone_nfreq), self.zone_nfreq)
        assert list(md.zone_nfreq_coarse) == self.zone_nfreq_coarse, \
            (list(md.zone_nfreq_coarse), self.zone_nfreq_coarse)
        assert list(md.zone_freq_edges) == self.zone_freq_edges, \
            (list(md.zone_freq_edges), self.zone_freq_edges)
        # dt_ns_per_seq + seq_per_frb_time_sample determine time_sample_ms; checking
        # the two integer fields is stricter than checking their product.
        assert md.dt_ns_per_seq == self.dt_ns_per_seq, \
            (md.dt_ns_per_seq, self.dt_ns_per_seq)
        assert md.seq_per_frb_time_sample == self.seq_per_frb_time_sample, \
            (md.seq_per_frb_time_sample, self.seq_per_frb_time_sample)
        assert list(md.noise_variance) == self.noise_variance, \
            (list(md.noise_variance), self.noise_variance)
        # Same acquisition + beamset for the whole stream.
        assert md.unix_ns_at_seq_0 == self.unix_ns_at_seq_0, \
            (md.unix_ns_at_seq_0, self.unix_ns_at_seq_0)
        assert md.beamset == self.beamset, (md.beamset, self.beamset)

    @contextmanager
    def dedisperse(self, frame):
        """Dedisperse one time chunk; yield its FrbSnrMap as a context manager.
        
        WARNING: don't use output arrays outside their context manager, or
        you'll get a silent race condition!! (The next call to dedisperse()
        overwrites them.)

        Stream semantics: dedisperse() queues all GPU work on cupy's current stream, and
        the yielded outputs are ready on that stream. The first call determines the
        stream. A later call with another current stream (or CUDA device) raises a
        RuntimeError before anything is changed, so it can be repeated on the right one.

        With "normal" cupy usage you shouldn't need to worry about race conditions,
        but if you use multiple streams or asynchronous copies, then you may need to
        synchronize. For example, cupy's arr.get() / cp.asnumpy() are fine, but if
        you call arr.get(blocking=False) then you must synchronize the stream before
        reading the numpy array. If you use the outputs on another stream, then the other
        stream must wait for this one before it reads them, and this one must wait for the
        other before you exit the context manager.

        The first call to dedisperse() does a lot of initialization, including
        initializing attributes config / nfreq / nt_in / ntrees / trees / plan / dd.

        The yielded FrbSnrMap's ichunk_fpga_based is frame.time_chunk_index, and its
        ichunk_zero_based counts chunks from the first frame.

        If a dedisperse() call raises for any other reason -- from the GPU pipeline,
        from the caller's with-block, or from a frame-sequencing assert -- the
        OfflineDedisperser must be DISCARDED: every later call raises RuntimeError
        pointing back at the original error. Construct a fresh OfflineDedisperser to
        continue.
        """
        import cupy as cp

        # A previous dedisperse() call raised: fail with the root cause (see the
        # 'except' below).
        if self._failed is not None:
            raise RuntimeError(
                "OfflineDedisperser: a previous dedisperse() call raised "
                f"({self._failed!r}); internal state may be out of sync -- "
                "construct a fresh OfflineDedisperser") from self._failed

        device = cp.cuda.runtime.getDevice()
        if device != self.cuda_device_id:
            raise RuntimeError(f"OfflineDedisperser.dedisperse(): the current CUDA device is {device}, "
                               f"expected {self.cuda_device_id} (the constructor's cuda_device_id)")

        stream = cp.cuda.get_current_stream()
        if (self._stream is not None) and (stream.ptr != self._stream.ptr):
            raise RuntimeError("OfflineDedisperser.dedisperse(): cupy's current stream is "
                               f"{stream}, but the first call was on {self._stream}. "
                               "All calls must be on the same stream")

        md = frame.metadata
        assert md is not None, "OfflineDedisperser: frame.metadata is None"
        # A single-beam ASDF frame projects its metadata to a length-1 beam list.
        assert list(md.beam_ids) == [frame.beam_id], \
            (f"OfflineDedisperser: frame.metadata.beam_ids {list(md.beam_ids)} "
             f"!= [frame.beam_id] ([{frame.beam_id}])")

        try:
            if self.dd is None:
                self._beam_id = frame.beam_id
                self._initial_tci = frame.time_chunk_index
                self._stream = stream
                self._device = cp.cuda.Device(self.cuda_device_id)
                self._initialize(md)
            else:
                # Consecutive frames must be the same beam and adjacent in time (the
                # dedisperser is a streaming engine, so a gap or reordering would splice
                # non-adjacent chunks). Independent of how the frames were enumerated.
                assert frame.beam_id == self._beam_id, \
                    f"OfflineDedisperser: beam_id changed mid-stream ({frame.beam_id} != {self._beam_id})"
                expected_tci = self._initial_tci + self._seq_id
                assert frame.time_chunk_index == expected_tci, \
                    (f"OfflineDedisperser: non-consecutive time_chunk_index "
                     f"(got {frame.time_chunk_index}, expected {expected_tci})")
                self._check_metadata(md)

            assert frame.nfreq == self.nfreq, (frame.nfreq, self.nfreq)
            assert frame.ntime == self.nt_in, (frame.ntime, self.nt_in)

            # The plan has one beam, so there is one batch per chunk (ibatch=0).
            ichunk = self._seq_id

            # A new FrbSnrMap object with this chunk's indices, but always the same arrays.
            # (initial_chunk is chosen so that ichunk_fpga_based == time_chunk_index.)
            snrmap = self._snrmap.get_batch(ichunk, nbatches=1, beams_per_batch=1, initial_chunk=self._initial_tci)
            assert snrmap.ichunk_fpga_based == frame.time_chunk_index, \
                (snrmap.ichunk_fpga_based, frame.time_chunk_index)

            # Upload this chunk's quantized data to the GPU (with a length-1 beam axis),
            # dequantize it, and dedisperse it.
            data_gpu = cp.asarray(np.asarray(frame.data))[None]             # (1, nfreq, nt_in/2) uint8
            scoff_gpu = cp.asarray(np.asarray(frame.scales_offsets))[None]  # (1, nfreq, mpc, 2) float16
            self.dqk.launch(self._input, scoff_gpu, data_gpu, stream=stream)
            self.dd.launch(self._input, self._weights, snrmap.coarse_snr, snrmap.argmax_token, None,
                           ichunk, 0, stream=stream)
            self._seq_id += 1

            # The caller reads 'snrmap' on the same stream, so nothing needs to be synchronized:
            # neither here, nor before the next chunk overwrites it.
            yield snrmap
        except BaseException as e:
            # After most errors, we can't continue: a partial _initialize() leaves self.dd
            # without memory or weights, GpuDedisperser.launch() stops the dedisperser if it
            # throws, and a sequencing assert means that the frame stream itself is broken. An
            # exception in the caller's with-block is harmless, but the rule is simpler
            # without an exception. So remember the error, and let later calls fail with a
            # clear message (see the _failed check above).
            self._failed = e
            raise
