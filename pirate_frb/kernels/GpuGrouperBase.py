"""GpuGrouperBase method injections (+ re-export of the pybind11 class)."""

import ksgpu
from ..pirate_pybind11 import GpuGrouperBase


@ksgpu.inject_methods(GpuGrouperBase)
class GpuGrouperBaseInjections:
    # No class docstring here: GpuGrouperBase's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). This injector adds a stream argument for
    # process_batch() and flush(), which the subclasses (GpuBowtieGrouper, PythonGrouper)
    # inherit.

    # Save references to the C++ methods, which take a raw stream pointer.
    _cpp_process_batch = GpuGrouperBase.process_batch
    _cpp_flush = GpuGrouperBase.flush

    def process_batch(self, batch, zeroed_scratch, stream=None):
        """Process one batch: the next chunk of the next batch of beams.

        Queues the grouper's GPU work on ``stream``. GpuBowtieGrouper returns at once (its
        list arrives later), and blocks only if its event thread is a few calls behind. A
        PythonGrouper returns once the work has finished and the list has been handed off.
        The call's list goes to the sifter client, or to :meth:`get_events`. Raises after
        :meth:`flush`, and if the grouper was stopped by an error.

        Parameters
        ----------
        batch : FrbSnrMap
            One batch of beams (``plan.beams_per_batch``), with the plan's dtype and tree
            shapes, on the GPU (e.g. from ``FrbSnrMap.from_arrays()``). Its seq_id,
            ``ichunk_zero_based * nbatches + ibeam // beams_per_batch``, must be the next one
            (0, 1, 2, ...), and ``ichunk_fpga_based - ichunk_zero_based`` must equal the
            grouper's ``initial_chunk``. Never written. Its arrays must be ready on ``stream``
            (see below), and must stay unchanged until the work queued on ``stream`` has
            finished (for instance, until :meth:`get_events` has returned this call's list).
        zeroed_scratch : cupy.ndarray
            uint64, shape ``(zeroed_scratch_nelts,)``, zeroed once (e.g. by
            ``cupy.zeros()``) and never written by the caller afterwards. One per stream in
            use at once. Must be ready on ``stream``.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use, on the grouper's GPU. If None, uses current cupy stream.

        Notes
        -----
        "Ready on ``stream``" means that the GPU work that writes an array was queued on
        ``stream``, or that ``stream`` waits for it. Nothing in this call waits for work on
        another stream. So this is a race condition::

            with A:
                coarse_snr = [cp.asarray(x) for x in ...]    # queued on stream A
                batch = FrbSnrMap.from_arrays(coarse_snr, ...)
            grouper.process_batch(batch, zeroed_scratch, stream=B)

        Either use one stream for everything, or wait before the call, e.g. with
        ``A.synchronize()``. (An exception: ordinary streams, i.e. without
        ``non_blocking=True``, always wait for cupy's default stream.)
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()

        self._cpp_process_batch(batch, zeroed_scratch, stream.ptr)

    def flush(self, scratch_batch, zeroed_scratch, stream=None):
        """End the stream, reporting the events that the grouper is still holding back.

        Processes ``flush_nchunks`` chunks of zeros (one :meth:`process_batch` call per batch),
        which report those events. Then :meth:`get_events` returns those calls' lists, followed
        by None.

        Must come after a whole chunk (every batch of the last chunk). Afterwards,
        process_batch() and flush() raise.

        Parameters
        ----------
        scratch_batch : FrbSnrMap
            One batch with the plan's shapes and dtype, on the GPU, each array contiguous.
            flush() zeroes it on ``stream``, and its metadata (chunk, beam) is ignored. If
            ``flush_nchunks`` is 0, it is unused. Earlier work on its arrays must be finished,
            or on ``stream``.
        zeroed_scratch : cupy.ndarray
            As in :meth:`process_batch`.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use, on the grouper's GPU. If None, uses current cupy stream.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()

        self._cpp_flush(scratch_batch, zeroed_scratch, stream.ptr)
