"""GpuBowtieGrouper method injections (+ re-export of the pybind11 class)."""

import ksgpu
from ..pirate_pybind11 import GpuBowtieGrouper


@ksgpu.inject_methods(GpuBowtieGrouper)
class GpuBowtieGrouperInjections:
    # No class docstring here: GpuBowtieGrouper's docstring lives in the pybind11
    # binding (option 1 in notes/docstrings.md); this injector adds a stream
    # argument for process_batch() and flush().

    # Save references to the C++ methods, which take a raw stream pointer.
    _cpp_process_batch = GpuBowtieGrouper.process_batch
    _cpp_flush = GpuBowtieGrouper.flush

    def process_batch(self, batch, zeroed_scratch, stream=None):
        """Process one batch: the next chunk of the next batch of beams (async).

        Queues the grouper's kernels on ``stream`` and returns. The call's events arrive
        later, through :meth:`get_events`. Blocks only if the grouper's event thread is a
        few calls behind. Raises after :meth:`flush`, and if the grouper was stopped by an
        error.

        Parameters
        ----------
        batch : FrbSnrMap
            One batch of beams (``plan.beams_per_batch``), with the plan's dtype and tree
            shapes, on the GPU (e.g. from ``FrbSnrMap.from_arrays()``). Its seq_id,
            ``ichunk_zero_based * nbatches + ibeam // beams_per_batch``, must be the next one
            (0, 1, 2, ...), and ``ichunk_fpga_based - ichunk_zero_based`` must equal the
            grouper's ``initial_chunk``. Never written. Its arrays must stay unchanged until
            the work queued on ``stream`` has finished (for instance, until
            :meth:`get_events` has returned this call's list).
        zeroed_scratch : cupy.ndarray
            uint64, shape ``(zeroed_scratch_nelts,)``, zeroed once (e.g. by
            ``cupy.zeros()``) and never written by the caller afterwards. One per stream in
            use at once.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use, on the grouper's GPU. If None, uses current cupy stream.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()

        self._cpp_process_batch(batch, zeroed_scratch, stream.ptr)

    def flush(self, scratch_batch, zeroed_scratch, stream=None):
        """End the stream: process ``flush_nchunks`` chunks of zeros (one
        :meth:`process_batch` call per batch), which report the cells that are still
        undecided. Then :meth:`get_events` returns those calls' lists, followed by None.

        Must come after a whole chunk (every batch of the last chunk). Afterwards,
        process_batch() and flush() raise.

        Parameters
        ----------
        scratch_batch : FrbSnrMap
            One batch with the plan's shapes and dtype, on the GPU, each array contiguous.
            flush() zeroes it on ``stream``, and its metadata (chunk, beam) is ignored.
        zeroed_scratch : cupy.ndarray
            As in :meth:`process_batch`.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use, on the grouper's GPU. If None, uses current cupy stream.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()

        self._cpp_flush(scratch_batch, zeroed_scratch, stream.ptr)
