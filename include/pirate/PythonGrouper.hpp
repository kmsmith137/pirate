#ifndef _PIRATE_PYTHON_GROUPER_HPP
#define _PIRATE_PYTHON_GROUPER_HPP

#include "GpuGrouperBase.hpp"

namespace pirate {
#if 0
}  // editor auto-indent
#endif


// PythonGrouper: a GpuGrouperBase whose work is done by a python subclass (e.g.
// pirate_frb.ToyGrouper). Synchronous: process_batch() calls the python hook, waits for the GPU
// work that it queued, and hands off its event list before returning. The python class
// docstring (pirate_frb/kernels/PythonGrouper.py) says how to write a subclass.
//
// In C++ the class is abstract: the pybind11 binding (src_pybind11/pirate_pybind11_kernels.cpp)
// implements _call_python() in a trampoline class, which python subclasses derive from. A
// python exception from the hook stops the grouper with a C++ copy of its text (a
// std::runtime_error), and propagates unchanged to the process_batch() caller: later calls
// raise the copy.
//
// Stoppable class, with its stop-pattern state in GpuGrouperBase. Entry points: those of
// GpuGrouperBase. allocate() does nothing (and isn't an entry point: it doesn't check the
// stopped state).

struct PythonGrouper : public GpuGrouperBase
{
    // params.xmd is required (the python side converts events with it). 'flush_nchunks' is the
    // number of chunks of zeros that flush() processes: 0 for a grouper that decides each chunk
    // as it arrives, more for one that holds events back (GpuGrouperBase "End of stream").
    PythonGrouper(const Params &params, long flush_nchunks);

    // Sets flush_nchunks (>= 0). For a python subclass whose flush_nchunks depends on its config:
    // it can pass 0 to the constructor, then set the real value in its own constructor. Throws
    // after the first process_batch() or flush().
    void set_flush_nchunks(long flush_nchunks);

    // Allocates nothing: a python grouper allocates its own memory (e.g. with cupy). Optional
    // before process_batch().
    void allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator) override;

protected:
    // Calls _call_python(), synchronizes 'stream' (the GPU work that the hook queued), then hands
    // off the list (GpuGrouperBase::_put_events(), which checks its coverage). Ignores
    // 'zeroed_scratch' (zeroed_scratch_nelts is 0).
    void _process_batch(const FrbSnrMap &batch, long seq_id,
                        const ksgpu::Array<ulong> &zeroed_scratch, cudaStream_t stream) override;

    // Implemented by the binding's trampoline class, which takes the GIL and calls the python
    // side. Returns the batch's event list, with coverage. Called with no mutex held.
    virtual FrbEventList _call_python(const FrbSnrMap &batch, cudaStream_t stream) = 0;
};


}  // namespace pirate

#endif // _PIRATE_PYTHON_GROUPER_HPP
