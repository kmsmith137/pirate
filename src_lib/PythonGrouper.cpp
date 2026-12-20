#include "../include/pirate/PythonGrouper.hpp"

#include <stdexcept>

#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>   // CUDA_CALL()

using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif


PythonGrouper::PythonGrouper(const Params &params, long flush_nchunks_) :
    GpuGrouperBase(params)
{
    if (!xmd)
        throw runtime_error("PythonGrouper: the X-engine metadata (xmd) is required");

    xassert_ge(flush_nchunks_, 0L);
    this->flush_nchunks = flush_nchunks_;
    this->zeroed_scratch_nelts = 0;
}


void PythonGrouper::set_flush_nchunks(long flush_nchunks_)
{
    xassert_ge(flush_nchunks_, 0L);

    // Under the mutex: flush() sets 'flushed' under it, before it reads flush_nchunks.
    std::lock_guard<std::mutex> lock(mutex);

    if ((next_seq_id > 0) || flushed)
        throw runtime_error("PythonGrouper: flush_nchunks can only be set before the first process_batch() or flush()");

    this->flush_nchunks = flush_nchunks_;
}


void PythonGrouper::allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator)
{
    // Nothing to allocate (resource_tracker stays empty).
}


void PythonGrouper::_process_batch(const FrbSnrMap &batch, long seq_id, const Array<ulong> &zeroed_scratch, cudaStream_t stream)
{
    FrbEventList events = _call_python(batch, stream);

    // The hook's GPU work must finish before process_batch() returns: the caller may overwrite
    // the batch as soon as it does (see "Overwriting a batch" in GpuGrouperBase.hpp).
    CUDA_CALL(cudaStreamSynchronize(stream));

    _put_events(events);
}


}  // namespace pirate
