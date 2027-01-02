#ifndef _PIRATE_CUDA_STREAM_POOL_HPP
#define _PIRATE_CUDA_STREAM_POOL_HPP

#include <vector>
#include <memory>
#include <ksgpu/cuda_utils.hpp>

namespace pirate {
#if 0
}  // editor auto-indent
#endif


// CudaStreamPool: A collection of CUDA streams for GPU computation.
//
// Contains one stream for GPU->host copies, two streams for host->GPU copies,
// plus a configurable number of compute streams.
//
// CudaStreamPool is noncopyable and should always be accessed via shared_ptr.
// Use CudaStreamPool::create() to construct.


struct CudaStreamPool
{
    // Global ID to identify stream pool, obtained by incrementing thread-safe global variable.
    int pool_id = 0;
    int num_compute_streams = 0;
    
    // Streams for GPU<->host copies. In the names of the h2g streams, "low-priority" is cuda
    // priority 0, and "high-priority" is cuda priority (-1), but this doesn't seem to matter:
    // as far as we can tell, cuda ignores the stream priority for copies.
    //
    // However, having two h2g streams does help. Copies on the same stream run in order, so
    // if a copy waits for a kernel, then all copies behind it on the stream also wait.
    //
    //   - low_priority_h2g_stream: only for the GpuDedisperser's large ring buffer copies
    //     (Params::dd_h2g_stream). Each of these waits for a kernel that has only just been
    //     launched.
    //
    //   - high_priority_h2g_stream: for all other copies, i.e. the raw data, and the
    //     GpuDedisperser's early trigger copies (Params::et_h2g_stream).
    //
    // The caller of the GpuDedisperser passes these streams to it, in GpuDedisperser::Params. In a pipeline, the caller passes the pool to the
    // PipelineContext, and the dedisperser's transform does the rest.
    //
    // It's important that the early trigger copies are on the high-priority stream. On the
    // low-priority stream, the early trigger copy for each beam batch would be queued behind
    // the large copy for the next batch, and the h2g link would be idle for 15-20% of the time.
    // (Even if there are no early triggers, since an empty copy is still queued.)
    //
    // The g2h stream is only used for the GpuDedisperser's ring buffer copies
    // (Params::g2h_stream). These also wait for kernels that have only just been launched, so if
    // we ever need other g2h copies, they should probably get their own stream.

    ksgpu::CudaStreamWrapper g2h_stream;                // GPU to host
    ksgpu::CudaStreamWrapper low_priority_h2g_stream;   // Host to GPU
    ksgpu::CudaStreamWrapper high_priority_h2g_stream;  // Host to GPU
    
    // Compute streams (default priority = 0). For a GpuDedisperser, the pool should have one
    // compute stream per active batch, which its launches use in rotation.
    std::vector<ksgpu::CudaStreamWrapper> compute_streams;

    // Factory function to create a CudaStreamPool.
    // The num_compute_streams argument must be > 0.
    static std::shared_ptr<CudaStreamPool> create(
        int num_compute_streams, 
        int compute_stream_priority = 0
    );

    // Noncopyable.
    CudaStreamPool(const CudaStreamPool &) = delete;
    CudaStreamPool &operator=(const CudaStreamPool &) = delete;

private:
    // Private constructor - use CudaStreamPool::create() instead.
    CudaStreamPool(int num_compute_streams, int compute_stream_priority);
};


}  // namespace pirate

#endif // _PIRATE_CUDA_STREAM_POOL_HPP

