#ifndef _PIRATE_GPU_GROUPER_BASE_HPP
#define _PIRATE_GPU_GROUPER_BASE_HPP

#include "Dedisperser.hpp"        // GpuDedisperser::Outputs
#include "ResourceTracker.hpp"

#include <memory>
#include <exception>
#include <cuda_runtime.h>         // cudaStream_t
#include <ksgpu/Array.hpp>

namespace pirate {
#if 0
}  // editor auto-indent
#endif

struct DedispersionPlan;   // defined in DedispersionPlan.hpp
struct BumpAllocator;      // defined in BumpAllocator.hpp


// Per-call resources of a GpuGrouperBase. Allocated by the grouper (it knows the sizes), with
// GpuGrouperBase::allocate_workspace(), and owned by the caller. Two calls must not use the
// same workspace at the same time: use one per stream, or order the calls. Each call overwrites
// the outputs.
//
// A grouper that reports no events in-process (GpuGrouperBase::max_events_per_beam == 0) uses
// an empty workspace.

struct GpuGrouperWorkspace
{
    ksgpu::Array<ulong> scratch;       // zeroed at allocation; each call leaves it zeroed
    ksgpu::Array<uint> out_events;     // (beams_per_batch, K, 4): each beam's best events
    ksgpu::Array<uint> out_nevents;    // (beams_per_batch,): events decided, before truncation
};


// GpuGrouperBase: a GPU grouper, which takes one batch of dedisperser output (a
// GpuDedisperser::Outputs) per call, in order. Subclasses:
//
//   - GpuBowtieGrouper (GpuBowtieGrouper.hpp) runs in this process, on the caller's stream.
//   - GpuExternalGrouper (GpuExternalGrouper.hpp) forwards each batch to a grouper process.
//
// Ownership: the grouper owns its persistent state (e.g. the bowtie's history ring). The caller
// owns everything per call: the CUDA stream, a Workspace, and the ordering of calls.
// GpuDedisperser can own a grouper and drive it (see GpuDedisperser::Params::grouper).
//
// Overwriting a batch. A caller may overwrite batch seq_id (or reuse its memory) once both:
//
//   (a) GPU side: the work that launch() queued on its stream has finished, or the caller's own
//       stream waits for it;
//   (b) host side: wait_until_released(seq_id) has returned.
//
// For GpuBowtieGrouper, (b) is immediate. For GpuExternalGrouper, (a) is immediate, since
// launch() queues no GPU work that reads the batch. A caller who uses only GpuBowtieGrouper
// can therefore ignore (b) and just order streams.

struct GpuGrouperBase
{
    // The plan supplies the beam layout and tree shapes that launch() checks its input
    // against. (Only GpuBowtieGrouper reads the plan's grouper_* params.)
    GpuGrouperBase(const std::shared_ptr<DedispersionPlan> &plan);
    virtual ~GpuGrouperBase() = default;

    // Noncopyable, nonmoveable.
    GpuGrouperBase(const GpuGrouperBase &) = delete;
    GpuGrouperBase &operator=(const GpuGrouperBase &) = delete;
    GpuGrouperBase(GpuGrouperBase &&) = delete;
    GpuGrouperBase &operator=(GpuGrouperBase &&) = delete;

    std::shared_ptr<DedispersionPlan> plan;
    long total_beams = 0;           // = plan->beams_per_gpu
    long beams_per_batch = 0;       // = plan->beams_per_batch
    long nbatches = 0;              // = total_beams / beams_per_batch
    long ntrees = 0;                // = plan->ntrees
    long max_events_per_beam = 0;   // K; 0 if the grouper reports no events in-process

    // GPU memory footprint of allocate() (the persistent state); per-call costs of launch().
    ResourceTracker resource_tracker;

    // GPU memory footprint of ONE allocate_workspace() call.
    ResourceTracker workspace_resource_tracker;

    using Workspace = GpuGrouperWorkspace;

    // Called once. Allocates the persistent state: exactly resource_tracker's gmem footprint.
    virtual void allocate(BumpAllocator &gpu_allocator) = 0;

    // Allocates one Workspace: exactly workspace_resource_tracker's gmem footprint. The
    // allocator must have flags af_gpu | af_zero. Default: an empty Workspace.
    virtual Workspace allocate_workspace(BumpAllocator &gpu_allocator) const { return {}; }

    // Optional. If called, it is called once, after allocate() and before the first launch().
    // 'ring' is the caller's buffer of batch slots (nbeams = nslots * beams_per_batch), and
    // every batch later passed to launch() must be one of its slots. Default: does nothing.
    // GpuExternalGrouper requires it, since it exports the ring to the grouper process.
    virtual void init_ring(const GpuDedisperser::Outputs &ring) { }

    // Processes one batch: nbeams == beams_per_batch, and seq_id is
    // (ichunk_zero_based * nbatches + ibeam / beams_per_batch). Calls must come in seq_id order
    // 0, 1, 2, ... (checked on the host). On the GPU, a batch's call for chunk i+1 must run
    // after its call for chunk i: same stream, or a CUDA event. Calls for different batches
    // may run concurrently, with different workspaces. Work starts when 'stream' reaches this
    // point. See "Overwriting a batch" above for when the batch may be overwritten.
    virtual void launch(const GpuDedisperser::Outputs &batch, Workspace &ws, cudaStream_t stream) = 0;

    // Blocks until the grouper no longer reads batch 'seq_id', apart from the GPU work that
    // launch() queued on its stream. (See "Overwriting a batch" above.) Returns at once if
    // seq_id < 0. Default: returns at once.
    virtual void wait_until_released(long seq_id) { }

    // End of stream. After the last launch() (for chunk nchunks-1), call flush() for ichunk =
    // nchunks, ..., nchunks + nflush - 1, with every ibatch in the usual order. Outputs and
    // ordering rules are as for launch(). (If nflush == 0, flush() must not be called.)
    // GpuExternalGrouper doesn't support flush(), and throws.
    long nflush = 0;
    virtual void flush(Workspace &ws, long ichunk, long ibatch, cudaStream_t stream) = 0;

    // Target of GpuDedisperser::stop()'s cascade (see notes/stoppable_class.md). Default: does
    // nothing, which suits a grouper with no threads and no blocking calls.
    virtual void stop(std::exception_ptr e = nullptr) const { }

protected:
    // Checks a batch against the plan (dtype, nbeams, ibeam, ntrees, per-tree shapes, on GPU)
    // and returns its seq_id. Call-order checks are left to the subclasses.
    long _check_batch(const GpuDedisperser::Outputs &batch) const;
};


}  // namespace pirate

#endif // _PIRATE_GPU_GROUPER_BASE_HPP
