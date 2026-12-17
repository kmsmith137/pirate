#ifndef _PIRATE_GPU_GROUPER_BASE_HPP
#define _PIRATE_GPU_GROUPER_BASE_HPP

#include "Dedisperser.hpp"        // GpuDedisperser::Outputs
#include "FrbEventList.hpp"       // by-value members (the event queue), and get_events()
#include "ResourceTracker.hpp"

#include <condition_variable>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <cuda_runtime.h>         // cudaStream_t
#include <ksgpu/Array.hpp>

namespace pirate {
#if 0
}  // editor auto-indent
#endif

struct DedispersionPlan;   // defined in DedispersionPlan.hpp
struct BumpAllocator;      // defined in BumpAllocator.hpp
struct XEngineMetadata;    // defined in XEngineMetadata.hpp
struct FrbSifterClient;    // defined in FrbSifterClient.hpp


// GpuGrouperBase: a GPU grouper. It consumes the dedisperser's output, one batch of beams
// (a GpuDedisperser::Outputs) per process_batch() call, and produces FrbEventLists. Subclasses:
//
//   - GpuBowtieGrouper (GpuBowtieGrouper.hpp) runs in this process, on the caller's stream.
//   - GpuExternalGrouper (GpuExternalGrouper.hpp) forwards each batch to a grouper process,
//     which produces the events itself.
//
// GpuDedisperser can own a grouper and drive it (see GpuDedisperser::Params::grouper).
//
// Calls:
//
//   - process_batch() is called once per batch, in seq_id order (checked). Then, if
//     flush_nchunks > 0, flush() is called for chunks nchunks, ..., nchunks + flush_nchunks - 1.
//   - Calls made from different threads must be serialized by the caller. (GpuDedisperser
//     calls process_batch() from the thread that calls its
//     release_input_and_launch_dd_kernels().)
//   - process_batch() may block for back-pressure (GpuBowtieGrouper blocks if its event thread
//     is 'nevent_slots' calls behind), but never for long in steady state.
//
// Ownership:
//
//   - The grouper owns its persistent state (e.g. the bowtie's history ring) and its event
//     output, and orders every access to them. That includes the order between a batch's
//     consecutive chunks, which may run on different streams.
//   - The caller owns the CUDA stream, the zeroed scratch array (one per stream that may be in
//     use at once, see 'zeroed_scratch_nelts'), the batch's memory, and the call order.
//
// Overwriting a batch. A caller may overwrite batch seq_id (or reuse its memory) once both:
//
//   (a) GPU side: the work that process_batch() queued on its stream has finished, or the
//       caller's own stream waits for it;
//   (b) host side: wait_until_released(seq_id) has returned.
//
// For GpuBowtieGrouper, (b) is immediate. For GpuExternalGrouper, (a) is immediate, since
// process_batch() queues no GPU work that reads the batch.
//
// Events. A grouper hands off each FrbEventList it produces (GpuGrouperBase::_put_events()):
//
//   - Every list has coverage (FrbEventList::set_coverage()), and lists come in seq_id order:
//     batch by batch, and every list of chunk i before any list of chunk i+1. FrbSifterClient
//     requires this order.
//   - With a sifter client (Params::sifter_client), each list goes to
//     FrbSifterClient::send_events(), which doesn't block, and copies its input. Its errors
//     (e.g. a full queue) stop the grouper, and the next process_batch() rethrows them.
//   - Without one, lists go onto an unbounded queue, which get_events() reads, so someone
//     must call get_events().
//
// End of stream. get_events() reports the end after the lists of the last flush() call. If
// flush_nchunks == 0, there is no flush() call, and only stop() ends the stream.
//
// Synchronous groupers. A subclass whose process_batch() waits for the GPU works, but attached to
// GpuDedisperser it stalls the thread that queues all of the dedisperser's GPU work (the
// caller of GpuDedisperser::release_input_and_launch_dd_kernels()).
//
// Stoppable class (notes/stoppable_class.md), with its stop-pattern state in the base class.
// Subclasses classify their own methods. In the base class, get_events() is an entry point
// (with a done value, see below), and stop() is not.

struct GpuGrouperBase
{
    // Subclasses take any further arguments as constructor arguments.
    struct Params {
        // The plan supplies the beam layout and tree shapes that process_batch() checks its
        // input against. (Only GpuBowtieGrouper reads the plan's grouper_* params.)
        std::shared_ptr<DedispersionPlan> plan;

        int cuda_device_id = -1;                          // required
        long initial_chunk = 0;                           // = GpuDedisperser::Params::initial_chunk

        // Needed to convert events to physical units. Must agree with the plan
        // (FrbEventList::check_metadata()). Whether it is required depends on the subclass.
        std::shared_ptr<XEngineMetadata> xmd;

        // Where the events go: the sifter client, or (if empty) get_events().
        std::shared_ptr<FrbSifterClient> sifter_client;
    };

    GpuGrouperBase(const Params &params);
    virtual ~GpuGrouperBase() = default;

    // Noncopyable, nonmoveable.
    GpuGrouperBase(const GpuGrouperBase &) = delete;
    GpuGrouperBase &operator=(const GpuGrouperBase &) = delete;
    GpuGrouperBase(GpuGrouperBase &&) = delete;
    GpuGrouperBase &operator=(GpuGrouperBase &&) = delete;

    // From Params, immutable.
    std::shared_ptr<DedispersionPlan> plan;
    int cuda_device_id = -1;
    long initial_chunk = 0;
    std::shared_ptr<XEngineMetadata> xmd;

    // Shared with the caller (e.g. FrbServer, which owns it and close()s it). A deliberate
    // exception to "stop() cascades to stoppable members" (notes/stoppable_class.md): only an
    // ERROR stop cascades to the sifter client, since a clean stop of the grouper must not
    // abandon messages that the owner's FrbSifterClient::close() would otherwise deliver.
    std::shared_ptr<FrbSifterClient> sifter_client;

    long total_beams = 0;           // = plan->beams_per_gpu
    long beams_per_batch = 0;       // = plan->beams_per_batch
    long nbatches = 0;              // = total_beams / beams_per_batch
    long ntrees = 0;                // = plan->ntrees

    // Footprint of allocate() (GPU and host memory), and per-call costs of process_batch().
    ResourceTracker resource_tracker;

    // Per-stream zeroed scratch: 'zeroed_scratch_nelts' uint64 words, zeroed at allocation and
    // never written by the caller afterwards (the grouper keeps whatever invariant it needs, e.g.
    // the bowtie resets its counters at the end of each call). 0 means the grouper needs no
    // scratch (pass an empty array).
    long zeroed_scratch_nelts = 0;

    // Called once. Allocates the grouper's persistent state: exactly resource_tracker's gmem
    // footprint from gpu_allocator, and its hmem footprint from host_allocator.
    virtual void allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator) = 0;

    // Optional. If called, it is called once, after allocate() and before the first
    // process_batch(). 'ring' is the caller's buffer of batch slots (nbeams = nslots *
    // beams_per_batch), and every batch later passed to process_batch() must be one of its slots. Default: does nothing.
    // GpuExternalGrouper requires it, since it exports the ring to the grouper process.
    virtual void init_ring(const GpuDedisperser::Outputs &ring) { }

    // Processes one batch: nbeams == beams_per_batch, and seq_id is
    // (ichunk_zero_based * nbatches + ibeam / beams_per_batch). Work starts when 'stream'
    // reaches this point. 'zeroed_scratch' has shape (zeroed_scratch_nelts,), on the GPU, and
    // isn't used by any other call that may run at the same time. See "Calls" and "Overwriting
    // a batch" above.
    virtual void process_batch(const GpuDedisperser::Outputs &batch, const ksgpu::Array<ulong> &zeroed_scratch,
                               cudaStream_t stream) = 0;

    // Blocks until the grouper no longer reads batch 'seq_id', apart from the GPU work that
    // process_batch() queued on its stream. (See "Overwriting a batch" above.) Returns at once if
    // seq_id < 0. Default: returns at once.
    virtual void wait_until_released(long seq_id) { }

    // End of stream. After the last process_batch() (for chunk nchunks-1), call flush() for
    // ichunk = nchunks, ..., nchunks + flush_nchunks - 1, with every ibatch in the usual order.
    // Same rules as process_batch(). (If flush_nchunks == 0, flush() must not be called.)
    // GpuExternalGrouper doesn't support flush(), and throws.
    long flush_nchunks = 0;
    virtual void flush(long ichunk, long ibatch, const ksgpu::Array<ulong> &zeroed_scratch,
                       cudaStream_t stream) = 0;

    // Blocking. Returns the next event list, or std::nullopt at the end of the stream (after the
    // lists of the last flush() call) or after a clean stop(), once the queue is empty. Rethrows
    // the error after an error stop. Throws if events go to the sifter client.
    virtual std::optional<FrbEventList> get_events();

    // Puts the grouper in the stopped state (the first caller sets 'error'), wakes all waiters,
    // and cascades: to the sifter client if 'e' is non-null (see 'sifter_client'), and to the
    // subclass, through _on_stop(). Non-virtual: subclasses override _on_stop().
    void stop(std::exception_ptr e = nullptr) const;

protected:
    // Hands off one list, which must have coverage. Thread-safe. Default: the sifter client, or
    // the queue that get_events() reads.
    virtual void _put_events(const FrbEventList &events);

    // Marks the end of the stream, for get_events().
    void _finish_events();

    // Called once, by the first stop(), after the stopped state is set and with the mutex
    // released. Subclasses notify their own condition variables and cascade to their members.
    virtual void _on_stop(std::exception_ptr e) const { }

    // Helper for entry points: rethrows the saved error, or throws if stopped. Caller holds
    // 'mutex', and passes a class-qualified name, e.g. "GpuBowtieGrouper::process_batch".
    void _throw_if_stopped(const char *method_name);

    // Checks a batch against the plan (dtype, nbeams, ibeam, ntrees, per-tree shapes, on GPU,
    // and ichunk_fpga_based - ichunk_zero_based == initial_chunk), and returns its seq_id.
    // Call-order checks are left to the subclasses.
    long _check_batch(const GpuDedisperser::Outputs &batch) const;

    // Stop-pattern state, shared with the subclasses ('mutable' since stop() is const -- see
    // notes/stoppable_class.md). Subclasses use the same mutex for their own state.
    mutable std::mutex mutex;
    mutable bool is_stopped = false;
    mutable std::exception_ptr error;

    // events_cv -- waiters: get_events() (predicate: event_queue nonempty, or events_finished,
    //   or stopped). Signaled on: _put_events() (notify_one: work-queue handoff),
    //   _finish_events() and stop() (notify_all).
    mutable std::condition_variable events_cv;
    std::deque<FrbEventList> event_queue;   // protected by 'mutex'
    bool events_finished = false;           // protected by 'mutex'
};


}  // namespace pirate

#endif // _PIRATE_GPU_GROUPER_BASE_HPP
