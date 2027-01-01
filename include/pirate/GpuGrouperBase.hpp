#ifndef _PIRATE_GPU_GROUPER_BASE_HPP
#define _PIRATE_GPU_GROUPER_BASE_HPP

#include "FrbSnrMap.hpp"
#include "FrbEventList.hpp"       // by-value members (the event queue), and get_events()
#include "GrouperConfig.hpp"      // by-value members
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
// (an FrbSnrMap) per process_batch() call, and produces FrbEventLists. Subclasses:
//
//   - GpuBowtieGrouper (GpuBowtieGrouper.hpp) runs in this process, on the caller's stream.
//   - PythonGrouper (PythonGrouper.hpp) calls a python subclass's hook, synchronously.
//   - GpuExternalGrouper (GpuExternalGrouper.hpp) forwards each batch to a grouper process,
//     which produces the events itself.
//
// FrbServer's processing thread calls a grouper after each GpuDedisperser::launch(), on the same
// stream. FrbGrouperServer::run() calls one in a grouper process.
//
// Calls:
//
//   - process_batch() is called once per batch, in seq_id order (checked).
//   - The stream ends with ONE flush() call (see "End of stream" below), which may be omitted
//     if nobody needs the tail's events or the end signal.
//   - Calls made from different threads must be serialized by the caller.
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
// Overwriting a batch. process_batch() never writes its input batch. A caller may overwrite
// batch seq_id (or reuse its memory) once both:
//
//   (a) GPU side: the work that process_batch() queued on its stream has finished, or the
//       caller's own stream waits for it;
//   (b) host side: wait_until_released(seq_id) has returned.
//
// With a ring of batch slots, (a) is automatic if a slot is always used on the same stream.
//
// For GpuBowtieGrouper, (b) is immediate. For GpuExternalGrouper, (a) is immediate, since
// process_batch() queues no GPU work that reads the batch.
//
// Events. A grouper hands off each FrbEventList it produces (GpuGrouperBase::_put_events()):
//
//   - Exactly one list per process_batch() call, including the calls that flush() makes, in
//     call (seq_id) order. Each list's coverage (FrbEventList::set_coverage()) is the call's
//     absolute chunk (ichunk_zero_based + initial_chunk) and the batch's beams, even if its
//     events come from earlier data (as the bowtie's do). _put_events() checks this, and a
//     missing, extra or out-of-order list stops the grouper. FrbSifterClient requires this
//     order. (GpuExternalGrouper makes no lists: the grouper process makes the events.)
//   - A chunk's lists all have a coarse_snr_max, or none does (FrbSifterClient requires this
//     too). _put_events() checks it, so that a grouper that breaks it fails offline as well.
//   - With a sifter client (Params::sifter_client), each list goes to
//     FrbSifterClient::send_events(), which doesn't block, and copies its input. Its errors
//     (e.g. a full queue) stop the grouper, and the next process_batch() rethrows them.
//   - Without one, lists go onto an unbounded queue, which get_events() reads, so someone
//     must call get_events().
//
// End of stream. A grouper may hold back events until it has seen later data (the bowtie
// decides a cell only once all of its neighbours have arrived). flush() releases them by
// processing 'flush_nchunks' more chunks, of zeros, with ordinary process_batch() calls, then
// ends the stream: get_events() returns std::nullopt once the lists of every call have been
// delivered.
//
// Chunk lines. With 'print_chunks' set, the grouper prints one line per chunk, after the chunk's
// last list (the offline tools and 'pirate_frb run grouper' turn it on):
//
//   beam 100  chunk 46  coarse_snr_max  31.20  events 1  best: snr 31.20  dm 1310.4  width 3.99 ms  band 400.0-800.0 MHz
//
//   - The label is "beam <id>" for a one-beam grouper, and "beamset <b>" otherwise (from 'xmd').
//   - "chunk" is the absolute chunk of the line's calls. Their events may have arrived earlier.
//   - coarse_snr_max is the largest over the chunk's lists ("none" if no list has one).
//   - "best:" is the event with the largest S/N (the first one, if tied), absent if there are no
//     events. A grouper with several beams adds the event's beam id ("  beam <id>").
//   - The chunks that flush() processes end with "  (flush)".
//
// With 'print_events' also set, the chunk's events follow its line, one per line, in the order
// of its lists (printed together with the line, so that nothing comes between them):
//
//     snr 31.20  dm 1310.40  width 3.99 ms  tree 1  band 400.0-800.0 MHz  fpga 51348180  utc 2026-12-29T14:01:49.310
//
// where "fpga" is the event's fpga_timestamp, "utc" is the same time, and a grouper with several
// beams adds the event's beam id ("  beam <id>").
//
// A line is printed before its chunk's last list is handed off, so output that a caller prints
// after get_events() returns that list comes after the line.
//
// Synchronous groupers. A subclass whose process_batch() waits for the GPU (e.g. PythonGrouper)
// works, but is slow if the calling thread also launches the dedisperser: then no later batch is
// queued during the wait.
//
// Teardown. Destroying a grouper doesn't wait for the GPU, which may still be using the grouper's
// memory. So the caller must wait for the GPU first (see GpuSyncGuard in utils.hpp).
//
// Stoppable class (notes/stoppable_class.md), with its stop-pattern state in the base class.
// Subclasses classify their own methods. In the base class, process_batch(), flush(),
// check(), get_events() and try_get_events() (the last two with a done value, see below) are entry
// points, and stop() is not.

struct GpuGrouperBase
{
    // Subclasses take any further arguments as constructor arguments.
    struct Params {
        // The plan supplies the beam layout and tree shapes that process_batch() checks its
        // input against.
        std::shared_ptr<DedispersionPlan> plan;

        // The grouper's config (its type and params), which the subclass checks with its own
        // validate_config(). If empty, the plan's (plan->config.grouper).
        GrouperConfig grouper;

        int cuda_device_id = -1;                          // required
        long initial_chunk = 0;                           // = (ichunk_fpga_based - ichunk_zero_based), for every batch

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
    GrouperConfig grouper_config;   // Params::grouper, or the plan's if that is empty
    int cuda_device_id = -1;
    long initial_chunk = 0;
    std::shared_ptr<XEngineMetadata> xmd;

    // Shared with the caller (e.g. run_server.py, which close()s it after FrbServer::stop()). A deliberate
    // exception to "stop() cascades to stoppable members" (notes/stoppable_class.md): stop() never
    // reaches the sifter client, even on an error. No grouper thread ever blocks in the client
    // (FrbSifterClient::send_events() doesn't block), and the owner's close() delivers the lists
    // already handed off, with a bounded wait. An error that is not the client's own (e.g. a
    // grouper bug) therefore doesn't drop the queued events, and isn't reported a second time as
    // a sifter-client error.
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
    // beams_per_batch), and every batch later passed to process_batch() must be one of its
    // slots. Default: does nothing. GpuExternalGrouper requires it, since it exports the ring to
    // the grouper process.
    virtual void init_ring(const FrbSnrMap &ring) { }

    // Entry point. Processes one batch: nbeams == beams_per_batch, and seq_id is
    // (ichunk_zero_based * nbatches + ibeam / beams_per_batch). Checks the batch against the
    // plan (_check_batch()) and that seq_id is the next one expected, then calls the subclass's
    // _process_batch(). Work starts when 'stream' reaches this point. 'zeroed_scratch' has shape
    // (zeroed_scratch_nelts,), on the GPU, and isn't used by any other call that may run at the
    // same time. Never writes the batch. See "Calls" and "Overwriting a batch" above. Throws
    // after flush().
    void process_batch(const FrbSnrMap &batch, const ksgpu::Array<ulong> &zeroed_scratch,
                       cudaStream_t stream);

    // Blocks until the grouper no longer reads batch 'seq_id', apart from the GPU work that
    // process_batch() queued on its stream. (See "Overwriting a batch" above.) Returns at once if
    // seq_id < 0. Default: returns at once.
    virtual void wait_until_released(long seq_id) { }

    // Entry point. Ends the stream (see "End of stream" above). Must come after a whole chunk
    // (all nbatches batches). Zeroes 'scratch_batch' (on 'stream'), processes flush_nchunks
    // chunks of it (one process_batch() call per batch, flush_nchunks * nbatches calls in all),
    // then ends the stream: get_events() returns std::nullopt once the lists of those calls are
    // delivered.
    //
    // 'scratch_batch' must be one batch (nbeams == beams_per_batch) with the plan's shapes and
    // dtype, on the GPU, each per-tree array contiguous, and not in use by any GPU work that
    // 'stream' doesn't already wait for. Its metadata (ichunk, ibeam) is ignored. The caller may
    // reuse it under the "Overwriting a batch" rules, for the last flush call. If
    // flush_nchunks == 0, 'scratch_batch' is unused, and may be an empty FrbSnrMap.
    //
    // After flush(), process_batch() and flush() throw. GpuExternalGrouper doesn't support
    // flush(), and throws.
    long flush_nchunks = 0;   // set by the subclass constructor
    void flush(const FrbSnrMap &scratch_batch, const ksgpu::Array<ulong> &zeroed_scratch,
               cudaStream_t stream);

    // If true, print one line per chunk (see "Chunk lines" above). Set with set_print_chunks(),
    // which throws after the first process_batch() or flush().
    bool print_chunks = false;
    void set_print_chunks(bool print_chunks);

    // If true, print_chunks also prints one line per event (without print_chunks, no effect). Set
    // with set_print_events(), which throws after the first process_batch() or flush(), or if
    // there is no 'xmd' (whose timing gives the events' UTC times).
    bool print_events = false;
    void set_print_events(bool print_events);

    // Blocking. Returns the next event list, or std::nullopt at the end of the stream (after the
    // lists of the last call made by flush()) or after a clean stop(), once the queue is empty.
    // Rethrows the error after an error stop. Throws if events go to the sifter client.
    virtual std::optional<FrbEventList> get_events();

    // Like get_events(), but waits at most 'timeout_ms' (a negative value waits forever).
    // Returns false if the time ran out, leaving 'out' unchanged. Otherwise it sets 'out' to what
    // get_events() would have returned, and returns true. For a caller that must do something
    // between waits: the python binding of get_events() checks for Ctrl-C.
    bool try_get_events(long timeout_ms, std::optional<FrbEventList> &out);

    // Non-blocking. Rethrows the saved error if the grouper has stopped, and otherwise does
    // nothing. For a caller with no batches to process: some groupers have background threads,
    // whose errors would otherwise reach the caller only at the next process_batch().
    void check();

    // Puts the grouper in the stopped state (the first caller sets 'error'), wakes all waiters,
    // and cascades to the subclass, through _on_stop() (but not to the sifter client: see
    // 'sifter_client'). Non-virtual: subclasses override _on_stop().
    void stop(std::exception_ptr e = nullptr) const;

protected:
    // Does the work of process_batch(), whose checks have passed. 'seq_id' is the batch's.
    virtual void _process_batch(const FrbSnrMap &batch, long seq_id,
                                const ksgpu::Array<ulong> &zeroed_scratch, cudaStream_t stream) = 0;

    // Called by flush(), after its process_batch() calls (if any). Arranges for get_events() to
    // report the end once the lists of every call have been delivered. Default:
    // _finish_events() (right for a grouper whose process_batch() delivers its lists before
    // returning). Subclasses that deliver lists asynchronously override it.
    virtual void _end_of_stream();

    // Hands off the list of the next call, in seq_id order (see "Events" above), and throws if
    // its coverage isn't that call's. Thread-safe. Default: the sifter client, or the queue that
    // get_events() reads.
    virtual void _put_events(const FrbEventList &events);

    // Marks the end of the stream, for get_events(). Throws unless every call has delivered its
    // list.
    void _finish_events();

    // Called once, by the first stop(), after the stopped state is set and with the mutex
    // released. Subclasses notify their own condition variables and cascade to their members.
    virtual void _on_stop(std::exception_ptr e) const { }

    // Helper for entry points: rethrows the saved error, or throws if stopped. Caller holds
    // 'mutex', and passes a class-qualified name, e.g. "GpuBowtieGrouper::process_batch".
    void _throw_if_stopped(const char *method_name);

    // Checks a batch against the plan (_check_batch_shapes(), then ibeam, and
    // ichunk_fpga_based - ichunk_zero_based == initial_chunk), and returns its seq_id. The call
    // order is checked by _advance_seq_id().
    long _check_batch(const FrbSnrMap &batch) const;

    // The part of _check_batch() that ignores the metadata: dtype, nbeams == beams_per_batch,
    // ntrees, per-tree shapes, and on the GPU.
    void _check_batch_shapes(const FrbSnrMap &batch) const;

    // Shared by process_batch() and GpuBowtieGrouper::process_batch_raw(): under 'mutex',
    // _throw_if_stopped(), throws if flushed, checks seq_id == next_seq_id, and advances it.
    void _advance_seq_id(long seq_id, const char *method_name);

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

    long next_seq_id = 0;       // the seq_id that process_batch() expects next; protected by 'mutex'
    long next_put_seq_id = 0;   // the seq_id whose list _put_events() expects next; protected by 'mutex'
    bool chunk_has_csm = false; // whether the current chunk's first list had coarse_snr_max; protected by 'mutex'
    bool flushed = false;       // set by flush(); protected by 'mutex'
    long flush_seq_id = -1;     // seq_id of flush()'s first call (-1 before flush()); protected by 'mutex'

    // The chunk line being accumulated (see "Chunk lines" above), over the lists of the current
    // chunk so far. Protected by 'mutex'.
    struct ChunkLine {
        long nevents = 0;
        bool has_csm = false;     // some list had a coarse_snr_max
        double csm_max = 0.0;
        bool has_best = false;    // the strongest event so far:
        double snr = 0.0, dm = 0.0, width_ms = 0.0, freq_lo_MHz = 0.0, freq_hi_MHz = 0.0;
        long beam_id = 0;
        std::string event_lines;  // only if print_events: each event's line, after a newline
    };
    ChunkLine chunk_line;

    // Adds the list of call 'seq_id' to 'chunk_line'. After the chunk's last list, returns the
    // chunk's line (and its events' lines, if print_events) and resets 'chunk_line'; otherwise
    // returns "". Caller holds 'mutex'.
    std::string _add_to_chunk_line(const FrbEventList &events, long seq_id);

    // Entry-point body. The public method stops the object if the body throws.
    void _flush(const FrbSnrMap &scratch_batch, const ksgpu::Array<ulong> &zeroed_scratch,
                cudaStream_t stream);
};


// Builds the C++ grouper that 'params.grouper' names (or the plan's grouper, if that is empty):
// today only GpuBowtieGrouper ('bowtie'), with GpuBowtieGrouper::create(params, nevent_slots).
// Throws for a python grouper type: python groupers run in a grouper process
// ('pirate_frb run grouper', fed by 'run server -x'), or offline.
std::shared_ptr<GpuGrouperBase> make_cpp_grouper(const GpuGrouperBase::Params &params, long nevent_slots = 0);


}  // namespace pirate

#endif // _PIRATE_GPU_GROUPER_BASE_HPP
