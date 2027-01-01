#ifndef _PIRATE_FRB_SERVER_HPP
#define _PIRATE_FRB_SERVER_HPP

#include "Receiver.hpp"
#include "AssembledFrame.hpp"
#include "DedispersionConfig.hpp"
#include "FileWriter.hpp"      // FileStream, validate_acqdir, make_acq_relpath
#include "XEngineMetadata.hpp"
#include "constants.hpp"       // inactive_file_stream_capacity, default_server_max_unprocessed_chunks

#include <ksgpu/Array.hpp>
#include <ksgpu/xassert.hpp>

#include <array>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// Forward declarations
namespace grpc { class Server; }

namespace pirate {
#if 0
}  // editor auto-indent
#endif


struct BumpAllocator;     // BumpAllocator.hpp (only shared_ptr<> members here)
struct DedispersionPlan;  // DedispersionPlan.hpp
struct GpuDedisperser;    // Dedisperser.hpp
struct GpuGrouperBase;    // GpuGrouperBase.hpp
struct CudaEventRingbuf;  // CudaEventRingbuf.hpp
struct FrbSearchService;  // defined in FrbServer.cpp
struct FrbGrouperClient;  // FrbGrouperClient.hpp (producer-side grouper connection)
struct FrbSifterClient;   // FrbSifterClient.hpp


// FrbServer: a thread-backed class that manages Receivers and an RPC service.
//
// Backing threads: one receiver thread per Receiver, a reaper thread, a
// processing thread, and a frame-finalizing thread (see below). These
// threads inherit their vcpu affinity from the caller
// of FrbServer::start(). Python callers should call FrbServer.start() within
// a ThreadAffinity context manager.
//
// FrbServer construction takes a DedispersionConfig (params.config_prefilled)
// whose five metadata-dependent members (zone_nfreq, zone_nfreq_coarse,
// zone_freq_edges, time_sample_ms, beams_per_gpu) will be overwritten by the processing
// thread once XEngineMetadata is available. The "filled" config is
// reachable as FrbServer::plan->config after the plan has been built.
//
// Once the plan exists, the processing thread also builds a GpuDedisperser, and
// what it needs: the CUDA streams, the arrays (raw data, dedispersion input,
// weights, output), and a grouper. Then 'plan', 'dedisperser', 'grouper',
// 'pf_weights', 'evrb_dq' and 'evrb_h2g' are published, i.e. assigned in one
// critical section, which also sets dedisperser_is_initialized.
//
// The grouper gets each output batch of the dedisperser. There are three modes:
//
//   - params.sifter_client set: the config's grouper, which must be a C++
//     grouper (make_cpp_grouper(), e.g. a GpuBowtieGrouper). It runs in this
//     process, and sends its events to the sifter through the client.
//   - params.grouper_client set: a GpuExternalGrouper, which forwards each
//     output batch to a grouper process, on its own threads.
//   - neither set: no grouper.
//
// processing_thread: after publishing, snapshots rb_curr = rb_processed once
// rb_initialized is true, then loops over (ichunk, ibatch, beam) doing a
// per-beam H2G copy of the assembled frame into a GPU array (bumping the local
// rb_curr), then per-batch dequantization, GpuDedisperser::launch() and
// GpuGrouperBase::process_batch(). It does NOT bump rb_processed. No other
// thread launches GPU work that uses the arrays or the grouper.
//
// frame_finalizing_thread: bridges H2G-copy completion (signaled via
// evrb_h2g) to the FrbServer ringbuf accounting. For each fired
// event it bumps rb_processed by beams_per_batch under 'mutex' and notifies
// reaper_cv / monitor_cv.
//
// Note that FrbServer::start() also spawns a grpc service with its own worker
// threads. These threads will be unpinned (default system-wide affinity), since
// they're spawned lazily by gRPC's runtime. This is fine for now, since all
// RPCs are "lightweight". (In the future, when we define "heavyweight" RPCs
// for e.g. injections, then we may want to look at gRPC's ResourceQuota and
// custom thread pool mechanisms.)


struct FrbServer
{
    struct Params {
        // Dedispersion config specified at construction.
        // Some members (zone_nfreq, zone_nfreq_coarse, zone_freq_edges, time_sample_ms,
        // beams_per_gpu) will be overwritten ("filled") later. (The "filled" DedispersionConfig
        // is available as FrbServer::plan->config.)
        DedispersionConfig config_prefilled;

        std::shared_ptr<BumpAllocator> host_allocator;
        std::shared_ptr<BumpAllocator> gpu_allocator;
        int cuda_device_id = -1;

        // Set to true if the caller shares 'host_allocator' with other
        // concurrent carvers (run_server shares it with the frame ring
        // buffer's SlabAllocator). Forwarded to
        // GpuDedisperser::Params::shared_host_allocator, which weakens an
        // exact footprint cross-check in GpuDedisperser::allocate() to an
        // inequality (the exact check fails spuriously under concurrent
        // carving). Leave false when host_allocator is dedicated to this
        // FrbServer (e.g. unit tests), to keep the exact check.
        bool shared_host_allocator = false;

        // All Receivers must share the same AssembledFrameAllocator.
        // AssembledFrameAllocator::time_samples_per_chunk must agree
        // with DedispersionConfig::time_samples_per_chunk.
        std::vector<std::shared_ptr<Receiver>> receivers;
        std::shared_ptr<FileWriter> file_writer;
        std::string rpc_server_address;
        int ringbuf_nchunks = 0;  // logical ring buffer length in time chunks

        // Minimum data-NIC MTU expected by the receiver. Used (only) on
        // the sender side: surfaced via the GetConfig RPC so a fake X-engine
        // sender can check that its outgoing NIC has MTU >= this value.
        int min_data_mtu = 1500;

        // Artificial per-frame delay injected by the processing thread,
        // in seconds. Used to simulate slow GPU processing for testing
        // the FakeXEngine pacing path; defaults to 0 (no delay).
        // Applied off-lock so receiver threads can keep advancing
        // rb_assembled during the "work".
        double processing_delay_sec = 0.0;

        // The FrbGrouperServer this server feeds, already constructed (and typically
        // pinged) by the caller and handed in -- the way receivers / file_writer
        // are. If set, the processing thread builds a GpuExternalGrouper around
        // it (see the top-of-file comment), which connects to the grouper once
        // X-engine data has arrived. Its address must be loopback (CUDA IPC
        // requires the grouper on the same physical GPU); the constructor
        // enforces this. At most one of grouper_client and sifter_client may be
        // set.
        std::shared_ptr<FrbGrouperClient> grouper_client;

        // If set, the processing thread builds the config's grouper in this process
        // (make_cpp_grouper(), e.g. a GpuBowtieGrouper), whose events go to this sifter client.
        // Requires a C++ grouper in config_prefilled (GrouperConfig::is_cpp_type()). At most one of
        // grouper_client and sifter_client may be set. The caller owns the client, and close()s it
        // after FrbServer::stop(), which delivers any messages still queued. FrbServer calls
        // send_configuration() once the plan exists, and stops the client only on an error stop.
        std::shared_ptr<FrbSifterClient> sifter_client;

        // If true, the processing thread skips ALL GPU work: data is not even
        // copied host->device, and no dequantization / dedispersion kernels are
        // launched. The receive/assemble/ringbuf/reaper pipeline still runs in
        // full (the processing thread still consumes frames from the ring buffer
        // so rb_processed advances normally). The dedisperser is still fully
        // constructed and allocated -- it is just never fed. This is an
        // infrequently used corner case (e.g. exercising the network/assembly
        // path with no GPU). It implies no grouper, so grouper_client and
        // sifter_client must both be null when this is set (constructor asserts).
        bool no_dedispersion = false;

        // If true, suppress the per-chunk "FrbServer: beamset=..." stdout line
        // (printed once per fully-processed chunk). Everything else is unaffected.
        // Set true by callers that would otherwise be swamped by per-chunk output
        // (e.g. the ephemeral test server, which assembles hundreds of chunks).
        bool quiet = false;

        // Keep-up bound, in time chunks: the server throws (error-stops) if
        // rb_assembled - rb_processed exceeds this many chunks, checked at
        // every rb_assembled advance. Exceeding it means the server is
        // falling behind the sender (or the input stream skipped far
        // ahead). Senders that outrun real time (e.g. test FakeXEngines)
        // must pace against the MonitorRingbuf stream: a paced sender with
        // lookahead <= max_unprocessed_chunks - 1 never trips the bound,
        // and skip jumps must be bounded against the live pacing view
        // (see FakeXEngine::get_rb_processed()). Validated: >= 4, and
        // <= ringbuf_nchunks - 2 (the latter makes the ring-capacity
        // assert in _receiver_thread_main unreachable for conforming
        // senders).
        long max_unprocessed_chunks = constants::default_server_max_unprocessed_chunks;
    };

    // Factory method (constructor is private).
    static std::shared_ptr<FrbServer> create(const Params &params);

    ~FrbServer();  // calls stop(), joins all backing threads (receivers, reaper,
                   // processing, frame-finalizing), then rpc_server->Wait()

    // Start/stop the Receivers and the RPC service.
    // Neither start() nor stop() calls rpc_server->Wait() or joins the receiver
    // threads (the destructor does both). Note that stop() is not fully
    // asynchronous: it calls rpc_server->Shutdown(), which blocks until
    // in-flight RPC handlers return (they exit promptly once the stop
    // cascades have run).
    void start();  // entry point
    void stop(std::exception_ptr e = nullptr) const;  // idempotent

    // Blocks until the server is stopped, or until 'timeout_ms' milliseconds
    // elapse (returning false in the latter case). If the server stopped due
    // to an error, rethrows the saved exception (the root cause); a clean
    // stop returns true.
    //
    // Before returning false, checks the grouper and the sifter client, and stops the
    // server if either has failed. Their errors otherwise reach the server only when it
    // has a batch or an event list for them, i.e. never, if no more data arrives.
    //
    // Intended to be called in a loop from python (hence the name): each call
    // returns to the interpreter within 'timeout_ms', so that Ctrl-C
    // (KeyboardInterrupt) is delivered promptly. The pybind11 binding
    // releases the GIL while blocked. See RunServer._wait_forever() in
    // pirate_frb/run_server.py.
    bool poll_from_python(int timeout_ms) const;

    Params params;
    std::shared_ptr<AssembledFrameAllocator> frame_allocator;

    std::unique_ptr<FrbSearchService> rpc_service;
    std::unique_ptr<grpc::Server> rpc_server;

    // Thread-backed class state (protected by mutex). The stop-pattern
    // members are 'mutable' since stop() is const (see notes/stoppable_class.md).
    //
    // One condition variable per wait-predicate (see the "Concurrency"
    // section of notes/cpp.md). stop() notify_all's all
    // six. (The rb_streamed advance deliberately notifies nothing -- no
    // wait predicate reads rb_streamed; see its declaration.)
    //
    // stop_cv -- waiters: poll_from_python() callers (predicate:
    //   is_stopped; timed). Signaled on: stop() only.
    //
    // rb_init_cv -- waiter: the processing thread's startup wait
    //   (predicate: rb_initialized, or stopped). Signaled on: the
    //   rb_initialized latch in the first receiver's init block (notify_all
    //   -- one-shot latch), and stop().
    //
    // assembled_cv -- waiter: the processing thread's inner loop
    //   (predicate: rb_curr < rb_assembled, or stopped). Signaled on:
    //   every frame insertion in _receiver_thread_main() (notify_one -- single
    //   waiter; this is the hottest notify in the server), and stop().
    //
    // dd_init_cv -- waiter: the frame_finalizing thread (predicate:
    //   dedisperser_is_initialized, or stopped). Signaled on: the dedisperser
    //   publish in the processing thread (notify_all -- one-shot latch), and
    //   stop().
    //
    // reaper_cv -- waiter: the reaper thread (predicate: rb_reaped <
    //   rb_processed, or stopped). Signaled on: every rb_processed advance
    //   in the frame_finalizing thread's Phase C (notify_one -- single
    //   waiter), and stop(). (Receiver frame insertions do NOT signal the
    //   reaper: they never make its predicate true.)
    //
    // monitor_cv -- waiters: MonitorRingbuf RPC handlers (predicate:
    //   rb_initialized && rb_processed != last_sent, or stopped; timed).
    //   Signaled on: every rb_processed advance (notify_all -- several
    //   handlers, each with its own last_sent), the rb_initialized latch
    //   (the predicate's first conjunct), and stop().
    mutable std::mutex mutex;
    mutable std::condition_variable stop_cv;
    mutable std::condition_variable rb_init_cv;
    mutable std::condition_variable assembled_cv;
    mutable std::condition_variable dd_init_cv;
    mutable std::condition_variable reaper_cv;
    mutable std::condition_variable monitor_cv;
    mutable bool is_stopped = false;
    mutable std::exception_ptr error;

    bool is_started = false;

    // Cached metadata pointer (canonical copy lives in the
    // AssembledFrameAllocator; this is the snapshot the FIRST receiver thread
    // captured when it sized frame_ringbuf). Set under 'mutex' by the first
    // receiver that completes its init block; null before that. Used by the
    // receiver's "is this the first init?" check; the reaper and RPC handlers
    // read metadata via frame_allocator->get_metadata() instead.
    //
    // freq_channels: always FREQUENCY-SCRUBBED (empty), inherited from the
    // frame_allocator's canonical copy.
    std::shared_ptr<const XEngineMetadata> metadata;

    // Maps (beam id) -> (position in metadata.beam_ids).
    std::unordered_map<long,int> beam_id_to_index;

    // The frame_ringbuf is initialized at the same time as the metadata.
    // Ring buffer has length (params.ringbuf_nchunks * metadata.get_nbeams()).
    std::vector<std::shared_ptr<AssembledFrame>> frame_ringbuf;

    // ----- Streams (StartStream / ShowStreams / CancelStream RPCs, and
    //       the anonymous streams behind WriteFiles future writes) -----

    // A "stream" (pirate::FileStream, defined in FileWriter.hpp): frames
    // matching (beam_ids x chunk range) are queued for disk writing by the
    // frame_finalizing_thread, at the moment each frame transitions from
    // "assembled" to "processed" (i.e. just before rb_processed advances
    // past it -- see the capture-hook comment in
    // _frame_finalizing_thread_main). Chunks already processed when the
    // stream was registered are NOT captured retroactively (that's
    // WriteFiles' job).

    // Protected by 'mutex'. Expired streams (chunk_last fully processed)
    // are deactivated lazily, by the frame_finalizing_thread's capture hook
    // and by the ShowStreams handler; CancelStream deactivates eagerly.
    std::vector<std::shared_ptr<FileStream>> active_streams;

    // Anonymous streams: an implementation detail of WriteFiles "future
    // writes" (requests extending past rb_streamed), NOT user-visible
    // streams. Created by the WriteFiles RPC handler (under 'mutex');
    // matched by the frame_finalizing_thread's capture hook exactly like
    // active_streams. stream_name is "" (impossible for real streams --
    // StartStream rejects empty names), so FileWriter notifications for
    // their captures look WriteFiles-triggered, which they are. Protected
    // by 'mutex'. Invisible to ShowStreams; not cancellable by CancelStream
    // (including cancel_all); expired entries are simply erased by the
    // capture hook, never retained in inactive_streams.
    std::vector<std::shared_ptr<FileStream>> anonymous_streams;

    // Ring of the last inactive_file_stream_capacity deactivated streams
    // (expired or cancelled), retained for ShowStreams history. Protected
    // by 'mutex'. Uses the same absolute-counter + modular-slot idiom as
    // frame_ringbuf/rb_*: deactivated stream number i (0-based, in
    // deactivation order) lives in slot i % capacity, so the ring holds
    // entries [max(0, n - capacity), n) where n = num_deactivated_streams
    // (the monotone total, exported by ShowStreams so clients can detect
    // dropped history). Eviction just drops the shared_ptr; ring residency
    // is display-only history -- cancellation semantics (drain,
    // notifications, counters) never depend on it.
    std::array<std::shared_ptr<FileStream>,
               constants::inactive_file_stream_capacity> inactive_streams;
    long num_deactivated_streams = 0;

    // Deactivate one stream: stamp the deactivation fields (cancelled,
    // deactivated_at_unix_ns) and append it to the inactive ring, evicting
    // the oldest entry beyond capacity. Caller must hold 'mutex' and is
    // responsible for removing 'st' from active_streams. Never retracts
    // queued writes -- the FileWriter drains them regardless.
    void _deactivate_stream(const std::shared_ptr<FileStream> &st, bool cancelled);

    // Queue one file write on 'frame': push {relpath, stream} onto
    // frame->save_paths and hand the frame to the FileWriter (which does
    // all disk I/O on its own threads; process_frame only enqueues).
    // Returns false if the frame was skipped because it has been reaped
    // without ever being written. Shared by the WriteFiles RPC handler
    // (stream = nullptr) and the frame_finalizing_thread's stream-capture
    // hook. Caller must NOT hold 'mutex' or frame->mutex.
    bool _queue_frame_write(const std::shared_ptr<AssembledFrame> &frame,
                            const std::string &relpath,
                            const std::shared_ptr<FileStream> &stream);

    // Dedispersion plan built by the processing thread once X-engine metadata
    // is available. Null before that; non-null once the plan is announced.
    // Protected by 'mutex'.
    std::shared_ptr<DedispersionPlan> plan;

    // GpuDedisperser built by the processing thread immediately after 'plan'.
    // Published atomically with 'plan' (same critical section), so both
    // members transition from null to non-null together. Protected by 'mutex'.
    std::shared_ptr<GpuDedisperser> dedisperser;

    // The grouper (see the top-of-file comment), or null if there is none.
    // Published together with 'dedisperser'. Protected by 'mutex'.
    std::shared_ptr<GpuGrouperBase> grouper;

    // The dedisperser's peak-finding weights, one GPU array per tree (see
    // GpuDedisperser::launch()). One set, which all batches read. Published together
    // with 'dedisperser', filled with analytic weights, and not changed by FrbServer
    // afterwards. A unit test can overwrite them (GpuDedisperser::fill_weights()), but
    // only before the first frame is assembled. Protected by 'mutex'.
    std::vector<ksgpu::Array<void>> pf_weights;

    // The next two members are also published together with 'dedisperser', and
    // protected by 'mutex'.

    // evrb_dq: produced by the dequantization kernel on compute_stream,
    //   consumed (with lag num_active_batches) by the H2G copies on h2g_stream.
    //   The copies wait for it before they overwrite a slot of the raw-data arrays.
    std::shared_ptr<CudaEventRingbuf> evrb_dq;

    // evrb_h2g: produced by processing_thread on h2g_stream after the
    //   per-batch H2G copies complete. Two consumers: the dequantization
    //   kernel (h2g -> compute barrier on compute_stream) and the
    //   frame_finalizing_thread.
    std::shared_ptr<CudaEventRingbuf> evrb_h2g;

    // Lock-protected. Set to true by processing_thread once
    // { plan, dedisperser, grouper, pf_weights, evrb_dq, evrb_h2g } are
    // all assigned. Used by frame_finalizing_thread to know it's safe
    // to read evrb_h2g.
    bool dedisperser_is_initialized = false;

    // "Frame ids" are defined as (time_chunk_index * nbeams + ibeam).
    // See below for invariants.
    long rb_start        = 0;   // (first frame_id in ringbuf)
    long rb_reaped       = 0;   // (last reaped frame_id) + 1
    long rb_processed    = 0;   // (last GPU-processed frame_id) + 1
    long rb_streamed     = 0;   // defines split between WriteFiles and streams
    long rb_assembled    = 0;   // (last fully-assembled frame_id) + 1
    long rb_end          = 0;   // (last frame_id in ringbuf) + 1
    bool rb_initialized  = false;

    // Receiver threads (one per Receiver).
    std::vector<std::thread> receiver_threads;

    // Reaper thread (only spawned in non-dummy mode).
    std::thread reaper_thread;

    // Processing thread: builds a DedispersionPlan and GpuDedisperser
    // once X-engine metadata has arrived, then runs the dedispersion
    // ingest pipeline (H2G copies + dequantization + dedispersion
    // kernel launches). See top-of-file comment.
    std::thread processing_thread;

    // Frame-finalizing thread: advances rb_processed by beams_per_batch
    // each time the processing_thread's per-batch H2G copies complete
    // (signaled via evrb_h2g). See top-of-file comment.
    std::thread frame_finalizing_thread;

    // ----- Noncopyable, nonmoveable -----

    FrbServer(const FrbServer &) = delete;
    FrbServer &operator=(const FrbServer &) = delete;
    FrbServer(FrbServer &&) = delete;
    FrbServer &operator=(FrbServer &&) = delete;

    // Call with lock held.
    inline void _check_rb_invariants()
    {
        xassert(rb_start >= 0);
        xassert(rb_start     <= rb_reaped);
        xassert(rb_reaped    <= rb_processed);
        xassert(rb_processed <= rb_streamed);
        xassert(rb_streamed  <= rb_assembled);
        xassert(rb_assembled <= rb_end);
        xassert(rb_end <= rb_start + long(frame_ringbuf.size()));
    }

private:
    // Private constructor (use create() instead).
    FrbServer(const Params &params);

    // Helper for entry points. Caller must hold mutex.
    void _throw_if_stopped(const char *method_name);

    // Like _throw_if_stopped(), but acquires the mutex itself. The processing
    // thread calls this between long build steps (plan construction,
    // GpuDedisperser create/allocate, weight fill), so that a stop() during
    // the multi-second build takes effect promptly instead of after the full
    // build completes.
    void _check_stopped(const char *method_name);

    // Receiver thread functions.
    void _receiver_thread_main(int receiver_index);
    void receiver_thread_main(int receiver_index);

    // Reaper thread functions.
    void _reaper_thread_main();
    void reaper_thread_main();

    // Processing thread functions.
    void _processing_thread_main();
    void processing_thread_main();

    // Frame-finalizing thread functions.
    void _frame_finalizing_thread_main();
    void frame_finalizing_thread_main();
};


}  // namespace pirate

#endif // _PIRATE_FRB_SERVER_HPP
