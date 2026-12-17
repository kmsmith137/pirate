#ifndef _PIRATE_GPU_EXTERNAL_GROUPER_HPP
#define _PIRATE_GPU_EXTERNAL_GROUPER_HPP

#include "GpuGrouperBase.hpp"

#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

// Forward-declare the generated proto type used by _fill_handshake(), so this header does not
// pull in grpc++/protobuf. (The .cpp includes the generated headers.)
namespace frb::grouper::v1 { class Handshake; }

namespace pirate {
#if 0
}  // editor auto-indent
#endif

struct CudaEventRingbuf;   // defined in CudaEventRingbuf.hpp
struct FrbGrouperClient;   // defined in FrbGrouper.hpp


// GpuExternalGrouper: a GpuGrouperBase that forwards each batch to a grouper in another
// process (an FrbGrouper, e.g. 'pirate_frb run toy_grouper'), over the frb_grouper.proto
// protocol: the ring of batch slots is exported once over CUDA IPC, then each batch passed to
// process_batch() is announced with a "produced" message once the GPU has written it, and the
// grouper process acks each batch when it has finished reading it. The grouper process produces
// the events (and sends them to the sifter itself), so get_events() throws.
//
// Usage: FrbServer builds one next to its DedispersionPlan and passes it to its GpuDedisperser
// (GpuDedisperser::Params::grouper), which calls allocate(), init_ring() and process_batch() in
// turn.
//
//   - allocate() records the GPU allocator's base: the IPC export covers the whole allocation,
//     and the ring passed to init_ring() must be its first allocation.
//   - init_ring() spawns two threads. The send thread connects to the grouper, sends the
//     handshake, then sends a "produced" message for each batch once its GPU work has finished.
//     The receive thread reads the acks, which wait_until_released() waits for.
//   - process_batch() queues no GPU work, and never blocks in steady state (see the
//     evrb_produced sizing comment in the .cpp).
//   - flush() throws: the protocol has no end-of-stream message.
//
// Thread-backed class (notes/thread_backed_class.md), with its stop-pattern state in
// GpuGrouperBase. Every public method except stop() is an entry point: it rethrows the saved
// error on a stopped instance, and any throw stops the object.
//
// Errors. If the grouper process goes away, the receive thread stops this object, and the
// error reaches the caller at its next process_batch() or wait_until_released(). While no data
// flows, a dead grouper is therefore not noticed.

struct GpuExternalGrouper : public GpuGrouperBase
{
    static std::shared_ptr<GpuExternalGrouper> create(
        const GpuGrouperBase::Params &params,                  // xmd and sifter_client must be empty
        const std::shared_ptr<FrbGrouperClient> &client,       // constructed (usually pinged), not connected
        const std::string &rpc_ip_addr,                        // -> Handshake::rpc_ip_addr (producer's frb_search endpoint)
        const std::string &xengine_metadata_yaml);             // -> Handshake::xengine_metadata_yaml

    // Calls stop(), then joins both threads.
    ~GpuExternalGrouper() override;

    // Allocates nothing. Records the GPU allocator's base and capacity, for the CUDA IPC export.
    // The GPU allocator must be real (capacity > 0). The host allocator is unused.
    void allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator) override;

    // Checks the ring against the plan and the allocator base, then spawns the threads.
    void init_ring(const GpuDedisperser::Outputs &ring) override;

    // Checks that 'batch' is the next seq_id, and is its slot of the ring, then records a CUDA
    // event on 'stream'. The send thread sends "produced" once the event has fired.
    // 'zeroed_scratch' is unused (zeroed_scratch_nelts == 0).
    void process_batch(const GpuDedisperser::Outputs &batch, const ksgpu::Array<ulong> &zeroed_scratch, cudaStream_t stream) override;

    // Blocks until the grouper process has acked batch seq_id. Returns at once if seq_id < 0,
    // or if the ack has arrived. Throws if stopped, including while blocked.
    void wait_until_released(long seq_id) override;

    // Throws: the protocol has no end-of-stream message.
    void flush(long ichunk, long ibatch, const ksgpu::Array<ulong> &zeroed_scratch, cudaStream_t stream) override;

    // Throws: the grouper process produces the events.
    std::optional<FrbEventList> get_events() override;

    // ------------------------  Members  ------------------------

    // Constructor arguments, immutable. (The base class holds plan, cuda_device_id and
    // initial_chunk, which goes to Handshake::initial_chunk.)
    const std::shared_ptr<FrbGrouperClient> client;
    const std::string rpc_ip_addr;
    const std::string xengine_metadata_yaml;

    // Set by allocate(), immutable afterwards.
    std::shared_ptr<void> alloc_base;   // the allocator's base (keeps the allocation alive)
    long alloc_nbytes = 0;              // the allocator's capacity

    // Set by init_ring() under 'mutex', before the threads are spawned, and immutable afterwards.
    GpuDedisperser::Outputs ring;
    long nslots = 0;                    // = ring.nbeams / beams_per_batch

    // Producer: process_batch() (the caller's thread). Consumer: the send thread, which sends
    // "produced" once the event has fired. Published under 'mutex' by init_ring().
    std::shared_ptr<CudaEventRingbuf> evrb_produced;

protected:
    GpuExternalGrouper(const GpuGrouperBase::Params &params, const std::shared_ptr<FrbGrouperClient> &client,
                       const std::string &rpc_ip_addr, const std::string &xengine_metadata_yaml);

    // The stop-pattern state (mutex, is_stopped, error) is in GpuGrouperBase. One condition
    // variable per wait-predicate (see the "Concurrency" section of notes/cpp.md), both waiting
    // on the base class 'mutex':
    //
    // handshake_cv -- waiter: the receive thread's startup wait (predicate: handshake_done, or
    //   stopped). Signaled on: the handshake latch in the send thread (notify_all -- one-shot
    //   latch), and _on_stop().
    //
    // released_cv -- waiters: callers of wait_until_released() (predicate: nreleased > seq_id,
    //   or stopped). Signaled on: each advance of nreleased in the receive thread (notify_all
    //   -- waiters may wait for different seq_ids), and _on_stop().
    mutable std::condition_variable handshake_cv;
    mutable std::condition_variable released_cv;

    // Protected by 'mutex'.
    bool allocate_called = false;    // allocate() called-once guard
    bool is_allocated = false;       // set at the end of allocate()
    bool ring_initialized = false;   // init_ring() called-once guard
    bool handshake_done = false;     // set by the send thread after the HandshakeReply
    long nreleased = 0;              // (last acked seq_id) + 1, set by the receive thread
    long next_seq_id = 0;            // next seq_id expected by process_batch()

    // Spawned by init_ring(), with the handles published under 'mutex'; joined in the destructor.
    std::thread send_thread;
    std::thread receive_thread;

    // Called once, by the first GpuGrouperBase::stop(): wakes all waiters, and cancels the gRPC
    // session (which unblocks a pending read or write in the two threads).
    void _on_stop(std::exception_ptr e) const override;

    // Throws: the grouper process produces the events, so this is never called.
    void _put_events(const FrbEventList &events) override;

    // Entry-point bodies. The public methods stop the object if the body throws.
    void _allocate(BumpAllocator &gpu_allocator);
    void _init_ring(const GpuDedisperser::Outputs &ring);
    void _process_batch(const GpuDedisperser::Outputs &batch, cudaStream_t stream);

    void send_thread_main();
    void _send_thread_main();
    void receive_thread_main();
    void _receive_thread_main();

    // Fills the Handshake from the constructor arguments, the plan, the ring and the
    // allocation base.
    void _fill_handshake(frb::grouper::v1::Handshake *hs) const;
};


}  // namespace pirate

#endif // _PIRATE_GPU_EXTERNAL_GROUPER_HPP
