#include "../include/pirate/GpuExternalGrouper.hpp"
#include "../include/pirate/FrbGrouper.hpp"          // FrbGrouperClient
#include "../include/pirate/BumpAllocator.hpp"
#include "../include/pirate/CudaEventRingbuf.hpp"
#include "../include/pirate/DedispersionPlan.hpp"
#include "../include/pirate/constants.hpp"           // grouper_connect_timeout_ms
#include "../include/pirate/utils.hpp"               // AtomicPrint

#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>

#include <sstream>
#include <stdexcept>

// See "NDEBUG and libabseil" in notes/build.md for the push_macro trick, and its companion
// comment on -Wdeprecated-declarations. Uniform grpc wrap idiom shared with FrbServer.cpp,
// FrbGrouper.cpp and FakeXEngine.cpp.
#pragma push_macro("NDEBUG")
#ifndef NDEBUG
#  define NDEBUG
#endif
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "../grpc/frb_grouper.grpc.pb.h"
#include "../grpc/frb_grouper.pb.h"
#pragma GCC diagnostic pop
#pragma pop_macro("NDEBUG")

using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif

namespace fg = frb::grouper::v1;


shared_ptr<GpuExternalGrouper> GpuExternalGrouper::create(const GpuGrouperBase::Params &params,
                                                          const shared_ptr<FrbGrouperClient> &client,
                                                          const string &rpc_ip_addr,
                                                          const string &xengine_metadata_yaml)
{
    // Note: can't use make_shared since the constructor is protected.
    return shared_ptr<GpuExternalGrouper> (new GpuExternalGrouper(params, client, rpc_ip_addr, xengine_metadata_yaml));
}


GpuExternalGrouper::GpuExternalGrouper(const GpuGrouperBase::Params &params,
                                       const shared_ptr<FrbGrouperClient> &client_,
                                       const string &rpc_ip_addr_,
                                       const string &xengine_metadata_yaml_) :
    GpuGrouperBase(params),
    client(client_),
    rpc_ip_addr(rpc_ip_addr_),
    xengine_metadata_yaml(xengine_metadata_yaml_)
{
    xassert(client);

    // The grouper process converts and sends the events, so this object never produces any.
    xassert(!params.xmd);
    xassert(!params.sifter_client);

    // The base class defaults are what we want: no zeroed scratch, no GPU or host memory, and
    // flush_nchunks == 0.
}


GpuExternalGrouper::~GpuExternalGrouper()
{
    this->stop();

    // Synchronize with init_ring(), which publishes the thread handles under the mutex. Join
    // with the mutex released, since the threads take it on their way out.
    { std::lock_guard<std::mutex> lock(mutex); }

    if (send_thread.joinable())
        send_thread.join();
    if (receive_thread.joinable())
        receive_thread.join();
}


void GpuExternalGrouper::_on_stop(std::exception_ptr e) const
{
    handshake_cv.notify_all();
    released_cv.notify_all();

    // Cancel the gRPC session AFTER the stopped state is set (by GpuGrouperBase::stop()), so
    // that the receive thread, whose read fails as a result, sees is_stopped and exits quietly
    // (rather than reporting "stream closed unexpectedly" as an error). A cancel() before or
    // during the send thread's connect() makes connect() throw instead (see
    // FrbGrouperClient::cancel()).
    client->cancel();

    // Unblocks the send thread, if it is waiting for a batch to be produced, and
    // process_batch().
    shared_ptr<CudaEventRingbuf> evrb;
    {
        std::lock_guard<std::mutex> lock(mutex);
        evrb = evrb_produced;   // published under the mutex by init_ring()
    }

    if (evrb)
        evrb->stop(e);
}


void GpuExternalGrouper::allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator)
{
    try {
        _allocate(gpu_allocator);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


void GpuExternalGrouper::_allocate(BumpAllocator &gpu_allocator)
{
    // The guard flag is set here, and never reset: any throw below stops the object.
    {
        std::lock_guard<std::mutex> lock(mutex);
        _throw_if_stopped("GpuExternalGrouper::allocate");
        if (allocate_called)
            throw runtime_error("GpuExternalGrouper: double call to allocate()");
        allocate_called = true;
    }

    // The handshake exports the allocator's base over CUDA IPC, which needs a real
    // allocation. (In dummy mode, capacity < 0 and get_base() throws; with capacity == 0,
    // get_base() returns null.)
    if (gpu_allocator.capacity <= 0)
        throw runtime_error("GpuExternalGrouper::allocate(): the gpu_allocator must be non-empty and non-dummy"
                            " (CUDA IPC needs a real GPU allocation)");
    if (!(gpu_allocator.aflags & af_gpu))
        throw runtime_error("GpuExternalGrouper::allocate(): gpu_allocator.aflags must contain af_gpu");

    // Called without holding 'mutex', since get_base() may block until an async allocator has
    // finished initializing (and stop() needs the mutex).
    shared_ptr<void> base = gpu_allocator.get_base();
    xassert(base.get() != nullptr);

    std::lock_guard<std::mutex> lock(mutex);
    _throw_if_stopped("GpuExternalGrouper::allocate");
    this->alloc_base = base;
    this->alloc_nbytes = gpu_allocator.capacity;
    this->is_allocated = true;
}


void GpuExternalGrouper::init_ring(const GpuDedisperser::Outputs &ring_)
{
    try {
        _init_ring(ring_);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


void GpuExternalGrouper::_init_ring(const GpuDedisperser::Outputs &r)
{
    {
        std::lock_guard<std::mutex> lock(mutex);
        _throw_if_stopped("GpuExternalGrouper::init_ring");
        if (!is_allocated)
            throw runtime_error("GpuExternalGrouper::init_ring() called before allocate()");
        if (ring_initialized)
            throw runtime_error("GpuExternalGrouper: double call to init_ring()");
        ring_initialized = true;
    }

    // The ring's geometry must match the plan.
    xassert(r.dtype == plan->dtype);
    xassert_gt(r.nbeams, 0L);
    xassert_divisible(r.nbeams, beams_per_batch);
    xassert_eq(long(r.out_max.size()), ntrees);
    xassert_eq(long(r.out_argmax.size()), ntrees);

    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &t = plan->trees.at(itree);
        xassert_shape_eq(r.out_max[itree], ({r.nbeams, t.ndm_out, t.nt_out}));
        xassert_shape_eq(r.out_argmax[itree], ({r.nbeams, t.ndm_out, t.nt_out}));
        xassert(r.out_max[itree].on_gpu() && r.out_argmax[itree].on_gpu());
    }

    // The ring must be the first thing in the exported allocation. I don't know if this is
    // really necessary, but it's true in our current implementation (GpuDedisperser allocates
    // output_ringbuf first). This assert flags any change, so that we can revisit (most likely,
    // the change is unintentional, and reordering a few lines of code will fix it).
    xassert(r.out_max.at(0).data == alloc_base.get());

    // max_size of evrb_produced. GpuDedisperser calls wait_until_released(q - nslots) before
    // process_batch(q), and that wait returns only after the grouper process has acked batch
    // q - nslots, which it can't do before the send thread has consumed batch q - nslots from
    // evrb_produced. So at most nslots seq_ids are in the ring when process_batch(q) records,
    // and max_size = nslots+1 never blocks in steady state. (process_batch() records with
    // blocking=true, so that a caller which doesn't follow this pattern is throttled, instead of
    // throwing.)
    long ns = r.nbeams / beams_per_batch;
    auto evrb = make_shared<CudaEventRingbuf> ("grouper_produced", /*nconsumers=*/ 1, /*max_size=*/ ns + 1);

    // Publish the ring and spawn the threads in one critical section, so that the threads and
    // stop() see a consistent state (see "Spawning, joining, and teardown" in notes/cpp.md). The
    // stopped-recheck covers a stop() that lands during the checks above. Holding the lock across
    // the spawns is safe, since we never wait on the threads.
    {
        std::lock_guard<std::mutex> lock(mutex);
        _throw_if_stopped("GpuExternalGrouper::init_ring");
        this->ring = r;
        this->nslots = ns;
        this->evrb_produced = evrb;
        this->send_thread = std::thread(&GpuExternalGrouper::send_thread_main, this);
        this->receive_thread = std::thread(&GpuExternalGrouper::receive_thread_main, this);
    }
}


void GpuExternalGrouper::process_batch(const GpuDedisperser::Outputs &batch, const Array<ulong> &zeroed_scratch, cudaStream_t stream)
{
    try {
        _process_batch(batch, stream);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


void GpuExternalGrouper::_process_batch(const GpuDedisperser::Outputs &batch, cudaStream_t stream)
{
    long seq_id = _check_batch(batch);
    shared_ptr<CudaEventRingbuf> evrb;

    {
        std::lock_guard<std::mutex> lock(mutex);
        _throw_if_stopped("GpuExternalGrouper::process_batch");

        if (!evrb_produced)
            throw runtime_error("GpuExternalGrouper::process_batch() called before init_ring()");

        if (seq_id != next_seq_id) {
            stringstream ss;
            ss << "GpuExternalGrouper::process_batch(): expected seq_id=" << next_seq_id << ", got seq_id=" << seq_id;
            throw runtime_error(ss.str());
        }

        // The grouper process reads the batch from slot (seq_id % nslots) of the exported ring,
        // so the batch must be that slot.
        long islot = seq_id % nslots;
        GpuDedisperser::Outputs slot = ring.slice(islot * beams_per_batch, (islot+1) * beams_per_batch);

        for (long itree = 0; itree < ntrees; itree++) {
            if ((batch.out_max[itree].data != slot.out_max[itree].data) || (batch.out_argmax[itree].data != slot.out_argmax[itree].data)) {
                stringstream ss;
                ss << "GpuExternalGrouper::process_batch(): batch seq_id=" << seq_id << " is not slot " << islot
                   << " of the ring passed to init_ring() (tree " << itree << ")";
                throw runtime_error(ss.str());
            }
        }

        next_seq_id++;
        evrb = evrb_produced;
    }

    evrb->record(stream, seq_id, /*blocking=*/ true);
}


void GpuExternalGrouper::wait_until_released(long seq_id)
{
    try {
        std::unique_lock<std::mutex> lock(mutex);

        for (;;) {
            _throw_if_stopped("GpuExternalGrouper::wait_until_released");
            if (seq_id < nreleased)
                return;
            released_cv.wait(lock);
        }
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


void GpuExternalGrouper::flush(long ichunk, long ibatch, const Array<ulong> &zeroed_scratch, cudaStream_t stream)
{
    // Entry point that always throws (and therefore stops the object).
    std::exception_ptr e = std::make_exception_ptr(runtime_error(
        "GpuExternalGrouper::flush() is not supported (frb_grouper.proto has no end-of-stream message)"));
    stop(e);
    std::rethrow_exception(e);
}


std::optional<FrbEventList> GpuExternalGrouper::get_events()
{
    // Entry point that always throws (and therefore stops the object).
    std::exception_ptr e = std::make_exception_ptr(runtime_error(
        "GpuExternalGrouper::get_events() is not supported (the grouper process produces the events)"));
    stop(e);
    std::rethrow_exception(e);
}


void GpuExternalGrouper::_put_events(const FrbEventList &events)
{
    throw runtime_error("GpuExternalGrouper::_put_events(): not supported (the grouper process produces the events)");
}


// -------------------------------------------------------------------------------------------------
//
// Send and receive threads.


void GpuExternalGrouper::_fill_handshake(fg::Handshake *hs) const
{
    hs->set_protocol_version(fg::PROTOCOL_VERSION_CURRENT);   // proto enum (shared w/ consumer)

    // IPC handle for the base GPU allocation.
    //
    // Note: cudaIPC requires the base pointer to be allocated with cudaMalloc (not
    // cudaMallocAsync). The BumpAllocator code is written so that the initial allocation is
    // always synchronous, even if the BumpAllocator is constructed with async=true. (The 'async'
    // arg controls whether zeroing is done in a separate thread, but does not affect the
    // initial allocation.)
    void *base = alloc_base.get();
    cudaIpcMemHandle_t handle;
    CUDA_CALL(cudaIpcGetMemHandle(&handle, base));
    static_assert(sizeof(cudaIpcMemHandle_t) == 64, "");
    hs->set_ipc_mem_handle(reinterpret_cast<const char*>(&handle), sizeof(handle));
    hs->set_cuda_device_id(cuda_device_id);
    hs->set_base_nbytes(alloc_nbytes);

    // Array descriptors: out_max + out_argmax for each tree. Layout-agnostic: each array is
    // located by byte_offset (relative to base) + shape + strides.
    const char *cbase = static_cast<const char*>(base);
    auto add_array = [&](const std::string &name, long itree, const ksgpu::Array<void> &arr) {
        fg::ArrayDescriptor *ad = hs->add_arrays();
        ad->set_name(name);
        ad->set_tree_index(itree);
        ad->set_dtype(arr.dtype.str());   // canonical ksgpu dtype string
        ad->set_byte_offset(static_cast<const char*>(arr.data) - cbase);
        for (int i = 0; i < arr.ndim; i++) ad->add_shape(arr.shape[i]);
        for (int i = 0; i < arr.ndim; i++) ad->add_strides(arr.strides[i]);
    };
    for (long t = 0; t < ntrees; t++) {
        add_array("out_max",    t, ring.out_max[t]);
        add_array("out_argmax", t, ring.out_argmax[t]);   // Array<uint> -> const Array<void>&
    }

    // Geometry. (The ring's leading axis is num_batch_slots * beams_per_batch.)
    hs->set_num_trees(ntrees);
    hs->set_num_batch_slots(nslots);
    hs->set_beams_per_batch(beams_per_batch);
    hs->set_initial_chunk(initial_chunk);   // -> Outputs::ichunk_fpga_based

    // Run context. (See the xengine_metadata_yaml comment in frb_grouper.proto: FrbServer
    // sends its canonical metadata, which is frequency-scrubbed.)
    hs->set_rpc_ip_addr(rpc_ip_addr);
    hs->set_xengine_metadata_yaml(xengine_metadata_yaml);
    hs->set_dedispersion_config_yaml(plan->config.to_yaml_string());
    hs->set_dedispersion_plan_yaml(plan->to_yaml_string());
}


void GpuExternalGrouper::_send_thread_main()
{
    CUDA_CALL(cudaSetDevice(cuda_device_id));   // cudaIpcGetMemHandle, evrb_produced->synchronize()

    // (1) Open the real connection to the grouper. The client was usually pinged long ago
    //     (in run_server, before bump allocation), so this is a BOUNDED reconnect: it throws if
    //     the grouper is not reachable within grouper_connect_timeout_ms. Recheck is_stopped
    //     first, so that we don't start an RPC we're about to abandon.
    { std::lock_guard<std::mutex> lock(mutex); if (is_stopped) return; }
    client->connect(constants::grouper_connect_timeout_ms);
    AtomicPrint() << "GpuExternalGrouper: connected to grouper at " << client->grouper_ip_addr;

    // (2) Send the Handshake.
    fg::ProducerMessage msg;
    _fill_handshake(msg.mutable_handshake());
    if (!client->write(msg))
        throw runtime_error("GpuExternalGrouper: grouper Write(Handshake) failed (stream closed)");

    // (3) Read the single HandshakeReply (the only read done by this thread; the receive
    //     thread does all subsequent reads).
    fg::ConsumerMessage reply;
    if (!client->read(&reply))
        throw runtime_error("GpuExternalGrouper: grouper closed stream before HandshakeReply");
    if (reply.body_case() != fg::ConsumerMessage::kHandshakeReply)
        throw runtime_error("GpuExternalGrouper: expected HandshakeReply as first grouper message");
    if (!reply.handshake_reply().ready())
        throw runtime_error("GpuExternalGrouper: grouper rejected handshake: " + reply.handshake_reply().error_message());

    // (4) Wake the receive thread (one-shot latch; notify after releasing the mutex).
    { std::lock_guard<std::mutex> lock(mutex); handshake_done = true; }
    handshake_cv.notify_all();

    // (5) Steady state: send "produced" for each batch, once process_batch() has recorded its
    //     event and the event has fired (i.e. the GPU has finished writing the batch). The
    //     synchronize() throws once stop() has cascaded into evrb_produced.
    for (long seq_id = 0; ; seq_id++) {
        evrb_produced->synchronize(seq_id, /*blocking=*/ true);

        fg::ProducerMessage pm;
        pm.set_produced_seq_id(seq_id);
        if (!client->write(pm))
            throw runtime_error("GpuExternalGrouper: grouper Write(produced_seq_id) failed");
    }
}


void GpuExternalGrouper::send_thread_main()
{
    try {
        _send_thread_main();
    } catch (...) {
        stop(std::current_exception());
    }
}


void GpuExternalGrouper::_receive_thread_main()
{
    // (1) Wait until the send thread has completed the handshake. The send thread opened the
    //     Session stream before it set handshake_done (under the same mutex), so reads here are
    //     safe. gRPC permits one concurrent Read (here) and one concurrent Write (send thread).
    {
        std::unique_lock<std::mutex> lock(mutex);
        handshake_cv.wait(lock, [&]{ return is_stopped || handshake_done; });
        if (is_stopped)
            return;
    }

    // (2) Steady state: read the acks, which must come in order 0, 1, 2, ... The grouper process
    //     acks a batch only after it has finished reading it, so a release is just a host-side
    //     counter. (GPU-side ordering is unnecessary: process_batch() queues no GPU work that
    //     reads the batch.)
    for (long seq_id = 0; ; seq_id++) {
        fg::ConsumerMessage msg;
        if (!client->read(&msg)) {
            // Stream closed. If stop() closed it, exit quietly; else it's an error.
            { std::lock_guard<std::mutex> lock(mutex); if (is_stopped) return; }
            throw runtime_error("GpuExternalGrouper: grouper Session stream closed unexpectedly");
        }
        if (msg.body_case() != fg::ConsumerMessage::kConsumedSeqId)
            throw runtime_error("GpuExternalGrouper: expected consumed_seq_id from grouper");

        long got = msg.consumed_seq_id();
        xassert_eq(got, seq_id);

        { std::lock_guard<std::mutex> lock(mutex); nreleased = seq_id + 1; }
        released_cv.notify_all();
    }
}


void GpuExternalGrouper::receive_thread_main()
{
    try {
        _receive_thread_main();
    } catch (...) {
        stop(std::current_exception());
    }
}


}  // namespace pirate
