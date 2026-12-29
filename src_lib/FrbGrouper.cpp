#include "../include/pirate/FrbGrouper.hpp"
#include "../include/pirate/DedispersionPlan.hpp"  // DedispersionPlan::from_yaml_string()
#include "../include/pirate/FrbSifterClient.hpp"   // FrbSifterClient::check()
#include "../include/pirate/GpuGrouperBase.hpp"    // run()
#include "../include/pirate/network_utils.hpp"    // parse_ip_address, is_loopback_address
#include "../include/pirate/utils.hpp"            // AtomicPrint

// See "NDEBUG and libabseil" in notes/build.md for the push_macro trick,
// and its companion comment on -Wdeprecated-declarations. Uniform grpc
// wrap idiom shared with FrbServer.cpp and FakeXEngine.cpp.
#pragma push_macro("NDEBUG")
#ifndef NDEBUG
#  define NDEBUG
#endif
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "../grpc/frb_grouper.grpc.pb.h"
#include "../grpc/frb_grouper.pb.h"
#include <grpcpp/grpcpp.h>
#pragma GCC diagnostic pop
#pragma pop_macro("NDEBUG")

#include <cuda_runtime.h>
#include <ksgpu/cuda_utils.hpp>   // CUDA_CALL(), CudaSetDevice, CudaStreamWrapper
#include <ksgpu/xassert.hpp>

#include <chrono>     // Server::Shutdown() deadline
#include <cstring>    // memcpy
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace std;
using namespace ksgpu;


namespace pirate {
#if 0
}  // editor auto-indent
#endif

namespace fg = frb::grouper::v1;


// -------------------------------------------------------------------------------------------------
//
// FrbGrouperClient (gRPC *client* side; declared in FrbGrouper.hpp). Owns the
// producer-side channel / stub / Session stream + the connect/ping/cancel logic.
// GpuExternalGrouper drives the protocol (Handshake + produced/consumed loops) over it.


struct FrbGrouperClient::GrpcState
{
    // Guards 'cancelled' and the members below against the one legal
    // cross-thread overlap: cancel() (any thread, via GpuExternalGrouper::_on_stop())
    // racing connect() (GpuExternalGrouper's send thread). write()/read()
    // deliberately do NOT take it: they only run after connect() has
    // returned, on threads ordered after it (the send thread ran connect()
    // itself; the receive thread is ordered behind GpuExternalGrouper's
    // handshake latch), and gRPC permits TryCancel() concurrently with Read/Write.
    std::mutex mutex;
    bool cancelled = false;

    std::shared_ptr<grpc::Channel> channel;
    std::unique_ptr<fg::FrbGrouper::Stub> stub;
    std::unique_ptr<grpc::ClientContext> context;
    std::unique_ptr<grpc::ClientReaderWriter<fg::ProducerMessage,
                                             fg::ConsumerMessage>> stream;
};


// Channel args shared by ping() and connect(): cap the connection-reconnect
// backoff at constants::grpc_reconnect_backoff_ms (gRPC defaults to exponential
// backoff up to 120s, which would make a bounded READY wait racy). initial == max
// => retry at that fixed interval.
static grpc::ChannelArguments _grouper_chan_args()
{
    grpc::ChannelArguments a;
    a.SetInt(GRPC_ARG_INITIAL_RECONNECT_BACKOFF_MS, constants::grpc_reconnect_backoff_ms);
    a.SetInt(GRPC_ARG_MAX_RECONNECT_BACKOFF_MS, constants::grpc_reconnect_backoff_ms);
    return a;
}


// Bring 'channel' to GRPC_CHANNEL_READY within timeout_ms, else throw.
static void _wait_ready_or_throw(const shared_ptr<grpc::Channel> &channel,
                                 const string &grouper_ip_addr, int timeout_ms)
{
    auto deadline = std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        // Observe the state once (try_to_connect=true kicks the channel out of
        // IDLE and starts connecting), and pass that same observation to
        // WaitForStateChange -- so we wait for a change away from exactly what we
        // saw, with no GetState()-called-twice race.
        auto state = channel->GetState(/*try_to_connect=*/true);
        if (state == GRPC_CHANNEL_READY)
            return;
        // Returns false iff the deadline expired with no change. Re-check once on
        // expiry, in case we became READY right at the deadline.
        if (!channel->WaitForStateChange(state, deadline)) {
            if (channel->GetState(/*try_to_connect=*/false) == GRPC_CHANNEL_READY)
                return;
            stringstream ss;
            ss << "FrbGrouperClient: grouper at " << grouper_ip_addr
               << " not reachable within " << timeout_ms
               << " ms (is 'pirate_frb run grouper' running?)";
            throw runtime_error(ss.str());
        }
    }
}


FrbGrouperClient::FrbGrouperClient(const string &grouper_ip_addr_)
    : grouper_ip_addr(grouper_ip_addr_), grpc_state(make_unique<GrpcState>())
{ }

FrbGrouperClient::~FrbGrouperClient() = default;


void FrbGrouperClient::ping(int timeout_ms)
{
    // Channel-level connectivity check: a throwaway channel, brought to READY,
    // then dropped. No Session RPC / Handshake, so the grouper's single-session
    // state is untouched.
    auto channel = grpc::CreateCustomChannel(grouper_ip_addr,
                                             grpc::InsecureChannelCredentials(),
                                             _grouper_chan_args());
    _wait_ready_or_throw(channel, grouper_ip_addr, timeout_ms);
}


void FrbGrouperClient::connect(int timeout_ms)
{
    // Fresh channel + stub (ping()'s throwaway channel was dropped). The READY
    // wait runs on locals, outside the lock: it is bounded by timeout_ms but
    // NOT interruptible by cancel() -- a cancel() landing during it takes
    // effect at the publish step below (connect() throws), after waiting out
    // at most the remaining timeout (~seconds in the pathological case).
    auto channel = grpc::CreateCustomChannel(grouper_ip_addr,
                                             grpc::InsecureChannelCredentials(),
                                             _grouper_chan_args());
    auto stub = fg::FrbGrouper::NewStub(channel);
    _wait_ready_or_throw(channel, grouper_ip_addr, timeout_ms);

    // Publish under the mutex, holding it across the cancelled-check AND the
    // Session open, so cancel() cannot interleave: it either ran first (we
    // throw here, before opening a Session that nothing would ever cancel) or
    // runs after (it sees the published context and TryCancels the stream).
    // Holding the lock across stub->Session() is fine: it starts the call
    // without waiting for the server, and cancel() blocking briefly behind it
    // is harmless.
    std::lock_guard<std::mutex> lock(grpc_state->mutex);
    if (grpc_state->cancelled)
        throw runtime_error("FrbGrouperClient::connect(): cancelled");
    grpc_state->channel = std::move(channel);
    grpc_state->stub    = std::move(stub);
    grpc_state->context = make_unique<grpc::ClientContext>();
    grpc_state->stream  = grpc_state->stub->Session(grpc_state->context.get());
}


bool FrbGrouperClient::write(const fg::ProducerMessage &msg)
{
    xassert(grpc_state->stream);   // connect() must have run first
    return grpc_state->stream->Write(msg);
}


bool FrbGrouperClient::read(fg::ConsumerMessage *msg)
{
    xassert(grpc_state->stream);   // connect() must have run first
    return grpc_state->stream->Read(msg);
}


void FrbGrouperClient::cancel()
{
    // Idempotent; safe from any thread, including concurrently with connect().
    // Under the mutex, either connect() has already published the context (and
    // TryCancel() unblocks any in-flight or future Write/Read, which return
    // false), or we set 'cancelled' first and a concurrent/later connect()
    // throws instead of opening a Session.
    std::lock_guard<std::mutex> lock(grpc_state->mutex);
    grpc_state->cancelled = true;
    if (grpc_state->context)
        grpc_state->context->TryCancel();
}


// -------------------------------------------------------------------------------------------------
//
// Helpers for the Handshake's ArrayDescriptors.


// Checks one ArrayDescriptor, before anything is mapped: its name and tree, its dtype, its shape
// against the geometry from the run-context yamls, and that every byte of the view lies inside
// the shared region [0, base_nbytes), at an aligned offset. A view that reached outside the IPC
// mapping would kill this process's CUDA context on first use, and a wrong dtype or shape would
// misread the data. 'seen' (length 2*ntrees, all false at first) catches a duplicated
// (name, tree), which would otherwise leave another array undescribed.
static void _check_descriptor(const fg::ArrayDescriptor &ad, long base_nbytes, long ring_nbeams,
                              const vector<long> &ndm_out, const vector<long> &nt_out,
                              const Dtype &snr_dtype, vector<bool> &seen)
{
    long ntrees = ndm_out.size();
    long t = ad.tree_index();
    bool is_token = (ad.name() == "argmax_token");

    if (!is_token && (ad.name() != "coarse_snr"))
        throw runtime_error("FrbGrouper: the handshake describes an unknown array '" + ad.name() + "'");
    if ((t < 0) || (t >= ntrees)) {
        stringstream ss;
        ss << "FrbGrouper: the handshake describes a " << ad.name() << " array of tree " << t
           << ", but the plan has " << ntrees << " trees";
        throw runtime_error(ss.str());
    }

    stringstream who;
    who << "FrbGrouper: the handshake's " << ad.name() << " array of tree " << t;

    long islot = 2*t + (is_token ? 1 : 0);
    if (seen[islot])
        throw runtime_error(who.str() + " is described twice");
    seen[islot] = true;

    Dtype dt = Dtype::from_str(ad.dtype(), /*throw_exception_on_failure=*/ false);
    Dtype want_dt = is_token ? Dtype::native<uint>() : snr_dtype;
    if (dt != want_dt)
        throw runtime_error(who.str() + " has dtype '" + ad.dtype() + "', expected " + want_dt.str());

    long want_shape[3] = { ring_nbeams, ndm_out.at(t), nt_out.at(t) };
    bool shape_ok = (ad.shape_size() == 3) && (ad.strides_size() == 3);
    for (int i = 0; shape_ok && (i < 3); i++)
        shape_ok = (ad.shape(i) == want_shape[i]);
    if (!shape_ok) {
        stringstream ss;
        ss << who.str() << " has shape (";
        for (int i = 0; i < ad.shape_size(); i++)
            ss << (i ? ", " : "") << ad.shape(i);
        ss << ") and " << ad.strides_size() << " strides, expected shape (" << want_shape[0] << ", "
           << want_shape[1] << ", " << want_shape[2] << ") and 3 strides";
        throw runtime_error(ss.str());
    }

    // The bytes [lo, hi) that the view covers. Strides are in elements, and may be negative.
    // In __int128, since the wire values are unchecked, and their products could overflow a long.
    long itemsize = dt.nbits / 8;
    __int128 lo = ad.byte_offset();
    __int128 hi = __int128(ad.byte_offset()) + itemsize;
    for (int i = 0; i < 3; i++) {
        __int128 d = __int128(want_shape[i] - 1) * ad.strides(i) * itemsize;
        if (d < 0) lo += d;
        else hi += d;
    }

    if ((ad.byte_offset() % itemsize) != 0 || (lo < 0) || (hi > base_nbytes)) {
        stringstream ss;
        ss << who.str() << " (byte_offset " << ad.byte_offset() << ", strides (" << ad.strides(0) << ", "
           << ad.strides(1) << ", " << ad.strides(2) << "), itemsize " << itemsize << ") "
           << (((ad.byte_offset() % itemsize) != 0) ? "is misaligned" : "reaches outside the shared region")
           << " (base_nbytes " << base_nbytes << ")";
        throw runtime_error(ss.str());
    }
}


// Builds the strided view that an ArrayDescriptor describes, inside the IPC-mapped region at
// 'base'. The caller has checked the descriptor (_check_descriptor()). ksgpu's default ctor +
// manual field init + check_invariants() is the documented way to wrap externally-owned memory.
static Array<void> _array_from_descriptor(const fg::ArrayDescriptor &ad,
                                          void *base,
                                          const shared_ptr<void> &base_sp)
{
    Array<void> a;                            // default ctor
    a.dtype = Dtype::from_str(ad.dtype());    // canonical ksgpu dtype string

    // shape[]/strides[] are fixed-size long[ksgpu::ArrayMaxDim].
    xassert_eq(ad.shape_size(), ad.strides_size());
    xassert((ad.shape_size() >= 1) && (ad.shape_size() <= ArrayMaxDim));

    a.ndim   = ad.shape_size();
    a.aflags = af_gpu;
    long size = 1;
    for (int i = 0; i < a.ndim; i++) { a.shape[i] = ad.shape(i);  size *= a.shape[i]; }
    for (int i = 0; i < a.ndim; i++) { a.strides[i] = ad.strides(i); }
    a.size = size;
    a.data = static_cast<void*>(static_cast<char*>(base) + ad.byte_offset());
    a.base = base_sp;                         // keep the IPC mapping alive
    a.check_invariants();
    return a;
}


// -------------------------------------------------------------------------------------------------
//
// gRPC service + pImpl


// gRPC service: forwards Session() into the FrbGrouper.
//
// 'state' is a BARE pointer, per the thread-backed pattern's worker rule (the
// Session handler is morally a worker thread -- see
// notes/thread_backed_class.md). It is safe for the same reason `X *this` is
// safe in a worker: ~FrbGrouper always runs close() before member
// destruction, and close() cancels the session then Shutdown()+Wait()s the
// handler out of existence -- and gRPC dispatches no new handler once
// Shutdown() has begun. (Holding an owning reference here instead -- the
// previous design -- meant a consumer that dropped its last reference
// mid-session deferred ~FrbGrouper onto this gRPC pool thread, where
// close()'s server->Wait() would wait for the very handler running the
// destructor: self-deadlock.) Load-bearing companion invariant:
// FrbGrouper::stop() never calls Shutdown() -- see the comment in stop() --
// so a handler-initiated stop cannot self-deadlock either.
class FrbGrouperService final : public fg::FrbGrouper::Service {
public:
    FrbGrouper *state = nullptr;
    explicit FrbGrouperService(FrbGrouper *s) : state(s) {}

    grpc::Status Session(grpc::ServerContext* context,
                         grpc::ServerReaderWriter<fg::ConsumerMessage,
                                                  fg::ProducerMessage>* stream) override
    {
        // No liveness check needed: 'state' outlives every handler (see the
        // class comment). A Session arriving during teardown observes
        // is_stopped inside _run_session and returns 'stopped'.

        // _run_session takes void* (grpc types kept out of FrbGrouper.hpp); it
        // casts them back. Map its result to a grpc::Status.
        switch (state->_run_session(context, stream)) {
            case FrbGrouper::SessionResult::stopped:
                return grpc::Status(grpc::StatusCode::UNAVAILABLE, "FrbGrouper stopped");
            case FrbGrouper::SessionResult::busy:
                return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION,
                                    "FrbGrouper: a client is already connected");
            case FrbGrouper::SessionResult::rejected:
                return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION,
                                    "FrbGrouper: handshake rejected (the HandshakeReply says why)");
            case FrbGrouper::SessionResult::ok:
            default:
                return grpc::Status::OK;
        }
    }
};


struct FrbGrouper::GrpcState {
    std::unique_ptr<FrbGrouperService> service;
    std::unique_ptr<grpc::Server> server;
    // Published by the active Session handler (under FrbGrouper::mutex):
    grpc::ServerContext* context = nullptr;
    grpc::ServerReaderWriter<fg::ConsumerMessage, fg::ProducerMessage>* stream = nullptr;
};


// -------------------------------------------------------------------------------------------------
//
// create() / constructor


std::shared_ptr<FrbGrouper> FrbGrouper::create(const std::string &addr)
{
    auto p = std::shared_ptr<FrbGrouper>(new FrbGrouper(addr));
    p->grpc_state = std::make_unique<GrpcState>();
    // Construct the RPC service (bare back-pointer -- see the
    // FrbGrouperService class comment), but do not listen yet.
    p->grpc_state->service = std::make_unique<FrbGrouperService>(p.get());
    return p;
}


FrbGrouper::FrbGrouper(const std::string &ip_addr) : grouper_ip_addr(ip_addr)
{
    xassert(ip_addr.size() > 0);

    // CUDA IPC requires producer (FrbServer) + consumer (FrbGrouper) to be on the
    // same physical GPU, so the grouper must listen on a loopback address. Enforce
    // this at construction. (parse_ip_address() also throws on a malformed
    // "ip:port" string, which is likewise a configuration error.)
    string ip; uint16_t port;
    parse_ip_address(grouper_ip_addr, ip, port);   // network_utils.hpp
    if (!is_loopback_address(ip)) {
        stringstream ss;
        ss << "FrbGrouper: grouper_ip_addr=" << grouper_ip_addr
           << " is not a loopback address (CUDA IPC requires the grouper to be on "
           << "the same node / GPU as the FrbServer producer)";
        throw runtime_error(ss.str());
    }
}


// -------------------------------------------------------------------------------------------------
//
// open() / start_listening() / wait_for_handshake()
//
// open() is split into two primitives so the pybind binding can drive the wait
// in constants::default_poll_cadence_ms steps and poll for Ctrl-C between them.
// The plain C++ open() is a convenience that loops over them with no signal check.


void FrbGrouper::start_listening()
{
    // Per the strict stoppable-class policy (notes/stoppable_class.md), ANY
    // exception thrown from an entry point stops the object -- including the
    // "called twice" precondition, a bind failure, and thread-creation
    // failure. Without the stop, a caller that catches the exception would be
    // left with a zombie grouper: 'opened' is already set, no server is
    // listening, and wait_for_handshake() / acquire_output() would block
    // forever instead of throwing.
    try {
        // Hold the mutex across BuildAndStart + the send-thread spawn, so
        // 'grpc_state->server' and 'send_thread' are PUBLISHED under the
        // mutex (close() synchronizes on it before reading them). Safe:
        // nothing here waits on the send thread or the Session handler,
        // which both block briefly on the mutex until we release.
        unique_lock<std::mutex> lock(mutex);
        _throw_if_stopped("FrbGrouper::open");
        if (opened)   // single session only
            throw runtime_error("FrbGrouper::open() called twice (single session only)");
        opened = true;

        try {
            // Bind + start. The 2-arg AddListeningPort does NOT report a bind failure:
            // if the port is already in use, BuildAndStart() still returns a non-null
            // server, so we would "wait for FrbServer to connect" while not actually
            // listening -- and the FrbServer that connects would hang forever. Use the
            // 3-arg overload and check selected_port, which is 0 iff the bind failed.
            //
            // Disable SO_REUSEPORT (grpc's default is ON on Linux): with it enabled,
            // two grpc servers can bind the SAME port -- the bind "succeeds",
            // selected_port is nonzero (defeating the check below), and the kernel
            // silently load-balances incoming connections between the two servers.
            // See notes/grpc.md ("Creating a grpc server").
            grpc::ServerBuilder builder;
            int selected_port = 0;
            builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);
            builder.AddListeningPort(grouper_ip_addr, grpc::InsecureServerCredentials(), &selected_port);
            builder.RegisterService(grpc_state->service.get());
            grpc_state->server = builder.BuildAndStart();
            if (!grpc_state->server || (selected_port == 0))
                throw runtime_error("FrbGrouper: failed to bind " + grouper_ip_addr
                                    + " (already in use, or malformed 'ip:port'?)");

            send_thread = std::thread(&FrbGrouper::send_thread_main, this);
        } catch (...) {
            // If the failure occurred after BuildAndStart() (e.g. send-thread
            // creation failed), the server is briefly listening, and a client's
            // Session handler may already be parked in its initial stream->Read.
            // The outer catch's stop() TryCancels that Read, but the
            // handler then waits (in its step-5 teardown) for send_io_done --
            // which is normally set by the send thread on exit, and the send
            // thread may never have been created. Set it here (vacuously true:
            // no send thread will ever touch the stream; the enclosing 'lock'
            // is still held), so the handler can return instead of hanging
            // close()'s server->Wait() forever.
            send_io_done = true;
            send_io_cv.notify_all();
            throw;
        }
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


bool FrbGrouper::wait_for_handshake(int timeout_ms)
{
    unique_lock<std::mutex> lock(mutex);
    _throw_if_stopped("FrbGrouper::open");
    if (handshake_done)
        return true;

    // Print a one-time "waiting for FrbServer to connect" message (this is polled
    // every constants::default_poll_cadence_ms by open() / the pybind binding).
    // Guarded by waiting_print_done so
    // it prints once, not repeatedly. Suppressed once a TCP connection is
    // established (session_active is set by the Session handler's guard at connect
    // time): past that point we are waiting on the handshake, not the connection,
    // so the message would be misleading.
    if (!session_active && !waiting_print_done) {
        waiting_print_done = true;
        AtomicPrint() << "FrbGrouper: waiting for FrbServer to connect at "
                    << grouper_ip_addr << " ...";
    }

    handshake_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms));
    _throw_if_stopped("FrbGrouper::open");
    return handshake_done;
}


void FrbGrouper::open()
{
    start_listening();
    while (!wait_for_handshake(constants::default_poll_cadence_ms))
        ;   // spin in default_poll_cadence_ms steps until the handshake is processed (or throw on stop)
}


// -------------------------------------------------------------------------------------------------
//
// _run_session() (gRPC handler / "receive" thread)


FrbGrouper::SessionResult FrbGrouper::_run_session(void *ctx_, void *stream_)
{
    auto *ctx = static_cast<grpc::ServerContext*>(ctx_);
    auto *stream = static_cast<grpc::ServerReaderWriter<fg::ConsumerMessage,
                                                        fg::ProducerMessage>*>(stream_);

    // Single-client guard + publish the stream/context.
    {
        unique_lock<std::mutex> lock(mutex);
        if (is_stopped)
            return SessionResult::stopped;
        if (session_active)
            return SessionResult::busy;
        session_active = true;
        grpc_state->context = ctx;
        grpc_state->stream  = stream;
    }

    // The TCP connection is now open (gRPC invoked our Session handler).
    // Announce it immediately -- do NOT wait for the handshake (the producer may
    // take a while to build its dedisperser before sending the Handshake).
    AtomicPrint() << "FrbGrouper: client connected at " << grouper_ip_addr;

    bool rejected = false;   // set if the handshake failed, and the producer was told why

    try {
        // 1. Read the Handshake (must be the first message).
        fg::ProducerMessage first;
        if (!stream->Read(&first) || first.body_case() != fg::ProducerMessage::kHandshake)
            throw runtime_error("FrbGrouper: first message was not a Handshake");

        // 2. Open IPC + build snrmap_ringbuf + parse metadata (sets members).
        _process_handshake(first.handshake());

        // 3. Publish "ready": wakes open() and the send thread (which writes the
        //    HandshakeReply and then drains consumed_seq_ids). Also notifies
        //    produced_cv: acquire_output()'s predicate includes handshake_done,
        //    and the consumer can legitimately be waiting before the handshake.
        {
            lock_guard<std::mutex> lock(mutex);
            handshake_done = true;
        }
        handshake_cv.notify_all();
        produced_cv.notify_all();

        // Announce handshake completion (snrmap_ringbuf is now valid). The
        // connection itself was already announced at TCP-open (above).
        AtomicPrint() << "FrbGrouper: handshake processed (cuda_device_id=" << cuda_device_id
                    << ", ntrees=" << ntrees
                    << ", total_beams=" << total_beams
                    << ", nbatches=" << nbatches << ")";

        // 4. Receive loop (this thread). Returns when the stream closes / is cancelled.
        _receive_loop();
    } catch (...) {
        std::exception_ptr e = std::current_exception();
        rejected = _reject_handshake(stream, e);
        stop(e);
    }

    // 5. Session over. Ensure the send thread has stopped touching the stream
    //    before we return (returning destroys the stream).
    stop();   // idempotent; guarantees is_stopped so the send thread exits
    {
        unique_lock<std::mutex> lock(mutex);
        send_io_cv.wait(lock, [&]{ return send_io_done; });
        grpc_state->stream = nullptr;
        grpc_state->context = nullptr;
        session_active = false;
    }
    return rejected ? SessionResult::rejected : SessionResult::ok;
}


// Called by _run_session() (on the handler thread) when the session fails. If the handshake
// hasn't completed (a bad first message, or a Handshake that _process_handshake() refuses, e.g. a
// protocol version or plan mismatch between builds), sends HandshakeReply{ready=false} with the
// error's text, so that the producer's error names the cause instead of "grouper closed stream
// before HandshakeReply", and returns true. Otherwise returns false.
//
// Writing here is safe: the send thread writes nothing until handshake_done. After the write,
// the context is unpublished, so that stop() doesn't TryCancel() the RPC, which could overtake
// the reply; the handler ends the RPC with an error status instead (SessionResult::rejected).
bool FrbGrouper::_reject_handshake(void *stream_, std::exception_ptr e)
{
    auto *stream = static_cast<grpc::ServerReaderWriter<fg::ConsumerMessage,
                                                        fg::ProducerMessage>*>(stream_);
    {
        lock_guard<std::mutex> lock(mutex);
        if (handshake_done)
            return false;
    }

    string what = "unknown exception";
    try {
        std::rethrow_exception(e);
    } catch (const std::exception &x) {
        what = x.what();
    } catch (...) { }

    fg::ConsumerMessage reply;
    reply.mutable_handshake_reply()->set_ready(false);
    reply.mutable_handshake_reply()->set_error_message(what);
    stream->Write(reply);   // best effort: the stream may already be broken or cancelled

    lock_guard<std::mutex> lock(mutex);
    grpc_state->context = nullptr;
    return true;
}


void FrbGrouper::_process_handshake(const fg::Handshake &hs)
{
    // Reject a mismatched wire-protocol version. fg::PROTOCOL_VERSION_CURRENT is
    // the shared constant from the proto (ProtocolVersion enum) -- the producer
    // sends the same value. (Compared as integers; protocol_version is a uint32
    // field so a newer producer's out-of-range value still reports cleanly.)
    if (long(hs.protocol_version()) != long(fg::PROTOCOL_VERSION_CURRENT)) {
        stringstream ss;
        ss << "FrbGrouper: protocol version mismatch: producer sent "
           << hs.protocol_version() << ", this consumer expects "
           << int(fg::PROTOCOL_VERSION_CURRENT);
        throw runtime_error(ss.str());
    }

    // Reject a producer whose kernels write another token layout (see the argmax_token_encoding
    // comment in frb_grouper.proto): its tokens would be decoded wrongly, without any error.
    if (long(hs.argmax_token_encoding()) != DedispersionPlan::argmax_token_encoding) {
        stringstream ss;
        ss << "FrbGrouper: argmax token encoding mismatch: producer sent "
           << hs.argmax_token_encoding() << ", this consumer decodes "
           << DedispersionPlan::argmax_token_encoding;
        throw runtime_error(ss.str());
    }

    // Capture device.
    cuda_device_id = hs.cuda_device_id();
    CUDA_CALL(cudaSetDevice(cuda_device_id));

    // The producer's own RPC endpoint (not deserialized -- just stored).
    search_ip_addr = hs.rpc_ip_addr();

    // Stash the wire strings, then deserialize.
    xengine_metadata_yaml_string    = hs.xengine_metadata_yaml();
    dedispersion_config_yaml_string = hs.dedispersion_config_yaml();
    dedispersion_plan_yaml_string   = hs.dedispersion_plan_yaml();

    xengine_metadata = std::make_shared<XEngineMetadata>(
        XEngineMetadata::from_yaml_string(xengine_metadata_yaml_string));

    dedispersion_config = DedispersionConfig::from_yaml_string(dedispersion_config_yaml_string);

    // Rebuild the producer's plan. The config yaml and the plan yaml arrive as separate
    // strings, so nothing so far has established that the two describe the same instrument;
    // DedispersionPlan::from_yaml_string() is where that gets checked (once, here, rather
    // than per decoded event). Nothing is adopted from the plan yaml. The plan alone decodes
    // the producer's argmax tokens, since each token records its kernel's Dcore.
    dedispersion_plan = DedispersionPlan::from_yaml_string(dedispersion_config,
                                                          dedispersion_plan_yaml_string);

    // Convenience accessors from the config.
    dtype           = dedispersion_config.dtype;
    nt_in           = dedispersion_config.time_samples_per_chunk;
    total_beams     = dedispersion_config.beams_per_gpu;
    beams_per_batch = dedispersion_config.beams_per_batch;
    xassert_divisible(total_beams, beams_per_batch);
    nbatches        = total_beams / beams_per_batch;   // beam-batches per chunk (NOT num_batch_slots)
    ntrees          = dedispersion_plan->ntrees;

    ndm_out.clear(); nt_out.clear();
    for (long t = 0; t < ntrees; t++) {
        ndm_out.push_back(dedispersion_plan->trees.at(t).ndm_out);
        nt_out.push_back(dedispersion_plan->trees.at(t).nt_out);
    }

    // Geometry cross-checks (defensive).
    num_batch_slots = hs.num_batch_slots();
    initial_chunk = hs.initial_chunk();   // producer's GpuDedisperser::Params::initial_chunk
    // Positivity check on the raw wire value: a zero would pass every check
    // below vacuously (consistently empty descriptors) and then hit
    // acquire_output()'s 'seq_id % num_batch_slots' as an integer division by
    // zero (SIGFPE), instead of a cleanly stopped-with-error grouper.
    xassert_gt(num_batch_slots, 0);
    xassert_eq(hs.num_trees(), ntrees);
    xassert_eq(hs.beams_per_batch(), beams_per_batch);
    // The snrmap_ringbuf leading (beam) axis is num_batch_slots *
    // beams_per_batch (== producer nbatches_out * beams_per_batch), NOT
    // total_beams. It may be smaller or larger than total_beams: if larger, the
    // ring holds batches from more than one time chunk. Either way works, since
    // acquire_output() rebuilds the chunk and beam range from seq_id, not from
    // the ring slot.
    long ring_nbeams = num_batch_slots * beams_per_batch;

    // Check every ArrayDescriptor before the IPC handle is opened (see _check_descriptor()).
    // With 2*ntrees descriptors and no duplicates, each (name, tree) is described exactly once.
    if (hs.arrays_size() != 2 * ntrees) {
        stringstream ss;
        ss << "FrbGrouper: the handshake describes " << hs.arrays_size() << " arrays, expected "
           << (2 * ntrees) << " (coarse_snr and argmax_token for each of " << ntrees << " trees)";
        throw runtime_error(ss.str());
    }
    long base_nbytes = hs.base_nbytes();
    if (base_nbytes <= 0)
        throw runtime_error("FrbGrouper: the handshake's base_nbytes is " + to_string(base_nbytes) + ", expected > 0");
    vector<bool> seen(2 * ntrees, false);
    for (const fg::ArrayDescriptor &ad : hs.arrays())
        _check_descriptor(ad, base_nbytes, ring_nbeams, ndm_out, nt_out, dtype, seen);

    // Open the IPC handle ONCE; wrap as a shared_ptr<void> whose deleter closes
    // it (with the device set), so it outlives all Array views via refcount.
    xassert_eq(hs.ipc_mem_handle().size(), size_t(sizeof(cudaIpcMemHandle_t)));
    cudaIpcMemHandle_t h;
    memcpy(&h, hs.ipc_mem_handle().data(), sizeof(h));
    void *base = nullptr;
    CUDA_CALL(cudaIpcOpenMemHandle(&base, h, cudaIpcMemLazyEnablePeerAccess));
    int dev = cuda_device_id;
    ipc_base = std::shared_ptr<void>(base, [dev](void *p) {
        // Save/switch/restore the calling thread's device. Best-effort, no
        // throws (raw CUDA calls, not CUDA_CALL) -- this is a deleter. It can
        // run on the consumer thread at an arbitrary later point (e.g. when
        // the last lingering output view is garbage-collected, AFTER __exit__
        // has restored the thread's previous cupy device), so it must not
        // leave the thread silently switched to 'dev'.
        int saved = -1;
        bool have_saved = (cudaGetDevice(&saved) == cudaSuccess);
        cudaSetDevice(dev);
        cudaIpcCloseMemHandle(p);
        if (have_saved && (saved != dev))
            cudaSetDevice(saved);
    });

    // Reconstruct snrmap_ringbuf from the ArrayDescriptors. Each array is a
    // strided view: data = base + byte_offset, shape/strides as sent, base
    // shared_ptr = ipc_base. We do NOT call FrbSnrMap::allocate() (memory is
    // IPC-mapped, not allocated here).
    snrmap_ringbuf = FrbSnrMap();
    snrmap_ringbuf.dtype   = dtype;
    snrmap_ringbuf.nbeams  = ring_nbeams;   // num_batch_slots * beams_per_batch (NOT total_beams)
    snrmap_ringbuf.ndm_out = ndm_out;
    snrmap_ringbuf.nt_out  = nt_out;
    snrmap_ringbuf.coarse_snr.assign(ntrees, Array<void>());
    snrmap_ringbuf.argmax_token.assign(ntrees, Array<uint>());

    // (The descriptors' names, trees, dtypes and shapes were checked above. The leading axis is
    // ring_nbeams, i.e. num_batch_slots * beams_per_batch, NOT total_beams.)
    for (const fg::ArrayDescriptor &ad : hs.arrays()) {
        Array<void> arr = _array_from_descriptor(ad, base, ipc_base);
        long t = ad.tree_index();
        if (ad.name() == "coarse_snr")
            snrmap_ringbuf.coarse_snr.at(t) = arr;
        else
            snrmap_ringbuf.argmax_token.at(t) = arr.cast<uint>("FrbGrouper");
    }
}


void FrbGrouper::_receive_loop()
{
    auto *stream = grpc_state->stream;   // valid: handler owns it for this call
    for (;;) {
        fg::ProducerMessage pm;
        if (!stream->Read(&pm)) {
            // Read returns false on EITHER our own stop()->TryCancel OR an
            // unexpected client/stream close. Distinguish: if we did not
            // initiate the stop, treat it as an error so it propagates through
            // _run_session's catch -> stop(error) -> the consumer.
            {
                lock_guard<std::mutex> lock(mutex);
                if (is_stopped)
                    return;
                producer_closed = true;   // see run()
            }
            throw runtime_error("FrbGrouper: producer closed the Session stream");
        }
        if (pm.body_case() != fg::ProducerMessage::kProducedSeqId)
            throw runtime_error("FrbGrouper: expected produced_seq_id");
        long n = pm.produced_seq_id();
        {
            lock_guard<std::mutex> lock(mutex);
            xassert_eq(n, rb_produced);   // producer sends in order 0,1,2,...
            // Producer back-pressure invariant (mirrors the producer side:
            // GpuDedisperser writes batch n only after
            // GpuExternalGrouper::wait_until_released(n - nbatches_out) has
            // returned): produced(n) implies the producer RECEIVED our
            // consumed(n - num_batch_slots), which implies the send thread
            // claimed that id first (rb_consumed_sent is advanced BEFORE the
            // Write -- see _send_loop). The counter
            // only advances, so this cannot false-positive. A violation means
            // the producer is overwriting a ring slot the consumer may still
            // be reading -- fail loudly instead of silently reading corrupted
            // output.
            xassert_lt(n, rb_consumed_sent + num_batch_slots);
            rb_produced = n + 1;
            // Unblocks acquire_output(). notify_one: at most one waiter (its
            // acquire_pending guard makes a second concurrent caller throw).
            produced_cv.notify_one();
        }
    }
}


// -------------------------------------------------------------------------------------------------
//
// Send thread: writes HandshakeReply + consumed_seq_id


void FrbGrouper::_send_loop()
{
    // Wait for the handshake to be processed (stream published, ready to write).
    {
        unique_lock<std::mutex> lock(mutex);
        handshake_cv.wait(lock, [&]{ return is_stopped || handshake_done; });
        if (is_stopped) return;
    }
    auto *stream = grpc_state->stream;

    // Write the HandshakeReply (ready). This is the first server->client msg.
    {
        fg::ConsumerMessage reply;
        reply.mutable_handshake_reply()->set_ready(true);
        if (!stream->Write(reply))
            throw runtime_error("FrbGrouper: Write(HandshakeReply) failed");
    }

    // Drain consumed_seq_ids requested by release_output().
    for (;;) {
        long seq;
        {
            unique_lock<std::mutex> lock(mutex);
            consumed_cv.wait(lock, [&]{ return is_stopped || (rb_consumed_sent < rb_consumed); });
            if (is_stopped) return;
            // Claim the id by advancing rb_consumed_sent BEFORE the Write
            // (not after): the receive loop's back-pressure xassert needs
            // "producer received consumed(k)" to imply "rb_consumed_sent > k",
            // which holds only if the counter is ahead of the wire. (If the
            // Write below fails, the counter overshoots by one -- harmless:
            // the throw stops the grouper and nothing reads it afterwards.)
            seq = rb_consumed_sent++;
        }
        fg::ConsumerMessage cm;
        cm.set_consumed_seq_id(seq);
        if (!stream->Write(cm))
            throw runtime_error("FrbGrouper: Write(consumed_seq_id) failed");
    }
}


void FrbGrouper::send_thread_main()
{
    // No cudaSetDevice() here: the send thread does no CUDA work (it only writes
    // to the stream). All IPC/CUDA work runs on the handler thread, which sets
    // the device from the handshake before cudaIpcOpenMemHandle. (The send
    // thread is also spawned in start_listening(), before any handshake, so
    // cuda_device_id is not even known yet at this point.)
    try {
        _send_loop();
    } catch (...) {
        // No print here (per the error-reporting convention in
        // notes/stoppable_class.md): the saved error surfaces via the
        // consumer's entry points. This also avoids a misleading "send thread
        // terminated" message when a normal close() lands between the
        // drain-wait check and a stream Write (the Write then fails benignly).
        stop(std::current_exception());
    }
    // Tell _run_session we have stopped touching the stream.
    // (notify_one: the Session handler's step-5 wait is the only waiter.)
    { lock_guard<std::mutex> lock(mutex); send_io_done = true; }
    send_io_cv.notify_one();
}


// -------------------------------------------------------------------------------------------------
//
// acquire_output() / release_output()


FrbSnrMap FrbGrouper::acquire_output(long seq_id)
{
    FrbSnrMap ret;
    bool done = _try_acquire_output(seq_id, -1, ret);   // a negative timeout waits forever
    xassert(done);
    return ret;
}


bool FrbGrouper::_try_acquire_output(long seq_id, long timeout_ms, FrbSnrMap &out)
{
    // Per the strict stoppable-class policy, ANY throw (including the
    // defensive cursor xasserts) stops the grouper.
    try {
        xassert(seq_id >= 0);
        unique_lock<std::mutex> lock(mutex);

        // Defensive: acquire_output() must be called consecutively (seq_id = 0,1,2,...),
        // so that a misbehaving consumer fails loudly rather than silently reading the
        // wrong ring slot.
        xassert_eq(seq_id, rb_acquired);

        // Defensive: at most one acquire_output() may be in flight. The cursor
        // check above does NOT reject a second concurrent caller with the SAME
        // seq_id (rb_acquired advances only after the wait below), and two
        // parked waiters would break produced_cv's notify_one single-waiter
        // contract -- the un-woken one could sleep through a wakeup whose
        // predicate is true. Throw instead (which also stops the grouper).
        xassert(!acquire_pending);
        acquire_pending = true;

        // Block until the handshake is done AND produced_seq_id has reached seq_id
        // (or the time runs out).
        auto ready = [&]{ return is_stopped || (handshake_done && rb_produced > seq_id); };
        bool done = true;
        if (timeout_ms < 0)
            produced_cv.wait(lock, ready);
        else
            done = produced_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), ready);

        // Reset BEFORE the stopped-check, so the flag clears on every exit
        // path including the throw below (in-progress-flag rule, notes/cpp.md;
        // the cv wait itself does not throw). No notify needed: no waiter
        // tests acquire_pending -- a second caller throws rather than waits.
        acquire_pending = false;
        _throw_if_stopped("FrbGrouper::acquire_output");

        if (!done)
            return false;

        rb_acquired = seq_id + 1;
        long iout = seq_id % num_batch_slots;
        FrbSnrMap snrmap =
            snrmap_ringbuf.slice(iout * beams_per_batch, (iout + 1) * beams_per_batch);

        // Set the chunk/beam identity fields on the returned slice. These override
        // the values slice() copied from snrmap_ringbuf: the ring slot 'iout'
        // (= seq_id % num_batch_slots) is NOT the true chunk/beam index. Reconstruct
        // them from seq_id = ichunk*nbatches + ibatch, using initial_chunk from the
        // handshake. Must agree with the producer's mapping, GpuDedisperser::_output_batch().
        snrmap.ichunk_zero_based = seq_id / nbatches;
        snrmap.ichunk_fpga_based = snrmap.ichunk_zero_based + initial_chunk;
        snrmap.ibeam = (seq_id % nbatches) * beams_per_batch;
        out = snrmap;
        return true;
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


void FrbGrouper::release_output(long seq_id)
{
    try {
        unique_lock<std::mutex> lock(mutex);
        _throw_if_stopped("FrbGrouper::release_output");

        // Defensive cursor checks:
        //   - release_output() called consecutively (seq_id = 0,1,2,...);
        //   - release stays strictly BEHIND acquire (a batch can't be released
        //     before it has been acquired), i.e. rb_consumed < rb_acquired.
        xassert_eq(seq_id, rb_consumed);
        xassert_lt(rb_consumed, rb_acquired);

        rb_consumed = seq_id + 1;
        consumed_cv.notify_one();          // wake the send thread (single waiter)
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


// -------------------------------------------------------------------------------------------------
//
// run()


// A std::runtime_error with the text of exception 'e'. FrbGrouper keeps this copy, rather
// than 'e' itself, of an exception that ends run(), since 'e' may be a python exception
// (pybind11's error_already_set), which pybind11 can raise in python only once. (Its what()
// takes the GIL, so this is called with no mutex held.)
static std::exception_ptr _copy_as_runtime_error(std::exception_ptr e)
{
    try {
        std::rethrow_exception(e);
    } catch (const std::exception &x) {
        return std::make_exception_ptr(runtime_error(x.what()));
    } catch (...) {
        return std::make_exception_ptr(runtime_error("FrbGrouper::run(): unknown exception"));
    }
}


long FrbGrouper::run(const shared_ptr<GpuGrouperBase> &grouper, const std::function<void()> &poll)
{
    long nprocessed = 0;

    try {
        _run(grouper, poll, nprocessed);
    } catch (...) {
        // A producer disconnect is how the stream ends (the protocol has no end-of-stream
        // message). _receive_loop() has already stopped this object with its error.
        {
            lock_guard<std::mutex> lock(mutex);
            if (producer_closed)
                return nprocessed;
        }

        // Stopping (if nothing has yet) cancels the session, so the producer sees the disconnect.
        stop(_copy_as_runtime_error(std::current_exception()));
        throw;
    }

    // _run() only ends by throwing.
    throw runtime_error("FrbGrouper::run(): internal error");
}


void FrbGrouper::_run(const shared_ptr<GpuGrouperBase> &grouper, const std::function<void()> &poll, long &nprocessed)
{
    xassert(grouper);

    {
        lock_guard<std::mutex> lock(mutex);
        _throw_if_stopped("FrbGrouper::run");
        if (!handshake_done)
            throw runtime_error("FrbGrouper::run(): called before open()");
        if (run_called)
            throw runtime_error("FrbGrouper::run(): called twice");
        run_called = true;
    }

    // The grouper must match the producer. (The handshake members are immutable once
    // handshake_done is set, which the lock above synchronized with.)
    xassert_eq(grouper->cuda_device_id, cuda_device_id);
    xassert_eq(grouper->initial_chunk, initial_chunk);
    xassert_eq(grouper->total_beams, total_beams);
    xassert_eq(grouper->beams_per_batch, beams_per_batch);

    // The stream and the zeroed scratch are on the producer's device, and so is the
    // grouper's work: process_batch() runs on this thread.
    ksgpu::CudaSetDevice set_device(cuda_device_id);
    ksgpu::CudaStreamWrapper stream = ksgpu::CudaStreamWrapper::create();
    Array<ulong> zeroed_scratch({grouper->zeroed_scratch_nelts}, af_gpu | af_zero);
    std::optional<FrbEventList> events;

    for (long seq_id = 0; ; seq_id++) {
        FrbSnrMap batch;
        while (!_try_acquire_output(seq_id, constants::default_poll_cadence_ms, batch)) {
            if (poll)
                poll();
            // While no batches arrive, the grouper sends nothing, so it can't notice that the
            // sifter client has failed.
            if (grouper->sifter_client)
                grouper->sifter_client->check();
        }

        grouper->process_batch(batch, zeroed_scratch, stream);

        // Serial: the batch's slot goes back to the producer only once the grouper has
        // finished reading it ("Overwriting a batch" in GpuGrouperBase.hpp).
        CUDA_CALL(cudaStreamSynchronize(stream));
        grouper->wait_until_released(seq_id);
        release_output(seq_id);
        nprocessed++;

        // Without a sifter client, the lists go to the grouper's get_events() queue, which
        // would grow without bound: discard what has arrived.
        if (!grouper->sifter_client) {
            while (grouper->try_get_events(0, events) && events.has_value())
                ;
        }
    }
}


// -------------------------------------------------------------------------------------------------
//
// stop() / close() / destructor / misc


void FrbGrouper::stop(std::exception_ptr e) const
{
    std::unique_lock<std::mutex> lock(mutex);
    if (is_stopped) return;
    is_stopped = true;
    if (!error) error = e;

    // Unblock the gRPC handler (pool thread) parked in a blocking stream->Read,
    // and the send thread parked in stream->Write. TryCancel() is non-blocking
    // and thread-safe, so we call it WHILE holding the mutex. This is the
    // use-after-free-safe ordering: the handler clears grpc_state->context
    // (under this same mutex) only just before it returns, so observing a
    // non-null context here guarantees the ServerContext is still alive.
    if (grpc_state && grpc_state->context)
        grpc_state->context->TryCancel();

    // Notify after releasing the mutex (the lock was needed through the
    // TryCancel above -- see the use-after-free note -- but not here).
    lock.unlock();
    handshake_cv.notify_all();
    produced_cv.notify_all();
    consumed_cv.notify_all();
    send_io_cv.notify_all();

    // NOTE: we deliberately do NOT call the blocking Server::Shutdown() here.
    // stop() can be invoked FROM the handler (pool) thread (on exception), and
    // Server::Shutdown() blocks until in-flight RPCs finish -- calling it from
    // the handler would self-deadlock. Server teardown lives in close() /
    // ~FrbGrouper() (always on the consumer thread). The TryCancel() above is
    // what unblocks the handler so it can return and free its pool thread.
}


void FrbGrouper::close()
{
    // Serialize concurrent close() calls: a second caller must BLOCK here
    // until the first finishes tearing down. (With only the 'closed' flag,
    // the second caller would return immediately -- letting e.g. the
    // destructor run and free members while the first close() is still
    // joining the send thread / shutting the server down.) close_mutex is
    // leaf-level: it is never acquired while 'mutex' is held.
    std::lock_guard<std::mutex> close_lock(close_mutex);

    { std::lock_guard<std::mutex> lock(mutex); if (closed) return; closed = true; }

    stop();   // TryCancel -> the handler's Read returns false -> handler returns

    // Reading send_thread / grpc_state->server without 'mutex' is safe here:
    // open() publishes both under 'mutex', the closed-check above acquired
    // 'mutex' (happens-before), and nothing writes them after open().
    if (send_thread.joinable())
        send_thread.join();

    if (grpc_state && grpc_state->server) {
        // Shutdown with an (essentially immediate) deadline, NOT the no-arg
        // overload. The in-flight RPC was already cancelled by stop() above, so
        // there is nothing to drain -- but the deadline-less Server::Shutdown()
        // still blocks ~3.5s internally before returning. Passing a deadline
        // makes it return as soon as the (already-returned) handler is reaped;
        // any RPC somehow still in flight at the deadline is force-cancelled,
        // which is fine since we are tearing the server down.
        grpc_state->server->Shutdown(std::chrono::system_clock::now()
                                     + std::chrono::milliseconds(constants::grpc_forced_shutdown_deadline_ms));
        grpc_state->server->Wait();
    }
}


FrbGrouper::~FrbGrouper()
{
    close();   // close() is idempotent
}


bool FrbGrouper::is_stopped_pub()
{
    std::lock_guard<std::mutex> lock(mutex);
    return is_stopped;
}


void FrbGrouper::_throw_if_stopped(const char *method_name)
{
    // Caller must hold mutex.
    if (error)
        std::rethrow_exception(error);
    if (is_stopped)
        throw std::runtime_error(std::string(method_name) + " called on stopped instance");
}


}  // namespace pirate
