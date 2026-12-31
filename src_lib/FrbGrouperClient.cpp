#include "../include/pirate/FrbGrouperClient.hpp"
#include "../include/pirate/network_utils.hpp"   // silence_grpc_info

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

#include <ksgpu/xassert.hpp>

#include <chrono>
#include <mutex>
#include <sstream>
#include <stdexcept>

using namespace std;


namespace pirate {
#if 0
}  // editor auto-indent
#endif

namespace fg = frb::grouper::v1;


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
{
    silence_grpc_info();
}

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


}  // namespace pirate
