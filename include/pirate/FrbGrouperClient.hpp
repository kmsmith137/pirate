#ifndef _PIRATE_FRB_GROUPER_CLIENT_HPP
#define _PIRATE_FRB_GROUPER_CLIENT_HPP

#include "constants.hpp"   // default timeouts

#include <memory>
#include <string>

// Forward-declare the generated proto types used below (by write() and read()), so
// this header (included by pybind) does not pull in grpc++/protobuf. The .cpp includes
// the generated headers.
namespace frb::grouper::v1 { class ProducerMessage; class ConsumerMessage; }

namespace pirate {
#if 0
}  // editor auto-indent
#endif


// FrbGrouperClient: gRPC *client* side of the FrbGrouper service -- the producer
// (FrbServer) end of the connection. Owns the channel / stub / Session stream and
// the connect/ping/cancel logic; GpuExternalGrouper drives the protocol (Handshake +
// produced/consumed loops) over it, on threads GpuExternalGrouper owns.
//
// Usage: run_server constructs one per server, calls ping() EARLY (before bump
// allocation) to fail fast if the grouper isn't running, then passes it into the
// FrbServer constructor (the way Receivers / FileWriter are passed in). FrbServer
// wraps it in a GpuExternalGrouper, whose send thread calls connect() just before
// the Handshake.

struct FrbGrouperClient
{
    explicit FrbGrouperClient(const std::string &grouper_ip_addr);
    ~FrbGrouperClient();

    // The grouper's "ip:port" (loopback -- CUDA IPC requires it on the same node).
    std::string grouper_ip_addr;

    // Channel-level connectivity check: bring a throwaway channel to READY, then
    // drop it. NO Session RPC, NO Handshake -- so it does not touch the grouper's
    // single-session state. Throws runtime_error if the grouper is not reachable
    // within timeout_ms. Meant to be called early in server startup.
    void ping(int timeout_ms = constants::grouper_ping_timeout_ms);

    // Open the real connection: build a fresh channel + stub, wait for READY
    // (throws runtime_error on timeout), and open the Session stream. Called by
    // GpuExternalGrouper's send thread just before the Handshake. Also throws if
    // cancel() has been called, before or concurrently -- but the bounded READY
    // wait itself is not cancel-interruptible (a cancel() landing during it
    // takes effect, as a throw, only when the wait finishes).
    void connect(int timeout_ms = constants::grouper_connect_timeout_ms);

    // Session-stream I/O forwarded to the ClientReaderWriter (valid only after
    // connect()). Return false when the stream is closed (mirrors grpc Write/Read).
    // gRPC permits one concurrent Write + one concurrent Read (send vs receive
    // thread), which is how GpuExternalGrouper uses these.
    bool write(const frb::grouper::v1::ProducerMessage &msg);
    bool read(frb::grouper::v1::ConsumerMessage *msg);

    // Unblock any in-flight write()/read() (idempotent; safe from any thread,
    // including concurrently with connect()). ClientContext::TryCancel() makes
    // the pending Write/Read return false; a cancel() that runs before or
    // during connect() makes connect() throw instead of opening a Session that
    // nothing would ever cancel. Used by GpuExternalGrouper::_on_stop().
    void cancel();

    // Noncopyable / nonmovable (owns gRPC state).
    FrbGrouperClient(const FrbGrouperClient&) = delete;
    FrbGrouperClient& operator=(const FrbGrouperClient&) = delete;

private:
    // pImpl: channel / stub / context / Session stream. Defined in FrbGrouperClient.cpp
    // so this header stays free of grpc++/protobuf.
    struct GrpcState;
    std::unique_ptr<GrpcState> grpc_state;
};


}  // namespace pirate

#endif // _PIRATE_FRB_GROUPER_CLIENT_HPP
