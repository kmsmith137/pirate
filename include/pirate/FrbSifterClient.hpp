#ifndef _PIRATE_FRB_SIFTER_CLIENT_HPP
#define _PIRATE_FRB_SIFTER_CLIENT_HPP

#include "FrbEventList.hpp"   // by-value members (the chunk being merged, the queue)
#include "constants.hpp"      // sifter_timeout_ms

#include <condition_variable>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <ksgpu/Array.hpp>

namespace grpc { class ClientContext; }   // #include <grpcpp/grpcpp.h>

namespace pirate {
#if 0
}  // editor auto-indent
#endif

struct XEngineMetadata;   // defined in XEngineMetadata.hpp


// FrbSifterClient: pirate's client side of the grouper -> sifter protocol (grpc/frb_sifter.proto).
//
// Two kinds of sender use it: a grouper, which sends the search's events (from_simulator=false),
// and the fake X-engine, which sends a parallel stream of "ideal" simulated events
// (from_simulator=true), so that the sifter can compare the two. Usage:
//
//   - ping(), optionally: checks at startup that the sifter is reachable.
//
//   - send_configuration(), once: sends the ConfigMessage, and waits for the sifter's reply.
//
//   - send_events(), for each time chunk and beam range: the caller hands off the events of one
//     chunk for a range of beams (e.g. one batch, or all beams), as an FrbEventList whose
//     coverage (FrbEventList::set_coverage()) names the chunk and range. When a chunk's ranges
//     cover all beams, the client queues one FrbEventsMessage for the chunk. A worker thread
//     sends the queued messages in order, one RPC at a time.
//
//   - close(), at the end.
//
// Thread-backed class (notes/thread_backed_class.md). Entry points: ping(),
// send_configuration(), send_events(), check() and wait_until_sent(). Teardown: close() and stop().
// Stopped-tolerant accessor: get_num_dropped().
//
// Delivery. Each FrbEvents RPC has a deadline (Params::rpc_timeout_ms), during which it waits
// for an unreachable sifter to come back. A failed or expired RPC either stops the client, so
// that the next entry point rethrows the error (the default), or is dropped, counted and logged
// (Params::drop_on_failure). A sender that may have nothing to send for a while should call
// check() periodically, or it won't notice the error. A message that the sifter rejects (reply ok=false) is logged, and
// doesn't stop the client.

struct FrbSifterClient
{
    struct Params {
        std::string sifter_ip_addr;      // "ip:port"
        bool from_simulator = false;     // FrbEventsMessage::from_simulator, see frb_sifter.proto
        // Deadline of each FrbEvents RPC (wait_for_ready=true).
        long rpc_timeout_ms = constants::sifter_timeout_ms;
        bool drop_on_failure = false;    // false: a failed or expired FrbEvents RPC stops the
                                         //   client (the next entry point rethrows). true: the
                                         //   message is dropped, counted and logged.
        long max_queued_messages = 16;   // a full queue means the sifter is unreachable, or
                                         //   can't keep up: send_events() throws. FIXME: also with
                                         //   drop_on_failure=true, so a long outage stops the client
                                         //   if chunks are shorter than rpc_timeout_ms.
    };

    static std::shared_ptr<FrbSifterClient> create(const Params &params);
    ~FrbSifterClient();   // stop(), join the worker

    // Entry point. Waits until the client's channel can reach the sifter (no RPC is sent), and
    // throws if it can't within 'timeout_ms'. For startup checks (run_server calls it before its
    // slow allocations), since send_configuration() runs only once X-engine data has arrived.
    void ping(int timeout_ms = constants::sifter_timeout_ms);

    // Entry point. Must be called once, before send_events(). Sends the CheckConfiguration
    // RPC and blocks for the reply; throws if the sifter is unreachable or rejects it. The
    // metadata supplies the beam set id, the beam ids (whose count is the number of beams
    // send_events() must cover per chunk) and the xengine_yaml; with time_samples_per_chunk,
    // it also gives the chunk length in FPGA counts. The other strings may be empty
    // (fake_xengine sends only the metadata).
    //
    // An unreachable sifter fails fast. A sifter that accepts the connection but never replies
    // is bounded by constants::sifter_timeout_ms, or by stop() from another thread.
    void send_configuration(const XEngineMetadata &xmd, long time_samples_per_chunk,
                            const std::string &pirate_yaml, const std::string &dedispersion_plan_yaml,
                            const std::string &grouper_yaml, const std::string &search_ip_addr);

    // Entry point, non-blocking. Hands off 'events', which must have coverage
    // (FrbEventList::set_coverage()): the events of chunk events.ichunk (absolute, i.e.
    // FPGA-based) for the beam indices [events.ibeam_start, events.ibeam_end), with that
    // range's coarse_snr_max if it isn't empty. Copies 'events' (including coarse_snr_max)
    // before returning, so the caller may reuse or overwrite its arrays (in Python, they can be
    // views of the caller's numpy memory).
    //
    // Merging. At most one chunk is open (partly handed off) at a time:
    //   - A call for a different chunk while one is open throws (the open chunk is missing a
    //     beam range). Chunks must increase.
    //   - Within a chunk, beam ranges may arrive in any order, but must not overlap, and must
    //     lie within the configured beams.
    //   - coarse_snr_max is given for all of a chunk's ranges, or for none.
    //   - Every event's beam id must be one of the range's beam ids.
    // A chunk's message carries its events in hand-off order. When the ranges cover all beams,
    // the message is queued; a full queue (Params::max_queued_messages) throws.
    void send_events(const FrbEventList &events);

    // Entry point, non-blocking. Rethrows the saved error if the client has stopped (e.g. a
    // message couldn't be delivered), and otherwise does nothing. It only reports failed
    // deliveries: it doesn't notice that the sifter is gone if no message is waiting to be sent.
    void check();

    // Entry point. Blocks until every queued message has been sent and answered (or dropped,
    // with drop_on_failure=true). A partly handed-off chunk isn't waited for. Rethrows the
    // saved error if the client has stopped.
    void wait_until_sent();

    // Teardown (not an entry point). Waits up to 'drain_timeout_sec' for the queue to drain,
    // then stops. Never rethrows the saved error: it prints the client's own error (e.g. a
    // failed RPC), unless an entry point has already rethrown it, so that close() from a context
    // manager can't mask an exception already unwinding. If the client wasn't stopped by an
    // error, also prints a warning if a partly handed-off chunk or queued messages are
    // abandoned. Idempotent.
    void close(double drain_timeout_sec = 2.0);

    // Puts the client in the stopped state, wakes all waiters, and cancels the RPC in flight.
    // An error 'e' passed in is the caller's: the caller reports it, and close() doesn't print it.
    void stop(std::exception_ptr e = nullptr) const;

    // Stopped-tolerant accessor: the number of messages dropped (drop_on_failure=true only).
    long get_num_dropped() const;

    const Params params;

    // Noncopyable, nonmovable.
    FrbSifterClient(const FrbSifterClient &) = delete;
    FrbSifterClient &operator=(const FrbSifterClient &) = delete;
    FrbSifterClient(FrbSifterClient &&) = delete;
    FrbSifterClient &operator=(FrbSifterClient &&) = delete;

protected:
    FrbSifterClient(const Params &params);

    // One time chunk's message, before it is converted to protobuf by the worker.
    struct Chunk {
        long ichunk = -1;
        FrbEventList events;
        std::vector<double> coarse_snr_max;    // length nbeams, or empty
    };

    // Stop-pattern state ('mutable' since stop() is const -- see notes/stoppable_class.md).
    mutable std::mutex mutex;

    // One condition variable per wait-predicate (see the "Concurrency" section of notes/cpp.md).
    //
    // queue_cv -- waiter: the worker thread (predicate: queue nonempty, or stopped). Signaled
    //   on: send_events() queueing a message (notify_one -- the worker is the only waiter), and
    //   stop().
    //
    // sent_cv -- waiters: wait_until_sent() and close() (predicate: nanswered == nqueued, or
    //   stopped). Signaled on: each answered or dropped message in the worker (notify_all --
    //   several callers may wait), and stop().
    mutable std::condition_variable queue_cv;
    mutable std::condition_variable sent_cv;

    mutable bool is_stopped = false;
    mutable std::exception_ptr error;
    mutable bool error_reported = false;   // 'error' has reached a caller (see close())

    // The ClientContext of the RPC in flight (CheckConfiguration or FrbEvents), or null. Its
    // owner publishes it and clears it under 'mutex', so that stop() can TryCancel() it. At
    // most one RPC is in flight: the worker has nothing to send until send_configuration()
    // has returned.
    grpc::ClientContext *inflight_context = nullptr;

    // Protected by 'mutex'. Set by send_configuration().
    bool config_called = false;          // called-once guard
    bool configured = false;             // set when the sifter has accepted the configuration
    long beam_set_id = 0;
    long nbeams = 0;
    long fpga_per_chunk = 0;
    std::unordered_map<long, long> ibeam_of_beam_id;

    // Protected by 'mutex'. The chunk being merged by send_events().
    bool chunk_open = false;
    Chunk open_chunk;
    std::vector<bool> open_beams;          // length nbeams: beams handed off so far
    long open_nbeams = 0;                  // number of true entries in 'open_beams'
    bool open_has_coarse_snr_max = false;  // whether the chunk's ranges carry coarse_snr_max
    long last_ichunk = -1;                 // the last chunk queued (chunks must increase)

    // Protected by 'mutex'. Merged chunks awaiting the worker, and message counters.
    std::deque<Chunk> queue;
    long nqueued = 0;                    // messages queued, in total
    long nanswered = 0;                  // messages answered or dropped, in total
    long ndropped = 0;

    // Serializes close(): a second concurrent caller blocks until the first has finished.
    std::mutex close_mutex;
    bool is_closed = false;              // protected by 'close_mutex'

    // pImpl: the gRPC channel and stub (defined in FrbSifterClient.cpp, so that this header
    // stays free of grpc++/protobuf). Immutable after construction.
    struct GrpcState;
    std::unique_ptr<GrpcState> grpc_state;

    // Spawned by the constructor, joined by close() or the destructor.
    std::thread worker;

    // Like stop(), but 'reported' says whether the caller is about to rethrow 'e' to its own
    // caller (an entry point's catch block), which close() then doesn't print.
    void _stop(std::exception_ptr e, bool reported) const;

    // Helper for entry points. Caller must hold 'mutex'.
    void _throw_if_stopped(const char *method_name);

    // Entry-point bodies. The public methods stop the client if the body throws.
    void _ping(int timeout_ms);
    void _send_configuration(const XEngineMetadata &xmd, long time_samples_per_chunk,
                             const std::string &pirate_yaml, const std::string &dedispersion_plan_yaml,
                             const std::string &grouper_yaml, const std::string &search_ip_addr);
    void _send_events(const FrbEventList &events);

    void worker_main();
    void _worker_main();
};


}  // namespace pirate

#endif // _PIRATE_FRB_SIFTER_CLIENT_HPP
