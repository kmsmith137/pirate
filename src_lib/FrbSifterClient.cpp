#include "../include/pirate/FrbSifterClient.hpp"
#include "../include/pirate/XEngineMetadata.hpp"
#include "../include/pirate/constants.hpp"   // grpc_reconnect_backoff_ms, sifter_timeout_ms, default_poll_cadence_ms
#include "../include/pirate/network_utils.hpp"   // silence_grpc_info
#include "../include/pirate/utils.hpp"       // AtomicPrint

#include <algorithm>   // std::min
#include <chrono>
#include <climits>     // INT_MIN, INT_MAX
#include <sstream>
#include <stdexcept>

#include <ksgpu/xassert.hpp>

// See "NDEBUG and libabseil" in notes/build.md for the push_macro trick, and its companion
// comment on -Wdeprecated-declarations. Uniform grpc wrap idiom shared with FrbServer.cpp,
// FrbGrouperServer.cpp, GpuExternalGrouper.cpp and FakeXEngine.cpp.
#pragma push_macro("NDEBUG")
#ifndef NDEBUG
#  define NDEBUG
#endif
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "../grpc/frb_sifter.grpc.pb.h"
#include "../grpc/frb_sifter.pb.h"
#include <grpcpp/grpcpp.h>
#pragma GCC diagnostic pop
#pragma pop_macro("NDEBUG")

using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif

// Note: grpc/frb_sifter.proto has no 'package', so its generated classes (::FrbSifter,
// ::ConfigMessage, ::FrbEventsMessage, ::FrbEvent, ...) are in the global namespace. They are
// written with a leading '::' below.


struct FrbSifterClient::GrpcState
{
    std::shared_ptr<grpc::Channel> channel;
    std::unique_ptr<::FrbSifter::Stub> stub;
};


// "DEADLINE_EXCEEDED: Deadline Exceeded", for error messages.
static string _status_str(const grpc::Status &status)
{
    static const char *names[] = {
        "OK", "CANCELLED", "UNKNOWN", "INVALID_ARGUMENT", "DEADLINE_EXCEEDED", "NOT_FOUND",
        "ALREADY_EXISTS", "PERMISSION_DENIED", "RESOURCE_EXHAUSTED", "FAILED_PRECONDITION",
        "ABORTED", "OUT_OF_RANGE", "UNIMPLEMENTED", "INTERNAL", "UNAVAILABLE", "DATA_LOSS",
        "UNAUTHENTICATED"
    };

    long code = long(status.error_code());
    stringstream ss;

    if ((code >= 0) && (code < long(sizeof(names) / sizeof(names[0]))))
        ss << names[code];
    else
        ss << "status code " << code;

    ss << ": " << status.error_message();
    return ss.str();
}


// The proto's beam ids and tree indices are int32.
static int _to_int32(long x, const char *what)
{
    if ((x < INT_MIN) || (x > INT_MAX)) {
        stringstream ss;
        ss << "FrbSifterClient: " << what << "=" << x << " doesn't fit in the int32 field of frb_sifter.proto";
        throw runtime_error(ss.str());
    }
    return int(x);
}


shared_ptr<FrbSifterClient> FrbSifterClient::create(const Params &params)
{
    // Note: can't use make_shared since the constructor is protected.
    return shared_ptr<FrbSifterClient> (new FrbSifterClient(params));
}


FrbSifterClient::FrbSifterClient(const Params &params_) :
    params(params_),
    grpc_state(make_unique<GrpcState>())
{
    silence_grpc_info();

    xassert(params.sifter_ip_addr.size() > 0);
    xassert_gt(params.rpc_timeout_ms, 0L);
    xassert_gt(params.max_queued_messages, 0L);

    // Cap the channel's reconnect backoff (gRPC defaults to exponential backoff up to 120 s),
    // so that after the sifter restarts, the worker's wait_for_ready sends resume within
    // ~grpc_reconnect_backoff_ms, instead of failing for up to ~2 minutes.
    grpc::ChannelArguments args;
    args.SetInt(GRPC_ARG_INITIAL_RECONNECT_BACKOFF_MS, constants::grpc_reconnect_backoff_ms);
    args.SetInt(GRPC_ARG_MAX_RECONNECT_BACKOFF_MS, constants::grpc_reconnect_backoff_ms);

    // Creating the channel doesn't connect: the first RPC does.
    grpc_state->channel = grpc::CreateCustomChannel(params.sifter_ip_addr, grpc::InsecureChannelCredentials(), args);
    grpc_state->stub = ::FrbSifter::NewStub(grpc_state->channel);

    // All members are initialized at this point, so it is safe to start the worker thread.
    worker = std::thread(&FrbSifterClient::worker_main, this);
}


FrbSifterClient::~FrbSifterClient()
{
    this->stop();

    // The worker is spawned by the constructor. If close() has run, it has already joined it.
    if (worker.joinable())
        worker.join();
}


void FrbSifterClient::stop(std::exception_ptr e) const
{
    // An error passed in comes from the caller (e.g. a cascade from FrbServer::stop()), which
    // reports it itself, so close() doesn't print it again.
    _stop(e, /*reported=*/ true);
}


void FrbSifterClient::_stop(std::exception_ptr e, bool reported) const
{
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (is_stopped)
            return;

        is_stopped = true;
        error = e;
        error_reported = reported;

        // Cancel the RPC in flight. This must happen under the mutex: the RPC's owner clears
        // 'inflight_context' under the mutex before destroying the ClientContext. TryCancel()
        // doesn't block.
        if (inflight_context)
            inflight_context->TryCancel();
    }

    queue_cv.notify_all();
    sent_cv.notify_all();
}


void FrbSifterClient::_throw_if_stopped(const char *method_name)
{
    if (error) {
        error_reported = true;
        std::rethrow_exception(error);
    }

    if (is_stopped)
        throw runtime_error(string("FrbSifterClient::") + method_name + "() called on stopped instance");
}


long FrbSifterClient::get_num_dropped() const
{
    // Deliberately no _throw_if_stopped(): a stopped-tolerant accessor (see FrbSifterClient.hpp).
    std::lock_guard<std::mutex> lock(mutex);
    return ndropped;
}


// -------------------------------------------------------------------------------------------------
//
// ping()


void FrbSifterClient::ping(int timeout_ms)
{
    try {
        _ping(timeout_ms);
    } catch (...) {
        _stop(std::current_exception(), /*reported=*/ true);
        throw;
    }
}


void FrbSifterClient::_ping(int timeout_ms)
{
    xassert_ge(timeout_ms, 0);

    auto deadline = chrono::system_clock::now() + chrono::milliseconds(timeout_ms);

    // stop() can't interrupt Channel::WaitForConnected(), so it waits in slices of
    // constants::default_poll_cadence_ms, rechecking the stopped state between them.
    for (;;) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            _throw_if_stopped("ping");
        }

        auto slice_end = chrono::system_clock::now() + chrono::milliseconds(constants::default_poll_cadence_ms);
        slice_end = min(slice_end, deadline);

        if (grpc_state->channel->WaitForConnected(slice_end))
            return;

        if (slice_end >= deadline) {
            throw runtime_error("FrbSifterClient: the sifter at " + params.sifter_ip_addr + " isn't reachable (waited "
                                + to_string(timeout_ms) + " ms)");
        }
    }
}


// -------------------------------------------------------------------------------------------------
//
// send_configuration()


void FrbSifterClient::send_configuration(const XEngineMetadata &xmd, long time_samples_per_chunk,
                                         const string &pirate_yaml, const string &dedispersion_plan_yaml,
                                         const string &grouper_yaml, const string &search_ip_addr)
{
    try {
        _send_configuration(xmd, time_samples_per_chunk, pirate_yaml, dedispersion_plan_yaml, grouper_yaml, search_ip_addr);
    } catch (...) {
        _stop(std::current_exception(), /*reported=*/ true);
        throw;
    }
}


void FrbSifterClient::_send_configuration(const XEngineMetadata &xmd, long time_samples_per_chunk,
                                          const string &pirate_yaml, const string &dedispersion_plan_yaml,
                                          const string &grouper_yaml, const string &search_ip_addr)
{
    // The guard flag is set here, and never reset: any throw below stops the client.
    {
        std::lock_guard<std::mutex> lock(mutex);
        _throw_if_stopped("send_configuration");
        if (config_called)
            throw runtime_error("FrbSifterClient::send_configuration() was called twice");
        config_called = true;
    }

    long nb = xmd.get_nbeams();
    xassert_gt(nb, 0L);
    xassert_gt(time_samples_per_chunk, 0L);
    xassert_gt(xmd.seq_per_frb_time_sample, 0L);
    _to_int32(xmd.beamset, "beam_set_id");

    unordered_map<long, long> ibeam_of;
    for (long i = 0; i < nb; i++) {
        _to_int32(xmd.beam_ids[i], "beam_id");
        if (!ibeam_of.emplace(xmd.beam_ids[i], i).second)
            throw runtime_error("FrbSifterClient::send_configuration(): duplicate beam id " + to_string(xmd.beam_ids[i]) + " in the X-engine metadata");
    }

    ::ConfigMessage request;
    request.set_protocol_version(::PROTOCOL_VERSION_CURRENT);
    request.set_pirate_yaml(pirate_yaml);
    request.set_xengine_yaml(xmd.to_yaml_string());
    request.set_dedispersion_plan_yaml(dedispersion_plan_yaml);
    request.set_grouper_yaml(grouper_yaml);
    request.set_search_ip_addr(search_ip_addr);

    // wait_for_ready is false (the default), so an unreachable sifter fails fast. The deadline
    // bounds a sifter that accepts the connection but never replies.
    grpc::ClientContext context;
    context.set_deadline(chrono::system_clock::now() + chrono::milliseconds(constants::sifter_timeout_ms));

    {
        std::lock_guard<std::mutex> lock(mutex);
        _throw_if_stopped("send_configuration");
        inflight_context = &context;
    }

    ::ConfigReply reply;
    grpc::Status status = grpc_state->stub->CheckConfiguration(&context, request, &reply);

    {
        std::lock_guard<std::mutex> lock(mutex);
        inflight_context = nullptr;
        _throw_if_stopped("send_configuration");   // stopped (and the RPC cancelled) meanwhile
    }

    if (!status.ok()) {
        throw runtime_error("FrbSifterClient::send_configuration(): CheckConfiguration RPC to the sifter at "
                            + params.sifter_ip_addr + " failed (" + _status_str(status) + ")");
    }

    if (!reply.ok()) {
        throw runtime_error("FrbSifterClient::send_configuration(): the sifter at " + params.sifter_ip_addr
                            + " rejected the configuration");
    }

    std::lock_guard<std::mutex> lock(mutex);
    this->beam_set_id = xmd.beamset;
    this->nbeams = nb;
    this->fpga_per_chunk = time_samples_per_chunk * xmd.seq_per_frb_time_sample;
    this->ibeam_of_beam_id = std::move(ibeam_of);
    this->open_beams.assign(nb, false);
    this->configured = true;
}


// -------------------------------------------------------------------------------------------------
//
// send_events(), check() and wait_until_sent()


void FrbSifterClient::send_events(const FrbEventList &events)
{
    try {
        _send_events(events);
    } catch (...) {
        _stop(std::current_exception(), /*reported=*/ true);
        throw;
    }
}


void FrbSifterClient::_send_events(const FrbEventList &events)
{
    // Also checks the coverage members (but not the beam range against nbeams, see below).
    events.check();

    if (!events.has_coverage())
        throw runtime_error("FrbSifterClient::send_events(): the event list has no coverage (see FrbEventList::set_coverage())");

    for (long i = 0; i < events.size; i++) {
        xassert_ge(events.tree_indices.data[i], 0L);
        _to_int32(events.tree_indices.data[i], "tree_index");
    }

    long ichunk = events.ichunk;
    long ibeam_start = events.ibeam_start;
    long ibeam_end = events.ibeam_end;
    const Array<double> &coarse_snr_max = events.coarse_snr_max;   // empty, or length (ibeam_end - ibeam_start)
    bool has_coarse_snr_max = (coarse_snr_max.size > 0);
    bool queued = false;

    {
        std::lock_guard<std::mutex> lock(mutex);
        _throw_if_stopped("send_events");

        if (!configured)
            throw runtime_error("FrbSifterClient::send_events() called before send_configuration()");

        if ((ibeam_start < 0) || (ibeam_start >= ibeam_end) || (ibeam_end > nbeams)) {
            stringstream ss;
            ss << "FrbSifterClient::send_events(): invalid beam range [" << ibeam_start << ", " << ibeam_end
               << ") (expected a nonempty subrange of [0, " << nbeams << "))";
            throw runtime_error(ss.str());
        }

        // Checks against the open chunk. (All checks come before any state changes, although a
        // throw stops the client anyway.)

        if (chunk_open && (ichunk != open_chunk.ichunk)) {
            stringstream ss;
            ss << "FrbSifterClient::send_events(): called for chunk " << ichunk << " while chunk " << open_chunk.ichunk
               << " is incomplete (it covers " << open_nbeams << " of " << nbeams << " beams: is a beam range missing?)";
            throw runtime_error(ss.str());
        }

        if (!chunk_open && (ichunk <= last_ichunk)) {
            stringstream ss;
            ss << "FrbSifterClient::send_events(): chunks must increase, but chunk " << ichunk
               << " was handed off after chunk " << last_ichunk;
            throw runtime_error(ss.str());
        }

        if (chunk_open && (has_coarse_snr_max != open_has_coarse_snr_max)) {
            throw runtime_error("FrbSifterClient::send_events(): coarse_snr_max must be given for all of a chunk's"
                                " beam ranges, or for none");
        }

        for (long b = ibeam_start; b < ibeam_end; b++) {
            if (open_beams[b]) {
                stringstream ss;
                ss << "FrbSifterClient::send_events(): beam range [" << ibeam_start << ", " << ibeam_end
                   << ") overlaps a range already handed off for chunk " << ichunk;
                throw runtime_error(ss.str());
            }
        }

        for (long i = 0; i < events.size; i++) {
            long beam_id = events.beam_ids.data[i];
            auto p = ibeam_of_beam_id.find(beam_id);

            if ((p == ibeam_of_beam_id.end()) || (p->second < ibeam_start) || (p->second >= ibeam_end)) {
                stringstream ss;
                ss << "FrbSifterClient::send_events(): event beam_id=" << beam_id << " is not one of the beam ids"
                   << " of the beam range [" << ibeam_start << ", " << ibeam_end << ")";
                throw runtime_error(ss.str());
            }
        }

        // Merge. The copies (FrbEventList::append() and the coarse_snr_max loop) are what let
        // the caller reuse its arrays as soon as we return.

        if (!chunk_open) {
            open_chunk = Chunk();
            open_chunk.ichunk = ichunk;
            if (has_coarse_snr_max)
                open_chunk.coarse_snr_max.assign(nbeams, 0.0);
            open_has_coarse_snr_max = has_coarse_snr_max;
            chunk_open = true;
        }

        open_chunk.events.append(events.without_coverage());

        for (long b = ibeam_start; b < ibeam_end; b++) {
            if (has_coarse_snr_max)
                open_chunk.coarse_snr_max[b] = coarse_snr_max.data[(b - ibeam_start) * coarse_snr_max.strides[0]];
            open_beams[b] = true;
        }

        open_nbeams += (ibeam_end - ibeam_start);

        if (open_nbeams == nbeams) {
            if (long(queue.size()) >= params.max_queued_messages) {
                stringstream ss;
                ss << "FrbSifterClient::send_events(): the queue of messages to the sifter at " << params.sifter_ip_addr
                   << " is full (" << params.max_queued_messages << " messages): the sifter is unreachable,"
                   << " or can't keep up";
                throw runtime_error(ss.str());
            }

            queue.push_back(std::move(open_chunk));
            nqueued++;
            last_ichunk = ichunk;

            chunk_open = false;
            open_nbeams = 0;
            open_beams.assign(nbeams, false);
            queued = true;
        }
    }

    // notify_one: the worker is the only waiter.
    if (queued)
        queue_cv.notify_one();
}


void FrbSifterClient::check()
{
    // The only possible throw is from a client that has already stopped, so there is no
    // catch block that stops it.
    std::lock_guard<std::mutex> lock(mutex);
    _throw_if_stopped("check");
}


void FrbSifterClient::wait_until_sent()
{
    try {
        std::unique_lock<std::mutex> lock(mutex);

        for (;;) {
            _throw_if_stopped("wait_until_sent");
            if (nanswered == nqueued)
                return;
            sent_cv.wait(lock);
        }
    } catch (...) {
        _stop(std::current_exception(), /*reported=*/ true);
        throw;
    }
}


// -------------------------------------------------------------------------------------------------
//
// close()


void FrbSifterClient::close(double drain_timeout_sec)
{
    xassert(drain_timeout_sec >= 0.0);

    std::lock_guard<std::mutex> close_lock(close_mutex);
    if (is_closed)
        return;

    // Drain, then snapshot what is about to be abandoned.
    std::unique_lock<std::mutex> lock(mutex);
    auto deadline = chrono::steady_clock::now() + chrono::duration<double>(drain_timeout_sec);

    while (!is_stopped && (nanswered < nqueued)) {
        if (sent_cv.wait_until(lock, deadline) == std::cv_status::timeout)
            break;
    }

    // After an error, the error is the report: abandoned messages are its consequence.
    bool partial = chunk_open && !error;
    long partial_ichunk = open_chunk.ichunk;
    long partial_nbeams = open_nbeams;
    long total_nbeams = nbeams;
    long nabandoned = error ? 0 : (nqueued - nanswered);
    std::exception_ptr unreported_error = error_reported ? nullptr : error;
    error_reported = true;
    lock.unlock();

    // A sender that stops cleanly usually stops in the middle of a chunk (e.g. Ctrl-C of a
    // server), so the message says that this is expected.
    if (partial) {
        AtomicPrint(2) << "FrbSifterClient::close(): warning: abandoning chunk " << partial_ichunk
                       << ", which covers only " << partial_nbeams << " of " << total_nbeams
                       << " beams (expected if the sender stopped in the middle of a chunk)";
    }

    if (nabandoned > 0) {
        AtomicPrint(2) << "FrbSifterClient::close(): warning: abandoning " << nabandoned
                       << " message(s) not yet delivered to the sifter at " << params.sifter_ip_addr;
    }

    if (unreported_error) {
        try {
            std::rethrow_exception(unreported_error);
        } catch (const std::exception &e) {
            AtomicPrint(2) << "FrbSifterClient::close(): the client was stopped by an error: " << e.what();
        } catch (...) {
            AtomicPrint(2) << "FrbSifterClient::close(): the client was stopped by an error of unknown type";
        }
    }

    stop();

    if (worker.joinable())
        worker.join();

    is_closed = true;
}


// -------------------------------------------------------------------------------------------------
//
// Worker thread


void FrbSifterClient::worker_main()
{
    try {
        _worker_main();
    } catch (...) {
        // The client's own error: close() prints it, unless an entry point rethrows it first.
        _stop(std::current_exception(), /*reported=*/ false);
    }
}


void FrbSifterClient::_worker_main()
{
    for (;;) {
        Chunk chunk;
        long bsid, fpc;

        {
            std::unique_lock<std::mutex> lock(mutex);
            queue_cv.wait(lock, [&] { return is_stopped || !queue.empty(); });

            if (is_stopped)
                return;

            chunk = std::move(queue.front());
            queue.pop_front();
            bsid = beam_set_id;
            fpc = fpga_per_chunk;
        }

        ::FrbEventsMessage msg;
        msg.set_from_simulator(params.from_simulator);
        msg.set_beam_set_id(_to_int32(bsid, "beam_set_id"));
        msg.set_chunk_fpga_start(chunk.ichunk * fpc);
        msg.set_chunk_fpga_end((chunk.ichunk + 1) * fpc);

        const FrbEventList &ev = chunk.events;

        for (long i = 0; i < ev.size; i++) {
            ::FrbEvent *e = msg.add_events();
            e->set_beam_id(_to_int32(ev.beam_ids.data[i], "beam_id"));
            e->set_fpga_timestamp(ev.fpga_timestamps.data[i]);
            e->set_dm(ev.dms.data[i]);
            e->set_snr(ev.snrs.data[i]);
            e->set_rfi_prob(ev.rfi_probs.data[i]);
            e->set_width_ms(ev.widths_ms.data[i]);
            e->set_subband_freq_lo_mhz(ev.subband_freqs_lo_MHz.data[i]);
            e->set_subband_freq_hi_mhz(ev.subband_freqs_hi_MHz.data[i]);
            e->set_tree_index(_to_int32(ev.tree_indices.data[i], "tree_index"));
        }

        // The per-beam coarse_snr_max goes into the proto field coarsegrain_snr.
        for (double x: chunk.coarse_snr_max)
            msg.add_coarsegrain_snr(x);

        // wait_for_ready: an unreachable sifter is waited for, up to the deadline.
        grpc::ClientContext context;
        context.set_deadline(chrono::system_clock::now() + chrono::milliseconds(params.rpc_timeout_ms));
        context.set_wait_for_ready(true);

        {
            std::lock_guard<std::mutex> lock(mutex);
            if (is_stopped)
                return;
            inflight_context = &context;
        }

        ::FrbEventsReply reply;
        grpc::Status status = grpc_state->stub->FrbEvents(&context, msg, &reply);

        {
            std::lock_guard<std::mutex> lock(mutex);
            inflight_context = nullptr;
            if (is_stopped)
                return;   // includes an RPC cancelled by stop()
        }

        bool dropped = false;

        if (!status.ok()) {
            stringstream ss;
            ss << "FrbSifterClient: the message for chunk " << chunk.ichunk << " was not delivered to the sifter at "
               << params.sifter_ip_addr << " (" << _status_str(status) << "): sifter offline or not responding?";

            if (!params.drop_on_failure)
                throw runtime_error(ss.str());

            // To stdout, so that sifter outages are visible.
            AtomicPrint() << ss.str() << " Message dropped.";
            dropped = true;
        }
        else if (!reply.ok()) {
            AtomicPrint(2) << "FrbSifterClient: the sifter at " << params.sifter_ip_addr
                           << " rejected the message for chunk " << chunk.ichunk << ": " << reply.message();
        }

        {
            std::lock_guard<std::mutex> lock(mutex);
            nanswered++;
            if (dropped)
                ndropped++;
        }

        sent_cv.notify_all();
    }
}


}  // namespace pirate
