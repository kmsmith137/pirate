#include "../include/pirate/GpuGrouperBase.hpp"
#include "../include/pirate/GpuBowtieGrouper.hpp"   // make_cpp_grouper()
#include "../include/pirate/DedispersionPlan.hpp"
#include "../include/pirate/FrbSifterClient.hpp"
#include "../include/pirate/XEngineMetadata.hpp"
#include "../include/pirate/inlines.hpp"   // xdiv()
#include "../include/pirate/utils.hpp"     // AtomicPrint, check_gpu_array()

#include <algorithm>   // std::max()
#include <chrono>      // try_get_events() deadline
#include <ctime>       // gmtime_r() (event lines)
#include <iomanip>     // std::setprecision(), std::setw() (chunk lines)
#include <sstream>
#include <stdexcept>
#include <string>

#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>   // CUDA_CALL(), CudaSetDevice

using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif


GpuGrouperBase::GpuGrouperBase(const Params &params) :
    plan(params.plan),
    grouper_config((params.grouper.empty() && params.plan) ? params.plan->config.grouper : params.grouper),
    cuda_device_id(params.cuda_device_id),
    initial_chunk(params.initial_chunk),
    xmd(params.xmd),
    sifter_client(params.sifter_client)
{
    xassert(plan);
    xassert_ge(cuda_device_id, 0);
    xassert_ge(initial_chunk, 0L);

    // Checked once here, so that converting events (FrbEventList::from_dedisperser_output())
    // can't fail on a metadata mismatch mid-stream.
    if (xmd)
        FrbEventList::check_metadata(*plan, *xmd);

    this->total_beams = plan->beams_per_gpu;
    this->beams_per_batch = plan->beams_per_batch;
    this->nbatches = xdiv(total_beams, beams_per_batch);
    this->ntrees = plan->ntrees;
}


void GpuGrouperBase::stop(std::exception_ptr e) const
{
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (is_stopped)
            return;
        is_stopped = true;
        error = e;
    }

    events_cv.notify_all();

    // Not cascaded to the sifter client: see the comment at the 'sifter_client' declaration.
    _on_stop(e);
}


void GpuGrouperBase::check()
{
    std::lock_guard<std::mutex> lock(mutex);
    _throw_if_stopped("GpuGrouperBase::check");
}


void GpuGrouperBase::_throw_if_stopped(const char *method_name)
{
    if (error)
        std::rethrow_exception(error);

    if (is_stopped)
        throw runtime_error(string(method_name) + "() called on stopped instance");
}


long GpuGrouperBase::_check_batch(const FrbSnrMap &batch) const
{
    _check_batch_shapes(batch);

    xassert_ge(batch.ichunk_zero_based, 0L);
    xassert_eq(batch.ichunk_fpga_based - batch.ichunk_zero_based, initial_chunk);
    xassert((batch.ibeam >= 0) && (batch.ibeam < total_beams));
    xassert_divisible(batch.ibeam, beams_per_batch);

    return batch.ichunk_zero_based * nbatches + (batch.ibeam / beams_per_batch);
}


void GpuGrouperBase::_check_batch_shapes(const FrbSnrMap &batch) const
{
    xassert(batch.dtype == plan->dtype);
    xassert_eq(batch.nbeams, beams_per_batch);

    xassert_eq(long(batch.ndm_out.size()), ntrees);
    xassert_eq(long(batch.nt_out.size()), ntrees);
    xassert_eq(long(batch.coarse_snr.size()), ntrees);
    xassert_eq(long(batch.argmax_token.size()), ntrees);

    // check_gpu_array() requires arrays on the current device, but the caller's may be another one.
    ksgpu::CudaSetDevice set_device(cuda_device_id);
    const char *where = "GpuGrouperBase::_check_batch_shapes()";

    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &t = plan->trees.at(itree);
        const string tree = "[" + to_string(itree) + "]";

        xassert_eq(batch.ndm_out[itree], t.ndm_out);
        xassert_eq(batch.nt_out[itree], t.nt_out);

        // Any strides are allowed here. Subclasses may have stricter rules.
        check_gpu_array(batch.coarse_snr[itree], plan->dtype, {beams_per_batch, t.ndm_out, t.nt_out},
                        "coarse_snr" + tree, where, /*ncontig=*/ 0);
        check_gpu_array(batch.argmax_token[itree], {beams_per_batch, t.ndm_out, t.nt_out},
                        "argmax_token" + tree, where, /*ncontig=*/ 0);
    }
}


void GpuGrouperBase::_advance_seq_id(long seq_id, const char *method_name)
{
    std::lock_guard<std::mutex> lock(mutex);
    _throw_if_stopped(method_name);

    if (flushed)
        throw runtime_error(string(method_name) + "() called after flush()");

    if (seq_id != next_seq_id) {
        stringstream ss;
        ss << method_name << "(): expected the batch with seq_id=" << next_seq_id << " (ichunk=" << (next_seq_id / nbatches)
           << ", ibatch=" << (next_seq_id % nbatches) << "), got seq_id=" << seq_id << " (ichunk=" << (seq_id / nbatches)
           << ", ibatch=" << (seq_id % nbatches) << ")";
        throw runtime_error(ss.str());
    }

    next_seq_id++;
}


// -------------------------------------------------------------------------------------------------
//
// process_batch() and flush().


void GpuGrouperBase::process_batch(const FrbSnrMap &batch, const Array<ulong> &zeroed_scratch, cudaStream_t stream)
{
    try {
        long seq_id = _check_batch(batch);
        _advance_seq_id(seq_id, "GpuGrouperBase::process_batch");
        _process_batch(batch, seq_id, zeroed_scratch, stream);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


void GpuGrouperBase::flush(const FrbSnrMap &scratch_batch, const Array<ulong> &zeroed_scratch, cudaStream_t stream)
{
    try {
        _flush(scratch_batch, zeroed_scratch, stream);
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


void GpuGrouperBase::_flush(const FrbSnrMap &scratch_batch, const Array<ulong> &zeroed_scratch, cudaStream_t stream)
{
    // For the memsets below. (A memset queued on a stream of another device fails.)
    ksgpu::CudaSetDevice set_device(cuda_device_id);
    long seq0 = 0;

    {
        std::lock_guard<std::mutex> lock(mutex);
        _throw_if_stopped("GpuGrouperBase::flush");

        if (flushed)
            throw runtime_error("GpuGrouperBase::flush() called twice");

        // The zero calls below continue the seq_id sequence from batch 0 of the next chunk.
        if (next_seq_id % nbatches) {
            stringstream ss;
            ss << "GpuGrouperBase::flush(): must come after a whole chunk, but the last call to process_batch()"
               << " was for batch " << ((next_seq_id - 1) % nbatches) << " of " << nbatches << " (chunk " << (next_seq_id / nbatches) << ")";
            throw runtime_error(ss.str());
        }

        seq0 = next_seq_id;
        flush_seq_id = seq0;
    }

    if (flush_nchunks > 0) {
        _check_batch_shapes(scratch_batch);

        // Zeroed once, for all of the calls below: process_batch() never writes its input batch.
        for (long itree = 0; itree < ntrees; itree++) {
            const Array<void> &m = scratch_batch.coarse_snr[itree];
            const Array<uint> &a = scratch_batch.argmax_token[itree];
            xassert(m.is_fully_contiguous() && a.is_fully_contiguous());
            CUDA_CALL(cudaMemsetAsync(m.data, 0, m.size * xdiv(m.dtype.nbits, 8), stream));
            CUDA_CALL(cudaMemsetAsync(a.data, 0, a.size * sizeof(uint), stream));
        }

        long ichunk0 = seq0 / nbatches;

        for (long ichunk = ichunk0; ichunk < ichunk0 + flush_nchunks; ichunk++) {
            for (long ibatch = 0; ibatch < nbatches; ibatch++) {
                FrbSnrMap batch = scratch_batch;   // shallow copy, with this call's metadata
                batch.ichunk_zero_based = ichunk;
                batch.ichunk_fpga_based = ichunk + initial_chunk;
                batch.ibeam = ibatch * beams_per_batch;
                process_batch(batch, zeroed_scratch, stream);
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(mutex);
        flushed = true;
    }

    _end_of_stream();
}


void GpuGrouperBase::_end_of_stream()
{
    _finish_events();
}


// -------------------------------------------------------------------------------------------------
//
// Events.


void GpuGrouperBase::_put_events(const FrbEventList &events)
{
    events.check();
    xassert(events.has_coverage());

    {
        std::lock_guard<std::mutex> lock(mutex);

        // One list per call, in call order (see "Events" in GpuGrouperBase.hpp).
        long seq_id = next_put_seq_id;
        long ichunk = initial_chunk + seq_id / nbatches;
        long b0 = (seq_id % nbatches) * beams_per_batch;
        long b1 = b0 + beams_per_batch;

        if ((seq_id >= next_seq_id) || (events.ichunk != ichunk) || (events.ibeam_start != b0) || (events.ibeam_end != b1)) {
            stringstream ss;
            ss << "GpuGrouperBase::_put_events(): expected the list of process_batch() call seq_id=" << seq_id
               << " (chunk " << ichunk << ", beams [" << b0 << "," << b1 << ")), got a list for chunk " << events.ichunk
               << ", beams [" << events.ibeam_start << "," << events.ibeam_end << "), after " << next_seq_id
               << " calls. A grouper must deliver exactly one list per call, in call order.";
            throw runtime_error(ss.str());
        }

        // coarse_snr_max is given for all of a chunk's lists, or for none: FrbSifterClient
        // requires it, and checking it here also catches a grouper that breaks it offline.
        bool has_csm = (events.coarse_snr_max.size > 0);
        if (seq_id % nbatches == 0)
            chunk_has_csm = has_csm;
        else if (has_csm != chunk_has_csm) {
            stringstream ss;
            ss << "GpuGrouperBase::_put_events(): the list of process_batch() call seq_id=" << seq_id
               << " (chunk " << ichunk << ", beams [" << b0 << "," << b1 << ")) " << (has_csm ? "has" : "has no")
               << " coarse_snr_max, but the chunk's first list " << (chunk_has_csm ? "has one" : "has none")
               << ". coarse_snr_max must be given for all of a chunk's lists, or for none.";
            throw runtime_error(ss.str());
        }

        next_put_seq_id++;

        // Printed before the list is handed off (see "Chunk lines" in GpuGrouperBase.hpp), and
        // under the mutex, which keeps the lines of consecutive calls in order. (AtomicPrint's
        // own lock is a leaf.)
        if (print_chunks) {
            string line = _add_to_chunk_line(events, seq_id);
            if (!line.empty())
                AtomicPrint() << line;
        }

        if (!sifter_client) {
            _throw_if_stopped("GpuGrouperBase::_put_events");
            xassert(!events_finished);
            event_queue.push_back(events);
        }
    }

    // FrbSifterClient::send_events() doesn't block, and copies 'events'.
    if (sifter_client) {
        sifter_client->send_events(events);
        return;
    }

    // notify_one is sound: every events_cv waiter is in get_events() (same predicate), and one
    // list satisfies exactly one of them (work-queue handoff).
    events_cv.notify_one();
}


void GpuGrouperBase::set_print_chunks(bool print_chunks_)
{
    // Under the mutex: _put_events() reads print_chunks under it.
    std::lock_guard<std::mutex> lock(mutex);

    if ((next_seq_id > 0) || (flush_seq_id >= 0))
        throw runtime_error("GpuGrouperBase: print_chunks can only be set before the first process_batch() or flush()");

    this->print_chunks = print_chunks_;
}


void GpuGrouperBase::set_print_events(bool print_events_)
{
    // Under the mutex, as in set_print_chunks().
    std::lock_guard<std::mutex> lock(mutex);

    if ((next_seq_id > 0) || (flush_seq_id >= 0))
        throw runtime_error("GpuGrouperBase: print_events can only be set before the first process_batch() or flush()");
    if (print_events_ && !xmd)
        throw runtime_error("GpuGrouperBase: print_events needs the X-engine metadata (xmd)");

    this->print_events = print_events_;
}


// The UTC time of FPGA count 'fpga', with ms precision (rounded down), e.g. "2026-12-29T14:01:49.310".
static string _utc_string(const XEngineMetadata &xmd, long fpga)
{
    long ns = xmd.unix_ns_at_seq_0 + fpga * xmd.dt_ns_per_seq;
    long sec = ns / 1000000000L;
    long rem = ns % 1000000000L;

    if (rem < 0) {
        sec--;
        rem += 1000000000L;
    }

    time_t t = sec;
    struct tm tm;
    if (!gmtime_r(&t, &tm))
        throw runtime_error("GpuGrouperBase: couldn't convert unix time " + to_string(sec) + " to UTC");

    stringstream ss;
    ss << std::put_time(&tm, "%Y-%m-%dT%H:%M:%S") << "." << std::setw(3) << std::setfill('0') << (rem / 1000000L);
    return ss.str();
}


string GpuGrouperBase::_add_to_chunk_line(const FrbEventList &events, long seq_id)
{
    ChunkLine &c = chunk_line;
    c.nevents += events.size;

    for (long i = 0; i < events.coarse_snr_max.size; i++) {
        double x = events.coarse_snr_max.data[i];
        if (!c.has_csm || (x > c.csm_max)) {
            c.has_csm = true;
            c.csm_max = x;
        }
    }

    // The strongest event: strictly larger S/N, so the first one wins a tie.
    for (long i = 0; i < events.size; i++) {
        double snr = events.snrs.data[i];
        if (c.has_best && !(snr > c.snr))
            continue;
        c.has_best = true;
        c.snr = snr;
        c.dm = events.dms.data[i];
        c.width_ms = events.widths_ms.data[i];
        c.freq_lo_MHz = events.subband_freqs_lo_MHz.data[i];
        c.freq_hi_MHz = events.subband_freqs_hi_MHz.data[i];
        c.beam_id = events.beam_ids.data[i];
    }

    if (print_events && (events.size > 0)) {
        stringstream ss;
        ss << std::fixed;
        for (long i = 0; i < events.size; i++) {
            ss << "\n    snr " << std::setw(5) << std::setprecision(2) << events.snrs.data[i]
               << "  dm " << events.dms.data[i]
               << "  width " << events.widths_ms.data[i] << " ms"
               << "  tree " << events.tree_indices.data[i]
               << "  band " << std::setprecision(1) << events.subband_freqs_lo_MHz.data[i]
               << "-" << events.subband_freqs_hi_MHz.data[i] << " MHz"
               << "  fpga " << events.fpga_timestamps.data[i]
               << "  utc " << _utc_string(*xmd, events.fpga_timestamps.data[i]);
            if (total_beams > 1)
                ss << "  beam " << events.beam_ids.data[i];
        }
        c.event_lines += ss.str();
    }

    if ((seq_id % nbatches) != (nbatches - 1))
        return "";

    // The chunk's last list: format the line ("Chunk lines" in GpuGrouperBase.hpp). The tests
    // rebuild it in python (expected_chunk_line() in pirate_frb/tests/grouper_utils.py),
    // and misc/ch_test/check-logs.py parses it: keep them in sync with any change here.
    stringstream ss;
    ss << std::fixed;

    if (!xmd)
        ss << "grouper";
    else if (total_beams == 1)
        ss << "beam " << xmd->beam_ids.at(0);
    else
        ss << "beamset " << xmd->beamset;

    ss << "  chunk " << (initial_chunk + seq_id / nbatches) << "  coarse_snr_max ";
    if (c.has_csm)
        ss << std::setw(6) << std::setprecision(2) << c.csm_max;
    else
        ss << "  none";

    ss << "  events " << c.nevents;

    if (c.has_best) {
        ss << "  best: snr " << std::setprecision(2) << c.snr
           << "  dm " << std::setprecision(1) << c.dm
           << "  width " << std::setprecision(2) << c.width_ms << " ms"
           << "  band " << std::setprecision(1) << c.freq_lo_MHz << "-" << c.freq_hi_MHz << " MHz";
        if (total_beams > 1)
            ss << "  beam " << c.beam_id;
    }

    if ((flush_seq_id >= 0) && (seq_id >= flush_seq_id))
        ss << "  (flush)";

    ss << c.event_lines;
    chunk_line = ChunkLine();
    return ss.str();
}


void GpuGrouperBase::_finish_events()
{
    {
        std::lock_guard<std::mutex> lock(mutex);

        if (next_put_seq_id != next_seq_id) {
            stringstream ss;
            ss << "GpuGrouperBase: the stream ended after " << next_seq_id << " process_batch() calls, but only "
               << next_put_seq_id << " event lists were delivered. A grouper must deliver exactly one list per call.";
            throw runtime_error(ss.str());
        }

        events_finished = true;
    }

    events_cv.notify_all();
}


std::optional<FrbEventList> GpuGrouperBase::get_events()
{
    std::optional<FrbEventList> ret;
    bool done = try_get_events(-1, ret);   // a negative timeout waits forever
    xassert(done);
    return ret;
}


bool GpuGrouperBase::try_get_events(long timeout_ms, std::optional<FrbEventList> &out)
{
    try {
        if (sifter_client)
            throw runtime_error("GpuGrouperBase::get_events(): this grouper sends its events to"
                                " its sifter client (Params::sifter_client), not to get_events()");

        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(timeout_ms, 0L));
        std::unique_lock<std::mutex> lock(mutex);

        // Done-value convention (notes/stoppable_class.md, "Error reporting"): after a clean
        // stop, the queue drains and then nullopt is returned; after an error stop, the error
        // is rethrown at once.
        for (;;) {
            if (error)
                std::rethrow_exception(error);

            if (!event_queue.empty()) {
                out = std::move(event_queue.front());
                event_queue.pop_front();
                return true;
            }

            if (events_finished || is_stopped) {
                out = std::nullopt;
                return true;
            }

            // The time limit is checked only after the state, so a list that arrived during the
            // last wait is still returned.
            if (timeout_ms < 0)
                events_cv.wait(lock);
            else if (std::chrono::steady_clock::now() >= deadline)
                return false;
            else
                events_cv.wait_until(lock, deadline);
        }
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


// -------------------------------------------------------------------------------------------------


shared_ptr<GpuGrouperBase> make_cpp_grouper(const GpuGrouperBase::Params &params)
{
    xassert(params.plan);
    const GrouperConfig &gc = params.grouper.empty() ? params.plan->config.grouper : params.grouper;

    // The C++ groupers. (Keep in sync with GrouperConfig::is_cpp_type().)
    if (gc.type == "bowtie")
        return GpuBowtieGrouper::create(params);

    stringstream ss;
    if (gc.empty())
        ss << "make_cpp_grouper(): no grouper (neither Params::grouper nor the plan's config has a 'grouper:' block)";
    else
        ss << "make_cpp_grouper(): '" << gc.type << "' is not a C++ grouper; python groupers run in a grouper"
           << " process (pirate_frb run grouper, fed by 'run server -x'), or offline";
    throw runtime_error(ss.str());
}


}  // namespace pirate
