#include "../include/pirate/GpuGrouperBase.hpp"
#include "../include/pirate/DedispersionPlan.hpp"
#include "../include/pirate/FrbSifterClient.hpp"
#include "../include/pirate/XEngineMetadata.hpp"
#include "../include/pirate/inlines.hpp"   // xdiv()

#include <stdexcept>
#include <string>

#include <ksgpu/xassert.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif


GpuGrouperBase::GpuGrouperBase(const Params &params) :
    plan(params.plan),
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

    // Errors only: see the comment at the 'sifter_client' declaration.
    if (e && sifter_client)
        sifter_client->stop(e);

    _on_stop(e);
}


void GpuGrouperBase::_throw_if_stopped(const char *method_name)
{
    if (error)
        std::rethrow_exception(error);

    if (is_stopped)
        throw runtime_error(string(method_name) + "() called on stopped instance");
}


long GpuGrouperBase::_check_batch(const GpuDedisperser::Outputs &batch) const
{
    xassert(batch.dtype == plan->dtype);
    xassert_eq(batch.nbeams, beams_per_batch);
    xassert_ge(batch.ichunk_zero_based, 0L);
    xassert_eq(batch.ichunk_fpga_based - batch.ichunk_zero_based, initial_chunk);
    xassert((batch.ibeam >= 0) && (batch.ibeam < total_beams));
    xassert_divisible(batch.ibeam, beams_per_batch);

    xassert_eq(long(batch.ndm_out.size()), ntrees);
    xassert_eq(long(batch.nt_out.size()), ntrees);
    xassert_eq(long(batch.out_max.size()), ntrees);
    xassert_eq(long(batch.out_argmax.size()), ntrees);

    for (long itree = 0; itree < ntrees; itree++) {
        const DedispersionTree &t = plan->trees.at(itree);
        const Array<void> &m = batch.out_max[itree];
        const Array<uint> &a = batch.out_argmax[itree];

        xassert_eq(batch.ndm_out[itree], t.ndm_out);
        xassert_eq(batch.nt_out[itree], t.nt_out);
        xassert(m.dtype == plan->dtype);
        xassert_shape_eq(m, ({beams_per_batch, t.ndm_out, t.nt_out}));
        xassert_shape_eq(a, ({beams_per_batch, t.ndm_out, t.nt_out}));
        xassert(m.on_gpu() && a.on_gpu());
    }

    return batch.ichunk_zero_based * nbatches + (batch.ibeam / beams_per_batch);
}


// -------------------------------------------------------------------------------------------------
//
// Events.


void GpuGrouperBase::_put_events(const FrbEventList &events)
{
    events.check();
    xassert(events.has_coverage());

    // FrbSifterClient::send_events() doesn't block, and copies 'events'.
    if (sifter_client) {
        sifter_client->send_events(events);
        return;
    }

    {
        std::lock_guard<std::mutex> lock(mutex);
        _throw_if_stopped("GpuGrouperBase::_put_events");
        xassert(!events_finished);
        event_queue.push_back(events);
    }

    // notify_one is sound: every events_cv waiter is in get_events() (same predicate), and one
    // list satisfies exactly one of them (work-queue handoff).
    events_cv.notify_one();
}


void GpuGrouperBase::_finish_events()
{
    {
        std::lock_guard<std::mutex> lock(mutex);
        events_finished = true;
    }

    events_cv.notify_all();
}


std::optional<FrbEventList> GpuGrouperBase::get_events()
{
    try {
        if (sifter_client)
            throw runtime_error("GpuGrouperBase::get_events(): this grouper sends its events to"
                                " its sifter client (Params::sifter_client), not to get_events()");

        std::unique_lock<std::mutex> lock(mutex);

        // Done-value convention (notes/stoppable_class.md, "Error reporting"): after a clean
        // stop, the queue drains and then nullopt is returned; after an error stop, the error
        // is rethrown at once.
        for (;;) {
            if (error)
                std::rethrow_exception(error);

            if (!event_queue.empty()) {
                FrbEventList ret = std::move(event_queue.front());
                event_queue.pop_front();
                return ret;
            }

            if (events_finished || is_stopped)
                return std::nullopt;

            events_cv.wait(lock);
        }
    } catch (...) {
        stop(std::current_exception());
        throw;
    }
}


}  // namespace pirate
