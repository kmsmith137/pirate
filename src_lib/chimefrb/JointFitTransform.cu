#include "../../include/pirate/chimefrb/JointFitTransform.hpp"
#include "../../include/pirate/chimefrb/BonsaiMaskFiller.hpp"

#include <sstream>
#include <ksgpu/xassert.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


static optional<uint64_t> _checked_seed(const string &class_name, const optional<uint64_t> &seed, long nt_unpadded)
{
    if (seed && (nt_unpadded % 128)) {
        stringstream ss;
        ss << class_name << ": expected nt_unpadded to be a multiple of 128 (as PipelineContext.t0 must be), got nt_unpadded=" << nt_unpadded;
        throw runtime_error(ss.str());
    }
    return seed;
}


JointFitTransform::JointFitTransform(const string &class_name_, long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_,
                                     long nt_postpadding_, long nt_node_, long nfreq_intervals_, const JointSplineFitSettings &settings_,
                                     long num_joint_fits, const optional<uint64_t> &seed_, long default_max_iterations) :
    GpuTransform(class_name_, nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_),
    _fit(class_name_, nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_, nfreq_intervals_, settings_,
         default_max_iterations),
    nt_node(nt_node_),
    nfreq_intervals(nfreq_intervals_),
    settings(_fit.settings),
    seed(_checked_seed(class_name_, seed_, nt_unpadded_)),
    nt_window(_fit.nt_window)
{
    for (Array<long> *counts: { &flag_counts, &iteration_counts, &failed_counts, &limit_counts })
        *counts = Array<long>({nbeams, num_joint_fits}, af_gpu | af_zero);
}


void JointFitTransform::declare_arrays(PipelineContext &ctx)
{
    pa_saved_look = add_pstate<float> (ctx, "saved_look", {nbeams, nfreq, nt_node});
    pa_saved_mask = add_pstate<uint> (ctx, "saved_mask", {nbeams, nfreq_rfi, nt_node/32});
    _pa_fit_scratch = add_scratch<char> (ctx, "fit_scratch", {_fit.scratch_nbytes()});
}


// Throws if the context doesn't say which block it is.
static FitNoise _noise_from_context(const string &class_name, uint64_t seed, long nbeams, const PipelineContext &ctx)
{
    BonsaiMaskFiller::check_beam_ids_and_t0(class_name, ctx.beam_ids, ctx.t0);
    xassert_eq(long(ctx.beam_ids.size()), nbeams);
    for (long b = 1; b < nbeams; b++)
        if (ctx.beam_ids[b] != ctx.beam_ids[0] + b)
            throw runtime_error(class_name + ".launch(): expected PipelineContext.beam_ids to be consecutive");

    return { seed, ctx.beam_ids[0], ctx.t0 };
}


void JointFitTransform::_launch(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream,
                                StageTimer *timer, map<string, Array<float>> *kept, const Array<int> &force_fail) const
{
    FitWindowArgs args;
    if (seed)
        args.noise = _noise_from_context(class_name, *seed, nbeams, ctx);
    args.intensity = intensity;
    args.rfi_mask = rfi_mask;
    args.stream = stream;
    args.saved_look = ctx[pa_saved_look];
    args.saved_mask = ctx[pa_saved_mask];
    args.scratch = ctx[_pa_fit_scratch];
    args.flag_counts = flag_counts;
    args.iteration_counts = iteration_counts;
    args.failed_counts = failed_counts;
    args.limit_counts = limit_counts;
    args.timer = timer;
    args.kept = kept;
    args.force_fail = force_fail;

    // Whatever can throw comes before the FitWindow, whose constructor changes the state.
    FitWindow w(_fit, args);
    launch_fits(w, ctx);
    w.finish();
}


void JointFitTransform::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    _launch(intensity, rfi_mask, ctx, stream, nullptr, nullptr, {});
}


map<string, Array<float>> JointFitTransform::launch_for_test(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
                                                             cudaStream_t stream, const Array<int> &force_fail) const
{
    check_launch_args(intensity, rfi_mask, ctx);
    map<string, Array<float>> kept;
    _launch(intensity, rfi_mask, ctx, stream, nullptr, &kept, force_fail);
    return kept;
}


vector<pair<string,double>> JointFitTransform::launch_timed(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
                                                            cudaStream_t stream) const
{
    check_launch_args(intensity, rfi_mask, ctx);
    StageTimer timer(stream);
    _launch(intensity, rfi_mask, ctx, stream, &timer, nullptr, {});
    return timer.finish();
}


}}  // namespace pirate::chimefrb
