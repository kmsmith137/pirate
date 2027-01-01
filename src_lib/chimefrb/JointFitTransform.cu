#include "../../include/pirate/chimefrb/JointFitTransform.hpp"
#include "../../include/pirate/chimefrb/BonsaiMaskFiller.hpp"
#include "../../include/pirate/inlines.hpp"   // xdiv()

#include <sstream>
#include <ksgpu/xassert.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// Throws if the splines are missing in 'params', or not allowed.
static long _checked_nt_node(const string &class_name, const PipelineTransform::Params &params)
{
    params.require_detrender(class_name);
    JointSplineFit::check_splines(class_name, params.nt_unpadded, params.nt_postpadding, params.detrender_nt_node, params.detrender_nfreq_intervals);
    return params.detrender_nt_node;
}


static optional<uint64_t> _checked_seed(const string &class_name, const PipelineTransform::Params &params, bool uses_noise)
{
    if (!uses_noise)
        return nullopt;
    if (params.nt_unpadded % 128) {
        stringstream ss;
        ss << class_name << ": expected nt_unpadded to be a multiple of 128 (as PipelineContext.t0 must be), got nt_unpadded=" << params.nt_unpadded;
        throw runtime_error(ss.str());
    }
    return params.get_seed(class_name);
}


JointFitTransform::JointFitTransform(const string &class_name_, const Params &params_, const JointSplineFitSettings &settings_,
                                     long num_joint_fits, bool uses_noise, long default_max_iterations) :
    PipelineTransform(class_name_, params_),
    nt_node(_checked_nt_node(class_name_, params_)),
    nfreq_intervals(params_.detrender_nfreq_intervals),
    settings(JointSplineFit::checked_settings(class_name_, settings_, default_max_iterations)),
    seed(_checked_seed(class_name_, params_, uses_noise)),
    nt_window(nt_node + nt_padded),
    _num_joint_fits(num_joint_fits)
{ }


void JointFitTransform::initialize_checked(PipelineContext &ctx)
{
    if (seed && (nbeams > FitNoise::max_nbeams)) {
        stringstream ss;
        ss << class_name << ": a transform that makes simulated noise can process at most " << FitNoise::max_nbeams << " beams, got nbeams=" << nbeams;
        throw runtime_error(ss.str());
    }

    _fit = make_unique<const JointSplineFit> (class_name, nbeams, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals,
                                              settings, settings.max_iterations);
    xassert_eq(_fit->nt_window, nt_window);

    pa_saved_look = create_array<float> (ctx, "saved_look", {nfreq, nt_node}, false, true);             // is_global=false, persistent=true
    pa_saved_mask = create_array<uint> (ctx, "saved_mask", {nfreq_coarse, nt_node/32}, false, true);    // is_global=false, persistent=true

    pa_flag_counts = create_array<long> (ctx, "flag_counts", {_num_joint_fits}, false, true);              // is_global=false, persistent=true
    pa_iteration_counts = create_array<long> (ctx, "iteration_counts", {_num_joint_fits}, false, true);    // is_global=false, persistent=true
    pa_failed_counts = create_array<long> (ctx, "failed_counts", {_num_joint_fits}, false, true);          // is_global=false, persistent=true
    pa_limit_counts = create_array<long> (ctx, "limit_counts", {_num_joint_fits}, false, true);            // is_global=false, persistent=true

    // The workspace of the fit is one block with many arrays, one after the other, and each of them has all beams. So ctx[_pa_fit_scratch]
    // has the right size, but its slice [b] is NOT the data of beam b.
    _pa_fit_scratch = create_array<char> (ctx, "fit_scratch", {xdiv(_fit->scratch_nbytes(), nbeams)}, false, false);    // is_global=false, persistent=false
}


// Throws if the context doesn't say which chunk it is.
static FitNoise _noise_from_context(const string &class_name, uint64_t seed, long nbeams, const PipelineContext &ctx)
{
    BonsaiMaskFiller::check_beam_ids_and_t0(class_name, ctx.beam_ids, ctx.t0);
    xassert_eq(long(ctx.beam_ids.size()), nbeams);
    return { seed, ctx.beam_ids, ctx.t0 };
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
    args.scratch = ctx[_pa_fit_scratch].reshape({_fit->scratch_nbytes()});
    args.flag_counts = ctx[pa_flag_counts];
    args.iteration_counts = ctx[pa_iteration_counts];
    args.failed_counts = ctx[pa_failed_counts];
    args.limit_counts = ctx[pa_limit_counts];
    args.timer = timer;
    args.kept = kept;
    args.force_fail = force_fail;

    // Whatever can throw comes before the FitWindow, whose constructor changes the state.
    FitWindow w(*_fit, args);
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
    begin_launch(intensity, rfi_mask, ctx, stream);
    map<string, Array<float>> kept;
    _launch(intensity, rfi_mask, ctx, stream, nullptr, &kept, force_fail);
    end_launch(ctx, stream);
    return kept;
}


vector<pair<string,double>> JointFitTransform::launch_timed(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
                                                            cudaStream_t stream) const
{
    begin_launch(intensity, rfi_mask, ctx, stream);
    StageTimer timer(stream);
    _launch(intensity, rfi_mask, ctx, stream, &timer, nullptr, {});
    end_launch(ctx, stream);
    return timer.finish();
}


}}  // namespace pirate::chimefrb
