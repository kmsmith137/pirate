#include "../../include/pirate/chimefrb/WeightedJointDetrender.hpp"

#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// The operation is described in WeightedJointDetrender.hpp. There are no kernels here: the fit is in JointSplineFit.cu.


WeightedJointDetrender::WeightedJointDetrender(long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_, long nt_postpadding_,
                                               long nt_node_, long nfreq_intervals_, long maxiter_) :
    GpuTransform("WeightedJointDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_),
    _fit("WeightedJointDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_,
         nfreq_intervals_, maxiter_, max_iterations),
    nt_node(nt_node_),
    nfreq_intervals(nfreq_intervals_),
    maxiter(maxiter_),
    nt_window(_fit.nt_window)
{
    flag_counts = Array<long>({nbeams}, af_gpu | af_zero);
    iteration_counts = Array<long>({nbeams}, af_gpu | af_zero);
    failed_counts = Array<long>({nbeams}, af_gpu | af_zero);
    slow_counts = Array<long>({nbeams}, af_gpu | af_zero);
}


WeightedJointDetrender::~WeightedJointDetrender() { }


void WeightedJointDetrender::declare_arrays(PipelineContext &ctx)
{
    pa_W = attach_global<float> (ctx, "W", vector<long> {nbeams, nfreq, nt_window/32});
    pa_saved_intensity = add_pstate<float> (ctx, "saved_intensity", {nbeams, nfreq, nt_node});
    pa_saved_mask = add_pstate<uint> (ctx, "saved_mask", {nbeams, nfreq_rfi, nt_node/32});
    pa_fit_scratch = add_scratch<char> (ctx, "fit_scratch", {_fit.scratch_nbytes()});
}


void WeightedJointDetrender::launch_fits(FitWindow &w, PipelineContext &ctx) const
{
    const Array<float> W = ctx[pa_W];
    w.fit(W);
    w.write({.scale = W});
}


FitWindowArgs WeightedJointDetrender::_window_args(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    FitWindowArgs ret;
    ret.intensity = intensity;
    ret.rfi_mask = rfi_mask;
    ret.stream = stream;
    ret.saved_look = ctx[pa_saved_intensity];
    ret.saved_mask = ctx[pa_saved_mask];
    ret.scratch = ctx[pa_fit_scratch];
    ret.flag_counts = flag_counts;
    ret.iteration_counts = iteration_counts;
    ret.failed_counts = failed_counts;
    ret.slow_counts = slow_counts;
    return ret;
}


void WeightedJointDetrender::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    FitWindow w(_fit, _window_args(intensity, rfi_mask, ctx, stream));
    launch_fits(w, ctx);
    w.finish();
}


map<string, Array<float>> WeightedJointDetrender::launch_for_test(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
                                                                  cudaStream_t stream, const Array<int> &force_fail) const
{
    check_launch_args(intensity, rfi_mask, ctx);
    map<string, Array<float>> kept;
    FitWindowArgs args = _window_args(intensity, rfi_mask, ctx, stream);
    args.kept = &kept;
    args.force_fail = force_fail;

    FitWindow w(_fit, args);
    launch_fits(w, ctx);
    w.finish();
    return kept;
}


vector<double> WeightedJointDetrender::launch_timed(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    check_launch_args(intensity, rfi_mask, ctx);
    StageTimer timer(stream);
    FitWindowArgs args = _window_args(intensity, rfi_mask, ctx, stream);
    args.timer = &timer;

    FitWindow w(_fit, args);
    launch_fits(w, ctx);
    w.finish();
    xassert(timer.names == stage_names());
    return timer.finish();
}


vector<string> WeightedJointDetrender::stage_names()
{
    vector<string> ret = FitWindow::stage_names(1);
    ret.push_back("finish");
    return ret;
}


}}  // namespace pirate::chimefrb
