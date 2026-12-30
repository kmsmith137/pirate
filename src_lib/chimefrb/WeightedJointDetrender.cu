#include "../../include/pirate/chimefrb/WeightedJointDetrender.hpp"
#include "../../include/pirate/chimefrb/JointDetrenderKernels.hpp"

#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// The operation is described in WeightedJointDetrender.hpp. There are no kernels here: the fit is in JointSplineFit.cu, and
// its kernels, which also write the output, are in JointDetrenderKernels.cu.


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
    JdArgs unused;
    pa_W = attach_global<float> (ctx, "W", vector<long> {nbeams, nfreq, nt_window/32});
    pa_saved_intensity = add_pstate<float> (ctx, "saved_intensity", {nbeams, nfreq, nt_node});
    pa_saved_mask = add_pstate<uint> (ctx, "saved_mask", {nbeams, nfreq_rfi, nt_node/32});
    pa_fit_scratch = add_scratch<char> (ctx, "fit_scratch", {_fit.set_scratch(unused, nullptr)});
}


void WeightedJointDetrender::_fill_args(JdArgs &a, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx) const
{
    _fit.init_args(a, intensity.data, rfi_mask.data, ctx[pa_saved_intensity].data, ctx[pa_saved_mask].data);
    _fit.set_scratch(a, ctx[pa_fit_scratch].data);

    a.W = ctx[pa_W].data;
    a.W_beam_stride = nfreq * (nt_window/32);
    a.out_mode = jd_out_masked_weighted;
    a.mask_if_unconverged = 1;      // every failure sets JdArgs::failed. (In spite of the name, this does not change the mask.)

    static_assert(sizeof(long) == sizeof(unsigned long long));
    a.flag_counts = reinterpret_cast<unsigned long long *>(flag_counts.data);
    a.iteration_counts = reinterpret_cast<unsigned long long *>(iteration_counts.data);
    a.failed_counts = reinterpret_cast<unsigned long long *>(failed_counts.data);
    a.slow_counts = reinterpret_cast<unsigned long long *>(slow_counts.data);
}


void WeightedJointDetrender::_launch(const JdArgs &a, cudaStream_t stream, StageTimer *timer) const
{
    _fit.swap_lookback(a, stream);
    _fit.solve(a, stream, timer);
    jd_launch_failure_test(a, 0, stream);     // before write_output(), which writes 0 if the fit has failed
    _fit.write_output(a, stream);
    if (timer)
        timer->mark("pass2");
}


void WeightedJointDetrender::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    JdArgs a;
    _fill_args(a, intensity, rfi_mask, ctx);
    _launch(a, stream, nullptr);
}


void WeightedJointDetrender::launch_for_test(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream,
                                             const Array<int> &force_fail) const
{
    check_launch_args(intensity, rfi_mask, ctx);
    xassert_shape_eq(force_fail, ({nbeams}));
    xassert(force_fail.is_fully_contiguous() && force_fail.on_gpu());

    JdArgs a;
    _fill_args(a, intensity, rfi_mask, ctx);
    a.force_fail = force_fail.data;
    _launch(a, stream, nullptr);
}


vector<double> WeightedJointDetrender::launch_timed(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    check_launch_args(intensity, rfi_mask, ctx);
    JdArgs a;
    _fill_args(a, intensity, rfi_mask, ctx);

    StageTimer timer(stream);
    _launch(a, stream, &timer);
    xassert(timer.names == stage_names());
    return timer.finish();
}


vector<string> WeightedJointDetrender::stage_names()
{
    // The lookback swap is part of 'prologue', and the failure test of 'pass2'.
    return { "prologue", "setup", "factor", "pass1", "solve", "pass2" };
}


}}  // namespace pirate::chimefrb
