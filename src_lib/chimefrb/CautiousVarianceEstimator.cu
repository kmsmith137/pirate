#include "../../include/pirate/chimefrb/CautiousVarianceEstimator.hpp"
#include "../../include/pirate/chimefrb/BonsaiMaskFiller.hpp"
#include "../../include/pirate/chimefrb/JointSplineFitKernels.hpp"
#include "../../include/pirate/chimefrb/bonsai_device.hpp"

#include <cmath>
#include <sstream>
#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// The algorithm is described in CautiousVarianceEstimator.hpp. The fit and the sums of squares are done by the kernels in
// JointSplineFitKernels.cu. The only kernel here is the running mean.


// Warp = one channel of one beam. The running variance over the unpadded block, one 32-sample segment after another, from
// the sums of squares in a.squares. Updates 'state' (B, 2, F), and writes V (B, F, nt_padded/32): the value after each
// segment, and the final value in the postpadding.
//
// The loop over segments is sequential, and all lanes do it. But memory is read and written 32 segments at a time: lane i
// has segment i of each group of 32.
__global__ void __launch_bounds__(128) cve_running_variance(const JdArgs a, const float var_weight, const float variance_correction,
                                                            float *state, float *Vout)
{
    const int ib = blockIdx.y, f = 4*blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (f >= a.nfreq)
        return;

    const int nu = a.nt_unpadded / 32, np = a.nt_padded / 32;     // segments of the unpadded, and of the padded block
    const int rf = a.nfreq / a.nfreq_rfi;
    const bool failed = (a.failed[ib] != 0);

    // Per-warp offsets: one row of each array.
    const float *squares = a.squares + ((long)ib * a.nfreq + f) * nu;
    const uint *mask = a.mw + ((long)ib * a.nfreq_rfi + f/rf) * a.nww + a.ht/32;       // after the lookback
    Vout += ((long)ib * a.nfreq + f) * np;
    state += (long)ib * 2 * a.nfreq + f;

    float V = state[0], D = state[a.nfreq];
    float unused = 0.0f;           // bonsai's weight W

    for (int s0 = 0; s0 < nu; s0 += 32) {
        const int s = s0 + lane;

        // This lane's segment: the number of good samples, and their sum of squares. After a failed fit, everything
        // counts as masked. So does a segment whose sum is not finite (data near the float32 limit): a NaN would stay
        // in V for good. The test is on the bits, since -use_fast_math is on.
        float ngood = 0.0f, sum = 0.0f;
        if (!failed && (s < nu)) {
            const float x = variance_correction * squares[s];
            if ((__float_as_uint(x) & 0x7f800000u) != 0x7f800000u) {
                ngood = float(__popc(mask[s]));
                sum = x;
            }
        }

        float Vs = 0.0f;           // V after this lane's segment
        for (int i = 0; i < min(32, nu - s0); i++) {
            bonsai_update(V, D, unused, __shfl_sync(~0u, ngood, i), __shfl_sync(~0u, sum, i), var_weight, 1.0f);
            if (i == lane)
                Vs = V;
        }
        if (s < nu)
            Vout[s] = Vs;
    }

    for (int s = nu + lane; s < np; s += 32)
        Vout[s] = V;

    if (lane == 0) {
        state[0] = V;
        state[a.nfreq] = D;
    }
}


// -------------------------------------------------------------------------------------------------
//
// Constructor


// Checks the parameters that are not checked elsewhere. Returns dt_sample.
static double _checked_dt_sample(const string &class_name, double dt_sample, double variance_timescale,
                                 double variance_correction, double prelude_timescale)
{
    // Written so that NaN fails.
    auto check = [&](const char *name, double x, bool ok, const char *what) {
        if (!(ok && isfinite(x))) {
            stringstream ss;
            ss << class_name << ": expected " << name << " to be " << what << " and finite, got " << x;
            throw runtime_error(ss.str());
        }
    };
    check("dt_sample (the length of a time sample, in seconds)", dt_sample, dt_sample > 0.0, "positive");
    check("variance_timescale", variance_timescale, variance_timescale > 0.0, "positive");
    check("variance_correction", variance_correction, variance_correction > 0.0, "positive");
    check("prelude_timescale", prelude_timescale, prelude_timescale >= 0.0, ">= 0");
    return dt_sample;
}


CautiousVarianceEstimator::CautiousVarianceEstimator(
    long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_, long nt_postpadding_, double dt_sample_,
    long nt_node_, long nfreq_intervals_, double variance_timescale_, double variance_correction_,
    double prelude_timescale_, long maxiter_) :
    GpuTransform("CautiousVarianceEstimator", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_),
    _fit("CautiousVarianceEstimator", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_,
         nfreq_intervals_, maxiter_),
    dt_sample(_checked_dt_sample(class_name, dt_sample_, variance_timescale_, variance_correction_, prelude_timescale_)),
    nt_node(nt_node_),
    nfreq_intervals(nfreq_intervals_),
    variance_timescale(variance_timescale_),
    variance_correction(variance_correction_),
    prelude_timescale(prelude_timescale_),
    maxiter(maxiter_),
    var_weight(BonsaiMaskFiller::checked_var_weight(class_name, dt_sample_, variance_timescale_)),
    nt_window(_fit.nt_window)
{
    flag_counts = Array<long>({nbeams}, af_gpu | af_zero);
    iteration_counts = Array<long>({nbeams}, af_gpu | af_zero);
    failed_counts = Array<long>({nbeams}, af_gpu | af_zero);
}


CautiousVarianceEstimator::~CautiousVarianceEstimator() { }


// -------------------------------------------------------------------------------------------------
//
// Arrays and launch


void CautiousVarianceEstimator::declare_arrays(PipelineContext &ctx)
{
    pa_state = add_pstate<float> (ctx, "state", {nbeams, 2, nfreq});
    pa_saved_look = add_pstate<float> (ctx, "saved_look", {nbeams, nfreq, nt_node});
    pa_saved_mask = add_pstate<uint> (ctx, "saved_mask", {nbeams, nfreq_rfi, nt_node/32});

    pa_V = create_global<float> (ctx, "V", {nbeams, nfreq, nt_padded/32});

    JdArgs unused;
    pa_fit_scratch = add_scratch<char> (ctx, "fit_scratch", {_fit.set_scratch(unused, nullptr)});
    pa_squares = add_scratch<float> (ctx, "squares", {nbeams, nfreq, nt_unpadded/32});
}


void CautiousVarianceEstimator::_fill_args(JdArgs &a, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx) const
{
    _fit.init_args(a, intensity.data, rfi_mask.data, ctx[pa_saved_look].data, ctx[pa_saved_mask].data);
    _fit.set_scratch(a, ctx[pa_fit_scratch].data);

    a.mask_if_unconverged = 1;      // every failure takes effect
    a.out_mode = jd_out_squares;
    a.squares = ctx[pa_squares].data;

    static_assert(sizeof(long) == sizeof(unsigned long long));
    a.flag_counts = reinterpret_cast<unsigned long long *>(flag_counts.data);
    a.iteration_counts = reinterpret_cast<unsigned long long *>(iteration_counts.data);
    a.failed_counts = reinterpret_cast<unsigned long long *>(failed_counts.data);
}


void CautiousVarianceEstimator::_launch(JdArgs &a, PipelineContext &ctx, cudaStream_t stream, StageTimer *timer) const
{
    _fit.swap_lookback(a, stream);
    _fit.solve(a, stream, timer);
    jd_launch_failure_test(a, 0, stream);
    _fit.write_output(a, stream);
    if (timer)
        timer->mark("squares");

    const dim3 grid(int((nfreq + 3) / 4), int(nbeams));
    cve_running_variance<<< grid, 128, 0, stream >>> (a, float(var_weight), float(variance_correction), ctx[pa_state].data, ctx[pa_V].data);
    CUDA_PEEK("cve_running_variance");
    jd_launch_clear_failed_lookback(a, stream);
    if (timer)
        timer->mark("running_variance");
}


void CautiousVarianceEstimator::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    JdArgs a;
    _fill_args(a, intensity, rfi_mask, ctx);
    _launch(a, ctx, stream, nullptr);
}


Array<float> CautiousVarianceEstimator::launch_for_test(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
                                                        cudaStream_t stream, const Array<int> &force_fail) const
{
    check_launch_args(intensity, rfi_mask, ctx);
    if (force_fail.size > 0) {
        xassert_shape_eq(force_fail, ({nbeams}));
        xassert(force_fail.is_fully_contiguous() && force_fail.on_gpu());
    }

    JdArgs a;
    _fill_args(a, intensity, rfi_mask, ctx);
    a.force_fail = (force_fail.size > 0) ? force_fail.data : nullptr;
    _launch(a, ctx, stream, nullptr);

    Array<float> ret({nbeams, nfreq, nt_unpadded/32}, af_gpu);
    CUDA_CALL(cudaMemcpyAsync(ret.data, a.squares, ret.size * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    return ret;
}


vector<double> CautiousVarianceEstimator::launch_timed(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
                                                       cudaStream_t stream) const
{
    check_launch_args(intensity, rfi_mask, ctx);
    JdArgs a;
    _fill_args(a, intensity, rfi_mask, ctx);

    StageTimer timer(stream);
    _launch(a, ctx, stream, &timer);
    xassert(timer.names == stage_names());
    return timer.finish();
}


vector<string> CautiousVarianceEstimator::stage_names()
{
    // The lookback swap is part of the prologue, and the failure test of 'squares'.
    return { "prologue", "setup", "factor", "pass1", "solve", "squares", "running_variance" };
}


}}  // namespace pirate::chimefrb
