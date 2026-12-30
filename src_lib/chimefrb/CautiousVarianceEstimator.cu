#include "../../include/pirate/chimefrb/CautiousVarianceEstimator.hpp"
#include "../../include/pirate/chimefrb/BonsaiMaskFiller.hpp"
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


// The algorithm is described in CautiousVarianceEstimator.hpp. The fit and the sums of squares are done by a FitWindow
// (JointSplineFit.hpp). The only kernel here is the running mean.


// Warp = one channel of one beam. The running variance over the unpadded block, one 32-sample segment after another, from
// their sums of squares. Writes the value after each segment, and the final value in the postpadding. After a failed fit, the
// window's mask is 0, so that V stays the same.
//
//   mask       (nbeams, nfreq_rfi, nseg_window): the window's mask
//   squares    (nbeams, nfreq, nseg_unpadded)
//   state      (nbeams, 2, nfreq): V and D at the block end, updated
//   Vout       (nbeams, nfreq, nseg_padded)
//
// The loop over segments is sequential, and all lanes do it. But memory is read and written 32 segments at a time: lane i
// has segment i of each group of 32.
__global__ void __launch_bounds__(128) cve_running_variance(const FitGeometry g, const uint *mask, const float *squares, const float var_weight,
                                                            const float variance_correction, float *state, float *Vout)
{
    const int ib = blockIdx.y, f = 4*blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (f >= g.nfreq)
        return;

    const int nu = g.nseg_unpadded, np = g.nseg_padded;
    const int rf = g.nfreq / g.nfreq_rfi;

    // Per-warp offsets: one row of each array.
    mask += ((long)ib * g.nfreq_rfi + f/rf) * g.nseg_window + g.nseg_look;       // after the lookback
    squares += ((long)ib * g.nfreq + f) * nu;
    Vout += ((long)ib * g.nfreq + f) * np;
    state += (long)ib * 2 * g.nfreq + f;

    float V = state[0], D = state[g.nfreq];
    float unused = 0.0f;           // bonsai's weight W

    for (int s0 = 0; s0 < nu; s0 += 32) {
        const int s = s0 + lane;

        // This lane's segment: the number of good samples, and their sum of squares. A segment whose sum is not finite
        // (data near the float32 limit) counts as masked: a NaN would stay in V for good. The test is on the bits, since
        // -use_fast_math is on.
        float ngood = 0.0f, sum = 0.0f;
        if (s < nu) {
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
        state[g.nfreq] = D;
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

    pa_fit_scratch = add_scratch<char> (ctx, "fit_scratch", {_fit.scratch_nbytes()});
    pa_squares = add_scratch<float> (ctx, "squares", {nbeams, nfreq, nt_unpadded/32});
}


void CautiousVarianceEstimator::launch_fits(FitWindow &w, PipelineContext &ctx) const
{
    Array<float> squares = ctx[pa_squares];
    w.fit();
    w.sum_squares(squares);

    const dim3 grid(int((nfreq + 3) / 4), int(nbeams));
    cve_running_variance<<< grid, 128, 0, w.stream >>> (w.geometry, w.mask(), squares.data, float(var_weight), float(variance_correction),
                                                        ctx[pa_state].data, ctx[pa_V].data);
    CUDA_PEEK("cve_running_variance");
    w.mark("running_variance");
    w.keep("squares", squares);
}


FitWindowArgs CautiousVarianceEstimator::_window_args(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    FitWindowArgs ret;
    ret.intensity = intensity;
    ret.rfi_mask = rfi_mask;
    ret.stream = stream;
    ret.saved_look = ctx[pa_saved_look];
    ret.saved_mask = ctx[pa_saved_mask];
    ret.scratch = ctx[pa_fit_scratch];
    ret.flag_counts = flag_counts;
    ret.iteration_counts = iteration_counts;
    ret.failed_counts = failed_counts;
    return ret;
}


void CautiousVarianceEstimator::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    FitWindow w(_fit, _window_args(intensity, rfi_mask, ctx, stream));
    launch_fits(w, ctx);
    w.finish();
}


map<string, Array<float>> CautiousVarianceEstimator::launch_for_test(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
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


vector<double> CautiousVarianceEstimator::launch_timed(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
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


vector<string> CautiousVarianceEstimator::stage_names()
{
    vector<string> ret = FitWindow::stage_names(1, "sum_squares");
    ret.push_back("running_variance");
    ret.push_back("finish");
    return ret;
}


}}  // namespace pirate::chimefrb
