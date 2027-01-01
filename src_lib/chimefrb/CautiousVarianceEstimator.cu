#include "../../include/pirate/chimefrb/CautiousVarianceEstimator.hpp"
#include "../../include/pirate/chimefrb/BonsaiMaskFiller.hpp"
#include "../../include/pirate/chimefrb/bonsai_device.hpp"

#include <cmath>
#include <sstream>
#include <ksgpu/cuda_utils.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// The python docstring of CautiousVarianceEstimator describes the algorithm. The fit and the sums of squares are done by a FitWindow
// (vibe_coded/JointSplineFit.hpp). The only kernel here is the running mean.


// Warp = one channel of one beam. The running variance over the chunk, one vbin (32 samples in time) after
// another, from their sums of squares. Writes the value after each vbin, and the final value in the postpadding. After a failed
// fit, the window's mask is 0, so that V stays the same.
//
//   mask       (nbeams, nfreq_coarse, nvbin_window): the window's mask
//   squares    (nbeams, nfreq, nvbin_unpadded)
//   state      (nbeams, 2, nfreq): V and D at the end of the chunk, updated
//   Vout       (nbeams, nfreq, nvbin_padded)
//
// The loop over vbins is sequential, and all lanes do it. But memory is read and written 32 vbins at a time: lane i
// has vbin i of each group of 32.
__global__ void __launch_bounds__(128) cve_running_variance(const FitGeometry g, const uint *mask, const float *squares, const float var_weight,
                                                            const float variance_correction, float *state, float *Vout)
{
    const int ib = blockIdx.y, f = 4*blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (f >= g.nfreq)
        return;

    const int nu = g.nvbin_unpadded, np = g.nvbin_padded;
    const int rf = g.nfreq / g.nfreq_coarse;

    // Per-warp offsets: one row of each array.
    mask += ((long)ib * g.nfreq_coarse + f/rf) * g.nvbin_window + g.nvbin_look;    // after the lookback
    squares += ((long)ib * g.nfreq + f) * nu;
    Vout += ((long)ib * g.nfreq + f) * np;
    state += (long)ib * 2 * g.nfreq + f;

    float V = state[0], D = state[g.nfreq];
    float unused = 0.0f;           // bonsai's weight W

    for (int s0 = 0; s0 < nu; s0 += 32) {
        const int s = s0 + lane;

        // This lane's vbin: the number of good samples, and their sum of squares. A vbin whose sum is not finite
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

        float Vs = 0.0f;           // V after this lane's vbin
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


CautiousVarianceEstimator::CautiousVarianceEstimator(
    const Params &params_, double variance_timescale_, double variance_correction_,
    const JointSplineFitSettings &settings_) :
    JointFitTransform("CautiousVarianceEstimator", params_, settings_, /*num_joint_fits=*/1),
    variance_timescale(variance_timescale_),
    variance_correction(variance_correction_)
{
    // Written so that NaN fails.
    auto check = [&](const char *name, double x, bool ok, const char *what) {
        if (!(ok && isfinite(x))) {
            stringstream ss;
            ss << class_name << ": expected " << name << " to be " << what << " and finite, got " << x;
            throw runtime_error(ss.str());
        }
    };
    check("variance_timescale", variance_timescale, variance_timescale > 0.0, "positive");
    check("variance_correction", variance_correction, variance_correction > 0.0, "positive");

    // The time over which V averages (see BonsaiMaskFiller::checked_var_weight()). It depends weakly on the length of a time sample,
    // which the constructor doesn't know. This is CHIME's.
    const double chime_dt_sample = 0.98304e-3;
    prelude_timescale = pow(variance_timescale, 2.0/3.0) * pow(chime_dt_sample, 1.0/3.0);
}


// -------------------------------------------------------------------------------------------------
//
// Arrays and launch


void CautiousVarianceEstimator::initialize_checked(PipelineContext &ctx)
{
    JointFitTransform::initialize_checked(ctx);

    var_weight = BonsaiMaskFiller::checked_var_weight(class_name, dt_sample, variance_timescale);

    pa_state = create_array<float> (ctx, "state", {2, nfreq}, false, true);                      // is_global=false, persistent=true
    pa_V = create_array<float> (ctx, "V", {nfreq, nt_padded/32}, true, false);                   // is_global=true, persistent=false
    pa_squares = create_array<float> (ctx, "squares", {nfreq, nt_unpadded/32}, false, false);    // is_global=false, persistent=false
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


}}  // namespace pirate::chimefrb
