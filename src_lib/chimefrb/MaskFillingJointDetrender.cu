#include "../../include/pirate/chimefrb/MaskFillingJointDetrender.hpp"
#include "../../include/pirate/chimefrb/BonsaiMaskFiller.hpp"
#include "../../include/pirate/vibe_coded/MaskFillKernels.hpp"
#include "../../include/pirate/chimefrb/bonsai_device.hpp"
#include "../../include/pirate/vibe_coded/device_inlines.hpp"

#include <sstream>
#include <ksgpu/cuda_utils.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// The python docstring of MaskFillingJointDetrender describes the algorithm. The three fits are made by a FitWindow
// (vibe_coded/JointSplineFit.hpp). In fit 2, the data are the residual r of fit 1, plus simulated noise n'' of variance 2 Nhat - V.
//
// The kernels here, and those in vibe_coded/MaskFillKernels.cu, are what runs between the fits. They work on
// arrays with one value per channel and VBIN (32 samples in time) of the window. If a fit has failed in a beam, then
// they see a window mask that is 0.
//
// n'' does not appear in memory: at good samples z = (r + n'' - fit) - n'' = r - fit, so it is
// only needed inside the sums over the data of fit 2.


// -------------------------------------------------------------------------------------------------
//
// Kernels


// Warp = one channel of one beam. Bonsai's running estimates over the residual of fit 1 on the chunk, one vbin after
// another: lane = sample. Updates 'state', and writes V and W for the whole window: on the lookback from saved_V and
// saved_W, on the chunk as they run, on the postpadding the final values. The arithmetic is BonsaiMaskFillingKernel's.
//
//   mask               (nbeams, nfreq_coarse, nvbin_window): the window's mask
//   r                  (nbeams, nfreq, nt_padded): the residual
//   saved_V, saved_W   (nbeams, nfreq, nvbin_look)
//   state              (nbeams, 3, nfreq): V, D, W at the end of the chunk
//   Vout, Wout         (nbeams, nfreq, nvbin_window)
__global__ void __launch_bounds__(1024) mf_estimator(const FitGeometry g, const uint *mask, const float *r, const float *saved_V,
                                                     const float *saved_W, float *state, float *Vout, float *Wout,
                                                     const float var_weight, const float w_clamp)
{
    const int ib = blockIdx.y, f = blockIdx.x * blockDim.y + threadIdx.y, lane = threadIdx.x;
    if (f >= g.nfreq)
        return;

    const int nl = g.nvbin_look, nu = g.nvbin_unpadded;
    const int rf = g.nfreq / g.nfreq_coarse;

    // Per-warp offsets: one row of each array.
    mask += ((long)ib * g.nfreq_coarse + f/rf) * g.nvbin_window;
    r += ((long)ib * g.nfreq + f) * g.nt_padded;
    saved_V += ((long)ib * g.nfreq + f) * nl;
    saved_W += ((long)ib * g.nfreq + f) * nl;
    Vout += ((long)ib * g.nfreq + f) * g.nvbin_window;
    Wout += ((long)ib * g.nfreq + f) * g.nvbin_window;
    state += (long)ib * 3 * g.nfreq + f;

    float V = state[0], D = state[g.nfreq], W = state[2L*g.nfreq];

    // Lane s % 32 keeps the values of vbin s, and the warp stores 32 vbins at once.
    float vk = 0.0f, wk = 0.0f;
    for (int s = 0; s < g.nvbin_window; s++) {
        const bool mine = ((s & 31) == lane);
        if (s < nl) {
            if (mine) { vk = saved_V[s]; wk = saved_W[s]; }
        }
        else {
            if (s < nl + nu) {
                // The residual of a masked sample is not read. A vbin whose sum of squares is not finite
                // (data near the float32 limit) counts as masked: a NaN would stay in V for good. The test is on
                // the bits, since -use_fast_math is on.
                const float x = ((mask[s] >> lane) & 1u) ? r[32*(s - nl) + lane] : 0.0f;
                const float Sv = warp_sum(x * x);
                const bool finite = (__float_as_uint(Sv) & 0x7f800000u) != 0x7f800000u;
                bonsai_update(V, D, W, finite ? float(__popc(mask[s])) : 0.0f, finite ? Sv : 0.0f, var_weight, w_clamp);
            }
            if (mine) { vk = V; wk = W; }
        }
        if (((s & 31) == 31) || (s == g.nvbin_window - 1)) {
            const int s2 = (s & ~31) + lane;
            if (s2 <= s) { Vout[s2] = vk; Wout[s2] = wk; }
        }
    }

    if (lane == 0) {
        state[0] = V;
        state[g.nfreq] = D;
        state[2L*g.nfreq] = W;
    }
}


// Warp = one channel of one beam. V and W of the next lookback into saved_V and saved_W, and the count of
// channels at the variance floor at the end of the chunk. The arrays are those of mf_estimator(), and vbar, floored_counts have
// shape (nbeams,).
__global__ void __launch_bounds__(128) mf_epilogue(const FitGeometry g, const float *V, const float *W, const float *state,
                                                   const float *vbar, const float variance_floor, float *saved_V, float *saved_W,
                                                   long *floored_counts)
{
    const int ib = blockIdx.y, f = 4*blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (f >= g.nfreq)
        return;

    // Per-warp offsets: one row of each array. The next lookback ends with the chunk.
    const int nl = g.nvbin_look;
    V += ((long)ib * g.nfreq + f) * g.nvbin_window + g.nvbin_unpadded;
    W += ((long)ib * g.nfreq + f) * g.nvbin_window + g.nvbin_unpadded;
    saved_V += ((long)ib * g.nfreq + f) * nl;
    saved_W += ((long)ib * g.nfreq + f) * nl;
    for (int s = lane; s < nl; s += 32) {
        saved_V[s] = V[s];
        saved_W[s] = W[s];
    }
    if (lane == 0) {
        const float v = state[(long)ib * 3 * g.nfreq + f];
        if ((v > 0.0f) && (v < variance_floor * vbar[ib]))
            atomicAdd(reinterpret_cast<unsigned long long *>(floored_counts + ib), 1ULL);
    }
}


// -------------------------------------------------------------------------------------------------
//
// Constructor


static double _checked_floor(double x)
{
    if (!((x > 0.0) && (x <= 1.0))) {     // written so that NaN fails
        stringstream ss;
        ss << "MaskFillingJointDetrender: expected 0 < mask_fill_variance_floor <= 1, got " << x;
        throw runtime_error(ss.str());
    }
    return x;
}


MaskFillingJointDetrender::MaskFillingJointDetrender(
    const Params &params_, double variance_timescale_, double reweighting_timescale_, double mask_fill_variance_floor_, const JointSplineFitSettings &settings_) :
    JointFitTransform("MaskFillingJointDetrender", params_, settings_, /*num_joint_fits=*/2, /*uses_noise=*/true),
    variance_timescale(variance_timescale_),
    reweighting_timescale(reweighting_timescale_),
    mask_fill_variance_floor(_checked_floor(mask_fill_variance_floor_))
{
    BonsaiMaskFiller::check_timescales(class_name, params_, variance_timescale_, reweighting_timescale_);
    prelude_timescale = reweighting_timescale;       // as in BonsaiMaskFiller
}


// -------------------------------------------------------------------------------------------------
//
// Arrays and launch


void MaskFillingJointDetrender::initialize_checked(PipelineContext &ctx)
{
    JointFitTransform::initialize_checked(ctx);

    var_weight = BonsaiMaskFiller::checked_var_weight(class_name, dt_sample, variance_timescale);
    w_clamp = BonsaiMaskFiller::w_clamp_from_timescale(dt_sample, reweighting_timescale);

    pa_state = create_array<float> (ctx, "state", {3, nfreq}, false, true);                 // is_global=false, persistent=true
    pa_floored_counts = create_array<long> (ctx, "floored_counts", {}, false, true);        // is_global=false, persistent=true
    pa_saved_V = create_array<float> (ctx, "saved_V", {nfreq, nt_node/32}, false, true);    // is_global=false, persistent=true
    pa_saved_W = create_array<float> (ctx, "saved_W", {nfreq, nt_node/32}, false, true);    // is_global=false, persistent=true

    pa_chunk_V = create_array<float> (ctx, "V", {nfreq, nt_padded/32}, true, false);    // is_global=true, persistent=false
    pa_chunk_W = create_array<float> (ctx, "W", {nfreq, nt_padded/32}, true, false);    // is_global=true, persistent=false

    pa_V = create_array<float> (ctx, "V", {nfreq, nt_window/32}, false, false);        // is_global=false, persistent=false
    pa_W = create_array<float> (ctx, "W", {nfreq, nt_window/32}, false, false);        // is_global=false, persistent=false
    pa_w2 = create_array<float> (ctx, "w2", {nfreq, nt_window/32}, false, false);      // is_global=false, persistent=false
    pa_amp = create_array<float> (ctx, "amp", {nfreq, nt_window/32}, false, false);    // is_global=false, persistent=false
    pa_vbar = create_array<float> (ctx, "vbar", {}, false, false);                     // is_global=false, persistent=false
}


static inline int cdiv(long n, long d) { return int((n + d - 1) / d); }


void MaskFillingJointDetrender::launch_fits(FitWindow &w, PipelineContext &ctx) const
{
    const FitGeometry &g = w.geometry;
    const Array<float> V = ctx[pa_V], W = ctx[pa_W], w2 = ctx[pa_w2], amp = ctx[pa_amp], vbar = ctx[pa_vbar];
    const Array<float> state = ctx[pa_state], saved_V = ctx[pa_saved_V], saved_W = ctx[pa_saved_W];

    // Fit 1, weights 1. The residual replaces the data.
    w.fit();
    w.write({.lookback = true});
    w.keep_data("r");

    // The estimator runs 32 warps per block, as BonsaiMaskFillingKernel does.
    mf_estimator<<< dim3(cdiv(nfreq, 32), nbeams), dim3(32, 32), 0, w.stream >>>
        (g, w.mask(), w.data(), saved_V.data, saved_W.data, state.data, V.data, W.data, float(var_weight), float(w_clamp));
    CUDA_PEEK("mf_estimator");
    w.mark("estimator");
    mf_launch_median(state.data, 3*nfreq, 1, nbeams, nfreq, vbar.data, w.stream);       // the first row of 'state' is V
    mf_launch_noise_model(g, V.data, vbar.data, float(mask_fill_variance_floor), /*zero_V_is_masked=*/false, w2.data, amp.data, w.stream);
    w.mark("noise_model");

    // Fit 2, on the residual plus n''.
    w.fit(w2, amp);
    w.write({.fill_variance = V, .lookback = true});
    w.keep_data("z");

    // Fit 3, on z: weights W, no RFI mask, without iteration.
    w.use_all_samples();
    w.fit_sequential(W);
    w.write({.scale = W});

    // For the next launch, and the globals: V and W on the chunk and its postpadding.
    mf_epilogue<<< dim3(cdiv(nfreq, 4), nbeams), 128, 0, w.stream >>>
        (g, V.data, W.data, state.data, vbar.data, float(mask_fill_variance_floor), saved_V.data, saved_W.data, ctx[pa_floored_counts].data);
    CUDA_PEEK("mf_epilogue");
    mf_launch_copy_rows(g, ctx[pa_chunk_V].data, g.nvbin_padded, V.data + g.nvbin_look, g.nvbin_window, g.nvbin_padded, w.stream);
    mf_launch_copy_rows(g, ctx[pa_chunk_W].data, g.nvbin_padded, W.data + g.nvbin_look, g.nvbin_window, g.nvbin_padded, w.stream);
    w.mark("epilogue");

    w.keep("V", V);
    w.keep("W", W);
    w.keep("w2", w2);
    w.keep("vbar", vbar);
}


}}  // namespace pirate::chimefrb
