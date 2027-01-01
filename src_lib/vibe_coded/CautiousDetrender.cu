#include "../../include/pirate/vibe_coded/CautiousDetrender.hpp"
#include "../../include/pirate/vibe_coded/MaskFillKernels.hpp"

#include <cmath>
#include <sstream>
#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// The python docstring of CautiousDetrender describes the algorithm. The two fits are made by a FitWindow (JointSplineFit.hpp), which
// also makes the simulated noise, and multiplies by the factor. The noise model of the first fit is in MaskFillKernels.cu. The two
// kernels here find a typical V for each channel, and compute N_out and the factor.
//
// A "vbin" is 32 samples in time: V, N_out and the factor have one value per channel and vbin.


// The last V > 0 of every channel in the chunk, or 0 if there is none. (The value at the end of the chunk would not do: it is 0 in
// every channel that is masked there, and sometimes this is the whole band.)
//
//   V        (nbeams, nfreq, nvbin_window)
//   last_V   (nbeams, nfreq)
//
// Warp = one channel of one beam. The vbins are read 32 at a time, from the end of the chunk. In most channels, the first step is enough.
__global__ void __launch_bounds__(128) cd_last_V(const FitGeometry g, const float *V, float *last_V)
{
    const int ib = blockIdx.y, f = 4*blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (f >= g.nfreq)
        return;

    // Per-warp offset: one channel, from the first vbin of the chunk.
    const long row = (long)ib * g.nfreq + f;
    V += row * g.nvbin_window + g.nvbin_look;

    float last = 0.0f;
    for (int s0 = g.nvbin_unpadded - 32; s0 > -32; s0 -= 32) {
        const int s = s0 + lane;                           // negative in some lanes, if the number of vbins is not a multiple of 32
        const float v = (s >= 0) ? V[s] : 0.0f;
        const uint positive = __ballot_sync(~0u, v > 0.0f);
        if (positive) {
            last = __shfl_sync(~0u, v, 31 - __clz(positive));
            break;
        }
    }
    if (lane == 0)
        last_V[row] = last;
}


// The factor by which the data are multiplied after the first fit, and the variance of the noise that masked samples get before this.
// The result has variance N_out. 'used' says whether the first fit has used the vbin (its weight is > 0). If not, then all its samples
// are masked.
__device__ __forceinline__ void cd_factor(const bool used, const float V, const float N_out, const float inv_nhat, float &scale, float &fill_variance)
{
    scale = sqrtf(used ? (N_out * inv_nhat) : N_out);
    fill_variance = used ? V : 1.0f;
}


// Warp = one channel of one beam. Runs the two averages over the chunk, and writes N_out, and on the chunk and its
// postpadding the factor. On the whole window, it writes the variance of the noise at masked samples. It also counts the channels at the
// variance floor. After a failed fit, the window's mask is 0, so that g is 0 in the whole chunk.
//
//   mask              (nbeams, nfreq_coarse, nvbin_window): the window's mask
//   V, w2             (nbeams, nfreq, nvbin_window): V, and the weights of the first fit
//   last_V            (nbeams, nfreq)
//   vbar              (nbeams,)
//   spectral_factor   (nfreq,)
//   averages          (nbeams, 2, nfreq): of g and g/Nhat
//   scale             (nbeams, nfreq, nvbin_window): the factor. Its part on the lookback is from the launch before
//   fill_variance     (nbeams, nfreq, nvbin_window)
//   N_out             (nbeams, nfreq, nvbin_padded)
//   floored_counts    (nbeams,)
//
// 1/Nhat is taken from the weights of the first fit, w2 = Vbar/Nhat. They are 0 where V = 0, and also in the postpadding if V = 0 in the
// whole chunk (then Vbar = 0): in both cases the first fit has treated all samples as masked.
//
// The loop over vbins is sequential, and all lanes do it. But memory is read and written 32 vbins at a time: lane i has vbin i of each
// group of 32.
__global__ void __launch_bounds__(128) cd_output_variance(const FitGeometry g, const uint *mask, const float *V, const float *w2, const float *last_V,
                                                          const float *vbar_, const float *spectral_factor_, const float kappa, const float variance_floor,
                                                          float *averages, float *scale, float *fill_variance, float *N_out, long *floored_counts)
{
    const int ib = blockIdx.y, f = 4*blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (f >= g.nfreq)
        return;

    const int nl = g.nvbin_look, nu = g.nvbin_unpadded, np = g.nvbin_padded;
    const int rf = g.nfreq / g.nfreq_coarse;
    const float vbar = vbar_[ib];
    const float inv_vbar = (vbar > 0.0f) ? (1.0f / vbar) : 0.0f;       // (w2 is 0 if vbar is)
    const float spectral_factor = spectral_factor_[f];

    // Per-warp offsets: one row of each array, from the first vbin of the chunk.
    const long row = (long)ib * g.nfreq + f;
    mask += ((long)ib * g.nfreq_coarse + f/rf) * g.nvbin_window + nl;
    V += row * g.nvbin_window + nl;
    w2 += row * g.nvbin_window + nl;
    scale += row * g.nvbin_window + nl;
    fill_variance += row * g.nvbin_window + nl;
    N_out += row * np;
    averages += (long)ib * 2 * g.nfreq + f;

    float fbar = averages[0], hbar = averages[g.nfreq];

    // The lookback. The noise must be the same as in the launch before.
    for (int s = lane - nl; s < 0; s += 32)
        fill_variance[s] = (V[s] > 0.0f) ? V[s] : 1.0f;

    for (int s0 = 0; s0 < nu; s0 += 32) {
        const int s = s0 + lane;

        // This lane's vbin: the good fraction g ('good'), g/Nhat ('h') and 1/Nhat.
        float good = 0.0f, h = 0.0f, inv_nhat = 0.0f;
        const bool used = (s < nu) && (w2[s] > 0.0f);
        if (used) {
            inv_nhat = w2[s] * inv_vbar;
            good = float(__popc(mask[s])) * (1.0f / 32.0f);
            h = good * inv_nhat;
        }

        float N = 0.0f;            // N_out after this lane's vbin
        for (int i = 0; i < min(32, nu - s0); i++) {
            fbar += kappa * (__shfl_sync(~0u, good, i) - fbar);
            hbar += kappa * (__shfl_sync(~0u, h, i) - hbar);
            if (i == lane)
                N = fbar * hbar * spectral_factor;
        }
        if (s < nu) {
            N_out[s] = N;
            cd_factor(used, V[s], N, inv_nhat, scale[s], fill_variance[s]);
        }
    }

    // The postpadding.
    for (int s = nu + lane; s < np; s += 32) {
        const float N = fbar * hbar * spectral_factor;
        N_out[s] = N;
        cd_factor(w2[s] > 0.0f, V[s], N, w2[s] * inv_vbar, scale[s], fill_variance[s]);
    }

    if (lane == 0) {
        averages[0] = fbar;
        averages[g.nfreq] = hbar;
        const float last = last_V[row];
        if ((last > 0.0f) && (last < variance_floor * vbar))
            atomicAdd(reinterpret_cast<unsigned long long *>(floored_counts + ib), 1ULL);
    }
}


// -------------------------------------------------------------------------------------------------
//
// Constructor


// Checks the parameters that are not checked elsewhere.
static void _check_params(const string &class_name, double n_out_timescale, double variance_floor, double spectral_index)
{
    stringstream ss;
    ss << class_name << ": ";

    // Written so that NaN fails.
    if (!((n_out_timescale > 0.0) && isfinite(n_out_timescale)))
        ss << "expected n_out_timescale to be positive and finite, got " << n_out_timescale;
    else if (!((variance_floor > 0.0) && (variance_floor <= 1.0)))
        ss << "expected 0 < mask_fill_variance_floor <= 1, got " << variance_floor;
    else if (!isfinite(spectral_index))
        ss << "expected a finite spectral_index, got " << spectral_index;
    else
        return;

    throw runtime_error(ss.str());
}


CautiousDetrender::CautiousDetrender(
    const Params &params_, double n_out_timescale_, double mask_fill_variance_floor_, double spectral_index_,
    const JointSplineFitSettings &settings_) :
    JointFitTransform("CautiousDetrender", params_, settings_, /*num_joint_fits=*/1, /*uses_noise=*/true),
    n_out_timescale(n_out_timescale_),
    mask_fill_variance_floor(mask_fill_variance_floor_),
    spectral_index(spectral_index_)
{
    _check_params(class_name, n_out_timescale, mask_fill_variance_floor, spectral_index);
    prelude_timescale = n_out_timescale;
}


// -------------------------------------------------------------------------------------------------
//
// Arrays and launch


void CautiousDetrender::initialize_checked(PipelineContext &ctx)
{
    const long nvbin_look = nt_node/32, nvbin_padded = nt_padded/32, nvbin_window = nt_window/32;

    JointFitTransform::initialize_checked(ctx);

    kappa = -expm1(-32.0 * dt_sample / n_out_timescale);

    // Channel 0 has the highest frequency.
    const double lo = freq_range.first, hi = freq_range.second;
    Array<float> factor({nfreq}, af_uhost);
    for (long f = 0; f < nfreq; f++) {
        const double nu = hi - (f + 0.5) * (hi - lo) / nfreq;
        factor.data[f] = float(pow(nu / sqrt(lo * hi), 2.0 * spectral_index));
    }
    _spectral_factor = factor.to_gpu();

    pa_averages = create_array<float> (ctx, "averages", {2, nfreq}, false, true);                   // is_global=false, persistent=true
    pa_floored_counts = create_array<long> (ctx, "floored_counts", {}, false, true);                // is_global=false, persistent=true
    pa_saved_V = create_array<float> (ctx, "saved_V", {nfreq, nvbin_look}, false, true);            // is_global=false, persistent=true
    pa_saved_scale = create_array<float> (ctx, "saved_scale", {nfreq, nvbin_look}, false, true);    // is_global=false, persistent=true

    pa_V = attach_global<float> (ctx, "V", vector<long> {nfreq, nvbin_window});
    pa_N_out = create_array<float> (ctx, "N_out", {nfreq, nvbin_padded}, true, false);    // is_global=true, persistent=false

    pa_window_V = create_array<float> (ctx, "window_V", {nfreq, nvbin_window}, false, false);    // is_global=false, persistent=false
    pa_scale = create_array<float> (ctx, "scale", {nfreq, nvbin_window}, false, false);          // is_global=false, persistent=false
    pa_w2 = create_array<float> (ctx, "w2", {nfreq, nvbin_window}, false, false);                // is_global=false, persistent=false
    pa_amp = create_array<float> (ctx, "amp", {nfreq, nvbin_window}, false, false);              // is_global=false, persistent=false
    pa_last_V = create_array<float> (ctx, "last_V", {nfreq}, false, false);                      // is_global=false, persistent=false
    pa_vbar = create_array<float> (ctx, "vbar", {}, false, false);                               // is_global=false, persistent=false
    pa_fill_variance = create_array<float> (ctx, "fill_variance", {nfreq, nvbin_window}, false, false);    // is_global=false, persistent=false
}


void CautiousDetrender::launch_fits(FitWindow &w, PipelineContext &ctx) const
{
    const FitGeometry &g = w.geometry;
    const long nl = g.nvbin_look, nu = g.nvbin_unpadded, np = g.nvbin_padded, nw = g.nvbin_window;
    const Array<float> V = ctx[pa_V], window_V = ctx[pa_window_V], scale = ctx[pa_scale], fill_variance = ctx[pa_fill_variance];
    const Array<float> saved_V = ctx[pa_saved_V], saved_scale = ctx[pa_saved_scale];
    const Array<float> w2 = ctx[pa_w2], amp = ctx[pa_amp], last_V = ctx[pa_last_V], vbar = ctx[pa_vbar];
    const float floor = float(mask_fill_variance_floor);
    const dim3 grid(int((nfreq + 3) / 4), int(nbeams));

    // V on the window, and the noise model of the fit. The global V also starts with the lookback, but there we use the values of the
    // launch before, see pa_saved_V.
    mf_launch_copy_rows(g, window_V.data, nw, saved_V.data, nl, nl, w.stream);
    mf_launch_copy_rows(g, window_V.data + nl, nw, V.data + nl, nw, np, w.stream);
    cd_last_V<<< grid, 128, 0, w.stream >>> (g, window_V.data, last_V.data);
    CUDA_PEEK("cd_last_V");
    mf_launch_median(last_V.data, nfreq, 1, nbeams, nfreq, vbar.data, w.stream);
    mf_launch_noise_model(g, window_V.data, vbar.data, floor, /*zero_V_is_masked=*/true, w2.data, amp.data, w.stream);
    w.mark("noise_model");
    w.fit(w2, amp);

    // N_out, and the factor on the window. Both depend on whether the fit has failed.
    mf_launch_copy_rows(g, scale.data, nw, saved_scale.data, nl, nl, w.stream);
    cd_output_variance<<< grid, 128, 0, w.stream >>>
        (g, w.mask(), window_V.data, w2.data, last_V.data, vbar.data, _spectral_factor.data, float(kappa), floor, ctx[pa_averages].data, scale.data,
         fill_variance.data, ctx[pa_N_out].data, ctx[pa_floored_counts].data);
    CUDA_PEEK("cd_output_variance");
    w.mark("output_variance");

    // The mask fill, times the factor.
    w.write({.scale = scale, .fill_variance = fill_variance, .lookback = true});
    w.keep_data("scaled");

    // The final detrend: weights 1, and all samples, dead channels included. It may not depend on the RFI mask.
    w.use_all_samples();
    w.fit_sequential();
    w.write();

    // For the next launch: V and the factor on its lookback.
    mf_launch_copy_rows(g, saved_V.data, nl, window_V.data + nu, nw, nl, w.stream);
    mf_launch_copy_rows(g, saved_scale.data, nl, scale.data + nu, nw, nl, w.stream);
    w.mark("epilogue");

    w.keep("vbar", vbar);
    w.keep("w2", w2);
    w.keep("scale", scale);
}


}}  // namespace pirate::vibe_coded
