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
// also makes the simulated noise, and multiplies by the factor sqrt(N_out/Nhat). The noise model of the first fit is in
// MaskFillKernels.cu. The only kernel here computes N_out, and the factor.
//
// A "vbin" is 32 samples in time: V, N_out and the factor have one value per channel and vbin.


// Warp = one channel of one beam. Runs the two averages over the chunk, and writes N_out, and on the chunk and its
// postpadding the factor sqrt(N_out/Nhat). Also counts the channels at the variance floor at the end of the chunk. After a
// failed fit, the window's mask is 0, so that g is 0 in the whole chunk.
//
//   mask              (nbeams, nfreq_coarse, nvbin_window): the window's mask
//   V, w2, scale      (nbeams, nfreq, nvbin_window): V, the weights of the first fit, and the factor
//   vbar              (nbeams,)
//   spectral_factor   (nfreq,)
//   averages          (nbeams, 2, nfreq): of g and g/Nhat
//   N_out             (nbeams, nfreq, nvbin_padded)
//   floored_counts    (nbeams,)
//
// 1/Nhat is taken from the weights of the first fit, w2 = Vbar/Nhat. The loop over vbins is sequential, and all lanes
// do it. But memory is read and written 32 vbins at a time: lane i has vbin i of each group of 32.
__global__ void __launch_bounds__(128) cd_output_variance(const FitGeometry g, const uint *mask, const float *V, const float *w2, const float *vbar_,
                                                          const float *spectral_factor_, const float kappa, const float variance_floor,
                                                          float *averages, float *scale, float *N_out, long *floored_counts)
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
    N_out += row * np;
    averages += (long)ib * 2 * g.nfreq + f;

    float fbar = averages[0], hbar = averages[g.nfreq];

    for (int s0 = 0; s0 < nu; s0 += 32) {
        const int s = s0 + lane;

        // This lane's vbin: the good fraction g ('good'), g/Nhat ('h') and 1/Nhat. A vbin without a variance estimate (V = 0)
        // counts as masked, although w2 is not 0 there (see mf_launch_noise_model()).
        float good = 0.0f, h = 0.0f, inv_nhat = 0.0f;
        if ((s < nu) && (V[s] > 0.0f)) {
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
            scale[s] = sqrtf(N * inv_nhat);
        }
    }

    // The postpadding.
    for (int s = nu + lane; s < np; s += 32) {
        const float N = fbar * hbar * spectral_factor;
        N_out[s] = N;
        scale[s] = (V[s] > 0.0f) ? sqrtf(N * (w2[s] * inv_vbar)) : 0.0f;
    }

    if (lane == 0) {
        averages[0] = fbar;
        averages[g.nfreq] = hbar;
        if ((V[nu-1] > 0.0f) && (V[nu-1] < variance_floor * vbar))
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

    pa_V = attach_global<float> (ctx, "V", vector<long> {nfreq, nvbin_padded});
    pa_N_out = create_array<float> (ctx, "N_out", {nfreq, nvbin_padded}, true, false);    // is_global=true, persistent=false

    pa_window_V = create_array<float> (ctx, "window_V", {nfreq, nvbin_window}, false, false);    // is_global=false, persistent=false
    pa_scale = create_array<float> (ctx, "scale", {nfreq, nvbin_window}, false, false);          // is_global=false, persistent=false
    pa_w2 = create_array<float> (ctx, "w2", {nfreq, nvbin_window}, false, false);                // is_global=false, persistent=false
    pa_amp = create_array<float> (ctx, "amp", {nfreq, nvbin_window}, false, false);              // is_global=false, persistent=false
    pa_vbar = create_array<float> (ctx, "vbar", {}, false, false);                               // is_global=false, persistent=false
}


void CautiousDetrender::launch_fits(FitWindow &w, PipelineContext &ctx) const
{
    const FitGeometry &g = w.geometry;
    const long nl = g.nvbin_look, nu = g.nvbin_unpadded, np = g.nvbin_padded, nw = g.nvbin_window;
    const Array<float> V = ctx[pa_V], window_V = ctx[pa_window_V], scale = ctx[pa_scale];
    const Array<float> saved_V = ctx[pa_saved_V], saved_scale = ctx[pa_saved_scale];
    const Array<float> w2 = ctx[pa_w2], amp = ctx[pa_amp], vbar = ctx[pa_vbar];
    const float floor = float(mask_fill_variance_floor);

    // V on the window, and the noise model of the fit.
    mf_launch_copy_rows(g, window_V.data, nw, saved_V.data, nl, nl, w.stream);
    mf_launch_copy_rows(g, window_V.data + nl, nw, V.data, np, np, w.stream);
    mf_launch_median(V.data + nu - 1, nfreq * np, np, nbeams, nfreq, vbar.data, w.stream);        // V at the end of the chunk
    mf_launch_noise_model(g, window_V.data, vbar.data, floor, w2.data, amp.data, w.stream);
    w.mark("noise_model");
    w.fit(w2, amp);

    // N_out, and the factor on the window. Both depend on whether the fit has failed.
    mf_launch_copy_rows(g, scale.data, nw, saved_scale.data, nl, nl, w.stream);
    cd_output_variance<<< dim3(int((nfreq + 3) / 4), int(nbeams)), 128, 0, w.stream >>>
        (g, w.mask(), window_V.data, w2.data, vbar.data, _spectral_factor.data, float(kappa), floor, ctx[pa_averages].data, scale.data,
         ctx[pa_N_out].data, ctx[pa_floored_counts].data);
    CUDA_PEEK("cd_output_variance");
    w.mark("output_variance");

    // The mask fill, times the factor.
    w.write({.scale = scale, .fill_variance = window_V, .lookback = true});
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
