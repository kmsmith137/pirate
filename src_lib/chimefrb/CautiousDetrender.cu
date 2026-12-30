#include "../../include/pirate/chimefrb/CautiousDetrender.hpp"
#include "../../include/pirate/chimefrb/MaskFillKernels.hpp"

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


// The algorithm is described in CautiousDetrender.hpp. The two fits are made by a FitWindow (JointSplineFit.hpp), which
// also makes the simulated noise, and multiplies by the factor sqrt(N_out/Nhat). The noise model of the first fit is in
// MaskFillKernels.cu. The only kernel here computes N_out, and the factor.
//
// A "segment" is 32 samples: V, N_out and the factor have one value per channel and segment.


// Warp = one channel of one beam. Runs the two averages over the unpadded block, and writes N_out, and on the padded block
// the factor sqrt(N_out/Nhat). Also counts the channels at the variance floor at the end of the block. After a failed fit, the
// window's mask is 0, so that g is 0 in the whole block.
//
//   mask              (nbeams, nfreq_rfi, nseg_window): the window's mask
//   V, w2, scale      (nbeams, nfreq, nseg_window): V, the weights of the first fit, and the factor
//   vbar              (nbeams,)
//   spectral_factor   (nfreq,)
//   averages          (nbeams, 2, nfreq): of g and g/Nhat
//   N_out             (nbeams, nfreq, nseg_padded)
//   floored_counts    (nbeams,)
//
// 1/Nhat is taken from the weights of the first fit, w2 = Vbar/Nhat. The loop over segments is sequential, and all lanes
// do it. But memory is read and written 32 segments at a time: lane i has segment i of each group of 32.
__global__ void __launch_bounds__(128) cd_output_variance(const FitGeometry g, const uint *mask, const float *V, const float *w2, const float *vbar_,
                                                          const float *spectral_factor_, const float kappa, const float variance_floor,
                                                          float *averages, float *scale, float *N_out, long *floored_counts)
{
    const int ib = blockIdx.y, f = 4*blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (f >= g.nfreq)
        return;

    const int nl = g.nseg_look, nu = g.nseg_unpadded, np = g.nseg_padded;
    const int rf = g.nfreq / g.nfreq_rfi;
    const float vbar = vbar_[ib];
    const float inv_vbar = (vbar > 0.0f) ? (1.0f / vbar) : 0.0f;       // (w2 is 0 if vbar is)
    const float spectral_factor = spectral_factor_[f];

    // Per-warp offsets: one row of each array, from the first segment of the block.
    const long row = (long)ib * g.nfreq + f;
    mask += ((long)ib * g.nfreq_rfi + f/rf) * g.nseg_window + nl;
    V += row * g.nseg_window + nl;
    w2 += row * g.nseg_window + nl;
    scale += row * g.nseg_window + nl;
    N_out += row * np;
    averages += (long)ib * 2 * g.nfreq + f;

    float fbar = averages[0], hbar = averages[g.nfreq];

    for (int s0 = 0; s0 < nu; s0 += 32) {
        const int s = s0 + lane;

        // This lane's segment: the good fraction ('good', the g of the class comment), g/Nhat and 1/Nhat. A segment without a variance estimate (V = 0) counts as masked, although
        // w2 is not 0 there (see mf_launch_noise_model()).
        float good = 0.0f, h = 0.0f, inv_nhat = 0.0f;
        if ((s < nu) && (V[s] > 0.0f)) {
            inv_nhat = w2[s] * inv_vbar;
            good = float(__popc(mask[s])) * (1.0f / 32.0f);
            h = good * inv_nhat;
        }

        float N = 0.0f;            // N_out after this lane's segment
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


// Checks the parameters that are not checked elsewhere. Returns dt_sample.
static double _checked_dt_sample(const string &class_name, long nt_unpadded, double dt_sample, double n_out_timescale,
                                 double variance_floor, double spectral_index, pair<double,double> freq_range)
{
    const double lo = freq_range.first, hi = freq_range.second;
    stringstream ss;
    ss << class_name << ": ";

    // Written so that NaN fails.
    if (nt_unpadded % 128)
        ss << "expected nt_unpadded to be a multiple of 128 (as PipelineContext.t0 must be), got nt_unpadded=" << nt_unpadded;
    else if (!((dt_sample > 0.0) && isfinite(dt_sample)))
        ss << "expected dt_sample (the length of a time sample, in seconds) to be positive and finite, got " << dt_sample;
    else if (!((n_out_timescale > 0.0) && isfinite(n_out_timescale)))
        ss << "expected n_out_timescale to be positive and finite, got " << n_out_timescale;
    else if (!((variance_floor > 0.0) && (variance_floor <= 1.0)))
        ss << "expected 0 < mask_fill_variance_floor <= 1, got " << variance_floor;
    else if (!isfinite(spectral_index))
        ss << "expected a finite spectral_index, got " << spectral_index;
    else if (!((lo > 0.0) && (lo < hi) && isfinite(hi)))
        ss << "expected freq_range=(lo, hi) with 0 < lo < hi, got (" << lo << ", " << hi << ")";
    else
        return dt_sample;

    throw runtime_error(ss.str());
}


CautiousDetrender::CautiousDetrender(
    long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_, long nt_postpadding_, double dt_sample_, long nt_node_,
    long nfreq_intervals_, double n_out_timescale_, double mask_fill_variance_floor_, double spectral_index_,
    pair<double,double> freq_range_, uint64_t seed_, long maxiter_) :
    GpuTransform("CautiousDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_),
    _fit("CautiousDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_, nfreq_intervals_, maxiter_),
    dt_sample(_checked_dt_sample(class_name, nt_unpadded_, dt_sample_, n_out_timescale_, mask_fill_variance_floor_,
                                 spectral_index_, freq_range_)),
    nt_node(nt_node_),
    nfreq_intervals(nfreq_intervals_),
    n_out_timescale(n_out_timescale_),
    mask_fill_variance_floor(mask_fill_variance_floor_),
    spectral_index(spectral_index_),
    freq_range(freq_range_),
    seed(seed_),
    maxiter(maxiter_),
    kappa(-expm1(-32.0 * dt_sample_ / n_out_timescale_)),
    nt_window(_fit.nt_window)
{
    flag_counts = Array<long>({nbeams}, af_gpu | af_zero);
    iteration_counts = Array<long>({nbeams}, af_gpu | af_zero);
    failed_counts = Array<long>({nbeams}, af_gpu | af_zero);
    floored_counts = Array<long>({nbeams}, af_gpu | af_zero);

    // Channel 0 has the highest frequency.
    const double lo = freq_range.first, hi = freq_range.second;
    Array<float> factor({nfreq}, af_uhost);
    for (long f = 0; f < nfreq; f++) {
        const double nu = hi - (f + 0.5) * (hi - lo) / nfreq;
        factor.data[f] = float(pow(nu / sqrt(lo * hi), 2.0 * spectral_index));
    }
    _spectral_factor = factor.to_gpu();
}


CautiousDetrender::~CautiousDetrender() { }


// -------------------------------------------------------------------------------------------------
//
// Arrays and launch


void CautiousDetrender::declare_arrays(PipelineContext &ctx)
{
    const long nseg_look = nt_node/32, nseg_padded = nt_padded/32, nseg_window = nt_window/32;

    pa_averages = add_pstate<float> (ctx, "averages", {nbeams, 2, nfreq});
    pa_saved_look = add_pstate<float> (ctx, "saved_look", {nbeams, nfreq, nt_node});
    pa_saved_mask = add_pstate<uint> (ctx, "saved_mask", {nbeams, nfreq_rfi, nseg_look});
    pa_saved_V = add_pstate<float> (ctx, "saved_V", {nbeams, nfreq, nseg_look});
    pa_saved_scale = add_pstate<float> (ctx, "saved_scale", {nbeams, nfreq, nseg_look});

    pa_V = attach_global<float> (ctx, "V", vector<long> {nbeams, nfreq, nseg_padded});
    pa_N_out = create_global<float> (ctx, "N_out", {nbeams, nfreq, nseg_padded});

    pa_fit_scratch = add_scratch<char> (ctx, "fit_scratch", {_fit.scratch_nbytes()});
    pa_window_V = add_scratch<float> (ctx, "window_V", {nbeams, nfreq, nseg_window});
    pa_scale = add_scratch<float> (ctx, "scale", {nbeams, nfreq, nseg_window});
    pa_w2 = add_scratch<float> (ctx, "w2", {nbeams, nfreq, nseg_window});
    pa_amp = add_scratch<float> (ctx, "amp", {nbeams, nfreq, nseg_window});
    pa_vbar = add_scratch<float> (ctx, "vbar", {nbeams});
}


void CautiousDetrender::launch_fits(FitWindow &w, PipelineContext &ctx) const
{
    const FitGeometry &g = w.geometry;
    const long nl = g.nseg_look, nu = g.nseg_unpadded, np = g.nseg_padded, nw = g.nseg_window;
    const Array<float> V = ctx[pa_V], window_V = ctx[pa_window_V], scale = ctx[pa_scale];
    const Array<float> saved_V = ctx[pa_saved_V], saved_scale = ctx[pa_saved_scale];
    const Array<float> w2 = ctx[pa_w2], amp = ctx[pa_amp], vbar = ctx[pa_vbar];
    const float floor = float(mask_fill_variance_floor);

    // V on the window, and the noise model of the fit.
    mf_launch_copy_rows(g, window_V.data, nw, saved_V.data, nl, nl, w.stream);
    mf_launch_copy_rows(g, window_V.data + nl, nw, V.data, np, np, w.stream);
    mf_launch_median(V.data + nu - 1, nfreq * np, np, nbeams, nfreq, vbar.data, w.stream);        // V at the end of the unpadded block
    mf_launch_noise_model(g, window_V.data, vbar.data, floor, w2.data, amp.data, w.stream);
    w.mark("noise_model");
    w.fit(w2, amp);

    // N_out, and the factor on the window. Both depend on whether the fit has failed.
    mf_launch_copy_rows(g, scale.data, nw, saved_scale.data, nl, nl, w.stream);
    cd_output_variance<<< dim3(int((nfreq + 3) / 4), int(nbeams)), 128, 0, w.stream >>>
        (g, w.mask(), window_V.data, w2.data, vbar.data, _spectral_factor.data, float(kappa), floor, ctx[pa_averages].data, scale.data,
         ctx[pa_N_out].data, floored_counts.data);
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


FitWindowArgs CautiousDetrender::_window_args(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    // First of all: this throws if the context doesn't say which block it is.
    const FitNoise noise = FitNoise::from_context(class_name, seed, nbeams, ctx);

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
    ret.noise = noise;
    return ret;
}


void CautiousDetrender::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    FitWindow w(_fit, _window_args(intensity, rfi_mask, ctx, stream));
    launch_fits(w, ctx);
    w.finish();
}


map<string, Array<float>> CautiousDetrender::launch_for_test(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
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


vector<double> CautiousDetrender::launch_timed(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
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


vector<string> CautiousDetrender::stage_names()
{
    vector<string> ret;
    auto add = [&](const vector<string> &names) { ret.insert(ret.end(), names.begin(), names.end()); };
    add({ "noise_model" });
    add(FitWindow::stage_names(1));
    ret.insert(ret.end() - 1, "output_variance");      // between the first fit and its output
    add(FitWindow::stage_names(2));
    add({ "epilogue", "finish" });
    return ret;
}


}}  // namespace pirate::chimefrb
