#include "../../include/pirate/chimefrb/CautiousDetrender.hpp"
#include "../../include/pirate/chimefrb/BonsaiMaskFiller.hpp"
#include "../../include/pirate/chimefrb/JointDetrenderKernels.hpp"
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


// The algorithm is described in CautiousDetrender.hpp. The kernels of the two fits are in JointDetrenderKernels.cu. They
// also make the simulated noise, and multiply by the factor sqrt(N_out/Nhat). The noise model of the first fit is in
// MaskFillKernels.cu. The only kernel here computes N_out, and the factor.
//
// A "segment" is 32 samples: V, N_out and the factor have one value per channel and segment.


// What the kernels need for one launch, passed by value. Notation as in JdArgs: B, F beams and channels; NWW = segments of
// the window; HT = nt_node.
struct CdArgs
{
    JdArgs jd;                      // the fits' arguments: geometry, intensity and mask, raw lookback, the fits' scratch
    float kappa;
    float variance_floor;
    const float *spectral_factor;   // (F,)
    unsigned long long *floored_counts;    // (B,)

    // Pstate (the raw lookback is in 'jd').
    float *averages;                // (B, 2, F): of g and g/Nhat
    float *saved_V, *saved_scale;   // (B, F, HT/32)

    // Globals.
    const float *V;                 // (B, F, nt_padded/32)
    float *N_out;                   // (B, F, nt_padded/32)

    // Scratch.
    float *window_V, *scale;        // (B, F, NWW)
    float *w2, *amp;                // (B, F, NWW)
    float *vbar;                    // (B,)
};


// Warp = one channel of one beam. Runs the two averages over the unpadded block, and writes N_out, and on the padded block
// the factor sqrt(N_out/Nhat). Also counts the channels at the variance floor at the end of the block.
//
// 1/Nhat is taken from the weights of the first fit, w2 = Vbar/Nhat. The loop over segments is sequential, and all lanes
// do it. But memory is read and written 32 segments at a time: lane i has segment i of each group of 32.
__global__ void __launch_bounds__(128) cd_output_variance(const CdArgs c)
{
    const JdArgs &a = c.jd;
    const int ib = blockIdx.y, f = 4*blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (f >= a.nfreq)
        return;

    const int nl = a.ht / 32, nu = a.nt_unpadded / 32, np = a.nt_padded / 32;    // segments: lookback, unpadded and padded block
    const int rf = a.nfreq / a.nfreq_rfi;
    const bool failed = (a.failed[ib] != 0);
    const float vbar = c.vbar[ib];
    const float inv_vbar = (vbar > 0.0f) ? (1.0f / vbar) : 0.0f;       // (w2 is 0 if vbar is)
    const float spectral_factor = c.spectral_factor[f];

    // Per-warp offsets: one row of each array, from the first segment of the block.
    const long row = (long)ib * a.nfreq + f;
    const float *V = c.window_V + row * a.nww + nl;
    const float *w2 = c.w2 + row * a.nww + nl;
    const uint *mask = a.mw + ((long)ib * a.nfreq_rfi + f/rf) * a.nww + nl;
    float *scale = c.scale + row * a.nww + nl;
    float *N_out = c.N_out + row * np;
    float *averages = c.averages + (long)ib * 2 * a.nfreq + f;

    float fbar = averages[0], hbar = averages[a.nfreq];

    for (int s0 = 0; s0 < nu; s0 += 32) {
        const int s = s0 + lane;

        // This lane's segment: g, g/Nhat and 1/Nhat. A segment without a variance estimate (V = 0) counts as masked, although
        // w2 is not 0 there (see mf_launch_noise_model()).
        float g = 0.0f, h = 0.0f, inv_nhat = 0.0f;
        if ((s < nu) && (V[s] > 0.0f)) {
            inv_nhat = w2[s] * inv_vbar;
            if (!failed) {
                g = float(__popc(mask[s])) * (1.0f / 32.0f);
                h = g * inv_nhat;
            }
        }

        float N = 0.0f;            // N_out after this lane's segment
        for (int i = 0; i < min(32, nu - s0); i++) {
            fbar += c.kappa * (__shfl_sync(~0u, g, i) - fbar);
            hbar += c.kappa * (__shfl_sync(~0u, h, i) - hbar);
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
        averages[a.nfreq] = hbar;
        if ((V[nu-1] > 0.0f) && (V[nu-1] < c.variance_floor * vbar))
            atomicAdd(c.floored_counts + ib, 1ULL);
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

    JdArgs unused;
    pa_fit_scratch = add_scratch<char> (ctx, "fit_scratch", {_fit.set_scratch(unused, nullptr)});
    pa_window_V = add_scratch<float> (ctx, "window_V", {nbeams, nfreq, nseg_window});
    pa_scale = add_scratch<float> (ctx, "scale", {nbeams, nfreq, nseg_window});
    pa_w2 = add_scratch<float> (ctx, "w2", {nbeams, nfreq, nseg_window});
    pa_amp = add_scratch<float> (ctx, "amp", {nbeams, nfreq, nseg_window});
    pa_vbar = add_scratch<float> (ctx, "vbar", {nbeams});
}


void CautiousDetrender::_fill_args(CdArgs &c, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx) const
{
    BonsaiMaskFiller::check_beam_ids_and_t0(class_name, ctx.beam_ids, ctx.t0);
    for (long b = 1; b < nbeams; b++)
        if (ctx.beam_ids[b] != ctx.beam_ids[0] + b)
            throw runtime_error(class_name + ".launch(): expected PipelineContext.beam_ids to be consecutive");

    c = CdArgs();
    JdArgs &a = c.jd;
    _fit.init_args(a, intensity.data, rfi_mask.data, ctx[pa_saved_look].data, ctx[pa_saved_mask].data);
    _fit.set_scratch(a, ctx[pa_fit_scratch].data);
    a.mask_if_unconverged = 1;      // every failure takes effect

    // The random field, at the window's first sample. Before the time origin, the values do not matter: the lookback is
    // empty at the start of a stream (V = 0).
    a.key = make_uint2(uint(seed), uint(seed >> 32));
    a.beam_id = uint(ctx.beam_ids[0]);
    a.s0 = ctx.t0 - nt_node;

    static_assert(sizeof(long) == sizeof(unsigned long long));
    a.flag_counts = reinterpret_cast<unsigned long long *>(flag_counts.data);
    a.iteration_counts = reinterpret_cast<unsigned long long *>(iteration_counts.data);
    a.failed_counts = reinterpret_cast<unsigned long long *>(failed_counts.data);
    c.floored_counts = reinterpret_cast<unsigned long long *>(floored_counts.data);

    c.kappa = float(kappa);
    c.variance_floor = float(mask_fill_variance_floor);
    c.spectral_factor = _spectral_factor.data;

    c.averages = ctx[pa_averages].data;
    c.saved_V = ctx[pa_saved_V].data;
    c.saved_scale = ctx[pa_saved_scale].data;
    c.V = ctx[pa_V].data;
    c.N_out = ctx[pa_N_out].data;

    c.window_V = ctx[pa_window_V].data;
    c.scale = ctx[pa_scale].data;
    c.w2 = ctx[pa_w2].data;
    c.amp = ctx[pa_amp].data;
    c.vbar = ctx[pa_vbar].data;
    a.V = c.window_V;
    a.fill_scale = c.scale;
}


// Copies 'n' elements in each of the B*F rows of an array whose last axis has length 'nsrc', to an array where it has
// length 'ndst'.
static void _copy_rows(float *dst, long ndst, const float *src, long nsrc, long n, const JdArgs &a, cudaStream_t stream)
{
    const long sf = sizeof(float), rows = (long)a.nbeams * a.nfreq;
    CUDA_CALL(cudaMemcpy2DAsync(dst, ndst * sf, src, nsrc * sf, n * sf, rows, cudaMemcpyDeviceToDevice, stream));
}


// For launch_for_test().
static Array<float> _copy(const float *src, initializer_list<long> shape, cudaStream_t stream)
{
    Array<float> ret(shape, af_gpu);
    CUDA_CALL(cudaMemcpyAsync(ret.data, src, ret.size * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    return ret;
}


void CautiousDetrender::_launch(CdArgs &c, cudaStream_t stream, StageTimer *timer, Intermediates *out) const
{
    JdArgs &a = c.jd;
    const long nl = nt_node/32, nu = nt_unpadded/32, np = nt_padded/32, nww = nt_window/32;
    const float *const ones = a.W;      // the weights that init_args() has set, with W_beam_stride = 0
    auto mark = [timer](const char *stage, const char *next_prefix) {
        if (timer) {
            timer->prefix = "";
            timer->mark(stage);
            timer->prefix = next_prefix;      // for the stages inside JointSplineFit::solve()
        }
    };

    // Before anything overwrites the intensity: the next lookback is the raw input.
    _fit.swap_lookback(a, stream);

    // V on the window, and the noise model of the fit. It reads the flags 'failed', which are not set yet.
    _copy_rows(c.window_V, nww, c.saved_V, nl, nl, a, stream);
    _copy_rows(c.window_V + nl, nww, c.V, np, np, a, stream);
    CUDA_CALL(cudaMemsetAsync(a.failed, 0, nbeams * sizeof(int), stream));
    mf_launch_median(c.V + nu - 1, nfreq * np, np, nbeams, nfreq, c.vbar, stream);        // V at the end of the unpadded block
    mf_launch_noise_model(a, c.window_V, c.vbar, c.variance_floor, c.w2, c.amp, stream);
    mark("noise_model", "fit.");

    // The first fit. The simulated noise is added on the fly.
    a.W = c.w2;
    a.W_beam_stride = nfreq * nww;
    a.amp = c.amp;
    _fit.solve(a, stream, timer);
    a.amp = nullptr;
    jd_launch_failure_test(a, 0, stream);

    // N_out, and the factor on the window. Both depend on whether the fit has failed.
    _copy_rows(c.scale, nww, c.saved_scale, nl, nl, a, stream);
    const dim3 grid(int((nfreq + 3) / 4), int(nbeams));
    cd_output_variance<<< grid, 128, 0, stream >>> (c);
    CUDA_PEEK("cd_output_variance");
    mark("output_variance", "");

    // The mask fill, times the factor.
    a.out_mode = jd_out_fill_scaled;
    a.out_look = 1;
    _fit.write_output(a, stream);
    mark("fill", "final.");

    if (out) {
        out->vbar = _copy(c.vbar, {nbeams}, stream);
        out->w2 = _copy(c.w2, {nbeams, nfreq, nww}, stream);
        out->scale = _copy(c.scale, {nbeams, nfreq, nww}, stream);
        out->scaled = Array<float> ({nbeams, nfreq, nt_window}, af_gpu);
        _copy_rows(out->scaled.data, nt_window, a.look, nt_node, nt_node, a, stream);
        _copy_rows(out->scaled.data + nt_node, nt_window, a.intensity, nt_padded, nt_padded, a, stream);
    }

    // The final detrend: weights 1, and a mask in which every sample is good. The fit leaves out a mask channel that is not
    // 'alive', so dead channels must be set alive, too: this fit may not depend on the RFI mask.
    CUDA_CALL(cudaMemsetAsync(a.mw, 0xff, nbeams * nfreq_rfi * nww * sizeof(uint), stream));
    CUDA_CALL(cudaMemsetAsync(a.alive, 1, nbeams * nfreq_rfi, stream));
    a.W = ones;
    a.W_beam_stride = 0;
    a.one_pass = 1;
    _fit.solve(a, stream, timer);
    a.out_mode = jd_out_residual;
    a.out_look = 0;
    _fit.write_output(a, stream);
    if (timer)
        timer->mark("pass2");

    // For the next launch: V and the factor on its lookback, and no lookback if the fit has failed.
    _copy_rows(c.saved_V, nl, c.window_V + nu, nww, nl, a, stream);
    _copy_rows(c.saved_scale, nl, c.scale + nu, nww, nl, a, stream);
    jd_launch_clear_failed(a, stream);
    mark("epilogue", "");
}


void CautiousDetrender::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    CdArgs c;
    _fill_args(c, intensity, rfi_mask, ctx);
    _launch(c, stream, nullptr, nullptr);
}


CautiousDetrender::Intermediates
CautiousDetrender::launch_for_test(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream,
                                   const Array<int> &force_fail) const
{
    check_launch_args(intensity, rfi_mask, ctx);
    if (force_fail.size > 0) {
        xassert_shape_eq(force_fail, ({nbeams}));
        xassert(force_fail.is_fully_contiguous() && force_fail.on_gpu());
    }

    CdArgs c;
    _fill_args(c, intensity, rfi_mask, ctx);
    c.jd.force_fail = (force_fail.size > 0) ? force_fail.data : nullptr;
    Intermediates out;
    _launch(c, stream, nullptr, &out);
    return out;
}


vector<double> CautiousDetrender::launch_timed(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
                                               cudaStream_t stream) const
{
    check_launch_args(intensity, rfi_mask, ctx);
    CdArgs c;
    _fill_args(c, intensity, rfi_mask, ctx);

    StageTimer timer(stream);
    _launch(c, stream, &timer, nullptr);
    xassert(timer.names == stage_names());
    return timer.finish();
}


vector<string> CautiousDetrender::stage_names()
{
    // The lookback swap is part of 'noise_model', and the failure test of 'output_variance'.
    return { "noise_model", "fit.prologue", "fit.setup", "fit.factor", "fit.pass1", "fit.solve", "output_variance", "fill",
             "final.prologue", "final.setup", "final.factor", "final.pass1", "final.solve", "final.pass2", "epilogue" };
}


}}  // namespace pirate::chimefrb
