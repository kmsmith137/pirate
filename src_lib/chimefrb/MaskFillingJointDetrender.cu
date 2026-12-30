#include "../../include/pirate/chimefrb/MaskFillingJointDetrender.hpp"
#include "../../include/pirate/chimefrb/BonsaiMaskFiller.hpp"
#include "../../include/pirate/chimefrb/MaskFillKernels.hpp"
#include "../../include/pirate/chimefrb/bonsai_device.hpp"

#include <random>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// The algorithm is described in MaskFillingJointDetrender.hpp. The three fits are made by a FitWindow (JointSplineFit.hpp).
// The kernels here, and those in MaskFillKernels.cu, are what runs between the fits. They work on
// arrays with one value per channel and 32-sample SEGMENT of the window. If a fit has failed in a beam, then
// they see a window mask that is 0.
//
// n'' does not appear in memory: at good samples z = (r + n'' - fit) - n'' = r - fit, so it is
// only needed inside the sums over the data of fit 2.


// -------------------------------------------------------------------------------------------------
//
// Kernels


// Warp = one channel of one beam. Bonsai's running estimates over the residual of fit 1
// on the unpadded block, one 32-sample segment after another: lane = sample. Updates
// 'state', and writes V and W for the whole window: on the lookback from saved_V and saved_W, on the block as
// they run, on the postpadding the final values. The arithmetic is BonsaiMaskFillingKernel's.
//
//   mask               (nbeams, nfreq_rfi, nseg_window): the window's mask
//   r                  (nbeams, nfreq, nt_padded): the residual
//   saved_V, saved_W   (nbeams, nfreq, nseg_look)
//   state              (nbeams, 3, nfreq): V, D, W at the block end
//   Vout, Wout         (nbeams, nfreq, nseg_window)
__global__ void __launch_bounds__(1024) mf_estimator(const FitGeometry g, const uint *mask, const float *r, const float *saved_V,
                                                     const float *saved_W, float *state, float *Vout, float *Wout,
                                                     const float var_weight, const float w_clamp)
{
    const int ib = blockIdx.y, f = blockIdx.x * blockDim.y + threadIdx.y, lane = threadIdx.x;
    if (f >= g.nfreq)
        return;

    const int nl = g.nseg_look, nu = g.nseg_unpadded;
    const int rf = g.nfreq / g.nfreq_rfi;

    // Per-warp offsets: one row of each array.
    mask += ((long)ib * g.nfreq_rfi + f/rf) * g.nseg_window;
    r += ((long)ib * g.nfreq + f) * g.nt_padded;
    saved_V += ((long)ib * g.nfreq + f) * nl;
    saved_W += ((long)ib * g.nfreq + f) * nl;
    Vout += ((long)ib * g.nfreq + f) * g.nseg_window;
    Wout += ((long)ib * g.nfreq + f) * g.nseg_window;
    state += (long)ib * 3 * g.nfreq + f;

    float V = state[0], D = state[g.nfreq], W = state[2L*g.nfreq];

    // Lane s % 32 keeps the values of segment s, and the warp stores 32 segments at once.
    float vk = 0.0f, wk = 0.0f;
    for (int s = 0; s < g.nseg_window; s++) {
        const bool mine = ((s & 31) == lane);
        if (s < nl) {
            if (mine) { vk = saved_V[s]; wk = saved_W[s]; }
        }
        else {
            if (s < nl + nu) {
                // The residual of a masked sample is not read. A segment whose sum of squares is not finite
                // (data near the float32 limit) counts as masked: a NaN would stay in V for good. The test is on
                // the bits, since -use_fast_math is on.
                const float x = ((mask[s] >> lane) & 1u) ? r[32*(s - nl) + lane] : 0.0f;
                const float Sv = warp_sum(x * x);
                const bool finite = (__float_as_uint(Sv) & 0x7f800000u) != 0x7f800000u;
                bonsai_update(V, D, W, finite ? float(__popc(mask[s])) : 0.0f, finite ? Sv : 0.0f, var_weight, w_clamp);
            }
            if (mine) { vk = V; wk = W; }
        }
        if (((s & 31) == 31) || (s == g.nseg_window - 1)) {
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
// channels at the variance floor at the block end. The arrays are those of mf_estimator(), and vbar, floored_counts have
// shape (nbeams,).
__global__ void __launch_bounds__(128) mf_epilogue(const FitGeometry g, const float *V, const float *W, const float *state,
                                                   const float *vbar, const float variance_floor, float *saved_V, float *saved_W,
                                                   long *floored_counts)
{
    const int ib = blockIdx.y, f = 4*blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (f >= g.nfreq)
        return;

    // Per-warp offsets: one row of each array. The next lookback ends with the unpadded block.
    const int nl = g.nseg_look;
    V += ((long)ib * g.nfreq + f) * g.nseg_window + g.nseg_unpadded;
    W += ((long)ib * g.nfreq + f) * g.nseg_window + g.nseg_unpadded;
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
    long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_, long nt_postpadding_, double dt_sample_,
    long nt_node_, long nfreq_intervals_, double variance_timescale_, double reweighting_timescale_,
    double prelude_timescale_, double mask_fill_variance_floor_, uint64_t seed_, long maxiter_) :
    GpuTransform("MaskFillingJointDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_),
    _fit("MaskFillingJointDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nt_node_,
         nfreq_intervals_, maxiter_),
    dt_sample(BonsaiMaskFiller::checked_dt_sample(class_name, nt_unpadded_, dt_sample_, variance_timescale_,
                                                  reweighting_timescale_, prelude_timescale_)),
    nt_node(nt_node_),
    nfreq_intervals(nfreq_intervals_),
    variance_timescale(variance_timescale_),
    reweighting_timescale(reweighting_timescale_),
    prelude_timescale(prelude_timescale_),
    mask_fill_variance_floor(_checked_floor(mask_fill_variance_floor_)),
    seed(seed_),
    maxiter(maxiter_),
    var_weight(BonsaiMaskFiller::checked_var_weight(class_name, dt_sample_, variance_timescale_)),
    w_clamp(BonsaiMaskFiller::w_clamp_from_timescale(dt_sample_, reweighting_timescale_)),
    nt_window(_fit.nt_window)
{
    flag_counts = Array<long>({nbeams, 2}, af_gpu | af_zero);
    iteration_counts = Array<long>({nbeams, 2}, af_gpu | af_zero);
    failed_counts = Array<long>({nbeams, 2}, af_gpu | af_zero);
    floored_counts = Array<long>({nbeams}, af_gpu | af_zero);
}


MaskFillingJointDetrender::~MaskFillingJointDetrender() { }


// -------------------------------------------------------------------------------------------------
//
// Arrays and launch


void MaskFillingJointDetrender::declare_arrays(PipelineContext &ctx)
{
    pa_state = add_pstate<float> (ctx, "state", {nbeams, 3, nfreq});
    pa_saved_look = add_pstate<float> (ctx, "saved_look", {nbeams, nfreq, nt_node});
    pa_saved_mask = add_pstate<uint> (ctx, "saved_mask", {nbeams, nfreq_rfi, nt_node/32});
    pa_saved_V = add_pstate<float> (ctx, "saved_V", {nbeams, nfreq, nt_node/32});
    pa_saved_W = add_pstate<float> (ctx, "saved_W", {nbeams, nfreq, nt_node/32});

    pa_block_V = create_global<float> (ctx, "V", {nbeams, nfreq, nt_padded/32});
    pa_block_W = create_global<float> (ctx, "W", {nbeams, nfreq, nt_padded/32});

    pa_fit_scratch = add_scratch<char> (ctx, "fit_scratch", {_fit.scratch_nbytes()});
    pa_V = add_scratch<float> (ctx, "V", {nbeams, nfreq, nt_window/32});
    pa_W = add_scratch<float> (ctx, "W", {nbeams, nfreq, nt_window/32});
    pa_w2 = add_scratch<float> (ctx, "w2", {nbeams, nfreq, nt_window/32});
    pa_amp = add_scratch<float> (ctx, "amp", {nbeams, nfreq, nt_window/32});
    pa_vbar = add_scratch<float> (ctx, "vbar", {nbeams});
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
    mf_launch_noise_model(g, V.data, vbar.data, float(mask_fill_variance_floor), w2.data, amp.data, w.stream);
    w.mark("noise_model");

    // Fit 2, on the residual plus n''.
    w.fit(w2, amp);
    w.write({.fill_variance = V, .lookback = true});
    w.keep_data("z");

    // Fit 3, on z: weights W, no RFI mask, without iteration.
    w.use_all_samples();
    w.fit_sequential(W);
    w.write({.scale = W});

    // For the next launch, and the globals: the padded block's part of V and W.
    mf_epilogue<<< dim3(cdiv(nfreq, 4), nbeams), 128, 0, w.stream >>>
        (g, V.data, W.data, state.data, vbar.data, float(mask_fill_variance_floor), saved_V.data, saved_W.data, floored_counts.data);
    CUDA_PEEK("mf_epilogue");
    mf_launch_copy_rows(g, ctx[pa_block_V].data, g.nseg_padded, V.data + g.nseg_look, g.nseg_window, g.nseg_padded, w.stream);
    mf_launch_copy_rows(g, ctx[pa_block_W].data, g.nseg_padded, W.data + g.nseg_look, g.nseg_window, g.nseg_padded, w.stream);
    w.mark("epilogue");

    w.keep("V", V);
    w.keep("W", W);
    w.keep("w2", w2);
    w.keep("vbar", vbar);
}


FitWindowArgs MaskFillingJointDetrender::_window_args(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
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


void MaskFillingJointDetrender::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    FitWindow w(_fit, _window_args(intensity, rfi_mask, ctx, stream));
    launch_fits(w, ctx);
    w.finish();
}


map<string, Array<float>> MaskFillingJointDetrender::launch_for_test(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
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


vector<double> MaskFillingJointDetrender::launch_timed(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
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


vector<string> MaskFillingJointDetrender::stage_names()
{
    vector<string> ret;
    auto add = [&](const vector<string> &names) { ret.insert(ret.end(), names.begin(), names.end()); };
    add(FitWindow::stage_names(1));
    add({ "estimator", "noise_model" });
    add(FitWindow::stage_names(2));
    add(FitWindow::stage_names(3));
    add({ "epilogue", "finish" });
    return ret;
}


// -------------------------------------------------------------------------------------------------


void MaskFillingJointDetrender::time_selected()
{
    // CHIME's top level: one beam, 16384 channels (1024 mask channels), blocks of 4096 samples + 1024
    // of postpadding, nt_node 512, 6 frequency intervals. A synthetic mask (90% valid at random per
    // 16-sample run, 10% of the mask channels dead); random data with a different variance in every
    // channel (over a factor of 10). The first launches are a warm-up, which also gives V and W values.
    const long B = 1, F = 16384, C = 1024, U = 4096, P = 1024, T = U + P, niter = 20;
    MaskFillingJointDetrender det(B, F, C, U, P, 0.98304e-3, 512, 6, 200.0, 400.0, 400.0, 0.02, 137);

    PipelineContext ctx(det);
    ctx.allocate();
    ctx.beam_ids = { 0 };
    Array<float> intensity({B, F, T}, af_gpu);
    Array<uint> mask({B, C, T/32}, af_gpu);
    Array<float> d0({B, F, T}, af_uhost);
    Array<uint> m0({B, C, T/32}, af_uhost);
    std::mt19937 rng(137);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    d0.randomize();
    for (long f = 0; f < F; f++) {
        const float a = float(pow(10.0, 0.5 * unif(rng)));
        for (long t = 0; t < T; t++)
            d0.data[f*T + t] *= a;
    }
    for (long c = 0; c < C; c++) {
        const bool dead = (unif(rng) < 0.1);
        for (long w = 0; w < T/32; w++) {
            uint x = 0;
            for (int h = 0; h < 2; h++)
                if (!dead && (unif(rng) < 0.9))
                    x |= (0xffffu << (16*h));
            m0.data[c*(T/32) + w] = x;
        }
    }

    const vector<string> names = stage_names();
    vector<double> tot(names.size(), 0.0);
    long nt = 0;
    for (long i = 0; i < niter; i++) {
        intensity.fill(d0);
        mask.fill(m0);
        ctx.t0 = i*U;
        const vector<double> dt = det.launch_timed(intensity, mask, ctx, nullptr);
        if (i < 4)
            continue;
        for (size_t s = 0; s < dt.size(); s++)
            tot[s] += dt[s];
        nt++;
    }
    const Array<long> its = det.iteration_counts.to_host();

    double sum = 0.0;
    stringstream ss;
    for (size_t s = 0; s < names.size(); s++) {
        ss << (((s % 8) == 0) ? "\n       " : " ") << " " << names[s] << " " << (tot[s] / nt);
        sum += tot[s] / nt;
    }
    cout << "\nMaskFillingJointDetrender::time_selected()\n"
         << "    (nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals) = ("
         << F << ", " << C << ", " << U << ", " << P << ", 512, 6), " << B << " beam, synthetic mask, 90% valid\n"
         << "    iterations per launch: fit 1 " << (double(its.data[0]) / niter) << ", fit 2 "
         << (double(its.data[1]) / niter) << "\n"
         << "    ms per launch: " << sum << ";" << ss.str() << endl;
}


}}  // namespace pirate::chimefrb
