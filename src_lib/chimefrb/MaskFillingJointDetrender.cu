#include "../../include/pirate/chimefrb/MaskFillingJointDetrender.hpp"
#include "../../include/pirate/chimefrb/BonsaiMaskFiller.hpp"
#include "../../include/pirate/chimefrb/JointDetrenderKernels.hpp"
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


// The algorithm is described in MaskFillingJointDetrender.hpp. The kernels of the three fits are in
// JointDetrenderKernels.cu; the random noise is generated there too, by the passes over the data
// that use it. The kernels here are what runs between the fits. They work on arrays with one value
// per channel and 32-sample SEGMENT of the window, and test the per-beam flag 'failed'
// (jd_failure_test()) themselves, so nothing goes through the host.
//
// n'' does not appear in memory: at valid samples z = (r + n'' - fit) - n'' = r - fit, so it is
// only needed inside the sums over the data of fit 2.


// What the kernels need for one launch, passed by value. Notation as in JdArgs: B, F, FR beams,
// channels and mask channels; NWW = segments of the window; HT = nt_node.
struct MfArgs
{
    JdArgs jd;            // the fits' arguments: geometry, the transform's arrays, the fits' scratch
    float var_weight, w_clamp;
    float variance_floor;
    float *bonsai_varest; // (B, 3, F): V, D, W at the block end
    unsigned long long *floored_counts;    // (B,)

    // Scratch.
    float *V, *W;         // (B, F, NWW)
    float *w2;            // (B, F, NWW): fit 2's weights, before the mask
    float *amp;           // (B, F, NWW): the amplitude of n'', sqrt(3 x variance)
    float *vbar;          // (B,): 0 if no channel has an estimate
};


// -------------------------------------------------------------------------------------------------
//
// Kernels


// Warp = one channel of one beam. Bonsai's running estimates over the residual of fit 1 (in the
// intensity) on the unpadded block, one 32-sample segment after another: lane = sample. Updates
// bonsai_varest, and writes V and W for the whole window: on the lookback from pstate, on the block as
// they run, on the postpadding the final values. The arithmetic is BonsaiMaskFillingKernel's.
__global__ void __launch_bounds__(1024) mf_estimator(const MfArgs m)
{
    const JdArgs &a = m.jd;
    const int ib = blockIdx.y, f = blockIdx.x * blockDim.y + threadIdx.y, lane = threadIdx.x;
    if (f >= a.nfreq)
        return;

    const int nl = a.ht / 32, nu = a.nt_unpadded / 32;      // segments of the lookback, and of the unpadded block
    const int rf = a.nfreq / a.nfreq_rfi;
    const bool failed = (a.failed[ib] != 0);

    // Per-warp offsets: one row of each array.
    const float *r = a.intensity + ((long)ib * a.nfreq + f) * a.nt_padded;
    const uint *mw = a.mw + ((long)ib * a.nfreq_rfi + f/rf) * a.nww;
    const float *pv = a.pstate + ib * a.pstate_beam_stride + a.lookback_nelts + (long)f * nl;
    const float *pw = pv + (long)a.nfreq * nl;
    float *Vout = m.V + ((long)ib * a.nfreq + f) * a.nww;
    float *Wout = m.W + ((long)ib * a.nfreq + f) * a.nww;
    float *state = m.bonsai_varest + (long)ib * 3 * a.nfreq + f;

    float V = state[0], D = state[a.nfreq], W = state[2L*a.nfreq];

    // Lane s % 32 keeps the values of segment s, and the warp stores 32 segments at once.
    float vk = 0.0f, wk = 0.0f;
    for (int s = 0; s < a.nww; s++) {
        const bool mine = ((s & 31) == lane);
        if (s < nl) {
            if (mine) { vk = pv[s]; wk = pw[s]; }
        }
        else {
            if (s < nl + nu) {
                // The residual of a masked sample is not read. A segment whose sum of squares is not finite
                // (only a beam whose fit failed has one, or data near the float32 limit) counts as masked: a NaN
                // would stay in V for good. The test is on the bits, since -use_fast_math is on.
                const uint mask = failed ? 0u : mw[s];
                const float x = ((mask >> lane) & 1u) ? r[32*(s - nl) + lane] : 0.0f;
                const float Sv = warp_sum(x * x);
                const bool finite = (__float_as_uint(Sv) & 0x7f800000u) != 0x7f800000u;
                bonsai_update(V, D, W, finite ? float(__popc(mask)) : 0.0f, finite ? Sv : 0.0f, m.var_weight, m.w_clamp);
            }
            if (mine) { vk = V; wk = W; }
        }
        if (((s & 31) == 31) || (s == a.nww - 1)) {
            const int s2 = (s & ~31) + lane;
            if (s2 <= s) { Vout[s2] = vk; Wout[s2] = wk; }
        }
    }

    if (lane == 0) {
        state[0] = V;
        state[a.nfreq] = D;
        state[2L*a.nfreq] = W;
    }
}


// The bits of a positive, normal, finite float order like the float. (A denormal V counts as 0
// here, as it does in float32 arithmetic with flush-to-zero.)
__device__ __forceinline__ bool positive_bits(uint x) { return (x >= 0x00800000u) && (x < 0x7f800000u); }


// Block = one beam. Vbar: the exact lower median (rank (n-1)/2 of n) of the positive block-end V over
// channels, by radix select on the bits of the floats: each pass histograms the next 8 bits of the
// values that agree with the median in the bits found so far.
__global__ void __launch_bounds__(256) mf_median(const MfArgs m)
{
    const int ib = blockIdx.x, th = threadIdx.x, F = m.jd.nfreq;
    const float *V = m.bonsai_varest + (long)ib * 3 * F;
    __shared__ uint hist[256];
    __shared__ uint found;          // the median's bits, from the top, known after each pass

    uint rank = 0;                  // of the median among the values that agree so far (thread 0)
    bool none = false;              // no positive V (thread 0)
    if (th == 0)
        found = 0;

    for (int shift = 24; shift >= 0; shift -= 8) {
        __syncthreads();
        hist[th] = 0;
        const uint top = found;
        __syncthreads();
        for (int f = th; f < F; f += 256) {
            const uint x = __float_as_uint(V[f]);
            if (positive_bits(x) && ((shift == 24) || ((x >> (shift+8)) == (top >> (shift+8)))))
                atomicAdd(&hist[(x >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (th == 0) {
            if (shift == 24) {
                uint n = 0;
                for (int i = 0; i < 256; i++) n += hist[i];
                none = (n == 0);
                rank = none ? 0 : (n - 1) / 2;
            }
            uint bin = 0;
            if (!none)
                while (rank >= hist[bin]) rank -= hist[bin++];
            found = top | (bin << shift);
        }
    }
    __syncthreads();
    if (th == 0)
        m.vbar[ib] = none ? 0.0f : __uint_as_float(found);
}


// Elementwise over (beam, channel, segment): Nhat, and from it fit 2's weights Vbar/Nhat and the
// amplitude of n'' (variance 2 Nhat - V). A channel without an estimate (V = 0) gets Nhat = Vbar, not
// the floor, which would give it the largest weight in the fit. Zero weights if the beam has failed,
// or has no Vbar: fit 2 then has nothing to fit, and the fill puts n' everywhere.
__global__ void __launch_bounds__(128) mf_noise_model(const MfArgs m)
{
    const JdArgs &a = m.jd;
    const int ib = blockIdx.y;
    const float vbar = a.failed[ib] ? 0.0f : m.vbar[ib];
    const long n = (long)a.nfreq * a.nww;
    const float *V = m.V + ib * n;
    float *w2 = m.w2 + ib * n, *amp = m.amp + ib * n;
    for (long i = blockIdx.x * 128L + threadIdx.x; i < n; i += gridDim.x * 128L) {
        float w = 0.0f, s = 0.0f;
        if (vbar > 0.0f) {
            const float v = V[i];
            const float nhat = (v > 0.0f) ? fmaxf(v, m.variance_floor * vbar) : vbar;
            w = vbar / nhat;
            s = sqrtf(3.0f * (2.0f * nhat - v));
        }
        w2[i] = w;
        amp[i] = s;
    }
}


// Warp = one mask channel of one beam. Fit 3's window mask: every sample is valid, and a mask channel
// is alive if W > 0 anywhere in it. (Samples with W = 0 drop out of the fit by their weight.)
__global__ void __launch_bounds__(128) mf_outer_window(const MfArgs m)
{
    const JdArgs &a = m.jd;
    const int ib = blockIdx.y, F = 4*blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (F >= a.nfreq_rfi)
        return;
    const int rf = a.nfreq / a.nfreq_rfi;
    const float *W = m.W + ((long)ib * a.nfreq + (long)F * rf) * a.nww;      // rf consecutive rows
    uint *mw = a.mw + ((long)ib * a.nfreq_rfi + F) * a.nww;
    bool any = false;
    for (int s = lane; s < a.nww; s += 32) {
        mw[s] = 0xffffffffu;
        for (int i = 0; i < rf; i++)
            any = any || (W[(long)i * a.nww + s] > 0.0f);
    }
    any = __any_sync(~0u, any);
    if (lane == 0)
        a.alive[(long)ib * a.nfreq_rfi + F] = any ? 1 : 0;
}


// Warp = one channel of one beam. V and W of the next lookback into pstate, and the count of
// channels at the variance floor at the block end.
__global__ void __launch_bounds__(128) mf_epilogue(const MfArgs m)
{
    const JdArgs &a = m.jd;
    const int ib = blockIdx.y, f = 4*blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (f >= a.nfreq)
        return;
    const int nl = a.ht / 32;
    const long row = ((long)ib * a.nfreq + f) * a.nww + a.nt_unpadded / 32;    // window segment of block sample U - HT
    float *pv = a.pstate + ib * a.pstate_beam_stride + a.lookback_nelts + (long)f * nl;
    float *pw = pv + (long)a.nfreq * nl;
    for (int s = lane; s < nl; s += 32) {
        pv[s] = m.V[row + s];
        pw[s] = m.W[row + s];
    }
    if (lane == 0) {
        const float V = m.bonsai_varest[(long)ib * 3 * a.nfreq + f];
        if ((V > 0.0f) && (V < m.variance_floor * m.vbar[ib]))
            atomicAdd(m.floored_counts + ib, 1ULL);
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
    double prelude_timescale_, double mask_fill_variance_floor_, bool mask_if_unconverged_, uint64_t seed_,
    long maxiter_) :
    GpuTransform("MaskFillingJointDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_,
                 0, 0, /*uses_variance_estimates=*/true),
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
    mask_if_unconverged(mask_if_unconverged_),
    seed(seed_),
    maxiter(maxiter_),
    var_weight(BonsaiMaskFiller::checked_var_weight(class_name, dt_sample_, variance_timescale_)),
    w_clamp(BonsaiMaskFiller::w_clamp_from_timescale(dt_sample_, reweighting_timescale_)),
    nt_window(_fit.nt_window),
    _pstate_beam_stride(align_up(_fit.lookback_nelts + 2 * nfreq_ * (nt_node_/32), 32L))
{
    ScratchLayout lay;
    _carve(lay, nullptr);
    scratch_nelts = lay.nelts();
    pstate_nelts = nbeams * _pstate_beam_stride;

    flag_counts = Array<long>({nbeams, 2}, af_gpu | af_zero);
    iteration_counts = Array<long>({nbeams, 2}, af_gpu | af_zero);
    failed_counts = Array<long>({nbeams, 2}, af_gpu | af_zero);
    floored_counts = Array<long>({nbeams}, af_gpu | af_zero);
}


MaskFillingJointDetrender::~MaskFillingJointDetrender() { }


// -------------------------------------------------------------------------------------------------
//
// launch


void MaskFillingJointDetrender::_carve(ScratchLayout &lay, MfArgs *m) const
{
    const long n = nbeams * nfreq * (nt_window/32);
    _fit.carve(lay, m ? &m->jd : nullptr);
    float *V = lay.carve({n}).data;
    float *W = lay.carve({n}).data;
    float *w2 = lay.carve({n}).data;
    float *amp = lay.carve({n}).data;
    float *vbar = lay.carve({nbeams}).data;
    if (m) {
        m->V = V; m->W = W; m->w2 = w2; m->amp = amp; m->vbar = vbar;
    }
}


void MaskFillingJointDetrender::_fill_args(MfArgs &m, Array<float> &intensity, Array<uint> &rfi_mask,
                                           Array<float> &bonsai_varest, Array<float> &pstate,
                                           Array<float> &scratch, long beam_id, long t0) const
{
    m = MfArgs();
    JdArgs &a = m.jd;
    _fit.init_args(a, intensity.data, rfi_mask.data, pstate.data, _pstate_beam_stride);

    // A failure takes effect with mask_if_unconverged, and a numerical breakdown (jd_flag_nan) always does.
    a.mask_if_unconverged = mask_if_unconverged ? 1 : 0;
    a.nan_takes_effect = 1;
    a.out_look = 1;

    // The random field, at the window's first sample. Before the time origin the values do not
    // matter: the lookback is empty at the start of a stream (V = 0).
    a.key = make_uint2(uint(seed), uint(seed >> 32));
    a.beam_id = uint(beam_id);
    a.s0 = t0 - nt_node;

    static_assert(sizeof(long) == sizeof(unsigned long long));
    a.flag_counts = reinterpret_cast<unsigned long long *>(flag_counts.data);
    a.iteration_counts = reinterpret_cast<unsigned long long *>(iteration_counts.data);
    a.failed_counts = reinterpret_cast<unsigned long long *>(failed_counts.data);
    a.ncount = 2;

    m.var_weight = float(var_weight);
    m.w_clamp = float(w_clamp);
    m.variance_floor = float(mask_fill_variance_floor);
    m.bonsai_varest = bonsai_varest.data;
    m.floored_counts = reinterpret_cast<unsigned long long *>(floored_counts.data);

    ScratchLayout lay(scratch);
    _carve(lay, &m);
    xassert_eq(lay.nelts(), scratch_nelts);
    a.V = m.V;
}


// For launch_for_test(): the window's data, from the lookback in scratch and the block.
static Array<float> _copy_window(const JdArgs &a, cudaStream_t stream)
{
    Array<float> ret({a.nbeams, a.nfreq, a.ntw}, af_gpu);
    const long rows = (long)a.nbeams * a.nfreq, sf = sizeof(float);
    CUDA_CALL(cudaMemcpy2DAsync(ret.data, a.ntw * sf, a.look, a.ht * sf, a.ht * sf, rows, cudaMemcpyDeviceToDevice, stream));
    CUDA_CALL(cudaMemcpy2DAsync(ret.data + a.ht, a.ntw * sf, a.intensity, a.nt_padded * sf, a.nt_padded * sf, rows,
                                cudaMemcpyDeviceToDevice, stream));
    return ret;
}

static Array<float> _copy(const float *src, initializer_list<long> shape, cudaStream_t stream)
{
    Array<float> ret(shape, af_gpu);
    CUDA_CALL(cudaMemcpyAsync(ret.data, src, ret.size * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    return ret;
}


static inline int cdiv(long n, long d) { return int((n + d - 1) / d); }


// TEMPORARY, until this class has the new launch_checked().
static void _check_beam_id_and_t0(const string &class_name, long beam_id, long t0)
{
    vector<long> beam_ids;
    if (beam_id >= 0)
        beam_ids.push_back(beam_id);
    BonsaiMaskFiller::check_beam_ids_and_t0(class_name, beam_ids, t0);
}


void MaskFillingJointDetrender::_launch(MfArgs &m, cudaStream_t stream, StageTimer *timer, Intermediates *out) const
{
    JdArgs &a = m.jd;
    auto mark = [timer](const char *prefix, const char *stage) {
        if (timer) {
            timer->prefix = "";
            timer->mark(stage);
            timer->prefix = prefix;      // for the stages that follow, inside JointSplineFit::solve()
        }
    };
    auto mark_in = [timer](const char *stage) { if (timer) timer->mark(stage); };
    if (timer)
        timer->prefix = "fit1.";

    // Before anything overwrites the intensity: the next lookback is the raw input.
    _fit.swap_lookback(a, stream);

    // Fit 1, weights 1 (and the mask). The residual replaces the data, on the lookback too.
    _fit.solve(a, stream, timer);
    a.out_mode = jd_out_residual;
    _fit.write_output(a, stream);
    mark_in("pass2");
    jd_launch_failure_test(a, 0, stream);
    if (out)
        out->r = _copy_window(a, stream);

    // The estimator runs 32 warps per block, as BonsaiMaskFillingKernel does.
    mf_estimator<<< dim3(cdiv(nfreq, 32), nbeams), dim3(32, 32), 0, stream >>> (m);
    CUDA_PEEK("mf_estimator");
    mark("", "estimator");
    mf_median<<< int(nbeams), 256, 0, stream >>> (m);
    CUDA_PEEK("mf_median");
    mf_noise_model<<< dim3(min(cdiv(nfreq * a.nww, 128), 65536), nbeams), 128, 0, stream >>> (m);
    CUDA_PEEK("mf_noise_model");
    mark("fit2.", "noise_model");

    // Fit 2, on the residual plus n'' (added on the fly by pass 1). The failure test comes before the
    // fill, which needs its result.
    a.W = m.w2;
    a.W_beam_stride = nfreq * a.nww;
    a.amp = m.amp;
    _fit.solve(a, stream, timer);
    a.amp = nullptr;
    jd_launch_failure_test(a, 1, stream);
    a.out_mode = jd_out_fill;
    _fit.write_output(a, stream);
    mark("fit3.", "fill");
    if (out)
        out->z = _copy_window(a, stream);

    // Fit 3, on z: weights W, no RFI mask, in one pass.
    mf_outer_window<<< dim3(cdiv(nfreq_rfi, 4), nbeams), 128, 0, stream >>> (m);
    CUDA_PEEK("mf_outer_window");
    a.W = m.W;
    a.one_pass = 1;
    _fit.solve(a, stream, timer);
    a.out_mode = jd_out_weighted;
    a.out_look = 0;
    _fit.write_output(a, stream);
    mark_in("pass2");

    mf_epilogue<<< dim3(cdiv(nfreq, 4), nbeams), 128, 0, stream >>> (m);
    CUDA_PEEK("mf_epilogue");
    jd_launch_clear_failed(a, stream);
    mark("", "epilogue");

    if (out) {
        out->V = _copy(m.V, {nbeams, nfreq, nt_window/32}, stream);
        out->W = _copy(m.W, {nbeams, nfreq, nt_window/32}, stream);
        out->w2 = _copy(m.w2, {nbeams, nfreq, nt_window/32}, stream);
        out->vbar = _copy(m.vbar, {nbeams}, stream);
    }
}


void MaskFillingJointDetrender::legacy_launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, Array<float> &bonsai_varest,
                                               Array<float> &pstate, Array<float> &scratch, long beam_id, long t0,
                                               cudaStream_t stream) const
{
    _check_beam_id_and_t0(class_name, beam_id, t0);
    MfArgs m;
    _fill_args(m, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0);
    _launch(m, stream, nullptr, nullptr);
}


void MaskFillingJointDetrender::_check_direct_launch(const Array<float> &intensity, const Array<uint> &rfi_mask,
                                                     const Array<float> &bonsai_varest, const Array<float> &pstate,
                                                     const Array<float> &scratch) const
{
    xassert_shape_eq(intensity, ({nbeams, nfreq, nt_padded}));
    xassert_shape_eq(rfi_mask, ({nbeams, nfreq_rfi, nt_padded/32}));
    xassert_shape_eq(bonsai_varest, ({nbeams, 3, nfreq}));
    xassert(intensity.is_fully_contiguous() && intensity.on_gpu());
    xassert(rfi_mask.is_fully_contiguous() && rfi_mask.on_gpu());
    xassert(bonsai_varest.is_fully_contiguous() && bonsai_varest.on_gpu());
    xassert((pstate.ndim == 1) && pstate.is_fully_contiguous() && pstate.on_gpu() && (pstate.shape[0] >= pstate_nelts));
    xassert((scratch.ndim == 1) && scratch.is_fully_contiguous() && scratch.on_gpu() && (scratch.shape[0] >= scratch_nelts));
}


MaskFillingJointDetrender::Intermediates
MaskFillingJointDetrender::launch_for_test(Array<float> &intensity, Array<uint> &rfi_mask, Array<float> &bonsai_varest,
                                           Array<float> &pstate, Array<float> &scratch, long beam_id, long t0,
                                           cudaStream_t stream, const Array<int> &force_fail) const
{
    _check_direct_launch(intensity, rfi_mask, bonsai_varest, pstate, scratch);
    _check_beam_id_and_t0(class_name, beam_id, t0);
    if (force_fail.size > 0) {
        xassert_shape_eq(force_fail, ({nbeams, 2}));
        xassert(force_fail.is_fully_contiguous() && force_fail.on_gpu());
    }

    Array<float> p = pstate.slice(0, 0, pstate_nelts);
    Array<float> s = scratch.slice(0, 0, scratch_nelts);
    MfArgs m;
    _fill_args(m, intensity, rfi_mask, bonsai_varest, p, s, beam_id, t0);
    m.jd.force_fail = (force_fail.size > 0) ? force_fail.data : nullptr;
    Intermediates out;
    _launch(m, stream, nullptr, &out);
    return out;
}


vector<double> MaskFillingJointDetrender::launch_timed(Array<float> &intensity, Array<uint> &rfi_mask,
                                                       Array<float> &bonsai_varest, Array<float> &pstate,
                                                       Array<float> &scratch, long beam_id, long t0,
                                                       cudaStream_t stream) const
{
    _check_direct_launch(intensity, rfi_mask, bonsai_varest, pstate, scratch);
    _check_beam_id_and_t0(class_name, beam_id, t0);
    Array<float> p = pstate.slice(0, 0, pstate_nelts);
    Array<float> s = scratch.slice(0, 0, scratch_nelts);
    MfArgs m;
    _fill_args(m, intensity, rfi_mask, bonsai_varest, p, s, beam_id, t0);

    StageTimer timer(stream);
    _launch(m, stream, &timer, nullptr);
    xassert(timer.names == stage_names());
    return timer.finish();
}


vector<string> MaskFillingJointDetrender::stage_names()
{
    // The lookback swap is part of fit1.prologue, the failure tests of the stage after them.
    return { "fit1.prologue", "fit1.setup", "fit1.factor", "fit1.pass1", "fit1.solve", "fit1.pass2",
             "estimator", "noise_model",
             "fit2.prologue", "fit2.setup", "fit2.factor", "fit2.pass1", "fit2.solve", "fill",
             "fit3.prologue", "fit3.setup", "fit3.factor", "fit3.pass1", "fit3.solve", "fit3.pass2",
             "epilogue" };
}


// -------------------------------------------------------------------------------------------------


void MaskFillingJointDetrender::time_selected()
{
    // CHIME's top level: one beam, 16384 channels (1024 mask channels), blocks of 4096 samples + 1024
    // of postpadding, nt_node 512, 6 frequency intervals. A synthetic mask (90% valid at random per
    // 16-sample run, 10% of the mask channels dead); random data with a different variance in every
    // channel (over a factor of 10). The first launches are a warm-up, which also gives V and W values.
    const long B = 1, F = 16384, C = 1024, U = 4096, P = 1024, T = U + P, niter = 20;
    MaskFillingJointDetrender det(B, F, C, U, P, 0.98304e-3, 512, 6, 200.0, 400.0, 400.0, 0.02, true, 137);

    Array<float> scratch({det.scratch_nelts}, af_gpu | af_zero);
    Array<float> pstate({det.pstate_nelts}, af_gpu | af_zero);
    Array<float> bonsai_varest({B, 3, F}, af_gpu | af_zero);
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
        const vector<double> dt = det.launch_timed(intensity, mask, bonsai_varest, pstate, scratch, 0, i*U, nullptr);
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
        ss << (((s % 7) == 0) ? "\n       " : " ") << " " << names[s] << " " << (tot[s] / nt);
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
