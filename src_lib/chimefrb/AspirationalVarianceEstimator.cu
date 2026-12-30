#include "../../include/pirate/chimefrb/AspirationalVarianceEstimator.hpp"
#include "../../include/pirate/chimefrb/MaskFillKernels.hpp"  // mf_launch_median()
#include "../../include/pirate/chimefrb/bonsai_device.hpp"    // warp_sum()

#include <cmath>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>
#include <ksgpu/KernelTimer.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// The algorithm is described in AspirationalVarianceEstimator.hpp. One kernel per step:
//
//   1. ave_powers    S and nu of every vbin
//   2. ave_line      V, from a straight line in time
//   3. ave_local_median, and for the medians of the band mf_launch_median()
//   4. ave_weights   W
//
// Array lengths in the kernels are in vbins:
//
//   nu_block = nt_unpadded/32, np_block = nt_padded/32   the block
//   nsaved                                               vbins in pstate, before the block
//   nout                                                 vbins of V and W


// Is x positive, finite, and not denormal? The test is on the bits, since -use_fast_math is on.
__device__ __forceinline__ bool positive_and_finite(float x)
{
    const uint u = __float_as_uint(x);
    return (u >= 0x00800000u) && (u < 0x7f800000u);
}


// -------------------------------------------------------------------------------------------------
//
// Step 1. Warp = one channel of one beam. Lane t has sample t of each vbin.
//
// Two passes over the samples: the mean, then the squares. With a single pass, S would be a small difference of large
// numbers, since the mean of the raw data is much larger than the noise.


__global__ void __launch_bounds__(128)
ave_powers(const float *intensity, const uint *rfi_mask, float *S, float *nu, float *saved_S, float *saved_nu,
           const int nfreq, const int nfreq_rfi, const int nu_block, const int np_block, const int nsaved)
{
    const int ib = blockIdx.y, f = 4*blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (f >= nfreq)
        return;

    // Per-warp offsets: one channel of each array.
    const long row = (long)ib * nfreq + f;
    intensity += row * np_block * 32;
    rfi_mask += ((long)ib * nfreq_rfi + f / (nfreq/nfreq_rfi)) * np_block;
    S += row * (nsaved + np_block);
    nu += row * (nsaved + np_block);
    saved_S += row * nsaved;
    saved_nu += row * nsaved;

    for (int i = lane; i < nsaved; i += 32) {
        S[i] = saved_S[i];
        nu[i] = saved_nu[i];
    }

    // Every lane has read the saved values, which are replaced below.
    __syncwarp();

    // Now S and nu start at the block.
    S += nsaved;
    nu += nsaved;

    // Memory is written 32 vbins at a time: lane i has vbin i of each group of 32.
    for (int i0 = 0; i0 < np_block; i0 += 32) {
        float lane_S = 0.0f, lane_nu = 0.0f;

        for (int i = i0; i < min(i0+32, np_block); i++) {
            const uint word = rfi_mask[i];
            const bool good = (word >> lane) & 1u;
            const int n = __popc(word);

            const float x = intensity[32*i + lane];              // can be NaN if not good
            const float mean = warp_sum(good ? x : 0.0f) / n;    // not used if n=0
            const float d = good ? (x - mean) : 0.0f;
            const float s = warp_sum(d * d);

            // If a good sample is NaN or infinite, then so is s. The vbin then counts as masked: otherwise, V would be
            // unusable in all vbins whose line includes this one.
            const bool finite = (__float_as_uint(s) & 0x7f800000u) != 0x7f800000u;
            if ((i - i0 == lane) && (n > 1) && finite) {
                lane_S = s;
                lane_nu = n - 1;
            }
        }

        const int i = i0 + lane;
        if (i < np_block) {
            S[i] = lane_S;
            nu[i] = lane_nu;
        }

        // The last vbins of the unpadded block are the saved vbins of the next launch.
        const int j = i - (nu_block - nsaved);
        if ((j >= 0) && (j < nsaved)) {
            saved_S[j] = lane_S;
            saved_nu[j] = lane_nu;
        }
    }
}


// -------------------------------------------------------------------------------------------------
//
// Step 2. Warp = one channel of one beam, and 32 vbins of the output, one per lane.
//
// The line at a vbin is a least-squares fit to the values S/nu in the vbins around it, with weights nu. It has a closed
// form, in terms of the sums below. (Since consecutive vbins have most of their terms in common, running sums would need
// fewer operations. But they lose precision in float32.)


__global__ void __launch_bounds__(128)
ave_line(const float *S, const float *nu, float *V, const int nfreq, const int nsaved, const int np_block, const int nout,
         const int halfwidth, const float dz, const float max_sigma2)
{
    const int warps_per_channel = (nout + 31) / 32;
    const int w = 4*blockIdx.x + (threadIdx.x >> 5);
    const int f = w / warps_per_channel;
    const int iout = 32 * (w % warps_per_channel) + (threadIdx.x & 31);
    if ((f >= nfreq) || (iout >= nout))
        return;

    // Per-warp offsets: one channel of each array.
    const int nin = nsaved + np_block;
    const long row = (long)blockIdx.y * nfreq + f;
    S += row * nin;
    nu += row * nin;
    V += row * nout;

    // S and nu start 'halfwidth' vbins earlier than V, so only the end of the window can be cut off.
    const int i = iout + halfwidth;
    const int j1 = min(i + halfwidth, nin - 1);
    float v = 0.0f;

    if (nu[i] > 0.0f) {
        float G0 = 0.0f, G1 = 0.0f, G2 = 0.0f, Y0 = 0.0f, Y1 = 0.0f, E = 0.0f;

        for (int j = i - halfwidth; j <= j1; j++) {
            const float z = (j - i) * dz;        // time since vbin i, times max_drift
            const float nuz = nu[j] * z;
            G0 += nu[j];
            G1 += nuz;
            G2 += nuz * z;
            Y0 += S[j];
            Y1 += S[j] * z;
            E += nu[j] * expf(fabsf(z));
        }

        // The determinant is zero, up to rounding, if vbin i is the only one with data.
        const float det = G0*G2 - G1*G1;

        if (det > 1.0e-5f * G0 * G2) {
            const float line = (G2*Y0 - G1*Y1) / det;
            const float lowest = Y0 / E;               // the lowest variance that max_drift allows
            const float sigma2 = 2.0f * G2 / det;      // squared relative error, for Gaussian noise

            // Since V has an error, the noise of the search's output, with weights 1/V, is not exactly what V predicts. For
            // short pulses the prediction is right without a factor, for long ones with 1 + 2*sigma2. This is halfway.
            if (sigma2 < max_sigma2)
                v = fmaxf(line, lowest) * expf(sigma2);
        }
    }

    V[iout] = positive_and_finite(v) ? v : 0.0f;
}


// -------------------------------------------------------------------------------------------------
//
// Step 3. The median of the positive values V over a range of channels, for every vbin in time. It is exactly one of the
// values (the lower of the two in the middle, if their number is even), or 0 if there are none.
//
// The range of group g is 'width' channels around the center of channels g*group, ..., (g+1)*group-1, minus those outside the band.
//
// Block = one group of one beam, and 8 consecutive vbins, one for each (threadIdx.x & 7). V is copied to shared memory. Then
// each median is found by bisection: positive floats order like their bits, so 31 steps give all bits. Each step counts the values
// that are not larger than a trial value. (The medians of the band are computed by mf_launch_median(), which has no
// limit on the number of channels, but is slower per value.)


static constexpr int max_local_channels = 1024;     // in one range. Limited by the size of shared memory


// The number of values cache[f], 0 <= f < n, for the thread's vbin, that are positive and whose bits are at most 'limit'. Called
// by the whole block. Both arrays are in shared memory.
__device__ __forceinline__ int block_count(const float (*cache)[8], const int n, const int limit, int (*work)[8])
{
    int count = 0;
    for (int f = threadIdx.x >> 3; f < n; f += 16) {
        const int bits = __float_as_int(cache[f][threadIdx.x & 7]);
        count += ((bits > 0) && (bits <= limit)) ? 1 : 0;
    }

    // Sum over the warp's lanes with the same vbin, then over warps.
    count += __shfl_xor_sync(0xffffffffu, count, 8);
    count += __shfl_xor_sync(0xffffffffu, count, 16);
    if ((threadIdx.x & 31) < 8)
        work[threadIdx.x >> 5][threadIdx.x & 7] = count;
    __syncthreads();

    count = 0;
    for (int w = 0; w < 4; w++)
        count += work[w][threadIdx.x & 7];
    __syncthreads();

    return count;
}


__global__ void __launch_bounds__(128)
ave_local_median(const float *V, float *median, const int nfreq, const int nout, const int group, const int width)
{
    __shared__ float cache[max_local_channels][8];
    __shared__ int work[4][8];

    const int i = 8*blockIdx.x + (threadIdx.x & 7), g = blockIdx.y, ib = blockIdx.z;
    const int f0 = g*group + group/2 - width/2;
    const int f1 = min(f0 + width, nfreq);
    const int f0c = max(f0, 0);
    const int n = f1 - f0c;            // at most max_local_channels, see the constructor

    // Per-thread offset. Now shape (n,), stride nout: the values of the thread's vbin.
    V += ((long)ib * nfreq + f0c) * nout + i;

    for (int f = threadIdx.x >> 3; f < n; f += 16)
        cache[f][threadIdx.x & 7] = (i < nout) ? V[(long)f * nout] : 0.0f;
    __syncthreads();

    int lo = 0, hi = 0x7f7fffff;              // the median's bits are in (lo, hi]
    const int npos = block_count(cache, n, hi, work);
    const int target = (npos + 1) / 2;        // the median is the smallest value such that this many values are <= it

    for (int step = 0; step < 31; step++) {
        const int mid = lo + (hi - lo) / 2;
        if (block_count(cache, n, mid, work) >= target)
            hi = mid;
        else
            lo = mid;
    }

    if ((threadIdx.x < 8) && (i < nout))
        median[((long)ib * (nfreq/group) + g) * nout + i] = (npos > 0) ? __int_as_float(hi) : 0.0f;
}


// -------------------------------------------------------------------------------------------------
//
// Step 4. Warp = one channel of one beam.


__global__ void __launch_bounds__(128)
ave_weights(const float *V, float *W, const float *local_median, const float *band_median, const float *spectral_factor,
            const int nfreq, const int nout, const int group, const float min_V_local, const float min_V_band)
{
    const int ib = blockIdx.y, f = 4*blockIdx.x + (threadIdx.x >> 5);
    if (f >= nfreq)
        return;

    // Per-warp offsets: one channel, or the medians for this channel.
    const long row = (long)ib * nfreq + f;
    V += row * nout;
    W += row * nout;
    local_median += ((long)ib * (nfreq/group) + f/group) * nout;
    band_median += (long)ib * nout;

    for (int i = threadIdx.x & 31; i < nout; i += 32) {
        const float v = V[i];
        const bool usable = (v > 0.0f) && (v >= min_V_local * local_median[i]) && (v >= min_V_band * band_median[i]);
        const float w = usable ? (spectral_factor[f] / v) : 0.0f;
        W[i] = positive_and_finite(w) ? w : 0.0f;
    }
}


// -------------------------------------------------------------------------------------------------
//
// Constructor


// Checks all arguments of the constructor, except the geometry. Returns dt_sample.
static double _checked_dt_sample(const string &class_name, double dt_sample, double max_drift, double max_sigma,
                                 double min_V_local, double min_V_band, double alpha, double prelude_timescale,
                                 pair<double,double> freq_range)
{
    // Written so that NaN fails.
    auto check = [&](const char *name, double x, bool ok, const char *what) {
        if (!(ok && isfinite(x))) {
            stringstream ss;
            ss << class_name << ": expected " << name << " to be " << what << ", got " << x;
            throw runtime_error(ss.str());
        }
    };
    check("dt_sample (the length of a time sample, in seconds)", dt_sample, dt_sample > 0.0, "positive and finite");
    check("max_drift", max_drift, max_drift > 0.0, "positive and finite");
    check("max_sigma", max_sigma, max_sigma > 0.0, "positive and finite");
    check("min_V_local", min_V_local, (min_V_local >= 0.0) && (min_V_local < 1.0), "in [0,1)");
    check("min_V_band", min_V_band, (min_V_band >= 0.0) && (min_V_band < 1.0), "in [0,1)");
    check("alpha", alpha, true, "finite");
    check("prelude_timescale", prelude_timescale, prelude_timescale >= 0.0, ">= 0 and finite");

    if (!((0.0 < freq_range.first) && (freq_range.first < freq_range.second) && isfinite(freq_range.second))) {
        stringstream ss;
        ss << class_name << ": expected freq_range=(lo, hi) with 0 < lo < hi, got (" << freq_range.first << ", " << freq_range.second << ")";
        throw runtime_error(ss.str());
    }
    return dt_sample;
}


// The window of the line is so short that the noise can change by at most a fraction 0.4 between its center and
// its ends. (On this scale, a straight line is a good description.)
static long _line_halfwidth(double dt_sample, double max_drift)
{
    return long(rint(min(0.4 / (max_drift * 32.0 * dt_sample), 1.0e9)));
}


static long _nfreq_local(long nfreq, pair<double,double> freq_range)
{
    const double channel_MHz = (freq_range.second - freq_range.first) / nfreq;
    const double n = rint(AspirationalVarianceEstimator::local_MHz / channel_MHz);
    return long(min(max(n, double(AspirationalVarianceEstimator::nfreq_per_group)), 2.0 * nfreq));    // (2*nfreq: all channels)
}


AspirationalVarianceEstimator::AspirationalVarianceEstimator(
    long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_, long nt_postpadding_, double dt_sample_,
    long nt_lookback_, double max_drift_, double max_sigma_, double min_V_local_, double min_V_band_, double alpha_,
    double prelude_timescale_, pair<double,double> freq_range_) :
    GpuTransform("AspirationalVarianceEstimator", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_),
    dt_sample(_checked_dt_sample(class_name, dt_sample_, max_drift_, max_sigma_, min_V_local_, min_V_band_, alpha_,
                                 prelude_timescale_, freq_range_)),
    nt_lookback(nt_lookback_),
    max_drift(max_drift_),
    max_sigma(max_sigma_),
    min_V_local(min_V_local_),
    min_V_band(min_V_band_),
    alpha(alpha_),
    prelude_timescale(prelude_timescale_),
    freq_range(freq_range_),
    line_halfwidth(_line_halfwidth(dt_sample_, max_drift_)),
    nfreq_local(_nfreq_local(nfreq_, freq_range_)),
    nvbin_saved(nt_lookback_/32 + line_halfwidth),
    nvbin_out((nt_lookback_ + nt_padded)/32)
{
    stringstream ss;
    ss << class_name << ": ";

    if (nfreq % nfreq_per_group) {
        ss << "expected nfreq to be a multiple of " << nfreq_per_group << ", got nfreq=" << nfreq;
        throw runtime_error(ss.str());
    }
    if (min(nfreq_local, nfreq) > max_local_channels) {
        ss << "the channels are too narrow: a range of " << local_MHz << " MHz can have at most " << max_local_channels << " channels, got nfreq="
           << nfreq << " and freq_range=(" << freq_range.first << ", " << freq_range.second << ")";
        throw runtime_error(ss.str());
    }
    if ((nt_lookback < 0) || (nt_lookback % 32)) {
        ss << "expected nt_lookback to be a multiple of 32 and >= 0, got nt_lookback=" << nt_lookback;
        throw runtime_error(ss.str());
    }
    if (line_halfwidth < 1) {
        ss << "max_drift=" << max_drift << " per second is too large for dt_sample=" << dt_sample << " seconds: the noise would change"
           << " too much within a few times 32 samples";
        throw runtime_error(ss.str());
    }
    if (32 * nvbin_saved > nt_unpadded) {
        ss << "the unpadded block is too short: the variance at a sample depends on the data within " << (32 * line_halfwidth)
           << " samples (0.4/max_drift), and V starts nt_lookback samples before the block. So expected nt_lookback + "
           << (32 * line_halfwidth) << " <= nt_unpadded, got nt_lookback=" << nt_lookback << ", max_drift=" << max_drift
           << ", nt_unpadded=" << nt_unpadded;
        throw runtime_error(ss.str());
    }

    // Channel 0 has the highest frequency.
    const double lo = freq_range.first, hi = freq_range.second;
    Array<float> factor({nfreq}, af_uhost);
    for (long f = 0; f < nfreq; f++) {
        const double freq = hi - (f + 0.5) * (hi - lo) / nfreq;
        factor.data[f] = float(pow(freq / sqrt(lo * hi), alpha));
    }
    _spectral_factor = factor.to_gpu();
}


// -------------------------------------------------------------------------------------------------
//
// Arrays and launch


void AspirationalVarianceEstimator::declare_arrays(PipelineContext &ctx)
{
    pa_saved_S = add_pstate<float> (ctx, "saved_S", {nbeams, nfreq, nvbin_saved});
    pa_saved_nu = add_pstate<float> (ctx, "saved_nu", {nbeams, nfreq, nvbin_saved});

    pa_V = create_global<float> (ctx, "V", {nbeams, nfreq, nvbin_out});
    pa_W = create_global<float> (ctx, "W", {nbeams, nfreq, nvbin_out});

    pa_S = add_scratch<float> (ctx, "S", {nbeams, nfreq, nvbin_saved + nt_padded/32});
    pa_nu = add_scratch<float> (ctx, "nu", {nbeams, nfreq, nvbin_saved + nt_padded/32});
    pa_local_median = add_scratch<float> (ctx, "local_median", {nbeams, nfreq/nfreq_per_group, nvbin_out});
    pa_band_median = add_scratch<float> (ctx, "band_median", {nbeams, 1, nvbin_out});
}


void AspirationalVarianceEstimator::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
                                                   cudaStream_t stream) const
{
    float *S = ctx[pa_S].data, *nu = ctx[pa_nu].data;
    float *V = ctx[pa_V].data, *W = ctx[pa_W].data;
    float *local_median = ctx[pa_local_median].data, *band_median = ctx[pa_band_median].data;

    const int B = nbeams, F = nfreq, G = nfreq_per_group;
    const int nsaved = nvbin_saved, nout = nvbin_out, np_block = nt_padded/32;
    const dim3 grid((F + 3) / 4, B);
    const int warps_per_channel = (nout + 31) / 32;       // in ave_line

    ave_powers<<< grid, 128, 0, stream >>>
        (intensity.data, rfi_mask.data, S, nu, ctx[pa_saved_S].data, ctx[pa_saved_nu].data, F, nfreq_rfi, nt_unpadded/32, np_block, nsaved);
    CUDA_PEEK("ave_powers");

    ave_line<<< dim3((F * warps_per_channel + 3) / 4, B), 128, 0, stream >>>
        (S, nu, V, F, nsaved, np_block, nout, line_halfwidth, float(max_drift * 32.0 * dt_sample), float(max_sigma * max_sigma));
    CUDA_PEEK("ave_line");

    ave_local_median<<< dim3((nout + 7) / 8, F/G, B), 128, 0, stream >>> (V, local_median, F, nout, G, nfreq_local);
    CUDA_PEEK("ave_local_median");

    // This function computes one median per beam. Here, the vbins of one beam take the place of its beams.
    for (long b = 0; b < nbeams; b++)
        mf_launch_median(V + b * nfreq * nout, 1, nout, nout, nfreq, band_median + b * nout, stream);

    ave_weights<<< grid, 128, 0, stream >>>
        (V, W, local_median, band_median, _spectral_factor.data, F, nout, G, float(min_V_local), float(min_V_band));
    CUDA_PEEK("ave_weights");
}


// -------------------------------------------------------------------------------------------------
//
// Timing


void AspirationalVarianceEstimator::time_selected()
{
    const long F = 16384, C = 1024, U = 4096, P = 1024, T = U + P;

    AspirationalVarianceEstimator t(1, F, C, U, P, 0.98304e-3, 512, 0.5, 0.15, 0.1, 3.0e-4, -1.0, 60.0, {400.0,800.0});
    PipelineContext ctx(t);
    ctx.allocate();

    Array<float> intensity({1,F,T}, af_gpu);
    {
        Array<float> h({1,F,T}, af_uhost);
        h.randomize();   // uniform in [-1,1]
        intensity.fill(h);
    }

    // Every sample is good, so that no kernel can skip any work.
    Array<uint> rfi_mask({1,C,T/32}, af_gpu);
    CUDA_CALL(cudaMemset(rfi_mask.data, 0xff, 4 * rfi_mask.size));

    KernelTimer kt(200, 1);
    while (kt.next())
        t.launch(intensity, rfi_mask, ctx, kt.stream);

    cout << "\nAspirationalVarianceEstimator: (nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_lookback) = ("
         << F << ", " << C << ", " << U << ", " << P << ", " << t.nt_lookback << "), 1 beam\n"
         << "    " << (1.0e3 * kt.dt) << " ms per launch" << endl;
}


}}  // namespace pirate::chimefrb
