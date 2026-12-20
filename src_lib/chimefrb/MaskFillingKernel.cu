#include "../../include/pirate/chimefrb/MaskFillingKernel.hpp"

#include <cmath>
#include <vector>
#include <sstream>
#include <iostream>
#include <type_traits>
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


// -------------------------------------------------------------------------------------------------
//
// The kernel: one warp per frequency channel. The block is (32, W), and warp threadIdx.y of
// block blockIdx.x owns channel blockIdx.x * W + threadIdx.y.
//
// The state makes the 32-sample blocks within a channel sequential, so the only parallelism in
// time is the 32 samples of one block, one per lane. This is enough: a beam has
// 16384 channels, which is more than the number of warps that fit on an L40S, and the kernel is
// limited by memory bandwidth.
//
// Each iteration of the main loop processes 128 samples (4 blocks), for two reasons: it gives
// 8 loads in flight per warp, and one Philox call makes 4 random words. This is where the rule
// that nt and t0 are multiples of 128 comes from.
//
// The state update is computed redundantly by all 32 lanes. The lanes must agree exactly, since
// only lane 0 writes the state back, and the result must not depend on how the data are split
// into launches. This works because every quantity in the update is a function of values that
// are bitwise equal on all lanes, starting with the output of warp_sum().


// The sum of x over the warp, bitwise equal on all lanes.
//
// The two partners in a shuffle compute (x + y) and (y + x), which are equal. The intrinsic
// __fadd_rn() is needed, since the compiler never fuses it with a multiplication in the caller.
// A fused multiply-add would give one lane fma(a,b,y) and its partner fma(c,d,x), which are not.
__device__ __forceinline__ float warp_sum(float x)
{
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, d));
    return x;
}


// The counter-based random number generator Philox4x32-10 (Salmon et al, SC11). Must be kept
// in sync with philox4x32_10() in pirate_frb/chimefrb/ReferenceMaskFillingKernel.py.
__device__ __forceinline__ uint4 philox4x32_10(uint4 c, uint2 k)
{
    #pragma unroll
    for (int i = 0; i < 10; i++) {
        const uint64_t p0 = uint64_t(0xD2511F53U) * c.x;
        const uint64_t p1 = uint64_t(0xCD9E8D57U) * c.z;
        c = make_uint4(uint(p1 >> 32) ^ c.y ^ k.x, uint(p1), uint(p0 >> 32) ^ c.w ^ k.y, uint(p0));
        k.x += 0x9E3779B9U;
        k.y += 0xBB67AE85U;
    }
    return c;
}


__global__ void __launch_bounds__(1024)
mask_filling_kernel(float *out, float *state, const float *intensity, const float *weights,
                    long nfreq, long nt, long o_fstride, long i_fstride, long w_fstride,
                    float var_weight, float w_clamp, float w_cutoff,
                    uint2 key, uint beam_id, uint64_t t0)
{
    // The whole warp returns together, so that every shuffle below has all 32 lanes.
    const long f = long(blockIdx.x) * blockDim.y + threadIdx.y;

    if (f >= nfreq)
        return;

    // Apply per-warp (= per-channel) pointer offsets.
    //   out, intensity, weights:  shape (nfreq, nt), strides (fstride, 1) -> shape (nt,), contiguous
    //   state:  shape (3, nfreq), contiguous -> shape (3,), stride nfreq
    out += f * o_fstride;
    intensity += f * i_fstride;
    weights += f * w_fstride;
    state += f;

    const int lane = threadIdx.x;

    float V = state[0];
    float D = state[nfreq];
    float W = state[2*nfreq];

    for (long t = 0; t < nt; t += 128) {
        float I[4], w[4];

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            I[j] = intensity[t + 32*j + lane];
            w[j] = weights[t + 32*j + lane];
        }

        // This lane processes absolute time samples 128*q + 32*j + lane, with 0 <= j < 4. The
        // Philox counter is 64 bits of time (32*q + lane), 32 bits of frequency, and 32 bits of
        // beam, and 'j' selects one of the four random words. Must be kept in sync with
        // fill_uniform() in pirate_frb/chimefrb/ReferenceMaskFillingKernel.py.

        const uint64_t c = ((t0 + t) >> 2) + lane;
        const uint4 r4 = philox4x32_10(make_uint4(uint(c), uint(c >> 32), uint(f), beam_id), key);
        const uint r[4] = { r4.x, r4.y, r4.z, r4.w };

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            // Select, instead of multiplying by zero, so that a NaN or inf under the mask is
            // ignored. Both comparisons (here and below) are false if the weight is NaN.
            const bool positive = (w[j] > 0.0f);
            const float Sw = warp_sum(positive ? w[j] : 0.0f);
            const float Sv = warp_sum(positive ? (w[j] * I[j] * I[j]) : 0.0f);

            const float wbar = Sw * (1.0f / 32.0f);
            const float a = D - var_weight * D;
            const float b = var_weight * wbar;

            D = a + b;

            // If b=0, then D can be zero, in a channel that has never been unmasked.
            if (b > 0.0f)
                V = (a*V + b*(Sv/Sw)) / D;

            W = fminf(fmaxf(wbar, W - w_clamp), W + w_clamp);

            // The output uses the updated V and W. The factor 2^(-31) converts an int32 to the
            // range [-1,1].
            const float u = float(int(r[j])) * 4.656612873077392578125e-10f;
            const float x = (w[j] > w_cutoff) ? I[j] : (sqrtf(3.0f * V) * u);

            out[t + 32*j + lane] = W * x;
        }
    }

    if (lane == 0) {
        state[0] = V;
        state[nfreq] = D;
        state[2*nfreq] = W;
    }
}


// -------------------------------------------------------------------------------------------------
//
// The kernel for launch_masked(). It is organized in the same way as mask_filling_kernel(), see
// above. One word of the RFI mask is exactly one 32-sample block: its bit L is the sample of lane
// L, and all lanes read the same word, so the number of good samples in the block is a popcount.


__global__ void __launch_bounds__(1024)
mask_filling_masked_kernel(float *out, float *state, const float *intensity, const uint *rfi_mask,
                           long nfreq, long nt, long r, long o_fstride, long i_fstride, long m_fstride,
                           float var_weight, float w_clamp, uint2 key, uint beam_id, uint64_t t0)
{
    // The whole warp returns together, so that every shuffle below has all 32 lanes.
    const long f = long(blockIdx.x) * blockDim.y + threadIdx.y;

    if (f >= nfreq)
        return;

    // Apply per-warp (= per-channel) pointer offsets.
    //   out, intensity:  shape (nfreq, nt), strides (fstride, 1) -> shape (nt,), contiguous
    //   rfi_mask:  shape (nfreq/r, nt/32), strides (m_fstride, 1) -> shape (nt/32,), contiguous
    //   state:  shape (3, nfreq), contiguous -> shape (3,), stride nfreq
    out += f * o_fstride;
    intensity += f * i_fstride;
    rfi_mask += (f/r) * m_fstride;
    state += f;

    const int lane = threadIdx.x;

    float V = state[0];
    float D = state[nfreq];
    float W = state[2*nfreq];

    for (long t = 0; t < nt; t += 128) {
        uint m[4];       // mask words, the same on all lanes
        bool good[4];
        float I[4];

        #pragma unroll
        for (int j = 0; j < 4; j++)
            m[j] = rfi_mask[(t >> 5) + j];

        // The intensity of a masked sample is not read. This saves memory bandwidth, and the
        // intensity can be NaN.
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            good[j] = (m[j] >> lane) & 1U;
            I[j] = good[j] ? intensity[t + 32*j + lane] : 0.0f;
        }

        // This lane processes absolute time samples 128*q + 32*j + lane, with 0 <= j < 4. The
        // Philox counter is 64 bits of time (32*q + lane), 32 bits of frequency, and 32 bits of
        // beam, and 'j' selects one of the four random words. Must be kept in sync with
        // fill_uniform() in pirate_frb/chimefrb/ReferenceMaskFillingKernel.py.

        const uint64_t c = ((t0 + t) >> 2) + lane;
        const uint4 r4 = philox4x32_10(make_uint4(uint(c), uint(c >> 32), uint(f), beam_id), key);
        const uint rnd[4] = { r4.x, r4.y, r4.z, r4.w };

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const float ngood = float(__popc(m[j]));
            const float Sv = warp_sum(I[j] * I[j]);      // sum over good samples

            const float wbar = ngood * (1.0f / 32.0f);
            const float a = D - var_weight * D;
            const float b = var_weight * wbar;

            D = a + b;

            // If b=0, then D can be zero, in a channel that has never been unmasked.
            if (b > 0.0f)
                V = (a*V + b*(Sv/ngood)) / D;

            W = fminf(fmaxf(wbar, W - w_clamp), W + w_clamp);

            // The output uses the updated V and W. The factor 2^(-31) converts an int32 to the
            // range [-1,1].
            const float u = float(int(rnd[j])) * 4.656612873077392578125e-10f;
            const float x = good[j] ? I[j] : (sqrtf(3.0f * V) * u);

            out[t + 32*j + lane] = W * x;
        }
    }

    if (lane == 0) {
        state[0] = V;
        state[nfreq] = D;
        state[2*nfreq] = W;
    }
}


// -------------------------------------------------------------------------------------------------
//
// Constructor


// Validates all constructor arguments except 'seed' (any value is valid), and returns nfreq.
static long _checked_nfreq(long nfreq, long nt, double var_weight, double w_clamp,
                           double w_cutoff, long warps_per_block)
{
    stringstream ss;

    if ((nfreq < 1) || (nt < 1))
        ss << "expected positive (nfreq, nt), got (" << nfreq << ", " << nt << ")";

    else if ((nt % 128) != 0)
        ss << "nt (" << nt << ") must be a multiple of 128 (the number of samples that the kernel"
           << " processes at a time)";

    // The tests below are written so that NaN fails.
    else if (!((var_weight > 0.0) && (var_weight < 0.2)))
        ss << "var_weight (" << var_weight << ") must be > 0 and < 0.2. A value this large means that"
           << " the variance timescale is too short, compared to the time sample";

    else if (!((w_clamp > 0.0) && isfinite(w_clamp)))
        ss << "w_clamp (" << w_clamp << ") must be positive and finite";

    else if (!((w_cutoff >= 0.0) && isfinite(w_cutoff)))
        ss << "w_cutoff (" << w_cutoff << ") must be >= 0 and finite";

    else if ((warps_per_block != 4) && (warps_per_block != 8)
             && (warps_per_block != 16) && (warps_per_block != 32))
        ss << "warps_per_block=" << warps_per_block << " is not supported (expected 4, 8, 16 or 32)";

    else
        return nfreq;

    throw runtime_error("GpuMaskFillingKernel: " + ss.str());
}


GpuMaskFillingKernel::GpuMaskFillingKernel(long nfreq_, long nt_, double var_weight_, double w_clamp_,
                                           double w_cutoff_, uint64_t seed_, long warps_per_block_) :
    nfreq(_checked_nfreq(nfreq_, nt_, var_weight_, w_clamp_, w_cutoff_, warps_per_block_)),
    nt(nt_),
    var_weight(var_weight_),
    w_clamp(w_clamp_),
    w_cutoff(w_cutoff_),
    seed(seed_),
    warps_per_block(warps_per_block_)
{ }


// -------------------------------------------------------------------------------------------------
//
// launch()


// Checks one of the arrays with a time axis, which should have shape (nrows, ncols).
template<typename T>
static void _check_array(const Array<T> &arr, const char *name, long nrows, long ncols)
{
    stringstream ss;

    if ((arr.ndim != 2) || (arr.shape[0] != nrows) || (arr.shape[1] != ncols))
        ss << name << ": expected shape (" << nrows << ", " << ncols << "), got " << arr.shape_str();

    else if (arr.strides[1] != 1)
        ss << name << ": expected a contiguous time axis (stride 1), got stride " << arr.strides[1];

    // ksgpu::Array refuses an overlapping array when it is constructed, so a caller is unlikely
    // to get here.
    else if (arr.strides[0] < ncols)
        ss << name << ": frequency stride " << arr.strides[0] << " is smaller than the row length "
           << ncols << ", so its rows overlap";

    else if (!arr.on_gpu())
        ss << name << ": expected an array in GPU memory";

    else
        return;

    throw runtime_error("GpuMaskFillingKernel: " + ss.str());
}


void GpuMaskFillingKernel::launch(Array<float> &out, Array<float> &state,
                                  const Array<float> &intensity, const Array<float> &weights,
                                  long beam_id, long t0, cudaStream_t stream) const
{
    _check_array(out, "out", nfreq, nt);
    _check_array(intensity, "intensity", nfreq, nt);
    _check_array(weights, "weights", nfreq, nt);

    xassert_shape_eq(state, ({3, nfreq}));
    xassert(state.is_fully_contiguous());
    xassert(state.on_gpu());

    xassert_ge(beam_id, 0);
    xassert_lt(beam_id, 1L << 32);
    xassert_ge(t0, 0);
    xassert_divisible(t0, 128);

    // Running in place is allowed, since each lane only writes samples that it has read. It is
    // the only overlap which is allowed.
    if (out.data == intensity.data)
        xassert_eq(out.strides[0], intensity.strides[0]);

    xassert(out.data != weights.data);
    xassert(out.data != state.data);
    xassert(state.data != intensity.data);
    xassert(state.data != weights.data);

    const long nblocks = (nfreq + warps_per_block - 1) / warps_per_block;
    const dim3 nthreads(32, warps_per_block);
    const uint2 key = make_uint2(uint(seed), uint(seed >> 32));

    xassert_lt(nblocks, 1L << 31);

    mask_filling_kernel <<< nblocks, nthreads, 0, stream >>>
        (out.data, state.data, intensity.data, weights.data,
         nfreq, nt, out.strides[0], intensity.strides[0], weights.strides[0],
         float(var_weight), float(w_clamp), float(w_cutoff),
         key, uint(beam_id), uint64_t(t0));

    CUDA_PEEK("mask_filling_kernel");
}


// INTERIM
void GpuMaskFillingKernel::launch_masked(Array<float> &out, Array<float> &state,
                                         const Array<float> &intensity, const Array<uint> &rfi_mask,
                                         long beam_id, long t0, cudaStream_t stream) const
{
    if ((rfi_mask.ndim != 2) || (rfi_mask.shape[0] < 1) || (nfreq % rfi_mask.shape[0])) {
        stringstream ss;
        ss << "GpuMaskFillingKernel: rfi_mask: expected shape (nfreq_rfi, " << (nt/32)
           << "), where nfreq_rfi divides nfreq=" << nfreq << ", got " << rfi_mask.shape_str();
        throw runtime_error(ss.str());
    }

    const long nfreq_rfi = rfi_mask.shape[0];

    _check_array(out, "out", nfreq, nt);
    _check_array(intensity, "intensity", nfreq, nt);
    _check_array(rfi_mask, "rfi_mask", nfreq_rfi, nt/32);

    xassert_shape_eq(state, ({3, nfreq}));
    xassert(state.is_fully_contiguous());
    xassert(state.on_gpu());

    xassert_ge(beam_id, 0);
    xassert_lt(beam_id, 1L << 32);
    xassert_ge(t0, 0);
    xassert_divisible(t0, 128);

    // Running in place is allowed, since each lane only writes samples that it has read, or will
    // not read. It is the only overlap which is allowed.
    if (out.data == intensity.data)
        xassert_eq(out.strides[0], intensity.strides[0]);

    const void *mask_data = rfi_mask.data;
    xassert(out.data != mask_data);
    xassert(out.data != state.data);
    xassert(state.data != intensity.data);
    xassert(state.data != mask_data);

    const long nblocks = (nfreq + warps_per_block - 1) / warps_per_block;
    const dim3 nthreads(32, warps_per_block);
    const uint2 key = make_uint2(uint(seed), uint(seed >> 32));

    xassert_lt(nblocks, 1L << 31);

    mask_filling_masked_kernel <<< nblocks, nthreads, 0, stream >>>
        (out.data, state.data, intensity.data, rfi_mask.data,
         nfreq, nt, nfreq / nfreq_rfi, out.strides[0], intensity.strides[0], rfi_mask.strides[0],
         float(var_weight), float(w_clamp), key, uint(beam_id), uint64_t(t0));

    CUDA_PEEK("mask_filling_masked_kernel");
}


// -------------------------------------------------------------------------------------------------
//
// time_selected()


// One timed case. 'what' labels the row. The last argument is either float32 weights, to time
// launch(), or a bit-packed RFI mask, to time launch_masked().
template<typename T>
static void _time_one(const string &what, long warps_per_block, Array<float> &out, Array<float> &state,
                      const Array<float> &intensity, const Array<T> &mask)
{
    constexpr bool masked = is_same_v<T, uint>;
    const int niter_timing = 20;
    const long nfreq = intensity.shape[0];
    const long nt = intensity.shape[1];
    const double nbytes = 4.0 * (intensity.size + out.size + mask.size);

    // The production parameters, rounded. They do not affect the timing.
    GpuMaskFillingKernel k(nfreq, nt, /*var_weight=*/0.01, /*w_clamp=*/1.0e-4, /*w_cutoff=*/0.5,
                           /*seed=*/137, warps_per_block);

    KernelTimer kt(niter_timing, 1);
    double dt = 0.0;
    long t0 = 0;

    while (kt.next()) {
        if constexpr (masked)
            k.launch_masked(out, state, intensity, mask, /*beam_id=*/0, t0, kt.stream);
        else
            k.launch(out, state, intensity, mask, /*beam_id=*/0, t0, kt.stream);

        t0 += nt;
        if (kt.warmed_up)
            dt = kt.dt;
    }

    cout << "    " << (masked ? "launch_masked(), " : "launch(), ") << what << ":  dt = " << (dt * 1.0e3) << " ms"
         << ",  bandwidth = " << (nbytes / dt / 1.0e9) << " GB/s" << endl;
}


void GpuMaskFillingKernel::time_selected()
{
    // The production geometry: one beam, and one 4096-sample block of the RFI chain. The arrays
    // are much larger than the L40S's 96 MB L2, so the bandwidths are for DRAM.
    const long nfreq = 16384;
    const long nfreq_rfi = 1024;
    const long nt = 4096;

    cout << "\nGpuMaskFillingKernel::time_selected()\n"
         << "    (nfreq, nt) = (" << nfreq << ", " << nt << "), half of the samples masked" << endl;

    Array<float> intensity({nfreq, nt}, af_gpu);
    Array<float> weights({nfreq, nt}, af_gpu);
    Array<uint> rfi_mask({nfreq_rfi, nt/32}, af_gpu);
    Array<float> out({nfreq, nt}, af_gpu | af_zero);
    Array<float> state({3, nfreq}, af_gpu | af_zero);
    {
        Array<float> host({nfreq, nt}, af_uhost);
        host.randomize();       // uniform on [-1,1]
        intensity.fill(host);

        for (long i = 0; i < nfreq*nt; i++)
            host.data[i] = (host.data[i] > 0.0f) ? 1.0f : 0.0f;
        weights.fill(host);

        Array<uint> host_mask({nfreq_rfi, nt/32}, af_uhost);
        host_mask.randomize();  // random bits
        rfi_mask.fill(host_mask);
    }

    for (long W: vector<long> { 4, 8, 16, 32 })
        _time_one("warps_per_block = " + to_string(W), W, out, state, intensity, weights);
    for (long W: vector<long> { 4, 8, 16, 32 })
        _time_one("warps_per_block = " + to_string(W), W, out, state, intensity, rfi_mask);

    _time_one("in place, warps_per_block = 32", 32, intensity, state, intensity, weights);
    _time_one("in place, warps_per_block = 32", 32, intensity, state, intensity, rfi_mask);

    // A column window of a wider block, at an offset where the rows are aligned to cache lines,
    // and at an offset where they are not. (The weights are all zero, which makes no difference.)
    {
        const long block_nt = nt + 128;
        Array<float> i2({nfreq, block_nt}, af_gpu | af_zero);
        Array<float> w2({nfreq, block_nt}, af_gpu | af_zero);
        Array<float> o2({nfreq, block_nt}, af_gpu | af_zero);

        for (long off: { 0L, 1L }) {
            Array<float> o2_slice = o2.slice(1, off, off + nt);
            stringstream ss;
            ss << "column window of a (" << nfreq << ", " << block_nt << ") block, offset " << off
               << (off ? " (accesses straddle cache lines)" : " (aligned)");
            _time_one(ss.str(), 32, o2_slice, state, i2.slice(1, off, off + nt), w2.slice(1, off, off + nt));
            _time_one(ss.str(), 32, o2_slice, state, i2.slice(1, off, off + nt), rfi_mask);
        }
    }

    // For comparison: the memory bandwidth, from a device-to-device copy.
    {
        const int niter_timing = 20;
        const long nbytes = 4 * nfreq * nt;

        KernelTimer kt(niter_timing, 1);
        double dt = 0.0;

        while (kt.next()) {
            CUDA_CALL(cudaMemcpyAsync(out.data, intensity.data, nbytes, cudaMemcpyDeviceToDevice, kt.stream));
            if (kt.warmed_up)
                dt = kt.dt;
        }

        cout << "    cudaMemcpy() on the GPU, for comparison:  dt = " << (dt * 1.0e3) << " ms"
             << ",  bandwidth = " << (2.0 * nbytes / dt / 1.0e9) << " GB/s" << endl;
    }
}


}}  // namespace pirate::chimefrb
