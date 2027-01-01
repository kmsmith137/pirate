#include "../../include/pirate/chimefrb/BonsaiMaskFillingKernel.hpp"
#include "../../include/pirate/chimefrb/bonsai_device.hpp"
#include "../../include/pirate/vibe_coded/device_inlines.hpp"

#include <cmath>
#include <vector>
#include <sstream>
#include <iostream>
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

using namespace vibe_coded;


// -------------------------------------------------------------------------------------------------
//
// The kernel: one warp per frequency channel. The block is (32, W), and warp threadIdx.y of
// block blockIdx.x owns channel blockIdx.x * W + threadIdx.y.
//
// The state makes the vbins (32 samples in time) within a channel sequential, so the only parallelism in
// time is the 32 samples of one vbin, one per lane. This is enough: a beam has 16384 channels,
// which is more than the number of warps that fit on an L40S, and the kernel is limited by memory
// bandwidth.
//
// One word of the RFI mask is exactly one vbin: its bit L is the sample of lane L, and
// all lanes read the same word, so the number of good samples in the vbin is a popcount.
//
// Each iteration of the main loop processes 128 samples (4 vbins), for two reasons: it gives
// 8 loads in flight per warp, and one Philox call makes 4 random words. This is where the rule
// that nt and t0 are multiples of 128 comes from.
//
// The state update is computed redundantly by all 32 lanes. The lanes must agree exactly, since
// only lane 0 writes the state back, and the result must not depend on how the data are split
// into launches. This works because every quantity in the update is a function of values that
// are bitwise equal on all lanes, starting with the output of warp_sum(). (The update is in
// bonsai_device.hpp, warp_sum() and the random number generator are in vibe_coded/device_inlines.hpp.)
//
// The optional outputs Vout, Wout (null pointers if not wanted) get V and W after every vbin. Lane
// (s % 32) keeps the values of vbin s, and the warp stores 32 vbins at once.


__global__ void __launch_bounds__(1024)
mask_filling_kernel(float *out, float *state, const float *intensity, const uint *rfi_mask,
                    long nfreq, long nt, long r, long o_fstride, long i_fstride, long m_fstride,
                    float var_weight, float w_clamp, uint2 key, uint beam_id, uint64_t t0,
                    float *Vout, float *Wout, long nout)
{
    // The whole warp returns together, so that every shuffle below has all 32 lanes.
    const long f = long(blockIdx.x) * blockDim.y + threadIdx.y;

    if (f >= nfreq)
        return;

    // Apply per-warp (= per-channel) pointer offsets.
    //   out, intensity:  shape (nfreq, nt), strides (fstride, 1) -> shape (nt,), contiguous
    //   rfi_mask:  shape (nfreq/r, nt/32), strides (m_fstride, 1) -> shape (nt/32,), contiguous
    //   state:  shape (3, nfreq), contiguous -> shape (3,), stride nfreq
    //   Vout, Wout:  shape (nfreq, nout), contiguous -> shape (nout,), contiguous
    out += f * o_fstride;
    intensity += f * i_fstride;
    rfi_mask += (f/r) * m_fstride;
    state += f;
    if (Vout) {
        Vout += f * nout;
        Wout += f * nout;
    }

    const int lane = threadIdx.x;

    float V = state[0];
    float D = state[nfreq];
    float W = state[2*nfreq];
    float vk = 0.0f, wk = 0.0f;     // V and W after this lane's vbin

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
        // fill_uniform() in pirate_frb/vibe_coded/reference_inlines.py.

        const uint64_t c = ((t0 + t) >> 2) + lane;
        const uint4 r4 = philox4x32_10(make_uint4(uint(c), uint(c >> 32), uint(f), beam_id), key);
        const uint rnd[4] = { r4.x, r4.y, r4.z, r4.w };

        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const float ngood = float(__popc(m[j]));
            const float Sv = warp_sum(I[j] * I[j]);      // sum over good samples
            bonsai_update(V, D, W, ngood, Sv, var_weight, w_clamp);

            // The output uses the updated V and W.
            const float u = uniform_from_word(rnd[j]);
            const float x = good[j] ? I[j] : (sqrtf(3.0f * V) * u);

            out[t + 32*j + lane] = W * x;

            if ((((t >> 5) + j) & 31) == lane) {
                vk = V;
                wk = W;
            }
        }

        // Store if the last of these 4 vbins is lane 31's. Then 's0' is lane 0's.
        const long s0 = (t >> 5) - 28;
        if (Vout && ((s0 & 31) == 0)) {
            Vout[s0 + lane] = vk;
            Wout[s0 + lane] = wk;
        }
    }

    // What is left of Vout and Wout: the vbins since the last store, then the final values.
    if (Vout) {
        const long ns = nt >> 5;
        for (long s = (ns & ~31L) + lane; s < nout; s += 32) {
            Vout[s] = (s < ns) ? vk : V;
            Wout[s] = (s < ns) ? wk : W;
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
static long _checked_nfreq(long nfreq, long nfreq_coarse, long nt, double var_weight, double w_clamp,
                           long warps_per_block)
{
    stringstream ss;

    if ((nfreq < 1) || (nfreq_coarse < 1) || (nt < 1))
        ss << "expected positive (nfreq, nfreq_coarse, nt), got (" << nfreq << ", " << nfreq_coarse << ", " << nt << ")";

    else if ((nfreq % nfreq_coarse) != 0)
        ss << "nfreq (" << nfreq << ") must be a multiple of nfreq_coarse (" << nfreq_coarse << "), the number"
           << " of channels of the RFI mask";

    else if ((nt % 128) != 0)
        ss << "nt (" << nt << ") must be a multiple of 128 (the number of samples that the kernel"
           << " processes at a time)";

    // The tests below are written so that NaN fails.
    else if (!((var_weight > 0.0) && (var_weight < 0.2)))
        ss << "var_weight (" << var_weight << ") must be > 0 and < 0.2. A value this large means that"
           << " the variance timescale is too short, compared to the time sample";

    else if (!((w_clamp > 0.0) && isfinite(w_clamp)))
        ss << "w_clamp (" << w_clamp << ") must be positive and finite";

    else if ((warps_per_block != 4) && (warps_per_block != 8)
             && (warps_per_block != 16) && (warps_per_block != 32))
        ss << "warps_per_block=" << warps_per_block << " is not supported (expected 4, 8, 16 or 32)";

    else
        return nfreq;

    throw runtime_error("BonsaiMaskFillingKernel: " + ss.str());
}


BonsaiMaskFillingKernel::BonsaiMaskFillingKernel(long nfreq_, long nfreq_coarse_, long nt_, double var_weight_,
                                                 double w_clamp_, uint64_t seed_, long warps_per_block_) :
    nfreq(_checked_nfreq(nfreq_, nfreq_coarse_, nt_, var_weight_, w_clamp_, warps_per_block_)),
    nfreq_coarse(nfreq_coarse_),
    nt(nt_),
    var_weight(var_weight_),
    w_clamp(w_clamp_),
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

    throw runtime_error("BonsaiMaskFillingKernel: " + ss.str());
}


void BonsaiMaskFillingKernel::launch(Array<float> &out, Array<float> &state,
                                     const Array<float> &intensity, const Array<uint> &rfi_mask,
                                     long beam_id, long t0, cudaStream_t stream,
                                     const Array<float> &V, const Array<float> &W) const
{
    _check_array(out, "out", nfreq, nt);
    _check_array(intensity, "intensity", nfreq, nt);
    _check_array(rfi_mask, "rfi_mask", nfreq_coarse, nt/32);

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

    const long nout = (V.size > 0) ? V.shape[V.ndim-1] : 0;
    if ((V.size > 0) || (W.size > 0)) {
        xassert_shape_eq(V, ({nfreq, nout}));
        xassert_shape_eq(W, ({nfreq, nout}));
        xassert_ge(nout, nt/32);
        xassert(V.is_fully_contiguous() && W.is_fully_contiguous());
        xassert(V.on_gpu() && W.on_gpu());
        xassert(V.data != W.data);
        for (const Array<float> &a: { V, W })
            xassert((a.data != out.data) && (a.data != intensity.data) && (a.data != state.data) && (a.data != mask_data));
    }

    const long nblocks = (nfreq + warps_per_block - 1) / warps_per_block;
    const dim3 nthreads(32, warps_per_block);
    const uint2 key = make_uint2(uint(seed), uint(seed >> 32));

    xassert_lt(nblocks, 1L << 31);

    mask_filling_kernel <<< nblocks, nthreads, 0, stream >>>
        (out.data, state.data, intensity.data, rfi_mask.data,
         nfreq, nt, nfreq / nfreq_coarse, out.strides[0], intensity.strides[0], rfi_mask.strides[0],
         float(var_weight), float(w_clamp), key, uint(beam_id), uint64_t(t0),
         V.data, W.data, nout);

    CUDA_PEEK("mask_filling_kernel");
}


// -------------------------------------------------------------------------------------------------
//
// time_selected()


// One timed case. 'what' labels the row.
static void _time_one(const string &what, long warps_per_block, Array<float> &out, Array<float> &state,
                      const Array<float> &intensity, const Array<uint> &rfi_mask)
{
    const int niter_timing = 20;
    const long nfreq = intensity.shape[0];
    const long nfreq_coarse = rfi_mask.shape[0];
    const long nt = intensity.shape[1];

    // An upper limit, since the kernel does not read the intensity of masked samples.
    const double nbytes = 4.0 * (intensity.size + out.size + rfi_mask.size);

    // The production parameters, rounded. They do not affect the timing.
    BonsaiMaskFillingKernel k(nfreq, nfreq_coarse, nt, /*var_weight=*/0.01, /*w_clamp=*/1.0e-4,
                              /*seed=*/137, warps_per_block);

    KernelTimer kt(niter_timing, 1);
    double dt = 0.0;
    long t0 = 0;

    while (kt.next()) {
        k.launch(out, state, intensity, rfi_mask, /*beam_id=*/0, t0, kt.stream);
        t0 += nt;
        if (kt.warmed_up)
            dt = kt.dt;
    }

    cout << "    " << what << ":  dt = " << (dt * 1.0e3) << " ms"
         << ",  bandwidth <= " << (nbytes / dt / 1.0e9) << " GB/s" << endl;
}


void BonsaiMaskFillingKernel::time_selected()
{
    // The production geometry: one beam, and one 4096-sample chunk of the RFI chain. The arrays
    // are much larger than the L40S's 96 MB L2, so the bandwidths are for DRAM.
    const long nfreq = 16384;
    const long nfreq_coarse = 1024;
    const long nt = 4096;

    cout << "\nBonsaiMaskFillingKernel::time_selected()\n"
         << "    (nfreq, nfreq_coarse, nt) = (" << nfreq << ", " << nfreq_coarse << ", " << nt
         << "), half of the samples masked" << endl;

    Array<float> intensity({nfreq, nt}, af_gpu);
    Array<uint> rfi_mask({nfreq_coarse, nt/32}, af_gpu);
    Array<float> out({nfreq, nt}, af_gpu | af_zero);
    Array<float> state({3, nfreq}, af_gpu | af_zero);
    {
        Array<float> host({nfreq, nt}, af_uhost);
        host.randomize();       // uniform on [-1,1]
        intensity.fill(host);

        Array<uint> host_mask({nfreq_coarse, nt/32}, af_uhost);
        host_mask.randomize();  // random bits
        rfi_mask.fill(host_mask);
    }

    for (long W: vector<long> { 4, 8, 16, 32 })
        _time_one("warps_per_block = " + to_string(W), W, out, state, intensity, rfi_mask);

    _time_one("in place, warps_per_block = 32", 32, intensity, state, intensity, rfi_mask);

    // A column window of a wider array, at an offset where the rows are aligned to cache lines,
    // and at an offset where they are not.
    {
        const long wide_nt = nt + 128;
        Array<float> i2({nfreq, wide_nt}, af_gpu | af_zero);
        Array<float> o2({nfreq, wide_nt}, af_gpu | af_zero);

        for (long off: { 0L, 1L }) {
            Array<float> o2_slice = o2.slice(1, off, off + nt);
            stringstream ss;
            ss << "column window of a (" << nfreq << ", " << wide_nt << ") array, offset " << off
               << (off ? " (accesses straddle cache lines)" : " (aligned)");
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
