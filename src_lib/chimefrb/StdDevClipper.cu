#include "../../include/pirate/chimefrb/StdDevClipper.hpp"
#include "../../include/pirate/chimefrb/rfi_mask.hpp"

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


// -------------------------------------------------------------------------------------------------
//
// Step 3: sd_clip_1d_kernel, a port of rf_kernels std_dev_clipper::_clip_1d().
//
// One block per beam, over that beam's 'nrows' variances, in place. The block size is
// FIXED, not a knob, which is a deliberate exception to the port's "expose the occupancy
// knob" convention: this kernel runs B blocks over at most a few thousand floats, so its
// cost is launch latency, and no block size changes that. A knob would also invite a test
// comparing two block sizes on a sharp decision -- which two correct implementations need
// not agree on, since they sum in different orders -- so there is only one.
//
// float32 throughout, like the old code. The summation order differs from the old
// sequential loop, which moves vbar and s by roundoff; the tests bracket that. It is far
// below the float32 uncertainty of the variances themselves, so double accumulation would
// buy nothing measurable.
//
// The three passes re-read 'var' from L2 rather than staging it in shared memory: at most
// 64 KB per beam, which would not fit at the largest geometries, and the cost is not
// measurable at the smallest.

static constexpr int sd_clip_nthreads = 1024;


// _block_sum(): the sum of 'x' over the block, returned on every thread. 'shm' holds one
// value per warp and must not be in use elsewhere; the trailing __syncthreads() makes it
// safe to reuse on the next call.
template<typename T>
__device__ __forceinline__ T _block_sum(T x, T *shm)
{
    constexpr int NW = sd_clip_nthreads / 32;

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, d);

    if ((threadIdx.x & 31) == 0)
        shm[threadIdx.x >> 5] = x;

    __syncthreads();

    T t = 0;
    #pragma unroll
    for (int w = 0; w < NW; w++)
        t += shm[w];

    __syncthreads();
    return t;
}


__global__ void __launch_bounds__(sd_clip_nthreads)
sd_clip_1d_kernel(float *var, long nrows, float sigma)
{
    __shared__ int ishm[sd_clip_nthreads / 32];
    __shared__ float fshm[sd_clip_nthreads / 32];

    // Apply per-block (= per-beam) pointer offset.
    //   before: shape (B, nrows), contiguous
    //   after: shape (nrows,), contiguous
    var += long(blockIdx.x) * nrows;

    // Pass 1: count and sum the usable variances (those > 0).
    int n = 0;
    float acc1 = 0.0f;

    for (long i = threadIdx.x; i < nrows; i += sd_clip_nthreads) {
        float v = var[i];
        if (v > 0.0f) {
            n++;
            acc1 += v;
        }
    }

    n = _block_sum(n, ishm);
    acc1 = _block_sum(acc1, fshm);

    // At most one usable row: the whole beam is zeroed (the old code's "acc0 < 1.5"). 'n'
    // is block-uniform here, so every thread takes this branch or none does.
    if (n < 2) {
        for (long i = threadIdx.x; i < nrows; i += sd_clip_nthreads)
            var[i] = 0.0f;
        return;
    }

    // Pass 2: the standard deviation about the mean. Divides by n, not n-1, and both
    // statistics are fixed before anything is clipped: one pass, not an iteration.
    const float vbar = acc1 / float(n);
    float acc2 = 0.0f;

    for (long i = threadIdx.x; i < nrows; i += sd_clip_nthreads) {
        float v = var[i];
        if (v > 0.0f) {
            float d = v - vbar;
            acc2 += d * d;
        }
    }

    acc2 = _block_sum(acc2, fshm);

    const float s = sqrtf(acc2 / float(n));
    const float thresh = sigma * s;

    // Pass 3: clip. This is the old code's '>=' written out, and deliberately NOT a call
    // to wrms_survives(): that predicate is shared between GpuWrmsKernel's refinements and the
    // intensity clip because those two decisions must agree, while this is a different
    // decision on a different statistic. (The old code also visits the zero entries, where
    // the clip is a no-op; skipping them saves the stores.)
    for (long i = threadIdx.x; i < nrows; i += sd_clip_nthreads) {
        float v = var[i];
        if ((v > 0.0f) && (fabsf(v - vbar) >= thresh))
            var[i] = 0.0f;
    }
}


// -------------------------------------------------------------------------------------------------
//
// Step 4: mask every full-resolution sample of every killed row, i.e. clear its bits in the RFI
// mask (rfi_mask.hpp). There is one kernel for each axis. In both, the number of warps per block
// is a runtime parameter (blockDim.y), since the warps are independent.


// ClipperAxis::TIME: a killed row is Df whole channels. One warp per row of the statistic, which
// clears all of the row's words. So no two warps touch the same word, and nothing is read back.

__global__ void __launch_bounds__(1024)
sd_mask_channels_kernel(uint *rfi_mask, const float *var, int Df, long nw, long nrows)
{
    const long row = long(blockIdx.x) * blockDim.y + threadIdx.y;

    if ((row >= nrows) || (var[row] > 0.0f))
        return;

    // Apply per-warp pointer offset. Row (b*F_ds + f_ds) of the statistic is channels
    // [f_ds*Df, (f_ds+1)*Df) of beam b, and nw = nt_padded/32.
    //   before: shape (B*F_ds, Df*nw), contiguous
    //   after: shape (Df*nw,), contiguous
    rfi_mask_clear_words(rfi_mask + row*Df*nw, Df*nw);
}


// ClipperAxis::FREQ: a killed row is Dt consecutive time samples, in every channel.
//
// A warp owns a tile of 32 consecutive t_ds and 32 consecutive f_ds. It reads the 32 variances,
// one per lane, with a single load, and is done if none of them was killed.
//
// Clearing bits is a read-modify-write of a mask word. This is safe without atomics, because no
// two warps can touch the same word: the tile's 32*Dt samples are exactly Dt whole words in each
// of its 32*Df channels, and the tiles are disjoint. This holds for any Df and Dt.

__global__ void __launch_bounds__(1024)
sd_mask_samples_kernel(uint *rfi_mask, const float *var, int Df, int Dt,
                       long F_ds, long T_ds, long ntiles)
{
    // Decompose the flat tile index into (b, f_tile, t_tile). This is warp-uniform, so a whole
    // warp returns together.
    long g = long(blockIdx.x) * blockDim.y + threadIdx.y;

    if (g >= ntiles)
        return;

    const long ntile_t = T_ds >> 5;
    const long ntile_f = F_ds >> 5;
    const long t_tile = g % ntile_t;  g /= ntile_t;
    const long f_tile = g % ntile_f;  g /= ntile_f;
    const long b = g;

    const long t_ds = (t_tile << 5) + threadIdx.x;
    const float v = var[clipper_row(int(ClipperAxis::FREQ), b, /*f_ds=*/0, t_ds, F_ds, T_ds)];
    const uint killed = __ballot_sync(0xffffffffU, !(v > 0.0f));

    if (killed == 0)
        return;

    // Apply per-warp pointer offset, with nw = nt_padded/32.
    //   before: shape (B, F_ds*Df, nw), contiguous
    //   after: shape (32*Df, Dt), strides (nw, 1)
    const long nw = ntile_t * Dt;
    rfi_mask += (b*F_ds + 32*f_tile)*Df*nw + t_tile*Dt;

    rfi_mask_clear_cells(rfi_mask, nw, killed, 32*Df, Dt);
}


// -------------------------------------------------------------------------------------------------


static ClipperAxis _checked_axis(ClipperAxis axis)
{
    if (axis == ClipperAxis::NONE)
        throw runtime_error("GpuStdDevClipper: axis 'none' is not supported"
                            " (rf_kernels::std_dev_clipper does not implement it)");
    return axis;
}


static double _checked_sigma(double sigma)
{
    if (sigma < 0.0)
        throw runtime_error("GpuStdDevClipper: expected sigma >= 0");
    return sigma;
}


static long _checked_warps(long warps_per_block)
{
    if ((warps_per_block != 4) && (warps_per_block != 8)
        && (warps_per_block != 16) && (warps_per_block != 32)) {
        stringstream ss;
        ss << "GpuStdDevClipper: warps_per_block=" << warps_per_block
           << " is not supported (expected 4, 8, 16 or 32)";
        throw runtime_error(ss.str());
    }
    return warps_per_block;
}


// Step 2 is a single pass (niter = 1), so the base gets iter_sigma = 0, which GpuWrmsKernel
// ignores at niter = 1.
GpuStdDevClipper::GpuStdDevClipper(long nbeams_, long nfreq_, long nt_unpadded_,
                                   long nt_postpadding_, ClipperAxis axis_, double sigma_,
                                   long Df_, long Dt_, bool two_pass_, long warps_per_block_) :
    GpuClipperBase("GpuStdDevClipper", nbeams_, nfreq_, nt_unpadded_, nt_postpadding_,
                   _checked_axis(axis_), Df_, Dt_, 1, 0.0, two_pass_),
    sigma(_checked_sigma(sigma_)),
    warps_per_block(_checked_warps(warps_per_block_))
{ }


void GpuStdDevClipper::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, Array<float> &bonsai_varest,
                                      Array<float> &pstate, Array<float> &scratch, long beam_id, long t0,
                                      cudaStream_t stream) const
{
    // Steps 1-2 (downsample, transpose if FREQ, GpuWrmsKernel at niter = 1). Only st.var is used;
    // the mean is computed and discarded.
    StatisticOutputs st = _launch_statistic(intensity, rfi_mask, scratch, stream);

    // Step 3, in place on st.var.
    const long nrows = wrms_R / nbeams;
    sd_clip_1d_kernel <<< nbeams, sd_clip_nthreads, 0, stream >>>
        (st.var.data, nrows, float(sigma));
    CUDA_PEEK("sd_clip_1d_kernel");

    // Step 4.
    const dim3 nthreads(32, warps_per_block);

    if (axis == ClipperAxis::TIME) {
        const long nblocks = (wrms_R + warps_per_block - 1) / warps_per_block;
        sd_mask_channels_kernel <<< nblocks, nthreads, 0, stream >>>
            (rfi_mask.data, st.var.data, int(Df), nt_padded/32, wrms_R);
        CUDA_PEEK("sd_mask_channels_kernel");
    }
    else {
        const long ntiles = nbeams * (F_ds / 32) * (T_ds / 32);
        const long nblocks = (ntiles + warps_per_block - 1) / warps_per_block;
        sd_mask_samples_kernel <<< nblocks, nthreads, 0, stream >>>
            (rfi_mask.data, st.var.data, int(Df), int(Dt), F_ds, T_ds, ntiles);
        CUDA_PEEK("sd_mask_samples_kernel");
    }
}


// -------------------------------------------------------------------------------------------------


void GpuStdDevClipper::time_selected()
{
    // The two std_dev_clippers in the production RFI config
    // (misc/chimefrb/configs/21-03-07-low-latency-uniform-badchannel-mask-noplot.json), each
    // of which appears there with both two_pass values: 36 'time' and 24 'freq', all
    // at (Df,Dt) = (1,1) and sigma = 3.
    const vector<ClipperAxis> axes = { ClipperAxis::TIME, ClipperAxis::FREQ };

    const long B = 8, F = 1024, T = 4096;
    const double sigma = 3.0;
    const bool two_pass = true;
    const vector<long> warp_counts = { 4, 8, 16, 32 };
    const int niter_timing = 20;

    // Random intensity, and a FRESH mask, with every sample good, for every timed launch. Step 3
    // fires on this data -- about 0.3% of rows per launch, as in noise -- and the clipper
    // modifies its mask in place. With one mask, the killed rows would pile up over the timing
    // loop, and the last launches would not do the same work as the first.
    Array<float> intensity({B, F, T}, af_gpu);
    {
        Array<float> hi({B, F, T}, af_uhost);
        hi.randomize();
        intensity.fill(hi);
    }

    // One mask per timed launch (plus a margin for warmup), refilled before each warps_per_block
    // setting.
    vector<Array<uint>> masks;
    for (int i = 0; i < niter_timing + 4; i++)
        masks.push_back(Array<uint> ({B, F, T/32}, af_gpu));

    for (ClipperAxis axis: axes) {
        const bool freq = (axis == ClipperAxis::FREQ);
        GpuStdDevClipper probe(B, F, T, /*nt_postpadding=*/0, axis, sigma, 1, 1, two_pass);
        Array<float> scratch({probe.scratch_nelts}, af_gpu | af_zero);
        Array<float> bonsai_varest;    // empty: uses_variance_estimates is false
        Array<float> pstate;     // empty: pstate_nelts == 0

        // Predicted global memory traffic. GpuWrmsKernel reads the intensity and the mask once,
        // the FREQ transpose reads and writes them once more, and steps 3-4 touch only the
        // R-float variance array plus the killed rows of the mask, which is negligible.
        const double full = 4.0 * B * F * T;
        const double nbytes = (freq ? 3.0 : 1.0) * full * (1.0 + 1.0/32.0);

        cout << "\nGpuStdDevClipper::time_selected()\n"
             << "    axis=" << axis_to_string(axis) << ", (Df,Dt)=(1,1), sigma=" << sigma
             << ", two_pass=" << two_pass << "\n"
             << "    (B, F, T) = (" << B << ", " << F << ", " << T << "),"
             << " (R, L) = (" << probe.wrms_R << ", " << probe.wrms_L << ")\n"
             << "    predicted traffic = " << (nbytes / 1.0e9) << " GB = "
             << (nbytes / full) << " full-resolution array passes" << endl;

        for (long W: warp_counts) {
            GpuStdDevClipper sd(B, F, T, /*nt_postpadding=*/0, axis, sigma, 1, 1, two_pass, W);
            for (Array<uint> &m: masks)
                CUDA_CALL(cudaMemset(m.data, 0xff, 4 * m.size));

            KernelTimer kt(niter_timing, 1);
            double dt = 0.0;
            long icall = 0;

            while (kt.next()) {
                Array<uint> &m = masks[(icall++) % long(masks.size())];
                sd.launch(intensity, m, bonsai_varest, pstate, scratch, /*beam_id=*/-1, /*t0=*/-1, kt.stream);
                if (kt.warmed_up)
                    dt = kt.dt;
            }

            cout << "    warps_per_block = " << W
                 << ":  dt = " << (dt * 1.0e3) << " ms"
                 << ",  bandwidth = " << (nbytes / dt / 1.0e9) << " GB/s" << endl;
        }
    }
}


}}  // namespace pirate::chimefrb
