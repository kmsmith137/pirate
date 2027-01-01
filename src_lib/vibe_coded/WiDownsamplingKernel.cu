#include "../../include/pirate/vibe_coded/WiDownsamplingKernel.hpp"
#include "../../include/pirate/vibe_coded/rfi_mask.hpp"

#include <sstream>
#include <iostream>
#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>
#include <ksgpu/KernelTimer.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// -------------------------------------------------------------------------------------------------
//
// The kernel.
//
// One threadblock produces a 32-by-32 tile of output cells, and one thread walks the
// (Df,Dt) input block behind each of its cells. The number of warps sharing a tile is a
// pure occupancy knob, taken from blockDim.y at runtime, so each thread handles
// (32 / blockDim.y) cells.
//
// NOTHING HERE IS TEMPLATED ON THE THREAD COUNT, deliberately. An earlier version was,
// and it bought nothing: the threads in this kernel are independent -- there is no block
// reduction, so no cross-warp loop bound to constant-fold -- and a measurement put the
// runtime version within 0.3% at 32 warps -- the default, and the best setting at every
// configuration the RFI chain uses. (GpuWrmsKernel is templated on its thread count for exactly
// the reason this kernel is not: it reduces across the block once per refinement.) Note
// that this is also why the per-cell values are stored as they are computed rather than
// accumulated into a register array first: an array needs a compile-time size.
//
// What the runtime trip count does cost is at LOW warp counts, where a thread owns several
// cells and the compiler can no longer unroll the loop over them, so each cell's loads
// serialize behind the previous cell's: (Df,Dt)=(2,16) at 4 warps drops from 646 to 491
// GB/s. A '#pragma unroll 4' recovers that and costs 39% at 32 warps, which is the wrong
// trade -- so the loop is left alone, and the knob's low end is simply not where anyone
// should set it.
//
// The transposed and untransposed cases differ only in whether the finished tile goes
// through shared memory on its way out. When Transpose=false the shared arrays do not
// exist.


// _reduce_cell(): one output cell, from the (Df,Dt) input block behind it.
//
// 'in_i' and 'in_w' are already offset to the block's tile. Frequency is the outer loop
// and time the inner one, deliberately: the inner loop then reads Dt consecutive floats,
// which the compiler can vectorize, where the other order strides by T and cannot. It
// also means a warp finishes one input row before touching the next, so its live L1
// footprint is one row-segment rather than all Df of them at once.
__device__ __forceinline__ void _reduce_cell(const float *in_i, const float *in_w,
                                             int f_local, int t_local, int Df, int Dt,
                                             long T, float &out_i, float &out_w)
{
    const float *ip = in_i + long(f_local*Df)*T + long(t_local)*Dt;
    const float *wp = in_w + long(f_local*Df)*T + long(t_local)*Dt;

    // A (1,1) cell is one sample, and its intensity is copied through exactly. The general
    // formula below would give (w*i)/w, which rounds to within an ulp of i but not always to
    // i -- and the clippers' ClipperAxis::FREQ path transposes with this kernel at (1,1), so a
    // last-bit change here moves their statistics by roundoff, and makes them disagree with
    // ClipperAxis::TIME on pre-transposed input. (Df, Dt) are uniform over the grid, so this branch
    // costs nothing.
    if ((Df == 1) && (Dt == 1)) {
        const float w = wp[0];
        out_w = w;
        out_i = (w > 0.0f) ? ip[0] : 0.0f;
        return;
    }

    float wsum = 0.0f;
    float wisum = 0.0f;

    for (int df = 0; df < Df; df++) {
        for (int dt = 0; dt < Dt; dt++) {
            float w = wp[dt];
            wsum += w;
            wisum += w * ip[dt];
        }
        ip += T;
        wp += T;
    }

    // Guarded divide, following rf_kernels: a cell with no weight gets intensity zero
    // rather than a NaN. Note that this is an exact test, not a threshold, since a sum of
    // nonnegative floats is zero iff every term is zero.
    out_w = wsum;
    out_i = (wsum > 0.0f) ? (wisum / wsum) : 0.0f;
}


template<bool Transpose>
__global__ void __launch_bounds__(1024)
wi_downsample_kernel(float *out_i, float *out_w,
                     const float *in_i, const float *in_w,
                     int Df, int Dt, long F, long T, long F_ds, long T_ds)
{
    // Within a tile, 'tx' is the time index and 'ty' strides over the frequency index,
    // both in units of output cells. Note that tx is the lane index, so a warp covers 32
    // consecutive output time samples, which is what makes the reads and writes below
    // cache-line-aligned when Dt=1.
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int W = blockDim.y;

    const long f0 = long(blockIdx.y) * 32;   // tile origin, in output cells
    const long t0 = long(blockIdx.x) * 32;
    const long b = blockIdx.z;

    // Apply per-block pointer offset to the input arrays.
    //   before: shape (B, F, T), contiguous
    //   after: shape (32*Df, 32*Dt), strides (T, 1)
    in_i += b*F*T + (f0*Df)*T + (t0*Dt);
    in_w += b*F*T + (f0*Df)*T + (t0*Dt);

    // Apply per-block pointer offset to the output arrays. In both cases the result is a
    // shape-(32,32) subarray, but the axis order differs:
    //   !Transpose: before shape (B, F_ds, T_ds); after [f_local][t_local], strides (T_ds, 1)
    //    Transpose: before shape (B, T_ds, F_ds); after [t_local][f_local], strides (F_ds, 1)
    if constexpr (Transpose) {
        out_i += b*F_ds*T_ds + t0*F_ds + f0;
        out_w += b*F_ds*T_ds + t0*F_ds + f0;
    }
    else {
        out_i += b*F_ds*T_ds + f0*T_ds + t0;
        out_w += b*F_ds*T_ds + f0*T_ds + t0;
    }

    if constexpr (Transpose) {
        // The 33 is the usual padding against shared-memory bank conflicts: it makes both
        // the row-wise write and the column-wise read below hit 32 distinct banks.
        __shared__ float tile_i[32][33];
        __shared__ float tile_w[32][33];

        for (int f_local = ty; f_local < 32; f_local += W)
            _reduce_cell(in_i, in_w, f_local, tx, Df, Dt, T,
                         tile_i[f_local][tx], tile_w[f_local][tx]);

        __syncthreads();

        // Now each thread writes the output cells with f_local = tx, so that consecutive
        // lanes write consecutive addresses along the (contiguous) frequency axis.
        for (int t_local = ty; t_local < 32; t_local += W) {
            out_i[t_local*F_ds + tx] = tile_i[tx][t_local];
            out_w[t_local*F_ds + tx] = tile_w[tx][t_local];
        }
    }
    else {
        for (int f_local = ty; f_local < 32; f_local += W)
            _reduce_cell(in_i, in_w, f_local, tx, Df, Dt, T,
                         out_i[f_local*T_ds + tx], out_w[f_local*T_ds + tx]);
    }
}


// -------------------------------------------------------------------------------------------------
//
// The kernel for launch_masked(). The same tiles, warps and cells as wi_downsample_kernel<false>
// above, with the weights in a bit mask.
//
// Each cell is summed in the order of _reduce_cell() (frequency outer, time inner), and both
// sums start from zero. That is what makes the result equal to launch()'s bit for bit, so if one
// order changes, then the other must too.
//
// A masked sample is skipped, so its intensity is never read. This is not only for speed: the
// intensity can be NaN there, and multiplying by a zero weight would not remove it.
//
// 'out_w' is a null pointer if the caller does not want the weights.


__global__ void __launch_bounds__(1024)
wi_downsample_masked_kernel(float *out_i, float *out_w,
                            const float *in_i, const uint *rfi_mask,
                            int Df, int Dt, long F, long T, long F_ds, long T_ds,
                            long nfreq_coarse)
{
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int W = blockDim.y;

    const long f0 = long(blockIdx.y) * 32;   // tile origin, in output cells
    const long t0 = long(blockIdx.x) * 32;
    const long b = blockIdx.z;

    const long r = F / nfreq_coarse;         // intensity channels per mask channel
    const long nw = T / 32;                  // mask words per mask channel
    const long t_in = (t0 + tx) * Dt;        // first input sample of this thread's cells

    // Apply per-beam pointer offsets.
    //   in_i:       (B, F, T) contiguous          ->  (F, T), strides (T, 1)
    //   rfi_mask:   (B, nfreq_coarse, nw) contiguous ->  (nfreq_coarse, nw), strides (nw, 1)
    //   out_i:      (B, F_ds, T_ds) contiguous    ->  (F_ds, T_ds), strides (T_ds, 1)
    in_i += b*F*T;
    rfi_mask += b*nfreq_coarse*nw;
    out_i += b*F_ds*T_ds;

    for (int f_local = ty; f_local < 32; f_local += W) {
        const long f_ds = f0 + f_local;
        const long f_in = f_ds * Df;         // first input channel of this cell

        // Input channel (f_in + df) is in mask channel (f_in + df) / r. The loop keeps the
        // quotient (in 'mp') and the remainder (in 's') up to date, with no more divisions.
        const long g = f_in / r;
        long s = f_in - g*r;

        // Apply per-cell pointer offsets.
        //   ip: (F, T)          -> (Df, Dt), strides (T, 1)
        //   mp: (nfreq_coarse, nw) -> (nw,), the mask channel of the current input channel
        const float *ip = in_i + f_in*T + t_in;
        const uint *mp = rfi_mask + g*nw;

        int count = 0;
        float isum = 0.0f;

        for (int df = 0; df < Df; df++) {
            for (int dt = 0; dt < Dt; dt++) {
                if (rfi_mask_good(mp, t_in + dt)) {
                    count++;
                    isum += ip[dt];
                }
            }

            ip += T;
            s++;

            if (s == r) {
                s = 0;
                mp += nw;
            }
        }

        const float wsum = float(count);
        out_i[f_ds*T_ds + t0 + tx] = (count > 0) ? (isum / wsum) : 0.0f;

        if (out_w)
            out_w[b*F_ds*T_ds + f_ds*T_ds + t0 + tx] = wsum;
    }
}


// -------------------------------------------------------------------------------------------------


GpuWiDownsamplingKernel::GpuWiDownsamplingKernel(long Df_, long Dt_, bool transpose_,
                                                 long warps_per_block_) :
    Df(Df_), Dt(Dt_), transpose(transpose_), warps_per_block(warps_per_block_)
{
    if (Df < 1)
        throw runtime_error("GpuWiDownsamplingKernel: expected Df >= 1");
    if (Dt < 1)
        throw runtime_error("GpuWiDownsamplingKernel: expected Dt >= 1");

    if ((warps_per_block != 4) && (warps_per_block != 8)
        && (warps_per_block != 16) && (warps_per_block != 32)) {
        stringstream ss;
        ss << "GpuWiDownsamplingKernel: warps_per_block=" << warps_per_block
           << " is not supported (expected 4, 8, 16 or 32)";
        throw runtime_error(ss.str());
    }

    if ((Df == 1) && (Dt == 1) && !transpose)
        throw runtime_error("GpuWiDownsamplingKernel: (Df,Dt,transpose)=(1,1,false) is the identity."
                            " Use the input array directly, rather than paying for a copy.");
}


template<bool Transpose>
static void _launch(float *out_i, float *out_w, const float *in_i, const float *in_w,
                    long Df, long Dt, long B, long F, long T, long warps_per_block,
                    cudaStream_t stream)
{
    long F_ds = F / Df;
    long T_ds = T / Dt;

    dim3 nblocks(T_ds/32, F_ds/32, B);
    dim3 nthreads(32, warps_per_block);

    wi_downsample_kernel<Transpose> <<< nblocks, nthreads, 0, stream >>>
        (out_i, out_w, in_i, in_w, int(Df), int(Dt), F, T, F_ds, T_ds);

    CUDA_PEEK("wi_downsample_kernel");
}


// The 32 is the output tile size: one threadblock produces a 32-by-32 tile of output cells, and
// the kernels have no edge predication.
static void _check_divisibility(const char *name, long F, long T, long Df, long Dt)
{
    if ((F % (32*Df)) || (T % (32*Dt))) {
        stringstream ss;
        ss << "GpuWiDownsamplingKernel::" << name << "(): expected F divisible by 32*Df and T"
           << " divisible by 32*Dt, got (F,T)=(" << F << "," << T << ") with (Df,Dt)=("
           << Df << "," << Dt << ")";
        throw runtime_error(ss.str());
    }
}


void GpuWiDownsamplingKernel::launch(Array<float> &out_i, Array<float> &out_w,
                                     const Array<float> &in_i, const Array<float> &in_w,
                                     cudaStream_t stream) const
{
    xassert_eq(in_i.ndim, 3);

    long B = in_i.shape[0];
    long F = in_i.shape[1];
    long T = in_i.shape[2];

    xassert_gt(B, 0);
    xassert_shape_eq(in_w, ({B, F, T}));

    _check_divisibility("launch", F, T, Df, Dt);

    long F_ds = F / Df;
    long T_ds = T / Dt;

    if (transpose) {
        xassert_shape_eq(out_i, ({B, T_ds, F_ds}));
        xassert_shape_eq(out_w, ({B, T_ds, F_ds}));
    }
    else {
        xassert_shape_eq(out_i, ({B, F_ds, T_ds}));
        xassert_shape_eq(out_w, ({B, F_ds, T_ds}));
    }

    const std::initializer_list<const Array<float> *> arrays =
        { &out_i, &out_w, &in_i, &in_w };

    for (const Array<float> *a: arrays) {
        xassert(a->is_fully_contiguous());
        xassert(a->on_gpu());
    }

    // The kernel reads each input cell after writing no output, but only within a
    // threadblock; across blocks there is no ordering, so overlapping input and output is
    // a race. (1,1,transpose=true) is the tempting case: it looks like an in-place
    // transpose, and is not one.
    xassert(out_i.data != in_i.data);
    xassert(out_w.data != in_w.data);
    xassert(out_i.data != in_w.data);
    xassert(out_w.data != in_i.data);

    if (transpose)
        _launch<true> (out_i.data, out_w.data, in_i.data, in_w.data, Df, Dt, B, F, T, warps_per_block, stream);
    else
        _launch<false> (out_i.data, out_w.data, in_i.data, in_w.data, Df, Dt, B, F, T, warps_per_block, stream);
}


void GpuWiDownsamplingKernel::launch_masked(Array<float> &out_i, Array<float> &out_w,
                                            const Array<float> &in_i, const Array<uint> &rfi_mask,
                                            cudaStream_t stream) const
{
    if (transpose)
        throw runtime_error("GpuWiDownsamplingKernel::launch_masked(): not implemented for"
                            " transpose=true");

    xassert_eq(in_i.ndim, 3);

    long B = in_i.shape[0];
    long F = in_i.shape[1];
    long T = in_i.shape[2];

    xassert_gt(B, 0);
    _check_divisibility("launch_masked", F, T, Df, Dt);

    long F_ds = F / Df;
    long T_ds = T / Dt;

    xassert_eq(rfi_mask.ndim, 3);
    long nfreq_coarse = rfi_mask.shape[1];

    if ((nfreq_coarse < 1) || (F % nfreq_coarse)) {
        stringstream ss;
        ss << "GpuWiDownsamplingKernel::launch_masked(): expected the number of mask channels to"
           << " divide the number of intensity channels, got rfi_mask.shape[1]=" << nfreq_coarse
           << " and F=" << F;
        throw runtime_error(ss.str());
    }

    // T is a multiple of 32, since it is a multiple of 32*Dt.
    xassert_shape_eq(rfi_mask, ({B, nfreq_coarse, T/32}));
    xassert(rfi_mask.is_fully_contiguous());
    xassert(rfi_mask.on_gpu());

    xassert(in_i.is_fully_contiguous());
    xassert(in_i.on_gpu());

    // The outputs must not overlap the inputs, for the reason given in launch().
    auto check_output = [&](const Array<float> &out) {
        xassert_shape_eq(out, ({B, F_ds, T_ds}));
        xassert(out.is_fully_contiguous());
        xassert(out.on_gpu());
        xassert(out.data != in_i.data);
        xassert((const void *) out.data != (const void *) rfi_mask.data);
    };

    const bool want_w = (out_w.size > 0);
    check_output(out_i);

    if (want_w) {
        check_output(out_w);
        xassert(out_w.data != out_i.data);
    }

    dim3 nblocks(T_ds/32, F_ds/32, B);
    dim3 nthreads(32, warps_per_block);

    wi_downsample_masked_kernel <<< nblocks, nthreads, 0, stream >>>
        (out_i.data, (want_w ? out_w.data : nullptr), in_i.data, rfi_mask.data,
         int(Df), int(Dt), F, T, F_ds, T_ds, nfreq_coarse);

    CUDA_PEEK("wi_downsample_masked_kernel");
}



// -------------------------------------------------------------------------------------------------


// One row of time_selected(): the (Df, Dt, transpose) configuration, and an array
// geometry chosen so that the timing is not dominated by launch overhead.
struct TimingConfig
{
    long Df;
    long Dt;
    bool transpose;
    long B;
    long F;
    long T;
    const char *what;   // where this configuration comes up in the old RFI chain
};


void GpuWiDownsamplingKernel::time_selected()
{
    // The four configurations used by the old search's production RFI config
    // (misc/chimefrb/configs/21-03-07-low-latency-uniform-badchannel-mask-noplot.json).
    // Beam counts differ so that every row moves a comparable number of bytes.
    const vector<TimingConfig> configs = {
        { 16, 1,  false, 1, 16384, 4096, "16K -> 1K sub-pipeline downsample" },
        { 1,  1,  true,  8, 1024,  4096, "axis=freq clipper statistic (pure transpose)" },
        { 2,  16, true,  8, 1024,  4096, "axis=freq clipper statistic, (Df,Dt)=(2,16)" },
        { 2,  16, false, 8, 1024,  4096, "axis=none clipper, and axis=freq mask application" },
    };

    const vector<long> warp_counts = { 4, 8, 16, 32 };
    const int niter = 30;

    for (const TimingConfig &c: configs) {
        long F_ds = c.F / c.Df;
        long T_ds = c.T / c.Dt;

        // Random intensity and unit weights, not zeros: the (1,1) case reads a cell's
        // intensity only where its weight is positive (see _reduce_cell()), so on zero
        // weights it would skip half its reads, and the bandwidth below would credit
        // traffic that never happened. (Array::randomize() works on host arrays only, hence
        // the host staging.)
        Array<float> in_i({c.B, c.F, c.T}, af_gpu);
        Array<float> in_w({c.B, c.F, c.T}, af_gpu);
        {
            Array<float> hi({c.B, c.F, c.T}, af_uhost);
            Array<float> hw({c.B, c.F, c.T}, af_uhost);
            hi.randomize();
            for (long j = 0; j < c.B*c.F*c.T; j++)
                hw.data[j] = 1.0f;
            in_i.fill(hi);
            in_w.fill(hw);
        }

        vector<long> oshape = c.transpose ? vector<long>{c.B, T_ds, F_ds}
                                          : vector<long>{c.B, F_ds, T_ds};
        Array<float> out_i(oshape, af_gpu | af_zero);
        Array<float> out_w(oshape, af_gpu | af_zero);

        // For launch_masked(): a mask with every sample good, at the resolution of the
        // production chain, which is 1024 channels in every configuration. No weights output
        // at (16,1), since the sub-pipeline has no use for it.
        const long nfreq_coarse = 1024;
        const bool want_w = (c.Df != 16);
        Array<uint> rfi_mask({c.B, nfreq_coarse, c.T/32}, af_gpu);
        CUDA_CALL(cudaMemset(rfi_mask.data, 0xff, rfi_mask.size * sizeof(uint)));
        Array<float> no_w;

        cout << "\nGpuWiDownsamplingKernel::time_selected()\n"
             << "    (Df, Dt, transpose) = (" << c.Df << ", " << c.Dt << ", "
             << (c.transpose ? "true" : "false") << "):  " << c.what << "\n"
             << "    (B, F, T) = (" << c.B << ", " << c.F << ", " << c.T << ")"
             << " -> (" << c.B << ", " << (c.transpose ? T_ds : F_ds) << ", "
             << (c.transpose ? F_ds : T_ds) << ")" << endl;

        for (bool masked: { false, true }) {
            if (masked && c.transpose)
                continue;   // not implemented

            // Global memory traffic: every input is read once and every output is written
            // once, so this is also the DRAM traffic of an ideal implementation, and
            // (time -> bandwidth) is the figure of merit.
            double nin = double(c.B*c.F*c.T);
            double nout = double(c.B*F_ds*T_ds);
            double nbytes = masked ? (4.0*nin + 4.0*rfi_mask.size + (want_w ? 8.0 : 4.0)*nout)
                                   : (8.0*nin + 8.0*nout);

            cout << "    " << (masked ? "launch_masked()" : "launch()")
                 << (masked && !want_w ? ", no weights output" : "")
                 << ": global memory traffic per launch = " << (nbytes / 1.0e9) << " GB" << endl;

            for (long W: warp_counts) {
                GpuWiDownsamplingKernel ds(c.Df, c.Dt, c.transpose, W);
                KernelTimer kt(niter, 1);
                double dt = 0.0;

                while (kt.next()) {
                    if (masked)
                        ds.launch_masked(out_i, want_w ? out_w : no_w, in_i, rfi_mask, kt.stream);
                    else
                        ds.launch(out_i, out_w, in_i, in_w, kt.stream);
                    if (kt.warmed_up)
                        dt = kt.dt;
                }

                cout << "        warps_per_block = " << W
                     << ":  dt = " << (dt * 1.0e3) << " ms"
                     << ",  bandwidth = " << (nbytes / dt / 1.0e9) << " GB/s" << endl;
            }
        }
    }
}


}}  // namespace pirate::vibe_coded
