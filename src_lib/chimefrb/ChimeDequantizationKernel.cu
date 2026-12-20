#include "../../include/pirate/chimefrb/ChimeDequantizationKernel.hpp"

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


// -------------------------------------------------------------------------------------------------
//
// The kernel: one warp per (coarse channel, 128 time samples), one lane per sample.
//
// A bit of the mask depends on all fine channels of its coarse channel, so one warp handles all
// of them, in a loop. For each fine channel, it makes four passes of 32 samples, where lane L
// takes sample 32*j + L of the tile in pass j. Then each store of the intensity is 32 consecutive
// floats, i.e. one full cache line if the row is aligned, and a ballot over the lanes is one word
// of the mask.
//
// The loads of the data are 32 consecutive BYTES, and the stores of the mask are 4 consecutive
// words per warp, so neither is a full cache line. This is harmless: the data are a fifth of the
// memory traffic, with 4 passes sharing a line, and the mask is less than 1% of it.

__global__ void __launch_bounds__(1024)
chime_dequantize_kernel(float *intensity, uint *rfi_mask,
                        const float *scales, const float *offsets, const uint8_t *data,
                        long nt, long nt_coarse, long i_fstride, long m_fstride,
                        int nupfreq, float scale, long nwarps)
{
    // Decompose the warp index into (ifc, t_tile). The whole warp returns together, so that the
    // ballots below have all 32 lanes.
    const long g = long(blockIdx.x) * blockDim.y + threadIdx.y;

    if (g >= nwarps)
        return;

    const long ntile_t = (nt + 127) >> 7;
    const long ifc = g / ntile_t;
    const long t0 = (g - ifc*ntile_t) << 7;          // first time sample of the tile
    const int nw = int(min((nt - t0) >> 5, 4L));     // mask words in the tile (4, unless at the end)
    const int lane = threadIdx.x;

    // Apply per-warp pointer offsets. Afterwards, the time axis of each array starts at the tile.
    //   scales, offsets:  (nfreq_coarse, nt_coarse), contiguous  ->  (8,), contiguous
    //   data:             (nfreq, nt), contiguous                ->  (nupfreq, 128), strides (nt, 1)
    //   intensity:        (nfreq, nt), strides (i_fstride, 1)    ->  (nupfreq, 128), same strides
    //   rfi_mask:         (nfreq_coarse, nt/32), strides (m_fstride, 1)  ->  (4,), contiguous
    scales += ifc*nt_coarse + (t0 >> 4);
    offsets += ifc*nt_coarse + (t0 >> 4);
    data += ifc*nupfreq*nt + t0;
    intensity += ifc*nupfreq*i_fstride + t0;
    rfi_mask += ifc*m_fstride + (t0 >> 5);

    // In pass j, this lane has sample t = 32*j + lane of the tile, in every fine channel.
    float s[4], o[4];
    bool good[4];

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        good[j] = true;

        // The products with 'scale' are each rounded once (__fmul_rn() is never fused with the
        // addition below), as in AssembledChunk::decode_intensity().
        if (j < nw) {
            const int itc = (32*j + lane) >> 4;      // since nt_per_packet = 16
            s[j] = __fmul_rn(scales[itc], scale);
            o[j] = __fmul_rn(offsets[itc], scale);
        }
    }

    for (int iup = 0; iup < nupfreq; iup++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < nw) {
                const int t = 32*j + lane;
                const uint x = data[t];

                // One fused multiply-add, written out so that the rounding does not depend on
                // the compiler.
                intensity[t] = fmaf(s[j], float(x), o[j]);
                good[j] = good[j] && (x != 0) && (x != 255);
            }
        }

        data += nt;
        intensity += i_fstride;
    }

    #pragma unroll
    for (int j = 0; j < 4; j++) {
        if (j < nw) {
            // Bit L of the ballot is the predicate of lane L, which has time sample 32*j + L.
            const uint word = __ballot_sync(0xffffffffU, good[j]);
            if (lane == j)
                rfi_mask[j] = word;
        }
    }
}


// -------------------------------------------------------------------------------------------------
//
// Constructor


// Validates the geometry and returns nupfreq. (One function rather than several, because most
// of the rules relate two arguments and the message should show both.)
static long _checked_geometry(long nfreq, long nt, long nfreq_coarse, long nt_coarse)
{
    stringstream ss;

    if ((nfreq < 1) || (nt < 1) || (nfreq_coarse < 1) || (nt_coarse < 1))
        ss << "expected positive (nfreq, nt, nfreq_coarse, nt_coarse), got ("
           << nfreq << ", " << nt << ", " << nfreq_coarse << ", " << nt_coarse << ")";

    else if ((nfreq % nfreq_coarse) != 0)
        ss << "nfreq (" << nfreq << ") is not a multiple of nfreq_coarse (" << nfreq_coarse
           << "), so nupfreq is not an integer";

    else if (nt != 16 * nt_coarse)
        ss << "expected nt == 16*nt_coarse, got nt=" << nt << " and nt_coarse=" << nt_coarse
           << " (nt_per_packet = " << (double(nt) / double(nt_coarse)) << "). This kernel"
           << " requires nt_per_packet == 16, as AssembledChunk's decode methods do: the"
           << " parser accepts any value, only the kernels are specialized";

    else if ((nt % 32) != 0)
        ss << "expected nt to be a multiple of 32 (the number of time samples per word of the RFI"
           << " mask), got nt=" << nt;

    else
        return nfreq / nfreq_coarse;

    throw runtime_error("ChimeDequantizationKernel: " + ss.str());
}


static long _checked_warps(long warps_per_block)
{
    if ((warps_per_block != 4) && (warps_per_block != 8)
        && (warps_per_block != 16) && (warps_per_block != 32)) {
        stringstream ss;
        ss << "ChimeDequantizationKernel: warps_per_block=" << warps_per_block
           << " is not supported (expected 4, 8, 16 or 32)";
        throw runtime_error(ss.str());
    }
    return warps_per_block;
}


ChimeDequantizationKernel::ChimeDequantizationKernel(long nfreq_, long nt_, long nfreq_coarse_,
                                                     long nt_coarse_, long warps_per_block_) :
    nfreq(nfreq_),
    nt(nt_),
    nfreq_coarse(nfreq_coarse_),
    nt_coarse(nt_coarse_),
    nupfreq(_checked_geometry(nfreq_, nt_, nfreq_coarse_, nt_coarse_)),
    warps_per_block(_checked_warps(warps_per_block_))
{ }


// -------------------------------------------------------------------------------------------------
//
// launch()


// Checks one output array, which should have shape (nrows, ncols). Written out rather than
// xassert-ed because all outputs go through the same code: an xassert would report a line number
// that does not say which array was wrong.
template<typename T>
static void _check_output(const Array<T> &arr, const char *name, long nrows, long ncols)
{
    stringstream ss;

    if ((arr.ndim != 2) || (arr.shape[0] != nrows) || (arr.shape[1] != ncols))
        ss << name << ": expected shape (" << nrows << ", " << ncols << "), got " << arr.shape_str();

    else if (arr.strides[1] != 1)
        ss << name << ": expected a contiguous time axis (stride 1), got stride "
           << arr.strides[1];

    // The frequency stride is otherwise free -- that is the point of the array being only
    // partially contiguous -- but a smaller stride would make consecutive rows overlap, and
    // the kernel's warps would then race to write the same elements.
    else if (arr.strides[0] < ncols)
        ss << name << ": frequency stride " << arr.strides[0] << " is smaller than the row length "
           << ncols << ", so its rows overlap";

    else if (!arr.on_gpu())
        ss << name << ": expected an array in GPU memory";

    else
        return;

    throw runtime_error("ChimeDequantizationKernel: " + ss.str());
}


void ChimeDequantizationKernel::launch(Array<float> &intensity, Array<uint> &rfi_mask,
                                       const Array<float> &scales, const Array<float> &offsets,
                                       const Array<uint8_t> &data, float scale,
                                       cudaStream_t stream) const
{
    _check_output(intensity, "intensity", nfreq, nt);
    _check_output(rfi_mask, "rfi_mask", nfreq_coarse, nt/32);

    // A partial overlap is the caller's responsibility: there is nothing cheap to check.
    xassert((void *) intensity.data != (void *) rfi_mask.data);

    xassert_shape_eq(scales, ({nfreq_coarse, nt_coarse}));
    xassert_shape_eq(offsets, ({nfreq_coarse, nt_coarse}));
    xassert_shape_eq(data, ({nfreq, nt}));
    xassert(scales.is_fully_contiguous());
    xassert(offsets.is_fully_contiguous());
    xassert(data.is_fully_contiguous());
    xassert(scales.on_gpu());
    xassert(offsets.on_gpu());
    xassert(data.on_gpu());

    const long nwarps = nfreq_coarse * ((nt + 127) / 128);
    const long nblocks = (nwarps + warps_per_block - 1) / warps_per_block;
    const dim3 nthreads(32, warps_per_block);

    xassert_lt(nblocks, 1L << 31);

    chime_dequantize_kernel <<< nblocks, nthreads, 0, stream >>>
        (intensity.data, rfi_mask.data, scales.data, offsets.data, data.data,
         nt, nt_coarse, intensity.strides[0], rfi_mask.strides[0],
         int(nupfreq), scale, nwarps);

    CUDA_PEEK("chime_dequantize_kernel");
}


// -------------------------------------------------------------------------------------------------
//
// time_selected()


void ChimeDequantizationKernel::time_selected()
{
    // The production CHIME geometry: AssembledChunks with 16384 fine channels from 1024 coarse
    // ones, and 1024 time samples. Four chunks are decoded into consecutive windows of one
    // (nfreq, 4096) pipeline block. (One chunk's output would fit in an L40S's 96 MB L2 cache,
    // and the block's does not, so the numbers are DRAM bandwidth.)
    const long nfreq = 16384, nt = 1024, nfreq_coarse = 1024, nt_coarse = 64, block_nt = 4096;
    const long nchunks = block_nt / nt;

    const vector<long> warp_counts = { 4, 8, 16, 32 };
    const int niter_timing = 20;

    Array<uint8_t> data({nfreq, nt}, af_gpu | af_zero);
    Array<float> scales({nfreq_coarse, nt_coarse}, af_gpu | af_zero);
    Array<float> offsets({nfreq_coarse, nt_coarse}, af_gpu | af_zero);
    Array<float> block_i({nfreq, block_nt}, af_gpu | af_zero);
    Array<uint> block_m({nfreq_coarse, block_nt/32}, af_gpu | af_zero);

    // The whole traffic of the kernel, per block: the data and the coarse arrays in, the
    // intensity and the mask out.
    {
        const double coarse_bytes = 8.0 * nfreq_coarse * nt_coarse;
        const double nbytes = nchunks * (5.0*nfreq*nt + coarse_bytes) + 4.0*block_m.size;

        cout << "\nChimeDequantizationKernel::time_selected()\n"
             << "    " << nchunks << " chunks of shape (nfreq, nt) = (" << nfreq << ", " << nt << ") into a ("
             << nfreq << ", " << block_nt << ") block, traffic = " << (nbytes / 1.0e9) << " GB per block" << endl;

        for (long W: warp_counts) {
            ChimeDequantizationKernel k(nfreq, nt, nfreq_coarse, nt_coarse, W);
            KernelTimer kt(niter_timing, 1);
            double dt = 0.0;

            while (kt.next()) {
                for (long i = 0; i < nchunks; i++) {
                    Array<float> slice_i = block_i.slice(1, i*nt, (i+1)*nt);
                    Array<uint> slice_m = block_m.slice(1, i*nt/32, (i+1)*nt/32);
                    k.launch(slice_i, slice_m, scales, offsets, data, 1.0f, kt.stream);
                }
                if (kt.warmed_up)
                    dt = kt.dt;
            }

            cout << "    warps_per_block = " << W
                 << ":  dt = " << (dt * 1.0e3) << " ms per block"
                 << ",  bandwidth = " << (nbytes / dt / 1.0e9) << " GB/s" << endl;
        }
    }

    // For comparison: most of the traffic is the stores of the intensity, so nothing can be faster
    // than a memset of that array.
    {
        const size_t nbytes = 4 * block_i.size;
        KernelTimer kt(niter_timing, 1);
        double dt = 0.0;

        while (kt.next()) {
            CUDA_CALL(cudaMemsetAsync(block_i.data, 0, nbytes, kt.stream));
            if (kt.warmed_up)
                dt = kt.dt;
        }

        cout << "    cudaMemsetAsync of the intensity, for comparison:  dt = " << (dt * 1.0e3) << " ms"
             << ",  bandwidth = " << (nbytes / dt / 1.0e9) << " GB/s" << endl;
    }
}


}}  // namespace pirate::chimefrb
