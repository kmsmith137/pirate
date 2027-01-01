#ifndef _PIRATE_VIBE_CODED_WI_DOWNSAMPLING_KERNEL_HPP
#define _PIRATE_VIBE_CODED_WI_DOWNSAMPLING_KERNEL_HPP

#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// GpuWiDownsamplingKernel: reduces an (intensity, weights) pair by a factor Df in frequency
// and Dt in time, using the normalization of the old CHIME FRB search:
//
//    out_w = sum of the cell's weights          <--- SUM, not mean
//    out_i = (sum of w*i) / out_w,  or 0 where out_w <= 0
//
// The "sum, not mean" is worth flagging, because the old code has both conventions in
// it: rf_kernels::wi_downsampler (which this class ports) sums, and the python helper
// rf_pipelines.utils.wi_downsample() takes the mean, so the two differ by a factor
// (Df*Dt). The clippers downstream consume the summed convention.
//
// One thing the old kernel does not have: 'transpose' writes the output with frequency
// as the fastest-varying axis. The clippers want the downsampled data in both layouts
// -- a frequency-axis statistic wants a contiguous frequency column, and applying the
// resulting mask wants contiguous time -- so a caller may run this kernel twice on the
// same source arrays, once each way.
//
//
// One deliberate divergence from rf_kernels, in a don't-care slot. Where a cell's
// weights sum to zero the downsampled intensity is undefined (every consumer multiplies
// it by that zero weight), and the two codes fill it differently: rf_kernels' general
// path writes 0, but it short-circuits (Df,Dt)=(1,1) to a memcpy, which passes the
// intensity through untouched. This class writes 0 in every case -- one rule instead of
// two, and a consumer that forgets to check the weight sees zeros rather than stale
// intensity. misc/chimefrb/spot_checks/rfi_wi_downsample/ is the spot test that measures this.
//
// Where a cell HAS weight, (Df,Dt) = (1,1) is exact: the intensity is copied through bit for
// bit, as rf_kernels' memcpy does, rather than computed as (w*i)/w, which rounds to within an
// ulp of i but not always to i. The clippers in pirate::chimefrb depend on this: their
// ClipperAxis::FREQ path transposes with (1,1,true), and its statistic must see exactly the values
// that a ClipperAxis::TIME statistic sees on pre-transposed input.
//
// There are two ways to pass the weights: launch() takes a float32 array, and launch_masked()
// takes a bit-packed RFI mask (rfi_mask.hpp), where a good sample has weight 1 and a masked
// sample has weight 0. The results are the same, bit for bit.
//
// (Df, Dt) and the array shapes are runtime, so there is no table of supported
// configurations: the constructor just checks the divisibility rules in launch().
//
// See notes/chimefrb.md for the porting rules this class follows.

struct GpuWiDownsamplingKernel
{
    // Throws on Df < 1, Dt < 1, or an unsupported warps_per_block. Also throws on
    // (Df, Dt, transpose) = (1, 1, false), which is the identity: a caller should use
    // its input array directly rather than pay for a full copy.
    //
    // 'warps_per_block' is a performance knob, not a semantic one. The kernel always
    // works on a 32-by-32 tile of output cells; this says how many warps share a tile,
    // so each thread handles (32 / warps_per_block) cells. Must be 4, 8, 16 or 32, and
    // must not change the result.
    //
    // The default is the largest value because that is what measures fastest, or within
    // 1.2% of fastest, on an L40S at every configuration the old RFI chain uses, in both
    // launch() and launch_masked() -- and fastest by 5% on the pure transpose. Run
    // time_selected() on a new GPU before assuming it still holds.
    GpuWiDownsamplingKernel(long Df, long Dt, bool transpose, long warps_per_block = 32);

    const long Df;                // frequency downsampling factor
    const long Dt;                // time downsampling factor
    const bool transpose;         // if true, output axes are (beam, time, freq)
    const long warps_per_block;   // 4, 8, 16 or 32

    // launch(): asynchronously launch the kernel, and return without synchronizing the
    // stream. Note: stream=NULL is allowed, but is not the default.
    //
    // Shapes, with B = beams, F = input frequency channels, T = input time samples, and
    // (F_ds, T_ds) = (F/Df, T/Dt). All four arrays are float32, fully contiguous, and in
    // GPU memory. The output arrays must not alias the input arrays -- in particular,
    // (Df, Dt) = (1, 1) with transpose=true is a pure transpose, and does NOT work in
    // place.
    //
    //   out_i    shape (B, F_ds, T_ds) if !transpose, else (B, T_ds, F_ds).
    //            Downsampled intensity (see the class comment). Fully overwritten.
    //
    //   out_w    same shape as out_i. Downsampled weights. Fully overwritten.
    //
    //   in_i     shape (B, F, T). Intensity. Read only.
    //
    //   in_w     shape (B, F, T). Weights, which must be >= 0. This is not checked in
    //            the inner loop: negative weights would break the "a sum of weights is
    //            zero iff every weight is zero" property that out_i's guarded divide
    //            relies on.  Read only.
    //
    //   stream   CUDA stream.
    //
    // B, F and T are taken from the array shapes, and must satisfy
    // F % (32*Df) == 0 and T % (32*Dt) == 0 (the 32 is the output tile size).
    void launch(ksgpu::Array<float> &out_i,
                ksgpu::Array<float> &out_w,
                const ksgpu::Array<float> &in_i,
                const ksgpu::Array<float> &in_w,
                cudaStream_t stream) const;

    // launch_masked(): launch(), with a bit-packed RFI mask in place of the weights. Equal to
    // launch() with weight 1 at good samples and 0 at masked ones, bit for bit, except that the
    // intensity at a masked sample can be anything, including NaN. Throws if 'transpose' is
    // true: that case is not implemented.
    //
    //   out_w      shape (B, F_ds, T_ds), float32. The number of good samples in each cell. Can
    //              be an empty array, if the caller does not need it.
    //
    //   rfi_mask   shape (B, nfreq_coarse, T/32), uint32, fully contiguous, in GPU memory. The
    //              format is in rfi_mask.hpp. Any nfreq_coarse that divides F is allowed, and it
    //              need not be related to Df. Read only.
    //
    // The other arguments, and the rules for F and T, are those of launch().
    void launch_masked(ksgpu::Array<float> &out_i,
                       ksgpu::Array<float> &out_w,
                       const ksgpu::Array<float> &in_i,
                       const ksgpu::Array<uint> &rfi_mask,
                       cudaStream_t stream) const;

    // Static timing function (called via 'python -m pirate_frb time --vibe').
    // Times launch(), and launch_masked() where it is implemented, for the
    // (Df, Dt, transpose) configurations used by the old search's production
    // RFI chain, at every supported warps_per_block, and reports the memory bandwidth
    // achieved. Every byte of every array is touched exactly once, so the reported
    // bandwidth is directly comparable to the GPU's peak.
    static void time_selected();
};


}}  // namespace pirate::vibe_coded

#endif  // _PIRATE_VIBE_CODED_WI_DOWNSAMPLING_KERNEL_HPP
