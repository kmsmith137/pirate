#ifndef _PIRATE_CHIMEFRB_CLIPPER_BASE_HPP
#define _PIRATE_CHIMEFRB_CLIPPER_BASE_HPP

#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "ClipperAxis.hpp"
#include "Transform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// GpuClipperBase: what the chimefrb clippers have in common -- axis, (Df, Dt), the per-row
// wrms statistic, the chunking, and the scratch layout -- on top of GpuTransform
// (Transform.hpp), which supplies the array geometry and the checked launch(). Not a
// transform on its own: GpuIntensityClipper and GpuStdDevClipper derive from it, each
// adding its own threshold and its own final kernel(s).
//
// A clipper only reads the intensity, and modifies the RFI mask (rfi_mask.hpp) by clearing
// bits. The mask must have the same frequency resolution as the intensity (nfreq_rfi == nfreq),
// so nfreq_rfi is not a constructor argument.
//
// The statistic is two steps, shared by both clippers. A good sample has weight 1, and a masked
// sample has weight 0.
//
//   1. If (Df,Dt) != (1,1), GpuWiDownsamplingKernel::launch_masked() downsamples the intensity,
//      and turns the mask into float32 weights: the number of good samples in each cell. Then,
//      if axis == FREQ, the result is transposed, since the statistic wants a contiguous
//      frequency column. (Transposing the small downsampled pair, rather than downsampling a
//      second time with transpose=true, is bit-identical and reads the full-resolution
//      intensity once instead of twice.) If (Df,Dt) == (1,1), the transpose is of the
//      full-resolution intensity and of the mask bits.
//   2. GpuWrmsKernel on the resulting array viewed as (R, L): launch() if step 1 made float32
//      weights, and otherwise launch_masked(). The three axes differ only in the reshape: one
//      row per downsampled frequency (TIME), per downsampled time sample (FREQ), or per beam
//      (NONE).
//
// CHUNKING. The old code applies each clipper to one 'nt_chunk' block of the stream at a
// time, and the result does depend on where those boundaries fall. Here a clipper's chunk is
// the whole block it is given: its statistics cover all nt_padded samples, the postpadding
// included (see GpuTransform). So it reproduces an old clipper whose nt_chunk is the block
// length when nt_postpadding = 0 -- the production RFI chain, whose clippers all have nt_chunk
// = 4096, runs at nt_unpadded = 4096 -- and with a postpadding, its statistics also see the
// nt_postpadding samples after the block. There is no 'nt_chunk' parameter: the block length is
// the caller's (in a chain file, the root key nt_unpadded). Processing several chunks in one
// launch is not implemented: for ClipperAxis::TIME the rows would just regroup, but for
// ClipperAxis::FREQ GpuStdDevClipper pools its variances per (beam, chunk), and
// ClipperAxis::NONE has sub-planes strided in frequency that GpuWrmsKernel cannot view as
// rows. The numpy references (ReferenceIntensityClipper, ReferenceStdDevClipper) implement
// nt_padded = N*nt_chunk, so those semantics are pinned down and tested.
//
// Not constructible on its own (the constructor is protected), and adds no virtual
// functions of its own: the virtual legacy_launch_checked() that the clippers override is
// GpuTransform's.

struct GpuClipperBase : public GpuTransform
{
    // Inherited from GpuTransform: class_name, nbeams, nfreq, nt_unpadded, nt_postpadding, nt_padded
    // (the full-resolution array shape is (nbeams, nfreq, nt_padded)), nfreq_rfi (== nfreq),
    // scratch_nelts, and launch().
    const ClipperAxis axis;
    const long Df, Dt;             // downsampling factors
    const long niter;              // TOTAL passes of the statistic (1 for GpuStdDevClipper)
    const double iter_sigma;       // the statistic's refinement threshold; unused at niter=1
    const bool two_pass;           // the stabler two-pass form of the statistic's first pass

    // Derived geometry. Public because the unit tests rebuild steps 1-2 from
    // GpuWiDownsamplingKernel and GpuWrmsKernel, and compare -- which is how rf_kernels'
    // own tests check the clippers.
    const long F_ds, T_ds;         // nfreq/Df, nt_padded/Dt
    const long wrms_L;             // samples per statistic row
    const long wrms_R;             // statistic rows: nbeams*F_ds (TIME), nbeams*T_ds (FREQ), nbeams (NONE)

    // scratch_nelts (inherited) covers the downsampled and transposed arrays, the (mean, var)
    // outputs, and GpuWrmsKernel's own scratch. Never zero: (mean, var) always live there. A chain
    // should allocate the max over its transforms once and share one array.

protected:
    // 'class_name' prefixes every exception message, so that a caller sees "GpuStdDevClipper:
    // ..." rather than "GpuClipperBase: ...".
    //
    // Throws on: nfreq % (32*Df) != 0 or nt_padded % (32*Dt) != 0 (the 32 is
    // GpuWiDownsamplingKernel's output tile size, and the clip kernels' warp width); Df < 1;
    // Dt < 1; niter < 1; iter_sigma < 0; and whatever GpuTransform throws on (nbeams or nfreq
    // < 1, the time geometry). The derived class checks its own parameters.
    GpuClipperBase(const char *class_name, long nbeams, long nfreq, long nt_unpadded,
                   long nt_postpadding, ClipperAxis axis, long Df, long Dt, long niter,
                   double iter_sigma, bool two_pass);

    // The per-launch workspace of steps 1-2. Filled by _carve_statistic(), which is the ONLY
    // description of the layout: the constructor runs it in sizing mode to get scratch_nelts,
    // _launch_statistic() runs it in carving mode to get the sub-arrays. See ScratchLayout in
    // Transform.hpp. Note the layout is CONDITIONAL -- the pieces a configuration does not
    // need are empty Arrays, and cost nothing -- which is exactly why writing it once matters.
    struct StatisticScratch {
        ksgpu::Array<float> cell_i, cell_w;   // (nbeams, F_ds, T_ds); empty unless (Df,Dt) != (1,1)
        ksgpu::Array<float> stat_i;           // (nbeams, T_ds, F_ds); empty unless axis == FREQ
        ksgpu::Array<float> stat_w;           // same shape; empty unless axis == FREQ and (Df,Dt) != (1,1)
        ksgpu::Array<uint> stat_mask;         // (nbeams, T_ds, F_ds/32); empty unless axis == FREQ and (Df,Dt) == (1,1)
        ksgpu::Array<float> mean, var;        // (wrms_R,)
        ksgpu::Array<float> wrms;             // GpuWrmsKernel's own; empty on the shared-memory path
    };

    StatisticScratch _carve_statistic(ScratchLayout &lay) const;

    // What steps 1-2 leave behind. 'mean' and 'var' are views into the caller's scratch;
    // 'cell_i' is the UNTRANSPOSED downsampled intensity, which the clip kernels read,
    // and IS 'intensity' when (Df,Dt) == (1,1).
    struct StatisticOutputs {
        ksgpu::Array<float> cell_i;    // (nbeams, F_ds, T_ds)
        ksgpu::Array<float> mean;      // (wrms_R,)
        ksgpu::Array<float> var;       // (wrms_R,)
    };

    // Launches steps 1-2 on 'stream', without synchronizing. Called from the clippers'
    // legacy_launch_checked(), so the arguments have already been checked by
    // GpuTransform::launch(), and 'scratch' holds exactly scratch_nelts elements.
    StatisticOutputs _launch_statistic(const ksgpu::Array<float> &intensity,
                                       const ksgpu::Array<uint> &rfi_mask,
                                       ksgpu::Array<float> &scratch,
                                       cudaStream_t stream) const;
};


#ifdef __CUDACC__

// clipper_row(): the statistic row that downsampled cell (b, f_ds, t_ds) belongs to --
// the inverse of the (R, L) view described above. Must stay in sync with the reshape in
// GpuClipperBase::_launch_statistic().
__device__ __forceinline__ long clipper_row(int axis, long b, long f_ds, long t_ds,
                                            long F_ds, long T_ds)
{
    if (axis == int(ClipperAxis::TIME))
        return b*F_ds + f_ds;
    if (axis == int(ClipperAxis::FREQ))
        return b*T_ds + t_ds;
    return b;
}

#endif  // __CUDACC__


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_CLIPPER_BASE_HPP
