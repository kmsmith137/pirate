#ifndef _PIRATE_CHIMEFRB_CLIPPER_BASE_HPP
#define _PIRATE_CHIMEFRB_CLIPPER_BASE_HPP

#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "ClipperAxis.hpp"
#include "../vibe_coded/PipelineTransform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif

using namespace vibe_coded;


// GpuClipperBase: what the chimefrb clippers have in common -- axis, (Df, Dt), the per-row
// wrms statistic, the window in time, and the scratch arrays -- on top of PipelineTransform
// (vibe_coded/PipelineTransform.hpp), which supplies the array geometry and the checked launch(). Not a
// transform on its own: GpuIntensityClipper and GpuStdDevClipper derive from it, each
// adding its own threshold and its own final kernel(s).
//
// A clipper only reads the intensity, and modifies the RFI mask (vibe_coded/rfi_mask.hpp) by clearing
// bits. The mask must have the same frequency resolution as the intensity (nfreq_coarse == nfreq),
// so nfreq_coarse is not a constructor argument.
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
// THE WINDOW. The old code applies each clipper to windows of 'nt_chunk' samples of the stream,
// one at a time, and the result does depend on where their boundaries fall. Here a clipper's window
// is the whole array that it is given, the chunk and its postpadding: its statistics cover all
// nt_padded samples (see PipelineTransform). So it reproduces an old clipper whose nt_chunk is
// equal to nt_unpadded when nt_postpadding = 0 -- the production RFI chain, whose clippers all have
// nt_chunk = 4096, runs at nt_unpadded = 4096 -- and with a postpadding, its statistics also see the
// nt_postpadding samples after the chunk. There is no 'nt_window' parameter: the window follows
// from the chunk length and the postpadding, which are the caller's (nt_unpadded and nt_postpadding
// in a pipeline file). Processing several windows in one launch is not implemented: for
// ClipperAxis::TIME the rows would just regroup, but for ClipperAxis::FREQ GpuStdDevClipper pools
// its variances per (beam, window), and ClipperAxis::NONE has sub-planes strided in frequency that
// GpuWrmsKernel cannot view as rows. The numpy references (ReferenceIntensityClipper,
// ReferenceStdDevClipper) implement nt_padded = N*nt_window, so those semantics are pinned down and
// tested.
//
// Not constructible on its own (the constructor is protected), and adds no virtual
// functions of its own: the virtual launch_checked() that the clippers override is
// PipelineTransform's.

struct GpuClipperBase : public PipelineTransform
{
    // Inherited from PipelineTransform: class_name, nbeams, nfreq, nt_unpadded, nt_postpadding, nt_padded
    // (the full-resolution array shape is (nbeams, nfreq, nt_padded)), nfreq_coarse (== nfreq), and
    // launch().
    const ClipperAxis axis;
    const long Df, Dt;             // downsampling factors
    const long niter;              // TOTAL passes of the statistic (1 for GpuStdDevClipper)
    const double iter_sigma;       // the statistic's refinement threshold; unused at niter=1
    const bool two_pass;           // the stabler two-pass form of the statistic's first pass

    // Derived geometry. Public because the unit tests rebuild steps 1-2 from
    // GpuWiDownsamplingKernel and GpuWrmsKernel, and compare -- which is how rf_kernels'
    // own tests check the clippers.
    const long T_ds;               // nt_padded/Dt

    // The rest of the derived geometry, known after initialize().
    long F_ds = 0;                 // nfreq/Df
    long wrms_L = 0;               // samples per statistic row
    long wrms_R = 0;               // statistic rows: nbeams*F_ds (TIME), nbeams*T_ds (FREQ), nbeams (NONE)

    // Throws if nfreq % (32*Df) != 0, or if nfreq_coarse != nfreq. Declares the scratch arrays below, which are all that the
    // clippers need.
    void initialize_checked(PipelineContext &ctx) override;

protected:
    // 'class_name' prefixes every exception message, so that a caller sees "GpuStdDevClipper:
    // ..." rather than "GpuClipperBase: ...".
    //
    // Throws on: nt_padded % (32*Dt) != 0 (the 32 is GpuWiDownsamplingKernel's output tile size, and the clip kernels' warp
    // width); Df < 1; Dt < 1; niter < 1; iter_sigma < 0; and whatever PipelineTransform throws on (the time geometry). The derived class
    // checks its own parameters.
    GpuClipperBase(const char *class_name, const Params &params, ClipperAxis axis, long Df, long Dt, long niter,
                   double iter_sigma, bool two_pass);

    // Scratch arrays of steps 1-2. Those with a condition are only declared if it holds.
    PipelineArray<float> pa_cell_i;       // (nbeams, F_ds, T_ds), if (Df,Dt) != (1,1)
    PipelineArray<float> pa_cell_w;       // same
    PipelineArray<float> pa_stat_i;       // (nbeams, T_ds, F_ds), if axis == FREQ
    PipelineArray<float> pa_stat_w;       // (nbeams, T_ds, F_ds), if axis == FREQ and (Df,Dt) != (1,1)
    PipelineArray<uint> pa_stat_mask;     // (nbeams, T_ds, F_ds/32), if axis == FREQ and (Df,Dt) == (1,1)
    PipelineArray<float> pa_mean;         // (nbeams, wrms_R/nbeams)
    PipelineArray<float> pa_var;          // same
    PipelineArray<float> pa_wrms;         // GpuWrmsKernel's own. Has size zero on the shared-memory path.

    // What steps 1-2 leave behind. 'mean' and 'var' are scratch arrays, flattened;
    // 'cell_i' is the UNTRANSPOSED downsampled intensity, which the clip kernels read,
    // and IS 'intensity' when (Df,Dt) == (1,1).
    struct StatisticOutputs {
        ksgpu::Array<float> cell_i;    // (nbeams, F_ds, T_ds)
        ksgpu::Array<float> mean;      // (wrms_R,)
        ksgpu::Array<float> var;       // (wrms_R,)
    };

    // Launches steps 1-2 on 'stream', without synchronizing. Called from the clippers'
    // launch_checked(), so the arguments have already been checked by PipelineTransform::launch().
    StatisticOutputs _launch_statistic(const ksgpu::Array<float> &intensity,
                                       const ksgpu::Array<uint> &rfi_mask,
                                       PipelineContext &ctx,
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
