#ifndef _PIRATE_CHIMEFRB_INTENSITY_CLIPPER_HPP
#define _PIRATE_CHIMEFRB_INTENSITY_CLIPPER_HPP

#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "ClipperBase.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// GpuIntensityClipper: masks samples that sit more than 'sigma' standard deviations from the
// mean of the good samples. A port of rf_kernels::intensity_clipper, which is the
// old CHIME FRB search's principal RFI flagger (48 of its production chain's 120 nodes).
//
// Three steps, of which only the last is this class's own code:
//
//   1-2. The per-row mean and variance of the good samples, computed by GpuClipperBase:
//        downsample by (Df, Dt), transpose if axis == FREQ, then GpuWrmsKernel at
//        (niter, iter_sigma).
//   3.   intensity_clip: mask every downsampled cell with |I_ds - mean| >= sigma*sqrt(var),
//        i.e. clear the RFI mask bits of all its Df*Dt full-resolution samples.
//
// Three things are worth knowing before calling it:
//
//   - 'sigma' and 'iter_sigma' are DIFFERENT NUMBERS. sigma is the final clip; iter_sigma
//     is used inside the statistic's refinements. In the production chain they are 5 and
//     3. Confusing them is the easiest mistake available in this transform, and it
//     produces a plausible-looking result.
//
//   - A row whose variance was rejected (var == 0) gets thresh == 0, and the strict '<'
//     in wrms_survives() then masks EVERY sample in the row, including samples exactly at
//     the mean. That is intentional in the original: no usable statistic means no usable
//     data.
//
//   - CHUNKING: the statistics cover the whole block, all nt_padded samples, as for every
//     GpuClipperBase; see the chunking note in ClipperBase.hpp. ReferenceIntensityClipper
//     implements nt_padded = N*nt_chunk.
//
// Nothing here is stateful ACROSS chunks: no ring buffers, no lag buffers, no carry-over
// of any kind. See notes/chimefrb.md for the porting rules this class follows.

struct GpuIntensityClipper : public GpuClipperBase
{
    // (nbeams, nfreq, nt_unpadded + nt_postpadding) is the full-resolution array shape, fixed
    // at construction (see GpuTransform for the two time lengths). The statistics cover all
    // nt_padded samples (ClipperBase.hpp). The old code has no beam axis.
    //
    // Throws on sigma < 0 or an unsupported warps_per_block, and on everything
    // GpuClipperBase checks: nfreq % (32*Df) != 0 or nt_padded % (32*Dt) != 0; nbeams < 1;
    // Df < 1; Dt < 1; niter < 1; iter_sigma < 0; the time geometry (GpuTransform).
    //
    // 'sigma' is the FINAL clip threshold, in units of the row's rms.
    // 'iter_sigma' is the threshold used BY THE STATISTIC'S REFINEMENTS, in the same
    // units. Ignored when niter == 1. Unlike rf_kernels::intensity_clipper, 0 has no
    // special meaning here (there it means "use sigma"): GpuWrmsKernel already gives 0 a
    // meaning of its own, and one value meaning two things in adjacent classes is worse
    // than making the caller say what it wants.
    // 'niter' counts TOTAL passes of the statistic, so niter == 1 means no refinement.
    // 'two_pass' selects the stabler two-pass first pass of the statistic.
    //
    // 'warps_per_block' is a performance knob for the intensity_clip kernel, not a
    // semantic one: it must not change the result. Must be 4, 8, 16 or 32. It does not
    // affect the downsampler or GpuWrmsKernel, which use their own defaults.
    //
    // The default is 16, which is the MIDDLE of the menu -- GpuWiDownsamplingKernel wants 32 and
    // GpuWrmsKernel wants the smallest block on its own menu, and this kernel wants neither.
    // 16 measures within 1.3% of best at every configuration the RFI chain uses, while 32
    // costs up to 26% of the whole transform. Three kernels in one port, three
    // different answers: run time_selected() on a new GPU rather than assuming any of
    // them carries over.
    GpuIntensityClipper(long nbeams, long nfreq, long nt_unpadded, long nt_postpadding,
                        ClipperAxis axis, double sigma, long Df, long Dt, long niter,
                        double iter_sigma, bool two_pass, long warps_per_block = 16);

    const double sigma;            // FINAL clip threshold, in rms units (not iter_sigma)
    const long warps_per_block;    // 4, 8, 16 or 32; intensity_clip only

    // Inherited from GpuClipperBase and GpuTransform: class_name, nbeams, nfreq, nfreq_rfi
    // (== nfreq), nt_unpadded, nt_postpadding, nt_padded, axis, Df, Dt, niter, iter_sigma,
    // two_pass; the derived geometry F_ds, T_ds, wrms_L, wrms_R; scratch_nelts; and launch().

    // legacy_launch_checked(): asynchronously launch the kernels, and return without synchronizing
    // the stream. Called by GpuTransform::launch(), which checks the arguments first.
    //
    // All arrays are fully contiguous, and in GPU memory.
    //
    //   intensity      shape (nbeams, nfreq, nt_padded), float32. Read only, never modified. Can
    //                  be anything, including NaN, where masked.
    //
    //   rfi_mask       shape (nbeams, nfreq, nt_padded/32), uint32 (rfi_mask.hpp). MODIFIED IN
    //                  PLACE: bits are cleared where the clip fires, and no bit is ever set.
    //
    //   bonsai_varest  Unused: empty (uses_variance_estimates is false).
    //
    //   pstate         Unused: pstate_nelts == 0 (no state between blocks).
    //
    //   scratch        1-d, float32, exactly scratch_nelts elements. Contents on entry are ignored
    //                  and on exit are garbage.
    //
    //   beam_id, t0  Unused.
    //
    //   stream         CUDA stream.
    void legacy_launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        ksgpu::Array<float> &bonsai_varest, ksgpu::Array<float> &pstate,
                        ksgpu::Array<float> &scratch, long beam_id, long t0,
                        cudaStream_t stream) const override;

    // Static timing function (called via 'python -m pirate_frb time --cfrb').
    // Times the four configurations the old search's production RFI chain uses, at every
    // supported warps_per_block, and reports bandwidth against the traffic each one is
    // predicted to move.
    static void time_selected();
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_INTENSITY_CLIPPER_HPP
