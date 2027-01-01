#ifndef _PIRATE_CHIMEFRB_BAD_CHANNEL_MASK_HPP
#define _PIRATE_CHIMEFRB_BAD_CHANNEL_MASK_HPP

#include <cstdint>
#include <utility>
#include <vector>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "../vibe_coded/PipelineTransform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif

using namespace vibe_coded;


// GpuBadChannelMask: masks whole frequency channels. A port of rf_pipelines::badchannel_mask,
// which the old CHIME FRB search used at the start of its RFI chain to remove channels known in
// advance to be bad.
//
// As in the old transform, the channels are given as a list of (lo, hi) frequency ranges in
// MHz. The band is that of the dedispersion config, with channel 0 at the top. Ranges are clipped to it, and a range
// outside the band does nothing. So one list of ranges can be used with different bands.
// The constructor converts the ranges to a per-channel 'keep' array with the old code's
// arithmetic. The docstring of badchannel_keep(), its python version in
// pirate_frb/chimefrb/ReferenceBadChannelMask.py, states the rule, and where it differs from the old
// code. The unit test checks that the two agree.
//
// The channels are those of the RFI MASK (vibe_coded/rfi_mask.hpp), not of the intensity. If the mask is
// coarser (nfreq_coarse < nfreq), then a mask channel that is only partly inside a range is masked
// in full, so more of the band is masked than the ranges cover.
//
// The kernel writes only the masked channels, so its cost is proportional to their number. The
// intensity is never touched: it is a launch() argument only because every transform
// takes the same arguments (see PipelineTransform in vibe_coded/PipelineTransform.hpp). The transform declares no arrays.
//
// See notes/chimefrb.md for the porting rules this class follows.

struct GpuBadChannelMask : public PipelineTransform
{
    // The masked channels are cleared over all nt_padded samples. No optional member of 'params' is used.
    //
    // 'mask_ranges' are (lo, hi) pairs in MHz, each with lo < hi, in any order; overlaps are
    // fine.
    //
    // Throws on whatever PipelineTransform throws on; on a range with lo >= hi; and on an
    // unsupported warps_per_block.
    //
    // 'warps_per_block' is a performance knob, not a semantic one: it must not change the
    // result. Must be 4, 8, 16 or 32.
    //
    // The default is the smallest. A warp owns one channel, and masked channels usually come
    // in contiguous runs, so a large block piles a whole run's work onto a few SMs. On an
    // L40S, at 8 beams of 1024 channels, every setting takes 3.3 to 4.1 us on each mask that
    // time_selected() tries, little more than a cudaMemset of the whole mask (3.6 us), so the
    // choice hardly matters there. Run time_selected() on a new GPU before assuming it still
    // holds.
    GpuBadChannelMask(const Params &params,
                      const std::vector<std::pair<double,double>> &mask_ranges,
                      long warps_per_block = 4);

    const std::vector<std::pair<double,double>> mask_ranges;   // MHz, as given
    const long warps_per_block;                                // 4, 8, 16 or 32

    // Known after initialize(), since they depend on the channels and the band.
    long nmasked = 0;                                          // number of mask channels with keep == 0
    ksgpu::Array<uint8_t> keep;                                // shape (nfreq_coarse,), IN GPU MEMORY, 0 or 1

    void initialize_checked(PipelineContext &ctx) override;

    // launch_checked(): asynchronously launch the kernel, and return without synchronizing
    // the stream. Called by PipelineTransform::launch(), which checks the arguments first.
    //
    //   intensity   shape (nbeams, nfreq, nt_padded), float32, fully contiguous, in GPU memory.
    //               Never touched.
    //
    //   rfi_mask    shape (nbeams, nfreq_coarse, nt_padded/32), uint32 (vibe_coded/rfi_mask.hpp). MODIFIED IN
    //               PLACE: every bit of a masked channel is cleared, and no other bit changes.
    //
    // When nmasked == 0, returns without launching.
    void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        PipelineContext &ctx, cudaStream_t stream) const override;

    // Static timing function (called via 'python -m pirate_frb time --cfrb').
    // Times the kernel at the production array size, for masks from one channel to all of
    // them, at every supported warps_per_block.
    static void time_selected();
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_BAD_CHANNEL_MASK_HPP
