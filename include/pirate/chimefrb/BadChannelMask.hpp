#ifndef _PIRATE_CHIMEFRB_BAD_CHANNEL_MASK_HPP
#define _PIRATE_CHIMEFRB_BAD_CHANNEL_MASK_HPP

#include <cstdint>
#include <utility>
#include <vector>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "Transform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// GpuBadChannelMask: masks whole frequency channels. A port of rf_pipelines::badchannel_mask,
// which the old CHIME FRB search used at the start of its RFI chain to remove channels known in
// advance to be bad.
//
// As in the old transform, the channels are given as a list of (lo, hi) frequency ranges in
// MHz, together with the band (freq_lo, freq_hi) that the channels span, channel 0 at the top.
// The constructor converts the ranges to a per-channel 'keep' array with the old code's
// arithmetic -- including its quirks, which are stated in the docstring of the python
// transcription of that arithmetic, badchannel_keep() in
// pirate_frb/chimefrb/ReferenceBadChannelMask.py. The unit test checks the two agree.
//
// The channels are those of the RFI MASK (rfi_mask.hpp), not of the intensity. If the mask is
// coarser (nfreq_rfi < nfreq), then a mask channel that is only partly inside a range is masked
// in full, so more of the band is masked than the ranges cover.
//
// The kernel writes only the masked channels, so its cost is proportional to their number. The
// intensity is never touched: it is a launch() argument only because every chimefrb transform
// takes the same arguments (see GpuTransform in Transform.hpp).
//
// See notes/chimefrb.md for the porting rules this class follows.

struct GpuBadChannelMask : public GpuTransform
{
    // (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding) is the geometry of the arrays
    // launch() will be given, as in GpuTransform. The masked channels are cleared over all
    // nt_padded samples.
    //
    // 'mask_ranges' are (lo, hi) pairs in MHz, each with lo < hi, in any order; overlaps are
    // fine. 'freq_range' is (lo, hi) of the band, 400 and 800 for CHIME.
    //
    // Throws on whatever GpuTransform throws on; on a range with lo >= hi, or one that lies
    // entirely outside the band or strictly covers it (the old code refuses both; to mask
    // every channel, pass the band itself); on freq_range with lo >= hi; and on an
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
    GpuBadChannelMask(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded,
                      long nt_postpadding,
                      const std::vector<std::pair<double,double>> &mask_ranges,
                      std::pair<double,double> freq_range,
                      long warps_per_block = 4);

    // Inherited from GpuTransform: nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding,
    // nt_padded (the array geometry), scratch_nelts (always 0: the kernel needs no scratch),
    // pstate_nelts (always 0), and launch().
    const std::vector<std::pair<double,double>> mask_ranges;   // MHz, as given
    const std::pair<double,double> freq_range;                 // (lo, hi) MHz of the band
    const long warps_per_block;                                // 4, 8, 16 or 32
    const long nmasked;                                        // number of mask channels with keep == 0
    const ksgpu::Array<uint8_t> keep;                          // shape (nfreq_rfi,), IN GPU MEMORY, 0 or 1

    // legacy_launch_checked(): asynchronously launch the kernel, and return without synchronizing
    // the stream. Called by GpuTransform::launch(), which checks the arguments first.
    //
    //   intensity      shape (nbeams, nfreq, nt_padded), float32, fully contiguous, in GPU memory.
    //                  Never touched.
    //
    //   rfi_mask       shape (nbeams, nfreq_rfi, nt_padded/32), uint32 (rfi_mask.hpp). MODIFIED IN
    //                  PLACE: every bit of a masked channel is cleared, and no other bit changes.
    //
    //   bonsai_varest  Unused: empty (uses_variance_estimates is false).
    //
    //   pstate         Unused: pstate_nelts == 0 (no state between blocks).
    //
    //   scratch        Unused: scratch_nelts == 0.
    //
    //   beam_id, t0  Unused.
    //
    //   stream         CUDA stream.
    //
    // When nmasked == 0, returns without launching.
    void legacy_launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        ksgpu::Array<float> &bonsai_varest, ksgpu::Array<float> &pstate,
                        ksgpu::Array<float> &scratch, long beam_id, long t0,
                        cudaStream_t stream) const override;

    // Static timing function (called via 'python -m pirate_frb time --cfrb').
    // Times the kernel at the production array size, for masks from one channel to all of
    // them, at every supported warps_per_block.
    static void time_selected();

private:
    // The public constructor validates its arguments, converts the ranges to a host 'keep'
    // array, and delegates here, so that 'nmasked' and 'keep' can both be initialized from
    // one conversion.
    GpuBadChannelMask(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded,
                      long nt_postpadding,
                      const std::vector<std::pair<double,double>> &mask_ranges,
                      std::pair<double,double> freq_range, long warps_per_block,
                      const ksgpu::Array<uint8_t> &host_keep);
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_BAD_CHANNEL_MASK_HPP
