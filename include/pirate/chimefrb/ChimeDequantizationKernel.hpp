#ifndef _PIRATE_CHIMEFRB_CHIME_DEQUANTIZATION_KERNEL_HPP
#define _PIRATE_CHIMEFRB_CHIME_DEQUANTIZATION_KERNEL_HPP

#include <cstdint>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// ChimeDequantizationKernel: turns one AssembledChunk's raw arrays into the (intensity,
// rfi_mask) pair the ported RFI chain runs on, on the GPU.
//
//   intensity[f,t] = (scales[ifc,itc] * scale) * data[f,t] + (offsets[ifc,itc] * scale)
//
//   rfi_mask: sample t of coarse channel ifc is good if data[f,t] is neither 0 nor 255, in EVERY
//   fine channel f of the coarse channel
//
// where ifc = f/nupfreq and itc = t/16. The data values 0 and 255 mean that the sample is
// missing. 'scale' is the CHIME L1 server's 'intensity_prescale' (1e-4 in production), applied
// the way its decode applied it: the two products are rounded to float32 first, then one fused
// multiply-add. With scale = 1 the products are exact and nothing changes.
//
// The mask is bit-packed, in the format of rfi_mask.hpp, at the COARSE frequency resolution. So
// one missing fine channel masks its whole coarse channel. (In CHIME's data files, the fine
// channels of a coarse channel are missing together.) The intensity does not depend on this: every
// sample gets its decoded value, missing or not.
//
// This is the GPU version of AssembledChunk::decode_intensity() with apply_rfimask=false, whose
// header comment is the reference for the semantics (e.g. the frequency ordering). The
// intensity agrees BIT FOR BIT, since it is one fused multiply-add on both sides. The mask is
// AssembledChunk::decode_weights(apply_rfimask=false), reduced to the coarse channels as above.
// The kernel does not use the RFI mask that is saved in a data file. A caller who wants it can
// AND it with the output, since the two have the same layout when the file's nrfifreq equals
// nfreq_coarse (as in every file we have). Note the class name: pirate::GpuDequantizationKernel
// is a different operation on a different data format.
//
// The kernel does NOT copy anything to the GPU. Its inputs are GPU arrays; getting a chunk
// there is the caller's job.
//
// See notes/chimefrb.md for the porting rules this class follows.

struct ChimeDequantizationKernel
{
    // Throws unless nfreq, nt, nfreq_coarse and nt_coarse are positive, nfreq is a multiple
    // of nfreq_coarse, nt is a multiple of 32 (the samples per word of the RFI mask), and
    // nt == 16*nt_coarse.
    //
    // The last of those is nt_per_packet == 16 -- the number of time samples sharing one
    // (scale, offset) pair -- which the kernel requires and every file we have satisfies.
    // AssembledChunk's parser accepts any value; only the kernels are specialized. Passing
    // nt and nt_coarse separately, rather than deriving one from the other, is what lets the
    // constructor say so when a caller's chunk has some other value.
    //
    // 'warps_per_block' is a performance knob, not a semantic one: it must not change the
    // result. Must be 4, 8, 16 or 32. See time_selected() before changing the default.
    ChimeDequantizationKernel(long nfreq, long nt, long nfreq_coarse, long nt_coarse,
                              long warps_per_block = 32);

    const long nfreq;             // fine frequency channels
    const long nt;                // time samples, == 16*nt_coarse, and a multiple of 32
    const long nfreq_coarse;      // coarse channels: one (scale, offset) row each, and one mask channel
    const long nt_coarse;         // (scale, offset) columns, == nt/16
    const long nupfreq;           // fine channels per coarse channel, == nfreq/nfreq_coarse
    const long warps_per_block;   // 4, 8, 16 or 32

    // launch(): asynchronously launch the kernel, and return without synchronizing the
    // stream. Note: stream=NULL is allowed, but is not the default.
    //
    // All arrays are in GPU memory, and no output may overlap another array.
    //
    //   intensity   shape (nfreq, nt), float32. Fully overwritten. PARTIALLY CONTIGUOUS: the
    //               time stride must be 1, but the frequency stride is free (>= nt), so a
    //               caller can write into a column slice of a larger block -- which is the
    //               point, since one chunk is a fraction of a pipeline block's time axis.
    //
    //   rfi_mask    shape (nfreq_coarse, nt/32), uint32. Fully overwritten. The time stride must
    //               be 1, but the frequency stride is free (>= nt/32), so this can be a window of
    //               the mask of a larger block.
    //
    //   scales      shape (nfreq_coarse, nt_coarse), float32, fully contiguous. Read only.
    //   offsets     shape (nfreq_coarse, nt_coarse), float32, fully contiguous. Read only.
    //   data        shape (nfreq, nt), uint8, fully contiguous. Read only.
    //
    //   scale       multiplies scales and offsets before the decode (see the class comment).
    //
    //   stream      CUDA stream.
    void launch(ksgpu::Array<float> &intensity,
                ksgpu::Array<uint> &rfi_mask,
                const ksgpu::Array<float> &scales,
                const ksgpu::Array<float> &offsets,
                const ksgpu::Array<uint8_t> &data,
                float scale,
                cudaStream_t stream) const;

    // Static timing function (called via 'python -m pirate_frb time --cfrb'). Times launch() on
    // the production CHIME geometry, at every supported warps_per_block, and reports the
    // bandwidth achieved against a cudaMemset of the intensity.
    static void time_selected();
};


}}  // namespace pirate::chimefrb

#endif // _PIRATE_CHIMEFRB_CHIME_DEQUANTIZATION_KERNEL_HPP
