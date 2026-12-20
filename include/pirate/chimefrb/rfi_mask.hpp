#ifndef _PIRATE_CHIMEFRB_RFI_MASK_HPP
#define _PIRATE_CHIMEFRB_RFI_MASK_HPP

#include <cuda_runtime.h>

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// The bit-packed RFI mask. This file states its format, and has the device helper that reads it.
// (The python side is pack_rfi_mask() and unpack_rfi_mask(), in pirate_frb/chimefrb/utils.py.)
//
// An array called 'rfi_mask' has one bit per (beam, mask channel, time sample). It is a uint32
// array of shape (nbeams, nfreq_rfi, ntime/32), C-contiguous, where ntime is a multiple of 32.
//
//   - Time sample t is bit (t & 31) of word (t >> 5), where bit 0 is the least significant.
//
//   - A SET bit means GOOD data. A clear bit means that the sample is masked.
//
//   - The mask can be coarser in frequency than the intensity array that it describes. If the
//     intensity has nfreq channels, then nfreq is a multiple of nfreq_rfi, and each mask
//     channel covers r = nfreq/nfreq_rfi consecutive channels: channel f has mask channel f/r.
//     There is no restriction on r (for example, it need not be a power of two).
//
//   - The intensity at a masked sample is arbitrary, and can be NaN. So a kernel must not
//     multiply it by a zero weight. It must select, or skip the sample.
//
// On a little-endian machine, the bytes of one mask channel are the bytes of one row of
// AssembledChunk::rfi_mask, the mask in CHIME's data files (uint8, ntime/8 bytes per row).


#ifdef __CUDACC__

// rfi_mask_good(): is time sample 't' good? 'row' points to the (ntime/32) words of one
// (beam, mask channel).
__device__ __forceinline__ bool rfi_mask_good(const uint *row, long t)
{
    return (row[t >> 5] >> (t & 31)) & 1U;
}

#endif  // __CUDACC__


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_RFI_MASK_HPP
