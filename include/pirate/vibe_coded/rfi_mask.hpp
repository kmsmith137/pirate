#ifndef _PIRATE_VIBE_CODED_RFI_MASK_HPP
#define _PIRATE_VIBE_CODED_RFI_MASK_HPP

#include <cuda_runtime.h>

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// The bit-packed RFI mask. This file states its format, and has the device helpers that read and
// modify it. (The python side is pack_rfi_mask() and unpack_rfi_mask(), in
// pirate_frb/vibe_coded/utils.py.)
//
// An array called 'rfi_mask' has one bit per (beam, mask channel, time sample). In a PipelineTransform,
// it is a uint32 array of shape (nbeams, nfreq_coarse, nt/32), C-contiguous, where nt is the
// array's time length (PipelineTransform::nt_padded, a multiple of 32). Some kernels take a 2-d piece
// of one (one beam, or the rows of a statistic), with the same layout along time.
//
//   - Time sample t is bit (t & 31) of word (t >> 5), where bit 0 is the least significant.
//
//   - A SET bit means GOOD data. A clear bit means that the sample is masked.
//
//   - The mask can be coarser in frequency than the intensity array that it describes. If the
//     intensity has nfreq channels, then nfreq is a multiple of nfreq_coarse, and each mask
//     channel covers r = nfreq/nfreq_coarse consecutive channels: channel f has mask channel f/r.
//     There is no restriction on r (for example, it need not be a power of two).
//
//   - The intensity at a masked sample is arbitrary, and can be NaN. So a kernel must not
//     multiply it by a zero weight. It must select, or skip the sample.
//
// On a little-endian machine, the bytes of one mask channel are the bytes of one row of
// chimefrb::MsgpackFile::rfi_mask, the mask in CHIME's data files (uint8, nt/8 bytes per row, for a
// file of nt samples).


#ifdef __CUDACC__

// rfi_mask_good(): is time sample 't' good? 'row' points to the (nt/32) words of one
// (beam, mask channel).
__device__ __forceinline__ bool rfi_mask_good(const uint *row, long t)
{
    return (row[t >> 5] >> (t & 31)) & 1U;
}


// rfi_mask_clear_words() and rfi_mask_clear_cells(), below, mask samples by clearing bits. Both
// are called by a whole warp, with the same arguments in every lane.
//
// CLEARING BITS IS NOT ATOMIC, unless the whole word is cleared: 32 samples share a word, and
// rfi_mask_clear_cells() reads the word, changes it, and writes it back. So two warps must never
// clear bits of the same word in one kernel launch, even if the bits are different. Within the
// calling warp, each word is handled by one lane. Every kernel that calls
// rfi_mask_clear_cells() should have a comment saying why its warps have no word in common.


// rfi_mask_clear_words(): mask all samples of 'n' consecutive words. No read-modify-write.
__device__ __forceinline__ void rfi_mask_clear_words(uint *words, long n)
{
    for (long i = threadIdx.x & 31; i < n; i += 32)
        words[i] = 0;
}


// rfi_mask_expand_cells(): given a bit mask of 32 consecutive cells, where each cell is Dt
// consecutive time samples, returns word 'k' of the corresponding bit mask of samples. The
// result has Dt words (0 <= k < Dt). Dt need not be a power of two, and then a cell can have
// samples in two or more words.
__device__ __forceinline__ uint rfi_mask_expand_cells(uint cells, int Dt, int k)
{
    if (Dt == 1)
        return cells;

    const int s0 = 32*k;   // first sample of word k
    uint ret = 0;

    // Loop over cells with at least one sample in word k.
    for (int c = s0/Dt; c*Dt < s0+32; c++) {
        if ((cells >> c) & 1U) {
            const int lo = max(c*Dt - s0, 0);
            const int hi = min((c+1)*Dt - s0, 32);
            ret |= (0xffffffffU >> (32-(hi-lo))) << lo;
        }
    }

    return ret;
}


// rfi_mask_clear_cells(): mask some of 32 consecutive cells, where each cell is Dt consecutive
// time samples, in 'nrows' consecutive mask channels.
//
//   words   array of shape (nrows, Dt), strides (nw, 1): the words that hold the 32 cells.
//   nw      words per mask channel in the full array (nt/32).
//   cells   if bit c is set, then cell c is masked.
__device__ __forceinline__ void rfi_mask_clear_cells(uint *words, long nw, uint cells, int nrows, int Dt)
{
    for (int i = threadIdx.x & 31; i < nrows*Dt; i += 32) {
        const int row = i / Dt;
        const int k = i - row*Dt;

        // Often the samples were already masked (a clipper masks them again in every launch), so
        // skipping the store if nothing changes saves memory traffic.
        uint *wp = words + row*nw + k;
        const uint w0 = *wp;
        const uint w1 = w0 & ~rfi_mask_expand_cells(cells, Dt, k);

        if (w1 != w0)
            *wp = w1;
    }
}

#endif  // __CUDACC__


}}  // namespace pirate::vibe_coded

#endif  // _PIRATE_VIBE_CODED_RFI_MASK_HPP
