#ifndef _PIRATE_CHIMEFRB_BONSAI_MASK_FILLING_KERNEL_HPP
#define _PIRATE_CHIMEFRB_BONSAI_MASK_FILLING_KERNEL_HPP

#include <cstdint>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// BonsaiMaskFillingKernel: bonsai's mask filler, the last step before tree gridding. A port of
// rf_kernels::online_mask_filler, in the form bonsai uses it (mask_fill_and_multiply()). In a
// chain it is run by the transform BonsaiMaskFiller (BonsaiMaskFiller.hpp), in place.
//
// For each frequency channel independently, it estimates the variance of the unmasked data,
// replaces masked samples by noise of that variance, and multiplies by a slowly varying
// weight, to get one array 'out' from the chain's (intensity, rfi_mask) pair.
//
// Time is processed in order, in blocks of 32 samples. Each channel has a state, with three
// numbers: V (running variance), D (the denominator of the running variance), and W (running
// weight), all zero at the start of a stream. For a block with intensities I_t:
//
//     wbar = (number of good samples) / 32
//     a = (1 - var_weight) * D
//     b = var_weight * wbar
//
//     V <- (a*V + b*v) / (a+b),  where v = (mean of I_t^2 over the good samples)    [unless b=0]
//     D <- a+b
//     W <- wbar, but changing by at most w_clamp
//
//     out_t = W * I_t              at a good sample
//           = W * sqrt(3V) * u_t   at a masked sample, with u_t uniform on (-1,1)
//
// Notes:
//
//   - The RFI mask (rfi_mask.hpp) can be coarser in frequency than the intensity. The state and
//     the random numbers are per channel of the intensity.
//
//   - The mean of the intensity is assumed to be zero, which is what the detrenders at the
//     end of the chain are for.
//
//   - The intensity of a masked sample has no effect, and may be NaN or inf. A NaN or inf at a
//     good sample propagates into V, and stays.
//
//   - Random numbers are a function of (seed, beam_id, channel, absolute time sample). So the
//     output is reproducible, and does not depend on how the data are split into launches. It
//     agrees with fill_uniform() in pirate_frb/chimefrb/ReferenceBonsaiMaskFillingKernel.py.
//
// The old code's random numbers come from a sequential generator, seeded from the operating
// system, so the filled samples agree with the old code only statistically. The old code also
// takes real-valued weights, with a cutoff (0.5 in bonsai) below which a sample is replaced. On
// weights 0 and 1 it is the algorithm above, except that a NaN intensity with zero weight makes V
// equal to NaN, and it stays NaN.
//
// PERFORMANCE. The kernel is limited by global memory bandwidth. On an L40S, it takes 0.9 ms
// to process one beam at (nfreq, nt) = (16384, 4096), and less if many samples are masked in
// contiguous runs, as in real data, since their intensity is not read: 0.74 ms on a block of
// CHIME data with 47% of its samples masked. See time_selected().
//
// See notes/chimefrb.md for the porting rules this class follows.

struct BonsaiMaskFillingKernel
{
    // The semantic parameters are as in the formulas above. In python, the classmethod
    // BonsaiMaskFillingKernel.from_timescales() computes them from bonsai's timescales.
    //
    // 'warps_per_block' is a performance knob, and does not change the result.
    BonsaiMaskFillingKernel(long nfreq, long nfreq_coarse, long nt, double var_weight, double w_clamp,
                            uint64_t seed, long warps_per_block = 32);

    const long nfreq;              // frequency channels of the intensity
    const long nfreq_coarse;       // frequency channels of the RFI mask, a divisor of nfreq
    const long nt;                 // time samples per launch, a multiple of 128
    const double var_weight;       // > 0 and < 0.2
    const double w_clamp;          // > 0
    const uint64_t seed;           // selects random numbers
    const long warps_per_block;    // 4, 8, 16 or 32

    // launch(): asynchronously launch the kernel, and return without synchronizing the stream.
    //
    // There is no beam axis: one launch is one beam. Launches that share a 'state' array must
    // run in time order, e.g. by using one stream. All arrays are in GPU memory.
    //
    //   out         shape (nfreq, nt). Fully overwritten. Can be the 'intensity' array (same
    //               pointer and same strides), but otherwise must not overlap an input.
    //
    //   state       shape (3, nfreq), fully contiguous, with rows V, D, W. Read and updated. The
    //               caller owns the state, and zeroes it at the start of a stream (or to
    //               restart after a gap).
    //
    //   intensity   shape (nfreq, nt). Read only.
    //
    //   rfi_mask    shape (nfreq_coarse, nt/32), uint32 (rfi_mask.hpp). Read only.
    //
    //   beam_id     CHIME beam id, >= 0 and < 2^32. Selects random numbers only.
    //
    //   t0          absolute index of the first time sample, >= 0 and a multiple of 128.
    //               Selects random numbers only.
    //
    //   stream      CUDA stream. NULL is allowed, but is not the default.
    //
    //   V, W        optional outputs (both, or neither: empty arrays): the history of the state's V and W.
    //               Shape (nfreq, nblocks), fully contiguous, with nblocks >= nt/32. Element [f,s] is the
    //               value after the 32-sample block s, i.e. the one that block's output was computed
    //               with. For s >= nt/32 it is the final value.
    //
    // The time stride of (out, intensity, rfi_mask) must be 1, but the frequency stride is free
    // (at least the row length, and different for each array), so each can be a column window of a
    // wider block.

    void launch(ksgpu::Array<float> &out, ksgpu::Array<float> &state,
                const ksgpu::Array<float> &intensity, const ksgpu::Array<uint> &rfi_mask,
                long beam_id, long t0, cudaStream_t stream,
                const ksgpu::Array<float> &V = ksgpu::Array<float>(),
                const ksgpu::Array<float> &W = ksgpu::Array<float>()) const;

    // Static timing function (called via 'python -m pirate_frb time --cfrb'). Times launch() for
    // one beam at the production geometry, and compares with global memory bandwidth.
    static void time_selected();
};


}}  // namespace pirate::chimefrb

#endif // _PIRATE_CHIMEFRB_BONSAI_MASK_FILLING_KERNEL_HPP
