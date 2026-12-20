#ifndef _PIRATE_CHIMEFRB_MASK_FILLING_KERNEL_HPP
#define _PIRATE_CHIMEFRB_MASK_FILLING_KERNEL_HPP

#include <cstdint>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// GpuMaskFillingKernel: the step between the RFI chain and tree gridding. A port of
// rf_kernels::online_mask_filler, in the form bonsai uses it (mask_fill_and_multiply()).
//
// For each frequency channel independently, it estimates the variance of the unmasked data,
// replaces masked samples by noise of that variance, and multiplies by a slowly varying
// weight, to get one array 'out' from the chain's (intensity, weights) pair.
//
// Time is processed in order, in blocks of 32 samples. Each channel has a state, with three
// numbers: V (running variance), D (the denominator of the running variance), and W (running
// weight), all zero at the start of a stream. For a block with intensities I_t and weights w_t:
//
//     wbar = sum_t w_t / 32
//     a = (1 - var_weight) * D
//     b = var_weight * wbar
//
//     V <- (a*V + b*v) / (a+b),  where v = (sum_t w_t I_t^2) / (sum_t w_t)    [unless b=0]
//     D <- a+b
//     W <- wbar, but changing by at most w_clamp
//
//     out_t = W * I_t              if w_t > w_cutoff
//           = W * sqrt(3V) * u_t   otherwise, with u_t uniform on (-1,1)
//
// Notes:
//
//   - The mean of the intensity is assumed to be zero, which is what the detrenders at the
//     end of the chain are for.
//
//   - A weight in (0, w_cutoff] counts in V, D, and W, and its sample is then replaced.
//
//   - A NaN or negative weight counts as masked. The intensity of a sample with w_t <= 0 has no
//     effect, and may be NaN or inf. A NaN or inf where w_t > 0 propagates into V, and stays.
//
//   - Random numbers are a function of (seed, beam_id, channel, absolute time sample). So the
//     output is reproducible, and does not depend on how the data are split into launches. It
//     agrees with fill_uniform() in pirate_frb/chimefrb/ReferenceMaskFillingKernel.py.
//
// The old code's random numbers come from a sequential generator, seeded from the operating
// system, so the filled samples agree with the old code only statistically. The other
// deliberate difference is the treatment of NaN and of negative weights, described above. (In
// the old code, a NaN intensity with zero weight makes V equal to NaN, and it stays NaN.)
//
// PERFORMANCE. The kernel is limited by global memory bandwidth. On an L40S, it takes 1.4 ms
// to process one beam at (nfreq, nt) = (16384, 4096), see time_selected().
//
// See notes/chimefrb.md for the porting rules this class follows.

struct GpuMaskFillingKernel
{
    // The semantic parameters are as in the formulas above. In python, the classmethod
    // GpuMaskFillingKernel.from_timescales() computes them from bonsai's timescales.
    //
    // 'warps_per_block' is a performance knob, and does not change the result.
    GpuMaskFillingKernel(long nfreq, long nt, double var_weight, double w_clamp,
                         double w_cutoff, uint64_t seed, long warps_per_block = 32);

    const long nfreq;              // frequency channels
    const long nt;                 // time samples per launch, a multiple of 128
    const double var_weight;       // > 0 and < 0.2
    const double w_clamp;          // > 0
    const double w_cutoff;         // >= 0, and the comparison is made in float32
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
    //   weights     shape (nfreq, nt). Read only.
    //
    //   beam_id     CHIME beam id, >= 0 and < 2^32. Selects random numbers only.
    //
    //   t0          absolute index of the first time sample, >= 0 and a multiple of 128.
    //               Selects random numbers only.
    //
    //   stream      CUDA stream. NULL is allowed, but is not the default.
    //
    // The time stride of (out, intensity, weights) must be 1, but the frequency stride is free
    // (>= nt, and different for each array), so each can be a column window of a wider block.

    void launch(ksgpu::Array<float> &out, ksgpu::Array<float> &state,
                const ksgpu::Array<float> &intensity, const ksgpu::Array<float> &weights,
                long beam_id, long t0, cudaStream_t stream) const;

    // INTERIM: launch(), with a bit-packed RFI mask (rfi_mask.hpp) in place of the weights. The
    // result is the same, bit for bit, as launch() with weight 1 at good samples and weight 0 at
    // masked samples, for any w_cutoff < 1. The value of w_cutoff is not used.
    //
    //   rfi_mask    shape (nfreq_rfi, nt/32), uint32, in GPU memory. Read only. Here, nfreq_rfi is
    //               any divisor of nfreq: each mask channel covers nfreq/nfreq_rfi consecutive
    //               channels of the intensity. The time stride must be 1, but the frequency
    //               stride is free (>= nt/32), so this can be a window of a longer mask.
    //
    // The other arguments are as in launch(). The intensity of a masked sample is not read.
    void launch_masked(ksgpu::Array<float> &out, ksgpu::Array<float> &state,
                       const ksgpu::Array<float> &intensity, const ksgpu::Array<uint> &rfi_mask,
                       long beam_id, long t0, cudaStream_t stream) const;

    // Static timing function (called via 'python -m pirate_frb time --cfrb'). Times launch() and
    // launch_masked() for one beam at the production geometry, and compares with global memory
    // bandwidth.
    static void time_selected();
};


}}  // namespace pirate::chimefrb

#endif // _PIRATE_CHIMEFRB_MASK_FILLING_KERNEL_HPP
