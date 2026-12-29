#ifndef _PIRATE_CHIMEFRB_BONSAI_MASK_FILLER_HPP
#define _PIRATE_CHIMEFRB_BONSAI_MASK_FILLER_HPP

#include <string>
#include <cstdint>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "BonsaiMaskFillingKernel.hpp"
#include "Transform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// BonsaiMaskFiller: bonsai's mask filler as a chimefrb transform, normally the last element of a
// chain. It runs BonsaiMaskFillingKernel (BonsaiMaskFillingKernel.hpp, which describes the
// algorithm) on each beam of the block, IN PLACE: masked samples of the intensity are replaced by
// noise of the channel's running variance, and every sample is multiplied by the channel's running
// weight. The kernel's state (V, D, W per channel) is the chain's variance estimates 'bonsai_varest'
// (see GpuTransform in Transform.hpp), so uses_variance_estimates is true: bonsai_varest[b] is beam b's
// state, read and updated by every launch.
//
// ONLY THE UNPADDED PART of the block is filled: the running estimates must see every sample once,
// in time order, and the postpadding is the start of the next block, which fills it then. The
// postpadding samples of the intensity and the whole RFI mask are left untouched. BonsaiMaskFiller
// should be the last transform that changes the intensity or the mask (this is not enforced): a
// sample that a later transform masks is not filled, and a later change to the intensity breaks
// the bonsai_varest contract (W^2 V is the predicted variance of the chain's output).
//
// The fill noise is a function of (seed, beam_id + b, channel, absolute time sample), so launch()
// needs the block's beam_id and t0 (-1, "unknown", is refused), and t0 must be a multiple of 128.
//
// The parameters are bonsai's timescales, in seconds, with the length of a time sample dt_sample
// (BonsaiMaskFillingKernel.from_timescales() in python computes the same two rates):
//
//     var_weight = 32 dt_sample / (variance_timescale^(2/3) dt_sample^(1/3))
//     w_clamp = 32 dt_sample / reweighting_timescale
//
// The memory of the running variance is therefore NOT variance_timescale, but the much shorter
// variance_timescale^(2/3) dt_sample^(1/3): 3.4 seconds for variance_timescale = 200 and
// dt_sample = 0.983e-3.
//
// 'prelude_timescale' is not used by the transform: it is the time a driver that starts from a
// cold state (bonsai_varest all zeros) should run the chain before its output is used, so that W settles
// (see the python property GpuTransform.prelude_timescale). Normally equal to reweighting_timescale.

struct BonsaiMaskFiller : public GpuTransform
{
    // (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding): the geometry, as in GpuTransform;
    // nt_unpadded must be a multiple of 128 (the kernel's rule). The timescales are in seconds.
    //
    // Throws on whatever GpuTransform throws on, on dt_sample, variance_timescale or
    // reweighting_timescale not positive and finite, on prelude_timescale negative or not finite,
    // and if var_weight is not in (0, 0.2) (a variance timescale too short for the time sample).
    BonsaiMaskFiller(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding,
                     double dt_sample, double variance_timescale, double reweighting_timescale,
                     double prelude_timescale, uint64_t seed);

    // Inherited from GpuTransform: nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_padded,
    // scratch_nelts (0), pstate_nelts (0), uses_variance_estimates (true), launch().
    const double dt_sample;
    const double variance_timescale;
    const double reweighting_timescale;
    const double prelude_timescale;
    const uint64_t seed;

    // The kernel's two rates, from the formulas above (as doubles; the kernel uses them in float32).
    const double var_weight;
    const double w_clamp;

    // legacy_launch_checked(): asynchronously launch the kernel once per beam, and return without
    // synchronizing. Called by GpuTransform::launch(), which checks the arguments first.
    //
    //   intensity      shape (nbeams, nfreq, nt_padded). Filled in place on the first nt_unpadded
    //                  samples; the postpadding is not touched.
    //   rfi_mask       shape (nbeams, nfreq_rfi, nt_padded/32). Read only.
    //   bonsai_varest  shape (nbeams, 3, nfreq): beam b's kernel state is bonsai_varest[b]. Read and updated.
    //   pstate, scratch  unused: empty.
    //   beam_id        beam b's random numbers are those of beam id beam_id + b, which must be < 2^32.
    //   t0             the absolute index of the first sample, a multiple of 128.
    //
    // Throws if beam_id or t0 is -1 (unknown), if t0 is not a multiple of 128, or if
    // beam_id + nbeams > 2^32.
    void legacy_launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        ksgpu::Array<float> &bonsai_varest, ksgpu::Array<float> &pstate,
                        ksgpu::Array<float> &scratch, long beam_id, long t0,
                        cudaStream_t stream) const override;

    // The rules and formulas above, for transforms that also run bonsai's estimator and draw its noise
    // (MaskFillingJointDetrender): the checks on nt_unpadded and the times, the two rates (var_weight
    // is checked), and launch()'s checks on beam_id and t0. They throw std::runtime_error, with
    // messages prefixed by 'class_name'. checked_dt_sample() returns dt_sample.
    static double checked_dt_sample(const std::string &class_name, long nt_unpadded, double dt_sample, double variance_timescale,
                                    double reweighting_timescale, double prelude_timescale);
    static double checked_var_weight(const std::string &class_name, double dt_sample, double variance_timescale);
    static double w_clamp_from_timescale(double dt_sample, double reweighting_timescale);
    static void check_beam_id_and_t0(const std::string &class_name, long nbeams, long beam_id, long t0);

private:
    // One kernel for every beam: its launches differ only in their arrays and beam id.
    const BonsaiMaskFillingKernel _kernel;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_BONSAI_MASK_FILLER_HPP
