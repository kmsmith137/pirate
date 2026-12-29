#ifndef _PIRATE_CHIMEFRB_BONSAI_MASK_FILLER_HPP
#define _PIRATE_CHIMEFRB_BONSAI_MASK_FILLER_HPP

#include <string>
#include <vector>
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
// weight.
//
// The kernel's state is a pstate array of shape (nbeams, 3, nfreq). Its rows are V_f, a running variance
// per channel; D_f, its denominator, where D_f = 0 means "no estimate yet" (V_f is meaningless there); and
// W_f, a running weight in [0,1].
//
// The transform creates two globals, 'V' and 'W', of shape (nbeams, nfreq, nt_padded/32): the running variance
// and weight, updated every 32 samples. Element [b,f,s] is the value after samples 32*s ... 32*s+31 of the
// block, which is the one that these samples were filled and multiplied with. In the postpadding, the last
// value of the unpadded part is repeated. W^2 V is the predicted variance of the output.
//
// ONLY THE UNPADDED PART of the block is filled: the running estimates must see every sample once,
// in time order, and the postpadding is the start of the next block, which fills it then. The
// postpadding samples of the intensity and the whole RFI mask are left untouched. BonsaiMaskFiller
// should be the last transform that changes the intensity or the mask (this is not enforced): a
// sample that a later transform masks is not filled, and after a later change to the intensity,
// W^2 V is no longer the predicted variance of the chain's output.
//
// The fill noise is a function of (seed, beam id, channel, absolute time sample), so launch() needs
// PipelineContext::beam_ids and t0 (unknown ones are refused), and t0 must be a multiple of 128.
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
// cold state (V, D, W all zeros) should run the chain before its output is used, so that W settles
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

    const double dt_sample;
    const double variance_timescale;
    const double reweighting_timescale;
    const double prelude_timescale;
    const uint64_t seed;

    // The kernel's two rates, from the formulas above (as doubles; the kernel uses them in float32).
    const double var_weight;
    const double w_clamp;

    // See above.
    PipelineArray<float> pa_state;     // pstate, (nbeams, 3, nfreq)
    PipelineArray<float> pa_V, pa_W;   // globals, (nbeams, nfreq, nt_padded/32)

    void declare_arrays(PipelineContext &ctx) override;

    // launch_checked(): asynchronously launch the kernel once per beam, and return without
    // synchronizing. Called by GpuTransform::launch(), which checks the arguments first.
    //
    //   intensity   shape (nbeams, nfreq, nt_padded). Filled in place on the first nt_unpadded
    //               samples; the postpadding is not touched.
    //   rfi_mask    shape (nbeams, nfreq_rfi, nt_padded/32). Read only.
    //
    // Throws if the context's beam_ids or t0 are unknown, or if t0 is not a multiple of 128.
    void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        PipelineContext &ctx, cudaStream_t stream) const override;

    // The rules and formulas above, for transforms that also run bonsai's estimator and draw its noise
    // (MaskFillingJointDetrender): the checks on nt_unpadded and the times, the two rates (var_weight
    // is checked), and launch()'s checks on beam_ids and t0. They throw std::runtime_error, with
    // messages prefixed by 'class_name'. checked_dt_sample() returns dt_sample.
    static double checked_dt_sample(const std::string &class_name, long nt_unpadded, double dt_sample, double variance_timescale,
                                    double reweighting_timescale, double prelude_timescale);
    static double checked_var_weight(const std::string &class_name, double dt_sample, double variance_timescale);
    static double w_clamp_from_timescale(double dt_sample, double reweighting_timescale);
    static void check_beam_ids_and_t0(const std::string &class_name, const std::vector<long> &beam_ids, long t0);

private:
    // One kernel for every beam: its launches differ only in their arrays and beam id.
    const BonsaiMaskFillingKernel _kernel;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_BONSAI_MASK_FILLER_HPP
