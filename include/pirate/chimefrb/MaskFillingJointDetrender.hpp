#ifndef _PIRATE_CHIMEFRB_MASK_FILLING_JOINT_DETRENDER_HPP
#define _PIRATE_CHIMEFRB_MASK_FILLING_JOINT_DETRENDER_HPP

#include <cstdint>

#include "JointFitTransform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// MaskFillingJointDetrender: detrends a block and fills its RFI mask with noise, so that the statistics of the output do not depend on
// the mask. It takes the place of a detrender and a BonsaiMaskFiller, before the dedisperser.
//
// The python docstring (in src_pybind11/pirate_pybind11_chimefrb.cpp) describes the class, with its three fits. JointFitTransform has
// what is not specific to it. The numpy reference pirate_frb.chimefrb.ReferenceMaskFillingJointDetrender defines the operation.
// Theory: notes/detrending.tex.
//
// Below, V is the running variance and W the running weight of BonsaiMaskFillingKernel. Nhat = max(V, floor * Vbar) is the
// variance that fit 2 assumes, where Vbar is the median of V over channels.

struct MaskFillingJointDetrender : public JointFitTransform
{
    // The first arguments, nt_node, nfreq_intervals, seed and settings: see JointFitTransform.
    // dt_sample, the three timescales (seconds): see BonsaiMaskFiller.hpp.
    // mask_fill_variance_floor: 'floor' above, in (0, 1].
    MaskFillingJointDetrender(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding,
                              double dt_sample, long nt_node, long nfreq_intervals, double variance_timescale,
                              double reweighting_timescale, double prelude_timescale,
                              double mask_fill_variance_floor, uint64_t seed, const JointSplineFitSettings &settings = {});

    const double dt_sample;
    const double variance_timescale;
    const double reweighting_timescale;
    const double prelude_timescale;        // not used by the transform: see BonsaiMaskFiller
    const double mask_fill_variance_floor;

    // Derived in the constructor.
    const double var_weight;               // the estimator's rates per segment: see BonsaiMaskFiller
    const double w_clamp;

    // A counter besides those of JointFitTransform, shape (nbeams,), on the GPU: channels with 0 < V < floor * Vbar at the end of
    // the unpadded block, summed over launches.
    ksgpu::Array<long> floored_counts;

    // Pstate.
    PipelineArray<float> pa_state;           // (nbeams, 3, nfreq): V, its denominator D, and W, at the end of the unpadded block
    PipelineArray<float> pa_saved_V;         // (nbeams, nfreq, nt_node/32): V on the lookback's segments
    PipelineArray<float> pa_saved_W;         // same, for W

    // Globals 'V' and 'W'.
    PipelineArray<float> pa_block_V, pa_block_W;   // (nbeams, nfreq, nt_padded/32)

    // Scratch. The arrays on the window have one value per 32 samples, lookback included.
    PipelineArray<float> pa_V, pa_W;         // (nbeams, nfreq, nt_window/32)
    PipelineArray<float> pa_w2, pa_amp;      // same: fit 2's weights before the mask, and the noise in its data (mf_launch_noise_model())
    PipelineArray<float> pa_vbar;            // (nbeams,)

    void declare_arrays(PipelineContext &ctx) override;

private:
    // launch_for_test() returns
    //
    //   r      (nbeams, nfreq, nt_window): fit 1's residual
    //   V, W   (nbeams, nfreq, nt_window/32)
    //   w2     (nbeams, nfreq, nt_window/32): fit 2's weights before the mask, Vbar/Nhat
    //   vbar   (nbeams,): 0 if no channel has an estimate
    //   z      (nbeams, nfreq, nt_window): the filled data
    void launch_fits(FitWindow &w, PipelineContext &ctx) const override;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_MASK_FILLING_JOINT_DETRENDER_HPP
