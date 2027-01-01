#ifndef _PIRATE_CHIMEFRB_MASK_FILLING_JOINT_DETRENDER_HPP
#define _PIRATE_CHIMEFRB_MASK_FILLING_JOINT_DETRENDER_HPP

#include <cstdint>

#include "../vibe_coded/JointFitTransform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif

using namespace vibe_coded;


// MaskFillingJointDetrender: detrends a chunk and fills its RFI mask with noise, so that the statistics of the output do not depend on
// the mask. It takes the place of a detrender and a BonsaiMaskFiller, before the dedisperser.
//
// The python docstring (in src_pybind11/pirate_pybind11_chimefrb.cpp) describes the class, with its three fits. JointFitTransform has
// what is not specific to it. The numpy reference pirate_frb.chimefrb.ReferenceMaskFillingJointDetrender defines the operation.
// Theory: notes/tex_sections/detrending_implementation.tex.
//
// Below, V is the running variance and W the running weight of BonsaiMaskFillingKernel. Nhat = max(V, floor * Vbar) is the
// variance that fit 2 assumes, where Vbar is the median of V over channels. A vbin is 32 samples in time.

struct MaskFillingJointDetrender : public JointFitTransform
{
    // Needs the splines and Params::seed.
    //
    // The two timescales (seconds): see BonsaiMaskFiller.hpp.
    // mask_fill_variance_floor: 'floor' above, in (0, 1].
    // settings: see JointFitTransform.
    MaskFillingJointDetrender(const Params &params, double variance_timescale, double reweighting_timescale,
                              double mask_fill_variance_floor, const JointSplineFitSettings &settings = {});

    const double variance_timescale;
    const double reweighting_timescale;
    const double mask_fill_variance_floor;

    // Known after initialize().
    double var_weight = 0.0;               // the estimator's rates per vbin: see BonsaiMaskFiller
    double w_clamp = 0.0;

    // Pstate.
    PipelineArray<float> pa_state;           // (nbeams, 3, nfreq): V, its denominator D, and W, at the end of the chunk
    PipelineArray<float> pa_saved_V;         // (nbeams, nfreq, nt_node/32): V on the lookback's vbins
    PipelineArray<float> pa_saved_W;         // same, for W
    PipelineArray<long> pa_floored_counts;   // (nbeams,): a counter besides those of JointFitTransform. Channels with 0 < V < floor * Vbar at the
                                             // end of the chunk, summed over all launches

    // Globals 'V' and 'W'.
    PipelineArray<float> pa_chunk_V, pa_chunk_W;   // (nbeams, nfreq, nt_padded/32)

    // Scratch. The arrays on the window have one value per vbin, lookback included.
    PipelineArray<float> pa_V, pa_W;         // (nbeams, nfreq, nt_window/32)
    PipelineArray<float> pa_w2, pa_amp;      // same: fit 2's weights before the mask, and the noise in its data (mf_launch_noise_model())
    PipelineArray<float> pa_vbar;            // (nbeams,)

    void initialize_checked(PipelineContext &ctx) override;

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
