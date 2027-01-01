#ifndef _PIRATE_VIBE_CODED_JOINT_DETRENDER_HPP
#define _PIRATE_VIBE_CODED_JOINT_DETRENDER_HPP

#include <string>
#include <optional>

#include "JointFitTransform.hpp"

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// JointDetrender: subtracts a smooth baseline, a sum of splines in time and in frequency that are fitted together. It can use weights,
// which an earlier transform has created as a global (for example AspirationalVarianceEstimator).
//
// The python docstring (in src_pybind11/pirate_pybind11_vibe_coded.cpp) describes the class. JointFitTransform has what is not
// specific to it. The numpy reference pirate_frb.vibe_coded.ReferenceJointDetrender defines the operation. Theory:
// notes/tex_sections/detrending_implementation.tex.

struct JointDetrender : public JointFitTransform
{
    // weights: the name of the global with the weights. Empty: no weights.
    //
    // See JointFitTransform for the other arguments. The default iteration limit is 16, or 64 with weights: with few good
    // channels, a fit with weights can need more than 16 iterations.
    JointDetrender(const Params &params, const std::optional<std::string> &weights = std::nullopt,
                   const JointSplineFitSettings &settings = {});

    const std::optional<std::string> weights;

    PipelineArray<float> pa_W;    // global, (nbeams, nfreq, nt_window/32): starts nt_node samples BEFORE the chunk. Only with weights

    void initialize_checked(PipelineContext &ctx) override;

private:
    void launch_fits(FitWindow &w, PipelineContext &ctx) const override;
};


}}  // namespace pirate::vibe_coded

#endif  // _PIRATE_VIBE_CODED_JOINT_DETRENDER_HPP
