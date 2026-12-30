#ifndef _PIRATE_CHIMEFRB_JOINT_DETRENDER_HPP
#define _PIRATE_CHIMEFRB_JOINT_DETRENDER_HPP

#include <string>
#include <optional>

#include "JointFitTransform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// JointDetrender: fits a smooth baseline to the intensity, with splines in time and in frequency together, and subtracts it. It can use
// weights W, one for every channel and 32 samples. Then the good samples count with weight W in the fit, and the result is multiplied
// by W, so that it can be dedispersed as it is. Per beam, with X = (RFI mask) * W, or X = (RFI mask) without weights:
//
//     output = X * (intensity - fit),
//
// where 'fit' is the sum of splines that minimizes sum X (intensity - fit)^2. So masked samples become 0, and so does a beam whose
// fit has failed. The weights in the fit are the ones that multiply the residual. So at every time sample, the output is orthogonal to
// every frequency spline, for any W (up to the accuracy of the fit). In particular, its sum over channels is 0.
//
// JointFitTransform.hpp has what is not specific to this class: the window, persistent state, failed fits, geometry rules,
// counters. The docstring for users is in the pybind11 binding, and the python side in pirate_frb/chimefrb/cpp_transforms.py. Two
// numpy references in pirate_frb.chimefrb define the operation: ReferenceJointDetrender without weights, and
// ReferenceWeightedJointDetrender. Theory: notes/detrending.tex.
//
// THE WEIGHTS are a global, which an earlier transform has created (for example AspirationalVarianceEstimator). They are finite and
// >= 0, and can be anything: this class knows nothing about noise variances. The global has shape (nbeams, nfreq, nt_window/32), and
// starts nt_node samples BEFORE the block. A sample with W = 0 counts as masked, and its intensity may be anything, NaN included. W
// is not saved in pstate: the global has the weights of the lookback, and they can differ from those in the previous launch.

struct JointDetrender : public JointFitTransform
{
    // weights: the name of the global with the weights. Empty: no weights.
    //
    // See JointFitTransform for the other arguments. The default iteration limit is 16, or 64 with weights: with few good
    // channels, a fit with weights can need more than 16 iterations. (A high limit is cheap: ordinary data converge after a few
    // iterations, and the other ones then do almost nothing.)
    JointDetrender(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding, long nt_node, long nfreq_intervals,
                   const std::optional<std::string> &weights = std::nullopt, const JointSplineFitSettings &settings = {});

    const std::optional<std::string> weights;

    PipelineArray<float> pa_W;    // global, (nbeams, nfreq, nt_window/32). Only with weights

    void declare_arrays(PipelineContext &ctx) override;

private:
    void launch_fits(FitWindow &w, PipelineContext &ctx) const override;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_JOINT_DETRENDER_HPP
