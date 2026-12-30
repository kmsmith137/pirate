#ifndef _PIRATE_CHIMEFRB_WEIGHTED_JOINT_DETRENDER_HPP
#define _PIRATE_CHIMEFRB_WEIGHTED_JOINT_DETRENDER_HPP

#include "JointFitTransform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// WeightedJointDetrender: fits a smooth baseline to the raw intensity, with a weight W for every channel and 32 samples,
// subtracts it, and multiplies the result by W. Masked samples become 0. So the output can be dedispersed as it is, and
// every channel then counts with weight W. It reads the global 'W', which an earlier transform has created (for
// example AspirationalVarianceEstimator). It works for any weights, and knows nothing about noise variances.
//
// JointFitTransform.hpp has what is not specific to this class: the window, persistent state, failed fits (the output is then 0),
// geometry rules, counters. The docstring for users is in the pybind11 binding, and the python side in
// pirate_frb/chimefrb/cpp_transforms.py. The numpy reference pirate_frb.chimefrb.ReferenceWeightedJointDetrender defines the
// operation. Theory: notes/detrending.tex.
//
// Per beam, with X = (RFI mask) * W:
//
//     output = X * (intensity - fit),
//
// where 'fit' is the sum of splines in time and in frequency that minimizes sum X (intensity - fit)^2. The weights in the
// fit are the ones that multiply the residual. So at every time sample, the output is orthogonal to every frequency
// spline, for any W (up to the accuracy of the fit). In particular, its sum over channels is 0.
//
// THE GLOBAL 'W' has shape (nbeams, nfreq, nt_window/32). It starts nt_node samples BEFORE the block. Finite, >= 0. A sample with
// W = 0 counts as masked, and its intensity may be anything, NaN included. W is not saved in pstate: the global has the weights of
// the lookback, and they can differ from those in the previous launch.

struct WeightedJointDetrender : public JointFitTransform
{
    // See JointFitTransform for the arguments. The default iteration limit is 64: with few good channels, the fit can need more
    // iterations than the 16 of the other transforms. (A high limit is cheap: ordinary data converge after a few iterations, and
    // the other ones then do almost nothing.)
    WeightedJointDetrender(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding,
                           long nt_node, long nfreq_intervals, const JointSplineFitSettings &settings = {});

    PipelineArray<float> pa_W;    // global, (nbeams, nfreq, nt_window/32): from an earlier transform

    void declare_arrays(PipelineContext &ctx) override;

private:
    void launch_fits(FitWindow &w, PipelineContext &ctx) const override;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_WEIGHTED_JOINT_DETRENDER_HPP
