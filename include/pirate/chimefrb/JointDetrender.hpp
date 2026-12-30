#ifndef _PIRATE_CHIMEFRB_JOINT_DETRENDER_HPP
#define _PIRATE_CHIMEFRB_JOINT_DETRENDER_HPP

#include "JointFitTransform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// GpuJointDetrender: fits splines in time and in frequency together, and subtracts them. All good samples have the same weight in
// the fit. The output is 0 at masked samples, and in a beam whose fit has failed.
//
// JointFitTransform.hpp has what is not specific to this class: the window, persistent state, failed fits, geometry rules,
// counters. The docstring for users is in the pybind11 binding, and the python side in pirate_frb/chimefrb/cpp_transforms.py. The
// numpy reference pirate_frb.chimefrb.ReferenceJointDetrender defines the operation. Theory: notes/detrending.tex.

struct GpuJointDetrender : public JointFitTransform
{
    // See JointFitTransform for the arguments.
    GpuJointDetrender(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding,
                      long nt_node, long nfreq_intervals, const JointSplineFitSettings &settings = {});

private:
    void launch_fits(FitWindow &w, PipelineContext &ctx) const override;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_JOINT_DETRENDER_HPP
