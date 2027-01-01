#ifndef _PIRATE_CHIMEFRB_CAUTIOUS_VARIANCE_ESTIMATOR_HPP
#define _PIRATE_CHIMEFRB_CAUTIOUS_VARIANCE_ESTIMATOR_HPP

#include "../vibe_coded/JointFitTransform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif

using namespace vibe_coded;


// CautiousVarianceEstimator: estimates the noise variance V of every channel in every vbin (32 samples in time), for a later
// transform that detrends the data. It creates the global 'V', and does NOT change the intensity or the RFI mask.
//
// The python docstring (in src_pybind11/pirate_pybind11_chimefrb.cpp) describes the class. JointFitTransform has what is not
// specific to it. The numpy reference pirate_frb.chimefrb.ReferenceCautiousVarianceEstimator defines the operation.

struct CautiousVarianceEstimator : public JointFitTransform
{
    // Needs the splines.
    //
    // variance_timescale (seconds): see BonsaiMaskFiller.hpp. V averages over a time that is much shorter.
    // variance_correction: multiplies the residual's variance, to make up for the noise that the fit removes.
    // settings: see JointFitTransform.
    CautiousVarianceEstimator(const Params &params, double variance_timescale, double variance_correction,
                              const JointSplineFitSettings &settings = {});

    const double variance_timescale;
    const double variance_correction;

    // Known after initialize().
    double var_weight = 0.0;      // rate of the running mean, per vbin: see BonsaiMaskFiller

    PipelineArray<float> pa_state;          // pstate, (nbeams, 2, nfreq): V and its denominator D at the end of the chunk
    PipelineArray<float> pa_V;              // global, (nbeams, nfreq, nt_padded/32)
    PipelineArray<float> pa_squares;        // scratch, (nbeams, nfreq, nt_unpadded/32): the sums of squares

    void initialize_checked(PipelineContext &ctx) override;

private:
    // launch_for_test() returns
    //
    //   squares   (nbeams, nfreq, nt_unpadded/32): the sums of squares, before the correction
    void launch_fits(FitWindow &w, PipelineContext &ctx) const override;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_CAUTIOUS_VARIANCE_ESTIMATOR_HPP
