#ifndef _PIRATE_CHIMEFRB_CAUTIOUS_VARIANCE_ESTIMATOR_HPP
#define _PIRATE_CHIMEFRB_CAUTIOUS_VARIANCE_ESTIMATOR_HPP

#include "JointFitTransform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// CautiousVarianceEstimator: estimates the noise variance V of every channel, every 32 samples, for a later transform that detrends
// the data. It creates the global 'V', and does NOT change the intensity or the RFI mask.
//
// The python docstring (in src_pybind11/pirate_pybind11_chimefrb.cpp) describes the class. JointFitTransform has what is not
// specific to it. The numpy reference pirate_frb.chimefrb.ReferenceCautiousVarianceEstimator defines the operation.

struct CautiousVarianceEstimator : public JointFitTransform
{
    // The first arguments, nt_node, nfreq_intervals and settings: see JointFitTransform.
    // dt_sample, variance_timescale, prelude_timescale (seconds): see BonsaiMaskFiller.hpp. V averages over a time that is much
    // shorter than variance_timescale, and prelude_timescale is not used by the transform.
    // variance_correction: multiplies the residual's variance, to make up for the noise that the fit removes.
    CautiousVarianceEstimator(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding,
                              double dt_sample, long nt_node, long nfreq_intervals, double variance_timescale,
                              double variance_correction, double prelude_timescale, const JointSplineFitSettings &settings = {});

    const double dt_sample;
    const double variance_timescale;
    const double variance_correction;
    const double prelude_timescale;

    // Derived in the constructor.
    const double var_weight;      // rate of the running mean, per segment: see BonsaiMaskFiller

    PipelineArray<float> pa_state;          // pstate, (nbeams, 2, nfreq): V and its denominator D at the end of the unpadded block
    PipelineArray<float> pa_V;              // global, (nbeams, nfreq, nt_padded/32)
    PipelineArray<float> pa_squares;        // scratch, (nbeams, nfreq, nt_unpadded/32): the sums of squares

    void declare_arrays(PipelineContext &ctx) override;

private:
    // launch_for_test() returns
    //
    //   squares   (nbeams, nfreq, nt_unpadded/32): the sums of squares, before the correction
    void launch_fits(FitWindow &w, PipelineContext &ctx) const override;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_CAUTIOUS_VARIANCE_ESTIMATOR_HPP
