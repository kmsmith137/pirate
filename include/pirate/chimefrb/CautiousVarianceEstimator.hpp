#ifndef _PIRATE_CHIMEFRB_CAUTIOUS_VARIANCE_ESTIMATOR_HPP
#define _PIRATE_CHIMEFRB_CAUTIOUS_VARIANCE_ESTIMATOR_HPP

#include "JointFitTransform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// CautiousVarianceEstimator: estimates the noise variance V of every channel, every 32 samples. It creates the
// global 'V', for a later transform that detrends the data. It does NOT change the intensity or the RFI mask.
//
// JointFitTransform.hpp has what is not specific to this class: the window of the fit, the lookback, geometry rules, counters. The
// docstring for users is in the pybind11 binding, and the python side in pirate_frb/chimefrb/cpp_transforms.py. The
// numpy reference pirate_frb.chimefrb.ReferenceCautiousVarianceEstimator defines the operation. (Not to be confused with
// the python class ChimeVarianceEstimator, which is about the variance of the dedisperser's output.)
//
// Per beam:
//
//   1. A joint spline fit, with weight 1 at good samples. It is only used to remove the baseline, which is much larger than the
//      noise.
//   2. For every channel and segment of 32 samples of the unpadded block: the sum of squares of the residual over the
//      good samples, times 'variance_correction'.
//   3. From these, bonsai's running mean V (BonsaiMaskFillingKernel.hpp has the formulas). It averages over good
//      samples only, so a channel keeps its V while it is masked. V = 0 means "no estimate yet".
//
// VARIANCE CORRECTION. The fit removes a little of the noise together with the baseline, so the residual's variance is
// too small. The factor makes up for this. It depends on the fit (nt_node, nfreq_intervals), and is about 1.004 for nodes
// every 512 samples and 6 frequency intervals. (It also depends a little on the data: on the number of good channels, and on
// how much the noise differs between channels, since the fit gives all good samples the same weight.)
//
// FAILED FITS. If the fit fails, then the whole block counts as masked, so V keeps its last value. The RFI mask is not changed,
// since the intensity isn't either. So a later transform must have its own way to detect such data.
//
// THE GLOBAL 'V' has shape (nbeams, nfreq, nt_padded/32), like the V of the mask fillers. Element [b,f,s] is the value
// after samples 32*s ... 32*s+31 of the block. In the postpadding, the last value of the unpadded part is repeated, since
// these samples come again in the next block.
//
// OTHER PERSISTENT STATE: V and its denominator D (see BonsaiMaskFillingKernel.hpp).

struct CautiousVarianceEstimator : public JointFitTransform
{
    // The first arguments, nt_node, nfreq_intervals and settings: see JointFitTransform.
    // dt_sample, variance_timescale, prelude_timescale: in seconds, as in BonsaiMaskFiller (BonsaiMaskFiller.hpp). So V
    // averages over a time that is much shorter than variance_timescale (3.4 seconds for 200), and prelude_timescale is
    // not used by the transform.
    //
    // Throws on arguments that break the rules of JointFitTransform, if a time or variance_correction is not positive
    // and finite (prelude_timescale may be 0), and if variance_timescale is too short for dt_sample.
    CautiousVarianceEstimator(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding,
                              double dt_sample, long nt_node, long nfreq_intervals, double variance_timescale,
                              double variance_correction, double prelude_timescale, const JointSplineFitSettings &settings = {});

    const double dt_sample;
    const double variance_timescale;
    const double variance_correction;
    const double prelude_timescale;

    // Derived in the constructor.
    const double var_weight;      // rate of the running mean, per segment: see BonsaiMaskFiller

    PipelineArray<float> pa_state;          // pstate, (nbeams, 2, nfreq): V and D at the block end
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
