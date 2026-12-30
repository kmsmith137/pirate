#ifndef _PIRATE_CHIMEFRB_MASK_FILLING_JOINT_DETRENDER_HPP
#define _PIRATE_CHIMEFRB_MASK_FILLING_JOINT_DETRENDER_HPP

#include <cstdint>

#include "JointFitTransform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// MaskFillingJointDetrender: detrends a block and fills its RFI mask, so that the statistics of the
// output do not depend on the mask. It takes the place of a detrender and a BonsaiMaskFiller, before the dedisperser.
//
// JointFitTransform.hpp has what is not specific to this class: the window of the fits, the lookback, geometry rules,
// counters, and the noise. The docstring for users is in the pybind11 binding, and the python side in
// pirate_frb/chimefrb/cpp_transforms.py. The numpy reference pirate_frb.chimefrb.ReferenceMaskFillingJointDetrender defines the
// operation. Theory: notes/detrending.tex.
//
// Why not simply detrend, then put noise under the mask? The noise would not have gone through the
// detrender, so filled samples would keep the slow fluctuations that the detrender removes from
// the others, and the variance of a dedispersed sum would depend on the mask. Here, per beam:
//
//   1. FIT 1: a joint fit with weights M, the RFI mask. r = its residual.
//   2. THE ESTIMATOR of BonsaiMaskFillingKernel, on r over the unpadded block: per channel and
//      32-sample SEGMENT, a running variance V, and a running weight W that moves toward the
//      segment's unmasked fraction by at most w_clamp per segment.
//   3. FIT 2: a joint fit with inverse-variance weights M/Nhat, on r + n''. Nhat = max(V, floor * Vbar)
//      is V with a floor, Vbar the median of V over channels, and n'' simulated noise of variance
//      2 Nhat - V, which makes up for the variance that the fit takes from the data. At valid
//      samples z = r minus the fit (without n''), at masked samples z = n', noise of variance V.
//      Then z is statistically the same as noise of variance V with no mask.
//   4. FIT 3: the time fit to z, then the frequency fit to what is left, both with weights W and
//      without the mask; the output is x = W (z - both fits).
//
// So the output carries only the SLOWLY VARYING weights W (at most w_clamp per segment). Anything
// that made W jump would be a design error.
//
// A LIMIT. The mask leaves no trace in the variance as long as fit 2, which works on fit 1's residual,
// keeps every spline that fit 1 has removed. The solver drops splines that the valid samples barely
// constrain, and the two fits have different weights. So at a time sample where a frequency spline is right
// at the dropping cutoff, fit 1 can keep it and fit 2 drop it, and the variance at that sample is then
// off. This takes a sample with very few valid channels in some part of the band: it was seen with one valid
// mask channel out of four, and at none of 2.56 million samples of real CHIME masks.
//
// FAILED FITS. Fits 1 and 2 are iterative, and can fail. Then z = n' in the whole block, and if it was fit 1, the estimator
// sees a masked block too. So the output is still statistically right, and W still varies slowly. Fit 3 does not iterate, and
// cannot fail.
//
// The intensity is replaced by x on all nt_padded samples. As for every transform, the postpadding's output is not meant to be
// used (V and W are held there).
//
// VARIANCE ESTIMATES. As in BonsaiMaskFiller (BonsaiMaskFiller.hpp), the estimator's state is a pstate array
// of shape (nbeams, 3, nfreq), with rows V, D, W, and the transform creates the globals 'V' and 'W', of shape
// (nbeams, nfreq, nt_padded/32): the values after each segment of the block, with the last value of the
// unpadded part repeated in the postpadding. Channels without a V yet (V = 0) get Nhat = Vbar if they have
// valid samples, and until any channel has one the output is 0.
//
// OTHER PERSISTENT STATE: V and W on the segments of the lookback.
//
// NOISE. n' and n'' are uniform, from one random field, which BonsaiMaskFillingKernel uses too.

struct MaskFillingJointDetrender : public JointFitTransform
{
    // The first arguments, nt_node, nfreq_intervals, seed and settings: see JointFitTransform.
    // dt_sample, the three timescales (seconds): as in BonsaiMaskFiller (BonsaiMaskFiller.hpp).
    // mask_fill_variance_floor: 'floor' above, in (0, 1]; below about 0.003, some solves of fit 2 on heavily masked blocks
    // need more than 16 iterations.
    //
    // Throws on arguments that break the rules.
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

    // A counter besides those of JointFitTransform, shape (nbeams,), int64 on the GPU: channels with 0 < V < floor * Vbar at the
    // block end, summed over launches.
    ksgpu::Array<long> floored_counts;

    // Pstate.
    PipelineArray<float> pa_state;           // (nbeams, 3, nfreq): the estimator's V, D, W at the block end
    PipelineArray<float> pa_saved_V;         // (nbeams, nfreq, nt_node/32): V on the lookback's segments
    PipelineArray<float> pa_saved_W;         // same, for W

    // Globals 'V' and 'W'.
    PipelineArray<float> pa_block_V, pa_block_W;   // (nbeams, nfreq, nt_padded/32)

    // Scratch. The window arrays have one value per segment of the fit window, lookback included.
    PipelineArray<float> pa_V, pa_W;         // (nbeams, nfreq, nt_window/32)
    PipelineArray<float> pa_w2, pa_amp;      // same: fit 2's weights before the mask, and the amplitude of n''
    PipelineArray<float> pa_vbar;            // (nbeams,)

    void declare_arrays(PipelineContext &ctx) override;

private:
    // launch_for_test() returns
    //
    //   r      (nbeams, nfreq, nt_window): fit 1's residual
    //   V, W   (nbeams, nfreq, nt_window/32): the estimates per segment
    //   w2     (nbeams, nfreq, nt_window/32): fit 2's weights before the mask, Vbar/Nhat
    //   vbar   (nbeams,): 0 if no channel has an estimate
    //   z      (nbeams, nfreq, nt_window): the filled data
    void launch_fits(FitWindow &w, PipelineContext &ctx) const override;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_MASK_FILLING_JOINT_DETRENDER_HPP
