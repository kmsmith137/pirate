#ifndef _PIRATE_CHIMEFRB_MASK_FILLING_JOINT_DETRENDER_HPP
#define _PIRATE_CHIMEFRB_MASK_FILLING_JOINT_DETRENDER_HPP

#include <string>
#include <vector>
#include <cstdint>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "JointSplineFit.hpp"
#include "Transform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif

struct MfArgs;   // defined in MaskFillingJointDetrender.cu


// MaskFillingJointDetrender: detrends a block and fills its RFI mask, so that the statistics of the
// output do not depend on the mask. The last transform of a chain, in place of a GpuJointDetrender
// and a BonsaiMaskFiller. Its python side is in pirate_frb/chimefrb/cpp_transforms.py, its docstring
// for users in the pybind11 binding; the operation is defined by the numpy reference
// pirate_frb.chimefrb.ReferenceMaskFillingJointDetrender. Theory: notes/detrending.tex.
//
// Why not simply detrend, then put noise under the mask? The noise would not have gone through the
// detrender, so filled samples would keep the slow fluctuations that the detrender removes from
// the others, and the variance of a dedispersed sum would depend on the mask. Here, per beam:
//
//   1. FIT 1: a joint fit (GpuJointDetrender's, on the same window: the lookback, then the padded
//      block) with weights M, the RFI mask. r = its residual.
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
// FAILED FITS. Fits 1 and 2 are iterative and can fail (GpuJointDetrender says when). With
// mask_if_unconverged = true, a beam with a failed fit is treated as if the whole block were masked:
// z = n' everywhere, the RFI mask of the padded block is cleared, and the next block gets no
// lookback; if fit 1 failed, the estimator sees a masked block too. The output is then still
// statistically right, and W still varies slowly. With false, a failure is only counted, unless it is
// a numerical breakdown (jd_flag_nan: the squared residual norm is NaN, infinite or negative, from
// non-finite or huge data), which is always treated this way. Fit 3 does not iterate, and cannot fail.
//
// The RFI mask is otherwise unchanged. The intensity is replaced by x on all nt_padded samples; as
// for every transform, the postpadding's output is not meant to be used (V and W are held there).
//
// VARIANCE ESTIMATES. uses_variance_estimates is true: bonsai_varest (V, D, W per channel, see GpuTransform)
// is the estimator's state, updated by every launch as BonsaiMaskFiller does. Channels without a V yet
// (V = 0) get Nhat = Vbar if they have valid samples, and until any channel has one the output is 0.
//
// PERSISTENT STATE. Per beam: the lookback's raw INPUT (intensity and mask words, as in
// GpuJointDetrender), then V and W on its segments. All zeros is the start of a stream.
//
// NOISE. n' and n'' are uniform, from one random field that is a function of (seed, beam_id + b,
// channel, absolute time sample): the field BonsaiMaskFillingKernel uses. So launch() needs the
// block's beam_id and t0 (-1, "unknown", is refused), and t0 must be a multiple of 128.
//
// GEOMETRY RULES: GpuJointDetrender's (JointDetrender.hpp), and nt_unpadded a multiple of 128.
// Like GpuJointDetrender, not reproducible bit for bit, and one instance may be launched on several
// streams at once.

struct MaskFillingJointDetrender : public GpuTransform
{
private:
    const JointSplineFit _fit;    // the three fits; declared first: members below are initialized from it

public:
    // (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding): the geometry, as in GpuTransform.
    // dt_sample, the three timescales (seconds) and seed: as in BonsaiMaskFiller (BonsaiMaskFiller.hpp).
    // nt_node, nfreq_intervals: as in GpuJointDetrender. mask_fill_variance_floor: 'floor' above, in
    // (0, 1]; below about 0.003, some solves of fit 2 on heavily masked blocks need more than 16
    // iterations. maxiter: for tests, as in GpuJointDetrender.
    //
    // Throws on whatever GpuTransform throws on, and on arguments that break the rules above.
    MaskFillingJointDetrender(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding,
                              double dt_sample, long nt_node, long nfreq_intervals, double variance_timescale,
                              double reweighting_timescale, double prelude_timescale,
                              double mask_fill_variance_floor, bool mask_if_unconverged, uint64_t seed,
                              long maxiter = JointSplineFit::max_iterations);

    ~MaskFillingJointDetrender();

    // Inherited from GpuTransform: nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_padded,
    // scratch_nelts, pstate_nelts, uses_variance_estimates (true), launch().
    const double dt_sample;
    const long nt_node;
    const long nfreq_intervals;
    const double variance_timescale;
    const double reweighting_timescale;
    const double prelude_timescale;        // not used by the transform: see BonsaiMaskFiller
    const double mask_fill_variance_floor;
    const bool mask_if_unconverged;
    const uint64_t seed;
    const long maxiter;

    // Derived in the constructor.
    const double var_weight;               // the estimator's rates per segment: see BonsaiMaskFiller
    const double w_clamp;
    const long nt_window;                  // nt_node + nt_padded: the samples of the fit window

    // Diagnostic counters, int64 on the GPU, cumulative over the object's life. The first three have
    // shape (nbeams, 2), a column each for fits 1 and 2:
    //   flag_counts       launches whose solve was flagged;
    //   iteration_counts  solver iterations, summed over launches;
    //   failed_counts     launches whose solve failed, whatever mask_if_unconverged is;
    //   floored_counts    shape (nbeams,): channels with 0 < V < floor * Vbar at the block end, summed
    //                     over launches.
    ksgpu::Array<long> flag_counts;
    ksgpu::Array<long> iteration_counts;
    ksgpu::Array<long> failed_counts;
    ksgpu::Array<long> floored_counts;

    // legacy_launch_checked(): asynchronously launch the kernels, and return without synchronizing. Called by
    // GpuTransform::launch(), which checks the arguments first.
    //
    //   intensity      shape (nbeams, nfreq, nt_padded). Overwritten with the output x.
    //   rfi_mask       shape (nbeams, nfreq_rfi, nt_padded/32). Read; cleared for a beam with a failed fit.
    //   bonsai_varest  shape (nbeams, 3, nfreq). Read and updated.
    //   pstate, scratch  as in GpuTransform.
    //   beam_id        beam b's random numbers are those of beam id beam_id + b, which must be < 2^32.
    //   t0             the absolute index of the first sample, a multiple of 128.
    //
    // Throws if beam_id or t0 is -1 (unknown), if t0 is not a multiple of 128, or if
    // beam_id + nbeams > 2^32.
    void legacy_launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        ksgpu::Array<float> &bonsai_varest, ksgpu::Array<float> &pstate,
                        ksgpu::Array<float> &scratch, long beam_id, long t0,
                        cudaStream_t stream) const override;

    // FOR TESTS: launch(), which also returns copies of what the stages hand to each other, each a new
    // GPU array filled on 'stream'. The window arrays cover nt_window samples, lookback included.
    //
    //   force_fail  empty, or shape (nbeams, 2), nonzero to treat fit 1 or fit 2 of a beam as failed
    //               (whatever mask_if_unconverged is; the counters do not count it).
    struct Intermediates {
        ksgpu::Array<float> r;     // (nbeams, nfreq, nt_window): fit 1's residual
        ksgpu::Array<float> V, W;  // (nbeams, nfreq, nt_window/32): the estimates per segment
        ksgpu::Array<float> w2;    // (nbeams, nfreq, nt_window/32): fit 2's weights before the mask, Vbar/Nhat
        ksgpu::Array<float> vbar;  // (nbeams,): 0 if no channel has an estimate
        ksgpu::Array<float> z;     // (nbeams, nfreq, nt_window): the filled data
    };
    Intermediates launch_for_test(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                  ksgpu::Array<float> &bonsai_varest, ksgpu::Array<float> &pstate,
                                  ksgpu::Array<float> &scratch, long beam_id, long t0, cudaStream_t stream,
                                  const ksgpu::Array<int> &force_fail) const;

    // For timing runs: launch() with CUDA events between the stages; synchronizes, and returns their
    // durations in milliseconds (names: stage_names()).
    std::vector<double> launch_timed(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                     ksgpu::Array<float> &bonsai_varest, ksgpu::Array<float> &pstate,
                                     ksgpu::Array<float> &scratch, long beam_id, long t0,
                                     cudaStream_t stream) const;
    static std::vector<std::string> stage_names();

    // Static timing function (called via 'python -m pirate_frb time --cfrb'), at CHIME's geometry.
    static void time_selected();

private:
    const long _pstate_beam_stride;    // elements: the fit's lookback, then V and W on its segments

    // Fills an MfArgs (what the kernels need) for one launch.
    void _fill_args(MfArgs &m, ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                    ksgpu::Array<float> &bonsai_varest, ksgpu::Array<float> &pstate,
                    ksgpu::Array<float> &scratch, long beam_id, long t0) const;

    // The workspace, sized (m == nullptr) or carved: the fit's, then this class's own.
    void _carve(ScratchLayout &lay, MfArgs *m) const;

    // The launch sequence; 'timer' and 'out' may be null.
    void _launch(MfArgs &m, cudaStream_t stream, StageTimer *timer, Intermediates *out) const;

    // The argument checks of launch(), for the two entry points that bypass it.
    void _check_direct_launch(const ksgpu::Array<float> &intensity, const ksgpu::Array<uint> &rfi_mask,
                              const ksgpu::Array<float> &bonsai_varest, const ksgpu::Array<float> &pstate,
                              const ksgpu::Array<float> &scratch) const;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_MASK_FILLING_JOINT_DETRENDER_HPP
