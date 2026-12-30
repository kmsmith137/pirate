#ifndef _PIRATE_CHIMEFRB_CAUTIOUS_VARIANCE_ESTIMATOR_HPP
#define _PIRATE_CHIMEFRB_CAUTIOUS_VARIANCE_ESTIMATOR_HPP

#include <map>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "JointSplineFit.hpp"
#include "Transform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// CautiousVarianceEstimator: estimates the noise variance V of every channel, every 32 samples. It creates the
// global 'V', for a later transform that detrends the data. It does NOT change the intensity or the RFI mask.
//
// Its python side is in pirate_frb/chimefrb/cpp_transforms.py, its docstring for users in the pybind11 binding. The
// numpy reference pirate_frb.chimefrb.ReferenceCautiousVarianceEstimator defines the operation. (Not to be confused with
// the python class ChimeVarianceEstimator, which is about the variance of the dedisperser's output.)
//
// Per beam:
//
//   1. A joint spline fit (the one of GpuJointDetrender, on the same window: the lookback, then the padded block), with
//      weight 1 at good samples. It is only used to remove the baseline, which is much larger than the noise.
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
// FAILED FITS. If the fit fails (GpuJointDetrender says when: no convergence, or NaN or infinity at a good sample),
// then the whole block counts as masked, so V keeps its last value. The next block gets no lookback, so that the bad data
// can't disturb its fit. The RFI mask is not changed. So a later transform must have its own way to detect such data.
//
// THE GLOBAL 'V' has shape (nbeams, nfreq, nt_padded/32), like the V of the mask fillers. Element [b,f,s] is the value
// after samples 32*s ... 32*s+31 of the block. In the postpadding, the last value of the unpadded part is repeated, since
// these samples come again in the next block.
//
// PERSISTENT STATE: V and its denominator D (see BonsaiMaskFillingKernel.hpp), and the raw lookback, as in
// GpuJointDetrender. All zeros is the start of a stream. Launches must be consecutive blocks.
//
// GEOMETRY RULES: those of GpuJointDetrender (JointDetrender.hpp). Like GpuJointDetrender, not reproducible bit for bit.

struct CautiousVarianceEstimator : public GpuTransform
{
private:
    const JointSplineFit _fit;    // declared first: members below are initialized from it

public:
    // (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding): the geometry, as in GpuTransform.
    // nt_node, nfreq_intervals, maxiter: as in GpuJointDetrender.
    // dt_sample, variance_timescale, prelude_timescale: in seconds, as in BonsaiMaskFiller (BonsaiMaskFiller.hpp). So V
    // averages over a time that is much shorter than variance_timescale (3.4 seconds for 200), and prelude_timescale is
    // not used by the transform.
    //
    // Throws on whatever GpuTransform throws on, on the geometry rules, if a time or variance_correction is not positive
    // and finite (prelude_timescale may be 0), and if variance_timescale is too short for dt_sample.
    CautiousVarianceEstimator(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding,
                              double dt_sample, long nt_node, long nfreq_intervals, double variance_timescale,
                              double variance_correction, double prelude_timescale,
                              long maxiter = JointSplineFit::max_iterations);

    ~CautiousVarianceEstimator();

    const double dt_sample;
    const long nt_node;
    const long nfreq_intervals;
    const double variance_timescale;
    const double variance_correction;
    const double prelude_timescale;
    const long maxiter;

    // Derived in the constructor.
    const double var_weight;      // rate of the running mean, per segment: see BonsaiMaskFiller
    const long nt_window;         // nt_node + nt_padded: the samples of the fit window

    // Diagnostic counters, as in GpuJointDetrender: shape (nbeams,), int64 on the GPU, cumulative over the object's life.
    ksgpu::Array<long> flag_counts;         // launches whose fit was flagged
    ksgpu::Array<long> iteration_counts;    // solver iterations, summed over launches
    ksgpu::Array<long> failed_counts;       // launches whose fit failed

    PipelineArray<float> pa_state;          // pstate, (nbeams, 2, nfreq): V and D at the block end
    PipelineArray<float> pa_saved_look;     // pstate, (nbeams, nfreq, nt_node): the lookback's intensity
    PipelineArray<uint> pa_saved_mask;      // pstate, (nbeams, nfreq_rfi, nt_node/32): the lookback's mask
    PipelineArray<float> pa_V;              // global, (nbeams, nfreq, nt_padded/32)
    PipelineArray<char> pa_fit_scratch;     // scratch, 1-d: FitWindowArgs::scratch
    PipelineArray<float> pa_squares;        // scratch, (nbeams, nfreq, nt_unpadded/32): the sums of squares

    void declare_arrays(PipelineContext &ctx) override;

    // launch_checked(): asynchronously launch the kernels, and return without synchronizing. Called by
    // GpuTransform::launch(), which checks the arguments first. Both arrays are read only.
    void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        PipelineContext &ctx, cudaStream_t stream) const override;

    // FOR TESTS: launch(), which also returns a copy of the sums of squares, before the correction: 'squares', a new GPU
    // array of shape (nbeams, nfreq, nt_unpadded/32), filled on 'stream'.
    //
    //   force_fail  empty, or shape (nbeams,), nonzero to treat the fit of a beam as failed (the counters do not count it).
    std::map<std::string, ksgpu::Array<float>> launch_for_test(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                                               PipelineContext &ctx, cudaStream_t stream,
                                                               const ksgpu::Array<int> &force_fail) const;

    // For timing runs: launch() with CUDA events between the stages; synchronizes, and returns their
    // durations in milliseconds (names: stage_names()).
    std::vector<double> launch_timed(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                     PipelineContext &ctx, cudaStream_t stream) const;
    static std::vector<std::string> stage_names();

private:
    // The fits of a launch, and what is made of them.
    void launch_fits(FitWindow &w, PipelineContext &ctx) const;

    FitWindowArgs _window_args(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask, PipelineContext &ctx,
                               cudaStream_t stream) const;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_CAUTIOUS_VARIANCE_ESTIMATOR_HPP
