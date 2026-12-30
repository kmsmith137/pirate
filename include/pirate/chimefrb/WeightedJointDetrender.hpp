#ifndef _PIRATE_CHIMEFRB_WEIGHTED_JOINT_DETRENDER_HPP
#define _PIRATE_CHIMEFRB_WEIGHTED_JOINT_DETRENDER_HPP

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


// WeightedJointDetrender: fits a smooth baseline to the raw intensity, with a weight W for every channel and 32 samples,
// subtracts it, and multiplies the result by W. Masked samples become 0. So the output can be dedispersed as it is, and
// every channel then counts with weight W. It reads the global 'W', which an earlier transform has created (for
// example AspirationalVarianceEstimator). It works for any weights, and knows nothing about noise variances.
//
// Its docstring for users is in the pybind11 binding, and its python side in pirate_frb/chimefrb/cpp_transforms.py. The
// numpy reference pirate_frb.chimefrb.ReferenceWeightedJointDetrender defines the operation. Theory: notes/detrending.tex.
//
// Per beam, on the window of GpuJointDetrender (JointDetrender.hpp: nt_node samples before the block, the "lookback", then
// the padded block), with X = (RFI mask) * W:
//
//     output = X * (intensity - fit),
//
// where 'fit' is the sum of splines in time and in frequency that minimizes sum X (intensity - fit)^2. The weights in the
// fit are the ones that multiply the residual. So at every time sample, the output is orthogonal to every frequency
// spline, for any W (up to the accuracy of the fit). In particular, its sum over channels is 0.
//
// THE GLOBAL 'W' has shape (nbeams, nfreq, nt_window/32), nt_window = nt_node + nt_padded. It starts nt_node samples BEFORE
// the block. Finite, >= 0. A sample with W = 0 counts as masked, and its intensity may be anything, NaN included.
//
// FAILED FITS. If the fit fails (GpuJointDetrender says when), then the whole block counts as masked: the output is 0, the RFI mask
// is cleared, and the next block gets no lookback. The RFI mask is not changed otherwise.
//
// PERSISTENT STATE: the raw intensity and RFI mask of the lookback, as in GpuJointDetrender. W is not saved: the global has
// the weights of the lookback, and they can differ from those in the previous launch. All zeros is the start of a
// stream (a lookback that is masked). Launches must be consecutive blocks.
//
// GEOMETRY RULES: those of GpuJointDetrender. Like GpuJointDetrender, not reproducible bit for bit.

struct WeightedJointDetrender : public GpuTransform
{
private:
    const JointSplineFit _fit;    // declared first: the members below are initialized from it

public:
    // The largest value of maxiter, and its default. With few good channels, the fit can need more iterations than the 16 of
    // the other transforms. And a high limit is cheap: ordinary data converge after a few iterations, and the other ones
    // then do almost nothing.
    static constexpr long max_iterations = 64;

    // (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding): the geometry, as in GpuTransform.
    // nt_node, nfreq_intervals: the splines, as in GpuJointDetrender.
    // maxiter: the most iterations per beam and launch, from 1 to max_iterations. Smaller values are for tests.
    //
    // Throws on whatever GpuTransform throws on, and on the geometry rules of GpuJointDetrender.
    WeightedJointDetrender(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding,
                           long nt_node, long nfreq_intervals, long maxiter = max_iterations);

    ~WeightedJointDetrender();

    const long nt_node;
    const long nfreq_intervals;
    const long maxiter;
    const long nt_window;         // nt_node + nt_padded: the samples of the fit window

    // Diagnostic counters, shape (nbeams,), int64 on the GPU, cumulative over the object's life. As in GpuJointDetrender:
    ksgpu::Array<long> flag_counts;         // launches whose fit was flagged
    ksgpu::Array<long> iteration_counts;    // solver iterations, summed over launches
    ksgpu::Array<long> failed_counts;       // launches whose fit failed
    ksgpu::Array<long> slow_counts;         // launches that did not reach the tolerance within maxiter iterations

    PipelineArray<float> pa_W;                 // global, (nbeams, nfreq, nt_window/32): from an earlier transform
    PipelineArray<float> pa_saved_intensity;   // pstate, (nbeams, nfreq, nt_node): the lookback's intensity
    PipelineArray<uint> pa_saved_mask;         // pstate, (nbeams, nfreq_rfi, nt_node/32): the lookback's mask
    PipelineArray<char> pa_fit_scratch;        // scratch, 1-d: FitWindowArgs::scratch

    void declare_arrays(PipelineContext &ctx) override;

    // launch_checked(): asynchronously launch the kernels, and return without synchronizing. Called by
    // GpuTransform::launch(), which checks the arguments first.
    //
    //   intensity   shape (nbeams, nfreq, nt_padded). Overwritten with the output.
    //   rfi_mask    shape (nbeams, nfreq_rfi, nt_padded/32). Read; cleared for a beam whose fit has failed.
    void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        PipelineContext &ctx, cudaStream_t stream) const override;

    // FOR TESTS: launch(), with fits that are treated as failed. force_fail: shape (nbeams,), int32 on the GPU, nonzero for
    // the beams whose fit is to fail (the counters do not count them). The return value is empty.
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

#endif  // _PIRATE_CHIMEFRB_WEIGHTED_JOINT_DETRENDER_HPP
