#ifndef _PIRATE_CHIMEFRB_JOINT_FIT_TRANSFORM_HPP
#define _PIRATE_CHIMEFRB_JOINT_FIT_TRANSFORM_HPP

#include <map>
#include <string>
#include <vector>
#include <utility>
#include <cstdint>
#include <optional>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "JointSplineFit.hpp"
#include "Transform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// JointFitTransform: the base class of the transforms that fit splines in time and in frequency together. It has what they
// share: the splines, the lookback, the counters, the simulated noise and the launch. A subclass has its parameters, its own
// arrays, and the function launch_fits(), which says what to fit and what to make of it. For example, a detrender:
//
//     void MyDetrender::launch_fits(FitWindow &w, PipelineContext &ctx) const
//     {
//         w.fit();
//         w.write();
//     }
//
// The fit, and the class FitWindow, are described in JointSplineFit.hpp. Theory: notes/detrending.tex.
//
// THE WINDOW of a launch is what the splines are fitted to: the nt_node samples before the block (the "lookback"), then the
// padded block.
//
// PERSISTENT STATE. The lookback is the raw INPUT of the previous launch, intensity and RFI mask, at the last nt_node samples of its
// unpadded part. So launches must be consecutive blocks of one stream (a transform can't check that). All zeros is a lookback
// that is masked, the right start of a stream.
//
// FAILED FITS. If a fit fails in a beam, then the whole block counts as masked there. What the transform makes of a masked block is
// up to launch_fits(). The next block gets no lookback, and if the transform has changed the intensity, then the RFI mask is cleared.
// (Nothing else changes the RFI mask.) JointSplineFitSettings::failed_residual says when a fit has failed.
//
// SIMULATED NOISE. A transform that uses noise has a seed. The noise is a function of (seed, beam id, channel, absolute time
// sample). So launch() then needs PipelineContext::beam_ids, which must be consecutive, and t0, which must be a multiple of 128. It
// throws if it doesn't get them, before anything has changed.
//
// GEOMETRY RULES (checked by the constructor):
//   - nfreq/nfreq_rfi is 16 or 1, and nfreq is a multiple of 16;
//   - 1 <= nfreq_intervals <= 7, and nfreq >= 16*nfreq_intervals;
//   - nt_node is 32, 64 or a multiple of 128;
//   - nt_unpadded and nt_postpadding are multiples of nt_node, nt_postpadding >= nt_node, and the window has at most 15*nt_node
//     samples;
//   - with a seed, nt_unpadded is a multiple of 128.
//
// NOT REPRODUCIBLE BIT FOR BIT: the fit adds floats in random order. Results can only be compared with tolerances.

struct JointFitTransform : public GpuTransform
{
private:
    const JointSplineFit _fit;    // declared first: the members below are initialized from it

public:
    const long nt_node;           // samples between the nodes of the splines in time
    const long nfreq_intervals;   // intervals of the splines in frequency
    const JointSplineFitSettings settings;     // max_iterations is the limit in use, never 0
    const std::optional<uint64_t> seed;        // of the simulated noise, if the transform uses any
    const long nt_window;         // nt_node + nt_padded

    // Counters, shape (nbeams, number of joint fits per launch), int64 on the GPU. They are cumulative over the object's life, so
    // the caller reads and differences them.
    ksgpu::Array<long> flag_counts;         // fits that did not converge ("flagged"; often harmless)
    ksgpu::Array<long> iteration_counts;    // iterations of the solver
    ksgpu::Array<long> failed_counts;       // fits that failed
    ksgpu::Array<long> limit_counts;        // fits that reached the iteration limit

    PipelineArray<float> pa_saved_look;     // pstate, (nbeams, nfreq, nt_node): the lookback's intensity
    PipelineArray<uint> pa_saved_mask;      // pstate, (nbeams, nfreq_rfi, nt_node/32): the lookback's mask

    // Declares the arrays of this class. A subclass that has more arrays overrides it, and calls this one first.
    void declare_arrays(PipelineContext &ctx) override;

    void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask, PipelineContext &ctx,
                        cudaStream_t stream) const final;

    // FOR TESTS: launch(), which also returns copies of intermediate results, by name. They are new arrays, filled on 'stream'. The
    // header of the subclass lists them, at launch_fits().
    //
    //   force_fail   shape as the counters, nonzero to treat a fit as failed (it is not counted). An empty array: none.
    std::map<std::string, ksgpu::Array<float>> launch_for_test(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                                               PipelineContext &ctx, cudaStream_t stream,
                                                               const ksgpu::Array<int> &force_fail) const;

    // FOR TIMING: launch(), then waits for the GPU. Returns (name of the stage, milliseconds) in the order of the stages.
    std::vector<std::pair<std::string,double>> launch_timed(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                                            PipelineContext &ctx, cudaStream_t stream) const;

protected:
    // The first arguments are those of GpuTransform and the members above. Throws if they break the geometry rules.
    //
    //   num_joint_fits           how often launch_fits() calls FitWindow::fit().
    //   default_max_iterations   the iteration limit if settings.max_iterations is 0.
    JointFitTransform(const std::string &class_name, long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding,
                      long nt_node, long nfreq_intervals, const JointSplineFitSettings &settings, long num_joint_fits,
                      const std::optional<uint64_t> &seed = std::nullopt, long default_max_iterations = 16);

    // The fits of a launch, and what is made of them.
    virtual void launch_fits(FitWindow &w, PipelineContext &ctx) const = 0;

private:
    PipelineArray<char> _pa_fit_scratch;    // FitWindowArgs::scratch

    // See FitWindowArgs for the last three arguments, which can be empty.
    void _launch(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream,
                 StageTimer *timer, std::map<std::string, ksgpu::Array<float>> *kept, const ksgpu::Array<int> &force_fail) const;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_JOINT_FIT_TRANSFORM_HPP
