#ifndef _PIRATE_CHIMEFRB_JOINT_FIT_TRANSFORM_HPP
#define _PIRATE_CHIMEFRB_JOINT_FIT_TRANSFORM_HPP

#include <map>
#include <memory>
#include <string>
#include <vector>
#include <utility>
#include <cstdint>
#include <optional>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "JointSplineFit.hpp"
#include "PipelineTransform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// JointFitTransform: the base class of the transforms that fit splines in time and in frequency together. It has what they
// share: the splines, the samples before the block (the "lookback"), the counters, the simulated noise and the launch.
//
// The python docstring (in src_pybind11/pirate_pybind11_chimefrb.cpp) describes all this for users: the fit and its window, the persistent
// state, failed fits, and the rules for the arguments. The python side is in pirate_frb/chimefrb/cpp_transforms.py.
//
// TO WRITE A SUBCLASS: it has its parameters, its own arrays, and the function launch_fits(), which says what to fit and what to
// make of it. For example, a detrender:
//
//     void MyDetrender::launch_fits(FitWindow &w, PipelineContext &ctx) const
//     {
//         w.fit();
//         w.write();
//     }
//
// The class FitWindow (JointSplineFit.hpp) makes the fits. It also takes care of the lookback and of failed fits: after a failed
// fit, FitWindow::mask() is 0 in this beam, and a kernel of the subclass must treat this like any other masked block.

struct JointFitTransform : public PipelineTransform
{
    const long nt_node;           // samples between the nodes of the splines in time
    const long nfreq_intervals;   // intervals of the splines in frequency
    const JointSplineFitSettings settings;     // max_iterations is the limit in use, never 0
    const std::optional<uint64_t> seed;        // of the simulated noise, if the transform uses any
    const long nt_window;         // nt_node + nt_padded

    // Counters, shape (nbeams, number of joint fits per launch), on the GPU. They are cumulative over the object's life. Empty before
    // initialize().
    ksgpu::Array<long> flag_counts;         // fits that did not converge ("flagged")
    ksgpu::Array<long> iteration_counts;    // iterations of the solver
    ksgpu::Array<long> failed_counts;       // fits that failed
    ksgpu::Array<long> limit_counts;        // fits that reached the iteration limit

    PipelineArray<float> pa_saved_look;     // pstate, (nbeams, nfreq, nt_node): the lookback's intensity
    PipelineArray<uint> pa_saved_mask;      // pstate, (nbeams, nfreq_coarse, nt_node/32): the lookback's mask

    // Makes the tables of the fit and the counters, and declares the arrays of this class. Throws if the number of channels breaks a rule in
    // the python docstring. A subclass that has more to do overrides it, and calls this one first.
    void initialize_checked(PipelineContext &ctx) override;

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
    // Needs the splines, Params::detrender_*. Throws if an argument breaks a rule in the python docstring.
    //
    //   num_joint_fits           how often launch_fits() calls FitWindow::fit().
    //   uses_noise               whether the transform uses simulated noise. If so, it also needs Params::seed.
    //   default_max_iterations   the iteration limit if settings.max_iterations is 0.
    JointFitTransform(const std::string &class_name, const Params &params, const JointSplineFitSettings &settings, long num_joint_fits,
                      bool uses_noise = false, long default_max_iterations = 16);

    // The fits of a launch, and what is made of them.
    virtual void launch_fits(FitWindow &w, PipelineContext &ctx) const = 0;

private:
    const long _num_joint_fits;
    std::unique_ptr<const JointSplineFit> _fit;    // null before initialize()
    PipelineArray<char> _pa_fit_scratch;           // FitWindowArgs::scratch

    // See FitWindowArgs for the last three arguments, which can be empty.
    void _launch(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream,
                 StageTimer *timer, std::map<std::string, ksgpu::Array<float>> *kept, const ksgpu::Array<int> &force_fail) const;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_JOINT_FIT_TRANSFORM_HPP
