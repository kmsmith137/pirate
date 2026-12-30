#ifndef _PIRATE_CHIMEFRB_JOINT_SPLINE_FIT_HPP
#define _PIRATE_CHIMEFRB_JOINT_SPLINE_FIT_HPP

#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif

struct JdArgs;         // defined in JointDetrenderKernels.hpp


// StageTimer: times the stages of a launch, for a transform's launch_timed(). Each mark() records a
// CUDA event and names the stage that ends there; finish() synchronizes and returns the durations.
class StageTimer
{
public:
    explicit StageTimer(cudaStream_t stream);    // records the start of the first stage
    ~StageTimer();
    StageTimer(const StageTimer &) = delete;
    StageTimer &operator=(const StageTimer &) = delete;

    void mark(const std::string &stage);
    std::vector<double> finish() const;          // milliseconds, one per mark()

    std::string prefix;                          // prepended to the names given to mark()
    std::vector<std::string> names;

private:
    void _record();
    const cudaStream_t _stream;
    std::vector<cudaEvent_t> _events;
};


// JointSplineFit: the joint time + frequency spline fit, for the transforms that are built on it:
// GpuJointDetrender (JointDetrender.hpp, one fit per launch), MaskFillingJointDetrender
// (MaskFillingJointDetrender.hpp, three), CautiousVarianceEstimator (CautiousVarianceEstimator.hpp,
// one), CautiousDetrender (CautiousDetrender.hpp, two) and WeightedJointDetrender (WeightedJointDetrender.hpp, one). Not a
// transform itself. It owns what the fits of one geometry share: the geometry checks, the tables, the layout of the workspace and the launch
// sequence of the kernels (JointDetrenderKernels.cu). See JointDetrender.hpp for what is fitted,
// and notes/detrending.tex for the theory.
//
// Everything about one launch is in a JdArgs (JointDetrenderKernels.hpp). Usage, per launch:
//
//     JdArgs a;
//     fit.init_args(a, intensity, rfi_mask, saved_look, saved_mask);
//     fit.set_scratch(a, scratch);
//     // ... set the members of 'a' that the caller owns: weights, counters, options
//
//     fit.swap_lookback(a, stream);    // once per launch
//     fit.solve(a, stream);
//     fit.write_output(a, stream);
//
// solve() and write_output() may be called again with other weights, on the same window mask. After
// solve(), a caller that cares whether it converged runs jd_launch_failure_test(): before the next
// solve(), and before write_output() if the output form is jd_out_fill, jd_out_fill_scaled or
// jd_out_masked_weighted, which depend on it.

class JointSplineFit
{
public:
    // The largest 'maxiter' that a transform can have, unless it asks for another limit. It is also the default
    // of 'maxiter' in the transforms that use this limit, so a change would change their results.
    static constexpr long max_iterations = 16;

    // The geometry of the transform 'class_name' (which prefixes the error messages), with the rules in
    // JointDetrender.hpp. Allocates the tables on the current CUDA device.
    //
    // maxiter: the most iterations per beam and fit, from 1 to maxiter_limit.
    JointSplineFit(const std::string &class_name, long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded,
                   long nt_postpadding, long nt_node, long nfreq_intervals, long maxiter,
                   long maxiter_limit = max_iterations);

    const long nbeams;
    const long nfreq;
    const long nfreq_rfi;
    const long nt_unpadded;
    const long nt_padded;
    const long nt_node;
    const long nfreq_intervals;
    const long maxiter;

    const long nt_window;      // nt_node + nt_padded: the samples of the fit window
    const long nint_t;         // nt_window / nt_node: the time intervals of the window
    const long nrow_stride;    // array stride of the kernels' row layout

    // Fills in the geometry, the constants, the tables and the caller's arrays. 'saved_look' and
    // 'saved_mask' are pstate arrays of the transform (JdArgs has their shapes), for the raw lookback.
    // The other members get defaults: weights 1, a full solve, no noise, and the
    // residual on the block as output. The counters are left null: the caller must set them.
    void init_args(JdArgs &a, float *intensity, uint *rfi_mask, float *saved_look, uint *saved_mask) const;

    // The fit has many small work arrays, which share one block of scratch memory. set_scratch() points the
    // scratch members of 'a' into the block that starts at 'base' (128-byte aligned), and returns the block's
    // size in bytes. If 'base' is null, then it only computes the size.
    long set_scratch(JdArgs &a, char *base) const;

    // The window's mask from saved_mask and rfi_mask, then the old raw lookback from saved_look to a.look
    // and the next one from the block to saved_look and saved_mask. To be called ONCE per launch, before anything
    // overwrites the intensity.
    void swap_lookback(const JdArgs &a, cudaStream_t stream) const;

    // The fit of a.look and the block, with weights a.W times the window's mask (plus simulated noise,
    // if a.amp is set). With a.one_pass,
    // not the joint fit, but the time fit followed by the frequency fit of what is left, in one pass
    // without iteration; the flag and the residual then mean nothing.
    void solve(const JdArgs &a, cudaStream_t stream, StageTimer *timer = nullptr) const;

    // Subtracts the fit, in the form a.out_mode says (jd_out_* in JointDetrenderKernels.hpp): in place,
    // except for jd_out_squares, which leaves the data as they are.
    void write_output(const JdArgs &a, cudaStream_t stream) const;

    // Randomized unit test (called via 'python -m pirate_frb test --cfrb'): the output forms jd_out_fill_scaled,
    // jd_out_squares and jd_out_masked_weighted against jd_out_fill and jd_out_residual, after the same solve(); and which masks
    // jd_launch_clear_failed() and jd_launch_clear_failed_lookback() clear.
    static void test_output_forms();

private:
    // Read-only tables, built in the constructor.
    ksgpu::Array<float> _Ht;     // (nt_node, 4): the time basis functions within an interval
    ksgpu::Array<float> _Dt;     // (nt_node/16, 4, 4): the same, as cubics within a 16-sample block
    ksgpu::Array<float> _tab;    // (nt_node/16, 2, 256, 10, 2): masked sums of products, by mask byte
    ksgpu::Array<float> _Ph;     // (nfreq, 4): the frequency basis functions at each channel
    ksgpu::Array<float> _Cs;     // (nfreq/16, 2, 4, 4): the same, as cubics within a group of 16 channels
    ksgpu::Array<float> _W1;     // (nfreq, nt_window/32): weights 1

    int _iv0[8];                 // first channel of each frequency interval, and nfreq
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_JOINT_SPLINE_FIT_HPP
