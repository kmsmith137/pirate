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


// JointSplineFitSettings: the numbers that control the solver of the joint spline fit. Only tests and studies change them.
//
// The solver runs conjugate gradients (CG) per beam. The "relative residual" is the norm of CG's residual, divided by the
// norm that it had at the start, which is what the time fit alone leaves for the frequency splines to explain.
// notes/detrending.tex has the equations, and more about the values.
struct JointSplineFitSettings
{
    // The most iterations per beam and fit. 0 = the default of the transform or function that makes the fit.
    long max_iterations = 0;

    // A beam has converged if its relative residual is at most this.
    double tolerance = 3.0e-5;

    // CG stops if the curvature p.Sp of its search direction p is at most this fraction of p.Gp, where S is the matrix of
    // the linear system, and G the preconditioner. With few good samples (strong RFI) the fit is ill-conditioned, and CG in
    // float32 starts to diverge before it has converged: this ratio falls from 0.05 to below 1e-3 in about 3 iterations,
    // while the residual grows tenfold. At 0.03, CG stops while the residual is still near its minimum.
    double guard = 3.0e-2;

    // A fit that did not converge has FAILED if its relative residual is above this. (Below, it is often harmless: CG can
    // stall just above the tolerance, at the level of float32 rounding.) A fit with a NaN or an overflow has always failed.
    double failed_residual = 1.0e-2;

    // Splines that the good samples hardly constrain are left out of the fit. These are the cutoffs for the time splines
    // (one matrix per channel) and the frequency splines (one matrix per time sample), relative to the matrix's diagonal.
    double drop_time = 1.0e-6;
    double drop_freq = 3.0e-6;

    // CG is skipped if the norm of its residual at the start is at most this fraction of what it would be without the time
    // fit. Data with noise give 1e-3 and more. If the time fit already explains the data, what is left is float32 rounding,
    // about 1e-6, and CG would break down on it.
    double nothing_to_solve = 1.0e-4;
};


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
    // default_max_iterations: the iteration limit if settings.max_iterations is 0.
    JointSplineFit(const std::string &class_name, long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded,
                   long nt_postpadding, long nt_node, long nfreq_intervals, const JointSplineFitSettings &settings,
                   long default_max_iterations);

    // The same with the default settings, except for the iteration limit: maxiter, from 1 to maxiter_limit.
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
    const JointSplineFitSettings settings;    // max_iterations is the limit in use, never 0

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


// What joint_spline_fit() says about its fits. One entry per beam in every vector.
struct JointSplineFitInfo
{
    std::vector<long> iterations;

    // Why the solver stopped:
    //   "converged"         the relative residual is at most JointSplineFitSettings::tolerance
    //   "nothing_to_solve"  the time fit alone explains the data (or there are no good samples)
    //   "guard"             see JointSplineFitSettings::guard
    //   "limit"             not converged after max_iterations
    //   "nan"               a NaN or an overflow
    //   "sequential"        there was no solver, since the sequential fit was asked for
    std::vector<std::string> reason;

    std::vector<double> relative_residual;    // NaN if CG was skipped ("nothing_to_solve", "sequential")
    std::vector<bool> failed;                 // see JointSplineFitSettings::failed_residual
};


// joint_spline_fit(): the fit of any data, without a transform and its state. For tests and studies. Waits for the GPU.
//
//   residual   shape (nbeams, nfreq, nt). Output: the data minus the fit at good samples, 0 at the others. This is what the
//              solver found, also if the fit has failed. (The transforms treat the output of a failed fit in other ways.)
//   d          shape (nbeams, nfreq, nt), where nt is 3 to 15 times nt_node. Not changed. Values at bad samples are not used.
//   rfi_mask   shape (nbeams, nfreq_rfi, nt/32), one bit per sample, 1 = good. nfreq_rfi is nfreq or nfreq/16.
//   weights    shape (nbeams, nfreq, nt/32), finite and >= 0, or an empty array for equal weights. Samples with weight 0
//              are bad samples.
//   sequential  false: the joint fit, with at most 64 iterations unless the settings have another limit. True: the time
//              fit, then the frequency fit of what is left.
//
// All arrays are contiguous, on the GPU.
JointSplineFitInfo joint_spline_fit(ksgpu::Array<float> &residual, const ksgpu::Array<float> &d, const ksgpu::Array<uint> &rfi_mask,
                                    long nt_node, long nfreq_intervals, const ksgpu::Array<float> &weights, bool sequential,
                                    const JointSplineFitSettings &settings, cudaStream_t stream);


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_JOINT_SPLINE_FIT_HPP
