#ifndef _PIRATE_CHIMEFRB_JOINT_DETRENDER_HPP
#define _PIRATE_CHIMEFRB_JOINT_DETRENDER_HPP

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


// GpuJointDetrender: the joint time + frequency spline detrender, as a chimefrb transform, computed
// by CUDA kernels. Its python side (argument checks, the yaml methods) is in
// pirate_frb/chimefrb/cpp_transforms.py, and its docstring for users in the pybind11 binding; the
// operator itself is defined by the numpy reference pirate_frb.chimefrb.ReferenceJointDetrender.
// Theory, solver and numerics: notes/detrending.tex.
//
// Per beam, the detrender fits a WINDOW of nt_node + nt_padded samples -- the nt_node samples
// before the block (the "lookback", kept in pstate by the previous launch), then the whole
// block -- with two families of cubic C^1 splines at once: in time, per channel, with a node every
// nt_node samples of the window; in frequency, per time sample, with nfreq_intervals equal
// intervals over the band. The fit is a weighted least-squares projection with weights X = M W (M
// the RFI mask, W the weights, all ones here). The intensity is replaced, on all nt_padded samples
// of the block, by the data minus the fit at valid samples and 0 at masked ones. Splines that the
// valid samples do not constrain well (dead channels, long gaps) are dropped from the fit.
//
// The projection is solved iteratively (conjugate gradients on the frequency coefficients, with the
// time coefficients eliminated exactly), in float32 except for the per-channel time Gram matrices
// and their factorization, which need more precision. At most 'maxiter' (16) iterations per beam
// and launch. A beam whose solve does not reach a relative residual of 3e-5 is FLAGGED. That is
// often harmless (the residual can stall just above 3e-5, at the float32 floor), so a solve has
// FAILED only if the beam is flagged and its final relative residual is above 1e-2, or if the solve
// broke down numerically (its squared residual norm is NaN, infinite or negative, from non-finite or huge
// data). With mask_if_unconverged = true, a failed beam has its RFI mask cleared over the whole
// padded block (the only way this class changes the mask), and its lookback reset to "no history".
//
// PERSISTENT STATE. pstate holds, per beam, this launch's INPUT, intensity and mask words, at the
// last nt_node samples of the block's UNPADDED part (the samples just before the next block). So
// consecutive launches sharing a pstate must be consecutive blocks of one stream (a
// transform cannot check that); all zeros is a fully masked lookback, the right start of a stream.
//
// NOT REPRODUCIBLE BIT FOR BIT: sums over channels use float atomics, so two runs differ at the
// level of float32 rounding. Results are compared with tolerances, never bitwise.
//
// GEOMETRY RULES (checked by the constructor):
//   - nfreq/nfreq_rfi is 16 or 1 (the two compiled mask tiles), and nfreq is a multiple of 16;
//   - 1 <= nfreq_intervals <= 7, and nfreq >= 16*nfreq_intervals (each group of 16 channels then
//     straddles at most one frequency node);
//   - nt_node is 32, 64 or a multiple of 128 (the kernels' warps of 128 samples then see whole
//     intervals or aligned pieces of them);
//   - nt_unpadded and nt_postpadding are multiples of nt_node, nt_postpadding >= nt_node, and the
//     window has at most 15 time intervals.
//
// Concurrency: the tables are read-only and the per-launch workspace comes from the caller's
// scratch, so one instance may be launched on several streams at once (one scratch and one pstate
// per stream). The diagnostic counters are updated with atomics, so they stay right then too.
//
// The fit itself (geometry rules, tables, workspace, launch sequence) is in JointSplineFit.hpp,
// which MaskFillingJointDetrender shares.
//
// Every chimefrb transform's launch() takes (intensity, rfi_mask, bonsai_varest, pstate, scratch,
// beam_id, t0, stream); see GpuTransform in Transform.hpp. The kernels are a port of the GPU proof
// of concept of the joint detrender (2026-12-19); see JointDetrenderKernels.cu.

struct GpuJointDetrender : public GpuTransform
{
private:
    const JointSplineFit _fit;    // declared first: the members below are initialized from it

public:
    // (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding): the geometry of the arrays launch()
    // will be given, as in GpuTransform. nt_node: the time node spacing. nfreq_intervals: equal
    // frequency intervals. mask_if_unconverged: clear a failed beam's mask. maxiter: the most CG
    // iterations per beam and launch, 1 .. 16; values below 16 are for tests (maxiter = 1 forces a
    // flag on a mask that needs iterations).
    //
    // Throws on whatever GpuTransform throws on, and on the geometry rules in the class comment.
    GpuJointDetrender(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding,
                       long nt_node, long nfreq_intervals, bool mask_if_unconverged, long maxiter = max_iterations);

    ~GpuJointDetrender();

    // Inherited from GpuTransform: nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_padded,
    // scratch_nelts, pstate_nelts, launch().
    const long nt_node;
    const long nfreq_intervals;
    const bool mask_if_unconverged;
    const long maxiter;

    // Derived in the constructor.
    const long nt_window;     // nt_node + nt_padded: the samples of the fit window
    const long nint_t;        // nt_window / nt_node: the time intervals of the window
    const long nrow_stride;   // array stride of the kernels' row layout (see JointDetrenderKernels.cu)

    // The kernels' iteration cap, and the default of maxiter.
    static constexpr long max_iterations = JointSplineFit::max_iterations;

    // Diagnostic counters, shape (nbeams,), int64 on the GPU, cumulative over the object's life
    // (read them and difference them; a chain shared by several streams adds them up):
    //   flag_counts       launches whose solve was flagged;
    //   iteration_counts  CG iterations done, summed over launches;
    //   failed_counts     launches whose solve failed (see the class comment), whatever
    //                     mask_if_unconverged is;
    //   slow_counts       launches that did not reach the tolerance within maxiter iterations.
    ksgpu::Array<long> flag_counts;
    ksgpu::Array<long> iteration_counts;
    ksgpu::Array<long> failed_counts;
    ksgpu::Array<long> slow_counts;

    // launch_checked(): asynchronously launch the kernels, and return without synchronizing.
    // Called by GpuTransform::launch(), which checks the arguments first.
    //
    //   intensity      shape (nbeams, nfreq, nt_padded). Overwritten on all nt_padded samples: the data
    //                  minus the fit at valid samples, 0 at masked ones.
    //   rfi_mask       shape (nbeams, nfreq_rfi, nt_padded/32). Read; cleared for a failed beam if
    //                  mask_if_unconverged.
    //   bonsai_varest  unused: empty (uses_variance_estimates is false).
    //   pstate         exactly pstate_nelts elements; read, then overwritten with the next lookback.
    //   scratch        exactly scratch_nelts elements; garbage on entry and on exit.
    //   beam_id, t0  unused.
    void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        ksgpu::Array<float> &bonsai_varest, ksgpu::Array<float> &pstate,
                        ksgpu::Array<float> &scratch, long beam_id, long t0,
                        cudaStream_t stream) const override;

    // Static timing function (called via 'python -m pirate_frb time --cfrb'): the two CHIME
    // positions of chain b, per stage and in total.
    static void time_selected();

    // For timing runs: the same as launch(), but records CUDA events between the stages of the
    // computation (stage_names()) and returns their durations in milliseconds, synchronizing the
    // stream.
    std::vector<double> launch_timed(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                     ksgpu::Array<float> &pstate, ksgpu::Array<float> &scratch,
                                     cudaStream_t stream) const;

    // The names of the stages launch_timed() reports.
    static std::vector<std::string> stage_names();

    // FOR TESTS of the kernels' options that this transform does not use: launch() with weights,
    // shape (nbeams, nfreq, nt_window/32), finite and >= 0, constant over 32 samples of the window.
    // With one_pass, not the joint fit but the time fit, then the frequency fit of what it leaves;
    // no failure test then, and no counters. Does not synchronize.
    void launch_weighted_for_test(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                  const ksgpu::Array<float> &weights, ksgpu::Array<float> &pstate,
                                  ksgpu::Array<float> &scratch, cudaStream_t stream, bool one_pass) const;

private:
    // Fills a JdArgs (the kernels' geometry, tables and buffers) for one launch.
    void _fill_args(JdArgs &a, ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                    ksgpu::Array<float> &pstate, ksgpu::Array<float> &scratch) const;

    // The launch sequence; 'timer' may be null.
    void _launch(const JdArgs &a, cudaStream_t stream, StageTimer *timer) const;

    // The checks of the entry points that bypass GpuTransform::launch(): what the launch sequence
    // relies on (launch()'s device and overlap checks are not repeated).
    void _check_direct_launch(const ksgpu::Array<float> &intensity, const ksgpu::Array<uint> &rfi_mask,
                              const ksgpu::Array<float> &pstate, const ksgpu::Array<float> &scratch) const;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_JOINT_DETRENDER_HPP
