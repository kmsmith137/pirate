#ifndef _PIRATE_CHIMEFRB_JOINT_SPLINE_FIT_KERNELS_HPP
#define _PIRATE_CHIMEFRB_JOINT_SPLINE_FIT_KERNELS_HPP

// Internal interface to the CUDA kernels of the joint spline fit (JointSplineFitKernels.cu), for
// JointSplineFit.cu, which runs them, and for the transforms built on it (JointDetrender.cu,
// MaskFillingJointDetrender.cu, CautiousVarianceEstimator.cu, CautiousDetrender.cu, WeightedJointDetrender.cu). Nothing
// else should include this.

#include <cuda_runtime.h>

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// Compile-time sizes of the kernels. The runtime sizes (nfreq, nfreq_intervals, nt_node, the
// number of time intervals, ...) must stay within these; JointSplineFit's constructor checks.
static constexpr int jd_nif_max = 7;     // frequency intervals
static constexpr int jd_pf = 16;         // per-sample stride of frequency coefficients: 2*(jd_nif_max+1)
static constexpr int jd_nit_max = 15;    // time intervals of the window (2*(15+1) = 32 time coefficients)
static constexpr int jd_rt = 16;         // time samples per weight sample (the weights are constant there)


// Per-beam state of the conjugate-gradient iteration, in scratch.
struct JdCgState {
    float alpha, beta, rz, rz0, lam;
    int active;     // 0: frozen (converged, guard fired, nothing to solve, or NaN)
    int kalpha;     // the iteration that 'alpha' belongs to: its updates are done exactly once
    int it;         // iterations done
    int flag;       // jd_flag_* bits
};

// Why a beam's result may be unreliable; 0 = converged (or nothing to solve).
static constexpr int jd_flag_guard = 1;   // p.q <= lam_min p.G_b p: stopped before reaching the tolerance
static constexpr int jd_flag_tol = 2;     // tolerance not reached after the last iteration
static constexpr int jd_flag_nan = 4;     // r.z negative, infinite or NaN

// A flag alone is often harmless: a solve can stall just above the stopping tolerance, at the
// float32 floor. A fit has FAILED if it is flagged and its final relative residual sqrt(rz/rz0) is
// above JointSplineFitSettings::failed_residual (failed_relres2 is the square), or if it has jd_flag_nan. An
// unflagged fit has never failed: with "nothing to solve", rz stays at rz0 although the result is right.
__host__ __device__ inline bool jd_fit_has_failed(const JdCgState &s, int flag, float failed_relres2)
{
    return (flag & jd_flag_nan) || ((flag != 0) && !(s.rz <= failed_relres2 * s.rz0));    // a NaN residual fails
}

// The output of pass 2 (JdArgs::out_mode), with 'fit' the sum of both families' fits, and valid samples
// those that the mask keeps and whose weight is not 0. All forms are written over the data, except for
// jd_out_squares, which leaves the data as they are.
static constexpr int jd_out_residual = 0;   // data - fit at valid samples, 0 at the others
static constexpr int jd_out_fill = 1;       // data - fit at valid samples, noise of variance V at the others,
                                            //   and at every sample of a beam that has 'failed'
static constexpr int jd_out_weighted = 2;   // W (data - fit); no mask (every sample counts as valid)
static constexpr int jd_out_fill_scaled = 3;   // jd_out_fill, times the factor JdArgs::fill_scale
static constexpr int jd_out_squares = 4;    // into JdArgs::squares: the sum of (data - fit)^2 over the valid samples of
                                            //   every 32 samples of the unpadded block (0 if there are none)
static constexpr int jd_out_masked_weighted = 5;   // W (data - fit) at valid samples, 0 at the others, and at every
                                            //   sample of a beam that has 'failed'


// Everything a kernel needs: the geometry, the tables, and the buffers of one launch. Passed BY
// VALUE to every kernel (it lives in the kernel-parameter constant bank).
//
// Notation (also in the kernels' comments):
//   B = nbeams, F = nfreq, FR = nfreq_rfi, NIF = frequency intervals, HT = nt_node,
//   NTW = window samples (HT + nt_padded), NTWS = NTW/16 weight samples (the kernels' tiles in time;
//   the weights W are given per 32 samples), NWW = NTW/32 mask words and W's time samples,
//   NIT = time intervals of the window (NTW/HT), NN = NIT+1 time nodes, PT = 2*NN time coefficients,
//   TPI = HT/16 weight samples per interval, NROW = row-layout stride 'nrs' (a "row" is a group of
//   16 consecutive channels together with one frequency interval; see JointSplineFitKernels.cu).
//   Window sample t is block sample t - HT; samples t < HT are the lookback.
struct JdArgs
{
    int nbeams, nfreq, nfreq_rfi, nif;
    int iv0[8];               // iv0[i] = first channel of frequency interval i; iv0[nif] = nfreq
    int ht, tpi, nit, nn, pt, ntw, ntws, nww;
    int nt_unpadded, nt_padded;
    int nrs, ngroup;          // nrs: the row-layout stride NROW, a multiple of 32

    // Which failures take effect, i.e. set 'failed' (see jd_failure_test()).
    int mask_if_unconverged;  // any
    int nan_takes_effect;     // those with jd_flag_nan
    const int *force_fail;    // (B, ncount), for tests: nonzero to make one up. May be null.

    double eps_a;             // mode-dropping cutoff of the per-channel (time) factorization
    float eps_b;              // same, per-sample (frequency) factorization
    float tol;                // CG stopping tolerance on sqrt(r.z / r0.z0)
    float lam_min;            // the guard: freeze when p.q <= lam_min p.G_b p
    float nothing_rel2;       // nothing to solve if r0.z0 <= nothing_rel2 * v.G_b^- v
    float failed_relres2;     // see jd_fit_has_failed()

    int one_pass;             // the time fit, then the frequency fit, without iteration (see JointSplineFit::solve())
    int out_mode;             // jd_out_*
    int out_look;             // pass 2 also writes the lookback's output, over 'look' (not in jd_out_squares)

    // The transform's arrays.
    float *intensity;         // (B, F, nt_padded)
    uint *rfi_mask;           // (B, FR, nt_padded/32)

    // The transform's pstate: the raw lookback, i.e. the input at the HT samples before the next block.
    float *saved_look;        // (B, F, HT): intensity
    uint *saved_mask;         // (B, FR, HT/32): mask

    // Tables (read only).
    const float4 *Ht;         // (HT,): H_j at sample tau of an interval
    const float4 *Dt;         // (TPI, 4): Dt[T][j] = coefficients of H_j as a cubic in sigma within weight sample T
    const float2 *tab;        // (TPI, 2, 256, 10): masked sums of H_i H_j over a mask byte, double-float
    const float4 *Ph;         // (F,): phi_k at channel f (the 4 functions of its interval)
    const float4 *Cs;         // (F/16, 2, 4): phi of a group's (first, second) interval as cubics in rho

    // The weights, constant over 32 samples: finite, >= 0. A sample with weight 0 counts as masked.
    const float *W;           // (B, F, NWW), or (F, NWW) for all beams if W_beam_stride is 0
    long W_beam_stride;

    // Simulated noise, from the random field fill_uniform() (bonsai_device.hpp), whose beam id is
    // beam_id + ib, at absolute time s0 + t for window sample t.
    uint2 key;
    uint beam_id;
    long s0;                  // may be negative
    const float *amp;         // (B, F, NWW): pass 1 adds noise of this amplitude to the data. May be null.
    const float *V;           // (B, F, NWW): the noise variance in jd_out_fill and jd_out_fill_scaled
    const float *fill_scale;  // (B, F, NWW): the factor in jd_out_fill_scaled

    float *squares;           // (B, F, nt_unpadded/32): the output of jd_out_squares

    // Diagnostic counters (B, ncount), cumulative: a column per fit of a launch.
    int ncount;
    unsigned long long *flag_counts, *iteration_counts, *failed_counts;
    unsigned long long *slow_counts;    // may be null

    // Scratch.
    float *look;              // (B, F, HT): the lookback's intensity, copied from 'saved_look' by jd_swap_lookback()
    uint *mw;                 // (B, FR, NWW): the window's mask (from 'saved_mask', then from 'rfi_mask')
    unsigned char *alive;     // (B, FR): mask channel has a valid sample in the window
    int *rowF, *rowI, *nrow;  // (B, NROW): group of 16 channels (-1: padding row), frequency interval; (B,) rows used
    float4 *Cr;               // (B, NROW, 4): the row's phi as cubics in rho
    float *Wr;                // (B, NTWS, NROW, 16): weights in row layout, 0 at ghost channels
    uint *Mr;                 // (B, NTWS, NROW): RF = 16 only: bits 0-15 mask of the 16 samples, 16-18 interval
    float2 *Gd;               // (B, NIT, NROW, 16, 10): per-channel time Gram blocks per interval, double-float
    float4 *La;               // (B, PT, NROW, 16): per-channel factor, column j = {1/L_jj, L_j+1,j, L_j+2,j, L_j+3,j}
    float *Gf;                // (B, NTW, 7, 10): per-sample frequency Gram blocks per interval
    float4 *Lb, *Bb;          // (B, 16, NTW): per-sample factor; assembled frequency Gram band
    float4 *u;                // (B, F, NIT): A_t^T X d per channel and interval (4 coefficients)
    float *v, *b, *p, *z, *r, *q, *ctw;   // (B, NTW, 16)
    float4 *gr;               // (B, NIT, NROW, 16): output of the forward coupling
    float2 *a, *w;            // (B, NN, NROW, 16): time coefficients (value, slope) per node, row layout
    float2 *ac;               // (B, F, NN): the same, per channel
    JdCgState *st;            // (B,)
    float2 *part;             // (B, NTW/128 rounded up): partial dot products
    int *cnt, *flag;          // (B,)
    int *failed;              // (B,): a failure of this launch's fits so far that takes effect (jd_failure_test())
};


// The launchers, one per stage (JointSplineFitKernels.cu). 'rf' is nfreq/nfreq_rfi (16 or 1).
void jd_launch_swap_lookback(const JdArgs &a, cudaStream_t stream);        // the window's mask, then the lookback: pstate -> look, block -> pstate
void jd_launch_prologue(const JdArgs &a, cudaStream_t stream);             // zeroes the targets of atomics
void jd_launch_setup(const JdArgs &a, int rf, cudaStream_t stream);        // rows, packing, Gram matrices
void jd_launch_factor(const JdArgs &a, cudaStream_t stream);               // both factorizations
void jd_launch_pass1(const JdArgs &a, int rf, cudaStream_t stream);
void jd_launch_solve_init(const JdArgs &a, int rf, cudaStream_t stream);
void jd_launch_iteration(const JdArgs &a, int rf, int k, cudaStream_t stream);
void jd_launch_solve_final(const JdArgs &a, int k, cudaStream_t stream);
void jd_launch_failure_test(const JdArgs &a, int fit, cudaStream_t stream);   // after solve_final: 'failed', and the counters
void jd_launch_pass2(const JdArgs &a, int rf, cudaStream_t stream);
void jd_launch_clear_failed(const JdArgs &a, cudaStream_t stream);         // a failed beam's mask, in rfi_mask and pstate
void jd_launch_clear_failed_lookback(const JdArgs &a, cudaStream_t stream);   // the same, only in pstate


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_JOINT_SPLINE_FIT_KERNELS_HPP
