#ifndef _PIRATE_VIBE_CODED_JOINT_SPLINE_FIT_HPP
#define _PIRATE_VIBE_CODED_JOINT_SPLINE_FIT_HPP

#include <map>
#include <memory>
#include <string>
#include <vector>
#include <utility>
#include <cstdint>
#include <optional>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif

struct JdArgs;    // defined in JointSplineFitKernels.hpp


// The joint time + frequency spline fit, for the transforms that are built on it (JointFitTransform.hpp). This file has
//
//   JointSplineFitSettings   the numbers that control the solver
//   JointSplineFit           the fit for one geometry: checks, and read-only tables. A transform has one as a member
//   FitWindow                one launch of a transform: fits, and what is made of them
//   joint_spline_fit()       the fit of any data, without a transform
//
// WHAT IS FITTED. A WINDOW of nt_node + nt_padded samples: the nt_node samples before the chunk (the "lookback", which the
// launch for the previous chunk has saved), then the chunk and its postpadding. Two families of cubic splines with a continuous slope are fitted at
// once: in time, one spline per channel, with a node every nt_node samples; in frequency, one spline per time sample, with nfreq_intervals
// equal intervals over the band. It is a least-squares fit with weights (RFI mask) x (weights W). Splines that the good
// samples hardly constrain (dead channels, long gaps) are left out.
// notes/tex_sections/detrending_joint_spline_fit.tex has the theory.
//
// The results are not reproducible bit for bit, since sums over channels use float atomics.


// JointSplineFitSettings: the numbers that control the solver of the joint spline fit. Only tests and studies change them.
//
// The solver runs conjugate gradients (CG) per beam. The "relative residual" is the norm of CG's residual, divided by the
// norm that it had at the start, which is what the time fit alone leaves for the frequency splines to explain. The comments say
// where the values come from. notes/tex_sections/detrending_joint_spline_fit.tex has the equations.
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
    std::vector<std::pair<std::string,double>> finish() const;    // (stage, milliseconds), one per mark()

private:
    void _record();
    const cudaStream_t _stream;
    std::vector<std::string> _names;
    std::vector<cudaEvent_t> _events;
};


// JointSplineFit: what all fits of one geometry share, i.e. the checks and the tables on the GPU.
class JointSplineFit
{
public:
    // The geometry of the transform 'class_name' (which prefixes the error messages). Throws if it breaks a rule in the python
    // docstring of JointFitTransform. Allocates the tables on the current CUDA device.
    //
    // default_max_iterations: the iteration limit if settings.max_iterations is 0.
    JointSplineFit(const std::string &class_name, long nbeams, long nfreq, long nfreq_coarse, long nt_unpadded,
                   long nt_postpadding, long nt_node, long nfreq_intervals, const JointSplineFitSettings &settings,
                   long default_max_iterations);

    // Two of the constructor's checks, for a transform that doesn't know the number of channels yet: the rules for the splines and the
    // chunk length, and the settings. The second function returns the settings with max_iterations = 0 replaced by the default.
    static void check_splines(const std::string &class_name, long nt_unpadded, long nt_postpadding, long nt_node, long nfreq_intervals);
    static JointSplineFitSettings checked_settings(const std::string &class_name, JointSplineFitSettings settings, long default_max_iterations);

    const std::string class_name;
    const long nbeams;
    const long nfreq;
    const long nfreq_coarse;
    const long nt_unpadded;
    const long nt_padded;
    const long nt_node;
    const long nfreq_intervals;
    const JointSplineFitSettings settings;    // max_iterations is the limit in use, never 0

    const long nt_window;      // nt_node + nt_padded: the samples of the fit window
    const long nint_t;         // nt_window / nt_node: the time intervals of the window
    const long nrow_stride;    // array stride of the kernels' row layout

    // The size of FitWindowArgs::scratch. Proportional to nbeams.
    long scratch_nbytes() const;

    // Weights 1 for a fit: shape (nfreq, nt_window/32), for all beams.
    const float *unit_weights() const { return _W1.data; }

    // The rest is internal, for FitWindow and joint_spline_fit(). The struct has everything that the kernels need to
    // know about one launch.

    // Fills in the geometry, the constants, the tables and the caller's arrays. The other members get defaults: weights 1,
    // no noise. The counters are null.
    void init_args(JdArgs &a, float *intensity, uint *rfi_mask, float *saved_look, uint *saved_mask) const;

    // Points the scratch members of 'a' into the block of memory that starts at 'base' (128-byte aligned), and returns its
    // size in bytes. If 'base' is null, then it only computes the size.
    long set_scratch(JdArgs &a, char *base) const;

    // The joint or the sequential fit, with the data, the window's mask and the weights in 'a'. If 'timer' is not null, then it gets the
    // stages, with names that start with 'prefix'.
    void solve(JdArgs &a, bool sequential, cudaStream_t stream, StageTimer *timer = nullptr, const std::string &prefix = "") const;

private:
    // Read-only tables, built in the constructor.
    ksgpu::Array<float> _Ht;     // (nt_node, 4): the time basis functions within an interval
    ksgpu::Array<float> _Dt;     // (nt_node/16, 4, 4): the same, as cubics within a group of 16 samples
    ksgpu::Array<float> _tab;    // (nt_node/16, 2, 256, 10, 2): masked sums of products, by mask byte
    ksgpu::Array<float> _Ph;     // (nfreq, 4): the frequency basis functions at each channel
    ksgpu::Array<float> _Cs;     // (nfreq/16, 2, 4, 4): the same, as cubics within a group of 16 channels
    ksgpu::Array<float> _W1;     // (nfreq, nt_window/32): weights 1

    int _iv0[8];                 // first channel of each frequency interval, and nfreq
};


// The sizes that the kernels of a transform need. A VBIN is 32 samples in time, i.e. one word of the RFI mask.
struct FitGeometry
{
    int nbeams, nfreq, nfreq_coarse;
    int nt_node;                 // samples of the lookback
    int nt_unpadded, nt_padded;  // samples of the chunk, without and with its postpadding
    int nvbin_look, nvbin_unpadded, nvbin_padded;    // the same three in vbins
    int nvbin_window;            // nvbin_look + nvbin_padded
};


// Which simulated noise a launch uses. It is a function of (seed, beam id, channel, absolute time sample), so a sample gets the
// same noise in every launch and transform (fill_uniform() in device_inlines.hpp).
struct FitNoise
{
    static constexpr long max_nbeams = 64;     // the kernels get the beam ids as an argument of this size

    uint64_t seed;
    std::vector<long> beam_ids;  // one per beam, in [0, 2^32). In any order
    long t0;                     // of the chunk's first sample. A multiple of 128
};


// The arguments of FitWindow's constructor. All arrays are contiguous, on the GPU.
struct FitWindowArgs
{
    // The arguments of the transform's launch().
    ksgpu::Array<float> intensity;          // (nbeams, nfreq, nt_padded)
    ksgpu::Array<uint> rfi_mask;            // (nbeams, nfreq_coarse, nt_padded/32)
    cudaStream_t stream = nullptr;

    // Two pstate arrays of the transform, for the raw lookback. All zeros is a masked lookback (the start of a stream).
    ksgpu::Array<float> saved_look;         // (nbeams, nfreq, nt_node)
    ksgpu::Array<uint> saved_mask;          // (nbeams, nfreq_coarse, nt_node/32)

    ksgpu::Array<char> scratch;             // 1-d, JointSplineFit::scratch_nbytes()

    // Counters, also pstate arrays: each fit is added to them. Shape (nbeams, n) for a launch with n joint fits.
    ksgpu::Array<long> flag_counts;         // fits that did not converge
    ksgpu::Array<long> iteration_counts;    // solver iterations
    ksgpu::Array<long> failed_counts;       // fits that failed
    ksgpu::Array<long> limit_counts;        // fits that reached the iteration limit

    std::optional<FitNoise> noise;          // only for a launch with simulated noise

    // For timing and for tests.
    StageTimer *timer = nullptr;                                 // if not null, gets the stages of the launch
    std::map<std::string, ksgpu::Array<float>> *kept = nullptr;  // if not null, gets what FitWindow::keep() copies
    ksgpu::Array<int> force_fail;           // shape as the counters: nonzero to treat a fit as failed (it isn't counted). May be empty
};


// The argument of FitWindow::write(): s and V_fill in the formula there. An empty array means 1 and 0.
struct FitOutput
{
    ksgpu::Array<float> scale;              // (nbeams, nfreq, nt_window/32)
    ksgpu::Array<float> fill_variance;      // (nbeams, nfreq, nt_window/32)
    bool lookback = false;                  // write the lookback, too? It is needed if another fit follows
};


// FitWindow: one launch of a transform. It holds the window (the lookback, then the chunk and its postpadding), its mask and the
// last fit. For example, a detrender with weights W:
//
//     FitWindow w(fit, args);       // args: a FitWindowArgs
//     w.fit(W);
//     w.write({.scale = W});
//     w.finish();
//
// All steps are queued on the CUDA stream, and nothing waits for the GPU.
//
// GOOD SAMPLES are those that the window's mask keeps, and whose weight in the last fit is positive. The mask of the window is
// a copy. It starts as the RFI mask.
//
// FAILED FITS. If a joint fit fails, then the beam has no good samples in this window: its window mask is cleared. So write() gives
// 0 or noise, sum_squares() gives 0, a later fit has nothing to do, and a kernel of the transform that reads mask() sees only masked samples.
// At the end, finish() clears the RFI mask, for the transforms that follow, and the saved lookback, for the next chunk.
// JointSplineFitSettings::failed_residual says what a failure is.
//
// "Vbin array" means shape (nbeams, nfreq, nt_window/32), one value per channel and vbin (32 samples in time) of the window.
//
// The methods throw if an array has the wrong shape, or if a call makes no sense at this point (for example write() without a fit).
class FitWindow
{
public:
    // Replaces the saved lookback by the one for the next chunk, the last samples of the chunk. So this must happen exactly
    // once per launch, before the intensity is changed.
    FitWindow(const JointSplineFit &fit, const FitWindowArgs &args);
    ~FitWindow();
    FitWindow(const FitWindow &) = delete;
    FitWindow &operator=(const FitWindow &) = delete;

    const FitGeometry geometry;
    const cudaStream_t stream;

    // The joint fit. Both arguments are vbin arrays, and can be left empty.
    //   weights           finite, >= 0. Empty: 1.
    //   noise_amplitude   noise of variance noise_amplitude^2/3 is added to the data during the fit, but not to the output.
    void fit(const ksgpu::Array<float> &weights = {}, const ksgpu::Array<float> &noise_amplitude = {});

    // The time fit, then the frequency fit of what is left. It has no iterations, and can't fail.
    void fit_sequential(const ksgpu::Array<float> &weights = {});

    // Replaces the data by
    //
    //     s * (data - fit)                    at good samples
    //     s * (noise of variance V_fill)      at the others
    //
    // A later fit works on these data.
    void write(const FitOutput &out = {});

    // The sum of (data - fit)^2 over the good samples, for every channel and vbin of the chunk. The data don't change.
    //   squares   shape (nbeams, nfreq, nt_unpadded/32)
    void sum_squares(ksgpu::Array<float> &squares);

    // From now on, the window's mask keeps every sample, in every beam (also after a failed fit). A joint fit would clear the mask of a
    // failed beam again.
    void use_all_samples();

    // For the kernels of the transform.
    const uint *mask() const;        // (nbeams, nfreq_coarse, nvbin_window): the window's mask
    const float *data() const;       // (nbeams, nfreq, nt_padded): the data of the chunk and its postpadding

    // For timing and tests. They do nothing in a normal launch. (The methods above mark their own stages, with names such as
    // "fit1.solve" and "fit1.write".)
    void mark(const std::string &stage);                                   // the stage ends here
    void keep(const std::string &name, const ksgpu::Array<float> &x);      // keeps a copy
    void keep_data(const std::string &name);                               // the same for the data of the window, (nbeams, nfreq, nt_window)

    // The end of the launch, see "FAILED FITS" above. The RFI mask is only cleared if write() was called: a transform that doesn't
    // change the data doesn't change the mask either. No other method can be called after this.
    void finish();

    // Randomized unit test (called via 'python -m pirate_frb test --vibe'): the output formula, sum_squares(), use_all_samples(), what
    // follows a failed fit, and the errors.
    static void test();

private:
    const JointSplineFit &_fit;
    const FitWindowArgs _args;
    const std::unique_ptr<JdArgs> _a;    // what the kernels need, with the weights of the last fit

    int _nfits = 0;                      // fits so far
    int _njoint = 0;                     // joint fits so far
    bool _have_fit = false;              // there is a fit of the present data
    bool _have_lookback = true;          // the lookback belongs to the same data as the rest of the window
    bool _written = false;
    bool _finished = false;

    void _check(bool ok, const char *what) const;
    const float *_vbin_array(const ksgpu::Array<float> &x, const char *name) const;
    void _start_fit(const ksgpu::Array<float> &weights);
    std::string _prefix() const;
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
//   rfi_mask   shape (nbeams, nfreq_coarse, nt/32), one bit per sample, 1 = good. nfreq_coarse is nfreq or nfreq/16.
//   weights    shape (nbeams, nfreq, nt/32), finite and >= 0, or an empty array for equal weights. Samples with weight 0
//              are bad samples.
//   sequential  false: the joint fit, with at most 64 iterations unless the settings have another limit. True: the time
//              fit, then the frequency fit of what is left.
//
// All arrays are contiguous, on the GPU.
JointSplineFitInfo joint_spline_fit(ksgpu::Array<float> &residual, const ksgpu::Array<float> &d, const ksgpu::Array<uint> &rfi_mask,
                                    long nt_node, long nfreq_intervals, const ksgpu::Array<float> &weights, bool sequential,
                                    const JointSplineFitSettings &settings, cudaStream_t stream);


}}  // namespace pirate::vibe_coded

#endif  // _PIRATE_VIBE_CODED_JOINT_SPLINE_FIT_HPP
