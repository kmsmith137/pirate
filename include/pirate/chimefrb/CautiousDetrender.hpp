#ifndef _PIRATE_CHIMEFRB_CAUTIOUS_DETRENDER_HPP
#define _PIRATE_CHIMEFRB_CAUTIOUS_DETRENDER_HPP

#include <string>
#include <vector>
#include <utility>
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

struct CdArgs;   // defined in CautiousDetrender.cu


// CautiousDetrender: turns raw intensity into data for the dedisperser. It subtracts the baseline, fills the RFI mask with
// simulated noise, and scales every channel to a noise variance N_out that changes slowly in time. It reads the global 'V',
// the noise variance of every channel (for example from CautiousVarianceEstimator), and creates the global 'N_out'.
//
// Its python side is in pirate_frb/chimefrb/cpp_transforms.py, its docstring for users in the pybind11 binding. The numpy
// reference pirate_frb.chimefrb.ReferenceCautiousDetrender defines the operation. Theory: notes/detrending.tex, sections
// "Introduction" and "Mask filling".
//
// WHY. The last step is a detrender with equal weights in all channels, and without the mask. So it is the same linear
// operation in every block, and the variance of the dedispersed data can be predicted from N_out alone.
//
// Per beam, on the window of GpuJointDetrender (the lookback, then the padded block):
//
//   1. THE FIT, on the raw data: a joint spline fit with weights mask/Nhat, where Nhat = max(V, floor * Vbar), and Vbar is
//      the median of V over channels at the end of the block. (This is "fit 2" of MaskFillingJointDetrender.hpp, which
//      also explains the simulated noise that is added to the data in this fit.) Good samples get data - fit, masked
//      samples get noise of variance V.
//   2. N_out = (running average of g) * (running average of g/Nhat) * (nu/nu_mid)^(2 spectral_index), where g is the unmasked
//      fraction of 32 samples, nu the frequency of the channel, and nu_mid the geometric mean of the band's edges.
//   3. The result of step 1 is multiplied by the factor sqrt(N_out/Nhat).
//   4. THE FINAL DETREND: the time fit, then the frequency fit, with weight 1 at every sample. It does not iterate, and
//      cannot fail. DEAD CHANNELS, which are 0 at this point, must be part of these fits. Without them, the final detrend
//      would depend on the mask.
//
// Where V = 0 (no estimate yet), g counts as 0, and the factor is 0. So the output is 0 at the start of a stream.
//
// FAILED FITS. If the first fit fails (GpuJointDetrender says when: no convergence, or NaN or infinity at a good sample), then
// the beam's whole block counts as masked: the output is made of simulated noise, g is 0, the RFI mask is cleared, and the
// next block gets no lookback. The RFI mask is not changed otherwise.
//
// THE GLOBALS 'V' (read) and 'N_out' (created) have shape (nbeams, nfreq, nt_padded/32): one value per channel and 32
// samples. In the postpadding, V must repeat the last value of the unpadded part, and N_out does.
//
// PERSISTENT STATE: the raw lookback, as in GpuJointDetrender; V and the factor of step 3 on the lookback; and the two
// running averages. The factor is kept, not computed again, since Vbar changes from block to block. A sample must get the
// same factor in both launches that contain it. All zeros is the start of a stream. Launches must be consecutive blocks.
//
// NOISE. As in MaskFillingJointDetrender: a function of (seed, beam id, channel, absolute time sample). So launch() needs
// PipelineContext::beam_ids (consecutive) and t0 (a multiple of 128).
//
// GEOMETRY RULES: those of GpuJointDetrender (JointDetrender.hpp), and nt_unpadded a multiple of 128. Like
// GpuJointDetrender, not reproducible bit for bit.

struct CautiousDetrender : public GpuTransform
{
private:
    const JointSplineFit _fit;    // both fits; declared first: members below are initialized from it

public:
    // (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding): the geometry, as in GpuTransform.
    // dt_sample, n_out_timescale: in seconds. The latter is the time constant of the running averages, positive.
    // nt_node, nfreq_intervals, maxiter: as in GpuJointDetrender.
    // mask_fill_variance_floor: 'floor' above, in (0, 1].
    // freq_range: (lowest, highest) frequency of the band, in MHz. It is divided into nfreq equal channels, and channel 0 has
    //   the HIGHEST frequency, as in CHIME's data. Only used with a spectral_index.
    // seed: of the simulated noise.
    //
    // Throws on whatever GpuTransform throws on, and on arguments that break the rules above.
    CautiousDetrender(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding, double dt_sample,
                      long nt_node, long nfreq_intervals, double n_out_timescale, double mask_fill_variance_floor,
                      double spectral_index, std::pair<double,double> freq_range, uint64_t seed,
                      long maxiter = JointSplineFit::max_iterations);

    ~CautiousDetrender();

    const double dt_sample;
    const long nt_node;
    const long nfreq_intervals;
    const double n_out_timescale;
    const double mask_fill_variance_floor;
    const double spectral_index;
    const std::pair<double,double> freq_range;
    const uint64_t seed;
    const long maxiter;

    // Derived in the constructor.
    const double kappa;           // rate of the running averages: 1 - exp(-32 dt_sample / n_out_timescale)
    const long nt_window;         // nt_node + nt_padded: the samples of the window

    // Diagnostic counters, shape (nbeams,), int64 on the GPU, cumulative over the object's life. The first three are about
    // the first fit, as in GpuJointDetrender.
    ksgpu::Array<long> flag_counts;         // launches whose fit was flagged
    ksgpu::Array<long> iteration_counts;    // solver iterations, summed over launches
    ksgpu::Array<long> failed_counts;       // launches whose fit failed
    ksgpu::Array<long> floored_counts;      // channels with 0 < V < floor * Vbar at the block end, summed over launches

    // Pstate.
    PipelineArray<float> pa_averages;       // (nbeams, 2, nfreq): the running averages of g and g/Nhat
    PipelineArray<float> pa_saved_look;     // (nbeams, nfreq, nt_node): the lookback's intensity
    PipelineArray<uint> pa_saved_mask;      // (nbeams, nfreq_rfi, nt_node/32): the lookback's mask
    PipelineArray<float> pa_saved_V;        // (nbeams, nfreq, nt_node/32): V on the lookback
    PipelineArray<float> pa_saved_scale;    // same, for the factor sqrt(N_out/Nhat)

    // Globals.
    PipelineArray<float> pa_V;              // (nbeams, nfreq, nt_padded/32): from an earlier transform
    PipelineArray<float> pa_N_out;          // (nbeams, nfreq, nt_padded/32)

    // Scratch. The arrays on the window have one value per 32 samples, lookback included.
    PipelineArray<char> pa_fit_scratch;     // 1-d: see JointSplineFit::set_scratch()
    PipelineArray<float> pa_window_V;       // (nbeams, nfreq, nt_window/32)
    PipelineArray<float> pa_scale;          // same: the factor sqrt(N_out/Nhat)
    PipelineArray<float> pa_w2, pa_amp;     // same: see mf_launch_noise_model() in MaskFillKernels.hpp
    PipelineArray<float> pa_vbar;           // (nbeams,)

    void declare_arrays(PipelineContext &ctx) override;

    // launch_checked(): asynchronously launch the kernels, and return without synchronizing. Called by
    // GpuTransform::launch(), which checks the arguments first.
    //
    //   intensity   shape (nbeams, nfreq, nt_padded). Overwritten with the output.
    //   rfi_mask    shape (nbeams, nfreq_rfi, nt_padded/32). Read; cleared for a beam whose fit has failed.
    //
    // Throws if the context's beam_ids or t0 are unknown, or break the rules above.
    void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        PipelineContext &ctx, cudaStream_t stream) const override;

    // FOR TESTS: launch(), which also returns copies of intermediate results, each a new GPU array filled on 'stream'.
    //
    //   force_fail  empty, or shape (nbeams,), nonzero to treat the fit of a beam as failed (the counters do not count it).
    struct Intermediates {
        ksgpu::Array<float> vbar;     // (nbeams,): 0 if no channel has an estimate
        ksgpu::Array<float> w2;       // (nbeams, nfreq, nt_window/32): the fit's weights before the mask, Vbar/Nhat
        ksgpu::Array<float> scale;    // (nbeams, nfreq, nt_window/32): the factor sqrt(N_out/Nhat)
        ksgpu::Array<float> scaled;   // (nbeams, nfreq, nt_window): the data before the final detrend
    };
    Intermediates launch_for_test(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                  PipelineContext &ctx, cudaStream_t stream,
                                  const ksgpu::Array<int> &force_fail) const;

    // For timing runs: launch() with CUDA events between the stages; synchronizes, and returns their
    // durations in milliseconds (names: stage_names()).
    std::vector<double> launch_timed(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                     PipelineContext &ctx, cudaStream_t stream) const;
    static std::vector<std::string> stage_names();

private:
    ksgpu::Array<float> _spectral_factor;    // (nfreq,), on the GPU: (nu/nu_mid)^(2 spectral_index)

    // Checks the context's beam_ids and t0, and fills a CdArgs (what the kernels need) for one launch.
    void _fill_args(CdArgs &c, ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask, PipelineContext &ctx) const;

    // The launch sequence; 'timer' and 'out' may be null.
    void _launch(CdArgs &c, cudaStream_t stream, StageTimer *timer, Intermediates *out) const;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_CAUTIOUS_DETRENDER_HPP
