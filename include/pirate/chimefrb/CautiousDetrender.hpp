#ifndef _PIRATE_CHIMEFRB_CAUTIOUS_DETRENDER_HPP
#define _PIRATE_CHIMEFRB_CAUTIOUS_DETRENDER_HPP

#include <utility>
#include <cstdint>
#include <ksgpu/Array.hpp>

#include "JointFitTransform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// CautiousDetrender: turns raw intensity into data for the dedisperser. It subtracts the baseline, fills the RFI mask with
// simulated noise, and scales every channel to a noise variance N_out that changes slowly in time. It reads the global 'V',
// the noise variance of every channel (for example from CautiousVarianceEstimator), and creates the global 'N_out'.
//
// JointFitTransform.hpp has what is not specific to this class: the window of the fits, the lookback, geometry rules, counters
// (they are about the first fit), and the noise. The docstring for users is in the pybind11 binding, and the python side in
// pirate_frb/chimefrb/cpp_transforms.py. The numpy reference pirate_frb.chimefrb.ReferenceCautiousDetrender defines the
// operation. Theory: notes/detrending.tex, sections "Introduction" and "Mask filling".
//
// WHY. The last step is a detrender with equal weights in all channels, and without the mask. So it is the same linear
// operation in every block, and the variance of the dedispersed data can be predicted from N_out alone.
//
// Per beam, on the window (the lookback, then the padded block):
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
// FAILED FITS. If the first fit fails, then the beam's whole block counts as masked: the output is made of simulated noise, and g
// is 0.
//
// THE GLOBALS 'V' (read) and 'N_out' (created) have shape (nbeams, nfreq, nt_padded/32): one value per channel and 32
// samples. In the postpadding, V must repeat the last value of the unpadded part, and N_out does.
//
// OTHER PERSISTENT STATE: V and the factor of step 3 on the lookback, and the two running averages. The factor is kept, not
// computed again, since Vbar changes from block to block. A sample must get the same factor in both launches that contain it.
//
// NOISE: the same as in MaskFillingJointDetrender.

struct CautiousDetrender : public JointFitTransform
{
    // The first arguments, nt_node, nfreq_intervals, seed and settings: see JointFitTransform.
    // dt_sample, n_out_timescale: in seconds. The latter is the time constant of the running averages, positive.
    // mask_fill_variance_floor: 'floor' above, in (0, 1].
    // freq_range: (lowest, highest) frequency of the band, in MHz. It is divided into nfreq equal channels, and channel 0 has
    //   the HIGHEST frequency, as in CHIME's data. Only used with a spectral_index.
    //
    // Throws on arguments that break the rules.
    CautiousDetrender(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding, double dt_sample,
                      long nt_node, long nfreq_intervals, double n_out_timescale, double mask_fill_variance_floor,
                      double spectral_index, std::pair<double,double> freq_range, uint64_t seed,
                      const JointSplineFitSettings &settings = {});

    const double dt_sample;
    const double n_out_timescale;
    const double mask_fill_variance_floor;
    const double spectral_index;
    const std::pair<double,double> freq_range;

    // Derived in the constructor.
    const double kappa;           // rate of the running averages: 1 - exp(-32 dt_sample / n_out_timescale)

    // A counter besides those of JointFitTransform, shape (nbeams,), int64 on the GPU: channels with 0 < V < floor * Vbar at the
    // block end, summed over launches.
    ksgpu::Array<long> floored_counts;

    // Pstate.
    PipelineArray<float> pa_averages;       // (nbeams, 2, nfreq): the running averages of g and g/Nhat
    PipelineArray<float> pa_saved_V;        // (nbeams, nfreq, nt_node/32): V on the lookback
    PipelineArray<float> pa_saved_scale;    // same, for the factor sqrt(N_out/Nhat)

    // Globals.
    PipelineArray<float> pa_V;              // (nbeams, nfreq, nt_padded/32): from an earlier transform
    PipelineArray<float> pa_N_out;          // (nbeams, nfreq, nt_padded/32)

    // Scratch. The arrays on the window have one value per 32 samples, lookback included.
    PipelineArray<float> pa_window_V;       // (nbeams, nfreq, nt_window/32)
    PipelineArray<float> pa_scale;          // same: the factor sqrt(N_out/Nhat)
    PipelineArray<float> pa_w2, pa_amp;     // same: see mf_launch_noise_model() in MaskFillKernels.hpp
    PipelineArray<float> pa_vbar;           // (nbeams,)

    void declare_arrays(PipelineContext &ctx) override;

private:
    ksgpu::Array<float> _spectral_factor;    // (nfreq,), on the GPU: (nu/nu_mid)^(2 spectral_index)

    // launch_for_test() returns
    //
    //   vbar     (nbeams,): 0 if no channel has an estimate
    //   w2       (nbeams, nfreq, nt_window/32): the fit's weights before the mask, Vbar/Nhat
    //   scale    (nbeams, nfreq, nt_window/32): the factor sqrt(N_out/Nhat)
    //   scaled   (nbeams, nfreq, nt_window): the data before the final detrend
    void launch_fits(FitWindow &w, PipelineContext &ctx) const override;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_CAUTIOUS_DETRENDER_HPP
