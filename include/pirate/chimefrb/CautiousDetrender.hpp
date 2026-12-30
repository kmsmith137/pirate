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
// The python docstring (in src_pybind11/pirate_pybind11_chimefrb.cpp) describes the class. JointFitTransform has what is not
// specific to it. The numpy reference pirate_frb.chimefrb.ReferenceCautiousDetrender defines the operation. Theory:
// notes/detrending.tex, sections "Introduction" and "Mask filling".
//
// Below, g is the good fraction of 32 samples. Nhat = max(V, floor * Vbar) is the variance that the first fit assumes, where Vbar
// is the median of V over channels. Before the last detrend, the data are multiplied by the factor sqrt(N_out/Nhat).

struct CautiousDetrender : public JointFitTransform
{
    // The first arguments, nt_node, nfreq_intervals, seed and settings: see JointFitTransform.
    // dt_sample, n_out_timescale: in seconds. The latter is the time constant of the running averages, positive.
    // mask_fill_variance_floor: 'floor' above, in (0, 1].
    // freq_range: (lowest, highest) frequency of the band, in MHz. It is divided into nfreq equal channels, and channel 0 has
    //   the HIGHEST frequency, as in CHIME's data. Only matters if spectral_index is not 0.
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

    // A counter besides those of JointFitTransform, shape (nbeams,), on the GPU: channels with 0 < V < floor * Vbar at the end of
    // the unpadded block, summed over launches.
    ksgpu::Array<long> floored_counts;

    // Pstate.
    PipelineArray<float> pa_averages;       // (nbeams, 2, nfreq): the running averages of g and g/Nhat
    PipelineArray<float> pa_saved_V;        // (nbeams, nfreq, nt_node/32): V on the lookback
    PipelineArray<float> pa_saved_scale;    // same, for the factor. It is kept, not computed again: Vbar changes from block to block, but a
                                            // sample must get the same factor in both launches that contain it

    // Globals.
    PipelineArray<float> pa_V;              // (nbeams, nfreq, nt_padded/32): from an earlier transform
    PipelineArray<float> pa_N_out;          // (nbeams, nfreq, nt_padded/32)

    // Scratch. The arrays on the window have one value per 32 samples, lookback included.
    PipelineArray<float> pa_window_V;       // (nbeams, nfreq, nt_window/32)
    PipelineArray<float> pa_scale;          // same: the factor
    PipelineArray<float> pa_w2, pa_amp;     // same: see mf_launch_noise_model() in MaskFillKernels.hpp
    PipelineArray<float> pa_vbar;           // (nbeams,)

    void declare_arrays(PipelineContext &ctx) override;

private:
    ksgpu::Array<float> _spectral_factor;    // (nfreq,), on the GPU: (nu/nu_mid)^(2 spectral_index)

    // launch_for_test() returns
    //
    //   vbar     (nbeams,): 0 if no channel has an estimate
    //   w2       (nbeams, nfreq, nt_window/32): the fit's weights before the mask, Vbar/Nhat
    //   scale    (nbeams, nfreq, nt_window/32): the factor
    //   scaled   (nbeams, nfreq, nt_window): the data before the final detrend
    void launch_fits(FitWindow &w, PipelineContext &ctx) const override;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_CAUTIOUS_DETRENDER_HPP
