#ifndef _PIRATE_VIBE_CODED_CAUTIOUS_DETRENDER_HPP
#define _PIRATE_VIBE_CODED_CAUTIOUS_DETRENDER_HPP

#include <utility>
#include <cstdint>
#include <ksgpu/Array.hpp>

#include "JointFitTransform.hpp"

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// CautiousDetrender: turns raw intensity into data for the dedisperser. It subtracts the baseline, fills the RFI mask with
// simulated noise, and scales every channel to a noise variance N_out that changes slowly in time. It reads the global 'V',
// the noise variance of every channel (from IntensityVarianceEstimator), and creates the global 'N_out'.
//
// The python docstring (in src_pybind11/pirate_pybind11_vibe_coded.cpp) describes the class. JointFitTransform has what is not
// specific to it. The numpy reference pirate_frb.vibe_coded.ReferenceCautiousDetrender defines the operation. Theory:
// notes/tex_sections/detrending_implementation.tex and notes/tex_sections/introduction.tex.
//
// Below, a "vbin" is 32 samples in time. V = 0 means "don't use this vbin": all its samples count as masked. In other vbins, Nhat =
// max(V, floor * Vbar) is the variance that the first fit assumes, where Vbar is a typical V (the median over channels of the last V > 0
// in the chunk), and g is the good fraction of the vbin. Before the last detrend, the data are multiplied by a factor:
//
//   V > 0    sqrt(N_out/Nhat), and masked samples are noise of variance V
//   V = 0    sqrt(N_out), and all samples are noise of variance 1
//
// If V = 0 in the whole chunk, then there is no Vbar, and the whole window counts as masked, also where V > 0 in the postpadding.

struct CautiousDetrender : public JointFitTransform
{
    // Needs the splines and Params::seed.
    //
    // n_out_timescale: time constant of the running averages, in seconds, positive.
    // mask_fill_variance_floor: 'floor' above, in (0, 1].
    // settings: see JointFitTransform.
    CautiousDetrender(const Params &params, double n_out_timescale, double mask_fill_variance_floor, double spectral_index,
                      const JointSplineFitSettings &settings = {});

    const double n_out_timescale;
    const double mask_fill_variance_floor;
    const double spectral_index;

    // Known after initialize().
    double kappa = 0.0;           // rate of the running averages: 1 - exp(-32 dt_sample / n_out_timescale)

    // Pstate.
    PipelineArray<float> pa_averages;       // (nbeams, 2, nfreq): the running averages of g and g/Nhat
    PipelineArray<float> pa_saved_V;        // (nbeams, nfreq, nt_node/32): V on the lookback, and
    PipelineArray<float> pa_saved_scale;    // the factor. They are kept, since a sample must get the same factor and the same noise in both
                                            // launches that contain it. (Vbar changes from chunk to chunk, and the global V has new estimates
                                            // for the lookback.)
    PipelineArray<long> pa_floored_counts;  // (nbeams,): a counter besides those of JointFitTransform. Channels whose last V > 0 in the chunk is
                                            // below floor * Vbar, summed over all launches

    // Globals.
    PipelineArray<float> pa_V;              // (nbeams, nfreq, nt_window/32): from an earlier transform. Its part on the lookback is not used
    PipelineArray<float> pa_N_out;          // (nbeams, nfreq, nt_padded/32)

    // Scratch. The arrays on the window have one value per vbin, lookback included.
    PipelineArray<float> pa_window_V;       // (nbeams, nfreq, nt_window/32)
    PipelineArray<float> pa_scale;          // same: the factor
    PipelineArray<float> pa_fill_variance;  // same: the variance of the noise at masked samples, before it is multiplied by the factor
    PipelineArray<float> pa_w2, pa_amp;     // same: see mf_launch_noise_model() in MaskFillKernels.hpp
    PipelineArray<float> pa_last_V;         // (nbeams, nfreq): the last V > 0 in the chunk, or 0
    PipelineArray<float> pa_vbar;           // (nbeams,)

    void initialize_checked(PipelineContext &ctx) override;

private:
    ksgpu::Array<float> _spectral_factor;    // (nfreq,), on the GPU: (nu/nu_mid)^(2 spectral_index)

    // launch_for_test() returns
    //
    //   vbar     (nbeams,): 0 if V = 0 in the whole chunk
    //   w2       (nbeams, nfreq, nt_window/32): the fit's weights before the mask, Vbar/Nhat, or 0 where V = 0
    //   scale    (nbeams, nfreq, nt_window/32): the factor
    //   scaled   (nbeams, nfreq, nt_window): the data before the final detrend
    void launch_fits(FitWindow &w, PipelineContext &ctx) const override;
};


}}  // namespace pirate::vibe_coded

#endif  // _PIRATE_VIBE_CODED_CAUTIOUS_DETRENDER_HPP
