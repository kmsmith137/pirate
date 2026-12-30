#ifndef _PIRATE_CHIMEFRB_ASPIRATIONAL_VARIANCE_ESTIMATOR_HPP
#define _PIRATE_CHIMEFRB_ASPIRATIONAL_VARIANCE_ESTIMATOR_HPP

#include <utility>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "Transform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// AspirationalVarianceEstimator: estimates the noise variance V of every channel, every 32 samples, from the raw data,
// and computes the weights W for a later transform that detrends the data. It creates the globals 'V' and 'W', and
// does NOT change the intensity or the RFI mask.
//
// Its docstring for users is in the pybind11 binding, and its python side in pirate_frb/chimefrb/cpp_transforms.py. The
// numpy reference pirate_frb.chimefrb.ReferenceAspirationalVarianceEstimator defines the operation exactly.
//
// A "vbin" is one channel and 32 samples (one word of the RFI mask). Per beam:
//
//   1. For every vbin, the sum of squares S of the good samples, after subtracting their mean, and nu = (number of
//      good samples) - 1. A vbin with less than two good samples has S = nu = 0.
//   2. For every vbin, a straight line is fitted to S/nu in the vbins of the same channel that are at most
//      'line_halfwidth' away. V is the value of the line. It is 0 if there is no usable estimate, and never below the
//      lowest value that is possible if the noise changes by at most a fraction 'max_drift' per second.
//   3. Medians of V over channels: over the band, and over about 25 MHz around each group of 64 channels.
//   4. W = (f/f_mid)^alpha / V. Or 0 if V is 0, or far below one of the two medians (a dead channel).
//
// THE GLOBALS 'V' and 'W' have shape (nbeams, nfreq, (nt_lookback + nt_padded)/32). They start nt_lookback samples BEFORE the
// block. All of V and W is computed again in every launch, so the values in the lookback can differ from what the
// previous launch gave for the same samples: the mask in its postpadding was provisional.
//
// PERSISTENT STATE: S and nu of the last vbins of the block, as many as the next launch needs. All zeros is the start of a
// stream. Launches must be consecutive blocks.
//
// GEOMETRY RULES, besides those of GpuTransform: nfreq is a multiple of 64, nt_lookback a multiple of 32, and the saved
// vbins must come from a single block, i.e. nt_lookback/32 + line_halfwidth <= nt_unpadded/32. And 25 MHz are at most 1024
// channels, as for CHIME.

struct AspirationalVarianceEstimator : public GpuTransform
{
    static constexpr long nfreq_per_group = 64;     // channels that share a local median
    static constexpr double local_MHz = 25.0;       // the local median is over a range of this width

    // (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding): the geometry, as in GpuTransform.
    //
    //   dt_sample     length of a time sample, in seconds.
    //   nt_lookback   'V' and 'W' start this many samples before the block. Can be 0.
    //   max_drift     fastest fractional change of the noise, per second. Determines line_halfwidth.
    //   max_sigma     V = 0 if its relative error is this large or larger.
    //   min_V_local   W = 0 if V is less than min_V_local times the local median. In [0,1).
    //   min_V_band    the same, for the median over the band.
    //   alpha         exponent of the frequency in W.
    //   prelude_timescale   in seconds. Not used by the transform: see GpuTransform (python).
    //   freq_range    the band (lowest, highest) in MHz. It is divided into nfreq equal channels, and channel 0 has the
    //                 HIGHEST frequency.
    //
    // Throws std::runtime_error if an argument breaks these rules.
    AspirationalVarianceEstimator(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding,
                                  double dt_sample, long nt_lookback, double max_drift, double max_sigma,
                                  double min_V_local, double min_V_band, double alpha, double prelude_timescale,
                                  std::pair<double,double> freq_range);

    const double dt_sample;
    const long nt_lookback;
    const double max_drift;
    const double max_sigma;
    const double min_V_local;
    const double min_V_band;
    const double alpha;
    const double prelude_timescale;
    const std::pair<double,double> freq_range;

    // Derived in the constructor.
    const long line_halfwidth;    // in vbins: the line at vbin i is fitted to vbins i-line_halfwidth, ..., i+line_halfwidth
    const long nfreq_local;       // channels of the local median (local_MHz, but at least nfreq_per_group channels)
    const long nvbin_saved;       // nt_lookback/32 + line_halfwidth: the vbins in pstate
    const long nvbin_out;         // (nt_lookback + nt_padded)/32: the time length of V and W

    PipelineArray<float> pa_saved_S;        // pstate, (nbeams, nfreq, nvbin_saved)
    PipelineArray<float> pa_saved_nu;       // pstate, same shape
    PipelineArray<float> pa_V;              // global, (nbeams, nfreq, nvbin_out)
    PipelineArray<float> pa_W;              // global, same shape
    PipelineArray<float> pa_S;              // scratch, (nbeams, nfreq, nvbin_saved + nt_padded/32): the saved vbins, then the block's
    PipelineArray<float> pa_nu;             // scratch, same shape
    PipelineArray<float> pa_local_median;   // scratch, (nbeams, nfreq/nfreq_per_group, nvbin_out). 0 = no usable channel
    PipelineArray<float> pa_band_median;    // scratch, (nbeams, 1, nvbin_out)

    void declare_arrays(PipelineContext &ctx) override;

    // See GpuTransform::launch(). The intensity and the mask are only read.
    void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        PipelineContext &ctx, cudaStream_t stream) const override;

    // Static timing function, at CHIME's geometry (called via 'python -m pirate_frb time --cfrb').
    static void time_selected();

private:
    ksgpu::Array<float> _spectral_factor;   // (nfreq,), on the GPU: (f/f_mid)^alpha
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_ASPIRATIONAL_VARIANCE_ESTIMATOR_HPP
