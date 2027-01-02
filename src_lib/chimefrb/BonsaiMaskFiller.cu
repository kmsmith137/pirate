#include "../../include/pirate/chimefrb/BonsaiMaskFiller.hpp"

#include <cmath>
#include <sstream>
#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// -------------------------------------------------------------------------------------------------
//
// Constructor


void BonsaiMaskFiller::check_timescales(const string &class_name, const Params &params, double variance_timescale,
                                        double reweighting_timescale)
{
    // The tests below are written so that NaN fails.
    auto positive = [](double x) { return (x > 0.0) && isfinite(x); };
    stringstream ss;
    ss << class_name << ": ";

    if (params.nt_unpadded % 128)
        ss << "expected nt_unpadded to be a multiple of 128 (the samples that share one call of the random"
           << " number generator), got nt_unpadded=" << params.nt_unpadded;
    else if (!positive(variance_timescale))
        ss << "expected variance_timescale to be positive and finite, got " << variance_timescale;
    else if (!positive(reweighting_timescale))
        ss << "expected reweighting_timescale to be positive and finite, got " << reweighting_timescale;
    else
        return;

    throw runtime_error(ss.str());
}


// The expressions are those of
// BonsaiMaskFillingKernel.from_timescales() (pirate_frb/chimefrb/BonsaiMaskFillingKernel.py),
// with the operations in the same order, so that the two agree to the last bit or close to it
// (python's float ** is the C library's pow()). Keep them in sync.

double BonsaiMaskFiller::checked_var_weight(const string &class_name, double dt_sample, double variance_timescale)
{
    const double dt_vbin = 32 * dt_sample;
    const double variance_estimation_timescale = pow(variance_timescale, 2.0/3.0) * pow(dt_sample, 1.0/3.0);
    const double var_weight = dt_vbin / variance_estimation_timescale;

    // The kernel's own rule (BonsaiMaskFillingKernel's constructor), checked here so that the
    // message can say which timescale is at fault.
    if (!((var_weight > 0.0) && (var_weight < 0.2))) {
        stringstream ss;
        ss << class_name << ": variance_timescale=" << variance_timescale << " and dt_sample=" << dt_sample << " give var_weight="
           << var_weight << ", but bonsai's estimator needs 0 < var_weight < 0.2 (a large var_weight"
           << " means a variance timescale too short for the time sample)";
        throw runtime_error(ss.str());
    }
    return var_weight;
}

double BonsaiMaskFiller::w_clamp_from_timescale(double dt_sample, double reweighting_timescale)
{
    const double dt_vbin = 32 * dt_sample;
    return dt_vbin / reweighting_timescale;
}


BonsaiMaskFiller::BonsaiMaskFiller(const Params &params_, double variance_timescale_, double reweighting_timescale_) :
    PipelineTransform("BonsaiMaskFiller", params_),
    variance_timescale(variance_timescale_),
    reweighting_timescale(reweighting_timescale_),
    seed(params_.seed)
{
    if (seed == 0)
        throw runtime_error(class_name + ": the parameter 'seed' is missing. It must be nonzero, and in a pipeline file, it is a key at the root");

    check_timescales(class_name, params_, variance_timescale_, reweighting_timescale_);
    prelude_timescale = reweighting_timescale;
}


// -------------------------------------------------------------------------------------------------
//
// Arrays and launch


void BonsaiMaskFiller::initialize_inner(PipelineContext &ctx)
{
    // The first time sample of every chunk must be a multiple of 128, since 128 samples share one call of the random number generator.
    // (The constructor has checked nt_unpadded.)
    if (ctx.initial_t0 % 128)
        throw runtime_error(class_name + ": expected initial_t0 of the PipelineContext to be a multiple of 128, got initial_t0=" + to_string(ctx.initial_t0));

    // The rates are checked before the kernel is constructed, so that a bad rate is reported in terms of the timescales.
    var_weight = checked_var_weight(class_name, dt_sample, variance_timescale);
    w_clamp = w_clamp_from_timescale(dt_sample, reweighting_timescale);
    _kernel = make_unique<const BonsaiMaskFillingKernel> (nfreq, nfreq_coarse, nt_unpadded, var_weight, w_clamp, seed);

    pa_state = create_array<float> (ctx, "state", {3, nfreq}, false, true);       // is_global=false, persistent=true
    pa_V = create_array<float> (ctx, "V", {nfreq, nt_padded/32}, true, false);    // is_global=true, persistent=false
    pa_W = create_array<float> (ctx, "W", {nfreq, nt_padded/32}, true, false);    // is_global=true, persistent=false
}


void BonsaiMaskFiller::launch_inner(PipelineContext &ctx, cudaStream_t stream) const
{
    Array<float> intensity = ctx.intensity();
    Array<uint> rfi_mask = ctx.rfi_mask();

    Array<float> state = ctx[pa_state];
    Array<float> V = ctx[pa_V];
    Array<float> W = ctx[pa_W];

    // Beam b: the kernel runs in place on the chunk, i.e. on a column window of the beam's intensity, whose
    // frequency stride is nt_padded, with the corresponding window of the mask. The postpadding is the start
    // of the next chunk (see the class comment).
    for (long b = 0; b < nbeams; b++) {
        Array<float> x = intensity.slice(0, b).slice(1, 0, nt_unpadded);
        Array<uint> m = rfi_mask.slice(0, b).slice(1, 0, nt_unpadded / 32);
        Array<float> s = state.slice(0, b);
        _kernel->launch(x, s, x, m, ctx.beam_ids[b], ctx.t0, stream, V.slice(0, b), W.slice(0, b));
    }
}


}}  // namespace pirate::chimefrb
