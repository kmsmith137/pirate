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


// Called after the base class is constructed (so a bad geometry is reported as such), and before
// the kernel is, so that a bad rate is reported in terms of the timescales.
double BonsaiMaskFiller::checked_dt_sample(const string &class_name, long nt_unpadded, double dt_sample, double variance_timescale,
                                           double reweighting_timescale, double prelude_timescale)
{
    // The tests below are written so that NaN fails.
    auto positive = [](double x) { return (x > 0.0) && isfinite(x); };
    stringstream ss;
    ss << class_name << ": ";

    if (nt_unpadded % 128)
        ss << "expected nt_unpadded to be a multiple of 128 (the samples that share one call of the random"
           << " number generator), got nt_unpadded=" << nt_unpadded;
    else if (!positive(dt_sample))
        ss << "expected dt_sample (the length of a time sample, in seconds) to be positive and finite, got "
           << dt_sample;
    else if (!positive(variance_timescale))
        ss << "expected variance_timescale to be positive and finite, got " << variance_timescale;
    else if (!positive(reweighting_timescale))
        ss << "expected reweighting_timescale to be positive and finite, got " << reweighting_timescale;
    else if (!((prelude_timescale >= 0.0) && isfinite(prelude_timescale)))
        ss << "expected prelude_timescale to be >= 0 and finite, got " << prelude_timescale;
    else
        return dt_sample;

    throw runtime_error(ss.str());
}


// The expressions are those of
// BonsaiMaskFillingKernel.from_timescales() (pirate_frb/chimefrb/BonsaiMaskFillingKernel.py),
// with the operations in the same order, so that the two agree to the last bit or close to it
// (python's float ** is the C library's pow()). Keep them in sync.

double BonsaiMaskFiller::checked_var_weight(const string &class_name, double dt_sample, double variance_timescale)
{
    const double dt_block = 32 * dt_sample;
    const double variance_estimation_timescale = pow(variance_timescale, 2.0/3.0) * pow(dt_sample, 1.0/3.0);
    const double var_weight = dt_block / variance_estimation_timescale;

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
    const double dt_block = 32 * dt_sample;
    return dt_block / reweighting_timescale;
}


BonsaiMaskFiller::BonsaiMaskFiller(long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_, long nt_postpadding_,
                                   double dt_sample_, double variance_timescale_, double reweighting_timescale_,
                                   double prelude_timescale_, uint64_t seed_) :
    GpuTransform("BonsaiMaskFiller", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_),
    dt_sample(checked_dt_sample(class_name, nt_unpadded_, dt_sample_, variance_timescale_, reweighting_timescale_,
                                prelude_timescale_)),
    variance_timescale(variance_timescale_),
    reweighting_timescale(reweighting_timescale_),
    prelude_timescale(prelude_timescale_),
    seed(seed_),
    var_weight(checked_var_weight(class_name, dt_sample_, variance_timescale_)),
    w_clamp(w_clamp_from_timescale(dt_sample_, reweighting_timescale_)),
    _kernel(nfreq_, nfreq_rfi_, nt_unpadded_, var_weight, w_clamp, seed_)
{ }


// -------------------------------------------------------------------------------------------------
//
// Arrays and launch


void BonsaiMaskFiller::declare_arrays(PipelineContext &ctx)
{
    pa_state = add_pstate<float> (ctx, "state", {nbeams, 3, nfreq});
    pa_V = create_global<float> (ctx, "V", {nbeams, nfreq, nt_padded/32});
    pa_W = create_global<float> (ctx, "W", {nbeams, nfreq, nt_padded/32});
}


void BonsaiMaskFiller::check_beam_ids_and_t0(const string &class_name, const vector<long> &beam_ids, long t0)
{
    stringstream ss;
    ss << class_name << ".launch(): ";

    if (beam_ids.empty() || (t0 < 0))
        ss << "expected known PipelineContext.beam_ids and PipelineContext.t0, got " << beam_ids.size() << " beam_ids"
           << " and t0=" << t0 << " (-1 is unknown): the fill noise is a function of the beam id and the absolute time"
           << " sample, and a default would repeat the same noise in every block";
    else if (t0 % 128)
        ss << "expected PipelineContext.t0 to be a multiple of 128 (the samples that share one call of the random number"
           << " generator), got t0=" << t0;
    else
        return;

    throw runtime_error(ss.str());
}


void BonsaiMaskFiller::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    // GpuTransform::launch() has checked the arrays, and that beam_ids and t0 are valid or unknown. What is
    // left are the kernel's own rules, checked here so that the messages name the transform.
    check_beam_ids_and_t0(class_name, ctx.beam_ids, ctx.t0);

    Array<float> state = ctx[pa_state];
    Array<float> V = ctx[pa_V];
    Array<float> W = ctx[pa_W];

    // Beam b: the kernel runs in place on the unpadded part of the beam's intensity, a column window
    // whose frequency stride is nt_padded, with the corresponding window of the mask. The postpadding
    // is the start of the next block (see the class comment).
    for (long b = 0; b < nbeams; b++) {
        Array<float> x = intensity.slice(0, b).slice(1, 0, nt_unpadded);
        Array<uint> m = rfi_mask.slice(0, b).slice(1, 0, nt_unpadded / 32);
        Array<float> s = state.slice(0, b);
        _kernel.launch(x, s, x, m, ctx.beam_ids[b], ctx.t0, stream, V.slice(0, b), W.slice(0, b));
    }
}


}}  // namespace pirate::chimefrb
