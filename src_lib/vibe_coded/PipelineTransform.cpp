#include "../../include/pirate/vibe_coded/PipelineTransform.hpp"
#include "../../include/pirate/DedispersionConfig.hpp"
#include "../../include/pirate/DedispersionPlan.hpp"

#include <cmath>
#include <cstdint>
#include <sstream>
#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>
#include <ksgpu/string_utils.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// -------------------------------------------------------------------------------------------------
//
// Params


uint64_t PipelineTransform::Params::get_seed(const string &class_name) const
{
    if (seed == 0)
        throw runtime_error(class_name + ": the parameter 'seed' is missing (or zero). The transform draws random numbers, and needs a"
                            " nonzero seed. In a pipeline file, 'seed' is a key at the root");
    return seed;
}


void PipelineTransform::Params::require_detrender(const string &class_name) const
{
    if ((detrender_nt_node == 0) || (detrender_nfreq_intervals == 0))
        throw runtime_error(class_name + ": the parameters 'detrender_nt_node' and 'detrender_nfreq_intervals' (the splines of the"
                            " joint detrender) are missing. In a pipeline file, they are keys at the root");
}


PipelineTransform::Params PipelineTransform::Params::make_for_timing(long nt_unpadded, long nt_postpadding)
{
    Params ret;
    ret.nt_unpadded = nt_unpadded;
    ret.nt_postpadding = nt_postpadding;
    ret.detrender_nt_node = 512;
    ret.detrender_nfreq_intervals = 6;
    ret.seed = 137;
    return ret;
}


shared_ptr<DedispersionPlan> PipelineTransform::make_plan_for_timing(long nbeams, long nfreq, long nfreq_coarse, long nt_unpadded)
{
    DedispersionConfig config = DedispersionConfig::make_placeholder_for_rfi(nfreq, nfreq_coarse, 400.0, 800.0, 0.98304, nt_unpadded, nbeams);
    return make_shared<DedispersionPlan> (config, DedispersionPlan::Params::minimal());
}


// -------------------------------------------------------------------------------------------------
//
// Constructor


long PipelineTransform::checked_nt_padded(const string &class_name, long nt_unpadded, long nt_postpadding)
{
    if ((nt_unpadded < 32) || (nt_unpadded % 32)) {
        stringstream ss;
        ss << class_name << ": expected nt_unpadded to be a positive multiple of 32 (the number of time"
           << " samples per word of the RFI mask), got nt_unpadded=" << nt_unpadded;
        throw runtime_error(ss.str());
    }
    if ((nt_postpadding < 0) || (nt_postpadding % 32)) {
        stringstream ss;
        ss << class_name << ": expected nt_postpadding to be a multiple of 32 (the number of time"
           << " samples per word of the RFI mask) and >= 0, got nt_postpadding=" << nt_postpadding;
        throw runtime_error(ss.str());
    }
    return nt_unpadded + nt_postpadding;
}


// The constructor's checks. Returns 'params'.
static const PipelineTransform::Params &_checked_params(const string &class_name, const PipelineTransform::Params &params)
{
    PipelineTransform::checked_nt_padded(class_name, params.nt_unpadded, params.nt_postpadding);

    const long nt_node = params.detrender_nt_node, nfreq_intervals = params.detrender_nfreq_intervals;

    if ((nt_node < 0) || (nfreq_intervals < 0) || ((nt_node == 0) != (nfreq_intervals == 0))) {
        stringstream ss;
        ss << class_name << ": expected detrender_nt_node and detrender_nfreq_intervals to be both positive, or both zero (not given), got "
           << nt_node << " and " << nfreq_intervals;
        throw runtime_error(ss.str());
    }
    return params;
}


static int _current_device()
{
    int dev = -1;
    CUDA_CALL(cudaGetDevice(&dev));
    return dev;
}


PipelineTransform::PipelineTransform(const string &class_name_, const Params &params_) :
    class_name(class_name_),
    params(_checked_params(class_name_, params_)),
    nt_unpadded(params_.nt_unpadded),
    nt_postpadding(params_.nt_postpadding),
    nt_padded(params_.nt_unpadded + params_.nt_postpadding)
{ }


// -------------------------------------------------------------------------------------------------
//
// initialize()


// The rules for the plan's config, see PipelineTransform.hpp.
static void _check_config(const string &class_name, const DedispersionConfig &config, long nt_unpadded)
{
    stringstream ss;
    ss << class_name << ": ";

    if ((config.zone_nfreq.size() != 1) || (config.zone_nfreq_coarse.size() != 1) || (config.zone_freq_edges.size() != 2))
        ss << "expected a dedispersion config with a single frequency zone, got zone_nfreq=" << ksgpu::tuple_str(config.zone_nfreq)
           << ", zone_nfreq_coarse=" << ksgpu::tuple_str(config.zone_nfreq_coarse) << " and " << config.zone_freq_edges.size() << " zone_freq_edges";
    else if (config.time_samples_per_chunk != nt_unpadded)
        ss << "expected nt_unpadded to be time_samples_per_chunk of the dedispersion config, got nt_unpadded=" << nt_unpadded
           << " and time_samples_per_chunk=" << config.time_samples_per_chunk;
    else
        return;

    throw runtime_error(ss.str());
}


// The numbers of beams and batches must be those that the context was constructed with, since it allocates the arrays.
static void _check_beams(const string &class_name, const DedispersionConfig &config, long nbeams, long nbatches, long num_active_batches)
{
    if ((config.beams_per_batch == nbeams) && (config.beams_per_gpu == nbeams * nbatches) && (config.num_active_batches == num_active_batches))
        return;

    stringstream ss;
    ss << class_name << ": expected a dedispersion plan with beams_per_batch=" << nbeams << ", beams_per_gpu=" << (nbeams * nbatches)
       << " and num_active_batches=" << num_active_batches << ", as in the plan that the PipelineContext was constructed with, got beams_per_batch="
       << config.beams_per_batch << ", beams_per_gpu=" << config.beams_per_gpu << " and num_active_batches=" << config.num_active_batches;
    throw runtime_error(ss.str());
}


// For a transform with uses_dedispersion_kernels=true.
static void _check_kernels(const string &class_name, const DedispersionPlan::Params &p)
{
    if (p.mega_ringbuf && p.gpu_kernels && p.input_freq_descending)
        return;

    stringstream ss;
    ss << class_name << ": expected a dedispersion plan with mega_ringbuf=true, gpu_kernels=true and input_freq_descending=true, since the"
       << " transform runs dedispersion kernels, got mega_ringbuf=" << (p.mega_ringbuf ? "true" : "false") << ", gpu_kernels="
       << (p.gpu_kernels ? "true" : "false") << " and input_freq_descending=" << (p.input_freq_descending ? "true" : "false");
    throw runtime_error(ss.str());
}


void PipelineTransform::initialize(const shared_ptr<DedispersionPlan> &plan, PipelineContext &ctx)
{
    ctx._check_declaring(class_name + ".initialize()");

    if (_initialize_called)
        throw runtime_error(class_name + ": the transform was initialized before. Either it is used in two PipelineContexts, or twice in one"
                            " chain (construct one transform for each use), or its first initialization has failed");
    if (!plan)
        throw runtime_error(class_name + ": there is no dedispersion plan. If there is no search, use a plan for"
                            " DedispersionConfig::make_placeholder_for_rfi()");

    const DedispersionConfig &config = plan->config;
    _check_config(class_name, config, nt_unpadded);
    _check_beams(class_name, config, ctx._nbeams, ctx._nbatches, ctx._num_slots);

    if (uses_dedispersion_kernels && !uses_dedispersion_weights)
        throw runtime_error(class_name + ": the transform has uses_dedispersion_kernels=true, but uses_dedispersion_weights=false. The first one"
                            " implies the second one, so the constructor must set both");
    if (uses_dedispersion_kernels)
        _check_kernels(class_name, plan->params);

    _initialize_called = true;

    dedispersion_plan = plan;
    nbeams = ctx._nbeams;
    nbatches = ctx._nbatches;
    num_active_batches = ctx._num_slots;
    nfreq = config.zone_nfreq[0];
    nfreq_coarse = config.zone_nfreq_coarse[0];
    dt_sample = 1.0e-3 * config.time_sample_ms;
    freq_range = { config.zone_freq_edges[0], config.zone_freq_edges[1] };
    cuda_device_id = ctx.cuda_device_id;

    initialize_checked(ctx);
    _initialized = true;
}


void PipelineTransform::initialize_checked(PipelineContext &ctx) { }


void PipelineTransform::require_full_resolution_mask() const
{
    if (nfreq != nfreq_coarse) {
        stringstream ss;
        ss << class_name << ": the transform needs an RFI mask with one channel per channel of the intensity, got nfreq=" << nfreq
           << " and nfreq_coarse=" << nfreq_coarse << ". Put it inside an RfiMaskPipeline, which runs its transforms at nfreq_coarse channels";
        throw runtime_error(ss.str());
    }
}


void PipelineTransform::require_single_batch() const
{
    if (nbatches > 1)
        throw runtime_error(class_name + ": the transform has state that is not in the PipelineContext, so it can only be used with one batch of beams."
                            " Expected a dedispersion config with beams_per_gpu == beams_per_batch, got nbatches=" + to_string(nbatches));
}


void PipelineTransform::require_beam_ids_and_t0(const PipelineContext &ctx) const
{
    stringstream ss;
    ss << class_name << ".launch(): ";

    if (ctx.beam_ids.empty() || (ctx.t0 < 0))
        ss << "expected known PipelineContext.beam_ids and PipelineContext.t0, got " << ctx.beam_ids.size() << " beam_ids"
           << " and t0=" << ctx.t0 << " (-1 is unknown): the fill noise is a function of the beam id and the absolute time"
           << " sample, and a default would repeat the same noise in every chunk";
    else if (ctx.t0 % 128)
        ss << "expected PipelineContext.t0 to be a multiple of 128 (the samples that share one call of the random number"
           << " generator), got t0=" << ctx.t0;
    else
        return;

    throw runtime_error(ss.str());
}


// -------------------------------------------------------------------------------------------------
//
// launch(). The messages are written the way the python side of the code writes them
// ("expected 'rfi_mask' of shape (1, 64, 2), got (1, 64, 1)"), since a python caller who
// wrote the transform in python is the reader these checks are for.


// An array's shape as python prints it: "(1, 64, 32)", "(4096,)".
template<typename T>
static string _shape_str(const Array<T> &a)
{
    stringstream ss;
    ss << "(";
    for (int i = 0; i < a.ndim; i++)
        ss << ((i > 0) ? ", " : "") << a.shape[i];
    ss << ((a.ndim == 1) ? ",)" : ")");
    return ss.str();
}


// True if the two arrays' byte ranges intersect. An empty array (data == nullptr, size 0)
// intersects nothing.
template<typename T, typename U>
static bool _overlaps(const Array<T> &a, const Array<U> &b)
{
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a.data), a1 = a0 + sizeof(T) * a.size;
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b.data), b1 = b0 + sizeof(U) * b.size;
    return (a0 < b1) && (b0 < a1);
}


// The checks on 'intensity' or 'rfi_mask', whose shape should be (n0, n1, n2).
template<typename T>
static void _check_data_array(const string &class_name, const char *what, const Array<T> &a, long n0, long n1, long n2)
{
    if ((a.ndim != 3) || (a.shape[0] != n0) || (a.shape[1] != n1) || (a.shape[2] != n2)) {
        stringstream ss;
        ss << class_name << ".launch(): expected '" << what << "' of shape (" << n0 << ", " << n1
           << ", " << n2 << "), got " << _shape_str(a);
        throw runtime_error(ss.str());
    }
    if (!a.is_fully_contiguous())
        throw runtime_error(class_name + ".launch(): expected '" + what + "' to be C-contiguous");
    if (!a.on_gpu())
        throw runtime_error(class_name + ".launch(): expected '" + what + "' to be on the GPU (got a host"
                            " array; pass a cupy array)");
}


void PipelineTransform::_check_launch_args(const Array<float> &intensity, const Array<uint> &rfi_mask,
                                           const PipelineContext &ctx) const
{
    auto fail = [this](const string &msg) { throw runtime_error(class_name + ".launch(): " + msg); };

    if (!_initialized)
        fail("the transform has not been initialized. Construct a PipelineContext from it, or from the chain that contains it");

    // Checked first: on the wrong device, the arrays below may well be wrong too, and the
    // device is the cause to report. Without this check, the symptom is an illegal memory
    // access, reported later and far from here.
    const int dev = _current_device();
    if (dev != cuda_device_id) {
        stringstream ss;
        ss << "the current CUDA device is " << dev << ", but the transform was initialized on device "
           << cuda_device_id << ", where its GPU memory is (in python, launch inside"
           << " 'with cupy.cuda.Device(" << cuda_device_id << "):')";
        fail(ss.str());
    }
    if (ctx.cuda_device_id != cuda_device_id)
        fail("the PipelineContext is on CUDA device " + to_string(ctx.cuda_device_id) + ", but the transform was"
             " initialized on device " + to_string(cuda_device_id));
    if (!ctx.is_allocated())
        fail("the PipelineContext has no memory yet, call PipelineContext.allocate() first");

    _check_data_array(class_name, "intensity", intensity, nbeams, nfreq, nt_padded);
    _check_data_array(class_name, "rfi_mask", rfi_mask, nbeams, nfreq_coarse, nt_padded/32);
    if (_overlaps(intensity, rfi_mask))
        fail("'rfi_mask' overlaps 'intensity'");

    if (!ctx.beam_ids.empty() && (long(ctx.beam_ids.size()) != nbeams))
        fail("expected PipelineContext.beam_ids to be empty (unknown) or to have length nbeams=" + to_string(nbeams)
             + ", got length " + to_string(ctx.beam_ids.size()));
    for (long id: ctx.beam_ids)
        if ((id < 0) || (id >= (1L << 32)))
            fail("expected PipelineContext.beam_ids to be in [0, 2^32), got " + to_string(id));
    if (ctx.t0 < -1)
        fail("expected PipelineContext.t0 to be -1 (unknown) or >= 0, got " + to_string(ctx.t0));
}


void PipelineTransform::begin_launch(const Array<float> &intensity, const Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    _check_launch_args(intensity, rfi_mask, ctx);
    ctx._begin_launch(*this, stream);
}


void PipelineTransform::end_launch(PipelineContext &ctx, cudaStream_t stream) const
{
    ctx._end_launch(*this, stream);
}


void PipelineTransform::launch(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    begin_launch(intensity, rfi_mask, ctx, stream);
    launch_checked(intensity, rfi_mask, ctx, stream);
    end_launch(ctx, stream);
}


// -------------------------------------------------------------------------------------------------
//
// Declaring arrays in a PipelineContext


void PipelineTransform::_record_name(bool is_global, const string &name)
{
    set<string> &names = is_global ? _global_names : _private_names;
    if (!names.insert(name).second)
        throw runtime_error(class_name + ": " + (is_global ? "global" : "private array") + " '" + name + "' is declared twice");
}


PipelineArray<void> PipelineTransform::create_array(PipelineContext &ctx, const string &name, const vector<long> &shape_per_beam,
                                                    Dtype dtype, bool is_global, bool persistent, bool do_export)
{
    const string what = class_name + ": array '" + name + "'";
    ctx._check_declaring(what);

    if (do_export && !is_global)
        throw runtime_error(what + ": export=True is only allowed for a global, got is_global=False");
    _record_name(is_global, name);

    if (is_global)
        return ctx._create_global(class_name, name, shape_per_beam, dtype, persistent, do_export);
    return ctx._new_array(class_name, name, shape_per_beam, dtype, is_global, persistent);
}


PipelineArray<void> PipelineTransform::attach_global(PipelineContext &ctx, const string &name, const optional<vector<long>> &shape_per_beam,
                                                     Dtype dtype, bool persistent)
{
    ctx._check_declaring(class_name + ".attach_global()");
    _record_name(true, name);
    return ctx._attach_global(class_name, name, shape_per_beam, dtype, persistent);
}


}}  // namespace pirate::vibe_coded
