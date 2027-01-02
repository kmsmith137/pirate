#include "../../include/pirate/vibe_coded/PipelineTransform.hpp"
#include "../../include/pirate/BumpAllocator.hpp"
#include "../../include/pirate/DedispersionConfig.hpp"
#include "../../include/pirate/DedispersionPlan.hpp"
#include "../../include/pirate/utils.hpp"   // check_gpu_array()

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


vector<long> PipelineTransform::make_beam_ids_for_timing(long nbeams)
{
    vector<long> ret(nbeams);
    for (long b = 0; b < nbeams; b++)
        ret[b] = b;
    return ret;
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
    _context_id = ctx._context_id;
    _pa_intensity = ctx._intensities.empty() ? PipelineArray<float>() : ctx._intensities.back();

    // The intensity that the transform will work on: the chain's, or that of a container, see PipelineContext::push_scope().
    if ((nfreq != ctx._intensity_nfreq()) || (nfreq_coarse != ctx._nfreq_coarse) || (nt_padded != ctx._nt_padded)) {
        stringstream ss;
        ss << class_name << ": expected a dedispersion plan and parameters with nfreq=" << ctx._intensity_nfreq() << ", nfreq_coarse=" << ctx._nfreq_coarse
           << " and nt_padded=" << ctx._nt_padded << ", as the intensity and the RFI mask of the PipelineContext, got nfreq=" << nfreq << ", nfreq_coarse="
           << nfreq_coarse << " and nt_padded=" << nt_padded;
        throw runtime_error(ss.str());
    }

    const size_t nscopes = ctx._intensities.size();
    const double old_prelude_timescale = prelude_timescale;

    // A scratch array is only used while its transform runs. So the next transform can use the same memory.
    const long scratch_pos = ctx._scratch_pos;
    ctx._scratch_closed = false;
    initialize_inner(ctx);
    ctx._scratch_pos = scratch_pos;
    ctx._scratch_closed = true;         // for the container that has called this function, if any. See PipelineContext.hpp

    if (prelude_timescale != old_prelude_timescale)
        throw runtime_error(class_name + ".initialize_inner() has changed prelude_timescale from " + to_string(old_prelude_timescale) + " to "
                            + to_string(prelude_timescale) + ". It must be set in the constructor, since the driver reads it before it makes the PipelineContext");
    if (ctx._intensities.size() != nscopes)
        throw runtime_error(class_name + ".initialize_inner() calls PipelineContext.push_scope() without pop_scope(), or the other way round");

    ctx.resource_tracker += resource_tracker;
    ctx._transforms.push_back(this);       // for PipelineContext::allocate()
    _initialized = true;
}


void PipelineTransform::initialize_inner(PipelineContext &ctx) { }


// -------------------------------------------------------------------------------------------------
//
// allocate()


void PipelineTransform::allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator)
{
    if (!_initialized)
        throw runtime_error(class_name + ".allocate(): the transform has not been initialized");
    if (_allocate_called)
        throw runtime_error(class_name + ".allocate(): called twice. (PipelineContext.allocate() calls it for every transform of the chain)");
    _allocate_called = true;

    const long gpu_nbytes0 = gpu_allocator.get_nbytes_allocated();
    const long host_nbytes0 = host_allocator.get_nbytes_allocated();
    allocate_inner(gpu_allocator, host_allocator);
    const long gpu_nbytes = gpu_allocator.get_nbytes_allocated() - gpu_nbytes0;
    const long host_nbytes = host_allocator.get_nbytes_allocated() - host_nbytes0;

    // On the host, it can be more than expected, if other threads use the allocator at the same time. (In FrbServer, the ring buffer of the
    // frames is in the same pool.)
    const long gpu_expected = resource_tracker.get_gmem_footprint();
    const long host_expected = resource_tracker.get_hmem_footprint();
    if ((gpu_nbytes != gpu_expected) || (host_nbytes < host_expected)) {
        stringstream ss;
        ss << class_name << ".allocate_inner() has allocated " << gpu_nbytes << " bytes on the GPU and " << host_nbytes << " on the host, but according"
           << " to the transform's resource_tracker, which initialize_inner() sets, it should be " << gpu_expected << " and " << host_expected;
        throw runtime_error(ss.str());
    }
}


void PipelineTransform::allocate_inner(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator) { }


void PipelineTransform::allocate_for_timing(PipelineContext &ctx)
{
    BumpAllocator gpu_allocator(af_gpu | af_zero, -1);
    BumpAllocator host_allocator(af_rhost | af_zero, -1);
    ctx.allocate(gpu_allocator, host_allocator);
}


// -------------------------------------------------------------------------------------------------
//
// launch(). The messages start with "ClassName.launch()", as in python, since a python caller who
// wrote the transform in python is the reader these checks are for.


void PipelineTransform::_check_launch_args(const PipelineContext &ctx, cudaStream_t stream) const
{
    auto fail = [this](const string &msg) { throw runtime_error(class_name + ".launch(): " + msg); };

    if (!_initialized)
        fail("the transform has not been initialized. Construct a PipelineContext from it, or from the chain that contains it");

    // Without this check, the symptom is an illegal memory access, reported later and far from here.
    const int dev = _current_device();
    if (dev != cuda_device_id) {
        stringstream ss;
        ss << "the current CUDA device is " << dev << ", but the transform was initialized on device "
           << cuda_device_id << ", where its GPU memory is (in python, launch inside"
           << " 'with cupy.cuda.Device(" << cuda_device_id << "):')";
        fail(ss.str());
    }
    if (ctx._context_id != _context_id)
        fail("the transform was initialized with another PipelineContext");

    ctx._check_launch(class_name + ".launch()", stream);

    // The descriptions are compared, since the arrays themselves are different in every batch.
    const PipelineArray<float> pa = ctx._intensities.empty() ? PipelineArray<float>() : ctx._intensities.back();
    auto describe = [](const PipelineArray<float> &a) { return a.context_id ? ("array '" + a.array_name + "' of " + a.class_name) : string("that of the chain"); };

    if ((pa.context_id != _pa_intensity.context_id) || (pa.class_name != _pa_intensity.class_name) || (pa.array_name != _pa_intensity.array_name)
        || (pa.offset != _pa_intensity.offset) || (pa.is_global != _pa_intensity.is_global) || (pa.persistent != _pa_intensity.persistent))
        fail("expected the same intensity as in the initialization, which was " + describe(_pa_intensity) + ", got " + describe(pa) + ". (If a transform runs others"
             " on another intensity, then it must call PipelineContext.push_scope() in its initialize_inner() AND in its launch_inner(), with the same array)");
}


void PipelineTransform::launch_function(PipelineContext &ctx, cudaStream_t stream, const function<void()> &f) const
{
    _check_launch_args(ctx, stream);
    const size_t nscopes = ctx._intensities.size();

    try {
        f();
        if (ctx._intensities.size() != nscopes)
            throw runtime_error(class_name + ".launch_inner() calls PipelineContext.push_scope() without pop_scope(), or the other way round");
    } catch (...) {
        ctx._broken = true;
        throw;
    }
}


void PipelineTransform::launch(PipelineContext &ctx, cudaStream_t stream) const
{
    launch_function(ctx, stream, [&]() { launch_inner(ctx, stream); });
}


void PipelineTransform::fill_for_timing(PipelineContext &ctx, cudaStream_t stream)
{
    ctx.begin_batch(0, 0, stream);
    Array<float> intensity = ctx.intensity();
    Array<uint> rfi_mask = ctx.rfi_mask();

    Array<float> h(intensity.ndim, intensity.shape, af_uhost);
    h.randomize();
    intensity.fill(h);
    CUDA_CALL(cudaMemset(rfi_mask.data, 0xff, 4 * rfi_mask.size));
    ctx.end_batch();
    CUDA_CALL(cudaDeviceSynchronize());
}


// -------------------------------------------------------------------------------------------------
//
// Declaring arrays in a PipelineContext


void PipelineTransform::_record_name(bool is_global, const string &name)
{
    PipelineContext::_check_array_name(class_name, name);
    set<string> &names = is_global ? _global_names : _private_names;
    if (!names.insert(name).second)
        throw runtime_error(class_name + ": " + (is_global ? "global" : "private array") + " '" + name + "' is declared twice");
}


PipelineArray<void> PipelineTransform::create_array(PipelineContext &ctx, const string &name, const vector<long> &shape_per_beam,
                                                    Dtype dtype, bool is_global, bool persistent)
{
    ctx._check_declaring(class_name + ": array '" + name + "'");
    _record_name(is_global, name);

    if (is_global)
        return ctx._create_global(class_name, name, shape_per_beam, dtype, persistent);
    return ctx._new_array(class_name, name, shape_per_beam, dtype, is_global, persistent);
}


PipelineArray<void> PipelineTransform::attach_global(PipelineContext &ctx, const string &name, const optional<vector<long>> &shape_per_beam,
                                                     Dtype dtype, bool persistent)
{
    ctx._check_declaring(class_name + ".attach_global()");
    _record_name(true, name);
    return ctx._attach_global(class_name, name, shape_per_beam, dtype, persistent);
}


vector<PipelineArray<void>> PipelineTransform::_tree_arrays(PipelineContext &ctx, const string &name, bool create)
{
    const string what = class_name + (create ? ".create_tree_arrays()" : ".attach_tree_arrays()");
    ctx._check_declaring(what);

    if (!uses_dedispersion_weights)
        throw runtime_error(what + ": the transform has uses_dedispersion_weights=false, so the dedispersion plan could be a placeholder. The constructor must set this flag");

    const bool has_wt_shape = (name == "snrmap_weights") || (name == "unweighted_dd_variance");
    const bool has_out_shape = (name == "coarse_snr") || (name == "argmax_token");
    if (!has_wt_shape && !has_out_shape)
        throw runtime_error(what + ": expected 'snrmap_weights', 'coarse_snr', 'argmax_token' or 'unweighted_dd_variance', got '" + name + "'");

    const bool persistent = (name == "unweighted_dd_variance");
    Dtype dtype = Dtype::native<float>();
    if (name == "coarse_snr")
        dtype = dedispersion_plan->dtype;
    if (name == "argmax_token")
        dtype = Dtype::native<uint>();

    vector<PipelineArray<void>> ret;
    for (const DedispersionTree &t: dedispersion_plan->trees) {
        const string tree_name = name + "_" + to_string(ret.size());
        vector<long> shape = { t.ndm_out, t.nt_out };
        if (has_wt_shape) {
            shape = t.wt_shape(1);
            shape.erase(shape.begin());     // the beam axis
        }
        ret.push_back(create ? create_array(ctx, tree_name, shape, dtype, /*is_global=*/true, persistent)
                             : attach_global(ctx, tree_name, shape, dtype, persistent));
    }
    return ret;
}


}}  // namespace pirate::vibe_coded
