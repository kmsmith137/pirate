#include "../../include/pirate/chimefrb/Transform.hpp"
#include "../../include/pirate/DedispersionConfig.hpp"

#include <cmath>
#include <cstdint>
#include <sstream>
#include <ksgpu/cuda_utils.hpp>
#include <ksgpu/xassert.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// -------------------------------------------------------------------------------------------------
//
// Params


double GpuTransform::Params::get_dt_sample(const string &class_name) const
{
    if (dt_sample == 0.0)
        throw runtime_error(class_name + ": the parameter 'dt_sample' (the length of a time sample, in seconds) is missing");
    if (!((dt_sample > 0.0) && isfinite(dt_sample))) {     // written so that NaN fails
        stringstream ss;
        ss << class_name << ": expected dt_sample (the length of a time sample, in seconds) to be positive and finite, got " << dt_sample;
        throw runtime_error(ss.str());
    }
    return dt_sample;
}


pair<double,double> GpuTransform::Params::get_freq_range(const string &class_name) const
{
    if (!dedispersion_config)
        throw runtime_error(class_name + ": the parameter 'dedispersion_config' is missing. The transform needs the frequencies of the channels");

    const DedispersionConfig &config = *dedispersion_config;
    const vector<double> &edges = config.zone_freq_edges;

    if ((config.zone_nfreq != vector<long> {nfreq}) || (edges.size() != 2)) {
        stringstream ss;
        ss << class_name << ": expected a dedispersion config with a single frequency zone of " << nfreq << " channels, got zone_nfreq=[";
        for (size_t i = 0; i < config.zone_nfreq.size(); i++)
            ss << (i ? "," : "") << config.zone_nfreq[i];
        ss << "] and " << edges.size() << " zone_freq_edges";
        throw runtime_error(ss.str());
    }
    if (!((0.0 < edges[0]) && (edges[0] < edges[1]) && isfinite(edges[1]))) {
        stringstream ss;
        ss << class_name << ": expected DedispersionConfig::zone_freq_edges=[lo,hi] with 0 < lo < hi, got [" << edges[0] << "," << edges[1] << "]";
        throw runtime_error(ss.str());
    }
    return { edges[0], edges[1] };
}


uint64_t GpuTransform::Params::get_seed(const string &class_name) const
{
    if (seed == 0)
        throw runtime_error(class_name + ": the parameter 'seed' is missing (or zero). The transform draws random numbers, and needs a"
                            " nonzero seed. In a pipeline file, 'seed' is a key at the root");
    return seed;
}


void GpuTransform::Params::require_detrender(const string &class_name) const
{
    if ((detrender_nt_node == 0) || (detrender_nfreq_intervals == 0))
        throw runtime_error(class_name + ": the parameters 'detrender_nt_node' and 'detrender_nfreq_intervals' (the splines of the"
                            " joint detrender) are missing. In a pipeline file, they are keys at the root");
}


void GpuTransform::Params::require_full_resolution_mask(const string &class_name) const
{
    if (nfreq != nfreq_rfi) {
        stringstream ss;
        ss << class_name << ": the transform needs an RFI mask with one channel per channel of the intensity, got nfreq=" << nfreq
           << " and nfreq_rfi=" << nfreq_rfi << ". Put it inside an RfiMaskPipeline, which runs its transforms at nfreq_rfi channels";
        throw runtime_error(ss.str());
    }
}


GpuTransform::Params GpuTransform::Params::make_for_timing(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding)
{
    auto config = make_shared<DedispersionConfig> ();
    config->zone_nfreq = { nfreq };
    config->zone_freq_edges = { 400.0, 800.0 };

    Params ret;
    ret.nbeams = nbeams;
    ret.nfreq = nfreq;
    ret.nfreq_rfi = nfreq_rfi;
    ret.nt_unpadded = nt_unpadded;
    ret.nt_postpadding = nt_postpadding;
    ret.dt_sample = 0.98304e-3;
    ret.dedispersion_config = config;
    ret.detrender_nt_node = 512;
    ret.detrender_nfreq_intervals = 6;
    ret.seed = 137;
    return ret;
}


// -------------------------------------------------------------------------------------------------
//
// Constructor


static long _checked_positive(const string &class_name, const char *what, long x)
{
    if (x < 1) {
        stringstream ss;
        ss << class_name << ": expected " << what << " >= 1, got " << x;
        throw runtime_error(ss.str());
    }
    return x;
}


// Assumes that nfreq >= 1 has been checked.
static long _checked_nfreq_rfi(const string &class_name, long nfreq, long nfreq_rfi)
{
    _checked_positive(class_name, "nfreq_rfi", nfreq_rfi);
    if (nfreq % nfreq_rfi) {
        stringstream ss;
        ss << class_name << ": expected nfreq to be a multiple of nfreq_rfi (the number of channels of"
           << " the RFI mask), got nfreq=" << nfreq << ", nfreq_rfi=" << nfreq_rfi;
        throw runtime_error(ss.str());
    }
    return nfreq_rfi;
}


long GpuTransform::checked_nt_padded(const string &class_name, long nt_unpadded, long nt_postpadding)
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


static int _current_device()
{
    int dev = -1;
    CUDA_CALL(cudaGetDevice(&dev));
    return dev;
}


GpuTransform::GpuTransform(const string &class_name_, const Params &params_) :
    class_name(class_name_),
    params(params_),
    nbeams(_checked_positive(class_name_, "nbeams", params_.nbeams)),
    nfreq(_checked_positive(class_name_, "nfreq", params_.nfreq)),
    nfreq_rfi(_checked_nfreq_rfi(class_name_, params_.nfreq, params_.nfreq_rfi)),
    nt_unpadded(params_.nt_unpadded),
    nt_postpadding(params_.nt_postpadding),
    nt_padded(checked_nt_padded(class_name_, params_.nt_unpadded, params_.nt_postpadding)),
    cuda_device_id(_current_device())
{
    const long nt_node = params.detrender_nt_node, nfreq_intervals = params.detrender_nfreq_intervals;

    if ((nt_node < 0) || (nfreq_intervals < 0) || ((nt_node == 0) != (nfreq_intervals == 0))) {
        stringstream ss;
        ss << class_name << ": expected detrender_nt_node and detrender_nfreq_intervals to be both positive, or both zero (not given), got "
           << nt_node << " and " << nfreq_intervals;
        throw runtime_error(ss.str());
    }

    // Two sources for one number. (A config that was not read from a file can have time_sample_ms = 0.)
    const double dt = params.dt_sample, dt_config = params.dedispersion_config ? (1.0e-3 * params.dedispersion_config->time_sample_ms) : 0.0;

    if ((dt != 0.0) && (dt_config != 0.0) && (fabs(dt - dt_config) > 1.0e-6 * fabs(dt_config))) {
        stringstream ss;
        ss << class_name << ": dt_sample=" << dt << " seconds and the dedispersion config, with time_sample_ms=" << (1.0e3 * dt_config) << ", disagree";
        throw runtime_error(ss.str());
    }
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


void GpuTransform::check_launch_args(const Array<float> &intensity, const Array<uint> &rfi_mask,
                                     const PipelineContext &ctx) const
{
    auto fail = [this](const string &msg) { throw runtime_error(class_name + ".launch(): " + msg); };

    // Checked first: on the wrong device, the arrays below may well be wrong too, and the
    // device is the cause to report. Without this check, the symptom is an illegal memory
    // access, reported later and far from here.
    const int dev = _current_device();
    if (dev != cuda_device_id) {
        stringstream ss;
        ss << "the current CUDA device is " << dev << ", but the transform was constructed on device "
           << cuda_device_id << ", where its GPU memory is (in python, launch inside"
           << " 'with cupy.cuda.Device(" << cuda_device_id << "):')";
        fail(ss.str());
    }
    if (ctx.cuda_device_id != cuda_device_id)
        fail("the PipelineContext is on CUDA device " + to_string(ctx.cuda_device_id) + ", but the transform was"
             " constructed on device " + to_string(cuda_device_id));
    if (!ctx.is_allocated())
        fail("the PipelineContext has no memory yet, call PipelineContext.allocate() first");

    _check_data_array(class_name, "intensity", intensity, nbeams, nfreq, nt_padded);
    _check_data_array(class_name, "rfi_mask", rfi_mask, nbeams, nfreq_rfi, nt_padded/32);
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
    if (ctx.iblock < -1)
        fail("expected PipelineContext.iblock to be -1 (prelude, or unknown) or >= 0, got " + to_string(ctx.iblock));
}


void GpuTransform::launch(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    check_launch_args(intensity, rfi_mask, ctx);
    launch_checked(intensity, rfi_mask, ctx, stream);
}


// -------------------------------------------------------------------------------------------------
//
// Declaring arrays in a PipelineContext


void GpuTransform::declare_arrays(PipelineContext &ctx) { }


void GpuTransform::_record_name(PipelineArrayKind kind, const string &name)
{
    if (!_declared_names[kind].insert(name).second)
        throw runtime_error(class_name + ": " + kind_to_string(kind) + " array '" + name + "' is declared twice. If"
                            " declare_arrays() only declares it once, then this transform is used in two"
                            " PipelineContexts, or twice in one chain: construct one transform for each use");
}


PipelineArray<void> GpuTransform::_declare(PipelineContext &ctx, PipelineArrayKind kind, const string &name,
                                           Dtype dtype, const vector<long> &shape, bool do_export)
{
    ctx._check_declaring(class_name + ": array '" + name + "'");
    _record_name(kind, name);

    if (kind == PipelineArrayKind::global)
        return ctx._create_global(class_name, name, dtype, shape, do_export);
    return ctx._new_array(kind, class_name, name, dtype, shape);
}


PipelineArray<void> GpuTransform::_attach(PipelineContext &ctx, const string &name, Dtype dtype,
                                          const optional<vector<long>> &shape, bool previous_launch)
{
    const string what = class_name + ".attach_global()";
    ctx._check_declaring(what);
    _record_name(PipelineArrayKind::global, name);

    if (previous_launch) {
        if (dtype.is_empty() || !shape)
            throw runtime_error(what + ": global '" + name + "': with previous_launch=True, the shape and the dtype can't be"
                                " omitted, since the array has not been created yet");
        return ctx._attach_previous(class_name, name, dtype, *shape);
    }

    const PipelineArray<void> &a = ctx._find_global(what, name);
    if ((!dtype.is_empty() && (dtype != a.dtype)) || (shape && (*shape != a.shape))) {
        stringstream ss;
        ss << what << ": expected global '" << name << "' to have";
        if (!dtype.is_empty())
            ss << " dtype " << dtype;
        if (shape)
            ss << (dtype.is_empty() ? "" : " and") << " shape " << _tuple_str(shape->size(), shape->data());
        ss << ", but " << a.class_name << " created it with dtype " << a.dtype << " and shape "
           << _tuple_str(a.shape.size(), a.shape.data());
        throw runtime_error(ss.str());
    }
    return a;
}


}}  // namespace pirate::chimefrb
