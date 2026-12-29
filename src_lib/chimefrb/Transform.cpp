#include "../../include/pirate/chimefrb/Transform.hpp"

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


GpuTransform::GpuTransform(const string &class_name_, long nbeams_, long nfreq_, long nfreq_rfi_,
                           long nt_unpadded_, long nt_postpadding_) :
    class_name(class_name_),
    nbeams(_checked_positive(class_name_, "nbeams", nbeams_)),
    nfreq(_checked_positive(class_name_, "nfreq", nfreq_)),
    nfreq_rfi(_checked_nfreq_rfi(class_name_, nfreq_, nfreq_rfi_)),
    nt_unpadded(nt_unpadded_),
    nt_postpadding(nt_postpadding_),
    nt_padded(checked_nt_padded(class_name_, nt_unpadded_, nt_postpadding_)),
    cuda_device_id(_current_device())
{ }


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
}


void GpuTransform::launch(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    check_launch_args(intensity, rfi_mask, ctx);
    launch_checked(intensity, rfi_mask, ctx, stream);
}


// -------------------------------------------------------------------------------------------------
//
// TEMPORARY: the bridge (see Transform.hpp)


GpuTransform::GpuTransform(const string &class_name_, long nbeams_, long nfreq_, long nfreq_rfi_,
                           long nt_unpadded_, long nt_postpadding_, long scratch_nelts_, long pstate_nelts_,
                           bool uses_variance_estimates_) :
    class_name(class_name_),
    nbeams(_checked_positive(class_name_, "nbeams", nbeams_)),
    nfreq(_checked_positive(class_name_, "nfreq", nfreq_)),
    nfreq_rfi(_checked_nfreq_rfi(class_name_, nfreq_, nfreq_rfi_)),
    nt_unpadded(nt_unpadded_),
    nt_postpadding(nt_postpadding_),
    nt_padded(checked_nt_padded(class_name_, nt_unpadded_, nt_postpadding_)),
    cuda_device_id(_current_device()),
    scratch_nelts(scratch_nelts_),
    pstate_nelts(pstate_nelts_),
    uses_variance_estimates(uses_variance_estimates_)
{ }


void GpuTransform::declare_arrays(PipelineContext &ctx)
{
    if (scratch_nelts > 0)
        pa_legacy_scratch = add_scratch<float> (ctx, "legacy_scratch", {scratch_nelts});
    if (pstate_nelts > 0)
        pa_legacy_pstate = add_pstate<float> (ctx, "legacy_pstate", {pstate_nelts});
    if (uses_variance_estimates) {
        pa_state = add_pstate<float> (ctx, "state", {nbeams, 3, nfreq});
        pa_legacy_varest = create_global<float> (ctx, "bonsai_varest", {nbeams, 3, nfreq});
    }
}


void GpuTransform::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    Array<float> scratch = (scratch_nelts > 0) ? ctx[pa_legacy_scratch] : Array<float>();
    Array<float> pstate = (pstate_nelts > 0) ? ctx[pa_legacy_pstate] : Array<float>();
    Array<float> state = uses_variance_estimates ? ctx[pa_state] : Array<float>();

    const long beam_id = ctx.beam_ids.empty() ? -1 : ctx.beam_ids[0];
    for (size_t b = 0; b < ctx.beam_ids.size(); b++)
        if (ctx.beam_ids[b] != beam_id + long(b))
            throw runtime_error(class_name + ".launch(): expected consecutive beam_ids");

    legacy_launch_checked(intensity, rfi_mask, state, pstate, scratch, beam_id, ctx.t0, stream);

    if (uses_variance_estimates)
        CUDA_CALL(cudaMemcpyAsync(ctx[pa_legacy_varest].data, state.data, state.nbytes(), cudaMemcpyDeviceToDevice, stream));
}


void GpuTransform::legacy_launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, Array<float> &bonsai_varest,
                                         Array<float> &pstate, Array<float> &scratch, long beam_id, long t0,
                                         cudaStream_t stream) const
{
    throw runtime_error(class_name + ": this transform doesn't override launch_checked()");
}


// -------------------------------------------------------------------------------------------------
//
// Declaring arrays in a PipelineContext


void GpuTransform::_record_name(PipelineArrayKind kind, const string &name)
{
    if (!_declared_names[kind].insert(name).second)
        throw runtime_error(class_name + ": " + kind_to_string(kind) + " array '" + name + "' is declared twice. If"
                            " declare_arrays() only declares it once, then this transform is used in two"
                            " PipelineContexts, or twice in one chain: construct one transform for each use");
}


PipelineArray<void> GpuTransform::_declare(PipelineContext &ctx, PipelineArrayKind kind, const string &name,
                                           Dtype dtype, const vector<long> &shape)
{
    _record_name(kind, name);
    return ctx._declare(kind, class_name, name, dtype, shape);
}


PipelineArray<void> GpuTransform::_attach(PipelineContext &ctx, const string &name, Dtype dtype,
                                          const optional<vector<long>> &shape)
{
    const string what = class_name + ".attach_global()";
    ctx._check_declaring(what);
    _record_name(PipelineArrayKind::global, name);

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


// -------------------------------------------------------------------------------------------------
//
// ScratchLayout


ScratchLayout::ScratchLayout(Array<float> &scratch) :
    _scratch(scratch), _carving(true)
{ }


Array<float> ScratchLayout::carve(initializer_list<long> shape)
{
    long n = 1;
    for (long s: shape)
        n *= s;

    Array<float> ret;
    if (_carving) {
        xassert_le(_pos + n, _scratch.shape[0]);
        ret = _scratch.slice(0, _pos, _pos+n).reshape(shape);
    }

    // Advance by the PADDED size, in both modes, so that the next sub-array starts
    // 128-byte-aligned and so that sizing and carving consume the same total.
    _pos += padded_scratch_nelts(n);
    return ret;
}


Array<uint> ScratchLayout::carve_words(initializer_list<long> shape)
{
    static_assert(sizeof(uint) == sizeof(float));

    const Array<float> a = carve(shape);
    if (!_carving)
        return Array<uint>();

    // A view of the same memory with a different dtype. (Array::cast() does not allow this.)
    Array<uint> ret;
    ret.data = reinterpret_cast<uint *>(a.data);
    ret.ndim = a.ndim;
    ret.size = a.size;
    ret.aflags = a.aflags;
    ret.base = a.base;

    for (int i = 0; i < a.ndim; i++) {
        ret.shape[i] = a.shape[i];
        ret.strides[i] = a.strides[i];
    }

    ret.check_invariants("ScratchLayout::carve_words()");
    return ret;
}


}}  // namespace pirate::chimefrb
