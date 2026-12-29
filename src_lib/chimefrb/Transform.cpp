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


// For scratch_nelts and pstate_nelts ('what').
static long _checked_nelts(const string &class_name, const char *what, long nelts)
{
    if (nelts < 0) {
        stringstream ss;
        ss << class_name << ": expected " << what << " >= 0, got " << nelts;
        throw runtime_error(ss.str());
    }
    return nelts;
}


static int _current_device()
{
    int dev = -1;
    CUDA_CALL(cudaGetDevice(&dev));
    return dev;
}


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
    scratch_nelts(_checked_nelts(class_name_, "scratch_nelts", scratch_nelts_)),
    pstate_nelts(_checked_nelts(class_name_, "pstate_nelts", pstate_nelts_)),
    uses_variance_estimates(uses_variance_estimates_)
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


// The checks on 'scratch' or 'pstate' ('what'), which must have at least 'nelts' elements.
// When nelts == 0 and the caller passed an empty array, there is nothing to check. Any other
// array must be a 1-d contiguous GPU array with enough elements, whatever nelts is. (Overlaps
// are checked by the caller.)
static void _check_work_array(const string &class_name, const char *what, const Array<float> &a, long nelts)
{
    auto fail = [&class_name](const string &msg) { throw runtime_error(class_name + ".launch(): " + msg); };

    if ((nelts == 0) && (a.size == 0))
        return;
    if ((a.ndim != 1) || !a.is_fully_contiguous())
        fail(string("expected '") + what + "' to be a 1-d contiguous array, got shape " + _shape_str(a));
    if (!a.on_gpu())
        fail(string("expected '") + what + "' to be on the GPU");
    if (a.shape[0] < nelts)
        fail(string("'") + what + "' has " + to_string(a.shape[0]) + " elements, need at least " + to_string(nelts));
}


// The checks on 'bonsai_varest': the (nbeams, 3, nfreq) array of the class comment if the transform
// uses it, and otherwise nothing at all (size 0). (Overlaps are checked by the caller.)
static void _check_bonsai_varest(const string &class_name, const Array<float> &a, bool used, long nbeams, long nfreq)
{
    if (!used) {
        if (a.size != 0)
            throw runtime_error(class_name + ".launch(): this transform does not use variance estimates"
                                " (uses_variance_estimates is false), so 'bonsai_varest' must be empty"
                                " (None in python), got shape " + _shape_str(a));
        return;
    }

    if (a.size == 0)
        throw runtime_error(class_name + ".launch(): this transform uses variance estimates, so 'bonsai_varest'"
                            " must be the caller's (nbeams, 3, nfreq) = (" + to_string(nbeams) + ", 3, "
                            + to_string(nfreq) + ") array, got an empty one");
    _check_data_array(class_name, "bonsai_varest", a, nbeams, 3, nfreq);
}


// The checks on beam_id and t0: -1 means "unknown", anything else must be a valid value.
static void _check_beam_id_and_t0(const string &class_name, long beam_id, long t0)
{
    if ((beam_id < -1) || (beam_id >= (1L << 32))) {
        stringstream ss;
        ss << class_name << ".launch(): expected beam_id to be -1 (unknown) or in [0, 2^32), got " << beam_id;
        throw runtime_error(ss.str());
    }
    if (t0 < -1) {
        stringstream ss;
        ss << class_name << ".launch(): expected t0 to be -1 (unknown) or >= 0, got " << t0;
        throw runtime_error(ss.str());
    }
}


void GpuTransform::launch(Array<float> &intensity, Array<uint> &rfi_mask, Array<float> &bonsai_varest,
                          Array<float> &pstate, Array<float> &scratch, long beam_id, long t0,
                          cudaStream_t stream) const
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

    _check_data_array(class_name, "intensity", intensity, nbeams, nfreq, nt_padded);
    _check_data_array(class_name, "rfi_mask", rfi_mask, nbeams, nfreq_rfi, nt_padded/32);

    _check_bonsai_varest(class_name, bonsai_varest, uses_variance_estimates, nbeams, nfreq);
    _check_work_array(class_name, "pstate", pstate, pstate_nelts);
    _check_work_array(class_name, "scratch", scratch, scratch_nelts);
    _check_beam_id_and_t0(class_name, beam_id, t0);

    // Every pair of the five arrays; each message names the later argument first. An empty
    // array overlaps nothing (see _overlaps()), so this needs no special case for a transform
    // that uses no bonsai_varest, pstate or scratch.
    if (_overlaps(intensity, rfi_mask))
        fail("'rfi_mask' overlaps 'intensity'");
    if (_overlaps(bonsai_varest, intensity))
        fail("'bonsai_varest' overlaps 'intensity'");
    if (_overlaps(bonsai_varest, rfi_mask))
        fail("'bonsai_varest' overlaps 'rfi_mask'");
    if (_overlaps(pstate, intensity))
        fail("'pstate' overlaps 'intensity'");
    if (_overlaps(pstate, rfi_mask))
        fail("'pstate' overlaps 'rfi_mask'");
    if (_overlaps(pstate, bonsai_varest))
        fail("'pstate' overlaps 'bonsai_varest'");
    if (_overlaps(scratch, intensity))
        fail("'scratch' overlaps 'intensity'");
    if (_overlaps(scratch, rfi_mask))
        fail("'scratch' overlaps 'rfi_mask'");
    if (_overlaps(scratch, bonsai_varest))
        fail("'scratch' overlaps 'bonsai_varest'");
    if (_overlaps(scratch, pstate))
        fail("'scratch' overlaps 'pstate'");

    // Hand the subclass exactly pstate_nelts and scratch_nelts elements, so that a subclass
    // which carves its state or its workspace out of the arrays is checked against its own
    // declared sizes, not against whatever the caller happened to pass. 'bonsai_varest' is passed
    // whole: it is shared by every transform that uses it, and has a fixed shape.
    Array<float> p = (pstate_nelts > 0) ? pstate.slice(0, 0, pstate_nelts) : Array<float>();
    Array<float> s = (scratch_nelts > 0) ? scratch.slice(0, 0, scratch_nelts) : Array<float>();
    launch_checked(intensity, rfi_mask, bonsai_varest, p, s, beam_id, t0, stream);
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
