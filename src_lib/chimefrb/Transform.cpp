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


static long _checked_positive(const string &name, const char *what, long x)
{
    if (x < 1) {
        stringstream ss;
        ss << name << ": expected " << what << " >= 1, got " << x;
        throw runtime_error(ss.str());
    }
    return x;
}


static long _checked_scratch_nelts(const string &name, long scratch_nelts)
{
    if (scratch_nelts < 0) {
        stringstream ss;
        ss << name << ": expected scratch_nelts >= 0, got " << scratch_nelts;
        throw runtime_error(ss.str());
    }
    return scratch_nelts;
}


static int _current_device()
{
    int dev = -1;
    CUDA_CALL(cudaGetDevice(&dev));
    return dev;
}


GpuTransform::GpuTransform(const string &name_, long nbeams_, long nfreq_, long ntime_,
                           long scratch_nelts_) :
    name(name_),
    nbeams(_checked_positive(name_, "nbeams", nbeams_)),
    nfreq(_checked_positive(name_, "nfreq", nfreq_)),
    ntime(_checked_positive(name_, "ntime", ntime_)),
    cuda_device_id(_current_device()),
    scratch_nelts(_checked_scratch_nelts(name_, scratch_nelts_))
{ }


// -------------------------------------------------------------------------------------------------
//
// launch(). The messages are written the way the python side of the code writes them
// ("expected 'weights' of shape (1, 64, 64), got (1, 64, 32)"), since a python caller who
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


// In the helpers below, 'method' is the method whose arguments are being checked, and 'what' is
// the name of the argument, for the message.

static void _check_device(const string &name, const char *method, int cuda_device_id)
{
    const int dev = _current_device();
    if (dev != cuda_device_id) {
        stringstream ss;
        ss << name << "." << method << "(): the current CUDA device is " << dev << ", but the transform was"
           << " constructed on device " << cuda_device_id << ", where its GPU memory is (in"
           << " python, launch inside 'with cupy.cuda.Device(" << cuda_device_id << "):')";
        throw runtime_error(ss.str());
    }
}


// The checks on one of the data arrays, whose shape should be (n0, n1, n2).
template<typename T>
static void _check_data_array(const string &name, const char *method, const char *what,
                              const Array<T> &a, long n0, long n1, long n2)
{
    if ((a.ndim != 3) || (a.shape[0] != n0) || (a.shape[1] != n1) || (a.shape[2] != n2)) {
        stringstream ss;
        ss << name << "." << method << "(): expected '" << what << "' of shape (" << n0 << ", " << n1
           << ", " << n2 << "), got " << _shape_str(a);
        throw runtime_error(ss.str());
    }
    if (!a.is_fully_contiguous())
        throw runtime_error(name + "." + method + "(): expected '" + what + "' to be C-contiguous");
    if (!a.on_gpu())
        throw runtime_error(name + "." + method + "(): expected '" + what + "' to be on the GPU (got a host"
                            " array; pass a cupy array)");
}


// The checks on 'scratch', which must have at least 'nelts' elements, and overlap neither
// 'intensity' nor 'flags' (the weights or the RFI mask). Returns its first 'nelts' elements, so
// that a subclass which carves its workspace out of the array is checked against its own declared
// size, not against whatever the caller happened to pass.
template<typename T>
static Array<float> _checked_scratch(const string &name, const char *method, Array<float> &scratch, long nelts,
                                     const Array<float> &intensity, const Array<T> &flags, const char *flags_name)
{
    // When nelts == 0 and the caller passed an empty array, there is nothing to check. Any
    // other scratch must be a 1-d contiguous GPU array that does not alias the data, whatever
    // nelts is.
    if ((nelts > 0) || (scratch.size > 0)) {
        auto fail = [&](const string &msg) { throw runtime_error(name + "." + method + "(): " + msg); };

        if ((scratch.ndim != 1) || !scratch.is_fully_contiguous())
            fail("expected 'scratch' to be a 1-d contiguous array, got shape " + _shape_str(scratch));
        if (!scratch.on_gpu())
            fail("expected 'scratch' to be on the GPU");
        if (scratch.shape[0] < nelts)
            fail("'scratch' has " + to_string(scratch.shape[0]) + " elements, need at least " + to_string(nelts));
        if (_overlaps(scratch, intensity))
            fail("'scratch' overlaps 'intensity'");
        if (_overlaps(scratch, flags))
            fail(string("'scratch' overlaps '") + flags_name + "'");
    }

    return (nelts > 0) ? scratch.slice(0, 0, nelts) : Array<float>();
}


void GpuTransform::launch(Array<float> &intensity, Array<float> &weights,
                          Array<float> &scratch, cudaStream_t stream) const
{
    // Checked first: on the wrong device, the arrays below may well be wrong too, and the
    // device is the cause to report. Without this check, the symptom is an illegal memory
    // access, reported later and far from here.
    _check_device(name, "launch", cuda_device_id);

    _check_data_array(name, "launch", "intensity", intensity, nbeams, nfreq, ntime);
    _check_data_array(name, "launch", "weights", weights, nbeams, nfreq, ntime);

    if (intensity.data == weights.data)
        throw runtime_error(name + ".launch(): 'intensity' and 'weights' must be distinct arrays");

    Array<float> s = _checked_scratch(name, "launch", scratch, scratch_nelts, intensity, weights, "weights");
    launch_checked(intensity, weights, s, stream);
}


// INTERIM
void GpuTransform::launch_masked(Array<float> &intensity, Array<uint> &rfi_mask,
                                 Array<float> &scratch, cudaStream_t stream) const
{
    _check_device(name, "launch_masked", cuda_device_id);
    _check_data_array(name, "launch_masked", "intensity", intensity, nbeams, nfreq, ntime);

    if (ntime % 32) {
        stringstream ss;
        ss << name << ".launch_masked(): expected ntime to be a multiple of 32, got " << ntime;
        throw runtime_error(ss.str());
    }
    if ((rfi_mask.ndim != 3) || (rfi_mask.shape[1] < 1) || (nfreq % rfi_mask.shape[1])) {
        stringstream ss;
        ss << name << ".launch_masked(): expected 'rfi_mask' of shape (" << nbeams << ", nfreq_rfi, "
           << (ntime/32) << "), where nfreq_rfi divides nfreq=" << nfreq << ", got " << _shape_str(rfi_mask);
        throw runtime_error(ss.str());
    }

    const long nfreq_rfi = rfi_mask.shape[1];
    _check_data_array(name, "launch_masked", "rfi_mask", rfi_mask, nbeams, nfreq_rfi, ntime/32);

    if (_overlaps(intensity, rfi_mask))
        throw runtime_error(name + ".launch_masked(): 'rfi_mask' overlaps 'intensity'");

    Array<float> s = _checked_scratch(name, "launch_masked", scratch, masked_scratch_nelts(nfreq_rfi),
                                      intensity, rfi_mask, "rfi_mask");
    launch_masked_checked(intensity, rfi_mask, s, stream);
}


// INTERIM
void GpuTransform::launch_masked_checked(Array<float> &, Array<uint> &, Array<float> &, cudaStream_t) const
{
    throw runtime_error(name + ": launch_masked() is not implemented");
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
