#include "../../include/pirate/chimefrb/PipelineContext.hpp"
#include "../../include/pirate/chimefrb/Transform.hpp"
#include "../../include/pirate/constants.hpp"
#include "../../include/pirate/inlines.hpp"   // align_up()

#include <atomic>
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


// Every array starts on a cache line, so that the GPU can coalesce its loads.
static constexpr long nalign = constants::bytes_per_gpu_cache_line;


static long _new_context_id()
{
    static atomic<long> counter = 0;
    return ++counter;    // 0 means "unset" in PipelineArray
}


const char *kind_to_string(PipelineArrayKind kind)
{
    switch (kind) {
        case PipelineArrayKind::unset: return "unset";
        case PipelineArrayKind::global: return "global";
        case PipelineArrayKind::pstate: return "pstate";
        case PipelineArrayKind::scratch: return "scratch";
    }
    throw runtime_error("kind_to_string(): bad PipelineArrayKind");
}


PipelineContext::PipelineContext(GpuTransform &chain) :
    cuda_device_id(chain.cuda_device_id),
    _context_id(_new_context_id()),
    _globals(1)
{
    _declaring = true;
    chain.declare_arrays(*this);
    _declaring = false;

    if (_globals.size() != 1)
        throw runtime_error("PipelineContext: a transform in this chain calls push_globals() without pop_globals()");
}


void PipelineContext::_check_declaring(const string &what) const
{
    if (!_declaring)
        throw runtime_error(what + ": arrays can only be declared in declare_arrays(), which the PipelineContext"
                            " constructor calls");
}


void PipelineContext::push_globals()
{
    _check_declaring("PipelineContext.push_globals()");
    _globals.push_back({});
}


void PipelineContext::pop_globals()
{
    _check_declaring("PipelineContext.pop_globals()");
    if (_globals.size() < 2)
        throw runtime_error("PipelineContext.pop_globals(): there was no push_globals()");
    _globals.pop_back();
}


PipelineArray<void> PipelineContext::_declare(PipelineArrayKind kind, const string &class_name, const string &name,
                                              Dtype dtype, const vector<long> &shape)
{
    const string what = class_name + ": array '" + name + "'";
    _check_declaring(what);

    if (!dtype.is_valid())
        throw runtime_error(what + ": invalid dtype " + dtype.str());

    // A ksgpu::Array with ndim=0 is empty, unlike in numpy, so it can't be used for a single number.
    if ((shape.size() < 1) || (shape.size() > size_t(ArrayMaxDim)))
        throw runtime_error(what + ": expected 1 to " + to_string(ArrayMaxDim) + " dimensions, got shape "
                            + _tuple_str(shape.size(), shape.data()));

    long nelts = 1;
    for (long n: shape) {
        if (n < 0)
            throw runtime_error(what + ": negative dimension in shape " + _tuple_str(shape.size(), shape.data()));
        nelts *= n;
    }

    PipelineArray<void> a;
    a.kind = kind;
    a.dtype = dtype;
    a.shape = shape;
    a.array_name = name;
    a.class_name = class_name;
    a.context_id = _context_id;

    const long nbytes = align_up((nelts * dtype.nbits + 7) / 8, nalign);

    if (kind == PipelineArrayKind::scratch) {
        if ((scratch_pos < 0) || (scratch_pos % nalign))
            throw runtime_error(what + ": PipelineContext.scratch_pos=" + to_string(scratch_pos) + ", but it must"
                                " be a nonnegative multiple of " + to_string(nalign) + " (a container that sets it"
                                " should only use values that it has read from it)");
        a.offset = scratch_pos;
        scratch_pos += nbytes;
        _scratch_nbytes = max(_scratch_nbytes, scratch_pos);
    }
    else if (kind == PipelineArrayKind::pstate) {
        a.offset = _pstate_nbytes;
        _pstate_nbytes += nbytes;
    }
    else {
        xassert(kind == PipelineArrayKind::global);
        if (has_global(name))
            throw runtime_error(class_name + ": can't create global '" + name + "', since "
                                + _find_global(class_name, name).class_name + " has already created one with this name");
        a.offset = _global_nbytes;
        _global_nbytes += nbytes;
        _globals.back()[name] = a;
    }

    return a;
}


bool PipelineContext::has_global(const string &name) const
{
    return _globals.back().count(name) > 0;
}


const PipelineArray<void> &PipelineContext::_find_global(const string &caller, const string &name) const
{
    const map<string, PipelineArray<void>> &m = _globals.back();
    auto it = m.find(name);
    if (it != m.end())
        return it->second;

    stringstream ss;
    ss << caller << ": there is no global '" << name << "'";
    if (_declaring)
        ss << " at this point (a transform can only use globals that an earlier transform of the same pipeline"
           << " has created)";
    ss << ". The globals are: ";
    if (m.empty())
        ss << "none";
    for (auto p = m.begin(); p != m.end(); p++)
        ss << ((p == m.begin()) ? "" : ", ") << "'" << p->first << "' (created by " << p->second.class_name << ")";
    throw runtime_error(ss.str());
}


void PipelineContext::allocate()
{
    if (_allocated)
        throw runtime_error("PipelineContext.allocate(): called twice");

    int dev = -1;
    CUDA_CALL(cudaGetDevice(&dev));
    if (dev != cuda_device_id) {
        stringstream ss;
        ss << "PipelineContext.allocate(): the current CUDA device is " << dev << ", but the chain was constructed on"
           << " device " << cuda_device_id << " (in python, call allocate() inside 'with cupy.cuda.Device("
           << cuda_device_id << "):')";
        throw runtime_error(ss.str());
    }

    _scratch_mem = Array<char> ({_scratch_nbytes}, af_gpu);
    _pstate_mem = Array<char> ({_pstate_nbytes}, af_gpu | af_zero);
    _global_mem = Array<char> ({_global_nbytes}, af_gpu);

    // The 'af_zero' flag is an asynchronous memset on the default stream. A stream created with
    // cudaStreamNonBlocking doesn't wait for the default stream, so without this line, the first launch could
    // run before the memset.
    CUDA_CALL(cudaStreamSynchronize(nullptr));
    _allocated = true;
}


Array<void> PipelineContext::_view(PipelineArrayKind kind, Dtype dtype, const vector<long> &shape, long offset,
                                   const string &name, const string &class_name, long context_id) const
{
    if (kind == PipelineArrayKind::unset)
        throw runtime_error("PipelineContext: got a PipelineArray that was never declared (it should be assigned"
                            " in the transform's declare_arrays())");

    const string what = "PipelineContext: array '" + name + "' of " + class_name;
    if (context_id != _context_id)
        throw runtime_error(what + " was declared in another PipelineContext");
    if (!_allocated)
        throw runtime_error(what + " has no memory yet, call PipelineContext.allocate() first");

    const Array<char> &mem = (kind == PipelineArrayKind::scratch) ? _scratch_mem
                           : (kind == PipelineArrayKind::pstate) ? _pstate_mem : _global_mem;

    // An array of size zero must have null pointers.
    Array<void> ret;
    _array_init_dchecked(ret, dtype, shape.size(), shape.data(), nullptr, af_gpu, /*allocate=*/false);
    if (ret.size > 0) {
        xassert_le(offset + ret.nbytes(), mem.size);
        ret.data = mem.data + offset;
        ret.base = mem.base;
    }
    return ret;
}


void PipelineContext::poison_for_test(cudaStream_t stream)
{
    if (!_allocated)
        throw runtime_error("PipelineContext.poison_for_test(): call allocate() first");

    for (const Array<char> &mem: { _scratch_mem, _global_mem })
        if (mem.size > 0)
            CUDA_CALL(cudaMemsetAsync(mem.data, 0xff, mem.size, stream));
}


}}  // namespace pirate::chimefrb
