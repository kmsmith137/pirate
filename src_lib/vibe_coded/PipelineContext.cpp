#include "../../include/pirate/vibe_coded/PipelineContext.hpp"
#include "../../include/pirate/vibe_coded/PipelineTransform.hpp"
#include "../../include/pirate/CudaEventRingbuf.hpp"
#include "../../include/pirate/DedispersionPlan.hpp"
#include "../../include/pirate/constants.hpp"
#include "../../include/pirate/inlines.hpp"   // align_up(), xdiv()
#include "../../include/pirate/utils.hpp"     // check_launch_stream()

#include <atomic>
#include <algorithm>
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


// Every array starts on a cache line, so that the GPU can coalesce its loads.
static constexpr long nalign = constants::bytes_per_gpu_cache_line;


static long _new_context_id()
{
    static atomic<long> counter = 0;
    return ++counter;    // 0 means "unset" in PipelineArray
}


static int _current_device()
{
    int dev = -1;
    CUDA_CALL(cudaGetDevice(&dev));
    return dev;
}


PipelineContext::PipelineContext(PipelineTransform &chain, const shared_ptr<DedispersionPlan> &plan) :
    cuda_device_id(_current_device()),
    _context_id(_new_context_id()),
    _chain(&chain),
    // (Without a plan, initialize() throws an exception.)
    _nbeams(plan ? plan->config.beams_per_batch : 0),
    _nbatches(plan ? xdiv(plan->config.beams_per_gpu, plan->config.beams_per_batch) : 0),
    _num_slots(plan ? plan->config.num_active_batches : 0),
    _batch_beam_ids(_nbatches),
    _stream_ids(_num_slots),
    _globals(1)
{
    _declaring = true;
    chain.initialize(plan, *this);
    _declaring = false;

    if (_globals.size() != 1)
        throw runtime_error("PipelineContext: a transform in this chain calls push_globals() without pop_globals()");
    _check_none_waiting("PipelineContext");
}


PipelineContext::~PipelineContext()
{
    // The destructor can run in any thread, for example when python cleans up. So the current device can be another one.
    // (No CUDA_CALL, since a destructor must not throw.)
    CudaSetDevice set_device(cuda_device_id);
    if (_allocated)
        cudaDeviceSynchronize();
}


void PipelineContext::_check_declaring(const string &what) const
{
    if (!_declaring)
        throw runtime_error(what + ": transforms are only initialized, and arrays declared, while the constructor of PipelineContext runs"
                            " (it calls PipelineTransform::initialize())");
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
    _check_none_waiting("PipelineContext.pop_globals()");
    _globals.pop_back();
}


PipelineArray<void> PipelineContext::_new_array(const string &class_name, const string &name, const vector<long> &shape_per_beam,
                                                Dtype dtype, bool is_global, bool persistent)
{
    const string what = class_name + ": array '" + name + "'";
    const string shape_str = _tuple_str(shape_per_beam.size(), shape_per_beam.data());

    if (!dtype.is_valid())
        throw runtime_error(what + ": invalid dtype " + dtype.str());

    // One dimension is for the beam axis.
    if (shape_per_beam.size() > size_t(ArrayMaxDim - 1))
        throw runtime_error(what + ": expected at most " + to_string(ArrayMaxDim - 1) + " dimensions, besides the beam axis, got"
                            " shape_per_beam=" + shape_str);

    long nelts = _nbeams;
    for (long n: shape_per_beam) {
        if (n < 0)
            throw runtime_error(what + ": negative dimension in shape_per_beam=" + shape_str);
        nelts *= n;
    }

    PipelineArray<void> a;
    a.is_global = is_global;
    a.persistent = persistent;
    a.dtype = dtype;
    a.shape_per_beam = shape_per_beam;
    a.array_name = name;
    a.class_name = class_name;
    a.context_id = _context_id;

    const long nbytes = align_up((nelts * dtype.nbits + 7) / 8, nalign);

    if (persistent) {
        a.offset = _persistent_nbytes;
        _persistent_nbytes += nbytes;
    }
    else if (is_global) {
        a.offset = _global_nbytes;
        _global_nbytes += nbytes;
    }
    else {
        if ((scratch_pos < 0) || (scratch_pos % nalign))
            throw runtime_error(what + ": PipelineContext.scratch_pos=" + to_string(scratch_pos) + ", but it must"
                                " be a nonnegative multiple of " + to_string(nalign) + " (a container that sets it"
                                " should only use values that it has read from it)");
        a.offset = scratch_pos;
        scratch_pos += nbytes;
        _scratch_nbytes = max(_scratch_nbytes, scratch_pos);
    }

    return a;
}


// True if a global has these attributes. An empty shape or dtype matches any.
static bool _matches(const PipelineArray<void> &a, const optional<vector<long>> &shape_per_beam, Dtype dtype, bool persistent)
{
    return (!shape_per_beam || (*shape_per_beam == a.shape_per_beam)) && (dtype.is_empty() || (dtype == a.dtype)) && (persistent == a.persistent);
}


// For messages: "shape_per_beam={4}, dtype=float32 and persistent=False".
static string _attrs_str(const optional<vector<long>> &shape_per_beam, Dtype dtype, bool persistent)
{
    stringstream ss;
    if (shape_per_beam)
        ss << "shape_per_beam=" << _tuple_str(shape_per_beam->size(), shape_per_beam->data()) << (dtype.is_empty() ? "" : ", ");
    if (!dtype.is_empty())
        ss << "dtype=" << dtype;
    ss << ((shape_per_beam || !dtype.is_empty()) ? " and " : "") << "persistent=" << (persistent ? "True" : "False");
    return ss.str();
}


PipelineArray<void> PipelineContext::_create_global(const string &class_name, const string &name, const vector<long> &shape_per_beam,
                                                    Dtype dtype, bool persistent, bool do_export)
{
    GlobalMaps &g = do_export ? _globals.front() : _globals.back();
    const string what = class_name + ": can't create global '" + name + "'";

    auto c = g.created.find(name);
    if (c != g.created.end())
        throw runtime_error(what + ", since " + c->second.class_name + " has already created one with this name");

    PipelineArray<void> a;
    auto w = g.waiting.find(name);

    if (w == g.waiting.end())
        a = _new_array(class_name, name, shape_per_beam, dtype, /*is_global=*/true, persistent);
    else {
        a = w->second;
        if (!_matches(a, shape_per_beam, dtype, persistent))
            throw runtime_error(what + " with " + _attrs_str(shape_per_beam, dtype, persistent) + ", since " + a.class_name
                                + " has attached it with " + _attrs_str(a.shape_per_beam, a.dtype, a.persistent));
        a.class_name = class_name;
        g.waiting.erase(w);
    }

    g.created[name] = a;
    return a;
}


PipelineArray<void> PipelineContext::_attach_global(const string &class_name, const string &name, const optional<vector<long>> &shape_per_beam,
                                                    Dtype dtype, bool persistent)
{
    GlobalMaps &g = _globals.back();
    const string what = class_name + ".attach_global()";

    if (persistent && (!shape_per_beam || dtype.is_empty()))
        throw runtime_error(what + ": global '" + name + "': with persistent=True, the shape and the dtype can't be omitted");

    auto c = g.created.find(name);
    auto w = g.waiting.find(name);
    const bool created = (c != g.created.end());

    if (created || (w != g.waiting.end())) {
        const PipelineArray<void> &a = created ? c->second : w->second;
        if (!_matches(a, shape_per_beam, dtype, persistent))
            throw runtime_error(what + ": expected global '" + name + "' with " + _attrs_str(shape_per_beam, dtype, persistent) + ", but "
                                + a.class_name + " has " + (created ? "created" : "attached") + " it with "
                                + _attrs_str(a.shape_per_beam, a.dtype, a.persistent));
        return a;
    }

    if (!persistent)
        return _find_global(what, name);     // throws an exception, since nobody has created it

    PipelineArray<void> a = _new_array(class_name, name, *shape_per_beam, dtype, /*is_global=*/true, persistent);
    g.waiting[name] = a;
    return a;
}


void PipelineContext::_check_none_waiting(const string &caller) const
{
    for (const auto &p: _globals.back().waiting)
        throw runtime_error(caller + ": nobody has created global '" + p.first + "', which " + p.second.class_name
                            + " has attached with persistent=True (the creator must be a transform of the same pipeline)");
}


bool PipelineContext::has_global(const string &name) const
{
    return _globals.back().created.count(name) > 0;
}


const PipelineArray<void> &PipelineContext::_find_global(const string &caller, const string &name) const
{
    const map<string, PipelineArray<void>> &m = _globals.back().created;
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

    const int dev = _current_device();
    if (dev != cuda_device_id) {
        stringstream ss;
        ss << "PipelineContext.allocate(): the current CUDA device is " << dev << ", but the context was constructed on"
           << " device " << cuda_device_id << " (in python, call allocate() inside 'with cupy.cuda.Device("
           << cuda_device_id << "):')";
        throw runtime_error(ss.str());
    }

    _scratch_mem = Array<char> ({_num_slots * _scratch_nbytes}, af_gpu);
    _persistent_mem = Array<char> ({_nbatches * _persistent_nbytes}, af_gpu | af_zero);
    _global_mem = Array<char> ({_num_slots * _global_nbytes}, af_gpu);

    // Each event is used once, by the next launch for the same batch.
    _launch_events = make_unique<CudaEventRingbuf> ("PipelineContext", /*nconsumers=*/1, /*max_size=*/_nbatches);

    // Without this line, the first launch could run too early, if it is on another stream:
    //
    //   - before the memset of the 'af_zero' flag. This is asynchronous on the default stream, for which a stream created
    //     with cudaStreamNonBlocking doesn't wait.
    //   - before the tables that a transform has uploaded in its initialize_checked() are on the GPU. For example, cupy.asarray()
    //     returns before its copy has finished. The copy can be on any stream, so we wait for the whole device.
    CUDA_CALL(cudaDeviceSynchronize());
    _allocated = true;
}


Array<void> PipelineContext::_view(const PipelineArray<void> &a) const
{
    if (a.context_id == 0)
        throw runtime_error("PipelineContext: got a PipelineArray that was never created (it should be assigned"
                            " in the transform's initialize_checked())");

    const string what = "PipelineContext: array '" + a.array_name + "' of " + a.class_name;
    if (a.context_id != _context_id)
        throw runtime_error(what + " was declared in another PipelineContext");
    if (!_allocated)
        throw runtime_error(what + " has no memory yet, call PipelineContext.allocate() first");
    if (a.persistent && !_in_launch && (_nbatches % _num_slots))
        throw runtime_error(what + " is persistent, and can only be used during a launch, since nbatches=" + to_string(_nbatches)
                            + " is not a multiple of num_active_batches=" + to_string(_num_slots) + ". (So the next launch for the same batch can"
                            " be on another stream, and overwrite the array while it is being read)");

    const Array<char> &mem = a.persistent ? _persistent_mem : (a.is_global ? _global_mem : _scratch_mem);
    const long offset = a.offset + (a.persistent ? (_curr_batch * _persistent_nbytes) : (_curr_slot * (a.is_global ? _global_nbytes : _scratch_nbytes)));

    vector<long> shape = { _nbeams };
    shape.insert(shape.end(), a.shape_per_beam.begin(), a.shape_per_beam.end());

    // An array of size zero must have null pointers.
    Array<void> ret;
    _array_init_dchecked(ret, a.dtype, shape.size(), shape.data(), nullptr, af_gpu, /*allocate=*/false);
    if (ret.size > 0) {
        xassert_le(offset + ret.nbytes(), mem.size);
        ret.data = mem.data + offset;
        ret.base = mem.base;
    }
    return ret;
}


void PipelineContext::_check_beam_ids(const string &caller) const
{
    if (beam_ids.empty())
        return;

    for (long b = 0; b < _nbatches; b++) {
        const vector<long> &known = _batch_beam_ids.at(b);
        if (known.empty())
            continue;
        if ((b == ibatch) && (beam_ids != known))
            throw runtime_error(caller + ": expected ctx.beam_ids=" + tuple_str(known) + " as in the last launch for ctx.ibatch=" + to_string(b)
                                + ", got " + tuple_str(beam_ids) + ". The persistent arrays of a batch belong to its beams");
        if ((b != ibatch) && (find_first_of(beam_ids.begin(), beam_ids.end(), known.begin(), known.end()) != beam_ids.end()))
            throw runtime_error(caller + ": ctx.beam_ids=" + tuple_str(beam_ids) + " for ctx.ibatch=" + to_string(ibatch) + " has a beam of"
                                + " ctx.ibatch=" + to_string(b) + ", which has beam_ids=" + tuple_str(known) + ". Every batch must have its own beams");
    }
}


void PipelineContext::_begin_launch(const PipelineTransform &t, cudaStream_t stream)
{
    if (&t != _chain) {
        if (!_in_launch && (_nbatches > 1))
            throw runtime_error(t.class_name + ".launch(): this transform is an element of a chain, and was launched alone. This is only possible"
                                " if there is one batch of beams, got nbatches=" + to_string(_nbatches));
        return;
    }

    const string caller = t.class_name + ".launch()";

    if (_in_launch)
        throw runtime_error(caller + ": an earlier launch has thrown an exception, and may have changed a part of the persistent arrays."
                            " So this PipelineContext can't be used any more (make a new pipeline and a new context)");

    const long expected_ichunk = _nlaunches / _nbatches;
    const long expected_ibatch = _nlaunches % _nbatches;

    if ((ichunk != expected_ichunk) || (ibatch != expected_ibatch)) {
        stringstream ss;
        ss << caller << ": expected (ctx.ichunk, ctx.ibatch) = (" << expected_ichunk << ", " << expected_ibatch << "), got (" << ichunk << ", "
           << ibatch << "). The code that launches the chain must set both, and launch each batch once, in order (nbatches=" << _nbatches << ")";
        throw runtime_error(ss.str());
    }

    _check_beam_ids(caller);

    // The last check, since it remembers the stream.
    check_launch_stream(stream, _nlaunches, _stream_ids, cuda_device_id, caller);

    if (!beam_ids.empty())
        _batch_beam_ids.at(ibatch) = beam_ids;

    _in_launch = true;
    _curr_slot = _nlaunches % _num_slots;
    _curr_batch = ibatch;
    _launch_events->wait(stream, _nlaunches - _nbatches);
}


void PipelineContext::_end_launch(const PipelineTransform &t, cudaStream_t stream)
{
    if (&t != _chain)
        return;
    _launch_events->record(stream, _nlaunches);
    _in_launch = false;
    _nlaunches++;
}


void PipelineContext::poison_for_test(cudaStream_t stream)
{
    if (!_allocated)
        throw runtime_error("PipelineContext.poison_for_test(): call allocate() first");

    const long slot = _nlaunches % _num_slots;
    if (_scratch_nbytes > 0)
        CUDA_CALL(cudaMemsetAsync(_scratch_mem.data + slot * _scratch_nbytes, 0xff, _scratch_nbytes, stream));
    if (_global_nbytes > 0)
        CUDA_CALL(cudaMemsetAsync(_global_mem.data + slot * _global_nbytes, 0xff, _global_nbytes, stream));
}


}}  // namespace pirate::vibe_coded
