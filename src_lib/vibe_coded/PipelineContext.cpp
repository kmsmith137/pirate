#include "../../include/pirate/vibe_coded/PipelineContext.hpp"
#include "../../include/pirate/vibe_coded/PipelineTransform.hpp"
#include "../../include/pirate/BumpAllocator.hpp"
#include "../../include/pirate/CudaEventRingbuf.hpp"
#include "../../include/pirate/DedispersionPlan.hpp"
#include "../../include/pirate/constants.hpp"
#include "../../include/pirate/inlines.hpp"   // align_up(), xdiv()
#include "../../include/pirate/utils.hpp"     // check_gpu_array(), check_launch_stream()

#include <atomic>
#include <set>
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


// For the constructor.
static void _check_beam_ids(const vector<long> &beam_ids, long beams_per_gpu)
{
    if (long(beam_ids.size()) != beams_per_gpu)
        throw runtime_error("PipelineContext: expected one beam id for each of the beams_per_gpu=" + to_string(beams_per_gpu)
                            + " beams of the dedispersion plan, got " + to_string(beam_ids.size()) + " beam ids");

    set<long> known;
    for (long id: beam_ids) {
        if ((id < 0) || (id >= (1L << 32)))
            throw runtime_error("PipelineContext: expected beam ids in [0, 2^32), got " + to_string(id));
        if (!known.insert(id).second)
            throw runtime_error("PipelineContext: expected different beam ids, but " + to_string(id) + " comes twice");
    }
}


PipelineContext::PipelineContext(PipelineTransform &chain, const shared_ptr<DedispersionPlan> &plan,
                                 const vector<long> &beam_ids_per_gpu_, long initial_t0_) :
    cuda_device_id(_current_device()),
    beam_ids_per_gpu(beam_ids_per_gpu_),
    initial_t0(initial_t0_),
    _context_id(_new_context_id()),
    // (Without a plan, initialize() throws an exception.)
    _nbeams(plan ? plan->config.beams_per_batch : 0),
    _nbatches(plan ? xdiv(plan->config.beams_per_gpu, plan->config.beams_per_batch) : 0),
    _num_slots(plan ? plan->config.num_active_batches : 0),
    _nt_unpadded(chain.nt_unpadded),
    _nt_padded(chain.nt_padded),
    _stream_ids(_num_slots),
    _globals(1)
{
    if (plan) {
        _check_beam_ids(beam_ids_per_gpu, plan->config.beams_per_gpu);

        // (If there is more than one frequency zone, then initialize() throws an exception.)
        _nfreq = plan->config.zone_nfreq.at(0);
        _nfreq_coarse = plan->config.zone_nfreq_coarse.at(0);
        _ntrees = plan->ntrees;
        _input_nbytes = _intensity_nbytes() + align_up(_nbeams * _nfreq_coarse * (_nt_padded/32) * long(sizeof(uint)), nalign);
    }
    if (initial_t0 < 0)
        throw runtime_error("PipelineContext: expected initial_t0 >= 0, got " + to_string(initial_t0));

    _declaring = true;
    chain.initialize(plan, *this);
    _declaring = false;

    _check_none_waiting("PipelineContext");

    resource_tracker.add_gmem_footprint("pipeline_input", _num_slots * _input_nbytes, /*align=*/true);
    resource_tracker.add_gmem_footprint("pipeline_scratch", _num_slots * _scratch_nbytes, /*align=*/true);
    resource_tracker.add_gmem_footprint("pipeline_persistent", _nbatches * _persistent_nbytes, /*align=*/true);
    resource_tracker.add_gmem_footprint("pipeline_global", _num_slots * _global_nbytes, /*align=*/true);
}


PipelineContext::~PipelineContext()
{
    // The destructor can run in any thread, for example when python cleans up. So the current device can be another one.
    // (No CUDA_CALL, since a destructor must not throw.)
    CudaSetDevice set_device(cuda_device_id);
    if (_allocate_called)
        cudaDeviceSynchronize();
}


void PipelineContext::_check_declaring(const string &what) const
{
    if (!_declaring)
        throw runtime_error(what + ": transforms are only initialized, and arrays declared, while the constructor of PipelineContext runs"
                            " (it calls PipelineTransform::initialize())");
}


void PipelineContext::push_scope(const PipelineArray<float> &intensity)
{
    const string caller = "PipelineContext.push_scope()";
    if (!_declaring && !_in_batch)
        throw runtime_error(caller + ": this is for the initialize_inner() and the launch_inner() of a transform that runs other transforms");

    const vector<long> &shape = intensity.shape_per_beam;
    if (intensity.context_id != _context_id)
        throw runtime_error(caller + ": the array was not created in this PipelineContext");
    if ((shape.size() != 2) || (shape[0] <= 0) || (shape[1] != _nt_padded))
        throw runtime_error(caller + ": expected an intensity with shape_per_beam = (number of channels, nt_padded=" + to_string(_nt_padded) + "), got array '"
                            + intensity.array_name + "' of " + intensity.class_name + " with shape_per_beam=" + tuple_str(shape));

    _intensities.push_back(intensity);
    if (_declaring)
        _globals.push_back({});
}


void PipelineContext::pop_scope()
{
    if (_intensities.empty())
        throw runtime_error("PipelineContext.pop_scope(): there was no push_scope()");
    if (_declaring) {
        _check_none_waiting("PipelineContext.pop_scope()");
        _globals.pop_back();
    }
    _intensities.pop_back();
}


void PipelineContext::_check_no_scope(const string &caller) const
{
    if (!_intensities.empty())
        throw runtime_error(caller + ": this is for the driver, and can't be used between push_scope() and pop_scope(), i.e. by the transforms inside an"
                            " RfiMaskPipeline. A transform gets a global from attach_global(), in its initialize_inner()");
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


void PipelineContext::_check_array_name(const string &caller, const string &name)
{
    if ((name == "intensity") || (name == "rfi_mask"))
        throw runtime_error(caller + ": '" + name + "' is not an array that a transform creates, or that can be attached: use ctx." + name);
}


const PipelineArray<void> &PipelineContext::_find_global(const string &caller, const string &name) const
{
    _check_array_name(caller, name);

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


void PipelineContext::allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator)
{
    if (_allocate_called)
        throw runtime_error(string("PipelineContext.allocate(): called twice") + (_allocated ? "" : ". The first call has thrown an exception, so this PipelineContext"
                            " can't be used any more (make a new pipeline and a new context)"));

    const int dev = _current_device();
    if (dev != cuda_device_id) {
        stringstream ss;
        ss << "PipelineContext.allocate(): the current CUDA device is " << dev << ", but the context was constructed on"
           << " device " << cuda_device_id << " (in python, call allocate() inside 'with cupy.cuda.Device("
           << cuda_device_id << "):')";
        throw runtime_error(ss.str());
    }

    if (!(gpu_allocator.aflags & af_gpu) || !(gpu_allocator.aflags & af_zero))
        throw runtime_error("PipelineContext.allocate(): expected a gpu_allocator with flags 'af_gpu | af_zero', got " + aflag_str(gpu_allocator.aflags));
    if (!(host_allocator.aflags & af_rhost) || !(host_allocator.aflags & af_zero))
        throw runtime_error("PipelineContext.allocate(): expected a host_allocator with flags 'af_rhost | af_zero', got " + aflag_str(host_allocator.aflags));

    _allocate_called = true;

    // Keep in sync with the end of the constructor, which puts these sizes in 'resource_tracker'.
    _input_mem = gpu_allocator.allocate_array<char> ({_num_slots * _input_nbytes});
    _scratch_mem = gpu_allocator.allocate_array<char> ({_num_slots * _scratch_nbytes});
    _persistent_mem = gpu_allocator.allocate_array<char> ({_nbatches * _persistent_nbytes});     // must be zeroed
    _global_mem = gpu_allocator.allocate_array<char> ({_num_slots * _global_nbytes});

    // Throws an exception if the pool is on another device. (The input is never empty.)
    check_gpu_array(_input_mem, {_num_slots * _input_nbytes}, "the memory of gpu_allocator", "PipelineContext.allocate()");

    for (PipelineTransform *t: _transforms)
        t->allocate(gpu_allocator, host_allocator);
    _transforms.clear();

    // Each event is used once, by the next batch with the same beams.
    _batch_events = make_unique<CudaEventRingbuf> ("PipelineContext", /*nconsumers=*/1, /*max_size=*/_nbatches);

    // Without this line, the first batch could run too early, if it is on another stream:
    //
    //   - before the memsets of the GPU allocator. This is asynchronous on the default stream, for which a stream created
    //     with cudaStreamNonBlocking doesn't wait.
    //   - before the tables that a transform has uploaded in its initialize_inner() are on the GPU. For example, cupy.asarray()
    //     returns before its copy has finished. The copy can be on any stream, so we wait for the whole device.
    CUDA_CALL(cudaDeviceSynchronize());
    _allocated = true;
}


long PipelineContext::_intensity_nbytes() const
{
    return align_up(_nbeams * _nfreq * _nt_padded * long(sizeof(float)), nalign);
}


// A view of 'mem', at 'offset' (in bytes).
static Array<void> _make_view(const Array<char> &mem, long offset, Dtype dtype, const vector<long> &shape)
{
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


void PipelineContext::_check_in_batch(const string &what) const
{
    if (!_allocated)
        throw runtime_error(what + " has no memory yet, call PipelineContext.allocate() first");
    if (!_in_batch)
        throw runtime_error(what + ": the arrays can only be used inside a batch, i.e. between begin_batch() and end_batch() of the PipelineContext"
                            " (in python, inside 'with ctx.batch(...)')");
}


Array<float> PipelineContext::intensity() const
{
    if (!_intensities.empty())
        return (*this)[_intensities.back()];

    _check_in_batch("PipelineContext.intensity");
    return _make_view(_input_mem, _slot() * _input_nbytes, Dtype::native<float>(), {_nbeams, _nfreq, _nt_padded}).cast<float> ("PipelineContext.intensity");
}


Array<uint> PipelineContext::rfi_mask() const
{
    _check_in_batch("PipelineContext.rfi_mask");
    return _make_view(_input_mem, _slot() * _input_nbytes + _intensity_nbytes(), Dtype::native<uint>(), {_nbeams, _nfreq_coarse, _nt_padded/32})
        .cast<uint> ("PipelineContext.rfi_mask");
}


Array<void> PipelineContext::_view(const PipelineArray<void> &a) const
{
    if (a.context_id == 0)
        throw runtime_error("PipelineContext: got a PipelineArray that was never created (it should be assigned"
                            " in the transform's initialize_inner())");

    const string what = "PipelineContext: array '" + a.array_name + "' of " + a.class_name;
    if (a.context_id != _context_id)
        throw runtime_error(what + " was declared in another PipelineContext");
    _check_in_batch(what);

    const Array<char> &mem = a.persistent ? _persistent_mem : (a.is_global ? _global_mem : _scratch_mem);
    const long offset = a.offset + (a.persistent ? (ibatch * _persistent_nbytes) : (_slot() * (a.is_global ? _global_nbytes : _scratch_nbytes)));

    vector<long> shape = { _nbeams };
    shape.insert(shape.end(), a.shape_per_beam.begin(), a.shape_per_beam.end());
    return _make_view(mem, offset, a.dtype, shape);
}


void PipelineContext::_check_usable(const string &caller) const
{
    if (!_allocated)
        throw runtime_error(caller + ": the PipelineContext has no memory yet, call PipelineContext.allocate() first");
    if (_broken)
        throw runtime_error(caller + ": an earlier launch has thrown an exception, and may have changed a part of the persistent arrays."
                            " So this PipelineContext can't be used any more (make a new pipeline and a new context)");
}


void PipelineContext::begin_batch(long ichunk_, long ibatch_, cudaStream_t stream)
{
    const string caller = "PipelineContext.begin_batch()";
    _check_usable(caller);

    const int dev = _current_device();
    if (dev != cuda_device_id)
        throw runtime_error(caller + ": the current CUDA device is " + to_string(dev) + ", but the context is on device " + to_string(cuda_device_id));

    if (_in_batch)
        throw runtime_error(caller + ": the last batch, (ichunk, ibatch) = (" + to_string(ichunk) + ", " + to_string(ibatch) + "), was not ended. Either"
                            " end_batch() is missing, or there was an exception inside the batch. In the second case, this PipelineContext can't be used any more"
                            " (make a new pipeline and a new context)");

    const long n = _nbegun;
    if ((ichunk_ != n / _nbatches) || (ibatch_ != n % _nbatches)) {
        stringstream ss;
        ss << caller << ": expected (ichunk, ibatch) = (" << (n / _nbatches) << ", " << (n % _nbatches) << "), got (" << ichunk_ << ", "
           << ibatch_ << "). Every batch comes once, in order (nbatches=" << _nbatches << ")";
        throw runtime_error(ss.str());
    }

    // The last check, since it remembers the stream.
    check_launch_stream(stream, n, _stream_ids, cuda_device_id, caller);

    ichunk = ichunk_;
    ibatch = ibatch_;
    t0 = initial_t0 + ichunk * _nt_unpadded;
    beam_ids.assign(beam_ids_per_gpu.begin() + ibatch * _nbeams, beam_ids_per_gpu.begin() + (ibatch+1) * _nbeams);

    _in_batch = true;
    _stream = stream;
    _nbegun++;
    _batch_events->wait(stream, n - _nbatches);
}


void PipelineContext::end_batch()
{
    const string caller = "PipelineContext.end_batch()";
    _check_usable(caller);
    if (!_in_batch)
        throw runtime_error(caller + ": there is no batch in progress, call begin_batch() first");
    if (!_intensities.empty())
        throw runtime_error(caller + ": there was a push_scope() without pop_scope() in this batch");

    _batch_events->record(_stream, _nbegun - 1);
    _in_batch = false;
}


void PipelineContext::_check_launch(const string &caller, cudaStream_t stream) const
{
    _check_usable(caller);
    if (!_in_batch)
        throw runtime_error(caller + ": there is no batch in progress. Launch it between begin_batch() and end_batch() of the PipelineContext"
                            " (in python, inside 'with ctx.batch(...)')");

    if (stream == _stream)
        return;

    // The same stream can have different handles: for example, NULL and CUDA_STREAM_LEGACY are both the default stream.
    unsigned long long stream_id = 0;
    CUDA_CALL(cudaStreamGetId(stream, &stream_id));
    if (stream_id != _stream_ids.at(_slot()))
        throw runtime_error(caller + ": this is not the cuda stream of the batch, i.e. the one in begin_batch() (in python: another stream than the one"
                            " of 'with ctx.batch(...)' is current)");
}


void PipelineContext::poison_for_test()
{
    _check_usable("PipelineContext.poison_for_test()");
    if (!_in_batch)
        throw runtime_error("PipelineContext.poison_for_test(): there is no batch in progress");

    const long slot = _slot();
    CUDA_CALL(cudaMemsetAsync(_input_mem.data + slot * _input_nbytes, 0xff, _input_nbytes, _stream));
    if (_scratch_nbytes > 0)
        CUDA_CALL(cudaMemsetAsync(_scratch_mem.data + slot * _scratch_nbytes, 0xff, _scratch_nbytes, _stream));
    if (_global_nbytes > 0)
        CUDA_CALL(cudaMemsetAsync(_global_mem.data + slot * _global_nbytes, 0xff, _global_nbytes, _stream));
}


}}  // namespace pirate::vibe_coded
