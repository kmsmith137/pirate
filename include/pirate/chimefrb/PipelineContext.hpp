#ifndef _PIRATE_CHIMEFRB_PIPELINE_CONTEXT_HPP
#define _PIRATE_CHIMEFRB_PIPELINE_CONTEXT_HPP

#include <map>
#include <string>
#include <vector>
#include <memory>
#include <optional>
#include <type_traits>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

namespace pirate {

struct DedispersionPlan;     // defined in DedispersionPlan.hpp

namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif

struct PipelineTransform;   // defined in PipelineTransform.hpp


// PipelineArray: the description of one array in a PipelineContext. It holds no memory: the array
// itself is ctx[a], and has shape (nbeams, *shape_per_beam).
//
// A transform gets its PipelineArrays from PipelineTransform::create_array() and attach_global(), which it
// calls in initialize_checked(), and keeps them as members.
//
// If T=void, the datatype is only known at runtime (as in ksgpu::Array).

template<typename T>
struct PipelineArray
{
    bool is_global = false;        // see PipelineContext below
    bool persistent = false;       // same
    ksgpu::Dtype dtype;            // redundant unless T=void
    std::vector<long> shape_per_beam;
    long offset = 0;               // in bytes, in the context's memory block for this kind of array
    std::string array_name;
    std::string class_name;        // the transform that created the array (or attached it, if the creator is not known yet)
    long context_id = 0;           // the PipelineContext that the array belongs to. 0 = none: the array was never created

    PipelineArray() = default;

    // Conversion from PipelineArray<float> to PipelineArray<void>, or the reverse, which throws an
    // exception if the array is not float32.
    template<typename U>
    PipelineArray(const PipelineArray<U> &a) :
        is_global(a.is_global), persistent(a.persistent), dtype(a.dtype), shape_per_beam(a.shape_per_beam), offset(a.offset),
        array_name(a.array_name), class_name(a.class_name), context_id(a.context_id)
    {
        static_assert(std::is_void_v<T> || std::is_void_v<U>);
        if constexpr (!std::is_void_v<T>)
            ksgpu::_check_dtype<T>(dtype, "PipelineArray");
    }
};


// PipelineContext: owns the GPU arrays of a chain of transforms, except the intensity and the RFI mask
// (which are arguments of PipelineTransform::launch()). Every array has a beam axis, and two independent
// properties, which the transform that creates it chooses (PipelineTransform::create_array()):
//
//   is_global    If false, then the array is private: only the transform that creates it can use it. If true,
//                then other transforms can attach it by its name (PipelineTransform::attach_global()), and the code
//                that launches the chain can read it.
//
//   persistent   If false, then the contents are undefined at the start of a launch. If true, then the array is
//                zero before the first launch, and keeps its contents from one launch to the next.
//
// A transform has no state of its own: what it remembers of earlier chunks is in persistent arrays. (PipelineTransform.hpp has the
// two exceptions.)
//
// The four combinations:
//
//   private, not persistent   "Scratch": workspace. The transforms of a chain run one after another, and share this memory.
//
//   private, persistent       "Pstate", for "persistent state".
//
//   global, not persistent    How a transform passes an array to later transforms. Its creator writes all of it in every
//                             launch, and nobody else modifies it.
//
//   global, persistent        For feedback from a late step of the chain to an early step of the next chunk. Any transform can
//                             attach it, before or after its creator, and read and write it. A reader sees what
//                             was written last: if the writer is a later transform, then that was in the previous launch.
//
// The chain is launched once per chunk. A "chunk" is the pipeline's unit of time: nt_unpadded new samples, which is
// time_samples_per_chunk of the dedispersion file. The arrays also have the postpadding, which is not a part of the
// chunk (see PipelineTransform.hpp).
//
// How to use it:
//
//   Pipeline chain(...);            // or any other PipelineTransform
//   PipelineContext ctx(chain, plan);     // initializes all transforms, in order: PipelineTransform::initialize(plan)
//   ctx.allocate();
//
//   for (...) {                     // chunks of data, in time order
//       ctx.beam_ids = ...;
//       ctx.t0 = ...;
//       ctx.ichunk = ...;           // 0, 1, 2, ...
//       chain.launch(intensity, rfi_mask, ctx, stream);
//       Array<float> a = ctx.get_global<float> ("name");    // valid on 'stream', until the next launch
//   }
//
// Rules for the launches. If one is broken, then launch() throws an exception:
//
//   - They are in time order, and no chunk is skipped or repeated.
//
//   - They are all on the same cuda stream.
//
//   - The beams don't change. (This is checked if 'beam_ids' is known.)
//
//   - A transform can only be used in one context, and a context for one stream of chunks: to start again
//     from "no history", make a new chain and a new context.
//
// If launch() refuses a launch, since its arguments or the members of the context are wrong, then nothing has
// happened, and the caller can correct the mistake and launch again. But after an exception in the computation (i.e. in
// PipelineTransform::launch_checked()), the context can't be used any more.
//
// One thread at a time may use the context.

struct PipelineContext
{
    // Calls chain.initialize(plan), which declares the arrays. The context's own memory is not allocated yet. The context doesn't keep a
    // reference to the chain, only its address, to recognize it. Throws an exception if chain.initialize() does, or if a transform
    // attaches a persistent global, and nobody creates it.
    PipelineContext(PipelineTransform &chain, const std::shared_ptr<DedispersionPlan> &plan);

    // Waits for everything that is queued on the device, before the memory is freed.
    ~PipelineContext();

    // Noncopyable: transforms declare their arrays in one particular context.
    PipelineContext(const PipelineContext &) = delete;
    PipelineContext &operator=(const PipelineContext &) = delete;

    const int cuda_device_id;      // the CUDA device that was current when the context was constructed. The chain runs there

    // Allocates the GPU memory, and zeroes the persistent arrays. To be called once, with 'cuda_device_id'
    // as the current device. Waits for everything that is queued on the device, including what the transforms have
    // uploaded in their initialization. So the first launch can be on any stream.
    void allocate();
    bool is_allocated() const { return _allocated; }

    // The array that 'a' describes, as a view of the context's memory. Its shape is (nbeams, *a.shape_per_beam), and it is
    // contiguous. Throws an exception if 'a' belongs to another context, or before allocate().
    template<typename T>
    ksgpu::Array<T> operator[](const PipelineArray<T> &a) const
    { return _view(a).template cast<T> ("PipelineContext::operator[]"); }

    // For the code that launches the chain: the globals by name. A global that is created inside an
    // RfiMaskPipeline (more generally, between push_globals() and pop_globals()) is not visible, unless its
    // creator exports it (PipelineTransform::create_array()).
    template<typename T>
    ksgpu::Array<T> get_global(const std::string &name) const
    { return (*this)[PipelineArray<T>(_find_global("PipelineContext.get_global()", name))]; }

    bool has_global(const std::string &name) const;

    // What the transforms are told about the chunk, besides the data. Set by the caller before each launch. The first two can
    // be unknown. But 'ichunk' must always be right.
    long t0 = -1;                  // absolute index (counted from FPGA count 0) of time sample intensity[:,:,0]. -1 = unknown
    std::vector<long> beam_ids;    // length nbeams. Empty = unknown
    long ichunk = 0;               // number of the chunk, counted from the start of the stream: 0, 1, 2, ...

    // The rest is for initialize_checked() of a transform that runs other transforms, such as Pipeline and
    // RfiMaskPipeline in python.
    //
    // The next scratch array starts at 'scratch_pos' (in bytes, a multiple of 128). The elements of a
    // container run one after another, so they can use the same memory: the container saves the value
    // before the first element is initialized, and sets it again before each of the others.
    //
    // Between push_globals() and pop_globals(), transforms have globals of their own. They can't see
    // those that were created before, and what they create can't be seen afterwards (unless it is exported).
    long scratch_pos = 0;
    void push_globals();
    void pop_globals();

    // Size of the memory blocks. The constructor has computed them, so they can be used before allocate().
    long scratch_nbytes() const { return _scratch_nbytes; }          // private, not persistent
    long persistent_nbytes() const { return _persistent_nbytes; }    // persistent, both private and global
    long global_nbytes() const { return _global_nbytes; }            // global, not persistent

    // For tests: fills all arrays that aren't persistent with bytes 0xff, i.e. NaN for floating-point arrays, to detect a
    // transform that reads what it hasn't written. Asynchronous on 'stream'.
    void poison_for_test(cudaStream_t stream);

private:
    friend struct PipelineTransform;    // it calls the private methods below

    const long _context_id;        // a different positive number for each context
    const PipelineTransform *const _chain;      // the constructor's argument. Only compared, never dereferenced: it may not exist any more
    const long _nbeams;            // length of the beam axis of all arrays: beams_per_batch of the plan
    bool _declaring = false;       // true while the constructor calls PipelineTransform::initialize()
    bool _allocated = false;

    // State of the launches.
    long _nlaunches = 0;           // launches of the chain so far
    bool _in_launch = false;       // true during a launch of the chain. Stays true if the computation throws an exception
    std::vector<long> _last_beam_ids;                // the last 'beam_ids' that were not empty
    std::vector<unsigned long long> _stream_ids;     // see check_launch_stream() in utils.hpp

    long _scratch_nbytes = 0;      // the largest end of any scratch array
    long _persistent_nbytes = 0;   // the end of the last array (same for the next one)
    long _global_nbytes = 0;
    ksgpu::Array<char> _scratch_mem;
    ksgpu::Array<char> _persistent_mem;
    ksgpu::Array<char> _global_mem;

    // The globals of one pipeline. A global in 'waiting' is persistent, and was attached by a transform that comes
    // before its creator. It moves to 'created' when the creator declares it.
    struct GlobalMaps {
        std::map<std::string, PipelineArray<void>> created;
        std::map<std::string, PipelineArray<void>> waiting;
    };

    // A stack, see push_globals(). The last element is in use, and the first is the outermost pipeline's.
    std::vector<GlobalMaps> _globals;

    // Assigns memory to a new array.
    PipelineArray<void> _new_array(const std::string &class_name, const std::string &name, const std::vector<long> &shape_per_beam,
                                   ksgpu::Dtype dtype, bool is_global, bool persistent);

    // Creates a global: with new memory, or that of a transform that waits for it. If 'do_export', then it belongs
    // to the outermost pipeline. 'class_name' is for messages.
    PipelineArray<void> _create_global(const std::string &class_name, const std::string &name, const std::vector<long> &shape_per_beam,
                                       ksgpu::Dtype dtype, bool persistent, bool do_export);

    // See PipelineTransform::attach_global().
    PipelineArray<void> _attach_global(const std::string &class_name, const std::string &name,
                                       const std::optional<std::vector<long>> &shape_per_beam, ksgpu::Dtype dtype, bool persistent);

    // Throws an exception if nobody has created such a global. The message starts with 'caller'.
    const PipelineArray<void> &_find_global(const std::string &caller, const std::string &name) const;

    // Throws an exception if the innermost pipeline has globals that are still waiting for their creator.
    void _check_none_waiting(const std::string &caller) const;

    // Called by every PipelineTransform, before and after its computation. They do nothing if 't' is not the chain itself, but one
    // of its elements. _begin_launch() throws an exception if a rule for the launches is broken, and then the context
    // is unchanged. After an exception in the computation, _end_launch() is not called.
    void _begin_launch(const PipelineTransform &t, cudaStream_t stream);
    void _end_launch(const PipelineTransform &t);

    ksgpu::Array<void> _view(const PipelineArray<void> &a) const;

    void _check_declaring(const std::string &what) const;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_PIPELINE_CONTEXT_HPP
