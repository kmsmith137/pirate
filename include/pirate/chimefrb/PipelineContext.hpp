#ifndef _PIRATE_CHIMEFRB_PIPELINE_CONTEXT_HPP
#define _PIRATE_CHIMEFRB_PIPELINE_CONTEXT_HPP

#include <map>
#include <string>
#include <vector>
#include <type_traits>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif

struct GpuTransform;   // defined in Transform.hpp


// The three kinds of arrays that a transform can declare (see PipelineContext below).
enum class PipelineArrayKind { unset, global, pstate, scratch };

extern const char *kind_to_string(PipelineArrayKind kind);    // "unset", "global", ...


// PipelineArray: the description of one array in a PipelineContext. It holds no memory: the array
// itself is ctx[a].
//
// A transform gets its PipelineArrays from GpuTransform::add_scratch(), add_pstate(), create_global()
// and attach_global(), which it calls in declare_arrays(), and keeps them as members.
//
// If T=void, the datatype is only known at runtime (as in ksgpu::Array).

template<typename T>
struct PipelineArray
{
    PipelineArrayKind kind = PipelineArrayKind::unset;
    ksgpu::Dtype dtype;            // redundant unless T=void
    std::vector<long> shape;
    long offset = 0;               // in bytes, in the context's memory block for this kind
    std::string array_name;
    std::string class_name;        // the transform that declared the array (for a global: its creator, if known)
    long context_id = 0;           // the PipelineContext that the array was declared in

    PipelineArray() = default;

    // Conversion from PipelineArray<float> to PipelineArray<void>, or the reverse, which throws an
    // exception if the array is not float32.
    template<typename U>
    PipelineArray(const PipelineArray<U> &a) :
        kind(a.kind), dtype(a.dtype), shape(a.shape), offset(a.offset), array_name(a.array_name),
        class_name(a.class_name), context_id(a.context_id)
    {
        static_assert(std::is_void_v<T> || std::is_void_v<U>);
        if constexpr (!std::is_void_v<T>)
            ksgpu::_check_dtype<T>(dtype, "PipelineArray");
    }
};


// PipelineContext: owns the GPU arrays of a chain of transforms, except the intensity and the RFI mask
// (which are arguments of GpuTransform::launch()). There are three kinds:
//
//   scratch   Workspace. Private to the transform that declares it. Contains garbage at the start of a
//             launch, since the transforms of a chain share the memory.
//
//   pstate    "Persistent state". Private to the transform that declares it. Zero before the first
//             launch, and kept from one launch to the next.
//
//   global    An array with a name, which one transform creates, and later transforms (and the code
//             that launches the chain) can read. Undefined at the start of a launch. Its creator writes
//             all of it in every launch, and nobody else modifies it.
//
// A global can also be read by a transform that comes BEFORE its creator, if it asks for the values of the
// previous launch (GpuTransform::attach_global() with previous_launch=true). This is for feedback from a late
// step of the chain to an early step of the next block. Such a global is in the memory of the pstate arrays
// (its 'kind' is pstate), so it is zero in the first launch, and keeps its values until its creator runs.
//
// How to use it:
//
//   Pipeline chain(...);            // or any other GpuTransform
//   PipelineContext ctx(chain);     // calls declare_arrays() of all transforms, in order
//   ctx.allocate();
//
//   for (...) {                     // blocks of data, in time order
//       ctx.beam_ids = ...;
//       ctx.t0 = ...;               // and is_prelude, iblock
//       chain.launch(intensity, rfi_mask, ctx, stream);
//       Array<float> a = ctx.get_global<float> ("name");    // valid on 'stream', until the next launch
//   }
//
// A transform can only be used in one context, and a context for one stream of blocks: to start again
// from "no history", make a new chain and a new context. Launches must be in time order, and one thread
// at a time may use the context. If a launch throws an exception, then the context can't be used again.

struct PipelineContext
{
    // Calls chain.declare_arrays(). Does not allocate GPU memory. The context doesn't keep a reference to
    // the chain.
    explicit PipelineContext(GpuTransform &chain);

    // Noncopyable: transforms declare their arrays in one particular context.
    PipelineContext(const PipelineContext &) = delete;
    PipelineContext &operator=(const PipelineContext &) = delete;

    const int cuda_device_id;      // same as GpuTransform::cuda_device_id of the chain

    // For the code that launches the chain, between the constructor and allocate(): creates a global that
    // this code writes itself, after each launch. This only makes sense if a transform reads the global with
    // previous_launch=true. The version with a 'dtype' argument is for a dtype that is only known at runtime.
    template<typename T>
    PipelineArray<T> create_global(const std::string &name, const std::vector<long> &shape)
    { return _create_drivers_global(name, ksgpu::Dtype::native<T>(), shape); }

    PipelineArray<void> create_global(const std::string &name, ksgpu::Dtype dtype, const std::vector<long> &shape)
    { return _create_drivers_global(name, dtype, shape); }

    // Allocates the GPU memory, and zeroes the pstate arrays. To be called once, with 'cuda_device_id'
    // as the current device. Synchronizes, so the first launch can be on any stream. Throws an exception if
    // a transform reads a global with previous_launch=true, and nobody has created it.
    void allocate();
    bool is_allocated() const { return _allocated; }

    // The array that 'a' describes, as a view of the context's memory. Throws an exception if 'a' was not
    // declared in this context, or before allocate().
    template<typename T>
    ksgpu::Array<T> operator[](const PipelineArray<T> &a) const
    {
        return _view(a.kind, a.dtype, a.shape, a.offset, a.array_name, a.class_name, a.context_id)
            .template cast<T> ("PipelineContext::operator[]");
    }

    // For the code that launches the chain: the globals by name. A global that is created inside an
    // RfiMaskPipeline (more generally, between push_globals() and pop_globals()) is not visible, unless its
    // creator exports it (GpuTransform::create_global()).
    template<typename T>
    ksgpu::Array<T> get_global(const std::string &name) const
    { return (*this)[PipelineArray<T>(_find_global("PipelineContext.get_global()", name))]; }

    bool has_global(const std::string &name) const;

    // What the transforms are told about the block, besides the data. Set by the caller before each launch.
    long t0 = -1;                  // absolute index (counted from FPGA count 0) of time sample intensity[:,:,0]. -1 = unknown
    std::vector<long> beam_ids;    // length nbeams. Empty = unknown

    // A prelude is data that a stream starts with only to let slow transforms settle, before the data that
    // are searched. In a prelude block, a transform that works on the chain's result (such as the SNR-map
    // weights) does nothing, and does not write its globals.
    bool is_prelude = false;
    long iblock = -1;              // blocks since the first one that is not prelude: 0, 1, 2, ... -1 = prelude, or unknown

    // The rest is for declare_arrays() of a transform that runs other transforms, such as Pipeline and
    // RfiMaskPipeline in python.
    //
    // The next scratch array starts at 'scratch_pos' (in bytes, a multiple of 128). The elements of a
    // container run one after another, so they can use the same memory: the container saves the value
    // before the first element is declared, and sets it again before each of the others.
    //
    // Between push_globals() and pop_globals(), transforms have globals of their own. They can't see
    // those that were created before, and what they create can't be seen afterwards (unless it is exported).
    long scratch_pos = 0;
    void push_globals();
    void pop_globals();

    // Size of the memory blocks. The constructor has computed them, so they can be used before allocate().
    long scratch_nbytes() const { return _scratch_nbytes; }
    long pstate_nbytes() const { return _pstate_nbytes; }
    long global_nbytes() const { return _global_nbytes; }

    // For tests: fills scratch and globals with bytes 0xff, i.e. NaN for floating-point arrays, to detect a
    // transform that reads what it hasn't written. Asynchronous on 'stream'.
    void poison_for_test(cudaStream_t stream);

private:
    friend struct GpuTransform;    // its declaring methods call the private methods below

    const long _context_id;        // a different positive number for each context
    bool _declaring = false;       // true while the constructor calls declare_arrays()
    bool _allocated = false;

    long _scratch_nbytes = 0;      // the largest end of any scratch array
    long _pstate_nbytes = 0;       // the end of the last array (same for globals)
    long _global_nbytes = 0;
    ksgpu::Array<char> _scratch_mem;
    ksgpu::Array<char> _pstate_mem;
    ksgpu::Array<char> _global_mem;

    // The globals of one pipeline. A global in 'waiting' was attached with previous_launch=true, by a transform
    // that comes before its creator. It moves to 'created' when the creator declares it.
    struct GlobalMaps {
        std::map<std::string, PipelineArray<void>> created;
        std::map<std::string, PipelineArray<void>> waiting;
    };

    // A stack, see push_globals(). The last element is in use, and the first is the outermost pipeline's.
    std::vector<GlobalMaps> _globals;

    // Assigns memory to a new array.
    PipelineArray<void> _new_array(PipelineArrayKind kind, const std::string &class_name, const std::string &name,
                                   ksgpu::Dtype dtype, const std::vector<long> &shape);

    // Creates a global: with new memory, or that of a reader that waits for it. If 'do_export', then it belongs
    // to the outermost pipeline. 'class_name' is for messages.
    PipelineArray<void> _create_global(const std::string &class_name, const std::string &name, ksgpu::Dtype dtype,
                                       const std::vector<long> &shape, bool do_export);

    PipelineArray<void> _create_drivers_global(const std::string &name, ksgpu::Dtype dtype, const std::vector<long> &shape);

    // attach_global() with previous_launch=true.
    PipelineArray<void> _attach_previous(const std::string &class_name, const std::string &name, ksgpu::Dtype dtype,
                                         const std::vector<long> &shape);

    // Throws an exception if there is no such global. The message starts with 'caller'.
    const PipelineArray<void> &_find_global(const std::string &caller, const std::string &name) const;

    // Throws an exception if the innermost pipeline has globals that are still waiting for their creator.
    void _check_none_waiting(const std::string &caller) const;

    ksgpu::Array<void> _view(PipelineArrayKind kind, ksgpu::Dtype dtype, const std::vector<long> &shape, long offset,
                             const std::string &name, const std::string &class_name, long context_id) const;

    void _check_declaring(const std::string &what) const;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_PIPELINE_CONTEXT_HPP
