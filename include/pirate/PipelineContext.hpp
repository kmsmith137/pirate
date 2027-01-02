#ifndef _PIRATE_PIPELINE_CONTEXT_HPP
#define _PIRATE_PIPELINE_CONTEXT_HPP

#include <map>
#include <string>
#include <vector>
#include <memory>
#include <optional>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "PipelineArray.hpp"
#include "ResourceTracker.hpp"

namespace pirate {

struct BumpAllocator;        // defined in BumpAllocator.hpp
struct CudaEventRingbuf;     // defined in CudaEventRingbuf.hpp
struct CudaStreamPool;       // defined in CudaStreamPool.hpp
struct DedispersionPlan;     // defined in DedispersionPlan.hpp

#if 0
}  // editor auto-indent
#endif

struct PipelineTransform;   // defined in PipelineTransform.hpp


// PipelineContext: owns the GPU arrays of a chain of transforms.
//
// Two of them always exist: the intensity and the RFI mask, ctx.intensity() and ctx.rfi_mask(). The driver (the code that runs the chain) fills them for each
// batch of beams, and every transform can modify them in place. PipelineTransform.hpp describes them.
//
// All others are created by the transforms. Every array has a beam axis, and two independent
// properties, which the transform that creates it chooses (PipelineTransform::create_array()):
//
//   is_global    If false, then the array is private: only the transform that creates it can use it. If true,
//                then other transforms can attach it by its name (PipelineTransform::attach_global()), and the
//                driver can read it. The transforms inside an RfiMaskPipeline can't create or attach globals, since
//                they work at another frequency resolution.
//
//   persistent   If false, then the contents are undefined at the start of a batch. If true, then the array is
//                zero before the first chunk, and keeps its contents from one chunk to the next.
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
//                             batch, and nobody else modifies it.
//
//   global, persistent        For feedback from a late step of the chain to an early step of the next chunk. Any transform can
//                             attach it, before or after its creator, and read and write it. A reader sees what
//                             was written last: if the writer is a later transform, then that was in the previous chunk.
//
// CHUNKS AND BATCHES. A "chunk" is the pipeline's unit of time: nt_unpadded new samples, which is time_samples_per_chunk of the
// dedispersion config. The arrays also have the postpadding, which is not a part of the chunk (see PipelineTransform.hpp).
//
// One chain processes all beams of a GPU, in batches. These numbers are from the dedispersion config:
//
//   B = beams_per_batch              beams in one batch, the length of the beam axis
//   nbatches = beams_per_gpu / B     batches per chunk
//   S = num_active_batches           how many batches can be in progress on the GPU at the same time
//
// So batch number n = 0, 1, 2, ..., counted over all chunks, is batch (n % nbatches) of chunk (n / nbatches).
//
// The context keeps the batches apart. It has one copy of each persistent array for each batch, and S copies of all others, including the intensity and the RFI mask. Batch number n
// uses copy (n % S), its "slot". Inside a batch, ctx[...] is the right copy, so a transform doesn't have to know about the batches.
//
// The driver:
//
//   Pipeline chain(transforms);           // or any other PipelineTransform
//   PipelineContext ctx(chain, plan, beam_ids, initial_t0);     // initializes all transforms, in order: PipelineTransform::initialize(plan)
//   ctx.allocate(gpu_allocator, host_allocator);                // ctx.resource_tracker says how much memory this needs
//
//   for (long ichunk = 0; ichunk < nchunks; ichunk++) {
//       for (long ibatch = 0; ibatch < nbatches; ibatch++) {
//           cudaStream_t stream = streams[(ichunk * nbatches + ibatch) % S];
//
//           ctx.begin_batch(ichunk, ibatch, stream);
//           launch_dequantization_kernel(ctx.intensity(), ctx.rfi_mask(), stream);      // or another way to fill them
//           chain.launch(ctx, stream);
//
//           Array<float> a = ctx.get_global<float> ("name");      // this batch's results
//           launch_postprocessing_kernel(a, stream);
//           ctx.end_batch();
//       }
//   }
//
// In python, there is 'with ctx.batch(ichunk, ibatch, stream):' instead of begin_batch() and end_batch().
//
// Rules for the batches. If one is broken, then begin_batch() throws an exception:
//
//   - The order is (ichunk, ibatch) = (0,0), (0,1), ..., (0,nbatches-1), (1,0), ... No batch is skipped or repeated.
//
//   - Batch number n is on the same cuda stream as batch number n-S. The usual choices are S streams in rotation, or one
//     stream for everything.
//
//   - A transform can only be used in one context, and a context for one stream of chunks: to start again
//     from "no history", make a new chain and a new context.
//
// USING THE ARRAYS. ctx[...], get_global(), intensity() and rfi_mask() only work inside a batch. An array that the driver got there can be used on the stream of the batch:
//
//   - if it is persistent, until end_batch();
//   - if it is not, also later, until begin_batch() of batch number n+S.
//
// This needs no synchronization. If another stream uses the array, then two waits are needed: that stream must wait for the stream of the batch, and the
// stream of the batch must wait for the other one, before end_batch() (persistent), or before batch number n+S (otherwise).
//
// STREAMS. All streams belong to the driver, and the context only uses them:
//
//   - Each batch runs on the stream that the driver passes to begin_batch().
//
//   - If a transform copies data between GPU and host on streams of its own (a dedisperser does), then it uses the copy streams of the optional
//     CudaStreamPool 'pool_for_copy_streams', see below.
//
// ERRORS. If begin_batch() or PipelineTransform::launch() refuses its arguments, then nothing has happened, and the driver can correct the mistake and
// try again. But after any other exception inside a batch, e.g. in the computation of a transform (PipelineTransform::launch_inner()), the context can't
// be used any more, since the persistent arrays may be half updated.
//
// One thread at a time may use the context.

struct PipelineContext
{
    // Calls chain.initialize(plan), which declares the arrays. Nothing large is allocated yet. The context doesn't own the
    // chain. (In python, it keeps a reference. In C++, the caller must not destroy the chain before allocate(), or while the
    // GPU is using its memory.) The same is true for the elements of a container, which the container must keep alive. Throws an exception if chain.initialize() does, or if a transform
    // attaches a persistent global, and nobody creates it.
    //
    //   beam_ids_per_gpu   length beams_per_gpu, all different, in [0, 2^32), in any order. The first beams_per_batch are batch 0, and so on.
    //   initial_t0         absolute index (counted from FPGA count 0) of the first time sample of chunk 0, >= 0.
    //   pool_for_copy_streams   see the member below. Required if the chain has a dedisperser. Most other chains don't need it. Its compute streams are not used.
    PipelineContext(PipelineTransform &chain, const std::shared_ptr<DedispersionPlan> &plan,
                    const std::vector<long> &beam_ids_per_gpu, long initial_t0,
                    const std::shared_ptr<CudaStreamPool> &pool_for_copy_streams = nullptr);

    // Waits for everything that is queued on the device, before the memory is freed.
    ~PipelineContext();

    // Noncopyable: transforms declare their arrays in one particular context.
    PipelineContext(const PipelineContext &) = delete;
    PipelineContext &operator=(const PipelineContext &) = delete;

    const int cuda_device_id;      // the CUDA device that was current when the context was constructed. The chain runs there

    // The streams that transforms use for copies between GPU and host: g2h_stream, low_priority_h2g_stream and high_priority_h2g_stream of
    // this pool. (CudaStreamPool.hpp says what each one is for.) The driver can use them too, e.g. high_priority_h2g_stream to upload raw data.
    //
    // ONLY THE COPY STREAMS ARE USED. Neither the context nor the transforms use the pool's compute_streams. A batch runs on the stream that
    // the driver passes to begin_batch(). This can be one of the pool's compute streams, or any other stream.
    //
    // Empty, if the driver didn't pass a pool to the constructor. Then a transform that needs a copy stream must throw an exception in its
    // initialize_inner(). It must not fall back on another stream: the results would be correct, but it could be slow for no visible reason.
    const std::shared_ptr<CudaStreamPool> pool_for_copy_streams;

    // What allocate() will allocate: the arrays of the context (keys "pipeline_..."), and the memory of the transforms, see
    // PipelineTransform::resource_tracker. Valid after the constructor. (In PipelineTransform::initialize_inner(), it is incomplete.)
    //
    // GPU memory that doesn't come from the allocators is not counted: the tables that transforms upload in their initialization, and the
    // memory pool of cupy, which transforms in python use for temporary arrays. In our CHIME pipelines, this is up to 1.5 GB. So a pool must leave some of the GPU free.
    //
    // The bandwidths are incomplete, since most transforms don't report any.
    ResourceTracker resource_tracker;

    // Allocates the memory of the context and of its transforms. To be called once, with 'cuda_device_id' as the current device.
    //
    // The memory of 'gpu_allocator' must be on this device. The flags of the allocators must be (af_gpu | af_zero) and (af_rhost | af_zero). Without a pool, use capacity -1. Other threads can use the host
    // allocator at the same time, but not the GPU allocator. The allocators can be destroyed afterwards.
    //
    // Waits for everything that is queued on the device, including what the transforms have uploaded in their initialization. So the first batch can be
    // on any stream. After an exception, the context can't be used any more, unless it was about the device or the flags.
    void allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator);
    bool is_allocated() const { return _allocated; }

    // begin_batch(): everything that is done with the arrays of a batch comes between begin_batch() and end_batch(). All of it is on 'stream', or
    // ordered with respect to it by the driver. Asynchronous. Makes 'stream' wait for the last batch with the same beams, which has used the same persistent
    // arrays. (The other arrays need no wait, since a slot is always used on the same stream.) Throws an exception, and then nothing has happened, if
    // a rule for the batches is broken ("rules" above), if the last batch was not ended, or if the context can't be used any more.
    void begin_batch(long ichunk, long ibatch, cudaStream_t stream);
    void end_batch();

    // The arrays that the current transform works on, inside a batch: shapes (nbeams, nfreq, nt_padded) and (nbeams, nfreq_coarse, nt_padded/32), contiguous. For
    // the driver, these are the chain's. For a transform inside an RfiMaskPipeline, the intensity is another array, see push_scope(). The RFI mask is always the same.
    ksgpu::Array<float> intensity() const;
    ksgpu::Array<uint> rfi_mask() const;

    // The array that 'a' describes, as a view of the context's memory: the copy for the current batch. Its shape is
    // (nbeams, *a.shape_per_beam), and it is contiguous. Throws an exception if 'a' belongs to another context, or outside of a batch.
    template<typename T>
    ksgpu::Array<T> operator[](const PipelineArray<T> &a) const
    { return _view(a).template cast<T> ("PipelineContext::operator[]"); }

    // For the driver: the globals by name, inside a batch. (A transform attaches the globals that it needs.)
    template<typename T>
    ksgpu::Array<T> get_global(const std::string &name) const
    { _check_no_scope("PipelineContext.get_global()"); return (*this)[PipelineArray<T>(find_global(name))]; }

    // Same, for globals with one array per dedispersion tree: returns name_0, name_1, ... For example, name = "coarse_snr" (PipelineTransform::create_tree_arrays()).
    template<typename T>
    std::vector<ksgpu::Array<T>> get_tree_arrays(const std::string &name) const
    {
        std::vector<ksgpu::Array<T>> ret;
        for (long i = 0; i < _ntrees; i++)
            ret.push_back(get_global<T> (name + "_" + std::to_string(i)));
        return ret;
    }

    // The description of a global, with its shape and dtype. These two can be used at any time. find_global() throws an exception if there is no such global.
    const PipelineArray<void> &find_global(const std::string &name) const { return _find_global("PipelineContext", name); }
    bool has_global(const std::string &name) const;

    const std::vector<long> beam_ids_per_gpu;      // the constructor's arguments
    const long initial_t0;

    // What the transforms are told about the current batch, besides the data. Set by begin_batch().
    long ichunk = 0;               // number of the chunk, counted from the start of the stream: 0, 1, 2, ...
    long ibatch = 0;               // number of the batch, 0 <= ibatch < nbatches
    long t0 = 0;                   // absolute index of time sample intensity[:,:,0], i.e. initial_t0 + ichunk * nt_unpadded
    std::vector<long> beam_ids;    // of this batch, length nbeams

    // The rest is for a transform that runs other transforms, such as RfiMaskPipeline.
    //
    // push_scope(): until pop_scope(), the transforms work on another intensity, which is usually a scratch array of the container. Its shape
    // is (nbeams, number of channels, nt_padded). To be called twice, with the same array:
    //
    //   - In initialize_inner(), before the elements are initialized. They can't create or attach globals.
    //   - In launch_inner(), before the elements are launched.
    //
    // (The elements run one after another, and use the same memory for their scratch arrays. The container has nothing to do for this,
    // but it must declare its own scratch arrays before it initializes its elements. The other order throws an exception.)
    void push_scope(const PipelineArray<float> &intensity);
    void pop_scope();

    // Size of the memory blocks for ONE batch. allocate() allocates nbatches copies of the persistent arrays, and S of the others. The constructor has
    // computed the sizes, so they can be used before allocate().
    long input_nbytes() const { return _input_nbytes; }              // the intensity and the RFI mask
    long scratch_nbytes() const { return _scratch_nbytes; }          // private, not persistent
    long persistent_nbytes() const { return _persistent_nbytes; }    // persistent, both private and global
    long global_nbytes() const { return _global_nbytes; }            // global, not persistent

    // For tests, at the beginning of a batch: fills all arrays that aren't persistent, including the intensity and the RFI mask, with bytes 0xff, i.e. NaN for floating-point arrays, to detect a
    // transform that reads what it hasn't written. Only fills the copies of this batch. Asynchronous on its stream.
    void poison_for_test();

private:
    friend struct PipelineTransform;    // it calls the private methods below

    const long _context_id;        // a different positive number for each context
    const long _nbeams;            // length of the beam axis of all arrays: beams_per_batch of the plan
    const long _nbatches;          // beams_per_gpu / beams_per_batch
    const long _num_slots;         // num_active_batches of the plan
    const long _nt_unpadded;       // of the chain
    const long _nt_padded;
    long _nfreq = 0;               // from the plan
    long _nfreq_coarse = 0;
    long _ntrees = 0;
    bool _declaring = false;       // true while the constructor calls PipelineTransform::initialize()
    bool _allocate_called = false;
    bool _allocated = false;       // true after a successful allocate()
    std::vector<PipelineTransform *> _transforms;    // all transforms that were initialized, until allocate() has called their allocate()

    // State of the batches.
    long _nbegun = 0;              // number of begin_batch() calls so far. The current batch is number (_nbegun - 1)
    bool _in_batch = false;        // between begin_batch() and end_batch()
    bool _broken = false;          // there was an exception in PipelineTransform::launch_inner()
    cudaStream_t _stream = nullptr;                  // of the current batch
    std::vector<unsigned long long> _stream_ids;     // see check_launch_stream() in utils.hpp
    std::unique_ptr<CudaEventRingbuf> _batch_events;        // recorded at the end of each batch

    long _input_nbytes = 0;        // the intensity, then the RFI mask
    long _scratch_nbytes = 0;      // the largest end of any scratch array
    long _scratch_pos = 0;         // where the next scratch array starts. PipelineTransform::initialize() restores it at its end, so that the next
                                   // transform uses the same memory
    bool _scratch_closed = false;  // true if the transform that is being initialized has initialized its elements. Then it can't create scratch
                                   // arrays any more, since these would be in the memory of the elements' arrays
    long _persistent_nbytes = 0;   // the end of the last array (same for the next one)
    long _global_nbytes = 0;
    ksgpu::Array<char> _input_mem;         // _num_slots copies, one after the other
    ksgpu::Array<char> _scratch_mem;       // _num_slots copies, one after the other
    ksgpu::Array<char> _persistent_mem;    // _nbatches copies
    ksgpu::Array<char> _global_mem;        // _num_slots copies

    // The globals, by name. One in '_waiting_globals' is persistent, and was attached by a transform that comes
    // before its creator. It moves to '_globals' when the creator declares it.
    std::map<std::string, PipelineArray<void>> _globals;
    std::map<std::string, PipelineArray<void>> _waiting_globals;

    // The arguments of push_scope() until pop_scope(), in the constructor and later.
    std::vector<PipelineArray<float>> _intensities;
    long _intensity_nfreq() const { return _intensities.empty() ? _nfreq : _intensities.back().shape_per_beam.at(0); }
    void _check_no_scope(const std::string &caller) const;

    // Assigns memory to a new array.
    PipelineArray<void> _new_array(const std::string &class_name, const std::string &name, const std::vector<long> &shape_per_beam,
                                   ksgpu::Dtype dtype, bool is_global, bool persistent);

    // Creates a global: with new memory, or that of a transform that waits for it. 'class_name' is for messages.
    PipelineArray<void> _create_global(const std::string &class_name, const std::string &name, const std::vector<long> &shape_per_beam,
                                       ksgpu::Dtype dtype, bool persistent);

    // See PipelineTransform::attach_global().
    PipelineArray<void> _attach_global(const std::string &class_name, const std::string &name,
                                       const std::optional<std::vector<long>> &shape_per_beam, ksgpu::Dtype dtype, bool persistent);

    // Throws an exception if nobody has created such a global. The message starts with 'caller'.
    const PipelineArray<void> &_find_global(const std::string &caller, const std::string &name) const;

    // Throws an exception between push_scope() and pop_scope().
    void _check_global_allowed(const std::string &class_name, const std::string &name) const;

    // For PipelineTransform::launch(): throws an exception unless 'stream' is the stream of a batch that is in progress.
    void _check_launch(const std::string &caller, cudaStream_t stream) const;

    void _check_usable(const std::string &caller) const;

    ksgpu::Array<void> _view(const PipelineArray<void> &a) const;
    void _check_in_batch(const std::string &what) const;     // 'what' is an array
    long _slot() const { return (_nbegun - 1) % _num_slots; }
    long _intensity_nbytes() const;      // for one batch

    // Throws an exception for the names "intensity" and "rfi_mask", which are reserved.
    static void _check_array_name(const std::string &caller, const std::string &name);

    void _check_declaring(const std::string &what) const;
};


}  // namespace pirate

#endif  // _PIRATE_PIPELINE_CONTEXT_HPP
