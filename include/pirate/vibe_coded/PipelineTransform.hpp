#ifndef _PIRATE_VIBE_CODED_PIPELINE_TRANSFORM_HPP
#define _PIRATE_VIBE_CODED_PIPELINE_TRANSFORM_HPP

#include <set>
#include <memory>
#include <string>
#include <vector>
#include <functional>
#include <utility>
#include <cstdint>
#include <optional>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "PipelineArray.hpp"
#include "PipelineContext.hpp"
#include "../ResourceTracker.hpp"

namespace pirate {

struct BumpAllocator;        // defined in BumpAllocator.hpp
struct DedispersionPlan;     // defined in DedispersionPlan.hpp

namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// PipelineTransform: the base class of every transform -- anything that a
// Pipeline or RfiMaskPipeline (pirate_frb.vibe_coded) can run. A transform processes one
// chunk of data after another: an intensity array of shape (nbeams, nfreq, nt_padded) and
// its RFI mask, in place, on the GPU.
//
// A CHUNK is the pipeline's unit of time, as in the rest of pirate: nt_unpadded new samples,
// which is time_samples_per_chunk of the dedispersion file (4096 samples in our CHIME
// pipelines, i.e. 4 seconds, or 4 data files).
//
// The arrays are longer than a chunk. Their time axis has two parts: the chunk, followed by
// nt_postpadding samples of the data that come after it, so nt_padded = nt_unpadded +
// nt_postpadding. This "postpadding" is not a part of the chunk. A driver that runs a chain
// on a stream of chunks gives each chunk its postpadding as context, and keeps only the
// chain's output for the chunk; the postpadding samples come round again at the start of the
// next chunk. So the arrays of consecutive chunks overlap by the postpadding. Most transforms
// treat all nt_padded samples alike (the clippers' statistics, for example, cover all of
// them). With nt_postpadding = 0, the two lengths are the same.
//
// The RFI mask is bit-packed, with one bit per (beam, mask channel, time sample): see
// rfi_mask.hpp. It has nfreq_coarse channels, which can be fewer than nfreq. Each mask channel
// then covers nfreq/nfreq_coarse consecutive channels of the intensity.
//
// These two arrays, and all others, belong to a PipelineContext (PipelineContext.hpp, which describes the kinds of
// arrays that a transform can create: scratch, pstate and globals).
//
// BATCHES. One transform processes all beams of a GPU, in batches: each launch is for one chunk and one batch, and the chunk is
// repeated for every batch. A batch can start on another cuda stream, before the GPU has finished the batch before. The
// context keeps the batches apart, and orders them where necessary (PipelineContext.hpp has the details). So most
// transforms can ignore that there are batches, if they follow three rules:
//
//   1. All state is in the context. After the initialization, the members of a transform are constants. What it remembers from
//      one chunk to the next must be in persistent arrays, and the position in a ring buffer comes from PipelineContext::ichunk.
//
//   2. Shapes are per beam, when an array is declared.
//
//   3. launch_inner() doesn't wait for the GPU. (The result would be right, but all batches would have to wait.)
//
// A transform that can't follow them must refuse nbatches > 1 in its initialize_inner(). For example, the algorithm of
// BonsaiSnrmapWeights (python, in pirate_frb.chimefrb) runs on the CPU, and its state is there. ChimeDedisperser (python, in
// pirate_frb.vibe_coded) has state outside of the context, too, but this is in a GpuDedisperser, which keeps the batches apart itself.
//
// A TRANSFORM IS INITIALIZED IN TWO STAGES. The reason is that a real-time server reads its yaml files when it starts, but learns
// the shape of the data much later.
//
//   1. The constructor knows what is in the yaml file: the transform's own parameters, and Params. It should check everything that
//      can be checked with these, so that a bad file is refused immediately. It doesn't use the GPU.
//   2. initialize() also knows the data and the search (a DedispersionPlan): the number of beams, the frequency channels, the
//      length of a time sample. It calls the virtual initialize_inner(), in which a transform computes what depends on these,
//      and declares its arrays. The constructor of PipelineContext calls it, once.
//
// Nearly all GPU memory of a transform should be arrays of the context. PipelineContext::allocate() allocates it after the initialization. A
// transform can also have memory of its own, for example if it has a GpuDedisperser: see allocate_inner().
//
// The transform looks its arrays up when it is launched:
//
//   struct VarianceEstimator : public PipelineTransform
//   {
//       PipelineArray<float> pa_state;    // pstate, shape (nbeams, nfreq)
//       PipelineArray<float> pa_V;        // global, shape (nbeams, nfreq, nt_padded/32)
//       ...
//   };
//
//   void VarianceEstimator::initialize_inner(PipelineContext &ctx)
//   {
//       // Shapes are per beam here. The arrays below have the beam axis.
//       pa_state = create_array<float> (ctx, "state", {nfreq}, false, true);          // is_global=false, persistent=true
//       pa_V = create_array<float> (ctx, "V", {nfreq, nt_padded/32}, true, false);    // is_global=true, persistent=false
//   }
//
//   void VarianceEstimator::launch_inner(PipelineContext &ctx, cudaStream_t stream) const
//   {
//       Array<float> intensity = ctx.intensity();
//       Array<uint> rfi_mask = ctx.rfi_mask();
//       Array<float> state = ctx[pa_state];
//       Array<float> V = ctx[pa_V];
//       // ... launch kernels
//   }
//
// The context also says which chunk and which beams it is: PipelineContext::beam_ids, and PipelineContext::t0, the
// absolute index of the time sample intensity[:,:,0], the first of the chunk. (Postpadding sample
// j is then t0 + nt_unpadded + j, the index the next chunk gives it.) And PipelineContext::ichunk counts the chunks 0, 1, 2, ..., from
// the start of the stream, and PipelineContext::ibatch the batches of a chunk.
//
// The base class owns the part of the interface that is the same for every transform: the array geometry, and the
// methods initialize(), allocate() and launch(). These are not virtual. They make checks, and then call the virtual
// methods initialize_inner(), allocate_inner() and launch_inner(), which are the transform's own part. So the code that uses a transform calls
// the first three, and a subclass overrides the methods whose names end with _inner. A C++ subclass overrides them in
// C++; a python subclass overrides them in python, through a pybind11 trampoline in
// src_pybind11/pirate_pybind11_vibe_coded.cpp (the two pipeline classes, ExamplePythonTransform, and whatever a user writes). Which of
// the two arrays a transform modifies is the transform's business, stated in its docstring.
//
// The python side of the interface is in two python files: what every transform shares
// (launch() with a cupy stream, the yaml key check, __repr__)
// is injected onto this class from pirate_frb/vibe_coded/cpp_transforms.py; what a
// transform WRITTEN in python needs (its constructor, the methods it defines, the hook the
// trampoline calls) is the plain python subclass PythonTransform in
// pirate_frb/vibe_coded/PythonTransform.py, which is the class python authors derive
// from. notes/vibe_coded.md describes the whole interface.

struct PipelineTransform
{
    // Params: the parameters that the transforms of a chain have in common, as far as they are known before the data (see "two
    // stages" above). It is the first constructor argument of every transform. (For example, the transform that computes the weights of the
    // search must know the splines of the detrender. If each had its own parameters, then a mismatch would give wrong weights.) A
    // parameter that only one transform needs is an ordinary constructor argument.
    //
    // The python name is pirate_frb.vibe_coded.PipelineTransformParams.
    struct Params
    {
        // The time samples of the arrays. Both must be set.
        long nt_unpadded = 0;                  // time samples of a chunk, a positive multiple of 32
        long nt_postpadding = 0;               // time samples after the chunk, a multiple of 32 (0 is allowed)

        // The rest is optional. Zero means "not given", and then a transform that needs the parameter throws an exception
        // in its constructor.

        // The splines that the chain's joint detrenders fit (JointSplineFit.hpp has the definition). Either both are given, or
        // neither.
        long detrender_nt_node = 0;            // time samples between the nodes of the splines in time
        long detrender_nfreq_intervals = 0;    // intervals of the splines in frequency

        // Selects the random numbers that replace masked samples.
        uint64_t seed = 0;

        // For the time_selected() functions: these lengths, and CHIME's values for everything else.
        static Params make_for_timing(long nt_unpadded, long nt_postpadding);
    };

    // 'class_name' is the class name as python sees it, and prefixes every message this class
    // throws ("GpuStdDevClipper: ...", "MyTransform.launch(): ..."). A C++ subclass passes
    // its own name; the python side passes type(self).__name__.
    //
    // Throws std::runtime_error if nt_unpadded or nt_postpadding is not allowed, if only one of the two detrender parameters is
    // given, or if one is negative.
    PipelineTransform(const std::string &class_name, const Params &params);
    virtual ~PipelineTransform() = default;

    const std::string class_name;
    const Params params;

    // From 'params'.
    const long nt_unpadded;      // time samples of a chunk, a positive multiple of 32
    const long nt_postpadding;   // time samples after the chunk, a multiple of 32 (may be 0)
    const long nt_padded;        // nt_unpadded + nt_postpadding: the arrays' time length

    // What the transform needs from the dedispersion plan. Set by the constructor of the subclass, so that the caller can look at them
    // before it makes the plan. A container has the logical "or" of its elements.
    //
    //   uses_dedispersion_weights   it computes or uses the weights of the search, or another array with the shape of a dedispersion tree. So the dedispersion config must be the one of the
    //                               search, not a placeholder.
    //   uses_dedispersion_kernels   it runs dedispersion kernels. So the plan must have the ring buffer and the parameters of the
    //                               kernels (DedispersionPlan::Params::mega_ringbuf, gpu_kernels), for data with the highest
    //                               frequency first (input_freq_descending). Implies uses_dedispersion_weights.
    //
    // A placeholder can't be recognized. So code that makes one must check that the chain doesn't have these flags.
    bool uses_dedispersion_weights = false;
    bool uses_dedispersion_kernels = false;

    // initialize(): the second stage, see above. Checks 'plan', sets the members below, then calls initialize_inner(). To be
    // called once, by the constructor of PipelineContext for the outermost transform, and by a container's initialize_inner() for its
    // elements.
    //
    // The config of the plan defines the data that the transform receives, and the search. (So the transforms inside an RfiMaskPipeline
    // get another plan than the others, with zone_nfreq = zone_nfreq_coarse. But all plans of a chain have the same beams.) If there is no search, use a plan for
    // DedispersionConfig::make_placeholder_for_rfi(). A "minimal" plan (DedispersionPlan::Params::minimal()) is enough, and much
    // faster to construct, unless the transform has the flag uses_dedispersion_kernels.
    //
    // Rules for the config:
    //
    //    - There is one frequency zone.
    //    - time_samples_per_chunk == nt_unpadded.
    //
    // The config doesn't say how the channels are ordered: in a chain, channel 0 has the highest frequency.
    //
    // Throws std::runtime_error if there is no plan; if its config breaks one of these rules, or has other numbers of beams and batches than the
    // plan of the context; if the plan doesn't have what the two flags say; or if the transform was initialized before. If it throws, then the transform can't be used any more.
    void initialize(const std::shared_ptr<DedispersionPlan> &plan, PipelineContext &ctx);

    // initialize_inner(): the subclass's part of the second stage. Computes what depends on the members below, and declares the
    // arrays that the transform needs in 'ctx', by calling create_array() and attach_global(), and keeps the PipelineArrays that they return.
    // It can upload small tables to the current device. Larger memory belongs in allocate_inner(). The transforms of a chain are initialized in the order in which they are
    // launched. A transform that needs none of this doesn't override it.
    virtual void initialize_inner(PipelineContext &ctx);

    bool is_initialized() const { return _initialized; }     // true after a successful initialize()

    // The memory that allocate_inner() will allocate. Set by initialize_inner(). Empty for most transforms. It doesn't count the arrays
    // that the transform declares in the context, the tables that it uploads in initialize_inner(), or, in a container, the memory of the elements.
    ResourceTracker resource_tracker;

    // allocate(): called by PipelineContext::allocate(), once for every transform of the chain. (So a container doesn't call it for its
    // elements.) Calls allocate_inner(), and throws std::runtime_error if that doesn't allocate what 'resource_tracker' says.
    void allocate(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator);

    // allocate_inner(): for a transform with memory that is not in the context. The current device is cuda_device_id. All memory from the two
    // allocators is zeroed (on the GPU, asynchronously). The host memory is registered with CUDA. Other threads may use the host allocator at the same time.
    virtual void allocate_inner(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator);

    // Known after initialize(), and in initialize_inner(). NOT IN THE CONSTRUCTOR, where they are zero. All but the first are from
    // the plan's config.
    std::shared_ptr<DedispersionPlan> dedispersion_plan;     // empty before initialize()
    long nbeams = 0;                 // beams in one launch (beams_per_batch)
    long nbatches = 0;               // launches per chunk (beams_per_gpu / beams_per_batch)
    long num_active_batches = 0;     // how many batches can be in progress on the GPU at the same time
    long nfreq = 0;                  // channels of the intensity (zone_nfreq)
    long nfreq_coarse = 0;           // channels of the RFI mask, a divisor of nfreq: the coarse channels of the telescope (zone_nfreq_coarse)
    double dt_sample = 0.0;          // length of a time sample, in seconds (time_sample_ms)
    std::pair<double,double> freq_range = {0.0, 0.0};      // (lowest, highest), in MHz (zone_freq_edges). Channel 0 has the HIGHEST frequency.

    // For the time_selected() functions: a minimal plan for data with these numbers of beams and channels, and this chunk length,
    // with CHIME's values for everything else.
    static std::shared_ptr<DedispersionPlan> make_plan_for_timing(long nbeams, long nfreq, long nfreq_coarse, long nt_unpadded);

    // Same, the other arguments of the constructor of PipelineContext: beam ids 0, 1, ..., nbeams-1. (For initial_t0, use 0.)
    static std::vector<long> make_beam_ids_for_timing(long nbeams);

    // How long the transform needs to settle, in seconds, if it starts with all persistent arrays zero. For example, the time constant
    // of its slowest running average. 0 if it settles within a chunk. A driver of saved data runs the chain for twice this time
    // before it uses the output, on a "prelude". (For the transforms, the prelude is data like any other, and its first chunk is
    // chunk 0.) A real-time driver ignores it.
    //
    // Set by the constructor of the subclass, so that a driver knows the length of the prelude, and the time of its first sample, before
    // it makes the context. (initialize() throws an exception if it changes later.) A container has the maximum of its elements'.
    double prelude_timescale = 0.0;

    // The constructor's checks on the time geometry: nt_unpadded >= 32, nt_postpadding >= 0,
    // and both multiples of 32 (the number of time samples per word of the RFI mask). Returns
    // nt_padded, or throws std::runtime_error with a message prefixed by 'class_name'.
    static long checked_nt_padded(const std::string &class_name, long nt_unpadded, long nt_postpadding);

    // The CUDA device that was current when the transform was initialized. Its GPU memory
    // is there, so it can only run there, and launch() throws if another
    // device is current. Note that the current device is per thread, and that a new thread
    // starts on device 0. (-1 before initialize().)
    int cuda_device_id = -1;

    // launch(): runs the transform on the current batch of 'ctx'. The driver calls this for the chain, and a container for its elements.
    // Makes the checks below, then calls launch_inner().
    // Asynchronous on 'stream'. stream=NULL is allowed.
    //
    //   ctx         the context that this transform was initialized with, i.e. the one that was
    //               constructed from the chain that contains it. A batch must be in progress: see PipelineContext::begin_batch().
    //
    //   stream      must be the stream of this batch.
    //
    // The transform works in place on two arrays of the context. It can modify both, or one, or none:
    //
    //   ctx.intensity()   shape (nbeams, nfreq, nt_padded), float32, fully contiguous. Starts at a multiple of 128 bytes. Can be anything at a
    //                     masked sample, including NaN.
    //
    //   ctx.rfi_mask()    shape (nbeams, nfreq_coarse, nt_padded/32), uint32, fully contiguous. The format is in rfi_mask.hpp: a SET bit means good data.
    //
    // A failed check throws std::runtime_error with a message that names the transform and says what
    // was expected and what was received. Then nothing has happened, and the caller can launch again. But after an exception in
    // launch_inner(), the context can't be used any more. The checks: the transform is initialized, with this context; the current device is
    // cuda_device_id; the batch and the stream; and the intensity is the one that the transform was initialized for (PipelineContext::push_scope()).
    void launch(PipelineContext &ctx, cudaStream_t stream) const;

    // launch_inner(): the computation. Called by launch() after the checks above. Must launch
    // asynchronously on 'stream'.
    virtual void launch_inner(PipelineContext &ctx, cudaStream_t stream) const = 0;

    // create_array(): declares an array of this transform in 'ctx'. To be called from initialize_inner(), like attach_global() below.
    //
    //   name             must be unique among the private arrays of the transform. (If is_global: among the globals of the pipeline.)
    //
    //   shape_per_beam   the shape without the beam axis: ctx[a] has shape (nbeams, *shape_per_beam). An empty vector means one
    //                    number per beam. Dimensions can be zero.
    //
    //   is_global        whether other transforms can attach the array by its name, and the code that launches the chain can read it.
    //   persistent       whether the array keeps its contents from one chunk to the next, and is zero before the first chunk.
    //                    See PipelineContext for the four combinations. The two flags have no default values, so that the choice is
    //                    visible where the array is created. By convention, a comment says what they are:
    //
    //                        pa_avg = create_array<float> (ctx, "avg", {nfreq}, false, true);    // is_global=false, persistent=true
    //
    //   do_export        only for a global. If true, then a transform inside an RfiMaskPipeline creates the global in the outermost
    //                    pipeline. So the code that launches the chain can read it, and so can later transforms of the outermost
    //                    pipeline, but not those inside the RfiMaskPipeline. (In python, the argument is 'export'.)
    //                    FIXME: this is a hack for RfiMaskExtractor, which is inside an RfiMaskPipeline, and whose mask is read by
    //                    the code that launches the chain. It has no other user, except tests. To be revisited.
    //
    // The second version is for a dtype that is only known at runtime.

    template<typename T>
    PipelineArray<T> create_array(PipelineContext &ctx, const std::string &name, const std::vector<long> &shape_per_beam,
                                  bool is_global, bool persistent, bool do_export = false)
    { return create_array(ctx, name, shape_per_beam, ksgpu::Dtype::native<T>(), is_global, persistent, do_export); }

    PipelineArray<void> create_array(PipelineContext &ctx, const std::string &name, const std::vector<long> &shape_per_beam,
                                     ksgpu::Dtype dtype, bool is_global, bool persistent, bool do_export = false);

    // attach_global(): gives this transform access to a global that another transform of the same pipeline creates.
    //
    // All arguments must agree with those of the creator. This includes 'persistent', so that it is visible in both transforms.
    //
    // With persistent=false, the creator must be an EARLIER transform, and this transform can only read the array. The shape can be
    // omitted (nullopt). Then any shape is accepted, see PipelineArray::shape_per_beam. Likewise for an empty dtype.
    //
    // With persistent=true, the creator can be an earlier or a later transform, and this transform can read and write the array.
    // (If no transform creates it, then the constructor of PipelineContext throws an exception.) Nothing can be omitted.

    template<typename T>
    PipelineArray<T> attach_global(PipelineContext &ctx, const std::string &name,
                                   const std::optional<std::vector<long>> &shape_per_beam = std::nullopt, bool persistent = false)
    { return attach_global(ctx, name, shape_per_beam, ksgpu::Dtype::native<T>(), persistent); }

    PipelineArray<void> attach_global(PipelineContext &ctx, const std::string &name, const std::optional<std::vector<long>> &shape_per_beam,
                                      ksgpu::Dtype dtype, bool persistent = false);

    // create_tree_arrays(), attach_tree_arrays(): shortcuts for the globals that the transforms of a search have in common. Each of these names stands for
    // one global per dedispersion tree, with names such as "snrmap_weights_0", "snrmap_weights_1", ... Tree i is dedispersion_plan->trees[i].
    // The return value has length ntrees.
    //
    //   name                      shape per beam, for tree t                                      dtype           persistent
    //
    //   snrmap_weights            (t.ndm_wt, t.nt_wt, N, P), see DedispersionTree::wt_shape()     float32         no
    //   coarse_snr                (t.ndm_out, t.nt_out)                                           the plan's      no
    //   argmax_token              (t.ndm_out, t.nt_out)                                           uint32          no
    //   unweighted_dd_variance    same as snrmap_weights                                          float32         yes
    //
    // The last one is persistent, so that a transform that computes weights can read it in the next chunk. But this needs a lot of memory if there are many
    // beams, since the context has a copy of persistent arrays for every batch.
    //
    // For coarse_snr, use T=void, unless the plan's dtype is known. Throws std::runtime_error if the name is another one, if T is wrong, or if the transform
    // doesn't have the flag uses_dedispersion_weights. (Then the plan could be a placeholder.)

    template<typename T>
    std::vector<PipelineArray<T>> create_tree_arrays(PipelineContext &ctx, const std::string &name)
    { return _convert<T> (_tree_arrays(ctx, name, true)); }

    template<typename T>
    std::vector<PipelineArray<T>> attach_tree_arrays(PipelineContext &ctx, const std::string &name)
    { return _convert<T> (_tree_arrays(ctx, name, false)); }

protected:
    // This is launch(), with f() instead of launch_inner(), for a subclass with another entry point. It makes all checks, then calls f(). If
    // f() throws an exception, then 'ctx' can't be used any more.
    void launch_function(PipelineContext &ctx, cudaStream_t stream, const std::function<void()> &f) const;

    // For the time_selected() functions: allocates the context, without a pool.
    static void allocate_for_timing(PipelineContext &ctx);

    // For the time_selected() functions: runs a first batch without any launch, which fills the intensity with random numbers in [-1,1], and the
    // mask with good samples. All batches of these functions use the same memory (num_active_batches=1), so this is also what the later ones get, if nothing modifies it.
    static void fill_for_timing(PipelineContext &ctx, cudaStream_t stream);

private:
    void _check_launch_args(const PipelineContext &ctx, cudaStream_t stream) const;

    bool _initialize_called = false;
    bool _initialized = false;       // true after a successful initialize()
    bool _allocate_called = false;
    long _context_id = 0;            // the PipelineContext that the transform was initialized with
    PipelineArray<float> _pa_intensity;      // the intensity that it works on, see PipelineContext::push_scope(). Not set (context_id=0) if it is the chain's

    // The names of the arrays that were created or attached. A name that comes twice is an error, but a private array and a
    // global can have the same name.
    std::set<std::string> _private_names;
    std::set<std::string> _global_names;
    void _record_name(bool is_global, const std::string &name);

    std::vector<PipelineArray<void>> _tree_arrays(PipelineContext &ctx, const std::string &name, bool create);

    template<typename T>
    static std::vector<PipelineArray<T>> _convert(const std::vector<PipelineArray<void>> &v)
    { return std::vector<PipelineArray<T>> (v.begin(), v.end()); }
};


}}  // namespace pirate::vibe_coded

#endif  // _PIRATE_VIBE_CODED_PIPELINE_TRANSFORM_HPP
