#ifndef _PIRATE_CHIMEFRB_TRANSFORM_HPP
#define _PIRATE_CHIMEFRB_TRANSFORM_HPP

#include <map>
#include <set>
#include <memory>
#include <string>
#include <vector>
#include <utility>
#include <cstdint>
#include <optional>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "PipelineContext.hpp"

namespace pirate {

struct DedispersionConfig;   // defined in DedispersionConfig.hpp
struct DedispersionPlan;     // defined in DedispersionPlan.hpp

namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// GpuTransform: the base class of every chimefrb transform -- anything that a
// Pipeline or RfiMaskPipeline (pirate_frb.chimefrb) can run. A transform processes one
// (nbeams, nfreq, nt_padded) block of intensity and its RFI mask, in place, on the GPU.
//
// The time axis of a block has two parts: nt_unpadded samples, the block proper, followed by
// nt_postpadding samples of the data that come after it ("postpadding"), so nt_padded =
// nt_unpadded + nt_postpadding. A driver that runs a chain on a stream of blocks gives each
// block its postpadding as context, and keeps only the chain's output on the unpadded part;
// the postpadding samples come round again at the start of the next block. Most transforms
// treat all nt_padded samples alike (the clippers' statistics, for example, cover all of
// them). With nt_postpadding = 0, the two lengths are the same.
//
// The RFI mask is bit-packed, with one bit per (beam, mask channel, time sample): see
// rfi_mask.hpp. It has nfreq_coarse channels, which can be fewer than nfreq. Each mask channel
// then covers nfreq/nfreq_coarse consecutive channels of the intensity.
//
// All other arrays belong to a PipelineContext (PipelineContext.hpp, which describes the three kinds of
// arrays: scratch, pstate and globals). A transform declares its arrays in declare_arrays(), and looks
// them up when it is launched:
//
//   struct VarianceEstimator : public GpuTransform
//   {
//       PipelineArray<float> pa_state;    // pstate, shape (nbeams, nfreq)
//       PipelineArray<float> pa_V;        // global, shape (nbeams, nfreq, nt_padded/32)
//       ...
//   };
//
//   void VarianceEstimator::declare_arrays(PipelineContext &ctx)
//   {
//       pa_state = add_pstate<float> (ctx, "state", {nbeams, nfreq});
//       pa_V = create_global<float> (ctx, "V", {nbeams, nfreq, nt_padded/32});
//   }
//
//   void VarianceEstimator::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask,
//                                          PipelineContext &ctx, cudaStream_t stream) const
//   {
//       Array<float> state = ctx[pa_state];
//       Array<float> V = ctx[pa_V];
//       // ... launch kernels
//   }
//
// The context also says which block it is: PipelineContext::beam_ids, and PipelineContext::t0, the
// absolute index of the time sample intensity[:,:,0], the first of the unpadded part. (Postpadding sample
// j is then t0 + nt_unpadded + j, the index the next block gives it.) Either can be unknown; a transform
// that needs them throws an exception then. And it says whether the block is part of a prelude
// (PipelineContext::is_prelude, iblock).
//
// The base class owns the part of the interface that is the same for every transform: the
// array geometry, and launch(), which checks its arguments and then calls the virtual
// launch_checked(). A C++ subclass overrides launch_checked() in C++; a python subclass overrides it in
// python, through a pybind11 trampoline in src_pybind11/pirate_pybind11_chimefrb.cpp (the two pipeline classes,
// ExamplePythonTransform, and whatever a user writes). Which of the two arrays a transform
// modifies is the transform's business, stated in its docstring.
//
// The python side of the interface is in two python files: what every transform shares
// (launch() with a cupy stream, the yaml key check, __repr__)
// is injected onto this class from pirate_frb/chimefrb/cpp_transforms.py; what a
// transform WRITTEN in python needs (its constructor, the methods it defines, the hook the
// trampoline calls) is the plain python subclass GpuPythonTransform in
// pirate_frb/chimefrb/GpuPythonTransform.py, which is the class python authors derive
// from. See notes/chimefrb.md for the porting rules the chimefrb classes follow.

struct GpuTransform
{
    // Params: the parameters that the transforms of a chain have in common. It is the first constructor argument of every
    // transform. (For example, the transform that computes the weights of the search must know the splines of the detrender.
    // If each had its own parameters, then a mismatch would give wrong weights.) A parameter that only one transform needs
    // is an ordinary constructor argument.
    //
    // All transforms of a chain get the same Params, with one exception: the transforms inside an RfiMaskPipeline have a
    // dedispersion config with zone_nfreq = zone_nfreq_coarse.
    //
    // The python name is pirate_frb.chimefrb.GpuTransformParams.
    struct Params
    {
        // The data, and the search. Required. The shape of a block and the frequencies are not members of Params, since they are in the
        // plan's config:
        //
        //    number of beams                    beams_per_batch      get_nbeams()
        //    channels of the intensity          zone_nfreq           get_nfreq()
        //    channels of the RFI mask           zone_nfreq_coarse    get_nfreq_coarse()
        //    length of a time sample            time_sample_ms       get_dt_sample(), in seconds
        //    lowest and highest frequency       zone_freq_edges      get_freq_range()
        //
        // Rules (the constructor of GpuTransform throws an exception otherwise):
        //
        //    - beams_per_gpu == beams_per_batch. A chain keeps state from block to block, for the beams of ONE block. If several
        //      batches went through one chain, then their histories would be mixed. So every batch needs its own chain, and a config with
        //      the beam counts of one batch.
        //    - There is one frequency zone.
        //    - time_samples_per_chunk == nt_unpadded.
        //
        // The config describes the data that the transform receives. (That's why zone_nfreq is different inside an RfiMaskPipeline.)
        // It doesn't say how the channels are ordered: in a chain, channel 0 has the highest frequency.
        //
        // If there is no search: a plan for DedispersionConfig::make_placeholder_for_rfi().
        //
        // A "minimal" plan (DedispersionPlan::Params::minimal()) is enough, and much faster to construct, unless there is a transform
        // that needs more, see require_dedispersion_kernels().
        std::shared_ptr<DedispersionPlan> dedispersion_plan;

        // The time samples of a block. Both must be set.
        long nt_unpadded = 0;                  // time samples of the block proper, a positive multiple of 32
        long nt_postpadding = 0;               // time samples after them, a multiple of 32 (0 is allowed)

        // The rest is optional. Zero means "not given", and then a transform that needs the parameter throws an exception
        // in its constructor.

        // The splines that the chain's joint detrenders fit (JointSplineFit.hpp has the definition). Either both are given, or
        // neither.
        long detrender_nt_node = 0;            // time samples between the nodes of the splines in time
        long detrender_nfreq_intervals = 0;    // intervals of the splines in frequency

        // Selects the random numbers that replace masked samples.
        uint64_t seed = 0;

        // The plan's config. Throws std::runtime_error if there is no plan.
        const DedispersionConfig &get_dedispersion_config() const;

        // From the dedispersion config, see above. They throw std::runtime_error if there is no plan, or if the config has more than one
        // frequency zone.
        long get_nbeams() const;
        long get_nfreq() const;
        long get_nfreq_coarse() const;
        double get_dt_sample() const;                        // in seconds
        std::pair<double,double> get_freq_range() const;     // (lowest, highest), in MHz

        // For the constructor of a transform that needs an optional parameter: these throw std::runtime_error if it is
        // missing. The transform's 'class_name' is for the message.
        uint64_t get_seed(const std::string &class_name) const;
        void require_detrender(const std::string &class_name) const;

        // For the constructor of a transform that runs dedispersion kernels: throws std::runtime_error unless the plan has the
        // ring buffer and the parameters of the kernels (DedispersionPlan::Params::mega_ringbuf, gpu_kernels), for data with
        // the highest frequency first (input_freq_descending).
        void require_dedispersion_kernels(const std::string &class_name) const;

        // For the constructor of a transform whose mask must have the resolution of the intensity: throws
        // std::runtime_error if nfreq != nfreq_coarse.
        void require_full_resolution_mask(const std::string &class_name) const;

        // For the time_selected() functions: this block, and CHIME's values for everything else.
        static Params make_for_timing(long nbeams, long nfreq, long nfreq_coarse, long nt_unpadded, long nt_postpadding);
    };

    // 'class_name' is the class name as python sees it, and prefixes every message this class
    // throws ("GpuStdDevClipper: ...", "MyTransform.launch(): ..."). A C++ subclass passes
    // its own name; the python side passes type(self).__name__.
    //
    // Throws std::runtime_error if the dedispersion plan is missing, or if its config breaks one of the rules above; if
    // only one of the two detrender parameters is given (or if one is negative); and on whatever checked_nt_padded() below
    // throws on.
    GpuTransform(const std::string &class_name, const Params &params);
    virtual ~GpuTransform() = default;

    const std::string class_name;
    const Params params;

    // From 'params'.
    const long nbeams;
    const long nfreq;            // channels of the intensity
    const long nfreq_coarse;     // channels of the RFI mask, a divisor of nfreq: the coarse channels of the telescope
    const long nt_unpadded;      // time samples of the block proper, a positive multiple of 32
    const long nt_postpadding;   // time samples after them, a multiple of 32 (may be 0)
    const long nt_padded;        // nt_unpadded + nt_postpadding: the arrays' time length

    // What the transform needs from Params::dedispersion_plan. Set by the subclass, after the constructor of the base class. A container
    // has the logical "or" of its elements.
    //
    //   uses_dedispersion_weights   it computes or uses the weights of the search. So the dedispersion config must be the one of the
    //                               search, not a placeholder.
    //   uses_dedispersion_kernels   it runs dedispersion kernels, see Params::require_dedispersion_kernels(). Implies
    //                               uses_dedispersion_weights.
    //
    // A placeholder can't be recognized. So code that makes one must check that the chain doesn't have these flags.
    bool uses_dedispersion_weights = false;
    bool uses_dedispersion_kernels = false;

    // Throws std::runtime_error if the plan doesn't have what the flags say, or if the flags contradict each other. Called when a transform is put
    // into a container, and by the constructor of PipelineContext.
    void check_dedispersion_plan() const;

    // How long the transform needs to settle, in seconds, if it starts with all pstate arrays zero. For example, the time constant
    // of its slowest running average. 0 if it settles within a block. A driver of saved data runs the chain for twice this time
    // before it uses the output, on a "prelude" (PipelineContext::is_prelude). A real-time driver ignores it.
    //
    // Set by the subclass, after the constructor of the base class. A container has the maximum of its elements'.
    double prelude_timescale = 0.0;

    // The constructor's checks on the time geometry: nt_unpadded >= 32, nt_postpadding >= 0,
    // and both multiples of 32 (the number of time samples per word of the RFI mask). Returns
    // nt_padded, or throws std::runtime_error with a message prefixed by 'class_name'. A subclass
    // whose own argument checks need nt_padded calls it before the base class is constructed,
    // so that a bad geometry is reported as such rather than as a symptom in those checks.
    static long checked_nt_padded(const std::string &class_name, long nt_unpadded, long nt_postpadding);

    // The CUDA device that was current when the transform was constructed. A transform
    // allocates its GPU memory then, so it can only run there, and launch() throws if another
    // device is current. Note that the current device is per thread, and that a new thread
    // starts on device 0.
    const int cuda_device_id;

    // launch(): check that the current device is cuda_device_id, and the arguments, then call
    // launch_checked(). Asynchronous on 'stream'; nothing synchronizes. stream=NULL is allowed.
    //
    //   intensity   shape (nbeams, nfreq, nt_padded), float32, fully contiguous, in GPU memory.
    //
    //   rfi_mask    shape (nbeams, nfreq_coarse, nt_padded/32), uint32, fully contiguous, in GPU
    //               memory. The format is in rfi_mask.hpp: a SET bit means good data. The
    //               intensity at a masked sample can be anything, including NaN.
    //
    //   ctx         the context that this transform's arrays were declared in, i.e. the one that was
    //               constructed from the chain that contains it. The caller sets ctx.beam_ids, ctx.t0,
    //               ctx.is_prelude and ctx.iblock before each launch of the chain.
    //
    // The intensity and the mask must not overlap, and may both be modified in place, as the subclass sees
    // fit. A failed check throws std::runtime_error with a message that names the transform and says what
    // was expected and what was received.
    void launch(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask, PipelineContext &ctx,
                cudaStream_t stream) const;

    // launch_checked(): the computation. Called by launch() after the checks above. Must launch
    // asynchronously on 'stream'.
    virtual void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                PipelineContext &ctx, cudaStream_t stream) const = 0;

    // declare_arrays(): declares the arrays that the transform needs in 'ctx', by calling the methods
    // below, and keeps the PipelineArrays that they return. Called once, by the PipelineContext
    // constructor, in the order in which the transforms of a chain are launched. A transform that needs no
    // arrays doesn't override it.
    virtual void declare_arrays(PipelineContext &ctx);

    // To be called from declare_arrays(). Shapes include the beam axis, and dimensions can be zero.
    // Within one transform and one kind of array, names must be unique. The versions with a 'dtype'
    // argument are for a dtype that is only known at runtime.
    //
    // create_global(): with do_export=true, a transform inside an RfiMaskPipeline creates the global in the
    // outermost pipeline. So the code that launches the chain can read it, and so can later transforms of the
    // outermost pipeline, but not those inside the RfiMaskPipeline. (In python, the argument is 'export'.)
    // FIXME: 'do_export' is a hack for RfiMaskExtractor, which is inside an RfiMaskPipeline, and whose mask is
    // read by the code that launches the chain. It has no other user, except tests. To be revisited.
    //
    // attach_global() is for a transform that reads a global. An earlier transform of the same pipeline must
    // have created it, with the same shape and dtype. If the shape is omitted, then any shape is accepted (see
    // the 'shape' member of the PipelineArray that is returned), and if also T=void, then any dtype.
    //
    // attach_global() with previous_launch=true: the transform gets the values that the global had after the
    // previous launch, and zeros in the first launch. Then the creator must be a LATER transform of the same
    // pipeline, and shape and dtype can't be omitted.

    template<typename T>
    PipelineArray<T> add_scratch(PipelineContext &ctx, const std::string &name, const std::vector<long> &shape)
    { return _declare(ctx, PipelineArrayKind::scratch, name, ksgpu::Dtype::native<T>(), shape); }

    PipelineArray<void> add_scratch(PipelineContext &ctx, const std::string &name, ksgpu::Dtype dtype, const std::vector<long> &shape)
    { return _declare(ctx, PipelineArrayKind::scratch, name, dtype, shape); }

    template<typename T>
    PipelineArray<T> add_pstate(PipelineContext &ctx, const std::string &name, const std::vector<long> &shape)
    { return _declare(ctx, PipelineArrayKind::pstate, name, ksgpu::Dtype::native<T>(), shape); }

    PipelineArray<void> add_pstate(PipelineContext &ctx, const std::string &name, ksgpu::Dtype dtype, const std::vector<long> &shape)
    { return _declare(ctx, PipelineArrayKind::pstate, name, dtype, shape); }

    template<typename T>
    PipelineArray<T> create_global(PipelineContext &ctx, const std::string &name, const std::vector<long> &shape, bool do_export = false)
    { return _declare(ctx, PipelineArrayKind::global, name, ksgpu::Dtype::native<T>(), shape, do_export); }

    PipelineArray<void> create_global(PipelineContext &ctx, const std::string &name, ksgpu::Dtype dtype, const std::vector<long> &shape,
                                      bool do_export = false)
    { return _declare(ctx, PipelineArrayKind::global, name, dtype, shape, do_export); }

    template<typename T>
    PipelineArray<T> attach_global(PipelineContext &ctx, const std::string &name, const std::optional<std::vector<long>> &shape = std::nullopt,
                                   bool previous_launch = false)
    {
        if constexpr (std::is_void_v<T>)
            return _attach(ctx, name, ksgpu::Dtype(), shape, previous_launch);
        else
            return _attach(ctx, name, ksgpu::Dtype::native<T>(), shape, previous_launch);
    }

    PipelineArray<void> attach_global(PipelineContext &ctx, const std::string &name, ksgpu::Dtype dtype,
                                      const std::optional<std::vector<long>> &shape, bool previous_launch = false)
    { return _attach(ctx, name, dtype, shape, previous_launch); }

protected:
    // The checks that launch() makes, for a subclass with another entry point.
    void check_launch_args(const ksgpu::Array<float> &intensity, const ksgpu::Array<uint> &rfi_mask,
                           const PipelineContext &ctx) const;

private:
    // The names of the declared arrays, for each kind. A name that comes twice is an error, which also
    // catches a transform that is used in two contexts, or twice in one chain.
    std::map<PipelineArrayKind, std::set<std::string>> _declared_names;
    void _record_name(PipelineArrayKind kind, const std::string &name);

    // 'do_export' is only used for a global.
    PipelineArray<void> _declare(PipelineContext &ctx, PipelineArrayKind kind, const std::string &name,
                                 ksgpu::Dtype dtype, const std::vector<long> &shape, bool do_export = false);

    // An empty 'dtype' or 'shape' means "any".
    PipelineArray<void> _attach(PipelineContext &ctx, const std::string &name, ksgpu::Dtype dtype,
                                const std::optional<std::vector<long>> &shape, bool previous_launch);
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_TRANSFORM_HPP
