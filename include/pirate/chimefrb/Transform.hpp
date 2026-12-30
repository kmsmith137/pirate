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
// rfi_mask.hpp. It has nfreq_rfi channels, which can be fewer than nfreq. Each mask channel
// then covers nfreq/nfreq_rfi consecutive channels of the intensity.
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
    // All transforms of a chain get the same Params, with one exception: the transforms inside an RfiMaskPipeline have
    // nfreq = nfreq_rfi.
    //
    // The python name is pirate_frb.chimefrb.GpuTransformParams.
    struct Params
    {
        // The block, see above. All five must be set.
        long nbeams = 0;
        long nfreq = 0;                        // channels of the intensity
        long nfreq_rfi = 0;                    // channels of the RFI mask, a divisor of nfreq
        long nt_unpadded = 0;                  // time samples of the block proper, a positive multiple of 32
        long nt_postpadding = 0;               // time samples after them, a multiple of 32 (0 is allowed)

        // The rest is optional. The default (null or zero) means "not given", and then a transform that needs the
        // parameter throws an exception in its constructor.

        double dt_sample = 0.0;                // length of a time sample, in seconds

        // The parameters of the search. The frequencies of the channels are also from here. (It also has the length of a time
        // sample, which must agree with dt_sample.)
        std::shared_ptr<const DedispersionConfig> dedispersion_config;

        // The splines that the chain's joint detrenders fit (JointSplineFit.hpp has the definition). Either both are given, or
        // neither.
        long detrender_nt_node = 0;            // time samples between the nodes of the splines in time
        long detrender_nfreq_intervals = 0;    // intervals of the splines in frequency

        // Selects the random numbers that replace masked samples.
        uint64_t seed = 0;

        // For the constructor of a transform that needs an optional parameter: these throw std::runtime_error if it is
        // missing. The transform's 'class_name' is for the message.
        //
        // get_dt_sample() also throws if dt_sample is negative, infinite or NaN. get_freq_range() returns the (lowest, highest)
        // frequency of the band, in MHz. It is for transforms that assume nfreq channels of equal width, so it also throws if
        // the dedispersion config has other channels.
        double get_dt_sample(const std::string &class_name) const;
        std::pair<double,double> get_freq_range(const std::string &class_name) const;
        uint64_t get_seed(const std::string &class_name) const;
        void require_detrender(const std::string &class_name) const;

        // For the constructor of a transform whose mask must have the resolution of the intensity: throws
        // std::runtime_error if nfreq != nfreq_rfi.
        void require_full_resolution_mask(const std::string &class_name) const;

        // For the time_selected() functions: this block, and CHIME's values for everything else.
        static Params make_for_timing(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded, long nt_postpadding);
    };

    // 'class_name' is the class name as python sees it, and prefixes every message this class
    // throws ("GpuStdDevClipper: ...", "MyTransform.launch(): ..."). A C++ subclass passes
    // its own name; the python side passes type(self).__name__.
    //
    // Throws std::runtime_error on nbeams, nfreq or nfreq_rfi < 1, if nfreq is not a multiple
    // of nfreq_rfi, if only one of the two detrender parameters is given (or if one is negative), if
    // dt_sample and the dedispersion config disagree about the length of a time sample, and on
    // whatever checked_nt_padded() below throws on.
    GpuTransform(const std::string &class_name, const Params &params);
    virtual ~GpuTransform() = default;

    const std::string class_name;
    const Params params;

    // The first five are copies of members of 'params'.
    const long nbeams;
    const long nfreq;            // channels of the intensity
    const long nfreq_rfi;        // channels of the RFI mask, a divisor of nfreq
    const long nt_unpadded;      // time samples of the block proper, a positive multiple of 32
    const long nt_postpadding;   // time samples after them, a multiple of 32 (may be 0)
    const long nt_padded;        // nt_unpadded + nt_postpadding: the arrays' time length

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
    //   rfi_mask    shape (nbeams, nfreq_rfi, nt_padded/32), uint32, fully contiguous, in GPU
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
