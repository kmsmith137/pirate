#ifndef _PIRATE_CHIMEFRB_TRANSFORM_HPP
#define _PIRATE_CHIMEFRB_TRANSFORM_HPP

#include <map>
#include <set>
#include <string>
#include <vector>
#include <optional>
#include <initializer_list>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "PipelineContext.hpp"
#include "../constants.hpp"   // bytes_per_gpu_cache_line
#include "../inlines.hpp"     // align_up()

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// A transform that needs per-launch workspace carves it out of the caller's 'scratch'
// array, one sub-array after another (see ScratchLayout below). Each sub-array starts on a
// 128-byte boundary -- constants::bytes_per_gpu_cache_line, the alignment the GPU wants for
// a coalesced load, and the one BumpAllocator and SlabAllocator hand out -- so a sub-array
// of 'nelts' float32 elements OCCUPIES this many. ScratchLayout::carve() is the only caller
// in C++; the twin of this function on the python side, for containers written in python,
// is padded_scratch_nelts() in pirate_frb/chimefrb/utils.py.
inline long padded_scratch_nelts(long nelts)
{
    return align_up(nelts, constants::bytes_per_gpu_cache_line / long(sizeof(float)));
}


// ScratchLayout: the cursor a transform uses to lay out its per-launch workspace inside the
// caller's 'scratch' array. It runs in two modes, so that a transform can describe its
// layout ONCE and have both the size and the sub-arrays come out of that one description:
//
//   ScratchLayout lay;                  // SIZING: carve() returns an empty Array and only
//   my_layout(lay);                     //   advances nelts(). Use it in the constructor,
//   scratch_nelts = lay.nelts();        //   where there is no array yet.
//
//   ScratchLayout lay(scratch);         // CARVING: carve() returns views into 'scratch'.
//   Scratch s = my_layout(lay);         //   Use it in launch_checked().
//
// Writing the layout once is the point: a size added up separately from the carving could
// drift away from it, and a CONDITIONAL layout (GpuClipperBase, whose pieces depend on axis and
// on (Df,Dt)) would need the same conditionals written twice, in two different forms.
//
// The layout function must be a function of the transform's const members only, or the two
// passes can disagree; launch_checked() should assert nelts() == scratch_nelts to pin that.

class ScratchLayout
{
public:
    ScratchLayout() = default;                                  // sizing mode
    explicit ScratchLayout(ksgpu::Array<float> &scratch);        // carving mode

    // The next sub-array of the given shape, starting on a 128-byte boundary. In sizing mode
    // the result is an EMPTY Array -- assign it, do not dereference it.
    ksgpu::Array<float> carve(std::initializer_list<long> shape);

    // The same, for a sub-array of uint32 words, such as a bit-packed RFI mask (rfi_mask.hpp).
    // A word takes the space of one float32 element.
    ksgpu::Array<uint> carve_words(std::initializer_list<long> shape);

    // Float32 elements consumed so far, padding included. After the layout function has run
    // in sizing mode, this is the transform's scratch_nelts.
    long nelts() const { return _pos; }

private:
    ksgpu::Array<float> _scratch;    // empty in sizing mode
    bool _carving = false;
    long _pos = 0;
};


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
// that needs them throws an exception then.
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
    // 'class_name' is the class name as python sees it, and prefixes every message this class
    // throws ("GpuStdDevClipper: ...", "MyTransform.launch(): ..."). A C++ subclass passes
    // its own name; the python side passes type(self).__name__.
    //
    // Throws std::runtime_error on nbeams, nfreq or nfreq_rfi < 1, if nfreq is not a multiple
    // of nfreq_rfi, and on whatever checked_nt_padded() below throws on.
    GpuTransform(const std::string &class_name, long nbeams, long nfreq, long nfreq_rfi,
                 long nt_unpadded, long nt_postpadding);
    virtual ~GpuTransform() = default;

    const std::string class_name;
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
    //               constructed from the chain that contains it. The caller sets ctx.beam_ids and ctx.t0
    //               before each launch of the chain.
    //
    // The intensity and the mask must not overlap, and may both be modified in place, as the subclass sees
    // fit. A failed check throws std::runtime_error with a message that names the transform and says what
    // was expected and what was received.
    void launch(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask, PipelineContext &ctx,
                cudaStream_t stream) const;

    // launch_checked(): the computation. Called by launch() after the checks above. Must launch
    // asynchronously on 'stream'.
    virtual void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                PipelineContext &ctx, cudaStream_t stream) const;

    // declare_arrays(): declares the arrays that the transform needs in 'ctx', by calling the methods
    // below, and keeps the PipelineArrays that they return. Called once, by the PipelineContext
    // constructor, in the order in which the transforms of a chain are launched. A transform that needs no
    // arrays doesn't override it.
    virtual void declare_arrays(PipelineContext &ctx);

    // To be called from declare_arrays(). Shapes include the beam axis, and dimensions can be zero.
    // Within one transform and one kind of array, names must be unique. If T=void, then call the version
    // with a runtime 'dtype'.
    //
    // attach_global() is for a transform that reads a global. An earlier transform of the same pipeline must
    // have created it, with the same shape and dtype. If the shape is omitted, then any shape is accepted (see
    // the 'shape' member of the PipelineArray that is returned), and if also T=void, then any dtype.

    template<typename T>
    PipelineArray<T> add_scratch(PipelineContext &ctx, const std::string &name, const std::vector<long> &shape)
    { return _declare(ctx, PipelineArrayKind::scratch, name, ksgpu::Dtype::native<T>(), shape); }

    template<typename T>
    PipelineArray<T> add_scratch(PipelineContext &ctx, const std::string &name, ksgpu::Dtype dtype, const std::vector<long> &shape)
    { return _declare(ctx, PipelineArrayKind::scratch, name, dtype, shape); }

    template<typename T>
    PipelineArray<T> add_pstate(PipelineContext &ctx, const std::string &name, const std::vector<long> &shape)
    { return _declare(ctx, PipelineArrayKind::pstate, name, ksgpu::Dtype::native<T>(), shape); }

    template<typename T>
    PipelineArray<T> add_pstate(PipelineContext &ctx, const std::string &name, ksgpu::Dtype dtype, const std::vector<long> &shape)
    { return _declare(ctx, PipelineArrayKind::pstate, name, dtype, shape); }

    template<typename T>
    PipelineArray<T> create_global(PipelineContext &ctx, const std::string &name, const std::vector<long> &shape)
    { return _declare(ctx, PipelineArrayKind::global, name, ksgpu::Dtype::native<T>(), shape); }

    template<typename T>
    PipelineArray<T> create_global(PipelineContext &ctx, const std::string &name, ksgpu::Dtype dtype, const std::vector<long> &shape)
    { return _declare(ctx, PipelineArrayKind::global, name, dtype, shape); }

    template<typename T>
    PipelineArray<T> attach_global(PipelineContext &ctx, const std::string &name, const std::optional<std::vector<long>> &shape = std::nullopt)
    {
        if constexpr (std::is_void_v<T>)
            return _attach(ctx, name, ksgpu::Dtype(), shape);
        else
            return _attach(ctx, name, ksgpu::Dtype::native<T>(), shape);
    }

    template<typename T>
    PipelineArray<T> attach_global(PipelineContext &ctx, const std::string &name, ksgpu::Dtype dtype, const std::optional<std::vector<long>> &shape)
    { return _attach(ctx, name, dtype, shape); }

    // ---------------------------------------------------------------------------------------------
    //
    // TEMPORARY: the bridge, for the C++ transforms that don't override declare_arrays() and
    // launch_checked() yet. Such a transform says how much scratch and pstate it needs, in units of float32
    // elements, and overrides legacy_launch_checked(). The default declare_arrays() declares these arrays,
    // and the default launch_checked() passes them on.
    //
    // If uses_variance_estimates is true (the two mask fillers), then there is also a pstate array of shape
    // (nbeams, 3, nfreq), the 'bonsai_varest' argument of legacy_launch_checked(), which is copied to a
    // global of the same name after each launch.

    GpuTransform(const std::string &class_name, long nbeams, long nfreq, long nfreq_rfi,
                 long nt_unpadded, long nt_postpadding, long scratch_nelts, long pstate_nelts,
                 bool uses_variance_estimates = false);

    long scratch_nelts = 0;
    long pstate_nelts = 0;
    const bool uses_variance_estimates = false;

    PipelineArray<float> pa_legacy_scratch;    // shape (scratch_nelts,)
    PipelineArray<float> pa_legacy_pstate;     // shape (pstate_nelts,)
    PipelineArray<float> pa_state;             // shape (nbeams, 3, nfreq)
    PipelineArray<float> pa_legacy_varest;     // the global, same shape

    virtual void legacy_launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                       ksgpu::Array<float> &bonsai_varest, ksgpu::Array<float> &pstate,
                                       ksgpu::Array<float> &scratch, long beam_id, long t0,
                                       cudaStream_t stream) const;

    // End of the bridge.
    // ---------------------------------------------------------------------------------------------

protected:
    // The checks that launch() makes, for a subclass with another entry point.
    void check_launch_args(const ksgpu::Array<float> &intensity, const ksgpu::Array<uint> &rfi_mask,
                           const PipelineContext &ctx) const;

private:
    // The names of the declared arrays, for each kind. A name that comes twice is an error, which also
    // catches a transform that is used in two contexts, or twice in one chain.
    std::map<PipelineArrayKind, std::set<std::string>> _declared_names;
    void _record_name(PipelineArrayKind kind, const std::string &name);

    PipelineArray<void> _declare(PipelineContext &ctx, PipelineArrayKind kind, const std::string &name,
                                 ksgpu::Dtype dtype, const std::vector<long> &shape);

    // An empty 'dtype' or 'shape' means "any".
    PipelineArray<void> _attach(PipelineContext &ctx, const std::string &name, ksgpu::Dtype dtype,
                                const std::optional<std::vector<long>> &shape);
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_TRANSFORM_HPP
