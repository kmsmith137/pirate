#ifndef _PIRATE_CHIMEFRB_TRANSFORM_HPP
#define _PIRATE_CHIMEFRB_TRANSFORM_HPP

#include <string>
#include <initializer_list>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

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
// Writing the layout twice -- once to add up a size, once to carve -- is what this replaces;
// the two drifting apart was a standing hazard, and for a CONDITIONAL layout (GpuClipperBase,
// whose pieces depend on axis and on (Df,Dt)) it meant writing the same conditionals twice in
// two different forms.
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
// (nbeams, nfreq, ntime) block of intensity and its RFI mask, in place, on the GPU.
//
// The RFI mask is bit-packed, with one bit per (beam, mask channel, time sample): see
// rfi_mask.hpp. It has nfreq_rfi channels, which can be fewer than nfreq. Each mask channel
// then covers nfreq/nfreq_rfi consecutive channels of the intensity.
//
// The base class owns the part of the interface that is the same for every transform: the
// array geometry, the scratch size, and launch(), which checks its arguments and then calls
// the virtual launch_checked(). A C++ subclass overrides launch_checked() in C++ (the five
// ported RFI transforms); a python subclass overrides it in python, through a pybind11
// trampoline in src_pybind11/pirate_pybind11_chimefrb.cpp (the two pipeline classes,
// ExamplePythonTransform, and whatever a user writes). Which of the two arrays a transform
// modifies is the transform's business, stated in its docstring.
//
// The python side of the interface is in two python files: what every transform shares
// (the stream=None / scratch=None conventions of launch(), the yaml key check, __repr__)
// is injected onto this class from pirate_frb/chimefrb/cpp_transforms.py; what a
// transform WRITTEN in python needs (its constructor, the methods it defines, the hook the
// trampoline calls) is the plain python subclass GpuPythonTransform in
// pirate_frb/chimefrb/GpuPythonTransform.py, which is the class python authors derive
// from. See notes/chimefrb.md for the porting rules the chimefrb classes follow.

struct GpuTransform
{
    // 'name' is the class name as python sees it, and prefixes every message this class
    // throws ("GpuStdDevClipper: ...", "MyTransform.launch(): ..."). A C++ subclass passes
    // its own name; the python side passes type(self).__name__.
    //
    // Throws std::runtime_error on nbeams, nfreq, nfreq_rfi or ntime < 1, if nfreq is not a
    // multiple of nfreq_rfi, if ntime is not a multiple of 32, or on scratch_nelts < 0.
    GpuTransform(const std::string &name, long nbeams, long nfreq, long nfreq_rfi, long ntime,
                 long scratch_nelts);
    virtual ~GpuTransform() = default;

    const std::string name;
    const long nbeams;
    const long nfreq;        // channels of the intensity
    const long nfreq_rfi;    // channels of the RFI mask, a divisor of nfreq
    const long ntime;        // time samples, a multiple of 32

    // The CUDA device that was current when the transform was constructed. A transform
    // allocates its GPU memory then, so it can only run there, and launch() throws if another
    // device is current. Note that the current device is per thread, and that a new thread
    // starts on device 0.
    const int cuda_device_id;
    // Float32 scratch elements launch() needs; may be 0. NOT const, but treat it as if it
    // were: the constructor sets it -- either from its argument, or, for a subclass that
    // lays out its own workspace, by running that layout in sizing mode (see ScratchLayout)
    // once the members it depends on exist -- and nothing changes it afterwards. A subclass
    // assigning it in its body bypasses the constructor's "scratch_nelts >= 0" check, which
    // is harmless: ScratchLayout::nelts() cannot be negative.
    long scratch_nelts;

    // launch(): check that the current device is cuda_device_id, and the arguments, then call
    // launch_checked(). Asynchronous on 'stream'; nothing synchronizes. Note: stream=NULL is
    // allowed, but is not the default.
    //
    //   intensity  shape (nbeams, nfreq, ntime), float32, fully contiguous, in GPU memory.
    //
    //   rfi_mask   shape (nbeams, nfreq_rfi, ntime/32), uint32, fully contiguous, in GPU
    //              memory. The format is in rfi_mask.hpp: a SET bit means good data. The
    //              intensity at a masked sample can be anything, including NaN.
    //
    //   scratch    1-d, fully contiguous, in GPU memory, with at least scratch_nelts
    //              elements. May be any array, even an empty one, when scratch_nelts == 0.
    //              Contents on entry are ignored and on exit are garbage. The CALLER is
    //              responsible for passing a 128-byte-aligned array (this is not checked): the
    //              sub-arrays a transform carves out of it are aligned relative to its base, so a
    //              misaligned base misaligns them all.
    //
    //   stream     CUDA stream.
    //
    // No two of the three arrays may overlap. The intensity and the mask may both be modified
    // in place, as the subclass sees fit. A failed check throws std::runtime_error with a
    // message that names the transform and says what was expected and what was received.
    void launch(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                ksgpu::Array<float> &scratch, cudaStream_t stream) const;

    // launch_checked(): the computation. Called by launch() after the checks above, with
    // 'scratch' cut to exactly scratch_nelts elements (an empty array when that is 0). May
    // assume everything launch() checked, and must launch asynchronously on 'stream'.
    virtual void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                                ksgpu::Array<float> &scratch, cudaStream_t stream) const = 0;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_TRANSFORM_HPP
