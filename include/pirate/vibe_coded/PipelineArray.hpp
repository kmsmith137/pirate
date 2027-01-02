#ifndef _PIRATE_VIBE_CODED_PIPELINE_ARRAY_HPP
#define _PIRATE_VIBE_CODED_PIPELINE_ARRAY_HPP

#include <string>
#include <vector>
#include <type_traits>
#include <ksgpu/Dtype.hpp>

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// PipelineArray: the description of one array in a PipelineContext (PipelineContext.hpp). It holds no
// memory: the array itself is ctx[a], and has shape (nbeams, *shape_per_beam).
//
// A transform gets its PipelineArrays from PipelineTransform::create_array() and attach_global(), which it
// calls in initialize_inner(), and keeps them as members.
//
// If T=void, the datatype is only known at runtime (as in ksgpu::Array).

template<typename T>
struct PipelineArray
{
    bool is_global = false;        // see PipelineContext.hpp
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


}}  // namespace pirate::vibe_coded

#endif  // _PIRATE_VIBE_CODED_PIPELINE_ARRAY_HPP
