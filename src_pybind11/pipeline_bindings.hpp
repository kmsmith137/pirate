#ifndef _PIRATE_PIPELINE_BINDINGS_HPP
#define _PIRATE_PIPELINE_BINDINGS_HPP

// A helper for the python bindings of transforms: pirate_pybind11_pipeline.cpp, pirate_pybind11_vibe_coded.cpp, pirate_pybind11_chimefrb.cpp.

#include <stdexcept>
#include <string>

namespace pirate {
#if 0
}  // editor auto-indent
#endif


// For .def_property_readonly(): the getter of a member of a transform which is only known after PipelineTransform::initialize(), and
// has a meaningless value before. The getter throws an exception then.
template<typename C, typename T>
static inline auto _late(const std::string &name, T C::*member)
{
    return [name, member](const C &self) -> T {
        if (!self.dedispersion_plan)
            throw std::runtime_error(self.class_name + "." + name + " is only known after the transform has been initialized, by constructing"
                                     " a PipelineContext from it (or from the chain that contains it)");
        return self.*member;
    };
}


}  // namespace pirate

#endif  // _PIRATE_PIPELINE_BINDINGS_HPP
