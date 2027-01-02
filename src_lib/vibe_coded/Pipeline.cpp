#include "../../include/pirate/vibe_coded/Pipeline.hpp"
#include "../../include/pirate/DedispersionConfig.hpp"
#include "../../include/pirate/DedispersionPlan.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>

using namespace std;

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// Helper for _combined_params(): one parameter. 'dst' is its value in the transforms before, and 'src' in the next one, which 'what' describes.
// If the parameter is optional, then zero means that it is not given.
template<typename T>
static void _combine(T &dst, T src, const char *name, bool optional, const string &what)
{
    if (optional && (src == 0))
        return;
    if (optional && (dst == 0))
        dst = src;
    if (dst != src) {
        stringstream ss;
        ss << what << " has the parameter " << name << "=" << src << ", but an earlier transform has " << dst << "; all transforms of a pipeline"
           << " have the same PipelineTransformParams";
        throw runtime_error(ss.str());
    }
}


// The parameters that the transforms have in common. Makes the checks of the constructor.
static PipelineTransform::Params _combined_params(const vector<shared_ptr<PipelineTransform>> &transforms)
{
    if (transforms.empty())
        throw runtime_error("Pipeline: expected at least one transform");

    PipelineTransform::Params ret;

    for (size_t i = 0; i < transforms.size(); i++) {
        string what = "Pipeline: transforms[" + to_string(i) + "]";
        if (!transforms[i])
            throw runtime_error(what + " is an empty pointer");

        what += " (" + transforms[i]->class_name + ")";
        const PipelineTransform::Params &p = transforms[i]->params;

        if (i == 0)
            ret = p;

        // All members of PipelineTransform::Params.
        _combine(ret.nt_unpadded, p.nt_unpadded, "nt_unpadded", false, what);              // optional=false
        _combine(ret.nt_postpadding, p.nt_postpadding, "nt_postpadding", false, what);     // optional=false
        _combine(ret.detrender_nt_node, p.detrender_nt_node, "detrender_nt_node", true, what);                            // optional=true
        _combine(ret.detrender_nfreq_intervals, p.detrender_nfreq_intervals, "detrender_nfreq_intervals", true, what);    // optional=true
        _combine(ret.seed, p.seed, "seed", true, what);                                                                   // optional=true
    }
    return ret;
}


Pipeline::Pipeline(const vector<shared_ptr<PipelineTransform>> &transforms_) :
    PipelineTransform("Pipeline", _combined_params(transforms_)),
    transforms(transforms_)
{
    for (const auto &t: transforms) {
        uses_dedispersion_weights = uses_dedispersion_weights || t->uses_dedispersion_weights;
        uses_dedispersion_kernels = uses_dedispersion_kernels || t->uses_dedispersion_kernels;
        prelude_timescale = max(prelude_timescale, t->prelude_timescale);
    }
}


shared_ptr<DedispersionPlan> Pipeline::make_plan(const DedispersionConfig &config, bool input_freq_descending) const
{
    DedispersionPlan::Params p;
    p.mega_ringbuf = uses_dedispersion_kernels;
    p.gpu_kernels = uses_dedispersion_kernels;
    p.input_freq_descending = input_freq_descending;
    return make_shared<DedispersionPlan> (config, p);
}


void Pipeline::initialize_inner(PipelineContext &ctx)
{
    for (const auto &t: transforms)
        t->initialize(dedispersion_plan, ctx);
}


void Pipeline::launch_inner(PipelineContext &ctx, cudaStream_t stream) const
{
    for (const auto &t: transforms)
        t->launch(ctx, stream);
}


}}  // namespace pirate::vibe_coded
