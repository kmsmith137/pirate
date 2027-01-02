#include "../../include/pirate/vibe_coded/RfiMaskPipeline.hpp"
#include "../../include/pirate/DedispersionConfig.hpp"
#include "../../include/pirate/DedispersionPlan.hpp"

#include <stdexcept>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


RfiMaskPipeline::RfiMaskPipeline(const vector<shared_ptr<PipelineTransform>> &transforms) :
    RfiMaskPipeline(make_shared<Pipeline> (transforms))     // the constructor of Pipeline checks the transforms
{ }


RfiMaskPipeline::RfiMaskPipeline(const shared_ptr<Pipeline> &pipeline_) :
    PipelineTransform("RfiMaskPipeline", pipeline_->params),
    pipeline(pipeline_)
{
    for (const auto &t: pipeline->transforms)
        if (t->uses_dedispersion_weights)
            throw runtime_error("RfiMaskPipeline: " + t->class_name + " is a part of the search (it has uses_dedispersion_weights=True), which needs"
                                " the data at full resolution, so it must come after the RfiMaskPipeline, not inside");

    prelude_timescale = pipeline->prelude_timescale;
}


void RfiMaskPipeline::initialize_inner(PipelineContext &ctx)
{
    if (nfreq == nfreq_coarse)
        throw runtime_error("RfiMaskPipeline: nfreq == nfreq_coarse == " + to_string(nfreq) + " is not supported. The pipeline would only copy"
                            " the intensity, and would still discard the transforms' changes to it. Use a Pipeline if you do not need the downsampling");
    if (nfreq_coarse % 32)
        throw runtime_error("RfiMaskPipeline: nfreq_coarse=" + to_string(nfreq_coarse) + " must be a multiple of 32, the output tile of"
                            " GpuWiDownsamplingKernel");

    downsampler = make_unique<GpuWiDownsamplingKernel> (nfreq / nfreq_coarse, 1, false);      // Dt=1, transpose=false

    // Must be declared before the transforms are initialized.
    pa_i_ds = create_array<float> (ctx, "i_ds", {nfreq_coarse, nt_padded}, false, false);     // is_global=false, persistent=false

    // The transforms get the downsampled data. None of them runs dedispersion kernels, so a minimal plan is enough.
    DedispersionConfig config = dedispersion_plan->config;
    config.zone_nfreq = config.zone_nfreq_coarse;
    shared_ptr<DedispersionPlan> plan = make_shared<DedispersionPlan> (config, DedispersionPlan::Params::minimal());

    ctx.push_scope(pa_i_ds);      // the transforms get another intensity
    pipeline->initialize(plan, ctx);
    ctx.pop_scope();
}


void RfiMaskPipeline::launch_inner(PipelineContext &ctx, cudaStream_t stream) const
{
    Array<float> i_ds = ctx[pa_i_ds];
    Array<float> no_weights;      // we don't need the number of good samples in each downsampled sample
    downsampler->launch_masked(i_ds, no_weights, ctx.intensity(), ctx.rfi_mask(), stream);

    // Between push_scope() and pop_scope(), ctx.intensity() is the downsampled array.
    ctx.push_scope(pa_i_ds);
    pipeline->launch(ctx, stream);
    ctx.pop_scope();
}


}}  // namespace pirate::vibe_coded
