#ifndef _PIRATE_VIBE_CODED_RFI_MASK_PIPELINE_HPP
#define _PIRATE_VIBE_CODED_RFI_MASK_PIPELINE_HPP

#include <memory>
#include <vector>

#include "Pipeline.hpp"
#include "PipelineTransform.hpp"

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// RfiMaskPipeline: runs a list of transforms at the frequency resolution of the RFI mask, which makes RFI removal much cheaper. It is normally
// an element of a Pipeline. A port of rf_pipelines::wi_sub_pipeline.
//
// The transforms work on a copy of the intensity, downsampled from nfreq to nfreq_coarse channels, and on the same RFI mask as outside. So the
// transforms after the RfiMaskPipeline see what they have masked. But their changes to the intensity are discarded. They can't create or
// attach globals, see PipelineContext::push_scope().
//
// The python docstring (in src_pybind11/pirate_pybind11_vibe_coded.cpp) has more.

struct RfiMaskPipeline : public PipelineTransform
{
    // Throws std::runtime_error if the constructor of Pipeline does, or if a transform has uses_dedispersion_weights=true. (The search needs
    // the data at full resolution.) The initialization throws if nfreq == nfreq_coarse.
    RfiMaskPipeline(const std::vector<std::shared_ptr<PipelineTransform>> &transforms);

    const std::shared_ptr<Pipeline> pipeline;     // has the transforms, and runs them on the downsampled intensity

    void initialize_inner(PipelineContext &ctx) override;
    void launch_inner(PipelineContext &ctx, cudaStream_t stream) const override;

    // Static timing function (called via 'python -m pirate_frb time --vibe'). Times the downsampling.
    static void time_selected();

private:
    RfiMaskPipeline(const std::shared_ptr<Pipeline> &pipeline);     // called by the other constructor

    PipelineArray<float> pa_i_ds;      // set by initialize_inner(): scratch, shape (nbeams, nfreq_coarse, nt_padded): the downsampled intensity
};


}}  // namespace pirate::vibe_coded

#endif  // _PIRATE_VIBE_CODED_RFI_MASK_PIPELINE_HPP
