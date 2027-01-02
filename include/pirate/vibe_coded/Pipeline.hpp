#ifndef _PIRATE_VIBE_CODED_PIPELINE_HPP
#define _PIRATE_VIBE_CODED_PIPELINE_HPP

#include <memory>
#include <vector>

#include "PipelineTransform.hpp"

namespace pirate {

struct DedispersionConfig;     // defined in DedispersionConfig.hpp

namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// Pipeline: a list of transforms, run one after another on the same arrays. It can be anything from RFI removal to a whole search.
//
// It is usually read from a yaml file, in python. The yaml methods are in pirate_frb/vibe_coded/Pipeline.py, and the class docstring
// there describes the file. To run a pipeline, see PipelineContext.hpp.
//
// A Pipeline is itself a transform. If it is an element of another one, then its transforms see the same arrays and globals as if they
// were elements of the outer pipeline. A transform that runs others in a different way can have a Pipeline inside, as RfiMaskPipeline does.

struct Pipeline : public PipelineTransform
{
    // Throws std::runtime_error if the list is empty, if it has an empty pointer, or if two transforms have different Params. An
    // optional parameter can be missing in some of the transforms. Then the pipeline's Params have the value of the others.
    Pipeline(const std::vector<std::shared_ptr<PipelineTransform>> &transforms);

    const std::vector<std::shared_ptr<PipelineTransform>> transforms;     // in the order in which they are launched

    // Makes a dedispersion plan that this pipeline can be initialized with. This takes a second if a transform runs dedispersion kernels,
    // and no time otherwise. (Any other complete plan is fine, too.)
    //
    //   config                  one frequency zone, and time_samples_per_chunk = nt_unpadded. It also has the numbers of beams and batches.
    //   input_freq_descending   whether the first frequency channel of the data is the highest. (The transforms only support true.)
    std::shared_ptr<DedispersionPlan> make_plan(const DedispersionConfig &config, bool input_freq_descending) const;

    void initialize_inner(PipelineContext &ctx) override;
    void launch_inner(PipelineContext &ctx, cudaStream_t stream) const override;
};


}}  // namespace pirate::vibe_coded

#endif  // _PIRATE_VIBE_CODED_PIPELINE_HPP
