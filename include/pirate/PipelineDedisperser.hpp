#ifndef _PIRATE_PIPELINE_DEDISPERSER_HPP
#define _PIRATE_PIPELINE_DEDISPERSER_HPP

#include <memory>
#include <vector>

#include "PipelineTransform.hpp"

namespace pirate {
#if 0
}  // editor auto-indent
#endif

struct GpuDedisperser;   // defined in Dedisperser.hpp


// PipelineDedisperser: the dedisperser, as the last transform of a chain. A thin wrapper around GpuDedisperser, which does all the computation.
//
// It reads the intensity (the chunk, without its postpadding), and changes neither the intensity nor the RFI mask. It doesn't look at the mask: an
// earlier transform must have replaced the masked samples, by noise or by 0.
//
// Globals (one per dedispersion tree, see PipelineTransform::create_tree_arrays()):
//
//   - Attaches "snrmap_weights", the peak-finding weights, which an earlier transform creates.
//   - Creates "coarse_snr" and "argmax_token".
//   - Creates "unweighted_dd_variance", if the constructor argument is true.
//
// The PipelineContext must have a CudaStreamPool (PipelineContext::pool_for_copy_streams), whose copy streams the GpuDedisperser uses.
//
// The python docstring (in src_pybind11/pirate_pybind11_pipeline.cpp) has more.

struct PipelineDedisperser : public PipelineTransform
{
    // The initialization throws std::runtime_error, if the context has no pool_for_copy_streams, if the dtype of the dedispersion config isn't
    // float32 (the dtype of the intensity), or if the constructor of GpuDedisperser does.
    PipelineDedisperser(const Params &params, bool unweighted_dd_variance);

    const bool unweighted_dd_variance;      // see GpuDedisperser::Params::unweighted_dd_variance

    std::shared_ptr<GpuDedisperser> dd;     // empty before initialize()

    void initialize_inner(PipelineContext &ctx) override;
    void allocate_inner(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator) override;
    void launch_inner(PipelineContext &ctx, cudaStream_t stream) const override;

private:
    // Globals. Length ntrees, except the last one, which is empty if unweighted_dd_variance=false.
    std::vector<PipelineArray<float>> pa_weights;
    std::vector<PipelineArray<void>> pa_coarse_snr;
    std::vector<PipelineArray<uint>> pa_argmax_token;
    std::vector<PipelineArray<float>> pa_unweighted_dd_variance;
};


}  // namespace pirate

#endif  // _PIRATE_PIPELINE_DEDISPERSER_HPP
