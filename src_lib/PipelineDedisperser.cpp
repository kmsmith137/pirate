#include "../include/pirate/PipelineDedisperser.hpp"
#include "../include/pirate/CudaStreamPool.hpp"
#include "../include/pirate/Dedisperser.hpp"
#include "../include/pirate/DedispersionPlan.hpp"

#include <sstream>
#include <stdexcept>

using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif


PipelineDedisperser::PipelineDedisperser(const Params &params_, bool unweighted_dd_variance_) :
    PipelineTransform("PipelineDedisperser", params_),
    unweighted_dd_variance(unweighted_dd_variance_)
{
    uses_dedispersion_weights = true;
    uses_dedispersion_kernels = true;
}


void PipelineDedisperser::initialize_inner(PipelineContext &ctx)
{
    // (PipelineTransform::initialize() has checked that the plan has kernels, for data with the highest frequency first.)

    const shared_ptr<CudaStreamPool> &pool = ctx.pool_for_copy_streams;
    if (!pool)
        throw runtime_error(class_name + ": the PipelineContext has no streams for copies between GPU and host. Pass a CudaStreamPool to its"
                            " constructor (the argument pool_for_copy_streams)");

    if (dedispersion_plan->dtype != Dtype::native<float>()) {
        stringstream ss;
        ss << class_name << ": expected a dedispersion config with dtype float32, which is the dtype of the intensity, got " << dedispersion_plan->dtype;
        throw runtime_error(ss.str());
    }

    GpuDedisperser::Params dd_params;
    dd_params.plan = dedispersion_plan;
    dd_params.cuda_device_id = cuda_device_id;
    dd_params.g2h_stream = pool->g2h_stream;
    dd_params.dd_h2g_stream = pool->low_priority_h2g_stream;
    dd_params.et_h2g_stream = pool->high_priority_h2g_stream;
    dd_params.shared_host_allocator = true;     // other threads can use the host allocator of PipelineContext::allocate()
    dd_params.unweighted_dd_variance = unweighted_dd_variance;

    dd = GpuDedisperser::create(dd_params);
    resource_tracker += dd->resource_tracker;

    pa_weights = attach_tree_arrays<float> (ctx, "snrmap_weights");
    pa_coarse_snr = create_tree_arrays<void> (ctx, "coarse_snr");
    pa_argmax_token = create_tree_arrays<uint> (ctx, "argmax_token");
    if (unweighted_dd_variance)
        pa_unweighted_dd_variance = create_tree_arrays<float> (ctx, "unweighted_dd_variance");
}


void PipelineDedisperser::allocate_inner(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator)
{
    dd->allocate(gpu_allocator, host_allocator);
}


// Helper for launch_inner(): the arrays of the current batch.
template<typename T>
static vector<Array<T>> _get_arrays(const PipelineContext &ctx, const vector<PipelineArray<T>> &v)
{
    vector<Array<T>> ret;
    for (const PipelineArray<T> &a: v)
        ret.push_back(ctx[a]);
    return ret;
}


void PipelineDedisperser::launch_inner(PipelineContext &ctx, cudaStream_t stream) const
{
    // The GpuDedisperser keeps the batches apart itself. Its rules for the order and the streams of the launches are those of the context.
    Array<float> input = ctx.intensity().slice(2, 0, nt_unpadded);     // without the postpadding

    dd->launch(input, _get_arrays(ctx, pa_weights), _get_arrays(ctx, pa_coarse_snr), _get_arrays(ctx, pa_argmax_token),
               _get_arrays(ctx, pa_unweighted_dd_variance), ctx.ichunk, ctx.ibatch, stream);
}


}  // namespace pirate
