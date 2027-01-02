#include "../../include/pirate/vibe_coded/RfiMaskPipeline.hpp"
#include "../../include/pirate/vibe_coded/rfi_mask.hpp"
#include "../../include/pirate/DedispersionConfig.hpp"
#include "../../include/pirate/DedispersionPlan.hpp"

#include <iostream>
#include <stdexcept>
#include <ksgpu/cuda_utils.hpp>
#include <ksgpu/KernelTimer.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// -------------------------------------------------------------------------------------------------
//
// The downsampling kernel.
//
// Downsamples the intensity to the frequency resolution of the RFI mask. A downsampled sample is the mean of the r channels behind it, which
// are one channel of the mask. So they are either all good, or all masked. If masked, then the output is zero, and the input isn't read, since
// it can be NaN.
//
//   out        shape (nbeams, nfreq_coarse, nt)
//   in         shape (nbeams, nfreq_coarse*r, nt)
//   rfi_mask   shape (nbeams, nfreq_coarse, nt/32)
//
// One warp computes 32 time samples of one output channel, which share one word of the mask. The number of warps per block can be anything.


__global__ void __launch_bounds__(1024)
rfi_mask_downsample_kernel(float *out, const float *in, const uint *rfi_mask, long nfreq_coarse, int r, long nt)
{
    const long f = long(blockIdx.y) * blockDim.y + threadIdx.y;      // output channel
    if (f >= nfreq_coarse)
        return;

    const long fb = blockIdx.z * nfreq_coarse + f;                   // combined index for the beam and the channel
    const long t = 32 * long(blockIdx.x) + threadIdx.x;
    float mean = 0.0f;

    if (rfi_mask_good(rfi_mask + fb*(nt/32), t)) {
        const float *p = in + fb*r*nt + t;
        for (int i = 0; i < r; i++)
            mean += p[i*nt];
        mean /= float(r);
    }

    out[fb*nt + t] = mean;
}


// -------------------------------------------------------------------------------------------------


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
    const dim3 nblocks(nt_padded/32, (nfreq_coarse+31)/32, nbeams);
    const dim3 nthreads(32, 32);

    rfi_mask_downsample_kernel <<< nblocks, nthreads, 0, stream >>>
        (ctx[pa_i_ds].data, ctx.intensity().data, ctx.rfi_mask().data, nfreq_coarse, int(nfreq / nfreq_coarse), nt_padded);

    CUDA_PEEK("rfi_mask_downsample_kernel");

    // Between push_scope() and pop_scope(), ctx.intensity() is the downsampled array.
    ctx.push_scope(pa_i_ds);
    pipeline->launch(ctx, stream);
    ctx.pop_scope();
}


// -------------------------------------------------------------------------------------------------


// For time_selected(): a transform that does nothing.
struct NullTransform : public PipelineTransform
{
    NullTransform(const Params &params) : PipelineTransform("NullTransform", params) { }
    void launch_inner(PipelineContext &ctx, cudaStream_t stream) const override { }
};


void RfiMaskPipeline::time_selected()
{
    const long F = 16384, C = 1024, U = 4096, P = 1024, T = U + P;
    const int niter = 50;

    cout << "\nRfiMaskPipeline::time_selected(): the downsampling\n"
         << "    (nfreq, nfreq_coarse, nt) = (" << F << ", " << C << ", " << T << ")" << endl;

    for (long B: {1L, 4L}) {
        RfiMaskPipeline p({ make_shared<NullTransform> (Params::make_for_timing(U, P)) });
        PipelineContext ctx(p, make_plan_for_timing(B, F, C, U), make_beam_ids_for_timing(B), 0);
        allocate_for_timing(ctx);

        KernelTimer kt(niter, 1);
        fill_for_timing(ctx, kt.streams.at(0));      // every sample is good, so the kernel reads the whole intensity
        long ichunk = 1;
        while (kt.next()) {
            ctx.begin_batch(ichunk++, 0, kt.stream);
            p.launch(ctx, kt.stream);
            ctx.end_batch();
        }

        const double nbytes = 4.0*B*F*T + 4.0*B*C*T + B*C*T/8.0;      // reads and writes each array once
        cout << "    nbeams = " << B << ":  dt = " << (kt.dt * 1.0e3) << " ms,  " << (kt.dt * 1.0e3 / B) << " ms per beam"
             << ",  bandwidth = " << (nbytes / kt.dt / 1.0e9) << " GB/s" << endl;
    }
}


}}  // namespace pirate::vibe_coded
