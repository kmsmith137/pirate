#include "../../include/pirate/chimefrb/ClipperBase.hpp"
#include "../../include/pirate/chimefrb/WiDownsamplingKernel.hpp"
#include "../../include/pirate/vibe_coded/WrmsKernel.hpp"
#include "../../include/pirate/rfi_mask_inlines.hpp"
#include "../../include/pirate/inlines.hpp"   // xdiv()
#include "../../include/pirate/utils.hpp"   // check_gpu_array()

#include <sstream>
#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif

using namespace vibe_coded;     // GpuWrmsKernel


// -------------------------------------------------------------------------------------------------
//
// Constructor helpers. _checked_params() runs the clipper's argument checks and returns
// 'params', so that the constructor can call it as an argument of the PipelineTransform
// constructor -- i.e. before any member is initialized, since a base class is
// initialized first. That ordering is load-bearing: T_ds divides by Dt, so a Dt
// of 0 has to be rejected before it is computed.


static const PipelineTransform::Params &_checked_params(const char *class_name, const PipelineTransform::Params &params, long Df, long Dt,
                                                        long niter, double iter_sigma)
{
    // The time geometry is checked first, since the last check below needs nt_padded.
    const long nt_padded = PipelineTransform::checked_nt_padded(class_name, params.nt_unpadded, params.nt_postpadding);

    if (Df < 1)
        throw runtime_error(string(class_name) + ": expected Df >= 1");
    if (Dt < 1)
        throw runtime_error(string(class_name) + ": expected Dt >= 1");
    if (niter < 1)
        throw runtime_error(string(class_name) + ": expected niter >= 1 (niter counts total"
                            " passes, so niter=1 means no refinement)");
    if (iter_sigma < 0.0)
        throw runtime_error(string(class_name) + ": expected iter_sigma >= 0");

    // One uniform rule at every axis and every (Df,Dt). The 32 is GpuWiDownsamplingKernel's
    // output tile size and the clip kernels' warp width. It is slightly stronger than
    // strictly necessary -- ClipperAxis::TIME and ::NONE at (Df,Dt)=(1,1) run no downsampler,
    // and so need only nt_padded % 32 == 0 -- but one rule is worth more than the extra
    // freedom, since the tests compare axes against each other on the same geometry. (The rule for
    // nfreq is in GpuClipperBase::initialize_inner().)
    if (nt_padded % (32*Dt)) {
        stringstream ss;
        ss << class_name << ": expected nt_padded divisible by 32*Dt, got nt_padded=" << nt_padded << " and Dt=" << Dt;
        throw runtime_error(ss.str());
    }

    return params;
}


static long _wrms_L(ClipperAxis axis, long F_ds, long T_ds)
{
    switch (axis) {
        case ClipperAxis::TIME: return T_ds;
        case ClipperAxis::FREQ: return F_ds;
        case ClipperAxis::NONE: return F_ds * T_ds;
    }
    throw runtime_error("GpuClipperBase: bad ClipperAxis");
}


static long _wrms_R(ClipperAxis axis, long B, long F_ds, long T_ds)
{
    switch (axis) {
        case ClipperAxis::TIME: return B * F_ds;
        case ClipperAxis::FREQ: return B * T_ds;
        case ClipperAxis::NONE: return B;
    }
    throw runtime_error("GpuClipperBase: bad ClipperAxis");
}


GpuClipperBase::GpuClipperBase(const char *class_name_, const Params &params_, ClipperAxis axis_, long Df_, long Dt_,
                               long niter_, double iter_sigma_, bool two_pass_) :
    PipelineTransform(class_name_, _checked_params(class_name_, params_, Df_, Dt_, niter_, iter_sigma_)),
    axis(axis_), Df(Df_), Dt(Dt_),
    niter(niter_), iter_sigma(iter_sigma_), two_pass(two_pass_),
    T_ds(xdiv(nt_padded, Dt_))
{ }


// -------------------------------------------------------------------------------------------------
//
// clipper_transpose_kernel: transposes an intensity array and its bit-packed RFI mask, from
// (frequency, time) to (time, frequency). The output mask has one bit per frequency channel, 32
// channels per word, so that GpuWrmsKernel::launch_masked() can read one time sample as a row.
//
// One block per 32-by-32 tile, with one warp per input channel, and then one warp per output
// time sample. The tile goes through shared memory. Each warp writes one word of the output mask,
// the bits of its 32 lanes, so no two warps write the same word.
//
// The intensity is copied as it is at masked samples too, NaN included.


__global__ void __launch_bounds__(1024)
clipper_transpose_kernel(float *out_i, uint *out_mask, const float *in_i, const uint *in_mask,
                         long F, long T)
{
    // The 33 avoids shared-memory bank conflicts, in the column-wise read below.
    __shared__ float tile_i[32][33];
    __shared__ uint tile_m[32];           // one word per input channel, one bit per time sample

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    const long t_tile = blockIdx.x;
    const long f_tile = blockIdx.y;
    const long b = blockIdx.z;
    const long nwt = T / 32;              // words per channel of the input mask
    const long nwf = F / 32;              // words per time sample of the output mask

    // Apply per-block pointer offsets.
    //   in_i:      (B, F, T) contiguous    ->  (32, 32), strides (T, 1)
    //   in_mask:   (B, F, nwt) contiguous  ->  (32,), stride nwt
    //   out_i:     (B, T, F) contiguous    ->  (32, 32), strides (F, 1)
    //   out_mask:  (B, T, nwf) contiguous  ->  (32,), stride nwf
    in_i += (b*F + 32*f_tile)*T + 32*t_tile;
    in_mask += (b*F + 32*f_tile)*nwt + t_tile;
    out_i += (b*T + 32*t_tile)*F + 32*f_tile;
    out_mask += (b*T + 32*t_tile)*nwf + f_tile;

    // Here, 'warp' is a channel, and 'lane' is a time sample.
    tile_i[warp][lane] = in_i[warp*T + lane];

    if (lane == 0)
        tile_m[warp] = in_mask[warp*nwt];

    __syncthreads();

    // From here on, 'warp' is a time sample, and 'lane' is a channel.
    out_i[warp*F + lane] = tile_i[lane][warp];

    const uint bits = __ballot_sync(0xffffffffU, (tile_m[lane] >> warp) & 1U);

    if (lane == 0)
        out_mask[warp*nwf] = bits;
}


static void _launch_transpose(Array<float> &out_i, Array<uint> &out_mask,
                              const Array<float> &in_i, const Array<uint> &in_mask,
                              cudaStream_t stream)
{
    xassert_eq(in_i.ndim, 3);

    const long B = in_i.shape[0];
    const long F = in_i.shape[1];
    const long T = in_i.shape[2];

    xassert_divisible(F, 32);
    xassert_divisible(T, 32);

    const string where = "GpuClipperBase::_launch_transpose()";
    check_gpu_array(in_i, {B, F, T}, "in_i", where);
    check_gpu_array(in_mask, {B, F, T/32}, "in_mask", where);
    check_gpu_array(out_i, {B, T, F}, "out_i", where);
    check_gpu_array(out_mask, {B, T, F/32}, "out_mask", where);

    const dim3 nblocks(T/32, F/32, B);
    const dim3 nthreads(32, 32);

    clipper_transpose_kernel <<< nblocks, nthreads, 0, stream >>>
        (out_i.data, out_mask.data, in_i.data, in_mask.data, F, T);

    CUDA_PEEK("clipper_transpose_kernel");
}


// -------------------------------------------------------------------------------------------------
//
// The statistic: steps 1-2 of the comment in ClipperBase.hpp.


void GpuClipperBase::initialize_inner(PipelineContext &ctx)
{
    if (nfreq != nfreq_coarse)
        throw runtime_error(class_name + ": the transform needs an RFI mask with one channel per channel of the intensity, got nfreq=" + to_string(nfreq)
                            + " and nfreq_coarse=" + to_string(nfreq_coarse) + "."
                            " Put it inside an RfiMaskPipeline, which runs its transforms at nfreq_coarse channels");

    if (nfreq % (32*Df)) {
        stringstream ss;
        ss << class_name << ": expected nfreq divisible by 32*Df, got nfreq=" << nfreq << " and Df=" << Df;
        throw runtime_error(ss.str());
    }

    F_ds = xdiv(nfreq, Df);
    wrms_L = _wrms_L(axis, F_ds, T_ds);
    wrms_R = _wrms_R(axis, nbeams, F_ds, T_ds);

    const bool need_ds = (Df != 1) || (Dt != 1);

    // The downsampled pair. At (Df,Dt) == (1,1) the downsample is the identity, and the
    // full-resolution arrays are used in place.
    if (need_ds) {
        pa_cell_i = create_array<float> (ctx, "cell_i", {F_ds, T_ds}, false, false);    // is_global=false, persistent=false
        pa_cell_w = create_array<float> (ctx, "cell_w", {F_ds, T_ds}, false, false);    // is_global=false, persistent=false
    }

    // The transposed pair. The second array is either float32 weights or mask bits.
    if (axis == ClipperAxis::FREQ) {
        pa_stat_i = create_array<float> (ctx, "stat_i", {T_ds, F_ds}, false, false);    // is_global=false, persistent=false
        if (need_ds)
            pa_stat_w = create_array<float> (ctx, "stat_w", {T_ds, F_ds}, false, false);    // is_global=false, persistent=false
        else
            pa_stat_mask = create_array<uint> (ctx, "stat_mask", {T_ds, F_ds/32}, false, false);    // is_global=false, persistent=false
    }

    // The rows of all beams are equivalent for the wrms kernel, and the size of its workspace is proportional to their number.
    const long R_per_beam = xdiv(wrms_R, nbeams);
    GpuWrmsKernel wrms(wrms_L, niter, iter_sigma, two_pass);

    pa_mean = create_array<float> (ctx, "mean", {R_per_beam}, false, false);                        // is_global=false, persistent=false
    pa_var = create_array<float> (ctx, "var", {R_per_beam}, false, false);                          // is_global=false, persistent=false
    pa_wrms = create_array<float> (ctx, "wrms", {wrms.scratch_nelts(R_per_beam)}, false, false);    // is_global=false, persistent=false
}


GpuClipperBase::StatisticOutputs
GpuClipperBase::_launch_statistic(const Array<float> &intensity, const Array<uint> &rfi_mask,
                                  PipelineContext &ctx, cudaStream_t stream) const
{
    const bool need_ds = (Df != 1) || (Dt != 1);
    const bool need_transpose = (axis == ClipperAxis::FREQ);

    // The wrms kernel wants one-dimensional arrays.
    GpuWrmsKernel wrms(wrms_L, niter, iter_sigma, two_pass);
    Array<float> wrms_scratch = ctx[pa_wrms].reshape({wrms.scratch_nelts(wrms_R)});

    StatisticOutputs out;
    out.mean = ctx[pa_mean].reshape({wrms_R});
    out.var = ctx[pa_var].reshape({wrms_R});

    // In both cases below, the last step reads its input as a contiguous (R, L) array, one row per
    // output. This is a reshape, and no data moves: (nbeams,F_ds,T_ds) -> (nbeams*F_ds, T_ds) for
    // TIME, (nbeams,T_ds,F_ds) -> (nbeams*T_ds, F_ds) for FREQ, and (nbeams,F_ds,T_ds) ->
    // (nbeams, F_ds*T_ds) for NONE, since a contiguous 3-d array is also a 2-d one. The same holds
    // for the mask, since L is a multiple of 32. The device helper clipper_row() in
    // ClipperBase.hpp is the inverse of this reshape.

    if (!need_ds) {
        // The full-resolution arrays are used in place.
        out.cell_i = intensity;
        Array<float> stat_i = intensity;
        Array<uint> stat_mask = rfi_mask;

        if (need_transpose) {
            stat_i = ctx[pa_stat_i];
            stat_mask = ctx[pa_stat_mask];
            _launch_transpose(stat_i, stat_mask, intensity, rfi_mask, stream);
        }

        wrms.launch_masked(out.mean, out.var, stat_i.reshape({wrms_R, wrms_L}),
                           stat_mask.reshape({wrms_R, wrms_L/32}), wrms_scratch, stream);
    }
    else {
        Array<float> cell_w = ctx[pa_cell_w];
        out.cell_i = ctx[pa_cell_i];
        Array<float> stat_i = out.cell_i;
        Array<float> stat_w = cell_w;

        // After this, the weight of a cell is its number of good samples.
        GpuWiDownsamplingKernel(Df, Dt, false).launch_masked(out.cell_i, cell_w, intensity, rfi_mask, stream);

        // The downsampled arrays are transposed, rather than downsampling a second time with
        // transpose=true, which would read the full-resolution intensity twice.
        if (need_transpose) {
            stat_i = ctx[pa_stat_i];
            stat_w = ctx[pa_stat_w];
            GpuWiDownsamplingKernel(1, 1, true).launch(stat_i, stat_w, out.cell_i, cell_w, stream);
        }

        wrms.launch(out.mean, out.var, stat_i.reshape({wrms_R, wrms_L}),
                    stat_w.reshape({wrms_R, wrms_L}), wrms_scratch, stream);
    }

    return out;
}


}}  // namespace pirate::chimefrb
