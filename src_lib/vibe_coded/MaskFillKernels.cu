#include "../../include/pirate/vibe_coded/MaskFillKernels.hpp"
#include "../../include/pirate/vibe_coded/JointSplineFit.hpp"

#include <algorithm>
#include <ksgpu/cuda_utils.hpp>   // CUDA_CALL, CUDA_PEEK

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// The bits of a positive, normal, finite float order like the float. (A denormal V counts as 0
// here, as it does in float32 arithmetic with flush-to-zero.)
__device__ __forceinline__ bool positive_bits(uint x) { return (x >= 0x00800000u) && (x < 0x7f800000u); }


// Block = one beam. The lower median (rank (n-1)/2 of n), by radix select on the bits of the floats: each
// pass histograms the next 8 bits of the values that agree with the median in the bits found so far.
//
// With channel_stride > 1, every channel's value is in another cache line. That is slow per byte, but it is only
// one value per channel, read four times.
__global__ void __launch_bounds__(256) mf_median(const float *V, const long beam_stride, const long channel_stride,
                                                 const int nfreq, float *vbar)
{
    const int ib = blockIdx.x, th = threadIdx.x;
    V += ib * beam_stride;          // per-block offset. Now shape (nfreq,), stride channel_stride
    __shared__ uint hist[256];
    __shared__ uint found;          // the median's bits, from the top, known after each pass

    uint rank = 0;                  // of the median among the values that agree so far (thread 0)
    bool none = false;              // no positive V (thread 0)
    if (th == 0)
        found = 0;

    for (int shift = 24; shift >= 0; shift -= 8) {
        __syncthreads();
        hist[th] = 0;
        const uint top = found;
        __syncthreads();
        for (int f = th; f < nfreq; f += 256) {
            const uint x = __float_as_uint(V[f * channel_stride]);
            if (positive_bits(x) && ((shift == 24) || ((x >> (shift+8)) == (top >> (shift+8)))))
                atomicAdd(&hist[(x >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (th == 0) {
            if (shift == 24) {
                uint n = 0;
                for (int i = 0; i < 256; i++) n += hist[i];
                none = (n == 0);
                rank = none ? 0 : (n - 1) / 2;
            }
            uint bin = 0;
            if (!none)
                while (rank >= hist[bin]) rank -= hist[bin++];
            found = top | (bin << shift);
        }
    }
    __syncthreads();
    if (th == 0)
        vbar[ib] = none ? 0.0f : __uint_as_float(found);
}


// Elementwise over (beam, channel, vbin); 'n' is the number of (channel, vbin) pairs. Where V = 0 and the data are used, Nhat is
// vbar, not the floor, which would give them the largest weight in the fit.
__global__ void __launch_bounds__(128) mf_noise_model(const long n, const float *V, const float *vbar_, const float variance_floor,
                                                      const bool zero_V_is_masked, float *w2, float *amp)
{
    const int ib = blockIdx.y;
    const float vbar = vbar_[ib];

    // Per-block offset. Now shape (n,), contiguous.
    V += ib * n;
    w2 += ib * n;
    amp += ib * n;

    for (long i = blockIdx.x * 128L + threadIdx.x; i < n; i += gridDim.x * 128L) {
        float w = 0.0f, s = 0.0f;
        const float v = V[i];
        if ((vbar > 0.0f) && ((v > 0.0f) || !zero_V_is_masked)) {
            const float nhat = (v > 0.0f) ? fmaxf(v, variance_floor * vbar) : vbar;
            w = vbar / nhat;
            s = sqrtf(3.0f * (2.0f * nhat - v));
        }
        w2[i] = w;
        amp[i] = s;
    }
}


// -------------------------------------------------------------------------------------------------
//
// Launchers


void mf_launch_median(const float *V, long beam_stride, long channel_stride, long nbeams, long nfreq, float *vbar,
                      cudaStream_t stream)
{
    mf_median<<< int(nbeams), 256, 0, stream >>> (V, beam_stride, channel_stride, int(nfreq), vbar);
    CUDA_PEEK("mf_median");
}


void mf_launch_noise_model(const FitGeometry &g, const float *V, const float *vbar, float variance_floor, bool zero_V_is_masked,
                           float *w2, float *amp, cudaStream_t stream)
{
    const long n = (long)g.nfreq * g.nvbin_window;
    const int nblocks = int(std::min((n + 127) / 128, 65536L));
    mf_noise_model<<< dim3(nblocks, g.nbeams), 128, 0, stream >>> (n, V, vbar, variance_floor, zero_V_is_masked, w2, amp);
    CUDA_PEEK("mf_noise_model");
}


void mf_launch_copy_rows(const FitGeometry &g, float *dst, long dst_stride, const float *src, long src_stride, long n,
                         cudaStream_t stream)
{
    const long sf = sizeof(float);
    CUDA_CALL(cudaMemcpy2DAsync(dst, dst_stride * sf, src, src_stride * sf, n * sf, (long)g.nbeams * g.nfreq,
                                cudaMemcpyDeviceToDevice, stream));
}


}}  // namespace pirate::vibe_coded
