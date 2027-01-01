#ifndef _PIRATE_CHIMEFRB_BONSAI_DEVICE_HPP
#define _PIRATE_CHIMEFRB_BONSAI_DEVICE_HPP

// The update of bonsai's running variance and weight, for the kernels that run it: mask_filling_kernel()
// (BonsaiMaskFillingKernel.cu), MaskFillingJointDetrender.cu and CautiousVarianceEstimator.cu. Internal: for inclusion in
// .cu files only. The algorithm is described in BonsaiMaskFillingKernel.hpp.

#include <cuda_runtime.h>

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// One step of bonsai's running estimates (variance V, its denominator D, weight W), for a vbin
// (32 samples in time) with 'ngood' good samples whose sum of squares is 'Sv'.
__device__ __forceinline__ void bonsai_update(float &V, float &D, float &W, const float ngood, const float Sv,
                                              const float var_weight, const float w_clamp)
{
    const float wbar = ngood * (1.0f / 32.0f);
    const float a = D - var_weight * D;
    const float b = var_weight * wbar;

    D = a + b;

    // If b=0, then D can be zero, in a channel that has never been unmasked.
    if (b > 0.0f)
        V = (a*V + b*(Sv/ngood)) / D;

    W = fminf(fmaxf(wbar, W - w_clamp), W + w_clamp);
}


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_BONSAI_DEVICE_HPP
