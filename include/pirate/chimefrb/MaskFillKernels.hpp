#ifndef _PIRATE_CHIMEFRB_MASK_FILL_KERNELS_HPP
#define _PIRATE_CHIMEFRB_MASK_FILL_KERNELS_HPP

// Kernels for the transforms that detrend a block and fill its RFI mask with noise
// (MaskFillingJointDetrender.cu, CautiousDetrender.cu): what runs before the fit whose output form is jd_out_fill or jd_out_fill_scaled
// (JointDetrenderKernels.hpp). And AspirationalVarianceEstimator.cu, which only uses mf_launch_median(). Internal: nothing else
// should include this.
//
// That fit has inverse-variance weights 1/Nhat, with Nhat an estimate of each channel's noise variance V that can't
// be arbitrarily small. It is made to data to which simulated noise has been added, of variance 2 Nhat - V, which
// makes up for the variance that the fit removes. MaskFillingJointDetrender.hpp explains why.

#include <cuda_runtime.h>

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif

struct JdArgs;    // defined in JointDetrenderKernels.hpp


// A typical noise variance for each beam: vbar[b] is the median of the positive values V[b,f] over channels f, or 0
// if there are none. It is exactly one of the values (the lower of the two in the middle, if their number is even).
//
//   V       V[b,f] is at V[b * beam_stride + f * channel_stride]
//   vbar    shape (nbeams,)
void mf_launch_median(const float *V, long beam_stride, long channel_stride, long nbeams, long nfreq, float *vbar,
                      cudaStream_t stream);


// For every channel and segment of 32 samples of the fit window: Nhat = max(V, variance_floor * vbar), and from it
//
//   w2      vbar / Nhat, the weights of the fit, for JdArgs::W
//   amp     sqrt(3 (2 Nhat - V)), the amplitude of the added noise, for JdArgs::amp
//
// Where V = 0 (no estimate yet), Nhat = vbar. In a beam with vbar = 0, or one that has failed, w2 and amp are 0. Then
// the fit has nothing to do, and every sample counts as masked.
//
// V, w2 and amp have shape (B, F, NWW), and vbar has shape (B,), in the notation of JdArgs. Besides the sizes, only
// JdArgs::failed is read from 'a'. That array contains garbage until the first jd_launch_failure_test() of a launch, so
// a caller that has made no fit yet must zero it.
void mf_launch_noise_model(const JdArgs &a, const float *V, const float *vbar, float variance_floor, float *w2, float *amp,
                           cudaStream_t stream);


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_MASK_FILL_KERNELS_HPP
