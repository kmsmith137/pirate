#ifndef _PIRATE_VIBE_CODED_MASK_FILL_KERNELS_HPP
#define _PIRATE_VIBE_CODED_MASK_FILL_KERNELS_HPP

// Kernels for the transforms that detrend a chunk and fill its RFI mask with noise
// (CautiousDetrender.cu, chimefrb/MaskFillingJointDetrender.cu): what runs before the fit after which the mask is filled.
// And IntensityVarianceEstimator.cu, which only uses mf_launch_median(). Internal: nothing else should include this.
//
// That fit has inverse-variance weights 1/Nhat, with Nhat an estimate of each channel's noise variance V that can't
// be arbitrarily small. It is made to data to which simulated noise has been added, of variance 2 Nhat - V, which
// makes up for the variance that the fit removes. The section "Mask filling" in
// notes/tex_sections/detrending_projection.tex explains why.

#include <cuda_runtime.h>

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif

struct FitGeometry;    // defined in JointSplineFit.hpp


// A typical noise variance for each beam: vbar[b] is the median of the positive values V[b,f] over channels f, or 0
// if there are none. It is exactly one of the values (the lower of the two in the middle, if their number is even).
//
//   V       V[b,f] is at V[b * beam_stride + f * channel_stride]
//   vbar    shape (nbeams,)
void mf_launch_median(const float *V, long beam_stride, long channel_stride, long nbeams, long nfreq, float *vbar,
                      cudaStream_t stream);


// For every channel and vbin (32 samples in time) of the fit window: Nhat = max(V, variance_floor * vbar), and from it
//
//   w2      vbar / Nhat, the weights of the fit
//   amp     sqrt(3 (2 Nhat - V)), the amplitude of the added noise
//
// (These are the arguments of FitWindow::fit().) Where V = 0, there are two possibilities:
//
//   zero_V_is_masked = true     w2 = amp = 0. Then all samples of the vbin count as masked.
//   zero_V_is_masked = false    There is no estimate yet, but the data are used: Nhat = vbar, a typical value.
//
// In a beam with vbar = 0, w2 and amp are 0. Then the fit has nothing to do, and every sample counts as masked.
//
// V, w2 and amp have shape (nbeams, nfreq, nvbin_window), and vbar has shape (nbeams,).
void mf_launch_noise_model(const FitGeometry &g, const float *V, const float *vbar, float variance_floor, bool zero_V_is_masked,
                           float *w2, float *amp, cudaStream_t stream);


// Copies the first n elements of every row of 'src' to the row of 'dst'. There is a row for every beam and channel. The rows have
// 'src_stride' and 'dst_stride' elements.
void mf_launch_copy_rows(const FitGeometry &g, float *dst, long dst_stride, const float *src, long src_stride, long n,
                         cudaStream_t stream);


}}  // namespace pirate::vibe_coded

#endif  // _PIRATE_VIBE_CODED_MASK_FILL_KERNELS_HPP
