#ifndef _PIRATE_CHIMEFRB_NESTED_BOX_CLIPPER_HPP
#define _PIRATE_CHIMEFRB_NESTED_BOX_CLIPPER_HPP

#include <array>
#include <optional>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "Transform.hpp"
#include "WrmsKernel.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// GpuNestedBoxClipper: masks boxes in the (frequency, time) plane that contain RFI too weak to be
// seen in single samples, such as digital TV. Not a port: the old CHIME FRB search has no
// counterpart.
//
// Each "outer" box is divided into "inner" boxes. The sums of the samples in the inner boxes are
// compared with what independent noise would give: either their mean square, or (with 'lags') their
// products at different times. The outer box is masked if the result is above 'sigma' standard
// deviations. The exact definition is in the docstring of the python class
// pirate_frb.chimefrb.ReferenceNestedBoxClipper, and a description for users in the python binding.
//
// Need to know:
//
//   - The intensity must be detrended: the noise is measured by the mean square, and no mean is
//     subtracted.
//
//   - Only the RFI mask is modified. It must have the same frequency resolution as the intensity
//     (nfreq_rfi == nfreq, as for the clippers).
//
//   - The statistics cover all nt_padded samples of a block. Boxes don't cross into the
//     previous block.

struct GpuNestedBoxClipper : public GpuTransform
{
    // A box size is {frequency channels, time samples}. All four numbers are powers of two.
    //
    //   outer    at least {2,2}. nfreq must be a multiple of outer[0], and nt_unpadded of outer[1].
    //   inner    at most 'outer'.
    //   sigma    threshold, > 0.
    //   lags     {first, last} time lag, in units of inner[1], with 1 <= first <= last <
    //            outer[1]/inner[1]. If empty, then the mean square of the inner boxes is used.
    //   memory   {time constant in seconds, smallest flagged fraction}. If empty, then the flags of a
    //            block don't depend on earlier blocks.
    //
    // The mask must have the resolution of the intensity (nfreq_rfi == nfreq). A clipper with 'memory' needs
    // Params::dt_sample.
    //
    // Throws std::runtime_error if an argument breaks these rules, or those of GpuTransform.
    GpuNestedBoxClipper(const Params &params,
                        const std::array<long,2> &outer, const std::array<long,2> &inner, double sigma,
                        const std::optional<std::array<long,2>> &lags,
                        const std::optional<std::array<double,2>> &memory);

    const std::array<long,2> outer;
    const std::array<long,2> inner;
    const double sigma;
    const std::optional<std::array<long,2>> lags;
    const std::optional<std::array<double,2>> memory;
    const std::optional<double> dt_sample;    // length of a time sample in seconds. Empty if 'memory' is.

    // Scratch arrays.
    PipelineArray<float> pa_mean, pa_var;  // (nbeams*nfreq,)
    PipelineArray<float> pa_cells;         // (nbeams, frequency cells, time cells, 2)
    PipelineArray<uint> pa_flags;          // (nbeams, half outer boxes in frequency, half outer boxes in time)
    PipelineArray<float> pa_wrms;          // GpuWrmsKernel's own. Can have size zero.

    // Pstate, only declared if there is a 'memory': shape (nbeams, nfreq/(outer[0]/2)), the running average of
    // the flagged fraction, per half outer box in frequency.
    PipelineArray<float> pa_average;

    void declare_arrays(PipelineContext &ctx) override;

    // See GpuTransform::launch(). The intensity is only read, and bits of the RFI mask are cleared.
    void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        PipelineContext &ctx, cudaStream_t stream) const override;

    // Static timing function (called via 'python -m pirate_frb time --cfrb'). Times the four settings
    // in configs/chimefrb/rfi_21_03_07_nested_box.yml.
    static void time_selected();

    // The sizes that the kernels need, in NestedBoxClipper.cu.
    struct Geometry;

private:
    Geometry _geometry() const;

    const GpuWrmsKernel _wrms_kernel;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_NESTED_BOX_CLIPPER_HPP
