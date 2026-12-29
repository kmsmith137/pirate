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
    //   dt_sample  length of a time sample in seconds. Only needed for 'memory'.
    //
    // Throws std::runtime_error if an argument breaks these rules, or those of GpuTransform.
    GpuNestedBoxClipper(long nbeams, long nfreq, long nt_unpadded, long nt_postpadding,
                        const std::array<long,2> &outer, const std::array<long,2> &inner, double sigma,
                        const std::optional<std::array<long,2>> &lags,
                        const std::optional<std::array<double,2>> &memory,
                        const std::optional<double> &dt_sample);

    const std::array<long,2> outer;
    const std::array<long,2> inner;
    const double sigma;
    const std::optional<std::array<long,2>> lags;
    const std::optional<std::array<double,2>> memory;
    const std::optional<double> dt_sample;

    // See GpuTransform::launch(). The intensity is only read, and bits of the RFI mask are cleared.
    // 'bonsai_varest', 'beam_id' and 't0' are not used. With 'memory', pstate has shape
    // (nbeams, nfreq/(outer[0]/2)): the running average of the flagged fraction, per half outer box in
    // frequency. Otherwise it is empty.
    void legacy_launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        ksgpu::Array<float> &bonsai_varest, ksgpu::Array<float> &pstate,
                        ksgpu::Array<float> &scratch, long beam_id, long t0,
                        cudaStream_t stream) const override;

    // Static timing function (called via 'python -m pirate_frb time --cfrb'). Times the four settings
    // of the chain configs/chimefrb/rfi_21_03_07d.yml.
    static void time_selected();

    // The sizes that the kernels need, in NestedBoxClipper.cu.
    struct Geometry;

private:
    // The per-launch workspace, laid out in one place, for the constructor (which only needs its size)
    // and for legacy_launch_checked(). See ScratchLayout in Transform.hpp.
    struct Workspace {
        ksgpu::Array<float> mean, var;     // (nbeams*nfreq,)
        ksgpu::Array<float> wrms;          // GpuWrmsKernel's own; can be empty
        ksgpu::Array<float> cells;         // (nbeams, frequency cells, time cells, 2)
        ksgpu::Array<uint> flags;          // (nbeams, half boxes in frequency, half boxes in time)
    };

    Geometry _geometry() const;
    Workspace _carve(ScratchLayout &lay) const;

    const GpuWrmsKernel _wrms_kernel;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_NESTED_BOX_CLIPPER_HPP
