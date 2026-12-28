#ifndef _PIRATE_CHIMEFRB_POLYNOMIAL_DETRENDER_HPP
#define _PIRATE_CHIMEFRB_POLYNOMIAL_DETRENDER_HPP

#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "Transform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// GpuPolynomialDetrender: a port of rf_pipelines::polynomial_detrender along the TIME
// axis -- the only axis the old CHIME FRB search's production RFI chain ran it on -- with
// rf_kernels::polynomial_detrender as the kernel underneath.
//
// Per (beam, channel, chunk of nt_chunk samples), independently: fit a polynomial of
// degree 'polydeg' in time to the good samples of the intensity by least squares, and subtract
// it at every sample of the chunk, masked or not. There is no regularization. Before the
// solve, a CONDITIONING GATE decides whether the row is fit at all: the normal matrix is
// Cholesky-factored pivot by pivot, in the Legendre basis on the old code's sample grid,
// and the row passes only if at every pivot the Schur complement exceeds 'epsilon' times
// the diagonal entry. If the gate fails, the chunk is masked entirely and the intensity is left
// untouched. That is this transform's only effect on the RFI mask.
//
// The gate depends on the mask alone, so it is evaluated once per (beam, MASK channel, chunk).
// If the mask is coarser than the intensity (nfreq_rfi < nfreq), all channels that share a mask
// channel pass or fail together.
//
// The gate is not a corner case. At the production setting (degree 4, epsilon 0.01,
// 1024-sample chunks) a channel whose good samples form one contiguous run shorter
// than about half the chunk fails it: a channel that drops out for the second half of a
// chunk is erased for the whole chunk. Isolated flagged samples, however many, never trip
// it, and an interior gap with data on both sides rarely does; the gate measures how
// collinear the basis functions are on the good samples, not how many there are.
//
// A NaN intensity at a good sample makes the whole row NaN, as in the old code. At a masked
// sample it contributes exactly zero to the fit (the old code multiplied by a zero weight, and
// 0*NaN would have made the row NaN).
//
// What is reproduced is the ESTIMATOR and the gate DECISION, not the arithmetic: the solve
// is rescaled to unit diagonal first (the gate is invariant under that), sums run in a
// different order, and a row within float32 roundoff of the gate threshold may be decided
// either way. The numpy reference is pirate_frb.chimefrb.ReferencePolynomialDetrender,
// which also implements the old code's AXIS_FREQ variant; misc/chimefrb/spot_checks/rfi_polynomial_detrender/
// is the spot check against the old code itself.
//
// STATELESS: no tables, so one instance may be used from any number of streams at once (with one
// scratch per stream).
//
// IMPLEMENTATION: two kernels, the gate and then the fit; see the .cu file.
//
// Every chimefrb transform's launch() takes (intensity, rfi_mask, bonsai_varest, pstate, scratch,
// beam_id, t0, stream); see GpuTransform in Transform.hpp. See notes/chimefrb.md for the porting
// rules this class follows.

struct GpuPolynomialDetrender : public GpuTransform
{
    // (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding) is the geometry of the arrays
    // launch() will be given, as in GpuTransform, with nt_padded a multiple of nt_chunk: one fit
    // per (beam, channel, chunk), over all nt_padded samples.
    //
    // Throws on whatever GpuTransform throws on, polydeg outside 0..8, epsilon <= 0, nt_chunk not a
    // positive multiple of 64, nt_padded not a multiple of nt_chunk, or
    // warps_per_block not one of 4, 8, 16.
    //
    // polydeg <= 8 follows the old code's own tests (float32 fails above that). The
    // multiple-of-64 rule is two samples per lane of a warp, which lets the fit kernel use
    // 64-bit loads (13% faster than 32-bit at the full-band shape); the old code's rule was
    // 8. 'warps_per_block' is a performance knob that must not change the result (the unit
    // test asserts bitwise agreement across settings); 32 is not offered because the fit's
    // registers would not fit a 1024-thread block. On an L40S at 16384 channels, the three
    // settings are within 3% of each other, see time_selected().
    GpuPolynomialDetrender(long nbeams, long nfreq, long nfreq_rfi, long nt_unpadded,
                           long nt_postpadding, long polydeg, double epsilon, long nt_chunk,
                           long warps_per_block = 16);

    // Inherited from GpuTransform: nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding,
    // nt_padded (the array geometry; nt_padded a multiple of nt_chunk), scratch_nelts (the
    // float32 elements launch() needs), and launch().
    const long polydeg;                // degree; the fit has polydeg+1 coefficients
    const double epsilon;              // gate threshold (the production chain uses 0.01)
    const long nt_chunk;               // samples per independent fit; positive multiple of 64
    const long warps_per_block;        // 4, 8 or 16

    // launch_checked(): asynchronously launch the kernels, and return without synchronizing
    // the stream. Called by GpuTransform::launch(), which checks the arguments first.
    //
    //   intensity      shape (nbeams, nfreq, nt_padded), float32, fully contiguous, on GPU. One fit
    //                  per (beam, channel, chunk). The fitted polynomial is subtracted in place
    //                  at every sample of a row that passes the gate; a row that fails is left
    //                  untouched.
    //
    //   rfi_mask       shape (nbeams, nfreq_rfi, nt_padded/32), uint32 (rfi_mask.hpp). MODIFIED IN
    //                  PLACE: if the gate fails for a (beam, mask channel, chunk), its nt_chunk bits
    //                  are cleared. No other bit changes.
    //
    //   bonsai_varest  Unused: empty (uses_variance_estimates is false).
    //
    //   pstate         Unused: pstate_nelts == 0 (no state between blocks).
    //
    //   scratch        1-d, exactly scratch_nelts elements. Contents on entry are ignored and
    //                  on exit are garbage.
    //
    //   beam_id, t0  Unused.
    void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                        ksgpu::Array<float> &bonsai_varest, ksgpu::Array<float> &pstate,
                        ksgpu::Array<float> &scratch, long beam_id, long t0,
                        cudaStream_t stream) const override;

    // Static timing function (called via 'python -m pirate_frb time --cfrb'). Times the
    // production configuration at the two channel counts the old chain runs it at, for
    // every warps_per_block, against the traffic an ideal implementation would move.
    static void time_selected();

private:
    // The per-launch workspace: shape (nbeams, nfreq_rfi, nt_padded/nt_chunk, nrec), where nrec is the
    // size of what the first kernel computes for the second (see the .cu file). This is the ONLY
    // description of the layout: the constructor runs it in sizing mode to get scratch_nelts,
    // launch_checked() runs it in carving mode. See ScratchLayout in Transform.hpp.
    ksgpu::Array<float> _carve_records(ScratchLayout &lay) const;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_POLYNOMIAL_DETRENDER_HPP
