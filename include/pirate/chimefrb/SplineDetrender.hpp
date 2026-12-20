#ifndef _PIRATE_CHIMEFRB_SPLINE_DETRENDER_HPP
#define _PIRATE_CHIMEFRB_SPLINE_DETRENDER_HPP

#include <vector>
#include <cuda_runtime.h>
#include <ksgpu/Array.hpp>

#include "Transform.hpp"

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// GpuSplineDetrender: a port of rf_kernels::spline_detrender, the frequency-direction
// detrender of the old CHIME FRB search's RFI chain.
//
// Per (beam, time sample), independently: fit a piecewise-cubic spline in frequency to
// the intensity by weighted least squares, and subtract it from every channel. The
// spline has 'nbins' equal bins with a C^1 join at each interior bin edge (a cubic Hermite
// spline: value and slope at each of the nbins+1 edges, 2*(nbins+1) coefficients), and the
// fit is regularized by a penalty on the integrated squared slope,
//
//     chi^2 = sum_f w_f (d_f - b(f))^2  +  epsilon * (sum_f w_f) / nbins * sum_bins int_0^1 (db/dx)^2 dx,
//
// with x the position within a bin. Note the strength scales with the sample's total
// weight, so under heavy flagging the penalty weakens in step with the data term. The
// penalty's null space is the constant function, so a constant baseline is removed
// exactly at any epsilon. Weights are real-valued and nonnegative -- in the production
// chain they are {0,1} at full resolution and integer counts after 16x downsampling --
// and are read but never modified.
//
// The bin edges are those of the old code, at fractional channel positions
// b*nfreq/nbins rounded to the nearest channel, and the channel f datum sits at f + 1/2.
//
// What this class does NOT do, deliberately: there is no conditioning statistic, no
// mask expansion, and no per-sample gate other than "a sample with no weight anywhere
// is left untouched" -- exactly as in the old code. It is a reproduction of the
// estimator, not an improvement of it. Two departures from the old code's ARITHMETIC,
// which change nothing but roundoff and failure modes: the normal equations are
// equilibrated before the float32 Cholesky (the old code is not), and a channel with
// zero weight contributes exactly zero to the fit even if its intensity is NaN (the old
// code multiplies, and 0*NaN would poison the whole time sample).
//
// The numpy reference is pirate_frb.chimefrb.ReferenceSplineDetrender, transcribed
// from the old code's own reference implementation; misc/chimefrb/spot_checks/rfi_spline_detrender/ is
// the spot check against the old code itself.
//
// IMPLEMENTATION. The three cuda kernels are those of GpuDetrenderLps2d, shared through
// include/pirate/detrender_kernels.hpp and instantiated here with the Hermite basis in
// the per-channel tables, real-valued weights, and the slope penalty as the regulator
// table. The time window of that detrender is not used: this class runs the kernels at
// (n, W) = (0, 0), one independent fit per time sample. See the .cu file.
//
// STATELESS across launches: an instance holds only read-only tables, and its per-launch
// workspace is carved from the caller's scratch array, so one instance may be used from any
// number of streams at once (with one scratch per stream).
//
// Every chimefrb transform's launch() takes (intensity, weights, scratch, stream) on arrays
// of shape (nbeams, nfreq, ntime); see GpuTransform in Transform.hpp. See
// notes/chimefrb.md for the porting rules this class follows.

struct GpuSplineDetrender : public GpuTransform
{
    // (nbeams, nfreq, ntime) is the shape of the arrays launch() will be given; the tables
    // and the kernel geometry are built from it.
    //
    // Throws on nbeams < 1, ntime not a positive multiple of 32, nbins < 1, nfreq < nbins
    // (every bin must hold at least one channel), or epsilon <= 0. The multiple-of-32 rule
    // keeps the solve kernel's grid free of a predicated tail. The old code's
    // nfreq >= 16*nbins was an AVX2 convenience and is not carried over.
    GpuSplineDetrender(long nbeams, long nfreq, long ntime, long nbins, double epsilon);

    ~GpuSplineDetrender();

    // Inherited from GpuTransform: nbeams, nfreq, ntime (the array shape; ntime a positive
    // multiple of 32), scratch_nelts (the float32 elements launch() needs), and launch().
    const long nbins;                  // equal bins; the spline is C^1 across bin edges
    const double epsilon;              // regularization strength (see the class comment)

    // Derived in the constructor.
    const long N_phi;               // 2*(nbins+1): value and slope at each bin edge
    const long nfrange;             // freq-ranges (an internal decomposition; see the .cu)
    const long channels_per_range;  // freq-range width used, derived from (nfreq, ntime)
    long solve_threads;             // block size of the solve kernel

    // The bin edges, channel indices of length nbins+1, running from 0 to nfreq. Exposed
    // so that a test can check them against the reference rather than recompute them.
    std::vector<long> bin_edges() const;

    // launch_checked(): asynchronously launch the kernels, and return without synchronizing
    // the stream. Called by GpuTransform::launch(), which checks the arguments first.
    //
    //   intensity  shape (nbeams, nfreq, ntime), float32, fully contiguous, on GPU. The
    //              fitted baseline is subtracted in place at EVERY channel, weighted or not.
    //              A time sample whose weights are all zero is left untouched.
    //
    //   weights    same shape and layout. Must be >= 0. NOT checked (that would cost a
    //              pass over the data, and every producer in the chain guarantees it by
    //              construction); negative weights would make the normal equations
    //              indefinite. Read only.
    //
    //   scratch    1-d, exactly scratch_nelts elements. Contents on entry are ignored and
    //              on exit are garbage.
    void launch_checked(ksgpu::Array<float> &intensity, ksgpu::Array<float> &weights,
                        ksgpu::Array<float> &scratch, cudaStream_t stream) const override;

    // INTERIM: see GpuTransform::launch_masked(). The mask can have any number of channels that
    // divides nfreq, and is read only. As in launch_checked(), the baseline is subtracted at
    // every channel, masked or not, and a time sample that is masked in all channels is left
    // untouched.
    long masked_scratch_nelts(long nfreq_rfi) const override { return scratch_nelts; }
    void launch_masked_checked(ksgpu::Array<float> &intensity, ksgpu::Array<uint> &rfi_mask,
                               ksgpu::Array<float> &scratch, cudaStream_t stream) const override;

    // Static timing function (called via 'python -m pirate_frb time --cfrb'). Times the
    // two shapes the old search's production RFI chain uses this detrender at, and
    // reports the memory bandwidth achieved against the traffic a perfect implementation
    // would move.
    static void time_selected();

private:
    // The per-launch workspace. Filled by _carve(), which is the ONLY description of the
    // layout: the constructor runs it in sizing mode to get scratch_nelts, launch_checked()
    // runs it in carving mode to get the sub-arrays. See ScratchLayout in Transform.hpp.
    struct Scratch {
        ksgpu::Array<float> gu;       // (nbeams, nfrange, ncomp, ntime)
        ksgpu::Array<float> acoef;    // (nbeams, N_phi, ntime)
        ksgpu::Array<float> rmin;     // (nbeams, 1, ntime)
    };

    Scratch _carve(ScratchLayout &lay) const;

    // Launches the three kernels. INTERIM: a template over the input policy of the kernels (see
    // detrender_kernels.hpp), so that launch() and launch_masked() share it.
    template<class In>
    void _launch_kernels(ksgpu::Array<float> &intensity, typename In::arg_t mask,
                         ksgpu::Array<float> &scratch, cudaStream_t stream) const;

    // Everything the constructor derives from (nfreq, ntime, nbins) alone: the bin edges,
    // the freq-range decomposition, and the counts that fix the scratch layout. Computed by
    // _geometry() before the base class is constructed, and the public constructor delegates
    // to the private one below with the result -- which is how the several const members
    // taken from it can all come out of one _geometry() call.
    struct Geometry {
        std::vector<long> bin_edges;              // nbins+1 channel indices, 0 .. nfreq
        std::vector<long> fr_lo, fr_hi, fr_j0;    // one freq-range per element (see the .cu)
        long N_phi = 0;                           // 2*(nbins+1)
        long channels_per_range = 0;
        long ncomp = 0;                           // per-freq-range components (14)

        long nfrange() const { return long(fr_lo.size()); }
    };

    // Checks nbins, nfreq and ntime (see the public constructor), then fills a Geometry.
    static Geometry _geometry(long nfreq, long ntime, long nbins);

    GpuSplineDetrender(long nbeams, long nfreq, long ntime, long nbins, double epsilon,
                       const Geometry &g);

    // Persistent device arrays, built once in the constructor: the per-channel basis
    // tables, the regulator table and the constant function's coefficients, and the
    // freq-range / zone descriptors. See the .cu file and detrender_kernels.hpp.
    ksgpu::Array<float> phi_tab;      // (nfreq, 4)
    ksgpu::Array<float> prod_tab;     // (nfreq, 12)
    ksgpu::Array<float> reg_tab;      // (N_phi, 4)
    ksgpu::Array<float> unit_coef;    // (N_phi,)
    ksgpu::Array<int> fr_desc;        // (nfrange, 4)
    ksgpu::Array<int> zone_desc;      // (1, 4)

    // Per-freq-range components the first kernel accumulates (14 for the cubic Hermite
    // basis); with N_phi it fixes the scratch layout that launch_checked() carves.
    const long ncomp;

    const std::vector<long> _bin_edges;

    // The time-basis stencils (trivial at (n,W) = (0,0), but the kernel takes them by
    // value), held as an opaque blob so that this header does not need the device-code
    // header. Freed in the destructor.
    void *tb_blob = nullptr;
};


}}  // namespace pirate::chimefrb

#endif  // _PIRATE_CHIMEFRB_SPLINE_DETRENDER_HPP
