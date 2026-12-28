#include "../../include/pirate/chimefrb/IntensityClipper.hpp"
#include "../../include/pirate/chimefrb/WrmsKernel.hpp"
#include "../../include/pirate/chimefrb/rfi_mask.hpp"

#include <sstream>
#include <iostream>
#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>
#include <ksgpu/KernelTimer.hpp>

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace chimefrb {
#if 0
}}  // editor auto-indent
#endif


// -------------------------------------------------------------------------------------------------
//
// The kernel: apply a per-row threshold, and clear the full-resolution RFI mask (rfi_mask.hpp)
// where it fires.
//
// A warp owns one (beam, f_ds) and 32 consecutive downsampled time samples, one per lane. At
// full resolution that is Df channels and 32*Dt samples.
//
// Clearing bits is a read-modify-write of a mask word. This is safe without atomics, because no
// two warps can touch the same word: the 32*Dt samples of a warp are exactly Dt whole words in
// each of its Df channels, and the warps cover disjoint sets of (channel, sample). This holds for
// any Df and Dt.
//
// A warp reads one cache line of intensity, and usually writes nothing. At (Df,Dt) == (1,1), a
// warp whose 32 samples are all masked already returns without reading the intensity. (In the
// production RFI chain, this is a third of the warps or more, since whole channels are masked.
// At (2,16), the downsampled intensity is too small for this to matter.)
//
// The threads need no shared memory and no __syncthreads(), so the number of warps per block is
// a runtime parameter (blockDim.y).


__global__ void __launch_bounds__(1024)
intensity_clip_kernel(uint *rfi_mask, const float *i_ds,
                      const float *mean, const float *var,
                      float sigma, int Df, int Dt,
                      long F_ds, long T_ds, long ntiles, int axis)
{
    const int lane = threadIdx.x;

    // Decompose the flat strip index into (b, f_ds, t_tile). This is warp-uniform, so a whole
    // warp returns together.
    long g = long(blockIdx.x) * blockDim.y + threadIdx.y;

    if (g >= ntiles)
        return;

    const long ntile_t = T_ds >> 5;
    const long t_tile = g % ntile_t;  g /= ntile_t;
    const long f_ds = g % F_ds;       g /= F_ds;
    const long b = g;

    const long t_ds = (t_tile << 5) + lane;

    // Apply per-warp pointer offset, with nw = nt_padded/32.
    //   before: shape (B, F_ds*Df, nw), contiguous
    //   after: shape (Df, Dt), strides (nw, 1)
    const long nw = ntile_t * Dt;
    rfi_mask += (b*F_ds + f_ds)*Df*nw + t_tile*Dt;

    if ((Df == 1) && (Dt == 1) && (rfi_mask[0] == 0))
        return;

    // The cell this lane owns. The warp reads exactly one 128-byte cache line. At (Df,Dt) ==
    // (1,1) this is the full-resolution intensity, which can be NaN at a masked sample. The
    // outcome of the test below does not matter there, since the bit is already clear.
    const float ival = i_ds[(b*F_ds + f_ds)*T_ds + t_ds];

    // The statistic of this cell's row. For FREQ, consecutive lanes have consecutive rows, and
    // otherwise all lanes have the same row.
    const long r = clipper_row(axis, b, f_ds, t_ds, F_ds, T_ds);

    // Note sigma here, not iter_sigma: the statistic's refinements used a different threshold,
    // and this is the final clip. Note also that var == 0 (a row with no usable statistic) gives
    // thresh == 0, and wrms_survives()'s strict '<' then masks the whole row, as intended.
    const float thresh = sigma * sqrtf(var[r]);
    const uint clipped = __ballot_sync(0xffffffffU, !wrms_survives(ival - mean[r], thresh));

    if (clipped != 0)
        rfi_mask_clear_cells(rfi_mask, nw, clipped, Df, Dt);
}


// -------------------------------------------------------------------------------------------------


static double _checked_sigma(double sigma)
{
    if (sigma < 0.0)
        throw runtime_error("GpuIntensityClipper: expected sigma >= 0");
    return sigma;
}


static long _checked_warps(long warps_per_block)
{
    if ((warps_per_block != 4) && (warps_per_block != 8)
        && (warps_per_block != 16) && (warps_per_block != 32)) {
        stringstream ss;
        ss << "GpuIntensityClipper: warps_per_block=" << warps_per_block
           << " is not supported (expected 4, 8, 16 or 32)";
        throw runtime_error(ss.str());
    }
    return warps_per_block;
}


GpuIntensityClipper::GpuIntensityClipper(long nbeams_, long nfreq_, long nt_unpadded_,
                                         long nt_postpadding_, ClipperAxis axis_, double sigma_,
                                         long Df_, long Dt_, long niter_, double iter_sigma_,
                                         bool two_pass_, long warps_per_block_) :
    GpuClipperBase("GpuIntensityClipper", nbeams_, nfreq_, nt_unpadded_, nt_postpadding_,
                   axis_, Df_, Dt_, niter_, iter_sigma_, two_pass_),
    sigma(_checked_sigma(sigma_)),
    warps_per_block(_checked_warps(warps_per_block_))
{ }


void GpuIntensityClipper::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, Array<float> &bonsai_varest,
                                         Array<float> &pstate, Array<float> &scratch, long beam_id, long t0,
                                         cudaStream_t stream) const
{
    // Steps 1-2 (downsample, transpose if FREQ, GpuWrmsKernel).
    StatisticOutputs st = _launch_statistic(intensity, rfi_mask, scratch, stream);

    // Step 3: the final clip. Note that this reads the UNTRANSPOSED downsampled intensity
    // (st.cell_i): the statistic wants frequency contiguous, and the mask application
    // wants time contiguous.
    const long ntiles = nbeams * F_ds * (T_ds / 32);
    const long nblocks = (ntiles + warps_per_block - 1) / warps_per_block;
    const dim3 nthreads(32, warps_per_block);

    intensity_clip_kernel <<< nblocks, nthreads, 0, stream >>>
        (rfi_mask.data, st.cell_i.data, st.mean.data, st.var.data, float(sigma),
         int(Df), int(Dt), F_ds, T_ds, ntiles, int(axis));

    CUDA_PEEK("intensity_clip_kernel");
}


// -------------------------------------------------------------------------------------------------


// One row of time_selected(): a clipper from the old search's production RFI config.
struct TimingConfig
{
    ClipperAxis axis;
    long Df;
    long Dt;
    double sigma;
    long niter;
    double iter_sigma;
};


void GpuIntensityClipper::time_selected()
{
    // The four distinct intensity_clippers in the production RFI config
    // (misc/chimefrb/configs/21-03-07-low-latency-uniform-badchannel-mask-noplot.json),
    // each of which appears there with both two_pass values. Note that iter_sigma is 3,
    // not 5, for the (2,16) pair: the two thresholds are different numbers.
    const vector<TimingConfig> configs = {
        { ClipperAxis::FREQ, 1,  1,  5.0, 9, 5.0 },
        { ClipperAxis::TIME, 1,  1,  5.0, 9, 5.0 },
        { ClipperAxis::NONE, 2,  16, 5.0, 9, 3.0 },
        { ClipperAxis::FREQ, 2,  16, 5.0, 9, 3.0 },
    };

    const long B = 8, F = 1024, T = 4096;
    const bool two_pass = true;
    const vector<long> warp_counts = { 4, 8, 16, 32 };
    const int niter_timing = 20;

    // Random intensity, and a mask with every sample good. The data matters here in a way it
    // does not for the other kernels: the clip kernel does more work for a cell that it masks,
    // so timing it on all-zero data -- where every row has var == 0 and is therefore entirely
    // masked -- would measure the opposite of the regime the RFI chain runs in. randomize()
    // gives bounded values, so a 5-sigma clip masks nothing.
    Array<float> intensity({B, F, T}, af_gpu);
    Array<uint> rfi_mask({B, F, T/32}, af_gpu);
    {
        Array<float> hi({B, F, T}, af_uhost);
        hi.randomize();
        intensity.fill(hi);
        CUDA_CALL(cudaMemset(rfi_mask.data, 0xff, 4 * rfi_mask.size));
    }

    for (const TimingConfig &c: configs) {
        const long F_ds = F / c.Df;
        const long T_ds = T / c.Dt;
        const bool need_ds = (c.Df != 1) || (c.Dt != 1);

        GpuIntensityClipper probe(B, F, T, /*nt_postpadding=*/0, c.axis, c.sigma, c.Df, c.Dt,
                                  c.niter, c.iter_sigma, two_pass);
        GpuWrmsKernel wprobe(probe.wrms_L, c.niter, c.iter_sigma, two_pass);

        // Predicted global memory traffic. With I the full-resolution intensity, M the mask
        // (32 times smaller), and D one downsampled array: the downsampler reads I and M, and
        // writes the pair 2D. The transpose reads and writes the pair, 4D, or 2I + 2M at (1,1).
        // GpuWrmsKernel reads the pair once (shared path) or once per step (global path). The
        // clip reads D, and at (1,1) also M, and on clean data it writes nothing.
        const double full = 4.0 * B * F * T;
        const double mask = full / 32;
        const double dsize = 4.0 * B * F_ds * T_ds;
        const double pair = dsize + (need_ds ? dsize : mask);
        const long nsteps = wprobe.is_shared_memory_path() ? 1 : ((two_pass ? 2 : 1) + c.niter - 1);

        double nbytes = need_ds ? (full + mask + pair) : 0.0;
        if (c.axis == ClipperAxis::FREQ)
            nbytes += 2.0 * pair;
        nbytes += pair * double(nsteps) + dsize + (need_ds ? 0.0 : mask);

        Array<float> scratch({probe.scratch_nelts}, af_gpu | af_zero);
        Array<float> bonsai_varest;    // empty: uses_variance_estimates is false
        Array<float> pstate;     // empty: pstate_nelts == 0

        cout << "\nGpuIntensityClipper::time_selected()\n"
             << "    axis=" << axis_to_string(c.axis) << ", (Df,Dt)=(" << c.Df << "," << c.Dt
             << "), sigma=" << c.sigma << ", niter=" << c.niter
             << ", iter_sigma=" << c.iter_sigma << "\n"
             << "    (B, F, T) = (" << B << ", " << F << ", " << T << "),"
             << " (R, L) = (" << probe.wrms_R << ", " << probe.wrms_L << "),"
             << " GpuWrmsKernel path = " << (wprobe.is_shared_memory_path() ? "shared" : "global") << "\n"
             << "    predicted traffic = " << (nbytes / 1.0e9) << " GB = "
             << (nbytes / full) << " full-resolution array passes"
             << " (clean data: the clip writes ~nothing)" << endl;

        for (long W: warp_counts) {
            GpuIntensityClipper ic(B, F, T, /*nt_postpadding=*/0, c.axis, c.sigma, c.Df, c.Dt,
                                   c.niter, c.iter_sigma, two_pass, W);
            KernelTimer kt(niter_timing, 1);
            double dt = 0.0;

            while (kt.next()) {
                // Safe to reuse 'rfi_mask' across iterations: the clipper modifies it in
                // place, but on this data the clip fires on nothing, so it comes back
                // unchanged.
                ic.launch(intensity, rfi_mask, bonsai_varest, pstate, scratch, /*beam_id=*/-1, /*t0=*/-1, kt.stream);
                if (kt.warmed_up)
                    dt = kt.dt;
            }

            cout << "    warps_per_block = " << W
                 << ":  dt = " << (dt * 1.0e3) << " ms"
                 << ",  bandwidth = " << (nbytes / dt / 1.0e9) << " GB/s" << endl;
        }
    }
}


}}  // namespace pirate::chimefrb
