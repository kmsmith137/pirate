#include "../../include/pirate/chimefrb/BadChannelMask.hpp"
#include "../../include/pirate/vibe_coded/rfi_mask.hpp"

#include <cmath>
#include <sstream>
#include <iostream>
#include <algorithm>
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
// The kernel: one warp per (beam, mask channel), which clears all 'nw' words of a channel with
// keep == 0, and otherwise returns after reading one byte. So no two warps touch the same word, and
// the mask is never read. The number of warps per block is a runtime parameter (blockDim.y).

__global__ void __launch_bounds__(1024)
badchannel_mask_kernel(uint *rfi_mask, const uint8_t *keep, long nfreq_coarse, long nw, long nrows)
{
    // Rows of the (B, nfreq_coarse, nw) array are numbered row = b*nfreq_coarse + f.
    const long row = long(blockIdx.x) * blockDim.y + threadIdx.y;

    if ((row >= nrows) || keep[row % nfreq_coarse])
        return;

    // Apply per-warp pointer offset.
    //   before: shape (B*nfreq_coarse, nw), contiguous
    //   after: shape (nw,), contiguous
    rfi_mask_clear_words(rfi_mask + row*nw, nw);
}


// -------------------------------------------------------------------------------------------------
//
// The MHz -> channel conversion. The arithmetic is that of rf_pipelines::badchannel_mask::_bind_transform()
// (extern/rf_pipelines/badchannel_mask.cpp). It is written line for line like its python version
// badchannel_keep() in pirate_frb/chimefrb/ReferenceBadChannelMask.py. That
// docstring states the rule, and where it differs from the old code; the unit test asserts that the two
// implementations agree exactly, which the two must-match details below are about.


// Channel i is masked iff a range reaches more than this fraction of a channel into it from
// both sides. Must equal FUDGE in ReferenceBadChannelMask.py.
static constexpr double BADCHANNEL_FUDGE = 1.0e-3;


// Returns the host 'keep' array, shape (nfreq,), 1 = keep, 0 = mask. Here, 'nfreq' is the number of
// channels of the RFI mask.
static Array<uint8_t> _host_keep(const vector<pair<double,double>> &mask_ranges, long nfreq,
                                 pair<double,double> freq_range)
{
    const double flo = freq_range.first;
    const double fhi = freq_range.second;

    // Step 1: clip each range to the band. Ranges outside the band are dropped.
    vector<pair<double,double>> clipped;
    for (const auto &r: mask_ranges) {
        const double lo = max(r.first, flo), hi = min(r.second, fhi);
        if (lo < hi)
            clipped.push_back({lo, hi});
    }

    // Step 2: to channel indices, in double precision, with the old code's expressions.
    const double scale = double(nfreq) / (fhi - flo);
    const double factor = scale * fhi;

    Array<uint8_t> keep({nfreq}, af_uhost);
    for (long f = 0; f < nfreq; f++)
        keep.data[f] = 1;

    for (const auto &r: clipped) {
        // The products go through volatile temporaries so that 'factor - x*scale' is rounded
        // TWICE, as the python reference rounds it. Host code is built with -march=x86-64-v3,
        // and GCC would otherwise be free to contract the multiply and subtract into one fused
        // instruction, which rounds once -- and a value within an ulp of an integer +/- FUDGE
        // could then land on the other side of floor() or ceil().
        volatile double t_hi = r.second * scale;
        volatile double t_lo = r.first * scale;
        long start = long(floor((factor - t_hi) + BADCHANNEL_FUDGE));
        long end = long(ceil((factor - t_lo) - BADCHANNEL_FUDGE));

        start = max(start, 0L);
        end = min(end, nfreq);

        for (long f = start; f < end; f++)     // empty when end <= start
            keep.data[f] = 0;
    }

    return keep;
}


// -------------------------------------------------------------------------------------------------


static long _checked_warps(long warps_per_block)
{
    if ((warps_per_block != 4) && (warps_per_block != 8)
        && (warps_per_block != 16) && (warps_per_block != 32)) {
        stringstream ss;
        ss << "GpuBadChannelMask: warps_per_block=" << warps_per_block
           << " is not supported (expected 4, 8, 16 or 32)";
        throw runtime_error(ss.str());
    }
    return warps_per_block;
}


static const vector<pair<double,double>> &_checked_ranges(const vector<pair<double,double>> &mask_ranges)
{
    for (const auto &r: mask_ranges) {
        if (!(r.first < r.second)) {
            stringstream ss;
            ss << "GpuBadChannelMask: expected lo < hi in every mask range, got (" << r.first << ", " << r.second << ")";
            throw runtime_error(ss.str());
        }
    }
    return mask_ranges;
}


static long _count_masked(const Array<uint8_t> &keep)
{
    long n = 0;
    for (long f = 0; f < keep.shape[0]; f++)
        n += (keep.data[f] == 0) ? 1 : 0;
    return n;
}


GpuBadChannelMask::GpuBadChannelMask(const Params &params_, const vector<pair<double,double>> &mask_ranges_, long warps_per_block_) :
    PipelineTransform("GpuBadChannelMask", params_),
    mask_ranges(_checked_ranges(mask_ranges_)),
    warps_per_block(_checked_warps(warps_per_block_))
{ }


void GpuBadChannelMask::initialize_checked(PipelineContext &ctx)
{
    Array<uint8_t> h = _host_keep(mask_ranges, nfreq_coarse, freq_range);
    nmasked = _count_masked(h);
    keep = h.to_gpu();
}


void GpuBadChannelMask::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    // The kernel would do nothing, but it would still cost a launch.
    if (nmasked == 0)
        return;

    const long nrows = nbeams * nfreq_coarse;
    const long nblocks = (nrows + warps_per_block - 1) / warps_per_block;
    const dim3 nthreads(32, warps_per_block);

    badchannel_mask_kernel <<< nblocks, nthreads, 0, stream >>>
        (rfi_mask.data, keep.data, nfreq_coarse, nt_padded/32, nrows);

    CUDA_PEEK("badchannel_mask_kernel");
}


// -------------------------------------------------------------------------------------------------


static const char *_timing_mask_names[4] = {
    "one channel",
    "every 8th channel",
    "one contiguous run of an eighth of the channels",
    "all channels"
};


// The MHz ranges for mask number 'which' in time_selected(), built from channel runs by the
// inverse of the conversion: channel edge i sits at fhi - i*(fhi-flo)/F, so the run [a, b) is
// the range (edge(b), edge(a)). Edge-aligned ranges convert back to exactly that run, because
// the fudge (1e-3 of a channel) absorbs the roundoff in the edge positions.
static vector<pair<double,double>> _timing_ranges(long F, int which, pair<double,double> band)
{
    const double flo = band.first, fhi = band.second;
    auto edge = [&](long i) { return fhi - double(i) * (fhi - flo) / double(F); };

    vector<pair<double,double>> ranges;
    if (which == 0)
        ranges.push_back({edge(F/2 + 1), edge(F/2)});
    else if (which == 1) {
        for (long f = 0; f < F; f += 8)
            ranges.push_back({edge(f+1), edge(f)});
    }
    else if (which == 2)
        ranges.push_back({edge(F/4), edge(F/8)});
    else
        ranges.push_back({flo, fhi});

    return ranges;
}


void GpuBadChannelMask::time_selected()
{
    // The production chain runs this once per chunk, at 1024 channels, with 12.6% of them
    // masked in a few contiguous runs. The four masks bracket that: the fixed cost of a launch
    // (one channel), an eighth of the channels spread evenly or bunched together, and all of
    // them, which is a plain memset and is timed against one. The whole mask is only 4 MB, so
    // these times are mostly the fixed cost.
    const long B = 8, F = 1024, T = 4096;
    const vector<long> warp_counts = { 4, 8, 16, 32 };
    const int niter_timing = 20;
    const Params params = Params::make_for_timing(T, /*nt_postpadding=*/0);
    const shared_ptr<DedispersionPlan> plan = make_plan_for_timing(B, F, F, T);
    const pair<double,double> band = { 400.0, 800.0 };     // as in make_plan_for_timing()

    // The kernel never reads the mask, so one array serves every launch, and its contents do not
    // matter. The intensity is checked and never read.
    Array<float> intensity({B, F, T}, af_gpu | af_zero);
    Array<uint> rfi_mask({B, F, T/32}, af_gpu | af_zero);
    const double full = 4.0 * rfi_mask.size;

    for (int which = 0; which < 4; which++) {
        vector<pair<double,double>> ranges = _timing_ranges(F, which, band);
        GpuBadChannelMask probe(params, ranges);
        PipelineContext probe_ctx(probe, plan, make_beam_ids_for_timing(B), 0);      // (initializes it)

        // Predicted traffic: the masked channels, written once. Nothing is read but 'keep'.
        const double nbytes = 4.0 * B * (T/32) * probe.nmasked;

        cout << "\nGpuBadChannelMask::time_selected()\n"
             << "    mask = " << _timing_mask_names[which] << " (" << probe.nmasked << " of "
             << F << " channels), (B, F, T) = (" << B << ", " << F << ", " << T << ")\n"
             << "    predicted traffic = " << (nbytes / 1.0e6) << " MB of writes = "
             << (nbytes / full) << " passes over the mask" << endl;

        for (long W: warp_counts) {
            GpuBadChannelMask bcm(params, ranges, W);
            PipelineContext ctx(bcm, plan, make_beam_ids_for_timing(B), 0);
            ctx.allocate();

            KernelTimer kt(niter_timing, 1);
            long ichunk = 0;
            double dt = 0.0;

            while (kt.next()) {
                ctx.begin_batch(ichunk++, 0, kt.stream);
                bcm.launch(intensity, rfi_mask, ctx, kt.stream);
                ctx.end_batch();
                if (kt.warmed_up)
                    dt = kt.dt;
            }

            cout << "    warps_per_block = " << W
                 << ":  dt = " << (dt * 1.0e6) << " us"
                 << ",  bandwidth = " << (nbytes / dt / 1.0e9) << " GB/s" << endl;
        }

        if (probe.nmasked == F) {
            KernelTimer kt(niter_timing, 1);
            double dt = 0.0;

            while (kt.next()) {
                CUDA_CALL(cudaMemsetAsync(rfi_mask.data, 0, size_t(full), kt.stream));
                if (kt.warmed_up)
                    dt = kt.dt;
            }

            cout << "    cudaMemsetAsync of the whole mask, for comparison:  dt = "
                 << (dt * 1.0e6) << " us,  bandwidth = " << (full / dt / 1.0e9) << " GB/s" << endl;
        }
    }
}


}}  // namespace pirate::chimefrb
