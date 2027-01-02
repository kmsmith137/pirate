#include "../../include/pirate/vibe_coded/NestedBoxClipper.hpp"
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
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// Overview of a launch:
//
//   1. GpuWrmsKernel computes the mean and variance of each channel.
//
//   2. nested_box_cells_kernel divides each channel by its rms, and sums over "cells". A cell is the
//      largest block of samples such that every inner box is 1, 2 or 4 whole cells. (More than one,
//      if an inner box is as large as the outer box along some axis, since outer boxes are half a box
//      apart.) A cell is a pair (S,n): the sum of its good samples, and their number.
//
//   3. nested_box_flags_kernel computes one flag per outer box.
//
//   4. nested_box_apply_kernel updates the memory (if there is one), and clears the bits of the
//      flagged boxes in the RFI mask.
//
// The intensity is read twice (steps 1 and 2). A single pass would need the sums per channel to be
// kept until the rms is known. That is more complicated, and the gain is about 1% of the running
// time of a CHIME RFI chain.
//
// All kernels use a flat index over warps, which is split into the array indices that the warp handles.
// The number of warps per block doesn't matter for the result.

static constexpr int warps_per_block = 8;


// The box and cell sizes (the 'int' members) are powers of two.
struct GpuNestedBoxClipper::Geometry
{
    long nbeams;
    long F, T;     // channels, and samples (nt_padded)

    // Outer boxes start at multiples of half a box. Box (p,q) starts at channel p*hf and sample q*ht,
    // and exists if p <= P-2 and q <= Q-2.
    int hf, ht;    // half of an outer box: channels, samples
    long P, Q;     // half boxes in the array: F/hf, T/ht (rounded down)
    long Q_unpadded;   // half boxes in the first nt_unpadded samples

    int cf, ct;    // cell: channels, samples
    long NF, NT;   // cells in the array: F/cf, T/ct (rounded down)

    int mf, mt;    // inner boxes in an outer box
    int df, dt;    // cells in an inner box (each 1 or 2)
};


// Sum of 'x' over the warp.
__device__ __forceinline__ float warp_sum(float x)
{
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}


// -------------------------------------------------------------------------------------------------
//
// Step 2: cells.
//
// One warp per group of cells: the cells of one beam and frequency cell, in a range of max(32,ct)
// time samples. Each lane sums every 32nd sample. Then the sums are combined between the lanes
// that belong to one cell.


__global__ void __launch_bounds__(32 * warps_per_block)
nested_box_cells_kernel(float2 *cells, const float *intensity, const uint *rfi_mask,
                        const float *mean, const float *var, GpuNestedBoxClipper::Geometry g, long nwarps)
{
    const int lane = threadIdx.x;
    const int nwords = max(g.ct / 32, 1);         // the warp's time range, in units of 32 samples
    const int nlanes = min(g.ct, 32);             // lanes per cell
    const long ntiles = (g.T / 32) / nwords;      // warps per frequency cell

    long w = long(blockIdx.x) * blockDim.y + threadIdx.y;
    if (w >= nwarps)
        return;

    const long it = w % ntiles;   // time range
    const long ic = w / ntiles;   // beam and frequency cell, ic = b*NF + (frequency cell)

    // Apply per-warp pointer offsets, using F = NF*cf.
    //   intensity: (B, F, T) contiguous     ->  (cf, 32*nwords), strides (T, 1)
    //   rfi_mask:  (B, F, T/32) contiguous  ->  (cf, nwords), strides (T/32, 1)
    //   mean, var: (B, F) contiguous        ->  (cf,)
    //   cells:     (B, NF, NT) contiguous   ->  (32/nlanes,)
    const long nw = g.T / 32;
    intensity += (ic * g.cf) * g.T + it * (32 * nwords);
    rfi_mask += (ic * g.cf) * nw + it * nwords;
    mean += ic * g.cf;
    var += ic * g.cf;
    cells += ic * g.NT + it * (32 / nlanes);

    float S = 0.0f;
    float n = 0.0f;

    for (int c = 0; c < g.cf; c++) {
        // The mean square of the good samples. (GpuWrmsKernel sets the variance to zero if it is below
        // about 1e-10 mean^2, which is harmless here.) A channel of zeros stays zero.
        const float ms = var[c] + mean[c] * mean[c];
        const float scale = (ms > 0.0f) ? (1.0f / sqrtf(ms)) : 0.0f;

        for (int k = 0; k < nwords; k++) {
            if ((rfi_mask[c*nw + k] >> lane) & 1U) {
                S += scale * intensity[c*g.T + 32*k + lane];
                n += 1.0f;
            }
        }
    }

    for (int d = 1; d < nlanes; d *= 2) {
        S += __shfl_xor_sync(0xffffffffu, S, d);
        n += __shfl_xor_sync(0xffffffffu, n, d);
    }

    if ((lane & (nlanes-1)) == 0)
        cells[lane / nlanes] = make_float2(S, n);
}


// -------------------------------------------------------------------------------------------------
//
// Step 3: one flag per outer box, in an array of shape (nbeams, P, Q). One warp per element, and the
// lanes share the box's inner boxes. The last row and column (p = P-1 or q = Q-1) are not boxes. They
// are set to zero, so that step 4 needs no special case.


// Sums the cells of one inner box. 'cells' points to its first cell.
__device__ __forceinline__ float2 sum_inner_box(const float2 *cells, const GpuNestedBoxClipper::Geometry &g)
{
    float2 ret = make_float2(0.0f, 0.0f);

    for (int i = 0; i < g.df; i++) {
        for (int j = 0; j < g.dt; j++) {
            const float2 x = cells[i*g.NT + j];
            ret.x += x.x;
            ret.y += x.y;
        }
    }

    return ret;
}


// The significance of an outer box, on all lanes of a warp, or 0 if it has no data. 'cells' points to the
// box's first cell. This version uses the mean square of the inner boxes.
__device__ __forceinline__ float mean_square_significance(const float2 *cells, const GpuNestedBoxClipper::Geometry &g)
{
    float sum_S2 = 0.0f;
    float sum_n = 0.0f;
    float sum_n2 = 0.0f;

    for (int k = threadIdx.x; k < g.mf * g.mt; k += 32) {
        const int i = k / g.mt;
        const int j = k % g.mt;
        const float2 x = sum_inner_box(cells + i*g.df*g.NT + j*g.dt, g);

        sum_S2 += x.x * x.x;
        sum_n += x.y;
        sum_n2 += x.y * x.y;
    }

    sum_S2 = warp_sum(sum_S2);
    sum_n = warp_sum(sum_n);
    sum_n2 = warp_sum(sum_n2);

    if (sum_n == 0.0f)
        return 0.0f;

    const float ndof = sum_n * sum_n / sum_n2;   // effective number of inner boxes
    return (sum_S2 / sum_n - 1.0f) * sqrtf(0.5f * ndof);
}


// The same, from the products of inner boxes at time lags lag0 <= lag <= lag1.
__device__ __forceinline__ float lagged_significance(const float2 *cells, int lag0, int lag1,
                                                     const GpuNestedBoxClipper::Geometry &g)
{
    float sum_SS = 0.0f;
    float sum_nn = 0.0f;

    for (int k = threadIdx.x; k < g.mf * g.mt; k += 32) {
        const int i = k / g.mt;
        const int j = k % g.mt;
        const float2 *row = cells + i*g.df*g.NT;
        const int jmax = min(j + lag1, g.mt - 1);

        // Sum over the later boxes first, and then multiply once.
        float2 y = make_float2(0.0f, 0.0f);
        for (int j2 = j + lag0; j2 <= jmax; j2++) {
            const float2 t = sum_inner_box(row + j2*g.dt, g);
            y.x += t.x;
            y.y += t.y;
        }

        const float2 x = sum_inner_box(row + j*g.dt, g);
        sum_SS += x.x * y.x;
        sum_nn += x.y * y.y;
    }

    sum_SS = warp_sum(sum_SS);
    sum_nn = warp_sum(sum_nn);
    return (sum_nn > 0.0f) ? (sum_SS / sqrtf(sum_nn)) : 0.0f;
}


// If lag0 is 0, then there are no lags.
__global__ void __launch_bounds__(32 * warps_per_block)
nested_box_flags_kernel(uint *flags, const float2 *cells, float sigma, int lag0, int lag1,
                        GpuNestedBoxClipper::Geometry g)
{
    const long w = long(blockIdx.x) * blockDim.y + threadIdx.y;
    if (w >= g.nbeams * g.P * g.Q)
        return;

    const long q = w % g.Q;
    const long p = (w / g.Q) % g.P;
    const long b = w / (g.P * g.Q);
    bool flag = false;

    if ((p < g.P-1) && (q < g.Q-1)) {
        // Apply per-warp pointer offset.
        //   before: shape (B, NF, NT), contiguous
        //   after: shape (mf*df, mt*dt), strides (NT, 1): the cells of the outer box
        cells += (b*g.NF + p*(g.hf/g.cf)) * g.NT + q*(g.ht/g.ct);

        const float significance = (lag0 > 0) ? lagged_significance(cells, lag0, lag1, g)
                                              : mean_square_significance(cells, g);
        flag = (significance > sigma);   // note that sigma > 0
    }

    if (threadIdx.x == 0)
        flags[w] = flag;
}


// -------------------------------------------------------------------------------------------------
//
// Step 4: update the memory, and clear the bits of the flagged boxes. One warp per beam and half box in
// frequency, which handles all of the half box's channels and times. So no two warps share a word of the
// RFI mask, as needed for a read-modify-write without atomics.
//
// The memory is one number per warp: a running average, over chunks, of the fraction of the chunk's
// time that is in flagged boxes. (All channels of a half box are in the same boxes.) The flags are
// only used if it is above a threshold.


// Is half box (p,q) in a flagged box? Up to four outer boxes contain it. 'flags' has shape (P,Q).
__device__ __forceinline__ bool half_box_flagged(const uint *flags, long p, long q, long Q)
{
    uint ret = flags[p*Q + q];
    if (q > 0)
        ret |= flags[p*Q + q-1];
    if (p > 0)
        ret |= flags[(p-1)*Q + q];
    if ((p > 0) && (q > 0))
        ret |= flags[(p-1)*Q + q-1];
    return ret != 0;
}


__global__ void __launch_bounds__(32 * warps_per_block)
nested_box_apply_kernel(uint *rfi_mask, const uint *flags, float *memory, float memory_weight,
                        float memory_threshold, GpuNestedBoxClipper::Geometry g)
{
    const long w = long(blockIdx.x) * blockDim.y + threadIdx.y;
    if (w >= g.nbeams * g.P)
        return;

    const long p = w % g.P;
    const long b = w / g.P;
    const long nw = g.T / 32;

    // Apply per-warp pointer offsets, using F = P*hf.
    //   flags:     (B, P, Q) contiguous     ->  (P, Q) contiguous
    //   rfi_mask:  (B, F, T/32) contiguous  ->  (hf, T/32) contiguous
    flags += b * g.P * g.Q;
    rfi_mask += w * g.hf * nw;

    // If there is no memory, then the pointer is NULL.
    if (memory) {
        float count = 0.0f;
        for (long q = threadIdx.x; q < g.Q_unpadded; q += 32)
            count += half_box_flagged(flags, p, q, g.Q) ? 1.0f : 0.0f;

        const float fraction = warp_sum(count) / float(g.Q_unpadded);
        const float m = memory[w] + memory_weight * (fraction - memory[w]);

        // Every lane has read the old value.
        __syncwarp();
        if (threadIdx.x == 0)
            memory[w] = m;

        if (!(m > memory_threshold))
            return;
    }

    for (long iw = threadIdx.x; iw < nw; iw += 32) {
        uint bits = 0;   // samples to mask, in word iw

        if (g.ht >= 32) {
            // The word is part of one half box. There can be samples after the last half box.
            const long q = (32*iw) / g.ht;
            if ((q < g.Q) && half_box_flagged(flags, p, q, g.Q))
                bits = 0xffffffffU;
        }
        else {
            // The word is 32/ht half boxes.
            const uint half_box_bits = (1U << g.ht) - 1U;
            for (int k = 0; k < 32/g.ht; k++)
                if (half_box_flagged(flags, p, iw*(32/g.ht) + k, g.Q))
                    bits |= half_box_bits << (k * g.ht);
        }

        if (bits != 0)
            for (int c = 0; c < g.hf; c++)
                rfi_mask[c*nw + iw] &= ~bits;
    }
}


// -------------------------------------------------------------------------------------------------
//
// Host code


static bool _is_power_of_two(long n)
{
    return (n > 0) && ((n & (n-1)) == 0);
}


// Checks all arguments of the constructor, and returns sigma. Called after the base class is constructed,
// so that a bad nt_unpadded is reported as such.
static double _checked_sigma(const string &class_name, const PipelineTransform::Params &params, const array<long,2> &outer,
                             const array<long,2> &inner, double sigma, const optional<array<long,2>> &lags,
                             const optional<array<double,2>> &memory)
{
    const long nt_unpadded = params.nt_unpadded;
    stringstream ss;
    ss << class_name << ": ";

    // The tests on doubles are written so that NaN fails.
    if (!_is_power_of_two(outer[0]) || !_is_power_of_two(outer[1]) || (outer[0] < 2) || (outer[1] < 2))
        ss << "expected 'outer' (channels, time samples) to be two powers of two, at least 2, got ("
           << outer[0] << "," << outer[1] << ")";
    else if (!_is_power_of_two(inner[0]) || !_is_power_of_two(inner[1]) || (inner[0] > outer[0]) || (inner[1] > outer[1]))
        ss << "expected 'inner' (channels, time samples) to be two powers of two, at most outer=("
           << outer[0] << "," << outer[1] << "), got (" << inner[0] << "," << inner[1] << ")";
    else if (nt_unpadded % outer[1])
        ss << "expected nt_unpadded to be a multiple of the time samples in an outer box, got nt_unpadded="
           << nt_unpadded << " and outer=(" << outer[0] << "," << outer[1] << ")";
    else if (!((sigma > 0.0) && isfinite(sigma)))
        ss << "expected sigma to be positive and finite, got " << sigma;
    else if (lags && !((1 <= (*lags)[0]) && ((*lags)[0] <= (*lags)[1]) && ((*lags)[1] < outer[1]/inner[1])))
        ss << "expected 'lags' (first, last) to satisfy 1 <= first <= last < " << (outer[1]/inner[1])
           << " (the inner boxes along time in an outer box), got (" << (*lags)[0] << "," << (*lags)[1] << ")";
    else if (memory && !(((*memory)[0] > 0.0) && isfinite((*memory)[0])))
        ss << "expected the time constant of 'memory' (seconds) to be positive and finite, got " << (*memory)[0];
    else if (memory && !(((*memory)[1] >= 0.0) && ((*memory)[1] < 1.0)))
        ss << "expected the flagged fraction of 'memory' to be in [0,1), got " << (*memory)[1];
    else
        return sigma;

    throw runtime_error(ss.str());
}


GpuNestedBoxClipper::GpuNestedBoxClipper(const Params &params_,
                                         const array<long,2> &outer_, const array<long,2> &inner_, double sigma_,
                                         const optional<array<long,2>> &lags_, const optional<array<double,2>> &memory_) :
    PipelineTransform("GpuNestedBoxClipper", params_),
    outer(outer_),
    inner(inner_),
    sigma(_checked_sigma(class_name, params_, outer_, inner_, sigma_, lags_, memory_)),
    lags(lags_),
    memory(memory_),
    _wrms_kernel(nt_padded, /*niter=*/1, /*iter_sigma=*/0.0, /*two_pass=*/true)
{
    if (memory)
        prelude_timescale = (*memory)[0];
}


GpuNestedBoxClipper::Geometry GpuNestedBoxClipper::_geometry() const
{
    Geometry g;
    g.nbeams = nbeams;
    g.F = nfreq;
    g.T = nt_padded;
    g.hf = outer[0] / 2;
    g.ht = outer[1] / 2;
    g.P = g.F / g.hf;
    g.Q = g.T / g.ht;
    g.Q_unpadded = nt_unpadded / g.ht;
    g.cf = min(inner[0], outer[0]/2);
    g.ct = min(inner[1], outer[1]/2);
    g.NF = g.F / g.cf;
    g.NT = g.T / g.ct;
    g.mf = outer[0] / inner[0];
    g.mt = outer[1] / inner[1];
    g.df = inner[0] / g.cf;
    g.dt = inner[1] / g.ct;
    return g;
}


void GpuNestedBoxClipper::initialize_inner(PipelineContext &ctx)
{
    if (nfreq != nfreq_coarse)
        throw runtime_error(class_name + ": the transform needs an RFI mask with one channel per channel of the intensity, got nfreq=" + to_string(nfreq)
                            + " and nfreq_coarse=" + to_string(nfreq_coarse) + "."
                            " Put it inside an RfiMaskPipeline, which runs its transforms at nfreq_coarse channels");

    if (nfreq % outer[0]) {
        stringstream ss;
        ss << class_name << ": expected nfreq to be a multiple of the channels in an outer box, got nfreq=" << nfreq
           << " and outer=(" << outer[0] << "," << outer[1] << ")";
        throw runtime_error(ss.str());
    }

    const Geometry g = _geometry();

    pa_mean = create_array<float> (ctx, "mean", {nfreq}, false, false);              // is_global=false, persistent=false
    pa_var = create_array<float> (ctx, "var", {nfreq}, false, false);                // is_global=false, persistent=false
    pa_cells = create_array<float> (ctx, "cells", {g.NF, g.NT, 2}, false, false);    // is_global=false, persistent=false
    pa_flags = create_array<uint> (ctx, "flags", {g.P, g.Q}, false, false);          // is_global=false, persistent=false

    // The workspace of the wrms kernel, which is proportional to the number of channels in all beams.
    pa_wrms = create_array<float> (ctx, "wrms", {_wrms_kernel.scratch_nelts(nfreq)}, false, false);    // is_global=false, persistent=false

    if (memory)
        pa_average = create_array<float> (ctx, "average", {g.P}, false, true);    // is_global=false, persistent=true
}


void GpuNestedBoxClipper::launch_inner(PipelineContext &ctx, cudaStream_t stream) const
{
    Array<float> intensity = ctx.intensity();
    Array<uint> rfi_mask = ctx.rfi_mask();

    const Geometry g = _geometry();

    Array<uint> flags = ctx[pa_flags];
    float2 *cells = reinterpret_cast<float2 *> (ctx[pa_cells].data);
    float *average = memory ? ctx[pa_average].data : nullptr;

    // Step 1. One row per beam and channel. The kernel wants one-dimensional arrays.
    const long nrows = nbeams * nfreq;
    Array<float> mean = ctx[pa_mean].reshape({nrows});
    Array<float> var = ctx[pa_var].reshape({nrows});
    Array<float> wrms_scratch = ctx[pa_wrms].reshape({_wrms_kernel.scratch_nelts(nrows)});
    _wrms_kernel.launch_masked(mean, var, intensity.reshape({nrows, nt_padded}),
                               rfi_mask.reshape({nrows, nt_padded/32}), wrms_scratch, stream);

    const dim3 nthreads(32, warps_per_block);
    auto nblocks = [](long nwarps) { return (nwarps + warps_per_block - 1) / warps_per_block; };

    // Step 2. The number of warps per frequency cell must be 'ntiles' in the kernel.
    const long ncwarps = nbeams * g.NF * ((g.T / 32) / max(g.ct / 32, 1));
    nested_box_cells_kernel <<< nblocks(ncwarps), nthreads, 0, stream >>>
        (cells, intensity.data, rfi_mask.data, mean.data, var.data, g, ncwarps);
    CUDA_PEEK("nested_box_cells_kernel");

    // Step 3.
    nested_box_flags_kernel <<< nblocks(nbeams * g.P * g.Q), nthreads, 0, stream >>>
        (flags.data, cells, float(sigma), lags ? (*lags)[0] : 0, lags ? (*lags)[1] : 0, g);
    CUDA_PEEK("nested_box_flags_kernel");

    // Step 4. The weight of the present chunk in the running average is 1 - exp(-(chunk length)/timescale).
    const double weight = memory ? -expm1(-nt_unpadded * dt_sample / (*memory)[0]) : 0.0;
    const double threshold = memory ? (*memory)[1] : 0.0;
    nested_box_apply_kernel <<< nblocks(nbeams * g.P), nthreads, 0, stream >>>
        (rfi_mask.data, flags.data, average, float(weight), float(threshold), g);
    CUDA_PEEK("nested_box_apply_kernel");
}


// -------------------------------------------------------------------------------------------------


void GpuNestedBoxClipper::time_selected()
{
    struct Setting {
        array<long,2> outer, inner;
        double sigma;
        optional<array<long,2>> lags;
        optional<array<double,2>> memory;
    };

    const vector<Setting> settings = {
        { {16,16}, {16,1}, 4.5, nullopt, array<double,2>{60.0,0.003} },
        { {64,64}, {64,4}, 4.5, nullopt, array<double,2>{60.0,0.003} },
        { {16,1024}, {4,64}, 7.0, nullopt, nullopt },
        { {16,1024}, {4,4}, 4.5, array<long,2>{3,12}, nullopt }
    };

    const long F = 1024, U = 4096, P = 1024, T = U + P;
    const int niter_timing = 50;

    for (long B: {1L, 8L}) {
        // The intensity and the mask are read twice, by GpuWrmsKernel and by nested_box_cells_kernel.
        const double nbytes = 2.0 * (4.0 + 1.0/8.0) * B * F * T;
        double dt_tot = 0.0;

        cout << "\nGpuNestedBoxClipper::time_selected()\n"
             << "    (B, F, T) = (" << B << ", " << F << ", " << T << ")\n"
             << "    two passes over the intensity and the mask = " << (nbytes / 1.0e9) << " GB" << endl;

        for (const Setting &s: settings) {
            GpuNestedBoxClipper c(Params::make_for_timing(U, P), s.outer, s.inner, s.sigma, s.lags, s.memory);
            PipelineContext ctx(c, make_plan_for_timing(B, F, F, U), make_beam_ids_for_timing(B), 0);
            allocate_for_timing(ctx);

            KernelTimer kt(niter_timing, 1);
            fill_for_timing(ctx, kt.streams.at(0));      // on this noise, almost nothing is flagged, so the mask stays nearly the same
            long ichunk = 1;
            while (kt.next()) {
                ctx.begin_batch(ichunk++, 0, kt.stream);
                c.launch(ctx, kt.stream);
                ctx.end_batch();
            }

            cout << "    outer = (" << s.outer[0] << "," << s.outer[1] << "), inner = (" << s.inner[0] << ","
                 << s.inner[1] << ")" << (s.lags ? ", lags" : "") << (s.memory ? ", memory" : "")
                 << ":  dt = " << (kt.dt * 1.0e3) << " ms,  " << (kt.dt * 1.0e3 / B) << " ms per beam"
                 << ",  bandwidth = " << (nbytes / kt.dt / 1.0e9) << " GB/s" << endl;
            dt_tot += kt.dt;
        }

        cout << "    all four:  dt = " << (dt_tot * 1.0e3) << " ms,  " << (dt_tot * 1.0e3 / B) << " ms per beam" << endl;
    }
}


}}  // namespace pirate::vibe_coded
