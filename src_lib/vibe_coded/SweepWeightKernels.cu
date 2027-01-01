#include "../../include/pirate/vibe_coded/SweepWeightKernels.hpp"

#include <algorithm>
#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>   // CUDA_PEEK

using namespace std;
using namespace ksgpu;

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// The kernels are described in SweepWeightKernels.hpp, and the names of the arguments are the same.

static constexpr int max_segments = 32;
static constexpr int nterms = sweep_weights_nterms;


struct SweepSumArgs
{
    int nrows;                 // 2 * nterms: the first two axes of 'ring' and 'sums' as one
    int ndelays, ntout, N;
    int ngroups_ring, nring, nring_new, ring_pos;
    int tout0, dtout, delay0, ddelay;
    int ngroups, nsegments;
    int log2_steps;            // log2(2 * ngroups * nt_step)
    int flo[max_segments * 2]; // the subbands. (Both arrays are longer than any set of subbands that a tree can have.)
    int fhi[max_segments * 2];
};


// One thread per element (row, delay, output time) of 'sums'. It computes all subbands. The output time is the fastest
// index, so the lanes of a warp read neighboring time steps of the ring buffer.
//
// All times are integers in units of 1/(2*ngroups) samples, so that a time step begins exactly where it should.

__global__ void __launch_bounds__(128)
sws_sums(const float *ring, float *sums, const SweepSumArgs a)
{
    const long id = long(blockIdx.x) * 128 + threadIdx.x;
    if (id >= long(a.nrows) * a.ndelays * a.ntout)
        return;

    const int k = id % a.ntout;
    const int i = (id / a.ntout) % a.ndelays;
    const int row = id / (long(a.ntout) * a.ndelays);

    // Per-thread offsets.
    //   ring: before shape (nrows, ngroups_ring, nring), after shape (ngroups_ring, nring), contiguous
    //   sums: before shape (nrows, ndelays, ntout, N), after shape (N,), contiguous
    ring += long(row) * a.ngroups_ring * a.nring;
    sums += id * a.N;

    const int delay = a.delay0 + i * a.ddelay;
    const int tout = a.tout0 + k * a.dtout;
    const int width = a.ngroups / a.nsegments;

    // Sums over the groups of each segment.
    float segment[max_segments];

    for (int s = 0; s < a.nsegments; s++) {
        float x = 0.0f;
        for (int j = s*width; j < (s+1)*width; j++) {
            const int t = 2 * a.ngroups * tout - delay * (2*a.ngroups - 2*j - 1);
            const int step = min(t >> a.log2_steps, a.nring_new - 1);     // relative to the chunk. (The shift rounds down, also if t < 0.)
            int pos = a.ring_pos + step;
            pos += (pos < 0) ? a.nring : 0;
            x += ring[long(j) * a.nring + pos];
        }
        segment[s] = x;
    }

    for (int n = 0; n < a.N; n++) {
        float x = 0.0f;
        for (int s = a.flo[n]; s < a.fhi[n]; s++)
            x += segment[s];
        sums[n] = x;
    }
}


void launch_sweep_sums(Array<float> &sums, const Array<float> &ring, long nt_step, long ring_pos, long nring_new,
                       long tout0, long dtout, long delay0, long ddelay, long ngroups, long nsegments,
                       const Array<int> &n_to_flo, const Array<int> &n_to_fhi, cudaStream_t stream)
{
    xassert_eq(sums.ndim, 5);
    xassert_eq(ring.ndim, 4);
    xassert_eq(n_to_flo.ndim, 1);

    const long ndelays = sums.shape[2], ntout = sums.shape[3], N = sums.shape[4];
    const long ngroups_ring = ring.shape[2], nring = ring.shape[3];

    xassert_shape_eq(sums, ({2, nterms, ndelays, ntout, N}));
    xassert_shape_eq(ring, ({2, nterms, ngroups_ring, nring}));
    xassert_shape_eq(n_to_flo, ({N}));
    xassert_shape_eq(n_to_fhi, ({N}));
    xassert(sums.is_fully_contiguous() && sums.on_gpu());
    xassert(ring.is_fully_contiguous() && ring.on_gpu());
    xassert(n_to_flo.is_fully_contiguous() && n_to_flo.on_host());
    xassert(n_to_fhi.is_fully_contiguous() && n_to_fhi.on_host());

    auto is_power_of_two = [](long x) { return (x > 0) && ((x & (x-1)) == 0); };
    xassert(is_power_of_two(nt_step));
    xassert(is_power_of_two(ngroups));
    xassert(is_power_of_two(nsegments));
    xassert_le(nsegments, min(ngroups, long(max_segments)));
    xassert_le(ngroups, ngroups_ring);
    xassert((ndelays > 0) && (ntout > 0) && (N > 0) && (dtout > 0) && (delay0 >= 0) && (ddelay >= 0));
    xassert_le(N, 2*max_segments);

    xassert_gt(nring_new, 0);
    xassert_divisible(nring, nring_new);
    xassert_divisible(ring_pos, nring_new);
    xassert((ring_pos >= 0) && (ring_pos < nring));

    // The earliest sample that is read must be in the ring buffer.
    const long longest = delay0 + (ndelays-1) * ddelay;
    xassert_ge(tout0 - longest, -(nring - nring_new) * nt_step);

    // No integer overflow in the kernel.
    const long latest = max(abs(tout0), abs(tout0 + (ntout-1) * dtout));
    xassert_lt(2 * ngroups * (longest + latest), 1L << 31);

    SweepSumArgs a;
    a.nrows = 2 * nterms;
    a.ndelays = ndelays;
    a.ntout = ntout;
    a.N = N;
    a.ngroups_ring = ngroups_ring;
    a.nring = nring;
    a.nring_new = nring_new;
    a.ring_pos = ring_pos;
    a.tout0 = tout0;
    a.dtout = dtout;
    a.delay0 = delay0;
    a.ddelay = ddelay;
    a.ngroups = ngroups;
    a.nsegments = nsegments;
    a.log2_steps = 0;
    while ((1L << a.log2_steps) < 2 * ngroups * nt_step)
        a.log2_steps++;

    for (long n = 0; n < N; n++) {
        a.flo[n] = n_to_flo.data[n];
        a.fhi[n] = n_to_fhi.data[n];
        xassert((0 <= a.flo[n]) && (a.flo[n] < a.fhi[n]) && (a.fhi[n] <= nsegments));
    }

    const long nthreads = a.nrows * ndelays * ntout;
    sws_sums<<< int((nthreads + 127) / 128), 128, 0, stream >>> (ring.data, sums.data, a);
    CUDA_PEEK("sws_sums");
}


// -------------------------------------------------------------------------------------------------


struct SweepWeightArgs
{
    long nthreads;             // ndm_wt * nt_wt * N
    int nt_wt, N, P;
    int ncells, repeat;        // DM cells of the tables, and how many DM cells of the weights array each of them covers
    int ntout, ntout_step;
    int ntout_cell;            // output times per time cell
    int icell;
    float min_neff;
};


// One thread per (DM cell, time cell, subband) of the weights array. It computes all P profiles.
//
// The reads and writes are not whole cache lines per warp: the lanes are neighboring subbands, whose data are up to
// P floats apart. At CHIME's size, this kernel takes 0.6 ms per chunk for all trees, and sws_sums() 1.1 ms.

__global__ void __launch_bounds__(128)
sws_weights(const float *sums, const float *factors, const float *flat_variance, const float *loss, const int *first_cell,
            float *weights, const SweepWeightArgs a)
{
    const long id = long(blockIdx.x) * 128 + threadIdx.x;
    if (id >= a.nthreads)
        return;

    const int n = id % a.N;
    const int t = (id / a.N) % a.nt_wt;
    const int d = id / (long(a.N) * a.nt_wt) / a.repeat;
    const long cell = long(d) * a.N + n;

    // Per-thread offsets.
    //   weights: before shape (ndm_wt, nt_wt, N, P), after shape (P,)
    //   factors: before shape (ncells, N, P, nterms), after shape (P, nterms)
    //   flat_variance, loss: before shape (ncells, N, P), after shape (P,)
    //   sums: before shape (2*nterms, ncells+1, ntout, N), after shape (2*nterms, 2, ntout_cell),
    //         strides ((ncells+1)*ntout*N, ntout*N, N)
    weights += id * a.P;
    factors += cell * a.P * nterms;
    flat_variance += cell * a.P;
    loss += cell * a.P;
    sums += (long(d) * a.ntout + t * a.ntout_step) * a.N + n;

    float largest[2][nterms];

    for (int m = 0; m < 2; m++) {
        for (int i = 0; i < nterms; i++) {
            const float *p = sums + long(m*nterms + i) * (a.ncells + 1) * a.ntout * a.N;
            float x = 0.0f;
            for (int k = 0; k < a.ntout_cell; k++)
                x = fmaxf(x, fmaxf(p[long(k) * a.N], p[long(k + a.ntout) * a.N]));
            largest[m][i] = x;
        }
    }

    const bool filled = (a.icell + t >= first_cell[cell]);

    for (int p = 0; p < a.P; p++) {
        float Y = 0.0f, Y2 = 0.0f;
        for (int i = 0; i < nterms; i++) {
            Y += factors[p*nterms + i] * largest[0][i];
            Y2 += factors[p*nterms + i] * largest[1][i];
        }

        float w = 0.0f;
        if (filled && (Y > 0.0f) && (Y2 > 0.0f)) {
            // In this order, so that the squares can't overflow.
            const float neff = (Y / Y2) * (Y / flat_variance[p]);
            if (neff > a.min_neff)
                w = rsqrtf(Y * loss[p]);
        }
        weights[p] = w;
    }
}


void launch_sweep_weights(Array<float> &weights, const Array<float> &sums, const Array<float> &factors,
                          const Array<float> &flat_variance, const Array<float> &loss, const Array<int> &first_cell,
                          long icell, long ntout_step, double min_neff, cudaStream_t stream)
{
    xassert_eq(weights.ndim, 4);
    xassert_eq(sums.ndim, 5);

    const long ndm_wt = weights.shape[0], nt_wt = weights.shape[1], N = weights.shape[2], P = weights.shape[3];
    const long ncells = sums.shape[2] - 1, ntout = sums.shape[3];

    xassert_gt(ncells, 0);
    xassert_divisible(ndm_wt, ncells);
    xassert_shape_eq(sums, ({2, nterms, ncells+1, ntout, N}));
    xassert_shape_eq(factors, ({ncells, N, P, nterms}));
    xassert_shape_eq(flat_variance, ({ncells, N, P}));
    xassert_shape_eq(loss, ({ncells, N, P}));
    xassert_shape_eq(first_cell, ({ncells, N}));

    for (const Array<float> *a : {(const Array<float> *) &weights, &sums, &factors, &flat_variance, &loss})
        xassert(a->is_fully_contiguous() && a->on_gpu());
    xassert(first_cell.is_fully_contiguous() && first_cell.on_gpu());

    xassert_gt(ntout_step, 0);
    xassert_ge(ntout, (nt_wt-1) * ntout_step + 1);
    xassert_ge(icell, 0);
    xassert((min_neff >= 0.0) && (min_neff < 1.0));

    SweepWeightArgs a;
    a.nthreads = ndm_wt * nt_wt * N;
    a.nt_wt = nt_wt;
    a.N = N;
    a.P = P;
    a.ncells = ncells;
    a.repeat = ndm_wt / ncells;
    a.ntout = ntout;
    a.ntout_step = ntout_step;
    a.ntout_cell = ntout - (nt_wt-1) * ntout_step;
    a.icell = min(icell, 1L << 30);
    a.min_neff = min_neff;

    sws_weights<<< int((a.nthreads + 127) / 128), 128, 0, stream >>>
        (sums.data, factors.data, flat_variance.data, loss.data, first_cell.data, weights.data, a);
    CUDA_PEEK("sws_weights");
}


}}  // namespace pirate::vibe_coded
