#include "../../include/pirate/chimefrb/SplineDetrender.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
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


// The spline fit at one time sample couples all channels. So the data are first reduced to a few
// sums per time sample. There are three kernels:
//
//   1. accumulate:  G_jl[t] = sum_f w[f,t] phi_j(f) phi_l(f)   and   U_j[t] = sum_f w[f,t] phi_j(f) d[f,t],
//                   where d is the intensity, and w is 1 at a good sample and 0 at a masked one
//   2. solve:       (G + strength * R) a = U, for the spline's coefficients a_j[t]
//   3. subtract:    d[f,t] -= sum_j a_j[t] phi_j(f), at every channel
//
// BASIS. The coefficients of the spline are (value, slope) at each bin edge. In bin b, four basis
// functions phi_j are nonzero, with j = 2b .. 2b+3: the cubic Hermite functions of x, the position
// within the bin (0 <= x <= 1),
//
//     h00 = (1-x)^2 (1+2x)    h10 = (1-x)^2 x    h01 = x^2 (3-2x)    h11 = x^2 (x-1).
//
// Neighboring bins share the coefficients of their common edge, which makes the spline C^1. So G
// is a banded matrix: G_jl = 0 for |j-l| > 3. The formulas, the bin edges and x are copied from
// rf_kernels' _spline_detrender_init().
//
// PENALTY. sum_bins int_0^1 (db/dx)^2 dx = a^T R a, where R has the same bands as G. Its strength
// is (epsilon/nbins) times the number of good channels.
//
// FREQ-RANGES. Each bin is divided into freq-ranges, which are processed by different blocks of
// kernels 1 and 3. Kernel 1 writes separate sums for each freq-range, and kernel 2 adds them. The
// array fr_desc has shape (nfrange, 3), and contains (first channel, last channel + 1, 2b).
//
// REPRODUCIBILITY. Results are bit-identical from run to run, since no kernel uses atomics. The
// freq-ranges fix the order of the sums over channels, so they may not depend on the number of beams.


static constexpr int PASS_THREADS = 256;   // block size of kernels 1 and 3
static constexpr int NPHI = 4;             // basis functions that are nonzero at a channel
static constexpr int NPAIR = 10;           // pairs of them
static constexpr int NCOMP = NPAIR + NPHI; // sums per freq-range: G, then U
static constexpr int NB = 3;               // half-bandwidth of the matrix


// -------------------------------------------------------------------------------------------------
//
// Kernel 1: accumulate.
//
// gridDim = (ceil(T/PASS_THREADS), nfrange, M), blockDim = PASS_THREADS. Each thread processes one
// time sample, and loops over the channels of its freq-range. So a warp reads one full cache line
// of the intensity, and one word of the mask, per channel.
//
//   data      intensity, shape (M, nfreq, T)
//   mask      RFI mask (rfi_mask.hpp), shape (M, nfreq/r, T/32)
//   gu        output, shape (M, nfrange, NCOMP, T). The pairs of G are in the order (0,0), (0,1), ...
//   phi_tab   shape (nfreq, NPHI): the four basis functions
//   prod_tab  shape (nfreq, NPAIR): their products, in the same order as in gu

__global__ void __launch_bounds__(PASS_THREADS)
spline_accumulate_kernel(const float *data, const uint *mask, float *gu,
                         const float *phi_tab, const float *prod_tab, const int *fr_desc,
                         int nfreq, int r, int nfrange, int T)
{
    const int t = blockIdx.x*PASS_THREADS + threadIdx.x;
    const int fr = blockIdx.y;
    const int m = blockIdx.z;

    // T need not be a multiple of PASS_THREADS. (There is no __syncthreads() in this kernel, so
    // an early return is safe.)
    if (t >= T)
        return;

    const int f_lo = fr_desc[3*fr + 0];
    const int f_hi = fr_desc[3*fr + 1];

    // Apply per-block and per-thread offsets to the intensity.
    //   before: shape (M, nfreq, T), contiguous
    //   after:  shape (nfreq,), stride T
    data += (long(m)*nfreq)*T + t;

    // The same for the mask, where this thread's sample is one bit of each word.
    //   before: shape (M, nfreq/r, T/32), contiguous
    //   after:  shape (nfreq/r,), stride T/32
    const int nw = T >> 5;
    const int bit = t & 31;
    mask += (long(m)*(nfreq/r))*nw + (t >> 5);

    float acc[NCOMP];
    #pragma unroll
    for (int c = 0; c < NCOMP; c++)
        acc[c] = 0.0f;

    // The sum has two levels, for accuracy. A flat float32 sum over a freq-range of several hundred
    // channels has a rounding error of ~23 eps_mach. With blocks of 32 channels it is ~10.
    for (int f0 = f_lo; f0 < f_hi; f0 += 32) {
        const int f1 = min(f0 + 32, f_hi);

        float blk[NCOMP];
        #pragma unroll
        for (int c = 0; c < NCOMP; c++)
            blk[c] = 0.0f;

        #pragma unroll 4
        for (int f = f0; f < f1; f++) {
            const float d = data[long(f)*T];
            const bool good = (mask[long(f/r)*nw] >> bit) & 1U;

            // A masked sample may be NaN, so its intensity must be replaced by zero, not
            // multiplied by zero.
            const float w  = good ? 1.0f : 0.0f;
            const float wd = good ? d : 0.0f;

            #pragma unroll
            for (int p = 0; p < NPAIR; p++)
                blk[p] += w * __ldg(prod_tab + long(f)*NPAIR + p);
            #pragma unroll
            for (int a = 0; a < NPHI; a++)
                blk[NPAIR+a] += wd * __ldg(phi_tab + long(f)*NPHI + a);
        }

        #pragma unroll
        for (int c = 0; c < NCOMP; c++)
            acc[c] += blk[c];
    }

    gu += ((long(m)*nfrange + fr)*NCOMP)*T + t;
    #pragma unroll
    for (int c = 0; c < NCOMP; c++)
        gu[long(c)*T] = acc[c];
}


// -------------------------------------------------------------------------------------------------
//
// Kernel 2: solve.
//
// gridDim = (T/S, M), blockDim = S (see choose_solve_threads()). Each thread processes one time
// sample: it adds the sums of all freq-ranges, adds the penalty, and solves the banded linear
// system by a Cholesky factorization. The threads of a block work independently.
//
//   gu       from kernel 1, shape (M, nfrange, NCOMP, T)
//   acoef    output, shape (M, N_phi, T)
//   reg_tab  shape (N_phi, NB+1): the penalty matrix, reg_tab[j,b] = R_{j,j+b}

// The Makefile compiles with --use_fast_math, where '/' and sqrtf() are approximate (relative error
// ~2^-22). The factorization is where roundoff matters, so it uses correctly rounded intrinsics.
static __device__ __forceinline__ float rn_rsqrt(float x)
{
    return __frcp_rn(__fsqrt_rn(x));
}

__global__ void __launch_bounds__(256)
spline_solve_kernel(const float *gu, float *acoef, const int *fr_desc, const float *reg_tab,
                    int nfrange, int N_phi, int T, float reg_strength)
{
    const int S = blockDim.x;
    const int m = blockIdx.y;
    const int t = blockIdx.x*S + threadIdx.x;

    // N_phi is not known at compile time, so the linear system is in shared memory, with the thread
    // index fastest (no bank conflicts). The sizes must match solve_shmem_bytes().
    extern __shared__ float sh[];
    float *A  = sh + threadIdx.x;               // A[(j*(NB+1)+b)*S] = matrix element (j,j+b)
    float *u  = A + long(N_phi)*(NB+1)*S;       // u[j*S] = right-hand side, later the solution
    float *rs = u + long(N_phi)*S;              // rs[j*S] = scale factor of row j

    // ---- Add the sums of the freq-ranges: A = G, u = U.
    for (int k = 0; k < N_phi*(NB+1); k++)
        A[k*S] = 0.0f;
    for (int j = 0; j < N_phi; j++)
        u[j*S] = 0.0f;

    for (int fr = 0; fr < nfrange; fr++) {
        const int j0 = fr_desc[3*fr + 2];
        const float *g = gu + ((long(m)*nfrange + fr)*NCOMP)*T + t;

        int p = 0;
        for (int a = 0; a < NPHI; a++)
            for (int c = a; c < NPHI; c++, p++)
                A[((j0+a)*(NB+1) + (c-a))*S] += g[long(p)*T];
        for (int a = 0; a < NPHI; a++)
            u[(j0+a)*S] += g[long(NPAIR+a)*T];
    }

    // ---- Add the penalty. The number of good channels is c^T G c, where c = (1, 0, 1, 0, ...) are
    // the coefficients of the constant function 1 (value one, slope zero).
    float wsum = 0.0f;
    for (int j = 0; j < N_phi; j += 2) {
        wsum += A[(j*(NB+1))*S];
        if (j + 2 < N_phi)
            wsum += 2.0f * A[(j*(NB+1) + 2)*S];
    }

    const float strength = reg_strength * wsum;
    for (int j = 0; j < N_phi; j++) {
        for (int b = 0; b <= NB; b++) {
            if (j + b >= N_phi)
                break;
            const float r = strength * reg_tab[j*(NB+1) + b];
            A[(j*(NB+1) + b)*S] += r;
        }
    }

    // ---- Rescale rows and columns, so that the diagonal is 1.
    //
    // Without this step, the matrix would be badly conditioned: the diagonal is large at a
    // coefficient with many good channels, and small at one that only the penalty constrains.
    for (int j = 0; j < N_phi; j++) {
        const float d = A[(j*(NB+1))*S];
        rs[j*S] = (d > 0.0f) ? rn_rsqrt(d) : 1.0f;
    }
    for (int j = 0; j < N_phi; j++) {
        const float rj = rs[j*S];
        for (int b = 1; b <= NB; b++)
            if (j+b < N_phi)
                A[(j*(NB+1) + b)*S] *= rj * rs[(j+b)*S];
    }
    for (int j = 0; j < N_phi; j++) {
        const float d = A[(j*(NB+1))*S];
        A[(j*(NB+1))*S] = (d > 0.0f) ? 1.0f : 0.0f;
    }

    // ---- Cholesky factorization A = L L^T, in place: afterwards A[j,b] = L_{j+b,j}.
    //
    // If a time sample is masked in every channel, then A = 0, and no pivot is positive. The guard
    // 'good' avoids NaNs in this case. The solution is then zero, since u = 0.
    for (int j = 0; j < N_phi; j++) {
        float acc = A[(j*(NB+1))*S];
        const int cmax = min(NB, j);
        for (int c = 1; c <= cmax; c++) {
            const float v = A[((j-c)*(NB+1) + c)*S];
            acc -= v*v;
        }

        const bool good = (acc > 0.0f);
        const float diag = good ? __fsqrt_rn(acc) : 1.0f;
        A[(j*(NB+1))*S] = diag;
        const float rdiag = __frcp_rn(diag);

        const int bmax = min(NB, N_phi-1-j);
        for (int b = 1; b <= bmax; b++) {
            float acc2 = A[(j*(NB+1) + b)*S];
            const int cm = min(NB-b, j);
            for (int c = 1; c <= cm; c++)
                acc2 -= A[((j-c)*(NB+1) + c)*S] * A[((j-c)*(NB+1) + b+c)*S];
            A[(j*(NB+1) + b)*S] = good ? (acc2 * rdiag) : 0.0f;
        }
    }

    // ---- Solve, and undo the rescaling.
    for (int j = 0; j < N_phi; j++)
        u[j*S] *= rs[j*S];

    for (int j = 0; j < N_phi; j++) {            // L y = u
        float acc = u[j*S];
        const int cmax = min(NB, j);
        for (int c = 1; c <= cmax; c++)
            acc -= A[((j-c)*(NB+1) + c)*S] * u[(j-c)*S];
        u[j*S] = acc * __frcp_rn(A[(j*(NB+1))*S]);
    }
    for (int j = N_phi-1; j >= 0; j--) {         // L^T x = y
        float acc = u[j*S];
        const int bmax = min(NB, N_phi-1-j);
        for (int b = 1; b <= bmax; b++)
            acc -= A[(j*(NB+1) + b)*S] * u[(j+b)*S];
        u[j*S] = acc * __frcp_rn(A[(j*(NB+1))*S]);
    }

    for (int j = 0; j < N_phi; j++)
        acoef[(long(m)*N_phi + j)*T + t] = u[j*S] * rs[j*S];
}


// -------------------------------------------------------------------------------------------------
//
// Kernel 3: subtract.
//
// The grid, the blocks and the arrays are those of kernels 1 and 2. This kernel doesn't need the mask,
// since the spline is subtracted at every channel.
//
// This kernel reaches a smaller fraction of the memory bandwidth than kernel 1 (about 60% against
// 90% on an L40S), probably because it reads and writes in equal parts. Unrolling the loop over
// channels further, or staging phi_tab in shared memory, does not help.

__global__ void __launch_bounds__(PASS_THREADS)
spline_subtract_kernel(float *data, const float *acoef, const float *phi_tab, const int *fr_desc,
                       int nfreq, int N_phi, int T)
{
    const int t = blockIdx.x*PASS_THREADS + threadIdx.x;
    const int fr = blockIdx.y;
    const int m = blockIdx.z;

    if (t >= T)
        return;

    const int f_lo = fr_desc[3*fr + 0];
    const int f_hi = fr_desc[3*fr + 1];
    const int j0   = fr_desc[3*fr + 2];

    float coef[NPHI];
    #pragma unroll
    for (int a = 0; a < NPHI; a++)
        coef[a] = acoef[(long(m)*N_phi + j0 + a)*T + t];

    // Apply per-block and per-thread offsets.
    //   before: shape (M, nfreq, T), contiguous
    //   after:  shape (nfreq,), stride T
    data += (long(m)*nfreq)*T + t;

    #pragma unroll 4
    for (int f = f_lo; f < f_hi; f++) {
        float model = 0.0f;
        #pragma unroll
        for (int a = 0; a < NPHI; a++)
            model += __ldg(phi_tab + long(f)*NPHI + a) * coef[a];

        data[long(f)*T] -= model;
    }
}


// -------------------------------------------------------------------------------------------------
//
// Host code.


// Width of a freq-range, in channels. With too few freq-ranges, kernels 1 and 3 have too few blocks
// to fill the GPU, which costs up to 40% in a small instance. Too many cost almost nothing. So the
// target for the number of blocks is generous. The number of beams is not an argument on purpose
// (see REPRODUCIBILITY above).
static long derive_channels_per_range(long nfreq, long T)
{
    const long target_blocks = 1024;
    const long min_channels = 32;       // much less than a bin at (nfreq, nbins) = (1024, 6)
    const long max_channels = 1024;

    const long ntile = (T + PASS_THREADS - 1) / PASS_THREADS;
    return std::min(std::max((nfreq * ntile) / target_blocks, min_channels), max_channels);
}


// Shared memory of one block of kernel 2: A, u and rs for S threads.
static long solve_shmem_bytes(long N_phi, long S)
{
    return N_phi * (NB+1 + 1 + 1) * S * 4;
}


// Block size S of kernel 2. Returns 0 if even 8 threads need more shared memory than the GPU offers.
//
// The best block size is the one with the most threads per SM, not the largest one that fits, since
// the number of blocks per SM is limited by their shared memory. Blocks of less than a warp are
// inefficient, but better than refusing a fit with many bins.
static long choose_solve_threads(long T, long N_phi)
{
    // The caller's current device is where the kernels will run.
    int dev = 0, shmem_max = 0, max_threads_sm = 0;
    CUDA_CALL(cudaGetDevice(&dev));
    CUDA_CALL(cudaDeviceGetAttribute(&shmem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    CUDA_CALL(cudaDeviceGetAttribute(&max_threads_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev));

    // Without this call, a block is limited to 48 KB, both in the query below and in a launch. The
    // limit belongs to the kernel, not to the instance, so it is always set to the maximum: an
    // instance with few bins must not lower it for one with many bins.
    CUDA_CALL(cudaFuncSetAttribute(spline_solve_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shmem_max));

    long best = 0;
    long best_threads_sm = -1;
    for (long S: { 256L, 128L, 64L, 32L, 16L, 8L }) {
        const long nbytes = solve_shmem_bytes(N_phi, S);
        if ((T % S != 0) || (nbytes > shmem_max))
            continue;

        int blocks_sm = 0;
        CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_sm, spline_solve_kernel, int(S), size_t(nbytes)));

        const long threads_sm = std::min(blocks_sm * S, long(max_threads_sm));
        if (threads_sm > best_threads_sm) {     // in a tie, the largest block
            best_threads_sm = threads_sm;
            best = S;
        }
    }
    return best;
}


// Q_ac = int_0^1 h_a'(x) h_c'(x) dx for the Hermite basis (h00, h10, h01, h11), by
// Gauss-Legendre quadrature: the integrand is a quartic, and 4 points are exact through
// degree 7. Checked against the fractions the old code hard-codes (rf_kernels'
// spline_detrender_internals.hpp: 6/5, 1/10, 2/15, -1/30, and their signed copies),
// so a slip in either the basis or the derivatives below is caught at construction.
static void hermite_slope_penalty(double Q[4][4])
{
    const double xg[4] = { 0.5 - 0.5*sqrt((3.0 + 2.0*sqrt(1.2))/7.0), 0.5 - 0.5*sqrt((3.0 - 2.0*sqrt(1.2))/7.0),
                           0.5 + 0.5*sqrt((3.0 - 2.0*sqrt(1.2))/7.0), 0.5 + 0.5*sqrt((3.0 + 2.0*sqrt(1.2))/7.0) };
    const double wg[4] = { (18.0 - sqrt(30.0))/72.0, (18.0 + sqrt(30.0))/72.0,
                           (18.0 + sqrt(30.0))/72.0, (18.0 - sqrt(30.0))/72.0 };

    for (int a = 0; a < 4; a++)
        for (int c = 0; c < 4; c++)
            Q[a][c] = 0.0;

    for (int g = 0; g < 4; g++) {
        const double x = xg[g];
        const double d[4] = { 6*x*x - 6*x,        // h00'
                              3*x*x - 4*x + 1,    // h10'
                              -6*x*x + 6*x,       // h01'
                              3*x*x - 2*x };      // h11'
        for (int a = 0; a < 4; a++)
            for (int c = 0; c < 4; c++)
                Q[a][c] += wg[g] * d[a] * d[c];
    }

    const double expected[4][4] = { {  6./5.,  1./10., -6./5.,  1./10. },
                                    {  1./10., 2./15., -1./10., -1./30. },
                                    { -6./5., -1./10.,  6./5., -1./10. },
                                    {  1./10., -1./30., -1./10.,  2./15. } };
    for (int a = 0; a < 4; a++)
        for (int c = 0; c < 4; c++)
            xassert_lt(fabs(Q[a][c] - expected[a][c]), 1.0e-12);
}


static double _checked_epsilon(double epsilon)
{
    if (!(epsilon > 0.0)) {
        stringstream ss;
        ss << "GpuSplineDetrender: epsilon=" << epsilon << " must be > 0";
        throw runtime_error(ss.str());
    }
    return epsilon;
}


GpuSplineDetrender::Geometry GpuSplineDetrender::_geometry(long nfreq, long nt_unpadded, long nt_postpadding,
                                                           long nbins)
{
    // The time geometry first: everything below that depends on time uses nt_padded.
    const long nt_padded = GpuTransform::checked_nt_padded("GpuSplineDetrender", nt_unpadded, nt_postpadding);

    if (nbins < 1)
        throw runtime_error("GpuSplineDetrender: expected nbins >= 1");
    if (nfreq < nbins) {
        stringstream ss;
        ss << "GpuSplineDetrender: nfreq=" << nfreq << " is smaller than nbins=" << nbins
           << "; every bin must hold at least one channel";
        throw runtime_error(ss.str());
    }
    Geometry g;
    g.N_phi = 2*(nbins+1);

    // ---- Bin edges, as in rf_kernels' _spline_detrender_init(): b*nfreq/nbins rounded
    // to the nearest channel. The expression is written in the same order as the old
    // code's, so the rounding agrees even at exact half-integers.
    g.bin_edges.resize(nbins+1);
    for (long b = 0; b <= nbins; b++)
        g.bin_edges[b] = long(double(b) / double(nbins) * double(nfreq) + 0.5);

    xassert_eq(g.bin_edges[0], 0);
    xassert_eq(g.bin_edges[nbins], nfreq);
    for (long b = 0; b < nbins; b++)
        xassert_lt(g.bin_edges[b], g.bin_edges[b+1]);   // guaranteed by nfreq >= nbins

    // ---- Freq-ranges: each bin cut into pieces of about channels_per_range channels.
    g.channels_per_range = derive_channels_per_range(nfreq, nt_padded);

    for (long b = 0; b < nbins; b++) {
        const long lo0 = g.bin_edges[b];
        const long len = g.bin_edges[b+1] - lo0;
        long k = (len + g.channels_per_range/2) / g.channels_per_range;
        if (k < 1)
            k = 1;
        for (long i = 0; i < k; i++) {
            const long lo = lo0 + (len*i)/k;
            const long hi = lo0 + (len*(i+1))/k;
            if (hi <= lo)
                continue;
            g.fr_lo.push_back(lo);
            g.fr_hi.push_back(hi);
            g.fr_j0.push_back(2*b);
        }
    }
    xassert_gt(g.nfrange(), 0);

    return g;
}


void GpuSplineDetrender::declare_arrays(PipelineContext &ctx)
{
    pa_gu = add_scratch<float> (ctx, "gu", {nbeams, nfrange, NCOMP, nt_padded});
    pa_acoef = add_scratch<float> (ctx, "acoef", {nbeams, N_phi, nt_padded});
}


GpuSplineDetrender::GpuSplineDetrender(long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_,
                                       long nt_postpadding_, long nbins_, double epsilon_) :
    GpuSplineDetrender(nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_, nbins_, epsilon_,
                       _geometry(nfreq_, nt_unpadded_, nt_postpadding_, nbins_))
{ }


GpuSplineDetrender::GpuSplineDetrender(long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_,
                                       long nt_postpadding_, long nbins_, double epsilon_,
                                       const Geometry &g) :
    GpuTransform("GpuSplineDetrender", nbeams_, nfreq_, nfreq_rfi_, nt_unpadded_, nt_postpadding_),
    nbins(nbins_), epsilon(_checked_epsilon(epsilon_)),
    N_phi(g.N_phi), nfrange(g.nfrange()), channels_per_range(g.channels_per_range),
    _bin_edges(g.bin_edges)
{
    // ---- Basis tables, built in float64 and cast. Channel f in bin b has fractional
    // bin coordinate x = nbins*(f+1/2)/nfreq - b, in [0,1]; again the old code's
    // expression, in its order.
    Array<float> phi_host({nfreq, NPHI}, af_uhost | af_zero);
    Array<float> prod_host({nfreq, NPAIR}, af_uhost | af_zero);

    for (long b = 0; b < nbins; b++) {
        for (long f = _bin_edges[b]; f < _bin_edges[b+1]; f++) {
            const double x = double(nbins) * (double(f) + 0.5) / double(nfreq) - double(b);
            xassert(x > -1.0e-10);
            xassert(x < 1.0 + 1.0e-10);

            const double h[4] = { (1-x)*(1-x)*(1+2*x), (1-x)*(1-x)*x, x*x*(3-2*x), x*x*(x-1) };
            for (long a = 0; a < 4; a++)
                phi_host.data[f*NPHI + a] = float(h[a]);

            long p = 0;
            for (long a = 0; a < 4; a++)
                for (long c = a; c < 4; c++, p++)
                    prod_host.data[f*NPAIR + p] = float(h[a] * h[c]);
            xassert_eq(p, NPAIR);
        }
    }

    phi_tab = phi_host.to_gpu();
    prod_tab = prod_host.to_gpu();

    // ---- Freq-range descriptors, from the decomposition _geometry() chose.
    Array<int> fr_host({nfrange, 3}, af_uhost | af_zero);
    for (long i = 0; i < nfrange; i++) {
        fr_host.data[3*i + 0] = int(g.fr_lo[i]);
        fr_host.data[3*i + 1] = int(g.fr_hi[i]);
        fr_host.data[3*i + 2] = int(g.fr_j0[i]);
    }
    fr_desc = fr_host.to_gpu();

    // ---- Penalty matrix. The rows of an interior edge get contributions from both adjacent bins.
    double Q[4][4];
    hermite_slope_penalty(Q);

    Array<float> reg_host({N_phi, NB+1}, af_uhost | af_zero);
    for (long b = 0; b < nbins; b++)
        for (long a = 0; a < 4; a++)
            for (long c = a; c < 4; c++)
                reg_host.data[(2*b + a)*(NB+1) + (c - a)] += float(Q[a][c]);
    reg_tab = reg_host.to_gpu();

    solve_threads = choose_solve_threads(nt_padded, N_phi);
    if (solve_threads == 0) {
        stringstream ss;
        ss << "GpuSplineDetrender: nbins=" << nbins << " gives " << N_phi << " coefficients,"
           << " which need more shared memory than this GPU offers even at 8 threads per block";
        throw runtime_error(ss.str());
    }
}


vector<long> GpuSplineDetrender::bin_edges() const
{
    return _bin_edges;
}


void GpuSplineDetrender::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, cudaStream_t stream) const
{
    Array<float> gu = ctx[pa_gu];
    Array<float> acoef = ctx[pa_acoef];

    const int T = int(nt_padded);
    const int S = int(solve_threads);
    const dim3 pass_blocks((T + PASS_THREADS - 1)/PASS_THREADS, int(nfrange), int(nbeams));

    spline_accumulate_kernel <<< pass_blocks, PASS_THREADS, 0, stream >>>
        (intensity.data, rfi_mask.data, gu.data, phi_tab.data, prod_tab.data, fr_desc.data,
         int(nfreq), int(nfreq / nfreq_rfi), int(nfrange), T);
    CUDA_PEEK("spline_accumulate_kernel");

    const dim3 solve_blocks(T/S, int(nbeams));
    spline_solve_kernel <<< solve_blocks, S, size_t(solve_shmem_bytes(N_phi, S)), stream >>>
        (gu.data, acoef.data, fr_desc.data, reg_tab.data,
         int(nfrange), int(N_phi), T, float(epsilon / double(nbins)));
    CUDA_PEEK("spline_solve_kernel");

    spline_subtract_kernel <<< pass_blocks, PASS_THREADS, 0, stream >>>
        (intensity.data, acoef.data, phi_tab.data, fr_desc.data, int(nfreq), int(N_phi), T);
    CUDA_PEEK("spline_subtract_kernel");
}


// -------------------------------------------------------------------------------------------------


void GpuSplineDetrender::time_selected()
{
    // The two shapes the production RFI chain runs this detrender at (nbins = 6,
    // epsilon = 3e-4 in both): the 16x-downsampled sub-pipelines, and the full band. The mask
    // has 1024 channels in both.
    // 8 beams and 1024-sample chunks, as the other chimefrb timing functions use.
    struct TimingConfig { long nfreq; long nbins; const char *what; };
    const vector<TimingConfig> configs = {
        { 1024,  6, "sub-pipeline instances (16x downsampled)" },
        { 16384, 6, "top-level instance (full resolution)" },
    };
    const long M = 8, T = 1024, nfreq_rfi = 1024;
    const double epsilon = 3.0e-4;
    const int niter = 20;

    for (const TimingConfig &c: configs) {
        GpuSplineDetrender det(M, c.nfreq, nfreq_rfi, T, /*nt_postpadding=*/0, c.nbins, epsilon);
        PipelineContext ctx(det);
        ctx.allocate();

        // Random intensity, and a mask with every sample good. The work does not depend on the
        // data or on the mask.
        Array<float> intensity({M, c.nfreq, T}, af_gpu);
        Array<uint> rfi_mask({M, nfreq_rfi, T/32}, af_gpu);
        {
            Array<float> hi({M, c.nfreq, T}, af_uhost);
            hi.randomize();
            intensity.fill(hi);
            CUDA_CALL(cudaMemset(rfi_mask.data, 0xff, 4 * rfi_mask.size));
        }

        // Global memory traffic of an ideal implementation: kernel 1 reads the intensity, and
        // kernel 3 reads and writes it (12 bytes per sample). Everything else, the mask
        // included, is much smaller.
        const double nbytes = double(M) * double(c.nfreq) * double(T) * 12.0;

        cout << "\nGpuSplineDetrender::time_selected()\n"
             << "    (nfreq, nfreq_rfi, nbins, epsilon) = (" << c.nfreq << ", " << nfreq_rfi << ", " << c.nbins << ", " << epsilon
             << "):  " << c.what << "\n"
             << "    M = " << M << ", T = " << T << ", N_phi = " << det.N_phi
             << ", nfrange = " << det.nfrange << ", channels_per_range = " << det.channels_per_range
             << ", solve_threads = " << det.solve_threads << "\n"
             << "    global memory traffic per launch = " << (nbytes / 1.0e9) << " GB"
             << endl;

        KernelTimer kt(niter, 1);
        double dt = 0.0;
        while (kt.next()) {
            det.launch(intensity, rfi_mask, ctx, kt.stream);
            if (kt.warmed_up)
                dt = kt.dt;
        }

        cout << "    dt = " << (dt * 1.0e3) << " ms"
             << ",  bandwidth = " << (nbytes / dt / 1.0e9) << " GB/s" << endl;
    }
}


}}  // namespace pirate::chimefrb
