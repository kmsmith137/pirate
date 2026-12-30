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


// Overview.
//
// Three kernels, in stream order. The fit at one time sample couples every channel, so the
// full-resolution data must be reduced to sufficient statistics, solved, and then swept again.
//
//   1. accumulate: (data, mask) -> (G, U), the per-freq-range sufficient statistics
//      G_jl[t] = sum_f w[f,t] phi_j(f) phi_l(f),   U_j[t] = sum_f w[f,t] phi_j(f) d[f,t],
//      with weight w = 1 at a good sample and 0 at a masked one.
//   2. solve: assemble the regularized normal equations, factor, solve, and write the
//      coefficients of the baseline. One thread per (beam, zone, output sample).
//   3. subtract: evaluate the baseline at full resolution, and subtract it.
//
// The kernels can do more than GpuSplineDetrender needs. They can fit a polynomial of degree n
// in time on a window of 2W+1 samples, divide the band into decoupled zones, flag a zone
// whose fit is badly conditioned, and use splines of degree n_phi = 0 .. 3 in frequency. This
// class runs them with (n, W) = (0, 0), so there is one independent fit per time sample; with
// one zone, since the C^1 joins couple every bin to the next; with eps = 0, so that
// no zone is flagged; and with n_phi = 3.
//
// The kernels don't know the basis. The host gives them:
//
//   - Per-channel TABLES of the n_phi+1 basis functions that are nonzero at that channel
//     (phi_tab) and their pairwise products (prod_tab). Row f of phi_tab holds
//     phi_{j0-n_phi+a}(f) for a = 0..n_phi.
//
//   - FREQ-RANGE descriptors, fr_desc[4*fr + {0,1,2,3}] = (c_lo, c_hi, j0, zone): a
//     contiguous run of channels [c_lo, c_hi) on which the same n_phi+1 basis functions
//     are nonzero, namely coefficients j0-n_phi .. j0. Their width sets the block count
//     in kernels 1 and 3 (see derive_channels_per_range()).
//
//   - ZONE descriptors, zone_desc[4*z + {0,1,2,3}] = (fr_lo, fr_hi, coef_lo, nphi_z): a
//     block of the fit that is exactly decoupled from the rest, occupying freq-ranges
//     [fr_lo, fr_hi) and coefficients [coef_lo, coef_lo + nphi_z). Both must be contiguous.
//
//   - A banded REGULATOR table (see kernel 2), the coefficient vector of the constant
//     function (unit_coef), and the time-axis stencils (TimeStencils).
//
// Kernel 1 writes gu with layout (M, nfrange, NCOMP, nbuf), time fastest, where the NCOMP
// components are the (n_phi+1)(n_phi+2)/2 pair products in the order (0,0),(0,1),...,
// followed by the n_phi+1 data moments. Kernel 2 writes acoef (M, N_phi, T) and rmin
// (M, nzone, T); kernel 3 reads them.
//
// PERFORMANCE. Kernels 1 and 3 are limited by DRAM bandwidth, so what matters in them is full
// cache lines and enough warps in flight. The work of kernel 2 hardly depends on the
// number of channels; it is written for clarity, not speed.
//
// REPRODUCIBILITY. Output sample t is computed by an identical sequence of floating
// point operations whatever T is, so results are bit-identical across runs, and across chunk
// lengths with the same freq-ranges (which are part of the frequency summation order).
// There are NO atomics anywhere in the reduction. Reducing (G,U) with atomicAdd would
// be slightly simpler and about as fast, but not reproducible, and test_spline_detrender()
// checks that it is.
//
// NAN SAFETY. Masked samples are allowed to hold anything, including NaN. Every use of the
// data in the fit is a SELECT on the weight, never a multiply, because 0*nan = nan.
//
//
// How the class sets up the tables:
//
//   - BASIS TABLES. The kernels want, per channel, the n_phi+1 = 4 basis functions that
//     are nonzero there and their 10 pairwise products. For a channel in bin b these are
//     the four cubic Hermite functions of x, the position within the bin,
//
//         h00 = (1-x)^2 (1+2x)    h10 = (1-x)^2 x    h01 = x^2 (3-2x)    h11 = x^2 (x-1),
//
//     multiplying the coefficients (value at edge b, slope at edge b, value at edge b+1,
//     slope at edge b+1). Coefficient-major indexing puts those at 2b .. 2b+3, so the
//     freq-range descriptor's "span index" is j0 = 2b + 3 (the kernels take the four
//     coefficients to be j0-3 .. j0). Consecutive bins share their edge coefficients,
//     which is what makes the spline C^1 and the assembled matrix banded with
//     half-bandwidth 3. The formulas, the bin edges and the fractional bin coordinate
//     are copied from rf_kernels' _spline_detrender_init(), so the bin geometry is the
//     old code's exactly.
//
//   - REGULATOR TABLE. The slope penalty sum_bins int_0^1 (db/dx)^2 dx is, per bin, the
//     fixed 4x4 matrix Q_ac = int_0^1 h_a' h_c' dx on those same four coefficients. The
//     table holds it banded, rows accumulating the two bins that share an edge, and the
//     kernel adds strength * Q with strength = (epsilon / nbins) * W_tot, W_tot being the
//     sample's total weight. Recovering W_tot from the Gram matrix needs the coefficient
//     vector of the constant function 1, which for the Hermite basis is
//     (1, 0, 1, 0, ...) -- values one, slopes zero -- since h00 + h01 = 1.


static constexpr int PASS_THREADS = 256;

// Largest supported window half-width and time-polynomial degree. They bound nothing in
// the algorithm; they give the by-value stencil struct and kernel 2's moment registers a
// compile-time size.
static constexpr int MAX_W = 16;
static constexpr int MAX_NDEG = 3;
static constexpr int MAX_NPAIR_T = (MAX_NDEG+1)*(MAX_NDEG+2)/2;

// The Makefile compiles with --use_fast_math, which turns '/' into an unrefined MUFU.RCP and
// 'sqrtf' into MUFU.RSQ, both with relative error ~2^-22, twice float32 machine epsilon. The
// factorization in kernel 2 is where roundoff matters, so it uses the correctly rounded
// intrinsics instead: one reciprocal per row, followed by multiplies.
static __device__ __forceinline__ float rn_rsqrt(float x)
{
    return __frcp_rn(__fsqrt_rn(x));
}


// Half-bandwidth of the assembled matrix, in the coefficient-major index order
// I = j*(n+1)+q. The max() is needed at n_phi = 0, where a regulator that couples
// neighboring coefficients is wider than the data block.
static __host__ __device__ constexpr int bandwidth(int n_phi, int n)
{
    return ((n_phi > 1) ? n_phi : 1) * (n + 1) + n;
}

// Row width of the regulator table (kernel 2): bands 0 .. max(n_phi,1), matching the
// max() in bandwidth() so that every band the assembled matrix can hold has a slot.
static __host__ __device__ constexpr int reg_table_width(int n_phi)
{
    return ((n_phi > 1) ? n_phi : 1) + 1;
}

// Packed index of the unordered pair (a,b) over 0..deg, enumerated (0,0),(0,1),...
static __host__ __device__ constexpr int pair_index(int deg, int a, int b)
{
    int lo = (a < b) ? a : b;
    int hi = (a < b) ? b : a;
    return lo*(deg+1) - (lo*(lo-1))/2 + (hi - lo);
}


// The time-axis stencils: an orthonormal polynomial basis {p_q} of degree n on a window of 2W+1
// samples. They are passed to the kernel by value, so they are in the constant bank. On a
// symmetric window every stencil is even or odd in s, so only the half s >= 0 is stored.
struct TimeStencils
{
    float gs[MAX_NPAIR_T][MAX_W+1];   // gs[p][k] = p_q(k) p_r(k), the s >= 0 half
    float us[MAX_NDEG+1][MAX_W+1];    // us[q][k] = p_q(k)
    float gpar[MAX_NPAIR_T];          // +1 if even in s, -1 if odd
    float upar[MAX_NDEG+1];
    float eval0[MAX_NDEG+1];          // p_q(0): the contraction that commits the baseline
};

// The stencils at (n, W) = (0, 0), where the only basis function is p_0 = 1 on one sample.
static TimeStencils unit_time_stencils()
{
    TimeStencils tb{};
    tb.gs[0][0] = 1.0f;
    tb.us[0][0] = 1.0f;
    tb.gpar[0] = 1.0f;
    tb.upar[0] = 1.0f;
    tb.eval0[0] = 1.0f;
    return tb;
}


// -------------------------------------------------------------------------------------------------
//
// Policies: template arguments of the kernels.

// The input policy 'In' (kernels 1 and 3) says what the mask array is, and how the kernels read it.
// In::arg_t is the type of the kernel argument that describes the whole array. Each thread of
// kernels 1 and 3 handles one (beam, buffer sample), and loops over channels. So it constructs
//
//     In in(arg, m, t, nfreq, nbuf);      // beam m, buffer sample t
//
// which is a view of that one sample, indexed by channel f. It has two methods:
//
//   in.load(f, d, w, wd)
//      Called by kernel 1. From the datum d at channel f, gives the weight w and the weighted
//      datum wd to accumulate. Where the weight is zero, d can be anything, including NaN, so
//      the policy must SELECT wd = 0, and never multiply.
//
//   in.store(f, data, dv, model, bad)
//      Called by kernel 3, to write back channel f. Here 'data' points to the datum, dv is its
//      value, 'model' is the fit, and 'bad' says whether kernel 2 flagged the zone.

// The RFI mask of the chimefrb transforms (rfi_mask.hpp): one bit per sample, SET if the sample
// is good, and coarser in frequency than the data by r = nfreq/nfreq_rfi. The uint32 array has
// shape (M, nfreq/r, nbuf/32), contiguous. Channel f of the data has mask channel f/r, and
// buffer sample t is bit (t & 31) of word (t >> 5). So nbuf must be a multiple of 32.
//
// The mask is read-only. Kernel 3 subtracts the model at EVERY sample, masked or not, so it does
// not need the mask.
struct CoarseBitMaskInput
{
    struct arg_t
    {
        const uint *mask;
        int r;
    };

    const uint *words;      // shape (nfreq/r,), stride nw
    int nw;                 // words per mask channel (nbuf/32)
    int r;
    int bit;

    __device__ __forceinline__ CoarseBitMaskInput(arg_t arg, int m, int t, int nfreq, int nbuf) :
        words(arg.mask + (long(m)*(nfreq/arg.r))*(nbuf >> 5) + (t >> 5)), nw(nbuf >> 5), r(arg.r), bit(t & 31)
    { }

    __device__ __forceinline__ void load(int f, float d, float &w, float &wd) const
    {
        const bool good = (words[long(f/r)*nw] >> bit) & 1U;
        w  = good ? 1.0f : 0.0f;
        wd = good ? d : 0.0f;
    }

    __device__ __forceinline__ void store(int f, float *data, float dv, float model, bool bad) const
    {
        *data = dv - model;
    }
};

// The regulator-strength policy 'Reg' (kernel 2). With 'scaled', the regulator is
// (reg_strength * W_tot[t]) * R, where W_tot[t] is the total weight of the window-centre
// sample, and kernel 2 computes W_tot from the Gram matrix already in shared memory.
// Otherwise it is reg_strength * R.
struct WeightScaledStrength { static constexpr bool scaled = true;  };


// -------------------------------------------------------------------------------------------------
//
// Kernel 1: accumulate.
//
// gridDim = (ntile, nfrange, M), blockDim = PASS_THREADS. Thread i of tile b owns ONE
// buffer sample t = b*PASS_THREADS + i and loops over its freq-range's channels. A warp
// therefore reads 128 contiguous bytes of 'data' (one full cache line), and one word of the mask.
//
// The basis tables are broadcast loads -- every thread in the block reads the same
// address -- so they are served from L1/L2, not DRAM. They are read as scalars rather than
// 128-bit vectors: the kernel is limited by DRAM bandwidth, not by these loads.

template<int NPHI, class In>
__global__ void __launch_bounds__(PASS_THREADS)
detrend_2d_accum_kernel(const float *data, typename In::arg_t mask, float *gu,
                        const float *phi_tab, const float *prod_tab, const int *fr_desc,
                        int nfreq, int nfrange, int nbuf,
                        int phi_stride, int prod_stride)
{
    constexpr int NPAIR_F = (NPHI+1)*(NPHI+2)/2;
    constexpr int NCOMP   = NPAIR_F + (NPHI+1);

    const int t = blockIdx.x*PASS_THREADS + threadIdx.x;
    const int fr = blockIdx.y;
    const int m = blockIdx.z;

    // The buffer length need not be a multiple of PASS_THREADS, so the last tile is partially
    // predicated off. There is no __syncthreads() in this kernel, so an early return is safe.
    if (t >= nbuf)
        return;

    const int c_lo = fr_desc[4*fr + 0];
    const int c_hi = fr_desc[4*fr + 1];

    // Apply per-block and per-thread offsets to the full-resolution data. The input policy
    // does the same for the mask.
    //   before: shape (M, nfreq, nbuf), contiguous
    //   after:  shape (nfreq,), stride nbuf  -- one element per channel
    data += (long(m)*nfreq)*nbuf + t;
    const In in(mask, m, t, nfreq, nbuf);

    float acc[NCOMP];
    #pragma unroll
    for (int c = 0; c < NCOMP; c++)
        acc[c] = 0.0f;

    // Two-level accumulation, and this is accuracy rather than an optimization. A flat float32
    // sum over a freq-range of several hundred channels carries ~23 eps of rounding, while the
    // 32-then-16 split below brings it to ~10, for a few extra registers and 3% more adds.
    for (int f0 = c_lo; f0 < c_hi; f0 += 32) {
        const int f1 = min(f0 + 32, c_hi);

        float blk[NCOMP];
        #pragma unroll
        for (int c = 0; c < NCOMP; c++)
            blk[c] = 0.0f;

        #pragma unroll 4
        for (int f = f0; f < f1; f++) {
            const float dv = data[long(f)*nbuf];

            // The policy SELECTS on the weight, never multiplies: dv may be NaN where the
            // weight is zero.
            float w, wd;
            in.load(f, dv, w, wd);

            #pragma unroll
            for (int p = 0; p < NPAIR_F; p++)
                blk[p] += w * __ldg(prod_tab + long(f)*prod_stride + p);
            #pragma unroll
            for (int a = 0; a <= NPHI; a++)
                blk[NPAIR_F+a] += wd * __ldg(phi_tab + long(f)*phi_stride + a);
        }

        #pragma unroll
        for (int c = 0; c < NCOMP; c++)
            acc[c] += blk[c];
    }

    // Layout (M, nfrange, NCOMP, nbuf), time fastest: each component is a coalesced
    // 32-bit store, one full cache line per warp.
    gu += ((long(m)*nfrange + fr)*NCOMP)*nbuf + t;
    #pragma unroll
    for (int c = 0; c < NCOMP; c++)
        gu[long(c)*nbuf] = acc[c];
}


// -------------------------------------------------------------------------------------------------
//
// Kernel 2: assemble and solve.
//
// gridDim = (T/S, nzone, M), blockDim = S threads. ONE THREAD PER (beam, zone, output
// sample): block (b,z,m) owns output samples [b*S, (b+1)*S) of zone z, hence buffer
// samples [b*S, (b+1)*S + 2W).
//
// WHY SHARED MEMORY. The working set of one solve is the banded matrix (N_blk, n_b+1) plus the
// right-hand side and the equilibration scales. N_blk is a runtime quantity, so the loops can't
// be unrolled, and a local array would spill. The THREAD INDEX is FASTEST in every array, so
// all lanes of a warp touch distinct banks on every access -- conflict-free with no padding.
//
// S is chosen by the host (choose_solve_threads()) from the shared-memory budget and must
// divide T. The shared layout is sized by the LARGEST zone so that every block agrees on
// the offsets; solve_shmem_bytes() is the one place the layout is measured.
//
// THE REGULATOR is a banded matrix R supplied by the host as reg_tab, with
// reg_tab[j*reg_table_width(NPHI) + b] = R_{j,j+b} for b = 0 .. nreg_bands-1, zero across
// zone boundaries and beyond a zone's last coefficient. The kernel adds strength * R to
// the frequency block of every time-polynomial degree q (Theta = I, see the stencils).
// strength is reg_strength, times the sample's total weight under WeightScaledStrength;
// unit_coef is read only in that case.
//
// Stage 1 reduces the zone's freq-ranges into shared Z, cooperatively. Doing it once per
// block, rather than once per thread, saves global loads if there is a time window.

template<int NPHI, class Reg>
__global__ void __launch_bounds__(256)
detrend_2d_solve_kernel(const float *gu, float *acoef, float *rmin_out,
                        const int *zone_desc, const int *fr_desc,
                        const float *reg_tab, const float *unit_coef, int nreg_bands,
                        int nfrange, int nzone, int N_phi, int nbuf, int nphi_zone_max,
                        int n_deg, int W, int T, float reg_strength, float eps, TimeStencils tb)
{
    constexpr int NPAIR_F = (NPHI+1)*(NPHI+2)/2;
    constexpr int NCOMP   = NPAIR_F + (NPHI+1);
    constexpr int NREG    = reg_table_width(NPHI);
    const int NPAIR_T = (n_deg+1)*(n_deg+2)/2;
    const int NB      = bandwidth(NPHI, n_deg);
    const int NQ      = n_deg + 1;

    const int S = blockDim.x;
    const int tid = threadIdx.x;
    const int b = blockIdx.x;
    const int z = blockIdx.y;
    const int m = blockIdx.z;

    const int fr_lo   = zone_desc[4*z + 0];
    const int fr_hi   = zone_desc[4*z + 1];
    const int coef_lo = zone_desc[4*z + 2];
    const int nphi_z  = zone_desc[4*z + 3];

    const int nblk   = nphi_z * NQ;             // dimension of this zone's linear system
    const int ncompz = nphi_z * (NPHI+2);       // banded G (n_phi+1 bands) plus U, per coefficient
    const int nloc   = S + 2*W;                 // buffer samples this block needs

    // Shared layout. Offsets use the LARGEST zone, not this block's, so that all blocks
    // in the grid agree; a block whose zone is smaller simply under-uses its slice.
    // Must match solve_shmem_bytes().
    extern __shared__ float sh[];
    const int nblk_max   = nphi_zone_max * NQ;
    const int ncompz_max = nphi_zone_max * (NPHI+2);
    float *A     = sh;                                  // A[(I*(NB+1)+B)*S + tid]
    float *u     = A + long(nblk_max)*(NB+1)*S;         // u[I*S + tid]
    float *rs    = u + long(nblk_max)*S;                // rs[I*S + tid]
    float *Z     = rs + long(nblk_max)*S;               // Z[e*nloc + i]
    float *Zlive = Z + long(ncompz_max)*nloc;           // Zlive[i]
    float *Zwsum = Zlive + nloc;                        // Zwsum[i], WeightScaledStrength only

    // ---- Stage 1: reduce this zone's freq-ranges into Z, one buffer sample per thread.
    //
    // Thread i owns buffer sample b*S+i EXCLUSIVELY, so the scatter-add needs no atomics
    // and no conflict resolution. nloc slightly exceeds S, so the loop is strided and the
    // first 2W threads take a second sample.
    for (int i = tid; i < nloc; i += S) {
        const int s = b*S + i;

        for (int e = 0; e < ncompz; e++)
            Z[e*nloc + i] = 0.0f;

        for (int fr = fr_lo; fr < fr_hi; fr++) {
            const int j0 = fr_desc[4*fr + 2];
            const int jb = j0 - NPHI - coef_lo;          // zone-local base coefficient
            const float *g = gu + ((long(m)*nfrange + fr)*NCOMP)*nbuf + s;

            // Enumerate the frequency pairs in the same order kernel 1 stored them.
            int p = 0;
            for (int a = 0; a <= NPHI; a++)
                for (int c = a; c <= NPHI; c++, p++)
                    Z[((jb+a)*(NPHI+1) + (c-a))*nloc + i] += g[long(p)*nbuf];
            for (int a = 0; a <= NPHI; a++)
                Z[(nphi_z*(NPHI+1) + jb + a)*nloc + i] += g[long(NPAIR_F+a)*nbuf];
        }

        // The rank test's per-offset bit. sum_j G_jj > 0 iff this zone holds at least one
        // unmasked channel at this buffer sample: one unmasked channel contributes at
        // least sum_j phi_j(f)^2 >= 1/(n_phi+1) to the diagonal sum, so there is no
        // underflow-to-zero hazard in float32.
        float live = 0.0f;
        for (int j = 0; j < nphi_z; j++)
            live += Z[(j*(NPHI+1))*nloc + i];
        Zlive[i] = live;

        if constexpr (Reg::scaled) {
            // The sample's total weight, W_tot = sum_f w_f = c^T G c with c = unit_coef the
            // coefficient vector of the constant function 1 (so that (Phi c)_f = 1 and
            // c^T G c = sum_f w_f). Diagonal band once, off-diagonal bands twice. Read from
            // the banded Z already in shared memory, so it costs no global traffic.
            float wsum = 0.0f;
            for (int j = 0; j < nphi_z; j++) {
                const float cj = unit_coef[coef_lo + j];
                for (int bd = 0; bd <= NPHI; bd++) {
                    if (j + bd >= nphi_z)
                        break;
                    const float cl = unit_coef[coef_lo + j + bd];
                    const float g = Z[(j*(NPHI+1) + bd)*nloc + i];
                    wsum += ((bd == 0) ? 1.0f : 2.0f) * cj * cl * g;
                }
            }
            Zwsum[i] = wsum;
        }
    }

    __syncthreads();

    // ---- Stage 2: one solve per thread, for output sample t = b*S + tid.
    const int t = b*S + tid;

    float strength = reg_strength;
    if constexpr (Reg::scaled)
        strength *= Zwsum[tid + W];                 // the window-centre sample

    for (int k = 0; k < nblk*(NB+1); k++)
        A[k*S + tid] = 0.0f;

    // Window stencil + assembly, fused: the moment arrays M and V are never materialized.
    for (int j = 0; j < nphi_z; j++) {

        // --- the G entries of coefficient j: bands 0..n_phi, i.e. G_{j,j+bd}.
        for (int bd = 0; bd <= NPHI; bd++) {
            if (j + bd >= nphi_z)
                continue;                       // no coupling across the zone boundary

            const float *zz = Z + long((j*(NPHI+1) + bd))*nloc + tid;

            // Fold the window by parity, with k on the OUTSIDE. If k were inside, the folded
            // halves would be register arrays of size W, and W must be a runtime argument.
            float Mc[MAX_NPAIR_T];
            #pragma unroll
            for (int p = 0; p < NPAIR_T; p++)
                Mc[p] = tb.gs[p][0] * zz[W];

            for (int k = 1; k <= W; k++) {
                const float e = zz[W+k] + zz[W-k];
                const float o = zz[W+k] - zz[W-k];
                #pragma unroll
                for (int p = 0; p < NPAIR_T; p++)
                    Mc[p] += tb.gs[p][k] * ((tb.gpar[p] > 0.0f) ? e : o);
            }

            // Scatter into the banded matrix. Coefficient-major indexing I = j*(n+1)+q
            // is load-bearing: it is what makes the assembled matrix banded with
            // half-bandwidth NB. The other natural order, I = q*N_phi+j, has
            // half-bandwidth n*N_phi + n_phi, which grows with N_phi and is effectively
            // dense -- an O(N nb^2) factorization would silently become O(N^3).
            #pragma unroll
            for (int q = 0; q <= n_deg; q++) {
                #pragma unroll
                for (int r = 0; r <= n_deg; r++) {
                    if ((bd == 0) && (r < q))
                        continue;               // held by the (r,q) entry instead
                    const int I = j*NQ + q;
                    const int B = bd*NQ + (r - q);
                    A[(I*(NB+1) + B)*S + tid] += Mc[pair_index(n_deg, q, r)];
                }
            }
        }

        // --- the regulator, strength * (R kron Theta), with Theta = I.
        //
        // Theta = I exactly, because the time basis is orthonormal -- so there is no
        // Kronecker contraction here, only the q == r diagonal, and R's band b lands at
        // band offset b*NQ of the assembled matrix.
        //
        // This add must stay AFTER the data scatter above and BEFORE the right-hand side:
        // the order of adds into each slot of A is part of the bit-identity contract.
        for (int bd = 0; bd < nreg_bands; bd++) {
            if (j + bd >= nphi_z)
                break;
            const float r = strength * reg_tab[(coef_lo + j)*NREG + bd];
            #pragma unroll
            for (int q = 0; q <= n_deg; q++) {
                const int I = j*NQ + q;
                A[(I*(NB+1) + bd*NQ)*S + tid] += r;
            }
        }

        // --- the right-hand side.
        {
            const float *zz = Z + long(nphi_z*(NPHI+1) + j)*nloc + tid;
            float Vc[MAX_NDEG+1];
            #pragma unroll
            for (int q = 0; q <= n_deg; q++)
                Vc[q] = tb.us[q][0] * zz[W];

            for (int k = 1; k <= W; k++) {
                const float e = zz[W+k] + zz[W-k];
                const float o = zz[W+k] - zz[W-k];
                #pragma unroll
                for (int q = 0; q <= n_deg; q++)
                    Vc[q] += tb.us[q][k] * ((tb.upar[q] > 0.0f) ? e : o);
            }
            #pragma unroll
            for (int q = 0; q <= n_deg; q++)
                u[(j*NQ + q)*S + tid] = Vc[q];
        }
    }

    // ---- Equilibrate to unit diagonal.
    //
    // This makes the problem well conditioned: the diagonal is large at a coefficient with many
    // good channels, and small at one that only the regulator constrains. It also makes eps a
    // scale-invariant threshold, so that flagging a zone does not depend on the units of the data.
    for (int I = 0; I < nblk; I++) {
        const float d = A[(I*(NB+1))*S + tid];
        rs[I*S + tid] = (d > 0.0f) ? rn_rsqrt(d) : 1.0f;
    }
    for (int I = 0; I < nblk; I++) {
        const float rI = rs[I*S + tid];
        for (int B = 1; B <= NB; B++)
            if (I+B < nblk)
                A[(I*(NB+1) + B)*S + tid] *= rI * rs[(I+B)*S + tid];
    }
    for (int I = 0; I < nblk; I++) {
        // Set the diagonal to exactly 1 (or 0 for a row with no data) rather than letting
        // it come out 1 +- 2 ulp. r_min is then literally the smallest pivot.
        const float d = A[(I*(NB+1))*S + tid];
        A[(I*(NB+1))*S + tid] = (d > 0.0f) ? 1.0f : 0.0f;
    }

    // ---- Banded Cholesky, in place, recording the smallest pivot.
    //
    // The factor overwrites A in the "column band" convention LU[j][b] = L_{j+b,j}, which
    // is what makes the factorization in-place: at step j we read A[j][0..NB] and write
    // LU[j][0..NB] into the same slots, while every OTHER entry the step reads
    // (LU[j-c][*]) belongs to an earlier column and is already final.
    //
    // A non-positive pivot can only arise in a zone with no unmasked channels. It needs a guard:
    // otherwise the resulting NaN would not even stay in its zone, since the banded write
    // crosses into the next one, and 0/NaN = NaN. With the guard, the coefficients of such a
    // zone come out as zero, because its right-hand side is zero.
    float rmin = 1.0f;
    for (int j = 0; j < nblk; j++) {
        float acc = A[(j*(NB+1))*S + tid];
        const int cmax = min(NB, j);
        for (int c = 1; c <= cmax; c++) {
            const float v = A[((j-c)*(NB+1) + c)*S + tid];
            acc -= v*v;
        }

        const bool good = (acc > 0.0f);
        rmin = fminf(rmin, good ? acc : 0.0f);

        const float diag = good ? __fsqrt_rn(acc) : 1.0f;
        A[(j*(NB+1))*S + tid] = diag;
        const float rdiag = __frcp_rn(diag);

        const int bmax = min(NB, nblk-1-j);
        for (int bb = 1; bb <= bmax; bb++) {
            float acc2 = A[(j*(NB+1) + bb)*S + tid];
            const int cm = min(NB-bb, j);
            for (int c = 1; c <= cm; c++)
                acc2 -= A[((j-c)*(NB+1) + c)*S + tid] * A[((j-c)*(NB+1) + bb+c)*S + tid];
            A[(j*(NB+1) + bb)*S + tid] = good ? (acc2 * rdiag) : 0.0f;
        }
    }

    // ---- The rank test.
    //
    // At n = 0 "at least one unmasked channel" is exactly "live >= 1". At n > 0 a
    // degree-n fit in time is singular unless the zone carries data at n+1 DISTINCT
    // window offsets, whatever the channel count at those offsets, because a nonzero
    // degree-n polynomial vanishing on every populated offset is a null direction of the
    // whole assembled matrix. Structural and exact, and not inferrable from a pivot.
    int live = 0;
    for (int k = 0; k <= 2*W; k++)
        live += (Zlive[tid + k] > 0.0f) ? 1 : 0;
    if (live < n_deg+1)
        rmin = 0.0f;

    // ---- Solve, unscale, commit.
    for (int I = 0; I < nblk; I++)
        u[I*S + tid] *= rs[I*S + tid];

    for (int j = 0; j < nblk; j++) {          // forward substitution, L y = b
        float acc = u[j*S + tid];
        const int cmax = min(NB, j);
        for (int c = 1; c <= cmax; c++)
            acc -= A[((j-c)*(NB+1) + c)*S + tid] * u[(j-c)*S + tid];
        u[j*S + tid] = acc * __frcp_rn(A[(j*(NB+1))*S + tid]);
    }
    for (int j = nblk-1; j >= 0; j--) {       // backward substitution, L^T x = y
        float acc = u[j*S + tid];
        const int bmax = min(NB, nblk-1-j);
        for (int bb = 1; bb <= bmax; bb++)
            acc -= A[(j*(NB+1) + bb)*S + tid] * u[(j+bb)*S + tid];
        u[j*S + tid] = acc * __frcp_rn(A[(j*(NB+1))*S + tid]);
    }
    for (int I = 0; I < nblk; I++)
        u[I*S + tid] *= rs[I*S + tid];

    // The committed baseline is sum_q alpha_jq p_q(0), NOT alpha_j0. Those coincide only
    // for monomials, where p_q(0) = delta_q0; with an orthonormal basis every even q
    // contributes. Getting it wrong is silent -- it still produces a plausible baseline,
    // just the wrong one.
    const bool bad = (rmin < eps);
    for (int j = 0; j < nphi_z; j++) {
        float a = 0.0f;
        #pragma unroll
        for (int q = 0; q <= n_deg; q++)
            a += u[(j*NQ + q)*S + tid] * tb.eval0[q];
        // A select, not a multiply: 'a' may be Inf or NaN in a zone that failed above.
        acoef[(long(m)*N_phi + coef_lo + j)*T + t] = bad ? 0.0f : a;
    }
    rmin_out[(long(m)*nzone + z)*T + t] = rmin;
}


// -------------------------------------------------------------------------------------------------
//
// Kernel 3: evaluate and subtract.
//
// Same block decomposition as kernel 1 -- the freq-range descriptors and basis tables are
// reused verbatim -- but over the OUTPUT region only, buffer samples [W, W+T).
//
// The n_phi+1 coefficients and the zone's r_min are loaded ONCE per thread, not once per
// channel: they depend on (j, t) and the freq-range fixes j.
//
// PERFORMANCE. This kernel reaches a smaller fraction of the peak DRAM bandwidth than kernel 1
// (about 60% against 90% on an L40S), probably because it reads and writes in equal parts.
// Two ideas that don't help: unrolling the channel loop further, and staging the basis table in
// shared memory.

template<int NPHI, class In>
__global__ void __launch_bounds__(PASS_THREADS)
detrend_2d_subtract_kernel(float *data, typename In::arg_t mask,
                           const float *acoef, const float *rmin,
                           const float *phi_tab, const int *fr_desc,
                           int nfreq, int N_phi, int nzone, int nbuf,
                           int W, int T, int phi_stride, float eps)
{
    // Tiled on the buffer index, not on the output index, so that the accesses of every warp
    // are aligned to cache lines for any W. The ends are predicated off.
    const int bi = blockIdx.x*PASS_THREADS + threadIdx.x;   // buffer sample
    const int fr = blockIdx.y;
    const int m = blockIdx.z;

    if ((bi < W) || (bi >= W + T))
        return;
    const int t = bi - W;                                   // output sample

    const int c_lo = fr_desc[4*fr + 0];
    const int c_hi = fr_desc[4*fr + 1];
    const int j0   = fr_desc[4*fr + 2];
    const int z    = fr_desc[4*fr + 3];

    float a[NPHI+1];
    #pragma unroll
    for (int aa = 0; aa <= NPHI; aa++)
        a[aa] = acoef[(long(m)*N_phi + j0 - NPHI + aa)*T + t];

    // Kernel 2 already zeroed the coefficients of a flagged zone, so the model is zero there.
    const bool bad = (rmin[(long(m)*nzone + z)*T + t] < eps);

    // Apply per-block and per-thread offsets to the full-resolution data. The input policy
    // does the same for the mask.
    //   before: shape (M, nfreq, nbuf), contiguous
    //   after:  shape (nfreq,), stride nbuf, based at output sample t
    data += (long(m)*nfreq)*nbuf + bi;
    const In in(mask, m, bi, nfreq, nbuf);

    #pragma unroll 4
    for (int f = c_lo; f < c_hi; f++) {
        // Summed by an explicit loop in a fixed order, so that results are reproducible.
        float model = 0.0f;
        #pragma unroll
        for (int aa = 0; aa <= NPHI; aa++)
            model += __ldg(phi_tab + long(f)*phi_stride + aa) * a[aa];

        const float dv = data[long(f)*nbuf];
        in.store(f, data + long(f)*nbuf, dv, model, bad);
    }
}


// -------------------------------------------------------------------------------------------------
//
// Host helpers: launch geometry.


// Freq-range width in channels, derived from the size of the instance. Kernels 1 and 3 launch
// M * nfrange * ntile blocks, and with too few blocks they don't fill the GPU (up to 40% slower
// for a small instance). Too many freq-ranges cost almost nothing: the extra load falls on
// kernel 2. So the target block count is generous. The number of beams M is left out of the
// estimate on purpose: then the output of one beam never depends on how many beams are
// processed together.
//
// The floor CPR_MIN is smaller than the bins of the production shape nfreq = 1024, nbins = 6,
// which are 171 channels: with one freq-range per bin there would be only 6 * ntile blocks per
// beam.
static constexpr long CPR_TARGET_BLOCKS = 1024;
static constexpr long CPR_MIN = 32;
static constexpr long CPR_MAX = 1024;

static long derive_channels_per_range(long nfreq, long nbuf)
{
    const long ntile = (nbuf + PASS_THREADS - 1) / PASS_THREADS;
    long cpr = (nfreq * ntile) / CPR_TARGET_BLOCKS;
    cpr = std::max(cpr, CPR_MIN);
    cpr = std::min(cpr, CPR_MAX);
    return cpr;
}


// Dynamic shared memory of one kernel-2 block of S threads. The one place the shared
// layout is measured; kernel 2's pointer arithmetic must agree with it.
static long solve_shmem_bytes(long nblk_max, long NB, long ncompz_max, long S, long W, bool scaled)
{
    const long nloc = S + 2*W;
    long nfloats = (nblk_max*(NB+1) + 2*nblk_max)*S    // A, u, rs
                 + ncompz_max*nloc                     // Z
                 + nloc;                               // Zlive
    if (scaled)
        nfloats += nloc;                               // Zwsum
    return nfloats * 4;
}


// Exact blocks-per-SM for kernel 2, from the occupancy API rather than an estimate.
//
// Dividing the per-SM shared memory by the per-block request is off by one at the boundary,
// because CUDA keeps about 1 KB per SM in reserve, and it ignores register pressure.
//
// The MaxDynamicSharedMemorySize attribute must be raised BEFORE querying, or the API
// reports 0 for any request above 48 KB. Both functions are per kernel INSTANTIATION.
template<int NPHI, class Reg>
static int solve_blocks_per_sm(long threads, long shmem)
{
    int nb = 0;
    CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &nb, detrend_2d_solve_kernel<NPHI, Reg>, int(threads), size_t(shmem)));
    return nb;
}

template<int NPHI, class Reg>
static void solve_permit_shmem(long bytes)
{
    CUDA_CALL(cudaFuncSetAttribute(detrend_2d_solve_kernel<NPHI, Reg>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
}


// Kernel-2 block size. One thread per (beam, zone, output sample) solve, so the shared
// memory scales with the block, and the grid is T/S blocks -- hence S must divide T.
// Returns 0 if even 8 threads per block need more shared memory than the GPU offers.
//
// MAXIMIZE THREADS PER SM, NOT THREADS PER BLOCK: the shared memory per block is what limits
// the number of blocks per SM, so the largest block that fits is often not the best one. For
// example, on an SM with 100 KB, one 64-thread block of 58 KB is resident, but three
// 32-thread blocks of 29 KB: 96 threads instead of 64. Blocks per SM comes from the occupancy
// API, not arithmetic.
//
// Ties go to the largest block. Sub-warp blocks (16, 8) are allowed: they waste most of a warp,
// but that is better than refusing a fit with many bins.
//
// Also raises the dynamic shared-memory limit of this instantiation to the device
// maximum, once, so that the occupancy queries here and every later launch see the same
// permission. (A per-instance value would have an ordering hazard: an instance with few bins
// must never lower a limit that an earlier instance with many bins depends on.)
template<int NPHI, class Reg>
static long choose_solve_threads(long T, long nblk_max, long NB, long ncompz_max, long W)
{
    // The device the kernels will run on: the caller's current device, not device 0.
    int dev = 0, shmem_max = 0, max_threads_sm = 0;
    CUDA_CALL(cudaGetDevice(&dev));
    CUDA_CALL(cudaDeviceGetAttribute(&shmem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    CUDA_CALL(cudaDeviceGetAttribute(&max_threads_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev));

    solve_permit_shmem<NPHI, Reg>(shmem_max);

    long best = 0;
    long best_threads_sm = -1;
    for (long s: { 256L, 128L, 64L, 32L, 16L, 8L }) {
        if (T % s != 0)
            continue;
        const long bytes = solve_shmem_bytes(nblk_max, NB, ncompz_max, s, W, Reg::scaled);
        if (bytes > shmem_max)
            continue;
        const long blocks = solve_blocks_per_sm<NPHI, Reg>(s, bytes);
        const long threads = std::min(blocks * s, long(max_threads_sm));
        if (threads > best_threads_sm) {
            best_threads_sm = threads;
            best = s;
        }
    }
    return best;
}


// -------------------------------------------------------------------------------------------------
//
// GpuSplineDetrender.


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


// The Hermite basis: n_phi+1 = 4 functions per channel, 10 pairwise products, and the
// table widths, padded to a multiple of 4.
static constexpr int SPLINE_N_PHI = 3;
static constexpr long SPLINE_NPAIR = 10;
static constexpr long SPLINE_PHI_STRIDE = 4;
static constexpr long SPLINE_PROD_STRIDE = 12;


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
            g.fr_j0.push_back(2*b + 3);
        }
    }
    xassert_gt(g.nfrange(), 0);

    g.ncomp = SPLINE_NPAIR + SPLINE_N_PHI + 1;      // 14
    return g;
}


void GpuSplineDetrender::declare_arrays(PipelineContext &ctx)
{
    pa_gu = add_scratch<float> (ctx, "gu", {nbeams, nfrange, ncomp, nt_padded});
    pa_acoef = add_scratch<float> (ctx, "acoef", {nbeams, N_phi, nt_padded});
    pa_rmin = add_scratch<float> (ctx, "rmin", {nbeams, 1, nt_padded});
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
    ncomp(g.ncomp), _bin_edges(g.bin_edges)
{
    // ---- Basis tables, built in float64 and cast. Channel f in bin b has fractional
    // bin coordinate x = nbins*(f+1/2)/nfreq - b, in [0,1]; again the old code's
    // expression, in its order.
    const long phi_stride = SPLINE_PHI_STRIDE;
    const long prod_stride = SPLINE_PROD_STRIDE;

    Array<float> phi_host({nfreq, phi_stride}, af_uhost | af_zero);
    Array<float> prod_host({nfreq, prod_stride}, af_uhost | af_zero);

    for (long b = 0; b < nbins; b++) {
        for (long f = _bin_edges[b]; f < _bin_edges[b+1]; f++) {
            const double x = double(nbins) * (double(f) + 0.5) / double(nfreq) - double(b);
            xassert(x > -1.0e-10);
            xassert(x < 1.0 + 1.0e-10);

            const double h[4] = { (1-x)*(1-x)*(1+2*x), (1-x)*(1-x)*x, x*x*(3-2*x), x*x*(x-1) };
            for (long a = 0; a < 4; a++)
                phi_host.data[f*phi_stride + a] = float(h[a]);

            long p = 0;
            for (long a = 0; a < 4; a++)
                for (long c = a; c < 4; c++, p++)
                    prod_host.data[f*prod_stride + p] = float(h[a] * h[c]);
            xassert_eq(p, SPLINE_NPAIR);
        }
    }

    phi_tab = phi_host.to_gpu();
    prod_tab = prod_host.to_gpu();

    // ---- Freq-range descriptors, from the decomposition _geometry() chose.
    Array<int> fr_host({nfrange, 4}, af_uhost | af_zero);
    for (long i = 0; i < nfrange; i++) {
        fr_host.data[4*i + 0] = int(g.fr_lo[i]);
        fr_host.data[4*i + 1] = int(g.fr_hi[i]);
        fr_host.data[4*i + 2] = int(g.fr_j0[i]);
        fr_host.data[4*i + 3] = 0;                  // zone
    }
    fr_desc = fr_host.to_gpu();

    // ---- One zone: all freq-ranges, all coefficients.
    Array<int> zone_host({1, 4}, af_uhost | af_zero);
    zone_host.data[0] = 0;
    zone_host.data[1] = int(nfrange);
    zone_host.data[2] = 0;
    zone_host.data[3] = int(N_phi);
    zone_desc = zone_host.to_gpu();

    // ---- Regulator table and the constant function's coefficients (see the top of the
    // file). Q's row a, column c >= a lands in table row 2b+a, band c-a; the rows of an
    // interior edge accumulate from both adjacent bins.
    {
        double Q[4][4];
        hermite_slope_penalty(Q);

        const long nreg = reg_table_width(SPLINE_N_PHI);   // 4
        Array<float> reg_host({N_phi, nreg}, af_uhost | af_zero);
        for (long b = 0; b < nbins; b++)
            for (long a = 0; a < 4; a++)
                for (long c = a; c < 4; c++)
                    reg_host.data[(2*b + a)*nreg + (c - a)] += float(Q[a][c]);
        reg_tab = reg_host.to_gpu();

        Array<float> unit_host({N_phi}, af_uhost | af_zero);
        for (long j = 0; j < N_phi; j += 2)
            unit_host.data[j] = 1.0f;
        unit_coef = unit_host.to_gpu();
    }

    // ---- Solve-kernel block size, from the shared-memory budget. At nbins = 6 a
    // 128-thread block fits and a 256-thread one does not; the chooser sorts it out.
    const long NB = bandwidth(SPLINE_N_PHI, 0);            // 3
    const long nblk_max = N_phi;                           // (n+1) = 1 coefficient per basis function
    const long ncompz_max = N_phi * (SPLINE_N_PHI + 2);    // banded G plus U, per coefficient

    solve_threads = choose_solve_threads<3, WeightScaledStrength>(nt_padded, nblk_max, NB, ncompz_max, /*W=*/0);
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
    using In = CoarseBitMaskInput;
    const In::arg_t mask = { rfi_mask.data, int(nfreq / nfreq_rfi) };

    Array<float> gu = ctx[pa_gu];
    Array<float> acoef = ctx[pa_acoef];
    Array<float> rmin = ctx[pa_rmin];

    constexpr int NPHI = 3;
    const int NB = bandwidth(NPHI, 0);
    const int nbuf = int(nt_padded);                // no time window, so no padding
    const int S = int(solve_threads);
    const int phi_stride = 4, prod_stride = 12;

    // Kernel 1: (intensity, mask) -> per-freq-range Gram matrices and data moments.
    {
        dim3 nblocks((nbuf + PASS_THREADS - 1)/PASS_THREADS, int(nfrange), int(nbeams));
        detrend_2d_accum_kernel<NPHI, In> <<< nblocks, PASS_THREADS, 0, stream >>>
            (intensity.data, mask, gu.data, phi_tab.data, prod_tab.data, fr_desc.data,
             int(nfreq), int(nfrange), nbuf, phi_stride, prod_stride);
        CUDA_PEEK("detrend_2d_accum_kernel");
    }

    // Kernel 2: assemble, regularize, solve. The kernel multiplies reg_strength by the
    // sample's total weight, so reg_strength carries the 1/nbins of the old code's
    // epsilon * wsum / nbins. eps = 0 disables the mask expansion the kernel can do:
    // no zone is ever flagged, and 'rmin' is written but not read.
    {
        const long nblk_max = N_phi;
        const long ncompz_max = N_phi * (NPHI + 2);
        const long shmem = solve_shmem_bytes(nblk_max, NB, ncompz_max, S, /*W=*/0, /*scaled=*/true);

        dim3 nblocks(int(nt_padded/S), 1, int(nbeams));
        detrend_2d_solve_kernel<NPHI, WeightScaledStrength> <<< nblocks, S, size_t(shmem), stream >>>
            (gu.data, acoef.data, rmin.data, zone_desc.data, fr_desc.data,
             reg_tab.data, unit_coef.data, /*nreg_bands=*/4,
             int(nfrange), /*nzone=*/1, int(N_phi), nbuf, int(nblk_max),
             /*n_deg=*/0, /*W=*/0, int(nt_padded), /*reg_strength=*/float(epsilon / double(nbins)), /*eps=*/0.0f, unit_time_stencils());
        CUDA_PEEK("detrend_2d_solve_kernel");
    }

    // Kernel 3: evaluate the spline and subtract it at every channel.
    {
        dim3 nblocks((nbuf + PASS_THREADS - 1)/PASS_THREADS, int(nfrange), int(nbeams));
        detrend_2d_subtract_kernel<NPHI, In> <<< nblocks, PASS_THREADS, 0, stream >>>
            (intensity.data, mask, acoef.data, rmin.data, phi_tab.data, fr_desc.data,
             int(nfreq), int(N_phi), /*nzone=*/1, nbuf, /*W=*/0, int(nt_padded), phi_stride, /*eps=*/0.0f);
        CUDA_PEEK("detrend_2d_subtract_kernel");
    }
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
