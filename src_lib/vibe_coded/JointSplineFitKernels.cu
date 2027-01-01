// CUDA kernels of the joint spline fit (JointSplineFit.hpp, whose class FitWindow launches them).
//
// THE ALGORITHM, per beam (X = M W, the mask times the weights; A_t the time splines of each
// channel, A_f the frequency splines of each time sample):
//
//   0. The window's mask is put together from pstate and rfi_mask, and the raw lookback is
//      swapped: the old one from pstate to scratch ('look'), the next one from the chunk to pstate.
//   1. Setup: which mask channels have a good sample, the list of "rows", the weights in row layout, and
//      the two families of Gram matrices: G_a = A_t^T X A_t per channel (in double-float) and
//      G_b = A_f^T X A_f per sample.
//   2. Factor both, by a banded Cholesky that drops weakly constrained modes (G_a in float64).
//   3. Pass 1: u = A_t^T X d per channel and interval, v = A_f^T X d per sample, over the window.
//   4. Solve: eliminate the time coefficients a exactly (a = G_a^- (u - C b)), and run
//      preconditioned conjugate gradients on the frequency coefficients b, at most max_iterations
//      iterations; a beam freezes when converged (and must not iterate further: the system is
//      singular, and in float32 further iterations diverge). C = A_t^T X A_f is the "coupling".
//   5. The failure test: which beams' solves failed; the counters. The window's mask of a failed beam is
//      cleared, so that all of its samples are masked in what follows.
//   6. The output, from the residual d - A_t a - A_f b (see jd_output()).
//   7. At the end of a launch: a failed beam's mask is cleared in pstate, and in rfi_mask.
//
// Steps 1 to 6 can be repeated in one launch, with other weights.
//
// ROWS. A "group" is 16 consecutive channels. A "row" is a group together with one frequency
// interval: a group that straddles a frequency node gives two rows, whose channels of the other
// interval are "ghosts" (weight 0). Groups with no valid sample in the window (one that the mask
// keeps, and whose weight in this fit is not 0) are left out, so
// most per-channel work scales with the live fraction. The row list is compacted per beam (rowF:
// group or -1 for padding, rowI: interval), padded so that each interval starts at a multiple of 4
// rows, or of 32 if the interval before it has fewer than 32 rows: then no group of 32 rows holds
// more than two intervals, and those are adjacent (the RF = 16 coupling kernels rely on this).
//
// THE TWO MASK TILES. With RF = 16 a group shares one mask channel, so the coupling kernels sum
// over the mask once per 16 channels (the proof of concept's 16 x 16 tiles: 16 channels x one
// 16-sample weight sample). With RF = 1 every channel has its own mask, and simpler kernels loop
// over channels or samples directly (the 1024-channel position of the CHIME chain).
//
// Arrays and notation: see JdArgs in JointSplineFitKernels.hpp. Floating-point atomics add up the
// sums over channels, so results are not reproducible bit for bit.

#include "../../include/pirate/vibe_coded/JointSplineFitKernels.hpp"
#include "../../include/pirate/vibe_coded/device_inlines.hpp"

#include <algorithm>
#include <ksgpu/cuda_utils.hpp>   // CUDA_CALL, CUDA_PEEK

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// Tile sizes (the proof of concept's fastest).
static constexpr int FWD_NW = 4;                 // warps per block in the RF = 16 forward coupling
static constexpr int FWD_NTAU = 32 / FWD_NW;     // weight samples per warp, of every 32
static constexpr int ADJ_NW = 2;                 // warps per block in the RF = 16 adjoint coupling
static constexpr int ADJ_NT = 8;                 // weight samples per block there
static constexpr int F1B = 256;                  // channels per block in jd_pass1() and jd_output()
static constexpr int RF1_NROW = 64;              // rows per block in the RF = 1 per-sample kernels


// -------------------------------------------------------------------------------------------------
//
// Small helpers


__device__ __forceinline__ void load_w(const float *p, float (&w)[16])
{
    const float4 *q = reinterpret_cast<const float4 *>(p);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const float4 x = q[i];
        w[4*i] = x.x; w[4*i+1] = x.y; w[4*i+2] = x.z; w[4*i+3] = x.w;
    }
}

__device__ __forceinline__ void load_c(const float4 *p, float (&C)[4][4])
{
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const float4 x = p[k];
        C[k][0] = x.x; C[k][1] = x.y; C[k][2] = x.z; C[k][3] = x.w;
    }
}

// A group of 16 channels has a valid sample in the window ('alive' is per mask channel).
template<int RF> __device__ __forceinline__ bool group_alive(const unsigned char *alive, int G)
{
    if constexpr (RF == 16)
        return alive[G] != 0;
    const uint4 x = *reinterpret_cast<const uint4 *>(alive + 16*G);
    return (x.x | x.y | x.z | x.w) != 0u;
}


// -------------------------------------------------------------------------------------------------
//
// Banded factorization and solve.
//
// Double square roots and divisions are slow software routines: a float32 value plus one Newton
// step gives 1/sqrt to about 1e-14. The scaling s only has to be near 1/sqrt(d); si is its inverse.


__device__ __forceinline__ float abs_(float x) { return fabsf(x); }
__device__ __forceinline__ float invsqrt_(float x) { return 1.0f / sqrtf(x); }
__device__ __forceinline__ double invsqrt_(double x)
{
    const double y = (double) rsqrtf((float) x);
    return fma(0.5*y, fma(-(x*y), y, 1.0), y);
}
__device__ __forceinline__ void scale_(float d, float &s, float &si)
{
    si = (d > 0.0f) ? sqrtf(d) : 0.0f;
    s = (d > 0.0f) ? (1.0f / si) : 0.0f;
}
__device__ __forceinline__ void scale_(double d, double &s, double &si)
{
    const float x = (float) d;
    s = (x > 0.0f) ? (double) rsqrtf(x) : 0.0;
    si = (x > 0.0f) ? (1.0 / s) : 0.0;
}


// THE RULE FOR DROPPING MODES, for the per-sample (frequency) matrices: register version, P <= 16,
// float32. The per-channel (time) matrices use jd_factor_a below, the same rule in a streaming
// form. For the matrix scaled to unit diagonal, 'row' is row j of L^-1 before normalization and
// col[0] the pivot. If !(col[0] > eps |row|^2), column j is skipped, and if an earlier column m has
// |row[m]| > 1 (the largest), m is marked. After the sweep the marked columns are removed and the
// factorization is repeated, until a sweep marks nothing. (Only columns that are kept can be marked. So
// every sweep but the last removes one or more, and there are at most P+1.) A skipped or removed
// column gives coefficient 0 in the solve. In: B[j][m] = G_{j+m,j}. Out: L[j] = {1/L_jj, L_j+1,j,
// L_j+2,j, L_j+3,j} of the UNSCALED matrix G = L L^T; 1/L_jj = 0 for a dropped mode.
template<int P, class T> __device__ __forceinline__
void band_factor(T (&B)[P][4], const T eps, T (&L)[P][4])
{
    T s[P], si[P];
    #pragma unroll
    for (int j = 0; j < P; j++) scale_(B[j][0], s[j], si[j]);
    #pragma unroll
    for (int j = 0; j < P; j++)
        #pragma unroll
        for (int m = 0; m < 4; m++) B[j][m] = (j + m < P) ? B[j][m] * s[j+m] * s[j] : T(0.0);

    for (int sweep = 0; sweep <= P; sweep++) {
        T R[P][P];                                      // rows of L^-1; only the last three are alive
        uint mark = 0;
        #pragma unroll
        for (int j = 0; j < P; j++) {
            T col[4], row[P];
            #pragma unroll
            for (int m = 0; m < 4; m++) col[m] = B[j][m];
            #pragma unroll
            for (int c = 0; c < P; c++) row[c] = (c == j) ? T(1.0) : T(0.0);
            #pragma unroll
            for (int d = 3; d > 0; d--) {
                if (j - d < 0) continue;
                const int k = (j - d < 0) ? 0 : j - d;
                #pragma unroll
                for (int m = 0; m < 4 - d; m++) col[m] -= L[k][d+m] * L[k][d];
                #pragma unroll
                for (int c = 0; c <= k; c++) row[c] -= L[k][d] * R[k][c];
            }
            T rr = T(0.0);
            #pragma unroll
            for (int c = 0; c <= j; c++) rr += row[c] * row[c];
            const bool live = B[j][0] > T(0.0);
            const bool viol = live && !(col[0] > eps * rr);
            if (viol) {
                T mx = T(1.0);
                uint bit = 0;
                #pragma unroll
                for (int c = 0; c < j; c++) if (abs_(row[c]) > mx) { mx = abs_(row[c]); bit = 1u << c; }
                mark |= bit;
            }
            const T inv = (live && !viol) ? invsqrt_(col[0]) : T(0);
            L[j][0] = inv;
            #pragma unroll
            for (int m = 1; m < 4; m++) L[j][m] = col[m] * inv;
            #pragma unroll
            for (int c = 0; c <= j; c++) R[j][c] = row[c] * inv;
        }
        if (mark == 0) break;
        #pragma unroll
        for (int j = 0; j < P; j++) {
            if (mark & (1u << j)) { B[j][0] = B[j][1] = B[j][2] = B[j][3] = T(0.0); s[j] = si[j] = T(0.0); }
            #pragma unroll
            for (int m = 1; m < 4; m++) if ((mark >> j) & (1u << m)) B[j][m] = T(0.0);
        }
    }
    #pragma unroll
    for (int j = 0; j < P; j++) {
        L[j][0] *= s[j];
        #pragma unroll
        for (int m = 1; m < 4; m++) L[j][m] = (j + m < P) ? L[j][m] * si[(j + m < P) ? j + m : 0] : T(0.0);
    }
}

// x = G^- x, register version (the per-sample matrices).
template<int P> __device__ __forceinline__
void band_solve(const float (&L)[P][4], float (&x)[P])
{
    #pragma unroll
    for (int j = 0; j < P; j++) {
        #pragma unroll
        for (int d = 3; d > 0; d--) if (j - d >= 0) x[j] -= L[(j - d >= 0) ? j - d : 0][d] * x[(j - d >= 0) ? j - d : 0];
        x[j] *= L[j][0];
    }
    #pragma unroll
    for (int j = P-1; j >= 0; j--) {
        #pragma unroll
        for (int d = 3; d > 0; d--) if (j + d < P) x[j] -= L[j][d] * x[(j + d < P) ? j + d : 0];
        x[j] *= L[j][0];
    }
}

template<int P> __device__ __forceinline__
void load_band(const float4 *p, const long stride, float (&L)[P][4])
{
    #pragma unroll
    for (int j = 0; j < P; j++) { const float4 x = p[j*stride]; L[j][0] = x.x; L[j][1] = x.y; L[j][2] = x.z; L[j][3] = x.w; }
}

template<int P> __device__ __forceinline__
void store_band(float4 *p, const long stride, const float (&L)[P][4])
{
    #pragma unroll
    for (int j = 0; j < P; j++) p[j*stride] = make_float4(L[j][0], L[j][1], L[j][2], L[j][3]);
}

// Per-interval symmetric 4 x 4 blocks (order 00 01 02 03 11 12 13 22 23 33) -> band; N intervals,
// P = 2N+2. Interval n spans coefficients 2n .. 2n+3 (value and slope at nodes n and n+1).
template<int N, class T> __device__ __forceinline__
void assemble(const T (&G)[N][10], T (&B)[2*N+2][4])
{
    #pragma unroll
    for (int n = 0; n <= N; n++) {
        #pragma unroll
        for (int c = 0; c < 8; c++) B[2*n + (c >> 2)][c & 3] = T(0);
        if (n < N) {
            const T *g = G[(n < N) ? n : 0];
            B[2*n][0] = g[0];  B[2*n][1] = g[1];  B[2*n][2] = g[2];  B[2*n][3] = g[3];
            B[2*n+1][0] = g[4];  B[2*n+1][1] = g[5];  B[2*n+1][2] = g[6];
        }
        if (n > 0) {
            const T *g = G[(n > 0) ? n-1 : 0];
            B[2*n][0] += g[7];  B[2*n][1] += g[8];  B[2*n+1][0] += g[9];
        }
    }
}


// The per-channel time Gram matrix of a window of 'nit' intervals, read from its per-interval
// blocks in double-float (g: this channel's blocks, interval stride sI float2's). Assembled on the
// fly: column j of the band, c[m] = G_{j+m,j}, and the diagonal entry G_{jj}.
__device__ __forceinline__ double gd_(const float2 *p, int c)
{
    const float2 x = p[c];
    return (double) x.x + (double) x.y;
}

__device__ __forceinline__ void jd_band_column(const float2 *g, long sI, int nit, int j, double (&c)[4])
{
    const int n = j >> 1;
    c[0] = c[1] = c[2] = c[3] = 0.0;
    if (!(j & 1)) {                                       // the value at node n
        if (n < nit) { const float2 *p = g + n*sI; c[0] = gd_(p,0); c[1] = gd_(p,1); c[2] = gd_(p,2); c[3] = gd_(p,3); }
        if (n > 0) { const float2 *p = g + (n-1)*sI; c[0] += gd_(p,7); c[1] += gd_(p,8); }
    }
    else {                                                // the slope at node n
        if (n < nit) { const float2 *p = g + n*sI; c[0] = gd_(p,4); c[1] = gd_(p,5); c[2] = gd_(p,6); }
        if (n > 0) { const float2 *p = g + (n-1)*sI; c[0] += gd_(p,9); }
    }
}

__device__ __forceinline__ double jd_diag(const float2 *g, long sI, int nit, int j)
{
    const int n = j >> 1;
    double d = 0.0;
    if (n < nit) d += gd_(g + n*sI, (j & 1) ? 4 : 0);
    if (n > 0) d += gd_(g + (n-1)*sI, (j & 1) ? 9 : 7);
    return d;
}


// On a violation at column j of the per-channel factorization: the earlier column whose entry in
// row j of L^-1 (scaled matrix, unnormalized so that entry j is 1) is largest in magnitude and
// above 1, or -1. Computed by back-substitution through the columns 0 .. j-1 already stored
// (UNSCALED, in float32: precise enough to pick a column; which of two columns equally good to
// rounding is dropped is arbitrary). With y that row and y' = y S (S the scaling), y' L_u = 0 on
// the columns before j, where L_u is the stored factor, so y'[i] follows from y'[i+1 .. i+3].
__device__ int jd_argmax_row(const float4 *L, long cs, const float2 *g, long sI, int nit, uint removed, int j)
{
    double s, si;
    scale_(jd_diag(g, sI, nit, j), s, si);       // column j is live, so not removed
    double y1 = s, y2 = 0.0, y3 = 0.0, mx = 1.0;
    int best = -1;
    for (int i = j-1; i >= 0; i--) {
        const float4 c = L[i*cs];
        const double yi = -((double)c.y * y1 + (double)c.z * y2 + (double)c.w * y3) * (double)c.x;
        scale_(((removed >> i) & 1u) ? 0.0 : jd_diag(g, sI, nit, i), s, si);
        const double ay = fabs(yi * si);
        if (ay > mx) { mx = ay; best = i; }
        y3 = y2; y2 = y1; y1 = yi;
    }
    return best;
}


// x = G_a^- x for one channel (its factor column j at L[j*cs]), P <= 32 coefficients in x[0 .. P-1];
// x[P ..] must be 0. The factor's columns are read from memory twice rather than held in registers.
__device__ __forceinline__ void jd_solve_a(const float4 *L, long cs, int P, float (&x)[32])
{
    float4 c1 = make_float4(0.f, 0.f, 0.f, 0.f), c2 = c1, c3 = c1;     // columns j-1, j-2, j-3
    #pragma unroll
    for (int j = 0; j < 32; j++) {
        if (j < P) {
            const float4 c = L[j*cs];
            float xj = x[j];
            if (j >= 1) xj -= c1.y * x[(j >= 1) ? j-1 : 0];
            if (j >= 2) xj -= c2.z * x[(j >= 2) ? j-2 : 0];
            if (j >= 3) xj -= c3.w * x[(j >= 3) ? j-3 : 0];
            x[j] = xj * c.x;
            c3 = c2; c2 = c1; c1 = c;
        }
    }
    #pragma unroll
    for (int j = 31; j >= 0; j--) {
        if (j < P) {
            const float4 c = L[j*cs];
            float xj = x[j];
            if (j + 1 < 32) xj -= c.y * x[(j + 1 < 32) ? j+1 : 0];
            if (j + 2 < 32) xj -= c.z * x[(j + 2 < 32) ? j+2 : 0];
            if (j + 3 < 32) xj -= c.w * x[(j + 3 < 32) ? j+3 : 0];
            x[j] = xj * c.x;
        }
    }
}


// -------------------------------------------------------------------------------------------------
//
// The raw lookback, and the window's mask.
//
// The pstate arrays 'saved_look' and 'saved_mask' hold the chunk's intensity and mask words at its samples
// nt_unpadded - ht .. nt_unpadded - 1, the ones just before the next chunk. They are raw INPUT, so they must be saved
// before jd_output() overwrites the intensity. Both kernels below read an element of the old lookback
// and then overwrite it with the new one, so each may run only once per launch.


// Warp = one mask channel of one beam: the window's mask words (from 'saved_mask', then from
// rfi_mask). Then the next lookback's words into 'saved_mask'. Also resets 'failed': no fit of
// this launch has failed yet.
__global__ void __launch_bounds__(128) jd_window_mask(const JdArgs a)
{
    const int ib = blockIdx.y, lane = threadIdx.x & 31;
    const int F = 4*blockIdx.x + (threadIdx.x >> 5);
    if ((blockIdx.x == 0) && (threadIdx.x == 0))
        a.failed[ib] = 0;
    if (F >= a.nfreq_coarse)
        return;

    const int nlw = a.ht / 32, nbw = a.nt_padded / 32;
    uint *ps = a.saved_mask + ((long)ib * a.nfreq_coarse + F) * nlw;
    const uint *bm = a.rfi_mask + ((long)ib * a.nfreq_coarse + F) * nbw;
    uint *mw = a.mw + ((long)ib * a.nfreq_coarse + F) * a.nww;

    for (int w = lane; w < a.nww; w += 32)
        mw[w] = (w < nlw) ? ps[w] : bm[w - nlw];

    for (int w = lane; w < nlw; w += 32)
        ps[w] = bm[a.nt_unpadded/32 - nlw + w];
}


// Warp = one channel of one beam, lane = 4 consecutive samples: the old lookback's intensity from
// 'saved_look' to 'look', and the next one's from the chunk to 'saved_look'. Copied as it is, masked samples
// included (they may be NaN; nothing reads a masked sample).
__global__ void __launch_bounds__(128) jd_swap_lookback(const JdArgs a)
{
    const int ib = blockIdx.y, f = 4*blockIdx.x + (threadIdx.x >> 5);
    if (f >= a.nfreq)
        return;
    float4 *ps = reinterpret_cast<float4 *>(a.saved_look + ((long)ib * a.nfreq + f) * a.ht);
    float4 *lk = reinterpret_cast<float4 *>(a.look + ((long)ib * a.nfreq + f) * a.ht);
    const float4 *d = reinterpret_cast<const float4 *>(a.intensity + ((long)ib * a.nfreq + f) * a.nt_padded + a.nt_unpadded - a.ht);
    for (int i = threadIdx.x & 31; i < a.ht/4; i += 32) {
        lk[i] = ps[i];
        ps[i] = d[i];
    }
}


// -------------------------------------------------------------------------------------------------
//
// Setup: the mask channels with valid samples, the row list, the weights in row layout, the Gram matrices.


// Warp = one mask channel of one beam: does it have a valid sample in the window? That is a sample that the
// window's mask keeps, and with WEIGHTS (weights that are not all 1), whose weight is positive in at least one
// of the mask channel's channels. The fit leaves out the others, so W = 0 is the same as masked.
template<bool WEIGHTS>
__global__ void __launch_bounds__(128) jd_find_alive(const JdArgs a)
{
    const int ib = blockIdx.y, F = 4*blockIdx.x + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (F >= a.nfreq_coarse)
        return;

    // Per-warp offsets: one row of the mask, and 'rf' consecutive rows of the weights.
    const int rf = a.nfreq / a.nfreq_coarse;
    const uint *mw = a.mw + ((long)ib * a.nfreq_coarse + F) * a.nww;
    const float *W = a.W + ib * a.W_beam_stride + ((long)F * rf) * a.nww;

    bool any = false;
    for (int w = lane; w < a.nww; w += 32) {
        if (mw[w] == 0u)
            continue;
        if constexpr (WEIGHTS) {
            for (int i = 0; i < rf; i++)
                any = any || (W[(long)i * a.nww + w] > 0.0f);
        }
        else
            any = true;
    }
    any = __any_sync(~0u, any);
    if (lane == 0)
        a.alive[(long)ib * a.nfreq_coarse + F] = any ? 1 : 0;
}


// One block per beam; warp iv handles frequency interval iv (its groups Ga .. Gb; a group that
// straddles a node is in two intervals). Writes rowF, rowI, nrow and Cr (the row's frequency
// basis as cubics within the group, from the table Cs). Padding rules: see the top of this file.
template<int RF>
__global__ void __launch_bounds__(32*jd_nif_max) jd_row_scan(const JdArgs a)
{
    const int ib = blockIdx.x, lane = threadIdx.x & 31, iv = threadIdx.x >> 5;
    __shared__ int cnt[jd_nif_max];

    int *rowF = a.rowF + (long)ib * a.nrs;
    int *rowI = a.rowI + (long)ib * a.nrs;
    float4 *Cr = a.Cr + (long)ib * a.nrs * 4;
    const unsigned char *alive = a.alive + (long)ib * a.nfreq_coarse;

    for (int i = threadIdx.x; i < a.nrs; i += blockDim.x) { rowF[i] = -1; rowI[i] = 0; }

    const bool ok = (iv < a.nif);
    const int Ga = ok ? (a.iv0[iv] >> 4) : 0;
    const int Gb = ok ? ((a.iv0[iv+1] - 1) >> 4) : -1;

    int n = 0;
    for (int G0 = Ga; G0 <= Gb; G0 += 32) {
        const bool al = (G0 + lane <= Gb) && group_alive<RF>(alive, G0 + lane);
        n += __popc(__ballot_sync(~0u, al));
    }
    if (ok && (lane == 0))
        cnt[iv] = n;
    __syncthreads();

    // Interval i starts at the next multiple of 4 rows, or of 32 if the interval before it is
    // empty or has fewer than 32 rows. pend: the end of interval iv's rows, padding included.
    int r0 = 0, tot = 0, pend = 0;
    for (int i = 0; i < a.nif; i++) {
        if (cnt[i] == 0)
            continue;
        const int al_ = (i > 0 && cnt[i-1] < 32) ? 31 : 3;
        const int st = (tot + al_) & ~al_;
        if (i == iv) r0 = st;
        if (i > iv && pend == 0) pend = st;
        tot = (st + cnt[i] + 3) & ~3;
    }
    if (pend == 0)
        pend = tot;
    if (threadIdx.x == 0)
        a.nrow[ib] = tot;
    if (ok && (n > 0))
        for (int i = r0 + n + lane; i < pend; i += 32)
            rowI[i] = iv;                                  // padding rows keep the interval

    int r = r0;
    for (int G0 = Ga; G0 <= Gb; G0 += 32) {
        const int G = G0 + lane;
        const bool al = (G <= Gb) && group_alive<RF>(alive, G);
        const uint bal = __ballot_sync(~0u, al);
        if (al) {
            const int row = r + __popc(bal & ((1u << lane) - 1u));
            rowF[row] = G;
            rowI[row] = iv;
            const int second = (G == Ga) && (a.iv0[iv] & 15);     // the group's second interval
            #pragma unroll
            for (int k = 0; k < 4; k++)
                Cr[4*row + k] = a.Cs[(2*G + second)*4 + k];
        }
        r += __popc(bal);
    }
}


// Block = (32 rows, 32 consecutive weight samples, beam). Lane = row, warp = 4 of the 16 channels.
// Wr: the weights in row layout, 0 at ghost channels and padding rows. Mr (RF = 16 only): per
// (weight sample, row), the 16 mask bits of the row's mask channel and the interval in bits 16-18.
template<int RF>
__global__ void __launch_bounds__(128) jd_pack(const JdArgs a)
{
    const int grp = blockIdx.x, T0 = 32*blockIdx.y, ib = blockIdx.z;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row = 32*grp + lane;
    const int F = a.rowF[(long)ib * a.nrs + row], iv = a.rowI[(long)ib * a.nrs + row];
    const bool ok = (F >= 0);

    bool real[4];
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        const int f = 16*F + 4*warp + c;
        real[c] = ok && (f >= a.iv0[iv]) && (f < a.iv0[iv+1]);
    }
    const float *W = a.W + ib * a.W_beam_stride + (long)(16*(ok ? F : 0) + 4*warp) * a.nww;
    float *Wr = a.Wr + (((long)ib * a.ntws + T0) * a.nrs + row) * 16 + 4*warp;
    uint *Mr = a.Mr + ((long)ib * a.ntws + T0) * a.nrs + row;
    const uint *mp = a.mw + ((long)ib * a.nfreq_coarse + (ok ? F : 0)) * a.nww;

    const int nT = min(32, a.ntws - T0);
    for (int tl = 0; tl < nT; tl++) {
        const int T = T0 + tl;
        float x[4];
        #pragma unroll
        for (int c = 0; c < 4; c++)
            x[c] = real[c] ? W[(long)c * a.nww + (T >> 1)] : 0.0f;
        *reinterpret_cast<float4 *>(Wr + (long)tl * a.nrs * 16) = make_float4(x[0], x[1], x[2], x[3]);
        if ((RF == 16) && (warp == 0)) {
            const uint m = ok ? ((mp[T >> 1] >> (16*(T & 1))) & 0xffffu) : 0u;
            Mr[(long)tl * a.nrs] = m | ((uint)iv << 16);
        }
    }
}


// Frequency Gram blocks, RF = 16: Gf[t][iv] (10 values) += sum over the channels f of interval iv
// of X phi_i phi_j. Rows -> shared memory -> masked sums with warp = weight sample T.
__global__ void __launch_bounds__(128) jd_gram_f16(const JdArgs a)
{
    const int row0 = blockIdx.x * 128, tb = blockIdx.y, ib = blockIdx.z;
    const int nr = a.nrow[ib];
    if (row0 >= nr)
        return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row = row0 + threadIdx.x;
    const bool live = (row0 + 32*warp) < nr;
    const int nquad = min((nr - row0 + 3) >> 2, 32);
    __shared__ float2 S[4][128][5];
    __shared__ uint SM[4][128];

    const float *Wr = a.Wr + (long)ib * a.ntws * a.nrs * 16 + 16L*row;     // [T*nrs*16 + r]
    const uint *Mr = a.Mr + (long)ib * a.ntws * a.nrs + row0;               // [T*nrs + row - row0]
    float *Gf = a.Gf + (long)ib * a.ntw * 70;

    float ph[16][4];                                        // phi_k of the row's 16 channels (ghosts have weight 0)
    if (live) {
        const int F = max(a.rowF[(long)ib * a.nrs + row], 0);    // -1 in padding rows, whose weights are 0
        #pragma unroll
        for (int r = 0; r < 16; r++) { const float4 x = a.Ph[16*F + r]; ph[r][0] = x.x; ph[r][1] = x.y; ph[r][2] = x.z; ph[r][3] = x.w; }
    }

    for (int T0 = 8*tb; T0 < 8*tb + 8; T0 += 4) {
        #pragma unroll
        for (int i = 0; i < 4; i++)
            SM[i][threadIdx.x] = ((row < a.nrs) && (T0+i < a.ntws)) ? Mr[(long)(T0+i) * a.nrs + threadIdx.x] : 0u;
        if (live) {
            for (int i = 0; i < 4; i++) {
                if (T0 + i >= a.ntws)
                    break;
                float w[16], R[10];
                load_w(Wr + (long)(T0+i) * a.nrs * 16, w);
                #pragma unroll
                for (int c = 0; c < 10; c++) R[c] = 0.0f;
                #pragma unroll
                for (int r = 0; r < 16; r++) {
                    int c = 0;
                    #pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const float x = w[r] * ph[r][k];
                        #pragma unroll
                        for (int l = k; l < 4; l++) { R[c] += x * ph[r][l]; c++; }
                    }
                }
                #pragma unroll
                for (int q = 0; q < 5; q++) S[i][threadIdx.x][q] = make_float2(R[2*q], R[2*q+1]);
            }
        }
        __syncthreads();

        const int T = T0 + warp;
        if (T < a.ntws) {
            const int h = lane & 3, cp = lane >> 2;         // cp = 0..4 used, 5..7 idle
            const uint *mp = &SM[warp][h];
            float Z[16][2], F0 = 0.0f, F1 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 16; s++) Z[s][0] = Z[s][1] = 0.0f;
            int iv = (mp[0] >> 16) & 7;
            for (int q = 0; ; q++) {
                uint m = 0;
                bool flush = (q == nquad);
                if (!flush) { m = mp[4*q]; flush = (int)((m >> 16) & 7) != iv; }
                if (flush) {
                    #pragma unroll
                    for (int s = 0; s < 16; s++) {
                        float x = Z[s][0] + F0, y = Z[s][1] + F1;
                        x += __shfl_xor_sync(~0u, x, 1);  y += __shfl_xor_sync(~0u, y, 1);
                        x += __shfl_xor_sync(~0u, x, 2);  y += __shfl_xor_sync(~0u, y, 2);
                        if ((s & 3) == h && cp < 5) {
                            float *g = Gf + (16L*T + s)*70 + 10*iv + 2*cp;
                            atomicAdd(g, x);  atomicAdd(g + 1, y);
                        }
                        Z[s][0] = Z[s][1] = 0.0f;
                    }
                    F0 = F1 = 0.0f;
                    if (q == nquad)
                        break;
                    iv = (m >> 16) & 7;
                }
                if (cp < 5) {
                    const float2 R = S[warp][4*q + h][cp];
                    m &= 0xffffu;
                    if ((m != 0u) && (m != 0xffffu)) {
                        #pragma unroll
                        for (int s = 0; s < 16; s++)
                            if (m & (1u << s)) { Z[s][0] += R.x; Z[s][1] += R.y; }
                    }
                    else if (m) { F0 += R.x; F1 += R.y; }
                }
            }
        }
        __syncthreads();
    }
}


// The RF = 1 per-sample kernels (frequency Gram blocks, adjoint coupling) share this loop: thread
// = window sample t, over the rows [RF1_NROW*blockIdx.y, ...) of its beam, in order, with one
// accumulator for the current frequency interval, flushed (atomics) when the interval changes.
// Per channel f: the weight W and the mask bit at t; 'body(f, row, r, w)' adds the channel's
// contribution where X = W M is nonzero. The loads are warp-uniform (a warp is 32 consecutive
// samples of one mask word, one weight sample pair, one channel at a time).
template<class Body, class Flush>
__device__ __forceinline__ void jd_rf1_sample_loop(const JdArgs &a, int ib, int t, int row_lo, int row_hi, Body body, Flush flush)
{
    const int T = t >> 4, word = t >> 5, sh = t & 31;
    int cur = -1;
    for (int row = row_lo; row < row_hi; row++) {
        const int G = a.rowF[(long)ib * a.nrs + row];
        if (G < 0)
            continue;
        const int iv = a.rowI[(long)ib * a.nrs + row];
        if (iv != cur) {
            if (cur >= 0)
                flush(cur);
            cur = iv;
        }
        const float *wp = a.Wr + (((long)ib * a.ntws + T) * a.nrs + row) * 16;
        const uint *mp = a.mw + ((long)ib * a.nfreq_coarse + 16*G) * a.nww + word;
        #pragma unroll 4
        for (int r = 0; r < 16; r++) {
            const float w = wp[r];
            if (w == 0.0f)
                continue;
            if (!((mp[(long)r * a.nww] >> sh) & 1u))
                continue;
            body(16*G + r, row, r, w);
        }
    }
    if (cur >= 0)
        flush(cur);
}


// Frequency Gram blocks, RF = 1.
__global__ void __launch_bounds__(128) jd_gram_f1(const JdArgs a)
{
    const int ib = blockIdx.z, t = 128*blockIdx.x + threadIdx.x;
    const int row_lo = RF1_NROW * blockIdx.y, row_hi = min(row_lo + RF1_NROW, a.nrow[ib]);
    if ((t >= a.ntw) || (row_lo >= row_hi))
        return;

    float acc[10];
    #pragma unroll
    for (int c = 0; c < 10; c++) acc[c] = 0.0f;
    float *Gf = a.Gf + ((long)ib * a.ntw + t) * 70;

    auto body = [&](int f, int, int, float w) {
        const float4 x = a.Ph[f];
        const float ph[4] = { x.x, x.y, x.z, x.w };
        int c = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const float y = w * ph[k];
            #pragma unroll
            for (int l = k; l < 4; l++) { acc[c] += y * ph[l]; c++; }
        }
    };
    auto flush = [&](int iv) {
        #pragma unroll
        for (int c = 0; c < 10; c++) { atomicAdd(Gf + 10*iv + c, acc[c]); acc[c] = 0.0f; }
    };
    jd_rf1_sample_loop(a, ib, t, row_lo, row_hi, body, flush);
}


// Double-float arithmetic for the per-channel time Gram matrices: an unevaluated sum hi + lo of two
// float32, about 48 bits, some 11 float32 operations per term against 64 for one in float64 on an
// L40S. The float32 sums are what break the solver on some masks. The __f..._rn intrinsics keep
// the compiler from fusing or reordering these.
__device__ __forceinline__ float2 df_two_sum(float a, float b)
{
    const float s = __fadd_rn(a, b), bb = __fsub_rn(s, a);
    return make_float2(s, __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb)));
}
__device__ __forceinline__ float2 df_renorm(float2 a) { const float s = __fadd_rn(a.x, a.y); return make_float2(s, __fsub_rn(a.y, __fsub_rn(s, a.x))); }
__device__ __forceinline__ float2 df_add(float2 a, float2 b)
{
    const float2 s = df_two_sum(a.x, b.x);
    return df_renorm(make_float2(s.x, __fadd_rn(s.y, __fadd_rn(a.y, b.y))));
}
__device__ __forceinline__ float2 df_muladd(float2 s, float w, float2 z)            // s + w z, lo not renormalized
{
    const float p = __fmul_rn(w, z.x), e = __fmaf_rn(w, z.y, __fmaf_rn(w, z.x, -p));
    const float2 t = df_two_sum(s.x, p);
    return make_float2(t.x, __fadd_rn(s.y, __fadd_rn(t.y, e)));
}


// Per-channel time Gram blocks in double-float: Gd[I][row][r] (10 values) = sum over the samples t
// of interval I of X H_i H_j. Block = (8 rows, time interval I, beam); thread = channel. The sum
// over the 16 samples of a weight sample T, z = sum M H_i H_j, comes from the byte table (two
// lookups); with RF = 16 it is shared by the 16 channels of a row (computed once per row, in shared
// memory), with RF = 1 each channel computes its own.
template<int RF>
__global__ void __launch_bounds__(128) jd_gram_a(const JdArgs a)
{
    const int ib = blockIdx.z, I = blockIdx.y, row0 = 8*blockIdx.x, th = threadIdx.x, q = th >> 4;
    if (row0 >= a.nrow[ib])
        return;
    __shared__ float2 z[(RF == 16) ? 8 : 1][32][10];     // RF = 16 only

    const float *Wr = a.Wr + (((long)ib * a.ntws + (long)I * a.tpi) * a.nrs + row0) * 16 + th;    // [Tl*nrs*16]
    const uint *Mr = a.Mr + ((long)ib * a.ntws + (long)I * a.tpi) * a.nrs + row0;                // [Tl*nrs + q]
    const int F = a.rowF[(long)ib * a.nrs + row0 + q];
    const uint *mp = a.mw + ((long)ib * a.nfreq_coarse + (16*max(F,0) + (th & 15))) * a.nww;  // RF = 1 only

    float2 G[10];
    #pragma unroll
    for (int c = 0; c < 10; c++) G[c] = make_float2(0.0f, 0.0f);

    for (int Tc = 0; Tc < a.tpi; Tc += 32) {
        const int n = min(32, a.tpi - Tc);
        if constexpr (RF == 16) {
            __syncthreads();
            for (int k = th; k < 8*32*10; k += 128) {
                const int e = k / 10, c = k - 10*e, T = e & 31, rr = e >> 5;
                if (T < n) {
                    const int Tl = Tc + T;
                    const uint m = Mr[(long)Tl * a.nrs + rr] & 0xffffu;
                    z[rr][T][c] = df_add(a.tab[((2*Tl) * 256 + (m & 255u)) * 10 + c], a.tab[((2*Tl+1) * 256 + (m >> 8)) * 10 + c]);
                }
            }
            __syncthreads();
        }
        for (int T = 0; T < n; T++) {
            const int Tl = Tc + T;
            const float w = Wr[(long)Tl * a.nrs * 16];
            if constexpr (RF == 16) {
                #pragma unroll
                for (int c = 0; c < 10; c++) G[c] = df_muladd(G[c], w, z[q][T][c]);
            }
            else {
                if (w == 0.0f)
                    continue;                              // ghosts, padding rows, W = 0
                const int Tg = I * a.tpi + Tl;
                const uint m = (mp[Tg >> 1] >> (16*(Tg & 1))) & 0xffffu;
                if (m == 0u)
                    continue;
                #pragma unroll
                for (int c = 0; c < 10; c++) {
                    const float2 zz = df_add(a.tab[((2*Tl) * 256 + (m & 255u)) * 10 + c], a.tab[((2*Tl+1) * 256 + (m >> 8)) * 10 + c]);
                    G[c] = df_muladd(G[c], w, zz);
                }
            }
        }
    }
    float2 *Gd = a.Gd + ((((long)ib * a.nit + I) * a.nrs + row0) * 16 + th) * 10;
    #pragma unroll
    for (int c = 0; c < 10; c++) Gd[c] = df_renorm(G[c]);
}


// -------------------------------------------------------------------------------------------------
//
// Factorizations


// Per-channel time Gram matrix: FACTOR with eps_a, in float64, in a STREAMING form, so that the
// number of time coefficients P = 2*(nit+1) is a runtime value (up to 32): the columns of the band
// are assembled on the fly from Gd, each finished column of L is stored at once (unscaled, in
// float32, into La), and the state carried from column to column is small: the last three columns
// of the scaled factor, and the 3 x 3 matrix Q of inner products of the last three rows of L^-1.
// That matrix gives |row j of L^-1|^2 without the rows themselves (row j = e_j - sum_d c_d R_{j-d},
// orthogonal to e_j), and only a violation needs the row's entries (jd_argmax_row()). Otherwise
// the rule is band_factor()'s, see there. Thread = channel; 4 rows of 16 per block.
__global__ void __launch_bounds__(64) jd_factor_a(const JdArgs a)
{
    const int ib = blockIdx.y, row = 4*blockIdx.x + (threadIdx.x >> 4), r = threadIdx.x & 15;
    if (4*(int)blockIdx.x >= a.nrow[ib])
        return;

    const int P = a.pt, nit = a.nit;
    const long sI = (long)a.nrs * 16 * 10;
    const long cs = (long)a.nrs * 16;
    const float2 *g = a.Gd + ((((long)ib * nit) * a.nrs + row) * 16 + r) * 10;
    float4 *L = a.La + (((long)ib * P) * a.nrs + row) * 16 + r;
    const double eps = a.eps_a;

    uint removed = 0;     // columns removed by marks of earlier sweeps

    for (int sweep = 0; sweep <= P; sweep++) {
        double s[4], si[4];                                // scaling of columns j .. j+3
        #pragma unroll
        for (int m = 0; m < 4; m++)
            scale_(((m < P) && !((removed >> m) & 1u)) ? jd_diag(g, sI, nit, m) : 0.0, s[m], si[m]);

        double L1[4] = {0,0,0,0}, L2[4] = {0,0,0,0}, L3[4] = {0,0,0,0};   // columns j-1, j-2, j-3 (scaled)
        double Q11 = 0, Q12 = 0, Q13 = 0, Q22 = 0, Q23 = 0, Q33 = 0;        // Q_de = <R_{j-d}, R_{j-e}>
        uint mark = 0;

        for (int j = 0; j < P; j++) {
            double c[4];
            jd_band_column(g, sI, nit, j, c);
            double col[4];
            #pragma unroll
            for (int m = 0; m < 4; m++)
                col[m] = c[m] * s[m] * s[0];
            const bool live = col[0] > 0.0;

            col[0] -= L3[3]*L3[3];
            col[0] -= L2[2]*L2[2];  col[1] -= L2[3]*L2[2];
            col[0] -= L1[1]*L1[1];  col[1] -= L1[2]*L1[1];  col[2] -= L1[3]*L1[1];

            const double c1 = L1[1], c2 = L2[2], c3 = L3[3];             // L_{j,j-d}
            const double v1 = c1*Q11 + c2*Q12 + c3*Q13;                   // <sum_d c_d R_{j-d}, R_{j-e}>
            const double v2 = c1*Q12 + c2*Q22 + c3*Q23;
            const double v3 = c1*Q13 + c2*Q23 + c3*Q33;
            const double rr = 1.0 + c1*v1 + c2*v2 + c3*v3;                // |row j|^2

            const bool viol = live && !(col[0] > eps * rr);
            if (viol) {
                const int m = jd_argmax_row(L, cs, g, sI, nit, removed, j);
                if (m >= 0)
                    mark |= 1u << m;
            }

            const double inv = (live && !viol) ? invsqrt_(col[0]) : 0.0;
            const double Ln[4] = { inv, col[1]*inv, col[2]*inv, col[3]*inv };

            // Q for the rows (j, j-1, j-2): <R_j, R_{j-e}> = -inv v_e, |R_j|^2 = inv^2 rr.
            const double n11 = inv*inv*rr, n12 = -inv*v1, n13 = -inv*v2;
            Q33 = Q22;  Q23 = Q12;  Q22 = Q11;
            Q13 = n13;  Q12 = n12;  Q11 = n11;

            // The unscaled column: G = L_u L_u^T with L_u = S^-1 L.
            L[j*cs] = make_float4((float)(Ln[0]*s[0]), (float)(Ln[1]*si[1]), (float)(Ln[2]*si[2]), (float)(Ln[3]*si[3]));

            #pragma unroll
            for (int m = 0; m < 4; m++) { L3[m] = L2[m]; L2[m] = L1[m]; L1[m] = Ln[m]; }
            #pragma unroll
            for (int m = 0; m < 3; m++) { s[m] = s[m+1]; si[m] = si[m+1]; }
            const int k = j + 4;
            scale_(((k < P) && !((removed >> k) & 1u)) ? jd_diag(g, sI, nit, k) : 0.0, s[3], si[3]);
        }
        if (mark == 0)
            break;
        removed |= mark;
    }
}


// Per-sample frequency Gram matrix: FACTOR with eps_b in float32 (band_factor), 16 coefficients
// (intervals beyond nif are empty: those modes drop out). Also stores the assembled band Bb, which
// the iteration multiplies by. Thread = time sample.
__global__ void __launch_bounds__(64) jd_factor_b(const JdArgs a)
{
    const int ib = blockIdx.y, t = 64*blockIdx.x + threadIdx.x;
    if (t >= a.ntw)
        return;
    float G[7][10], B[16][4], L[16][4];
    const float2 *p = reinterpret_cast<const float2 *>(a.Gf + ((long)ib * a.ntw + t) * 70);
    #pragma unroll
    for (int i = 0; i < 7; i++)
        #pragma unroll
        for (int c = 0; c < 5; c++) { const float2 x = p[5*i+c]; G[i][2*c] = x.x; G[i][2*c+1] = x.y; }
    assemble<7>(G, B);
    store_band<16>(a.Bb + (long)ib * 16 * a.ntw + t, a.ntw, B);
    band_factor<16>(B, a.eps_b, L);
    store_band<16>(a.Lb + (long)ib * 16 * a.ntw + t, a.ntw, L);
}


// -------------------------------------------------------------------------------------------------
//
// Pass 1: u = A_t^T X d per channel and interval, v = A_f^T X d per sample, on the whole window
// (the lookback's data are in 'look', those of the chunk and its postpadding in the intensity).
//
// Block = (F1B channels, 512 window samples, beam); warp = 128 samples, lane = 4 consecutive
// samples (128-bit loads). A lane's samples are all in the lookback or all after it, but with
// nt_node < 128 a warp holds both, so the data pointer and its stride are chosen per thread. Per 8 channels each thread has 32 partial sums U[4c+j] of u, which are
// reduced over the lanes of one time interval by a transposing butterfly (lane bit b exchanges
// half of the array with lane ^ b; after R rounds each lane holds 32 >> R sums, of the R low lane
// bits' lanes). With nt_node >= 128 a warp lies in one interval (R = 5: one sum per lane) and the
// warps of the block are combined in shared memory; with nt_node = 32 or 64 a warp holds 4 or 2
// whole intervals (R = 3 or 4). Partial sums go to u by atomics (u was zeroed), since an interval
// can span blocks. v accumulates in registers per frequency interval, flushed by atomics.
//
// NOISE: d is the data plus simulated noise of amplitude 'amp', generated here and never stored.
template<int RF, bool NOISE>
__global__ void __launch_bounds__(128) jd_pass1(const JdArgs a)
{
    const int f0 = blockIdx.x * F1B, ib = blockIdx.z;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = 512*blockIdx.y + 128*warp + 4*lane;
    const bool active = (t < a.ntw);
    const int I = t / a.ht, tau = t - I * a.ht;
    const int R = (a.ht >= 128) ? 5 : ((a.ht == 64) ? 4 : 3);
    const int nf = min(F1B, a.nfreq - f0), nc8 = nf / 8;

    __shared__ float US[4][8][32];                         // R = 5: [warp][group of 8 channels][lane]
    __shared__ int UI[4];                                  // R = 5: the warp's interval, -1 if inactive
    if (lane == 0)
        UI[warp] = active ? I : -1;                        // with R = 5, 'active' is warp-uniform

    const bool in_look = (t < a.ht);
    const long dstride = in_look ? a.ht : a.nt_padded;
    const float *d = in_look ? (a.look + (long)ib * a.nfreq * a.ht + t)
                             : (a.intensity + (long)ib * a.nfreq * a.nt_padded + (t - a.ht));    // not read unless 'active'
    const float *W = a.W + ib * a.W_beam_stride + (t >> 5);
    const uint *mb = a.mw + (long)ib * a.nfreq_coarse * a.nww + (t >> 5);
    float4 *u = a.u + (long)ib * a.nfreq * a.nit;
    float *v = a.v + ((long)ib * a.ntw + t) * 16;

    float H[4][4];                                         // [sample][j]
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const float4 x = active ? a.Ht[tau+i] : make_float4(0.f, 0.f, 0.f, 0.f);
        H[i][0] = x.x; H[i][1] = x.y; H[i][2] = x.z; H[i][3] = x.w;
    }
    float V[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int k = 0; k < 4; k++) V[i][k] = 0.0f;
    int iv = 0;
    while (f0 >= a.iv0[iv+1]) iv++;

    // Lane offset of the sums a lane holds after the butterfly (see above).
    int off = 0;
    #pragma unroll
    for (int rd = 0; rd < 5; rd++)
        if (rd < R) off += ((lane >> rd) & 1) * (16 >> rd);

    for (int c8 = 0; c8 < nc8; c8++) {
        float U[32];
        uint nib = 0;
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            const int f = f0 + 8*c8 + r;
            if (f == a.iv0[iv+1]) {                        // next frequency interval: flush v
                if (active)
                    #pragma unroll
                    for (int i = 0; i < 4; i++)
                        #pragma unroll
                        for (int k = 0; k < 4; k++) atomicAdd(v + 16*i + 2*iv + k, V[i][k]);
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    #pragma unroll
                    for (int k = 0; k < 4; k++) V[i][k] = 0.0f;
                iv++;
            }
            if ((RF == 1) || (r == 0))                     // RF = 16: 8 channels share a mask channel
                nib = active ? (mb[(long)(f / RF) * a.nww] >> (t & 31)) : 0u;
            const float4 x = active ? *reinterpret_cast<const float4 *>(d + f * dstride) : make_float4(0.f, 0.f, 0.f, 0.f);
            const float w = active ? W[(long)f * a.nww] : 0.0f;
            const float4 ph = a.Ph[f];
            const bool wp = w > 0.0f;
            float y[4] = { x.x, x.y, x.z, x.w };
            if constexpr (NOISE) {
                if (wp && ((nib & 15u) != 0u)) {
                    const float amp = a.amp[((long)ib * a.nfreq + f) * a.nww + (t >> 5)];
                    #pragma unroll
                    for (int i = 0; i < 4; i++) y[i] += amp * fill_uniform(a.key, a.beam_ids[ib], f, a.s0 + t + i);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; i++) y[i] = (wp && (nib & (1u << i))) ? w*y[i] : 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; j++) U[4*r+j] = H[0][j]*y[0] + H[1][j]*y[1] + H[2][j]*y[2] + H[3][j]*y[3];
            #pragma unroll
            for (int i = 0; i < 4; i++) { V[i][0] += ph.x*y[i]; V[i][1] += ph.y*y[i]; V[i][2] += ph.z*y[i]; V[i][3] += ph.w*y[i]; }
        }

        #pragma unroll
        for (int rd = 0; rd < 5; rd++) {
            if (rd < R) {
                const int b = 1 << rd, h = 16 >> rd;
                #pragma unroll
                for (int i = 0; i < 16; i++) {
                    if (i < h) {
                        const float snd = (lane & b) ? U[i] : U[i+h];
                        const float kp = (lane & b) ? U[i+h] : U[i];
                        U[i] = kp + __shfl_xor_sync(~0u, snd, b);
                    }
                }
            }
        }

        if (R == 5) {
            US[warp][c8 & 7][lane] = U[0];
            if (((c8 & 7) == 7) || (c8 == nc8 - 1)) {
                __syncthreads();
                const int cbase = c8 - (c8 & 7), ng = (c8 & 7) + 1;
                const int c = off >> 2, j = off & 3;      // the sum this lane holds: channel c of the group, coefficient j
                for (int qq = warp; qq < ng; qq += 4) {
                    float sum = 0.0f;
                    int Icur = -1;
                    for (int w2 = 0; w2 < 4; w2++) {      // the warps of one interval are summed first
                        const int Iw = UI[w2];
                        if (Iw != Icur) {
                            if (Icur >= 0)
                                atomicAdd(&u[(long)(f0 + 8*(cbase + qq) + c) * a.nit + Icur].x + j, sum);
                            sum = 0.0f;
                            Icur = Iw;
                        }
                        sum += US[w2][qq][lane];
                    }
                    if (Icur >= 0)
                        atomicAdd(&u[(long)(f0 + 8*(cbase + qq) + c) * a.nit + Icur].x + j, sum);
                }
                __syncthreads();
            }
        }
        else if (active) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                if (i < (32 >> R)) {
                    const int o = i + off, c = o >> 2, j = o & 3;
                    atomicAdd(&u[(long)(f0 + 8*c8 + c) * a.nit + I].x + j, U[i]);
                }
            }
        }
    }

    if (active)
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int k = 0; k < 4; k++) atomicAdd(v + 16*i + 2*iv + k, V[i][k]);
}


// -------------------------------------------------------------------------------------------------
//
// Coupling: forward g = A_t^T X A_f b (per channel and time interval, in row layout), adjoint
// v += A_f^T X A_t a (per sample).
//
// Layouts: gr (B, NIT, NROW, 16) float4: per time interval I, the coefficients 2I .. 2I+3 of each
// channel, NOT assembled (add the last two of interval I-1 to the first two of I). a, w (B, NN,
// NROW, 16) float2: (value, slope) at node n. b, v (B, NTW, 16): per sample.
//
// Precision next to the nodes: phi_2, phi_3 just above a frequency node and phi_0, phi_1 just below
// it are only 1e-10 .. 1e-5. They matter when nothing else of the interval is valid, because the Gram
// matrix is then scaled up. So all four functions are evaluated from their own four coefficients; no
// function is computed as 1 minus another.


// RF = 16. Block = (32 rows, one time interval, beam). Lane = row. Warp = FWD_NTAU consecutive
// weight samples of every 32 in the interval. CG = true: the input is z + beta*b (the
// new CG direction, not yet stored).
template<bool CG>
__device__ __forceinline__ void jd_cpl_fwd16_body(const JdArgs &a, const float *bb, const float *zz, const float beta)
{
    const int grp = blockIdx.x, I = blockIdx.y, ib = blockIdx.z;
    if (32*grp >= a.nrow[ib])
        return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row = 32*grp + lane;
    const long nrs = a.nrs;

    const float *Wr = a.Wr + (((long)ib * a.ntws + (long)I * a.tpi) * nrs + row) * 16;     // [Tl*nrs*16 + r]
    const uint *Mr = a.Mr + ((long)ib * a.ntws + (long)I * a.tpi) * nrs + row;             // [Tl*nrs]
    const float *b = bb + ((long)ib * a.ntw + (long)I * a.ht) * 16;                         // [16*tl + coefficient]
    const float *z = zz + ((long)ib * a.ntw + (long)I * a.ht) * 16;
    const int iv = (Mr[0] >> 16) & 7;

    // This warp's part of b, for the (at most two) frequency intervals of the 32 rows: coefficient
    // pairs iv0 .. iv0+2. Reading it from global memory in the loop is slow: W streams through the
    // L1 cache and evicts it. Also here: Cr of the 32 rows (one copy per warp, which saves a barrier).
    struct InLoop { float2 b[FWD_NW][16*FWD_NTAU][3]; float4 c[FWD_NW][4][32]; };
    __shared__ union { InLoop s; float4 g[FWD_NW-1][16][32]; } sh;
    const int iv0 = __shfl_sync(~0u, iv, 0);

    #pragma unroll
    for (int k = 0; k < 4; k++)
        sh.s.c[warp][k][lane] = a.Cr[((long)ib * nrs + row) * 4 + k];

    // A flat pointer to the whole array: indexing beyond the inner [3] of &sh.s.b[warp][0][i] is
    // undefined behaviour. max(): lanes beyond the end of the row list (last group only) have
    // iv = 0 < iv0; their mask is 0, so they need no b, but the loads may be executed
    // unconditionally and a negative offset is an out-of-range shared address.
    const float2 *bp = reinterpret_cast<const float2 *>(&sh.s) + warp*(16*FWD_NTAU*3) + max(iv - iv0, 0);

    float g[16][4];
    #pragma unroll
    for (int r = 0; r < 16; r++)
        #pragma unroll
        for (int j = 0; j < 4; j++) g[r][j] = 0.0f;

    for (int Tc = 0; Tc < a.tpi; Tc += 32) {
        const int Tw = Tc + warp*FWD_NTAU;
        const int nT = max(0, min(FWD_NTAU, a.tpi - Tw));

        __syncwarp();
        {
            const float2 *q = reinterpret_cast<const float2 *>(b) + 8*16*Tw;
            const float2 *qz = reinterpret_cast<const float2 *>(z) + 8*16*Tw;
            for (int i = lane; i < 16*nT; i += 32)
                #pragma unroll
                for (int jj = 0; jj < 3; jj++) {
                    const int e = 8*i + min(iv0 + jj, 7);
                    float2 x = q[e];
                    if (CG) { const float2 y = qz[e]; x.x = fmaf(beta, x.x, y.x); x.y = fmaf(beta, x.y, y.y); }
                    sh.s.b[warp][i][jj] = x;
                }
        }
        __syncwarp();

        for (int tl = 0; tl < nT; tl++) {
            const int Tl = Tw + tl;
            float w[16];
            load_w(Wr + (long)Tl * nrs * 16, w);
            const uint m = Mr[(long)Tl * nrs];
            const float2 *bt = bp + 3*16*tl;

            // P[mm][k] = sum_s M sigma^mm b[t][2iv+k]
            float P[4][4];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int k = 0; k < 4; k++) P[i][k] = 0.0f;
            #pragma unroll
            for (int s = 0; s < 16; s++) {
                const float2 x = bt[3*s], y = bt[3*s + 1];
                const float sg = (2*s - 15) / 16.0f;
                if (m & (1u << s)) {
                    P[0][0] += x.x;  P[1][0] += sg*x.x;  P[2][0] += (sg*sg)*x.x;  P[3][0] += (sg*sg*sg)*x.x;
                    P[0][1] += x.y;  P[1][1] += sg*x.y;  P[2][1] += (sg*sg)*x.y;  P[3][1] += (sg*sg*sg)*x.y;
                    P[0][2] += y.x;  P[1][2] += sg*y.x;  P[2][2] += (sg*sg)*y.x;  P[3][2] += (sg*sg*sg)*y.x;
                    P[0][3] += y.y;  P[1][3] += sg*y.y;  P[2][3] += (sg*sg)*y.y;  P[3][3] += (sg*sg*sg)*y.y;
                }
            }
            // time: monomials -> H_j, then frequency: phi_k -> powers of rho
            float Q[4][4];
            {
                float R[4][4];
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float4 D = a.Dt[Tl*4 + j];
                    #pragma unroll
                    for (int k = 0; k < 4; k++)
                        R[j][k] = D.x*P[0][k] + D.y*P[1][k] + D.z*P[2][k] + D.w*P[3][k];
                }
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const float4 c = sh.s.c[warp][k][lane];     // Cr[k][mu], mu = 0..3
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        Q[j][0] = (k ? Q[j][0] : 0.0f) + c.x*R[j][k];  Q[j][1] = (k ? Q[j][1] : 0.0f) + c.y*R[j][k];
                        Q[j][2] = (k ? Q[j][2] : 0.0f) + c.z*R[j][k];  Q[j][3] = (k ? Q[j][3] : 0.0f) + c.w*R[j][k];
                    }
                }
            }
            #pragma unroll
            for (int p = 0; p < 8; p++) {
                const float rho = (2*p + 1) / 16.0f;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float e = Q[j][0] + (rho*rho)*Q[j][2], o = Q[j][1] + (rho*rho)*Q[j][3];
                    g[8+p][j] += w[8+p] * (e + rho*o);
                    g[7-p][j] += w[7-p] * (e - rho*o);
                }
            }
        }
    }

    __syncthreads();                                        // sh.s no longer needed
    if (warp > 0)
        #pragma unroll
        for (int r = 0; r < 16; r++) sh.g[warp-1][r][lane] = make_float4(g[r][0], g[r][1], g[r][2], g[r][3]);
    __syncthreads();
    if (warp > 0)
        return;
    #pragma unroll
    for (int r = 0; r < 16; r++)
        #pragma unroll
        for (int w = 0; w < FWD_NW-1; w++) {
            const float4 x = sh.g[w][r][lane];
            g[r][0] += x.x; g[r][1] += x.y; g[r][2] += x.z; g[r][3] += x.w;
        }
    float4 *out = a.gr + (((long)ib * a.nit + I) * nrs + row) * 16;
    #pragma unroll
    for (int r = 0; r < 16; r++) out[r] = make_float4(g[r][0], g[r][1], g[r][2], g[r][3]);
}

// At most 3 blocks per SM: with 4, the registers (128 per thread) are too few and the spills cost 30%.
__global__ void __launch_bounds__(32*FWD_NW, 3) jd_cg_fwd16(const JdArgs a)
{
    const JdCgState &s = a.st[blockIdx.z];
    if (!s.active)
        return;
    jd_cpl_fwd16_body<true>(a, a.p, a.z, s.beta);
}


// RF = 1. Block = (8 rows, one time interval, beam); thread = channel (row th/16, r = th%16). The
// interval's b (or z + beta p) and the time basis are staged in shared memory 128 samples at a time.
__global__ void __launch_bounds__(128) jd_cg_fwd1(const JdArgs a)
{
    const int ib = blockIdx.z, I = blockIdx.y, th = threadIdx.x;
    const JdCgState &st = a.st[ib];
    if (!st.active || (8*(int)blockIdx.x >= a.nrow[ib]))
        return;
    const float beta = st.beta;
    const int row = 8*blockIdx.x + (th >> 4), r = th & 15;
    const int G = a.rowF[(long)ib * a.nrs + row], iv = a.rowI[(long)ib * a.nrs + row], f = 16*G + r;
    const bool real = (G >= 0) && (f >= a.iv0[iv]) && (f < a.iv0[iv+1]);
    const float4 ph = real ? a.Ph[f] : make_float4(0.f, 0.f, 0.f, 0.f);
    const uint *mp = a.mw + ((long)ib * a.nfreq_coarse + (real ? f : 0)) * a.nww + (long)I * (a.ht / 32);
    const float *Wr = a.Wr + (((long)ib * a.ntws + (long)I * a.tpi) * a.nrs + row) * 16 + r;    // [Tl*nrs*16]
    const float *p = a.p + ((long)ib * a.ntw + (long)I * a.ht) * 16;
    const float *z = a.z + ((long)ib * a.ntw + (long)I * a.ht) * 16;

    __shared__ float bs[128][16];
    __shared__ float4 hs[128];
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;

    for (int t0 = 0; t0 < a.ht; t0 += 128) {
        const int n = min(128, a.ht - t0);
        __syncthreads();
        for (int i = th; i < 16*n; i += 128)
            bs[i >> 4][i & 15] = fmaf(beta, p[16L*t0 + i], z[16L*t0 + i]);    // the same expression as in jd_cg_samp_q
        for (int i = th; i < n; i += 128)
            hs[i] = a.Ht[t0 + i];
        __syncthreads();
        if (!real)
            continue;
        for (int s0 = 0; s0 < n; s0 += 32) {
            const uint m = mp[(t0 + s0) >> 5];
            if (m == 0u)
                continue;
            for (int s = 0; s < 32; s++) {
                if (!((m >> s) & 1u))
                    continue;
                const int tl = s0 + s;
                const float w = Wr[(long)((t0 + tl) >> 4) * a.nrs * 16];
                const float *bt = &bs[tl][2*iv];
                const float x = w * (ph.x*bt[0] + ph.y*bt[1] + ph.z*bt[2] + ph.w*bt[3]);
                const float4 h = hs[tl];
                g0 += h.x*x;  g1 += h.y*x;  g2 += h.z*x;  g3 += h.w*x;
            }
        }
    }
    a.gr[(((long)ib * a.nit + I) * a.nrs + row) * 16 + r] = make_float4(g0, g1, g2, g3);
}


// RF = 16. Block = (32*ADJ_NW rows, ADJ_NT weight samples, beam); works in rounds of ADJ_NW weight samples.
//   Phase A: lane = row, warp = row group. R[k][j] = sum_r W phi_k a_j for each T of the round -> shared memory.
//            The coefficients a are those of T's time interval (reloaded when the interval changes).
//   Phase B: warp = T. lane = (h1 h0 | k1 k0 | jp): rows 4i+h, coefficient pair j = 2 jp + {0,1}.
//            Z[s][jj] = sum_rows M R; then times H_j(t), reduced over lanes, added to v (global atomics,
//            64 per T, block and frequency interval).
__device__ __forceinline__ void jd_cpl_adj16_body(const JdArgs &a, const float2 *ar, float *vout)
{
    const int rb = blockIdx.x, tb = blockIdx.y, ib = blockIdx.z;
    const int row0 = rb * (32*ADJ_NW);
    const int nr = a.nrow[ib];
    if (row0 >= nr)
        return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = row0 + threadIdx.x;
    const bool live = (row0 + 32*warp) < nr;
    const int nquad = min((nr - row0 + 3) >> 2, 8*ADJ_NW);
    const long nrs = a.nrs;

    __shared__ float4 S[ADJ_NW][32*ADJ_NW][4];
    // Masks (from global memory they would miss the L1 cache), [T][row & 3][row >> 2]: 4 consecutive quads in 64 bits.
    __shared__ ushort SM[ADJ_NW][4][8*ADJ_NW];
    __shared__ unsigned char SI[8*ADJ_NW];                  // iv of each quad

    const float *Wr = a.Wr + (long)ib * a.ntws * nrs * 16 + 16L*row;      // [T*nrs*16 + r]
    const uint *Mr = a.Mr + (long)ib * a.ntws * nrs + row0;               // [T*nrs + row - row0]
    float *v = vout + (long)ib * a.ntw * 16;

    float aa[16][4];
    float C[4][4];
    int Icur = -1;
    if (live)
        load_c(a.Cr + ((long)ib * nrs + row) * 4, C);

    if ((lane & 3) == 0)
        SI[threadIdx.x >> 2] = (row < nrs) ? (Mr[(long)(tb*ADJ_NT) * nrs + threadIdx.x] >> 16) & 7 : 0;
    __syncthreads();
    // bit q: the frequency interval changes at quad q, so the sums are flushed before it
    const uint fbits = __ballot_sync(~0u, lane > 0 && lane < nquad && SI[lane % (8*ADJ_NW)] != SI[(lane-1) % (8*ADJ_NW)]);

    for (int T0 = tb*ADJ_NT; T0 < (tb+1)*ADJ_NT; T0 += ADJ_NW) {
        #pragma unroll
        for (int i = 0; i < ADJ_NW; i++)
            SM[i][lane & 3][threadIdx.x >> 2] = ((row < nrs) && (T0+i < a.ntws)) ? (ushort)Mr[(long)(T0+i) * nrs + threadIdx.x] : (ushort)0;
        if (live) {
            for (int i = 0; i < ADJ_NW; i++) {
                const int T = T0 + i;
                if (T >= a.ntws)
                    break;
                const int IT = T / a.tpi;
                if (IT != Icur) {
                    const float4 *p = reinterpret_cast<const float4 *>(ar) + (((long)ib * a.nn + IT) * nrs + row) * 8;
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        const float4 x = p[k], y = p[k + nrs*8];
                        aa[2*k][0] = x.x; aa[2*k][1] = x.y; aa[2*k+1][0] = x.z; aa[2*k+1][1] = x.w;
                        aa[2*k][2] = y.x; aa[2*k][3] = y.y; aa[2*k+1][2] = y.z; aa[2*k+1][3] = y.w;
                    }
                    Icur = IT;
                }
                float w[16];
                load_w(Wr + (long)T * nrs * 16, w);
                float Q[4][4];                              // [j][mu] = sum_r rho^mu W a_j
                #pragma unroll
                for (int j = 0; j < 4; j++) Q[j][0] = Q[j][1] = Q[j][2] = Q[j][3] = 0.0f;
                #pragma unroll
                for (int p = 0; p < 8; p++) {
                    const float rho = (2*p + 1) / 16.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float x = w[8+p] * aa[8+p][j];
                        const float sm = x + w[7-p] * aa[7-p][j];
                        const float df = x - w[7-p] * aa[7-p][j];
                        Q[j][0] += sm;  Q[j][1] += rho*df;  Q[j][2] += (rho*rho)*sm;  Q[j][3] += (rho*rho*rho)*df;
                    }
                }
                float R[4][4];  // [k][j]
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    #pragma unroll
                    for (int k = 0; k < 4; k++) R[k][j] = C[k][0]*Q[j][0] + C[k][1]*Q[j][1] + C[k][2]*Q[j][2] + C[k][3]*Q[j][3];
                #pragma unroll
                for (int k = 0; k < 4; k++)
                    S[i][threadIdx.x][k] = make_float4(R[k][0], R[k][1], R[k][2], R[k][3]);
            }
        }
        __syncthreads();

        const int T = T0 + warp;
        if (T < a.ntws) {
            const int h = lane >> 3, jkp = lane & 7, k = (lane >> 1) & 3, jp = lane & 1;
            const ushort *mp = &SM[warp][h][0];
            const float2 *sp = reinterpret_cast<const float2 *>(&S[warp][h][0]) + jkp;
            const float2 *hp = reinterpret_cast<const float2 *>(a.Ht) + (16*(T % a.tpi))*2 + jp;
            float Z[16][2], F0, F1;
            int iv = SI[0];                                 // the same for all lanes: intervals start at multiples of 4
            #pragma unroll
            for (int s = 0; s < 16; s++) Z[s][0] = Z[s][1] = 0.0f;
            F0 = F1 = 0.0f;

            auto add = [&](const uint m, const float2 R) {
                if ((m != 0u) && (m != 0xffffu)) {
                    #pragma unroll
                    for (int s = 0; s < 16; s++)
                        if (m & (1u << s)) { Z[s][0] += R.x; Z[s][1] += R.y; }
                }
                else if (m) { F0 += R.x; F1 += R.y; }
            };

            for (int q = 0; ; ) {
                // fast path: four quads of one interval, all operands loaded before the first is used
                if (((q & 3) == 0) && (q + 4 <= nquad) && (((fbits >> q) & 0xfu) == 0u)) {
                    const uint2 mm = *reinterpret_cast<const uint2 *>(mp + q);
                    const float2 R0 = sp[32*q], R1 = sp[32*q+32], R2 = sp[32*q+64], R3 = sp[32*q+96];
                    add(mm.x & 0xffffu, R0);  add(mm.x >> 16, R1);  add(mm.y & 0xffffu, R2);  add(mm.y >> 16, R3);
                    q += 4;
                    continue;
                }
                if ((q == nquad) || ((fbits >> q) & 1u)) {
                    float y[16];
                    #pragma unroll
                    for (int s = 0; s < 16; s++) {
                        const float2 Hs = hp[2*s];
                        y[s] = Hs.x * (Z[s][0] + F0) + Hs.y * (Z[s][1] + F1);
                        Z[s][0] = Z[s][1] = 0.0f;
                    }
                    F0 = F1 = 0.0f;
                    // reduce over lane bits 4, 3, 0; scatter over s3, s2, s1
                    #pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const float snd = (lane & 16) ? y[i] : y[i+8];
                        const float kp  = (lane & 16) ? y[i+8] : y[i];
                        y[i] = kp + __shfl_xor_sync(~0u, snd, 16);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float snd = (lane & 8) ? y[i] : y[i+4];
                        const float kp  = (lane & 8) ? y[i+4] : y[i];
                        y[i] = kp + __shfl_xor_sync(~0u, snd, 8);
                    }
                    #pragma unroll
                    for (int i = 0; i < 2; i++) {
                        const float snd = (lane & 1) ? y[i] : y[i+2];
                        const float kp  = (lane & 1) ? y[i+2] : y[i];
                        y[i] = kp + __shfl_xor_sync(~0u, snd, 1);
                    }
                    const int s0 = ((lane & 16) ? 8 : 0) + ((lane & 8) ? 4 : 0) + ((lane & 1) ? 2 : 0);
                    float *vp = v + (16L*T + s0)*16 + 2*iv + k;
                    atomicAdd(vp, y[0]);
                    atomicAdd(vp + 16, y[1]);
                    if (q == nquad)
                        break;
                    iv = SI[q];
                }
                add(mp[q], sp[32*q]);
                q++;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(32*ADJ_NW, 3) jd_cg_adj16(const JdArgs a, const float2 *ar)
{
    if (!a.st[blockIdx.z].active)
        return;
    jd_cpl_adj16_body(a, ar, a.ctw);
}


// RF = 1: thread = window sample, over RF1_NROW consecutive rows (jd_rf1_sample_loop()).
__global__ void __launch_bounds__(128) jd_cg_adj1(const JdArgs a, const float2 *ar)
{
    const int ib = blockIdx.z, t = 128*blockIdx.x + threadIdx.x;
    if (!a.st[ib].active)
        return;
    const int row_lo = RF1_NROW * blockIdx.y, row_hi = min(row_lo + RF1_NROW, a.nrow[ib]);
    if ((t >= a.ntw) || (row_lo >= row_hi))
        return;

    const int I = t / a.ht;
    const float4 H = a.Ht[t - I * a.ht];
    const float2 *a0 = ar + ((long)ib * a.nn + I) * a.nrs * 16;        // [row*16 + r]; node I+1 at + nrs*16
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float *v = a.ctw + ((long)ib * a.ntw + t) * 16;

    auto body = [&](int f, int row, int r, float w) {
        const float2 x0 = a0[16L*row + r], x1 = a0[(long)a.nrs*16 + 16L*row + r];
        const float x = w * (H.x*x0.x + H.y*x0.y + H.z*x1.x + H.w*x1.y);
        const float4 ph = a.Ph[f];
        acc[0] += ph.x*x;  acc[1] += ph.y*x;  acc[2] += ph.z*x;  acc[3] += ph.w*x;
    };
    auto flush = [&](int iv) {
        #pragma unroll
        for (int k = 0; k < 4; k++) { atomicAdd(v + 2*iv + k, acc[k]); acc[k] = 0.0f; }
    };
    jd_rf1_sample_loop(a, ib, t, row_lo, row_hi, body, flush);
}


// -------------------------------------------------------------------------------------------------
//
// Conjugate gradients. One iteration k = 1, 2, ... is five kernels; every kernel returns at once
// for a frozen beam:
//
//   cg_fwd      gr = A_t^T X A_f p, with p = z + beta p formed on the fly
//   cg_chan     a -= alpha w (of iteration k-1);  w = G_a^- gr
//   cg_adj      ctw += A_f^T X A_t w
//   cg_samp_q   p = z + beta p;  q = G_b p - ctw;  ctw = 0;  p.q, p.G_b p  ->  alpha, or freeze
//   cg_samp_r   b += alpha p;  r -= alpha q;  z = G_b^- r;  r.z  ->  beta, or freeze
//
// Dot products: each block stores its partial sum, and the block that finishes last (atomic
// counter per beam) adds them in a fixed order and updates the beam's state. No host round trip.


// Thread = channel; 8 rows of 16 per block. Start: a = G_a^- u, and reset the beam's state.
__global__ void __launch_bounds__(128) jd_cg_chan_init(const JdArgs a)
{
    const int ib = blockIdx.y, row = 8*blockIdx.x + (threadIdx.x >> 4), r = threadIdx.x & 15;
    if ((blockIdx.x == 0) && (threadIdx.x == 0))
        a.st[ib] = JdCgState{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1, 0, 0, 0};
    if (8*(int)blockIdx.x >= a.nrow[ib])
        return;
    const int F = a.rowF[(long)ib * a.nrs + row], iv = a.rowI[(long)ib * a.nrs + row], f = 16*F + r;
    const bool ok = (F >= 0) && (f >= a.iv0[iv]) && (f < a.iv0[iv+1]);

    float x[32];
    #pragma unroll
    for (int j = 0; j < 32; j++) x[j] = 0.0f;
    if (ok) {
        #pragma unroll
        for (int I = 0; I < jd_nit_max; I++) {
            if (I < a.nit) {
                const float4 y = a.u[((long)ib * a.nfreq + f) * a.nit + I];
                x[2*I] += y.x; x[2*I+1] += y.y; x[2*I+2] += y.z; x[2*I+3] += y.w;
            }
        }
    }
    jd_solve_a(a.La + (((long)ib * a.pt) * a.nrs + row) * 16 + r, (long)a.nrs * 16, a.pt, x);
    float2 *out = a.a + (((long)ib * a.nn) * a.nrs + row) * 16 + r;
    #pragma unroll
    for (int n = 0; n <= jd_nit_max; n++)
        if (n < a.nn) out[(long)n * a.nrs * 16] = make_float2(x[2*n], x[2*n+1]);
}


__global__ void __launch_bounds__(128) jd_cg_chan(const JdArgs a, const int k)
{
    const int ib = blockIdx.y, row = 8*blockIdx.x + (threadIdx.x >> 4), r = threadIdx.x & 15;
    const JdCgState s = a.st[ib];
    const bool upd = (s.kalpha == k-1) && (k > 1);
    if ((8*(int)blockIdx.x >= a.nrow[ib]) || !(upd || s.active))
        return;
    const long sn = (long)a.nrs * 16;
    float2 *ap = a.a + (((long)ib * a.nn) * a.nrs + row) * 16 + r;
    float2 *wp = a.w + (((long)ib * a.nn) * a.nrs + row) * 16 + r;
    if (upd) {
        for (int n = 0; n < a.nn; n++) {
            float2 x = ap[n*sn];
            const float2 y = wp[n*sn];
            x.x -= s.alpha*y.x; x.y -= s.alpha*y.y;
            ap[n*sn] = x;
        }
    }
    if (!s.active)
        return;
    float x[32];
    #pragma unroll
    for (int j = 0; j < 32; j++) x[j] = 0.0f;
    #pragma unroll
    for (int I = 0; I < jd_nit_max; I++) {
        if (I < a.nit) {
            const float4 y = a.gr[(((long)ib * a.nit + I) * a.nrs + row) * 16 + r];
            x[2*I] += y.x; x[2*I+1] += y.y; x[2*I+2] += y.z; x[2*I+3] += y.w;
        }
    }
    jd_solve_a(a.La + (((long)ib * a.pt) * a.nrs + row) * 16 + r, sn, a.pt, x);
    #pragma unroll
    for (int n = 0; n <= jd_nit_max; n++)
        if (n < a.nn) wp[n*sn] = make_float2(x[2*n], x[2*n+1]);
}


// After iteration k: the pending update of a, and the conversion to the per-channel layout ac.
// Channels without a row keep their old (garbage) values: they have no valid sample, and jd_output()
// doesn't use the fit there. Also the beam's flag.
__global__ void __launch_bounds__(128) jd_cg_final(const JdArgs a, const int k)
{
    const int ib = blockIdx.y, row = 8*blockIdx.x + (threadIdx.x >> 4), r = threadIdx.x & 15;
    const JdCgState s = a.st[ib];
    if ((blockIdx.x == 0) && (threadIdx.x == 0))
        a.flag[ib] = s.flag | (s.active ? jd_flag_tol : 0);
    if (8*(int)blockIdx.x >= a.nrow[ib])
        return;
    const int F = a.rowF[(long)ib * a.nrs + row], iv = a.rowI[(long)ib * a.nrs + row], f = 16*F + r;
    if ((F < 0) || (f < a.iv0[iv]) || (f >= a.iv0[iv+1]))
        return;
    const bool upd = (s.kalpha == k) && (k > 0);
    const long sn = (long)a.nrs * 16;
    const float2 *ap = a.a + (((long)ib * a.nn) * a.nrs + row) * 16 + r;
    const float2 *wp = a.w + (((long)ib * a.nn) * a.nrs + row) * 16 + r;
    float2 *out = a.ac + ((long)ib * a.nfreq + f) * a.nn;
    for (int n = 0; n < a.nn; n++) {
        float2 x = ap[n*sn];
        if (upd) { const float2 y = wp[n*sn]; x.x -= s.alpha*y.x; x.y -= s.alpha*y.y; }
        out[n] = x;
    }
}


__device__ __forceinline__ bool dot_reduce(float2 x, volatile float2 *part, int *cnt, float2 &sum)
{
    __shared__ float2 sh[4];
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int b = 16; b > 0; b >>= 1) { x.x += __shfl_xor_sync(~0u, x.x, b); x.y += __shfl_xor_sync(~0u, x.y, b); }
    if (lane == 0)
        sh[threadIdx.x >> 5] = x;
    __syncthreads();
    if (threadIdx.x != 0)
        return false;
    part[blockIdx.x].x = (sh[0].x + sh[1].x) + (sh[2].x + sh[3].x);
    part[blockIdx.x].y = (sh[0].y + sh[1].y) + (sh[2].y + sh[3].y);
    __threadfence();
    if (atomicAdd(cnt, 1) != (int)gridDim.x - 1)
        return false;
    __threadfence();
    sum = make_float2(0.0f, 0.0f);
    for (int i = 0; i < (int)gridDim.x; i++) { sum.x += part[i].x; sum.y += part[i].y; }
    *cnt = 0;
    return true;
}

__device__ __forceinline__ void load16(const float *p, float (&x)[16])
{
    #pragma unroll
    for (int i = 0; i < 4; i++) { const float4 y = reinterpret_cast<const float4 *>(p)[i]; x[4*i] = y.x; x[4*i+1] = y.y; x[4*i+2] = y.z; x[4*i+3] = y.w; }
}
__device__ __forceinline__ void store16(float *p, const float (&x)[16])
{
    #pragma unroll
    for (int i = 0; i < 4; i++) reinterpret_cast<float4 *>(p)[i] = make_float4(x[4*i], x[4*i+1], x[4*i+2], x[4*i+3]);
}
__device__ __forceinline__ float dot16(const float (&x)[16], const float (&y)[16])
{
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; i++) s = fmaf(x[i], y[i], s);
    return s;
}
__device__ __forceinline__ void zero16(float (&x)[16])
{
    #pragma unroll
    for (int i = 0; i < 16; i++) x[i] = 0.0f;
}


// Thread = window sample, 128 per block (samples past the window contribute zeros to the dot
// products and store nothing). Start: r = v - ctw, ctw = 0, b = p = 0, z = G_b^- r, rz0 = r.z.
// "Nothing to solve" (the time fit alone already explains the data's frequency content, or no
// sample is valid): rz0 <= nothing_rel2 * v.G_b^- v. The beam then freezes at once, unflagged;
// otherwise CG would iterate on roundoff, break down, and flag a window whose output is right.
__global__ void __launch_bounds__(128) jd_cg_samp_init(const JdArgs a)
{
    const int ib = blockIdx.y, t = 128*blockIdx.x + threadIdx.x;
    const bool ok = (t < a.ntw);
    const long o = ((long)ib * a.ntw + t) * 16;
    float x[16], y[16], v[16];
    zero16(x); zero16(y); zero16(v);
    if (ok) {
        float L[16][4];
        load16(a.v + o, v);
        load16(a.ctw + o, y);
        #pragma unroll
        for (int i = 0; i < 16; i++) { x[i] = v[i] - y[i]; y[i] = x[i]; }
        load_band<16>(a.Lb + (long)ib * 16 * a.ntw + t, a.ntw, L);
        band_solve<16>(L, y);
        float vz[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) vz[i] = v[i];
        band_solve<16>(L, vz);
        const float vv = dot16(v, vz);
        #pragma unroll
        for (int i = 0; i < 16; i++) v[i] = 0.0f;
        v[0] = vv;                                        // only v.G_b^- v is needed below
        float zero[16];
        zero16(zero);
        store16(a.r + o, x); store16(a.z + o, y); store16(a.ctw + o, zero); store16(a.b + o, zero); store16(a.p + o, zero);
    }
    float2 s;
    if (dot_reduce(make_float2(dot16(x, y), v[0]), a.part + (long)ib * gridDim.x, a.cnt + ib, s)) {
        JdCgState &st = a.st[ib];
        const bool finite = (s.x >= 0.0f) && (s.x < 1.0e38f);
        st.rz = st.rz0 = s.x;
        st.active = finite && (s.x > 0.0f) && (s.x > a.nothing_rel2 * s.y);
        if (!finite)
            st.flag |= jd_flag_nan;
    }
}


__global__ void __launch_bounds__(128) jd_cg_samp_q(const JdArgs a, const int k)
{
    const int ib = blockIdx.y, t = 128*blockIdx.x + threadIdx.x;
    if (!a.st[ib].active)
        return;
    const bool ok = (t < a.ntw);
    const float beta = a.st[ib].beta;
    const long o = ((long)ib * a.ntw + t) * 16;
    float x[16], g[16], pg = 0.0f;
    zero16(x); zero16(g);
    if (ok) {
        float B[16][4], y[16];
        load16(a.p + o, x); load16(a.z + o, y);
        #pragma unroll
        for (int i = 0; i < 16; i++) x[i] = fmaf(beta, x[i], y[i]);     // the same expression as in the forward couplings
        store16(a.p + o, x);
        load_band<16>(a.Bb + (long)ib * 16 * a.ntw + t, a.ntw, B);
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            g[j] += B[j][0] * x[j];
            #pragma unroll
            for (int m = 1; m < 4; m++) if (j + m < 16) { const int i = (j + m < 16) ? j + m : 0; g[i] += B[j][m] * x[j]; g[j] += B[j][m] * x[i]; }
        }
        pg = dot16(x, g);
        load16(a.ctw + o, y);
        #pragma unroll
        for (int i = 0; i < 16; i++) { g[i] -= y[i]; y[i] = 0.0f; }
        store16(a.q + o, g); store16(a.ctw + o, y);
    }
    float2 s;
    if (dot_reduce(make_float2(dot16(x, g), pg), a.part + (long)ib * gridDim.x, a.cnt + ib, s)) {
        JdCgState &st = a.st[ib];
        st.lam = (s.y > 0.0f) ? s.x / s.y : 0.0f;
        if ((s.y > 0.0f) && (s.x > a.lam_min * s.y)) { st.alpha = st.rz / s.x; st.kalpha = k; }
        else { st.active = 0; st.flag |= jd_flag_guard; }
    }
}


__global__ void __launch_bounds__(128) jd_cg_samp_r(const JdArgs a, const int k)
{
    const int ib = blockIdx.y, t = 128*blockIdx.x + threadIdx.x;
    if (a.st[ib].kalpha != k)
        return;
    const bool ok = (t < a.ntw);
    const float alpha = a.st[ib].alpha;
    const long o = ((long)ib * a.ntw + t) * 16;
    float x[16], y[16];
    zero16(x); zero16(y);
    if (ok) {
        float L[16][4];
        load16(a.b + o, x); load16(a.p + o, y);
        #pragma unroll
        for (int i = 0; i < 16; i++) x[i] += alpha * y[i];
        store16(a.b + o, x);
        load16(a.r + o, x); load16(a.q + o, y);
        #pragma unroll
        for (int i = 0; i < 16; i++) { x[i] -= alpha * y[i]; y[i] = x[i]; }
        store16(a.r + o, x);
        load_band<16>(a.Lb + (long)ib * 16 * a.ntw + t, a.ntw, L);
        band_solve<16>(L, y);
        store16(a.z + o, y);
    }
    float2 s;
    if (dot_reduce(make_float2(dot16(x, y), 0.0f), a.part + (long)ib * gridDim.x, a.cnt + ib, s)) {
        JdCgState &st = a.st[ib];
        st.beta = s.x / st.rz;
        st.rz = s.x;
        st.it = k;
        st.active = (s.x > a.tol * a.tol * st.rz0);
        if (!((s.x >= 0.0f) && (s.x < 1.0e38f))) { st.flag |= jd_flag_nan; st.active = 0; }
    }
}


// -------------------------------------------------------------------------------------------------
//
// The output: with fit = A_t a + A_f b, and valid samples those that the window's mask keeps and whose weight
// in the last fit is positive,
//
//     s * (data - fit)              at valid samples
//     s * (noise of variance V)     at the others (0 without V)
//
// Written in place over the data: on the chunk and its postpadding, and with 'lookback' on the lookback too. Same block
// structure as pass 1; each thread reads, then writes, its own 4 samples per channel.
//
//   scale           (B, F, NWW): the factor s. Null: 1.
//   fill_variance   (B, F, NWW): the variance V. Only read if MODE = jd_out_fill.
//
// MODE = jd_out_squares is different: only the chunk, and the data are not written. Instead
//
//   squares         (B, F, nt_unpadded/32): the sum of (data - fit)^2 over the valid samples of every vbin
//                   (32 samples in time). 0 if there are none.
//
// The 8 neighboring lanes that share an element of 'squares' add up their samples, and the first of them writes. (So a
// warp writes only 4 floats per channel, a small part of a cache line. The time is spent on reading the data.)
static constexpr int jd_out_residual = 0;
static constexpr int jd_out_fill = 1;
static constexpr int jd_out_squares = 2;

template<int RF, int MODE>
__global__ void __launch_bounds__(128) jd_output(const JdArgs a, const float *scale, const float *fill_variance,
                                                 const bool lookback, float *squares)
{
    constexpr bool FILL = (MODE == jd_out_fill);
    constexpr bool SQUARES = (MODE == jd_out_squares);

    const int f0 = blockIdx.x * F1B, ib = blockIdx.z;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = 512*blockIdx.y + 128*warp + 4*lane;
    const bool in_look = (t < a.ht);
    if ((in_look && (SQUARES || !lookback)) || (t >= (SQUARES ? (a.ht + a.nt_unpadded) : a.ntw)))
        return;           // (in jd_out_squares, the 8 lanes that work together all return, or none does)
    const int I = t / a.ht, tau = t - I * a.ht;
    const int nf = min(F1B, a.nfreq - f0);

    // Per-block and per-thread offsets. The rows of the arrays below are then indexed by channel (or mask channel).
    const long dstride = in_look ? a.ht : a.nt_padded;
    float *d = in_look ? (a.look + (long)ib * a.nfreq * a.ht + t)
                       : (a.intensity + (long)ib * a.nfreq * a.nt_padded + (t - a.ht));
    const float *W = a.W + ib * a.W_beam_stride + (t >> 5);
    const uint *mb = a.mw + (long)ib * a.nfreq_coarse * a.nww + (t >> 5);
    const float2 *ac = a.ac + (long)ib * a.nfreq * a.nn + I;
    const float *b = a.b + ((long)ib * a.ntw + t) * 16;
    const bool has_scale = !SQUARES && (scale != nullptr);
    const int nsq = a.nt_unpadded / 32;
    if (has_scale)
        scale += (long)ib * a.nfreq * a.nww + (t >> 5);
    if (FILL)
        fill_variance += (long)ib * a.nfreq * a.nww + (t >> 5);
    if (SQUARES)
        squares += (long)ib * a.nfreq * nsq + ((t - a.ht) >> 5);

    float4 H[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) H[i] = a.Ht[tau+i];
    int iv = 0;
    while (f0 >= a.iv0[iv+1]) iv++;
    float2 B[4][2];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        B[i][0] = reinterpret_cast<const float2 *>(b + 16*i)[iv];
        B[i][1] = reinterpret_cast<const float2 *>(b + 16*i)[iv+1];
    }

    for (int f = f0; f < f0 + nf; f++) {
        if (f == a.iv0[iv+1]) {
            iv++;
            #pragma unroll
            for (int i = 0; i < 4; i++) { B[i][0] = B[i][1]; B[i][1] = reinterpret_cast<const float2 *>(b + 16*i)[iv+1]; }
        }
        uint nib = (mb[(long)(f / RF) * a.nww] >> (t & 31)) & 15u;    // the valid samples
        if (!(W[(long)f * a.nww] > 0.0f))
            nib = 0u;
        const float4 x = *reinterpret_cast<const float4 *>(d + f * dstride);
        const float4 ph = a.Ph[f];
        const float2 a0 = ac[(long)f * a.nn], a1 = ac[(long)f * a.nn + 1];
        const float dd[4] = { x.x, x.y, x.z, x.w };
        float y[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const float base = (a0.x*H[i].x + a0.y*H[i].y + a1.x*H[i].z + a1.y*H[i].w)
                             + (ph.x*B[i][0].x + ph.y*B[i][0].y + ph.z*B[i][1].x + ph.w*B[i][1].y);
            y[i] = (nib & (1u << i)) ? (dd[i] - base) : 0.0f;
        }
        if constexpr (FILL) {
            if (nib != 15u) {
                const float amp = sqrtf(3.0f * fill_variance[(long)f * a.nww]);
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    if (!(nib & (1u << i))) y[i] = amp * fill_uniform(a.key, a.beam_ids[ib], f, a.s0 + t + i);
            }
        }
        if constexpr (SQUARES) {
            const uint lanes = 0xffu << (lane & 24);       // the 8 lanes of this thread's vbin
            float s = y[0]*y[0] + y[1]*y[1] + y[2]*y[2] + y[3]*y[3];
            #pragma unroll
            for (int j = 1; j < 8; j <<= 1) s += __shfl_xor_sync(lanes, s, j);
            if ((lane & 7) == 0)
                squares[(long)f * nsq] = s;
        }
        else {
            const float s = has_scale ? scale[(long)f * a.nww] : 1.0f;
            *reinterpret_cast<float4 *>(d + f * dstride) = make_float4(s*y[0], s*y[1], s*y[2], s*y[3]);
        }
    }
}


// -------------------------------------------------------------------------------------------------
//
// Failures


// Block = one beam, and a part of the words of its window mask. After the solver: has this fit failed
// (jd_fit_has_failed(), or 'force_fail')? If it has, or an earlier fit of the launch, then the window's mask of the
// beam is cleared. The first block also writes the counters (of column 'fit') and 'failed'.
//
// (So the first block can write failed[ib] before another one reads it. That makes no difference: the other block
// then finds what it would have computed.)
__global__ void __launch_bounds__(128) jd_failure_test(const JdArgs a, const int fit)
{
    const int ib = blockIdx.y;
    const JdCgState s = a.st[ib];
    const int fl = a.flag[ib];
    const long i = (long)ib * a.ncount + fit;
    const bool failed = jd_fit_has_failed(s, fl, a.failed_relres2);
    const bool no_good_samples = failed || (a.force_fail && a.force_fail[i]) || a.failed[ib];

    if ((blockIdx.x == 0) && (threadIdx.x == 0)) {
        a.failed[ib] = no_good_samples ? 1 : 0;
        a.flag_counts[i] += (fl != 0);
        a.iteration_counts[i] += s.it;
        a.failed_counts[i] += failed;
        a.limit_counts[i] += ((fl & jd_flag_tol) != 0);
    }
    if (!no_good_samples)
        return;

    const long n = (long)a.nfreq_coarse * a.nww;
    uint *mw = a.mw + ib * n;          // per-block offset. Now shape (n,), contiguous.
    for (long w = blockIdx.x * 128L + threadIdx.x; w < n; w += gridDim.x * 128L)
        mw[w] = 0u;
}


// At the end of a launch. Clears a failed beam's mask words in 'saved_mask', the lookback just saved: the next chunk
// then sees "no history" (the intensity there does not matter, once it is all masked). With 'with_rfi_mask', also in
// rfi_mask (the chunk and its postpadding).
__global__ void __launch_bounds__(128) jd_clear_failed(const JdArgs a, const bool with_rfi_mask)
{
    const int ib = blockIdx.y;
    if (!a.failed[ib])
        return;
    const long nb = (long)a.nfreq_coarse * (a.nt_padded / 32), nl = (long)a.nfreq_coarse * (a.ht / 32);
    uint *bm = a.rfi_mask + ib * nb;
    uint *ps = a.saved_mask + ib * nl;
    for (long i = blockIdx.x * 128L + threadIdx.x; i < (with_rfi_mask ? nb : nl); i += gridDim.x * 128L) {
        if (with_rfi_mask)
            bm[i] = 0u;
        if (i < nl)                                        // nl <= nb, since ht <= nt_padded
            ps[i] = 0u;
    }
}


// -------------------------------------------------------------------------------------------------
//
// Launchers


static inline int cdiv(long n, long d) { return int((n + d - 1) / d); }

// Blocks per beam for a kernel that goes through n mask words, with 128 threads per block.
static inline int mask_blocks(long n) { return std::min(cdiv(n, 128), 1024); }


void jd_launch_swap_lookback(const JdArgs &a, cudaStream_t stream)
{
    jd_window_mask<<< dim3(cdiv(a.nfreq_coarse, 4), a.nbeams), 128, 0, stream >>> (a);
    CUDA_PEEK("jd_window_mask");
    jd_swap_lookback<<< dim3(cdiv(a.nfreq, 4), a.nbeams), 128, 0, stream >>> (a);
    CUDA_PEEK("jd_swap_lookback");
}


void jd_launch_prologue(const JdArgs &a, cudaStream_t stream)
{
    // Zeroed targets of atomics: u and v (pass 1), Gf (Gram blocks), ctw (adjoint coupling); and the
    // dot-product counters.
    CUDA_CALL(cudaMemsetAsync(a.u, 0, sizeof(float4) * a.nbeams * a.nfreq * a.nit, stream));
    CUDA_CALL(cudaMemsetAsync(a.v, 0, sizeof(float) * a.nbeams * a.ntw * 16L, stream));
    CUDA_CALL(cudaMemsetAsync(a.Gf, 0, sizeof(float) * a.nbeams * a.ntw * 70L, stream));
    CUDA_CALL(cudaMemsetAsync(a.ctw, 0, sizeof(float) * a.nbeams * a.ntw * 16L, stream));
    CUDA_CALL(cudaMemsetAsync(a.cnt, 0, sizeof(int) * a.nbeams, stream));
}


void jd_launch_setup(const JdArgs &a, int rf, cudaStream_t stream)
{
    const dim3 alive_grid(cdiv(a.nfreq_coarse, 4), a.nbeams);
    if (a.W_beam_stride)
        jd_find_alive<true> <<< alive_grid, 128, 0, stream >>> (a);
    else
        jd_find_alive<false> <<< alive_grid, 128, 0, stream >>> (a);       // the weights are all 1
    CUDA_PEEK("jd_find_alive");

    const dim3 pack_grid(a.nrs / 32, cdiv(a.ntws, 32), a.nbeams);
    if (rf == 16) {
        jd_row_scan<16> <<< a.nbeams, 32*jd_nif_max, 0, stream >>> (a);
        CUDA_PEEK("jd_row_scan<16>");
        jd_pack<16> <<< pack_grid, 128, 0, stream >>> (a);
        CUDA_PEEK("jd_pack<16>");
        jd_gram_f16<<< dim3(cdiv(a.nrs, 128), cdiv(a.ntws, 8), a.nbeams), 128, 0, stream >>> (a);
        CUDA_PEEK("jd_gram_f16");
        jd_gram_a<16> <<< dim3(a.nrs / 8, a.nit, a.nbeams), 128, 0, stream >>> (a);
        CUDA_PEEK("jd_gram_a<16>");
    }
    else {
        jd_row_scan<1> <<< a.nbeams, 32*jd_nif_max, 0, stream >>> (a);
        CUDA_PEEK("jd_row_scan<1>");
        jd_pack<1> <<< pack_grid, 128, 0, stream >>> (a);
        CUDA_PEEK("jd_pack<1>");
        jd_gram_f1<<< dim3(cdiv(a.ntw, 128), cdiv(a.nrs, RF1_NROW), a.nbeams), 128, 0, stream >>> (a);
        CUDA_PEEK("jd_gram_f1");
        jd_gram_a<1> <<< dim3(a.nrs / 8, a.nit, a.nbeams), 128, 0, stream >>> (a);
        CUDA_PEEK("jd_gram_a<1>");
    }
}


void jd_launch_factor(const JdArgs &a, cudaStream_t stream)
{
    jd_factor_a<<< dim3(a.nrs / 4, a.nbeams), 64, 0, stream >>> (a);
    CUDA_PEEK("jd_factor_a");
    jd_factor_b<<< dim3(cdiv(a.ntw, 64), a.nbeams), 64, 0, stream >>> (a);
    CUDA_PEEK("jd_factor_b");
}


void jd_launch_pass1(const JdArgs &a, int rf, cudaStream_t stream)
{
    const dim3 grid(cdiv(a.nfreq, F1B), cdiv(a.ntw, 512), a.nbeams);
    if (a.amp) {
        if (rf == 16)
            jd_pass1<16,true> <<< grid, 128, 0, stream >>> (a);
        else
            jd_pass1<1,true> <<< grid, 128, 0, stream >>> (a);
    }
    else {
        if (rf == 16)
            jd_pass1<16,false> <<< grid, 128, 0, stream >>> (a);
        else
            jd_pass1<1,false> <<< grid, 128, 0, stream >>> (a);
    }
    CUDA_PEEK("jd_pass1");
}


static void _launch_adj(const JdArgs &a, int rf, const float2 *ar, cudaStream_t stream)
{
    if (rf == 16)
        jd_cg_adj16<<< dim3(cdiv(a.nrs, 32*ADJ_NW), cdiv(a.ntws, ADJ_NT), a.nbeams), 32*ADJ_NW, 0, stream >>> (a, ar);
    else
        jd_cg_adj1<<< dim3(cdiv(a.ntw, 128), cdiv(a.nrs, RF1_NROW), a.nbeams), 128, 0, stream >>> (a, ar);
    CUDA_PEEK("jd_cg_adj");
}


void jd_launch_solve_init(const JdArgs &a, int rf, cudaStream_t stream)
{
    jd_cg_chan_init<<< dim3(a.nrs / 8, a.nbeams), 128, 0, stream >>> (a);
    CUDA_PEEK("jd_cg_chan_init");
    _launch_adj(a, rf, a.a, stream);
    jd_cg_samp_init<<< dim3(cdiv(a.ntw, 128), a.nbeams), 128, 0, stream >>> (a);
    CUDA_PEEK("jd_cg_samp_init");
}


void jd_launch_iteration(const JdArgs &a, int rf, int k, cudaStream_t stream)
{
    if (rf == 16)
        jd_cg_fwd16<<< dim3(a.nrs / 32, a.nit, a.nbeams), 32*FWD_NW, 0, stream >>> (a);
    else
        jd_cg_fwd1<<< dim3(a.nrs / 8, a.nit, a.nbeams), 128, 0, stream >>> (a);
    CUDA_PEEK("jd_cg_fwd");
    jd_cg_chan<<< dim3(a.nrs / 8, a.nbeams), 128, 0, stream >>> (a, k);
    CUDA_PEEK("jd_cg_chan");
    _launch_adj(a, rf, a.w, stream);
    jd_cg_samp_q<<< dim3(cdiv(a.ntw, 128), a.nbeams), 128, 0, stream >>> (a, k);
    CUDA_PEEK("jd_cg_samp_q");
    jd_cg_samp_r<<< dim3(cdiv(a.ntw, 128), a.nbeams), 128, 0, stream >>> (a, k);
    CUDA_PEEK("jd_cg_samp_r");
}


void jd_launch_solve_final(const JdArgs &a, int k, cudaStream_t stream)
{
    jd_cg_final<<< dim3(a.nrs / 8, a.nbeams), 128, 0, stream >>> (a, k);
    CUDA_PEEK("jd_cg_final");
}


template<int MODE>
static void _launch_output(const JdArgs &a, int rf, const float *scale, const float *fill_variance, bool lookback,
                           float *squares, cudaStream_t stream)
{
    const dim3 grid(cdiv(a.nfreq, F1B), cdiv(a.ntw, 512), a.nbeams);
    if (rf == 16)
        jd_output<16,MODE> <<< grid, 128, 0, stream >>> (a, scale, fill_variance, lookback, squares);
    else
        jd_output<1,MODE> <<< grid, 128, 0, stream >>> (a, scale, fill_variance, lookback, squares);
    CUDA_PEEK("jd_output");
}


void jd_launch_write(const JdArgs &a, int rf, const float *scale, const float *fill_variance, bool lookback, cudaStream_t stream)
{
    if (fill_variance)
        _launch_output<jd_out_fill> (a, rf, scale, fill_variance, lookback, nullptr, stream);
    else
        _launch_output<jd_out_residual> (a, rf, scale, nullptr, lookback, nullptr, stream);
}


void jd_launch_sum_squares(const JdArgs &a, int rf, float *squares, cudaStream_t stream)
{
    _launch_output<jd_out_squares> (a, rf, nullptr, nullptr, false, squares, stream);
}


void jd_launch_failure_test(const JdArgs &a, int fit, cudaStream_t stream)
{
    jd_failure_test<<< dim3(mask_blocks((long)a.nfreq_coarse * a.nww), a.nbeams), 128, 0, stream >>> (a, fit);
    CUDA_PEEK("jd_failure_test");
}


void jd_launch_clear_failed(const JdArgs &a, bool with_rfi_mask, cudaStream_t stream)
{
    const long n = (long)a.nfreq_coarse * ((with_rfi_mask ? a.nt_padded : a.ht) / 32);
    jd_clear_failed<<< dim3(mask_blocks(n), a.nbeams), 128, 0, stream >>> (a, with_rfi_mask);
    CUDA_PEEK("jd_clear_failed");
}


}}  // namespace pirate::vibe_coded
