#include "../../include/pirate/chimefrb/PolynomialDetrender.hpp"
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
// Pieces shared by the two kernels.


static constexpr int MAX_N = 9;        // polydeg <= 8
static constexpr int MAX_WARPS = 16;


// Index of (a, b), b <= a, in the packed lower triangle.
__host__ __device__ constexpr int tri(int a, int b) { return (a*(a+1))/2 + b; }


// The sum of x over the warp, on every lane.
__device__ __forceinline__ float warp_sum(float x)
{
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}


// P_0(z) .. P_{N-1}(z) by the old code's recurrence, P_m = a_m z P_{m-1} + b_m P_{m-2} with
// a_m = (2m-1)/m and b_m = -(m-1)/m. The loop is fully unrolled, so the constants fold at
// compile time and no division runs per sample.
template<int N>
__device__ __forceinline__ void legendre_eval(float z, float P[N])
{
    P[0] = 1.0f;
    if constexpr (N > 1)
        P[1] = z;
    #pragma unroll
    for (int m = 2; m < N; m++) {
        const float a = float(2*m - 1) / float(m);
        const float b = -float(m - 1) / float(m);
        P[m] = a * z * P[m-1] + b * P[m-2];
    }
}


// -------------------------------------------------------------------------------------------------
//
// The kernels.
//
// A "row" of the intensity is nt_chunk consecutive samples of one channel, and a row of the RFI
// mask (rfi_mask.hpp) is the same for one mask channel. Each row of the mask applies to
// r = nfreq/nfreq_rfi rows of the intensity. Each row of the intensity is fit independently, by least squares: with P_a the
// Legendre polynomials on the grid z_t = (2t+1-n)/n, n = nt_chunk, and 0 <= a < N = polydeg+1,
// solve A c = v, where the sums run over the good samples,
//
//     A_ab = sum_t P_a(z_t) P_b(z_t)        v_a = sum_t d_t P_a(z_t),
//
// and subtract sum_a c_a P_a(z_t) from all n samples.
//
// There are two kernels, because A, its Cholesky factor, and the decision whether the row can be
// fit at all (the CONDITIONING GATE) depend only on the mask:
//
//   1. poly_gate_kernel: one warp per row of the mask. Computes and factors A, and saves the
//      result in a "factor record" (see below). If the gate fails, clears the row of the mask.
//
//   2. poly_fit_kernel: one warp per row of the intensity. Computes v, solves, and subtracts. If
//      the gate failed, returns without reading or writing the intensity.
//
// One kernel could not do this if r > 1, even if it recomputed A for every row of the intensity.
// The r warps that share a row of the mask would read it while one of them is clearing it, and a
// row which is partly cleared can pass the gate.
//
// In both kernels, the block is (32, W), and lane l of a warp has the sample pairs t = 2l + 64k and
// 2l + 1 + 64k, where 0 <= k < n/64. So the fit kernel loads and stores the intensity as float2,
// where each instruction covers two whole 128-byte cache lines. This is why nt_chunk must be a
// multiple of 64. (64-bit loads are about 13% faster than 32-bit at the full-band production
// shape, and 128-bit would gain little more on an L40S.)
//
// The sqrt and the reciprocal are the correctly rounded intrinsics, not the approximate ones that
// --use_fast_math would give.
//
// Register budget: at N = 9, each kernel needs slightly more than 64 registers per thread, which is
// what a 1024-thread block would leave. So the block is capped at MAX_WARPS = 16 warps. (On an L40S,
// the number of warps hardly changes the speed.)
//
// Factor record: N(N+1)/2 + N + 1 floats per row of the mask, consecutive in memory.
//
//   - The lower triangle of the Cholesky factor L of A, after A is rescaled to unit diagonal,
//     packed as in tri(). The diagonal has the reciprocals 1/L_aa.
//   - The N scales s_a = 1/sqrt(A_aa) of the rescaling.
//   - 1.0 if the row passed the gate, and 0.0 if it failed. In that case, the rest of the record is
//     not initialized.


__host__ __device__ constexpr int factor_record_size(int N) { return tri(N,0) + N + 1; }


// The two samples of the calling lane, starting at sample t0 (even) of a row of the mask. For a
// given k (see above), a warp reads two words.
__device__ __forceinline__ uint rfi_mask_pair(const uint *mask_row, int t0)
{
    return (mask_row[t0 >> 5] >> (t0 & 31)) & 3U;
}


template<int N>
__global__ void __launch_bounds__(32 * MAX_WARPS)
poly_gate_kernel(uint *rfi_mask, float *records, long nrows, int n, float inv_n, float epsilon)
{
    constexpr int NA = tri(N,0);

    // Warp-uniform (r depends on threadIdx.y only), so the whole warp returns together and
    // every shuffle below has all 32 lanes.
    const long r = long(blockIdx.x) * blockDim.y + threadIdx.y;
    if (r >= nrows)
        return;

    const int lane = threadIdx.x;

    // Apply per-warp (= per-row) pointer offsets.
    //   before: shapes (nrows, n/32) and (nrows, factor_record_size(N)), contiguous
    //   after: shapes (n/32,) and (factor_record_size(N),), contiguous
    rfi_mask += r * long(n >> 5);
    records += r * long(factor_record_size(N));

    // ---- Accumulate the lower triangle of A. At the end, every lane has the total.

    float A[NA];
    #pragma unroll
    for (int k = 0; k < NA; k++)
        A[k] = 0.0f;

    for (int t0 = 2*lane; t0 < n; t0 += 64) {
        const uint good = rfi_mask_pair(rfi_mask, t0);

        #pragma unroll
        for (int u = 0; u < 2; u++) {
            // z = (2t+1-n)/n: an exact small integer times a reciprocal, one rounding.
            const float z = float(2*(t0+u) + 1 - n) * inv_n;
            float P[N];
            legendre_eval<N> (z, P);

            const float w = ((good >> u) & 1U) ? 1.0f : 0.0f;

            #pragma unroll
            for (int a = 0; a < N; a++) {
                const float wp = w * P[a];
                #pragma unroll
                for (int b = 0; b <= a; b++)
                    A[tri(a,b)] += wp * P[b];
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < NA; k++)
        A[k] = warp_sum(A[k]);

    // ---- Rescale to unit diagonal. From here on, all lanes do the same computation.

    // s[a] = 1/sqrt(A_aa), or 1 where A_aa is not positive (no good samples in the row). The
    // gate then fails at that pivot.
    float s[N];
    #pragma unroll
    for (int a = 0; a < N; a++) {
        const float daa = A[tri(a,a)];
        s[a] = (daa > 0.0f) ? __frcp_rn(__fsqrt_rn(daa)) : 1.0f;
    }

    #pragma unroll
    for (int a = 0; a < N; a++) {
        #pragma unroll
        for (int b = 0; b <= a; b++)
            A[tri(a,b)] *= s[a] * s[b];
    }

    // ---- The gate, and the Cholesky factorization. L overwrites A, with reciprocals on the
    // diagonal.
    //
    // At pivot j, the Schur complement u_j = A_jj - sum_{k<j} L_jk^2 must exceed epsilon * A_jj.
    // (This ratio does not depend on the rescaling.)

    bool ok = true;

    #pragma unroll
    for (int j = 0; j < N; j++) {
        const float ajj = A[tri(j,j)];          // 1 up to roundoff, or 0 (see s[] above)
        float u = ajj;
        #pragma unroll
        for (int k = 0; k < j; k++)
            u -= A[tri(j,k)] * A[tri(j,k)];

        ok = ok && (u > epsilon * ajj);

        // Keep the factor finite when a pivot fails (the row is discarded anyway).
        const float rL = __frcp_rn((u > 0.0f) ? __fsqrt_rn(u) : 1.0f);
        A[tri(j,j)] = rL;

        #pragma unroll
        for (int i = j+1; i < N; i++) {
            float x = A[tri(i,j)];
            #pragma unroll
            for (int k = 0; k < j; k++)
                x -= A[tri(i,k)] * A[tri(j,k)];
            A[tri(i,j)] = x * rL;
        }
    }

    // ---- Write the record and, if the row failed, clear its mask. No other warp has words of this
    // row, and the words are cleared entirely, so no atomics are needed.

    if (lane == 0)
        records[NA+N] = ok ? 1.0f : 0.0f;

    if (!ok) {
        rfi_mask_clear_words(rfi_mask, n >> 5);
        return;
    }

    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < NA; k++)
            records[k] = A[k];
        #pragma unroll
        for (int a = 0; a < N; a++)
            records[NA+a] = s[a];
    }
}


template<int N>
__global__ void __launch_bounds__(32 * MAX_WARPS)
poly_fit_kernel(float *intensity, const uint *rfi_mask, const float *records,
                long nrows, long nchunk, long r, int n, float inv_n)
{
    constexpr int NA = tri(N,0);

    // Warp-uniform, as in poly_gate_kernel.
    const long row = long(blockIdx.x) * blockDim.y + threadIdx.y;
    if (row >= nrows)
        return;

    const int lane = threadIdx.x;

    // The row of the mask. The intensity has shape (nbeams*nfreq, nchunk, n), and the mask has
    // shape (nbeams*nfreq_rfi, nchunk, n/32). Since nfreq = r*nfreq_rfi, dividing the combined
    // (beam, channel) index by r gives the combined (beam, mask channel) index.
    const long bf = row / nchunk;
    const long mask_row = (bf / r) * nchunk + (row - bf*nchunk);

    // Apply per-warp (= per-row) pointer offsets.
    //   before: shapes (nrows, n), (nrows/r, n/32) and (nrows/r, factor_record_size(N)), contiguous
    //   after: shapes (n,), (n/32,) and (factor_record_size(N),), contiguous
    intensity += row * long(n);
    rfi_mask += mask_row * long(n >> 5);
    records += mask_row * long(factor_record_size(N));

    if (records[NA+N] == 0.0f)
        return;

    // ---- Accumulate v. At the end, every lane has the total.

    float v[N];
    #pragma unroll
    for (int a = 0; a < N; a++)
        v[a] = 0.0f;

    for (int t0 = 2*lane; t0 < n; t0 += 64) {
        const uint good = rfi_mask_pair(rfi_mask, t0);
        const float2 d2 = *reinterpret_cast<const float2 *> (intensity + t0);

        #pragma unroll
        for (int u = 0; u < 2; u++) {
            const float z = float(2*(t0+u) + 1 - n) * inv_n;
            float P[N];
            legendre_eval<N> (z, P);

            // A select, not a multiply, since a masked sample can be NaN.
            const float d = ((good >> u) & 1U) ? (u ? d2.y : d2.x) : 0.0f;

            #pragma unroll
            for (int a = 0; a < N; a++)
                v[a] += d * P[a];
        }
    }

    #pragma unroll
    for (int a = 0; a < N; a++)
        v[a] = warp_sum(v[a]);

    // ---- Solve L y = s*v (forward), then L^T y = y (backward, in place), then c = s*y. All
    // lanes do the same computation, and 'records' is a broadcast load.

    float L[NA], s[N], y[N];
    #pragma unroll
    for (int k = 0; k < NA; k++)
        L[k] = records[k];
    #pragma unroll
    for (int a = 0; a < N; a++)
        s[a] = records[NA+a];

    #pragma unroll
    for (int a = 0; a < N; a++) {
        float x = s[a] * v[a];
        #pragma unroll
        for (int k = 0; k < a; k++)
            x -= L[tri(a,k)] * y[k];
        y[a] = x * L[tri(a,a)];
    }
    #pragma unroll
    for (int a = N-1; a >= 0; a--) {
        float x = y[a];
        #pragma unroll
        for (int k = a+1; k < N; k++)
            x -= L[tri(k,a)] * y[k];
        y[a] = x * L[tri(a,a)];
    }
    #pragma unroll
    for (int a = 0; a < N; a++)
        y[a] *= s[a];

    // ---- Subtract, at every sample. The intensity is read again. It comes from the L2 cache, since
    // the warp has just read it.

    for (int t0 = 2*lane; t0 < n; t0 += 64) {
        float2 d2 = *reinterpret_cast<float2 *> (intensity + t0);
        float m[2];

        #pragma unroll
        for (int u = 0; u < 2; u++) {
            const float z = float(2*(t0+u) + 1 - n) * inv_n;
            float P[N];
            legendre_eval<N> (z, P);
            m[u] = 0.0f;
            #pragma unroll
            for (int a = 0; a < N; a++)
                m[u] += y[a] * P[a];
        }
        d2.x -= m[0];
        d2.y -= m[1];
        *reinterpret_cast<float2 *> (intensity + t0) = d2;
    }
}


// -------------------------------------------------------------------------------------------------


static long _checked_polydeg(long polydeg)
{
    if ((polydeg < 0) || (polydeg > MAX_N - 1)) {
        stringstream ss;
        ss << "GpuPolynomialDetrender: polydeg=" << polydeg << " is outside 0.." << (MAX_N - 1);
        throw runtime_error(ss.str());
    }
    return polydeg;
}


static double _checked_epsilon(double epsilon)
{
    if (!(epsilon > 0.0)) {
        stringstream ss;
        ss << "GpuPolynomialDetrender: epsilon=" << epsilon << " must be > 0";
        throw runtime_error(ss.str());
    }
    return epsilon;
}


static long _checked_nt_chunk(long nt_chunk)
{
    if ((nt_chunk <= 0) || (nt_chunk % 64 != 0)) {
        stringstream ss;
        ss << "GpuPolynomialDetrender: nt_chunk=" << nt_chunk << " must be a positive multiple of 64";
        throw runtime_error(ss.str());
    }
    return nt_chunk;
}


static long _checked_warps(long warps_per_block)
{
    if ((warps_per_block != 4) && (warps_per_block != 8) && (warps_per_block != 16)) {
        stringstream ss;
        ss << "GpuPolynomialDetrender: warps_per_block=" << warps_per_block
           << " is not supported (expected 4, 8 or 16)";
        throw runtime_error(ss.str());
    }
    return warps_per_block;
}


// Returns nt_unpadded, after checking the time geometry and nt_chunk: the base class
// (GpuTransform, which takes nt_unpadded) is initialized before 'nt_chunk' is.
static long _checked_nt_unpadded(long nt_unpadded, long nt_postpadding, long nt_chunk)
{
    const long nt_padded = GpuTransform::checked_nt_padded("GpuPolynomialDetrender", nt_unpadded, nt_postpadding);
    _checked_nt_chunk(nt_chunk);
    if (nt_padded % nt_chunk != 0) {
        stringstream ss;
        ss << "GpuPolynomialDetrender: nt_padded=" << nt_padded << " (nt_unpadded=" << nt_unpadded
           << ", nt_postpadding=" << nt_postpadding << ") must be a multiple of nt_chunk=" << nt_chunk;
        throw runtime_error(ss.str());
    }
    return nt_unpadded;
}


GpuPolynomialDetrender::GpuPolynomialDetrender(long nbeams_, long nfreq_, long nfreq_rfi_, long nt_unpadded_,
                                               long nt_postpadding_, long polydeg_, double epsilon_,
                                               long nt_chunk_, long warps_per_block_) :
    GpuTransform("GpuPolynomialDetrender", nbeams_, nfreq_, nfreq_rfi_,
                 _checked_nt_unpadded(nt_unpadded_, nt_postpadding_, nt_chunk_), nt_postpadding_,
                 /*scratch_nelts=*/0,       // set in the body: the layout needs the members below
                 /*pstate_nelts=*/0),
    polydeg(_checked_polydeg(polydeg_)),
    epsilon(_checked_epsilon(epsilon_)),
    nt_chunk(_checked_nt_chunk(nt_chunk_)),
    warps_per_block(_checked_warps(warps_per_block_))
{
    ScratchLayout lay;
    _carve_records(lay);
    scratch_nelts = lay.nelts();
}


// The per-launch workspace: one factor record per row of the mask (see poly_gate_kernel).
Array<float> GpuPolynomialDetrender::_carve_records(ScratchLayout &lay) const
{
    return lay.carve({nbeams, nfreq_rfi, nt_padded / nt_chunk, factor_record_size(int(polydeg) + 1)});
}


template<int N>
static void _launch(float *intensity, uint *rfi_mask, float *records, long nrows, long nchunk, long r,
                    long n, double epsilon, long W, cudaStream_t stream)
{
    const long nrows_rfi = nrows / r;
    const dim3 nthreads(32, int(W));
    const float inv_n = float(1.0 / double(n));

    poly_gate_kernel<N> <<< int((nrows_rfi + W - 1) / W), nthreads, 0, stream >>>
        (rfi_mask, records, nrows_rfi, int(n), inv_n, float(epsilon));
    CUDA_PEEK("poly_gate_kernel");

    poly_fit_kernel<N> <<< int((nrows + W - 1) / W), nthreads, 0, stream >>>
        (intensity, rfi_mask, records, nrows, nchunk, r, int(n), inv_n);
    CUDA_PEEK("poly_fit_kernel");
}


void GpuPolynomialDetrender::launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, Array<float> &bonsai_varest,
                                            Array<float> &pstate, Array<float> &scratch, long beam_id, long t0,
                                            cudaStream_t stream) const
{
    // The fit kernel loads and stores float2, so the base pointer must be 8-byte aligned. A
    // cudaMalloc'ed array always is; a contiguous view starting at an odd element offset
    // of a larger array is not, and would fault inside the kernel rather than here.
    xassert((reinterpret_cast<uintptr_t>(intensity.data) & 7) == 0);

    const long nchunk = nt_padded / nt_chunk;
    const long nrows = nbeams * nfreq * nchunk;
    xassert_lt((nrows + warps_per_block - 1) / warps_per_block, (1L << 31));

    const long r = nfreq / nfreq_rfi;

    ScratchLayout lay(scratch);
    Array<float> records = _carve_records(lay);
    xassert_eq(lay.nelts(), scratch_nelts);   // the constructor sized from this same function

    float *ip = intensity.data;
    uint *mp = rfi_mask.data;
    float *rp = records.data;
    const long n = nt_chunk;
    const long W = warps_per_block;

    switch (polydeg) {
        case 0: _launch<1> (ip, mp, rp, nrows, nchunk, r, n, epsilon, W, stream); break;
        case 1: _launch<2> (ip, mp, rp, nrows, nchunk, r, n, epsilon, W, stream); break;
        case 2: _launch<3> (ip, mp, rp, nrows, nchunk, r, n, epsilon, W, stream); break;
        case 3: _launch<4> (ip, mp, rp, nrows, nchunk, r, n, epsilon, W, stream); break;
        case 4: _launch<5> (ip, mp, rp, nrows, nchunk, r, n, epsilon, W, stream); break;
        case 5: _launch<6> (ip, mp, rp, nrows, nchunk, r, n, epsilon, W, stream); break;
        case 6: _launch<7> (ip, mp, rp, nrows, nchunk, r, n, epsilon, W, stream); break;
        case 7: _launch<8> (ip, mp, rp, nrows, nchunk, r, n, epsilon, W, stream); break;
        case 8: _launch<9> (ip, mp, rp, nrows, nchunk, r, n, epsilon, W, stream); break;
        default:
            throw logic_error("GpuPolynomialDetrender::launch_checked(): polydeg out of range (constructor should have caught this)");
    }
}


// -------------------------------------------------------------------------------------------------


void GpuPolynomialDetrender::time_selected()
{
    // The production configuration (polydeg 4, epsilon 0.01, nt_chunk 1024) at the two
    // channel counts the old chain runs it at: the 16x-downsampled sub-pipelines and the
    // full band. The mask has 1024 channels in both. 8 beams and one chunk per launch, as the
    // other chimefrb timing functions use.
    struct TimingConfig { long nfreq; const char *what; };
    const vector<TimingConfig> configs = {
        { 1024,  "sub-pipeline instances (16x downsampled)" },
        { 16384, "top-level instance (full resolution)" },
    };
    const long M = 8, T = 1024, nt_chunk = 1024, polydeg = 4, nfreq_rfi = 1024;
    const double epsilon = 0.01;
    const vector<long> warp_counts = { 4, 8, 16 };
    const int niter = 20;

    // Every sample is good, so the gate never fails. This is the slowest case: the fit kernel
    // returns early on a row that fails. One mask serves every launch, since it does not change.
    Array<uint> rfi_mask({M, nfreq_rfi, T/32}, af_gpu);
    CUDA_CALL(cudaMemset(rfi_mask.data, 0xff, 4 * rfi_mask.size));

    for (const TimingConfig &c: configs) {
        Array<float> intensity({M, c.nfreq, T}, af_gpu);
        {
            Array<float> hi({M, c.nfreq, T}, af_uhost);
            hi.randomize();
            intensity.fill(hi);
        }

        // Global memory traffic of an ideal implementation: read and write the intensity. The
        // mask is at least 32 times smaller.
        const double nbytes = 8.0 * double(M) * double(c.nfreq) * double(T);

        cout << "\nGpuPolynomialDetrender::time_selected()\n"
             << "    polydeg = " << polydeg << ", epsilon = " << epsilon << ", nt_chunk = " << nt_chunk
             << ":  " << c.what << "\n"
             << "    (M, nfreq, nfreq_rfi, T) = (" << M << ", " << c.nfreq << ", " << nfreq_rfi << ", " << T << ")"
             << ", global memory traffic per launch = " << (nbytes / 1.0e9) << " GB"
             << (c.nfreq * M * T * 4 < 96L*1024*1024 ? "  (fits in the L40S's 96 MB L2; the bandwidth below is optimistic)" : "")
             << endl;

        for (long W: warp_counts) {
            GpuPolynomialDetrender det(M, c.nfreq, nfreq_rfi, T, /*nt_postpadding=*/0, polydeg, epsilon,
                                       nt_chunk, W);
            Array<float> scratch({det.scratch_nelts}, af_gpu | af_zero);
            Array<float> bonsai_varest;    // empty: uses_variance_estimates is false
            Array<float> pstate;     // empty: pstate_nelts == 0

            KernelTimer kt(niter, 1);
            double dt = 0.0;
            while (kt.next()) {
                det.launch(intensity, rfi_mask, bonsai_varest, pstate, scratch, /*beam_id=*/-1, /*t0=*/-1, kt.stream);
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
