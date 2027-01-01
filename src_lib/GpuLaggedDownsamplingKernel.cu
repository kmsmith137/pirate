#include "../include/pirate/LaggedDownsamplingKernel.hpp"
#include "../include/pirate/BumpAllocator.hpp"
#include "../include/pirate/DedispersionBuffer.hpp"
#include "../include/pirate/constants.hpp"
#include "../include/pirate/inlines.hpp"   // pow2(), simd32_type
#include "../include/pirate/utils.hpp"     // check_gpu_array()

#include <sstream>
#include <iostream>
#include <ksgpu/cuda_utils.hpp>          // CUDA_CALL()
#include <ksgpu/device_fp16.hpp>         // f16_align()
#include <ksgpu/rand_utils.hpp>          // rand_int()
#include <ksgpu/test_utils.hpp>          // assert_arrays_equal()
#include <ksgpu/string_utils.hpp>        // nbytes_to_str()
#include <ksgpu/KernelTimer.hpp>


using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif


// NOTE!! The cuda kernels use a parameter "D" which is equal to (npri-1),
// where npri = DedispersionConfig::num_primary_trees(). Therefore, we
// shift by (-1) when crossing the "C++/cuda boundary"!
//
// FIXME use "wide" loads/stores (including when loading/restoring state?)

// LaggedDownsampler
//
// -------
//  Input
// -------
//
// Input array can be viewed either as:
//   - a 4-d array with shape (B, A, 2^r, ntime)     [ more convenient in gpu kernel ]
//   - a 3-d array with shape (B, A 2^r, ntime)      [ reflects high-level launch() interface ]
//
// The index 0 <= b < B is intended to represent a beam, and the index 0 <= a < A represents
// the index of a rank-r tree in a higher-rank ambient tree.
//
// We assume that all input array strides are contiguous, except the beam index, whose stride
// 'bstride_in' is a kernel argument. (Could generalize this assumption by introducing more strides.)
//
// We'll map this onto a 3-d grid of threadblocks:
//   gridDim.z = B    (number of beams)
//   gridDim.y = A_B  (see below)
//   gridDim.x = M_B  (see below)
//
// Each threadblock is a 3-d array of threads:
//    blockDim.z = A_W  (see below)
//    blockDim.y = M_W  (see below)
//    blockDim.x = 32
//
// Each warp processes four rows of the input tree, and writes two rows of the output tree.
// We define M = 2^(r-2). Thus, each "small" tree corresponds to M warps, and each "large"
// (ambient) tree corresponds to A*M warps. This factor of A*M can be factored arbitrarily
// between warps in a threadblock, and threadblocks in a kernel:
//
//   A = A_B * A_W     M = M_B * M_W
//
// In particular, the per-warp indices 0 <= i < M and 0 <= a < A are computed as follows:
//
//   int i = threadIdx.y + blockIdx.x * blockDim.y;   // 0 <= i < M
//   int a = threadIdx.z + blockIdx.y * blockDim.z;   // 0 <= a < A
//
// Input rows on one warp: (2i), (2i+1), (2^r-2i-2), (2^r-2i-1)   [ + a*(4*M) ]
// Output rows on one warp: i, (2^(r-1)-i-1)                      [ + a*(2*M) ]
//
// Note: we do not pass the rank r, or values of A,B as kernel arguments, since the kernel
// can infer these from grid/block dims.
//
// --------
//  Output
// --------
//
// For each beam 0 <= b < B, the output consists of D 3-d arrays, labelled by d=1,...,D:
//
//   d=1   output shape (A, 2^(r-1), ntime/2)
//   d=2   output shape (A, 2^(r-1), ntime/4)
//     ...
//   d=D   output shape (A, 2^(r-1), ntime/2^D)
//
// We assume that for each beam 0 <= b < B, the above arrays are contiguous, and the
// arrays are 'adjacent', in the sense that the base index of the d-th output array is:
//
//   sum_{1<=e<d} A 2^(r-1) ntime/2^e
//        = A 2^(r-1) ntime (1 - 1/2^(d-1))
//
// However, the beam index 0 <= b < B has stride 'bstride_out' (a kernel argument).
// Thus, the output array can be viewed as a 2-d array:
//
//    out[B][L]   where L = A 2^(r-1) ntime (1 - 1/2^d), with stride (bstride_out, 1)
//
// although this obscures the structure of the per-beam data (a length-D list of 3-d
// arrays of different shapes).
//
// ------------------------------------
//  Shared memory and persistent state
// ------------------------------------
//
// If T=float32, then unpadded ring buffers have length (i) and (2^(r-1)-i-1).
// Total length S = 2^(r-1) - 1.
//
// If T=__half2, then ring buffers have length div2(i) and div2(2^(r-1)-i-1), where div2(n) = (n >> 1).
// Total length S = 2^(r-2) - 1.
//
// Therefore, we define:
//   S = 2^(r-1) - 1    if T = float32
//     = 2^(r-2) - 1    if T = __half2
//
// Then shared memory ring buffer is an array of shape (D,W,S), where W is warps/threadblock:
//
//   W = blockDim.y * blockDim.z
//
// For convenience when saving/restoring state, we append in shared memory the 'pstate' (ring buffer
// register state), with shape (W,2*D). Thus, the total shared memory footprint is:
//
//    shared memory nbytes SB = align_up(W * D * (S+2) * 4, 128)
//
// This persistent state gets saved/restored in global memory:
//
//    global memory nbytes GB = B * A * W2 * SB
//
// ------------------
//  Kernel interface
// ------------------
//
// The __global__ kernel has the following syntax (where T=float or T=__half2):
//
//   template<typename T, int D>
//   lagged_downsample(const T *in, T *out, int ntime, long ntime_cumulative,
//                     long bstride_in, long bstride_out, T *persistent_state);
//
// The 'ntime_cumulative' argument is the total number of time samples processed
// by previous calls. (This is convenient when saving/restoring shmem state.)


// -------------------------------------------------------------------------------------------------


// dtype_shift<T>(): returns (0 if float32, or 1 if __half2).
// Useful in a few places below.
template<typename T> __device__ int dtype_shift();
template<> __device__ int dtype_shift<float>() { return 0; }
template<> __device__ int dtype_shift<__half2>() { return 1; }

extern __shared__ float shmem_f[];
extern __shared__ __half2 shmem_h2[];

// shmem_base<T>(): returns a (T*) pointer to shared memory.
template<typename T> __device__ T *shmem_base();
template<> __device__ float *shmem_base<float> () { return shmem_f; }
template<> __device__ __half2 *shmem_base<__half2> () { return shmem_h2; }

// zero<T>(): returns zero
template<typename T> __device__ T zero();
template<> __device__ float zero<float>() { return 0.0f; }
template<> __device__ __half2 zero<__half2>() { return __float2half2_rn(0.0f); }

// one_half<T>: returns 0.5
template<typename T> __device__ T one_over_sqrt2();
template<> __device__ float one_over_sqrt2<float>() { return 0.707106781f; }
template<> __device__ __half2 one_over_sqrt2<__half2>() { return __float2half2_rn(0.7071067811f); }

// For debugging
template<typename T> struct is_float { static constexpr bool value = false; };
template<> struct is_float<float> { static constexpr bool value = true; };
__device__ inline float hlo(__half2 x) { return __low2float(x); }
__device__ inline float hhi(__half2 x) { return __high2float(x); }


// -------------------------------------------------------------------------------------------------


// 'rb' is the base address of the shared memory ring buffer (same on all threads).
// The 'rpos' argument keeps track of the ring buffer location (only used if lag > 32).

template<typename T>
__device__ T shmem_rb_cycle(T x, T *rb, int lag, int &rpos)
{
    static_assert(sizeof(T) == 4);
    
    if (lag > 32) {
        
        // Case 1: lag > 32.
        // In this case, rpos = (nreg_cumulative + laneId) % lag.
        // Here, nreg_cumulative is the number of registers processed so far:
        //   nreg_cumulative = ntime_cumulative      for float32
        //   nreg_cumulative = ntime_cumulative/2    for float16
        
        T y = rb[rpos];
        rb[rpos] = x;
        rpos += 32;
        rpos = (rpos < lag) ? rpos : (rpos - lag);
        return y;
    }

    // Case 2: 0 <= lag < 32.
    // In this case, 'rpos' is not used.

    int laneId = threadIdx.x;
    T y = __shfl_sync(0xffffffff, x, laneId + 32 - lag);

    // Warp divergence!
    if (laneId < lag) {
        T z = y;
        y = rb[laneId];
        rb[laneId] = z;
    }

    __syncwarp();
    return y;
}


template<typename T>
__device__ int init_rpos(int lag, long ntime_cumulative)
{
    // init_rpos<T>: Used to initialize 'rpos' argument to shmem_rb_cycle().
    // As explained above, we return rpos = (nreg_cumulative + laneId) % lag.
    // Here, nreg_cumulative is the number of registers processed so far:
    //   nreg_cumulative = ntime_cumulative      for T=float.
    //   nreg_cumulative = ntime_cumulative/2    for T=__half2.

    int laneId = threadIdx.x;
    long nreg_cumulative = ntime_cumulative >> (dtype_shift<T>()+1);  // FIXME explain (+1) here
    return (nreg_cumulative + laneId) % lag;
}


// -------------------------------------------------------------------------------------------------


// wparams: per-warp parameters which apply to all downsampling levels 1 <= d <= D.

template<typename T>
struct wparams
{
    // "Extended" row indices (iext, jext) and number of extended rows (nrext) in output array.
    //  We use the term "extended" to refer to a row index 0 <= i < (2*A*M).
    //  A "non-extended" index is a row index 0 <= i < (2*M).
    //
    //  Reminder: each output tree can be viewed as a 3-d array with shape (A, 2*M, ntime/2^d),
    //  or a 2-d array with shape (2*A*M, ntime/2^d).
    
    int iext;
    int jext;
    int nrext;

    // Ring buffer lags (in 32-bit registers)
    int lag0;
    int lag1;
    
    __device__ wparams(int D)
    {
        const int A = blockDim.z * gridDim.y;
        const int M = blockDim.y * gridDim.x;  // 2^(r-2)
        const int nr = 2*M;                    // 2^(r-1)

        // (i,j) are non-extended row indices.
        const int a = threadIdx.z + blockIdx.y * blockDim.z;   // 0 <= a < A
        const int i = threadIdx.y + blockIdx.x * blockDim.y;   // 0 <= i < M
        const int j = nr - i - 1;                              // M <= j < 2*M

        iext = a*nr + i;
        jext = a*nr + j;
        nrext = A*nr;
        
        lag0 = (j >> dtype_shift<T>());  // note j here
        lag1 = (i >> dtype_shift<T>());  // note i here
    }
};


// -------------------------------------------------------------------------------------------------


__device__ float ld_downsample(float rsqrt2, float x, float y)
{
    return rsqrt2 * (x + y);
}

// Input: x=[z0 z1] and y=[z2 z3].
// Output: [ (z0+z1) (z2+z3) ] / sqrt(2)
__device__ half2 ld_downsample(__half2 rsqrt2, __half2 x, __half2 y)
{
    __half2 t = __lows2half2(x, y);  // [ z0 z2 ]
    __half2 u = __highs2half2(x, y); // [ z1 z3 ]
    return rsqrt2 * (t + u);         // [ (z0+z1) (z2+z3) ] / sqrt(2)
}


// Helper for ld_lag_pair(), ld_lag2().
// Cycles 'rs' by one lane.
template<typename T>
__device__ T lag_register(T x, T &rs)
{
    const int laneId = threadIdx.x;
    const bool tail_flag = (laneId == 31);

    T t = tail_flag ? rs : x;
    t = __shfl_sync(0xffffffff, t, laneId + 31);
    rs = tail_flag ? x : rs;
    rs = __shfl_sync(0xffffffff, rs, laneId + 31);
    return t;
}


// Lags both 'x' and 'y' by one element (float32).
// Cycles 'rs' by two lanes.
__device__ void ld_lag_pair(float &x, float &y, float &rs)
{
    x = lag_register(x, rs);
    y = lag_register(y, rs);
}


// Lags both 'x' and 'y' by one element (float16, i.e. half of a __half2).
// Cycles 'rs' by one lane.
__device__ void ld_lag_pair(__half2 &x, __half2 &y, __half2 &rs)
{
    __half2 t = __highs2half2(x, y);  // (x[1], y[1])
    t = lag_register(t, rs);          // (x[-1], y[-1])

    x = __lows2half2(t, x);      // (x[-1], x[0])
    y = ksgpu::f16_align(t, y);  // (y[-1], y[0])
}


// This oddball function lags either 'x' or 'y' by one element (float16, i.e. half
// of a __half2), depending on whether yflag is false or true. Cycles 'rs' by one lane.
__device__ void ld_lag_switch(__half2 &x, __half2 &y, __half2 &rs, bool yflag)
{
    __half2 t = yflag ? y : x;
    __half2 u = lag_register(t, rs);  // t[-2] t[-1]
    u = ksgpu::f16_align(u, t);       // t[-1] t[0]
    x = yflag ? x : u;
    y = yflag ? u : y;
}

// In the float32 case, ld_lag_switch() is still defined, but is a no-op.
__device__ void ld_lag_switch(float &x, float &y, float &rs, bool yflag)
{
    return;
}


// ld_transpose()
//
// Input: a 64-element vector, with register assignment
//   x = [ v0 v1 ... v31 ]    (list notation is indexed by laneId)
//   y = [ v32 v33 ... v63 ]
//
// Output: regsister assignment
//   x = [ v0 v2 v4 ... v62 ]
//   y = [ v1 v3 v5 ... v63 ]

template<typename T>
__device__ void ld_transpose(T &x, T &y)
{
    int laneId = threadIdx.x;
    
    // r <-> i5
    // t4 t3 t2 t1 t0 <-> i4 i3 i2 i1 i0

    // Swap registers on threads where i0=1.
    bool i0 = laneId & 0x1;
    T t = (i0 ? y : x);
    T u = (i0 ? x : y);
    
    // r <-> (i5 + i0)
    // t4 t3 t2 t1 t0 <-> i4 i3 i2 i1 i0

    // lane = [ 0 2 4 ... 30 1 3 ... 31 ]
    int lane = (laneId << 1) | (laneId >> 4);
    t = __shfl_sync(0xffffffff, t, lane);
    u = __shfl_sync(0xffffffff, u, lane ^ 0x1);

    // r <-> (i5 + i0)
    // t4 t3 t2 t1 t0 <-> i5 i4 i3 i2 i1

    // Swap registers on threads where i5=1.
    bool i5 = laneId & 0x10;
    x = i5 ? u : t;
    y = i5 ? t : u;

    // r <-> i0
    // t4 t3 t2 t1 t0 <-> i5 i4 i3 i2 i1
}


// -------------------------------------------------------------------------------------------------


template<typename T, int D>
struct ld_half_kernel;


// ld_kernel<T,D>
//   T = either float or __half2
//   D = number of downsampling levels.
//
// The main function here is process(), which processes a shape (2,2,2) logical
// array x_{ijk} on each thread:
//
//   i = output row
//   j = input row within output row
//   k = time
//
// and writes two elements (per thread) to the output tree with d=1.
// The process() function recursively calls lower-D kernels, which writes at
// slower cadence.
//
// If RestoreRs==true, then 'rs' is fully cycled (by 32 registers).
// If RestoreRs==false, then 'rs' is cycled by (2*D) registers.

template<typename T, int D, bool RestoreRs>
struct ld_kernel
{
    static_assert(D >= 1);
    static_assert(D <= 16);  // required by register-cycling logic
    static_assert(sizeof(T) == 4);

    // Recursive kernels which run at slower cadence (more downsampling)
    ld_half_kernel<T,D-1> next_kernel;
    
    // Ring buffer positions
    int rpos0;
    int rpos1;


    __device__ ld_kernel(const wparams<T> &wp, long ntime_cumulative)
        : next_kernel(wp, ntime_cumulative >> 1)   // Note right-shift by 1 here!
    {
        // FIXME uses more %-operators than necessary.
        // Seems very unlikely to be a bottleneck!
        this->rpos0 = init_rpos<T> (wp.lag0, ntime_cumulative);
        this->rpos1 = init_rpos<T> (wp.lag1, ntime_cumulative);
    }
    
        
    // x_{ijk} arguments are a shape (2,2,2) logical array
    //  i = output row
    //  j = input row within output row
    //  k = time
    //
    // The 'counter' argument starts at zero, and is incremented every time
    // process() is called.
    //
    // The 'nreg_out' argument is the number of registers needed to store
    // one row of the output array:
    //   nreg_out = ntime_in/2 = ntime_out     if T=float32
    //   nreg_out = ntime_in/4 = ntime_out/2   if T=__half2
    //
    // If RestoreRs==true, then 'rs' is fully cycled (by 32 registers).
    // If RestoreRs==false, then 'rs' is cycled by (2*D) registers.

    __device__ void process(const wparams<T> &wp, T *out, long nreg_out, int counter, T &rs, T rsqrt2,
                            T x000, T x001, T x010, T x011, T x100, T x101, T x110, T x111)
    {
        const int laneId = threadIdx.x;
        const int W = blockDim.y * blockDim.z;
        const int w = threadIdx.y + threadIdx.z * blockDim.y;
        
        // Downsample in time.
        // Get shape (2,2) register array
        //   i = output row
        //   j = input row within output row
        
        T x00 = ld_downsample(rsqrt2, x000, x001);
        T x01 = ld_downsample(rsqrt2, x010, x011);
        T x10 = ld_downsample(rsqrt2, x100, x101);
        T x11 = ld_downsample(rsqrt2, x110, x111);

        // Apply one-sample lag to x00 and x01.
        // Cycles 'rs' by either 1 or 2 lanes, depending on whether float16 or float32.

        T x00u = x00;  // save "un-lagged" x00, for use in next_kernel.process() below
        T x10u = x10;  // save "un-lagged" x10, for use in next_kernel.process() below
        ld_lag_pair(x00, x10, rs);

        // Downsample in frequency.
        // Get 1-d register array, indexed by output frequency.
        
        T x0 = rsqrt2 * (x00 + x01);
        T x1 = rsqrt2 * (x10 + x11);

        // If float16, need to apply one-sample lag to either x0 or x1
        // (depending on whether j or i is odd).
        //
        // Cycles 'rs' by either 1 or 0 lanes, depending on whether float16 or float32.
        // Note that 'rs' have been cycled by 2 lanes so far, in both float16/float32 cases.
        
        bool flag = (wp.iext & 1);  // if iext is odd, then lag x1, else lag x0
        ld_lag_switch(x0, x1, rs, flag);

        // Go through shared memory ring buffer.
        // Reminder: shared memory ring buffer is an array of shape (D,W,S).

        int S = wp.lag0 + wp.lag1;
        T *rb0 = shmem_base<T>() + ((D-1)*W + w) * S;  // length wp.lag0
        T *rb1 = rb0 + wp.lag0;                        // length wp.lag1
        
        x0 = shmem_rb_cycle(x0, rb0, wp.lag0, rpos0);
        x1 = shmem_rb_cycle(x1, rb1, wp.lag1, rpos1);
        
        // Write output.
        // Output array has shape (wp.nrext, nreg_out)

        out[wp.iext * nreg_out + 32*counter + laneId] = x0;
        out[wp.jext * nreg_out + 32*counter + laneId] = x1;

        int nreg2 = nreg_out >> 1;
        T *out2 = out + (wp.nrext * nreg_out);
        next_kernel.process(wp, out2, nreg2, counter, rs, rsqrt2, x00u, x01, x10u, x11);

        if constexpr (RestoreRs)
            rs = __shfl_sync(0xffffffff, rs, laneId + 2*D);
    }
};


// ld_half_kernel<T,D>: "half-speed" version of ld_kernel<T,D>.
//
// The process() function receives a shape (2,2) logical array x_{ij} on each thread:
//   i = output row
//   j = input row within output row

template<typename T, int D>
struct ld_half_kernel
{
    static_assert(D >= 1);

    T y00, y01, y10, y11;
    ld_kernel<T,D,false> base_kernel;  // RestoreRs=false

    __device__ ld_half_kernel(const wparams<T> &wp, long ntime_cumulative)
        : base_kernel(wp, ntime_cumulative)
    { }

    // x_{ij} arguments are a shape (2,2) logical array
    //   i = output row
    //   j = input row within output row
    //
    // The 'counter' argument starts at zero, and is incremented every time
    // process() is called.
    //
    // Cycles 'rs' by (2*D) registers.

    __device__ void process(const wparams<T> &wp, T *out, long nreg_out, int counter, T &rs, T rsqrt2, T x00, T x01, T x10, T x11)
    {
        if (counter & 1) {
            ld_transpose(y00, x00);
            ld_transpose(y01, x01);
            ld_transpose(y10, x10);
            ld_transpose(y11, x11);

            int counter2 = counter >> 1;
            base_kernel.process(wp, out, nreg_out, counter2, rs, rsqrt2, y00, x00, y01, x01, y10, x10, y11, x11);
        }
        else {
            y00 = x00;
            y01 = x01;
            y10 = x10;
            y11 = x11;
            rs = __shfl_sync(0xffffffff, rs, threadIdx.x + 32 - 2*D);
        }
    }
};


template<typename T>
struct ld_half_kernel<T,0>
{
    __device__ ld_half_kernel(const wparams<T> &wp, long ntime_cumulative) { }
    __device__ void process(const wparams<T> &wp, T *out, long nreg_out, int counter, T &rs, T rsqrt2, T x00, T x01, T x10, T x11) { }
};


// -------------------------------------------------------------------------------------------------


// Helper for restore_state() and save_state().
template<typename T, int D>
struct state_params
{
    int threadId;
    int nthreads;
    int shmem_nelts;  // total shared memory size per threadblock (in 32-bit registers)
    int rs_idx;       // shared memory index of 'rs' on this thread
    bool rs_flag;     // is 'rs' valid on this thread?

    // The __global__ kernel gets an argument (T *persistent_state).
    // This per-threadblock offset (in 4-bit elements) gets applied to the pointer.
    // Note that the offset depends on blockIdx.*, but not threadIdx.*
    long persistent_state_block_offset;
    
    __device__ state_params(const wparams<T> &wp)
    {
        const int W = blockDim.y * blockDim.z;
        const int w = threadIdx.y + threadIdx.z * blockDim.y;
        const int S = wp.lag0 + wp.lag1;
        const int ri = (int)threadIdx.x + (2*D-32);
        
        threadId = threadIdx.x + 32 * (threadIdx.y + threadIdx.z * blockDim.y);
        nthreads = blockDim.x * blockDim.y * blockDim.z;
        rs_idx = (W*D*S) + (2*D*w) + ri;
        rs_flag = (ri >= 0);
        
        shmem_nelts = D * W * (S+2);
        shmem_nelts = (shmem_nelts + 31) & ~0x1f;  // round up to multiple of 32

        int block_id = blockIdx.z;
        block_id = (block_id * gridDim.y) + blockIdx.y;
        block_id = (block_id * gridDim.x) + blockIdx.x;

        persistent_state_block_offset = long(block_id) * long(shmem_nelts);
    }
};


template<typename T, int D>
__device__ T restore_state(const wparams<T> &wp, const T *persistent_state)
{
    T *shmem = shmem_base<T> ();
    state_params<T,D> sp(wp);

    // FIXME avoid duplicating in {restore,save}_state().
    persistent_state += sp.persistent_state_block_offset;
    
    for (int s = sp.threadId; s < sp.shmem_nelts; s += sp.nthreads)
        shmem[s] = persistent_state[s];

    __syncthreads();

    // Warp divergence
    T rs = sp.rs_flag ? shmem[sp.rs_idx] : zero<T>();
    __syncwarp();
    
    return rs;
}


template<typename T, int D>
__device__ void save_state(const wparams<T> &wp, T *persistent_state, T rs)
{
    T *shmem = shmem_base<T> ();
    state_params<T,D> sp(wp);

    // Warp divergence
    if (sp.rs_flag)
        shmem[sp.rs_idx] = rs;

    __syncthreads();
    
    // FIXME avoid duplicating in {restore,save}_state().
    persistent_state += sp.persistent_state_block_offset;
    
    for (int s = sp.threadId; s < sp.shmem_nelts; s += sp.nthreads)
        persistent_state[s] = shmem[s];
}


template<typename T, int D>
__global__ void __launch_bounds__(512, 2)  // FIXME rethink launch_bounds
lagged_downsample(const T *in, T *out, int ntime, long ntime_cumulative, long bstride_in, long bstride_out, T *persistent_state)
{
    static_assert(D >= 1);
    static_assert(sizeof(T) == 4);
    
    const wparams<T> wp(D);
    T rs = restore_state<T,D> (wp, persistent_state);
    T rsqrt2 = one_over_sqrt2<T> ();

    ld_kernel<T,D,true> kernel(wp, ntime_cumulative);  // last template argument is RestoreRs=true

    // Apply beam offsets (blockIdx.z = beam id)
    in += ((blockIdx.z * bstride_in) >> dtype_shift<T>()) + threadIdx.x;  // Also include laneId in 'in'
    out += (blockIdx.z * bstride_out) >> dtype_shift<T>();                // Don't include laneId in 'out'

    // 32-bit offsets in input array
    const int row_off = ntime >> dtype_shift<T>();
    const int i_off = (2*wp.iext) * row_off;
    const int j_off = (2*wp.jext) * row_off;

    const int nreg_out = row_off >> 1;   // 32-bit offset in output array
    int counter = 0;

    // Note row_off here (not ntime)
    for (int i = 0; i < row_off; i += 64) {
        // FIXME use wide loads/stores here
        T x000 = in[i_off];                 // (2*i, 0)
        T x001 = in[i_off + 32];            // (2*i, 32)
        T x010 = in[i_off + row_off];       // (2*i+1, 0)
        T x011 = in[i_off + row_off + 32];  // (2*i+1, 32)
        T x100 = in[j_off];                 // (2*j, 0)
        T x101 = in[j_off + 32];            // (2*j, 32)
        T x110 = in[j_off + row_off];       // (2*j+1, 0)
        T x111 = in[j_off + row_off + 32];  // (2*j+1, 32)

        ld_transpose(x000, x001);
        ld_transpose(x010, x011);
        ld_transpose(x100, x101);
        ld_transpose(x110, x111);
        
        kernel.process(wp, out, nreg_out, counter, rs, rsqrt2,
                       x000, x001, x010, x011, x100, x101, x110, x111);
        
        in += 64;
        counter++;
    }

    save_state<T,D> (wp, persistent_state, rs);
}


// -------------------------------------------------------------------------------------------------


GpuLaggedDownsamplingKernel::GpuLaggedDownsamplingKernel(const LaggedDownsamplingKernelParams &params_) :
    params(params_)
{
    params.validate();
    
    this->nbatches = xdiv(params.total_beams, params.beams_per_batch);
    
    if (params.num_primary_trees <= 1)
        return;
    
    int D = params.num_primary_trees - 1;
    int M = pow2(params.output_dd_rank - 1);
    int A = pow2(params.input_toplevel_rank - params.output_dd_rank - 1);
    int ST = xdiv(params.dtype.nbits, 8);  // sizeof(T)
    int S = xdiv(M*ST,2) - 1;
    int shmem_nbytes_per_warp = D * (S+2) * 4;

    xassert_divisible(params.ntime, pow2(D) * xdiv(constants::bytes_per_gpu_cache_line, ST));
    
    // Target warps per threadblock.
    int W_target = constants::cuda_max_dynamic_shmem_bytes / shmem_nbytes_per_warp;
    W_target = round_down_to_power_of_two(W_target);
    W_target = min(W_target, 8);

    // Each "large" tree corresponds to A*M warps. This factor of A*M can be factored
    // arbitrarily between warps in a threadblock, and threadblocks in a kernel:
    //
    //   A = A_B * A_W     M = M_B * M_W
    // 
    // FIXME call ksgpu::assign_kernel_dims() instead?

    this->M_W = min(M, W_target);
    this->A_W = min(A, (int)xdiv(W_target, M_W));
    this->M_B = xdiv(M, M_W);
    this->A_B = xdiv(A, A_W);

    // Actual warps per threadblock.
    int W = M_W * A_W;  // actual warps per threadblock
    int B = M_B * A_B;  // threadblocks per beam
    xassert(W <= 32);

    this->shmem_nbytes_per_threadblock = align_up(W * shmem_nbytes_per_warp, constants::bytes_per_gpu_cache_line);
    this->state_nelts_per_beam = B * xdiv(shmem_nbytes_per_threadblock, ST);

    long gmem_bw = 0;
    for (int ipri = 0; ipri < params.num_primary_trees; ipri++) {
        int r = params.input_toplevel_rank - (ipri ? 1 : 0);
        long nt_ds = xdiv(params.ntime, pow2(ipri));
        gmem_bw += params.beams_per_batch * pow2(r) * nt_ds * ST;
    }

    resource_tracker.add_kernel("lds", gmem_bw);

    long pstate_nbytes_per_beam = state_nelts_per_beam * ST;
    resource_tracker.add_gmem_bw("lds_pstate", 2 * params.beams_per_batch * pstate_nbytes_per_beam);
    resource_tracker.add_gmem_footprint("lds_pstate", params.total_beams * pstate_nbytes_per_beam, true);
}


void GpuLaggedDownsamplingKernel::allocate(BumpAllocator &allocator)
{
    if (is_allocated)
        throw runtime_error("GpuLaggedDownsamplingKernel: double call to allocate()");

    if (!(allocator.aflags & af_gpu))
        throw runtime_error("GpuLaggedDownsamplingKernel::allocate(): allocator.aflags must contain af_gpu");
    if (!(allocator.aflags & af_zero))
        throw runtime_error("GpuLaggedDownsamplingKernel::allocate(): allocator.aflags must contain af_zero");

    long nbytes_before = allocator.get_nbytes_allocated();

    // Allocate persistent_state.
    std::initializer_list<long> shape = { params.total_beams, state_nelts_per_beam };
    this->persistent_state = allocator.allocate_array<void>(params.dtype, shape);

    long nbytes_allocated = allocator.get_nbytes_allocated() - nbytes_before;
    // cout << "GpuLaggedDownsamplingKernel: " << nbytes_allocated << " bytes allocated" << endl;
    xassert_eq(nbytes_allocated, resource_tracker.get_gmem_footprint());

    this->is_allocated = true;
}


// -------------------------------------------------------------------------------------------------


// (in, out, ntime_in, ntime_cumul, bstride_in, bstride_out, persistent_state)
template<typename T32>
using cuda_kernel_t = void (*)(const T32 *, T32 *, int, long, long, long, T32 *);

template<typename T32, int Dmax>
static cuda_kernel_t<T32> get_kernel(int D)
{
    if constexpr (Dmax == 0)
        throw runtime_error("GpuLaggedDownsamplingKernel: precompiled kernel not found");
    else
        return (D == Dmax) ? lagged_downsample<T32,Dmax> : get_kernel<T32,Dmax-1> (D);
}


template<typename T>
struct DownsamplingKernelImpl : public GpuLaggedDownsamplingKernel
{
    DownsamplingKernelImpl(const LaggedDownsamplingKernelParams &params);
    
    virtual void launch(DedispersionBuffer &buf, long ichunk, long ibatch, cudaStream_t stream) override;

    using T32 = typename simd32_type<T>::type;    
    cuda_kernel_t<T32> kernel = nullptr;
};


template<typename T>
DownsamplingKernelImpl<T>::DownsamplingKernelImpl(const LaggedDownsamplingKernelParams &params_) :
    GpuLaggedDownsamplingKernel(params_)  // calls params.validate()
{
    if (params.num_primary_trees <= 1)
        return;

    // NOTE!! The cuda kernels use a parameter "D" which is equal to (npri-1),
    // where npri = DedispersionConfig::num_primary_trees(). Therefore, we
    // shift by (-1) when crossing the "C++/cuda boundary"!

    int D = params.num_primary_trees - 1;
    this->kernel = get_kernel<T32, constants::max_primary_trees - 1> (D);

    // FIXME rethink?
    CUDA_CALL(cudaFuncSetAttribute(
        this->kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        constants::cuda_max_dynamic_shmem_bytes
    ));
}


// Overrides GpuLaggedDownsamplingKernel::launch()
template<typename T>
void DownsamplingKernelImpl<T>::launch(DedispersionBuffer &buf, long ichunk, long ibatch, cudaStream_t stream)
{
    xassert((ibatch >= 0) && (ibatch < nbatches));
    xassert(ichunk >= 0);
    xassert(is_allocated);
    
    buf.params.validate();
    xassert_eq(buf.params.nbuf, params.num_primary_trees);
    xassert_eq(buf.params.beams_per_batch, params.beams_per_batch);         
    xassert(buf.is_allocated);
    xassert(buf.on_gpu());

    for (long ipri = 0; ipri < params.num_primary_trees; ipri++) {
        long nb = params.beams_per_batch;
        long rk = params.input_toplevel_rank - (ipri ? 1 : 0);
        long nt = xdiv(params.ntime, pow2(ipri));
        check_gpu_array(buf.bufs.at(ipri), params.dtype, { nb, pow2(rk), nt }, "buf.bufs[" + to_string(ipri) + "]",
                        "GpuLaggedDownsamplingKernel::launch()", /*ncontig=*/ 2);
    }

    if (params.num_primary_trees <= 1)
        return;

    T *pstate = (T*)persistent_state.data + (ibatch * params.beams_per_batch * state_nelts_per_beam);
    
    // Required by CUDA (max allowed value of gridDims.z)
    xassert_le(params.beams_per_batch, constants::cuda_max_z_blocks);

    dim3 block_dims;
    block_dims.z = A_W;
    block_dims.y = M_W;
    block_dims.x = 32;

    dim3 grid_dims;
    grid_dims.z = params.beams_per_batch;
    grid_dims.y = A_B;
    grid_dims.x = M_B;
    
    // Note that the DedispersionBuffer arrays are laid out in a way (see DedispersionBuffer::allocate())
    // which is consistent with the "adjacency" requirements of the cuda kernel (see comments earlier
    // in this source file).
    //
    // Note that the value of 'output_dd_rank' is communicated implicitly to the kernel, via the
    // number of warps/threadblocks (M = M_B * M_W = pow2(output_dd_rank-1)). Similarly, the value of
    // 'input_toplevel_rank' is communicated via A = A_B * A_W = pow2(input_toplevel_rank - output_dd_rank - 1).
    
    this->kernel
        <<< grid_dims, block_dims, shmem_nbytes_per_threadblock, stream >>>
        (reinterpret_cast<const T32 *> (buf.bufs.at(0).data),
         reinterpret_cast<T32 *> (buf.bufs.at(1).data),
         params.ntime,
         ichunk * params.ntime,  // ntime_cumulative
         buf.ref.strides[0],       // bstride_in,
         buf.ref.strides[0],       // bstride_out,
         reinterpret_cast<T32 *> (pstate));

    CUDA_PEEK("lagged downsampling kernel");
}


// Static member function
shared_ptr<GpuLaggedDownsamplingKernel> GpuLaggedDownsamplingKernel::make(const LaggedDownsamplingKernelParams &params)
{
    params.validate();
    
    if (params.dtype == Dtype::native<float>())
        return make_shared<DownsamplingKernelImpl<float>> (params);
    if (params.dtype == Dtype::native<__half>())
        return make_shared<DownsamplingKernelImpl<__half>> (params);
    
    throw runtime_error("GpuLaggedDownsamplingKernel::make(): unsupported dtype: " + params.dtype.str());
}


// -------------------------------------------------------------------------------------------------
//
// GpuLaggedDownsamplingKernel::test()
//
// Test helpers are in anonymous namespace to avoid cluttering header.


namespace {

struct TestInstanceLDS
{
    LaggedDownsamplingKernelParams params;
    long nchunks = 0;

    TestInstanceLDS() { }

    void validate() const
    {
        params.validate();
        xassert(nchunks > 0);
    }
    
    // ONE JOINT BUDGET, in units of (beam) x (dd channel) x (time sample), on
    //
    //    total_beams * 2^input_toplevel_rank * ntime * nchunks,
    //
    // which is the test's total work, and (since the buffers hold one chunk of one batch)
    // an upper bound on its memory too. Every factor is drawn, so the budget can only be
    // enforced if each draw is bounded by what the previous ones left.
    static constexpr long work_budget = 10*1000*1000;

    static TestInstanceLDS make_random()
    {
        TestInstanceLDS ti;
        ti.params.dtype = (rand_uniform() < 0.5) ? Dtype::native<float>() : Dtype::native<__half>();
        // AT LEAST 2, and up to max_primary_trees inclusive. One primary tree is legal but
        // vacuous here: both GpuLaggedDownsamplingKernel::launch() and
        // ReferenceLaggedDownsamplingKernel::apply() return immediately at npri <= 1, and
        // test_random()'s comparison loop runs over ipri = 1 .. npri-1, so such an iteration
        // asserts nothing at all. The upper end is inclusive because validate() allows
        // max_primary_trees and nothing else in the suite draws it.
        ti.params.num_primary_trees = rand_int(2, constants::max_primary_trees+1);

        auto v = ksgpu::random_integers_with_bounded_product(2,10);
        ti.params.total_beams = v[0] * v[1];
        ti.params.beams_per_batch = v[1];
        
        long nt_divisor = xdiv(1024, ti.params.dtype.nbits) * pow2(ti.params.num_primary_trees+1);

        // THE RANKS ARE DRAWN AGAINST THE BUDGET, not clamped after the fact. 2^rank is the
        // largest factor in it -- one rank is a factor of 2, where the two draws below are
        // together at most a factor of ~q -- so a rank drawn first and repaired later either
        // busts the budget or piles up on the cap. rank_hi is the largest input_toplevel_rank
        // that still leaves room for ntime = nt_divisor and nchunks = 1; it is never below 2,
        // since the largest possible (total_beams, nt_divisor) is 10 * 16384.
        long rank_hi = 1;
        while ((ti.params.total_beams * pow2(rank_hi+1) * nt_divisor) <= work_budget)
            rank_hi++;
        rank_hi = min(rank_hi, 11L);   // output_dd_rank <= 7 plus a gap of <= 4

        // GpuLaggedDownsamplingKernel needs 1 <= output_dd_rank <= 7, and
        // input_toplevel_rank > output_dd_rank.
        ti.params.output_dd_rank = rand_int(1, min(7L, rank_hi-1) + 1);
        long gap_hi = min(4L, rank_hi - ti.params.output_dd_rank);
        ti.params.input_toplevel_rank = ti.params.output_dd_rank + rand_int(1, gap_hi+1);

        long p = ti.params.total_beams * pow2(ti.params.input_toplevel_rank) * nt_divisor;
        long q = max(work_budget / p, 1L);

        auto w = ksgpu::random_integers_with_bounded_product(2,q);
        ti.params.ntime = nt_divisor * w[0];
        ti.nchunks = w[1];
        
        return ti;
    }
};


static DedispersionBuffer make_buffer(const LaggedDownsamplingKernelParams &lds_params, int aflags)
{
    DedispersionBufferParams dd_params;
    dd_params.dtype = lds_params.dtype;
    dd_params.beams_per_batch = lds_params.beams_per_batch;
    dd_params.nbuf = lds_params.num_primary_trees;

    for (long ipri = 0; ipri < lds_params.num_primary_trees; ipri++) {
        long rk = lds_params.input_toplevel_rank - (ipri ? 1 : 0);
        long nt = xdiv(lds_params.ntime, pow2(ipri));
        dd_params.buf_rank.push_back(rk);
        dd_params.buf_ntime.push_back(nt);
    }

    dd_params.validate();
    
    DedispersionBuffer buf(dd_params);
    BumpAllocator allocator(aflags, -1);  // dummy allocator
    buf.allocate(allocator);
    return buf;
}


static void run_test(const TestInstanceLDS &ti)
{
    cout << "\nGpuLaggedDownsamplingKernel::test()\n";
    ti.validate();
    
    LaggedDownsamplingKernelParams p = ti.params;
    auto ref_kernel = make_shared<ReferenceLaggedDownsamplingKernel> (p);
    auto gpu_kernel = GpuLaggedDownsamplingKernel::make(p);
    BumpAllocator allocator(af_gpu | af_zero, -1);  // dummy allocator
    gpu_kernel->allocate(allocator);
    
    DedispersionBuffer cpu_buf = make_buffer(ref_kernel->params, af_uhost | af_zero);
    DedispersionBuffer gpu_buf = make_buffer(gpu_kernel->params, af_gpu | af_zero);
    
    long nbatches = xdiv(p.total_beams, p.beams_per_batch);
    long nb = p.beams_per_batch;
    long rk = p.input_toplevel_rank;
    long nt = p.ntime;
    
    for (long ichunk = 0; ichunk < ti.nchunks; ichunk++) {
        for (long ibatch = 0; ibatch < nbatches; ibatch++) {
            // Copy (random chunk) -> (cpu_in) -> (gpu_in).
            Array<float> r({nb, pow2(rk), nt}, af_rhost | af_random);
            array_fill(cpu_buf.bufs[0], r);
            array_fill(gpu_buf.bufs[0], r.convert(p.dtype));

            // Run GPU and reference kernels.
            ref_kernel->apply(cpu_buf, ibatch);
            gpu_kernel->launch(gpu_buf, ichunk, ibatch, nullptr);

            // Compare results.
            for (int ipri = 1; ipri < p.num_primary_trees; ipri++) {
                double epsabs = 3 * p.dtype.precision() * sqrt(ipri+1);
                
                assert_arrays_equal(cpu_buf.bufs.at(ipri),
                                    gpu_buf.bufs.at(ipri),
                                    "ref", "gpu", {"beam","freq","time"},
                                    epsabs, 0.0);  // epsrel=0
            }
        }
    }
}

}  // anonymous namespace


void GpuLaggedDownsamplingKernel::test_random()
{
    TestInstanceLDS ti = TestInstanceLDS::make_random();
    ti.params.emit_cpp(cout, "ti.params");
    cout << "    ti.nchunks = " << ti.nchunks << ";" << endl;
    run_test(ti);
}


// -------------------------------------------------------------------------------------------------
//
// GpuLaggedDownsamplingKernel::time() implementation


namespace {

// Helper function for time(), also defined in DedispersionBuffer.cu
DedispersionBuffer make_lds_timing_buffer(const LaggedDownsamplingKernelParams &lds_params, int aflags)
{
    DedispersionBufferParams dd_params;
    dd_params.dtype = lds_params.dtype;
    dd_params.beams_per_batch = lds_params.beams_per_batch;
    dd_params.nbuf = lds_params.num_primary_trees;

    for (long ipri = 0; ipri < lds_params.num_primary_trees; ipri++) {
        long rk = lds_params.input_toplevel_rank - (ipri ? 1 : 0);
        long nt = xdiv(lds_params.ntime, pow2(ipri));
        dd_params.buf_rank.push_back(rk);
        dd_params.buf_ntime.push_back(nt);
    }

    dd_params.validate();
    
    DedispersionBuffer buf(dd_params);
    BumpAllocator allocator(aflags, -1);  // dummy allocator
    buf.allocate(allocator);
    return buf;
}


void time_gpu_lagged_downsampling_kernel(const LaggedDownsamplingKernelParams &params)
{
    // Use one cuda stream per batch of beams.
    long nb_tot = params.total_beams;
    long nb_batch = params.beams_per_batch;
    long nstreams = xdiv(nb_tot, nb_batch);
    int niter = 500;
    int print_interval = 50;
    
    long ST = xdiv(params.dtype.nbits, 8);  // sizeof(T)
    shared_ptr<GpuLaggedDownsamplingKernel> kernel = GpuLaggedDownsamplingKernel::make(params);
    BumpAllocator time_allocator(af_gpu | af_zero, -1);  // dummy allocator
    kernel->allocate(time_allocator);
    
    vector<DedispersionBuffer> bufs;
    for (long s = 0; s < nstreams; s++)
        bufs.push_back(make_lds_timing_buffer(params, af_zero | af_gpu));
    
    // All global memory bandwidths are in GB
    long buf_nelts_per_stream = bufs[0].ref.size;
    long pstate_nelts_per_stream = nb_batch * kernel->state_nelts_per_beam;
    double gmem_buf = 1.0e-9 * buf_nelts_per_stream * ST;
    double gmem_pstate = 2.0e-9 * pstate_nelts_per_stream * ST;  // note factor 2 here
    double gmem_tot = gmem_buf + gmem_pstate;
    double pstate_overhead_percentage = 100. * gmem_pstate / gmem_tot;
    
    stringstream kernel_name;
    kernel_name << "gpu_lagged_downsample("
                << "dtype=" << params.dtype
                << ", input_toplevel_rank=" << params.input_toplevel_rank
                << ", output_dd_rank=" << params.output_dd_rank
                << ", num_primary_trees=" << params.num_primary_trees
                << ", pstate_overhead = " << pstate_overhead_percentage << "%"
                << ")";
    string name = kernel_name.str();

    KernelTimer kt(niter, nstreams);

    while (kt.next()) {
        DedispersionBuffer &buf = bufs.at(kt.istream);

        long ichunk = kt.curr_iteration / nstreams;
        long ibatch = kt.curr_iteration % nstreams;
        kernel->launch(buf, ichunk, ibatch, kt.stream);

        if (kt.warmed_up && ((kt.curr_iteration+1) % print_interval == 0)) {
            double gb_per_sec = gmem_tot / kt.dt;
            cout << name << " global memory (GB/s): " << gb_per_sec << endl;
        }
    }
}

}  // anonymous namespace


// static
void GpuLaggedDownsamplingKernel::time_selected()
{
    for (int num_primary_trees: {2,6}) {
        for (Dtype dtype: { Dtype::native<float>(), Dtype::native<__half>() }) {
            LaggedDownsamplingKernelParams params;
            params.dtype = dtype;
            params.input_toplevel_rank = 16;
            params.output_dd_rank = 7;
            params.num_primary_trees = num_primary_trees;
            params.total_beams = 4;
            params.beams_per_batch = 4;
            params.ntime = 2048;
    
            time_gpu_lagged_downsampling_kernel(params);
        }
    }
}


}  // namespace pirate
