#ifndef _PIRATE_VIBE_CODED_DEVICE_INLINES_HPP
#define _PIRATE_VIBE_CODED_DEVICE_INLINES_HPP

// Small device functions shared by several kernels: a sum over the warp, and random numbers.
// Internal: for inclusion in .cu files only.

#include <cstdint>
#include <cuda_runtime.h>

namespace pirate {
namespace vibe_coded {
#if 0
}}  // editor auto-indent
#endif


// The sum of x over the warp, bitwise equal on all lanes.
//
// The two partners in a shuffle compute (x + y) and (y + x), which are equal. The intrinsic
// __fadd_rn() is needed, since the compiler never fuses it with a multiplication in the caller.
// A fused multiply-add would give one lane fma(a,b,y) and its partner fma(c,d,x), which are not.
__device__ __forceinline__ float warp_sum(float x)
{
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, d));
    return x;
}


// The counter-based random number generator Philox4x32-10 (Salmon et al, SC11). Must be kept
// in sync with philox4x32_10() in pirate_frb/vibe_coded/reference_inlines.py.
__device__ __forceinline__ uint4 philox4x32_10(uint4 c, uint2 k)
{
    #pragma unroll
    for (int i = 0; i < 10; i++) {
        const uint64_t p0 = uint64_t(0xD2511F53U) * c.x;
        const uint64_t p1 = uint64_t(0xCD9E8D57U) * c.z;
        c = make_uint4(uint(p1 >> 32) ^ c.y ^ k.x, uint(p1), uint(p0 >> 32) ^ c.w ^ k.y, uint(p0));
        k.x += 0x9E3779B9U;
        k.y += 0xBB67AE85U;
    }
    return c;
}


// A random word as a uniform number on [-1, 1]. The factor is 2^(-31).
__device__ __forceinline__ float uniform_from_word(uint r)
{
    return float(int(r)) * 4.656612873077392578125e-10f;
}


// The random numbers that are put under a mask, at any single sample: a function of (key, beam_id, channel
// f, absolute time sample s), uniform on [-1, 1]. One Philox call makes four words, for samples 32
// apart, so this uses a quarter of its work. Must be kept in sync with fill_uniform() in
// pirate_frb/vibe_coded/reference_inlines.py, and with mask_filling_kernel() in
// src_lib/chimefrb/BonsaiMaskFillingKernel.cu, which makes the same numbers. (For s < 0, which
// they do not have, the result is an arbitrary value.)
__device__ __forceinline__ float fill_uniform(const uint2 key, const uint beam_id, const uint f, const long s)
{
    const uint64_t c = (uint64_t(s >> 7) << 5) + uint64_t(s & 31);
    const uint4 r = philox4x32_10(make_uint4(uint(c), uint(c >> 32), f, beam_id), key);
    const int j = int(s >> 5) & 3;
    return uniform_from_word((j < 2) ? ((j == 0) ? r.x : r.y) : ((j == 2) ? r.z : r.w));
}


}}  // namespace pirate::vibe_coded

#endif  // _PIRATE_VIBE_CODED_DEVICE_INLINES_HPP
