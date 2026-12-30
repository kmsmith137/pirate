#ifndef _PIRATE_FRB_SNR_MAP_HPP
#define _PIRATE_FRB_SNR_MAP_HPP

#include <vector>
#include <ksgpu/Array.hpp>

namespace pirate {
#if 0
}  // editor auto-indent
#endif

struct BumpAllocator;   // defined in BumpAllocator.hpp


// -------------------------------------------------------------------------------------------------
//
// FrbSnrMap (defined in src_lib/FrbSnrMap.cpp)
//
// An SNR map: the dedisperser's output for one time chunk and multiple beams. For each
// dedispersion tree, it holds a coarse SNR array ('coarse_snr') and an argmax token array
// ('argmax_token'), see PeakFindingKernel.hpp. Used in two contexts:
//
//  - GpuDedisperser::snrmap_ringbuf is a ring buffer (shared between dedisperser and
//    grouper), containing the SNR maps of many beam batches. (A grouper in another process
//    sees the same memory as FrbGrouperServer::snrmap_ringbuf.)
//
//  - One batch of beams: a slice of the ring buffer, which GpuDedisperser passes to its
//    grouper (GpuGrouperBase::process_batch()) and returns from acquire_output(). In a grouper
//    process, FrbGrouperServer::acquire_output() returns one. Or built from the caller's arrays by
//    from_arrays().

struct FrbSnrMap
{
    // Note that this is the dtype of the 'coarse_snr' array only (argmax_token is always uint).
    ksgpu::Dtype dtype;

    // Beam count, whose value is context-dependent:
    //   - GpuDedisperser::snrmap_ringbuf: nbeams = nbatches_out * beams_per_batch.
    //   - One batch of beams: nbeams = beams_per_batch.
    long nbeams = 0;

    long ichunk_zero_based = 0;    // chunk index, relative to first dedisperser output
    long ichunk_fpga_based = 0;    // chunk index, relative to fpga seq 0
    long ibeam = 0;                // beam index (not beam_id!!) of first beam in FrbSnrMap

    std::vector<long> ndm_out;     // length ntrees
    std::vector<long> nt_out;      // length ntrees

    // "Outer" length ntrees.
    // "Inner" shape (nbeams, ndm_out[i], nt_out[i]).

    std::vector<ksgpu::Array<void>> coarse_snr;     // config.dtype
    std::vector<ksgpu::Array<uint>> argmax_token;   // uint dtype

    // Caller must initialize {dtype, nbeams, ndm_out, nt_out} before calling.
    void allocate(BumpAllocator &gpu_allocator);

    // Slice along beam axis and return a "view".
    FrbSnrMap slice(long start_beam_index, long end_beam_index) const;

    // Builds an FrbSnrMap that references the caller's arrays (no copy). For each tree,
    // coarse_snr[itree] and argmax_token[itree] are GPU arrays of the same shape
    // (nbeams, ndm_out[itree], nt_out[itree]). dtype, nbeams, ndm_out and nt_out are taken from
    // the arrays. Throws unless they are consistent: one dtype (float16 or float32) for every
    // coarse_snr array, and one nbeams for every tree. Also requires ichunk_zero_based >= 0,
    // ichunk_fpga_based >= ichunk_zero_based, and ibeam >= 0.
    static FrbSnrMap from_arrays(const std::vector<ksgpu::Array<void>> &coarse_snr,
                                 const std::vector<ksgpu::Array<uint>> &argmax_token,
                                 long ichunk_zero_based, long ichunk_fpga_based, long ibeam);
};


}  // namespace pirate

#endif // _PIRATE_FRB_SNR_MAP_HPP
