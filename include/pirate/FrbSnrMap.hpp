#ifndef _PIRATE_FRB_SNR_MAP_HPP
#define _PIRATE_FRB_SNR_MAP_HPP

#include <vector>
#include <ksgpu/Array.hpp>

namespace pirate {
#if 0
}  // editor auto-indent
#endif

struct BumpAllocator;      // defined in BumpAllocator.hpp
struct DedispersionPlan;   // defined in DedispersionPlan.hpp


// -------------------------------------------------------------------------------------------------
//
// FrbSnrMap (defined in src_lib/FrbSnrMap.cpp)
//
// An SNR map: the dedisperser's output for one time chunk and multiple beams. For each
// dedispersion tree, it holds a coarse SNR array ('coarse_snr') and an argmax token array
// ('argmax_token'), see PeakFindingKernel.hpp. Used in two contexts:
//
//  - A ring buffer, containing the SNR maps of many beam batches. For example, the FrbServer
//    has one: its dedisperser writes it, and its grouper reads it. (A grouper in another process
//    sees the same memory as FrbGrouperServer::snrmap_ringbuf.)
//
//  - One batch of beams: a slice of the ring buffer (see get_batch()). It has the output arrays
//    of one GpuDedisperser::launch(), and is the input of one GpuGrouperBase::process_batch().
//    In a grouper process, FrbGrouperServer::acquire_output() returns one. Or built from the
//    caller's arrays by from_arrays().

struct FrbSnrMap
{
    // Note that this is the dtype of the 'coarse_snr' array only (argmax_token is always uint).
    ksgpu::Dtype dtype;

    // Beam count, whose value is context-dependent:
    //   - Ring buffer: nbeams = (number of slots) * beams_per_batch.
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

    // Returns an FrbSnrMap for 'nbeams' beams, with the dtype and the array shapes of the plan's
    // dedispersion output, but without arrays. To allocate them, call allocate().
    static FrbSnrMap make_unallocated(const DedispersionPlan &plan, long nbeams);

    // Allocates the arrays. Caller must initialize {dtype, nbeams, ndm_out, nt_out} before
    // calling, e.g. with make_unallocated().
    void allocate(BumpAllocator &gpu_allocator);

    // GPU memory in bytes that allocate() takes from the allocator. Can be called before allocate().
    // (Includes the rounding of each array to a multiple of BumpAllocator::nalign.)
    long nbytes() const;

    // Slice along beam axis and return a "view".
    FrbSnrMap slice(long start_beam_index, long end_beam_index) const;

    // For a ring buffer with (nbeams / beams_per_batch) slots, where each slot holds one batch
    // of beams: returns a "view" of the slot that batch n uses, with ichunk_zero_based,
    // ichunk_fpga_based and ibeam set for batch n.
    //
    //   n               = (ichunk_zero_based * nbatches + ibatch) >= 0. Counts all batches.
    //   nbatches        number of batches per time chunk.
    //   initial_chunk   = (ichunk_fpga_based - ichunk_zero_based) >= 0.
    //
    // Throws if beams_per_batch doesn't divide nbeams, or if the arrays aren't allocated.
    //
    // Must return by value, like all functions that python uses to get an FrbSnrMap: in python,
    // each object caches its coarse_snr and argmax_token (see pirate_frb/core/FrbSnrMap.py).
    FrbSnrMap get_batch(long n, long nbatches, long beams_per_batch, long initial_chunk) const;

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
