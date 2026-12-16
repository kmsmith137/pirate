#ifndef _PIRATE_FRB_EVENT_LIST_HPP
#define _PIRATE_FRB_EVENT_LIST_HPP

#include <vector>
#include <ksgpu/Array.hpp>

namespace pirate {
#if 0
}  // editor auto-indent
#endif

struct DedispersionPlan;   // defined in DedispersionPlan.hpp
struct XEngineMetadata;    // defined in XEngineMetadata.hpp


// A list of FRB events in physical units, as one 1-d host array per member (structure of
// arrays). Every array has length 'size'. The members are the fields of the FrbEvent message
// in grpc/frb_sifter.proto, which FrbSifterClient sends to the sifter.
//
// Producers: FrbEventList::from_dedisperser_output() (groupers), and SimulatedFrameFactory
// (injected FRBs). Python sees each member as a numpy array (a view of the C++ memory).
//
// Copying an FrbEventList is shallow: the copy shares its arrays with the original.

struct FrbEventList
{
    long size = 0;

    ksgpu::Array<long> beam_ids;                // X-engine beam id
    ksgpu::Array<long> fpga_timestamps;         // pulse arrival time at the bottom of the full
                                                //   band, in FPGA counts (can lie outside the
                                                //   chunk that reports it, see frb_sifter.proto)
    ksgpu::Array<double> dms;                   // pc cm^-3
    ksgpu::Array<double> snrs;
    ksgpu::Array<double> rfi_probs;             // always 0 for now: nothing measures it
    ksgpu::Array<double> widths_ms;
    ksgpu::Array<double> subband_freqs_lo_MHz;  // frequency subband of the detection
    ksgpu::Array<double> subband_freqs_hi_MHz;
    ksgpu::Array<long> tree_indices;            // dedispersion tree; 0 for simulated events

    // Allocates zero-filled host arrays of length 'size' (size 0 is allowed).
    FrbEventList(long size = 0);

    // Throws unless every array is 1-d, contiguous, on the host, with length 'size'. (Python
    // can replace a whole member, e.g. 'ev.dms = arr', so consumers check their input.)
    void check() const;

    // Appends 'other' (reallocates; event lists are short).
    void append(const FrbEventList &other);
    static FrbEventList concatenate(const std::vector<FrbEventList> &lists);

    // One event per element of the 1-d input arrays (all the same length, possibly 0), for
    // elements of the dedisperser output: tree 'itree', beam index 'ibeam', DM row 'idm',
    // global time column 'it' (= ichunk * nt_out + column, with zero-based ichunk), with that
    // element's out_max value 'snr' and out_argmax value 'argmax_token'. See the .cpp for
    // the conversion.
    static FrbEventList from_dedisperser_output(
        const DedispersionPlan &plan, const XEngineMetadata &xmd, long initial_chunk,
        const ksgpu::Array<long> &itree, const ksgpu::Array<long> &ibeam,
        const ksgpu::Array<long> &idm, const ksgpu::Array<long> &it,
        const ksgpu::Array<uint> &argmax_token, const ksgpu::Array<double> &snr);
};


}  // namespace pirate

#endif // _PIRATE_FRB_EVENT_LIST_HPP
