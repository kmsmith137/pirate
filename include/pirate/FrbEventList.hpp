#ifndef _PIRATE_FRB_EVENT_LIST_HPP
#define _PIRATE_FRB_EVENT_LIST_HPP

#include <iostream>
#include <string>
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
// A list may also carry "coverage" (see below): the chunk and beam range that it is the
// complete set of events for. FrbSifterClient::send_events() requires it.
//
// Copying an FrbEventList is shallow: the copy shares its arrays with the original.
//
// A new per-event member must also be added to the tables at the top of FrbEventList.cpp, which
// check(), operator==(), concatenate(), write_asdf() and from_asdf() loop over.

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

    // Coverage (optional). A list with coverage is the complete list of events found in one
    // chunk, for a range of beams, so an empty list means "no events". Groupers set it on every
    // list they produce, and FrbSifterClient::send_events() requires it. A list without coverage
    // (e.g. from from_dedisperser_output() or SimulatedFrameFactory::pop_events()) has
    // ichunk = ibeam_start = ibeam_end = -1, and an empty coarse_snr_max.
    long ichunk = -1;                      // absolute (FPGA-based) chunk index
    long ibeam_start = -1;                 // beam indices [ibeam_start, ibeam_end), i.e. positions
    long ibeam_end = -1;                   //   in XEngineMetadata::beam_ids (not beam ids)
    ksgpu::Array<double> coarse_snr_max;   // empty, or one value per beam of the range

    // Allocates zero-filled host arrays of length 'size' (size 0 is allowed), with no coverage.
    FrbEventList(long size = 0);

    bool has_coverage() const { return ichunk >= 0; }

    // Sets the four coverage members. Validates first (ichunk >= 0, and the coverage rules of
    // check()), so a throw leaves the list unchanged. 'coarse_snr_max' is stored as given
    // (shallow), like the other members.
    void set_coverage(long ichunk, long ibeam_start, long ibeam_end,
                      const ksgpu::Array<double> &coarse_snr_max = ksgpu::Array<double>());

    // A shallow copy with the coverage unset.
    FrbEventList without_coverage() const;

    // Throws unless every array is 1-d, contiguous, on the host, with length 'size'. (Python
    // can replace a whole member, e.g. 'ev.dms = arr', so consumers check their input.) Also
    // checks the coverage members: all unset, or ichunk >= 0, 0 <= ibeam_start < ibeam_end, and
    // coarse_snr_max empty or a 1-d contiguous host array of length (ibeam_end - ibeam_start).
    // (Without metadata, check() can't verify that the range lies within the beams, or that the
    // events' beam ids lie in the range: FrbSifterClient::send_events() checks both.)
    void check() const;

    // Exact comparison of every member, including the coverage. Calls check() on both lists
    // first. Lists of different sizes are unequal. Doubles compare with ==, so a NaN never
    // compares equal. (C++17 doesn't generate != from ==, so both are defined.)
    bool operator==(const FrbEventList &other) const;
    bool operator!=(const FrbEventList &other) const { return !(*this == other); }

    // Prints the coverage, then one line per event, with 17 significant digits, each line
    // starting with 'indent'. Calls check() first. Leaves the state of 'os' (e.g. its
    // precision) unchanged.
    void print(std::ostream &os = std::cout, const std::string &indent = "") const;

    // Appends 'other' (reallocates; event lists are short). Throws if either list has coverage:
    // the merged list wouldn't be the complete list for one chunk and beam range. (To merge
    // anyway, call without_coverage() first.)
    void append(const FrbEventList &other);

    // A new list with the events of all 'lists', in order, and no coverage. If an input has
    // coverage, then concatenate() throws, for the same reason as append(), unless
    // drop_coverage=true, which means "ignore the coverage of the inputs".
    static FrbEventList concatenate(const std::vector<FrbEventList> &lists, bool drop_coverage = false);

    // One list <-> one ASDF file. The file has every member, including the coverage, so
    // from_asdf() returns a list which is equal (==) to the one written. It has no metadata: a
    // reader who wants to convert fpga_timestamps to times, or to interpret tree_indices, needs
    // the X-engine metadata or the dedispersion config from elsewhere.
    //
    // The YAML tree has one key 'pirate_event_list', whose value is a mapping with
    //
    //   format_version                     1
    //   beam_ids, fpga_timestamps, ...     one 1-d array (int64 or float64) per per-event member
    //   ichunk, ibeam_start, ibeam_end     -1 if the list has no coverage
    //   coarse_snr_max                     float64 array, length 0 if not set
    //
    // write_asdf() replaces an existing file. It writes a temporary file and renames it, so
    // 'filename' is never incomplete. Both functions throw on failure, naming the file.
    void write_asdf(const std::string &filename) const;
    static FrbEventList from_asdf(const std::string &filename);

    // One event per element of the 1-d input arrays (all the same length, possibly 0), for
    // elements of the dedisperser's coarse SNR arrays: tree 'itree', beam index 'ibeam', DM
    // row 'idm', global time column 'it' (= ichunk * nt_out + column, with zero-based ichunk),
    // with that element's coarse_snr value 'snr' and argmax token 'argmax_token'. See the .cpp
    // for the conversion.
    static FrbEventList from_dedisperser_output(
        const DedispersionPlan &plan, const XEngineMetadata &xmd, long initial_chunk,
        const ksgpu::Array<long> &itree, const ksgpu::Array<long> &ibeam,
        const ksgpu::Array<long> &idm, const ksgpu::Array<long> &it,
        const ksgpu::Array<uint> &argmax_token, const ksgpu::Array<double> &snr);

    // Throws unless the plan and metadata agree (beam count, and sample time to a relative
    // 1e-9), as from_dedisperser_output() requires.
    static void check_metadata(const DedispersionPlan &plan, const XEngineMetadata &xmd);
};


}  // namespace pirate

#endif // _PIRATE_FRB_EVENT_LIST_HPP
