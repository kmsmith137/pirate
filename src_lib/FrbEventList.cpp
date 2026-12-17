#include "../include/pirate/FrbEventList.hpp"
#include "../include/pirate/DedispersionPlan.hpp"
#include "../include/pirate/XEngineMetadata.hpp"

#include <algorithm>  // std::max
#include <cmath>      // std::rint, std::fabs
#include <cstring>    // memcpy
#include <sstream>
#include <stdexcept>

#include <ksgpu/xassert.hpp>
#include <ksgpu/mem_utils.hpp>   // af_uhost, af_zero

using namespace std;
using namespace ksgpu;


namespace pirate {
#if 0
}  // editor auto-indent
#endif


// The per-event array members, as pointer-to-member lists, so that the loops over members in
// check(), operator==() and concatenate() can't miss one. Keep in sync with the member list in
// FrbEventList.hpp. (The coverage members are handled separately: coarsegrain_snr has one
// value per beam, not per event.)

static constexpr Array<long> FrbEventList::*long_members[] = {
    &FrbEventList::beam_ids,
    &FrbEventList::fpga_timestamps,
    &FrbEventList::tree_indices
};

static constexpr Array<double> FrbEventList::*double_members[] = {
    &FrbEventList::dms,
    &FrbEventList::snrs,
    &FrbEventList::rfi_probs,
    &FrbEventList::widths_ms,
    &FrbEventList::subband_freqs_lo_MHz,
    &FrbEventList::subband_freqs_hi_MHz
};


FrbEventList::FrbEventList(long size_) : size(size_)
{
    xassert_ge(size, 0L);

    for (auto m: long_members)
        this->*m = Array<long> ({size}, af_uhost | af_zero);
    for (auto m: double_members)
        this->*m = Array<double> ({size}, af_uhost | af_zero);
}


template<typename T>
static void _check_member(const Array<T> &arr, long size)
{
    xassert_shape_eq(arr, ({size}));
    xassert(arr.on_host());
    xassert(arr.is_fully_contiguous());
}


// The coverage rules of check() and set_coverage(): all four members unset, or a valid chunk
// and nonempty beam range, with an optional coarsegrain_snr of one value per beam of the range.
static void _check_coverage(long ichunk, long ibeam_start, long ibeam_end, const Array<double> &coarsegrain_snr)
{
    if (ichunk < 0) {
        if ((ichunk != -1) || (ibeam_start != -1) || (ibeam_end != -1) || (coarsegrain_snr.size != 0)) {
            stringstream ss;
            ss << "FrbEventList: invalid coverage (ichunk=" << ichunk << ", ibeam_start=" << ibeam_start
               << ", ibeam_end=" << ibeam_end << ", coarsegrain_snr shape " << coarsegrain_snr.shape_str()
               << "): a list without coverage must have ichunk = ibeam_start = ibeam_end = -1,"
               << " and an empty coarsegrain_snr";
            throw runtime_error(ss.str());
        }
        return;
    }

    if ((ibeam_start < 0) || (ibeam_start >= ibeam_end)) {
        stringstream ss;
        ss << "FrbEventList: invalid coverage (ichunk=" << ichunk << ", ibeam_start=" << ibeam_start
           << ", ibeam_end=" << ibeam_end << "): expected 0 <= ibeam_start < ibeam_end";
        throw runtime_error(ss.str());
    }

    if (coarsegrain_snr.size == 0)
        return;

    if ((coarsegrain_snr.ndim != 1) || (coarsegrain_snr.shape[0] != (ibeam_end - ibeam_start))
        || !coarsegrain_snr.on_host() || !coarsegrain_snr.is_fully_contiguous()) {
        stringstream ss;
        ss << "FrbEventList: invalid coverage: expected coarsegrain_snr to be empty, or a 1-d contiguous"
           << " host array of length ibeam_end - ibeam_start = " << (ibeam_end - ibeam_start)
           << ", got shape " << coarsegrain_snr.shape_str()
           << (coarsegrain_snr.on_host() ? "" : " on the GPU")
           << (coarsegrain_snr.is_fully_contiguous() ? "" : " (not contiguous)");
        throw runtime_error(ss.str());
    }
}


void FrbEventList::check() const
{
    xassert_ge(size, 0L);

    for (auto m: long_members)
        _check_member(this->*m, size);
    for (auto m: double_members)
        _check_member(this->*m, size);

    _check_coverage(ichunk, ibeam_start, ibeam_end, coarsegrain_snr);
}


// Elements [0,n) of two contiguous 1-d arrays are equal.
template<typename T>
static bool _same_elements(const Array<T> &a, const Array<T> &b, long n)
{
    for (long i = 0; i < n; i++)
        if (a.data[i] != b.data[i])
            return false;
    return true;
}


bool FrbEventList::operator==(const FrbEventList &other) const
{
    // check() makes every array contiguous with the expected length, so that the element
    // loops below are in bounds.
    this->check();
    other.check();

    if ((size != other.size) || (ichunk != other.ichunk) || (ibeam_start != other.ibeam_start) || (ibeam_end != other.ibeam_end))
        return false;

    if ((coarsegrain_snr.size != other.coarsegrain_snr.size) || !_same_elements(coarsegrain_snr, other.coarsegrain_snr, coarsegrain_snr.size))
        return false;

    for (auto m: long_members)
        if (!_same_elements(this->*m, other.*m, size))
            return false;

    for (auto m: double_members)
        if (!_same_elements(this->*m, other.*m, size))
            return false;

    return true;
}


void FrbEventList::print(ostream &os, const string &indent) const
{
    check();

    // Formatted in a local stream, so that the state of 'os' is left unchanged.
    stringstream ss;
    ss.precision(17);
    ss << indent << size << " events, ";

    if (!has_coverage())
        ss << "no coverage\n";
    else {
        ss << "coverage: ichunk=" << ichunk << ", beams [" << ibeam_start << ", " << ibeam_end << "), ";
        if (coarsegrain_snr.size == 0)
            ss << "no coarsegrain_snr\n";
        else {
            ss << "coarsegrain_snr=[";
            for (long i = 0; i < coarsegrain_snr.size; i++)
                ss << (i ? ", " : "") << coarsegrain_snr.data[i];
            ss << "]\n";
        }
    }

    for (long i = 0; i < size; i++) {
        ss << indent << "[" << i << "] beam_id=" << beam_ids.data[i] << ", fpga_timestamp=" << fpga_timestamps.data[i]
           << ", dm=" << dms.data[i] << ", snr=" << snrs.data[i] << ", rfi_prob=" << rfi_probs.data[i]
           << ", width_ms=" << widths_ms.data[i] << ", subband=[" << subband_freqs_lo_MHz.data[i]
           << ", " << subband_freqs_hi_MHz.data[i] << "] MHz, tree_index=" << tree_indices.data[i] << "\n";
    }

    os << ss.str();
}


void FrbEventList::set_coverage(long ichunk_, long ibeam_start_, long ibeam_end_, const Array<double> &coarsegrain_snr_)
{
    // A list without coverage is made with without_coverage(), not by passing -1 here.
    if (ichunk_ < 0) {
        stringstream ss;
        ss << "FrbEventList::set_coverage(): expected ichunk >= 0, got ichunk=" << ichunk_;
        throw runtime_error(ss.str());
    }

    _check_coverage(ichunk_, ibeam_start_, ibeam_end_, coarsegrain_snr_);

    this->ichunk = ichunk_;
    this->ibeam_start = ibeam_start_;
    this->ibeam_end = ibeam_end_;
    this->coarsegrain_snr = coarsegrain_snr_;
}


FrbEventList FrbEventList::without_coverage() const
{
    FrbEventList ret = *this;
    ret.ichunk = -1;
    ret.ibeam_start = -1;
    ret.ibeam_end = -1;
    ret.coarsegrain_snr = Array<double> ();
    return ret;
}


// Helper for append() and concatenate(): merging lists that have coverage throws.
static void _check_no_coverage(const FrbEventList &l, const char *method_name, const string &which)
{
    if (!l.has_coverage())
        return;

    stringstream ss;
    ss << "FrbEventList::" << method_name << "(): " << which << " has coverage (chunk " << l.ichunk
       << ", beams [" << l.ibeam_start << ", " << l.ibeam_end << ")), and the merged list would not be"
       << " the complete list for one chunk and beam range. To merge anyway, call without_coverage() first.";
    throw runtime_error(ss.str());
}


template<typename T>
static void _copy_member(Array<T> FrbEventList::*m, FrbEventList &dst, long pos, const FrbEventList &src)
{
    // Guard: a size-zero array may have a null data pointer, which memcpy() doesn't allow.
    if (src.size > 0)
        memcpy((dst.*m).data + pos, (src.*m).data, src.size * sizeof(T));
}


FrbEventList FrbEventList::concatenate(const vector<FrbEventList> &lists)
{
    long total = 0;
    for (long i = 0; i < long(lists.size()); i++) {
        const FrbEventList &l = lists[i];
        l.check();
        _check_no_coverage(l, "concatenate", "input " + to_string(i));
        total += l.size;
    }

    FrbEventList ret(total);
    long pos = 0;

    for (const FrbEventList &l: lists) {
        for (auto m: long_members)
            _copy_member(m, ret, pos, l);
        for (auto m: double_members)
            _copy_member(m, ret, pos, l);
        pos += l.size;
    }

    return ret;
}


void FrbEventList::append(const FrbEventList &other)
{
    _check_no_coverage(*this, "append", "this list");
    _check_no_coverage(other, "append", "the argument");
    *this = concatenate({ *this, other });
}


// Checks one input array of from_dedisperser_output().
template<typename T>
static void _check_input(const Array<T> &arr, const char *name, long n)
{
    if ((arr.ndim != 1) || (arr.shape[0] != n) || !arr.on_host()) {
        stringstream ss;
        ss << "FrbEventList::from_dedisperser_output(): expected '" << name
           << "' to be a 1-d host array of length " << n << " (the length of 'itree'), got shape "
           << arr.shape_str() << (arr.on_host() ? "" : " on the GPU");
        throw runtime_error(ss.str());
    }
}


// Element i of a 1-d array (which need not be contiguous).
template<typename T>
static inline T _elt(const Array<T> &arr, long i)
{
    return arr.data[i * arr.strides[0]];
}


FrbEventList FrbEventList::from_dedisperser_output(
    const DedispersionPlan &plan, const XEngineMetadata &xmd, long initial_chunk,
    const Array<long> &itree, const Array<long> &ibeam,
    const Array<long> &idm, const Array<long> &it,
    const Array<uint> &argmax_token, const Array<double> &snr)
{
    long n = itree.size;

    _check_input(itree, "itree", n);
    _check_input(ibeam, "ibeam", n);
    _check_input(idm, "idm", n);
    _check_input(it, "it", n);
    _check_input(argmax_token, "argmax_token", n);
    _check_input(snr, "snr", n);

    check_metadata(plan, xmd);
    xassert_ge(initial_chunk, 0L);

    long nbeams = xmd.get_nbeams();
    long seq_per_sample = xmd.seq_per_frb_time_sample;
    long fpga_per_chunk = plan.nt_in * seq_per_sample;
    double time_sample_ms = plan.config.time_sample_ms;

    FrbEventList ret(n);

    for (long i = 0; i < n; i++) {
        long tree = _elt(itree, i);
        long b = _elt(ibeam, i);
        long t = _elt(it, i);

        xassert((tree >= 0) && (tree < plan.ntrees));
        xassert((b >= 0) && (b < nbeams));
        xassert_ge(t, 0L);

        // The event's own chunk, and its column within that chunk. Decoding against the
        // event's own chunk (not the caller's current chunk) matters for groupers that
        // report events from earlier chunks.
        long nt_out = plan.trees[tree].nt_out;
        long ichunk = t / nt_out;
        long itime = t % nt_out;

        // decode_argmax() checks idm, itime and the argmax token.
        long fmin, fmax, tlo, thi, p;
        plan.decode_argmax(_elt(argmax_token, i), tree, _elt(idm, i), itime, fmin, fmax, tlo, thi, p);

        // 'arrival_samples' is the arrival time at the bottom of the full band, in time
        // samples from the start of the event's chunk.
        double freq_lo, freq_hi, dm, arrival_samples, width_samples;
        plan.decode_argmax2(tree, fmin, fmax, tlo, thi, p, freq_lo, freq_hi, dm, arrival_samples, width_samples);

        // std::rint() rounds half to even (under the default rounding mode), like np.rint(),
        // whereas llround() rounds half away from zero. Decoded arrival times can be
        // half-samples, and when seq_per_frb_time_sample is odd the two rules differ by one
        // FPGA count. Negative timestamps (warmup artifacts in the first chunks) are clamped.
        long chunk_fpga_start = (ichunk + initial_chunk) * fpga_per_chunk;
        long offset = long(std::rint(arrival_samples * double(seq_per_sample)));

        ret.beam_ids.data[i] = xmd.beam_ids[b];
        ret.fpga_timestamps.data[i] = std::max(chunk_fpga_start + offset, 0L);
        ret.dms.data[i] = dm;
        ret.snrs.data[i] = _elt(snr, i);
        ret.rfi_probs.data[i] = 0.0;
        ret.widths_ms.data[i] = width_samples * time_sample_ms;
        ret.subband_freqs_lo_MHz.data[i] = freq_lo;
        ret.subband_freqs_hi_MHz.data[i] = freq_hi;
        ret.tree_indices.data[i] = tree;
    }

    return ret;
}


void FrbEventList::check_metadata(const DedispersionPlan &plan, const XEngineMetadata &xmd)
{
    long seq_per_sample = xmd.seq_per_frb_time_sample;

    xassert_eq(xmd.get_nbeams(), plan.beams_per_gpu);
    xassert_gt(seq_per_sample, 0L);

    // The plan's sample time has been through a yaml round trip (e.g. in the grouper
    // handshake), so it is compared to the metadata's with a tolerance, not exactly.
    double time_sample_ms = plan.config.time_sample_ms;
    double xmd_time_sample_ms = double(xmd.dt_ns_per_seq) * double(seq_per_sample) / 1.0e6;

    if (!(fabs(time_sample_ms - xmd_time_sample_ms) <= 1.0e-9 * xmd_time_sample_ms)) {
        stringstream ss;
        ss << "FrbEventList::check_metadata(): the plan's time_sample_ms ("
           << time_sample_ms << ") disagrees with the X-engine metadata's sample time"
           << " (dt_ns_per_seq * seq_per_frb_time_sample / 1e6 = " << xmd_time_sample_ms << ")";
        throw runtime_error(ss.str());
    }
}


}  // namespace pirate
