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


// The array members, as pointer-to-member lists, so that the loops over members in check()
// and concatenate() can't miss one. Keep in sync with the member list in FrbEventList.hpp.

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


void FrbEventList::check() const
{
    xassert_ge(size, 0L);

    for (auto m: long_members)
        _check_member(this->*m, size);
    for (auto m: double_members)
        _check_member(this->*m, size);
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
    for (const FrbEventList &l: lists) {
        l.check();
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

    long nbeams = xmd.get_nbeams();
    long seq_per_sample = xmd.seq_per_frb_time_sample;
    long fpga_per_chunk = plan.nt_in * seq_per_sample;

    xassert_eq(nbeams, plan.beams_per_gpu);
    xassert_gt(seq_per_sample, 0L);
    xassert_ge(initial_chunk, 0L);

    // The plan's sample time has been through a yaml round trip (e.g. in the grouper
    // handshake), so it is compared to the metadata's with a tolerance, not exactly.
    double time_sample_ms = plan.config.time_sample_ms;
    double xmd_time_sample_ms = double(xmd.dt_ns_per_seq) * double(seq_per_sample) / 1.0e6;

    if (!(fabs(time_sample_ms - xmd_time_sample_ms) <= 1.0e-9 * xmd_time_sample_ms)) {
        stringstream ss;
        ss << "FrbEventList::from_dedisperser_output(): the plan's time_sample_ms ("
           << time_sample_ms << ") disagrees with the X-engine metadata's sample time"
           << " (dt_ns_per_seq * seq_per_frb_time_sample / 1e6 = " << xmd_time_sample_ms << ")";
        throw runtime_error(ss.str());
    }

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

        // decode_argmax() checks idm, itime and the token.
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


}  // namespace pirate
