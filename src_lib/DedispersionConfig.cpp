#include "../include/pirate/DedispersionConfig.hpp"

#include <cmath>                   // std::isfinite()
#include <cstring>                 // strlen()
#include <algorithm>               // std::sort()
#include <numeric>                 // std::gcd()
#include <iomanip>                 // std::fixed, std::setprecision

#include <ksgpu/Dtype.hpp>
#include <ksgpu/xassert.hpp>
#include <ksgpu/cuda_utils.hpp>    // CUDA_CALL()
#include <ksgpu/rand_utils.hpp>    // ksgpu::rand_*()
#include <ksgpu/string_utils.hpp>  // ksgpu::tuple_str()

#include "../include/pirate/constants.hpp"
#include "../include/pirate/inlines.hpp"         // xdiv(), pow2(), print_kv(), is_power_of_two(), integer_log2()
#include "../include/pirate/YamlFile.hpp"
#include "../include/pirate/FrequencySubbands.hpp"
#include "../include/pirate/CoalescedDdKernel2.hpp"

#include <yaml-cpp/emitter.h>

using namespace std;
using namespace ksgpu;

namespace pirate {
#if 0
}  // editor auto-indent
#endif


// Also validates DedispersionConfig::dtype.
int DedispersionConfig::get_nelts_per_segment() const
{
    if (dtype == ksgpu::Dtype::native<float>())
        return xdiv(constants::bytes_per_gpu_cache_line, 4);
    else if (dtype == ksgpu::Dtype::native<__half>())
        return xdiv(constants::bytes_per_gpu_cache_line, 2);

    throw runtime_error("DedispersionConfig: invalid dtype: " + dtype.str());
}


long DedispersionConfig::get_total_nfreq() const
{
    long ret = 0;
    for (long n: zone_nfreq)
        ret += n;
    return ret;
}


double DedispersionConfig::frequency_to_index(double freq) const
{
    // Allow small roundoff error at band edges.
    double fmin = zone_freq_edges.front();
    double fmax = zone_freq_edges.back();
    double eps = 1.0e-5 * (fmax - fmin);
    
    if ((freq < fmin - eps) || (freq > fmax + eps)) {
        stringstream ss;
        ss << "DedispersionConfig::frequency_to_index(): frequency " << freq
           << " is out of range [" << fmin << ", " << fmax << "]";
        throw runtime_error(ss.str());
    }
    
    // Clamp to band edges (in case of small roundoff error).
    freq = std::max(freq, fmin);
    freq = std::min(freq, fmax);
    
    // Linear search through zones.
    double channel_offset = 0;
    for (size_t i = 0; i < zone_nfreq.size(); i++) {
        double freq0 = zone_freq_edges[i];
        double freq1 = zone_freq_edges[i+1];
        
        if (freq <= freq1) {
            // Frequency is in zone i.
            double frac = (freq - freq0) / (freq1 - freq0);
            channel_offset += frac * zone_nfreq[i];
            break;
        }
        
        channel_offset += zone_nfreq[i];
    }
    
    double tot_nfreq = this->get_total_nfreq();

    // Clamp channel_offset to [0, tot_nfreq]. (Mostly redundant with
    // previous clamping logic, but roundoff error may spill slightly
    // outside the range.)
    
    channel_offset = std::max(channel_offset, 0.0);
    channel_offset = std::min(channel_offset, tot_nfreq);
    return channel_offset;
}


double DedispersionConfig::index_to_frequency(double index) const
{
    double tot_nfreq = this->get_total_nfreq();
    double eps = 1.0e-5 * tot_nfreq;
    
    if ((index < -eps) || (index > tot_nfreq + eps)) {
        stringstream ss;
        ss << "DedispersionConfig::index_to_frequency(): index " << index
           << " is out of range [0, " << tot_nfreq << "]";
        throw runtime_error(ss.str());
    }
    
    // Clamp to valid range (in case of small roundoff error).
    index = std::max(index, 0.0);
    index = std::min(index, tot_nfreq);
    
    // Linear search through zones.
    double channel_offset = 0;
    for (size_t i = 0; i < zone_nfreq.size(); i++) {
        double next_offset = channel_offset + zone_nfreq[i];
        
        if (index <= next_offset) {
            // Index is in zone i.
            double frac = (index - channel_offset) / zone_nfreq[i];
            double freq0 = zone_freq_edges[i];
            double freq1 = zone_freq_edges[i+1];
            return freq0 + frac * (freq1 - freq0);
        }
        
        channel_offset = next_offset;
    }
    
    // Should only reach here if index == tot_nfreq (after clamping).
    return zone_freq_edges.back();
}


double DedispersionConfig::delay_to_frequency(double delay) const
{
    // Delay is defined so that d=0 corresponds to freq=freq_hi, and d=ntree corresponds to freq=freq_lo.
    // Formula: freq = 1 / sqrt(d/scale + 1/freq_hi^2), where scale = ntree / (1/freq_lo^2 - 1/freq_hi^2).
    
    double freq_lo = zone_freq_edges.front();
    double freq_hi = zone_freq_edges.back();
    double ntree = pow2(toplevel_tree_rank);
    double eps = 1.0e-5 * ntree;
    
    if ((delay < -eps) || (delay > ntree + eps)) {
        stringstream ss;
        ss << "DedispersionConfig::delay_to_frequency(): delay " << delay
           << " is out of range [0, " << ntree << "]";
        throw runtime_error(ss.str());
    }
    
    // Clamp to valid range (in case of small roundoff error).
    delay = std::max(delay, 0.0);
    delay = std::min(delay, ntree);
    
    double scale = ntree / (1.0/(freq_lo*freq_lo) - 1.0/(freq_hi*freq_hi));
    double inv_fhi_sq = 1.0 / (freq_hi * freq_hi);
    double freq = 1.0 / sqrt(delay/scale + inv_fhi_sq);
    
    return freq;
}


double DedispersionConfig::frequency_to_delay(double freq) const
{
    // Delay is defined so that d=0 corresponds to freq=freq_hi, and d=ntree corresponds to freq=freq_lo.
    // Formula: d = scale * (1/freq^2 - 1/freq_hi^2), where scale = ntree / (1/freq_lo^2 - 1/freq_hi^2).
    
    double freq_lo = zone_freq_edges.front();
    double freq_hi = zone_freq_edges.back();
    double ntree = pow2(toplevel_tree_rank);
    double eps = 1.0e-5 * (freq_hi - freq_lo);
    
    if ((freq < freq_lo - eps) || (freq > freq_hi + eps)) {
        stringstream ss;
        ss << "DedispersionConfig::frequency_to_delay(): frequency " << freq
           << " is out of range [" << freq_lo << ", " << freq_hi << "]";
        throw runtime_error(ss.str());
    }
    
    // Clamp to valid range (in case of small roundoff error).
    freq = std::max(freq, freq_lo);
    freq = std::min(freq, freq_hi);
    
    // Delays before rescaling.
    double d = 1.0/ (freq*freq);
    double dlo = 1.0 / (freq_lo*freq_lo);
    double dhi = 1.0 / (freq_hi*freq_hi);

    // Return rescaled delay.
    // FIXME ntree or (ntree-1) here?
    return ntree * (d-dhi) / (dlo-dhi);
}

double DedispersionConfig::dm_per_unit_delay() const
{
    // Returns the DM (in pc cm^{-3}) whose dispersion delay across the full band
    // equals one time sample.
    
    xassert(zone_freq_edges.size() >= 2);

    double f_lo = zone_freq_edges.front();  // MHz
    double f_hi = zone_freq_edges.back();   // MHz

    xassert(f_lo > 0.0);
    xassert(f_lo < f_hi);
    
    double inv_f_lo_sq = 1.0 / (f_lo * f_lo);
    double inv_f_hi_sq = 1.0 / (f_hi * f_hi);

    // Delay = k_dm * DM * (f_lo^{-2} - f_hi^{-2}), with DM in pc cm^{-3} and
    // frequencies in MHz (see pirate::constants::k_dm).
    return time_sample_ms / (constants::k_dm * (inv_f_lo_sq - inv_f_hi_sq));
}


double DedispersionConfig::max_dm_of_all_trees() const
{
    // See DedispersionPlan.cpp: primary tree 'p' searches up to dm_max = dm0 * 2^p,
    // with dm0 = dm_per_unit_delay() * 2^toplevel_tree_rank. dm_max is monotonic in p and does
    // not depend on early_trigger_level, so the largest DM across all trees
    // is at p = num_primary_trees() - 1.
    xassert(num_primary_trees() >= 1);
    double dm0 = dm_per_unit_delay() * double(pow2(toplevel_tree_rank));
    return dm0 * double(pow2(num_primary_trees() - 1));
}


long DedispersionConfig::max_width_of_base_tree() const
{
    // primary_trees has one entry per primary tree; index 0 is the base (p=0) tree.
    // Its max_width is in "tree" time samples, which at p=0 equals native (frame)
    // time samples. (validate() guarantees this is nonempty.)
    xassert(!primary_trees.empty());
    return primary_trees.at(0).max_width;
}


Array<double> DedispersionConfig::make_channel_map() const
{
    long nchan = pow2(toplevel_tree_rank);
    long nfreq = this->get_total_nfreq();
    Array<double> channel_map({nchan+1}, af_rhost);
    
    // The channel_map defines the mapping between "tree" channels and frequency channels.
    // Given tree channel 0 <= n < ntree, the values (channel_map[n+1], channel_map[n])
    // define the edges of the tree channel in frequency space. (Note: channel_map is
    // monotonically decreasing, so channel_map[n+1] < channel_map[n].)
    //
    // There are two ways to implement this, the "simple" way and the "chime" method.
    // The difference is negligible (of order ~1e-5). We currently use the chime method, since
    // precise agreement with bonsai is helpful for debugging.
    //
    // However, the chime method has the following unfortunate property: delay_to_frequency(n)
    // is not equal to index_to_frequency(channel_map[n]). The former is preferred (and using
    // the latter may cause unit tests to fail!). For this reason (and because the simple
    // method is fewer lines of code), we may switch to the simple method in the future.
    
    for (long n = 0; n <= nchan; n++) {
        double freq = this->delay_to_frequency(n);
        double c = this->frequency_to_index(freq);

        // Method 1: "simple" method (currently disabled!)
        // channel_map.data[n] = this->frequency_to_index(freq);

        // Method 2: "chime" method.
        //
        // The entries are fractional frequency-channel indices, but NOT frequency_to_index()
        // of the tree-channel edges: within a frequency channel, an edge is placed at the
        // fraction of the channel measured in freq^(-2), not in frequency. This is what makes
        // the gridding kernel split a straddling frequency channel in proportion to dispersion
        // delay, the same rule as bonsai; see the dedispersion tex notes ("Tree gridding kernel").
        //
        // The two placements differ by at most ~3/8 of a channel's fractional width, i.e. ~1e-5
        // of a channel at CHIME/CHORD resolution, so anything that converts an entry back to a
        // frequency should use delay_to_frequency(n) rather than index_to_frequency(channel_map[n]).

        // The frequency channel containing the edge. Clamped so that the band top
        // (c == nfreq) resolves to the last channel, with fraction 1 below.
        long F = std::min(long(c), nfreq - 1);

        double nu0 = this->index_to_frequency(F);      // the channel's lower edge
        double nu1 = this->index_to_frequency(F+1);    // the channel's upper edge
        double x0 = 1.0 / (nu0 * nu0);
        double x1 = 1.0 / (nu1 * nu1);
        double x = 1.0 / (freq * freq);

        // Fraction of the channel lying below 'freq', measured in x. The clamp absorbs
        // roundoff in delay_to_frequency() and frequency_to_index(), which can put 'freq'
        // marginally outside [nu0, nu1] when the edge coincides with a channel boundary.
        double frac = (x0 - x) / (x0 - x1);
        frac = std::max(frac, 0.0);
        frac = std::min(frac, 1.0);

        channel_map.data[n] = double(F) + frac;
    }

    return channel_map;
}


void DedispersionConfig::test() const
{
    this->validate();
    
    double freq_lo = zone_freq_edges.front();
    double freq_hi = zone_freq_edges.back();
    double tot_nfreq = this->get_total_nfreq();
    double ntree = pow2(toplevel_tree_rank);
    
    // Test frequency_to_index / index_to_frequency at all zone boundaries.
    // E.g. if freq=zone_freq_edges[i], then index = sum_{j<i} zone_nfreq[j].
    double expected_index = 0;
    for (size_t i = 0; i < zone_freq_edges.size(); i++) {
        double freq = zone_freq_edges[i];
        double index = frequency_to_index(freq);
        xassert(fabs(index - expected_index) < 1.0e-4 * tot_nfreq);
        
        double freq2 = index_to_frequency(expected_index);
        xassert(fabs(freq - freq2) < 1.0e-4 * freq_hi);
        
        if (i < zone_nfreq.size())
            expected_index += zone_nfreq[i];
    }
    
    // Test delay_to_frequency / frequency_to_delay at endpoints.
    xassert(fabs(delay_to_frequency(0.0) - freq_hi) < 1.0e-4 * freq_hi);
    xassert(fabs(delay_to_frequency(ntree) - freq_lo) < 1.0e-4 * freq_hi);
    xassert(fabs(frequency_to_delay(freq_hi)) < 1.0e-4 * ntree);
    xassert(fabs(frequency_to_delay(freq_lo) - ntree) < 1.0e-4 * ntree);
    
    // Test that frequency_to_index and index_to_frequency are inverses.
    for (int i = 0; i < 10; i++) {
        double index = rand_uniform(0, tot_nfreq);
        double freq = index_to_frequency(index);
        double index2 = frequency_to_index(freq);
        xassert(fabs(index - index2) < 1.0e-4 * tot_nfreq);
        
        freq = rand_uniform(freq_lo, freq_hi);
        index = frequency_to_index(freq);
        double freq2 = index_to_frequency(index);
        xassert(fabs(freq - freq2) < 1.0e-4 * freq_hi);
    }
    
    // Test that delay_to_frequency and frequency_to_delay are inverses.
    for (int i = 0; i < 10; i++) {
        double delay = rand_uniform(0, ntree);
        double freq = delay_to_frequency(delay);
        double delay2 = frequency_to_delay(freq);
        xassert(fabs(delay - delay2) < 1.0e-4 * ntree);
        
        freq = rand_uniform(freq_lo, freq_hi);
        delay = frequency_to_delay(freq);
        double freq2 = delay_to_frequency(delay);
        xassert(fabs(freq - freq2) < 1.0e-4 * freq_hi);
    }
}


// Helper for DedispersionConfig::validate(): the "equal or halved" chain constraint shared by
// max_width, wt_dm_downsampling and wt_time_downsampling.
//
// All three are per-primary-tree quantities expressed in that primary tree's OWN samples, and
// primary tree i is downsampled by 2^i. So there are exactly two ways to scale one of them
// deliberately: hold it fixed in POST-downsampling samples (equal from one primary tree to the
// next, so the physical quantity doubles), or hold it fixed in PRE-downsampling samples
// (halved, so the physical quantity is constant). Anything else -- an INCREASE in particular --
// is almost always a mis-transcribed config rather than an intent.
//
// 'why' is the field-specific paragraph saying what else the rule buys. The shared framing is
// here so that the three messages cannot drift apart.
//
// Caller contract: every value has already been checked positive and a power of two. Note that
// if the predecessor's value is 1, the only legal successor is 1 -- halving would give 0, which
// the per-tree loop rejects.

static void _check_halving_chain(const std::vector<DedispersionConfig::PrimaryTree> &pts,
                                 const char *name,
                                 long DedispersionConfig::PrimaryTree::*field,
                                 const char *why)
{
    for (size_t ipri = 1; ipri < pts.size(); ipri++) {
        long w = pts.at(ipri).*field;
        long w_prev = pts.at(ipri-1).*field;

        if ((w == w_prev) || (2*w == w_prev))
            continue;

        stringstream ss;
        ss << "DedispersionConfig: primary tree " << ipri << " has " << name << "=" << w
           << ", but primary tree " << (ipri-1) << " has " << name << "=" << w_prev << "."
           << " A downsampled primary tree's " << name << " must either EQUAL its predecessor's"
           << " or be HALF of it.\n\n"
           << name << " is in that primary tree's own samples, and primary tree i is"
           << " downsampled by 2^i, so the two legal choices are the two ways of scaling it"
           << " deliberately: an equal " << name << " holds the quantity fixed in"
           << " POST-downsampling samples (so its physical size doubles per primary tree), and"
           << " a halved " << name << " holds it fixed in PRE-downsampling samples (so its"
           << " physical size is constant). Any other relation -- and an INCREASING " << name
           << " in particular -- is almost always a mis-transcribed config rather than an"
           << " intent.\n\n"
           << why;
        throw runtime_error(ss.str());
    }
}


// Helper for DedispersionConfig::_max_dm_reach(): DedispersionTree::ndm_out of tree (p,e), and
// log2 of its cell side 2^p * time_downsampling (in native samples). MIRRORS the
// DedispersionPlan constructor, where dd_rank = stage1_amb_rank - e, and dm_downsampling =
// time_downsampling = 2^ceil(dd_rank/2). (GpuBowtieGrouper asserts that _max_dm_reach() agrees
// with the plan's trees.)
static void _tree_cells(long toplevel_tree_rank, long p, long e, long &ndm_out, long &lg2_cell_side)
{
    long primary_tree_rank = p ? (toplevel_tree_rank - 1) : toplevel_tree_rank;
    long lg2_ds = ((primary_tree_rank - primary_tree_rank/2) - e + 1) / 2;
    ndm_out = pow2(primary_tree_rank - e - lg2_ds);
    lg2_cell_side = p + lg2_ds;
}


long DedispersionConfig::_max_dm_reach() const
{
    long ret = constants::bowtie_max_dm_reach;

    // A DM seam joins trees (p,e) and (p+1,e). Every tree (p,e) with p+1 < num_primary_trees()
    // has such a neighbour, since validate() requires num_early_triggers to be non-decreasing
    // across primary trees.
    for (long p = 0; p+1 < num_primary_trees(); p++) {
        for (long e = 0; e <= primary_trees.at(p).num_early_triggers; e++) {
            long ndm_fine, lg2_fine, ndm_coarse, lg2_coarse;
            _tree_cells(toplevel_tree_rank, p, e, ndm_fine, lg2_fine);
            _tree_cells(toplevel_tree_rank, p+1, e, ndm_coarse, lg2_coarse);

            long fac = pow2(lg2_coarse - lg2_fine);   // ratio of cell sides, 1 or 2
            ret = std::min(ret, std::min(ndm_fine / fac, ndm_coarse));
        }
    }

    return ret;
}


// Helper for DedispersionConfig::validate(): the grouper_* params are either all zero (no
// grouper), or valid. Called last, since _max_dm_reach() assumes valid primary_trees.
static void _validate_grouper_params(const DedispersionConfig &c)
{
    bool all_zero = (c.grouper_snr_threshold == 0) && (c.grouper_dm_reach == 0)
        && (c.grouper_waist_bins == 0) && (c.grouper_max_events_per_beam == 0);

    if (all_zero)
        return;

    long R = c.grouper_dm_reach;
    long W = c.grouper_waist_bins;
    long K = c.grouper_max_events_per_beam;
    float tau = float(c.grouper_snr_threshold);   // the grouper compares S/N in float32

    bool in_range = std::isfinite(tau) && (tau > 0.0f)
        && (R >= 0) && (R <= constants::bowtie_max_dm_reach)
        && (W >= 0) && (W <= constants::bowtie_max_waist_bins)
        && (K >= 1) && (K <= constants::bowtie_max_events);

    if (!in_range) {
        stringstream ss;
        ss << "DedispersionConfig: the grouper_* params must be either all zero (no grouper), or all valid:"
           << " grouper_snr_threshold > 0 (got " << c.grouper_snr_threshold << "),"
           << " 0 <= grouper_dm_reach <= " << constants::bowtie_max_dm_reach << " (got " << R << "),"
           << " 0 <= grouper_waist_bins <= " << constants::bowtie_max_waist_bins << " (got " << W << "),"
           << " 1 <= grouper_max_events_per_beam <= " << constants::bowtie_max_events << " (got " << K << ")";
        throw runtime_error(ss.str());
    }

    long rmax = c._max_dm_reach();

    if (R > rmax) {
        stringstream ss;
        ss << "DedispersionConfig: grouper_dm_reach=" << R << " is too large for this config's DM seams"
           << " (the largest allowed value is " << rmax << "). At a DM seam between trees"
           << " (primary_tree_index, early_trigger_level) = (p,e) and (p+1,e), the finer tree needs at"
           << " least fac*grouper_dm_reach rows, and the coarser tree at least grouper_dm_reach, where"
           << " fac = 1 or 2 is the ratio of their cell sizes.";
        throw runtime_error(ss.str());
    }

    Dtype f16 = Dtype::from_str("float16");
    Dtype f32 = Dtype::from_str("float32");

    if ((c.dtype != f16) && (c.dtype != f32))
        throw runtime_error("DedispersionConfig: the grouper needs dtype float16 or float32");

    if (c.beams_per_batch > constants::cuda_max_y_blocks) {
        stringstream ss;
        ss << "DedispersionConfig: the grouper needs beams_per_batch <= " << constants::cuda_max_y_blocks
           << " (got " << c.beams_per_batch << ")";
        throw runtime_error(ss.str());
    }

    long ntrees = 0;
    for (const DedispersionConfig::PrimaryTree &pt: c.primary_trees)
        ntrees += 1 + pt.num_early_triggers;

    if (ntrees > constants::bowtie_max_trees) {
        stringstream ss;
        ss << "DedispersionConfig: the grouper supports at most " << constants::bowtie_max_trees
           << " dedispersion trees (got " << ntrees << ")";
        throw runtime_error(ss.str());
    }
}


void DedispersionConfig::validate() const
{
    // Check that all members have been initialized.
    xassert(toplevel_tree_rank > 0);
    xassert(primary_trees.size() > 0);
    xassert(time_samples_per_chunk > 0);
    xassert(time_sample_ms > 0);
    xassert(beams_per_gpu > 0);
    xassert(beams_per_batch > 0);
    xassert(num_active_batches > 0);

    xassert_le(toplevel_tree_rank, constants::max_tree_rank);
    xassert_le(num_primary_trees(), constants::max_primary_trees);

    // Validate zone_nfreq and zone_freq_edges.
    xassert(zone_nfreq.size() > 0);
    xassert(zone_freq_edges.size() == zone_nfreq.size() + 1);
    
    for (size_t i = 0; i < zone_nfreq.size(); i++)
        xassert(zone_nfreq[i] > 0);
    
    for (size_t i = 0; i+1 < zone_freq_edges.size(); i++) {
        xassert(zone_freq_edges[i] > 0.0);
        xassert(zone_freq_edges[i] < zone_freq_edges[i+1]);
    }

    // Note: calling get_nelts_per_segment() checks 'dtype' for validity.
    int nelts_per_segment = this->get_nelts_per_segment();
    int min_nt = nelts_per_segment * pow2(num_primary_trees()-1);

    if (time_samples_per_chunk % min_nt) {
        stringstream ss;
        ss << "DedispersionConfig: time_samples_per_chunk=" << time_samples_per_chunk
           << " must be a multiple of " << min_nt
           << " (this value depends on dtype and the number of primary trees)";
        throw runtime_error(ss.str());
    }

    // GPU configuration.
    xassert_divisible(beams_per_gpu, beams_per_batch);  // assumed for convenience
    xassert_le(num_active_batches * beams_per_batch, beams_per_gpu);
    xassert_ge(max_gpu_clag, 0);
    xassert_ge(future_write_max_samples, 0);

    // Validate frequency_subband_counts. (Its interaction with the early triggers is
    // checked after the primary_trees loop below, where num_early_triggers is known good.)
    FrequencySubbands::validate_subband_counts(frequency_subband_counts);

    // Validate primary_trees.
    for (long ipri = 0; ipri < num_primary_trees(); ipri++) {
        const PrimaryTree &pt = primary_trees.at(ipri);

        long primary_tree_rank = ipri ? (toplevel_tree_rank-1) : (toplevel_tree_rank);
        long stage1_dd_rank = primary_tree_rank / 2;

        // Primary tree ipri expands into early-trigger trees with early_trigger_level =
        // 1..num_early_triggers, of rank (primary_tree_rank - et_level). Every early-trigger
        // tree must be no smaller than the stage1 tree, i.e. num_early_triggers <=
        // primary_tree_rank - stage1_dd_rank. Note primary_tree_rank - stage1_dd_rank =
        // ceil(primary_tree_rank/2), which for odd primary_tree_rank is one MORE than
        // stage1_dd_rank -- so do not write 'num_early_triggers < stage1_dd_rank' here
        // (that rejects the largest legal value, which make_random() can emit for odd
        // primary_tree_rank).
        xassert(pt.num_early_triggers >= 0);
        xassert_le(pt.num_early_triggers, primary_tree_rank - stage1_dd_rank);

        xassert(pt.max_width > 0);
        xassert(pt.wt_dm_downsampling > 0);
        xassert(pt.wt_time_downsampling > 0);

        xassert(is_power_of_two(pt.max_width));
        xassert(is_power_of_two(pt.wt_dm_downsampling));
        xassert(is_power_of_two(pt.wt_time_downsampling));

        xassert_le(pt.max_width, constants::max_pf_width);

        // Smallest rank of any tree in this primary tree's family (the earliest
        // trigger has early_trigger_level = num_early_triggers).
        long min_rank = primary_tree_rank - pt.num_early_triggers;

        if (pt.wt_dm_downsampling > pow2(min_rank)) {
            stringstream ss;
            ss << "DedispersionConfig: wt_dm_downsampling[" << ipri << "]=" << pt.wt_dm_downsampling
               << " must be <= " << pow2(min_rank) << ". This upper bound is set by the smallest"
               << " tree at primary_tree_index=" << ipri << " (i.e. the earliest trigger).";
            throw runtime_error(ss.str());
        }

        // NOTE there is no {dm,time}_downsampling here. Neither is a config field: the
        // DedispersionPlan constructor pins both to pow2(dd_rank1), and dd_rank1 varies
        // WITHIN a primary-tree family (early-trigger trees are smaller), so no single
        // per-primary-tree value could be right for all of them. See
        // DedispersionTree::dm_downsampling and ::time_downsampling.

        // wt_time_downsampling has the same lower bound as wt_dm_downsampling, for the same
        // reason: the tree's own time_downsampling is pow2(dd_rank1), and the
        // DedispersionPlan constructor requires wt_time_downsampling to be at least that.
        //
        // This is NOT only a range check. The plan constructor computes
        // nt_out = xdiv(nt_ds, time_downsampling), and what makes that division exact is the
        // chain time_downsampling <= wt_time_downsampling <= nt_ds with all three powers of
        // two. Without this rule a bad config dies inside xdiv() with a bare assert.
        //
        // The bound is tightest at early_trigger_level=0 (the largest dd_rank in the
        // family), so one check per primary tree suffices.

        long et0_dd_rank = primary_tree_rank - stage1_dd_rank;
        long min_wt_ds = pow2((et0_dd_rank + 1) / 2);

        if (pt.wt_time_downsampling < min_wt_ds) {
            stringstream ss;
            ss << "DedispersionConfig: wt_time_downsampling[" << ipri << "]=" << pt.wt_time_downsampling
               << " must be >= " << min_wt_ds << ", the time_downsampling of the"
               << " early_trigger_level=0 tree at primary_tree_index=" << ipri
               << " (= 2^ceil(dd_rank/2) of that tree, which is fixed by the GPU kernel's warp"
               << " geometry and is not choosable in the config file).";
            throw runtime_error(ss.str());
        }
    }

    // Constraints coupling per-primary-tree quantities ACROSS primary trees. Like the checks
    // below, these are config-authoring errors, so they throw with an explanatory message
    // (following the wt_dm_downsampling precedent above) rather than a bare xassert.
    //
    // Placement: AFTER the loop, which has already established that every value is a positive
    // power of two (and every num_early_triggers is in range), so these checks can compare
    // neighbours without re-validating them.

    _check_halving_chain(primary_trees, "max_width", &PrimaryTree::max_width,
        "It is also load-bearing. nprofiles = 1 + 3*log2(max_width), and the peak-finding"
        " kernel bank for a given max_width is a PREFIX of the bank for twice that width, so"
        " this rule is what makes every downsampled primary tree's profile set a subset of"
        " primary tree 0's. That containment is what lets a downsampled tree's variance map be"
        " obtained from tree 0's by selecting rows (notes/variance_map.tex, appendix \"Variance"
        " maps of a config's trees are row-restrictions of one another\", Proposition 2). With"
        " an increasing max_width, a downsampled tree would search profiles that tree 0 does"
        " not, and no such row selection would exist.");

    _check_halving_chain(primary_trees, "wt_dm_downsampling", &PrimaryTree::wt_dm_downsampling,
        "wt_dm_downsampling sets the DM resolution of the weights array that normalizes"
        " dedispersion SNR: the DedispersionPlan constructor computes"
        " ndm_wt = 2^tree_rank / wt_dm_downsampling. Adjacent primary trees search adjacent DM"
        " ranges, so the rule is what keeps that resolution a deliberate function of the"
        " primary tree index rather than an accident of transcription.");

    _check_halving_chain(primary_trees, "wt_time_downsampling", &PrimaryTree::wt_time_downsampling,
        "wt_time_downsampling sets the time resolution of the same weights array (the"
        " DedispersionPlan constructor computes nt_wt = nt_ds / wt_time_downsampling), and the"
        " same argument applies.");

    // Constraint coupling num_early_triggers across primary trees. Same shape as the three
    // chains above, but the step is +1 rather than a halving, so it does not share their
    // helper.

    for (long ipri = 1; ipri < num_primary_trees(); ipri++) {
        long e = primary_trees.at(ipri).num_early_triggers;
        long e_prev = primary_trees.at(ipri-1).num_early_triggers;

        if ((e == e_prev) || (e == e_prev + 1))
            continue;

        stringstream ss;
        ss << "DedispersionConfig: primary tree " << ipri << " has num_early_triggers=" << e
           << ", but primary tree " << (ipri-1) << " has num_early_triggers=" << e_prev << "."
           << " A downsampled primary tree's num_early_triggers must either EQUAL its"
           << " predecessor's, or be ONE MORE.\n\n"
           << "An early trigger at level L searches a frequency band 2^L times narrower, so it"
           << " fires after 2^L times less dispersion delay. Primary tree i's DM range tops out"
           << " at 2^(toplevel_tree_rank + i) input samples of delay (2^toplevel_tree_rank at"
           << " i=0), so its EARLIEST trigger fires at"
           << " 2^(toplevel_tree_rank + i - num_early_triggers[i]). The two legal steps are"
           << " therefore the two deliberate choices: an equal num_early_triggers holds the"
           << " NUMBER of triggers fixed (and doubles the trigger latency at each primary"
           << " tree), and one more holds the LATENCY fixed. Any other step makes the latency"
           << " jump by a factor of four or more, or run backwards -- a higher-DM range"
           << " triggering sooner than the lower-DM range below it -- which is almost always a"
           << " mis-transcribed config rather than an intent.";
        throw runtime_error(ss.str());
    }

    // Constraints coupling frequency_subband_counts to the early triggers. These are
    // config-authoring errors, so they throw with an explanatory message (following the
    // wt_dm_downsampling precedent above) rather than a bare xassert.
    //
    // Placement: AFTER the loop, so num_early_triggers has been range-checked before
    // 'max_net' is computed from it.

    long pf_rank = long(frequency_subband_counts.size()) - 1;
    long max_net = 0;

    // Largest early_trigger_level any tree of this config will use. Note et_level runs over
    // [0, num_early_triggers] INCLUSIVE, so the largest is max_net itself.
    for (const PrimaryTree &pt: primary_trees)
        max_net = std::max(max_net, pt.num_early_triggers);

    // Check 1. An early-trigger tree at level L searches a band 2^L times narrower, and its
    // subband levels are the config's truncated by L levels, so the truncation must be in
    // range.
    if (pf_rank < max_net) {
        stringstream ss;
        ss << "DedispersionConfig: frequency_subband_counts has pf_rank=" << pf_rank
           << " (length " << frequency_subband_counts.size() << "), but some primary tree"
           << " declares num_early_triggers=" << max_net << ". An early trigger at level L"
           << " truncates the subband counts by L levels, so pf_rank >= num_early_triggers"
           << " is required.";
        throw runtime_error(ss.str());
    }

    // Check 2. Every tree needs pf_rank <= dd_rank1, where dd_rank1 = ceil(dd_rank/2) is the
    // GPU kernel's second-stage rank -- otherwise a level-0 subband would be narrower than
    // one second-stage register (see CoalescedDdKernel2.hpp).
    //
    // The minimum of dd_rank1 over the config is attained at early_trigger_level=0: the
    // difference f(et) = dd_rank1(et) - pf_rank(et) is nondecreasing in et, since each step
    // decreases dd_rank1 by 0 or 1 while the truncation decreases pf_rank by exactly 1. And
    // over primary trees it is attained at ipri>0, where primary_tree_rank is one smaller.
    // So the closed form below (= ceil(primary_tree_rank/4) at the smallest primary tree)
    // covers every tree of the config.

    long min_dd_rank1 = (toplevel_tree_rank + ((num_primary_trees() > 1) ? 2 : 3)) / 4;

    if (pf_rank > min_dd_rank1) {
        stringstream ss;
        ss << "DedispersionConfig: frequency_subband_counts has pf_rank=" << pf_rank
           << ", but the smallest dedispersion tree in this config has second-stage rank"
           << " dd_rank1=" << min_dd_rank1 << ", and pf_rank <= dd_rank1 is required. Either"
           << " shorten frequency_subband_counts, or increase toplevel_tree_rank (which is"
           << " currently " << toplevel_tree_rank << ").";
        throw runtime_error(ss.str());
    }

    // Check 3. The early-trigger tree at level L searches the band that
    // frequency_subband_counts[pf_rank - L] provides, and that band is a strict sub-range of
    // the toplevel band -- so it must already be one of the config's bands, or the early
    // trigger would ADD a subband the config never asked to search. The et_level values used
    // across all trees are exactly [0, max_net], so the levels truncation can land on are
    // exactly [pf_rank - max_net, pf_rank]. (Level pf_rank itself needs no check:
    // validate_subband_counts() already requires a count of 1 there.)
    //
    // Checks 1 and 3 together are exactly FrequencySubbands::can_early_trigger() for every
    // et_level this config can produce.

    for (long level = pf_rank - max_net; level < pf_rank; level++) {
        if (frequency_subband_counts.at(level) >= 1)
            continue;
        stringstream ss;
        ss << "DedispersionConfig: frequency_subband_counts[" << level << "]=0, but this"
           << " config declares early triggers (largest num_early_triggers is " << max_net
           << "). The early-trigger tree at early_trigger_level=" << (pf_rank - level)
           << " searches exactly the band that frequency_subband_counts[" << level << "]"
           << " would provide, so that count must be at least 1. (A config which searches"
           << " only the full band cannot declare early triggers without also declaring the"
           << " sub-bands its early-trigger trees will search.)";
        throw runtime_error(ss.str());
    }

    // Last, since the grouper checks assume that everything above is valid.
    _validate_grouper_params(*this);
}


void DedispersionConfig::to_yaml(YAML::Emitter &emitter, bool verbose) const
{
    this->validate();

    emitter << YAML::BeginMap;

    // ---- Frequency channels ----

    if (verbose) {
        stringstream ss;
        ss << "Frequency channels. The observed frequency band is divided into \"zones\".\n";
        ss << "Within each zone, all frequency channels have the same width, but the\n";
        ss << "channel width may differ between zones.\n";
        ss << "  zone_nfreq: number of frequency channels in each zone.\n";
        ss << "  zone_freq_edges: frequency band edges in MHz.\n";
        ss << "For example:\n";
        ss << "  zone_nfreq: [N]      zone_freq_edges: [400,800]      one zone, channel width (400/N) MHz\n";
        ss << "  zone_nfreq: [2*N,N]  zone_freq_edges: [400,600,800]  width (100/N), (200/N) MHz in lower/upper band\n";
        ss << "\n";
        ss << "In this config, we have:\n";
        ss << "  Total frequency channels: " << get_total_nfreq() << "\n";
        ss << "  Channel widths (MHz): [ ";
        for (size_t i = 0; i < zone_nfreq.size(); i++) {
            double width = (zone_freq_edges[i+1] - zone_freq_edges[i]) / zone_nfreq[i];
            ss << (i ? ", " : "") << width;
        }
        ss << " ]";
        emitter << YAML::Comment(ss.str()) << YAML::Newline << YAML::Newline;
    }

    emitter << YAML::Key << "zone_nfreq"
            << YAML::Value << YAML::Flow << YAML::BeginSeq;
    for (long n: zone_nfreq)
        emitter << n;
    emitter << YAML::EndSeq;


    emitter << YAML::Key << "zone_freq_edges"
            << YAML::Value << YAML::Flow << YAML::BeginSeq;
    for (double freq: zone_freq_edges)
        emitter << freq;
    emitter << YAML::EndSeq;

    if (verbose)
        emitter << YAML::Newline << YAML::Newline << YAML::Comment("Time sample length in milliseconds.");

    emitter << YAML::Key << "time_sample_ms" << YAML::Value << time_sample_ms;

    // ---- Core dedispersion parameters ----

    if (verbose) {
        stringstream ss;
        ss << "Core dedispersion parameters.\n";
        ss << "The number of \"tree\" channels is ntree = 2^toplevel_tree_rank.\n";
        ss << "The first primary tree (p=0) searches delay range [0, 2^toplevel_tree_rank] time samples.\n";
        ss << "Downsampled primary trees (p > 0) downsample in time by 2^p, to search beyond the diagonal DM.\n";
        ss << "In this config, the following DM ranges are searched by each primary tree:";

        for (long p = 0; p < num_primary_trees(); p++) {
            long delay_lo = (p == 0) ? 0 : pow2(toplevel_tree_rank + p - 1);
            long delay_hi = pow2(toplevel_tree_rank + p);
            double dm_lo = delay_lo * this->dm_per_unit_delay();
            double dm_hi = delay_hi * this->dm_per_unit_delay();
            double dt = time_sample_ms * pow2(p);

            ss << fixed << setprecision(1)
               << "\n   p=" << p << ": " << dt << " ms samples, "
               << "max delay " << (1.0e-3 * delay_hi * time_sample_ms) << " seconds, "
               << "DM range [" << dm_lo << ", " << dm_hi << "] pc/cm^3";
        }

        emitter << YAML::Newline << YAML::Newline << YAML::Comment(ss.str()) << YAML::Newline << YAML::Newline;
    }

    emitter << YAML::Key << "toplevel_tree_rank" << YAML::Value << toplevel_tree_rank;

    if (verbose)
        emitter << YAML::Newline;

    emitter << YAML::Key << "time_samples_per_chunk" << YAML::Value << time_samples_per_chunk;

    emitter << YAML::Key << "dtype" << YAML::Value << dtype.str();
    if (verbose)
        emitter << YAML::Comment("can be either float32 or float16");

    // ---- Frequency subbands ----

    if (verbose) {
        double freq_lo = zone_freq_edges.front();
        double freq_hi = zone_freq_edges.back();

        FrequencySubbands fs(frequency_subband_counts, freq_lo, freq_hi);
        stringstream ss;

        ss << "Frequency subbands: can improve SNR for bursts that don't span the full frequency range.\n"
           << "This is a length-(pf_rank+1) vector containing the number of frequency subbands at each level.\n"
           << "To disable subbands and only search the full frequency band, set to [1].\n"
           << "For a tool for creating frequency_subband_counts, see 'python -m pirate_frb dev make_subbands --help'.\n"
           << "Note: these are the 'top-level' frequency subbands; fewer subbands may be searched in individual trees.\n"
           << "If any primary tree declares early triggers, then the counts at the levels those triggers truncate to\n"
           << "must be nonzero: an early-trigger tree searches a sub-band of the full band, and can only search bands\n"
           << "which this config already declares.\n"
           << "In this config, there are " << fs.N << " top-level frequency subband(s):";

        fs.show_compact(ss);

        emitter << YAML::Newline << YAML::Newline << YAML::Comment(ss.str()) << YAML::Newline << YAML::Newline;
    }

    emitter << YAML::Key << "frequency_subband_counts"
            << YAML::Value << YAML::Flow << YAML::BeginSeq;
    for (long n: frequency_subband_counts)
        emitter << n;
    emitter << YAML::EndSeq;

    // ---- Primary trees ----

    if (verbose) {
        emitter << YAML::Newline << YAML::Newline << YAML::Comment(
            "Primary trees: one entry per DM range searched, ordered from low to high DM\n"
            "(see the DM ranges in the comment above). Each primary tree is expanded into\n"
            "(num_early_triggers+1) dedispersion trees: the main full-band tree, plus one\n"
            "early-trigger tree for each early_trigger_level = 1..num_early_triggers. Early triggers\n"
            "search a high-frequency subset of the band at reduced latency.\n"
            "max_width and the two wt_* factors must be powers of two; num_early_triggers is an\n"
            "ordinary count.\n"
            "  num_early_triggers: number of early triggers (required, can be zero)\n"
            "  max_width: max width of peak-finding kernel, in \"tree\" time samples (required)\n"
            "  wt_dm_downsampling: DM downsampling factor of weights array (required)\n"
            "  wt_time_downsampling: time downsampling factor of weights array (required)\n"
            "Both wt_* factors must be >= 2^ceil(dd_rank/2) of this primary tree's largest tree, which is\n"
            "the {dm,time}_downsampling of the coarse-grained OUTPUT array. Those two are NOT settable:\n"
            "they are fixed by the GPU kernel's warp geometry and differ between the trees of one primary\n"
            "tree (early-trigger trees are smaller). The values chosen are reported per tree in the\n"
            "dedispersion plan yaml."
        ) << YAML::Newline << YAML::Newline;
    }

    emitter << YAML::Key << "primary_trees"
            << YAML::Value
            << YAML::BeginSeq;

    for (long p = 0; p < num_primary_trees(); p++) {
        const PrimaryTree &pt = primary_trees.at(p);

        emitter
            << YAML::Flow
            << YAML::BeginMap
            << YAML::Key << "num_early_triggers" << YAML::Value << pt.num_early_triggers
            << YAML::Key << "max_width" << YAML::Value << pt.max_width
            << YAML::Key << "wt_dm_downsampling" << YAML::Value << pt.wt_dm_downsampling
            << YAML::Key << "wt_time_downsampling" << YAML::Value << pt.wt_time_downsampling
            << YAML::EndMap;

        // In verbose mode, show the early-trigger frequencies (highest early_trigger_level =
        // earliest trigger first, matching the order of trees in the DedispersionPlan).
        if (verbose && (pt.num_early_triggers > 0)) {
            stringstream ss;
            ss << fixed << setprecision(1) << "p=" << p << ": early triggers at ";
            for (long et_level = pt.num_early_triggers; et_level > 0; et_level--) {
                double freq = this->delay_to_frequency(pow2(toplevel_tree_rank - et_level));
                ss << freq << ((et_level > 1) ? ", " : " MHz");
            }
            emitter << YAML::Comment(ss.str());
        }
    }

    emitter << YAML::EndSeq;

    // ---- GPU configuration ----

    if (verbose)
        emitter << YAML::Newline << YAML::Newline << YAML::Comment("GPU configuration.") << YAML::Newline;

    emitter << YAML::Key << "beams_per_gpu" << YAML::Value << beams_per_gpu;

    if (verbose)
        emitter << YAML::Newline;

    emitter << YAML::Key << "beams_per_batch" << YAML::Value << beams_per_batch;

    if (verbose)
        emitter << YAML::Newline;

    emitter << YAML::Key << "num_active_batches" << YAML::Value << num_active_batches;

    if (verbose)
        emitter << YAML::Newline;

    emitter << YAML::Key << "future_write_max_samples" << YAML::Value << future_write_max_samples;

    if (verbose)
        emitter << YAML::Comment("max samples a WriteFiles request may extend into the future (0 = no future writes)");

    // The grouper keys are emitted only if the config has a grouper, so that a config without
    // one serializes exactly as it did before these keys existed (and stays readable by older
    // builds, whose from_yaml() rejects unknown keys).
    if (has_grouper()) {
        if (verbose)
            emitter << YAML::Newline;
        emitter << YAML::Key << "grouper_snr_threshold" << YAML::Value << grouper_snr_threshold;
        emitter << YAML::Key << "grouper_dm_reach" << YAML::Value << grouper_dm_reach;
        if (verbose)
            emitter << YAML::Comment("bowtie reach, in DM rows of each tree");
        emitter << YAML::Key << "grouper_waist_bins" << YAML::Value << grouper_waist_bins;
        if (verbose)
            emitter << YAML::Comment("bowtie waist, in time columns of each tree");
        emitter << YAML::Key << "grouper_max_events_per_beam" << YAML::Value << grouper_max_events_per_beam;
        if (verbose)
            emitter << YAML::Comment("per beam, per chunk");
    }

    if (max_gpu_clag < 10000) {
        if (verbose)
            emitter << YAML::Newline;
        emitter << YAML::Key << "max_gpu_clag" << YAML::Value << max_gpu_clag;
        if (verbose)
            emitter << YAML::Comment("for testing: limit on-gpu ring buffers (default 10000 = disabled)");
    }

    emitter << YAML::EndMap;
}


string DedispersionConfig::to_yaml_string(bool verbose) const
{
    YAML::Emitter emitter;
    this->to_yaml(emitter, verbose);
    return emitter.c_str();
}


// -------------------------------------------------------------------------------------------------


// static member function
DedispersionConfig DedispersionConfig::from_yaml(const string &filename)
{
    YamlFile f = YamlFile::from_file(filename);
    return DedispersionConfig::from_yaml(f);
}


// static member function
DedispersionConfig DedispersionConfig::from_yaml_string(const string &yaml_string)
{
    YamlFile f = YamlFile::from_string(yaml_string, "<dedispersion config string>");
    return DedispersionConfig::from_yaml(f);
}


// static member function
DedispersionConfig DedispersionConfig::from_yaml(const YamlFile &f)
{
    // Detect old config syntax and give targeted errors.
    if (f.has_key("tree_rank")) {
        stringstream ss;
        ss << f.name << ": key 'tree_rank' is from an old config syntax -- it has been"
           << " renamed to 'toplevel_tree_rank' (same meaning).";
        throw runtime_error(ss.str());
    }

    // (These keys were replaced by 'primary_trees' -- one entry per DM range, with
    // early triggers folded in as 'num_early_triggers'.)
    for (const char *k: { "peak_finding_params", "early_triggers", "num_downsampling_levels" }) {
        if (f.has_key(k)) {
            stringstream ss;
            ss << f.name << ": key '" << k << "' is from an old config syntax. The keys"
               << " 'peak_finding_params', 'early_triggers', and 'num_downsampling_levels'"
               << " have been replaced by 'primary_trees' -- see configs/dedispersion/*.yml"
               << " for examples of the new syntax.";
            throw runtime_error(ss.str());
        }
    }

    DedispersionConfig ret;

    ret.zone_nfreq = f.get_vector<long> ("zone_nfreq");
    ret.zone_freq_edges = f.get_vector<double> ("zone_freq_edges");
    ret.time_sample_ms = f.get_scalar<double> ("time_sample_ms");
    ret.toplevel_tree_rank = f.get_scalar<long> ("toplevel_tree_rank");
    ret.time_samples_per_chunk = f.get_scalar<long> ("time_samples_per_chunk");
    ret.dtype = Dtype::from_str(f.get_scalar<string> ("dtype"));
    ret.beams_per_gpu = f.get_scalar<long> ("beams_per_gpu");
    ret.beams_per_batch = f.get_scalar<long> ("beams_per_batch");
    ret.num_active_batches = f.get_scalar<long> ("num_active_batches");
    ret.future_write_max_samples = f.get_scalar<long> ("future_write_max_samples");  // required (no default)
    ret.max_gpu_clag = f.get_scalar<long> ("max_gpu_clag", 10000);

    // Optional: a config file without these keys has no grouper.
    ret.grouper_snr_threshold = f.get_scalar<double> ("grouper_snr_threshold", 0.0);
    ret.grouper_dm_reach = f.get_scalar<long> ("grouper_dm_reach", 0);
    ret.grouper_waist_bins = f.get_scalar<long> ("grouper_waist_bins", 0);
    ret.grouper_max_events_per_beam = f.get_scalar<long> ("grouper_max_events_per_beam", 0);

    ret.frequency_subband_counts = f.get_vector<long> ("frequency_subband_counts");

    YamlFile pts = f["primary_trees"];

    for (long i = 0; i < pts.size(); i++) {
        YamlFile p = pts[i];
        PrimaryTree pt;
        // '{dm,time}_downsampling' were REMOVED from the config file. Probe for them by
        // name, so an older config gets an explanation rather than
        // check_for_invalid_keys()'s generic "unexpected key(s)" -- both were long-standing
        // fields, so configs in the wild all have them.
        for (const char *removed: { "dm_downsampling", "time_downsampling" }) {
            if (!p.has_key(removed))
                continue;
            stringstream ss;
            ss << "DedispersionConfig: primary_trees[" << i << "] has a '" << removed
               << "' field, which was REMOVED from the config file. The coarse-grained output"
               << " array's downsampling factors are fixed by the GPU kernel's warp geometry"
               << " (both equal 2^ceil(dd_rank/2)) and differ between the trees of one primary"
               << " tree, so they now live on the tree instead. Delete the field. The values"
               << " the dedisperser chose are still reported per tree in the dedispersion plan"
               << " yaml, as 'dm_downsampling' and 'time_downsampling'.";
            throw runtime_error(ss.str());
        }

        pt.num_early_triggers = p.get_scalar<long> ("num_early_triggers");
        pt.max_width = p.get_scalar<long> ("max_width");
        pt.wt_dm_downsampling = p.get_scalar<long> ("wt_dm_downsampling");
        pt.wt_time_downsampling = p.get_scalar<long> ("wt_time_downsampling");
        ret.primary_trees.push_back(pt);
        p.check_for_invalid_keys();
    }

    f.check_for_invalid_keys();

    ret.validate();
    return ret;
}

// Helper for DedispersionConfig::emit_cpp()
ostream &operator<<(ostream &os, const DedispersionConfig::PrimaryTree &pt)
{
    os << "{"
       << pt.num_early_triggers << ","
       << pt.max_width << ","
       << pt.wt_dm_downsampling << ","
       << pt.wt_time_downsampling
       << "}";

    return os;
}

// Emit C++ code to initialize this DedispersionConfig.
// (Sometimes convenient in unit tests.)
void DedispersionConfig::emit_cpp(ostream &os, const char *name, int indent) const
{
    stringstream ss;
    for (int i = 0; i < indent; i++)
        ss << " ";
    ss << name << ".";
    string s = ss.str();

    os << s << "zone_nfreq = " << ksgpu::brace_str(zone_nfreq) << ";\n"
       << s << "zone_freq_edges = " << ksgpu::brace_str(zone_freq_edges) << ";\n"
       << s << "time_sample_ms = " << time_sample_ms << ";\n"
       << s << "toplevel_tree_rank = " << toplevel_tree_rank << ";\n"
       << s << "time_samples_per_chunk = " << time_samples_per_chunk << ";\n"
       << s << "dtype = Dtype::from_str(" << dtype.str() << ");\n"
       << s << "frequency_subband_counts = " << ksgpu::brace_str(frequency_subband_counts) << ";\n"
       << s << "primary_trees = " << ksgpu::brace_str(primary_trees) << ";\n"
       << s << "beams_per_gpu = " << beams_per_gpu << ";\n"
       << s << "beams_per_batch = " << beams_per_batch << ";\n"
       << s << "num_active_batches = " << num_active_batches << ";\n";

    if (future_write_max_samples > 0)
        os << s << "future_write_max_samples = " << future_write_max_samples << ";\n";

    if (has_grouper()) {
        os << s << "grouper_snr_threshold = " << grouper_snr_threshold << ";\n"
           << s << "grouper_dm_reach = " << grouper_dm_reach << ";\n"
           << s << "grouper_waist_bins = " << grouper_waist_bins << ";\n"
           << s << "grouper_max_events_per_beam = " << grouper_max_events_per_beam << ";\n";
    }

    if (max_gpu_clag < 10000)
        os << s << "max_gpu_clag = " << max_gpu_clag << ";\n";
}


// Helper for DedispersionConfig::make_random(): draws a chain of log2-values L[0..n-1] with
//
//     L[i] in {L[i-1], L[i-1]-1}      and      lo[i] <= L[i] <= hi[i],
//
// i.e. validate()'s "equal or halved" rule (see _check_halving_chain) written in log2 space.
// wt_dm_downsampling and wt_time_downsampling therefore CANNOT be drawn independently per
// primary tree, which is what this function exists for.
//
// The forward draw never gets stuck, PROVIDED A[i] <= B[i] for every i, where
//
//     A[i] = max_{j>=i} lo[j]            (L is non-increasing, so L[i] >= L[j] >= lo[j])
//     B[i] = min_{j>=i} (hi[j] + j - i)  (steps are 0 or -1, so L[j] >= L[i] - (j-i))
//
// Proof: given L[i-1] in [A[i-1], B[i-1]], we have L[i-1] >= A[i-1] >= A[i], and
// B[i-1] = min(hi[i-1], B[i]+1) <= B[i]+1 gives L[i-1]-1 <= B[i]. So "hold" always clears the
// LOWER bound and "halve" always clears the UPPER one; and when hold fails (L[i-1] > B[i]),
// halve clears both, since L[i-1] >= B[i]+1 >= A[i]+1.
//
// The xassert on A[i] <= B[i] is a tripwire, not a filter: the CALLER is responsible for
// handing over ranges that admit a chain at all. For wt_time_downsampling that is exactly what
// the Tinner chain in the key draw buys -- see the comment there.
static vector<long> _draw_halving_chain(const vector<long> &lo, const vector<long> &hi)
{
    long n = long(lo.size());
    xassert_eq(n, long(hi.size()));
    xassert_gt(n, 0);

    vector<long> A(n), B(n);
    A.at(n-1) = lo.at(n-1);
    B.at(n-1) = hi.at(n-1);

    for (long i = n-2; i >= 0; i--) {
        A.at(i) = std::max(lo.at(i), A.at(i+1));
        B.at(i) = std::min(hi.at(i), B.at(i+1) + 1);
    }

    vector<long> ret(n);

    for (long i = 0; i < n; i++) {
        xassert_le(A.at(i), B.at(i));

        if (i == 0) {
            ret.at(0) = rand_int(A.at(0), B.at(0) + 1);
            continue;
        }

        bool hold_ok = (ret.at(i-1) <= B.at(i));       // >= A[i] is automatic
        bool halve_ok = (ret.at(i-1) - 1 >= A.at(i));  // <= B[i] is automatic
        xassert(hold_ok || halve_ok);

        ret.at(i) = (hold_ok && halve_ok) ? (ret.at(i-1) - rand_int(0,2))
                  : (hold_ok ? ret.at(i-1) : (ret.at(i-1) - 1));
    }

    return ret;
}


// Helper for DedispersionConfig::make_random(): draws num_early_triggers for every primary
// tree. validate() requires E[i] in {E[i-1], E[i-1]+1}, so E is non-decreasing with unit steps
// and the per-tree values are not independent either.
//
// 'cap[i]' is the largest value primary tree i can support (GPU-kernel coverage, subband
// truncation, and its own wt_dm_downsampling), and 'budget' bounds the TOTAL -- which is what
// RandomArgs::max_early_triggers means, because the total is what sets the tree count
// sum_i (E[i]+1) and hence the cost.
//
// Two facts make the forward draw safe:
//
//   - E non-decreasing gives E[i] <= E[j] <= cap[j] for every j >= i, so the binding cap is the
//     SUFFIX MINIMUM M[i] = min_{j>=i} cap[j] -- which is itself non-decreasing, so
//     E[i-1] <= M[i-1] <= M[i] and "hold" is always legal.
//
//   - The cheapest completion of a partial chain is to hold the current value to the end, so
//     E[i] = v is affordable iff (spent so far) + (n-i)*v <= budget. That test is
//     self-consistent: passing it at step i-1 for E[i-1] is literally the same inequality as
//     passing it at step i for the same value, so "hold" is affordable too.
//
// THE BUDGET BITES HARDER ON A CHAIN THAN IT LOOKS. The equal-latency chain E = (0,1,2,...)
// -- the shape the shipped early-trigger configs use -- costs npri*(npri-1)/2, so at the
// default budget of 5 it is reachable at npri <= 3 but not at npri = 4. A caller who wants
// deep early-trigger ladders at four primary trees has to raise max_early_triggers to 6.
static vector<long> _draw_early_trigger_chain(const vector<long> &cap, long budget)
{
    long n = long(cap.size());
    xassert_gt(n, 0);
    xassert_ge(budget, 0);

    vector<long> m(n);
    m.at(n-1) = cap.at(n-1);
    for (long i = n-2; i >= 0; i--)
        m.at(i) = std::min(cap.at(i), m.at(i+1));

    vector<long> ret(n);
    long spent = 0;

    for (long i = 0; i < n; i++) {
        long emax = std::min(m.at(i), (budget - spent) / (n - i));
        long emin = (i == 0) ? 0 : ret.at(i-1);
        xassert_ge(emax, emin);

        ret.at(i) = (i == 0) ? rand_int(0, emax+1)
                             : (emin + ((emax > emin) ? rand_int(0,2) : 0));
        spent += ret.at(i);
    }

    xassert_le(spent, budget);
    return ret;
}


// Helper function for DedispersionConfig::make_random().
static CoalescedDdKernel2::RegistryKey _make_random_cdd2_key(Dtype dtype, long dd_rank)
{
    CoalescedDdKernel2::RegistryKey ret;

    ret.dtype = dtype;
    ret.dd_rank = dd_rank;
    ret.Wmax = pow2(rand_int(0, integer_log2(constants::max_pf_width) + 1));

    // Tinner is bounded by the kernel's Dout, which is not a key field but IS a function of
    // dd_rank (cuda_generator.cdd2_dout(); DedispersionTree::time_downsampling is the same
    // number). make_random() draws wt_time_downsampling from [min_wtds, ...] with
    // min_wtds = 1024/(Tinner*nbits), and validate() requires wt_time_downsampling >= Dout,
    // so the pool must satisfy Dout <= min_wtds. (This replaces the old 'i+j <= 5' coupling,
    // which bought the same property when Dout was drawn independently.)
    //
    // This is the one place outside the DedispersionPlan constructor where pow2(dd_rank1) is
    // re-derived in C++. It is load-bearing rather than a tripwire: without it, min_lg2_wtds can exceed
    // max_lg2_wtds below and the xassert_le fires instead of the key being skipped.
    long dd_rank1 = (dd_rank + 1) / 2;
    long max_Tinner = xdiv(1024, dtype.nbits) / pow2(dd_rank1);
    xassert_ge(max_Tinner, 1);
    ret.Tinner = pow2(rand_int(0, integer_log2(std::min(max_Tinner, 32L)) + 1));

    long pf_rank = (dd_rank+1) / 2;
    ret.subband_counts = FrequencySubbands::make_random_subband_counts(pf_rank);

    return ret;
}

// The most primary trees DedispersionConfig::make_random() will draw. NOT
// constants::max_primary_trees (which is what a hand-written config may have) -- this is the
// ceiling of make_random()'s own draw, and args.min_primary_trees is checked against it.
static constexpr long max_random_npri = 4;


// Helper for DedispersionConfig::make_random(): the toplevel_tree_rank range that a base cdd2
// key of the given dd_rank admits. Factored out because make_random() needs it twice -- once to
// draw the rank, and once (when args.min_primary_trees > 1) to ask, BEFORE committing to a key,
// whether any rank in the range leaves room for more than one primary tree.
static std::pair<long,long> _toplevel_rank_range(long dd_rank, int max_toplevel_rank)
{
    return { std::max(2*dd_rank - 1, 2L), std::min(2*dd_rank, long(max_toplevel_rank)) };
}


// Helper for DedispersionConfig::make_random(): the part of "can this config have more than one
// primary tree?" that holds on both the gpu_valid and !gpu_valid paths. 'config_pf_rank' is
// frequency_subband_counts.size()-1, and R is toplevel_tree_rank.
static bool _ds_pri_ok(long config_pf_rank, long R)
{
    return (config_pf_rank <= (R + 2) / 4) && ((R / 2) >= 1);
}


// Helper for DedispersionConfig::make_random(): can a config built from base key 'base', with
// toplevel_tree_rank R, have MORE THAN ONE primary tree?
//
// This mirrors the guards on the npri draw in make_random(), and the two MUST stay in step --
// args.min_primary_trees is honoured by construction, which means the key and rank draws are
// filtered through here and then the npri draw is simply trusted. An xassert at the end of
// make_random() is the tripwire if they ever diverge.
//
// On the gpu_valid path the downsampled trees' keys come from the registry, so there has to be
// one with the config's (dtype, subband_counts) at the downsampled dd_rank, which is also a
// legal FIRST step of BOTH key chains: Wmax equal to the base key's or half of it, and Tinner
// equal to the base key's or twice it (see the Tinner comment in make_random()). Only the first
// step can truncate either chain: whatever key it picks has Wmax == W and Tinner == T, so every
// later step's pool contains at least that key.
static bool _multi_pri_possible(const vector<CoalescedDdKernel2::RegistryKey> &all_keys,
                                const CoalescedDdKernel2::RegistryKey &base, long R, bool gpu_valid)
{
    long config_pf_rank = long(base.subband_counts.size()) - 1;

    if (!_ds_pri_ok(config_pf_rank, R))
        return false;
    if (!gpu_valid)
        return true;   // no registry to satisfy: _make_random_cdd2_key() invents a key

    long ds_stage2_dd_rank = R / 2;

    for (const CoalescedDdKernel2::RegistryKey &k: all_keys)
        if ((k.dtype == base.dtype) && (k.dd_rank == ds_stage2_dd_rank)
            && (k.subband_counts == base.subband_counts)
            && (pow2((k.dd_rank + 1) / 2) <= xdiv(1024, k.Tinner * k.dtype.nbits))
            && ((k.Wmax == base.Wmax) || (2 * k.Wmax == base.Wmax))
            && ((k.Tinner == base.Tinner) || (k.Tinner == 2 * base.Tinner)))
            return true;

    return false;
}


// static member function
// Helper for DedispersionConfig::make_random(): draws the grouper_* params, given the rest of
// the config (which must be valid). See RandomArgs::grouper_low_threshold.
static void _randomize_grouper_params(DedispersionConfig &c, bool low_threshold)
{
    // Realistic range: a threshold on a float16-representable value makes exact ties at the
    // threshold possible (GpuBowtieGrouper::test_random() draws S/N values on discrete levels,
    // starting at the threshold).
    //
    // Low range: on the noise input of GpuDedisperser::test_one(), about half of the
    // dedisperser's output cells reach 0.75, and about 0.1% reach 2 (the largest value in a
    // run is typically 2.5 to 3).
    if (low_threshold)
        c.grouper_snr_threshold = rand_uniform(0.75, 2.0);
    else
        c.grouper_snr_threshold = rand_element({ 8.0, 8.0, 7.5, 8.0078125, 10.0, 0.25, rand_uniform(0.5, 20.0) });
    c.grouper_max_events_per_beam = rand_int(1, constants::bowtie_max_events + 1);

    // waist_bins: usually small (the cost of GpuBowtieGrouper::test_random() grows with it), and
    // sometimes up to the cap.
    long wmax = rand_bool(0.8) ? 6 : constants::bowtie_max_waist_bins;
    c.grouper_waist_bins = rand_int(0, wmax+1);

    // dm_reach: uniform up to the largest value that validate() accepts.
    c.grouper_dm_reach = rand_int(0, c._max_dm_reach() + 1);
}


DedispersionConfig DedispersionConfig::make_random(const RandomArgs &args)
{
    xassert(args.max_toplevel_rank >= 2);
    xassert(args.max_early_triggers >= 0);
    xassert_ge(args.min_primary_trees, 1);
    xassert_le(args.min_primary_trees, max_random_npri);
    xassert_ge(args.tspc_multiple, 1L);
    xassert_ge(args.max_beams_per_gpu, 0L);
    long max_stage2_rank = (args.max_toplevel_rank + 1) / 2;

    using Key2 = CoalescedDdKernel2::RegistryKey;  // (dtype, dd_rank, Tinner, Wmax, subband_counts)
    vector<Key2> all_keys = CoalescedDdKernel2::registry().get_all_keys();
    vector<Key2> my_keys;

    // Choose my_keys[0] (the key for the base primary tree, ipri=0).

    if (args.gpu_valid) {
        vector<Key2> valid_keys;
        Dtype f32 = Dtype::from_str("float32");

        for (const Key2 &k: all_keys) {
            if (k.dd_rank > max_stage2_rank)
                continue;

            // args.force_float32 must FILTER THE KEYS, not patch ret.dtype afterwards. On this
            // path the dtype IS the key's (see 'ret.dtype = my_keys.at(0).dtype' below), and
            // later code re-derives quantities from the PAIR (key, dtype) -- min_wtds =
            // xdiv(1024, k.Tinner * ret.dtype.nbits), and get_nelts_per_segment(). Overwriting
            // ret.dtype would desynchronize the config from the key it was built from, and
            // xdiv() asserts exact division.
            if (args.force_float32 && (k.dtype != f32))
                continue;

            // validate() requires wt_time_downsampling >= the tree's time_downsampling
            // (= pow2(dd_rank1), which is also the kernel's Dout), and make_random draws
            // wt_time_downsampling from [1024/(Tinner*nbits), ...]. So a key whose Dout
            // exceeds 1024/(Tinner*nbits) admits no legal config. A tripwire in practice --
            // the generator's Dout*Tinner <= 32*SW assert means no compiled kernel fails it
            // -- but see the note in _make_random_cdd2_key(): it is what keeps
            // min_lg2_wtds <= max_lg2_wtds below.
            if (pow2((k.dd_rank + 1) / 2) > xdiv(1024, k.Tinner * k.dtype.nbits))
                continue;

            // args.min_primary_trees > 1 has to FILTER THE KEYS, not just raise the npri
            // draw further down. Whether a base key can carry a second primary tree depends
            // on the key (through dtype, subband_counts and Wmax) and on toplevel_tree_rank,
            // which is drawn from a range the key's dd_rank fixes -- so ask here whether ANY
            // rank in that range works, and drop the key if none does.
            if (args.min_primary_trees > 1) {
                auto [rlo, rhi] = _toplevel_rank_range(k.dd_rank, args.max_toplevel_rank);
                bool ok = false;
                for (long R = rlo; (R <= rhi) && !ok; R++)
                    ok = _multi_pri_possible(all_keys, k, R, true);
                if (!ok)
                    continue;
            }

            // Note: EVERY remaining key is reachable from a config. We use the key's
            // subband_counts as the config's frequency_subband_counts just below, and the
            // et_level=0 tree gets them verbatim (restrict_subband_counts() is the identity
            // there), so a key with pf_rank < dd_rank1 produces a config whose base tree
            // matches it exactly.
            valid_keys.push_back(k);
        }

        if (valid_keys.size() == 0) {
            stringstream ss;
            ss << "DedispersionConfig::make_random(): no precompiled cdd2 kernel is available "
               << "(max_toplevel_rank=" << args.max_toplevel_rank << ", max_stage2_rank=" << max_stage2_rank
               << ", force_float32=" << (args.force_float32 ? "true" : "false")
               << ", min_primary_trees=" << args.min_primary_trees << ")";
            throw runtime_error(ss.str());
        }

        long ix = rand_int(0, valid_keys.size());
        my_keys.push_back(valid_keys.at(ix));
    }
    else {
        Dtype dtype = (args.force_float32 || rand_bool()) ? Dtype::from_str("float32")
                                                          : Dtype::from_str("float16");

        // dd_rank is drawn from the values that admit args.min_primary_trees, for the same
        // reason the key pool is filtered above. There is no registry on this path, so the
        // only constraint is _ds_pri_ok(), which depends on the key only through
        // subband_counts.size() -- and _make_random_cdd2_key() always returns pf_rank+1 of
        // them with pf_rank = (dd_rank+1)/2. So the pool can be built before the draw.
        vector<long> dd_ranks;
        for (long d = 1; d <= max_stage2_rank; d++) {
            bool ok = (args.min_primary_trees <= 1);
            auto [rlo, rhi] = _toplevel_rank_range(d, args.max_toplevel_rank);
            for (long R = rlo; (R <= rhi) && !ok; R++)
                ok = _ds_pri_ok((d+1)/2, R);
            if (ok)
                dd_ranks.push_back(d);
        }

        if (dd_ranks.size() == 0) {
            stringstream ss;
            ss << "DedispersionConfig::make_random(): no dd_rank admits min_primary_trees="
               << args.min_primary_trees << " (max_toplevel_rank=" << args.max_toplevel_rank << ")";
            throw runtime_error(ss.str());
        }

        long dd_rank = dd_ranks.at(rand_int(0, dd_ranks.size()));

        Key2 base_key = _make_random_cdd2_key(dtype, dd_rank);
        my_keys.push_back(base_key);
    }

    // Base key -> (dtype, subband_counts).
    DedispersionConfig ret;
    ret.dtype = my_keys.at(0).dtype;
    ret.frequency_subband_counts = my_keys.at(0).subband_counts;

    // Toplevel tree rank. (Locals named *_min/*_max to avoid confusion with
    // args.max_toplevel_rank, the caller-specified bound.)
    //
    // THE CLAMP BY args.max_toplevel_rank IS LOAD-BEARING, even though max_stage2_rank
    // already bounds the key's dd_rank. For ODD max_toplevel_rank = m, the key pool is
    // bounded by (m+1)/2, so 2*dd_rank can reach m+1 -- which both violates the documented
    // "bounds toplevel_tree_rank" and makes make_random(m) and make_random(m+1) the same
    // distribution. Without it, callers asking for an odd bound silently get the next even
    // one (and pay for it: the cost of nearly everything downstream is 2^toplevel_tree_rank).
    //
    // min <= max still holds: the clamp binds only when 2*dd_rank > m, which for m odd needs
    // dd_rank = (m+1)/2, and then toplevel_rank_min = 2*dd_rank-1 = m as well.
    auto [toplevel_rank_min, toplevel_rank_max] =
        _toplevel_rank_range(my_keys.at(0).dd_rank, args.max_toplevel_rank);
    xassert_le(toplevel_rank_min, toplevel_rank_max);

    if (args.min_primary_trees <= 1)
        ret.toplevel_tree_rank = rand_int(toplevel_rank_min, toplevel_rank_max+1);
    else {
        // Only the ranks that leave room for args.min_primary_trees. The key draw above has
        // already guaranteed there is at least one.
        vector<long> ranks;
        for (long R = toplevel_rank_min; R <= toplevel_rank_max; R++)
            if (_multi_pri_possible(all_keys, my_keys.at(0), R, args.gpu_valid))
                ranks.push_back(R);
        xassert(ranks.size() > 0);
        ret.toplevel_tree_rank = ranks.at(rand_int(0, ranks.size()));
    }

    // Frequency zones.
    long nzones = rand_int(1,6);
    long zone_nfreq_min = max(pow2(ret.toplevel_tree_rank)/4, 1L);
    long zone_nfreq_max = pow2(ret.toplevel_tree_rank);
    ret.zone_nfreq = rand_int_vec(nzones, zone_nfreq_min, zone_nfreq_max);
    ret.zone_freq_edges = rand_uniform_vec(nzones+1, 200.0, 2000.0);
    std::sort(ret.zone_freq_edges.begin(), ret.zone_freq_edges.end());

    // Sample time.
    ret.time_sample_ms = rand_uniform(1.0, 10.0);

    // Choose the number of primary trees (npri) and my_keys[1:].

    long ds_stage2_dd_rank = ret.toplevel_tree_rank / 2;

    // The tree rule is the identity at early_trigger_level=0, so a downsampled primary
    // tree's main (non-early-trigger) tree gets the config's counts verbatim.
    const vector<long> &ds_subband_counts = ret.frequency_subband_counts;

    // Check 2 of validate(): every tree needs pf_rank <= dd_rank1. The base primary tree
    // satisfies it by construction, since its counts came from a cdd2 registry key and every
    // registered key has pf_rank <= dd_rank1. A DOWNSAMPLED primary tree has one less rank to
    // work with, so it can fail; when it does, the config must have a single primary tree.
    //
    // On the gpu_valid path this is nearly implied by the registry lookup just below (which
    // would find no key), but the !gpu_valid path has no such lookup and can violate check 2
    // outright -- so make the guard explicit and let it cover both.

    long config_pf_rank = long(ret.frequency_subband_counts.size()) - 1;
    bool ds_pri_ok = (config_pf_rank <= (ret.toplevel_tree_rank + 2) / 4);

    // May be overridden shortly.
    long npri = 1;

    if (args.gpu_valid && ds_pri_ok && (ds_stage2_dd_rank >= 1)) {
        // All keys with correct (dtype, dd_rank, subband_counts).
        vector<Key2> valid_keys;
        for (const Key2 &k: all_keys)
            if ((k.dtype == ret.dtype) && (k.dd_rank == ds_stage2_dd_rank) && (k.subband_counts == ds_subband_counts)
                && (pow2((k.dd_rank + 1) / 2) <= xdiv(1024, k.Tinner * k.dtype.nbits)))
                valid_keys.push_back(k);

        if (valid_keys.size() > 0) {
            npri = rand_int(args.min_primary_trees, max_random_npri+1);

            // TWO KEY FIELDS ARE CHAINED ACROSS PRIMARY TREES, so neither can be drawn
            // independently per tree (Dout still is, which is what exercises the kernels).
            // Walk both chains together, picking a key that is a legal successor in each.
            //
            // Wmax, because validate() requires each downsampled primary tree's max_width to
            // EQUAL its predecessor's or be HALF of it, and max_width IS the key's Wmax.
            //
            // Tinner, because validate() imposes the same rule on wt_time_downsampling, and
            // Tinner is what pins that field. The kernel's weight layout (PeakFindingKernel.hpp)
            // allows wt_time_downsampling >= 1024/nbits when Tinner == 1, but requires exactly
            // 1024/(Tinner*nbits) when Tinner > 1. So a Tinner > 1 tree has a PINNED
            // wt_time_downsampling, and the halving chain then forces
            //
            //     Tinner[i] in {Tinner[i-1], 2*Tinner[i-1]}
            //
            // -- a smaller Tinner would need a LARGER wt_time_downsampling, and a jump of 4x or
            // more would need it to fall by more than the one halving a step allows. (In
            // particular, once a tree has Tinner > 1, no later tree may return to Tinner == 1.)
            // With that in force, _draw_halving_chain() below can always complete; without it,
            // its A[i] <= B[i] tripwire is what fires.
            long W = my_keys.at(0).Wmax;
            long T = my_keys.at(0).Tinner;

            for (int ipri = 1; ipri < npri; ipri++) {
                // The registry pool is already filtered to (dtype, dd_rank, subband_counts), and
                // may not contain a legal successor. Truncate the config rather than fail: an
                // exception here would be a make_random() bug, not a caller error.
                vector<Key2> wkeys;
                for (const Key2 &k: valid_keys)
                    if (((k.Wmax == W) || (2*k.Wmax == W)) && ((k.Tinner == T) || (k.Tinner == 2*T)))
                        wkeys.push_back(k);

                if (wkeys.size() == 0) {
                    npri = ipri;
                    break;
                }

                const Key2 &k = wkeys.at(rand_int(0, wkeys.size()));
                W = k.Wmax;
                T = k.Tinner;
                my_keys.push_back(k);
            }
        }
    }
    else if (!args.gpu_valid && ds_pri_ok && (ds_stage2_dd_rank >= 1)) {
        npri = rand_int(args.min_primary_trees, max_random_npri+1);

        // Same Wmax and Tinner chains as the gpu_valid path above. There is no registry to
        // satisfy here, so neither chain ever truncates: we overwrite the random key's Wmax and
        // Tinner, the same clobber already applied to subband_counts.
        //
        // The Tinner ceiling is _make_random_cdd2_key()'s own: 1024/(nbits * 2^dd_rank1), capped
        // at 32. It never blocks the "hold" step, since ds_stage2_dd_rank <= the base key's
        // dd_rank makes the downsampled ceiling the LOOSER of the two.
        long W = my_keys.at(0).Wmax;
        long T = my_keys.at(0).Tinner;
        long max_T = std::min(xdiv(1024, ret.dtype.nbits) / pow2((ds_stage2_dd_rank+1)/2), 32L);

        for (int ipri = 1; ipri < npri; ipri++) {
            if ((W > 1) && rand_bool())
                W /= 2;
            if ((2*T <= max_T) && rand_bool())
                T *= 2;

            // For each downsampled primary tree, we choose an independent Dout.
            Key2 ds_key = _make_random_cdd2_key(ret.dtype, ds_stage2_dd_rank);
            ds_key.subband_counts = ds_subband_counts;  // clobber
            ds_key.Wmax = W;                            // clobber
            ds_key.Tinner = T;                          // clobber
            my_keys.push_back(ds_key);
        }
    }

    // Time_samples_per_chunk, beam configuration.

    // THE TRIPWIRE ON args.min_primary_trees. Everything above is arranged so that npri can
    // reach it -- the base key, toplevel_tree_rank and (on the gpu_valid path) the max_width
    // chain are all filtered through _multi_pri_possible(). If that reasoning ever drifts out
    // of step with the draw, this fires instead of the caller silently getting fewer trees.
    xassert_ge(npri, long(args.min_primary_trees));

    // ONE BUDGET, split three ways or spent entirely on the chunk length:
    //
    //    (time_samples_per_chunk / nt_divisor) * beams_per_batch * nbatch  <=  8192 / nt_divisor,
    //
    // where nbatch = beams_per_gpu / beams_per_batch. It bounds time_samples_per_chunk *
    // beams_per_gpu, i.e. the per-GPU footprint, which is why the three factors have to compete
    // for one number rather than being drawn independently.
    //
    // args.tspc_multiple is folded in as a CHANGE OF VARIABLE below (w, not v), and
    // args.max_beams_per_gpu as a two-stage draw. Under the defaults every substitution is
    // the identity and the draw is exactly the plain three-way product.
    long nt_divisor = ret.get_nelts_per_segment() * pow2(npri-1);
    long n = xdiv(8192, nt_divisor);

    // time_samples_per_chunk = v0 * nt_divisor is a multiple of nt_divisor for free, so
    // tspc_multiple only has to be enforced through the part nt_divisor does not already cover.
    // This is where the bias came from that the fields exist to remove: nt_divisor grows with
    // npri and is twice as large for float16, so at high npri the constraint is free and at
    // npri == 1 it costs a factor of 8.
    long tspc_step = args.tspc_multiple / std::gcd(args.tspc_multiple, nt_divisor);

    long budget = n / tspc_step;

    if (budget < 1) {
        stringstream ss;
        ss << "DedispersionConfig::make_random(): no config can satisfy tspc_multiple="
           << args.tspc_multiple << " here: num_primary_trees=" << npri
           << " and dtype=" << ret.dtype.str()
           << " give nt_divisor=" << nt_divisor << ", leaving a budget of " << n;
        throw runtime_error(ss.str());
    }

    vector<long> w;

    if (args.single_beam || (args.max_beams_per_gpu <= 0))
        w = ksgpu::random_integers_with_bounded_product(args.single_beam ? 1 : 3, budget);
    else {
        // BEAMS FIRST when they are capped, so that the cap is what sizes them and the chunk
        // length takes what is left. Drawn as one three-way product and then rejected, the cap
        // instead selects the draws that happened to leave the beams small -- and since the
        // three factors compete, that means selecting for a LONG chunk, hence for high npri
        // and float16. Same bias, arrived at from the other side.
        long beam_budget = std::min(args.max_beams_per_gpu, budget);   // >= 1, since both are >= 1
        vector<long> wb = ksgpu::random_integers_with_bounded_product(2, beam_budget);
        long left = budget / (wb[0] * wb[1]);       // >= 1, since wb[0]*wb[1] <= beam_budget <= budget
        xassert_ge(left, 1L);

        w = { ksgpu::random_integers_with_bounded_product(1, left).at(0), wb[0], wb[1] };
    }

    ret.time_samples_per_chunk = tspc_step * w[0] * nt_divisor;

    if (args.single_beam) {
        ret.beams_per_batch = 1;
        ret.beams_per_gpu = 1;
        ret.num_active_batches = 1;
    }
    else {
        ret.beams_per_batch = w[1];
        ret.beams_per_gpu = w[1] * w[2];
        ret.num_active_batches = rand_int(1, w[2]+1);
    }

    // Both fields are honoured by construction; these are tripwires on the arithmetic
    // above, not on the caller.
    xassert((ret.time_samples_per_chunk % args.tspc_multiple) == 0);
    xassert(!args.max_beams_per_gpu || (ret.beams_per_gpu <= args.max_beams_per_gpu));

    // GPU configuration.
    // The member's own default (10000) is the "no limit, pure-GPU ring buffer" value, so
    // args.no_host_mega_ringbuf simply skips the draw.
    if (!args.no_host_mega_ringbuf) {
        long max_delay = pow2(ret.toplevel_tree_rank + npri - 1);
        long max_clag = (max_delay / ret.time_samples_per_chunk) + 1;
        ret.max_gpu_clag = rand_int(0, max_clag+1);
    }

    // future_write_max_samples: zero 25% of the time (future writes disabled),
    // else uniform in [0, 4*time_samples_per_chunk] (i.e. up to ~4 chunks).
    ret.future_write_max_samples = (rand_uniform(0.0, 1.0) < 0.25) ? 0
        : rand_int(0, 4 * ret.time_samples_per_chunk + 1);

    // For later convenience: set nt_divisor to the largest power of 2
    // which divides time_samples_per_chunk.
    while ((xdiv(ret.time_samples_per_chunk,nt_divisor) % 2) == 0)
        nt_divisor *= 2;

    if (args.verbose) {
        for (int ipri = 0; ipri < npri; ipri++)
            cout << "DedispersionConfig::make_random(): key[" << ipri << "]"
                 << " = " << my_keys.at(ipri) << endl;

        cout << "DedispersionConfig::make_random(): "
             << "time_samples_per_chunk=" << ret.time_samples_per_chunk << ", "
             << "nt_divisor=" << nt_divisor << endl;
    }

    // Loop over primary trees. Assign peak-finding params, and compute the max
    // supported num_early_triggers for each primary tree.
    //
    // Two passes, because validate() chains wt_dm_downsampling and wt_time_downsampling across
    // primary trees (each equal to its predecessor or half of it). The per-tree log2 RANGES are
    // independent, so pass 1 collects them; the values inside those ranges are not, so the two
    // chains are drawn in one shot between the passes. max_width needs no work here: it is
    // k.Wmax, and the key draw above already walked that chain.

    vector<long> lo_lg2_wdds(npri), hi_lg2_wdds(npri);
    vector<long> lo_lg2_wtds(npri), hi_lg2_wtds(npri);

    for (long ipri = 0; ipri < npri; ipri++) {
        const Key2 &k = my_keys.at(ipri);

        long primary_tree_rank = ipri ? (ret.toplevel_tree_rank-1) : ret.toplevel_tree_rank;
        long stage2_dd_rank = primary_tree_rank - (primary_tree_rank / 2);

        // Min/max log2(PrimaryTree::wt_time_downsampling). The lower bound is the larger of
        // the weight-layout bound and validate()'s rule (wt_time_downsampling >= the
        // et_level=0 tree's time_downsampling = 2^dd_rank1). _make_random_cdd2_key() and the
        // gpu_valid key filter both guarantee Dout <= 1024/(Tinner*nbits), so the max() below
        // never exceeds max_lg2_wtds -- the xassert_le after it is the tripwire on that. (That
        // same guarantee is why the max() is a no-op and the lower bound is just
        // log2(1024/(Tinner*nbits)), which is what makes the Tinner chain sufficient for
        // _draw_halving_chain() to complete.)
        long nt_ds = xdiv(nt_divisor, pow2(ipri));
        long min_wtds = xdiv(1024, k.Tinner * ret.dtype.nbits);

        lo_lg2_wtds.at(ipri) = std::max((long)integer_log2(min_wtds), (stage2_dd_rank + 1) / 2);
        hi_lg2_wtds.at(ipri) = (long)((k.Tinner == 1) ? integer_log2(nt_ds) : integer_log2(min_wtds));

        // Min/max log2(PrimaryTree::wt_dm_downsampling). The lower bound is
        // DedispersionTree::dm_downsampling of this family's largest tree, which the
        // DedispersionPlan constructor requires wt_dm_downsampling to be at least.
        lo_lg2_wdds.at(ipri) = (stage2_dd_rank + 1) / 2;  // = dd_rank1 of the et_level=0 tree
        hi_lg2_wdds.at(ipri) = primary_tree_rank;

        xassert_eq(k.dd_rank, stage2_dd_rank);
        xassert_le(lo_lg2_wdds.at(ipri), hi_lg2_wdds.at(ipri));
        xassert_le(lo_lg2_wtds.at(ipri), hi_lg2_wtds.at(ipri));
    }

    vector<long> lg2_wdds = _draw_halving_chain(lo_lg2_wdds, hi_lg2_wdds);
    vector<long> lg2_wtds = _draw_halving_chain(lo_lg2_wtds, hi_lg2_wtds);

    vector<long> max_et(npri, 0);

    for (long ipri = 0; ipri < npri; ipri++) {
        const Key2 &k = my_keys.at(ipri);

        long primary_tree_rank = ipri ? (ret.toplevel_tree_rank-1) : ret.toplevel_tree_rank;
        long stage1_dd_rank = primary_tree_rank / 2;
        long stage2_dd_rank = primary_tree_rank - stage1_dd_rank;

        PrimaryTree pt;
        pt.num_early_triggers = 0;   // assigned below
        pt.max_width = k.Wmax;
        pt.wt_dm_downsampling = pow2(lg2_wdds.at(ipri));
        pt.wt_time_downsampling = pow2(lg2_wtds.at(ipri));
        ret.primary_trees.push_back(pt);

        // FIXME min_et_rank should be (stage1_dd_rank). I'm currently using (stage1_dd_rank + 1)
        // as a kludge, since my GpuDedispersionKernel doesn't support dd_rank=0.

        long min_et_rank = stage1_dd_rank + 1;

        // The early trigger tree size can't be less than the wt_dm downsampling factor.
        min_et_rank = max(min_et_rank, (long)integer_log2(pt.wt_dm_downsampling));

        // Early triggers are consecutive (et_level = 1..num_early_triggers), so walk
        // et_level upward (tree rank downward from primary_tree_rank-1) and stop at the
        // first unsupported value: a gap in GPU-kernel coverage caps num_early_triggers.

        for (long et_level = 1; ; et_level++) {
            if (primary_tree_rank - et_level < min_et_rank)
                break;

            // Checks 1 and 3 of validate(): the subband counts must survive truncation by
            // et_level levels. (make_random() must not emit a config that validate() would
            // reject, and this fails often -- make_random_subband_counts() draws each count
            // uniformly on [0, max_count], so a zero at the wrong level is common.)
            if (!FrequencySubbands::can_early_trigger(ret.frequency_subband_counts, et_level))
                break;

            if (args.gpu_valid) {
                Key2 ds_key = k;
                ds_key.dd_rank = stage2_dd_rank - et_level;

                // Mimics the logic used in the DedispersionPlan constructor, to modify the
                // subband_counts for the stage2 tree. (Third transcription of the tree rule,
                // after the plan constructor's and makefile_helper.py's -- if the rule
                // changes, all three move together.)
                ds_key.subband_counts = FrequencySubbands::restrict_subband_counts(ret.frequency_subband_counts, et_level);

                // If there is no kernel in the registry for this (dd_rank, subband_counts),
                // then this et_level (and all larger ones) is not supported.
                if (!CoalescedDdKernel2::registry().has_key(ds_key))
                    break;
            }

            max_et.at(ipri) = et_level;
        }
    }

    // Assign num_early_triggers to each primary tree. args.max_early_triggers is a bound on
    // the TOTAL, and validate() chains the per-tree values (equal to the predecessor's, or one
    // more), so this is a chain draw and not npri independent ones. See
    // _draw_early_trigger_chain() for how the two interact.

    vector<long> nets = _draw_early_trigger_chain(max_et, args.max_early_triggers);

    for (long ipri = 0; ipri < npri; ipri++)
        ret.primary_trees.at(ipri).num_early_triggers = nets.at(ipri);

    ret.validate();

    // Bowtie grouper params. They are drawn last, since their limits depend on the tree geometry.
    if (args.force_grouper || rand_bool(0.5))
        _randomize_grouper_params(ret, args.grouper_low_threshold);

    ret.validate();
    return ret;
}


// static member function
DedispersionConfig DedispersionConfig::make_mini_chord(Dtype dtype)
{
    // Parameters modelled on configs/dedispersion/chord_sb0.yml:
    //   zone_freq_edges: [300, 350, 450, 600, 800, 1500]
    //   zone_nfreq: [8192, 8192, 6144, 2048, 3584]   # total = 28160
    //   toplevel_tree_rank: 16
    //   time_samples_per_chunk: 2048
    //   beams_per_batch: 2
    //   time_sample_ms: 1.0
    //
    // The beam counts are halved for float32, so that the MegaRingbuf's GPU zone is ~27 GiB
    // for either dtype (its size scales as beams * sizeof(dtype)), and hence fits on a 46 GiB
    // L40S. Without this, the float32 config would need ~54 GiB, and callers which actually
    // allocate the ring buffer (e.g. CoalescedDdKernel2::time_one()) would fail with an
    // out-of-memory error.

    bool fp32 = (dtype == Dtype::native<float> ());

    DedispersionConfig ret;
    ret.zone_freq_edges = { 300, 350, 450, 600, 800, 1500 };
    ret.zone_nfreq = { 8192, 8192, 6144, 2048, 3584 };
    ret.toplevel_tree_rank = 16;
    ret.time_sample_ms = 1.0;
    ret.time_samples_per_chunk = 2048;
    ret.dtype = dtype;
    ret.beams_per_gpu = fp32 ? 2 : 4;
    ret.beams_per_batch = fp32 ? 1 : 2;
    ret.num_active_batches = 2;
    ret.frequency_subband_counts = { 0, 0, 0, 0, 1 };

    // Four primary trees, no early triggers.
    // (num_early_triggers, max_width, wt_dm_downsampling, wt_time_downsampling)
    ret.primary_trees = {
        { 0, 16, 64, 64 },
        { 0, 16, 64, 64 },
        { 0, 16, 64, 64 },
        { 0, 16, 64, 64 }
    };

    ret.validate();
    return ret;
}


}  // namespace pirate
