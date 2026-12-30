#ifndef _PIRATE_XENGINE_METADATA_HPP
#define _PIRATE_XENGINE_METADATA_HPP

#include <array>
#include <memory>
#include <vector>
#include <string>

namespace YAML { class Emitter; }      // #include <yaml-cpp/yaml.h>
namespace pirate { struct YamlFile; }  // #include <pirate/YamlFile.hpp>


namespace pirate {
#if 0
}  // editor auto-indent
#endif



// XEngineMetadata: this metadata is sent "over the wire" by the X-engine nodes
// to the FRB nodes, at the beginning of every TCP stream.
//
// References:
//   - configs/xengine_metadata.yml
//   - notes/network_protocol.md
//
// The C++ class 'XEngineMetadata' is also used for bookkeeping in several places.
//
// Serialization formats:
//
//   - YAML (to_yaml / from_yaml*) is the full-fidelity format -- every member
//     round-trips bit-exactly.
//
//   - ASDF (via AssembledFrame::write_asdf / from_asdf) is a *projected*
//     format. A saved ASDF file describes a single (beam, time-chunk), so
//     four metadata members are handled specially: freq_channels is dropped,
//     and beam_ids / beam_positions_x / beam_positions_y are projected to
//     length-1 vectors holding the single saved beam's data. The remaining
//     ~18 members round-trip bit-exactly through ASDF.

struct XEngineMetadata
{
    // The version of the metadata format that this code reads and writes. validate() rejects any other version.
    static constexpr long current_version = 3;

    // Version number of the metadata format.
    // Initialized to 0 (an invalid value) so default-constructed instances must be
    // explicitly populated -- guards against forgetting to set 'version' or other fields.
    long version = 0;

    // ---- Frequency channels ----
    //
    // The observed frequency band is divided into "zones".
    // Within each zone, all frequency channels have the same width, but the
    // channel width may differ between zones. For example:
    //
    //   zone_nfreq = {N}      zone_freq_edges={400,800}      one zone, channel width (400/N)
    //   zone_nfreq = {2*N,N}  zone_freq_edges={400,600,800}  width (100/N), (200/N) in lower/upper band

    // The telescope first divides the band into "coarse" channels. Then, in each zone, every coarse channel is divided
    // into (zone_nfreq / zone_nfreq_coarse) channels of equal width ("upchannelization"), and these are the channels
    // that the search receives. The ratio must be an integer, and is 1 in a zone without upchannelization. For example:
    //
    //   CHIME:  zone_nfreq = {16384}                          zone_nfreq_coarse = {1024}
    //   CHORD:  zone_nfreq = {8192, 8192, 6144, 4096, 3584}   zone_nfreq_coarse = {256, 512, 768, 1024, 3584}
    //
    // Dedispersion doesn't depend on the coarse channels, but RFI removal does.

    std::vector<long> zone_nfreq;         // length (nzones)
    std::vector<long> zone_nfreq_coarse;  // length (nzones), each element divides the element of zone_nfreq
    std::vector<double> zone_freq_edges;  // length (nzones+1), monotone increasing, in MHz.
    
    // The 'freq_channels' member deserves special discussion.
    //
    // The wire protocol defines 'freq_channels' to be a list of frequency channels sent
    // by a specific X-engine node. This also makes sense in a bookkeeping context where a
    // specific X-engine node is distinguished (e.g. Receiver::Peer).
    //
    // In other bookkeeping contexts, no specific X-engine node is distinguished
    // (e.g. Receiver), and 'freq_channels' is not meaningful. In such cases, we
    // set freq_channels to an empty vector to avoid confusion. We say that an
    // XEngineMetadata instance is "frequency-scrubbed" if 'freq_channels' has been
    // set to an empty vector.
    
    std::vector<long> freq_channels;

    // ---- Beams ----
    //
    // 'beamset' is an opaque integer identifier for this set of beams.
    // 'beam_ids' (length nbeams) holds opaque integer beam identifiers.
    // 'beam_positions_x' and 'beam_positions_y' (length nbeams) are direction cosines
    // b.x and b.y in the grid frame; the grid frame is defined by orthogonal unit vectors
    // along (or close to) the telescope grid axes.

    long beamset = 0;
    std::vector<long> beam_ids;
    std::vector<double> beam_positions_x;
    std::vector<double> beam_positions_y;

    // ---- Timekeeping ----
    //
    // The X-engine uses an FPGA sequence number ('seq') to keep track of time.
    // To keep time in pirate, we need:
    //   unix_ns_at_seq_0:         UNIX time at seq=0, in nanoseconds.
    //   dt_ns_per_seq:            nanoseconds per seq tick.
    //   seq_per_frb_time_sample:  seq ticks per FRB time sample.
    //
    // pirate uses seq_per_frb_time_sample to convert seq numbers to time chunks, and
    // dt_ns_per_seq to compute the time sample length. It uses unix_ns_at_seq_0 only for
    // absolute times (e.g. in ASDF files).

    long unix_ns_at_seq_0 = 0;
    long dt_ns_per_seq = 0;
    long seq_per_frb_time_sample = 0;

    // ---- Telescope alignment / localization ----
    //
    // 'tel_origin_itrs_*' give the telescope position on Earth in degrees.
    // 'tel_grid_x_axis' and 'tel_grid_y_axis' are unit vectors aligned with the dish
    // grid, expressed in topocentric coordinates (East, North, Up).
    // 'tel_dish_elev_axis' is the axis around which the dishes pivot (positive in the
    // east direction); 'tel_dish_vert_axis' is the dish "up/zenith" direction (the
    // direction of zero coelevation). Both are expressed in topocentric coordinates.
    // 'tel_dish_coelev_deg' is the dish pointing angle (angle from vertical, north positive).
    // 'tel_dish_separation_{x,y}_m' are the dish separations along the grid axes in meters.

    double tel_origin_itrs_lat_deg = 0.0;
    double tel_origin_itrs_lon_deg = 0.0;
    std::array<double, 3> tel_grid_x_axis    {};
    std::array<double, 3> tel_grid_y_axis    {};
    std::array<double, 3> tel_dish_elev_axis {};
    std::array<double, 3> tel_dish_vert_axis {};
    double tel_dish_coelev_deg = 0.0;
    double tel_dish_separation_x_m = 0.0;
    double tel_dish_separation_y_m = 0.0;

    // ---- Noise variance (temporary kludge) ----
    //
    // Per-frequency-zone noise variance, length len(zone_nfreq). The FRB server
    // currently assumes the noise is mean-zero, uncorrelated between samples,
    // constant in time, and depends only on frequency zone. In the YAML, a
    // scalar may be specified instead of a list -- in that case all zones are
    // assigned the same variance (broadcast at parse time, so this field is
    // always length-nzones in C++). This will go away in a future revision.

    std::vector<double> noise_variance;

    // -------------------------------- Member functions --------------------------------

    // Validate that all members have been initialized with sensible values.
    void validate() const;

    // Returns sum of zone_nfreq (i.e. total number of frequency channels across all zones).
    long get_total_nfreq() const;

    // Number of beams (= length of beam_ids).
    long get_nbeams() const { return long(beam_ids.size()); }

    // Per-channel frequency edges (length get_total_nfreq()+1), expanded from the zone
    // structure: edge[0] = zone_freq_edges[0]; within zone z, the k-th channel's upper edge
    // is zone_freq_edges[z] + (k+1) * (zone_freq_edges[z+1] - zone_freq_edges[z]) / zone_nfreq[z].
    // Computed on each call (cost is one O(nfreq) fill).
    std::vector<double> get_channel_freq_edges() const;

    // Per-channel noise variance (length get_total_nfreq()): noise_variance[z] broadcast
    // across zone z's channels. Computed on each call.
    std::vector<double> get_channel_variances() const;

    // Write in YAML format.
    // If 'verbose' is true, include comments explaining the meaning of each field.
    void to_yaml(YAML::Emitter &emitter, bool verbose = false) const;
    std::string to_yaml_string(bool verbose = false) const;

    // Construct from YAML.
    static XEngineMetadata from_yaml_string(const std::string &s);
    static XEngineMetadata from_yaml_file(const std::string &filename);
    static XEngineMetadata from_yaml(const YamlFile &file);

    // Check that two XEngineMetadata objects (from different senders) have consistent fields.
    // Checks zone_nfreq, zone_nfreq_coarse, zone_freq_edges, beamset, beam_ids, beam_positions_x/y, all timekeeping
    // fields, all tel_* fields, and noise_variance. Does NOT check freq_channels (which legitimately
    // differ across X-engine nodes; pairwise DISJOINTNESS is assumed but currently unvalidated --
    // see the known-issue note in Receiver.hpp). Throws exception on mismatch.
    static void check_sender_consistency(const XEngineMetadata &ref, const XEngineMetadata &m);

    // -------------------------------- Test/fixture factories --------------------------------

    // Returns a fully-valid XEngineMetadata with placeholder telescope values.
    // Caller supplies the frequency-zone structure, beam_ids, and time sample
    // length (in ms); everything else is filled in with sensible defaults:
    // noise_variance = {1.0, ...} of length nzones, beamset = 0, and
    // beam_positions_{x,y} arranged on a deterministic 2D grid spanning
    // [-0.1, +0.1] in both coordinates. The seq-based timekeeping fields
    // are chosen so the resulting time sample length matches time_sample_ms
    // (dt_ns_per_seq is fixed at 5120; seq_per_frb_time_sample is the
    // closest integer that matches the requested time_sample_ms). Caller
    // may further patch fields (e.g. beamset) before calling validate().
    // Calls validate() before returning. Throws if time_sample_ms < 0.5.
    //
    // Used by: pirate_frb/run_fake_xengine.py, the FakeXEngine /
    // FrbServer test paths, and the C++ Hwtest benchmark setup.
    static std::shared_ptr<XEngineMetadata>
    make_fiducial(const std::vector<long> &zone_nfreq,
                  const std::vector<long> &zone_nfreq_coarse,
                  const std::vector<double> &zone_freq_edges,
                  const std::vector<long> &beam_ids,
                  double time_sample_ms);

    // Returns a fully-valid XEngineMetadata with all fields randomized within validity
    // bounds (small scale, not CHIME/CHORD-scale: 1-4 zones, 1-8 beams, etc.). Useful
    // for fuzz-style coverage of code paths that consume XEngineMetadata. Calls
    // validate() before returning.
    //
    // Used by: the Python ASDF round-trip test in pirate_frb/tests/__init__.py.
    static std::shared_ptr<XEngineMetadata> make_random();
};


}  // namespace pirate

#endif // _PIRATE_XENGINE_METADATA_HPP
