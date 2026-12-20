#ifndef _PIRATE_GROUPER_CONFIG_HPP
#define _PIRATE_GROUPER_CONFIG_HPP

#include <string>
#include <utility>
#include <vector>

namespace YAML { class Emitter; }        // #include <yaml-cpp/yaml.h>

namespace pirate {
#if 0
}  // editor auto-indent
#endif

struct YamlFile;           // defined in YamlFile.hpp
struct DedispersionPlan;   // defined in DedispersionPlan.hpp


// GrouperConfig: the 'grouper:' block of a yaml file. It names a grouper ('type') and holds its
// params. Every grouper has an snr_threshold; the other params are the grouper's own, and each
// grouper class checks them (e.g. GpuBowtieGrouper::validate_config()). For example:
//
//   grouper:
//       type: bowtie
//       snr_threshold: 9.0
//       dm_reach: 16
//       waist_bins: 2
//       max_events_per_beam: 10
//
// The block can live in a dedispersion config (DedispersionConfig::grouper), or alone in a
// "grouper-only" file (any yaml file with a top-level 'grouper:' key; the rest of the file is
// ignored).
//
// The params are kept as yaml scalar text, so that the params of a python grouper (which C++
// doesn't interpret) round-trip unchanged. Footgun: C++ and python can parse the same text
// differently. yaml-cpp drops quoting (so '16' reads as the integer 16), and PyYAML (YAML 1.1)
// reads an exponent without a dot (e.g. 1e3) as a string, where yaml-cpp reads a number. Each
// grouper's checks reject a param of the wrong type, so a mismatch is an error, not a silent
// change.

struct GrouperConfig
{
    std::string type;              // "bowtie", "toy", "two_stage", ...; empty means no grouper
    double snr_threshold = 0.0;    // finite, > 0

    // The block's other keys, as (key, yaml scalar text) pairs, e.g. {"dm_reach", "16"}.
    std::vector<std::pair<std::string, std::string>> params;

    bool empty() const { return type.empty(); }

    GrouperConfig clone() const { return *this; }

    // True if 'type' names a grouper written in C++, i.e. one that make_cpp_grouper()
    // (GpuGrouperBase.hpp) builds, and that can run inside FrbServer. Other groupers are written
    // in python, and run in a grouper process or offline.
    bool is_cpp_type() const;

    // Typed lookups, for the C++ groupers' validate_config(). Throw, naming the key, if it is
    // missing or doesn't parse as the type.
    long get_long(const std::string &key) const;
    double get_double(const std::string &key) const;

    // Generic checks (type is an identifier, snr_threshold is finite and > 0, keys are distinct
    // and none is named 'type' or 'snr_threshold'), then the grouper class's own checks: for a
    // C++ grouper, its static validate_config(*this, plan). 'plan' may be null: then only the
    // checks that need no plan. A type that is not a C++ grouper gets the generic checks only
    // here; python checks it (pirate_frb.GrouperConfig.validate()). An empty GrouperConfig (no
    // grouper) passes.
    void validate(const DedispersionPlan *plan = nullptr) const;

    // Parses a block (a yaml map), and checks it with validate(nullptr). Duplicate keys and
    // non-scalar values are errors.
    static GrouperConfig from_yaml(const YamlFile &block);

    // Reads the 'grouper:' block of a yaml file (throws if there is none).
    static GrouperConfig from_yaml_file(const std::string &filename);

    // Emits the block as a yaml map: type, snr_threshold, then the params sorted by key. The
    // sort makes to_yaml_string() canonical, so equal configs give equal strings. An empty
    // GrouperConfig emits an empty map.
    void to_yaml(YAML::Emitter &emitter) const;
    std::string to_yaml_string() const;
};


}  // namespace pirate

#endif // _PIRATE_GROUPER_CONFIG_HPP
