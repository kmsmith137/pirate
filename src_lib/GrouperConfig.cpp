#include "../include/pirate/GrouperConfig.hpp"
#include "../include/pirate/GpuBowtieGrouper.hpp"   // GpuBowtieGrouper::validate_config()
#include "../include/pirate/YamlFile.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <set>
#include <sstream>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

using namespace std;

namespace pirate {
#if 0
}  // editor auto-indent
#endif


// An identifier: [A-Za-z_][A-Za-z0-9_]*.
static bool _is_identifier(const string &s)
{
    if (s.empty() || isdigit((unsigned char) s[0]))
        return false;

    for (char c: s)
        if (!isalnum((unsigned char) c) && (c != '_'))
            return false;

    return true;
}


bool GrouperConfig::is_cpp_type() const
{
    // Keep in sync with validate() and make_cpp_grouper() (GpuGrouperBase.cpp).
    return (type == "bowtie");
}


// Helper for get_long() and get_double(): the text of param 'key'.
static const string &_param_text(const GrouperConfig &gc, const string &key)
{
    for (const auto &kv: gc.params)
        if (kv.first == key)
            return kv.second;

    stringstream ss;
    ss << "GrouperConfig (type '" << gc.type << "'): missing key '" << key << "'";
    throw runtime_error(ss.str());
}


template<typename T>
static T _parse_param(const GrouperConfig &gc, const string &key, const char *type_name)
{
    const string &text = _param_text(gc, key);

    try {
        YAML::Node node = YAML::Load(text);
        if (node.IsScalar())
            return node.as<T>();
    }
    catch (...) { }

    stringstream ss;
    ss << "GrouperConfig (type '" << gc.type << "'): key '" << key << "' must be " << type_name
       << ", got '" << text << "'";
    throw runtime_error(ss.str());
}


long GrouperConfig::get_long(const string &key) const
{
    return _parse_param<long> (*this, key, "an integer");
}


double GrouperConfig::get_double(const string &key) const
{
    return _parse_param<double> (*this, key, "a number");
}


void GrouperConfig::validate(const DedispersionPlan *plan) const
{
    if (empty()) {
        if ((snr_threshold != 0.0) || !params.empty())
            throw runtime_error("GrouperConfig: 'type' is empty (no grouper), but snr_threshold or params are set");
        return;
    }

    if (!_is_identifier(type)) {
        stringstream ss;
        ss << "GrouperConfig: type '" << type << "' is not an identifier (letters, digits and underscores)";
        throw runtime_error(ss.str());
    }

    if (!std::isfinite(snr_threshold) || (snr_threshold <= 0.0)) {
        stringstream ss;
        ss << "GrouperConfig (type '" << type << "'): snr_threshold must be finite and > 0, got " << snr_threshold;
        throw runtime_error(ss.str());
    }

    set<string> keys;
    for (const auto &kv: params) {
        const string &k = kv.first;
        if (k.empty() || (k == "type") || (k == "snr_threshold") || keys.count(k)) {
            stringstream ss;
            ss << "GrouperConfig (type '" << type << "'): bad key '" << k << "' in params"
               << " (keys must be nonempty and distinct, and none may be 'type' or 'snr_threshold')";
            throw runtime_error(ss.str());
        }
        keys.insert(k);
    }

    // The C++ groupers. (Keep in sync with is_cpp_type().)
    if (type == "bowtie")
        GpuBowtieGrouper::validate_config(*this, plan);
}


// static member function
GrouperConfig GrouperConfig::from_yaml(const YamlFile &block)
{
    block.assert_type_is(YamlFile::Type::Map);

    GrouperConfig ret;
    set<string> seen;
    bool have_type = false;
    bool have_threshold = false;

    for (YAML::const_iterator it = block.node.begin(); it != block.node.end(); it++) {
        if (!it->first.IsScalar())
            throw runtime_error(block.name + ": every key must be a string");

        string k = it->first.as<string>();
        const YAML::Node &v = it->second;

        if (seen.count(k))
            throw runtime_error(block.name + ": duplicate key '" + k + "'");
        seen.insert(k);

        if (!v.IsScalar())
            throw runtime_error(block.name + "[" + k + "]: expected a scalar value, got " + YamlFile::type_str(v.Type()));

        if (k == "type") {
            ret.type = v.Scalar();
            have_type = true;
        }
        else if (k == "snr_threshold") {
            try {
                ret.snr_threshold = v.as<double>();
            }
            catch (...) {
                throw runtime_error(block.name + "[snr_threshold]: expected a number, got '" + v.Scalar() + "'");
            }
            have_threshold = true;
        }
        else
            ret.params.push_back({k, v.Scalar()});
    }

    if (!have_type || ret.type.empty())
        throw runtime_error(block.name + ": the grouper block needs a 'type' (e.g. 'type: bowtie')");
    if (!have_threshold)
        throw runtime_error(block.name + ": the grouper block needs an 'snr_threshold'");

    ret.validate(nullptr);
    return ret;
}


// static member function
GrouperConfig GrouperConfig::from_yaml_file(const string &filename)
{
    YamlFile f = YamlFile::from_file(filename);
    f.assert_type_is(YamlFile::Type::Map);

    if (!f.has_key("grouper"))
        throw runtime_error(filename + ": no top-level 'grouper:' block");

    return GrouperConfig::from_yaml(f["grouper"]);
}


void GrouperConfig::to_yaml(YAML::Emitter &emitter) const
{
    emitter << YAML::BeginMap;

    if (!empty()) {
        vector<pair<string,string>> sorted_params = params;
        std::sort(sorted_params.begin(), sorted_params.end());

        emitter << YAML::Key << "type" << YAML::Value << type;
        emitter << YAML::Key << "snr_threshold" << YAML::Value << snr_threshold;
        for (const auto &kv: sorted_params)
            emitter << YAML::Key << kv.first << YAML::Value << kv.second;
    }

    emitter << YAML::EndMap;
}


string GrouperConfig::to_yaml_string() const
{
    YAML::Emitter emitter;
    this->to_yaml(emitter);
    return emitter.c_str();
}


}  // namespace pirate
