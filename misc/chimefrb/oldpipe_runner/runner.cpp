// The old CHIME real-time FRB search, run offline on one beam of saved data.
//
// Builds what the L1 server built for each beam in dedispersion_thread_context::_thread_main()
// (ch_frb_l1/ch-frb-l1.cpp): a stream of intensity data, the RFI chain from its json file, and a
// bonsai dedisperser with the mask filler, configured from a bonsai-mkweight .hdf5 file. Then it
// runs the pipeline, and records what the comparisons with pirate need. It is normally run by
// misc/chimefrb/02-run-oldpipe.py, which chooses the files, compiles this program, and turns
// runner.json into the run's manifest.
//
//    runner <outdir> <bonsai.hdf5> mode=files files=<list.txt> rfi_json=<chain.json>
//           prescale=<float> [dump_chunks=<k1>,<k2>,...]
//
//       The msgpack files named in <list.txt> (one path per line, consecutive, in time order),
//       then the intensity times 'prescale', then the RFI chain, then bonsai. The files must
//       fill a whole number of bonsai chunks.
//
//    runner <outdir> <bonsai.hdf5> mode=noise noise_seconds=<float>
//
//       Gaussian noise of rms 1, with every weight 1, straight into bonsai (no RFI chain), for
//       enough chunks to cover noise_seconds.
//
// Outputs in <outdir>, for chunks c = 0, ..., nchunks-1 of bonsai's nt_chunk (4096) samples:
//
//    triggers_tree<i>.npy   (nchunks, ndm_coarse, nsm, nbeta, nt_coarse_per_chunk)   float32
//                           bonsai's coarse triggers for tree i (see trigger_writer below)
//    weights_tree<i>.npy    (nchunks, tree_size/64, nbeta, npf)   float32
//                           bonsai's trigger weights after chunk c, at fine DM 64*k + 32
//    filler.npy             (nchunks, 2, nfreq)   float32
//                           the mask filler's running weight [0] and variance [1] per channel,
//                           after chunk c, highest frequency first
//    rfimask.npy            (nfiles, nrfifreq, 1024/8)   uint8 (mode=files only)
//                           the RFI chain's mask for each file, packed as the L1 server packed
//                           it into the files (see mask_recorder below)
//    raw_c<k>.npy           (2, nfreq, nt_chunk)   float32, intensity [0] and weights [1] of
//                           chunk k after the prescale (mode=files, only for k in dump_chunks)
//    input_c<k>.npy         the same at bonsai's input, after the RFI chain
//    runner.json            the run's parameters, bonsai's per-tree trigger parameters, the
//                           global maximum trigger, the run time and peak memory
//
// Prints nothing on success; on failure, a message on stderr and exit status 1.
//
// LIBS: -lrf_pipelines -lbonsai -ljsoncpp

#include <rf_pipelines.hpp>
#include <bonsai.hpp>
#include <ch_frb_io.hpp>
#include <json/json.h>

#include "../spot_checks/npy.hpp"

#include <sys/resource.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;


// -------------------------------------------------------------------------------------------------
//
// Command line: two positional arguments, then key=value pairs.


struct cmdline {
    string outdir;
    string bonsai_hdf5;
    map<string, string> kv;

    cmdline(int argc, char **argv)
    {
        if (argc < 3)
            throw runtime_error("usage: runner <outdir> <bonsai.hdf5> mode=files|noise key=value ...");

        outdir = argv[1];
        bonsai_hdf5 = argv[2];

        for (int i = 3; i < argc; i++) {
            string s = argv[i];
            size_t j = s.find('=');
            if ((j == string::npos) || (j == 0))
                throw runtime_error("expected key=value, got '" + s + "'");
            if (!kv.emplace(s.substr(0,j), s.substr(j+1)).second)
                throw runtime_error("'" + s.substr(0,j) + "' given twice");
        }
    }

    // Each key is taken exactly once, so that check_all_taken() can catch a misspelled one.
    string take(const string &key, const string &fallback = "\x01")
    {
        auto p = kv.find(key);
        if (p == kv.end()) {
            if (fallback == "\x01")
                throw runtime_error("missing argument " + key + "=...");
            return fallback;
        }
        string ret = p->second;
        kv.erase(p);
        return ret;
    }

    double take_double(const string &key)
    {
        string s = take(key);
        char *end = nullptr;
        double ret = strtod(s.c_str(), &end);
        if (s.empty() || *end)
            throw runtime_error(key + "=" + s + ": not a number");
        return ret;
    }

    void check_all_taken() const
    {
        if (!kv.empty())
            throw runtime_error("unknown argument " + kv.begin()->first + "=...");
    }
};


static vector<long> parse_long_list(const string &s)
{
    vector<long> ret;
    stringstream ss(s);
    string tok;

    while (getline(ss, tok, ',')) {
        char *end = nullptr;
        long k = strtol(tok.c_str(), &end, 10);
        if (tok.empty() || *end || (k < 0))
            throw runtime_error("expected a comma-separated list of chunk indices, got '" + s + "'");
        ret.push_back(k);
    }

    return ret;
}


static vector<string> read_file_list(const string &filename)
{
    ifstream f(filename);
    if (!f)
        throw runtime_error("couldn't open " + filename);

    vector<string> ret;
    string line;
    while (getline(f, line))
        if (!line.empty())
            ret.push_back(line);

    if (ret.empty())
        throw runtime_error(filename + ": no files listed");
    return ret;
}


static Json::Value read_json(const string &filename)
{
    ifstream f(filename);
    if (!f)
        throw runtime_error("couldn't open " + filename);

    Json::Value ret;
    Json::CharReaderBuilder rb;
    string errs;
    if (!Json::parseFromStream(rb, f, &ret, &errs))
        throw runtime_error(filename + ": " + errs);
    return ret;
}


static void write_json(const string &filename, const Json::Value &j)
{
    ofstream f(filename);
    Json::StreamWriterBuilder wb;
    wb["indentation"] = "  ";
    f << Json::writeString(wb, j) << "\n";
    f.close();
    if (!f)
        throw runtime_error("error writing " + filename);
}


static bool is_slow_pulsar_writer(const shared_ptr<rf_pipelines::pipeline_object> &p)
{
    return bool(dynamic_pointer_cast<rf_pipelines::chime_slow_pulsar_writer> (p));
}


// The RFI chain from its json file, minus the chime_slow_pulsar_writers. Returns the chain, and
// appends a description of each element dropped to 'dropped'.
//
// The production json has two chime_slow_pulsar_writers after the 1K sub-pipeline. They need the
// L1 server's real-time state (ch-frb-l1.cpp calls init_real_time_state() on them), so they cannot
// run offline. Dropping them changes nothing downstream: chime_slow_pulsar_writer::_process_chunk()
// (rf_pipelines/chime_slow_pulsar_writer.cpp) only reads the intensity and weights -- through
// const pointers, and as the source arguments of rf_kernels::wi_downsampler::downsample() -- and
// writes only to buffers of its own.

static shared_ptr<rf_pipelines::pipeline_object> make_rfi_chain(const string &json_filename, vector<string> &dropped)
{
    Json::Value j = read_json(json_filename);

    if (!j.isObject() || (j["class_name"] != "pipeline") || !j["elements"].isArray())
        throw runtime_error(json_filename + ": expected a jsonized rf_pipelines pipeline");

    Json::Value kept(Json::arrayValue);
    for (const Json::Value &e: j["elements"]) {
        if (e["class_name"] == "chime_slow_pulsar_writer")
            dropped.push_back("chime_slow_pulsar_writer '" + e["name"].asString() + "'");
        else
            kept.append(e);
    }
    j["elements"] = kept;

    auto chain = rf_pipelines::pipeline_object::from_json(j);

    // A writer nested in a sub-pipeline would have been missed above.
    rf_pipelines::visit_pipeline(
        [&json_filename](const shared_ptr<rf_pipelines::pipeline_object> &p, int depth) {
            if (is_slow_pulsar_writer(p))
                throw runtime_error(json_filename + ": a chime_slow_pulsar_writer below the top level is not supported");
        },
        chain);

    return chain;
}


// -------------------------------------------------------------------------------------------------
//
// Transforms added to the chain. None of them changes the data, except prescale_transform.


// Multiplies the intensity by the L1 server's 'intensity_prescale' (1e-4 in production).
//
// L1 applied it while decoding (make_chime_network_stream(..., prescale) in ch-frb-l1.cpp), but the
// file stream has no prescale argument, so it is a transform right after the stream, as in
// misc/chimefrb/01-reproduce-rfimask.py. The products are rounded differently -- L1 multiplied the
// scales and offsets by the prescale before decoding -- and with that difference,
// 01-reproduce-rfimask.py reproduces the masks L1 saved bit for bit.

struct prescale_transform : rf_pipelines::wi_transform {
    const float prescale;

    explicit prescale_transform(float prescale_) :
        wi_transform("prescale_transform"),
        prescale(prescale_)
    {
        this->nt_chunk = ch_frb_io::constants::nt_per_assembled_chunk;
    }

    virtual void _process_chunk(float *intensity, ssize_t istride, float *weights, ssize_t wstride, ssize_t pos) override
    {
        for (long ifreq = 0; ifreq < nfreq; ifreq++)
            for (long it = 0; it < nt_chunk; it++)
                intensity[ifreq*istride + it] *= prescale;
    }
};


// Writes the intensity and weights of the chosen chunks to <outdir>/<prefix>_c<k>.npy, as one
// (2, nfreq, nt_chunk) array per chunk.

struct chunk_dumper : rf_pipelines::wi_transform {
    const string path_prefix;
    const set<long> chunks;

    chunk_dumper(const string &outdir, const string &prefix, const vector<long> &chunks_, long nt_chunk_) :
        wi_transform("chunk_dumper"),
        path_prefix(outdir + "/" + prefix + "_c"),
        chunks(chunks_.begin(), chunks_.end())
    {
        this->nt_chunk = nt_chunk_;
    }

    virtual void _process_chunk(float *intensity, ssize_t istride, float *weights, ssize_t wstride, ssize_t pos) override
    {
        long ichunk = pos / nt_chunk;
        if (!chunks.count(ichunk))
            return;

        vector<float> buf(2 * nfreq * nt_chunk);
        for (long ifreq = 0; ifreq < nfreq; ifreq++) {
            memcpy(&buf[ifreq * nt_chunk], intensity + ifreq*istride, nt_chunk * sizeof(float));
            memcpy(&buf[(nfreq + ifreq) * nt_chunk], weights + ifreq*wstride, nt_chunk * sizeof(float));
        }

        string filename = path_prefix + to_string(ichunk) + ".npy";
        npy::write<float> (filename, { 2, size_t(nfreq), size_t(nt_chunk) }, &buf[0]);
    }
};


// Records the RFI chain's mask, one file (1024 samples) per call, as the L1 server saved it in
// the files: the weights at the end of the chain's 1K sub-pipeline, packed by
// rf_kernels::mask_counter_data at the sub-pipeline's last mask_counter. Bit i of byte j of a
// row is sample 8j+i, set where the weight is > 0. Written out by write() as rfimask.npy, shape
// (nfiles, nfreq, nt_chunk/8), comparable with the masks saved in the files.
//
// add_mask_recorder() puts it right after that mask_counter, at the end of the sub-pipeline.

struct mask_recorder : rf_pipelines::wi_transform {
    const long nfiles;
    long nfiles_seen = 0;
    vector<uint8_t> masks;

    explicit mask_recorder(long nfiles_) :
        wi_transform("mask_recorder"),
        nfiles(nfiles_)
    {
        this->nt_chunk = ch_frb_io::constants::nt_per_assembled_chunk;
    }

    virtual void _process_chunk(float *intensity, ssize_t istride, float *weights, ssize_t wstride, ssize_t pos) override
    {
        if (pos != nfiles_seen * nt_chunk)
            throw runtime_error("mask_recorder: expected pos=" + to_string(nfiles_seen * nt_chunk) + ", got " + to_string(pos));
        if (++nfiles_seen > nfiles)
            return;   // a trailing chunk of padding, if the stream adds one

        for (long ifreq = 0; ifreq < nfreq; ifreq++) {
            const float *w = weights + ifreq * wstride;
            for (long j = 0; j < nt_chunk / 8; j++) {
                uint8_t b = 0;
                for (int i = 0; i < 8; i++)
                    if (w[8*j + i] > 0.0f)
                        b |= uint8_t(1 << i);
                masks.push_back(b);
            }
        }
    }

    void write(const string &outdir) const
    {
        if (nfiles_seen < nfiles)
            throw runtime_error("mask_recorder: saw " + to_string(nfiles_seen) + " files, expected " + to_string(nfiles));
        npy::write<uint8_t> (outdir + "/rfimask.npy", { size_t(nfiles), size_t(nfreq), size_t(nt_chunk / 8) }, &masks[0]);
    }
};


// Puts 'recorder' at the end of the chain's wi_sub_pipeline, right after its last element, which
// must be the mask_counter whose input the L1 server saved as the mask (as in
// 01-reproduce-rfimask.py, which makes the same assumption).
static void add_mask_recorder(const shared_ptr<rf_pipelines::pipeline_object> &chain, const string &json_filename,
                              const shared_ptr<mask_recorder> &recorder)
{
    auto top = dynamic_pointer_cast<rf_pipelines::pipeline> (chain);
    if (!top)
        throw runtime_error(json_filename + ": expected the chain to be a pipeline");

    shared_ptr<rf_pipelines::wi_sub_pipeline> sub;
    for (const auto &e: top->elements) {
        auto s = dynamic_pointer_cast<rf_pipelines::wi_sub_pipeline> (e);
        if (s && sub)
            throw runtime_error(json_filename + ": more than one wi_sub_pipeline, so which one's mask L1 saved is ambiguous");
        if (s)
            sub = s;
    }
    if (!sub)
        throw runtime_error(json_filename + ": no wi_sub_pipeline at the top level, so no mask to record");
    if (sub->ini_params.nds_out != 1)
        throw runtime_error(json_filename + ": the wi_sub_pipeline has nds_out != 1; mask_recorder assumes the mask is at the native time resolution");

    auto inner = dynamic_pointer_cast<rf_pipelines::pipeline> (sub->sub_pipeline);
    if (!inner || (inner->size() == 0) || !dynamic_pointer_cast<rf_pipelines::mask_counter_transform> (inner->elements.back()))
        throw runtime_error(json_filename + ": the wi_sub_pipeline's last element is not a mask_counter (where the L1 server took the mask)");

    inner->add(recorder);
}


// Records bonsai's state after each of the first 'nchunks' chunks: every tree's trigger weights,
// and the mask filler's running weight and variance in every channel. Written out by write().
//
// This is a transform placed right after the bonsai transform, not a trigger processor (which
// dedisperser::run() calls once per chunk), because of bonsai's locking: run() holds the
// dedisperser's chunk_queue_lock while it calls the trigger processors, and
// get_weights_and_variances() takes the same lock, so calling it from a processor would deadlock.
// Between calls to run(), no lock is held.
//
// rf_pipelines runs each element on every chunk that the element before it has finished, in the
// same pass, so this transform sees chunk c just after bonsai has processed it, and before bonsai
// sees chunk c+1. The check on get_nchunks_processed() makes sure.

struct bonsai_probe : rf_pipelines::wi_transform {
    // Weights are recorded at fine DM index (wt_dm_stride * k + wt_dm_offset), the middle of each
    // cell of wt_dm_stride DMs.
    static constexpr long wt_dm_stride = 64;
    static constexpr long wt_dm_offset = 32;

    const shared_ptr<bonsai::dedisperser> dedisperser;
    const long nchunks;
    long nchunks_seen = 0;

    vector<vector<float>> wt_tmp;      // per tree, get_weights() output, (tree_size, nsm, nbeta, npf, nups)
    vector<vector<float>> wt_out;      // per tree, (nchunks, tree_size / wt_dm_stride, nbeta, npf)
    vector<float> filler_out;          // (nchunks, 2, nfreq)

    bonsai_probe(const shared_ptr<bonsai::dedisperser> &dedisperser_, long nchunks_) :
        wi_transform("bonsai_probe"),
        dedisperser(dedisperser_),
        nchunks(nchunks_)
    {
        const bonsai::config_params &cp = dedisperser->config;
        this->nt_chunk = dedisperser->nt_chunk;

        for (int itree = 0; itree < cp.ntrees; itree++) {
            // Both are 1 in CHIME's configs; the output layout leaves them out.
            if ((cp.nsm[itree] != 1) || (cp.nups[itree] != 1))
                throw runtime_error("bonsai_probe: expected nsm = nups = 1 in every tree");
            if (cp.tree_size[itree] % wt_dm_stride)
                throw runtime_error("bonsai_probe: expected tree_size to be a multiple of " + to_string(wt_dm_stride));

            wt_tmp.push_back(vector<float> (cp.tree_size[itree] * cp.nbeta[itree] * cp.npf[itree]));
            wt_out.push_back(vector<float> ());
        }
    }

    virtual void _process_chunk(float *intensity, ssize_t istride, float *weights, ssize_t wstride, ssize_t pos) override
    {
        const bonsai::config_params &cp = dedisperser->config;
        long ichunk = pos / nt_chunk;

        if (dedisperser->get_nchunks_processed() != ichunk + 1)
            throw runtime_error("bonsai_probe: expected bonsai to have processed " + to_string(ichunk+1)
                                + " chunks, got " + to_string(dedisperser->get_nchunks_processed()));

        this->nchunks_seen = ichunk + 1;
        if (ichunk >= nchunks)
            return;

        for (int itree = 0; itree < cp.ntrees; itree++) {
            dedisperser->get_weights(&wt_tmp[itree][0], itree);

            long n = cp.nbeta[itree] * cp.npf[itree];   // weights per fine DM
            for (long idm = wt_dm_offset; idm < cp.tree_size[itree]; idm += wt_dm_stride)
                wt_out[itree].insert(wt_out[itree].end(), &wt_tmp[itree][idm*n], &wt_tmp[itree][(idm+1)*n]);
        }

        // get_weights_and_variances() appends to its arguments.
        vector<float> w, v;
        dedisperser->get_weights_and_variances(&w, &v);
        if ((long(w.size()) != nfreq) || (long(v.size()) != nfreq))
            throw runtime_error("bonsai_probe: get_weights_and_variances() returned arrays of the wrong length");

        filler_out.insert(filler_out.end(), w.begin(), w.end());
        filler_out.insert(filler_out.end(), v.begin(), v.end());
    }

    void write(const string &outdir) const
    {
        const bonsai::config_params &cp = dedisperser->config;
        if (nchunks_seen < nchunks)
            throw runtime_error("bonsai_probe: bonsai processed " + to_string(nchunks_seen) + " chunks, expected " + to_string(nchunks));

        for (int itree = 0; itree < cp.ntrees; itree++) {
            vector<size_t> shape = { size_t(nchunks), size_t(cp.tree_size[itree] / wt_dm_stride), size_t(cp.nbeta[itree]), size_t(cp.npf[itree]) };
            npy::write<float> (outdir + "/weights_tree" + to_string(itree) + ".npy", shape, &wt_out[itree][0]);
        }

        npy::write<float> (outdir + "/filler.npy", { size_t(nchunks), 2, size_t(nfreq) }, &filler_out[0]);
    }
};


// -------------------------------------------------------------------------------------------------


// Writes each tree's coarse triggers to <outdir>/triggers_tree<i>.npy as the run goes: bonsai's
// array for each chunk, shape (ndm_coarse, nsm, nbeta, nt_coarse_per_chunk), stacked along a new
// leading chunk axis. Chunks after the first 'nchunks' are ignored. close() checks the count.
//
// This takes the place of bonsai's own make_trigger_hdf5_writer(), whose HDF5 file would need h5py
// to read from python 3, and pirate's environment does not have it. The chunk axis comes first so
// that each chunk is one contiguous append.

struct trigger_writer : bonsai::trigger_processor_base {
    const long nchunks;
    long nchunks_written = 0;
    vector<FILE *> files;
    vector<long> ntr_per_chunk;

    trigger_writer(const string &outdir, const bonsai::dedisperser &d, long nchunks_) :
        nchunks(nchunks_)
    {
        for (int itree = 0; itree < d.ntrees; itree++) {
            string filename = outdir + "/triggers_tree" + to_string(itree) + ".npy";
            FILE *f = fopen(filename.c_str(), "wb");
            if (!f)
                throw runtime_error("couldn't open " + filename + " for writing");
            files.push_back(f);

            vector<size_t> shape = { size_t(nchunks), size_t(d.ndm_coarse[itree]), size_t(d.nsm[itree]),
                                     size_t(d.nbeta[itree]), size_t(d.nt_coarse_per_chunk[itree]) };
            string hdr = npy::header<float> (shape);
            _write(itree, hdr.data(), hdr.size());

            ntr_per_chunk.push_back(shape[1] * shape[2] * shape[3] * shape[4]);
        }
    }

    virtual void process_triggers(const vector<shared_ptr<bonsai::coarse_trigger_set>> &triggers, int ichunk) override
    {
        if (ichunk >= nchunks)
            return;
        if (ichunk != nchunks_written)
            throw runtime_error("trigger_writer: expected chunk " + to_string(nchunks_written) + ", got " + to_string(ichunk));

        for (size_t itree = 0; itree < files.size(); itree++) {
            if (triggers[itree]->ntr_tot != ntr_per_chunk[itree])
                throw runtime_error("trigger_writer: unexpected size of coarse_trigger_set");
            _write(itree, triggers[itree]->triggers, ntr_per_chunk[itree] * sizeof(float));
        }

        nchunks_written++;
    }

    void close()
    {
        for (size_t itree = 0; itree < files.size(); itree++) {
            if (fclose(files[itree]))
                throw runtime_error("trigger_writer: error closing triggers_tree" + to_string(itree) + ".npy");
        }
        files.clear();

        if (nchunks_written != nchunks)
            throw runtime_error("trigger_writer: wrote " + to_string(nchunks_written) + " chunks, expected " + to_string(nchunks));
    }

    void _write(long itree, const void *data, size_t nbytes)
    {
        if (fwrite(data, 1, nbytes, files[itree]) != nbytes)
            throw runtime_error("trigger_writer: error writing triggers_tree" + to_string(itree) + ".npy");
    }

    virtual ~trigger_writer()
    {
        for (FILE *f: files)
            fclose(f);
    }
};


// Per-tree parameters for runner.json: everything needed to place a trigger or a weight in DM and
// time, plus what test code needs to find bonsai's DM bins.
static Json::Value tree_params(const bonsai::config_params &cp, int itree)
{
    Json::Value t;
    t["tree_size"] = cp.tree_size[itree];
    t["nds"] = cp.nds[itree];
    t["nups"] = cp.nups[itree];
    t["nt_tree"] = cp.nt_tree[itree];
    t["nbits"] = cp.nbits[itree];
    t["ndm_coarse"] = cp.ndm_coarse[itree];
    t["nsm"] = cp.nsm[itree];
    t["nbeta"] = cp.nbeta[itree];
    t["npf"] = cp.npf[itree];
    t["nt_coarse_per_chunk"] = cp.nt_coarse_per_chunk[itree];
    t["dm_coarse_graining_factor"] = cp.dm_coarse_graining_factor[itree];
    t["time_coarse_graining_factor"] = cp.time_coarse_graining_factor[itree];
    t["COARSE_TRIGGER_DT"] = cp.coarse_trigger_dt[itree];
    t["COARSE_TRIGGER_DM"] = cp.coarse_trigger_dm[itree];
    t["MAX_DM"] = cp.max_dm[itree];
    t["trigger_lag_dt"] = cp.trigger_lag_dt[itree];
    t["nt_ftree_pad"] = cp.nt_ftree_pad[itree];
    t["variance_ndm_bins"] = cp.variance_ndm_bins[itree];
    t["variance_est_nclip"] = cp.variance_est_nclip[itree];
    t["weight_dm_stride"] = Json::Int64(bonsai_probe::wt_dm_stride);
    t["weight_dm_offset"] = Json::Int64(bonsai_probe::wt_dm_offset);
    return t;
}


static void run(int argc, char **argv)
{
    cmdline cl(argc, argv);
    string mode = cl.take("mode");
    if ((mode != "files") && (mode != "noise"))
        throw runtime_error("mode must be 'files' or 'noise', got '" + mode + "'");

    // Bonsai, as in ch-frb-l1.cpp. The asynchronous mode that L1 used moves dedispersion to a worker
    // thread and changes nothing else; synchronous, bonsai's state can be read between chunks.
    bonsai::config_params config(cl.bonsai_hdf5, "", 0);   // verbosity 0

    bonsai::dedisperser::initializer ini;
    ini.fill_rfi_mask = true;
    ini.analytic_variance_on_the_fly = false;   // a .hdf5 without transfer matrices is an error
    ini.allocate = true;
    ini.verbosity = 0;

    auto dedisperser = make_shared<bonsai::dedisperser> (config, ini);
    const long nt_chunk = dedisperser->nt_chunk;

    Json::Value out;
    out["mode"] = mode;
    vector<shared_ptr<rf_pipelines::pipeline_object>> elements;
    vector<long> dump_chunks;
    shared_ptr<mask_recorder> recorder;   // mode=files only
    long nchunks = 0;

    if (mode == "files") {
        vector<string> filenames = read_file_list(cl.take("files"));
        string rfi_json = cl.take("rfi_json");
        double prescale = cl.take_double("prescale");
        dump_chunks = parse_long_list(cl.take("dump_chunks", ""));

        long nt_tot = long(filenames.size()) * ch_frb_io::constants::nt_per_assembled_chunk;
        if (nt_tot % nt_chunk)
            throw runtime_error(to_string(filenames.size()) + " files do not make a whole number of " + to_string(nt_chunk) + "-sample chunks");
        nchunks = nt_tot / nt_chunk;

        vector<string> dropped;
        auto rfi_chain = make_rfi_chain(rfi_json, dropped);
        recorder = make_shared<mask_recorder> (long(filenames.size()));
        add_mask_recorder(rfi_chain, rfi_json, recorder);

        elements.push_back(rf_pipelines::make_chime_frb_stream_from_filename_list(filenames));
        if (prescale != 1.0)
            elements.push_back(make_shared<prescale_transform> (float(prescale)));
        if (!dump_chunks.empty())
            elements.push_back(make_shared<chunk_dumper> (cl.outdir, "raw", dump_chunks, nt_chunk));
        elements.push_back(rfi_chain);
        if (!dump_chunks.empty())
            elements.push_back(make_shared<chunk_dumper> (cl.outdir, "input", dump_chunks, nt_chunk));

        for (const string &s: dropped)
            out["dropped_from_rfi_json"].append(s);
        for (long k: dump_chunks)
            out["dump_chunks"].append(Json::Int64(k));
    }
    else {
        // The noise stream does not end after exactly nchunks chunks: when its length is a
        // multiple of its own chunk size, rf_pipelines appends one chunk of zeros. The probe and
        // the trigger writer ignore it.
        double noise_seconds = cl.take_double("noise_seconds");
        nchunks = long(ceil(noise_seconds / (nt_chunk * config.dt_sample)));
        if (nchunks <= 0)
            throw runtime_error("noise_seconds must be positive");

        elements.push_back(rf_pipelines::make_gaussian_noise_stream(config.nfreq, nchunks * nt_chunk, config.freq_lo_MHz,
                                                                    config.freq_hi_MHz, config.dt_sample));
        out["noise_seconds"] = noise_seconds;
    }

    cl.check_all_taken();

    // Trigger processors, in L1's order: the global max tracker first.
    auto max_tracker = make_shared<bonsai::global_max_tracker> ();
    auto writer = make_shared<trigger_writer> (cl.outdir, *dedisperser, nchunks);
    dedisperser->add_processor(max_tracker);
    dedisperser->add_processor(writer);

    auto probe = make_shared<bonsai_probe> (dedisperser, nchunks);
    elements.push_back(rf_pipelines::make_bonsai_dedisperser(dedisperser));
    elements.push_back(probe);

    auto pipeline = make_shared<rf_pipelines::pipeline> (elements);

    rf_pipelines::run_params rparams;
    rparams.outdir = "";   // no rf_pipelines json file, as in L1
    rparams.verbosity = 0;

    auto t0 = chrono::steady_clock::now();
    Json::Value rf_out = pipeline->run(rparams);
    double wall_time = chrono::duration<double> (chrono::steady_clock::now() - t0).count();

    writer->close();
    probe->write(cl.outdir);
    if (recorder)
        recorder->write(cl.outdir);

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);

    out["nchunks"] = Json::Int64(nchunks);
    out["nt_chunk"] = Json::Int64(nt_chunk);
    out["nfreq"] = config.nfreq;
    out["freq_lo_MHz"] = config.freq_lo_MHz;
    out["freq_hi_MHz"] = config.freq_hi_MHz;
    out["dt_sample"] = config.dt_sample;
    out["ntrees"] = config.ntrees;
    out["variance_nfreq_bins"] = config.variance_nfreq_bins;
    for (int itree = 0; itree < config.ntrees; itree++)
        out["trees"].append(tree_params(dedisperser->config, itree));

    // The file stream sets 't_initial', the time of sample 0 in seconds after FPGA count 0.
    if (rf_out.isMember("t_initial"))
        out["t_initial"] = rf_out["t_initial"];

    // global_max_trigger_arrival_time is in seconds after sample 0.
    out["global_max"]["snr"] = max_tracker->global_max_trigger;
    out["global_max"]["dm"] = max_tracker->global_max_trigger_dm;
    out["global_max"]["arrival_time"] = max_tracker->global_max_trigger_arrival_time;

    out["nchunks_bonsai"] = Json::Int64(probe->nchunks_seen);
    out["wall_time"] = wall_time;
    out["seconds_per_chunk"] = wall_time / nchunks;
    out["peak_rss_gb"] = ru.ru_maxrss * 1024.0 / 1.0e9;   // ru_maxrss is in units of 1024 bytes

    write_json(cl.outdir + "/runner.json", out);
}


int main(int argc, char **argv)
{
    try {
        run(argc, argv);
    }
    catch (std::exception &e) {
        fprintf(stderr, "runner: %s\n", e.what());
        return 1;
    }

    return 0;
}
