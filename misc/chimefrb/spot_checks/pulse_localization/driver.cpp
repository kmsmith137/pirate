// Old-side driver for the 'pulse_localization' spot test.
//
//    driver <x.npy> <tm0.npy> <tm1.npy> <params.npy>
//           nfreq=<int> nt_chunk=<int> tree_size=<int> cg=<int>
//
// Runs a two-tree bonsai::dedisperser over one array, chunk by chunk, and returns the coarse
// triggers of both trees, concatenated over chunks.
//
//    x        (nfreq, ntime)                     float32   the input, HIGHEST frequency first
//                                                          (bonsai's order); ntime is a
//                                                          multiple of nt_chunk
//    tm0      (ndm_coarse, ntime / cg)           float32   tree 0's coarse triggers
//    tm1      (ndm_coarse, ntime / (2*cg))       float32   tree 1's
//    params   (2, 5)                             float64   per tree, bonsai's conversion
//                                                          parameters: coarse_trigger_dm,
//                                                          coarse_trigger_dt (seconds),
//                                                          trigger_lag_dt (seconds),
//                                                          nt_ftree_pad, nt_tree
//
// The config is built by hand: 400-800 MHz, 1 ms samples, two trees of 'tree_size' DM indices
// with nds = (1, 2), the ab4 peak finder, one spectral index and no scattering trials, and
// coarse cells of cg x cg (DM indices x tree samples). Every input weight is 1. The triggers
// are normalized analytically (initializer::use_analytic_normalization), i.e. by the exact
// variance of each (DM, profile) for unit-variance white noise in every channel. The trees
// keep their state in float32 (nbits = 32): bonsai's default on a machine with F16C is float16,
// whose rounding would swamp the comparison.
//
// LIBS: -lbonsai -lrf_kernels

#include <bonsai.hpp>

#include "../npy.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>
#include <exception>
#include <stdexcept>

using namespace std;


static bonsai::config_params make_config(const npy::params &kv)
{
    bonsai::config_params cp;
    cp.nfreq = kv.get_long("nfreq", 0);
    cp.freq_lo_MHz = 400.0;
    cp.freq_hi_MHz = 800.0;
    cp.dt_sample = 1.0e-3;
    cp.nt_chunk = kv.get_long("nt_chunk", 0);
    cp.ntrees = 2;

    int tree_size = kv.get_long("tree_size", 0);
    int cg = kv.get_long("cg", 0);
    cp.tree_size = { tree_size, tree_size };
    cp.nds = { 1, 2 };
    cp.nups = { 1, 1 };
    cp.nbeta = { 1 };
    cp.nsm = { 1 };
    cp.nbits = { 32 };
    cp.peak_finder = { "ab4" };
    cp.dm_coarse_graining_factor = { cg };
    cp.time_coarse_graining_factor = { cg };

    cp.finalize(0);
    return cp;
}


int main(int argc, char **argv)
{
    try {
        npy::cmdline cl(argc, argv, 1, 3);
        bonsai::config_params cp = make_config(cl.kv);

        npy::array<float> x = npy::read<float> (cl.inputs[0]);
        const long nfreq = cp.nfreq;
        const long nt_chunk = cp.nt_chunk;

        if ((x.shape.size() != 2) || (long(x.shape[0]) != nfreq) || (x.shape[1] % nt_chunk != 0))
            throw runtime_error("expected x of shape (nfreq, ntime), with ntime a multiple of nt_chunk");

        const long ntime = x.shape[1];
        const long nchunks = ntime / nt_chunk;

        // verbosity = 0: the analytic variance is computed silently, in the constructor.
        bonsai::dedisperser::initializer ini;
        ini.use_analytic_normalization = true;
        ini.verbosity = 0;
        bonsai::dedisperser dedisp(cp, ini);

        vector<float> weights(nfreq * nt_chunk, 1.0f);
        vector<vector<float>> tm(2);
        vector<long> ndmc(2), ntc(2);

        for (int itree = 0; itree < 2; itree++) {
            ndmc[itree] = dedisp.ndm_coarse[itree];
            ntc[itree] = dedisp.nt_coarse_per_chunk[itree];
            tm[itree].resize(ndmc[itree] * nchunks * ntc[itree]);
        }

        for (long c = 0; c < nchunks; c++) {
            dedisp.run(&x.data[c * nt_chunk], ntime, &weights[0], nt_chunk);
            vector<shared_ptr<bonsai::coarse_trigger_set>> ts = dedisp.get_triggers();

            for (int itree = 0; itree < 2; itree++) {
                const bonsai::coarse_trigger_set &t = *ts[itree];
                if ((t.nsm != 1) || (t.nbeta != 1) || (t.ndm_coarse != ndmc[itree]) || (t.nt_coarse_per_chunk != ntc[itree]))
                    throw runtime_error("unexpected coarse_trigger_set shape");

                // Row idm of the output is the concatenation over chunks of the trigger rows.
                const long nt_tot = nchunks * ntc[itree];
                for (long idm = 0; idm < ndmc[itree]; idm++)
                    for (long it = 0; it < ntc[itree]; it++)
                        tm[itree][idm * nt_tot + c * ntc[itree] + it] = t.triggers[idm * t.tm_stride_dm + it];
            }
        }

        dedisp.end_dedispersion();

        vector<double> params;
        for (int itree = 0; itree < 2; itree++) {
            params.push_back(cp.coarse_trigger_dm[itree]);
            params.push_back(cp.coarse_trigger_dt[itree]);
            params.push_back(cp.trigger_lag_dt[itree]);
            params.push_back(cp.nt_ftree_pad[itree]);
            params.push_back(cp.nt_tree[itree]);
        }

        for (int itree = 0; itree < 2; itree++)
            npy::write<float> (cl.outputs[itree], { size_t(ndmc[itree]), size_t(nchunks * ntc[itree]) }, &tm[itree][0]);
        npy::write<double> (cl.outputs[2], { 2, 5 }, &params[0]);
    }
    catch (std::exception &e) {
        fprintf(stderr, "driver: %s\n", e.what());
        return 1;
    }

    return 0;
}
