// Old-side driver for the 'running_estimator' spot test.
//
//    driver <T.npy> <record.npy> <m.npy> <wmedian.npy> <wt.npy> <triggers.npy> <geom.npy> [config]
//
// Runs bonsai's running variance estimator for one tree over a whole synthetic run, in the
// order bonsai's dedisperser runs it: for each chunk, the mask filler's record entry, then
// fine_grained_trigger_state::process_variance() once per tree iteration in the chunk.
//
//    T         (nfreq_bins, nbins, naux)                     float32   the transfer matrix
//    record    (nchunks, nfreq_bins)                         float32   record entry of each chunk
//    m         (niter, nbins, naux)                          float32   bonsai's wtmp/ndm in each
//                                                                      iteration: every DM index
//                                                                      of a bin gets 'tv' = m
//    wmedian   (niter, nbins, naux)                          float32   Omega after each iteration
//    wt        (niter, tree_size, naux)                      float32   the per-DM weights
//    triggers  (nchunks, ndm_coarse, nsm*nbeta, nt_coarse)   float32   1 where a coarse trigger
//                                                                      survives the mask, else 0
//    geom      (5,)                                          int64     rb_capacity, iterations per
//                                                                      chunk, ndm_coarse,
//                                                                      nt_coarse, nt_coarse per
//                                                                      iteration
//
// niter = nchunks * (iterations per chunk). The record entries are written into the mask
// filler's ring buffer directly, rather than computed by process_chunk(), which the
// variance_record test covers. Nothing is dedispersed: 'tv' is set from m.
//
// [config] is a one-tree bonsai config, as key=value: nfreq, freq_lo, freq_hi, nt_chunk,
// tree_size, nds, nups, nbeta, peak_finder, nt_tree, nt_ftree_pad, dm_cg, t_cg, nclip, nbins,
// nt_min, nt_max, threshold, nfreq_bins.
//
// LIBS: -lbonsai -lrf_kernels

#include <bonsai_internals.hpp>

#include "../npy.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <exception>
#include <stdexcept>

using namespace std;


// fine_grained_trigger_state keeps its buffers protected. A test driver may reach them: this
// subclass makes the ones it reads public, and adds nothing else.
struct exposed_state : public bonsai::fine_grained_trigger_state {
    using bonsai::fine_grained_trigger_state::fine_grained_trigger_state;
    using bonsai::fine_grained_trigger_state::rv_bin_delim;
    using bonsai::fine_grained_trigger_state::rv_wmedian;
};


static bonsai::config_params make_config(const npy::params &kv)
{
    bonsai::config_params cp;
    cp.nfreq = kv.get_long("nfreq", 0);
    cp.freq_lo_MHz = kv.get_double("freq_lo", 400.0);
    cp.freq_hi_MHz = kv.get_double("freq_hi", 800.0);
    cp.dt_sample = 1.0e-3;
    cp.nt_chunk = kv.get_long("nt_chunk", 0);
    cp.ntrees = 1;
    cp.tree_size = { int(kv.get_long("tree_size", 0)) };
    cp.nds = { int(kv.get_long("nds", 1)) };
    cp.nups = { int(kv.get_long("nups", 1)) };
    cp.peak_finder = { kv.get("peak_finder", "ab4") };
    cp.nt_tree = { int(kv.get_long("nt_tree", 0)) };
    cp.nt_ftree_pad = { int(kv.get_long("nt_ftree_pad", 0)) };
    cp.dm_coarse_graining_factor = { int(kv.get_long("dm_cg", 16)) };
    cp.time_coarse_graining_factor = { int(kv.get_long("t_cg", 16)) };

    int nbeta = kv.get_long("nbeta", 1);
    cp.nbeta = { nbeta };
    if (nbeta > 1) {
        cp.beta_depth = { 2 };
        cp.beta_min = { -1.5 };
        cp.beta_max = { 1.5 };
    }

    cp.variance_est_nclip = { int(kv.get_long("nclip", 32)) };
    cp.variance_ndm_bins = { int(kv.get_long("nbins", 8)) };
    cp.variance_nt_min = { int(kv.get_long("nt_min", 5)) };
    cp.variance_nt_max = { int(kv.get_long("nt_max", 11)) };
    cp.variance_stability_threshold = kv.get_double("threshold", 0.2);
    cp.variance_nfreq_bins = kv.get_long("nfreq_bins", 16);
    cp.variance_timescale = 200.0;   // only checked for being positive
    cp.finalize(0);
    return cp;
}


int main(int argc, char **argv)
{
    try {
        npy::cmdline cl(argc, argv, 3, 4);
        bonsai::config_params cp = make_config(cl.kv);

        // fine_grained_trigger_state's constructor computes the transfer matrix on the fly
        // (and prints a progress bar) unless the config already holds one. So T is planted.
        npy::array<float> T = npy::read<float> (cl.inputs[0]);
        const long naux = cp.nsm[0] * cp.nbeta[0] * cp.npf[0] * cp.nups[0];
        const long nfb = cp.variance_nfreq_bins;
        const long nbins = cp.variance_ndm_bins[0];
        if (long(T.size()) != nfb * nbins * naux)
            throw runtime_error("T has the wrong size");

        float *tp = new float[T.size()];
        memcpy(tp, &T.data[0], T.size() * sizeof(float));
        cp.transfer_matrices[0] = shared_ptr<float> (tp, std::default_delete<float[]>());

        auto mf = make_shared<bonsai::online_mask_filler> (cp);
        bonsai::dedispersion_tree::initializer ini;
        ini.rfi_mask_filler = mf;
        exposed_state st(cp, ini, 0);
        bonsai::coarse_trigger_set ts(cp, 0);

        const long cap = mf->rb_capacity;
        const long ndm = st.ndm_fine;
        const long tpc = cp.ntrees_per_chunk[0];
        const long ntc = ts.nt_coarse_per_chunk;
        const long ntc_iter = ntc / tpc;

        npy::array<float> record = npy::read<float> (cl.inputs[1]);
        npy::array<float> m = npy::read<float> (cl.inputs[2]);
        const long nchunks = record.shape[0];
        const long niter = nchunks * tpc;

        if ((record.shape.size() != 2) || (long(record.shape[1]) != nfb))
            throw runtime_error("expected an (nchunks, nfreq_bins) record");
        if (long(m.size()) != niter * nbins * naux)
            throw runtime_error("expected m of shape (nchunks * iterations per chunk, nbins, naux)");

        vector<float> wmedian(niter * nbins * naux);
        vector<float> wt(niter * ndm * naux);
        vector<float> triggers(nchunks * ts.ntr_tot);

        for (long c = 0; c < nchunks; c++) {
            // What online_mask_filler::process_chunk() does to the record.
            for (long i = 0; i < nfb; i++)
                mf->rb_variance[i*cap + (c % cap)] = record.data[c*nfb + i];
            mf->nchunks_processed = c + 1;

            for (long i = 0; i < ts.ntr_tot; i++)
                ts.triggers[i] = 1.0;

            for (long k = 0; k < tpc; k++) {
                const long l = c*tpc + k;
                for (long b = 0; b < nbins; b++)
                    for (long d = st.rv_bin_delim[b]; d < st.rv_bin_delim[b+1]; d++)
                        for (long j = 0; j < naux; j++)
                            st.tv[d*naux + j] = m.data[(l*nbins + b)*naux + j];

                st.process_variance(ts, k * ntc_iter, (k+1) * ntc_iter);

                memcpy(&wmedian[l*nbins*naux], &st.rv_wmedian[0], nbins * naux * sizeof(float));
                memcpy(&wt[l*ndm*naux], st.wt, ndm * naux * sizeof(float));
            }

            memcpy(&triggers[c * ts.ntr_tot], ts.triggers, ts.ntr_tot * sizeof(float));
        }

        vector<int64_t> geom = { cap, tpc, ts.ndm_coarse, ntc, ntc_iter };
        const long n1 = st.nsm * st.nbeta;

        npy::write<float> (cl.outputs[0], { size_t(niter), size_t(nbins), size_t(naux) }, &wmedian[0]);
        npy::write<float> (cl.outputs[1], { size_t(niter), size_t(ndm), size_t(naux) }, &wt[0]);
        npy::write<float> (cl.outputs[2], { size_t(nchunks), size_t(ts.ndm_coarse), size_t(n1), size_t(ntc) }, &triggers[0]);
        npy::write<int64_t> (cl.outputs[3], geom);
    }
    catch (std::exception &e) {
        fprintf(stderr, "driver: %s\n", e.what());
        return 1;
    }

    return 0;
}
