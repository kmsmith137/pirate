// Old-side driver for the 'estimator_steps' spot test.
//
// Runs one step of bonsai's running variance estimator (fine_grained_trigger_state, the
// 'rv' path) on a state given as input, for one tree. Three modes, one per step:
//
//    driver <T.npy> <hist.npy> <m.npy> <vbuf.npy> <wbuf.npy> <geom.npy> mode=vbuf niter=<int> [config]
//
//       _rv_update_vbuf() then _rv_update_wbuf(), for every DM bin, at iteration 'niter',
//       with the record history 'hist' in the mask filler's ring buffer.
//
//       T      (nfreq_bins, nbins, naux)   float32   the transfer matrix
//       hist   (nchunks, nfreq_bins)       float32   record entry k is chunk k's
//       m      (nbins, naux)               float32   bonsai's wtmp/ndm: every DM index of a
//                                                    bin gets 'tv' = m of its bin
//       vbuf   (nbins, naux, 2)            float32   the ring-buffer row just written
//       wbuf   (nbins, naux)               float32
//
//    driver <vbuf.npy> <wbuf.npy> <wmedian.npy> <geom.npy> mode=wmedian niter=<int> [config]
//
//       _rv_update_wmedian(), for every DM bin, on the given ring buffers.
//
//       vbuf     (nbins, nt_max, naux, 2)  float32   bonsai's rv_vbuf (rows are cyclic)
//       wbuf     (nbins, nt_max, naux)     float32   bonsai's rv_wbuf
//       wmedian  (nbins, naux)             float32   Omega
//
//    driver <wmedian.npy> <wt.npy> <geom.npy> mode=wt [config]
//
//       _rv_update_wt(): the interpolation from DM bins to DM indices.
//
//       wmedian  (nbins, naux)             float32
//       wt       (tree_size, naux)         float32
//
// Every mode also writes 'geom', int64: (tree_size, nt_tree, nt_ftree_pad, nds, nups, nsm*nbeta,
// npf*nups, nclip, nbins, nt_min, nt_max, rb_capacity), then the nbins+1 DM bin edges.
//
// [config] is a one-tree bonsai config, as key=value: nfreq, freq_lo, freq_hi, nt_chunk,
// tree_size, nds, nups, nbeta, peak_finder, nt_tree, nt_ftree_pad, nclip, nbins, nt_min,
// nt_max, threshold, nfreq_bins.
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


// fine_grained_trigger_state keeps the estimator's helpers and buffers protected. A test
// driver may reach them: this subclass makes them public, and adds nothing else.
struct exposed_state : public bonsai::fine_grained_trigger_state {
    using bonsai::fine_grained_trigger_state::fine_grained_trigger_state;
    using bonsai::fine_grained_trigger_state::_rv_update_vbuf;
    using bonsai::fine_grained_trigger_state::_rv_update_wbuf;
    using bonsai::fine_grained_trigger_state::_rv_update_wmedian;
    using bonsai::fine_grained_trigger_state::_rv_update_wt;
    using bonsai::fine_grained_trigger_state::rv_bin_delim;
    using bonsai::fine_grained_trigger_state::rv_vbuf;
    using bonsai::fine_grained_trigger_state::rv_wbuf;
    using bonsai::fine_grained_trigger_state::rv_wmedian;
    using bonsai::fine_grained_trigger_state::ntransforms_so_far;
};


static string get_mode(int argc, char **argv)
{
    for (int i = 1; i < argc; i++)
        if (!strncmp(argv[i], "mode=", 5))
            return argv[i] + 5;
    throw runtime_error("missing mode=vbuf|wmedian|wt");
}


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


static vector<int64_t> make_geom(const bonsai::config_params &cp, const exposed_state &st, long rb_capacity)
{
    vector<int64_t> g = { cp.tree_size[0], cp.nt_tree[0], cp.nt_ftree_pad[0], cp.nds[0], cp.nups[0],
                          st.nsm * st.nbeta, st.npf * st.nups, st.rv_nclip, st.rv_nbins, st.rv_nt_min,
                          st.rv_nt_max, rb_capacity };
    for (int b = 0; b <= st.rv_nbins; b++)
        g.push_back(st.rv_bin_delim[b]);
    return g;
}


static void run_vbuf(const npy::cmdline &cl)
{
    bonsai::config_params cp = make_config(cl.kv);
    long niter = cl.kv.get_long("niter", -1);

    // fine_grained_trigger_state's constructor computes the transfer matrix on the fly (and
    // prints a progress bar) unless the config already holds one. So T is planted first.
    npy::array<float> T = npy::read<float> (cl.inputs[0]);
    long naux = cp.nsm[0] * cp.nbeta[0] * cp.npf[0] * cp.nups[0];
    if (long(T.size()) != cp.variance_nfreq_bins * cp.variance_ndm_bins[0] * naux)
        throw runtime_error("T has the wrong size");

    float *tp = new float[T.size()];
    memcpy(tp, &T.data[0], T.size() * sizeof(float));
    cp.transfer_matrices[0] = shared_ptr<float> (tp, std::default_delete<float[]>());

    auto mf = make_shared<bonsai::online_mask_filler> (cp);
    bonsai::dedispersion_tree::initializer ini;
    ini.rfi_mask_filler = mf;
    exposed_state st(cp, ini, 0);

    const long nfb = mf->nfreq_c;
    const long cap = mf->rb_capacity;
    const long nbins = st.rv_nbins;

    // The record history, as in the variance_record driver.
    npy::array<float> hist = npy::read<float> (cl.inputs[1]);
    const long nchunks = hist.shape[0];
    if ((hist.shape.size() != 2) || (long(hist.shape[1]) != nfb))
        throw runtime_error("expected an (nchunks, nfreq_bins) history");
    for (long c = 0; c < nchunks; c++)
        for (long i = 0; i < nfb; i++)
            mf->rb_variance[i*cap + (c % cap)] = hist.data[c*nfb + i];
    mf->nchunks_processed = nchunks;

    // Every DM index of bin b gets tv = m[b], so bonsai's sum over the bin is ndm_b * m[b].
    npy::array<float> m = npy::read<float> (cl.inputs[2]);
    if (long(m.size()) != nbins * naux)
        throw runtime_error("m has the wrong size");
    for (long b = 0; b < nbins; b++)
        for (long d = st.rv_bin_delim[b]; d < st.rv_bin_delim[b+1]; d++)
            for (long j = 0; j < naux; j++)
                st.tv[d*naux + j] = m.data[b*naux + j];

    // As in fine_grained_trigger_state::process_variance(), which is not called, since it
    // would also run the median and the trigger mask.
    st.ntransforms_so_far = niter;
    int ndm_valid = niter * st.nt_itree - st.nt_ftree_pad + 1;
    ndm_valid = max(ndm_valid, 0);
    ndm_valid = min(ndm_valid, st.ndm_fine);

    for (int b = 0; b < nbins; b++) {
        st._rv_update_vbuf(ndm_valid, b);
        st._rv_update_wbuf(b);
    }

    const long it0 = niter % st.rv_nt_max;
    vector<float> vbuf(nbins * naux * 2);
    vector<float> wbuf(nbins * naux);
    for (long b = 0; b < nbins; b++) {
        memcpy(&vbuf[b*naux*2], &st.rv_vbuf[(b*st.rv_nt_max + it0) * naux * 2], naux * 2 * sizeof(float));
        memcpy(&wbuf[b*naux], &st.rv_wbuf[(b*st.rv_nt_max + it0) * naux], naux * sizeof(float));
    }

    npy::write<float> (cl.outputs[0], { size_t(nbins), size_t(naux), 2 }, &vbuf[0]);
    npy::write<float> (cl.outputs[1], { size_t(nbins), size_t(naux) }, &wbuf[0]);
    npy::write<int64_t> (cl.outputs[2], make_geom(cp, st, cap));
}


static void run_wmedian(const npy::cmdline &cl)
{
    // No mask filler: the median step does not use one.
    bonsai::config_params cp = make_config(cl.kv);
    exposed_state st(cp, bonsai::dedispersion_tree::initializer(), 0);

    npy::array<float> vbuf = npy::read<float> (cl.inputs[0]);
    npy::array<float> wbuf = npy::read<float> (cl.inputs[1]);
    if ((vbuf.size() != st.rv_vbuf.size()) || (wbuf.size() != st.rv_wbuf.size()))
        throw runtime_error("vbuf or wbuf has the wrong size");

    st.rv_vbuf = vbuf.data;
    st.rv_wbuf = wbuf.data;
    st.ntransforms_so_far = cl.kv.get_long("niter", -1);

    for (int b = 0; b < st.rv_nbins; b++)
        st._rv_update_wmedian(b);

    npy::write<float> (cl.outputs[0], { size_t(st.rv_nbins), size_t(st.naux) }, &st.rv_wmedian[0]);
    npy::write<int64_t> (cl.outputs[1], make_geom(cp, st, 0));
}


static void run_wt(const npy::cmdline &cl)
{
    bonsai::config_params cp = make_config(cl.kv);
    exposed_state st(cp, bonsai::dedispersion_tree::initializer(), 0);

    npy::array<float> wmedian = npy::read<float> (cl.inputs[0]);
    if (wmedian.size() != st.rv_wmedian.size())
        throw runtime_error("wmedian has the wrong size");

    st.rv_wmedian = wmedian.data;
    st._rv_update_wt();

    npy::write<float> (cl.outputs[0], { size_t(st.ndm_fine), size_t(st.naux) }, st.wt);
    npy::write<int64_t> (cl.outputs[1], make_geom(cp, st, 0));
}


int main(int argc, char **argv)
{
    try {
        string mode = get_mode(argc, argv);

        if (mode == "vbuf")
            run_vbuf(npy::cmdline(argc, argv, 3, 3));
        else if (mode == "wmedian")
            run_wmedian(npy::cmdline(argc, argv, 2, 2));
        else if (mode == "wt")
            run_wt(npy::cmdline(argc, argv, 1, 2));
        else {
            fprintf(stderr, "driver: unknown mode '%s'\n", mode.c_str());
            return 2;
        }
    }
    catch (std::exception &e) {
        fprintf(stderr, "driver: %s\n", e.what());
        return 1;
    }

    return 0;
}
