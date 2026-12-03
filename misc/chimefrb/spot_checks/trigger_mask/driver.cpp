// Old-side driver for the 'trigger_mask' spot test.
//
//    driver <wmedian.npy> <triggers.npy> <out.npy> <flags.npy> <geom.npy> it0=<int> it1=<int> [config]
//
// Runs fine_grained_trigger_state::_rv_mask_triggers(), which zeroes the coarse triggers of
// the current iteration (coarse time samples it0 <= t < it1) in the DM cells that depend on
// a DM bin without a reliable variance estimate, for one tree.
//
//    wmedian   (nbins, naux)                          float32   the bin weights Omega
//    triggers  (ndm_coarse, nsm*nbeta, nt_coarse)     float32   one chunk's coarse triggers
//    out       (ndm_coarse, nsm*nbeta, nt_coarse)     float32   the same, after masking
//    flags     (nbins, nsm*nbeta)                     int32     bonsai's per-bin flags ('mtmp')
//    geom      (5,)                                   int64     tree_size, dm_coarse_graining_factor,
//                                                               nclip, nbins, naux
//
// [config] is a one-tree bonsai config, as key=value: tree_size, nds, nups, nbeta,
// peak_finder, nt_chunk, nt_tree, nt_ftree_pad, dm_cg, t_cg, nclip, nbins.
//
// Bonsai reads its flags with a stride of nsm*nbeta where nprof = npf*nups is meant (see
// notes/chimefrb.tex, section 9). When nsm*nbeta > npf*nups, that reads past the end of
// rv_wmedian, so the driver refuses such a config.
//
// LIBS: -lbonsai -lrf_kernels

#include <bonsai_internals.hpp>

#include "../npy.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <exception>
#include <stdexcept>

using namespace std;


// fine_grained_trigger_state keeps the estimator's helpers and buffers protected. A test
// driver may reach them: this subclass makes them public, and adds nothing else.
struct exposed_state : public bonsai::fine_grained_trigger_state {
    using bonsai::fine_grained_trigger_state::fine_grained_trigger_state;
    using bonsai::fine_grained_trigger_state::_rv_mask_triggers;
    using bonsai::fine_grained_trigger_state::rv_wmedian;
    using bonsai::fine_grained_trigger_state::mtmp;
};


static bonsai::config_params make_config(const npy::params &kv)
{
    bonsai::config_params cp;
    cp.nfreq = 64;
    cp.freq_lo_MHz = 400.0;
    cp.freq_hi_MHz = 800.0;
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
    cp.finalize(0);
    return cp;
}


int main(int argc, char **argv)
{
    try {
        npy::cmdline cl(argc, argv, 2, 3);
        bonsai::config_params cp = make_config(cl.kv);

        // No mask filler: the trigger mask does not use one.
        exposed_state st(cp, bonsai::dedispersion_tree::initializer(), 0);
        bonsai::coarse_trigger_set ts(cp, 0);

        const long n1 = st.nsm * st.nbeta;
        const long n2 = st.npf * st.nups;
        if (n1 > n2)
            throw runtime_error("nsm*nbeta > npf*nups, where _rv_mask_triggers() reads out of bounds");

        npy::array<float> wmedian = npy::read<float> (cl.inputs[0]);
        npy::array<float> triggers = npy::read<float> (cl.inputs[1]);
        if (wmedian.size() != st.rv_wmedian.size())
            throw runtime_error("wmedian has the wrong size");
        if (long(triggers.size()) != ts.ntr_tot)
            throw runtime_error("triggers has the wrong size");

        st.rv_wmedian = wmedian.data;
        memcpy(ts.triggers, &triggers.data[0], ts.ntr_tot * sizeof(float));

        st._rv_mask_triggers(ts, cl.kv.get_long("it0", -1), cl.kv.get_long("it1", -1));

        vector<int32_t> flags(st.rv_nbins * n1);
        for (long i = 0; i < st.rv_nbins * n1; i++)
            flags[i] = st.mtmp[i];

        vector<int64_t> geom = { cp.tree_size[0], cp.dm_coarse_graining_factor[0], st.rv_nclip, st.rv_nbins, st.naux };

        npy::write<float> (cl.outputs[0], { size_t(ts.ndm_coarse), size_t(n1), size_t(ts.nt_coarse_per_chunk) }, ts.triggers);
        npy::write<int32_t> (cl.outputs[1], { size_t(st.rv_nbins), size_t(n1) }, &flags[0]);
        npy::write<int64_t> (cl.outputs[2], geom);
    }
    catch (std::exception &e) {
        fprintf(stderr, "driver: %s\n", e.what());
        return 1;
    }

    return 0;
}
