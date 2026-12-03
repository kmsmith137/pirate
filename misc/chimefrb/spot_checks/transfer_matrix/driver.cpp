// Old-side driver for the 'transfer_matrix' spot test.
//
//    driver <out_T.npy> <out_avar.npy> <out_T64.npy> <out_avar64.npy> <out_delim.npy>
//           nfreq=<int> freq_lo=<MHz> freq_hi=<MHz> tree_size=<int> nfreq_bins=<int>
//           nbins=<int> nclip=<int>
//
// Runs bonsai::config_params::_compute_analytic_variance() (through get_transfer_matrix() and
// get_analytic_variance()) on a one-tree config built by hand: a unit impulse in each input
// channel in turn, pushed as a sparse pulse through the gridding, the tree and the ab4 peak
// finder, and the squared response summed over time (notes/chimefrb.tex, section 8.1). No input
// arrays: the config is the input.
//
//    out_T      (nfreq_bins, nbins, npf)  float32   the transfer matrix: T[fbar, dbar, p] is the
//                                                   variance of profile p's output, averaged
//                                                   over the DM indices of bin dbar, for unit
//                                                   variance in the channels of frequency bin
//                                                   fbar (BONSAI's order, highest frequency
//                                                   first) and zero elsewhere
//    out_avar   (tree_size, npf)          float32   the variance of every DM index, for unit
//                                                   variance in every channel
//    out_T64    (nfreq_bins, nbins, npf)  float64   the same two arrays, from the same
//    out_avar64 (tree_size, npf)          float64   per-channel responses, summed in float64
//    out_delim  (nfreq_bins+1 + nbins+1)  int64     bonsai's make_delim() bin edges: first the
//                                                   frequency bins over [0, nfreq), then the DM
//                                                   bins over [nclip, tree_size)
//
// Bonsai sums both arrays in float32, one term at a time, and in T that is about 16000 terms of
// similar size per element (64 channels times 252 DM indices, at nfreq = 1024 and tree_size =
// 2048), which costs about 1e-4 relative. That is far more than the per-channel responses carry,
// so the driver also repeats bonsai's loop with float64 sums (transfer_matrix_float64()): the
// test compares pirate with those, and uses the float32 arrays to show what bonsai's own
// rounding is.
//
// The tree is the plainest one bonsai has: nds = nups = 1, one spectral index, no scattering
// trials. One spectral index must also mean no spectral WEIGHTING, since pirate has none to
// compare against: the driver checks that bonsai builds no spectral-index table, and that its
// gridding weights every tree channel by exactly 1. It throws otherwise.
//
// LIBS: -lbonsai -lrf_kernels

#include <bonsai_internals.hpp>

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
    cp.freq_lo_MHz = kv.get_double("freq_lo", 400.0);
    cp.freq_hi_MHz = kv.get_double("freq_hi", 800.0);
    cp.ntrees = 1;
    cp.tree_size = { int(kv.get_long("tree_size", 0)) };
    cp.nds = { 1 };
    cp.nups = { 1 };
    cp.nbeta = { 1 };
    cp.nsm = { 1 };
    cp.peak_finder = { "ab4" };

    // Timing and coarse-graining: required by finalize(), irrelevant to the variance.
    cp.dt_sample = 1.0e-3;
    cp.nt_chunk = 1024;
    cp.nt_tree = { 1024 };
    cp.dm_coarse_graining_factor = { 16 };
    cp.time_coarse_graining_factor = { 16 };

    cp.variance_nfreq_bins = kv.get_long("nfreq_bins", 16);
    cp.variance_ndm_bins = { int(kv.get_long("nbins", 8)) };
    cp.variance_est_nclip = { int(kv.get_long("nclip", 32)) };

    cp.finalize(0);
    return cp;
}


// Throws unless the tree applies no spectral weighting. Bonsai weights in two places: the
// spectral-index trials (a fanout near the end of the tree, absent when nbeta = 1), and the
// gridding, which weights every tree channel by (nu / nu_c)^beta_fid. With nbeta = 1, beta_fid is
// the one spectral index searched, (beta_min + beta_max) / 2, so "one spectral index" and "no
// weighting" are the same thing only when it is exactly 0. (The weight is then pow(x, -0.0),
// which is exactly 1.)
static void check_no_spectral_weighting(const bonsai::config_params &cp)
{
    if ((cp.nbeta[0] != 1) || (cp.nsm[0] != 1) || (cp.nups[0] != 1))
        throw runtime_error("expected nbeta = nsm = nups = 1");

    if (bonsai::trial_spectral_index_table::from_config(cp, 0))
        throw runtime_error("bonsai built a spectral-index table for nbeta = 1");

    shared_ptr<bonsai::gridding> gp = bonsai::gridding::from_config(cp, 0);
    if (gp->beta_fid != 0.0)
        throw runtime_error("the gridding's spectral index beta_fid is " + to_string(gp->beta_fid) + ", not 0");
}


// The loop of bonsai::config_params::_compute_analytic_variance() (config_params.cpp), with the
// two sums in float64. Everything else is bonsai's: the gridding, the sparse tree and peak
// finder, and the per-channel squared responses (chan_var, float32). The loop order and the
// division by the bin size are kept, so that the only difference is the precision of the sums.
static void transfer_matrix_float64(bonsai::config_params &cp, vector<double> &T64, vector<double> &avar64)
{
    const int nfreq = cp.nfreq;
    const int nfreq_bins = cp.variance_nfreq_bins;
    const int ndm_bins = cp.variance_ndm_bins[0];
    const int tree_size = cp.tree_size[0];
    const int tree_rank = bonsai::integer_log2(tree_size);
    const int naux = cp.nsm[0] * cp.nbeta[0] * cp.npf[0] * cp.nups[0];
    const int nups = cp.nups[0];

    vector<int> freq_delim = bonsai::make_delim(0, nfreq, nfreq_bins);
    vector<int> dm_delim = bonsai::make_delim(cp.variance_est_nclip[0], tree_size, ndm_bins);
    vector<float> chan_var(tree_size * naux, 0.0);

    shared_ptr<bonsai::gridding> gp = bonsai::gridding::from_config(cp, 0);
    shared_ptr<bonsai::ftree_transform> ftrans = bonsai::ftree_transform::from_config(cp, 0);

    T64.assign(nfreq_bins * ndm_bins * naux, 0.0);
    avar64.assign(tree_size * naux, 0.0);

    int bfreq = 0;
    for (int ifreq = 0; ifreq < nfreq; ifreq++) {
        if (ifreq >= freq_delim[bfreq+1])
            bfreq++;

        bonsai::sparse_pulse sp(nfreq);
        sp.add_data(ifreq, 0, 1.0);

        bonsai::sparse_pulse sp2(tree_size);
        gp->grid_sparse_pulse(sp2, sp);
        sp2.ftree_iterate(tree_rank, ftrans->input_depth, 0, tree_size);
        ftrans->apply_sparse(sp2, 0, tree_size);
        sp2.extract_auto_correlation(&chan_var[0], 0, tree_size, nups);

        for (int i = 0; i < tree_size * naux; i++)
            avar64[i] += chan_var[i];

        for (int bdm = 0; bdm < ndm_bins; bdm++)
            for (int idm = dm_delim[bdm]; idm < dm_delim[bdm+1]; idm++)
                for (int j = 0; j < naux; j++)
                    T64[bfreq*ndm_bins*naux + bdm*naux + j] += double(chan_var[idm*naux + j]) / (dm_delim[bdm+1] - dm_delim[bdm]);
    }
}


int main(int argc, char **argv)
{
    try {
        npy::cmdline cl(argc, argv, 0, 5);

        bonsai::config_params cp = make_config(cl.kv);
        check_no_spectral_weighting(cp);

        const long nfreq_bins = cp.variance_nfreq_bins;
        const long nbins = cp.variance_ndm_bins[0];
        const long tree_size = cp.tree_size[0];
        const long naux = cp.nsm[0] * cp.nbeta[0] * cp.npf[0] * cp.nups[0];

        // noisy=false: no progress bar. Both calls share one computation (the first fills both
        // arrays, and the second returns the cached one).
        shared_ptr<float> T = cp.get_transfer_matrix(0, false);
        shared_ptr<float> avar = cp.get_analytic_variance(0, false);

        vector<double> T64, avar64;
        transfer_matrix_float64(cp, T64, avar64);

        vector<int> fd = bonsai::make_delim(0, cp.nfreq, nfreq_bins);
        vector<int> dd = bonsai::make_delim(cp.variance_est_nclip[0], tree_size, nbins);
        vector<int64_t> delim(fd.begin(), fd.end());
        delim.insert(delim.end(), dd.begin(), dd.end());

        npy::write<float> (cl.outputs[0], { size_t(nfreq_bins), size_t(nbins), size_t(naux) }, T.get());
        npy::write<float> (cl.outputs[1], { size_t(tree_size), size_t(naux) }, avar.get());
        npy::write<double> (cl.outputs[2], { size_t(nfreq_bins), size_t(nbins), size_t(naux) }, &T64[0]);
        npy::write<double> (cl.outputs[3], { size_t(tree_size), size_t(naux) }, &avar64[0]);
        npy::write<int64_t> (cl.outputs[4], delim);
    }
    catch (std::exception &e) {
        fprintf(stderr, "driver: %s\n", e.what());
        return 1;
    }

    return 0;
}
