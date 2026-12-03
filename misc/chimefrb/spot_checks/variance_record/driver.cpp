// Old-side driver for the 'variance_record' spot test.
//
// bonsai::online_mask_filler keeps the variance record: once per chunk, the mean of
// W^2 V over each frequency bin of the mask filler's state, in a ring buffer. Two modes:
//
//    driver <in.npy> <state.npy> <record.npy> mode=record [config]
//
//       Runs process_chunk() on consecutive chunks of one (intensity, weights) pair, from
//       a zero state, and returns the kernel's state and the new record entry after each.
//
//       in        (2, nfreq, nchunks*nt_chunk)   float32   intensity, weights
//       state     (nchunks, 3, nfreq)            float32   V, D, W after each chunk
//       record    (nchunks, nfreq_bins)          float32   the entry written by each chunk
//
//    driver <hist.npy> <queries.npy> <vtmp.npy> <frac_delay.npy> <geom.npy> mode=sweep [config]
//
//       Writes a history of record entries into the ring buffer, as process_chunk() would,
//       then calls eval_sweep_variance() in groups of four, the first of each group with
//       update=false and the others with update=true (as the estimator does).
//
//       hist        (nchunks, nfreq_bins)        float32   entry k is chunk k's
//       queries     (nq, 4, 2)                   float64   (ns_d, ns_f) per call
//       vtmp        (nq, 4, nfreq_bins, 2)       float32   the (min, max) array after each call
//       frac_delay  (nfreq_bins+1,)              float32
//       geom        (2,)                         int64     rb_capacity, nchunks_processed
//
// [config] is a one-tree bonsai config, as key=value: nfreq, freq_lo, freq_hi (MHz),
// dt_sample (s), nt_chunk, tree_size, nds, nups, nt_ftree_pad, nfreq_bins, and the two
// timescales (s), variance_timescale and reweighting_timescale. The tree only sets the
// ring buffer's capacity.
//
// LIBS: -lbonsai -lrf_kernels

#include <bonsai_internals.hpp>
#include <rf_kernels/online_mask_filler.hpp>

#include "../npy.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <exception>
#include <stdexcept>

using namespace std;


// The mode decides how many files come before the key=value arguments, so it is read first.
static string get_mode(int argc, char **argv)
{
    for (int i = 1; i < argc; i++)
        if (!strncmp(argv[i], "mode=", 5))
            return argv[i] + 5;
    throw runtime_error("missing mode=record|sweep");
}


static bonsai::config_params make_config(const npy::params &kv)
{
    bonsai::config_params cp;
    cp.nfreq = kv.get_long("nfreq", 0);
    cp.freq_lo_MHz = kv.get_double("freq_lo", 400.0);
    cp.freq_hi_MHz = kv.get_double("freq_hi", 800.0);
    cp.dt_sample = kv.get_double("dt_sample", 1.0e-3);
    cp.nt_chunk = kv.get_long("nt_chunk", 0);
    cp.ntrees = 1;
    cp.tree_size = { int(kv.get_long("tree_size", 0)) };
    cp.nds = { int(kv.get_long("nds", 1)) };
    cp.nups = { int(kv.get_long("nups", 1)) };
    cp.nt_ftree_pad = { int(kv.get_long("nt_ftree_pad", 16)) };
    cp.dm_coarse_graining_factor = { 16 };
    cp.time_coarse_graining_factor = { 16 };
    cp.variance_nfreq_bins = kv.get_long("nfreq_bins", 16);
    cp.variance_timescale = kv.get_double("variance_timescale", 200.0);
    cp.reweighting_timescale = kv.get_double("reweighting_timescale", 0.0);
    cp.finalize(0);   // verbosity 0: bonsai prints nothing
    return cp;
}


static void run_record(const npy::cmdline &cl)
{
    bonsai::config_params cp = make_config(cl.kv);
    bonsai::online_mask_filler mf(cp);

    npy::array<float> in = npy::read<float> (cl.inputs[0]);
    const long F = cp.nfreq;
    const long C = cp.nt_chunk;
    const long nfb = mf.nfreq_c;

    if ((in.shape.size() != 3) || (in.shape[0] != 2) || (long(in.shape[1]) != F) || (in.shape[2] % C)) {
        fprintf(stderr, "driver: expected a (2, nfreq, nchunks*nt_chunk) input array\n");
        exit(2);
    }

    const long T = in.shape[2];
    const long nchunks = T / C;
    const float *intensity = &in.data[0];
    const float *weights = &in.data[F*T];

    vector<float> out(F * C);
    vector<float> state(nchunks * 3 * F);
    vector<float> record(nchunks * nfb);

    for (long c = 0; c < nchunks; c++) {
        mf.process_chunk(&out[0], C, intensity + c*C, T, weights + c*C, T);

        for (long f = 0; f < F; f++) {
            state[(3*c)*F + f] = mf.kernel.running_var[f];
            state[(3*c+1)*F + f] = mf.kernel.running_var_denom[f];
            state[(3*c+2)*F + f] = mf.kernel.running_weights[f];
        }

        for (long i = 0; i < nfb; i++)
            record[c*nfb + i] = mf.rb_variance[i*mf.rb_capacity + (c % mf.rb_capacity)];
    }

    npy::write<float> (cl.outputs[0], { size_t(nchunks), 3, size_t(F) }, &state[0]);
    npy::write<float> (cl.outputs[1], { size_t(nchunks), size_t(nfb) }, &record[0]);
}


static void run_sweep(const npy::cmdline &cl)
{
    bonsai::config_params cp = make_config(cl.kv);
    bonsai::online_mask_filler mf(cp);

    npy::array<float> hist = npy::read<float> (cl.inputs[0]);
    npy::array<double> q = npy::read<double> (cl.inputs[1]);
    const long nfb = mf.nfreq_c;
    const long cap = mf.rb_capacity;

    if ((hist.shape.size() != 2) || (long(hist.shape[1]) != nfb)) {
        fprintf(stderr, "driver: expected an (nchunks, nfreq_bins) history\n");
        exit(2);
    }
    if ((q.shape.size() != 3) || (q.shape[1] != 4) || (q.shape[2] != 2)) {
        fprintf(stderr, "driver: expected an (nq, 4, 2) array of queries\n");
        exit(2);
    }

    // The ring buffer is a public member: write the entries where process_chunk() would.
    const long nchunks = hist.shape[0];
    for (long c = 0; c < nchunks; c++)
        for (long i = 0; i < nfb; i++)
            mf.rb_variance[i*cap + (c % cap)] = hist.data[c*nfb + i];
    mf.nchunks_processed = nchunks;

    const long nq = q.shape[0];
    vector<float> vtmp(nq * 4 * nfb * 2);
    vector<float> v(nfb * 2);

    for (long iq = 0; iq < nq; iq++) {
        for (long j = 0; j < 4; j++) {
            const double *p = &q.data[(iq*4 + j) * 2];
            mf.eval_sweep_variance(p[0], p[1], &v[0], /*update=*/ (j > 0));
            memcpy(&vtmp[(iq*4 + j) * nfb * 2], &v[0], nfb * 2 * sizeof(float));
        }
    }

    vector<int64_t> geom = { cap, mf.nchunks_processed };

    npy::write<float> (cl.outputs[0], { size_t(nq), 4, size_t(nfb), 2 }, &vtmp[0]);
    npy::write<float> (cl.outputs[1], mf.frac_delay);
    npy::write<int64_t> (cl.outputs[2], geom);
}


int main(int argc, char **argv)
{
    try {
        string mode = get_mode(argc, argv);

        if (mode == "record")
            run_record(npy::cmdline(argc, argv, 1, 2));
        else if (mode == "sweep")
            run_sweep(npy::cmdline(argc, argv, 2, 3));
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
