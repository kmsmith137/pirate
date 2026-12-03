#!/usr/bin/env python3
"""Spot test: the transfer matrix T, and the per-DM variance it is built from, pirate vs bonsai.

T predicts the variance of a tree's output, per DM bin and profile, from the input variance in
a few frequency bins (notes/chimefrb.tex, section 8.1). Bonsai computes it in
config_params::_compute_analytic_variance(), by pushing a unit impulse in each channel through
its gridding, tree and peak finder; pirate computes it in
pirate_frb.chimefrb.ChimeTransferMatrix, from the analytic variance of compute_detrender_free_
varfine(). This is also the first direct comparison of the two codes' TREES: gridding and
profiles were already known to agree (the tree_gridding and peak_finding spot checks), but
whether the two trees round each channel's delay the same way was not.

THE SETUP is the common ground: one tree with nds = nups = 1, no spectral-index trials and no
spectral weighting on bonsai's side (the driver checks), no subbands on pirate's, and the
four ab4 profiles, which are pirate's bank at max_width = 2. The band is 400-800 MHz, highest
frequency first in bonsai, with 1024 or 2048 channels and a 2048-channel tree.

WHAT IS COMPARED:

  1. The per-DM variance, for unit variance in every channel: bonsai's
     get_analytic_variance(), against pirate's varfine(ones) at each fine DM (with no
     subbands, row d of pirate's array is fine DM d). This is the sharp test of the trees:
     an input channel feeds a few adjacent tree channels, whose contributions add only where
     they share a delay, so a single (channel, DM) pair routed differently moves that DM's
     variance by about 1/nfreq. Neighbouring DMs differ by about 2e-4.
  2. T, shape (16, 8, 4): bonsai's get_transfer_matrix() against ChimeTransferMatrix.T[0].
  3. The bin edges: bonsai's make_delim() against ChimeTransferMatrix's.

THE TWO NORMALIZATIONS DIFFER, by a factor that is measured per profile and asserted:

  - The tree: pirate's merges each pair of partial sums with a factor 1/sqrt(2)
    (notes/dedispersion.tex), bonsai's adds them. So pirate's variance is 2^-r of bonsai's,
    for a tree of rank r: 2048 here.
  - The profiles: bonsai's are [1], [1,1], [1,3,1], [1,2,2,1], and pirate's are the same divided
    by their largest entry (the peak_finding spot check, which also fixed the order). That
    divides the variance by 1, 1, 9 and 4.

So bonsai's T is pirate's times 2^r * (1, 1, 9, 4). Pirate's 1/3 is a float32, which makes the
third factor 9 * (1 - 7e-8).

BONSAI'S OWN ROUNDING DOMINATES ITS T. It sums T in float32, one term at a time: about 16000
terms per element (64 channels times 252 DM indices), each a few ulps of the running sum, which
costs it about 1e-4 relative (MEASURED: 1.4e-4 at nfreq = 1024, 1.9e-4 at 2048). That says
nothing about the trees, so the driver also repeats bonsai's loop with float64 sums, from the
same per-channel responses. Pirate is compared with that, at a tolerance set by the float32
precision of the responses themselves; bonsai's float32 T is compared with it at the textbook
bound for its summation, and pirate with bonsai's float32 T at the sum of the two.

MEASURED, against bonsai's float64 sums: the per-DM variance agrees to 6.6e-9 (nfreq = 1024)
and 2.4e-9 (2048) at every DM, and T to 2.4e-8 and 1.7e-8 in every bin. The factors are 2048 *
(1, 1, 8.9999999, 4). So the two trees take the same paths: every channel has the same delay
at every DM.

NEGATIVE CONTROL, run every time: pirate's T with its frequency bins taken in pirate's channel
order (lowest first) instead of the record's, i.e. ChimeTransferMatrix with its one conversion
left out. That T misses bonsai's by a factor 2.75 (nfreq = 1024) and 1.35 (2048), MEASURED,
against a tolerance of 1e-6.

Also measured, by mutating ChimeTransferMatrix by hand: assigning each row the DM bin of the
next row moves T by 1.2e-3, which fails check 2. That is within 30% of the bound on bonsai's
own float32 sums, which is why pirate is held to the float64 ones.

Needs a built oldpipe (misc/chimefrb/build_oldpipe.sh). No GPU. Run me directly, or through
misc/chimefrb/spot_checks/run_spot_tests.py.
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import harness

from pirate_frb import DedispersionConfig
from pirate_frb.chimefrb import ChimeTransferMatrix
from pirate_frb.fast_varmap import compute_detrender_free_varfine
from pirate_frb.varmap.VarianceMap import make_plan

HERE = os.path.dirname(os.path.abspath(__file__))
U = 2.0**-24     # float32 unit roundoff

# (nfreq, tree_size): two channel counts, one tree. Bonsai's sparse computation is a second or
# two for each.
SETUPS = [(1024, 2048), (2048, 2048)]

# Bonsai's estimator tuning for CHIME: 16 frequency bins, 8 DM bins, the lowest 32 DMs left out.
NFREQ_BINS, NBINS, NCLIP = 16, 8, 32

# The profile part of the normalization (module docstring). The tree part is 2^r.
PROFILE_FACTORS = np.array([1.0, 1.0, 9.0, 4.0])

# The comparisons with bonsai's float64 sums. What remains is the float32 arithmetic of bonsai's
# sparse tree, which forms each per-channel response with a few roundings (each ~6e-8), and
# pirate's float32 profile coefficient 1/3 (7e-8 in the factor, which is measured, so it drops
# out of the elementwise comparison). The sums average those errors, so a few times 6e-8 is the
# expectation, and 1e-6 is more than 10x above what is measured. A channel routed differently
# at one DM would move that DM by about 1/nfreq, three decades above it.
RTOL_PIRATE = 1.0e-6

# The factors themselves: the same roundoff, plus pirate's 1/3.
RTOL_FACTOR = 1.0e-6


def pirate_config(nfreq, tree_size):
    """The pirate config with bonsai's geometry: one primary tree, no early triggers, no
    subbands, max_width = 2. Only the geometry enters T, so the other fields are arbitrary."""
    r = int(np.log2(tree_size))
    return DedispersionConfig.from_yaml_string(f"""
zone_nfreq: [{nfreq}]
zone_freq_edges: [400, 800]
time_sample_ms: 1.0
toplevel_tree_rank: {r}
time_samples_per_chunk: 1024
dtype: float32
frequency_subband_counts: [1]
primary_trees:
  - {{num_early_triggers: 0, max_width: 2, wt_dm_downsampling: 64, wt_time_downsampling: 64}}
beams_per_gpu: 1
beams_per_batch: 1
num_active_batches: 1
future_write_max_samples: 0
""")


def pirate_T_uncorrected(plan, ctm):
    """T computed the way ChimeTransferMatrix would without its frequency conversion: bin fbar's
    unit variance put on pirate channels [e[fbar], e[fbar+1]), lowest frequency first, instead
    of the record's channels. The negative control of the module docstring.

    Written out here rather than borrowed from the class, which has no such option. With no
    subbands, a DM bin's cell mean is the mean over its fine DMs.
    """
    (e, edges) = (ctm.freq_bin_edges, ctm.dm_bin_edges[0])
    T = np.zeros(ctm.T[0].shape)

    for fbar in range(ctm.nfreq_bins):
        v = np.zeros(ctm.nfreq)
        v[e[fbar]:e[fbar+1]] = 1.0
        y = np.asarray(compute_detrender_free_varfine(plan, v)[0])       # (ndm, 1, P)
        for b in range(ctm.nbins):
            T[fbar, b] = y[edges[b]:edges[b+1]].mean(axis=0)
    return T


def report_dm_disagreement(t, got, want, rtol, edges):
    """Where the per-DM variance disagrees: which DMs, and how much it moves T's bins.

    Called only on failure, so that a disagreement between the trees is characterized rather
    than just reported. (It has not happened: see MEASURED in the module docstring.)
    """
    rel = np.abs(got / want - 1.0).max(axis=1)
    bad = np.nonzero(rel > rtol)[0]
    t.note("per-DM disagreement at %d of %d DMs, first ones %s" % (len(bad), len(rel), list(bad[:20])))
    for b in range(len(edges) - 1):
        (lo, hi) = (edges[b], edges[b+1])
        binned = np.abs(got[lo:hi].mean(axis=0) / want[lo:hi].mean(axis=0) - 1.0).max()
        t.note("  DM bin %d [%d, %d): %d bad DMs, binned rel diff %.3g"
               % (b, lo, hi, int(np.sum((bad >= lo) & (bad < hi))), binned))


def check(t, nfreq, tree_size):
    label = "nfreq=%d tree_size=%d" % (nfreq, tree_size)
    r = int(np.log2(tree_size))

    t0 = time.time()
    (T32, avar32, T64, avar64, delim) = harness.run_driver(
        HERE, [], noutputs=5,
        params=dict(nfreq=nfreq, freq_lo=400.0, freq_hi=800.0, tree_size=tree_size,
                    nfreq_bins=NFREQ_BINS, nbins=NBINS, nclip=NCLIP))
    t_bonsai = time.time() - t0

    config = pirate_config(nfreq, tree_size)
    t0 = time.time()
    ctm = ChimeTransferMatrix(config, nfreq_bins=NFREQ_BINS, nbins=NBINS, nclip=NCLIP)
    t_pirate = time.time() - t0

    t.note("%s: bonsai %.2f s (both of its sums), ChimeTransferMatrix %.2f s" % (label, t_bonsai, t_pirate))

    # The pirate tree must be the one the docstring describes: no subbands, so one row per DM.
    plan = make_plan(config)
    tree = plan.trees[0]
    fs = tree.frequency_subbands
    assert (int(tree.tree_rank), int(fs.M), int(fs.N), int(tree.nprofiles)) == (r, 1, 1, 4)
    assert ctm.ntrees == 1

    # 3. The bin edges.
    want_edges = np.concatenate([ctm.freq_bin_edges, ctm.dm_bin_edges[0]])
    t.check_allclose(label + " bin edges", want_edges, delim, rtol=0.0,
                     why="both are make_delim(): integers, so exact")

    # Pirate's per-DM variance, for unit variance in every channel, straight from varfine(): one
    # row per fine DM, with no subbands. It does not go through ChimeTransferMatrix, so that
    # the factors and check 1 do not depend on the class whose T is compared in check 2.
    avar_p = np.asarray(compute_detrender_free_varfine(plan, np.ones(nfreq))[0]).reshape(tree_size, 4)

    # The per-profile factors, measured (module docstring).
    factors = avar64.sum(axis=0) / avar_p.sum(axis=0)
    t.note("%s: measured factors bonsai / pirate = 2^%d * %s" % (label, r, factors / 2**r))
    t.check_allclose(label + " factors", factors, 2**r * PROFILE_FACTORS, rtol=RTOL_FACTOR,
                     why="2^r from pirate's 1/sqrt(2) per merge, (1,1,9,4) from its peak-normalized"
                         " profiles, to roundoff (see RTOL_FACTOR)")

    # 1. The per-DM variance.
    avar_p *= factors
    ok = t.check_allclose(label + " per-DM variance", avar_p, avar64, rtol=RTOL_PIRATE,
                          why="against bonsai's responses summed in float64: the trees agree to the"
                              " float32 roundoff of bonsai's responses (see RTOL_PIRATE)")
    if not ok:
        report_dm_disagreement(t, avar_p, avar64, RTOL_PIRATE, ctm.dm_bin_edges[0])

    # Bonsai's float32 sum over nfreq channels, against its float64 one, at the textbook bound
    # (n-1) u for n terms.
    rtol_avar32 = (nfreq - 1) * U
    t.check_allclose(label + " bonsai avar f32 vs f64", avar32, avar64, rtol=rtol_avar32,
                     why="calibration: bonsai sums %d channels in float32, bound (n-1)u" % nfreq)
    t.check_allclose(label + " per-DM variance vs f32", avar_p, avar32, rtol=rtol_avar32 + RTOL_PIRATE,
                     why="the two tolerances above, added")

    # 2. T.
    Tp = ctm.T[0][:, :, 0, :]                                             # (16, 8, 4)
    t.check_allclose(label + " T", Tp * factors, T64, rtol=RTOL_PIRATE,
                     why="against bonsai's float64 sums (see RTOL_PIRATE)")

    nterms = int(np.max(np.diff(ctm.freq_bin_edges))) * int(np.max(np.diff(ctm.dm_bin_edges[0])))
    rtol_T32 = (nterms - 1) * U
    t.check_allclose(label + " bonsai T f32 vs f64", T32, T64, rtol=rtol_T32,
                     why="calibration: bonsai sums up to %d terms per element in float32, bound"
                         " (n-1)u" % nterms)
    t.check_allclose(label + " T vs f32", Tp * factors, T32, rtol=rtol_T32 + RTOL_PIRATE,
                     why="the two tolerances above, added")

    # The negative control: the reversed band must be detected, by a wide margin.
    Tr = pirate_T_uncorrected(plan, ctm)[:, :, 0, :] * factors
    worst = float(np.abs(Tr / T64 - 1.0).max())
    t.note("%s: negative control (band reversed on pirate's side): worst rel diff %.3g, %.3g x RTOL_PIRATE"
           % (label, worst, worst / RTOL_PIRATE))
    if worst < 1.0e3 * RTOL_PIRATE:
        t.failures.append("%s: the reversed band misses bonsai's T by only %.3g" % (label, worst))
        t.note("FAIL the reversed band should miss by far more than the tolerance")


def main():
    t = harness.Test("transfer_matrix")

    manifest = harness.build_manifest()
    if manifest:
        for line in manifest.splitlines():
            if line.startswith("date:") or line.startswith("arch:"):
                t.note(line.strip())

    for (nfreq, tree_size) in SETUPS:
        check(t, nfreq, tree_size)

    return t.done()


if __name__ == "__main__":
    sys.exit(main())
