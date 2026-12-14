#!/usr/bin/env python3
"""Spot test: pulse localization, pirate vs bonsai.

The question: does a pulse come out at the same DM, arrival time and signal-to-noise in both
codes? This compares their conventions end to end: the frequency order, the gridding, the
dispersion constant, the time reference, the profiles' anchoring, the downsampled tree, and the
normalization. On pirate's side the normalization is the real path of the chimefrb port: a
converged ChimeVarianceEstimator per tree, built and mapped onto the tree by ChimeTreeAdapter.

THE SETUP is subscale, with the two codes made as alike as possible:

  - 1024 channels, 400-800 MHz, 1 ms samples. One array, highest frequency first, is given to
    both codes (pirate's plan has input_freq_descending=True).
  - Two trees of 2048 DM indices: bonsai's nds = (1, 2), and pirate's two primary trees at
    toplevel_tree_rank 11. Pirate's tree 1 is the upper half of bonsai's tree 1 (its DM index
    d is bonsai's 1024 + d). No spectral indices, no subbands.
  - The same four profiles: bonsai's ab4 is pirate's bank at max_width = 2.
  - Coarse cells of 8 x 8 (DM indices x tree samples) in both. Pirate's cells at rank 11 are
    8 x 8 (they follow from the tree's split into two stages), so bonsai's coarse-graining
    factors are set to 8 to match.
  - Bonsai is normalized analytically: exact per DM and profile, for unit-variance white noise.
    Pirate's weights come from ChimeTreeAdapter.weights() on estimators fed a constant record
    (V = 1) and m = T V, where Omega = (T V)^(-1/2) exactly: bin averages, interpolated, and
    constant over cells of 64 DM indices.
  - Pirate runs on ReferenceDedisperser (CPU, float32), bonsai on bonsai::dedisperser with its
    trees in float32 (the driver sets nbits = 32).

THE PULSES are noise-free simpulse pulses with spectral index 0, 8 per tree, in one stream,
spaced so that no trial in a pulse's window reaches another pulse. DMs are uniform in the
tree's range, 5% from each end; arrival times uniform within a sample; intrinsic widths (the
Gaussian sigma) w uniform in [0, 2] tree samples. The truth is the arrival at 400 MHz, from
simpulse's undispersed time and dispersion_delay().

THE COMPARISONS, per pulse, over all DMs of the pulse's tree (bonsai's tree 1: DM cells >= 128
only, the half that pirate's tree 1 searches), and the coarse time cells that overlap a window
of +-32 tree samples around the true arrival time. A pulse w tree samples wide fits trials about
w DM steps apart almost equally well, so the DM and time tolerances grow with w.

  1. DM. Pirate's DM (decode_argmax() and decode_argmax2() at the out_max argmax) is within
     1 + w fine DM steps (the tree's own step) of the truth, and in bonsai's argmax DM cell
     give or take the same.
  2. Arrival time. Pirate's timestamp_samp is within 1 + w/2 tree samples of the truth, and the
     truth lies in bonsai's argmax time cell (an arrival-time range), widened by 3 tree samples
     on each side: the profiles' anchoring (leading edge in bonsai, trailing edge in pirate)
     moves the winning cell by up to the longest profile, 4 samples.
  3. Cells. How often the argmax cells correspond exactly: the same DM cell (tree 0) or
     bonsai's = pirate's + 128 (tree 1), and bonsai's time cell = pirate's + nt_ftree_pad / 8
     (bonsai delays its triggers by nt_ftree_pad = 16 tree samples). Each exception is
     checked against the anchoring: bonsai's output for pirate's winning trial is at
     pirate's trailing edge, minus the profile's length plus 1, plus nt_ftree_pad, and an
     exception must land exactly there.
  4. SNR. With the same trees and profiles, pirate's normalized output at every trial is
     bonsai's times W(d,p) sqrt(var(d,p)), where W is pirate's weight and var the exact variance
     of pirate's unnormalized output (from compute_detrender_free_varfine()). So the ratio of
     the two maxima lies between the smallest and largest of W sqrt(var) over the trials in the
     DM range the pulses are drawn from, widened by the float32 allowance below. The bound is
     not a fudge: it is the whole effect of pirate's coarser weights.

THE NEGATIVE CONTROLS, each of which must fail:

  (a) pirate's time taken at the top of the band (the delay across the band subtracted):
      check 2 fails.
  (b) pirate run without input_freq_descending (the band reversed): checks 1, 2 and 4 fail.
  (c) pirate's weights with profiles 2 and 3 swapped: check 4 fails. (A swap cannot show on a
      pulse narrower than a sample, since every pirate profile peaks at 1.)

MEASURED (seed 137): every comparison holds in both trees.

  - DM: worst offsets 0.78 (tree 0) and 0.79 (tree 1) of the tolerance. Pirate's DM is low by
    up to 1.2 fine steps, and never high by more than 0.1. (Not the channels' own dispersion
    smearing: by hand, three pulses gave the same DMs in pirate at 1024 and 8192 channels.)
    Bonsai's argmax DM cell is the same as pirate's in all 16 pulses, but its cells are 8 DM
    steps wide, so whether bonsai shares the bias is not visible here.
  - Time: worst offsets 0.56 and 0.54 of the tolerance (at most 1.3 data samples, early).
  - Cells: 9 of 16 exact; the 7 exceptions are all one time cell off, and each is exactly where
    the anchoring puts bonsai's output for pirate's winning trial.
  - SNR: the ratios are 0.9973 to 1.0013, inside bounds of [0.9904, 1.0075] (tree 0) and
    [0.9933, 1.0069] (tree 1). Tree 1, the first downsampled tree compared, behaves like
    tree 0 throughout.
  - Negative controls: (a) misses by 352 to 1850 times the tolerance; (b) by up to 441 (DM)
    and 37 (time) times, with SNR ratios below 0.01; (c) puts every pulse outside the bound,
    by a factor 1.36 to 1.53.
  - Runtime about 11 s: bonsai 3.5 s (with its analytic variance and the driver's compile),
    pirate 1.6 s per run (three runs, two of them the controls).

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
from pirate_frb.pirate_pybind11 import DedispersionPlan, ReferenceDedisperser
from pirate_frb.simpulse import SinglePulse, dispersion_delay
from pirate_frb.chimefrb import (ChimeTreeAdapter, ChimeTransferMatrix, ChimeVarianceRingbuf,
                                 ChimeVarianceEstimator)
from pirate_frb.fast_varmap import compute_detrender_free_varfine

HERE = os.path.dirname(os.path.abspath(__file__))
U = 2.0**-24     # float32 unit roundoff

# Any fixed value works; it is written down so the comparison is reproducible without
# committing the arrays it generates.
SEED = 137

NFREQ = 1024
RANK = 11                # toplevel_tree_rank: trees of 2048 DM indices
NT_CHUNK = 1024
CG = 8                   # coarse cell, in DM indices and in tree samples, in both codes
NPULSE = 8               # per tree
WINDOW = 32              # tree samples either side of the true arrival time
PULSE_SNR = 100.0        # simpulse's normalization; everything here is linear in it

# Pirate's tree 1 is bonsai's tree 1 from DM index 1024 up: its coarse DM cell i is bonsai's
# cell 128 + i.
TREE1_CELL_OFFSET = (1 << (RANK - 1)) // CG

# The float32 allowance of check 4, relative. Bonsai's weight is 1/sqrt(avar), with avar a
# float32 sum over the 1024 channels, whose rounding is bounded by (n-1)u (as in the
# transfer_matrix spot check), and half that in the square root. Each code's output is a
# float32 sum through about 16 levels (gridding, 11 tree merges, downsampling, profile), so
# 16u each; pirate's weight is a float32 rounding. Bonsai's avar bound dominates.
SNR_ALLOWANCE = (NFREQ - 1) * U / 2 + 2 * 16 * U + U

# Pirate's ReferenceDedisperser: sophistication 2 is the closest to the GPU kernels. (All three
# agree to roundoff; 'pirate_frb test --cfrb' checks the conventions in all three.)
SOPHISTICATION = 2


def pirate_config():
    """Pirate's side of the setup (module docstring): two primary trees, max_width 2, no
    subbands, float32, chunks of 1024 samples."""
    return DedispersionConfig.from_yaml_string(f"""
zone_nfreq: [{NFREQ}]
zone_freq_edges: [400, 800]
time_sample_ms: 1.0
toplevel_tree_rank: {RANK}
time_samples_per_chunk: {NT_CHUNK}
dtype: float32
frequency_subband_counts: [1]
primary_trees:
  - {{num_early_triggers: 0, max_width: 2, wt_dm_downsampling: 64, wt_time_downsampling: 64}}
  - {{num_early_triggers: 0, max_width: 2, wt_dm_downsampling: 64, wt_time_downsampling: 64}}
beams_per_gpu: 1
beams_per_batch: 1
num_active_batches: 1
future_write_max_samples: 0
""")


def converged_weights(config):
    """Pirate's weights, through the chimefrb port's real path: ChimeTransferMatrix, the
    record, one ChimeVarianceEstimator per tree (all from ChimeTreeAdapter), fed a constant
    record V = 1 and m = T V once per chunk. Once a bin's ring buffer holds only iterations
    whose sweeps see the constant part of the record, r = 1 and Omega = (T V)^(-1/2) exactly;
    this runs until every Omega is positive, then nt_max iterations more, and asserts that.

    Returns (adapter, [weights per tree], number of chunks it took)."""
    ad = ChimeTreeAdapter(config)
    ctm = ChimeTransferMatrix(config, nclip=ad.nclip)
    vrb = ChimeVarianceRingbuf(ad.freq_lo, ad.freq_hi, ctm.nfreq_bins, ad.nt_chunk, max_delay=ad.max_delay)
    est = [ChimeVarianceEstimator(ctm.T[i], vrb, **ad.estimator_kwargs(i)) for i in range(ad.ntrees)]
    m = [np.einsum('fbsp,f->bsp', e.T, np.ones(vrb.nfreq_bins)) for e in est]

    nextra = None
    while (nextra is None) or (nextra > 0):
        vrb.push(np.ones(vrb.nfreq_bins))
        for (e, mm) in zip(est, m):
            e.update(mm)
        if nextra is not None:
            nextra -= 1
        elif all(np.all(e.omega > 0) for e in est):
            nextra = max(e.nt_max for e in est)

    for (e, mm) in zip(est, m):
        assert np.allclose(e.omega, mm**-0.5, rtol=1.0e-12, atol=0.0)

    return (ad, [ad.weights(i, est[i]) for i in range(ad.ntrees)], vrb.nchunks)


def draw_pulses(rng, config):
    """The pulses (module docstring), as a list of dicts, in time order. Times are in data
    samples, t = 0 at the start of the stream; 'arrival' is the truth (400 MHz)."""
    dm1 = config.dm_per_unit_delay()             # DM of a one-sample delay across the band
    trees = rng.permutation([0] * NPULSE + [1] * NPULSE)
    pulses = []
    t = 0.0

    for g in trees:
        dsfac = 1 << g
        # The tree's delays across the band, in data samples: [0, 2048) or [2048, 4096).
        (d0, d1) = ((1 << RANK) * (dsfac // 2 if g else 0), (1 << RANK) * dsfac)
        delay = rng.uniform(d0 + 0.05 * (d1 - d0), d1 - 0.05 * (d1 - d0))
        w = rng.uniform(0.0, 2.0)                # tree samples

        # Every trial that ends in this pulse's window reaches back at most d1 samples, plus
        # the profiles (4 tree samples); the previous pulse (4 sigma wide at most 16 samples)
        # must end before that. 64 samples cover the profiles and widths with room to spare.
        # The random part, up to 64 samples, puts the arrival anywhere in a coarse cell.
        t = np.floor(t) + d1 + 2 * WINDOW * dsfac + 64 + rng.uniform(0.0, 64.0)
        dm = delay * dm1
        t0 = 1.0e-3 * t - dispersion_delay(dm, 400.0)
        pulses.append(dict(tree=int(g), dm=dm, delay=delay, arrival=t, w=w, t0=t0))

    return pulses


def simulate(pulses, ntime):
    """The noise-free stream, (NFREQ, ntime) float32, HIGHEST frequency first."""
    out = np.zeros((NFREQ, ntime), dtype=np.float32)       # simpulse's order: lowest first
    edges = np.linspace(400.0, 800.0, NFREQ + 1)
    for p in pulses:
        sigma = 1.0e-3 * p['w'] * (1 << p['tree'])
        sp = SinglePulse(p['dm'], 0.0, sigma, 0.0, p['t0'], 1.0, PULSE_SNR, edges, np.ones(NFREQ))
        sp.add_to_timestream(out, 0)
    return np.ascontiguousarray(out[::-1])


def run_pirate(config, x, weights, descending=True):
    """ReferenceDedisperser over the stream: (plan, Dcores, out_max, out_argmax), the last two
    lists over trees of (ndm_out, nchunks * nt_out) arrays."""
    plan = DedispersionPlan(config, input_freq_descending=descending)
    rdd = ReferenceDedisperser(plan, SOPHISTICATION)
    for (i, w) in enumerate(weights):
        np.asarray(rdd.wt_arrays[i])[...] = np.swapaxes(w, -1, -2)    # INTERIM (step 3 removes): (..., P, N) -> (..., N, P)

    ntrees = int(plan.ntrees)
    (out_max, out_argmax) = ([[] for _ in range(ntrees)], [[] for _ in range(ntrees)])
    inp = np.asarray(rdd.input_array)

    for c in range(x.shape[1] // NT_CHUNK):
        inp[0] = x[:, c*NT_CHUNK : (c+1)*NT_CHUNK]
        rdd.dedisperse(c, 0)
        for i in range(ntrees):
            out_max[i].append(np.array(rdd.out_max[i][0]))
            out_argmax[i].append(np.array(rdd.out_argmax[i][0]))

    cat = lambda v: [np.concatenate(a, axis=1) for a in v]
    return (plan, list(rdd.Dcores), cat(out_max), cat(out_argmax))


def pirate_peak(plan, Dcores, out_max, out_argmax, p):
    """The argmax of pirate's out_max in the pulse's window, decoded."""
    g = p['tree']
    tree = plan.trees[g]
    (dsfac, Tds, nt_out) = (1 << g, int(tree.time_downsampling), int(tree.nt_out))
    t = p['arrival'] / dsfac
    (j0, j1) = (int(np.floor((t - WINDOW) / Tds)), int(np.floor((t + WINDOW) / Tds)) + 1)

    a = out_max[g][:, j0:j1]
    (idm, jj) = np.unravel_index(np.argmax(a), a.shape)
    j = j0 + int(jj)
    (c, it) = divmod(j, nt_out)

    token = int(out_argmax[g][idm, j])
    (fmin, fmax, tlo, thi, prof) = plan.decode_argmax(token, g, Dcores[g], int(idm), it)
    (_, _, dm, ts, _) = plan.decode_argmax2(g, fmin, fmax, tlo, thi, prof)

    # The winning trial: fine DM index (the tree's own), and the last tree sample summed at the
    # bottom of the band (pirate's output time is the profile's trailing edge).
    d = (thi - tlo) // dsfac - (1 << (RANK - 1) if g else 0)
    T = (c * NT_CHUNK + thi) // dsfac - 1
    return dict(snr=float(a.max()), idm=int(idm), j=j, dm=dm, ts=c * NT_CHUNK + ts, prof=prof, d=d, T=T)


def bonsai_peak(tm, par, p):
    """The argmax of bonsai's coarse triggers in the pulse's window. Coarse time cell I holds
    the arrival times [I*CG - pad, (I+1)*CG - pad] in tree samples (bonsai.hpp, above
    coarse_trigger_set), with pad = nt_ftree_pad."""
    g = p['tree']
    (cdm, cdt, lag, pad, _) = par
    pad = int(pad)
    t = p['arrival'] / (1 << g)
    (I0, I1) = (int(np.floor((t - WINDOW + pad) / CG)), int(np.floor((t + WINDOW + pad) / CG)) + 1)
    r0 = TREE1_CELL_OFFSET if g else 0

    a = tm[r0:, I0:I1]
    (idm, ii) = np.unravel_index(np.argmax(a), a.shape)
    (idm, I) = (r0 + int(idm), I0 + int(ii))
    return dict(snr=float(a.max()), idm=idm, I=I,
                dm_range=(idm * cdm, (idm + 1) * cdm),
                t_range=(I * cdt - lag, (I + 1) * cdt - lag), pad=pad)


def snr_bounds(plan, weights, config):
    """Per tree, the smallest and largest W(d,p) sqrt(var(d,p)) over the DM indices the pulses
    are drawn from (5% to 95% of the tree), widened by 4 indices (a winning trial lies within
    3 DM steps of the truth, check 1), and all four profiles."""
    var = compute_detrender_free_varfine(plan, np.ones(NFREQ))
    ret = []
    for (g, w) in enumerate(weights):
        v = np.asarray(var[g])[:, 0, :]                     # (ndm, P): no subbands, so M = 1
        ndm = v.shape[0]
        k = ndm // w.shape[1]
        W = np.repeat(w[0, :, 0, :, 0], k, axis=0)          # (ndm, P), constant over each cell
        (lo, hi) = (int(0.05 * ndm) - 4, int(np.ceil(0.95 * ndm)) + 4)
        r = (W * np.sqrt(v))[lo:hi]
        ret.append((float(r.min()), float(r.max())))
    return ret


def main():
    t = harness.Test("pulse_localization")

    manifest = harness.build_manifest()
    if manifest:
        for line in manifest.splitlines():
            if line.startswith("date:") or line.startswith("arch:"):
                t.note(line.strip())

    rng = np.random.default_rng(SEED)
    config = pirate_config()
    dt_tree = [1.0e-3 * (1 << g) for g in range(2)]
    step = [config.dm_per_unit_delay() * (1 << g) for g in range(2)]

    t0 = time.time()
    (ad, weights, nconv) = converged_weights(config)
    t_conv = time.time() - t0

    pulses = draw_pulses(rng, config)
    last = max(p['arrival'] for p in pulses)
    ntime = (int(last) // NT_CHUNK + 3) * NT_CHUNK         # covers bonsai's lag and the window
    t0 = time.time()
    x = simulate(pulses, ntime)
    t_sim = time.time() - t0
    t.note("%d pulses (%d per tree), %d chunks of %d samples, seed %d"
           % (len(pulses), NPULSE, ntime // NT_CHUNK, NT_CHUNK, SEED))

    t0 = time.time()
    (tm0, tm1, par) = harness.run_driver(HERE, x, noutputs=3,
                                         params=dict(nfreq=NFREQ, nt_chunk=NT_CHUNK, tree_size=1 << RANK, cg=CG))
    t_bonsai = time.time() - t0
    tm = [tm0, tm1]

    t0 = time.time()
    (plan, Dcores, out_max, out_argmax) = run_pirate(config, x, weights)
    t_pirate = time.time() - t0

    t.note("runtimes: estimator convergence %.2f s (%d chunks), simulation %.2f s, bonsai %.2f s (incl."
           " compile, analytic variance), pirate %.2f s" % (t_conv, nconv, t_sim, t_bonsai, t_pirate))

    for g in range(2):
        assert int(par[g][3]) % CG == 0, par[g]
        t.note("tree %d: bonsai coarse_trigger_dm %.6f, coarse_trigger_dt %.4f s, trigger_lag_dt %.4f s,"
               " nt_ftree_pad %d, nt_tree %d; pirate fine DM step %.6f"
               % (g, par[g][0], par[g][1], par[g][2], int(par[g][3]), int(par[g][4]), step[g]))

    bounds = snr_bounds(plan, weights, config)
    for g in range(2):
        t.note("tree %d: W sqrt(var) over the pulses' DM range in [%.5f, %.5f]" % (g, bounds[g][0], bounds[g][1]))

    # --------------------------------------------------------------------------------------
    # The comparisons.

    pp = [pirate_peak(plan, Dcores, out_max, out_argmax, p) for p in pulses]
    bp = [bonsai_peak(tm[p['tree']], par[p['tree']], p) for p in pulses]
    report_pulses(t, pulses, pp, bp, step)

    for g in range(2):
        idx = [i for (i, p) in enumerate(pulses) if p['tree'] == g]
        P = [pulses[i] for i in idx]
        (A, B) = ([pp[i] for i in idx], [bp[i] for i in idx])
        w = np.array([p['w'] for p in P])
        tol_dm = (1 + w) * step[g]
        tol_t = (1 + w / 2) * (1 << g)                     # data samples
        dm_true = np.array([p['dm'] for p in P])
        t_true = np.array([p['arrival'] for p in P])

        dm_p = np.array([a['dm'] for a in A])
        t.check_sandwich("tree %d DM" % g, dm_p - dm_true, -tol_dm, tol_dm,
                         why="pirate's DM within (1 + w) fine DM steps of the truth")
        t.check_sandwich("tree %d DM in bonsai" % g, dm_p, [b['dm_range'][0] for b in B] - tol_dm,
                         [b['dm_range'][1] for b in B] + tol_dm,
                         why="pirate's DM in bonsai's argmax DM cell, give or take the same")

        ts_p = np.array([a['ts'] for a in A])
        t.check_sandwich("tree %d time" % g, ts_p - t_true, -tol_t, tol_t,
                         why="pirate's timestamp_samp within (1 + w/2) tree samples of the truth")
        widen = 3 * dt_tree[g]
        t.check_sandwich("tree %d time in bonsai" % g, 1.0e-3 * t_true,
                         [b['t_range'][0] - widen for b in B], [b['t_range'][1] + widen for b in B],
                         why="the truth in bonsai's argmax time cell, widened by 3 tree samples (anchoring)")

        t.note("tree %d: worst |DM offset| / tolerance %.2f, worst |time offset| / tolerance %.2f"
               % (g, np.max(np.abs(dm_p - dm_true) / tol_dm), np.max(np.abs(ts_p - t_true) / tol_t)))

        ratio = np.array([a['snr'] / b['snr'] for (a, b) in zip(A, B)])
        (lo, hi) = bounds[g]
        t.check_sandwich("tree %d SNR ratio" % g, ratio, np.full(len(ratio), lo * (1 - SNR_ALLOWANCE)),
                         np.full(len(ratio), hi * (1 + SNR_ALLOWANCE)),
                         why="pirate / bonsai max SNR within [min, max] of W sqrt(var), +- %.2g (float32)"
                             % SNR_ALLOWANCE)
        t.note("tree %d SNR ratios: %s" % (g, ' '.join('%.5f' % r for r in ratio)))

    check_cells(t, pulses, pp, bp)

    # --------------------------------------------------------------------------------------
    # The negative controls. Each must fail, and the margin is reported.

    t.note("negative controls (each must fail):")
    negative_controls(t, config, x, pulses, pp, weights, bounds, bp, step)

    return t.done()


def report_pulses(t, pulses, pp, bp, step):
    """One line per pulse: the truth, and what each code found."""
    t.note("pulse tree  DM (DM steps)   w     arrival      pirate: dDM/step dt[smp] p  cell     bonsai: cell")
    for (k, (p, a, b)) in enumerate(zip(pulses, pp, bp)):
        g = p['tree']
        t.note("%5d %4d %9.3f (%6.1f) %5.2f %11.2f      %+7.2f %+7.2f %d (%3d,%5d)     (%3d,%5d)"
               % (k, g, p['dm'], p['dm'] / step[g], p['w'], p['arrival'], (a['dm'] - p['dm']) / step[g],
                  a['ts'] - p['arrival'], a['prof'], a['idm'], a['j'], b['idm'], b['I']))


def check_cells(t, pulses, pp, bp):
    """Comparison 3: the argmax cells, and the anchoring explanation of each exception."""
    nexact = 0
    unexplained = []
    for (k, (p, a, b)) in enumerate(zip(pulses, pp, bp)):
        g = p['tree']
        dm_cell = a['idm'] + (TREE1_CELL_OFFSET if g else 0)
        t_cell = a['j'] + b['pad'] // CG
        if (b['idm'] == dm_cell) and (b['I'] == t_cell):
            nexact += 1
            continue

        # Bonsai's output index for pirate's winning trial: its leading edge, i.e. pirate's
        # trailing edge minus (profile length - 1), delayed by nt_ftree_pad. Profile p is
        # p + 1 samples long, at max_width = 2.
        I_pred = (a['T'] - a['prof'] + b['pad']) // CG
        ok = (b['idm'] == dm_cell) and (b['I'] == I_pred)
        t.note("cell exception, pulse %d (tree %d): pirate (%d, %d), bonsai (%d, %d); pirate's winning trial"
               " has profile %d, trailing edge %d, so bonsai's cell for it is %d: %s"
               % (k, g, a['idm'], a['j'], b['idm'], b['I'], a['prof'], a['T'], I_pred,
                  "anchoring" if ok else "NOT EXPLAINED"))
        if not ok:
            unexplained.append(k)

    t.note("cells: %d of %d pulses have exactly corresponding argmax cells; %d exceptions, %d not"
           " explained by the anchoring" % (nexact, len(pulses), len(pulses) - nexact, len(unexplained)))
    if unexplained:
        t.failures.append("cells: exceptions not explained by the anchoring, pulses %s" % unexplained)


def negative_controls(t, config, x, pulses, pp, weights, bounds, bp, step):
    """The three negative controls of the module docstring. A control's margin is the factor by
    which its worst pulse misses the tolerance (> 1 means the check fails)."""

    # (a) Time at the top of the band: the delay across the band subtracted.
    ex = []
    for (p, a) in zip(pulses, pp):
        g = p['tree']
        ts_top = a['ts'] - a['dm'] / config.dm_per_unit_delay()
        ex.append(abs(ts_top - p['arrival']) / ((1 + p['w'] / 2) * (1 << g)))
    report_control(t, "(a) time at the top of the band", max(ex), min(ex))

    # (b) The band reversed.
    (plan_r, Dcores_r, om_r, oa_r) = run_pirate(config, x, weights, descending=False)
    ex_dm, ex_t, ratio = [], [], []
    for (p, b) in zip(pulses, bp):
        g = p['tree']
        a = pirate_peak(plan_r, Dcores_r, om_r, oa_r, p)
        ex_dm.append(abs(a['dm'] - p['dm']) / ((1 + p['w']) * step[g]))
        ex_t.append(abs(a['ts'] - p['arrival']) / ((1 + p['w'] / 2) * (1 << g)))
        ratio.append(a['snr'] / b['snr'])
    report_control(t, "(b) band reversed, DM", max(ex_dm), min(ex_dm))
    report_control(t, "(b) band reversed, time", max(ex_t), min(ex_t))
    t.note("    (b) band reversed, SNR ratios in [%.3f, %.3f]" % (min(ratio), max(ratio)))

    # (c) Profiles 2 and 3 swapped in the weights.
    swapped = []
    for w in weights:
        w = np.array(w)
        w[:, :, :, [2, 3], :] = w[:, :, :, [3, 2], :]
        swapped.append(w)
    (plan_s, Dcores_s, om_s, oa_s) = run_pirate(config, x, swapped)
    ex = []
    for (p, b) in zip(pulses, bp):
        a = pirate_peak(plan_s, Dcores_s, om_s, oa_s, p)
        (lo, hi) = bounds[p['tree']]
        r = a['snr'] / b['snr']
        ex.append(max(r / (hi * (1 + SNR_ALLOWANCE)), (lo * (1 - SNR_ALLOWANCE)) / r))
    report_control(t, "(c) profiles 2 and 3 swapped, SNR ratio", max(ex), min(ex), relative=True)


def report_control(t, label, worst, best, relative=False):
    """A control fails as it should if its worst pulse is outside the tolerance. 'worst' and
    'best' are excursions in units of the tolerance (or, if 'relative', factors outside the
    bound)."""
    if worst > 1.0:
        t.note("    %s: fails as it should; worst pulse at %.3g x the tolerance (best %.3g)"
               % (label, worst, best))
    else:
        t.note("    FAIL %s: should fail, but every pulse is within tolerance (worst %.3g)" % (label, worst))
        t.failures.append("negative control %s did not fail" % label)


if __name__ == "__main__":
    sys.exit(main())
