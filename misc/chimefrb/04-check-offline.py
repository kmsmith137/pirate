#!/usr/bin/env python3
"""Checks on pirate's offline searches of CHIME data ('pirate_frb cfrb offline_dedisperser'), on
their own, against noise, against each other, and against the old pipeline's runs
(02-run-oldpipe.py).

    04-check-offline.py noise RUNDIR --outdir DIR [--weights static|running] [--seed N] [--gpu G]
    04-check-offline.py modes RUNDIR ... --static STATICDIR
    04-check-offline.py prelude RUNDIR ... [--oldpipe OLDDIR]
    04-check-offline.py norm RUNDIR ... [--full]
    04-check-offline.py hist RUNDIR ... --noise NOISEDIR ... --oldpipe OLDDIR
    04-check-offline.py pulsar RUNDIR ... --oldpipe OLDDIR
    04-check-offline.py startup RUNDIR ... [--oldpipe OLDDIR]
    04-check-offline.py cost RUNDIR ...

Each RUNDIR is one beam's run directory of ChimeOfflineDedisperser (pirate_frb.chimefrb), e.g.
/scratch/pirate_runs/frb_B0458+46_2026-07-08-10-56/nosb/beam_2121. OLDDIR (and STATICDIR) holds
run directories of the same beams, under the same names (beam_2121, ...). Output is text, one
table per check.

The checks that compare modes (norm, hist, pulsar, startup, cost) take runs of several modes at
once and group them by mode (static weights, running weights, running weights without the
prelude, and noise runs of either), so that e.g. 'norm $R/nosb/beam_* $R/running/nosb/beam_*'
puts the static and running runs of the same beams side by side. With running weights, the
triggers are read after the trigger mask (ChimeOfflineRun.out_max()), and a trigger "counts"
where it is steady and its row is not masked (live_triggers()).

noise   The reference run: Gaussian noise with the run's sigma2 (each channel's variance) goes
        straight into ChimeDedisperser, for the same number of chunks, and is written to DIR as
        a run directory of the same layout (with ChimeOfflineRunWriter, the writer of the real
        runs), minus the front end's files. With static weights (the default), the run's
        weights; with --weights running, ChimeRunningWeights fed the constant record entry of
        sigma2 (what the mask filler gives with W_f = 1).

modes   A running run with the prelude against the static run of the same beam (in STATICDIR):
        the two give the dedisperser the same input, so the front end's files must be identical
        (sigma2, prelude_filler, filler, record, the mask counts, the inputs), and the
        unweighted output too, so that per chunk and weight element nmsq_running / nmsq_static
        = (w_running / w_static)^2, to the rounding of nmsq to float32 (MODES_RTOL). On a
        failure, which trees, chunks, DM cells, profiles and subbands.

prelude The time-reversed prelude on real data, from the manifests: per beam, the prelude blocks
        and the data blocks where the RFI chain's mask differs from the mask saved in the
        files (in the prelude, both reversed), and the number of mask samples. Prelude block j
        is data block nprelude-1-j played backwards, so a decision near a clipper's threshold
        in a data block shows up at its mirror image too. With --oldpipe, also the blocks where
        the OLD chain's mask (the run's rfimask.npy) differs from the saved one, which reads
        every file in full. Then the filler's weight W_f at the junction (the end of the
        prelude), beside W_f at the end of the data.

norm    The variance of the SNR, nmsq, per tree, DM bin (8 equal bins of the tree's DMs),
        profile and subband: its median (and with --full its 10th and 90th percentiles) over
        chunks and DM cells, per mode, over the chunks after every given run's startup (steady,
        and every weight of the cell nonzero in each running run of the beam) and the elements
        with a weight. For static weights, also the same divided by the fraction expected on
        noise. For running weights: each DM bin's startup, the scatter of Omega over chunks per
        profile, the fraction of rows masked after their first unmasked chunk, and how often
        ChimeTreeAdapter.weights() sets a negative extrapolation to 0. For a static noise run,
        the static noise check: per weight element, the MEAN of nmsq over steady chunks must equal
        the exact fraction mean(var_row) / max(var_row) over the element's rows (var_row from
        compute_detrender_free_varfine() with the run's sigma2), within NSIGMA standard errors
        (the mean, not the median: nmsq per chunk is skewed, so its median sits a little below).
        For a running noise run, the checks of running_noise_check(), once converged: m against
        its exact expectation, nmsq against its expectation given the weights in force, Omega
        against the exact value, no masked row.

hist    Trigger statistics: per mode and tree, the rate per hour of live data of coarse triggers
        (out_max elements) above 6, 7, 8 and 10, for the runs other than the two pulsar beams,
        the pulsar beams outside |DM - 42.2| < 2, and the noise runs. Then bonsai's, from the
        old pipeline's runs of the same beams: its coarse triggers maximized over spectral
        index, counted from the first nonzero trigger of each coarse DM row on (its startup).
        Everything twice: with all the data, and without 340-390 s, where a broadband event
        dominates. Then the triggers inside each of the three broadband events (EVENT_WINDOWS),
        and the largest events outside the pulsar in each mode and in bonsai, one per (beam,
        second), with and without 340-390 s.
        Bonsai's counts are not comparable with pirate's. Its trees for wide pulses have cells up
        to 64 times larger, and on these short acquisitions they are still starting up (no
        triggers) until about 400-500 s. A wide event therefore gives far fewer bonsai triggers,
        whatever the normalization. Compare the codes on a common grid of cells, restricted to
        where both produce triggers at that DM and width.

pulsar  PSR B0458+46 (DM 42.2, P0 = 0.638565 s). Per beam and mode: pirate's global maximum of
        live triggers (tree, DM, time, SNR, width), beside bonsai's (its global_max_tracker);
        the tree-0 coarse triggers above 7 within 1.6 of DM 42.2 in each; for the two pulsar
        beams, the 5 brightest pulses at the pulsar's DM in each after bonsai's tree-0 startup
        (121 s), and how many are bonsai's (within 0.1 s); the same pulses' SNR in every mode
        and in bonsai, with the static-to-running weight ratio of the trial that won in the
        static run, and 1/sqrt(nmsq) of the static run there, which predicts it; the pulses above
        7 that come before bonsai's startup at the pulsar's DM; whether each run's file list is
        the old run's; and the strongest trigger in 345-357 s (a broadband event seen by bonsai
        in several beams). If the pulsar is not the global maximum of a pulsar beam, where the
        maximum is, and the rank of the pulsar's best trigger.

startup With running weights: per mode, tree and DM bin, the first chunk with an estimate (every
        Omega of the bin nonzero), over beams, in chunks, in seconds and as a fraction of the
        acquisition, beside the chunk of the bin's first prediction; with --oldpipe, bonsai's
        first nonzero weights over the same DM range, in its fastest tree.

cost    Per mode: wall time of the prelude and of the data per beam and per block, against the
        4.03 s that a block lasts; the running estimator's host time per block and its setup;
        GPU memory and disk.

Times are in seconds after the run's first sample.
"""

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'oldpipe_runner'))
from read_run import OldpipeRun

from pirate_frb.chimefrb import ChimeOfflineRun

# PSR B0458+46 (J0502+4654): ATNF pulsar catalogue, version 2.6.1.
PULSAR_DM = 42.2
PULSAR_P0 = 0.638565
PULSAR_BEAMS = ('beam_2121', 'beam_3121')

# The DM windows of the plan: the pulsar's triggers are within 1.6 of its DM (two of bonsai's
# tree-0 coarse DM cells), and are left out of the trigger statistics within 2.
PULSAR_DM_MATCH = 1.6
PULSAR_DM_EXCLUDE = 2.0

# The trigger thresholds of 'hist'.
THRESHOLDS = (6.0, 7.0, 8.0, 10.0)

# 'norm' on a noise run: the tolerance on |mean - expected|, in standard errors of the mean
# estimated per weight element from the scatter of its per-chunk values. As in
# test_chime_static_weights.py, whose z-scores (on small configs) were measured to have unit
# variance: a run has 2e4 to 8e4 elements, and per-chunk values are nearly independent (an
# output depends on one input sample per channel, so outputs a chunk apart share input only
# through the profile width and the delay spread of a 64-DM cell, under 3% of a chunk here).
NSIGMA = 6.0

# 'modes': the tolerance on nmsq_running / nmsq_static against (w_running / w_static)^2. nmsq is
# computed in float64 (from the same acc in both runs) and saved as float32, so each of the two
# carries a relative rounding error of at most 2^-24, and their ratio at most 2^-23 (plus
# float64 roundoff, which is far smaller).
MODES_RTOL = 2.0**-23 * (1.0 + 1e-6)

# The broadband event that stage 6 found in several beams' bonsai runs, in seconds after the
# first sample.
EVENT_WINDOW = (345.0, 357.0)

# The time range that 'hist' also leaves out: the broadband event above, which in pirate's runs
# lasts longer. MEASURED on the nosb runs of B0458+46: of the 93935 steady tree-0 triggers above
# 8 in the 10 beams without the pulsar (and the pulsar beams away from its DM), 93414 are in
# 340-390 s, most of them in 3 beams.
EVENT_EXCLUDE = (340.0, 390.0)

# The broadband events in which static weights give tree 0 a large trigger excess, in
# seconds after the first sample ('hist' counts the triggers inside each).
EVENT_WINDOWS = ((110.0, 140.0), (340.0, 390.0), (470.0, 480.0))

# Bonsai's tree-0 startup on beam 2121 (the stage 6 run): its first triggers in the highest DM
# bin of tree 0, after which both codes' pulses are compared.
BONSAI_TREE0_STARTUP = 121.0


def beam_name(rundir):
    return os.path.basename(os.path.abspath(rundir.rstrip('/')))


def relative_time(run, t):
    return np.asarray(t) - run.t0


def run_label(run):
    """The run's mode, by which the checks that compare modes group their runs: 'static',
    'running', 'running, no prelude', or 'noise, static' and 'noise, running'."""
    if run.manifest.get('mode') == 'noise':
        return 'noise, ' + run.weights_mode
    return run.weights_mode + ('' if run.has_prelude else ', no prelude')


def group_runs(rundirs):
    """The runs, grouped by run_label() in the order first given: a list of (label, [runs]).

    Exits if the runs do not all have the same dedispersion config: the groups would mix, for
    example, runs with and without subbands."""
    groups = {}
    configs = {}
    for d in rundirs:
        r = ChimeOfflineRun(d)
        configs.setdefault(r.manifest['inputs']['dd_config_yaml'], []).append(d)
        groups.setdefault(run_label(r), []).append(r)
    if len(configs) > 1:
        examples = '; '.join(ds[0] for ds in configs.values())
        sys.exit(f'the runs have {len(configs)} different dedispersion configs (for example {examples});'
                 f' give the runs of one config at a time')
    return list(groups.items())


def first_true(x):
    """For a bool array whose first axis is time (chunks): the first index along it where x is
    True, or its length if never."""
    x = np.asarray(x)
    return np.where(x.any(axis=0), x.argmax(axis=0), x.shape[0])


def live_triggers(run, itree):
    """The triggers of one tree, after the trigger mask (with running weights), and where they
    count: steady, and in a row the trigger mask does not zero. Returns (out_max, keep), both
    (nchunks, ndm_out, nt_out)."""
    a = np.asarray(run.out_max(itree))
    keep = run.steady(itree)
    mask = run.trigger_mask(itree)
    if mask is not None:
        keep &= ~np.asarray(mask)[:, :, None]
    return (a, keep)


def chunk_seconds(run):
    return run.nt_chunk * run.dt_sample


# -------------------------------------------------------------------------------------------------
#
# Steady elements


def steady_cells(run, itree):
    """Bool (nchunks, ndm_wt): weight DM cell d is steady in chunk c if every out_max row of the
    cell is steady from the chunk's first sample on."""
    tree = run.plan.trees[itree]
    (ndm_out, ndm_wt, nt_out) = (int(tree.ndm_out), int(tree.ndm_wt), int(tree.nt_out))
    it0 = run.steady_it0(itree).reshape(ndm_wt, ndm_out // ndm_wt).max(axis=1)
    return (np.arange(run.nchunks)[:, None] * nt_out) >= it0[None, :]


_EXPECTED_FRACTION = {}     # rundir -> expected_fraction()


def expected_fraction(run):
    """Per tree, (ndm_wt, P, N): the mean of nmsq on noise with the run's sigma2, i.e. the mean
    over each weight element's rows of var_row / max(var_row) (test_chime_static_weights.py)."""
    if run.rundir not in _EXPECTED_FRACTION:
        _EXPECTED_FRACTION[run.rundir] = _expected_fraction(run)
    return _EXPECTED_FRACTION[run.rundir]


def _expected_fraction(run):
    from pirate_frb.fast_varmap import compute_detrender_free_varfine
    from pirate_frb.varmap.VarianceMap import make_plan

    plan = make_plan(run.config)
    varfine = compute_detrender_free_varfine(plan, np.ascontiguousarray(np.asarray(run.sigma2(), dtype=np.float64)[::-1]))

    ret = []
    for (itree, tree) in enumerate(plan.trees):
        fs = tree.frequency_subbands
        (r, R, M, N, P) = (int(tree.tree_rank), int(fs.pf_rank), int(fs.M), int(fs.N), int(tree.nprofiles))
        Dpf = 1 << (r - R)
        ndm_wt = int(tree.ndm_wt)
        m_to_n = np.asarray(fs.m_to_n)
        v = np.asarray(varfine[itree]).reshape(ndm_wt, Dpf // ndm_wt, M, P)
        mean = np.stack([v[:, :, m_to_n == n, :].mean(axis=(1, 2)) for n in range(N)], axis=2)   # (ndm_wt, P, N)
        vmax = np.stack([v[:, :, m_to_n == n, :].max(axis=(1, 2)) for n in range(N)], axis=2)
        ret.append(np.divide(mean, vmax, out=np.zeros_like(mean), where=(vmax > 0)))
    return ret


# -------------------------------------------------------------------------------------------------
#
# noise


def cmd_noise(args):
    import cupy as cp
    from pirate_frb.chimefrb import ChimeRunningWeights
    from pirate_frb.chimefrb.ChimeDedisperser import ChimeDedisperser, static_weights
    from pirate_frb.chimefrb.ChimeOfflineDedisperser import ChimeOfflineRunWriter
    from pirate_frb.chimefrb.ChimeVarianceRingbuf import variance_record_from_state

    t_start = time.time()
    run = ChimeOfflineRun(args.rundir)
    outdir = os.path.abspath(args.outdir)
    if os.path.exists(outdir) and os.listdir(outdir):
        sys.exit(f'{outdir} exists and is not empty')
    if run.sigma2() is None:
        sys.exit(f'{args.rundir}: no sigma2.npy (a run without a prelude)')
    os.makedirs(outdir, exist_ok=True)

    sigma2 = np.asarray(run.sigma2(), dtype=np.float64)
    nfreq_bins = int(run.manifest['inputs']['nfreq_bins'])
    rw = vbar = None
    if args.weights == 'static':
        weights = static_weights(run.config, sigma2)
        if run.weights_mode == 'static':
            for (itree, wt) in enumerate(weights):
                if not np.array_equal(wt[0, :, 0], run.weights(itree)[0]):
                    sys.exit(f'{args.rundir}: static_weights() of its sigma2 differs from its weights in tree {itree}')
    else:
        # The record entry that the mask filler would make with W_f = 1 and V_f = sigma2[f].
        state = np.stack([sigma2, np.zeros_like(sigma2), np.ones_like(sigma2)])
        vbar = variance_record_from_state(state, nfreq_bins)
        rw = ChimeRunningWeights(run.config, nfreq_bins=nfreq_bins)
        weights = rw.weights

    t_est = 0.0
    with cp.cuda.Device(args.gpu), cp.cuda.Stream(non_blocking=True):
        cd = ChimeDedisperser(run.config)
        cd.allocate()
        for (itree, wt) in enumerate(weights):
            cd.set_weights(itree, wt)
        writer = ChimeOfflineRunWriter(outdir, cd, run.nchunks, rw=rw)
        crng = cp.random.RandomState(args.seed)
        rms = cp.asarray(np.sqrt(sigma2), dtype=cp.float32)[None, :, None]
        for c in range(run.nchunks):
            cd.process_chunk(crng.standard_normal((1, cd.nfreq, cd.nt_in), dtype=cp.float32) * rms)
            if rw is not None:
                t1 = time.time()
                rw.update(vbar, cd.acc)
                t_est += time.time() - t1
            writer.write_chunk(c, cd, weights, rw=rw)
            if rw is not None:
                weights = rw.weights
                for (itree, wt) in enumerate(weights):
                    cd.set_weights(itree, wt)
        nbytes = writer.close()
        cp.get_default_memory_pool().free_all_blocks()

    np.save(os.path.join(outdir, 'sigma2.npy'), sigma2)
    m = dict(run.manifest)
    m['mode'] = 'noise'
    m['weights'] = args.weights
    m['noise'] = {'source_run': run.rundir, 'seed': args.seed,
                  'what': ('Gaussian noise with variance sigma2 per channel, straight into ChimeDedisperser'
                           + (' with the static weights of sigma2' if (rw is None) else
                              ' with ChimeRunningWeights, fed the constant record entry of sigma2 (W_f = 1)'))
                          + '; no front end'}
    if rw is not None:
        np.save(os.path.join(outdir, 'record.npy'), np.broadcast_to(vbar, (run.nchunks, nfreq_bins)))
        m['estimator'] = {'nfreq_bins': rw.nfreq_bins, 'nbins': rw.nbins, 'nclip': rw.adapter.nclip,
                          'nt_min': rw.estimators[0].nt_min, 'nt_max': rw.estimators[0].nt_max,
                          'stability_threshold': rw.estimators[0].stability_threshold,
                          'seconds_per_block': t_est / run.nchunks}
    else:
        m['estimator'] = None
    m['prelude'] = None
    m['data'] = {'mask_mismatch_samples': None, 'wall_time': time.time() - t_start}
    m['disk_bytes'] = nbytes
    m['wall_time'] = time.time() - t_start
    with open(os.path.join(outdir, 'manifest.json'), 'w') as f:
        json.dump(m, f, indent=2)
        f.write('\n')
    shutil.copyfile(os.path.join(run.rundir, 'files.txt'), os.path.join(outdir, 'files.txt'))
    print(f'{outdir}: {run.nchunks} chunks of noise in {time.time() - t_start:.1f} s')
    return 0


# -------------------------------------------------------------------------------------------------
#
# modes


def cmd_modes(args):
    status = 0
    worst = []
    print(f'Running runs against the static runs in {args.static} (same beams): identical front end, and per chunk'
          f' and weight element nmsq_running / nmsq_static = (w_running / w_static)^2 within {MODES_RTOL:.3g}:')
    for d in args.rundirs:
        nm = beam_name(d)
        (r, s_) = (ChimeOfflineRun(d), ChimeOfflineRun(os.path.join(args.static, nm)))
        problems = []
        if (r.weights_mode, s_.weights_mode) != ('running', 'static') or not (r.has_prelude and s_.has_prelude):
            sys.exit(f'{nm}: expected a running run with the prelude and a static run, got {r.weights_mode}'
                     f' (prelude {r.has_prelude}) and {s_.weights_mode} (prelude {s_.has_prelude})')

        # The inputs, the front end and its masks.
        with open(os.path.join(r.rundir, 'files.txt')) as f1, open(os.path.join(s_.rundir, 'files.txt')) as f2:
            if f1.read() != f2.read():
                problems.append('files.txt differs')
        skip = ('command', 'started', 'host')
        (ir, is_) = ({k: v for (k, v) in x.manifest['inputs'].items() if k not in skip} for x in (r, s_))
        if ir != is_:
            problems.append('inputs differ: ' + ', '.join(k for k in ir if ir.get(k) != is_.get(k)))
        for key in ('prelude', 'data'):
            if r.manifest[key]['mask_mismatch_samples'] != s_.manifest[key]['mask_mismatch_samples']:
                problems.append(f'{key} mask counts differ')
        for name in ('sigma2', 'prelude_filler', 'filler', 'record'):
            (a, b) = (np.asarray(getattr(r, name)()), np.asarray(getattr(s_, name)()))
            if (a.shape != b.shape) or (a.dtype != b.dtype) or (a.tobytes() != b.tobytes()):
                problems.append(f'{name}.npy differs')

        # nmsq = (mean square of the unweighted output) * w^2, and the mean square is the same
        # in both runs (the same input, through the same dedisperser): compare nmsq / w^2.
        line = []
        for itree in range(r.ntrees):
            (wr, ws) = (np.asarray(r.weights(itree), dtype=np.float64), np.asarray(s_.weights(itree), dtype=np.float64))
            (nr, ns) = (np.asarray(r.nmsq(itree), dtype=np.float64), np.asarray(s_.nmsq(itree), dtype=np.float64))
            ws = np.broadcast_to(ws, wr.shape)
            if np.any((wr == 0) & (nr != 0)) or np.any((ws == 0) & (ns != 0)):
                problems.append(f'tree {itree}: nmsq != 0 where the weight is 0')
            both = (wr > 0) & (ws > 0)
            (msr, mss) = (nr[both] / wr[both]**2, ns[both] / ws[both]**2)
            dead = (msr == 0) & (mss == 0)
            dev = np.zeros(msr.shape)
            np.divide(np.abs(msr - mss), mss, out=dev, where=~dead & (mss > 0))
            dev[~dead & (mss == 0)] = np.inf
            mx = float(dev.max()) if dev.size else 0.0
            worst.append(mx)
            nbad = int(np.count_nonzero(dev > MODES_RTOL))
            if nbad:
                bad = np.argwhere(both)[np.flatnonzero(dev > MODES_RTOL)]
                problems.append(f'tree {itree}: {nbad} of {dev.size} elements beyond tolerance (max {mx:.3g}), from chunk'
                                f' {int(bad[:, 0].min())}; DM cells {sorted(set(bad[:, 1].tolist()))[:8]}, profiles'
                                f' {sorted(set(bad[:, 2].tolist()))}, subbands {sorted(set(bad[:, 3].tolist()))}')
            line.append(f't{itree} {int(both.sum())} el., max {mx:.2e}')
        status = max(status, 2 if problems else 0)
        print(f'  {nm}: ' + '; '.join(line) + ('  ok' if not problems else ''))
        for p in problems:
            print(f'      FAIL: {p}')
    print(f'Largest relative deviation over all runs and trees: {max(worst):.4g} = {max(worst) / 2.0**-23:.4f} x 2^-23'
          f' (tolerance {MODES_RTOL:.4g}): {"ok" if status == 0 else "FAIL"}')
    return status


# -------------------------------------------------------------------------------------------------
#
# prelude


def old_chain_mask_differences(rundir, olddir):
    """Per data block, the mask samples where the old chain's mask (rfimask.npy of the old run of
    the same beam) differs from the one saved in the files."""
    from pirate_frb.chimefrb import AssembledChunkReader

    old = OldpipeRun(olddir)
    masks = old.rfimask()
    if masks is None:
        raise RuntimeError(f'{olddir}: no rfimask.npy (a run made before the runner saved the old chain\'s masks)')
    with open(os.path.join(rundir, 'files.txt')) as f:
        files = f.read().split()
    with open(os.path.join(olddir, 'files.txt')) as f:
        if f.read().split() != files:
            raise RuntimeError(f'{olddir}: not the files of {rundir}')

    nfpb = len(files) // old.nchunks
    ret = np.zeros(old.nchunks, dtype=np.int64)
    with AssembledChunkReader(files, 8) as reader:
        for (i, chunk) in enumerate(reader):
            ret[i // nfpb] += int(np.bitwise_count(np.bitwise_xor(np.asarray(chunk.rfi_mask), masks[i])).sum())
    return ret


def cmd_prelude(args):
    print('Masks differing from the saved ones (blocks: data-block index; the prelude\'s are given as the'
          ' data block they mirror)' + ('; then the old chain\'s' if args.oldpipe else '') + ':')
    print(f'  {"beam":10s} {"prelude":>7s} {"blocks":>6s} {"samples":>8s}  {"data":>6s} {"samples":>8s}'
          + (f'  {"old":>6s} {"samples":>8s}' if args.oldpipe else '') + '  mirrored prelude blocks / data blocks'
          + (' / old chain\'s blocks' if args.oldpipe else ''))
    tot = np.zeros(6, dtype=np.int64)
    for d in args.rundirs:
        run = ChimeOfflineRun(d)
        if not run.has_prelude:
            sys.exit(f'{d}: a run without a prelude')
        (p, q) = (run.manifest['prelude'], run.manifest['data'])
        (pm, dm) = (p['mask_mismatch_samples'], q['mask_mismatch_samples'])
        n = p['nblocks']
        pb = sorted(n - 1 - j for (j, x) in enumerate(pm) if x)
        db = [k for (k, x) in enumerate(dm) if x]
        row = np.array([len(pb), sum(x for x in pm if x), len(db), sum(x for x in dm if x), 0, 0])
        ob = ''
        if args.oldpipe:
            od = old_chain_mask_differences(d, os.path.join(args.oldpipe, beam_name(d)))
            row[4:] = (np.count_nonzero(od), od.sum())
            ob = f' / {np.flatnonzero(od).tolist()}'
        tot += row
        print(f'  {beam_name(d):10s} {n:7d} {row[0]:6d} {row[1]:8d}  {row[2]:6d} {row[3]:8d}'
              + (f'  {row[4]:6d} {row[5]:8d}' if args.oldpipe else '') + f'  {pb} / {db}{ob}')
    print(f'  {"total":10s} {"":7s} {tot[0]:6d} {tot[1]:8d}  {tot[2]:6d} {tot[3]:8d}'
          + (f'  {tot[4]:6d} {tot[5]:8d}' if args.oldpipe else ''))

    print('\nThe filler\'s W_f at the junction (end of the prelude) and at the end of the data, over the'
          ' channels with W_f > 0 in either:')
    print(f'  {"beam":10s} {"nchan":>6s} {"zero in both":>12s}  {"W junction p10/50/90":>22s}  {"W end p10/50/90":>22s}'
          f'  {"|dW| p50/90/99/max":>28s}  {"|dW|>0.05":>9s}')
    for d in args.rundirs:
        run = ChimeOfflineRun(d)
        (wj, we) = (np.asarray(run.prelude_filler()[-1, 0], dtype=np.float64), np.asarray(run.filler()[-1, 0], dtype=np.float64))
        live = (wj > 0) | (we > 0)
        dw = np.abs(wj - we)[live]
        q = lambda a, ps: '/'.join(f'{x:.3f}' for x in np.percentile(a, ps))
        print(f'  {beam_name(d):10s} {int(live.sum()):6d} {int((~live).sum()):12d}  {q(wj[live], [10, 50, 90]):>22s}'
              f'  {q(we[live], [10, 50, 90]):>22s}  {q(dw, [50, 90, 99]) + "/" + f"{dw.max():.3f}":>28s}'
              f'  {np.mean(dw > 0.05):9.4f}')
    return 0


# -------------------------------------------------------------------------------------------------
#
# norm


def estimator_geometry(run, itree):
    """For the running estimator of one tree, from the run's config and its manifest (bonsai's
    tuning, as the run used): (adapter's estimator kwargs, DM bin edges, nt_min, nt_max), and the
    chunk of each DM bin's first prediction, which is where its sweeps lie inside the run
    (see ChimeVarianceEstimator._update_vbuf())."""
    from pirate_frb.chimefrb import ChimeTreeAdapter
    from pirate_frb.chimefrb.ChimeVarianceRingbuf import make_delim

    e = run.manifest['estimator']
    ad = ChimeTreeAdapter(run.config, nclip0=e['nclip'][0])
    kw = ad.estimator_kwargs(itree)
    edges = make_delim(kw['nclip'], kw['ndm'], e['nbins'])
    c_pred = np.ceil((edges[1:] + kw['t_pad'] - 1 + kw['dm_offset']) / kw['nt_iter']).astype(int)
    return (kw, edges, e['nt_min'], e['nt_max'], c_pred)


def running_extras(run, itree):
    """With running weights, for 'norm': per DM bin, the chunk from which every Omega of the
    bin is > 0 (its startup); the relative scatter of Omega over the chunks after it, per
    (bin, subband, profile); the fraction of out_max rows masked after the row's first unmasked
    chunk; and the number of (chunk, weight element) where ChimeTreeAdapter.weights() set a
    negative extrapolation to 0, out of those with a weight."""
    from pirate_frb.chimefrb import ChimeVarianceEstimator, ChimeVarianceRingbuf

    (kw, edges, nt_min, nt_max, c_pred) = estimator_geometry(run, itree)
    om = np.asarray(run.omega(itree))                                # (nchunks, nbins, N, P)
    (nchunks, nbins, N, P) = om.shape
    start = first_true((om > 0).all(axis=(2, 3)))                    # (nbins,)

    scatter = np.full((nbins, N, P), np.nan)
    for b in range(nbins):
        x = om[start[b]:, b]
        if (x.shape[0] >= 2) and np.all(x > 0):
            scatter[b] = x.std(axis=0) / x.mean(axis=0)

    mask = np.asarray(run.trigger_mask(itree))
    first = first_true(~mask)                                        # (ndm_out,)
    after = np.arange(nchunks)[:, None] >= first[None, :]
    masked_frac = float(mask[after].mean()) if after.any() else np.nan

    # weights() at the cell centres, before and after its two zeroing rules.
    ndm_wt = run.weights(itree).shape[1]
    k = kw['ndm'] // ndm_wt
    centres = np.arange(ndm_wt) * k + 0.5 * (k - 1)
    vrb = ChimeVarianceRingbuf(400.0, 800.0, 1, run.nt_chunk, capacity=3)
    est = ChimeVarianceEstimator(np.ones((1, nbins, N, P)), vrb, **kw)
    nclip = nlive = 0
    for c in range(nchunks):
        est.omega = om[c]
        w = est.interpolate(centres)                                 # (ndm_wt, N, P)
        zero = est.trigger_mask(ndm_wt, flags=(om[c] > 0).reshape(nbins, N * P)).reshape(ndm_wt, N, P)
        nclip += int(np.count_nonzero((w < 0) & ~zero))
        nlive += int(np.count_nonzero(~zero))
    return dict(start=start, c_pred=c_pred, nt_min=nt_min, scatter=scatter, masked_frac=masked_frac,
                nclip=nclip, nlive=nlive)


def running_noise_check(run, itree, cache):
    """Test 3, on a noise run with running weights (Gaussian noise with variance sigma2[f] in
    channel f, and the constant record entry of sigma2), as test_chime_running_weights._test_noise()
    does at a small size: once converged, (a) the mean of m / E[m] is 1, (b) nmsq agrees with its
    expectation given the weights in force, each within NSIGMA standard errors; (c) the weights
    against the exact ones, w_exact = the adapter's weights of E[m]^(-1/2); and no masked rows.
    E[m] is exact (from compute_detrender_free_varfine() with the run's sigma2). The prediction
    T vbar only approximates it, since sigma2 is not constant over the record's frequency bins
    (on real data about half the channels are masked, sigma2 = 0); the line 'record' gives the
    difference. Returns (lines, failed)."""
    from pirate_frb.chimefrb import ChimeRunningWeights
    from pirate_frb.chimefrb.test_chime_running_weights import _expected, _first_good

    key = run.rundir
    if key not in cache:
        rw = ChimeRunningWeights(run.config, nfreq_bins=run.manifest['estimator']['nfreq_bins'])
        cache[key] = (rw, _expected(run.config, rw, np.asarray(run.sigma2(), dtype=np.float64)))
    (rw, exp) = cache[key]
    (m_exp, w_exact, nexp) = exp[itree]
    vpred = np.einsum('fbsp,f->bsp', rw.estimators[itree].T, np.asarray(run.record()[0], dtype=np.float64))

    # Converged: every Omega a median over nt_max chunks whose sweeps see only the constant
    # record; nmsq from the next chunk on.
    c_conv = int(_first_good(rw.adapter, rw.nbins)[itree].max()) + rw.estimators[itree].nt_max - 1
    sl = slice(c_conv + 1, None)
    m = np.asarray(run.m(itree))[sl]
    vh = np.asarray(run.vhat(itree))[sl]
    nm = np.asarray(run.nmsq(itree), dtype=np.float64)[sl]
    w = np.asarray(run.weights(itree), dtype=np.float64)[sl]
    om = np.asarray(run.omega(itree))[sl]
    mask = np.asarray(run.trigger_mask(itree))[c_conv:]
    n = m.shape[0]
    lines = []
    failed = False

    exact_v = all(np.allclose(vh[..., k], vpred[None], rtol=1e-12, atol=0) for k in range(2))
    live = m_exp > 0
    x = m[:, live] / m_exp[live]
    za = (x.mean(axis=0) - 1.0) / (x.std(axis=0, ddof=1) / np.sqrt(n))
    ok = w_exact > 0
    d = nm[:, ok] - nexp[ok] * (w[:, ok] / w_exact[ok])**2
    zb = d.mean(axis=0) / (d.std(axis=0, ddof=1) / np.sqrt(n))
    q = np.median(w[:, ok] / w_exact[ok], axis=0) - 1.0
    u = nm[:, ok].mean(axis=0) / nexp[ok]
    sc = om.std(axis=0) / om.mean(axis=0)                            # (nbins, N, P)
    failed = (not exact_v) or (np.abs(za).max() > NSIGMA) or (np.abs(zb).max() > NSIGMA) or bool(mask.any())
    pct = lambda a, ps: '/'.join(f'{v:.4f}' for v in np.percentile(a, ps))
    lines.append(f'    {beam_name(run.rundir)}: converged from chunk {c_conv}, {n} chunks; vhat = T vbar exactly:'
                 f' {exact_v}; masked rows after convergence: {int(mask.sum())}')
    lines.append(f'      record: T vbar / E[m] - 1 over {int(live.sum())} elements: min/50/max'
                 f' {pct(vpred[live] / m_exp[live] - 1, [0, 50, 100])}')
    lines.append(f'      (a) mean m / E[m] over {za.size} elements: 10/50/90% {pct(x.mean(axis=0), [10, 50, 90])};'
                 f' z std {za.std():.3f}, max |z| {np.abs(za).max():.2f}')
    lines.append(f'      (b) nmsq against its expectation with the weights in force, {zb.size} elements: z std {zb.std():.3f},'
                 f' max |z| {np.abs(zb).max():.2f}; mean nmsq / expected with the exact weights: 1/50/99%'
                 f' {pct(u, [1, 50, 99])}')
    lines.append(f'      (c) median w / w_exact - 1: 1/50/99% {pct(q, [1, 50, 99])}, max |.| {np.abs(q).max():.4f}')
    lines.append('      Omega scatter over chunks (std / mean), median over DM bins and subbands, per profile: '
                 + ' '.join(f'{v:.4f}' for v in np.median(sc, axis=(0, 1))))
    lines.append('      ' + ('ok' if not failed else 'FAIL'))
    return (lines, failed)


def cmd_norm(args):
    groups = group_runs(args.rundirs)
    allruns = [r for (_, rs) in groups for r in rs]
    ntrees = allruns[0].ntrees
    nbins = 8
    status = 0
    cache = {}

    for itree in range(ntrees):
        tree = allruns[0].plan.trees[itree]
        (ndm_wt, P, N) = allruns[0].weights(itree).shape[1:]

        # Per beam and weight DM cell, the first chunk used: steady in every run of the beam
        # given, and after the startup of every running run of the beam given (every weight of
        # the cell nonzero). So the modes are compared on the same chunks.
        start = {}
        for r in allruns:
            s0 = first_true(steady_cells(r, itree))
            if r.weights_mode == 'running':
                s0 = np.maximum(s0, first_true((np.asarray(r.weights(itree)) > 0).all(axis=(2, 3))))
            nm = beam_name(r.rundir)
            start[nm] = np.maximum(start[nm], s0) if (nm in start) else s0

        dm_lo = float(tree.dm_min)
        ddm = (float(tree.dm_max) - dm_lo) / nbins
        print(f'tree {itree} (DM {tree.dm_min:.1f} to {tree.dm_max:.1f}, {P} profiles, {N} subband(s)): nmsq over the'
              f' chunks after every given run\'s startup (steady, and every weight of the cell nonzero), the'
              f' elements with weight > 0')

        tables = []
        for (label, runs) in groups:
            vals = [[[[] for _ in range(N)] for _ in range(P)] for _ in range(nbins)]
            ratios = [[[[] for _ in range(N)] for _ in range(P)] for _ in range(nbins)]
            noise_lines = []
            extras = []
            for run in runs:
                nm = np.asarray(run.nmsq(itree), dtype=np.float64)        # (nchunks, ndm_wt, P, N)
                w = np.asarray(run.weights(itree))
                sel = np.arange(run.nchunks)[:, None] >= start[beam_name(run.rundir)][None, :]
                exp = expected_fraction(run)[itree] if (run.weights_mode == 'static') else None
                for b in range(nbins):
                    cells = slice(b * ndm_wt // nbins, (b + 1) * ndm_wt // nbins)
                    for p in range(P):
                        for n in range(N):
                            keep = sel[:, cells] & (w[:, cells, p, n] > 0)
                            vals[b][p][n].append(nm[:, cells, p, n][keep])
                            if exp is not None:
                                e = np.broadcast_to(exp[None, cells, p, n], keep.shape)[keep]
                                ratios[b][p][n].append(np.divide(nm[:, cells, p, n][keep], e,
                                                                 out=np.full(e.shape, np.nan), where=(e > 0)))

                if (run.manifest.get('mode') == 'noise') and (run.weights_mode == 'static'):
                    # The static noise check: per weight element, the mean over steady chunks against
                    # the exact fraction.
                    st = steady_cells(run, itree)
                    nst = st.sum(axis=0)                                  # (ndm_wt,)
                    ok = nst >= 2
                    ww = st[:, :, None, None]
                    mean = np.where(ww, nm, 0).sum(axis=0) / np.maximum(nst, 1)[:, None, None]
                    var = (np.where(ww, (nm - mean[None])**2, 0).sum(axis=0) / np.maximum(nst - 1, 1)[:, None, None])
                    sem = np.sqrt(var / np.maximum(nst, 1)[:, None, None])
                    med = np.array([[[np.median(nm[st[:, d], d, p, n]) if ok[d] else np.nan for n in range(N)]
                                     for p in range(P)] for d in range(ndm_wt)])
                    live = ok[:, None, None] & (exp > 0)
                    z = (mean - exp)[live] / np.maximum(sem[live], 1e-300)
                    nbad = int(np.sum(np.abs(z) > NSIGMA))
                    status = max(status, 2 if nbad else 0)
                    noise_lines.append(
                        f'    {beam_name(run.rundir)}: {int(live.sum())} elements, {int(nst.min())}-{int(nst.max())} steady chunks;'
                        f' expected fraction {np.min(exp[live]):.4f} to {np.max(exp[live]):.4f} (median {np.median(exp[live]):.4f});'
                        f' median nmsq / expected: {np.median(med[live] / exp[live]):.4f}, mean nmsq / expected:'
                        f' {np.median(mean[live] / exp[live]):.4f} (10-90%: {np.percentile(mean[live] / exp[live], 10):.4f}'
                        f'-{np.percentile(mean[live] / exp[live], 90):.4f}); z = (mean - expected) / s.e.: std {np.std(z):.3f},'
                        f' max |z| {np.max(np.abs(z)):.2f}, beyond 4: {int(np.sum(np.abs(z) > 4))}, beyond {NSIGMA:g}: {nbad}'
                        f' {"ok" if not nbad else "FAIL"}')
                elif run.manifest.get('mode') == 'noise':
                    (lines, failed) = running_noise_check(run, itree, cache)
                    noise_lines += lines
                    status = max(status, 2 if failed else 0)

                if run.weights_mode == 'running':
                    extras.append(running_extras(run, itree))
            tables.append((label, runs, vals, ratios, noise_lines, extras))

        for (label, runs, vals, ratios, noise_lines, extras) in tables:
            print(f'  {label} ({len(runs)} run(s)):')
            for line in noise_lines:
                print(line)
            if extras:
                sc = np.nanmedian(np.stack([x['scatter'] for x in extras]), axis=(0, 1, 2))      # (P,)
                st = np.stack([x['start'] for x in extras])                                     # (nruns, nbins)
                print(f'    startup per DM bin (chunk from which every Omega of the bin is > 0), median over runs:'
                      f' {np.median(st, axis=0).astype(int).tolist()} (first prediction {extras[0]["c_pred"].tolist()},'
                      f' plus nt_min - 1 = {extras[0]["nt_min"] - 1})')
                print(f'    Omega scatter over the chunks after startup (std / mean, median over DM bins, subbands and'
                      f' runs), per profile: ' + ' '.join(f'{v:.3f}' for v in sc))
                print(f'    out_max rows masked after their first unmasked chunk: median over runs'
                      f' {np.nanmedian([x["masked_frac"] for x in extras]):.2e}, max {np.nanmax([x["masked_frac"] for x in extras]):.2e};'
                      f' negative extrapolations set to 0 by ChimeTreeAdapter.weights(): {sum(x["nclip"] for x in extras)}'
                      f' of {sum(x["nlive"] for x in extras)} (chunk, weight element) pairs with a weight')

            whats = [('nmsq', vals)] + ([('nmsq / expected on noise (static weights)', ratios)] if label.endswith('static') else [])
            for n in range(N):
                for (what, arr) in whats:
                    print(f'    subband {n}, {what}: median' + (' [10th, 90th percentile]' if args.full else '')
                          + ' over chunks and cells, per DM bin (rows) and profile (columns)')
                    for b in range(nbins):
                        cells = []
                        for p in range(P):
                            x = np.concatenate(arr[b][p][n])
                            x = x[np.isfinite(x)]
                            if x.size == 0:
                                cells.append('      --         ' if args.full else '   -- ')
                            elif args.full:
                                cells.append(f'{np.median(x):.3f} [{np.percentile(x, 10):.3f},{np.percentile(x, 90):.3f}]')
                            else:
                                cells.append(f'{np.median(x):.3f}')
                        print(f'      DM {dm_lo + b * ddm:7.1f}-{dm_lo + (b + 1) * ddm:7.1f}: ' + ' '.join(cells))

    if any(r.manifest.get('mode') == 'noise' for r in allruns):
        print('Noise runs: ' + ('every check within tolerance' if status == 0 else 'SOME CHECK BEYOND TOLERANCE'))
    return status


# -------------------------------------------------------------------------------------------------
#
# hist


def pirate_counts(run, exclude_pulsar, selections):
    """For each time selection, per tree: (counts above each threshold, hours of data), over the
    live triggers (live_triggers(): steady, and not zeroed by the trigger mask), minus the rows
    within PULSAR_DM_EXCLUDE of the pulsar if 'exclude_pulsar'. A selection is None (all
    times), ('out', t0, t1) or ('in', t0, t1), in seconds after the run's first sample."""
    ret = [[] for _ in selections]
    for itree in range(run.ntrees):
        tree = run.plan.trees[itree]
        (ndm_out, nt_out) = (int(tree.ndm_out), int(tree.nt_out))
        (a, keep) = live_triggers(run, itree)
        if exclude_pulsar:
            rows = np.abs(run.trigger_dm(itree, np.arange(ndm_out)) - PULSAR_DM) >= PULSAR_DM_EXCLUDE
            keep &= rows[None, :, None]
        (C, T) = np.meshgrid(np.arange(run.nchunks), np.arange(nt_out), indexing='ij')
        t = relative_time(run, run.trigger_time(itree, C, T))
        dt_out = run.nt_chunk / nt_out * run.dt_sample
        for (k, sel) in enumerate(selections):
            kk = keep if (sel is None) else (keep & time_selection(sel, t)[:, None, :])
            x = a[kk]
            hours = kk.sum() / ndm_out * dt_out / 3600.0
            ret[k].append((np.array([np.count_nonzero(x > th) for th in THRESHOLDS]), hours))
    return ret


def time_selection(sel, t):
    """Bool, the shape of 't': the times of selection ('in' or 'out', t0, t1)."""
    (kind, t0, t1) = sel
    inside = (t >= t0) & (t <= t1)
    return inside if (kind == 'in') else ~inside


def bonsai_triggers(old, itree):
    """Bonsai's coarse triggers of one tree, maximized over spectral index, (nchunks, ndm_coarse,
    nt_coarse_per_chunk), and a bool of the same shape: after the row's first nonzero trigger."""
    t = np.asarray(old.triggers(itree)).max(axis=(2, 3))       # nsm = 1, nbeta
    nz = (t != 0).reshape(t.shape[0], t.shape[1], -1)
    flat = np.moveaxis(nz, 1, 0).reshape(t.shape[1], -1)       # (ndm, nchunks*nt)
    first = np.where(flat.any(axis=1), flat.argmax(axis=1), flat.shape[1])
    tt = np.arange(t.shape[0])[:, None] * t.shape[2] + np.arange(t.shape[2])[None, :]   # (nchunks, nt)
    started = tt[:, None, :] >= first[None, :, None]
    return (t, started)


def bonsai_counts(old, exclude_pulsar, selections):
    ret = [[] for _ in selections]
    for itree in range(old.ntrees):
        (t, started) = bonsai_triggers(old, itree)
        keep = started
        ndm = t.shape[1]
        if exclude_pulsar:
            rows = np.abs(old.trigger_dm(itree, np.arange(ndm)) - PULSAR_DM) >= PULSAR_DM_EXCLUDE
            keep = keep & rows[None, :, None]
        (C, K) = np.meshgrid(np.arange(t.shape[0]), np.arange(t.shape[2]), indexing='ij')
        tt = old.trigger_time(itree, C, K) - old.t0
        for (k, sel) in enumerate(selections):
            kk = keep if (sel is None) else (keep & time_selection(sel, tt)[:, None, :])
            x = t[kk]
            hours = kk.sum() / ndm * old.trees[itree]['COARSE_TRIGGER_DT'] / 3600.0
            ret[k].append((np.array([np.count_nonzero(x > th) for th in THRESHOLDS]), hours))
    return ret


def print_rates(label, per_run, trees=None):
    ntrees = len(per_run[0])
    for itree in (range(ntrees) if (trees is None) else trees):
        c = sum(r[itree][0] for r in per_run)
        h = sum(r[itree][1] for r in per_run)
        rates = '  '.join(f'{x / h:9.1f}' if h > 0 else '      nan' for x in c)
        print(f'  {label:36s} tree {itree}: {h:6.3f} h   ' + rates + '   counts ' + ' '.join(str(int(x)) for x in c))


def _time_maxima(a, dms, times, thresh):
    """For a (nchunks, ndm, nt) array of triggers (-inf where left out): the time cells whose
    largest trigger over DM is above 'thresh', as (snr, dm, t) tuples. 'dms' is (ndm,), 'times'
    (nchunks, nt)."""
    best = a.argmax(axis=1)                                   # (nchunks, nt)
    m = np.take_along_axis(a, best[:, None, :], axis=1)[:, 0, :]
    sel = m > thresh
    return list(zip(m[sel].tolist(), dms[best[sel]].tolist(), times[sel].tolist()))


def top_triggers_pirate(run, exclude_pulsar, thresh):
    """(snr, tree, dm, t) for every time cell of every tree whose largest live trigger is above
    'thresh' (outside the pulsar if 'exclude_pulsar')."""
    out = []
    for itree in range(run.ntrees):
        (a, keep) = live_triggers(run, itree)
        a = np.where(keep, a, -np.inf)
        dms = run.trigger_dm(itree, np.arange(a.shape[1]))
        if exclude_pulsar:
            a = np.where((np.abs(dms - PULSAR_DM) >= PULSAR_DM_EXCLUDE)[None, :, None], a, -np.inf)
        (C, T) = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[2]), indexing='ij')
        times = relative_time(run, run.trigger_time(itree, C, T))
        out += [(snr, itree, dm, t) for (snr, dm, t) in _time_maxima(a, dms, times, thresh)]
    return out


def top_triggers_bonsai(old, exclude_pulsar, thresh):
    out = []
    for itree in range(old.ntrees):
        (t, started) = bonsai_triggers(old, itree)
        a = np.where(started, t, -np.inf)
        dms = old.trigger_dm(itree, np.arange(a.shape[1]))
        if exclude_pulsar:
            a = np.where((np.abs(dms - PULSAR_DM) >= PULSAR_DM_EXCLUDE)[None, :, None], a, -np.inf)
        (C, K) = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[2]), indexing='ij')
        times = old.trigger_time(itree, C, K) - old.t0
        out += [(snr, itree, dm, tt) for (snr, dm, tt) in _time_maxima(a, dms, times, thresh)]
    return out


def cmd_hist(args):
    groups = group_runs(args.rundirs + (args.noise or []))
    names = sorted({beam_name(r.rundir) for (label, rs) in groups for r in rs if not label.startswith('noise')})
    olds = [OldpipeRun(os.path.join(args.oldpipe, nm)) for nm in names] if args.oldpipe else []
    o_other = [o for (o, nm) in zip(olds, names) if nm not in PULSAR_BEAMS]
    o_psr = [o for (o, nm) in zip(olds, names) if nm in PULSAR_BEAMS]

    # The selections: all times, outside the 340-390 s event, and inside each event.
    sels = [None, ('out',) + EVENT_EXCLUDE] + [('in',) + w for w in EVENT_WINDOWS]

    # counts[label] = (other beams, pulsar beams): per run, per selection, per tree.
    counts = {}
    for (label, runs) in groups:
        other = [pirate_counts(r, False, sels) for r in runs if beam_name(r.rundir) not in PULSAR_BEAMS]
        psr = [pirate_counts(r, True, sels) for r in runs if beam_name(r.rundir) in PULSAR_BEAMS]
        counts[label] = (other, psr)
    bon = ([bonsai_counts(o, False, sels) for o in o_other], [bonsai_counts(o, True, sels) for o in o_psr])

    print('Pirate: live triggers (steady, and not zeroed by the trigger mask; hours count only live rows).'
          ' Bonsai: after the first nonzero trigger of each coarse DM row (its startup).')
    if olds:
        print('Bonsai\'s counts are not comparable with pirate\'s: its cells for wide pulses are larger, and its'
              ' trees for wide pulses start late (see this subcommand\'s description).')
    for (k, window) in enumerate(sels[:2]):
        print(f'\nCoarse triggers per hour, above {", ".join(f"{t:g}" for t in THRESHOLDS)}'
              f' (pulsar beams outside |DM - {PULSAR_DM}| < {PULSAR_DM_EXCLUDE:g})'
              + (f', outside {window[1]:g}-{window[2]:g} s:' if window else ':'))
        print(f'  {"":36s}         {"hours":>7s}   ' + '  '.join(f'{f">"+format(t, "g"):>9s}' for t in THRESHOLDS))
        for (label, (other, psr)) in counts.items():
            if other:
                print_rates(f'{label}, {len(other)} other beam(s)', [r[k] for r in other])
            if psr:
                print_rates(f'{label}, {len(psr)} pulsar beam(s)', [r[k] for r in psr])
        if bon[0]:
            print_rates(f'bonsai, {len(bon[0])} other beam(s)', [r[k] for r in bon[0]])
        if bon[1]:
            print_rates(f'bonsai, {len(bon[1])} pulsar beam(s)', [r[k] for r in bon[1]])

    print(f'\nCoarse triggers above {", ".join(f"{t:g}" for t in THRESHOLDS)} inside the broadband events, all beams'
          f' together (pulsar beams outside its DM): counts in tree 0, and in all trees, with the hours of tree-0 data:')
    for (j, w) in enumerate(EVENT_WINDOWS):
        k = 2 + j
        print(f'  {w[0]:g}-{w[1]:g} s:')
        rows = [(label, other + psr) for (label, (other, psr)) in counts.items() if not label.startswith('noise')]
        if olds:
            rows.append(('bonsai', bon[0] + bon[1]))
        for (label, runs) in rows:
            per = [r[k] for r in runs]
            c0 = sum(r[0][0] for r in per)
            call = sum(sum(r[t][0] for r in per) for t in range(len(per[0])))
            h = sum(r[0][1] for r in per)
            print(f'    {label:22s} {h:6.3f} h   tree 0: ' + ' '.join(f'{int(x):7d}' for x in c0)
                  + '   all trees: ' + ' '.join(f'{int(x):7d}' for x in call))

    objs = [(label, top_triggers_pirate, runs) for (label, runs) in groups if not label.startswith('noise')]
    if olds:
        objs.append(('bonsai', top_triggers_bonsai, olds))
    for (code, getter, items) in objs:
        rows = []
        for o in items:
            nm = beam_name(o.rundir)
            rows += [(snr, nm, it, dm, t) for (snr, it, dm, t) in getter(o, nm in PULSAR_BEAMS, 6.0)]
        for window in (None, EVENT_EXCLUDE):
            print(f'\nThe {args.ntop} largest events outside the pulsar, {code}'
                  + (f', outside {window[0]:g}-{window[1]:g} s' if window else '')
                  + ': the largest trigger in each (beam, second) (SNR, beam, tree, DM, time):')
            seen = set()
            n = 0
            for (snr, nm, it, dm, t) in sorted(rows, reverse=True):
                if ((nm, int(np.floor(t))) in seen) or (window and (window[0] <= t <= window[1])):
                    continue
                seen.add((nm, int(np.floor(t))))
                print(f'  {snr:7.2f}  {nm}  tree {it}  DM {dm:8.2f}  t = {t:7.2f} s')
                n += 1
                if n == args.ntop:
                    break
    return 0


# -------------------------------------------------------------------------------------------------
#
# pulsar


def pulsar_series_pirate(run):
    """Tree 0, the rows within PULSAR_DM_MATCH of the pulsar's DM: the largest live trigger over
    those rows per time cell, (nchunks, nt_out) (-inf where none is live), the row it is in, and
    the cell times (seconds after the run's first sample)."""
    (a, keep) = live_triggers(run, 0)
    rows = np.flatnonzero(np.abs(run.trigger_dm(0, np.arange(a.shape[1])) - PULSAR_DM) <= PULSAR_DM_MATCH)
    a = np.where(keep[:, rows, :], a[:, rows, :], -np.inf)
    (C, T) = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[2]), indexing='ij')
    return (a.max(axis=1), rows[a.argmax(axis=1)], relative_time(run, run.trigger_time(0, C, T)))


def pulsar_series_bonsai(old):
    (tr, started) = bonsai_triggers(old, 0)
    rows = np.flatnonzero(np.abs(old.trigger_dm(0, np.arange(tr.shape[1])) - PULSAR_DM) <= PULSAR_DM_MATCH)
    a = np.where(started[:, rows, :], tr[:, rows, :], -np.inf)
    (C, K) = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[2]), indexing='ij')
    return (a.max(axis=1), rows[a.argmax(axis=1)], old.trigger_time(0, C, K) - old.t0)


def brightest(series, rows, t, tmin, n, tmax=np.inf, thresh=-np.inf):
    """The n brightest pulses of a pulsar series (pulsar_series_*()) with tmin <= t < tmax, at
    least half a period apart, above 'thresh': (snr, chunk, time index, row)."""
    series = np.where((t >= tmin) & (t < tmax), series, -np.inf)
    out = []
    for _ in range(n):
        j = int(np.argmax(series))
        (c, k) = np.unravel_index(j, series.shape)
        if not (series[c, k] > thresh):
            break
        out.append((float(series[c, k]), int(c), int(k), int(rows[c, k])))
        series[np.abs(t - t[c, k]) < PULSAR_P0 / 2] = -np.inf
    return out


def pulses_pirate(run, tmin, n):
    """The n brightest pulses at the pulsar's DM in tree 0 after tmin: (snr, fine time, dm), from
    the winning trial's token."""
    out = []
    for (snr, c, k, row) in brightest(*pulsar_series_pirate(run), tmin, n):
        d = run.decode(0, c, row, k)
        out.append((snr, float(d['time'] - run.t0), float(d['dm'])))
    return out


def pulses_bonsai(old, tmin, n):
    (series, rows, t) = pulsar_series_bonsai(old)
    return [(snr, float(t[c, k]), float(old.trigger_dm(0, row))) for (snr, c, k, row) in brightest(series, rows, t, tmin, n)]


def snr_near(series, t, t0, tol=0.1):
    """The largest value of a pulsar series within 'tol' seconds of t0, and where: (snr, chunk,
    time index), or (nan, -1, -1)."""
    sel = np.abs(t - t0) <= tol
    if not sel.any():
        return (np.nan, -1, -1)
    j = int(np.argmax(np.where(sel, series, -np.inf)))
    (c, k) = np.unravel_index(j, series.shape)
    return (float(series[c, k]), int(c), int(k))


def weight_element(run, c, row, k):
    """The weight element (DM cell, profile, subband) of the trial that won trigger (c, row, k)
    of tree 0, from its token."""
    tree = run.plan.trees[0]
    token = int(run.out_argmax(0)[c, row, k])
    (fmin, fmax, tlo, thi, p) = run.plan.decode_argmax(token, 0, run.Dcores[0], int(row), int(k))
    fs = tree.frequency_subbands
    n = [j for j in range(int(fs.N)) if (tree.n_to_toplevel_flo(j), tree.n_to_toplevel_fhi(j)) == (fmin, fmax)]
    cell = int(row) * int(tree.ndm_wt) // int(tree.ndm_out)
    return (cell, int(p), n[0] if n else 0)


def count_near_pulsar_pirate(run, thresh=7.0):
    """Tree-0 live triggers above 'thresh' within PULSAR_DM_MATCH of the pulsar's DM: (all of
    them, those outside the broadband event at EVENT_WINDOW)."""
    (a, keep) = live_triggers(run, 0)
    rows = np.abs(run.trigger_dm(0, np.arange(a.shape[1])) - PULSAR_DM) <= PULSAR_DM_MATCH
    (C, T) = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[2]), indexing='ij')
    t = relative_time(run, run.trigger_time(0, C, T))
    sel = (a > thresh) & keep & rows[None, :, None]
    out = ~((t >= EVENT_WINDOW[0]) & (t <= EVENT_WINDOW[1]))
    return (int(np.count_nonzero(sel)), int(np.count_nonzero(sel & out[:, None, :])))


def count_near_pulsar_bonsai(old, thresh=7.0):
    (tr, started) = bonsai_triggers(old, 0)
    rows = np.abs(old.trigger_dm(0, np.arange(tr.shape[1])) - PULSAR_DM) <= PULSAR_DM_MATCH
    (C, K) = np.meshgrid(np.arange(tr.shape[0]), np.arange(tr.shape[2]), indexing='ij')
    t = old.trigger_time(0, C, K) - old.t0
    sel = (tr > thresh) & started & rows[None, :, None]
    out = ~((t >= EVENT_WINDOW[0]) & (t <= EVENT_WINDOW[1]))
    return (int(np.count_nonzero(sel)), int(np.count_nonzero(sel & out[:, None, :])))


def window_max_pirate(run, t0, t1):
    best = None
    for itree in range(run.ntrees):
        (a, keep) = live_triggers(run, itree)
        a = np.where(keep, a, -np.inf)
        nt_out = a.shape[2]
        (C, T) = np.meshgrid(np.arange(a.shape[0]), np.arange(nt_out), indexing='ij')
        t = relative_time(run, run.trigger_time(itree, C, T))
        a = np.where(((t >= t0) & (t <= t1))[:, None, :], a, -np.inf)
        j = int(np.argmax(a))
        (c, d, k) = np.unravel_index(j, a.shape)
        if (best is None) or (a[c, d, k] > best[0]):
            best = (float(a[c, d, k]), itree, float(run.trigger_dm(itree, d)), float(t[c, k]))
    return best


def cmd_pulsar(args):
    groups = group_runs(args.rundirs)
    names = sorted({beam_name(r.rundir) for (_, rs) in groups for r in rs})
    by = {(label, beam_name(r.rundir)): r for (label, rs) in groups for r in rs}
    olds = {nm: OldpipeRun(os.path.join(args.oldpipe, nm)) for nm in names}
    labels = [label for (label, _) in groups]
    status = 0

    print('File lists:')
    for (label, rs) in groups:
        for r in rs:
            o = olds[beam_name(r.rundir)]
            with open(os.path.join(r.rundir, 'files.txt')) as f:
                a = f.read().split()
            with open(os.path.join(o.rundir, 'files.txt')) as f:
                b = f.read().split()
            status = max(status, 0 if (a == b) else 2)
            if a != b:
                print(f'  {label}, {beam_name(r.rundir)}: {len(a)} files, DIFFERENT FROM the old run\'s ({o.rundir})')
    print(f'  {sum(len(rs) for (_, rs) in groups)} runs: ' + ('every file list is the old run\'s' if status == 0 else 'SOME DIFFER'))

    print(f'\nGlobal maxima (pirate: live triggers, i.e. steady and after the trigger mask; bonsai: global_max_tracker).'
          f' Pulsar DM {PULSAR_DM}:')
    for nm in names:
        print(f'  {nm}:')
        for label in labels:
            r = by.get((label, nm))
            if r is None:
                continue
            g = r.global_max()
            if g is None:
                print(f'    {label:22s} no live trigger (every trigger masked)')
                continue
            ok = abs(g['dm'] - PULSAR_DM) <= PULSAR_DM_MATCH
            print(f'    {label:22s} SNR {g["snr"]:6.2f} tree {g["tree"]} DM {g["dm"]:8.2f} t = {g["time"] - r.t0:7.2f} s'
                  f' width {1000 * g["width"]:5.1f} ms{"  <- pulsar" if ok else ""}')
            if (nm in PULSAR_BEAMS) and not ok:
                # The stop rule: characterize the maximum, and rank the pulsar's best trigger.
                psr = pulses_pirate(r, -np.inf, 1)
                snr_p = psr[0][0] if psr else -np.inf
                nabove = 0
                for i in range(r.ntrees):
                    (a, keep) = live_triggers(r, i)
                    nabove += int(np.count_nonzero(np.where(keep, a, -np.inf) > snr_p))
                print(f'        THE PULSAR IS NOT THE GLOBAL MAXIMUM: its best live tree-0 trigger is SNR {snr_p:.2f}'
                      f' (t = {psr[0][1] if psr else float("nan"):.2f} s), and {nabove} live triggers over all trees'
                      f' are larger (rank {nabove + 1})')
        b = olds[nm].manifest['global_max']
        print(f'    {"bonsai":22s} SNR {b["snr"]:6.2f}        DM {b["dm"]:8.2f} t = {b["arrival_time"]:7.2f} s'
              f'{"  <- pulsar" if abs(b["dm"] - PULSAR_DM) <= PULSAR_DM_MATCH else ""}')

    print(f'\nTree-0 coarse triggers above 7 within {PULSAR_DM_MATCH} of DM {PULSAR_DM} (pirate: live; bonsai: after'
          f' startup), all of them, and those outside {EVENT_WINDOW[0]:g}-{EVENT_WINDOW[1]:g} s:')
    for nm in names:
        parts = []
        for label in labels:
            if (label, nm) in by:
                p = count_near_pulsar_pirate(by[(label, nm)])
                parts.append(f'{label} {p[0]:4d} ({p[1]:4d})')
        b = count_near_pulsar_bonsai(olds[nm])
        print(f'  {nm}: ' + ';  '.join(parts) + f';  bonsai {b[0]:4d} ({b[1]:4d})')

    print(f'\nThe 5 brightest pulses at the pulsar\'s DM after t = {BONSAI_TREE0_STARTUP:g} s (tree 0, DM within'
          f' {PULSAR_DM_MATCH}, at least P0/2 apart), per mode and in bonsai; "same" means within 0.1 s of one of'
          f' bonsai\'s 5:')
    for nm in [x for x in names if x in PULSAR_BEAMS]:
        pb = pulses_bonsai(olds[nm], BONSAI_TREE0_STARTUP, 5)
        print(f'  {nm}:')
        for label in labels:
            if (label, nm) not in by:
                continue
            pp = pulses_pirate(by[(label, nm)], BONSAI_TREE0_STARTUP, 5)
            nsame = sum(1 for (_, t, _) in pp if any(abs(t - tb) <= 0.1 for (_, tb, _) in pb))
            print(f'    {label:22s} ({nsame} of 5 same) ' + ', '.join(f'{s_:.2f} at {t:.2f} s' for (s_, t, _) in pp))
        print(f'    {"bonsai":22s}              ' + ', '.join(f'{s_:.2f} at {t:.2f} s' for (s_, t, _) in pb))

        # The same pulses in every mode: the first mode's 5 (and bonsai's), each mode's largest
        # trigger within 0.1 s. With a static and a running run, whose unweighted outputs are
        # the same, the running SNR of the static winner's trial is its static SNR times
        # w_running / w_static; the static run's nmsq there (its median over chunks: a chunk
        # with a bright pulse has a larger one) predicts that ratio as 1/sqrt(nmsq).
        series = {label: pulsar_series_pirate(by[(label, nm)]) for label in labels if (label, nm) in by}
        (bs, _, bt) = pulsar_series_bonsai(olds[nm])
        times = []
        for t in sorted([t for (_, t, _) in pulses_pirate(by[(labels[0], nm)], BONSAI_TREE0_STARTUP, 5)] + [t for (_, t, _) in pb]):
            if not times or (t - times[-1] > 0.1):
                times.append(t)
        fmt = lambda x: f'{x:6.2f}' if np.isfinite(x) else '    --'
        print(f'    the same pulses (the {labels[0]} run\'s 5 and bonsai\'s 5), SNR in each ("--": masked or not steady):'
              + ('  [w_running / w_static of the static winner\'s trial; 1/sqrt(median nmsq_static) there]'
                 if ('static' in series and 'running' in series) else ''))
        for t0 in times:
            parts = []
            for (label, (ser, rows, t)) in series.items():
                parts.append(f'{label} {fmt(snr_near(ser, t, t0)[0])}')
            extra = ''
            if ('static' in series) and ('running' in series):
                (ss, rows_s, ts) = series['static']
                (snr_s, c, k) = snr_near(ss, ts, t0)
                if c >= 0:
                    rs = by[('static', nm)]
                    rr = by[('running', nm)]
                    (cell, p, n) = weight_element(rs, c, rows_s[c, k], k)
                    ratio = float(rr.weights(0)[c, cell, p, n] / rs.weights(0)[c, cell, p, n])
                    nms = np.asarray(rs.nmsq(0)[:, cell, p, n])
                    nms = float(np.median(nms[steady_cells(rs, 0)[:, cell]]))
                    extra = f'   [{ratio:.3f}; {1 / np.sqrt(nms):.3f}]'
            print(f'      t = {t0:7.2f} s: ' + ', '.join(parts) + f', bonsai {fmt(snr_near(bs, bt, t0)[0])}' + extra)

    print(f'\nPulsar pulses above 7 in tree 0 (DM within {PULSAR_DM_MATCH}, at least P0/2 apart) before bonsai\'s'
          f' startup at the pulsar\'s DM (its first tree-0 trigger there), which only pirate can find:')
    for nm in [x for x in names if x in PULSAR_BEAMS]:
        (bs, _, bt) = pulsar_series_bonsai(olds[nm])
        tb = float(np.min(np.where(np.isfinite(bs), bt, np.inf)))
        parts = []
        for label in labels:
            if (label, nm) in by:
                pp = brightest(*pulsar_series_pirate(by[(label, nm)]), -np.inf, 1000, tmax=tb, thresh=7.0)
                parts.append(f'{label} {len(pp)}' + (f' (brightest {pp[0][0]:.2f})' if pp else ''))
        print(f'  {nm}: bonsai starts at {tb:.1f} s; ' + ', '.join(parts))

    print(f'\nThe strongest live pirate trigger in {EVENT_WINDOW[0]:g}-{EVENT_WINDOW[1]:g} s (any tree), beside'
          f' bonsai\'s global maximum:')
    for nm in names:
        b = olds[nm].manifest['global_max']
        print(f'  {nm}: bonsai global max SNR {b["snr"]:6.2f} DM {b["dm"]:8.2f} t = {b["arrival_time"]:7.2f} s')
        for label in labels:
            if (label, nm) in by:
                (s_, it, dm, t) = window_max_pirate(by[(label, nm)], *EVENT_WINDOW)
                print(f'    {label:22s} SNR {s_:6.2f} tree {it} DM {dm:8.2f} t = {t:7.2f} s')
    return status


# -------------------------------------------------------------------------------------------------
#
# startup


def bonsai_first_weights(old):
    """Per bonsai tree: (DM of each weight entry, the first chunk in which every weight of the
    entry, over spectral indices and profiles, is nonzero, nchunks if never)."""
    ret = []
    for (itree, t) in enumerate(old.trees):
        w = np.asarray(old.weights(itree))                          # (nchunks, nent, nbeta, npf)
        nent = w.shape[1]
        dm = t['MAX_DM'] * (t['weight_dm_stride'] * np.arange(nent) + t['weight_dm_offset']) / t['tree_size']
        ret.append((dm, first_true((w > 0).all(axis=(2, 3)))))
    return ret


def cmd_startup(args):
    groups = group_runs(args.rundirs)
    for (label, runs) in groups:
        if any(r.weights_mode != 'running' for r in runs):
            sys.exit(f'startup: expected running runs, got {label}')
    names = sorted({beam_name(r.rundir) for (_, rs) in groups for r in rs})
    bonsai = {nm: bonsai_first_weights(OldpipeRun(os.path.join(args.oldpipe, nm))) for nm in names} if args.oldpipe else {}
    r0 = groups[0][1][0]
    tc = chunk_seconds(r0)
    T = r0.nchunks * tc

    print(f'The first chunk with an estimate, per tree and DM bin: the chunk from which every Omega of the bin'
          f' (all subbands and profiles) is > 0, so that its rows are no longer masked; median [min, max] over'
          f' beams, in chunks and in seconds from the start (chunk c starts at c * {tc:.3f} s), and as a'
          f' fraction of the {T:.0f} s of data. "pred" is the chunk of the bin\'s first prediction (where its'
          f' sweeps lie inside the run), and "first" the first prediction seen in the runs.'
          + (' Bonsai: for the same DM range, in its fastest tree, the first chunk from which every weight'
             ' entry in the range is nonzero (weights[c] is after chunk c), median over beams.' if bonsai else ''))
    for itree in range(r0.ntrees):
        tree = r0.plan.trees[itree]
        (kw, edges, nt_min, nt_max, c_pred) = estimator_geometry(r0, itree)
        dm_of = lambda d: float(tree.dm_min) + (float(tree.dm_max) - float(tree.dm_min)) * d / kw['ndm']
        print(f'  tree {itree}:')
        hdr = f'    {"DM bin":>17s} {"pred":>5s}'
        for (label, _) in groups:
            hdr += f'  {label + ": first, estimate (s, fraction)":>58s}'
        if bonsai:
            hdr += f'  {"bonsai (s, tree)":>18s}'
        print(hdr)
        per_group = []
        for (label, runs) in groups:
            fp = np.stack([first_true((np.asarray(r.vhat(itree))[..., 1] > 0).any(axis=(2, 3))) for r in runs])
            fe = np.stack([first_true((np.asarray(r.omega(itree)) > 0).all(axis=(2, 3))) for r in runs])
            per_group.append((fp, fe))
        for b in range(len(edges) - 1):
            (lo, hi) = (dm_of(edges[b]), dm_of(edges[b+1]))
            line = f'    {lo:7.1f}-{hi:8.1f} {c_pred[b]:5d}'
            for (fp, fe) in per_group:
                x = fe[:, b]
                fpb = fp[:, b]
                fpt = f'{int(np.median(fpb))}' if (fpb.min() == fpb.max()) else f'{int(fpb.min())}-{int(fpb.max())}'
                line += (f'  {fpt:>6s}, {int(np.median(x)):3d} [{int(x.min()):3d}, {int(x.max()):3d}]'
                         f' ({np.median(x) * tc:6.1f} s [{x.min() * tc:5.1f}, {x.max() * tc:5.1f}], {np.median(x) * tc / T:.3f})')
            if bonsai:
                firsts = []
                for nm in names:
                    best = (np.inf, -1)
                    for (bt, (dm, first)) in enumerate(bonsai[nm]):
                        sel = (dm >= lo) & (dm < hi)
                        if sel.any():
                            best = min(best, (int(first[sel].max()), bt))
                    firsts.append(best)
                med = np.median([f for (f, _) in firsts])
                trees_used = sorted({bt for (_, bt) in firsts})
                line += f'  {med * tc:7.1f} s (t{",".join(str(x) for x in trees_used)})'
            print(line)
    return 0


# -------------------------------------------------------------------------------------------------
#
# cost


def cmd_cost(args):
    print('Wall time of the prelude and of the data per beam and per block; with running weights, the'
          ' estimator\'s host time per block (ChimeRunningWeights.update(), all trees, inside the data\'s time)'
          ' and its setup (building ChimeRunningWeights); the whole run; GPU memory and disk.')
    for (label, runs) in group_runs(args.rundirs):
        print(f'  {label}:')
        print(f'    {"beam":10s} {"prelude s":>9s} {"per block":>9s} {"data s":>7s} {"per block":>9s} {"vs 4.03 s":>9s}'
              f' {"est. ms":>7s} {"setup s":>7s} {"total s":>7s} {"GPU GB":>6s} {"disk GB":>7s}')
        tot = []
        for r in runs:
            m = r.manifest
            (p, q, e) = (m['prelude'], m['data'], m.get('estimator'))
            t_block = m['nt_chunk'] * m['dt_sample']
            print(f'    {beam_name(r.rundir):10s} {p["wall_time"] if p else 0.0:9.2f} {p["seconds_per_block"] if p else 0.0:9.4f}'
                  f' {q["wall_time"]:7.2f} {q["seconds_per_block"]:9.4f} {t_block / q["seconds_per_block"]:8.0f}x'
                  f' {1000 * e["seconds_per_block"] if e else 0.0:7.2f} {e.get("setup_time", 0.0) if e else 0.0:7.2f}'
                  f' {m["wall_time"]:7.2f} {m["gpu_memory_gb"]:6.2f} {m["disk_bytes"] / 1e9:7.3f}')
            tot.append((m['wall_time'], m['disk_bytes']))
        print(f'    total: {sum(x for (x, _) in tot):.1f} s, {sum(y for (_, y) in tot) / 1e9:.2f} GB')
    return 0


# -------------------------------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    s = sub.add_parser('noise')
    s.add_argument('rundir')
    s.add_argument('--outdir', required=True)
    s.add_argument('--weights', choices=['static', 'running'], default='static')
    s.add_argument('--seed', type=int, default=1)
    s.add_argument('--gpu', type=int, default=0)

    s = sub.add_parser('modes')
    s.add_argument('rundirs', nargs='+')
    s.add_argument('--static', required=True)

    s = sub.add_parser('prelude')
    s.add_argument('rundirs', nargs='+')
    s.add_argument('--oldpipe', default=None)
    s = sub.add_parser('norm')
    s.add_argument('rundirs', nargs='+')
    s.add_argument('--full', action='store_true', help='also the 10th and 90th percentiles')

    s = sub.add_parser('hist')
    s.add_argument('rundirs', nargs='+')
    s.add_argument('--noise', nargs='*', default=[])
    s.add_argument('--oldpipe', default=None)
    s.add_argument('--ntop', type=int, default=8)

    s = sub.add_parser('pulsar')
    s.add_argument('rundirs', nargs='+')
    s.add_argument('--oldpipe', required=True)

    s = sub.add_parser('startup')
    s.add_argument('rundirs', nargs='+')
    s.add_argument('--oldpipe', default=None)

    sub.add_parser('cost').add_argument('rundirs', nargs='+')

    args = p.parse_args()
    return {'noise': cmd_noise, 'modes': cmd_modes, 'prelude': cmd_prelude, 'norm': cmd_norm, 'hist': cmd_hist,
            'pulsar': cmd_pulsar, 'startup': cmd_startup, 'cost': cmd_cost}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
