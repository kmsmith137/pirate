#!/usr/bin/env python3
"""Checks on pirate's offline searches of CHIME data ('pirate_frb cfrb offline_dedisperser'), on
their own, against noise, and against the old pipeline's runs (02-run-oldpipe.py).

    04-check-offline.py noise RUNDIR --outdir DIR [--seed N] [--gpu G]
    04-check-offline.py prelude RUNDIR ... [--oldpipe OLDDIR]
    04-check-offline.py norm RUNDIR ... [--full]
    04-check-offline.py hist RUNDIR ... --noise NOISEDIR ... --oldpipe OLDDIR
    04-check-offline.py pulsar RUNDIR ... --oldpipe OLDDIR
    04-check-offline.py cost RUNDIR ...

Each RUNDIR is one beam's run directory of ChimeOfflineDedisperser (pirate_frb.chimefrb), e.g.
/scratch/pirate_runs/frb_B0458+46_2026-07-08-10-56/nosb/beam_2121. OLDDIR holds the old
pipeline's run directories of the same beams, under the same names (beam_2121, ...). Output is
text, one table per check.

noise   The reference run: Gaussian noise with the run's sigma2 (each channel's variance) goes
        straight into ChimeDedisperser with the run's weights, for the same number of chunks,
        and is written to DIR as a run directory of the same layout (with
        ChimeOfflineRunWriter, the writer of the real runs), minus the front end's files.

prelude The time-reversed prelude on real data, from the manifests: per beam, the prelude blocks
        and the data blocks where the RFI chain's mask differs from the mask saved in the
        files (in the prelude, both reversed), and the number of mask samples. Prelude block j
        is data block nprelude-1-j played backwards, so a decision near a clipper's threshold
        in a data block shows up at its mirror image too. With --oldpipe, also the blocks where
        the OLD chain's mask (the run's rfimask.npy) differs from the saved one, which reads
        every file in full. Then the filler's weight W_f at the junction (the end of the
        prelude), beside W_f at the end of the data.

norm    The variance of the SNR, nmsq, over steady chunks (every row of the weight element's DM
        cell in steady state from the chunk's start), per tree, DM bin (8 equal bins of the
        tree's DMs), profile and subband: its median and its 10th and 90th percentiles over
        chunks and DM cells, together for all the runs given. Also the same divided by the
        fraction expected on noise (see below). For a noise run, also the check of test 3:
        per weight element, the MEAN of nmsq over steady chunks must equal the exact fraction
        mean(var_row) / max(var_row) over the element's rows (var_row from
        compute_detrender_free_varfine() with the run's sigma2), within NSIGMA standard errors.
        The mean, not the median, because the fraction is a mean: nmsq per chunk is a mean of
        squares, whose distribution over chunks is slightly skewed, so its median sits a
        little below its mean. The median is printed beside it.

hist    Trigger statistics: per tree, the rate per hour of steady data of coarse triggers
        (out_max elements) above 6, 7, 8 and 10, in three groups: the runs other than the two
        pulsar beams, the pulsar beams outside |DM - 42.2| < 2, and the noise runs. Then
        bonsai's, from the old pipeline's runs of the same beams: its coarse triggers maximized
        over spectral index, counted from the first nonzero trigger of each coarse DM row on
        (its startup). Everything twice: with all the data, and without 340-390 s, where a
        broadband event dominates. Then the largest events outside the pulsar in each code,
        one per (beam, second), with and without that window.

pulsar  PSR B0458+46 (DM 42.2, P0 = 0.638565 s). Per run: pirate's steady global maximum (tree,
        DM, time, SNR, width), beside bonsai's (its global_max_tracker); the tree-0 coarse
        triggers above 7 within 1.6 of DM 42.2 in each code; for the two pulsar beams, the 5
        brightest pulses at the pulsar's DM in each code after bonsai's tree-0 startup (121 s),
        and how many are the same pulse (within 0.1 s); whether each run's file list is the old
        run's; and the strongest trigger in 345-357 s (a broadband event seen by bonsai in
        several beams). If the pulsar is not the global maximum of a pulsar beam, where the maximum is,
        and the rank of the pulsar's best trigger.

cost    Wall time of the prelude and of the data per beam and per block, against the 4.03 s
        that a block lasts; GPU memory and disk.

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

# The broadband event that stage 6 found in several beams' bonsai runs, in seconds after the
# first sample.
EVENT_WINDOW = (345.0, 357.0)

# The time range that 'hist' also leaves out: the broadband event above, which in pirate's runs
# lasts longer. MEASURED on the nosb runs of B0458+46: of the 93935 steady tree-0 triggers above
# 8 in the 10 beams without the pulsar (and the pulsar beams away from its DM), 93414 are in
# 340-390 s, most of them in 3 beams.
EVENT_EXCLUDE = (340.0, 390.0)

# Bonsai's tree-0 startup on beam 2121 (the stage 6 run): its first triggers in the highest DM
# bin of tree 0, after which both codes' pulses are compared.
BONSAI_TREE0_STARTUP = 121.0


def beam_name(rundir):
    return os.path.basename(os.path.abspath(rundir.rstrip('/')))


def relative_time(run, t):
    return np.asarray(t) - run.t0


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


def expected_fraction(run):
    """Per tree, (ndm_wt, P, N): the mean of nmsq on noise with the run's sigma2, i.e. the mean
    over each weight element's rows of var_row / max(var_row) (test_chime_static_weights.py)."""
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
    from pirate_frb.chimefrb.ChimeDedisperser import ChimeDedisperser, static_weights
    from pirate_frb.chimefrb.ChimeOfflineDedisperser import ChimeOfflineRunWriter

    t_start = time.time()
    run = ChimeOfflineRun(args.rundir)
    outdir = os.path.abspath(args.outdir)
    if os.path.exists(outdir) and os.listdir(outdir):
        sys.exit(f'{outdir} exists and is not empty')
    os.makedirs(outdir, exist_ok=True)

    sigma2 = np.asarray(run.sigma2(), dtype=np.float64)
    weights = static_weights(run.config, sigma2)
    for (itree, wt) in enumerate(weights):
        if not np.array_equal(wt[0, :, 0], run.weights(itree)[0]):
            sys.exit(f'{args.rundir}: static_weights() of its sigma2 differs from its weights in tree {itree}')

    with cp.cuda.Device(args.gpu), cp.cuda.Stream(non_blocking=True):
        cd = ChimeDedisperser(run.config)
        cd.allocate()
        for (itree, wt) in enumerate(weights):
            cd.set_weights(itree, wt)
        writer = ChimeOfflineRunWriter(outdir, cd, run.nchunks)
        crng = cp.random.RandomState(args.seed)
        rms = cp.asarray(np.sqrt(sigma2), dtype=cp.float32)[None, :, None]
        for c in range(run.nchunks):
            cd.process_chunk(crng.standard_normal((1, cd.nfreq, cd.nt_in), dtype=cp.float32) * rms)
            writer.write_chunk(c, cd, weights)
        nbytes = writer.close()

    np.save(os.path.join(outdir, 'sigma2.npy'), sigma2)
    m = dict(run.manifest)
    m['mode'] = 'noise'
    m['noise'] = {'source_run': run.rundir, 'seed': args.seed,
                  'what': 'Gaussian noise with variance sigma2 per channel, straight into ChimeDedisperser'
                          ' with the source run\'s weights; no front end'}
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


def cmd_norm(args):
    runs = [ChimeOfflineRun(d) for d in args.rundirs]
    ntrees = runs[0].ntrees
    nbins = 8
    status = 0

    # Per tree: values per (DM bin, profile, subband), over runs, steady chunks and the bin's
    # cells; and the same divided by the expected fraction.
    for itree in range(ntrees):
        tree = runs[0].plan.trees[itree]
        (ndm_wt, P, N) = runs[0].weights(itree).shape[1:]
        vals = [[[[] for _ in range(N)] for _ in range(P)] for _ in range(nbins)]
        ratios = [[[[] for _ in range(N)] for _ in range(P)] for _ in range(nbins)]
        noise_lines = []

        for run in runs:
            exp = expected_fraction(run)[itree]                       # (ndm_wt, P, N)
            nm = np.asarray(run.nmsq(itree), dtype=np.float64)        # (nchunks, ndm_wt, P, N)
            st = steady_cells(run, itree)                             # (nchunks, ndm_wt)
            for b in range(nbins):
                cells = slice(b * ndm_wt // nbins, (b + 1) * ndm_wt // nbins)
                for p in range(P):
                    for n in range(N):
                        x = nm[:, cells, p, n][st[:, cells]]
                        e = np.broadcast_to(exp[None, cells, p, n], st[:, cells].shape)[st[:, cells]]
                        vals[b][p][n].append(x)
                        ratios[b][p][n].append(np.divide(x, e, out=np.full_like(x, np.nan), where=(e > 0)))

            if run.manifest.get('mode') == 'noise':
                # Test 3: per weight element, the mean over steady chunks against the exact fraction.
                nst = st.sum(axis=0)                                  # (ndm_wt,)
                ok = nst >= 2
                w = st[:, :, None, None]
                mean = np.where(w, nm, 0).sum(axis=0) / np.maximum(nst, 1)[:, None, None]
                var = (np.where(w, (nm - mean[None])**2, 0).sum(axis=0) / np.maximum(nst - 1, 1)[:, None, None])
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

        dm_lo = float(tree.dm_min)
        ddm = (float(tree.dm_max) - dm_lo) / nbins
        print(f'tree {itree} (DM {tree.dm_min:.1f} to {tree.dm_max:.1f}, {P} profiles, {N} subband(s)), {len(runs)} run(s):')
        for line in noise_lines:
            print(line)

        for n in range(N):
            for (what, arr) in (('nmsq', vals), ('nmsq / expected on noise', ratios)):
                print(f'  subband {n}, {what}: median [10th, 90th percentile] over steady chunks and cells, per DM bin (rows) and profile (columns)')
                for b in range(nbins):
                    cells = []
                    for p in range(P):
                        x = np.concatenate(arr[b][p][n])
                        x = x[np.isfinite(x)]
                        if x.size == 0:
                            cells.append('      --         ')
                        elif args.full:
                            cells.append(f'{np.median(x):.3f} [{np.percentile(x, 10):.3f},{np.percentile(x, 90):.3f}]')
                        else:
                            cells.append(f'{np.median(x):.3f}')
                    print(f'    DM {dm_lo + b * ddm:7.1f}-{dm_lo + (b + 1) * ddm:7.1f}: ' + ' '.join(cells))

    if any(r.manifest.get('mode') == 'noise' for r in runs):
        print('Noise runs: ' + ('every element within tolerance' if status == 0 else 'SOME ELEMENTS BEYOND TOLERANCE'))
    return status


# -------------------------------------------------------------------------------------------------
#
# hist


def pirate_counts(run, exclude_pulsar, exclude_window=None):
    """Per tree: (counts above each threshold, hours of steady data), over steady elements, minus
    the rows within PULSAR_DM_EXCLUDE of the pulsar if 'exclude_pulsar', and minus the times in
    'exclude_window' (t0, t1) if given."""
    ret = []
    for itree in range(run.ntrees):
        tree = run.plan.trees[itree]
        (ndm_out, nt_out) = (int(tree.ndm_out), int(tree.nt_out))
        a = np.asarray(run.out_max(itree))
        keep = run.steady(itree)
        if exclude_pulsar:
            rows = np.abs(run.trigger_dm(itree, np.arange(ndm_out)) - PULSAR_DM) >= PULSAR_DM_EXCLUDE
            keep = keep & rows[None, :, None]
        if exclude_window is not None:
            (C, T) = np.meshgrid(np.arange(run.nchunks), np.arange(nt_out), indexing='ij')
            t = relative_time(run, run.trigger_time(itree, C, T))
            keep = keep & ~((t >= exclude_window[0]) & (t <= exclude_window[1]))[:, None, :]
        x = a[keep]
        dt_out = run.nt_chunk / nt_out * run.dt_sample
        hours = keep.sum() / ndm_out * dt_out / 3600.0
        ret.append((np.array([np.count_nonzero(x > t) for t in THRESHOLDS]), hours))
    return ret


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


def bonsai_counts(old, exclude_pulsar, exclude_window=None):
    ret = []
    for itree in range(old.ntrees):
        (t, started) = bonsai_triggers(old, itree)
        keep = started
        ndm = t.shape[1]
        if exclude_pulsar:
            rows = np.abs(old.trigger_dm(itree, np.arange(ndm)) - PULSAR_DM) >= PULSAR_DM_EXCLUDE
            keep = keep & rows[None, :, None]
        if exclude_window is not None:
            (C, K) = np.meshgrid(np.arange(t.shape[0]), np.arange(t.shape[2]), indexing='ij')
            tt = old.trigger_time(itree, C, K) - old.t0
            keep = keep & ~((tt >= exclude_window[0]) & (tt <= exclude_window[1]))[:, None, :]
        x = t[keep]
        hours = keep.sum() / ndm * old.trees[itree]['COARSE_TRIGGER_DT'] / 3600.0
        ret.append((np.array([np.count_nonzero(x > th) for th in THRESHOLDS]), hours))
    return ret


def print_rates(label, per_run):
    ntrees = len(per_run[0])
    for itree in range(ntrees):
        c = sum(r[itree][0] for r in per_run)
        h = sum(r[itree][1] for r in per_run)
        rates = '  '.join(f'{x / h:9.1f}' if h > 0 else '      nan' for x in c)
        print(f'  {label:28s} tree {itree}: {h:6.3f} h   ' + rates + '   counts ' + ' '.join(str(int(x)) for x in c))


def _time_maxima(a, dms, times, thresh):
    """For a (nchunks, ndm, nt) array of triggers (-inf where left out): the time cells whose
    largest trigger over DM is above 'thresh', as (snr, dm, t) tuples. 'dms' is (ndm,), 'times'
    (nchunks, nt)."""
    best = a.argmax(axis=1)                                   # (nchunks, nt)
    m = np.take_along_axis(a, best[:, None, :], axis=1)[:, 0, :]
    sel = m > thresh
    return list(zip(m[sel].tolist(), dms[best[sel]].tolist(), times[sel].tolist()))


def top_triggers_pirate(run, exclude_pulsar, thresh):
    """(snr, tree, dm, t) for every time cell of every tree whose largest steady trigger is above
    'thresh' (outside the pulsar if 'exclude_pulsar')."""
    out = []
    for itree in range(run.ntrees):
        a = np.where(run.steady(itree), np.asarray(run.out_max(itree)), -np.inf)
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
    runs = [ChimeOfflineRun(d) for d in args.rundirs]
    noise = [ChimeOfflineRun(d) for d in (args.noise or [])]
    names = [beam_name(r.rundir) for r in runs]
    olds = [OldpipeRun(os.path.join(args.oldpipe, nm)) for nm in names] if args.oldpipe else []

    other = [r for (r, nm) in zip(runs, names) if nm not in PULSAR_BEAMS]
    psr = [r for (r, nm) in zip(runs, names) if nm in PULSAR_BEAMS]
    o_other = [o for (o, nm) in zip(olds, names) if nm not in PULSAR_BEAMS]
    o_psr = [o for (o, nm) in zip(olds, names) if nm in PULSAR_BEAMS]

    for window in (None, EVENT_EXCLUDE):
        print(f'Coarse triggers per hour of steady data, above {", ".join(f"{t:g}" for t in THRESHOLDS)}'
              f' (pulsar beams outside |DM - {PULSAR_DM}| < {PULSAR_DM_EXCLUDE:g})'
              + (f', outside {window[0]:g}-{window[1]:g} s:' if window else ':'))
        print(f'  {"":28s}         {"hours":>7s}   ' + '  '.join(f'{f">"+format(t, "g"):>9s}' for t in THRESHOLDS))
        if other:
            print_rates(f'pirate, {len(other)} other beams', [pirate_counts(r, False, window) for r in other])
        if psr:
            print_rates(f'pirate, {len(psr)} pulsar beams', [pirate_counts(r, True, window) for r in psr])
        if noise:
            print_rates(f'pirate, {len(noise)} noise run(s)', [pirate_counts(r, False, window) for r in noise])
        if o_other:
            print_rates(f'bonsai, {len(o_other)} other beams', [bonsai_counts(o, False, window) for o in o_other])
        if o_psr:
            print_rates(f'bonsai, {len(o_psr)} pulsar beams', [bonsai_counts(o, True, window) for o in o_psr])
        print()

    for (code, getter, objs) in (('pirate', top_triggers_pirate, runs), ('bonsai', top_triggers_bonsai, olds)):
        if not objs:
            continue
        rows = []
        for (o, nm) in zip(objs, names):
            rows += [(snr, nm, it, dm, t) for (snr, it, dm, t) in getter(o, nm in PULSAR_BEAMS, 6.0)]
        for window in (None, EVENT_EXCLUDE):
            print(f'The {args.ntop} largest {code} events outside the pulsar'
                  + (f' and outside {window[0]:g}-{window[1]:g} s' if window else '')
                  + ', over all runs: the largest trigger in each (beam, second) (SNR, beam, tree, DM, time):')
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
            print()
    return 0


# -------------------------------------------------------------------------------------------------
#
# pulsar


def pulses_pirate(run, tmin, n):
    """The n brightest pulses at the pulsar's DM in tree 0 (rows within PULSAR_DM_MATCH), after
    tmin, at least half a period apart: (snr, fine time, dm) from the winning trial's token."""
    a = np.asarray(run.out_max(0))
    rows = np.flatnonzero(np.abs(run.trigger_dm(0, np.arange(a.shape[1])) - PULSAR_DM) <= PULSAR_DM_MATCH)
    a = np.where(run.steady(0)[:, rows, :], a[:, rows, :], -np.inf)
    best_row = a.argmax(axis=1)                                     # (nchunks, nt_out)
    series = a.max(axis=1)
    (C, T) = np.meshgrid(np.arange(series.shape[0]), np.arange(series.shape[1]), indexing='ij')
    t = relative_time(run, run.trigger_time(0, C, T))
    series = np.where(t >= tmin, series, -np.inf)
    out = []
    for _ in range(n):
        j = int(np.argmax(series))
        (c, k) = np.unravel_index(j, series.shape)
        if not np.isfinite(series[c, k]):
            break
        d = run.decode(0, c, rows[best_row[c, k]], k)
        out.append((float(series[c, k]), float(d['time'] - run.t0), float(d['dm'])))
        series[np.abs(t - t[c, k]) < PULSAR_P0 / 2] = -np.inf
    return out


def pulses_bonsai(old, tmin, n):
    (tr, started) = bonsai_triggers(old, 0)
    rows = np.flatnonzero(np.abs(old.trigger_dm(0, np.arange(tr.shape[1])) - PULSAR_DM) <= PULSAR_DM_MATCH)
    a = np.where(started[:, rows, :], tr[:, rows, :], -np.inf)
    best_row = a.argmax(axis=1)
    series = a.max(axis=1)
    (C, K) = np.meshgrid(np.arange(series.shape[0]), np.arange(series.shape[1]), indexing='ij')
    t = old.trigger_time(0, C, K) - old.t0
    series = np.where(t >= tmin, series, -np.inf)
    out = []
    for _ in range(n):
        j = int(np.argmax(series))
        (c, k) = np.unravel_index(j, series.shape)
        if not np.isfinite(series[c, k]):
            break
        out.append((float(series[c, k]), float(t[c, k]), float(old.trigger_dm(0, rows[best_row[c, k]]))))
        series[np.abs(t - t[c, k]) < PULSAR_P0 / 2] = -np.inf
    return out


def count_near_pulsar_pirate(run, thresh=7.0):
    """Tree-0 steady triggers above 'thresh' within PULSAR_DM_MATCH of the pulsar's DM: (all of
    them, those outside the broadband event at EVENT_WINDOW)."""
    a = np.asarray(run.out_max(0))
    rows = np.abs(run.trigger_dm(0, np.arange(a.shape[1])) - PULSAR_DM) <= PULSAR_DM_MATCH
    (C, T) = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[2]), indexing='ij')
    t = relative_time(run, run.trigger_time(0, C, T))
    sel = (a > thresh) & run.steady(0) & rows[None, :, None]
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
        a = np.where(run.steady(itree), np.asarray(run.out_max(itree)), -np.inf)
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
    runs = [ChimeOfflineRun(d) for d in args.rundirs]
    names = [beam_name(r.rundir) for r in runs]
    olds = [OldpipeRun(os.path.join(args.oldpipe, nm)) for nm in names]
    status = 0

    print('File lists:')
    for (r, o, nm) in zip(runs, olds, names):
        with open(os.path.join(r.rundir, 'files.txt')) as f:
            a = f.read().split()
        with open(os.path.join(o.rundir, 'files.txt')) as f:
            b = f.read().split()
        same = (a == b)
        status = max(status, 0 if same else 2)
        print(f'  {nm}: {len(a)} files, {"the same as" if same else "DIFFERENT FROM"} the old run\'s ({o.rundir})')

    print(f'\nGlobal maxima (pirate: steady triggers; bonsai: global_max_tracker). Pulsar DM {PULSAR_DM}:')
    for (r, o, nm) in zip(runs, olds, names):
        g = r.global_max()
        b = o.manifest['global_max']
        ok = abs(g['dm'] - PULSAR_DM) <= PULSAR_DM_MATCH
        print(f'  {nm}: pirate SNR {g["snr"]:6.2f} tree {g["tree"]} DM {g["dm"]:8.2f} t = {g["time"] - r.t0:7.2f} s'
              f' width {1000 * g["width"]:5.1f} ms{"  <- pulsar" if ok else ""};'
              f'   bonsai SNR {b["snr"]:6.2f} DM {b["dm"]:8.2f} t = {b["arrival_time"]:7.2f} s'
              f'{"  <- pulsar" if abs(b["dm"] - PULSAR_DM) <= PULSAR_DM_MATCH else ""}')
        if (nm in PULSAR_BEAMS) and not ok:
            # The stop rule: characterize the maximum, and rank the pulsar's best trigger.
            psr = pulses_pirate(r, -np.inf, 1)
            snr_p = psr[0][0] if psr else -np.inf
            nabove = sum(int(np.count_nonzero(np.where(r.steady(i), np.asarray(r.out_max(i)), -np.inf) > snr_p))
                         for i in range(r.ntrees))
            print(f'      THE PULSAR IS NOT THE GLOBAL MAXIMUM: its best steady tree-0 trigger is SNR {snr_p:.2f}'
                  f' (t = {psr[0][1] if psr else float("nan"):.2f} s), and {nabove} steady triggers over all trees'
                  f' are larger (rank {nabove + 1})')

    print(f'\nTree-0 coarse triggers above 7 within {PULSAR_DM_MATCH} of DM {PULSAR_DM} (pirate: steady; bonsai: after'
          f' startup), all of them, and those outside {EVENT_WINDOW[0]:g}-{EVENT_WINDOW[1]:g} s:')
    for (r, o, nm) in zip(runs, olds, names):
        (p, b) = (count_near_pulsar_pirate(r), count_near_pulsar_bonsai(o))
        print(f'  {nm}: pirate {p[0]:4d} ({p[1]:4d})   bonsai {b[0]:4d} ({b[1]:4d})')

    print(f'\nThe 5 brightest pulses at the pulsar\'s DM after t = {BONSAI_TREE0_STARTUP:g} s (tree 0, DM within'
          f' {PULSAR_DM_MATCH}, at least P0/2 apart); "same" means within 0.1 s of one of the other code\'s 5:')
    for (r, o, nm) in zip(runs, olds, names):
        if nm not in PULSAR_BEAMS:
            continue
        pp = pulses_pirate(r, BONSAI_TREE0_STARTUP, 5)
        pb = pulses_bonsai(o, BONSAI_TREE0_STARTUP, 5)
        nsame = sum(1 for (_, t, _) in pp if any(abs(t - tb) <= 0.1 for (_, tb, _) in pb))
        print(f'  {nm}: {nsame} of 5 the same pulse')
        print('    pirate: ' + ', '.join(f'{s:.2f} at {t:.2f} s (DM {dm:.1f})' for (s, t, dm) in pp))
        print('    bonsai: ' + ', '.join(f'{s:.2f} at {t:.2f} s (DM {dm:.1f})' for (s, t, dm) in pb))

    print(f'\nThe strongest steady pirate trigger in {EVENT_WINDOW[0]:g}-{EVENT_WINDOW[1]:g} s (any tree), beside'
          f' bonsai\'s global maximum:')
    for (r, o, nm) in zip(runs, olds, names):
        (s, it, dm, t) = window_max_pirate(r, *EVENT_WINDOW)
        b = o.manifest['global_max']
        print(f'  {nm}: pirate SNR {s:6.2f} tree {it} DM {dm:8.2f} t = {t:7.2f} s;'
              f'   bonsai global max SNR {b["snr"]:6.2f} DM {b["dm"]:8.2f} t = {b["arrival_time"]:7.2f} s')
    return status


# -------------------------------------------------------------------------------------------------
#
# cost


def cmd_cost(args):
    print(f'  {"beam":10s} {"prelude s":>9s} {"per block":>9s} {"data s":>7s} {"per block":>9s} {"vs 4.03 s":>9s}'
          f' {"total s":>7s} {"GPU GB":>6s} {"disk GB":>7s}')
    for d in args.rundirs:
        m = ChimeOfflineRun(d).manifest
        (p, q) = (m['prelude'], m['data'])
        t_block = m['nt_chunk'] * m['dt_sample']
        print(f'  {beam_name(d):10s} {p["wall_time"]:9.2f} {p["seconds_per_block"]:9.4f} {q["wall_time"]:7.2f}'
              f' {q["seconds_per_block"]:9.4f} {t_block / q["seconds_per_block"]:8.0f}x {m["wall_time"]:7.2f}'
              f' {m["gpu_memory_gb"]:6.2f} {m["disk_bytes"] / 1e9:7.3f}')
    return 0


# -------------------------------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    s = sub.add_parser('noise')
    s.add_argument('rundir')
    s.add_argument('--outdir', required=True)
    s.add_argument('--seed', type=int, default=1)
    s.add_argument('--gpu', type=int, default=0)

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

    sub.add_parser('cost').add_argument('rundirs', nargs='+')

    args = p.parse_args()
    return {'noise': cmd_noise, 'prelude': cmd_prelude, 'norm': cmd_norm, 'hist': cmd_hist,
            'pulsar': cmd_pulsar, 'cost': cmd_cost}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
