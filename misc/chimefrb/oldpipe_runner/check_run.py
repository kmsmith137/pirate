#!/usr/bin/env python3
"""Checks on run directories of misc/chimefrb/02-run-oldpipe.py (the old CHIME search, run offline).

    check_run.py frontend RUNDIR          # a run with --dump-chunks: the data and time reference
    check_run.py startup RUNDIR [--tex]   # when bonsai's weights and triggers first become nonzero
    check_run.py pulsar RUNDIR ...        # each run's global maximum, against the pulsar's DM
    check_run.py spread RUNDIR RUNDIR     # two runs of the same beam: how much they differ

frontend: the chunks written with --dump-chunks, before the RFI chain, must equal pirate's
decoding of the same files (AssembledChunk) times the prescale; at bonsai's input, every sample
under a cell of the mask saved in the files must have weight 0; and the trigger files and
parameters must have the shapes and values bonsai gives (bonsai-show-config on the .hdf5).

startup: for each tree and each of bonsai's DM bins, when the trigger weights in the bin first
become nonzero (the earliest and latest over spectral index and profile), and the arrival time
of the first nonzero coarse trigger in the bin. With --tex, the trigger times are compared with
the simulation in notes/chimefrb.tex (section "Startup"), for a run on noise. Bin 0 always shows
bin 1's times: bonsai sets a weight only where both of the bins it interpolates between are
nonzero, and every DM below the centre of bin 1 interpolates between bins 0 and 1
(fine_grained_trigger_state::_rv_update_wt()).

pulsar: passes if some run's global maximum is within 1.6 (two of tree 0's coarse DM cells) of
the DM of PSR B0458+46.

spread: the old code fills masked samples with random numbers from an unseeded generator, so
two runs on the same data differ. Measured after both runs have started up. The mask filler's
own state depends only on the unmasked data, so it should be identical.

Needs a built oldpipe only for 'frontend' (bonsai-show-config). These checks are not part of
pirate's test suite.
"""

import argparse
import os
import re
import subprocess
import sys

import numpy as np

# With PYTHONSAFEPATH set (as in pirate's venv), a script's own directory is not on sys.path.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from read_run import OldpipeRun

OLDPIPE = os.path.join(os.path.dirname(HERE), 'oldpipe')

# PSR B0458+46 (J0502+4654): ATNF pulsar catalogue, version 2.6.1 (no uncertainty listed).
PULSAR_DM = 42.2

# notes/chimefrb.tex, section "Startup": in a simulation on ideal input, the first nonzero
# triggers of each tree appear after (lowest DM bin, highest DM bin) seconds.
TEX_STARTUP = [(84, 124), (167, 248), (334, 431), (407, 503), (407, 503)]


# -------------------------------------------------------------------------------------------------


def check_frontend(run):
    """The 'frontend' checks. Returns the number of failed checks."""

    from pirate_frb.chimefrb import AssembledChunk

    nfail = 0
    m = run.manifest
    prescale = np.float32(m['inputs']['prescale'])
    with open(os.path.join(run.rundir, 'files.txt')) as f:
        files = f.read().split()

    nt_file = run.nt_chunk // 4
    for k in m.get('dump_chunks', []):
        raw = run.dump('raw', k)
        inp = run.dump('input', k)
        (nsame, nmasked_nonzero, nfurther, nfurther_dec, ntot) = (0, 0, 0, 0, 0)

        for i in range(4):
            c = AssembledChunk.from_msgpack(files[4*k + i])
            s = slice(nt_file * i, nt_file * (i+1))

            # Raw data: ch_frb_io's decoding (via the old file stream), times the prescale.
            intensity = c.decode_intensity(apply_rfimask=False) * prescale
            weights = c.decode_weights(apply_rfimask=False)
            nsame += np.count_nonzero(raw[0][:, s] == intensity) + np.count_nonzero(raw[1][:, s] == weights)

            # Bonsai's input: the saved mask is at 1K, highest frequency first like the data.
            good = np.unpackbits(np.asarray(c.rfi_mask), axis=1, bitorder='little').astype(bool)
            good = np.repeat(good, c.nfreq // c.nrfifreq, axis=0)
            w = np.asarray(inp[1][:, s])
            nmasked_nonzero += np.count_nonzero(~good & (w != 0))
            nfurther += np.count_nonzero(good & (w == 0))
            nfurther_dec += np.count_nonzero(good & (w == 0) & (weights == 0))
            ntot += w.size

        ok = (nsame == 2 * ntot)
        nfail += (not ok)
        print(f'  {"ok  " if ok else "FAIL"} chunk {k}: raw intensity and weights equal pirate\'s decoding'
              f' times {prescale:g} in {nsame} of {2*ntot} samples (exact equality expected:'
              f' both decode with one float32 multiply-add, then multiply by the prescale)')

        ok = (nmasked_nonzero == 0)
        nfail += (not ok)
        print(f'  {"ok  " if ok else "FAIL"} chunk {k}: {nmasked_nonzero} samples under the saved mask have'
              f' nonzero weight at bonsai\'s input (0 expected); further zeros: {nfurther / ntot:.2e}'
              f' of all samples, of which {nfurther_dec / ntot:.2e} from the decoder')

    # Trigger files: one array per chunk per tree.
    for (itree, t) in enumerate(run.trees):
        tm = run.triggers(itree)
        want = (run.nchunks, t['ndm_coarse'], t['nsm'], t['nbeta'], t['nt_coarse_per_chunk'])
        ok = (tm.shape == want)
        nfail += (not ok)
        print(f'  {"ok  " if ok else "FAIL"} tree {itree}: triggers {tm.shape}, i.e. {tm.shape[0] * tm.shape[-1]}'
              f' coarse times = nchunks * nt_coarse_per_chunk')

    # The manifest's per-tree parameters against bonsai's own report on the .hdf5. bonsai-show-config
    # prints 6 significant digits, hence the tolerance.
    hdf5 = m['inputs']['bonsai_hdf5']['path']
    out = subprocess.run([os.path.join(OLDPIPE, 'prefix', 'bin', 'bonsai-show-config'), hdf5],
                         capture_output=True, text=True, check=True).stdout
    shown = {}
    for line in out.splitlines():
        mm = re.match(r'(\w+) = \[ ([-+.0-9e ]*) \]$', line)   # numeric per-tree parameters
        if mm:
            shown[mm.group(1)] = [float(x) for x in mm.group(2).split()]

    keys = [('COARSE_TRIGGER_DT', 'coarse_trigger_dt'), ('COARSE_TRIGGER_DM', 'coarse_trigger_dm'),
            ('MAX_DM', 'max_dm'), ('trigger_lag_dt', 'trigger_lag_dt'), ('nt_coarse_per_chunk', 'nt_coarse_per_chunk'),
            ('ndm_coarse', 'ndm_coarse'), ('npf', 'npf'), ('nbeta', 'nbeta'), ('nbits', 'nbits')]
    for (mkey, skey) in keys:
        got = np.array([t[mkey] for t in run.trees], dtype=float)
        ok = np.allclose(got, shown[skey], rtol=1.0e-5, atol=0)
        nfail += (not ok)
        print(f'  {"ok  " if ok else "FAIL"} {mkey} = [{", ".join(f"{x:.7g}" for x in got)}],'
              f' bonsai-show-config [{", ".join(f"{x:g}" for x in shown[skey])}]')

    return nfail


# -------------------------------------------------------------------------------------------------


def dm_bins(tree):
    """Bonsai's DM bins for the running variance estimate: make_delim(nclip, tree_size, nbins)."""
    (nclip, ndm, nb) = (tree['variance_est_nclip'], tree['tree_size'], tree['variance_ndm_bins'])
    return [nclip + (b * (ndm - nclip)) // nb for b in range(nb + 1)]


def first_true(a):
    """Index of the first True in a 1-d boolean array, or -1 if none."""
    a = np.asarray(a)
    return int(np.argmax(a)) if a.any() else -1


def startup_times(run, itree):
    """Per DM bin of one tree, (cw_first, cw_last, t_trig, c_trig).

    For each (beta, profile), take the first chunk after which its weight is nonzero somewhere in
    the bin: cw_first and cw_last are the earliest and latest of these (cw_first is -1 if none
    ever is, cw_last if some never is).
    t_trig is the arrival time, after the run's first sample, of the first nonzero coarse trigger
    whose DM cell lies inside the bin, and c_trig its chunk (None and -1 if never).
    """

    t = run.trees[itree]
    delim = dm_bins(t)
    nb = len(delim) - 1

    w = np.asarray(run.weights(itree))
    dm_w = np.arange(w.shape[1]) * t['weight_dm_stride'] + t['weight_dm_offset']

    # Coarse trigger cell i covers fine DMs [i*cg, (i+1)*cg).
    cg = t['dm_coarse_graining_factor']
    lo = np.arange(t['ndm_coarse']) * cg
    tm = run.triggers(itree)
    nz_t = np.stack([np.any(tm[c] != 0, axis=(1, 2)) for c in range(run.nchunks)])  # (nchunks, ndm_coarse, ntc)

    ret = []
    for b in range(nb):
        nz_w = np.any(w[:, (dm_w >= delim[b]) & (dm_w < delim[b+1])] != 0, axis=1)   # (nchunks, nbeta, npf)
        cw = [first_true(nz_w[:, i, j]) for i in range(nz_w.shape[1]) for j in range(nz_w.shape[2])]
        cw_first = min((c for c in cw if c >= 0), default=-1)
        cw_last = max(cw) if min(cw) >= 0 else -1

        cells = (lo >= delim[b]) & (lo + cg <= delim[b+1])
        i = first_true(nz_t[:, cells, :].any(axis=1).reshape(-1))
        if i < 0:
            ret.append((cw_first, cw_last, None, -1))
            continue
        (c, j) = divmod(i, t['nt_coarse_per_chunk'])
        ret.append((cw_first, cw_last, float(run.trigger_time(itree, c, j) - run.t0), c))
    return ret


def iteration_seconds(run, itree):
    t = run.trees[itree]
    return t['nt_tree'] * t['nds'] / t['nups'] * run.dt_sample


def check_startup(run, tex):
    """The 'startup' table, compared with the tex note if 'tex'. Returns the number of failed checks."""

    nfail = 0
    tc = run.nt_chunk * run.dt_sample
    print(f'  Weights: for each (beta, profile), the first chunk c after which its weight is nonzero somewhere in'
          f' the bin, as the time (c+1) * {tc:.3f} s at the end of the chunk; earliest and latest over (beta, profile).')
    print(f'  Triggers: arrival time of the first nonzero coarse trigger in the bin, seconds after the run\'s start.')

    for itree in range(run.ntrees):
        it_s = iteration_seconds(run, itree)
        res = startup_times(run, itree)
        hdr = f'  tree {itree} (one iteration = {it_s:.3f} s)'
        if tex:
            (lo, hi) = TEX_STARTUP[itree]
            hdr += f', tex: {lo} s (lowest DM bin) to {hi} s (highest)'
        print(hdr)

        nb = len(res)
        for (b, (cw_first, cw_last, t_trig, c_trig)) in enumerate(res):
            sw = ' never' if (cw_first < 0) else f'{(cw_first + 1) * tc:6.1f}'
            sw += ' -  never  ' if (cw_last < 0) else f' - {(cw_last + 1) * tc:6.1f} s'
            st = f'{t_trig:7.1f} s (chunk {c_trig:3d})' if t_trig is not None else '      never        '
            line = f'    DM bin {b}: weights {sw}   triggers {st}'

            if tex:
                # Bins 0 and nb-1 against the tex note's endpoints; the others must lie between.
                (lo, hi) = TEX_STARTUP[itree]
                if t_trig is None:
                    ok = False
                elif b == 0:
                    ok = abs(t_trig - lo) <= it_s
                elif b == nb - 1:
                    ok = abs(t_trig - hi) <= it_s
                else:
                    ok = (lo - it_s <= t_trig <= hi + it_s)
                nfail += (not ok)
                want = f'{lo} s' if (b == 0) else (f'{hi} s' if (b == nb - 1) else f'{lo}-{hi} s')
                line += f'   tex {want:>9}   {"ok" if ok else "FAIL"}'

            print(line)

    return nfail


# -------------------------------------------------------------------------------------------------


def check_pulsar(runs):
    """The 'pulsar' check. Returns the number of failed checks (0 or 1)."""

    print(f'  Global maximum of each run (bonsai::global_max_tracker); pulsar DM {PULSAR_DM}')
    npass = 0
    for run in runs:
        g = run.manifest['global_max']
        ok = abs(g['dm'] - PULSAR_DM) <= 1.6
        npass += ok
        print(f'    {os.path.basename(run.rundir)}: SNR {g["snr"]:6.2f}  DM {g["dm"]:9.2f}'
              f'  arrival time {g["arrival_time"]:8.3f} s after the start{"   <- pulsar" if ok else ""}')

    ok = (npass > 0)
    print(f'  {"ok  " if ok else "FAIL"} {npass} run(s) with the global maximum within 1.6 of DM {PULSAR_DM}')
    return 0 if ok else 1


# -------------------------------------------------------------------------------------------------


def check_spread(ra, rb):
    """The 'spread' measurement. Nothing fails, except that the filler states must agree."""

    if ra.nchunks != rb.nchunks:
        raise RuntimeError('the two runs have different numbers of chunks')

    for (r, name) in ((ra, 'A'), (rb, 'B')):
        g = r.manifest['global_max']
        print(f'  run {name} ({r.rundir}): global max SNR {g["snr"]:.3f} at DM {g["dm"]:.2f}, t = {g["arrival_time"]:.3f} s')

    (fa, fb) = (ra.filler(), rb.filler())
    nfail = 0 if np.array_equal(fa, fb) else 1
    print(f'  {"ok  " if not nfail else "FAIL"} mask filler state (filler.npy) identical in the two runs:'
          f' max |difference| {np.max(np.abs(np.asarray(fa) - np.asarray(fb))):.3g}')

    print('  After startup (from the chunk after the last first-nonzero trigger, in either run):')
    for itree in range(ra.ntrees):
        t = ra.trees[itree]
        c0 = 1 + max(c for r in (ra, rb) for (_, _, _, c) in startup_times(r, itree))
        if c0 >= ra.nchunks:
            print(f'    tree {itree}: never started up')
            continue

        (sdiff, sa, nor, nxor) = (0.0, 0.0, 0, 0)
        (ta, tb) = (ra.triggers(itree), rb.triggers(itree))
        for c in range(c0, ra.nchunks):
            (a, b) = (np.asarray(ta[c], dtype=np.float64), np.asarray(tb[c], dtype=np.float64))
            sdiff += np.sum((a - b)**2)
            sa += np.sum(a**2)
            nor += np.count_nonzero((a > 7) | (b > 7))
            nxor += np.count_nonzero((a > 7) != (b > 7))

        # Weights: the largest relative difference where both are nonzero, and how many
        # (chunk, DM bin) decisions differ, a decision being whether all of the bin's weights are 0.
        (wa, wb) = (np.asarray(ra.weights(itree))[c0:], np.asarray(rb.weights(itree))[c0:])
        both = (wa != 0) & (wb != 0)
        relw = np.max(np.abs(wa - wb)[both] / np.abs(wa)[both]) if both.any() else 0.0
        delim = dm_bins(t)
        dm_w = np.arange(wa.shape[1]) * t['weight_dm_stride'] + t['weight_dm_offset']
        ndiff = 0
        for b in range(len(delim) - 1):
            cells = (dm_w >= delim[b]) & (dm_w < delim[b+1])
            za = np.all(wa[:, cells] == 0, axis=(1, 2, 3))
            zb = np.all(wb[:, cells] == 0, axis=(1, 2, 3))
            ndiff += np.count_nonzero(za != zb)

        print(f'    tree {itree} (chunks {c0}-{ra.nchunks - 1}): rms(A-B)/rms(A) = {np.sqrt(sdiff / sa):.3e};'
              f' above 7 in one run only: {nxor} of {nor} above 7 in either ({nxor / max(nor, 1):.3f});'
              f' weights: max rel diff {relw:.3e}, {ndiff} of {(len(delim) - 1) * wa.shape[0]}'
              f' (chunk, DM bin) zero/nonzero decisions differ')
    return nfail


# -------------------------------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('frontend').add_argument('rundir')
    s = sub.add_parser('startup')
    s.add_argument('rundir')
    s.add_argument('--tex', action='store_true', help='compare with the simulation in notes/chimefrb.tex')
    sub.add_parser('pulsar').add_argument('rundirs', nargs='+')
    s = sub.add_parser('spread')
    s.add_argument('rundir_a')
    s.add_argument('rundir_b')
    args = p.parse_args()

    if args.cmd == 'frontend':
        nfail = check_frontend(OldpipeRun(args.rundir))
    elif args.cmd == 'startup':
        nfail = check_startup(OldpipeRun(args.rundir), args.tex)
    elif args.cmd == 'pulsar':
        nfail = check_pulsar([OldpipeRun(d) for d in args.rundirs])
    else:
        nfail = check_spread(OldpipeRun(args.rundir_a), OldpipeRun(args.rundir_b))

    print(f'  {nfail} check(s) FAILED' if nfail else '  ok')
    return 1 if nfail else 0


if __name__ == '__main__':
    sys.exit(main())
