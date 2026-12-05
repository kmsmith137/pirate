#!/usr/bin/env python3
"""Run the old CHIME real-time FRB search offline: on saved data, or on Gaussian noise.

    misc/chimefrb/02-run-oldpipe.py <acqdir> [<acqdir> ...] --outdir DIR [-j 4]
            [--rfi-json JSON] [--bonsai-config TXT] [--prescale 1e-4]
            [--max-chunks N] [--dump-chunks K1,K2,...]

    misc/chimefrb/02-run-oldpipe.py --noise SECONDS --outdir DIR

Each <acqdir> is one beam's directory of chunk_NNNNNNNN.msg files written by the CHIME L1
server, e.g. /scratch/tweiss_rfi/frb_B0458+46_2026-07-08-10-56/beam_0121. Each is run the way
the L1 server ran one beam: the files are decoded, multiplied by --prescale, cleaned by the
RFI chain in --rfi-json, and searched by bonsai, configured by --bonsai-config, with its mask
filler. With --noise, Gaussian noise (rms 1, nothing masked) goes straight into bonsai, for
SECONDS seconds rounded up to whole chunks.

The work is done by oldpipe_runner/runner.cpp, which this script compiles against the old
pipeline (misc/chimefrb/build_oldpipe.sh) and runs, one process per acqdir, -j at a time. A
process takes about 12 GB of memory. Each run goes in DIR/<acqdir's name>, or DIR/noise, which
must not exist yet, and holds bonsai's coarse triggers, its trigger weights and the mask
filler's state after every 4096-sample chunk, and manifest.json, which says what was run and how
to place a trigger in time. Read a run directory with oldpipe_runner/read_run.py; the README
in this directory describes the outputs.

Files are chosen as pirate will choose them, so that pirate can be run on exactly the same
chunks: the largest valid subacquisition (pirate_frb.chimefrb.acquisition.check_acq()), with
the files at either end that do not complete a 4096-sample chunk dropped (the L1 server
aligned its chunks to ichunk % 4 == 0).

bonsai needs its config compiled into an .hdf5 file by bonsai-mkweight. This is cached in
misc/chimefrb/oldpipe/bonsai_configs/, and made when missing, which takes about 10 minutes.

Exit status 0 if every run succeeded.
"""

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))           # misc/chimefrb
OLDPIPE = os.path.join(HERE, 'oldpipe')                     # the old-pipeline build, gitignored
RUNNER_SRC = os.path.join(HERE, 'oldpipe_runner', 'runner.cpp')
RUNNER_EXE = os.path.join(OLDPIPE, 'oldpipe_runner', 'runner')
BONSAI_CACHE = os.path.join(OLDPIPE, 'bonsai_configs')

DEFAULT_RFI_JSON = os.path.join(HERE, 'configs', '21-03-07-low-latency-uniform-badchannel-mask-noplot.json')
DEFAULT_BONSAI_CONFIG = os.path.join(HERE, 'configs', 'bonsai_production_fixed_coarse_graining_hybrid_0.8_0.015.txt')
REALTIME_PRESCALE = 1.0e-4   # 'intensity_prescale' in ch_frb_l1/l1_configs/l1_production_8beam.yaml

FILES_PER_CHUNK = 4                 # bonsai's 4096-sample chunk is four 1024-sample files
SECONDS_PER_FPGA_COUNT = 2.56e-6    # rf_pipelines::chime_file_stream_base::chime_seconds_per_fpga_count

# With PYTHONSAFEPATH set (as in pirate's venv), a script's own directory is not on sys.path.
sys.path.insert(0, os.path.join(HERE, 'spot_checks'))
import harness

from pirate_frb.utils import atomic_print
from pirate_frb.chimefrb import AssembledChunk
from pirate_frb.chimefrb.acquisition import check_acq
from pirate_frb.chimefrb.reproduce_rfimask import trim_to_blocks


def die(msg):
    atomic_print('ERROR: ' + msg, 2)
    sys.exit(1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def file_info(path):
    return {'path': os.path.abspath(path), 'sha256': sha256(path)}


# -------------------------------------------------------------------------------------------------


def bonsai_hdf5(txt):
    """The bonsai-mkweight output for the config 'txt', from the cache, made first if missing.

    The cache holds <name>.hdf5 and a copy of the <name>.txt it was made from. A cached .hdf5
    whose .txt differs from 'txt' is an error rather than silently remade, since remaking it
    takes about 10 minutes and would replace a file other runs may depend on.
    """

    name = os.path.basename(txt)
    if not name.endswith('.txt'):
        die(f'{txt}: expected a bonsai config ending in .txt (bonsai-mkweight compiles it to .hdf5)')

    stem = name[:-4]
    hdf5 = os.path.join(BONSAI_CACHE, stem + '.hdf5')
    saved_txt = os.path.join(BONSAI_CACHE, name)

    if os.path.exists(hdf5):
        if (not os.path.exists(saved_txt)) or (open(saved_txt, 'rb').read() != open(txt, 'rb').read()):
            die(f'{hdf5} exists, but was not made from {txt} (compare with {saved_txt}).\n'
                f'       Move it away, and it will be remade (about 10 minutes).')
        return hdf5

    os.makedirs(BONSAI_CACHE, exist_ok=True)
    mkweight = os.path.join(OLDPIPE, 'prefix', 'bin', 'bonsai-mkweight')
    log = os.path.join(BONSAI_CACHE, stem + '.mkweight.log')
    tmp = os.path.join(BONSAI_CACHE, stem + '.partial.hdf5')   # bonsai wants the .hdf5 suffix

    atomic_print(f'Making {hdf5} with bonsai-mkweight. This takes about 10 minutes (single-threaded);'
                 f' the result is cached. Log: {log}')
    t0 = time.time()
    with open(log, 'w') as f:
        p = subprocess.run([mkweight, txt, tmp], stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        die(f'bonsai-mkweight failed (exit {p.returncode}); see {log}')

    shutil.copyfile(txt, saved_txt)
    os.rename(tmp, hdf5)
    atomic_print(f'    done in {time.time() - t0:.0f} s')
    return hdf5


# -------------------------------------------------------------------------------------------------


class Run:
    """One invocation of the runner: its directory, command line, and manifest so far."""

    def __init__(self, name, rundir, args, manifest):
        self.name = name
        self.rundir = rundir
        self.args = args            # runner arguments after <outdir> <bonsai.hdf5>
        self.manifest = manifest


def make_rundir(outdir, name):
    rundir = os.path.join(os.path.abspath(outdir), name)
    if os.path.exists(rundir) and os.listdir(rundir):
        die(f'{rundir} already exists and is not empty; remove it, or choose another --outdir')
    os.makedirs(rundir, exist_ok=True)
    return rundir


def select_files(acqdir, max_chunks):
    """Choose the files for one acqdir; returns (pairs, dropped, check_acq_report).

    'pairs' is the chosen (name, ichunk) list. 'dropped' lists the files left out, as dicts
    with the first and last name, the count, and why. The report is check_acq()'s, or None if
    the acqdir is one valid subacquisition.
    """

    (report, entries, subacqs) = check_acq(acqdir)
    if not subacqs:
        die(f'{acqdir}: no readable files\n{report}')

    dropped = []

    def drop(names, why):
        if names:
            dropped.append({'first': names[0], 'last': names[-1], 'count': len(names), 'why': why})

    # The largest subacquisition. Everything else is dropped, with check_acq()'s report saying why.
    sub = max(subacqs, key=lambda s: s.nchunks)
    is_valid = (len(subacqs) == 1) and (len(entries) == sub.nchunks)
    if not is_valid:
        atomic_print(f'{acqdir}: not one valid subacquisition; using the largest,'
                     f' {sub.first}..{sub.last}\n{report}')

    pairs = [(e.name, e.ichunk) for e in entries if sub.first <= e.ichunk <= sub.last]
    drop([e.name for e in entries if e.ichunk < sub.first], 'before the largest valid subacquisition')
    drop([e.name for e in entries if e.ichunk > sub.last], 'after the largest valid subacquisition')

    # The trim, and --max-chunks.
    kept = trim_to_blocks(pairs, FILES_PER_CHUNK)
    k0 = pairs.index(kept[0])
    drop([n for (n, _) in pairs[:k0]], 'at the start, to align with the 4096-sample chunks (ichunk % 4 == 0)')
    drop([n for (n, _) in pairs[k0 + len(kept):]], 'at the end, to complete a 4096-sample chunk')

    if max_chunks and (len(kept) > FILES_PER_CHUNK * max_chunks):
        drop([n for (n, _) in kept[FILES_PER_CHUNK * max_chunks:]], f'beyond --max-chunks {max_chunks}')
        kept = kept[:FILES_PER_CHUNK * max_chunks]

    return (kept, dropped, (None if is_valid else report))


def files_run(acqdir, args):
    acqdir = os.path.abspath(acqdir.rstrip('/'))
    name = os.path.basename(acqdir)
    (pairs, dropped, report) = select_files(acqdir, args.max_chunks)
    paths = [os.path.join(acqdir, n) for (n, _) in pairs]
    nchunks = len(paths) // FILES_PER_CHUNK

    for k in args.dump_chunks:
        if k >= nchunks:
            die(f'{acqdir}: --dump-chunks {k} is past the last chunk ({nchunks} chunks)')

    # Metadata the runner does not see. check_acq() has already required that the five fields
    # it checks agree across the files; binning is not one of them.
    md = [AssembledChunk.from_msgpack(p, metadata_only=True) for p in paths]
    bad = [m for m in md if m.binning != 1]
    if bad:
        die(f'{bad[0].filename}: binning={bad[0].binning}. A downsampled chunk from the L1 ring buffer'
            f' cannot be searched like the others ({len(bad)} such files)')

    rundir = make_rundir(args.outdir, name)
    with open(os.path.join(rundir, 'files.txt'), 'w') as f:
        f.write(''.join(p + '\n' for p in paths))

    m0 = md[0]
    manifest = {
        'inputs': {
            'acqdir': acqdir,
            'nfiles': len(paths),
            'first_file': pairs[0][0],
            'last_file': pairs[-1][0],
            'files_dropped': dropped,
            'check_acq_report': report,
            'rfi_json': file_info(args.rfi_json),
            'prescale': args.prescale,
        },
        # Sample 0 of the run is the first sample of the first file.
        'time_reference': {
            'beam_id': m0.beam_id,
            'fpga0': m0.fpga_begin,
            'fpga_counts_per_sample': m0.fpga_counts_per_sample,
            'seconds_per_fpga_count': SECONDS_PER_FPGA_COUNT,
            't0': m0.fpga_begin * SECONDS_PER_FPGA_COUNT,
            'frame0_nano': m0.frame0_nano,
        },
    }

    rargs = ['mode=files', f'files={os.path.join(rundir, "files.txt")}', f'rfi_json={args.rfi_json}',
             f'prescale={args.prescale!r}']
    if args.dump_chunks:
        rargs.append('dump_chunks=' + ','.join(str(k) for k in args.dump_chunks))

    atomic_print(f'{name}: {len(paths)} files, {pairs[0][0]} .. {pairs[-1][0]}, {nchunks} chunks')
    return Run(name, rundir, rargs, manifest)


def noise_run(args):
    rundir = make_rundir(args.outdir, 'noise')
    manifest = {
        'inputs': {'noise_seconds': args.noise},
        # The noise has no absolute time; sample 0 is at t = 0.
        'time_reference': {'t0': 0.0},
    }
    return Run('noise', rundir, ['mode=noise', f'noise_seconds={args.noise!r}'], manifest)


def execute(run, hdf5, common_inputs):
    """Run the runner for one Run, then write its manifest. Returns an error string, or None."""

    log = os.path.join(run.rundir, 'runner.log')
    cmd = [RUNNER_EXE, run.rundir, hdf5] + run.args
    with open(log, 'w') as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)

    if p.returncode != 0:
        with open(log) as f:
            tail = f.read().strip()[-2000:]
        return f'runner failed (exit {p.returncode}); {log} ends:\n{tail}'
    if os.path.getsize(log) > 0:
        atomic_print(f'{run.name}: the runner succeeded, but printed something; see {log}')

    with open(os.path.join(run.rundir, 'runner.json')) as f:
        out = json.load(f)

    m = run.manifest
    m['inputs'].update(common_inputs)
    m['runner_command'] = cmd

    tr = m['time_reference']
    tr['dt_sample'] = out['dt_sample']
    if 't_initial' in out:
        # The file stream's own idea of the time of sample 0 must agree with ours.
        if abs(out['t_initial'] - tr['t0']) > 1.0e-6:
            return f"the runner's t_initial {out['t_initial']} differs from fpga0 * 2.56e-6 = {tr['t0']}"
        if abs(tr['fpga_counts_per_sample'] * SECONDS_PER_FPGA_COUNT - out['dt_sample']) > 1.0e-12:
            return f"the files' sample time differs from bonsai's dt_sample = {out['dt_sample']}"

    m.update(out)
    with open(os.path.join(run.rundir, 'manifest.json'), 'w') as f:
        json.dump(m, f, indent=2)
        f.write('\n')

    return None


# -------------------------------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('acqdirs', nargs='*', metavar='acqdir', help="one beam's directory of chunk_NNNNNNNN.msg files")
    p.add_argument('--outdir', required=True, help='each run goes in OUTDIR/<acqdir name>, or OUTDIR/noise')
    p.add_argument('--noise', type=float, metavar='SECONDS', help='run on Gaussian noise instead of files')
    p.add_argument('-j', type=int, default=4, help='runs at a time, about 12 GB each (default 4)')
    p.add_argument('--rfi-json', default=DEFAULT_RFI_JSON, help='the RFI chain (default: the production one, %(default)s)')
    p.add_argument('--bonsai-config', default=DEFAULT_BONSAI_CONFIG, help='bonsai config .txt (default %(default)s)')
    p.add_argument('--prescale', type=float, default=REALTIME_PRESCALE,
                   help="the L1 server's intensity_prescale (default %(default)g, as in production)")
    p.add_argument('--max-chunks', type=int, default=0, metavar='N', help='run only the first N chunks of 4096 samples')
    p.add_argument('--dump-chunks', default='', metavar='K1,K2,...',
                   help='also write the data of these chunks before and after the RFI chain (512 MB each)')
    args = p.parse_args()

    if (args.noise is None) == (not args.acqdirs):
        p.error('give either acqdirs or --noise SECONDS')
    if args.j < 1:
        p.error('-j must be at least 1')
    try:
        args.dump_chunks = sorted(set(int(k) for k in args.dump_chunks.split(','))) if args.dump_chunks else []
    except ValueError:
        p.error(f'--dump-chunks {args.dump_chunks}: expected a comma-separated list of chunk indices')
    if any(k < 0 for k in args.dump_chunks) or (args.max_chunks < 0):
        p.error('chunk indices and --max-chunks must not be negative')
    if (args.noise is not None) and (args.dump_chunks or args.max_chunks):
        p.error('--dump-chunks and --max-chunks apply to acqdirs, not to --noise')
    if (args.noise is not None) and (args.noise <= 0):
        p.error('--noise must be positive')

    names = [os.path.basename(os.path.abspath(a.rstrip('/'))) for a in args.acqdirs]
    if len(set(names)) != len(names):
        p.error('two acqdirs have the same name, so their runs would share a directory')

    args.rfi_json = os.path.abspath(args.rfi_json)
    args.bonsai_config = os.path.abspath(args.bonsai_config)
    return args


def main():
    args = parse_args()

    hdf5 = bonsai_hdf5(args.bonsai_config)
    os.makedirs(os.path.dirname(RUNNER_EXE), exist_ok=True)
    harness.build_program(RUNNER_SRC, RUNNER_EXE)

    runs = [noise_run(args)] if (args.noise is not None) else [files_run(a, args) for a in args.acqdirs]

    common_inputs = {
        'bonsai_config': file_info(args.bonsai_config),
        'bonsai_hdf5': file_info(hdf5),
        'oldpipe_build_manifest': file_info(os.path.join(OLDPIPE, 'BUILD_MANIFEST.txt')),
        'runner_cpp': file_info(RUNNER_SRC),
        'host': socket.gethostname(),
        'started': datetime.datetime.now().isoformat(timespec='seconds'),
        'command': sys.argv,
    }

    atomic_print(f'Running {len(runs)} run(s), {min(args.j, len(runs))} at a time; output in {os.path.abspath(args.outdir)}')
    t0 = time.time()
    nfailed = 0

    with concurrent.futures.ThreadPoolExecutor(args.j) as pool:
        futures = {pool.submit(execute, r, hdf5, common_inputs): r for r in runs}
        for fut in concurrent.futures.as_completed(futures):
            r = futures[fut]
            err = fut.result()
            if err:
                nfailed += 1
                atomic_print(f'{r.name}: FAILED: {err}')
                continue
            m = r.manifest
            g = m['global_max']
            atomic_print(f"{r.name}: {m['nchunks']} chunks in {m['wall_time']:.0f} s"
                         f" ({m['seconds_per_chunk']:.2f} s per chunk), peak memory {m['peak_rss_gb']:.1f} GB;"
                         f" global max SNR {g['snr']:.2f} at DM {g['dm']:.2f}, t = {g['arrival_time']:.3f} s")

    atomic_print(f'{len(runs) - nfailed} of {len(runs)} run(s) succeeded, {time.time() - t0:.0f} s')
    return 1 if nfailed else 0


if __name__ == '__main__':
    sys.exit(main())
