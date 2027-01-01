#!/usr/bin/env python3
"""Run all of 'pirate_frb test', split into parallel processes over the GPUs.

    run-unit-tests.py -n NITER LOGDIR

Equivalent to 'pirate_frb test -n NITER', but several times faster: each test
flag's tests are independent of the others, so groups of flags can run at the same
time. Every flag runs for NITER iterations in total. (A test's random draws differ
from the single command's, since they depend on which tests run before it.)

  - GROUPS below lists the groups. The last group gets every flag that isn't
    listed, so a new flag is never skipped. A group with 'parts' > 1 is split into
    that many processes, with different seeds, which share its iterations.
  - The tests that use fixed network ports must stay in one group.
  - Each process is limited to --threads numpy (BLAS/OpenMP) threads. The default is
    one per core, and then the processes slow each other down (3x has been seen).

Writes LOGDIR/<group>.log for each process, and prints a line as each one starts
and ends. Log lines start with the command, which replays the group on its own.
A failure doesn't stop the other groups.

Exit status 0 if every process exited with status 0 and ran all of its iterations,
1 otherwise, 2 on usage error. An existing log is never overwritten.
"""

import argparse
import inspect
import os
import re
import subprocess
import sys
import time

# (name, flags, parts), longest first. Times on cf05 for -n 100: dd ~27 min (in two parts),
# rest ~27 min, cfrb ~14 min, net ~9 min, varmap ~6 min.
GROUPS = [
    ('dd', ['dd'], 2),
    ('cfrb', ['cfrb', 'vibe'], 1),
    ('net', ['net', 'serv', 'sifter', 'snrmap', 'pyg', 'tsg', 'gbg', 'chord', 'aout'], 1),
    ('varmap', ['varmap'], 1),
    ('rest', None, 1),      # None: every other flag
]


def die(msg):
    print(f'run-unit-tests: ERROR: {msg}', file=sys.stderr)
    sys.exit(2)


def all_test_flags():
    """The flags of 'pirate_frb test', from the list in its source."""
    from pirate_frb.__main__ import test
    m = re.search(r'test_flags = \[(.*?)\]', inspect.getsource(test), re.DOTALL)
    flags = re.findall(r"'(\w+)'", m.group(1)) if m else []
    if len(flags) < 10:
        die("couldn't find 'test_flags = [...]' in pirate_frb.__main__.test() -- has it changed?")
    return flags


def make_jobs(niter, seed, gpus):
    """A list of (name, command), with the GPUs assigned in turn."""
    flags = all_test_flags()
    listed = [f for (_, fs, _) in GROUPS for f in (fs or [])]
    if len(set(listed)) != len(listed) or not set(listed) <= set(flags):
        die(f'GROUPS has repeated or unknown flags: {sorted(f for f in listed if listed.count(f) > 1 or f not in flags)}')

    jobs = []
    for (name, fs, parts) in GROUPS:
        fs = fs or [f for f in flags if f not in listed]
        parts = min(parts, niter)
        for k in range(parts):
            n = niter // parts + (k < niter % parts)
            gpu = gpus[len(jobs) % len(gpus)]
            cmd = ['pirate_frb', 'test', '-g', gpu, '-n', str(n), '-s', str(seed + k)] + [f'--{f}' for f in fs]
            jobs.append((name + (str(k + 1) if parts > 1 else ''), n, cmd))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('logdir')
    ap.add_argument('-n', '--niter', type=int, required=True, help="iterations, as for 'pirate_frb test'")
    ap.add_argument('-s', '--seed', type=int, default=137, help='default 137')
    ap.add_argument('--gpus', default='0,1', help="comma-separated (default '0,1')")
    ap.add_argument('--threads', type=int, default=8, help='numpy threads per process (default 8)')
    args = ap.parse_args()
    if args.niter < 1 or args.threads < 1:
        die('NITER and --threads must be positive')

    jobs = make_jobs(args.niter, args.seed, args.gpus.split(','))
    os.makedirs(args.logdir, exist_ok=True)
    paths = {name: os.path.join(args.logdir, f'{name}.log') for (name, _, _) in jobs}
    for p in paths.values():
        if os.path.exists(p):
            die(f'{p} exists: use a new LOGDIR')

    env = dict(os.environ, PYTHONUNBUFFERED='1')
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[v] = str(args.threads)

    running, failed, t0 = [], [], time.time()
    try:
        for (name, n, cmd) in jobs:
            log = open(paths[name], 'w')
            print('$ ' + ' '.join(cmd), file=log, flush=True)
            print(f"start  {name:8s} {' '.join(cmd)}", flush=True)
            running.append((name, n, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)))

        while running:
            time.sleep(1)
            for job in [j for j in running if j[2].poll() is not None]:
                running.remove(job)
                (name, n, p) = job
                with open(paths[name], errors='replace') as f:
                    done = sum(1 for ln in f if re.match(r'Iteration \d+/\d+$', ln.strip()))
                ok = (p.returncode == 0) and (done == n)
                print(f"{'ok   ' if ok else 'FAIL '}  {name:8s} exit {p.returncode}, {done}/{n} iterations,"
                      f" {time.time() - t0:.0f} s  ({paths[name]})", flush=True)
                if not ok:
                    failed.append(name)
    finally:
        for (_, _, p) in running:     # only if interrupted
            p.terminate()

    print('RESULT: ' + (f"FAIL ({', '.join(failed)})" if failed else 'PASS') + f', {time.time() - t0:.0f} s')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
