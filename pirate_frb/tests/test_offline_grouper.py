"""Randomized test of 'run offline_grouper' (pirate_frb/run_offline_grouper.py), run by 'test --gbg'.

Each iteration writes a few random snrmap files to a temporary directory: 1-3 beams, each with 1-2
files of 1-6 chunks, the second file either abutting the first or after a gap. It runs the
driver's own functions on them (open_inputs(), then run_segment() per segment), with the bowtie
grouper or (one time in three) the toy grouper (ToyGrouper, '--toy'), and checks:

  - the segments (beam, first chunk, chunk count) and the plan's grouper params, against the
    test's own bookkeeping;
  - every grouper call's FrbEventList, against an oracle, with the test's own plan, X-engine
    metadata and initial chunk, and its events converted with
    FrbEventList.from_dedisperser_output(). For the bowtie, the oracle is the bound
    ReferenceBowtieGrouper, driven on the same arrays (widened to float32) plus flush_nchunks
    chunks of zeros. (The reference returns every event of a call; the GPU keeps the first K of
    each beam, and there is one beam per call.) For the toy, it is a short numpy version of the
    toy's rule (_toy_oracle()).
  - per segment, independently of the oracle: the largest coarse_snr_max over the calls equals
    the largest finite positive S/N in the segment's arrays (every cell is decided exactly once).

Sometimes it also runs the CLI function (run_offline_grouper(), with and without verbose), and
checks every line it prints against the oracle; and checks refusals (incomplete override flags,
overlapping files, and bowtie flags with --toy).

In the first iteration only, it checks that Ctrl-C interrupts GpuBowtieGrouper.get_events() while it
waits (in a subprocess, which gets the SIGINT).
"""

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

from ..utils import atomic_print
from .. import DedispersionConfig, DedispersionPlan, FrbEventList, GrouperConfig
from ..core import XEngineMetadata
from ..kernels import GpuBowtieGrouper, ReferenceBowtieGrouper
from ..SnrMapFile import SnrMapFile, SnrMapWriter
from ..run_offline_grouper import (GROUPER_PARAMS, bowtie_param, open_inputs, run_segment, run_offline_grouper,
                                   make_bowtie, toy_factory)
from .test_decode_argmax import _token, _draw_dcores
from .test_sifter_client import _CaptureFd


def test_offline_grouper(iteration):
    tmpdir = tempfile.mkdtemp(prefix='pirate_test_offline_grouper_')
    try:
        _test_offline_grouper(iteration, tmpdir)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _test_offline_grouper(iteration, tmpdir):
    rng = np.random.default_rng(np.random.randint(1 << 31))
    case = _Case(rng, tmpdir)

    refusals = []
    if case.refuse_flags is not None:
        _check_incomplete_flags(case)
        refusals.append('flags')
    if rng.uniform() < 0.1:
        _check_overlap_refused(case, rng)
        refusals.append('overlap')
    if case.toy and (rng.uniform() < 0.2):
        _check_toy_flags_refused(case, rng)
        refusals.append('toy flags')

    (segments, plan, config) = open_inputs(case.paths, case.overrides, need_grouper_params=(not case.toy))
    make_grouper = toy_factory(case.toy_threshold) if case.toy else make_bowtie

    # Segments and grouper params, against the test's own bookkeeping.
    got = [(s.beam_id, s.ichunk_first, s.nchunks) for s in segments]
    want = [(sp.beam_id, sp.ichunk_first, sp.nchunks) for sp in case.segments]
    assert got == want, f'segments: driver {got}, expected {want}'
    for s in segments:
        assert list(s.xmd.beam_ids) == [s.beam_id], (list(s.xmd.beam_ids), s.beam_id)
    (a, b) = (plan.config.grouper, case.config.grouper)
    assert a.to_yaml_string() == b.to_yaml_string(), (a, b)
    assert (plan.beams_per_gpu, plan.beams_per_batch) == (1, 1)

    nevents = ndropped = 0
    oracle = []      # per segment, the oracle's lists
    for (s, sp) in zip(segments, case.segments):
        lists = run_segment(s, plan, make_grouper)
        (ref_lists, nd) = _toy_oracle(case, sp) if case.toy else _oracle(case, sp)
        oracle.append(ref_lists)
        ndropped += nd
        flush_nchunks = len(ref_lists) - sp.nchunks

        assert len(lists) == len(ref_lists), f'beam {sp.beam_id}: {len(lists)} lists, expected {len(ref_lists)}'
        for (k, (a, b)) in enumerate(zip(lists, ref_lists)):
            if a != b:
                ref = 'numpy toy rule' if case.toy else 'ReferenceBowtieGrouper'
                raise AssertionError(f'test_offline_grouper: beam {sp.beam_id}, call {k} (chunk {sp.ichunk_first + k}):'
                                     f' the driver\'s event list differs from the reference\'s\n  driver:\n{a}\n'
                                     f'  reference ({ref}):\n{b}')
            nevents += a.size

        # Every cell is decided by exactly one call, so the largest coarse_snr_max over the calls is
        # the largest finite positive S/N in the segment (0 if there is none).
        x = np.concatenate([a.astype(np.float32).ravel() for a in sp.snr])
        x = x[np.isfinite(x) & (x > 0)]
        want_max = float(x.max()) if (x.size > 0) else 0.0
        got_max = max(float(ev.coarse_snr_max[0]) for ev in lists)
        assert got_max == want_max, f'beam {sp.beam_id}: max coarse_snr_max {got_max}, expected {want_max}'

    interrupt = 'not run'
    if iteration == 0:
        _check_get_events_interruptible(tmpdir)
        interrupt = 'ok'

    cli = 'no'
    if rng.uniform() < 0.3:
        verbose = bool(rng.integers(2))
        _check_cli(case, oracle, flush_nchunks, verbose)
        cli = 'verbose' if verbose else 'yes'

    atomic_print(f'test_offline_grouper({iteration}): grouper={"toy" if case.toy else "bowtie"},'
                 f' dtype={np.dtype(case.config.dtype).name}, ntrees={plan.ntrees},'
                 f' beams={len(case.beam_ids)}, segments={len(segments)}, chunks={sum(sp.nchunks for sp in case.segments)},'
                 f' flush_nchunks={flush_nchunks}, data={case.mode}, events={nevents} (+{ndropped} beyond K),'
                 f' xmd={case.xmd_mode}, overrides={case.override_mode}, cli={cli},'
                 f" refusals={'+'.join(refusals) or 'none'}, ctrl-c={interrupt}")


# Run by _check_get_events_interruptible() in a subprocess: builds an allocated grouper, says
# 'ready', then calls get_events() with nothing to deliver, which waits until interrupted.
_INTERRUPT_SCRIPT = '''
import sys
from pirate_frb import DedispersionConfig, DedispersionPlan
from pirate_frb.core import BumpAllocator
from pirate_frb.kernels import GpuBowtieGrouper

config = DedispersionConfig.from_yaml(sys.argv[1])
plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
grouper = GpuBowtieGrouper(plan, int(sys.argv[2]))
grouper.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost', -1))
print('ready', flush=True)
try:
    grouper.get_events()
    print('returned', flush=True)
except KeyboardInterrupt:
    print('interrupted', flush=True)
'''


def _check_get_events_interruptible(tmpdir):
    """Checks that SIGINT (Ctrl-C) interrupts a GpuBowtieGrouper.get_events() that is waiting,
    with KeyboardInterrupt, within a few seconds. The wait happens in a subprocess, so that the
    signal goes to it and not to the test. The grouper's config is a small random one, with
    grouper params."""

    import cupy as cp

    config = _random_bowtie_config(max_toplevel_rank=6, single_beam=True)
    config_path = os.path.join(tmpdir, 'interrupt_config.yml')
    with open(config_path, 'w') as f:
        f.write(config.to_yaml_string())

    device = cp.cuda.runtime.getDevice()
    proc = subprocess.Popen([sys.executable, '-c', _INTERRUPT_SCRIPT, config_path, str(device)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=tmpdir)
    try:
        line = proc.stdout.readline()
        if line.strip() != 'ready':
            proc.kill()
            raise AssertionError(f'_check_get_events_interruptible: the subprocess failed before get_events():'
                                 f' {line!r}\n{proc.stderr.read()}')
        # The child calls get_events() right after printing 'ready'; half a second is ample.
        time.sleep(0.5)
        t0 = time.monotonic()
        proc.send_signal(signal.SIGINT)
        (out, err) = proc.communicate(timeout=30)
        dt = time.monotonic() - t0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    assert (out.strip(), proc.returncode) == ('interrupted', 0), \
        f'_check_get_events_interruptible: stdout {out!r}, return code {proc.returncode}\n{err}'
    assert dt < 10, f'_check_get_events_interruptible: the interrupt took {dt:.1f} s'


class _SegmentSpec:
    """The test's own record of one expected segment: beam_id, ichunk_first, nchunks, and its
    arrays (per tree, shape (nchunks, ndm_out, nt_out): snr in the config's dtype, tok uint32)."""

    def __init__(self, beam_id, ichunk_first, snr, tok):
        self.beam_id = beam_id
        self.ichunk_first = ichunk_first
        self.nchunks = snr[0].shape[0]
        self.snr = snr
        self.tok = tok

    def extend(self, snr, tok):
        """Appends the arrays of an abutting file."""
        self.snr = [np.concatenate([a, b]) for (a, b) in zip(self.snr, snr)]
        self.tok = [np.concatenate([a, b]) for (a, b) in zip(self.tok, tok)]
        self.nchunks += snr[0].shape[0]


class _Case:
    """A random config and grouper params, snrmap files written to 'tmpdir', the paths and
    overrides to run the driver with, and the expected segments.

    Attributes: config (the effective config, beams_per_gpu = beams_per_batch = 1), plan (its
    minimal plan), timing, beam_ids, segments (list of _SegmentSpec, sorted as the driver sorts
    them), paths, overrides, refuse_flags (an incomplete override dict, or None), mode, xmd_mode,
    override_mode, files (per beam, the list of (filename, ichunk_first, nchunks)), toy (True for
    the toy grouper), toy_threshold (its S/N threshold) and toy_flag (its --snr-threshold, or
    None)."""

    def __init__(self, rng, tmpdir):
        self.tmpdir = tmpdir

        # The config draw of GpuBowtieGrouper::test_random(), with a bound on the data size. One
        # YAML round trip, so that the test's config equals what the snrmap reader returns.
        while True:
            config = _random_bowtie_config(max_toplevel_rank=9, min_primary_trees=(2 if (rng.uniform() < 0.8) else 1))
            plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
            if sum(t.ndm_out * t.nt_out for t in plan.trees) <= 40000:
                break

        # Timing. XEngineMetadata's sample time is an integer number of FPGA counts, so the
        # config's time_sample_ms is set to match it.
        self.timing = {'seq_per_frb_time_sample': int(rng.integers(1, 513)),
                       'dt_ns_per_seq': int(rng.integers(1000, 10001)),
                       'unix_ns_at_seq_0': int(rng.integers(1, 2 * 10**18))}
        config.time_sample_ms = self.timing['dt_ns_per_seq'] * self.timing['seq_per_frb_time_sample'] / 1.0e6
        config = DedispersionConfig.from_yaml_string(config.to_yaml_string())
        file_config = config.clone()

        # Grouper params: from the files, or overridden. An overridden param has a different
        # (valid) value in the files, so that ignoring the flag changes the result. For the toy,
        # only the S/N threshold, which is from the files, the flag, or the default (10).
        self.toy = (rng.uniform() < 1/3)
        self.toy_threshold = self.toy_flag = None
        u = rng.uniform()
        self.overrides = {}
        self.refuse_flags = None
        if self.toy:
            self.toy_threshold = float(config.grouper.snr_threshold)
            if u < 0.4:
                self.override_mode = 'toy: from the files'
            elif u < 0.7:
                self.toy_flag = self.toy_threshold
                if rng.uniform() < 0.5:
                    file_config.grouper.snr_threshold = _alternative_params(config, rng)['snr_threshold']
                else:
                    _clear_grouper_params(file_config)
                self.override_mode = 'toy: from the flag'
            else:
                _clear_grouper_params(file_config)
                self.toy_threshold = 10.0
                self.override_mode = 'toy: default'
            # The toy reads no grouper params, so the effective config is the files'.
            config = file_config.clone()
        elif u < 0.4:
            self.override_mode = 'none'
        elif u < 0.7:
            alts = _alternative_params(config, rng)
            names = [key for (key, _, _) in GROUPER_PARAMS if key in alts]
            chosen = [a for a in names if rng.uniform() < 0.5] or names[:1]
            for key in chosen:
                self.overrides[key] = bowtie_param(config.grouper, key)
                _set_bowtie_param(file_config, key, alts[key])
            self.override_mode = '+'.join(chosen)
        else:
            for (key, _, _) in GROUPER_PARAMS:
                self.overrides[key] = bowtie_param(config.grouper, key)
            _clear_grouper_params(file_config)
            self.override_mode = 'all (no grouper in the files)'
            if rng.uniform() < 0.3:
                keep = [a for a in self.overrides if rng.uniform() < 0.5][:3]
                self.refuse_flags = {a: self.overrides[a] for a in keep}
        file_config.validate()

        self.config = config.clone()
        self.config.beams_per_gpu = self.config.beams_per_batch = self.config.num_active_batches = 1
        self.config.validate()
        self.plan = DedispersionPlan(self.config, mega_ringbuf=False, gpu_kernels=False)

        # Data, and the files. Each beam: one or two files, the second abutting or after a gap.
        tau = self.toy_threshold if self.toy else float(config.grouper.snr_threshold)
        self.mode = rng.choice(['mixed'] * 13 + ['noise'] * 3 + ['levels', 'allequal', 'storm', 'empty'])
        self.xmd_mode = rng.choice(['stored', 'none', 'mixed'])
        self.beam_ids = sorted(int(b) for b in rng.choice(1 << 16, size=int(rng.integers(1, 4)), replace=False))
        naming = rng.choice(['flat', 'subdirs'])
        ichunk0 = int(rng.integers(0, 4)) if (rng.uniform() < 0.2) else int(rng.integers(0, 10**6))

        self.segments = []
        self.files = {}
        all_files = []
        for beam_id in self.beam_ids:
            c = ichunk0 + int(rng.integers(0, 3))
            self.files[beam_id] = []
            for ifile in range(int(rng.integers(1, 3))):
                gap = 0
                if ifile > 0:
                    gap = 0 if (rng.uniform() < 0.5) else int(rng.integers(1, 5))
                    c += gap
                nchunks = int(rng.integers(1, 7))
                snr = _random_snr(self.plan, rng, nchunks, tau, self.mode)
                tok = _random_tokens(self.plan, rng, nchunks)
                fn = self._write(rng, naming, file_config, beam_id, c, snr, tok)
                self.files[beam_id].append((fn, c, nchunks))
                all_files.append(fn)
                if (ifile > 0) and (gap == 0):
                    self.segments[-1].extend(snr, tok)     # abutting: the same segment
                else:
                    self.segments.append(_SegmentSpec(beam_id, c, snr, tok))
                c += nchunks

        # Files that the driver must ignore (names that don't match 'snrmap*.asdf').
        for name in ('snrmap_notes.txt', 'other.asdf'):
            with open(os.path.join(tmpdir, name), 'w') as f:
                f.write('not a snrmap file\n')

        # The paths: the directory, the files one by one, or a mixture (duplicates are allowed).
        u = rng.uniform()
        if u < 0.5:
            self.paths = [tmpdir]
        elif u < 0.8:
            self.paths = list(rng.permutation(all_files))
        else:
            self.paths = [tmpdir, str(rng.choice(all_files))]

    def _write(self, rng, naming, file_config, beam_id, ichunk_first, snr, tok):
        if naming == 'flat':
            fn = os.path.join(self.tmpdir, f'snrmap_beam{beam_id}_chunk{ichunk_first}.asdf')
        else:
            d = os.path.join(self.tmpdir, f'beam_{beam_id}_{ichunk_first}')
            os.makedirs(d)
            fn = os.path.join(d, 'snrmap.asdf')

        stored = (self.xmd_mode == 'stored') or ((self.xmd_mode == 'mixed') and (rng.uniform() < 0.5))
        xmd_yaml = None
        if stored:
            md = XEngineMetadata.make_fiducial(list(file_config.zone_nfreq), list(file_config.zone_freq_edges),
                                               [beam_id], 1.0)
            for (k, v) in self.timing.items():
                setattr(md, k, v)
            xmd_yaml = md.to_yaml_string()

        nchunks = snr[0].shape[0]
        with SnrMapWriter(fn, file_config, nchunks, beam_id=beam_id, ichunk_first=ichunk_first,
                          ichunk_producer_start=ichunk_first, xengine_metadata_yaml=xmd_yaml, **self.timing) as w:
            for k in range(nchunks):
                w.write_chunk([a[k] for a in snr], [a[k] for a in tok], ichunk=ichunk_first + k)
        return fn


def _random_bowtie_config(**kwargs):
    """A random config (DedispersionConfig.make_random(**kwargs)), with a random bowtie grouper."""
    config = DedispersionConfig.make_random(**kwargs)
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    config.grouper = GpuBowtieGrouper.make_random_config(plan)
    return config


def _clear_grouper_params(config):
    """Removes the grouper from 'config' (as in a config without a grouper)."""
    config.grouper = GrouperConfig()


def _set_bowtie_param(config, key, value):
    """Sets one of the bowtie params in GROUPER_PARAMS, in config.grouper."""
    if key == 'snr_threshold':
        config.grouper.snr_threshold = value
    else:
        params = config.grouper.params
        params[key] = value
        config.grouper.params = params


def _alternative_params(config, rng):
    """For each grouper param, a valid value other than the config's (if there is one)."""
    gc = config.grouper
    gp = gc.params
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    ret = {}
    ret['snr_threshold'] = float(gc.snr_threshold) * float(rng.choice([0.5, 0.75, 1.5, 2.0]))
    choices = [r for r in range(GpuBowtieGrouper.max_dm_reach(plan) + 1) if r != gp['dm_reach']]
    if choices:
        ret['dm_reach'] = int(rng.choice(choices))
    ret['waist_bins'] = int(rng.choice([w for w in range(7) if w != gp['waist_bins']]))
    ret['max_events_per_beam'] = int(rng.choice([k for k in range(1, 11) if k != gp['max_events_per_beam']]))
    return ret


def _random_snr(plan, rng, nchunks, tau, mode):
    """Random coarse_snr arrays, one per tree, shape (nchunks, ndm_out, nt_out), in the config's
    dtype. Mostly noise below the threshold 'tau', plus (by mode) cells above it: isolated cells,
    discrete levels (exact ties, including exactly tau), Gaussian blobs and plateaus, placed often
    on the top and bottom rows of a tree (where DM seams are) and on chunk edges; and sometimes
    NaN, infinite or negative cells, which coarse_snr_max and the grouper must ignore."""

    dtype = np.dtype(plan.config.dtype)
    # The bowtie's R and L, which place blobs near seams and chunk edges (0 if the plan has no
    # bowtie grouper: the toy, with no grouper in the files).
    gp = plan.config.grouper.params
    R = gp.get('dm_reach', 0)
    L = R + gp.get('waist_bins', 0)
    levels = tau * np.array([1.0, 1.0, 1.0 + 1/128, 1.0625, 1.25, 1.5, 2.0, 3.0])
    density = float(np.clip(rng.uniform(-0.15, 1.15), 0, 1)) ** 3 * 0.1
    p_special = float(rng.choice([0, 0, 0.003, 0.03]))
    level0 = float(rng.choice(levels))

    ret = []
    for t in plan.trees:
        (ndm, nt) = (t.ndm_out, t.nt_out)
        ncols = nchunks * nt
        x = rng.uniform(-0.3 * tau, tau, size=(ndm, ncols))     # the whole stream: (row, global column)

        if mode == 'empty':
            x[:] = 0
        elif mode == 'allequal':
            x[:] = level0
        elif mode == 'levels':
            x = rng.choice(levels[:3], size=(ndm, ncols))
        elif mode == 'storm':
            x = rng.uniform(tau, 3 * tau, size=(ndm, ncols))
        elif mode == 'mixed':
            above = rng.uniform(size=x.shape) < density
            x[above] = np.where(rng.uniform(size=above.sum()) < 0.5, rng.choice(levels, size=above.sum()),
                                rng.uniform(tau, 4 * tau, size=above.sum()))
            for _ in range(int(rng.integers(0, 6))):
                r0 = int(rng.integers(0, ndm))
                u = rng.uniform()
                if u < 0.3:
                    r0 = ndm - 1 - int(rng.integers(0, min(2 * R + 4, ndm)))    # top rows (seam below a coarser tree)
                elif u < 0.6:
                    r0 = int(rng.integers(0, min(R + 4, ndm)))                  # bottom rows (seam above a finer tree)
                c0 = int(rng.integers(0, ncols))
                if rng.uniform() < 0.5:
                    c0 = int(np.clip(int(rng.integers(0, nchunks + 1)) * nt + int(rng.integers(-4, 5)), 0, ncols - 1))
                (hr, hc) = (int(rng.integers(1, 2 * R + 3)), int(rng.integers(1, L + 3)))
                amp = rng.uniform(1.1 * tau, 6 * tau)
                (r, c) = np.meshgrid(np.arange(max(r0 - hr, 0), min(r0 + hr + 1, ndm)),
                                     np.arange(max(c0 - hc, 0), min(c0 + hc + 1, ncols)), indexing='ij')
                b = amp * np.exp(-0.5 * (((r - r0) / max(hr / 2, 1)) ** 2 + ((c - c0) / max(hc / 2, 1)) ** 2))
                if rng.uniform() < 0.3:
                    b[b > 0.7 * amp] = amp     # plateau: exact ties
                x[r, c] = np.maximum(x[r, c], b)

        special = rng.uniform(size=x.shape) < p_special
        x[special] = rng.choice([np.nan, np.inf, -np.inf, -20 * tau], size=special.sum())

        # (row, chunk, column) -> (chunk, row, column)
        x = x.reshape(ndm, nchunks, nt).transpose(1, 0, 2)
        ret.append(np.ascontiguousarray(x.astype(dtype)))
    return ret


def _random_tokens(plan, rng, nchunks):
    """Random VALID argmax tokens, one uint32 array per tree, shape (nchunks, ndm_out, nt_out).

    Each token's fields are drawn within the bounds that DedispersionPlan.decode_argmax() checks
    (as test_decode_argmax.py's _sample_tuples() does), and encoded by its _token(), with a Dcore
    per tree from its _draw_dcores(). A few tokens are 0 (Dcore field 0: an element that no
    peak-finder wrote), which the grouper never makes an event of."""

    dcores = _draw_dcores(plan)
    p_unwritten = float(rng.choice([0, 0, 0.01, 0.3]))
    ret = []
    for (itree, t) in enumerate(plan.trees):
        shape = (nchunks, t.ndm_out, t.nt_out)
        fs = t.frequency_subbands
        dout = t.nt_ds // t.nt_out
        K = int(t.dm_downsampling).bit_length() - 1 - fs.pf_rank     # dm_downsampling = 2^(pf_rank + K)
        m = rng.integers(0, fs.M, size=shape)
        mu = rng.integers(0, 1 << K, size=shape)
        p = rng.integers(0, t.nprofiles, size=shape)
        lpf = np.where(p > 0, (p - 1) // 3, 0)
        dt = np.minimum(dcores[itree], 2 ** lpf)
        tt = rng.integers(0, dout // dt) * dt
        tok = np.asarray(_token(m, mu, dcores[itree], p, tt), dtype=np.uint32)
        tok[rng.uniform(size=shape) < p_unwritten] = 0
        ret.append(tok)
    return ret


def _oracle(case, sp):
    """The expected lists of one segment: ReferenceBowtieGrouper on the segment's arrays, then
    flush_nchunks chunks of zeros, keeping each call's first K events. Returns (lists, the number
    of events beyond the first K)."""

    plan = case.plan
    K = plan.config.grouper.params['max_events_per_beam']
    ref = ReferenceBowtieGrouper(plan)

    xmd = _oracle_xmd(case, sp)

    zeros = [np.zeros((1, t.ndm_out, t.nt_out), dtype=np.float32) for t in plan.trees]
    zero_tokens = [np.zeros((1, t.ndm_out, t.nt_out), dtype=np.uint32) for t in plan.trees]

    lists = []
    ndropped = 0
    for k in range(sp.nchunks + ref.flush_nchunks):
        if k < sp.nchunks:
            snr = [a[k:k+1].astype(np.float32) for a in sp.snr]
            tok = [a[k:k+1] for a in sp.tok]
        else:
            (snr, tok) = (zeros, zero_tokens)

        cg = np.zeros(1, dtype=np.float32)
        (ibeam, s, token, itree, idm, it) = ref.process_batch(snr, tok, k, 0, cg)
        ndropped += max(len(s) - K, 0)
        ev = FrbEventList.from_dedisperser_output(plan, xmd, sp.ichunk_first, itree[:K], ibeam[:K], idm[:K], it[:K],
                                                  token[:K], s[:K].astype(np.float64))
        ev.set_coverage(sp.ichunk_first + k, 0, 1, cg.astype(np.float64))
        lists.append(ev)

    return (lists, ndropped)


def _toy_oracle(case, sp):
    """The expected lists of one segment for the toy grouper: one call per chunk (the toy has no
    flush calls), each with at most one event, at the best candidate over the trees (the rule in
    the ToyGrouper docstring, in numpy). Returns (lists, 0)."""

    plan = case.plan
    tau = np.float32(case.toy_threshold)
    xmd = _oracle_xmd(case, sp)

    lists = []
    for k in range(sp.nchunks):
        best = (-np.inf, 0, 0, 0, 0)    # (S/N, itree, idm, itime, token)
        cg = np.float32(0)
        for (itree, t) in enumerate(plan.trees):
            s = sp.snr[itree][k].astype(np.float32).ravel()
            tok = sp.tok[itree][k].ravel()
            finite = np.isfinite(s)
            cg = max(cg, np.where(finite & (s > 0), s, 0).max())
            x = np.where(finite & (s >= tau) & (((tok >> 13) & 7) != 0), s, -np.inf)
            i = int(x.argmax())
            if x[i] > best[0]:                # strictly: the lowest tree wins ties
                best = (x[i], itree, i // t.nt_out, i % t.nt_out, tok[i])

        (snr, itree, idm, itime, tok) = best
        n = 1 if (snr > -np.inf) else 0
        it = k * plan.trees[itree].nt_out + itime
        ev = FrbEventList.from_dedisperser_output(plan, xmd, sp.ichunk_first, np.full(n, itree), np.zeros(n, dtype=np.int64),
                                                  np.full(n, idm), np.full(n, it), np.full(n, tok, dtype=np.uint32),
                                                  np.full(n, snr, dtype=np.float64))
        ev.set_coverage(sp.ichunk_first + k, 0, 1, np.array([cg], dtype=np.float64))
        lists.append(ev)

    return (lists, 0)


def _oracle_xmd(case, sp):
    """The X-engine metadata of one segment's beam, with the case's timing."""
    xmd = XEngineMetadata.make_fiducial(list(case.plan.config.zone_nfreq), list(case.plan.config.zone_freq_edges),
                                        [sp.beam_id], 1.0)
    for (k, v) in case.timing.items():
        setattr(xmd, k, v)
    return xmd


def _check_toy_flags_refused(case, rng):
    """With --toy, the three bowtie-only flags are refused, and the message names them."""
    flags = {'dm_reach': ('--dm-reach', 3), 'waist_bins': ('--waist-bins', 2), 'max_events': ('--max-events', 5)}
    chosen = [k for k in flags if rng.uniform() < 0.5] or ['dm_reach']
    try:
        run_offline_grouper(case.paths, toy=True, **{k: flags[k][1] for k in chosen})
    except ValueError as e:
        assert all(flags[k][0] in str(e) for k in chosen) and ('--toy' in str(e)), str(e)
        return
    raise AssertionError(f'run_offline_grouper(toy=True) should have refused {chosen}')


def _check_incomplete_flags(case):
    """With no grouper params in the files, an incomplete set of override flags is refused, and
    the message names every missing flag."""
    try:
        open_inputs(case.paths, case.refuse_flags)
    except ValueError as e:
        m = re.search(r'missing: ([^.]*)\.', str(e))
        assert m, str(e)
        want = [flag for (key, flag, _) in GROUPER_PARAMS if key not in case.refuse_flags]
        assert m.group(1).split(', ') == want, (m.group(1), want)
        return
    raise AssertionError('open_inputs() should have refused an incomplete set of override flags')


def _check_overlap_refused(case, rng):
    """Two files of one beam whose chunks overlap are refused, naming both."""
    beam_id = int(rng.choice(case.beam_ids))
    (fn, c, n) = case.files[beam_id][0]
    d = os.path.join(case.tmpdir, 'overlap')
    os.makedirs(d, exist_ok=True)
    c2 = c + int(rng.integers(0, n))
    fn2 = os.path.join(d, f'snrmap_beam{beam_id}_chunk{c2}.asdf')

    # The same data and beam, starting inside the file's chunk range.
    f = SnrMapFile(fn)
    with SnrMapWriter(fn2, f.config, f.nchunks, beam_id=beam_id, ichunk_first=c2, ichunk_producer_start=c2,
                      xengine_metadata_yaml=None, **f.timing) as w:
        for k in range(f.nchunks):
            w.write_chunk([f.coarse_snr(t)[k] for t in range(f.ntrees)], [f.argmax_token(t)[k] for t in range(f.ntrees)],
                          ichunk=c2 + k)
    try:
        open_inputs([fn, fn2], case.overrides, need_grouper_params=(not case.toy))
    except ValueError as e:
        assert ('overlap' in str(e)) and (fn in str(e)) and (fn2 in str(e)), str(e)
    else:
        raise AssertionError('open_inputs() should have refused overlapping files')
    finally:
        shutil.rmtree(d)


def _check_cli(case, oracle, flush_nchunks, verbose):
    """Runs run_offline_grouper() (the CLI function), and checks every line it prints against the
    oracle's lists: the header (including where the grouper params come from), one line per call
    chunk (beam count, largest coarse_snr_max, event count), with -v each call's beam line and
    event lines, and the totals line."""

    if case.toy:
        kw = dict(snr_threshold=case.toy_flag, toy=True)
    else:
        kw = {name: case.overrides.get(key) for (key, _, name) in GROUPER_PARAMS}
    with _CaptureFd(1) as cap:
        run_offline_grouper(case.paths, verbose=verbose, **kw)
    lines = cap.text.splitlines()

    # Header: the params, and where they come from.
    if case.toy:
        source = case.override_mode.split(': ')[1]
        desc = f'toy, snr_threshold {case.toy_threshold} ({source})'
    else:
        flagged = [name for (key, _, name) in GROUPER_PARAMS if key in case.overrides]
        source = ('from the files' if not flagged else 'from the flags' if (len(flagged) == 4)
                  else f"from the files, except {', '.join(flagged)} from the flags")
        params = ', '.join(f'{name} {bowtie_param(case.config.grouper, key)}' for (key, _, name) in GROUPER_PARAMS)
        desc = f'{params} ({source})'
    assert lines[0].startswith('offline_grouper: ') and lines[0].endswith(f'grouper: {desc}'), lines[0]

    # The expected calls, by call chunk: (beam_id, is_flush, coarse_snr_max, FrbEventList).
    by_chunk = {}
    for (sp, lists) in zip(case.segments, oracle):
        for (k, ev) in enumerate(lists):
            by_chunk.setdefault(ev.ichunk, []).append((sp.beam_id, k >= sp.nchunks, float(ev.coarse_snr_max[0]), ev))

    pos = 1
    for ichunk in sorted(by_chunk):
        calls = sorted(by_chunk[ichunk], key=lambda r: (r[0], r[1]))
        cg = max(r[2] for r in calls)
        m = re.fullmatch(r'chunk (\d+)  beams (\d+)  max coarse_snr_max +(\S+) \(beam (\d+)\)  events (\d+)', lines[pos])
        assert m, lines[pos]
        assert int(m.group(1)) == ichunk, (lines[pos], ichunk)
        assert int(m.group(2)) == len(set(r[0] for r in calls)), lines[pos]
        assert m.group(3) == f'{cg:.2f}', (lines[pos], cg)
        assert int(m.group(4)) in [r[0] for r in calls if r[2] == cg], lines[pos]
        assert int(m.group(5)) == sum(r[3].size for r in calls), lines[pos]
        pos += 1
        if verbose:
            for (beam_id, is_flush, x, ev) in calls:
                want = f'    beam {beam_id}  coarse_snr_max {x:5.2f}  events {ev.size}' + (' (flush)' if is_flush else '')
                assert lines[pos] == want, (lines[pos], want)
                pos += 1
                for i in range(ev.size):
                    assert lines[pos].startswith(f'        snr {ev.snrs[i]:5.2f}  dm {ev.dms[i]:.2f}  '), lines[pos]
                    assert f'  fpga {ev.fpga_timestamps[i]}  utc ' in lines[pos], lines[pos]
                    pos += 1

    nevents = sum(r[3].size for calls in by_chunk.values() for r in calls)
    nflush = sum(all(r[1] for r in calls) for calls in by_chunk.values())
    want = f'total: {len(by_chunk)} chunks ({nflush} flush; flush_nchunks {flush_nchunks}), {nevents} events; strongest: '
    assert lines[pos].startswith(want), (lines[pos], want)
    if nevents > 0:
        best = max(float(r[3].snrs[i]) for calls in by_chunk.values() for r in calls for i in range(r[3].size))
        assert lines[pos][len(want):].startswith(f'snr {best:.2f}, '), lines[pos]
    else:
        assert lines[pos].endswith('strongest: none'), lines[pos]
    assert pos == len(lines) - 1, f'{len(lines) - 1 - pos} unexpected lines after the totals line'
