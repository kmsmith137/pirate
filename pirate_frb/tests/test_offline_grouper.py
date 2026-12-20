"""Randomized test of 'run offline_grouper' (pirate_frb/run_offline_grouper.py), run by 'test --gbg'.

Each iteration writes a few random snrmap files to a temporary directory: 1-3 beams, each with 1-2
files of 1-6 chunks, the second file either abutting the first or after a gap. It runs the
driver's own functions on them (open_inputs(), then run_segment() per segment), with the bowtie
grouper or (one time in three) the toy grouper (ToyGrouper), and checks:

  - where the grouper comes from: the files' own block, or -c with a grouper-only file, or -c
    with a full dedispersion config (whose other keys are ignored), each optionally with
    --snr-threshold. A -c block replaces the files' block, which is then absent or different;
  - the segments (beam, first chunk, chunk count) and the plan's grouper, against the test's own
    bookkeeping;
  - every grouper call's FrbEventList, against an oracle, with the test's own plan, X-engine
    metadata and initial chunk, and its events converted with
    FrbEventList.from_dedisperser_output(). For the bowtie, the oracle is the bound
    ReferenceBowtieGrouper, driven on the same arrays (widened to float32) plus flush_nchunks
    chunks of zeros. (The reference returns every event of a call; the GPU keeps the first K of
    each beam, and there is one beam per call.) For the toy, it is a short numpy version of the
    toy's rule (_toy_oracle()).
  - per segment, independently of the oracle: the largest coarse_snr_max over the calls equals
    the largest finite positive S/N in the segment's arrays (every cell is decided exactly once).
  - for the bowtie, per segment: the driver's events_dropped (GpuBowtieGrouper.
    get_num_events_dropped()) equals the oracle's count of events beyond the first K.

Sometimes it also runs the CLI function (run_offline_grouper(), with and without verbose, with and
without an event file), and checks every line it prints against the oracle: the grouper's chunk
lines (GpuGrouperBase print_chunks, rebuilt in python by expected_chunk_line()), the event lines
and the totals line; and the event file's lists (with their beam indices remapped) and metadata.
It also checks refusals (no grouper anywhere, an unknown grouper type, and overlapping files).

The two-stage grouper is not covered here (this test has no oracle for it): test --tsg runs it
through run_segment().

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
from ..kernels import GpuBowtieGrouper, PythonGrouper, ReferenceBowtieGrouper
from ..SnrMapFile import SnrMapFile, SnrMapWriter
from ..run_offline_grouper import open_inputs, run_segment, run_offline_grouper, coarse_snr_max
from .test_decode_argmax import _token, _draw_dcores
from .test_sifter_client import _CaptureFd


# An example block of each registered grouper type, for test_grouper_selection(): a function of
# the plan. (When a type is added to make_grouper.GROUPER_CLASSES, add it here.)
_EXAMPLE_BLOCKS = {
    'bowtie': lambda plan: GpuBowtieGrouper.make_random_config(plan),
    'toy': lambda plan: GrouperConfig('toy', float(np.random.choice([7.5, 9.0, 10.0]))),
    'two_stage': lambda plan: GrouperConfig('two_stage', 10.0, dict(dm_reach=8, waist_bins=1, halo_size=2, dm_tolerance=1.5,
                                                                    time_tolerance=1.5, timeout_ms=400,
                                                                    timeout_policy='discard')),
}


def test_grouper_selection():
    """Choosing a grouper, outside the replay: make_grouper() builds every registered type with its
    config, and refuses unknown types and foreign options; 'run server' refuses a python grouper
    in-process (unless -e or -G); 'run grouper' refuses the toy-only options for another grouper;
    and register_grouper_class() adds a python grouper type at runtime (_check_registration())."""

    import cupy as cp
    from ..make_grouper import GROUPER_CLASSES, make_grouper
    from ..run_server import check_grouper_mode
    from ..run_grouper import resolve_grouper_config

    assert set(_EXAMPLE_BLOCKS) == set(GROUPER_CLASSES), (sorted(_EXAMPLE_BLOCKS), sorted(GROUPER_CLASSES))

    config = DedispersionConfig.make_random(max_toplevel_rank=8, single_beam=True)
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    xmd = XEngineMetadata.make_fiducial(list(config.zone_nfreq), list(config.zone_freq_edges), [7], 1.0)
    xmd.seq_per_frb_time_sample = 1
    xmd.dt_ns_per_seq = int(round(config.time_sample_ms * 1.0e6))
    config.time_sample_ms = xmd.dt_ns_per_seq / 1.0e6
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    dev = cp.cuda.runtime.getDevice()

    for (t, cls) in GROUPER_CLASSES.items():
        gc = _EXAMPLE_BLOCKS[t](plan)
        g = make_grouper(gc, plan, dev, 0, xmd)
        assert isinstance(g, cls) and (g.grouper_config.to_yaml_string() == gc.to_yaml_string()), (t, g.grouper_config)

        # A runtime option that the class doesn't take.
        try:
            make_grouper(gc, plan, dev, 0, xmd, no_such_option=1)
        except (ValueError, TypeError) as e:
            assert 'no_such_option' in str(e), str(e)
        else:
            raise AssertionError(f'make_grouper({t!r}) should have refused a foreign option')

        # 'run server': in-process needs a C++ grouper; -e and -G take any. 'run grouper': the
        # toy-only options are refused for another grouper.
        c = config.clone()
        c.grouper = gc
        server_config = {'sifter_ip_addr': '127.0.0.1:1', 'grouper_ip_addrs': ['127.0.0.1:2']}
        assert check_grouper_mode('external', server_config, c) == 'external'
        assert check_grouper_mode('none', server_config, c) == 'none'
        if gc.is_cpp_type():
            assert check_grouper_mode('in_process', server_config, c) == 'in_process'
        else:
            _expect_raise(lambda: check_grouper_mode('in_process', server_config, c), ['-e', t])
        for kw in (dict(delay=0.5), dict(histogram_stem='h')):
            if t == 'toy':
                resolve_grouper_config(gc, **kw)
            else:
                _expect_raise(lambda: resolve_grouper_config(gc, **kw), list(kw))

    _expect_raise(lambda: make_grouper(GrouperConfig('nope', 9.0), plan, dev, 0, xmd), ['nope'] + sorted(GROUPER_CLASSES))
    _check_registration(plan, dev, xmd)
    c = config.clone()
    c.grouper = GrouperConfig()
    _expect_raise(lambda: check_grouper_mode('in_process', {'sifter_ip_addr': '127.0.0.1:1'}, c), ['grouper:'])


class _RegisteredGrouper(PythonGrouper):
    """A minimal python grouper (no events), registered at runtime by _check_registration(). Its
    blocks take no params besides snr_threshold."""

    def __init__(self, plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None, grouper_config=None):
        super().__init__(plan, cuda_device_id, initial_chunk, xmd, sifter_client, 0, grouper_config=grouper_config)
        self.validate_config(self.grouper_config, plan)

    @classmethod
    def validate_config(cls, grouper_config, plan=None):
        if grouper_config.params:
            raise ValueError(f"_RegisteredGrouper: unexpected key(s) {', '.join(grouper_config.params)}")

    def _process_batch(self, batch):
        return FrbEventList(), None


def _check_registration(plan, dev, xmd):
    """register_grouper_class(): a registered type is built by make_grouper() and checked by
    GrouperConfig.validate(); registering it again is a no-op; bad names, classes, and names that
    are taken are refused. The registry is restored afterwards."""

    from ..make_grouper import GROUPER_CLASSES, make_grouper, register_grouper_class

    t = 'test_registered_grouper'
    gc = GrouperConfig(t, 9.0)
    assert t not in GROUPER_CLASSES
    _expect_raise(lambda: gc.validate(plan), [t])

    try:
        register_grouper_class(t, _RegisteredGrouper)
        register_grouper_class(t, _RegisteredGrouper)     # the same class again: a no-op
        gc.validate(plan)
        g = make_grouper(gc, plan, dev, 0, xmd)
        assert type(g) is _RegisteredGrouper, type(g)
        _expect_raise(lambda: GrouperConfig(t, 9.0, dict(x=1)).validate(plan), ['unexpected', 'x'])

        class Other(_RegisteredGrouper):
            pass

        _expect_raise(lambda: register_grouper_class(t, Other), [t, '_RegisteredGrouper'])
        _expect_raise(lambda: register_grouper_class('bowtie', Other), ['bowtie', 'GpuBowtieGrouper'])
        _expect_raise(lambda: register_grouper_class('1abc', Other), ['identifier'])
        _expect_raise(lambda: register_grouper_class('other', GpuBowtieGrouper), ['PythonGrouper subclass'])
        _expect_raise(lambda: register_grouper_class('other', int), ['PythonGrouper subclass'])
    finally:
        # Registration lasts for the process: undo it, so that later iterations start clean.
        GROUPER_CLASSES.pop(t, None)


def _expect_raise(f, words):
    try:
        f()
    except (ValueError, RuntimeError, TypeError) as e:
        assert all(w in str(e) for w in words), (words, str(e))
        return
    raise AssertionError(f'should have raised, naming {words}')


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
    if (case.config_file is not None) and (case.file_grouper is None) and (rng.uniform() < 0.3):
        _check_no_grouper_refused(case)
        refusals.append('no grouper')
    if rng.uniform() < 0.1:
        _check_unknown_type_refused(case, rng)
        refusals.append('unknown type')
    if rng.uniform() < 0.1:
        _check_overlap_refused(case, rng)
        refusals.append('overlap')

    gc = None if (case.config_file is None) else GrouperConfig.from_yaml_file(case.config_file)
    (segments, plan, config) = open_inputs(case.paths, gc, case.threshold_flag)

    # Segments and grouper params, against the test's own bookkeeping.
    got = [(s.beam_id, s.ichunk_first, s.nchunks) for s in segments]
    want = [(sp.beam_id, sp.ichunk_first, sp.nchunks) for sp in case.segments]
    assert got == want, f'segments: driver {got}, expected {want}'
    for s in segments:
        assert list(s.xmd.beam_ids) == [s.beam_id], (list(s.xmd.beam_ids), s.beam_id)
    (a, b) = (plan.config.grouper, case.config.grouper)
    assert a.to_yaml_string() == b.to_yaml_string(), (a, b)
    assert (plan.beams_per_gpu, plan.beams_per_batch) == (1, 1)

    nevents = 0
    oracle = []      # per segment, the oracle's lists
    dropped = []     # per segment, the oracle's count of events beyond the first K
    for (iseg, (s, sp)) in enumerate(zip(segments, case.segments)):
        driver = run_segment(s, plan)
        lists = driver.lists
        (ref_lists, nd) = _toy_oracle(case, sp) if case.toy else _oracle(case, sp)
        oracle.append(ref_lists)
        dropped.append(nd)
        flush_nchunks = len(ref_lists) - sp.nchunks

        assert len(lists) == len(ref_lists), f'beam {sp.beam_id}: {len(lists)} lists, expected {len(ref_lists)}'
        for (k, (a, b)) in enumerate(zip(lists, ref_lists)):
            if a != b:
                ref = 'numpy toy rule' if case.toy else 'ReferenceBowtieGrouper'
                raise AssertionError(f'test_offline_grouper: beam {sp.beam_id}, call {k} (chunk {sp.ichunk_first + k}):'
                                     f' the driver\'s event list differs from the reference\'s\n  driver:\n{a}\n'
                                     f'  reference ({ref}):\n{b}')
            nevents += a.size

        # The bowtie's dropped events: those beyond the first K of a call (None for the toy).
        want_dropped = None if case.toy else nd
        assert driver.events_dropped == want_dropped, f'beam {sp.beam_id}: events_dropped {driver.events_dropped}, expected {want_dropped}'
        assert (driver.nchunks, driver.flush_nchunks, driver.beam_id) == (sp.nchunks, flush_nchunks, sp.beam_id)

        # Every cell is decided by exactly one call, so the largest coarse_snr_max over the calls is
        # the largest finite positive S/N in the segment (0 if there is none).
        x = np.concatenate([a.astype(np.float32).ravel() for a in sp.snr])
        x = x[np.isfinite(x) & (x > 0)]
        want_max = float(x.max()) if (x.size > 0) else 0.0
        got_max = max((x for x in map(coarse_snr_max, lists) if (x is not None)), default=0.0)
        assert got_max == want_max, f'beam {sp.beam_id}: max coarse_snr_max {got_max}, expected {want_max}'

    interrupt = 'not run'
    if iteration == 0:
        _check_get_events_interruptible(tmpdir)
        interrupt = 'ok'

    cli = 'no'
    if rng.uniform() < 0.3:
        verbose = bool(rng.integers(2))
        event_file = os.path.join(tmpdir, 'events.npz') if (rng.uniform() < 0.5) else None
        _check_cli(case, oracle, dropped, verbose, event_file)
        cli = ('verbose' if verbose else 'yes') + (' + event file' if event_file else '')

    atomic_print(f'test_offline_grouper({iteration}): grouper={"toy" if case.toy else "bowtie"},'
                 f' dtype={np.dtype(case.config.dtype).name}, ntrees={plan.ntrees},'
                 f' beams={len(case.beam_ids)}, segments={len(segments)}, chunks={sum(sp.nchunks for sp in case.segments)},'
                 f' flush_nchunks={flush_nchunks}, data={case.mode}, events={nevents} (+{sum(dropped)} beyond K),'
                 f' xmd={case.xmd_mode}, grouper from {case.source_mode}, cli={cli},'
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
    """The test's own record of one expected segment: beam_id, ichunk_first, nchunks, nfiles,
    xmd_stored (whether its first file stores X-engine metadata), and its arrays (per tree, shape
    (nchunks, ndm_out, nt_out): snr in the config's dtype, tok uint32)."""

    def __init__(self, beam_id, ichunk_first, snr, tok, xmd_stored):
        self.beam_id = beam_id
        self.ichunk_first = ichunk_first
        self.nchunks = snr[0].shape[0]
        self.nfiles = 1
        self.xmd_stored = xmd_stored
        self.snr = snr
        self.tok = tok

    def extend(self, snr, tok):
        """Appends the arrays of an abutting file."""
        self.snr = [np.concatenate([a, b]) for (a, b) in zip(self.snr, snr)]
        self.tok = [np.concatenate([a, b]) for (a, b) in zip(self.tok, tok)]
        self.nchunks += snr[0].shape[0]
        self.nfiles += 1


class _Case:
    """A random config and grouper, snrmap files written to 'tmpdir', the paths, -c file and
    --snr-threshold to run the driver with, and the expected segments.

    Attributes: config (the effective config, with the grouper to run, and beams_per_gpu =
    beams_per_batch = 1), plan (its minimal plan), effective (the grouper to run), toy (True if it
    is the toy), timing, beam_ids, segments (list of _SegmentSpec, sorted as the driver sorts
    them), paths, config_file (the -c file, or None), threshold_flag (--snr-threshold, or None),
    file_grouper (the files' grouper, or None), source_mode, mode, xmd_mode, files (per beam, the
    list of (filename, ichunk_first, nchunks))."""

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

        # The grouper to run: the drawn bowtie block, or (one time in three) a toy block.
        self.toy = (rng.uniform() < 1/3)
        eff = GrouperConfig('toy', float(config.grouper.snr_threshold)) if self.toy else config.grouper.clone()

        # Where it comes from: the files' own block, or -c with a grouper-only file or a full
        # config. With --snr-threshold, the source block has a different threshold; with -c, the
        # files have no block or a different one. So ignoring the flag or the file changes the
        # result.
        u = rng.uniform()
        self.source_mode = 'the files' if (u < 0.4) else '-c grouper-only' if (u < 0.7) else '-c full config'
        src = eff.clone()
        self.threshold_flag = None
        if rng.uniform() < 0.4:
            self.threshold_flag = float(eff.snr_threshold)
            src.snr_threshold = float(eff.snr_threshold) * float(rng.choice([0.5, 0.75, 1.5, 2.0]))
            self.source_mode += ' + --snr-threshold'

        self.config_file = None
        if self.source_mode.startswith('the files'):
            self.file_grouper = src
        else:
            self.file_grouper = None if (rng.uniform() < 0.5) else _other_grouper(config, eff, rng)
            self.config_file = os.path.join(tmpdir, 'grouper_config.yml')
            if self.source_mode.startswith('-c grouper-only'):
                text = 'grouper:\n' + ''.join(f'    {line}\n' for line in src.to_yaml_string().splitlines())
            else:
                c = config.clone()          # a full config, whose other keys are ignored
                c.grouper = src
                c.time_sample_ms = 2 * c.time_sample_ms
                text = c.to_yaml_string() + '\n'
            with open(self.config_file, 'w') as f:
                f.write(text)

        file_config.grouper = self.file_grouper if (self.file_grouper is not None) else GrouperConfig()
        file_config.validate()

        self.effective = eff
        self.config = config.clone()
        self.config.grouper = eff
        self.config.beams_per_gpu = self.config.beams_per_batch = self.config.num_active_batches = 1
        self.config.validate()
        self.plan = DedispersionPlan(self.config, mega_ringbuf=False, gpu_kernels=False)

        # Data, and the files. Each beam: one or two files, the second abutting or after a gap.
        tau = float(eff.snr_threshold)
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
                (fn, stored) = self._write(rng, naming, file_config, beam_id, c, snr, tok)
                self.files[beam_id].append((fn, c, nchunks))
                all_files.append(fn)
                if (ifile > 0) and (gap == 0):
                    self.segments[-1].extend(snr, tok)     # abutting: the same segment
                else:
                    self.segments.append(_SegmentSpec(beam_id, c, snr, tok, stored))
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
        return (fn, stored)


def _random_bowtie_config(**kwargs):
    """A random config (DedispersionConfig.make_random(**kwargs)), with a random bowtie grouper."""
    config = DedispersionConfig.make_random(**kwargs)
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    config.grouper = GpuBowtieGrouper.make_random_config(plan)
    return config


def _other_grouper(config, eff, rng):
    """A valid grouper other than 'eff' (for the files, when -c replaces their block): a toy with
    another threshold, or a bowtie with other params (see _alternative_params())."""
    if rng.uniform() < 0.5:
        return GrouperConfig('toy', float(eff.snr_threshold) * float(rng.choice([0.5, 1.5])))
    alts = _alternative_params(config, rng)
    params = config.grouper.params
    params.update({k: v for (k, v) in alts.items() if k != 'snr_threshold'})
    return GrouperConfig('bowtie', float(config.grouper.snr_threshold), params)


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
    tau = np.float32(case.effective.snr_threshold)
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


def _check_no_grouper_refused(case):
    """With no -c, files that have no grouper are refused, and the message names -c."""
    try:
        open_inputs(case.paths)
    except ValueError as e:
        assert ('-c' in str(e)) and ('grouper' in str(e)), str(e)
        return
    raise AssertionError('open_inputs() should have refused files with no grouper')


def _check_unknown_type_refused(case, rng):
    """A grouper of an unknown type is refused, and the message lists the known types."""
    name = 'nope_' + str(int(rng.integers(1000)))
    gc = GrouperConfig(name, 9.0, {'x': 1})
    try:
        open_inputs(case.paths, gc)
    except ValueError as e:
        assert all(w in str(e) for w in (name, 'bowtie', 'toy')), str(e)
        return
    raise AssertionError(f'open_inputs() should have refused grouper type {name!r}')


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
        open_inputs([fn, fn2], case.effective)
    except ValueError as e:
        assert ('overlap' in str(e)) and (fn in str(e)) and (fn2 in str(e)), str(e)
    else:
        raise AssertionError('open_inputs() should have refused overlapping files')
    finally:
        shutil.rmtree(d)


def expected_chunk_line(label, ichunk, lists, show_beam, flush):
    """The chunk line that a grouper prints with print_chunks ("Chunk lines" in
    include/pirate/GpuGrouperBase.hpp), rebuilt in python from the chunk's lists (in hand-off
    order). 'label' is e.g. 'beam 100' or 'beamset 0'; 'show_beam' adds the strongest event's beam
    id (a grouper with several beams); 'flush' marks a chunk that flush() processed."""

    csm = [float(x) for ev in lists for x in ev.coarse_snr_max]
    line = f'{label}  chunk {ichunk}  coarse_snr_max ' + (f'{max(csm):6.2f}' if csm else '  none')
    line += f'  events {sum(ev.size for ev in lists)}'

    best = None     # (list, index): the largest S/N, the first one if tied
    for ev in lists:
        for i in range(ev.size):
            if (best is None) or (ev.snrs[i] > best[0].snrs[best[1]]):
                best = (ev, i)

    if best is not None:
        (ev, i) = best
        line += (f'  best: snr {ev.snrs[i]:.2f}  dm {ev.dms[i]:.1f}  width {ev.widths_ms[i]:.2f} ms'
                 f'  band {ev.subband_freqs_lo_MHz[i]:.1f}-{ev.subband_freqs_hi_MHz[i]:.1f} MHz')
        if show_beam:
            line += f'  beam {ev.beam_ids[i]}'

    return line + ('  (flush)' if flush else '')


def _check_cli(case, oracle, dropped, verbose, event_file):
    """Runs run_offline_grouper() (the CLI function), and checks every line it prints against the
    oracle's lists: the header (including where the grouper params come from), per segment a line
    and the grouper's chunk lines (with -v, each followed by its event lines), and the totals line.
    With 'event_file', checks the line that names it, and the file: the oracle's lists with their
    beam indices remapped, and the metadata. 'dropped' is the oracle's count of the bowtie's
    dropped events, per segment."""

    with _CaptureFd(1) as cap:
        run_offline_grouper(case.paths, config_file=case.config_file, snr_threshold=case.threshold_flag,
                            verbose=verbose, event_file=event_file)
    lines = cap.text.splitlines()

    # Header: the type, every param, and where they come from.
    eff = case.effective
    flagged = (case.threshold_flag is not None)
    source = 'the files' if (case.config_file is None) else case.config_file
    items = [f'snr_threshold {eff.snr_threshold}' + (' (from --snr-threshold)' if flagged else '')]
    items += [f'{k} {v}' for (k, v) in eff.params.items()]
    where = f'from {source}' + (', except snr_threshold' if flagged else '')
    desc = f"type {eff.type}, {', '.join(items)} ({where})"
    assert lines[0].startswith('offline_grouper: ') and lines[0].endswith(f'grouper: {desc}'), (lines[0], desc)

    # Per segment: its line, then one chunk line per call (and with -v, the call's events).
    pos = 1
    for (sp, lists) in zip(case.segments, oracle):
        nf = f"{sp.nfiles} file" + ('s' if (sp.nfiles > 1) else '')
        want = f'beam {sp.beam_id}: chunks {sp.ichunk_first}..{sp.ichunk_first + sp.nchunks - 1} ({nf})'
        assert lines[pos] == want, (lines[pos], want)
        pos += 1
        for (k, ev) in enumerate(lists):
            want = expected_chunk_line(f'beam {sp.beam_id}', ev.ichunk, [ev], False, k >= sp.nchunks)
            assert lines[pos] == want, (lines[pos], want)
            pos += 1
            if verbose:
                for i in range(ev.size):
                    assert lines[pos].startswith(f'    snr {ev.snrs[i]:5.2f}  dm {ev.dms[i]:.2f}  '), lines[pos]
                    assert f'  fpga {ev.fpga_timestamps[i]}  utc ' in lines[pos], lines[pos]
                    pos += 1

    all_lists = [(sp, ev) for (sp, lists) in zip(case.segments, oracle) for ev in lists]
    nevents = sum(ev.size for (sp, ev) in all_lists)
    nflush = sum(len(lists) - sp.nchunks for (sp, lists) in zip(case.segments, oracle))
    d = '' if case.toy else f' ({sum(dropped)} dropped by max_events_per_beam)'
    want = f'total: {len(all_lists)} chunk lines ({nflush} flush), {nevents} events{d}; strongest: '
    assert lines[pos].startswith(want), (lines[pos], want)
    if nevents > 0:
        best = max(float(ev.snrs[i]) for (sp, ev) in all_lists for i in range(ev.size))
        assert lines[pos][len(want):].startswith(f'snr {best:.2f}, '), lines[pos]
    else:
        assert lines[pos].endswith('strongest: none'), lines[pos]
    pos += 1

    if event_file is not None:
        assert lines[pos] == f'wrote {event_file} ({len(all_lists)} lists)', lines[pos]
        pos += 1
        _check_event_file(case, oracle, dropped, event_file)

    assert pos == len(lines), f'{len(lines) - pos} unexpected lines after the totals line'


def _check_event_file(case, oracle, dropped, event_file):
    """The event file of run_offline_grouper(): the oracle's lists, with beam index k for the k-th
    beam (case.beam_ids, sorted), and the standard entries and 'segments' table ('dropped': the
    oracle's dropped events, per segment)."""

    from ..event_file import read_event_lists

    (got, md) = read_event_lists(event_file)
    os.remove(event_file)

    index = {b: k for (k, b) in enumerate(case.beam_ids)}
    want = []
    for (sp, lists) in zip(case.segments, oracle):
        for ev in lists:
            ev2 = ev.without_coverage()
            ev2.set_coverage(ev.ichunk, index[sp.beam_id], index[sp.beam_id] + 1,
                             ev.coarse_snr_max if (ev.coarse_snr_max.size > 0) else None)
            want.append(ev2)
    assert len(got) == len(want), (len(got), len(want))
    for (k, (a, b)) in enumerate(zip(got, want)):
        assert a == b, f'event file, list {k}:\n  got:\n{a}\n  expected:\n{b}'

    assert md['coverage_beam_ids'] == case.beam_ids, (md['coverage_beam_ids'], case.beam_ids)
    assert md['timing'] == case.timing, (md['timing'], case.timing)
    assert (md['xengine_metadata_yaml'] is not None) == all(sp.xmd_stored for sp in case.segments), md['xengine_metadata_yaml']
    if md['xengine_metadata_yaml'] is not None:
        xmd = XEngineMetadata.from_yaml_string(md['xengine_metadata_yaml'])
        assert list(xmd.beam_ids) == case.beam_ids, (list(xmd.beam_ids), case.beam_ids)
    assert DedispersionConfig.from_yaml_string(md['config_yaml']).grouper.to_yaml_string() == case.effective.to_yaml_string()

    # The snrmap files were written with ichunk_producer_start = their first chunk.
    starts = set(sp.ichunk_first for sp in case.segments)
    assert md['ichunk_producer_start'] == (starts.pop() if (len(starts) == 1) else None), md['ichunk_producer_start']

    want_segments = []
    for (sp, lists, nd) in zip(case.segments, oracle, dropped):
        seg = dict(beam_id=sp.beam_id, ichunk_first=sp.ichunk_first, nchunks=sp.nchunks,
                   flush_nchunks=len(lists) - sp.nchunks, ichunk_producer_start=sp.ichunk_first)
        if not case.toy:
            seg['events_dropped'] = nd
        want_segments.append(seg)
    assert md['segments'] == want_segments, (md['segments'], want_segments)
