"""Randomized test of 'run offline_dedisperser' (pirate_frb/run_offline_dedisperser.py), run by 'test --snrmap'.

Each iteration writes a small random acqdir to a temporary directory: 1-3 beams, each with 1-4
chunks of Gaussian noise (AssembledFrame.randomize()), starting at the same chunk or not. With a
small random config, it runs run_offline_dedisperser() on it with a grouper (the bowtie, or one
time in three the toy, with a low threshold so that noise makes events), from the config's own
block or from -c, sometimes with -t, and always with --snrmap-dir and -e. Then it replays the
snrmap files with run_offline_grouper(), with -e but without -c or -t (so with the grouper that
the files record, which must be the one that ran), and checks that:

  - the two commands print the same chunk lines (the grouper's, one per beam and call chunk), the
    same event lines (with -v), and the same totals line;
  - they write the same event file: the same lists, standard entries (config, combined X-engine
    metadata, coverage_beam_ids, timing, ichunk_producer_start) and segments table.

The replay itself is checked against oracles by test_offline_grouper, so together the two tests
check the dedisperser's grouper. The header line is checked too.

Sometimes it also runs with -G (no grouper), whose 'snr_max' lines must equal the largest
coarse_snr of each chunk in the snrmap files; and checks the refusals that come before any GPU
work (an event file that exists or is inside the acqdir, -G with -t or -e, a config with no
grouper and no -c).
"""

import os
import re
import shutil
import tempfile

import numpy as np

from ..utils import atomic_print
from .. import DedispersionConfig, DedispersionPlan, GrouperConfig
from ..core import AssembledFrame, XEngineMetadata
from ..kernels import GpuBowtieGrouper
from ..event_file import read_event_lists
from ..SnrMapFile import SnrMapFile
from ..run_offline_dedisperser import run_offline_dedisperser
from ..make_grouper import grouper_description
from ..run_offline_grouper import run_offline_grouper
from .test_sifter_client import _CaptureFd


def test_offline_dedisperser(iteration):
    tmpdir = tempfile.mkdtemp(prefix='pirate_test_offline_dedisperser_')
    try:
        _test_offline_dedisperser(iteration, tmpdir)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _test_offline_dedisperser(iteration, tmpdir):
    rng = np.random.default_rng(np.random.randint(1 << 31))
    case = _Case(rng, tmpdir)
    refusals = _check_refusals(case, rng)

    # The dedisperser, with the grouper, --snrmap-dir and -e.
    verbose = bool(rng.uniform() < 0.3)
    snrmap_dir = os.path.join(tmpdir, 'snrmaps')
    (ev_d, ev_g) = (os.path.join(tmpdir, 'events_d.npz'), os.path.join(tmpdir, 'events_g.npz'))
    with _CaptureFd(1) as cap:
        run_offline_dedisperser(case.acqdir, case.config_path, snrmap_dir=snrmap_dir, grouper_file=case.config_file,
                                snr_threshold=case.threshold_flag, event_file=ev_d, verbose=verbose)
    lines_d = cap.text.splitlines()

    # The header: the beams, the chunk range, and the grouper with its source.
    # (The params are in the order of the yaml that the command reads.)
    if case.config_file is None:
        (gc, source) = (DedispersionConfig.from_yaml(case.config_path).grouper, 'the config')
    else:
        (gc, source) = (GrouperConfig.from_yaml_file(case.config_file), case.config_file)
    if case.threshold_flag is not None:
        gc.snr_threshold = case.threshold_flag
    assert gc.to_yaml_string() == case.effective.to_yaml_string(), (gc, case.effective)
    desc = grouper_description(gc, source, case.threshold_flag is not None)
    want = (f"offline_dedisperser: {len(case.beam_ids)} beam(s) ({' '.join(map(str, case.beam_ids))}) in {case.acqdir},"
            f" chunks {min(case.first.values())}..{max(case.first[b] + case.nchunks[b] - 1 for b in case.beam_ids)};"
            f" grouper: {desc}")
    assert lines_d[0] == want, (lines_d[0], want)

    # Each snrmap file records the grouper that ran (whatever -c and -t said).
    for name in sorted(os.listdir(snrmap_dir)):
        stored = SnrMapFile(os.path.join(snrmap_dir, name)).config.grouper
        assert stored.to_yaml_string() == case.effective.to_yaml_string(), (name, stored, case.effective)

    # The replay of the snrmap files, with the grouper they record (no -c or -t).
    with _CaptureFd(1) as cap:
        run_offline_grouper([snrmap_dir], verbose=verbose, event_file=ev_g)
    lines_g = cap.text.splitlines()

    # The same chunk lines, event lines and totals line. (The other lines differ: the headers,
    # and the per-beam lines.)
    keep = lambda lines: [x for x in lines if re.match(r'beam \d+  chunk ', x) or x.startswith('    snr ') or x.startswith('total: ')]
    (kd, kg) = (keep(lines_d), keep(lines_g))
    assert kd == kg, 'the chunk lines differ:\n  offline_dedisperser:\n' + '\n'.join(kd) + '\n  offline_grouper:\n' + '\n'.join(kg)
    nchunk_lines = sum(1 for x in kd if x.startswith('beam '))
    assert nchunk_lines == sum(case.nchunks.values()) + _nflush(kd), (nchunk_lines, case.nchunks)

    # The same event files.
    (lists_d, md_d) = read_event_lists(ev_d)
    (lists_g, md_g) = read_event_lists(ev_g)
    assert len(lists_d) == len(lists_g) == nchunk_lines, (len(lists_d), len(lists_g), nchunk_lines)
    for (k, (a, b)) in enumerate(zip(lists_d, lists_g)):
        assert a == b, f'event files, list {k}:\n  offline_dedisperser:\n{a}\n  offline_grouper:\n{b}'
    (md_d.pop('provenance'), md_g.pop('provenance'))
    assert md_d == md_g, (md_d, md_g)
    assert md_d['coverage_beam_ids'] == case.beam_ids, (md_d['coverage_beam_ids'], case.beam_ids)
    assert md_d['timing'] == case.timing, (md_d['timing'], case.timing)
    assert md_d['xengine_metadata_yaml'] is not None
    assert [s['beam_id'] for s in md_d['segments']] == case.beam_ids
    assert DedispersionConfig.from_yaml_string(md_d['config_yaml']).grouper.to_yaml_string() == case.effective.to_yaml_string()
    nevents = sum(ev.size for ev in lists_d)

    # -G: each chunk's largest coarse_snr, from the snrmap files.
    no_grouper = 'not run'
    if rng.uniform() < 0.3:
        with _CaptureFd(1) as cap:
            run_offline_dedisperser(case.acqdir, case.config_path, no_grouper=True)
        got = [x for x in cap.text.splitlines() if re.match(r'beam \d+  chunk ', x)]
        want = []
        for b in case.beam_ids:
            f = SnrMapFile(os.path.join(snrmap_dir, f'snrmap_beam{b}_chunk{case.first[b]}.asdf'))
            for c in range(f.nchunks):
                x = max(float(np.max(f.coarse_snr(t)[c])) for t in range(f.ntrees))
                want.append(f'beam {b}  chunk {f.ichunk_first + c}  snr_max {x:6.2f}')
        assert got == want, 'the -G lines differ:\n  got:\n' + '\n'.join(got) + '\n  expected:\n' + '\n'.join(want)
        assert not any(x.startswith('total: ') for x in cap.text.splitlines())
        no_grouper = 'ok'

    atomic_print(f'test_offline_dedisperser({iteration}): grouper={case.effective.type} (from {case.source_mode}),'
                 f' dtype={np.dtype(case.config.dtype).name}, nfreq={case.nfreq}, nt_in={case.nt_in},'
                 f' beams={len(case.beam_ids)}, chunks={sum(case.nchunks.values())}, lists={len(lists_d)},'
                 f' events={nevents}, verbose={verbose}, -G={no_grouper}, refusals={"+".join(refusals) or "none"}')


def _nflush(chunk_lines):
    return sum(1 for x in chunk_lines if x.endswith('  (flush)'))


class _Case:
    """A random acqdir (in 'tmpdir'/acq), config (written to a yaml file) and grouper.

    Attributes: config (the dedispersion config, with the grouper block that the yaml file has),
    config_path, effective (the grouper that runs), config_file (the -c file, or None),
    threshold_flag (-t, or None), source_mode, timing, beam_ids (sorted), first and nchunks (per
    beam: the first chunk and the chunk count), nfreq, nt_in, acqdir."""

    def __init__(self, rng, tmpdir):
        # A small config: at most 2**21 input samples per chunk, and small trees.
        while True:
            config = DedispersionConfig.make_random(max_toplevel_rank=8, single_beam=True, tspc_multiple=256)
            nfreq = sum(config.zone_nfreq)
            if nfreq * config.time_samples_per_chunk > 2**21:
                continue
            plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
            if sum(t.ndm_out * t.nt_out for t in plan.trees) <= 100000:
                break

        # Timing. OfflineDedisperser takes the sample time from the frames' metadata, so the
        # config's is set to match it.
        self.timing = {'seq_per_frb_time_sample': int(rng.integers(1, 513)),
                       'dt_ns_per_seq': int(rng.integers(1000, 10001)),
                       'unix_ns_at_seq_0': int(rng.integers(1, 2 * 10**18))}
        config.time_sample_ms = self.timing['dt_ns_per_seq'] * self.timing['seq_per_frb_time_sample'] / 1.0e6
        config = DedispersionConfig.from_yaml_string(config.to_yaml_string())
        plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)

        # The grouper that runs: a random bowtie, or the toy, with a low threshold.
        tau = float(rng.uniform(3.5, 6.0))
        if rng.uniform() < 1/3:
            eff = GrouperConfig('toy', tau)
        else:
            eff = GpuBowtieGrouper.make_random_config(plan)
            eff.snr_threshold = tau

        # Where it comes from: the config's block, or -c (the config then has no block, or the
        # other kind of grouper). With -t, the source block has a different threshold.
        src = eff.clone()
        self.threshold_flag = None
        self.source_mode = str(rng.choice(['the config', '-c']))
        if rng.uniform() < 0.4:
            self.threshold_flag = tau
            src.snr_threshold = tau * float(rng.choice([0.5, 1.5, 2.0]))
            self.source_mode += ' + -t'

        self.config_file = None
        if self.source_mode.startswith('the config'):
            config.grouper = src
        else:
            self.config_file = os.path.join(tmpdir, 'grouper.yml')
            with open(self.config_file, 'w') as f:
                f.write('grouper:\n' + ''.join(f'    {line}\n' for line in src.to_yaml_string().splitlines()))
            if rng.uniform() < 0.5:
                config.grouper = GrouperConfig('toy', 9.0) if (eff.type != 'toy') else GpuBowtieGrouper.make_random_config(plan)
            else:
                config.grouper = GrouperConfig()

        config.validate()
        self.config = config
        self.effective = eff
        self.config_path = os.path.join(tmpdir, 'config.yml')
        with open(self.config_path, 'w') as f:
            f.write(config.to_yaml_string() + '\n')

        # The acqdir: each beam's chunks, of Gaussian noise. The frames' metadata has every beam.
        self.nfreq = nfreq
        self.nt_in = config.time_samples_per_chunk
        self.beam_ids = sorted(int(b) for b in rng.choice(1 << 16, size=int(rng.integers(1, 4)), replace=False))
        xmd = XEngineMetadata.make_fiducial(list(config.zone_nfreq), list(config.zone_freq_edges), self.beam_ids, 1.0)
        xmd.beamset = int(rng.integers(0, 100))
        for (k, v) in self.timing.items():
            setattr(xmd, k, v)

        self.acqdir = os.path.join(tmpdir, 'acq')
        os.makedirs(self.acqdir)
        c0 = int(rng.integers(0, 4)) if (rng.uniform() < 0.3) else int(rng.integers(0, 10**6))
        same_start = (rng.uniform() < 0.5)
        (self.first, self.nchunks) = ({}, {})

        for b in self.beam_ids:
            self.first[b] = c0 if same_start else (c0 + int(rng.integers(0, 3)))
            self.nchunks[b] = int(rng.integers(1, 5))
            for tci in range(self.first[b], self.first[b] + self.nchunks[b]):
                frame = AssembledFrame.make_uninitialized(xmd, ntime=self.nt_in, beam_id=b, time_chunk_index=tci)
                frame.randomize(normalize=True, gaussian=True)
                frame.write_asdf(os.path.join(self.acqdir, f'frame_b{b}_t{tci}.asdf'))


def _check_refusals(case, rng):
    """Some of the refusals that come before any GPU work. Returns their names."""

    done = []

    def expect(exc_type, words, **kwargs):
        try:
            run_offline_dedisperser(case.acqdir, case.config_path, grouper_file=case.config_file, **kwargs)
        except exc_type as e:
            assert all(w in str(e) for w in words), (words, str(e))
        else:
            raise AssertionError(f'run_offline_dedisperser({kwargs}) should have raised {exc_type.__name__}')

    if rng.uniform() < 0.2:
        path = os.path.join(os.path.dirname(case.acqdir), 'exists.npz')
        with open(path, 'w') as f:
            f.write('x\n')
        expect(FileExistsError, ['exists.npz'], event_file=path)
        os.remove(path)
        done.append('event file exists')

    if rng.uniform() < 0.2:
        expect(ValueError, ['must not be in'], event_file=os.path.join(case.acqdir, 'events.npz'))
        done.append('event file in acqdir')

    if (rng.uniform() < 0.2) and (case.config_file is None):
        kwargs = dict(snr_threshold=9.0) if (rng.uniform() < 0.5) else dict(event_file=os.path.join(os.path.dirname(case.acqdir), 'e.npz'))
        expect(ValueError, ['no_grouper'], no_grouper=True, **kwargs)
        done.append('-G with ' + ('-t' if ('snr_threshold' in kwargs) else '-e'))

    if (rng.uniform() < 0.2) and (case.config_file is not None) and not case.config.has_grouper():
        try:
            run_offline_dedisperser(case.acqdir, case.config_path)
        except ValueError as e:
            assert ('-c' in str(e)) and ('-G' in str(e)), str(e)
        else:
            raise AssertionError('a config with no grouper (and no -c) should have been refused')
        done.append('no grouper')

    return done
