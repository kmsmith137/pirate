"""Test of pipeline files: Pipeline.read_yaml_file(), and what it is made of.

Dispatched from ``python -m pirate_frb test --cfrb``. Needs a GPU.

Every iteration draws a random pipeline (test_chime_pipeline_runner.random_chain(), sometimes with a mask filler, and sometimes
with BonsaiSnrmapWeights and ChimeDedisperser at the end), and writes it to a pipeline file. Random transforms, at any depth, go to files of their
own, in random directories, which are included. Then:

  - the pipeline that is read has the transforms and the parameters that were written, and so does its clone();
  - it can be initialized with the plan from make_plan(), and its transforms then have the right sample length, seed and dedispersion config;
  - its yaml form, written to a single file, gives the same pipeline.

On iteration 0 also the errors, each identified by its message; and import_transform_file(), with a file that has two
transforms: RunningVariance, which publishes a running average of the variance per channel, and DumpGlobal, which writes a
global to disk. The pipeline runs on a few chunks, and the numbers on disk are compared with numpy.
"""

import os
import shutil
import sys
import tempfile
import textwrap

import numpy as np

from . import MsgpackFile, BonsaiMaskFiller, BonsaiSnrmapWeights, ChimePipelineRunner
from ..vibe_coded import ChimeDedisperser, Pipeline, PythonTransform
from ..pirate_pybind11 import DedispersionConfig
from ..utils import atomic_print
from ..vibe_coded.testutils import default_rng as _default_rng, expect_raise, init_context
from ..vibe_coded.utils import _registered_transforms, import_transform_file, register_transform, yaml_string


@register_transform
class ToyUsesDetrender(PythonTransform):
    """A transform that needs the splines of the detrender, and does nothing."""

    def __init__(self, params):
        super().__init__(params)
        if params.detrender_nt_node == 0:
            raise ValueError("ToyUsesDetrender: 'detrender_nt_node' is missing")

    def launch_inner(self, ctx):
        pass

    def to_yaml_dict(self):
        return {'class_name': 'ToyUsesDetrender'}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, [])
        return cls(params)


def _scratch_dir():
    from .test_msgpack_file import _SCRATCH_DIR
    return tempfile.mkdtemp(prefix=f'pirate_pf_{os.getpid()}_', dir=_SCRATCH_DIR)


def _write_with_includes(rng, d, tmp):
    """Writes the dict of a pipeline to a file in the directory 'tmp', and random transforms to other files. Returns (filename, number of files)."""

    pinclude = rng.choice([0, 0.3, 1])
    nfiles = 0

    def write(d, dirname):
        nonlocal nfiles
        filename = os.path.join(dirname, f'file{nfiles}.yml')
        nfiles += 1
        os.makedirs(dirname, exist_ok=True)
        text = f'# {d["class_name"]}\n' + yaml_string(split(d, dirname))
        with open(filename, 'w') as f:
            f.write(text)
        return filename

    def split(d, dirname):
        if 'transforms' not in d:
            return d
        out = []
        for t in d['transforms']:
            if rng.uniform() < pinclude:
                other = os.path.join(tmp, *(['a', 'b'][:int(rng.integers(3))]))
                filename = write(t, other)
                out.append({'include': filename if (rng.uniform() < 0.2) else os.path.relpath(filename, dirname)})
            else:
                out.append(split(t, dirname))
        return {**d, 'transforms': out}

    return (write(d, os.path.join(tmp, 'pipelines')), nfiles)


def _check_random_pipeline(rng, tmp):
    """One random pipeline (see the module docstring). Returns a summary string."""
    from .test_chime_offline_dedisperser import random_search_config, random_search_nbins
    from .test_chime_pipeline_runner import append_filler, random_chain, random_filler, random_postpadding_files

    (dd, nfreq_coarse, nupfreq, nt_coarse, fpch) = random_search_config(rng)
    nt = 16 * nt_coarse
    G = (1, nfreq_coarse * nupfreq, nfreq_coarse, fpch * nt, nt * random_postpadding_files(rng, fpch))
    chain = random_chain(rng, *G[1:])
    if rng.uniform() < 0.7:
        chain = append_filler(chain, random_filler(rng, chain)[0])
    seed = chain.params.seed
    transforms = chain.to_yaml_dict()['transforms']
    splines = (0, 0)
    if rng.uniform() < 0.5:
        splines = (int(rng.integers(1, 1000)), int(rng.integers(1, 10)))
        transforms.insert(int(rng.integers(0, len(transforms) + 1)), {'class_name': 'ToyUsesDetrender'})
    search = (rng.uniform() < 0.5)
    if search:
        transforms.append({'class_name': 'BonsaiSnrmapWeights', 'nfreq_bins': int(rng.integers(1, min(16, G[1]) + 1)),
                           'nbins': random_search_nbins(rng, dd)})
        has_variance = bool(rng.uniform() < 0.5)
        transforms.append({'class_name': 'ChimeDedisperser', 'unweighted_dd_variance': has_variance})

    d = {'class_name': 'Pipeline', 'nt_unpadded': G[3], 'nt_postpadding': G[4]}
    if splines != (0, 0):
        (d['detrender_nt_node'], d['detrender_nfreq_intervals']) = splines
    if seed:
        d['seed'] = seed
    d['transforms'] = transforms
    tag = f'test_pipeline_files:\n{yaml_string(d)}'

    (filename, nfiles) = _write_with_includes(rng, d, tmp)
    read = lambda filename=filename, **kw: Pipeline.read_yaml_file(filename, **kw)
    p = read()
    single = os.path.join(tmp, 'single.yml')
    p.write_yaml_file(single)
    assert 'include' not in open(single).read(), tag

    for q in (p, p.clone(), read(single)):
        assert q.to_yaml_dict() == d, f'{tag}\n{q.to_yaml_dict()}'
        assert not q.is_initialized and (q.nt_unpadded, q.nt_postpadding) == G[3:], tag
        assert (q.params.seed, q.params.detrender_nt_node, q.params.detrender_nfreq_intervals) == (seed, *splines), tag
        assert (q is p) or not any(t1 is t2 for (t1, t2) in zip(q.transforms, p.transforms)), tag

    # Another seed.
    new_seed = int(rng.integers(1, 1 << 62))
    if seed == 0:
        expect_raise(ValueError, read, seed=new_seed, match='a seed was given, but the file has none')
    else:
        q = read(seed=new_seed)
        assert q.params.seed == new_seed and q.to_yaml_dict() == {**d, 'seed': new_seed}, tag
        expect_raise(ValueError, read, seed=0, match='must not be 0')

    # The plan has the kernels if there is a dedisperser. Without a mask filler, or without unweighted_dd_variance, BonsaiSnrmapWeights has
    # no input, so the pipeline can't be initialized. Then the two search transforms are left out.
    plan = p.make_plan(dd, input_freq_descending=True)
    assert (plan.mega_ringbuf is not None, plan.gpu_kernels, plan.input_freq_descending) == (search, search, True), tag
    assert plan.config.to_yaml_string() == dd.to_yaml_string(), tag
    if search:
        has_filler = any(isinstance(t, BonsaiMaskFiller) for t in p.transforms)
        if not (has_filler and has_variance):
            expect_raise(RuntimeError, init_context, p, plan, match=("'unweighted_dd_variance_0'" if has_filler else "'V'"))
            p = Pipeline(p.clone().transforms[:-2])
    init_context(p, plan)
    assert (p.nbeams, p.nfreq, p.nfreq_coarse, p.nt_unpadded, p.nt_postpadding) == G, tag
    for q in (p, p.clone()):
        assert q.to_yaml_dict() == {**d, 'transforms': transforms[:len(p.transforms)]}, tag
    assert not p.clone().is_initialized, tag
    for t in p.transforms:
        if isinstance(t, BonsaiMaskFiller):
            assert (t.dt_sample, t.seed) == (float(dd.time_sample_ms) * 1e-3, seed), tag
        if isinstance(t, (BonsaiSnrmapWeights, ChimeDedisperser)):
            assert t.dedispersion_plan.config.to_yaml_string() == dd.to_yaml_string(), tag
        if isinstance(t, ChimeDedisperser):
            assert t.unweighted_dd_variance is has_variance, tag

    return f'{[t["class_name"] for t in transforms]}, {nfiles} files'


def _check_errors(tmp):
    """Every error in a pipeline file and in the files that it includes, by its message."""
    from ..vibe_coded.test_chime_dedisperser_kernels import CHIME_CONFIG_YAML

    def write(name, text):
        with open(os.path.join(tmp, name), 'w') as f:
            f.write(text)
        return os.path.join(tmp, name)

    good = textwrap.dedent("""\
        class_name: Pipeline
        nt_unpadded: 4096
        nt_postpadding: 0
        seed: 5
        transforms:
        - include: r.yml
        - {class_name: RfiMaskExtractor}
        - {class_name: BonsaiMaskFiller, variance_timescale: 200.0, reweighting_timescale: 400.0}
        """)
    good_rfi = 'class_name: RfiMaskPipeline\ntransforms:\n- {class_name: GpuBadChannelMask, mask_ranges: [[500.0, 520.0]]}\n'

    def read(text=good, rfi=good_rfi):
        write('r.yml', rfi)
        return Pipeline.read_yaml_file(write('p.yml', text))

    assert len(read().transforms) == 3

    def bad(old, new, match, exc=ValueError):
        """The pipeline file with 'old' replaced by 'new' is refused. The message starts with the filename."""
        assert good.count(old) == 1
        expect_raise(exc, read, good.replace(old, new), match=match)
        try:
            read(good.replace(old, new))
        except exc as e:
            assert str(e).startswith(tmp), str(e)

    # The root of the file.
    bad('class_name: Pipeline', 'class_name: RfiMaskPipeline', "expected a pipeline, which has 'class_name: Pipeline' at the root, got class_name 'RfiMaskPipeline'")
    bad('class_name: Pipeline\n', '', "p.yml: expected a yaml file that describes a pipeline or a transform, with 'class_name' at the root")
    bad('nt_postpadding: 0\n', '', "missing ['nt_postpadding']")
    bad('nt_postpadding: 0\n', 'nt_postpadding: 0\nnfreq: 7\n', "unexpected ['nfreq']")
    bad('nt_unpadded: 4096', 'nt_unpadded: 4096.0', 'nt_unpadded must be an integer')
    bad('nt_unpadded: 4096', 'nt_unpadded: true', 'nt_unpadded must be an integer')
    bad('nt_postpadding: 0', 'nt_postpadding: -32', 'nt_postpadding must be an integer >= 0')
    bad('seed: 5', 'seed: -1', 'p.yml: seed must be an integer')
    bad('seed: 5', 'seed: 0', 'p.yml: seed must not be 0')
    bad('seed: 5\n', '', "p.yml: transforms[2]: BonsaiMaskFiller: the parameter 'seed' is missing", exc=RuntimeError)
    bad('seed: 5\n', 'seed: 5\ndetrender_nt_node: 512\n', "'detrender_nt_node' and 'detrender_nfreq_intervals' must be given together")
    bad('seed: 5\n', 'seed: 5\ndetrender_nt_node: 512\ndetrender_nfreq_intervals: 0\n', 'detrender_nfreq_intervals must be an integer >= 1')
    bad(good[good.index('transforms:'):], 'transforms: []\n', 'non-empty list')
    bad('transforms:', 'transforms: [', 'p.yml: not valid yaml')
    expect_raise(ValueError, read, 'just text', match='p.yml: expected a yaml file')
    expect_raise(ValueError, Pipeline.from_yaml_dict, None, match='expected a pipeline')

    # Includes.
    R = '- include: r.yml\n'
    bad(R, '- {include: r.yml, x: 1}\n', "p.yml: expected 'include: FILENAME', without other keys")
    bad(R, '- {include: null}\n', "p.yml: expected 'include: FILENAME'")
    bad(R, '- include: p.yml\n', 'p.yml: the file includes itself')
    expect_raise(ValueError, read, rfi=good_rfi + '- include: p.yml\n', match='p.yml: the file includes itself')
    expect_raise(FileNotFoundError, read, good.replace(R, '- include: nothing.yml\n'), match='p.yml: no such file: ')
    expect_raise(ValueError, read, rfi='- {class_name: RfiMaskExtractor}\n', match='r.yml: expected a yaml file')
    expect_raise(ValueError, read, rfi='class_name: {', match='r.yml: not valid yaml')
    expect_raise(ValueError, read, rfi=good, match='r.yml: the file includes itself')
    pipeline = good.replace(R, '')
    expect_raise(ValueError, read, rfi=pipeline, match='transforms[0] (Pipeline): a Pipeline can only be at the root')
    bad(R, R + R.replace('include: r.yml', '{class_name: Pipeline, transforms: [{class_name: RfiMaskExtractor}]}'), 'transforms[1] (Pipeline): a Pipeline can only be')
    expect_raise(ValueError, Pipeline.from_yaml_dict, {'class_name': 'Pipeline', 'nt_unpadded': 4096, 'nt_postpadding': 0, 'transforms': [{'include': 'r.yml'}]},
                  match="an 'include' only works in a yaml file")

    # The position of a mistake: in an included file, and in the parameters of the C++ and python classes.
    expect_raise(ValueError, read, rfi=good_rfi + '- {class_name: GpuBadChannelMask, mask_range: []}\n',
                  match='p.yml: transforms[0] (RfiMaskPipeline): transforms[1]: GpuBadChannelMask.from_yaml_dict: missing key(s)')
    expect_raise(ValueError, read, rfi=good_rfi + 'nt_unpadded: 4096\n', match='belong at the root of a pipeline file')
    ext = '- {class_name: BonsaiSnrmapWeights, nfreq_bins: 16, nbins: 8}\n- {class_name: ChimeDedisperser%s}\n'
    for value in ('"false"', '1', 'null'):
        expect_raise(ValueError, read, good + ext % f', unweighted_dd_variance: {value}', match='unweighted_dd_variance must be true or false')
    expect_raise(ValueError, read, good + ext % '', match="missing key(s) ['unweighted_dd_variance']")

    # The numbers of beams and batches are those of the dedispersion config. The rules for the config are tested in vibe_coded/test_pipeline.py.
    for (n, ngpu, active) in ((2, 2, 1), (2, 4, 1), (1, 3, 2)):
        config = DedispersionConfig.from_yaml_string(CHIME_CONFIG_YAML['dedisperser_nosb.yml'])          # 4096 samples per chunk
        (config.beams_per_batch, config.beams_per_gpu, config.num_active_batches) = (n, ngpu, active)
        p = read()
        init_context(p, p.make_plan(config, input_freq_descending=True))
        assert (p.nbeams, p.nbatches, p.num_active_batches) == (n, ngpu // n, active)

    # import_transform_file().
    path = list(sys.path)
    try:
        expect_raise(ValueError, import_transform_file, write('numpy.py', 'x = 1\n'), match='gives another module')
        expect_raise(ValueError, import_transform_file, write(f'pirate_pf_{os.getpid()}_a.py', 'from pirate_frb.vibe_coded import Pipeline\n'),
                      match='has no transform class with the decorator')
        toy = 'from pirate_frb.vibe_coded import PythonTransform\nclass Toy(PythonTransform): pass\n'
        expect_raise(ValueError, import_transform_file, write(f'pirate_pf_{os.getpid()}_c.py', toy), match='has no transform class with the decorator')
        expect_raise(ValueError, import_transform_file, write('x.txt', 'x = 1\n'), match='NAME.py')
        expect_raise(FileNotFoundError, import_transform_file, os.path.join(tmp, 'nothing.py'), match='no such file')
    finally:
        sys.path[:] = path


_MODULE_TEXT = '''
import cupy as cp
import numpy as np
from pirate_frb.vibe_coded import PythonTransform
from pirate_frb.vibe_coded.utils import register_transform


@register_transform
class RunningVariance(PythonTransform):
    def __init__(self, params, tau):
        super().__init__(params)
        self.tau = float(tau)           # in chunks

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['tau'])
        return cls(params, d['tau'])

    def initialize_inner(self, ctx):
        self.pa_avg = self.create_array(ctx, 'avg', (self.nfreq,), 'float32', is_global=False, persistent=True)
        self.pa_V = self.create_array(ctx, 'running_variance', (self.nfreq,), 'float32', is_global=True, persistent=False)

    def launch_inner(self, ctx):
        intensity = ctx.intensity
        v = cp.var(intensity[:, :, :self.nt_unpadded], axis=2)
        avg = ctx[self.pa_avg]
        avg += (v - avg) / self.tau
        ctx[self.pa_V][...] = avg


@register_transform
class DumpGlobal(PythonTransform):
    def __init__(self, params, array_name, outdir):
        super().__init__(params)
        (self.array_name, self.outdir) = (array_name, outdir)

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['array_name', 'outdir'])
        return cls(params, d['array_name'], d['outdir'])

    def initialize_inner(self, ctx):
        self.pa = self.attach_global(ctx, self.array_name)

    def launch_inner(self, ctx):
        np.save(f'{self.outdir}/{self.array_name}_{ctx.t0}.npy', ctx[self.pa].get())
'''


def _check_module(rng, tmp):
    """A pipeline with two transforms from a file (see the module docstring)."""
    from .test_msgpack_reader import TempMsgpackFiles
    from .test_chime_offline_dedisperser import random_search_config
    from .test_chime_pipeline_runner import decode_chunk, make_file_sequence

    (dd, nfreq_coarse, nupfreq, nt_coarse, fpch) = random_search_config(rng)
    (nfreq, nt) = (nfreq_coarse * nupfreq, 16 * nt_coarse)
    (tau, nchunks, ifile0) = (float(rng.uniform(1.0, 5.0)), 4, 8 * fpch)
    transforms = [{'class_name': 'RunningVariance', 'tau': tau}, {'class_name': 'DumpGlobal', 'array_name': 'running_variance', 'outdir': tmp}]
    d = {'class_name': 'Pipeline', 'nt_unpadded': fpch * nt, 'nt_postpadding': 0, 'transforms': transforms}
    expect_raise(ValueError, Pipeline.from_yaml_dict, d, match="unknown transform class_name 'RunningVariance'")

    name = f'pirate_pf_{os.getpid()}_b'
    with open(os.path.join(tmp, name + '.py'), 'w') as f:
        f.write(_MODULE_TEXT)
    path = list(sys.path)
    try:
        import_transform_file(os.path.join(tmp, name + '.py'))
    finally:
        sys.path[:] = path
        sys.modules.pop(name, None)

    pipeline = Pipeline.from_yaml_dict(d)
    files = make_file_sequence(rng, fpch * nchunks, nfreq_coarse, nupfreq, nt_coarse, ifile0)
    pipe = ChimePipelineRunner(pipeline, pipeline.make_plan(dd, input_freq_descending=True), 1.0, files[0].beam_id, ifile0 * nt, lambda ichunk, ctx: None)
    avg = np.zeros((1, nfreq))
    with TempMsgpackFiles(files, rng) as filenames:
        files = [MsgpackFile.read(f) for f in filenames]
        for c in files:
            pipe.put_file(c)
        for k in range(nchunks):
            (intensity, _) = decode_chunk(files[fpch*k : fpch*(k+1)], 1.0)
            avg += (np.var(intensity, axis=2, dtype=np.float64) - avg) / tau
            f = os.path.join(tmp, f'running_variance_{(ifile0 + fpch*k) * nt}.npy')
            assert np.allclose(np.load(f), avg, rtol=1e-4, atol=0), f'test_pipeline_files: chunk {k}: the global on disk is wrong'

    for c in ('RunningVariance', 'DumpGlobal'):       # so that the test can run again in this process
        del _registered_transforms[c]


def test_pipeline_files(iteration=0, rng=None):
    """One random pipeline; on iteration 0, also the errors, and transforms from a file (see the module docstring)."""
    rng = _default_rng(rng)
    tmp = _scratch_dir()
    try:
        s = _check_random_pipeline(rng, tmp)
        if iteration == 0:
            _check_errors(tmp)
            _check_module(rng, tmp)
            atomic_print(f'    test_pipeline_files: {s}')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
