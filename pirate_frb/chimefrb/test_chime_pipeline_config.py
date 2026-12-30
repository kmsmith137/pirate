"""Test of ChimePipelineConfig: a pipeline described by three yaml files.

Dispatched from ``python -m pirate_frb test --cfrb``. Needs a GPU.

Every iteration draws a random chain (test_chime_pipeline.random_chain(), sometimes with a mask filler, and sometimes
with BonsaiSnrmapWeights and ChimeDedisperser at the end), and writes it as the texts of the yaml files, with comments. If the
chain has an RfiMaskPipeline, it goes into an rfi file half of the time. Then:

  - the chain that build_chain() makes has the yaml form and the geometry that were written, and its transforms got the
    right sample length, seed and dedispersion config from the reader;
  - from_files() gives the texts exactly as they are in the files, with the defaults of the pipeline file (relative to its
    directory) or the files that are given, and with another seed.

On iteration 0 also the errors, each identified by its message; and load_module_classes(), with a file that has two
transforms: RunningVariance, which publishes a running average of the variance per channel, and DumpGlobal, which writes a
global to disk. The pipeline runs on a few chunks, and the numbers on disk are compared with numpy.
"""

import os
import shutil
import sys
import tempfile
import textwrap

import numpy as np

from . import (AssembledChunk, BonsaiMaskFiller, BonsaiSnrmapWeights, ChimeDedisperser, ChimePipeline, ChimePipelineConfig, GpuPythonTransform,
               PipelineContext)
from ..utils import atomic_print
from .test_pipeline import _expect_raise
from .testutils import ToyClockTransform, ToyStatefulTransform, default_rng as _default_rng
from .utils import load_module_classes, yaml_string


class ToyUsesDetrender(GpuPythonTransform):
    """A transform that needs the splines of the detrender, and does nothing."""

    def __init__(self, params):
        super().__init__(params)
        params.require_detrender('ToyUsesDetrender')

    def launch_checked(self, intensity, rfi_mask, ctx):
        pass

    def to_yaml_dict(self):
        return {'class_name': 'ToyUsesDetrender'}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, [])
        return cls(params)


TOY_CLASSES = [ToyStatefulTransform, ToyClockTransform, ToyUsesDetrender]


def write_pipeline_texts(rng, transforms, nt_unpadded, nt_postpadding, seed, defaults=(None, None), splines=(0, 0)):
    """Returns (pipeline_yaml, rfi_yaml), for a pipeline with the given transforms and seed.

    The transforms are a list of yaml dicts. The seed can be 0 or None, and the splines (nt_node, nfreq_intervals)
    can be (0, 0): then they are not in the file. If there is an RfiMaskPipeline
    among the transforms, it goes to an rfi file half of the time. Otherwise, rfi_yaml is None.
    'defaults' are the default filenames of the rfi and dedispersion files, or None."""

    (transforms, rfi_yaml) = (list(transforms), None)
    places = [i for (i, t) in enumerate(transforms) if t['class_name'] == 'RfiMaskPipeline']
    if places and (rng.uniform() < 0.5):
        rfi_yaml = '# An rfi file\n' + yaml_string(transforms[places[0]])
        transforms[places[0]] = {'class_name': 'RfiMaskPipeline'}

    name = lambda f: 'null' if (f is None) else f
    lines = ['# A pipeline file', 'class_name: ChimePipeline', '', 'default_files:']
    lines += ([] if (rfi_yaml is None) else [f'  rfi: {name(defaults[0])}   # a comment'])
    lines += [f'  dedispersion: {name(defaults[1])}', '', f'nt_unpadded: {nt_unpadded}', f'nt_postpadding: {nt_postpadding}']
    lines += ([] if (splines == (0, 0)) else [f'detrender_nt_node: {splines[0]}', f'detrender_nfreq_intervals: {splines[1]}'])
    lines += ([] if (not seed) else [f'seed: {seed}     # the seed: 17, for example'])
    return ('\n'.join(lines) + '\n\n' + yaml_string({'transforms': transforms}), rfi_yaml)


def make_pipeline_config(rng, transforms, nt_unpadded, nt_postpadding, seed, dedispersion_config):
    """The ChimePipelineConfig for a pipeline with these transforms (a list of yaml dicts)."""
    (pipeline_yaml, rfi_yaml) = write_pipeline_texts(rng, transforms, nt_unpadded, nt_postpadding, seed)
    return ChimePipelineConfig(pipeline_yaml, rfi_yaml, dedispersion_config.to_yaml_string())


def _scratch_dir():
    from .test_assembled_chunk import _SCRATCH_DIR
    return tempfile.mkdtemp(prefix=f'pirate_cpc_{os.getpid()}_', dir=_SCRATCH_DIR)


def _check_random_pipeline(rng, tmp):
    """One random pipeline (see the module docstring). Returns a summary string."""
    from .test_chime_offline_dedisperser import random_search_config
    from .test_chime_pipeline import append_filler, random_chain, random_filler, random_postpadding_chunks

    (dd, nfreq_coarse, nupfreq, nt_coarse, cpb) = random_search_config(rng)
    nt = 16 * nt_coarse
    G = (1, nfreq_coarse * nupfreq, nfreq_coarse, cpb * nt, nt * random_postpadding_chunks(rng, cpb))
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
        transforms.append({'class_name': 'BonsaiSnrmapWeights', 'nfreq_bins': int(rng.integers(1, min(16, G[1]) + 1)), 'nbins': 8})
        flags = {k: bool(rng.uniform() < 0.5) for k in ('output_variance', 'normalized_mean_square')}
        flags['normalized_mean_square'] &= (dd.num_primary_trees <= 5)      # with more, ChimeDedisperser refuses it
        transforms.append({'class_name': 'ChimeDedisperser', **flags})

    defaults = tuple(None if (rng.uniform() < 0.5) else f'defaults/{x}.yml' for x in ('rfi', 'dd'))
    (pipeline_yaml, rfi_yaml) = write_pipeline_texts(rng, transforms, G[3], G[4], seed, defaults, splines)
    dd_yaml = '# A dedispersion file\n' + dd.to_yaml_string() + '\n'
    tag = f'test_chime_pipeline_config:\n{pipeline_yaml}\n{rfi_yaml}'

    # The texts.
    config = ChimePipelineConfig(pipeline_yaml, rfi_yaml, dd_yaml)
    assert (config.pipeline_yaml, config.rfi_yaml, config.dedispersion_yaml) == (pipeline_yaml, rfi_yaml, dd_yaml)
    assert (config.nt_unpadded, config.nt_postpadding, config.seed) == (G[3], G[4], seed), tag
    assert (config.detrender_nt_node, config.detrender_nfreq_intervals) == splines, tag
    assert (config.nfreq, config.nfreq_coarse) == G[1:3], tag
    assert config.dedispersion_config.to_yaml_string() == dd.to_yaml_string()
    assert config.filenames == dict(pipeline=None, rfi=None, dedispersion=None)

    # The chain: a new one in every call.
    build = lambda **kw: config.build_chain(classes=TOY_CLASSES, **kw)
    (c1, c2) = (build(), build())
    assert c1 is not c2 and not any(t1 is t2 for (t1, t2) in zip(c1.transforms, c2.transforms))
    for c in (c1, c2):
        assert c.to_yaml_dict() == {'class_name': 'Pipeline', 'transforms': transforms}, f'{tag}\n{c.to_yaml_dict()}'
        assert (c.nt_unpadded, c.nt_postpadding) == G[3:], tag
        assert (c.params.seed, c.params.detrender_nt_node, c.params.detrender_nfreq_intervals) == (seed, *splines), tag

    # The plan has the kernels if there is a dedisperser. Without a mask filler, or without the output variance, the weights have no
    # input, so the chain can't be initialized. Then the two search transforms are left out.
    plan = config.build_plan(c1)
    assert (plan.mega_ringbuf is not None, plan.gpu_kernels, plan.input_freq_descending) == (search, search, True), tag
    assert plan.config.to_yaml_string() == dd.to_yaml_string(), tag
    if search and not any(isinstance(t, BonsaiMaskFiller) for t in c1.transforms):
        _expect_raise(RuntimeError, PipelineContext, c1, plan, match="'V'")
        c1 = build(ntransforms=len(transforms) - 2)
    if search and not flags['output_variance']:
        _expect_raise(RuntimeError, PipelineContext, build(), plan)       # BonsaiSnrmapWeights needs it
        c1 = build(ntransforms=len(transforms) - 2)
    PipelineContext(c1, plan)
    assert (c1.nbeams, c1.nfreq, c1.nfreq_coarse, c1.nt_unpadded, c1.nt_postpadding) == G, tag
    assert c1.to_yaml_dict()['transforms'] == transforms[:len(c1.transforms)], tag
    for t in c1.transforms:
        if isinstance(t, BonsaiMaskFiller):
            assert (t.dt_sample, t.seed) == (float(dd.time_sample_ms) * 1e-3, seed), tag
        if isinstance(t, (BonsaiSnrmapWeights, ChimeDedisperser)):
            assert t.config.to_yaml_string() == dd.to_yaml_string(), tag
        if isinstance(t, ChimeDedisperser):
            assert {k: getattr(t, k) for k in flags} == flags, tag

    n = int(rng.integers(1, len(transforms) + 1))
    assert build(ntransforms=n).to_yaml_dict()['transforms'] == transforms[:n], tag
    for bad in (0, len(transforms) + 1):
        _expect_raise(ValueError, build, ntransforms=bad, match='out of range')

    # The files: the defaults are in a subdirectory. The other files are different.
    files = {'pipeline.yml': pipeline_yaml, 'defaults/rfi.yml': rfi_yaml, 'defaults/dd.yml': dd_yaml,
             'rfi2.yml': None if (rfi_yaml is None) else (rfi_yaml + '# another one\n'), 'dd2.yml': dd_yaml + '# another one\n'}
    os.makedirs(os.path.join(tmp, 'defaults'), exist_ok=True)
    for (name, text) in files.items():
        if text is not None:
            with open(os.path.join(tmp, name), 'w') as f:
                f.write(text)
    path = lambda name: os.path.join(tmp, name)

    give_rfi = (rfi_yaml is not None) and ((defaults[0] is None) or (rng.uniform() < 0.5))
    give_dd = (defaults[1] is None) or (rng.uniform() < 0.5)
    kw = {**({'rfi': path('rfi2.yml')} if give_rfi else {}), **({'dedispersion': path('dd2.yml')} if give_dd else {})}
    config = ChimePipelineConfig.from_files(path('pipeline.yml'), **kw)
    (rfi_name, dd_name) = ('rfi2.yml' if give_rfi else 'defaults/rfi.yml', 'dd2.yml' if give_dd else 'defaults/dd.yml')
    assert (config.pipeline_yaml, config.rfi_yaml, config.dedispersion_yaml) == (pipeline_yaml, files[rfi_name], files[dd_name]), tag
    assert config.filenames == dict(pipeline=path('pipeline.yml'), rfi=(None if (rfi_yaml is None) else path(rfi_name)),
                                    dedispersion=path(dd_name)), (tag, config.filenames)

    for (role, default) in zip(('rfi', 'dedispersion'), defaults):
        if (role in kw) and (default is None):
            _expect_raise(ValueError, ChimePipelineConfig.from_files, path('pipeline.yml'),
                          **{k: v for (k, v) in kw.items() if k != role}, match=f'no default {role} file')
    if rfi_yaml is None:
        _expect_raise(ValueError, ChimePipelineConfig.from_files, path('pipeline.yml'), **kw, rfi=path('dd2.yml'), match="doesn't use an rfi file")

    # Another seed changes one number in the text.
    new_seed = int(rng.integers(1, 1 << 62))
    if seed == 0:
        _expect_raise(ValueError, ChimePipelineConfig.from_files, path('pipeline.yml'), **kw, seed=new_seed, match="no line 'seed: N'")
    else:
        config = ChimePipelineConfig.from_files(path('pipeline.yml'), **kw, seed=new_seed)
        assert config.seed == new_seed and config.pipeline_yaml == pipeline_yaml.replace(f'\nseed: {seed} ', f'\nseed: {new_seed} '), tag
        assert config.build_chain(classes=TOY_CLASSES).params.seed == new_seed
        _expect_raise(ValueError, ChimePipelineConfig.from_files, path('pipeline.yml'), **kw, seed=0, match='must not be 0')

    return f'{[t["class_name"] for t in transforms]}, rfi file: {rfi_yaml is not None}'


def _check_errors(tmp):
    """Every error in the texts, by its message."""
    from .test_chime_dedisperser_kernels import CHIME_CONFIG_YAML

    dd = CHIME_CONFIG_YAML['dedisperser_nosb.yml']                                    # 4096 samples per chunk
    rfi = 'class_name: RfiMaskPipeline\ntransforms:\n- {class_name: RfiMaskExtractor}\n'
    good = textwrap.dedent("""\
        class_name: ChimePipeline
        default_files: {rfi: null, dedispersion: null}
        nt_unpadded: 4096
        nt_postpadding: 0
        seed: 5
        transforms:
        - class_name: RfiMaskPipeline
        - {class_name: BonsaiMaskFiller, variance_timescale: 200.0, reweighting_timescale: 400.0}
        """)
    names = dict(pipeline='p.yml', rfi='r.yml', dedispersion='d.yml')
    make = lambda p=good, r=rfi, d=dd: ChimePipelineConfig(p, r, d, names)
    make().build_chain()

    def bad(old, new, match, build=False, exc=ValueError):
        """The pipeline text with 'old' replaced by 'new' is refused."""
        assert good.count(old) == 1
        f = (lambda: make(good.replace(old, new)).build_chain()) if build else (lambda: make(good.replace(old, new)))
        _expect_raise(exc, f, match=match)

    # The pipeline file.
    bad('class_name: ChimePipeline', 'class_name: Pipeline', 'p.yml: expected a pipeline file')
    bad('class_name: ChimePipeline\n', '', "got class_name None")
    bad('nt_postpadding: 0\n', '', "missing ['nt_postpadding']")
    bad('nt_postpadding: 0\n', 'nt_postpadding: 0\nnfreq: 7\n', "unexpected ['nfreq']")
    bad('nt_unpadded: 4096', 'nt_unpadded: 4096.0', 'nt_unpadded must be an integer')
    bad('nt_unpadded: 4096', 'nt_unpadded: 2048', 'd.yml has time_samples_per_chunk=4096')
    bad('seed: 5', 'seed: -1', 'p.yml: seed must be an integer')
    bad('seed: 5', 'seed: 0', 'p.yml: seed must not be 0')
    bad('seed: 5\n', '', "'seed' is missing", build=True, exc=RuntimeError)
    bad('seed: 5\n', 'seed: 5\ndetrender_nt_node: 512\n', "p.yml: 'detrender_nt_node' and 'detrender_nfreq_intervals' must be given together")
    bad('seed: 5\n', 'seed: 5\ndetrender_nt_node: 512\ndetrender_nfreq_intervals: 0\n', 'detrender_nfreq_intervals must be a positive integer')
    R = '- class_name: RfiMaskPipeline\n'
    bad(R, '- {class_name: RfiMaskPipeline, x: 1}\n', "can't have other keys")
    bad(R, R + R, "only one RfiMaskPipeline can be without 'transforms'")
    bad(R, R + '- {class_name: Pipeline, transforms: [{class_name: RfiMaskPipeline}]}\n', 'not of a transform inside it')
    bad(R, '- {class_name: RfiMaskPipeline, transforms: [{class_name: RfiMaskExtractor}]}\n',
        "'default_files' must list the files that the pipeline uses, ['dedispersion']")
    bad(R, '', "'default_files' must list the files that the pipeline uses, ['dedispersion']")
    bad('{rfi: null, dedispersion: null}', '{dedispersion: null}', "'default_files' must list the files that the pipeline uses, ['dedispersion', 'rfi']")
    bad('{rfi: null, dedispersion: null}', '{rfi: null, dedispersion: 3}', 'default_files.dedispersion must be a filename or null')
    bad(good[good.index('transforms:'):], 'transforms: []\n', 'non-empty list')
    bad('transforms:', 'transforms: [', 'p.yml: not valid yaml')
    _expect_raise(ValueError, make, 'just text', match='p.yml: expected a yaml mapping')
    _expect_raise(TypeError, make, None, match='p.yml: expected the text')

    # The other two files.
    _expect_raise(ValueError, make, r=None, match='uses an rfi file, and none was given')
    no_rfi = good.replace(R, '').replace('rfi: null, ', '')
    make(no_rfi, None).build_chain()
    _expect_raise(ValueError, make, no_rfi, match="doesn't use an rfi file")
    _expect_raise(ValueError, make, r=rfi.replace('RfiMaskPipeline', 'Pipeline'), match='r.yml: expected an rfi file')
    _expect_raise(ValueError, make, r=rfi + 'nt_unpadded: 4096\n', match='r.yml: expected an rfi file')
    _expect_raise(ValueError, make, d=dd.replace('dtype: float32', 'dtype: float31'), match='d.yml: ')
    _expect_raise(ValueError, ChimePipelineConfig, good, rfi, dd, {'config': 'x.yml'}, match='expected filenames')
    two_zones = 'zone_nfreq: [8192, 8192]\nzone_nfreq_coarse: [512, 512]\nzone_freq_edges: [400, 600, 800]\n' + dd[dd.index('time_sample_ms:'):]
    _expect_raise(ValueError, make, d=two_zones, match='d.yml: expected a single frequency zone')

    # The number of beams: from the dedispersion file, or the argument of build_plan().
    beams = lambda *n: make(d=dd.replace('beams_per_gpu: 1', f'beams_per_gpu: {n[0]}').replace('beams_per_batch: 1', f'beams_per_batch: {n[1]}'))
    for (config, kwargs, want) in ((beams(2, 2), {}, 2), (beams(4, 2), dict(nbeams=3), 3)):
        chain = config.build_chain()
        PipelineContext(chain, config.build_plan(chain, **kwargs))
        assert chain.nbeams == want
    chain = beams(4, 2).build_chain()
    _expect_raise(RuntimeError, PipelineContext, chain, beams(4, 2).build_plan(chain), match='beams_per_gpu == beams_per_batch')

    # The yaml forms of the two transforms that need the dedispersion config.
    ext = '- {class_name: BonsaiSnrmapWeights, nfreq_bins: 16, nbins: 8}\n- {class_name: ChimeDedisperser, output_variance: %s, normalized_mean_square: %s}\n'
    _expect_raise(ValueError, make(good + ext % ('"false"', 'false')).build_chain, match='output_variance must be true or false')
    _expect_raise(ValueError, make(good + ext % ('true', '1')).build_chain, match='normalized_mean_square must be true or false')

    # load_module_classes().
    write = lambda name, text: open(os.path.join(tmp, name), 'w').write(text) and os.path.join(tmp, name)
    path = list(sys.path)
    try:
        _expect_raise(ValueError, load_module_classes, write('numpy.py', 'x = 1\n'), match='gives another module')
        _expect_raise(ValueError, load_module_classes, write(f'pirate_cpc_{os.getpid()}_a.py', 'from pirate_frb.chimefrb import Pipeline\n'),
                      match='defines no transform class')
        _expect_raise(ValueError, load_module_classes, write('x.txt', 'x = 1\n'), match='NAME.py')
        _expect_raise(FileNotFoundError, load_module_classes, os.path.join(tmp, 'nothing.py'), match='no such file')
    finally:
        sys.path[:] = path


_MODULE_TEXT = '''
import cupy as cp
import numpy as np
from pirate_frb.chimefrb import GpuPythonTransform


class RunningVariance(GpuPythonTransform):
    def __init__(self, params, tau):
        super().__init__(params)
        self.tau = float(tau)           # in blocks

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['tau'])
        return cls(params, d['tau'])

    def initialize_checked(self, ctx):
        self.pa_avg = self.add_pstate(ctx, 'avg', (self.nbeams, self.nfreq), 'float32')
        self.pa_V = self.create_global(ctx, 'running_variance', (self.nbeams, self.nfreq), 'float32')

    def launch_checked(self, intensity, rfi_mask, ctx):
        v = cp.var(intensity[:, :, :self.nt_unpadded], axis=2)
        avg = ctx[self.pa_avg]
        avg += (v - avg) / self.tau
        ctx[self.pa_V][...] = avg


class DumpGlobal(GpuPythonTransform):
    def __init__(self, params, array_name, outdir):
        super().__init__(params)
        (self.array_name, self.outdir) = (array_name, outdir)

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['array_name', 'outdir'])
        return cls(params, d['array_name'], d['outdir'])

    def initialize_checked(self, ctx):
        self.pa = self.attach_global(ctx, self.array_name)

    def launch_checked(self, intensity, rfi_mask, ctx):
        if not ctx.is_prelude:
            np.save(f'{self.outdir}/{self.array_name}_{ctx.t0}.npy', ctx[self.pa].get())
'''


def _check_module(rng, tmp):
    """A pipeline with two transforms from a file (see the module docstring)."""
    from .test_assembled_chunk_reader import TempChunkFiles
    from .test_chime_offline_dedisperser import random_search_config
    from .test_chime_pipeline import decode_block, make_chunk_sequence

    (dd, nfreq_coarse, nupfreq, nt_coarse, cpb) = random_search_config(rng)
    (nfreq, nt) = (nfreq_coarse * nupfreq, 16 * nt_coarse)
    (tau, nblocks, npre, ichunk0) = (float(rng.uniform(1.0, 5.0)), 4, 1, 8 * cpb)
    transforms = [{'class_name': 'RunningVariance', 'tau': tau}, {'class_name': 'DumpGlobal', 'array_name': 'running_variance', 'outdir': tmp}]
    config = make_pipeline_config(rng, transforms, cpb * nt, 0, None, dd)
    _expect_raise(ValueError, config.build_chain, match="unknown transform class_name 'RunningVariance'")

    name = f'pirate_cpc_{os.getpid()}_b'
    with open(os.path.join(tmp, name + '.py'), 'w') as f:
        f.write(_MODULE_TEXT)
    path = list(sys.path)
    try:
        classes = load_module_classes(os.path.join(tmp, name + '.py'))
    finally:
        sys.path[:] = path
        sys.modules.pop(name, None)
    assert [c.__name__ for c in classes] == ['RunningVariance', 'DumpGlobal']

    chain = config.build_chain(classes=classes)
    pipe = ChimePipeline(chain, config.build_plan(chain), 1.0)
    chunks = make_chunk_sequence(rng, cpb * nblocks, nfreq_coarse, nupfreq, nt_coarse, ichunk0)
    avg = np.zeros((1, nfreq))
    with TempChunkFiles(chunks, rng) as filenames:
        chunks = [AssembledChunk.from_msgpack(f) for f in filenames]
        for (i, c) in enumerate(chunks):
            pipe.put_chunk(c, prelude=(i < npre * cpb))
        for k in range(nblocks):
            (intensity, _) = decode_block(chunks[cpb*k : cpb*(k+1)], 1.0)
            avg += (np.var(intensity, axis=2, dtype=np.float64) - avg) / tau
            f = os.path.join(tmp, f'running_variance_{(ichunk0 + cpb*k) * nt}.npy')
            assert os.path.exists(f) == (k >= npre), (k, f)
            if k >= npre:
                assert np.allclose(np.load(f), avg, rtol=1e-4, atol=0), f'test_chime_pipeline_config: block {k}: the global on disk is wrong'


def test_chime_pipeline_config(iteration=0, rng=None):
    """One random pipeline; on iteration 0, also the errors, and transforms from a file (see the module docstring)."""
    rng = _default_rng(rng)
    tmp = _scratch_dir()
    try:
        s = _check_random_pipeline(rng, tmp)
        if iteration == 0:
            _check_errors(tmp)
            _check_module(rng, tmp)
            atomic_print(f'    test_chime_pipeline_config: {s}')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
