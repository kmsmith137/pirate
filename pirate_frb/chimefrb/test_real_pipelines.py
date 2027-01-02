"""Tests of whole pipelines with the real transforms, and of what the transforms of this subpackage have in common.

The pipeline classes are in pirate_frb.pipeline, and tested with toy transforms (tests/test_pipeline.py). Here are the tests that need
the transforms of pirate_frb.chimefrb:

  - every committed yaml file in configs/chimefrb/ (every pipeline can be built, without a GPU, and typical mistakes are refused);
  - one smoke launch of a chain of real transforms;
  - what each transform must refuse, and the attributes that are only known after the initialization;
  - which dedispersion plans ChimePipelineRunner refuses.

Dispatched from ``python -m pirate_frb test --cfrb``. Nearly all of it has no random numbers, so it only runs on iteration 0.
"""

import os
import tempfile

import numpy as np

from ..pirate_pybind11 import DedispersionPlan
from ..utils import atomic_print
from ..pipeline import ExamplePythonTransform, Pipeline, RfiMaskPipeline
from ..tests.pipeline_testutils import (NO_SEED, NO_SPLINES, ToyFlags, count_transforms, flags, check_late_attributes, check_missing_params,
                                        ToyGlobalSource, default_rng as _default_rng, expect_raise, fill_masked_samples, init_context, make_params,
                                        make_plan)
from ..vibe_coded.testutils import weight_arrays
from ..pipeline.utils import transform_from_yaml_dict
from . import (BonsaiMaskFiller, ChimePipelineRunner, GpuBadChannelMask, GpuIntensityClipper, GpuPolynomialDetrender,
               GpuSplineDetrender, GpuStdDevClipper, MaskFillingJointDetrender)
from .testutils import TransformRunner


def _check_arguments():
    """The yaml readers of the clippers and the polynomial detrender refuse keys and values that they don't know.

    And a clipper refuses a mask that is coarser than its intensity."""
    (B, F, C, T) = G = (1, 64, 32, 64)
    expect_raise(ValueError, GpuPolynomialDetrender.from_yaml_dict,
                  {'class_name': 'GpuPolynomialDetrender', 'polydeg': 4, 'epsilon': 0.01,
                   'nt_window': 64, 'axis': 'freq'}, make_params(T, 0))                              # wrong axis

    # A clipper's yaml form has no nt_chunk (a key of the old json): check_yaml_keys() refuses it, like any key that it doesn't know.
    clip = {'class_name': 'GpuStdDevClipper', 'axis': 'time', 'sigma': 3.0, 'Df': 1, 'Dt': 1, 'two_pass': True}
    assert transform_from_yaml_dict(clip, make_params(64, 0)).to_yaml_dict() == clip
    for name in ('GpuStdDevClipper', 'GpuIntensityClipper'):
        d = dict(clip, class_name=name, nt_chunk=64)
        if name == 'GpuIntensityClipper':
            d.update(niter=2, iter_sigma=3.0)
        expect_raise(ValueError, transform_from_yaml_dict, d, make_params(64, 0), match='nt_chunk')

    # A clipper at a geometry where its mask would be coarser than its intensity.
    expect_raise(RuntimeError, init_context, transform_from_yaml_dict(clip, make_params(T, 0)), make_plan(*G), match='RfiMaskPipeline')
    t = transform_from_yaml_dict(clip, make_params(T, 0))
    init_context(t, make_plan(B, C, C, T))
    assert isinstance(t, GpuStdDevClipper)


def _check_params():
    """The transforms refuse missing parameters that they need, and no others."""
    p = make_params(256, 128, nt_node=64, nfreq_intervals=2, seed=1)
    check_missing_params(p, [(lambda p: BonsaiMaskFiller(p, 200.0, 400.0), (NO_SEED,)),
                             (lambda p: MaskFillingJointDetrender(p, 200.0, 400.0, 0.02), (NO_SEED, NO_SPLINES))])


def _check_late_attributes():
    """The attributes that are only known after the initialization."""
    params = make_params(1024, 128, nt_node=128, nfreq_intervals=2, seed=1)
    transforms = [
        GpuBadChannelMask(params, [(500.0, 520.0)]),
        GpuStdDevClipper(params, 'time', 3.0, 1, 1, True),
        GpuIntensityClipper(params, 'freq', 5.0, 1, 1, 2, 3.0, True),
        GpuPolynomialDetrender(params, 2, 0.01, 128),
        GpuSplineDetrender(params, 3, 3.0e-4),
        BonsaiMaskFiller(params, 200.0, 400.0),
        MaskFillingJointDetrender(params, 200.0, 400.0, 0.02)]
    check_late_attributes(transforms, {
        'GpuBadChannelMask': ('nmasked', 'keep'),
        'GpuStdDevClipper': ('F_ds', 'wrms_L', 'wrms_R'),
        'GpuIntensityClipper': ('F_ds', 'wrms_L', 'wrms_R'),
        'GpuSplineDetrender': ('nfrange', 'channels_per_range', 'solve_threads'),
        'BonsaiMaskFiller': ('var_weight', 'w_clamp'),
        'MaskFillingJointDetrender': ('var_weight', 'w_clamp')})


def _check_runner_plans():
    """ChimePipelineRunner takes the plans that PipelineContext takes, and refuses the others."""
    params = make_params(256, 0)
    config = make_plan(1, 128, 64, 256).config
    minimal = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    complete = DedispersionPlan(config, input_freq_descending=True)
    ascending = DedispersionPlan(config)
    no_kernels = DedispersionPlan(config, gpu_kernels=False, input_freq_descending=True)
    for both_flags in ((False, False), (True, False), (True, True)):
        ChimePipelineRunner(chain=ToyFlags(params, *both_flags), plan=complete, prescale=1.0, beam_id=0, initial_t0=0, process_chunk=print)
    for (plan, weights, match) in ((minimal, True, 'ToyFlags: expected a dedispersion plan with'), (ascending, True, 'input_freq_descending=false'),
                                   (no_kernels, True, 'gpu_kernels=false'), (complete, False, 'implies')):
        expect_raise(RuntimeError, ChimePipelineRunner, ToyFlags(params, weights, True), plan, 1.0, 0, 0, print, match=match)


def _check_real_transforms(rng):
    """One smoke launch of a chain of the real transforms, in the production's shape.

    Not a correctness check: the transforms have their own tests. It catches a geometry mistake, which
    the toys, having no C++ side, could not."""

    # With postpadding half of the time: the arrays are (B, F, T), T = U + P = nt_padded.
    (B, F, C, T) = (1, 128, 64, 128)
    (U, P) = (T, 0) if (rng.uniform() < 0.5) else (T - 64, 64)
    g = (B, C, C, U, P)
    inner = [GpuStdDevClipper(make_params(U, P), 'time', 3.0, 1, 1, True),
             GpuIntensityClipper(make_params(U, P), 'freq', 5.0, 1, 1, 2, 3.0, True),
             GpuPolynomialDetrender(make_params(*g[3:]), 2, 0.01, 64),
             GpuSplineDetrender(make_params(*g[3:]), 3, 3.0e-4),
             ExamplePythonTransform(make_params(*g[3:]), 3.0)]
    p = Pipeline([GpuBadChannelMask(make_params(U, P), [(500.0, 520.0)]),
                  RfiMaskPipeline(inner),
                  GpuPolynomialDetrender(make_params(U, P), 2, 0.01, T)])

    assert count_transforms(p.to_yaml_dict()) == 1 + 1 + 1 + 5 + 1

    intensity = (100.0 + rng.standard_normal((B, F, T))).astype(np.float32)
    intensity[0, 14, 3] = 1.0e4                                  # a spike for the clippers
    good = (rng.uniform(size=(B, C, T)) < 0.9)
    intensity = fill_masked_samples(rng, intensity, np.repeat(good, F // C, axis=1))

    (gi, gg) = TransformRunner(p, make_plan(B, F, C, U))(intensity, good)
    assert np.isfinite(gi[np.repeat(gg, F // C, axis=1)]).all(), 'the real chain produced non-finite output'
    assert (~gg).sum() > (~good).sum(), 'the real chain masked nothing'
    assert not (gg & ~good).any(), 'a masked sample became good'


def _check_fail_fast():
    """The first stage of the initialization, for the pipeline files in configs/chimefrb/.

    It works in a process that can't see a GPU. And it refuses these files, after a typical mistake."""

    import glob
    import subprocess
    import sys
    from ..vibe_coded.utils import source_configs_dir

    paths = sorted(glob.glob(os.path.join(source_configs_dir(), 'pipeline_*.yml')))
    if not paths:
        return           # (_check_config_files() explains this)

    code = ('import sys\n'
            'from pirate_frb.pipeline import Pipeline\n'
            'for path in sys.argv[1:]:\n'
            '    p = Pipeline.read_yaml_file(path)\n'
            '    assert p.uses_dedispersion_kernels and not p.is_initialized\n'
            '    p.clone()\n')
    r = subprocess.run([sys.executable, '-c', code, *paths], env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}, capture_output=True, text=True)
    assert r.returncode == 0, f'test_real_pipelines: the chains of configs/chimefrb/ could not be built without a GPU:\n{r.stderr}'

    def refused(pipeline, old, new, match, role='pipeline'):
        """'role' is the file with the mistake: the pipeline file, or the rfi file that it includes."""
        with tempfile.TemporaryDirectory() as tmp:
            for f in glob.glob(os.path.join(source_configs_dir(), '*.yml')):
                name = os.path.basename(f)
                with open(f) as f:
                    text = f.read()
                if name.startswith('rfi_' if (role == 'rfi') else pipeline):
                    assert (role == 'rfi') or (text.count(old) >= 1), (pipeline, old)
                    text = text.replace(old, new, 1)
                with open(os.path.join(tmp, name), 'w') as f:
                    f.write(text)
            expect_raise((ValueError, RuntimeError, TypeError, FileNotFoundError), Pipeline.read_yaml_file, os.path.join(tmp, pipeline), match=match)

    (cautious, aspirational, original) = ('pipeline_cautious.yml', 'pipeline_aspirational.yml', 'pipeline_fake_bonsai_original.yml')
    refused(cautious, 'detrender_nt_node: 512', 'detrender_nt_node: 768', 'multiples of nt_node')
    refused(cautious, 'nt_postpadding: 1024', 'nt_postpadding: 1000', 'nt_postpadding')
    refused(cautious, 'nt_postpadding: 1024', 'nt_postpadding: 0', 'nt_postpadding')
    refused(cautious, 'seed: 137', '', "'seed' is missing")
    refused(cautious, 'max_sigma: 0.15', 'max_sigma: -0.15', 'max_sigma')
    refused(cautious, 'n_out_timescale: 8.0', 'n_out_timescal: 8.0', 'n_out_timescal')
    refused(cautious, 'guard: true', 'guard: 1', 'guard')
    refused(cautious, 'channel_correlation: [0.187,', 'channel_correlation: [', 'channel_correlation')
    refused(cautious, 'unweighted_dd_variance: true', 'unweighted_dd_variance: 1', 'unweighted_dd_variance')
    refused(aspirational, 'chime_typical_noise.npz', 'chime_typical_nois.npz', 'no such file')
    refused(aspirational, 'max_drift: 0.5', 'max_drift: 0.0', 'max_drift')
    refused(original, 'include: rfi_21_03_07_original.yml', 'include: rfi_21_03_07_original.yaml', 'no such file')
    refused(original, 'variance_timescale: ', 'variance_timescale: -', 'variance_timescale')
    refused(original, 'class_name: ChimeDedisperser', 'class_name: ChimeDedispenser', 'ChimeDedispenser')
    refused(original, 'mask_ranges:', 'mask_range:', 'mask_range', role='rfi')
    refused(original, '- [440.2099609375, 440.4052734375]', '- [440.4052734375, 440.2099609375]', 'lo < hi', role='rfi')
    refused(cautious, '-   class_name: GpuBadChannelMask', '-   {class_name: ChimeDedisperser, unweighted_dd_variance: true}\n-   class_name: GpuBadChannelMask',
            'ChimeDedisperser is a part of the search', role='rfi')


# GPU memory of three pipelines in configs/chimefrb/ with their default rfi files, in bytes: (scratch, pstate), without
# the last two transforms (BonsaiSnrmapWeights and ChimeDedisperser, whose arrays are larger than all others).
# _check_config_files() checks that these pipelines need no more than this. If a change of a transform makes a pipeline larger
# on purpose, then update the numbers.
_CHAIN_NBYTES = {'pipeline_fake_bonsai_original.yml': (34111488, 196608),
                 'pipeline_fake_bonsai_joint_detrender.yml': (108267264, 35980928),
                 'pipeline_fake_bonsai.yml': (154404736, 38078208)}


# The prelude_timescale of the pipelines in configs/chimefrb/ with their default rfi files, in seconds: the time of the mask filler's
# weights, or of the memory of two clippers in the rfi file.
_PRELUDE_TIMESCALES = {'pipeline_fake_bonsai_original.yml': 400.0,
                       'pipeline_fake_bonsai_joint_detrender.yml': 400.0,
                       'pipeline_fake_bonsai.yml': 400.0,
                       'pipeline_cautious.yml': 60.0,
                       'pipeline_aspirational.yml': 60.0}


# The transforms that need the dedispersion config of a search: their flags (uses_dedispersion_weights, uses_dedispersion_kernels).
_SEARCH_TRANSFORMS = {'BonsaiSnrmapWeights': (True, False),
                      'CautiousSnrmapWeights': (True, False),
                      'AspirationalSnrmapWeights': (True, False),
                      'ChimeDedisperser': (True, True)}


def _check_config_files(verbose=False):
    """Every yaml file in configs/chimefrb/ is readable as what it is:

      - A pipeline file (class_name Pipeline) can be read, and the pipeline can be initialized with each of the dedispersion files. There are
        exceptions, and the check is that these are refused: BonsaiSnrmapWeights needs a dedispersion file without early triggers,
        CautiousSnrmapWeights one whose weights have one value per 64 trial DMs, and AspirationalSnrmapWeights one whose weights have one
        value per 512 samples.
      - An rfi file (class_name RfiMaskPipeline) is read, for chunks of 4096 samples with a postpadding of 1024, and its
        yaml form is the dict in the file.
      - Any other file is a dedispersion config, which ChimeDedisperser accepts (with unweighted_dd_variance=True, as in our pipelines).

    Some files are checked further:

      - The transforms of a pipeline have the right flags uses_dedispersion_{weights,kernels} (_SEARCH_TRANSFORMS).
      - The prelude_timescale of our pipelines is that of the slowest transform (_PRELUDE_TIMESCALES).
      - The last two transforms of the pipelines in _CHAIN_NBYTES are BonsaiSnrmapWeights and
        ChimeDedisperser. The others need no more GPU memory than in _CHAIN_NBYTES.
      - The files rfi_21_03_07_*.yml have the same bad channels and the same clippers, apart from GpuNestedBoxClippers.

    The directory is in the source tree, which a non-editable install does not have: then this
    says so (with ``verbose``) and checks nothing."""

    import glob
    from . import BonsaiSnrmapWeights
    from ..vibe_coded import ChimeDedisperser
    from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
    from ..pipeline.utils import read_yaml
    from ..vibe_coded.utils import source_configs_dir

    paths = sorted(glob.glob(os.path.join(source_configs_dir(), '*.yml')))
    if not paths:
        if verbose:
            atomic_print(f'    test_real_pipelines: no yaml files in {source_configs_dir()} (not an editable install?),'
                         f' the committed configs were not checked')
        return

    by_class = {}
    for path in paths:
        by_class.setdefault(read_yaml(path).get('class_name'), []).append(path)
    (pipelines, rfi_files, dedispersion) = (by_class.pop(k, []) for k in ('Pipeline', 'RfiMaskPipeline', None))
    assert not by_class, f'configs/chimefrb/ has files of an unknown kind: {by_class}'
    assert {os.path.basename(f) for f in pipelines} >= set(_PRELUDE_TIMESCALES) >= set(_CHAIN_NBYTES), pipelines

    clippers = []       # of the files rfi_21_03_07_*.yml
    for path in rfi_files:
        d = read_yaml(path)
        chain = transform_from_yaml_dict(d, make_params(4096, 1024, nt_node=512, nfreq_intervals=6))
        init_context(chain, make_plan(1, 16384, 1024, 4096))
        assert chain.to_yaml_dict() == d, f'{path}: the chain built from the file has a different yaml form'
        if os.path.basename(path).startswith('rfi_21_03_07_'):
            clippers.append([t for t in d['transforms'] if (t['class_name'] != 'GpuNestedBoxClipper') and ('Detrender' not in t['class_name'])])
    assert (len(clippers) >= 2) and all(c == clippers[0] for c in clippers), \
        'the files configs/chimefrb/rfi_21_03_07_*.yml have different bad channels or clippers'

    plans = []          # one per dedispersion file. A plan takes a second, and can be used for all chains
    for path in dedispersion:
        plan = DedispersionPlan(DedispersionConfig.from_yaml(path), input_freq_descending=True)
        plans.append(plan)
        params = make_params(4096, 0)
        init_context(Pipeline([ToyGlobalSource(params, weight_arrays(plan)), ChimeDedisperser(params, unweighted_dd_variance=True)]), plan)

    for path in pipelines:
        pipeline = Pipeline.read_yaml_file(path)
        d = pipeline.to_yaml_dict()
        names = [type(t).__name__ for t in pipeline.transforms]
        assert (names[:2] == ['RfiMaskPipeline', 'RfiMaskExtractor']) and (names.count('RfiMaskExtractor') == 1), \
            f'{path}: expected one RfiMaskExtractor, directly after the RfiMaskPipeline (without it, run_acq does not save the RFI masks), got {names}'
        classes = set(names)
        good = []
        for plan in plans:
            trees = plan.config.primary_trees
            chain = pipeline.clone()
            assert chain.uses_dedispersion_kernels, path
            if ('BonsaiSnrmapWeights' in classes) and any(pt.num_early_triggers for pt in trees):
                expect_raise(ValueError, init_context, chain, plan, match='expected no early triggers')
            elif ('CautiousSnrmapWeights' in classes) and any(pt.wt_dm_downsampling != 64 for pt in trees):
                expect_raise(RuntimeError, init_context, chain, plan, match='wt_dm_downsampling=')
            elif ('AspirationalSnrmapWeights' in classes) and any((pt.wt_time_downsampling << i) != 512 for (i, pt) in enumerate(trees)):
                expect_raise(ValueError, init_context, chain, plan, match='time resolution of 512')
            else:
                init_context(chain, plan)
                assert chain.to_yaml_dict() == d, path
                want = _PRELUDE_TIMESCALES.get(os.path.basename(path))
                assert want in (None, chain.prelude_timescale), f'{path}: prelude_timescale={chain.prelude_timescale}, expected {want}'
                good.append(plan)       # and not the chain, which has several GB of GPU memory
        assert len(good) >= 2, f'{path}: refuses nearly all dedispersion files'

        leaves = [x for t in pipeline.transforms for x in getattr(t, 'transforms', [t])]
        for t in leaves:
            assert flags(t) == _SEARCH_TRANSFORMS.get(type(t).__name__, (False, False)), (path, t)
        assert flags(pipeline) == (True, True), path

        if os.path.basename(path) not in _CHAIN_NBYTES:
            continue

        assert [type(t) for t in pipeline.transforms[-2:]] == [BonsaiSnrmapWeights, ChimeDedisperser], path
        chain = Pipeline(pipeline.clone().transforms[:-2])
        ctx = init_context(chain, good[-1])
        assert ctx.has_global('V') and ctx.has_global('W'), path
        (scratch, persistent) = _CHAIN_NBYTES[os.path.basename(path)]
        assert (ctx.scratch_nbytes <= scratch) and (ctx.persistent_nbytes <= persistent), \
            f'{path}: the chain needs {ctx.scratch_nbytes} bytes of scratch and {ctx.persistent_nbytes} of persistent arrays'


def test_real_pipelines(iteration=0, rng=None, verbose=False):
    """See the module docstring."""
    rng = _default_rng(rng)
    if iteration == 0:
        _check_config_files(verbose)
        _check_fail_fast()
        _check_arguments()
        _check_params()
        _check_late_attributes()
        _check_runner_plans()
        _check_real_transforms(rng)
