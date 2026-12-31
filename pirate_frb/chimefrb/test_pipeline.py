"""Tests for Pipeline and RfiMaskPipeline, and for the python side of PipelineTransform.

Pipeline and RfiMaskPipeline are the containers of the chimefrb port. The python side of
PipelineTransform is tested together with PythonTransform, the base class of every transform written
in python.

Dispatched from ``python -m pirate_frb test --cfrb``.

WHAT IS TESTED, AND HOW. The transforms themselves are tested by their own files. The
containers are a few dozen lines of glue, and a mistake in that glue is GROSS: transforms
run in the wrong order or on the wrong arrays, scratch arrays that overlap, a sub-pipeline that
touches the full-resolution intensity, downsamples it wrongly or runs its transforms on the wrong mask, a yaml or json field dropped or misread. So this
file uses TOY transforms whose effect is exactly predictable -- add a constant to the
intensity, multiply it by a constant, mask every k-th channel, mask every sample above a
threshold -- on integer-valued data, and compares the containers' output against the
closed-form prediction exactly. Nothing here compares one GPU kernel's output against another
run of itself, and nothing depends on the real transforms being bit-reproducible.

The threshold toy, inside the RfiMaskPipeline, is the one that sees what that container does
to the intensity: the mean of the good samples of each mask channel, at full time resolution.
The input has NaN, infinities or large numbers at the masked samples half of the time, which
must not reach it.

Every iteration builds one random pipeline in the production chain's shape -- a Pipeline
holding an RfiMaskPipeline and two leaves, in a random order -- launches it, checks the
prediction, then round-trips it through yaml and launches the reconstruction. At iteration 0
only: a hardcoded legacy json (the old rf_pipelines format) exercising every branch of the
reader, and the legacy chains it must refuse, with their messages; 'pirate_frb cfrb json2yaml' on
it; the containers' yaml files, and the legacy json's block length; every committed yaml file in
configs/chimefrb/ (every pipeline can be built); a list of arguments that
must be refused; the base class's contract for a python subclass (the arguments
launch_checked() receives, the stream, the error messages); one smoke launch of a chain of the
REAL transforms; ExamplePythonTransform on planted outliers; PipelineTransformParams, the parameters that the
transforms of a chain have in common (a missing one is refused by the transforms that need it); and the two stages of the
initialization (what each one refuses, and what is only known after the second).

Where the arrays of a chain are in memory is the subject of test_pipeline_context.py.
"""

import copy
import os
import tempfile

import numpy as np
import yaml

from . import (AspirationalVarianceEstimator, BonsaiMaskFiller, CautiousDetrender, CautiousVarianceEstimator, ExamplePythonTransform, GpuBadChannelMask, PipelineContainerBase,
               GpuIntensityClipper, GpuPolynomialDetrender, PythonTransform,
               GpuNestedBoxClipper, GpuSplineDetrender, GpuStdDevClipper, PipelineTransform,
               JointDetrender, MaskFillingJointDetrender, RfiMaskPipeline, Pipeline, PipelineContext)
from .utils import (legacy_chain_from_json, pack_rfi_mask, transform_from_json_dict, transform_from_yaml_dict,
                    unpack_rfi_mask, yaml_string)
from ..utils import atomic_print
from .cpp_transforms import GpuWiDownsamplingKernel
from .testutils import (ToyGlobalSource, ToyStatefulTransform, default_rng as _default_rng, fill_masked_samples, make_context,
                        make_params, make_plan, random_good_samples, random_nt_postpadding, weight_arrays)


# -------------------------------------------------------------------------------------------------
#
# Toy transforms. Each is a complete transform (PythonTransform supplies the checked launch),
# so they also exercise the base class and the 'classes=' mechanism of the yaml reader, which
# is how the reader finds classes that are not part of pirate_frb.chimefrb.


class _ToyAdd(PythonTransform):
    """intensity += c, with a scratch array.

    It has a scratch array, which it fills with NaNs: if this overlaps with the downsampled intensity of
    an RfiMaskPipeline, then the output is wrong."""

    def __init__(self, params, c):
        super().__init__(params)
        self.c = float(c)

    def initialize_checked(self, ctx):
        self.pa_junk = self.add_scratch(ctx, 'junk', (1024,), 'float32')

    def launch_checked(self, intensity, rfi_mask, ctx):
        ctx[self.pa_junk][...] = np.nan
        intensity += self.c

    def to_yaml_dict(self):
        return {'class_name': '_ToyAdd', 'c': self.c}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['c'])
        return cls(params, d['c'])


class _ToyScale(PythonTransform):
    """intensity *= m."""

    def __init__(self, params, m):
        super().__init__(params)
        self.m = float(m)

    def launch_checked(self, intensity, rfi_mask, ctx):
        intensity *= self.m

    def to_yaml_dict(self):
        return {'class_name': '_ToyScale', 'm': self.m}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['m'])
        return cls(params, d['m'])


class _ToyZeroChannels(PythonTransform):
    """Masks every step-th channel of the mask: rfi_mask[:, ::step, :] = 0."""

    def __init__(self, params, step):
        super().__init__(params)
        self.step = int(step)

    def launch_checked(self, intensity, rfi_mask, ctx):
        rfi_mask[:, ::self.step, :] = 0

    def to_yaml_dict(self):
        return {'class_name': '_ToyZeroChannels', 'step': self.step}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['step'])
        return cls(params, d['step'])


class _ToyThreshold(PythonTransform):
    """Masks every sample whose intensity exceeds 'cutoff'. Needs nfreq == nfreq_coarse."""

    def __init__(self, params, cutoff):
        super().__init__(params)
        self.cutoff = float(cutoff)

    def initialize_checked(self, ctx):
        self.require_full_resolution_mask()

    def launch_checked(self, intensity, rfi_mask, ctx):
        rfi_mask &= pack_rfi_mask(~(intensity > self.cutoff))

    def to_yaml_dict(self):
        return {'class_name': '_ToyThreshold', 'cutoff': self.cutoff}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['cutoff'])
        return cls(params, d['cutoff'])


class _ToyContainer(PipelineContainerBase):
    """The smallest possible container: runs its elements in order, at its own geometry.

    It exercises PipelineContainerBase's helpers, and it stands in for a container written
    OUTSIDE pirate_frb.chimefrb, which is the case chimefrb.utils has to get right (see
    _check_container_base)."""

    def __init__(self, transforms):
        (transforms, params) = self.check_transforms(transforms)
        super().__init__(params, transforms)

    def initialize_checked(self, ctx):
        self.initialize_transforms(self.dedispersion_plan, ctx)

    def launch_checked(self, intensity, rfi_mask, ctx):
        for t in self.transforms:
            t.launch(intensity, rfi_mask, ctx)

    def to_yaml_dict(self):
        return {'class_name': '_ToyContainer', 'transforms': self.transforms_yaml_list()}

    @classmethod
    def from_yaml_dict(cls, d, params, classes=None):
        cls.check_yaml_keys(d, ['transforms'])
        return cls(cls.transforms_from_yaml_list(d, params, classes))


class _DuckTransform:
    """Has every attribute and method of a transform, but neither of the base classes.

    It subclasses neither PythonTransform nor PipelineTransform. A pipeline must refuse it: the base
    class is where the launch checks live."""

    def __init__(self, params):
        self.params = params
        (self.nt_unpadded, self.nt_postpadding) = (params.nt_unpadded, params.nt_postpadding)
        self.nt_padded = params.nt_unpadded + params.nt_postpadding

    def initialize(self, plan, ctx):
        pass

    def launch(self, intensity, rfi_mask, ctx, stream=None):
        pass

    def to_yaml_dict(self):
        return {'class_name': '_DuckTransform'}


class _ToySpy(PythonTransform):
    """Records what its launch_checked() was handed, then adds 1 to its state.

    It records what it was handed (the current stream, the device pointers of the two arrays, the mask's
    dtype, the context, and its beam_ids and t0), then adds 1 to its pstate array, which is how a
    test sees that the state persists from launch to launch. This is the check of the base class's
    contract for a python subclass."""

    def __init__(self, params):
        super().__init__(params)
        self.seen = None

    def initialize_checked(self, ctx):
        self.pa_count = self.add_pstate(ctx, 'count', (self.nbeams, 5), 'int64')

    def launch_checked(self, intensity, rfi_mask, ctx):
        import cupy as cp
        self.seen = dict(stream_ptr=cp.cuda.get_current_stream().ptr, mask_dtype=rfi_mask.dtype, ctx=ctx,
                         ptrs=(intensity.data.ptr, rfi_mask.data.ptr), beam_ids=ctx.beam_ids, t0=ctx.t0)
        ctx[self.pa_count][...] += 1


class _ToyGlobal(PythonTransform):
    """A transform that writes or reads the global 'x'.

    If 'value' is not None: creates the global 'x' and sets it to this value. Otherwise: reads the
    global 'x', and keeps its value in the attribute 'seen'. 'kwargs': for create_global() or
    attach_global()."""

    def __init__(self, params, value=None, **kwargs):
        super().__init__(params)
        self.value = value
        self.kwargs = kwargs

    def initialize_checked(self, ctx):
        f = self.attach_global if (self.value is None) else self.create_global
        self.pa_x = f(ctx, 'x', (3,), 'float32', **self.kwargs)

    def launch_checked(self, intensity, rfi_mask, ctx):
        if self.value is None:
            self.seen = ctx[self.pa_x].get().tolist()
        else:
            ctx[self.pa_x][...] = self.value


TOY_CLASSES = [_ToyAdd, _ToyScale, _ToyZeroChannels, _ToyThreshold, _ToyContainer]


def predict(pipeline, intensity, good):
    """The closed-form effect of a pipeline of toys on numpy (intensity, good).

    'good' is a bool mask at nfreq_coarse channels. The effect is what the toys do, in order, with an
    RfiMaskPipeline written out -- its transforms see the mean of the good samples of each mask channel
    (0 where there are none), at full time resolution, and act on the caller's mask, and its changes to
    that intensity are discarded. Exact on integer data, as long as no threshold is near a mean of
    integers (random_pipeline() keeps them away). Returns (intensity, good), float32 and bool."""

    i = intensity.astype(np.float64)
    g = good.copy()

    for t in pipeline.transforms:
        if isinstance(t, _ToyAdd):
            i = i + t.c
        elif isinstance(t, _ToyScale):
            i = i * t.m
        elif isinstance(t, _ToyZeroChannels):
            g[:, ::t.step, :] = False
        elif isinstance(t, RfiMaskPipeline):
            (B, F, T) = i.shape
            (C, r) = (t.nfreq_coarse, F // t.nfreq_coarse)
            fine = np.repeat(g, r, axis=1)
            sums = np.where(fine, i, 0.0).reshape(B, C, r, T).sum(axis=2)
            i_ds = np.where(g, sums / r, 0.0)
            for s in t.transforms:
                if isinstance(s, _ToyAdd):
                    i_ds = i_ds + s.c
                elif isinstance(s, _ToyScale):
                    i_ds = i_ds * s.m
                elif isinstance(s, _ToyZeroChannels):
                    g[:, ::s.step, :] = False
                elif isinstance(s, _ToyThreshold):
                    g &= ~(i_ds > s.cutoff)
                else:
                    raise AssertionError(f'predict(): unknown inner toy {type(s).__name__}')
        else:
            raise AssertionError(f'predict(): unknown transform {type(t).__name__}')

    with np.errstate(invalid='ignore', over='ignore'):
        return (i.astype(np.float32), g)


# -------------------------------------------------------------------------------------------------


def random_time_geometry(rng):
    """A random (nt_unpadded, nt_postpadding), with and without postpadding.

    nt_unpadded is 32, 64 or 96, and nt_postpadding 0 half of the time, else 32 or 64
    (testutils.random_nt_postpadding()) -- so that both the plain block and a postpadded one are drawn
    often, and a postpadding longer than the block sometimes. The toys treat all nt_padded samples
    alike, so what this exercises is the containers' plumbing of the two numbers (e.g.
    RfiMaskPipeline's downsampled scratch, which covers nt_padded)."""
    nt_unpadded = 32 * int(rng.integers(1, 4))
    return (nt_unpadded, random_nt_postpadding(rng, max_words=2))


def random_pipeline(rng):
    """One random pipeline of toys in the production's shape. Returns (pipeline, geometry).

    It is a Pipeline holding, in a random order, a _ToyAdd, a _ToyScale, and an RfiMaskPipeline of
    [_ToyAdd, _ToyThreshold, _ToyZeroChannels], also in a random order, at a random time geometry
    (random_time_geometry()).

    Small integer constants, so that the full-resolution intensity is exact in float32. The
    mean of r integers is a multiple of 1/r, with r = 2, 3 or 4, and the threshold is an integer
    plus 0.4, at least 1/15 from any such mean, so that the float32 division of the downsampler
    cannot decide it.
    """

    nbeams = int(rng.integers(1, 3))
    nfreq_coarse = int(rng.choice([32, 64]))
    r = int(rng.choice([2, 3, 4]))
    (nt_unpadded, nt_postpadding) = random_time_geometry(rng)
    nfreq = r * nfreq_coarse

    g = (nbeams, nfreq_coarse, nfreq_coarse, nt_unpadded, nt_postpadding)
    inner = [_ToyAdd(make_params(*g[3:]), int(rng.integers(1, 6))),
             _ToyThreshold(make_params(*g[3:]), int(rng.integers(20, 200)) + 0.4),
             _ToyZeroChannels(make_params(*g[3:]), int(rng.integers(1, 4)))]
    inner = [inner[k] for k in rng.permutation(3)]

    G = (nbeams, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding)
    outer = [_ToyAdd(make_params(*G[3:]), int(rng.integers(1, 6))),
             _ToyScale(make_params(*G[3:]), int(rng.integers(2, 5))),
             RfiMaskPipeline(inner)]
    return (Pipeline([outer[k] for k in rng.permutation(3)]), G)


def random_data(rng, p):
    """Integer-valued float32 intensity of the shape of pipeline 'p', and a random mask.

    The intensity is in 0..100, and the mask has nfreq_coarse channels; half of the time, there are NaN,
    infinities or large numbers at the masked samples."""
    intensity = rng.integers(0, 101, size=(p.nbeams, p.nfreq, p.nt_padded)).astype(np.float32)
    good = random_good_samples(rng, p.nbeams, p.nfreq_coarse, p.nt_padded)
    if rng.uniform() < 0.5:
        intensity = fill_masked_samples(rng, intensity, np.repeat(good, p.nfreq // p.nfreq_coarse, axis=1))
    return (intensity, good)


def _run(cp, pipeline, ctx, intensity, good):
    """Launch on numpy inputs; returns (intensity, good) after the launch."""
    gi = cp.asarray(intensity)
    gm = cp.asarray(pack_rfi_mask(good))
    pipeline.launch(gi, gm, ctx)
    cp.cuda.get_current_stream().synchronize()
    return (cp.asnumpy(gi), unpack_rfi_mask(cp.asnumpy(gm)))


def _assert_equal(got, want, what):
    """Exact equality, where NaN equals NaN."""
    bad = ~((got == want) | (np.isnan(got) & np.isnan(want)))
    if bad.any():
        (b, f, t) = np.argwhere(bad)[0]
        raise AssertionError(f'test_pipeline: {what}: {int(bad.sum())} of {got.size} elements differ;'
                             f' first at (b,f,t) = ({b},{f},{t}): got {got[b,f,t]}, want {want[b,f,t]}')


def _count_transforms(d):
    """Nodes in a pipeline's yaml dict: the transform itself, plus its elements, recursively.

    Used to check that a chain came out with the nesting it should have."""
    return 1 + sum(_count_transforms(e) for e in d.get('transforms', []))


def _expect_raise(exc, f, *args, match=None, **kwargs):
    """f(*args, **kwargs) must raise 'exc', with 'match' in its message if given."""
    try:
        f(*args, **kwargs)
    except exc as e:
        if (match is not None) and (match not in str(e)):
            raise AssertionError(f'test_pipeline: expected the {exc.__name__} from {getattr(f, "__name__", f)}'
                                 f' to mention {match!r}, got: {e}')
        return
    raise AssertionError(f'test_pipeline: expected {exc.__name__} from {getattr(f, "__name__", f)}')


# -------------------------------------------------------------------------------------------------
#
# Iteration-0 checks.


# A legacy rf_pipelines json, just long enough to reach every branch of the reader, at
# (nbeams, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding) = (1, 512, 128, 1024, 0): an ignored
# element in each pipeline; a badchannel_mask; a wi_sub_pipeline in the
# nfreq_out/nds_out spelling wrapping a 'pipeline' whose clippers use nt_chunk = 0 and 1024 (both
# the block) and iter_sigma = 0
# (-> sigma), and whose polydeg is a double; a wi_sub_pipeline in the Df/Dt spelling wrapping
# a bare transform; and a full-resolution detrender.
LEGACY_JSON = {
    'class_name': 'pipeline', 'name': 'pipeline',
    'elements': [
        {'class_name': 'mask_counter', 'where': 'before_rfi', 'nt_chunk': 1024},
        {'class_name': 'badchannel_mask', 'mask_ranges': [[440.2099609375, 440.4052734375]], 'mask_path': ''},
        {'class_name': 'wi_sub_pipeline',
         'sub_pipeline': {
             'class_name': 'pipeline', 'name': 'pipeline',
             'elements': [
                 {'class_name': 'std_dev_clipper', 'Df': 1, 'Dt': 1, 'sigma': 3, 'two_pass': True,
                  'axis': 'AXIS_TIME', 'nt_chunk': 0},
                 {'class_name': 'intensity_clipper', 'niter': 9, 'Df': 2, 'Dt': 16, 'iter_sigma': 0,
                  'sigma': 5, 'two_pass': False, 'axis': 'AXIS_NONE', 'nt_chunk': 1024},
                 {'class_name': 'polynomial_detrender', 'epsilon': 0.01, 'polydeg': 4.0,
                  'nt_chunk': 512, 'axis': 'AXIS_TIME'},
                 {'class_name': 'chime_slow_pulsar_writer', 'nt_chunk': 1024, 'name': 'slow'},
             ]},
         'Df': 0, 'Dt': 0, 'nfreq_out': 128, 'nds_out': 1, 'w_cutoff': 0},
        {'class_name': 'wi_sub_pipeline',
         'sub_pipeline': {'class_name': 'spline_detrender', 'epsilon': 0.0003, 'nt_chunk': 0,
                          'nbins': 6, 'axis': 'AXIS_FREQ'},
         'Df': 4, 'Dt': 1, 'nfreq_out': 0, 'nds_out': 0, 'w_cutoff': 0.0},
        {'class_name': 'polynomial_detrender', 'epsilon': 0.01, 'polydeg': 4, 'nt_chunk': 1024,
         'axis': 'AXIS_TIME'},
    ]}


def _check_legacy_json():
    (nbeams, nfreq, nfreq_coarse, ntime) = (1, 512, 128, 1024)
    geom = (nbeams, nfreq, nfreq_coarse, ntime, 0)
    p = Pipeline.from_json_dict(LEGACY_JSON, make_params(*geom[3:]))
    PipelineContext(p, make_plan(*geom))
    assert (p.nbeams, p.nfreq, p.nfreq_coarse, p.nt_unpadded, p.nt_postpadding) == geom
    assert len(p.transforms) == 4, 'mask_counter should have been skipped'

    (bcm, sub1, sub2, poly) = p.transforms
    assert isinstance(bcm, GpuBadChannelMask)
    assert bcm.freq_range == (400.0, 800.0) and bcm.mask_ranges == [(440.2099609375, 440.4052734375)]
    assert (bcm.nfreq, bcm.nfreq_coarse, bcm.nmasked) == (nfreq, nfreq_coarse, 1)

    assert isinstance(sub1, RfiMaskPipeline)
    assert (sub1.nbeams, sub1.nfreq, sub1.nfreq_coarse, sub1.nt_unpadded, sub1.nt_postpadding) == geom
    assert len(sub1.transforms) == 3, 'chime_slow_pulsar_writer should have been skipped'
    (sd, ic, pd) = sub1.transforms
    assert isinstance(sd, GpuStdDevClipper) and (sd.nfreq, sd.nt_padded) == (128, 1024)
    assert sd.axis == 'time' and sd.sigma == 3.0 and sd.two_pass
    assert isinstance(ic, GpuIntensityClipper) and ic.iter_sigma == 5.0, 'iter_sigma 0 means sigma'
    assert (ic.axis, ic.Df, ic.Dt, ic.niter, ic.two_pass, ic.nt_padded) == ('none', 2, 16, 9, False, 1024)
    assert isinstance(pd, GpuPolynomialDetrender) and (pd.polydeg, pd.nt_chunk, pd.nt_padded) == (4, 512, 1024)

    assert isinstance(sub2, RfiMaskPipeline)
    assert len(sub2.transforms) == 1 and isinstance(sub2.transforms[0], GpuSplineDetrender)
    assert (sub2.transforms[0].nfreq, sub2.transforms[0].nt_padded, sub2.transforms[0].nbins) == (128, 1024, 6)

    assert isinstance(poly, GpuPolynomialDetrender) and (poly.polydeg, poly.nt_chunk, poly.epsilon) == (4, 1024, 0.01)
    assert (poly.nfreq, poly.nfreq_coarse) == (nfreq, nfreq_coarse)

    # The real transforms' yaml methods: a dict round trip, and the file-level string.
    d = p.to_yaml_dict()
    d2 = yaml.safe_load(yaml.safe_dump(d, sort_keys=False))
    assert d2 == d, 'yaml.safe_dump/safe_load changed the dict (a non-plain type in to_yaml_dict?)'
    p2 = Pipeline.from_yaml_dict(d2, make_params(*geom[3:]))
    assert p2.to_yaml_dict() == d
    assert d['transforms'][1] == {'class_name': 'RfiMaskPipeline', 'transforms': d['transforms'][1]['transforms']}
    # The file-level string's layout (chimefrb.utils._YamlDumper): a pipeline stays in block
    # style, since it holds a list of transforms, while a leaf transform's parameters go
    # inline -- which is what keeps a long chain readable (the production chain is 180 lines
    # this way and 890 with every parameter on its own line).
    text = yaml_string(d)
    assert text.startswith('class_name: Pipeline\n'), text[:200]
    assert any(line.lstrip().startswith('- {class_name: Gpu') for line in text.splitlines()), text

    # The file-level pair, through a temporary file.
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, 'chain.yml')
        p.write_yaml_file(fname)
        p3 = Pipeline.read_yaml_file(fname, make_params(*geom[3:]))
        assert p3.to_yaml_dict() == d, 'write_yaml_file/read_yaml_file changed the pipeline'
        assert open(fname).readline().startswith('#'), 'write_yaml_file should start with a comment header'
    assert _count_transforms(d) == 1 + 4 + 3 + 1, 'the legacy json produced the wrong nesting'

    # The consistency check when both spellings are given.
    both = dict(LEGACY_JSON['elements'][2], Df=4, Dt=1)
    assert len(RfiMaskPipeline.from_json_dict(both, make_params(*geom[3:])).transforms) == 3
    RfiMaskPipeline.check_json_channels(both, nfreq, nfreq_coarse)
    _expect_raise(ValueError, RfiMaskPipeline.check_json_channels, dict(both, Df=2), nfreq, nfreq_coarse)
    _expect_raise(ValueError, RfiMaskPipeline.check_json_channels, dict(both, nfreq_out=100, Df=0), nfreq, nfreq_coarse)

    # The legacy chains that cannot be read: each refused with a message that names the problem. (from_json_dict() doesn't know the
    # numbers of channels, so the last one is found by legacy_chain_from_json().)
    sub = LEGACY_JSON['elements'][2]
    for (what, d, match) in [('downsampling in time', dict(sub, nds_out=2), 'Dt=2'),
                             ('downsampling in time, Df/Dt spelling', dict(sub, Df=4, Dt=2, nds_out=0), 'Dt=2'),
                             ('a nonzero cutoff', dict(sub, w_cutoff=1.5), 'w_cutoff'),
                             ('another frequency resolution', dict(sub, nfreq_out=256), 'nfreq_coarse=128')]:
        try:
            legacy_chain_from_json(d, nfreq, nfreq_coarse, ntime)
        except ValueError as e:
            assert (match in str(e)) and ('cannot be read' in str(e)), f'{what}: unhelpful message: {e}'
        else:
            raise AssertionError(f'a legacy wi_sub_pipeline with {what} was accepted')

    # A clipper outside a sub-pipeline, at a geometry with nfreq != nfreq_coarse, and the same file
    # read at nfreq == nfreq_coarse, where it is fine.
    j = {'class_name': 'pipeline', 'name': 'p', 'elements': [sub['sub_pipeline']['elements'][0]]}
    _expect_raise(RuntimeError, PipelineContext, Pipeline.from_json_dict(j, make_params(ntime, 0)), make_plan(*geom), match='RfiMaskPipeline')
    p = Pipeline.from_json_dict(j, make_params(ntime, 0))
    PipelineContext(p, make_plan(nbeams, nfreq_coarse, nfreq_coarse, ntime))
    assert isinstance(p.transforms[0], GpuStdDevClipper)


def _check_json2yaml():
    """'pirate_frb cfrb json2yaml' writes the RfiMaskPipeline of a legacy json chain.

    The test runs its command-line function, through the real parser. It writes nothing else, with the
    command line in the first line. A chain with two of them, or none, is refused, and so is one that can't run at the given geometry."""

    import contextlib
    import io
    import json
    from ..__main__ import get_parser

    def convert(elements, nt_postpadding=0):
        with tempfile.TemporaryDirectory() as tmp:
            jpath = os.path.join(tmp, 'chain.json')
            with open(jpath, 'w') as f:
                json.dump(dict(LEGACY_JSON, elements=elements), f)
            args = get_parser().parse_args(['cfrb', 'json2yaml', jpath, '--nfreq', '512', '--nfreq-coarse', '128', '--nt-unpadded', '1024',
                                           '--nt-postpadding', str(nt_postpadding)])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                args.func(args)
        return buf.getvalue()

    elements = LEGACY_JSON['elements']
    subs = [i for (i, e) in enumerate(elements) if e['class_name'] == 'wi_sub_pipeline']
    assert len(subs) == 2
    text = convert(elements[:subs[1]] + elements[subs[1]+1:])
    assert text.startswith('# Created with: pirate_frb cfrb json2yaml ') and (' --nt-unpadded 1024 ' in text.splitlines()[0]), text[:300]
    assert yaml.safe_load(text) == RfiMaskPipeline.from_json_dict(elements[subs[0]], make_params(1024, 0)).to_yaml_dict()

    clipper = elements[subs[0]]['sub_pipeline']['elements'][0]
    for (bad, match) in ((elements, 'exactly one RfiMaskPipeline'), (elements[:1], 'exactly one RfiMaskPipeline'),
                         (elements[:subs[1]] + [clipper], 'Put it inside an RfiMaskPipeline')):        # a clipper at full resolution
        try:
            convert(bad)
        except SystemExit as e:
            assert match in str(e), str(e)
        else:
            raise AssertionError(f'json2yaml accepted a bad chain: {match}')


def _check_yaml_files():
    """Checks write_yaml_file() and read_yaml_file().

    The file has the container's dict and nothing else, and can be read at any geometry. The reader
    refuses another root class, and a nested container with a key that belongs in a pipeline
    file."""

    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, 'chain.yml')
        read = lambda cls=Pipeline, U=96, P=64: cls.read_yaml_file(fname, make_params(U, P), classes=TOY_CLASSES)

        p = Pipeline([_ToyAdd(make_params(96, 64), 1.0), RfiMaskPipeline([_ToyScale(make_params(96, 64), 2.0)])])
        p.write_yaml_file(fname)
        d = yaml.safe_load(open(fname))
        assert d == p.to_yaml_dict()
        for (U, P) in ((96, 64), (32, 0)):
            q = read(U=U, P=P)
            assert (q.nt_unpadded, q.nt_postpadding) == (U, P) and (q.to_yaml_dict() == d)
            assert (q.transforms[1].transforms[0].nt_unpadded, q.transforms[1].transforms[0].nt_postpadding) == (U, P)
        _expect_raise(ValueError, read, RfiMaskPipeline, match="chain.yml: expected a yaml file whose root is a RfiMaskPipeline")

        d['transforms'][1]['nt_unpadded'] = 96
        with open(fname, 'w') as f:
            yaml.safe_dump(d, f, sort_keys=False)
        _expect_raise(ValueError, read, match='at the root of a pipeline file')

    # A clipper's yaml form has no nt_chunk; a file that has one is told what to do.
    clip = {'class_name': 'GpuStdDevClipper', 'axis': 'time', 'sigma': 3.0, 'Df': 1, 'Dt': 1, 'two_pass': True}
    assert transform_from_yaml_dict(clip, make_params(64, 0)).to_yaml_dict() == clip
    for name in ('GpuStdDevClipper', 'GpuIntensityClipper'):
        d = dict(clip, class_name=name, nt_chunk=64)
        if name == 'GpuIntensityClipper':
            d.update(niter=2, iter_sigma=3.0)
        _expect_raise(ValueError, transform_from_yaml_dict, d, make_params(64, 0), match='nt_unpadded')


def _check_legacy_block_length():
    """Checks the block length of a legacy json chain.

    It is the clippers' common nonzero nt_chunk (LEGACY_JSON has 0 and 1024), which a given nt_unpadded
    must equal; nt_postpadding defaults to 0."""

    geom = (512, 128)
    p = legacy_chain_from_json(LEGACY_JSON, *geom, 1024, 0)
    q = legacy_chain_from_json(LEGACY_JSON, *geom)
    assert (q.nt_unpadded, q.nt_postpadding) == (1024, 0) and (q.to_yaml_dict() == p.to_yaml_dict())
    q = legacy_chain_from_json(LEGACY_JSON, *geom, nt_postpadding=1024)
    assert (q.nt_unpadded, q.nt_postpadding, q.transforms[-1].nt_padded) == (1024, 1024, 2048)
    _expect_raise(ValueError, legacy_chain_from_json, LEGACY_JSON, *geom, nt_unpadded=2048, match='nt_chunk')
    j = copy.deepcopy(LEGACY_JSON)
    clippers = j['elements'][2]['sub_pipeline']['elements']
    clippers[0]['nt_chunk'] = 2048                     # the clippers disagree: 2048 and 1024
    _expect_raise(ValueError, legacy_chain_from_json, j, *geom, match='disagree')
    clippers[0]['nt_chunk'] = clippers[1]['nt_chunk'] = 0      # all 0: the block length must be given
    _expect_raise(ValueError, legacy_chain_from_json, j, *geom, match='nt_unpadded')
    assert legacy_chain_from_json(j, *geom, nt_unpadded=2048).nt_unpadded == 2048

    # A polynomial detrender's json nt_chunk 0 is the block it sees, nt_padded.
    pd = {'class_name': 'polynomial_detrender', 'epsilon': 0.01, 'polydeg': 4, 'nt_chunk': 0, 'axis': 'AXIS_TIME'}
    assert GpuPolynomialDetrender.from_json_dict(pd, make_params(512, 512)).nt_chunk == 1024


def _check_arguments():
    (B, F, C, T) = (1, 128, 64, 64)
    G = (B, F, C, T, 0)
    add = _ToyAdd(make_params(*G[3:]), 1)

    _expect_raise(ValueError, Pipeline, [])
    _expect_raise(TypeError, Pipeline, [add, 'not a transform'])
    _expect_raise(ValueError, RfiMaskPipeline, [])
    rfi = lambda: RfiMaskPipeline([_ToyAdd(make_params(T, 0), 1)])
    PipelineContext(rfi(), make_plan(*G))
    _expect_raise(ValueError, PipelineContext, rfi(), make_plan(B, C, C, T), match='nfreq == nfreq_coarse')       # nothing to downsample
    _expect_raise(ValueError, PipelineContext, RfiMaskPipeline([rfi()]), make_plan(*G), match='nfreq == nfreq_coarse')
    _expect_raise(ValueError, PipelineContext, rfi(), make_plan(B, 96, 48, T), match='multiple of 32')
    _expect_raise(TypeError, Pipeline, [add, _DuckTransform(make_params(*G[3:]))])                          # not a PipelineTransform

    # A container refuses elements that see the same arrays (nt_padded) but split them
    # differently into the block and its postpadding: the full time geometry must agree.
    for cls in (Pipeline, RfiMaskPipeline):
        _expect_raise(ValueError, cls, [_ToyAdd(make_params(T, 32), 1), _ToyAdd(make_params(T + 32, 0), 1)], match='nt_unpadded')
        _expect_raise(ValueError, cls, [_ToyAdd(make_params(T, 32), 1), _ToyAdd(make_params(T, 0), 1)], match='nt_postpadding')

    _expect_raise(ValueError, transform_from_yaml_dict, {'class_name': 'NoSuchTransform'}, make_params(*G[3:]))
    _expect_raise(ValueError, transform_from_yaml_dict, {'class_name': '_ToyAdd', 'c': 1.0}, make_params(*G[3:]))  # no classes=
    _expect_raise(ValueError, _ToyAdd.from_yaml_dict, {'class_name': '_ToyAdd', 'c': 1.0, 'd': 2}, make_params(*G[3:]))  # extra key
    _expect_raise(ValueError, _ToyAdd.from_yaml_dict, {'class_name': '_ToyAdd'}, make_params(*G[3:]))              # missing key
    _expect_raise(ValueError, _ToyAdd.from_yaml_dict, {'class_name': '_ToyScale', 'c': 1.0}, make_params(*G[3:]))  # wrong class
    _expect_raise(ValueError, Pipeline.from_yaml_dict, {'class_name': 'Pipeline', 'transforms': []}, make_params(*G[3:]))
    _expect_raise(ValueError, GpuPolynomialDetrender.from_yaml_dict,
                  {'class_name': 'GpuPolynomialDetrender', 'polydeg': 4, 'epsilon': 0.01,
                   'nt_chunk': 64, 'axis': 'freq'}, make_params(*G[3:]))                               # wrong axis

    # An RfiMaskPipeline in the yaml form with (Df, Dt, w_cutoff), which it does not take: refused,
    # with a message that says what to do.
    old = {'class_name': 'RfiMaskPipeline', 'Df': 2, 'Dt': 1, 'w_cutoff': 0.0,
           'transforms': [{'class_name': 'ExamplePythonTransform', 'sigma': 3.0}]}
    try:
        RfiMaskPipeline.from_yaml_dict(old, make_params(*G[3:]))
    except ValueError as e:
        assert ("'Df', 'Dt', 'w_cutoff'" in str(e)) and ('Delete these lines' in str(e)), f'unhelpful message: {e}'
    else:
        raise AssertionError('an RfiMaskPipeline with Df, Dt and w_cutoff was accepted')
    _expect_raise(ValueError, Pipeline.from_yaml_dict, {'class_name': 'Pipeline', 'transforms': [old]}, make_params(*G[3:]),
                  match='Delete these lines')
    del old['Df']
    _expect_raise(ValueError, RfiMaskPipeline.from_yaml_dict, old, make_params(*G[3:]), match="['Dt', 'w_cutoff']")

    # A clipper at a geometry where its mask would be coarser than its intensity.
    clip = {'class_name': 'GpuStdDevClipper', 'axis': 'time', 'sigma': 3.0, 'Df': 1, 'Dt': 1, 'two_pass': True}
    _expect_raise(RuntimeError, PipelineContext, transform_from_yaml_dict(clip, make_params(*G[3:])), make_plan(*G), match='RfiMaskPipeline')
    t = transform_from_yaml_dict(clip, make_params(T, 0))
    PipelineContext(t, make_plan(B, C, C, T))
    assert isinstance(t, GpuStdDevClipper)

    _expect_raise(ValueError, transform_from_json_dict, {'class_name': 'mask_expander'}, make_params(*G[3:]))      # unported
    _expect_raise(ValueError, GpuStdDevClipper.from_json_dict,
                  {'class_name': 'std_dev_clipper', 'Df': 1, 'Dt': 1, 'sigma': 3, 'two_pass': True,
                   'axis': 'AXIS_TIME', 'nt_chunk': 32}, make_params(T, 0))              # nt_chunk != nt_unpadded
    _expect_raise(ValueError, GpuPolynomialDetrender.from_json_dict,
                  {'class_name': 'polynomial_detrender', 'epsilon': 0.01, 'polydeg': 4.5,
                   'nt_chunk': 64, 'axis': 'AXIS_TIME'}, make_params(*G[3:]))                         # non-integer polydeg


def _check_base_class(cp):
    """PythonTransform's contract for a python transform.

    A launch goes through the C++ base class and back: launch_checked() runs on the launch stream, sees
    the caller's arrays (not copies) and context; a failed check names the subclass; a missing
    launch_checked() is a NotImplementedError; a python class that skips PythonTransform is
    refused at its first launch; the C++ constructor takes every argument by keyword;
    check_yaml_keys() checks by class name; and every transform, C++ or python, is a
    PipelineTransform."""

    # The arrays are (B, F, T) with T = U + P = nt_padded: a transform with postpadding sees it.
    (B, F, C, U, P) = (2, 64, 16, 96, 32)
    T = U + P
    intensity = cp.zeros((B, F, T), dtype=cp.float32)
    rfi_mask = cp.full((B, C, T // 32), 0xffffffff, dtype=cp.uint32)

    # Two launches: the state persists.
    plan = make_plan(B, F, C, U)
    spy = _ToySpy(make_params(U, P))
    ctx = make_context(spy, plan)
    stream = cp.cuda.Stream()
    (ctx.beam_ids, ctx.t0) = ([7, 11], 3 * 4096)
    for n in (1, 2):
        spy.launch(intensity, rfi_mask, ctx, stream=stream)
        stream.synchronize()
        assert spy.seen is not None, 'a python launch_checked() was not called'
        assert spy.seen['stream_ptr'] == stream.ptr, 'launch_checked() did not run with the launch stream current'
        assert spy.seen['mask_dtype'] == cp.uint32
        assert spy.seen['ptrs'] == (intensity.data.ptr, rfi_mask.data.ptr), \
            'launch_checked() did not receive views of the caller\'s arrays'
        assert spy.seen['ctx'] is ctx, 'launch_checked() did not receive the caller\'s context'
        assert (ctx[spy.pa_count] == n).all(), f'pstate after {n} launch(es): {ctx[spy.pa_count]}'

    # Failed checks are RuntimeErrors from C++, worded for a python reader, naming the class.
    try:
        spy.launch(intensity, cp.ones((B, C, T // 64), dtype=cp.uint32), ctx)
    except RuntimeError as e:
        msg = str(e)
        assert msg.startswith('_ToySpy.launch():') and "'rfi_mask'" in msg and '(2, 16, 4)' in msg, msg
    else:
        raise AssertionError('a wrong-shaped mask was accepted')
    _expect_raise(RuntimeError, spy.launch, intensity,
                  intensity.ravel()[:rfi_mask.size].view(cp.uint32).reshape(rfi_mask.shape), ctx,
                  match="'rfi_mask' overlaps 'intensity'")
    _expect_raise(RuntimeError, spy.launch, intensity, cp.asnumpy(rfi_mask), ctx)                   # host array
    _expect_raise(TypeError, spy.launch, intensity, cp.ones((B, C, T // 32), dtype=cp.float32), ctx,
                  match='expects dtype uint32')                                                     # weights
    _expect_raise(TypeError, spy.launch, intensity, rfi_mask, match='ctx')
    _expect_raise(TypeError, spy.launch, intensity, rfi_mask, None)

    # Not initialized. The context: not allocated; or another transform's, where this one hasn't declared its array.
    other = _ToySpy(make_params(U, P))
    _expect_raise(RuntimeError, other.launch, intensity, rfi_mask, ctx, match='_ToySpy.launch(): the transform has not been initialized')
    _expect_raise(RuntimeError, other.launch, intensity, rfi_mask, PipelineContext(other, plan), match='allocate()')
    _expect_raise(RuntimeError, other.launch, intensity, rfi_mask, ctx, match='another PipelineContext')

    # beam_ids is empty or has one id per beam, in [0, 2^32); t0 is -1 or >= 0.
    for (beam_ids, t0, match) in (([0], 0, 'length'), ([0, 1, 2], 0, 'length'), ([0, -1], 0, '2^32'),
                                  ([1 << 32, 0], 0, '2^32'), ([0, 1], -2, 't0')):
        (ctx.beam_ids, ctx.t0) = (beam_ids, t0)
        _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, ctx, match=match)
    (ctx.beam_ids, ctx.t0) = ([(1 << 32) - 1, 0], 1 << 62)
    ctx.iblock = -2
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, ctx, match='iblock')
    ctx.iblock = -1
    spy.launch(intensity, rfi_mask, ctx)
    assert (spy.seen['beam_ids'], spy.seen['t0']) == ([(1 << 32) - 1, 0], 1 << 62), spy.seen

    # The stubs a subclass must replace, reached through the trampoline (launch_checked) or
    # directly (to_yaml_dict).
    bare = PythonTransform(make_params(U, P))
    _expect_raise(NotImplementedError, bare.launch, intensity, rfi_mask, make_context(bare, plan))
    _expect_raise(NotImplementedError, bare.to_yaml_dict)

    # A python class that subclasses the C++ base directly, skipping PythonTransform, is
    # constructible but has no dispatcher for the trampoline to call: its first launch is a
    # RuntimeError that says where to derive from, and its launch_checked() is never reached.
    class _Direct(PipelineTransform):
        def __init__(self):
            super().__init__(class_name='_Direct', params=make_params(U, P))

        def launch_checked(self, intensity, rfi_mask, ctx):
            raise AssertionError('a launch_checked() defined outside PythonTransform was called')

    for t in (PipelineTransform('Bare', make_params(U, P)), _Direct()):
        _expect_raise(RuntimeError, t.launch, intensity, rfi_mask, make_context(t, plan), match='PythonTransform')
        assert (t.nbeams, t.nfreq, t.nfreq_coarse, t.nt_unpadded, t.nt_postpadding, t.nt_padded) == (B, F, C, U, P, T), repr(t)

    # check_yaml_keys() by name: the class's own name, exactly the given keys.
    _ToyAdd.check_yaml_keys({'class_name': '_ToyAdd', 'c': 1.0}, ['c'])
    _expect_raise(ValueError, _ToyAdd.check_yaml_keys, {'class_name': '_ToyScale', 'c': 1.0}, ['c'])
    _expect_raise(ValueError, _ToyAdd.check_yaml_keys, {'class_name': '_ToyAdd', 'c': 1.0, 'd': 2}, ['c'])
    _expect_raise(ValueError, _ToyAdd.check_yaml_keys, 'not a dict', ['c'])

    bcm = GpuBadChannelMask(make_params(U, P), [(500.0, 520.0)])
    for t in (bcm, spy, Pipeline([spy]), RfiMaskPipeline([_ToyAdd(make_params(U, P), 1.0)])):
        assert isinstance(t, PipelineTransform), f'{type(t).__name__} is not a PipelineTransform'
    assert isinstance(spy, PythonTransform) and isinstance(Pipeline([spy]), PythonTransform)
    assert not isinstance(bcm, PythonTransform)


def _check_launch_arguments(cp, rng):
    """What every element of a nested chain is told about the block, over several blocks.

    The chain is a Pipeline holding spies, a nested Pipeline of spies, and an RfiMaskPipeline holding
    spies and a Pipeline of one more, in a random order. Every spy gets the block's beam_ids and t0
    (sometimes unknown), and runs on the launch stream."""

    (B, C, r) = (int(rng.integers(1, 4)), 32, 2)
    F = r * C
    (U, P) = random_time_geometry(rng)
    T = U + P
    spies = lambda: [_ToySpy(make_params(U, P)) for _ in range(int(rng.integers(1, 3)))]

    (a, b, c, d) = (spies(), spies(), spies(), spies())
    elements = a + [Pipeline(b), RfiMaskPipeline(c + [Pipeline(d)])]
    chain = Pipeline([elements[k] for k in rng.permutation(len(elements))])
    ctx = make_context(chain, make_plan(B, F, C, U))
    stream = cp.cuda.Stream()

    intensity = cp.zeros((B, F, T), dtype=cp.float32)
    rfi_mask = cp.full((B, C, T // 32), 0xffffffff, dtype=cp.uint32)
    nblocks = int(rng.integers(2, 4))
    for k in range(nblocks):
        known = bool(rng.uniform() < 0.75)
        ctx.beam_ids = [int(x) for x in rng.integers(0, 1 << 32, size=B)] if known else []
        ctx.t0 = (int(rng.integers(0, 1 << 40)) * U) if known else -1
        chain.launch(intensity, rfi_mask, ctx, stream=stream)
        for t in a + b + c + d:
            got = (t.seen['beam_ids'], t.seen['t0'], t.seen['stream_ptr'])
            want = (ctx.beam_ids, ctx.t0, stream.ptr)
            assert got == want, f'_check_launch_arguments: block {k}: (beam_ids, t0, stream) = {got}, want {want}'

    stream.synchronize()
    for t in a + b + c + d:
        assert (ctx[t.pa_count] == nblocks).all(), '_check_launch_arguments: a spy\'s pstate was overwritten'


def _check_globals(cp):
    """Which transforms share globals: those of a Pipeline, including a Pipeline inside it.

    The transforms of an RfiMaskPipeline have their own, so the same name is another array there, unless
    it is exported. And a global that is read before it is created, in the previous launch's
    version."""

    (B, F, C, T) = (1, 64, 32, 32)
    params = make_params(T, 0)
    plan = make_plan(B, F, C, T)
    (r1, r2, r3) = (_ToyGlobal(params), _ToyGlobal(params), _ToyGlobal(params))
    chain = Pipeline([Pipeline([_ToyGlobal(params, value=1)]),
                      RfiMaskPipeline([_ToyGlobal(params, value=2), Pipeline([r1])]),
                      Pipeline([r2]), r3])
    ctx = make_context(chain, plan)
    chain.launch(cp.zeros((B, F, T), dtype=cp.float32), cp.zeros((B, C, T // 32), dtype=cp.uint32), ctx)
    assert (r1.seen, r2.seen, r3.seen) == ([2]*3, [1]*3, [1]*3), (r1.seen, r2.seen, r3.seen)
    assert ctx.get_global('x').get().tolist() == [1]*3

    # A global doesn't pass from a pipeline to an RfiMaskPipeline inside it, or the other way.
    _expect_raise(RuntimeError, PipelineContext, Pipeline([_ToyGlobal(params, value=1), RfiMaskPipeline([_ToyGlobal(params)])]), plan,
                  match="no global 'x'")
    _expect_raise(RuntimeError, PipelineContext, Pipeline([RfiMaskPipeline([_ToyGlobal(params, value=1)]), _ToyGlobal(params)]), plan,
                  match="no global 'x'")

    # An exported global does pass from an RfiMaskPipeline to later transforms outside, and to the caller. The
    # transforms inside don't see it: there, 'x' is another array.
    (r1, r2) = (_ToyGlobal(params), _ToyGlobal(params))
    inner = [_ToyGlobal(params, value=1), Pipeline([_ToyGlobal(params, value=2, export=True)]), r1]
    chain = Pipeline([Pipeline([RfiMaskPipeline(inner)]), r2])
    ctx = make_context(chain, plan)
    chain.launch(cp.zeros((B, F, T), dtype=cp.float32), cp.zeros((B, C, T // 32), dtype=cp.uint32), ctx)
    assert (r1.seen, r2.seen) == ([1]*3, [2]*3), (r1.seen, r2.seen)
    assert ctx.get_global('x').get().tolist() == [2]*3
    _expect_raise(RuntimeError, PipelineContext, RfiMaskPipeline([_ToyGlobal(params, value=1, export=True), _ToyGlobal(params)]), plan,
                  match="no global 'x'")

    # The previous launch's values, inside an RfiMaskPipeline: zeros, then what the creator wrote last time.
    (r1, w1) = (_ToyGlobal(params, previous_launch=True), _ToyGlobal(params, value=5))
    chain = Pipeline([RfiMaskPipeline([r1, w1])])
    ctx = make_context(chain, plan)
    for want in (0, 5, 6):
        chain.launch(cp.zeros((B, F, T), dtype=cp.float32), cp.zeros((B, C, T // 32), dtype=cp.uint32), ctx)
        assert r1.seen == [want]*3, (want, r1.seen)
        w1.value = 6


def _check_stateful_toys(cp, rng):
    """Containers carry each stateful element's own state from block to block.

    A Pipeline holding two ToyStatefulTransforms and an RfiMaskPipeline holding two more (with different
    periods, so that their states differ), in a random order, is launched on a few random blocks,
    against a copy of each toy launched alone, by hand, with a context of its own (the
    RfiMaskPipeline's downsampling done by hand too). Bitwise: the same cupy code runs on the same
    arrays in the same order. A container whose elements share state, or that gives an element fresh
    state at each launch, fails here."""

    (B, C, r) = (int(rng.integers(1, 3)), int(rng.choice([32, 64])), int(rng.choice([2, 4])))
    F = r * C
    (U, P) = random_time_geometry(rng)
    T = U + P
    periods = [int(x) for x in rng.choice(np.arange(2, 12), size=4, replace=False)]
    inner = [ToyStatefulTransform(make_params(U, P), periods[0]), ToyStatefulTransform(make_params(U, P), periods[1])]
    if rng.uniform() < 0.5:
        inner.insert(1, _ToyThreshold(make_params(U, P), 60.4))
    outer = [ToyStatefulTransform(make_params(U, P), periods[2]), ToyStatefulTransform(make_params(U, P), periods[3]),
             RfiMaskPipeline(inner)]
    outer = [outer[k] for k in rng.permutation(3)]
    p = Pipeline(outer)
    ctx = make_context(p, make_plan(B, F, C, U))

    def alone(t):
        """A copy of the toy 't', as a function that launches it."""
        t2 = type(t).from_yaml_dict(t.to_yaml_dict(), t.params)
        ctx2 = make_context(t2, t.dedispersion_plan)
        return lambda i, m: t2.launch(i, m, ctx2)

    launch_alone = {id(t): alone(t) for t in inner + outer if not isinstance(t, RfiMaskPipeline)}
    downsampler = GpuWiDownsamplingKernel(r, 1, False)
    tag = f'_check_stateful_toys: B={B} F={F} C={C} U={U} P={P} {p!r}'

    (changed, any_good) = (False, False)
    for k in range(int(rng.integers(2, 5))):
        (intensity, good) = random_data(rng, p)
        any_good |= bool(good.any())
        (gi, gm) = (cp.asarray(intensity), cp.asarray(pack_rfi_mask(good)))
        (hi, hm) = (gi.copy(), gm.copy())

        p.launch(gi, gm, ctx)

        for t in outer:
            if isinstance(t, RfiMaskPipeline):
                i_ds = cp.empty((B, C, T), dtype=cp.float32)
                downsampler.launch_masked(i_ds, None, hi, hm)
                for u in inner:
                    launch_alone[id(u)](i_ds, hm)
            else:
                launch_alone[id(t)](hi, hm)

        _assert_equal(cp.asnumpy(gi), cp.asnumpy(hi), f'{tag}: block {k} intensity')
        assert np.array_equal(cp.asnumpy(gm), cp.asnumpy(hm)), f'{tag}: block {k} mask'
        changed |= not np.array_equal(cp.asnumpy(gm), pack_rfi_mask(good))

    # Not vacuous: the toys masked something (every row has a masked sample per period, at
    # most 11), unless every block was drawn fully masked already (a few percent of draws each).
    assert changed or not any_good, f'{tag}: the toys masked nothing'


def _check_devices(cp):
    """Every transform records the CUDA device current at its initialization, where its GPU memory is.

    It doesn't matter where it was constructed. launch() raises on any other device, or with a context on another
    device. With one GPU, only the recording is checked."""

    (B, F, C, T) = (1, 64, 64, 64)
    here = cp.cuda.Device().id
    plan = make_plan(B, F, C, T)
    t = _ToySpy(make_params(T, 0))
    p = Pipeline([t])
    ctx = PipelineContext(p, plan)
    assert t.cuda_device_id == p.cuda_device_id == ctx.cuda_device_id == here, (t.cuda_device_id, here)

    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev < 2:
        return

    def arrays():
        return (cp.zeros((B, F, T), dtype=cp.float32), cp.full((B, C, T // 32), 0xffffffff, dtype=cp.uint32))

    other = (here + 1) % ndev
    t = _ToySpy(make_params(T, 0))
    p = Pipeline([GpuBadChannelMask(make_params(T, 0), [(500.0, 520.0)]), t])       # the first one has a C++ array of its own
    with cp.cuda.Device(other):
        ctx = make_context(p, plan)
        p.launch(*arrays(), ctx)                # its own device: fine
        cp.cuda.get_current_stream().synchronize()
    assert (t.cuda_device_id, p.cuda_device_id) == (other, other)

    # Launched with 'here' current, on arrays that live there too (the conversion of a cupy
    # array to a C++ one already refuses an array from another device). What fails is the
    # transform's own memory, which is on 'other': without the check, an illegal memory access.
    for x in (t, p):
        try:
            x.launch(*arrays(), ctx)
        except RuntimeError as e:
            assert f'current CUDA device is {here}' in str(e) and f'device {other}' in str(e), str(e)
        else:
            raise AssertionError(f'{type(x).__name__} launched on device {here}, initialized on {other}')

    t = _ToySpy(make_params(T, 0))
    PipelineContext(t, plan)
    _expect_raise(RuntimeError, t.launch, *arrays(), ctx, match='PipelineContext is on CUDA device')


def _check_container_base(cp):
    """PipelineContainerBase: the base class of a transform that runs other transforms.

    The case that matters is a container defined OUTSIDE pirate_frb.chimefrb.
    chimefrb.utils decides whether to pass 'classes' down to a factory by testing
    issubclass(cls, PipelineContainerBase), so such a container must have its own elements
    resolved from the caller's list. Code that named the two pipeline classes instead would
    raise "unknown transform class_name '_ToyAdd'" here -- telling the caller to pass a class
    they had already passed."""

    (B, F, C, U, P) = (1, 64, 32, 64, 32)
    T = U + P
    G = (B, F, C, U, P)
    p = Pipeline([_ToyContainer([_ToyAdd(make_params(*G[3:]), 2.0), _ToyScale(make_params(*G[3:]), 3.0)])])
    d = p.to_yaml_dict()
    assert d['transforms'][0]['class_name'] == '_ToyContainer'
    assert _count_transforms(d) == 1 + 1 + 2

    back = Pipeline.from_yaml_dict(d, make_params(*G[3:]), classes=TOY_CLASSES)
    assert back.to_yaml_dict() == d, "a caller's own container did not round-trip through yaml"
    # ... and the classes= list really is what finds the nested toys.
    _expect_raise(ValueError, Pipeline.from_yaml_dict, d, make_params(*G[3:]))

    # It runs: (i + 2) * 3, through the container, on the caller's arrays.
    (gi, _) = _run(cp, back, make_context(back, make_plan(*G)), np.ones((B, F, T), dtype=np.float32), np.ones((B, C, T), dtype=bool))
    _assert_equal(gi, 9.0 * np.ones((B, F, T), dtype=np.float32), 'intensity through _ToyContainer')

    # Containers are PipelineContainerBase; leaf transforms are not.
    assert isinstance(p, PipelineContainerBase) and isinstance(back.transforms[0], PipelineContainerBase)
    assert isinstance(RfiMaskPipeline([_ToyAdd(make_params(U, P), 1.0)]), PipelineContainerBase)
    assert not isinstance(_ToyAdd(make_params(*G[3:]), 1.0), PipelineContainerBase)
    assert not isinstance(GpuBadChannelMask(make_params(*G[3:]), [(500.0, 520.0)]), PipelineContainerBase)

    # check_transforms(), called by name: it reports the class it was called on.
    (ts, params) = _ToyContainer.check_transforms([_ToyAdd(make_params(*G[3:]), 1.0)])
    assert (repr(params) == repr(make_params(*G[3:]))) and (len(ts) == 1) and isinstance(ts, tuple)
    _expect_raise(ValueError, _ToyContainer.check_transforms, [])
    _expect_raise(TypeError, _ToyContainer.check_transforms, [_DuckTransform(make_params(*G[3:]))])
    try:
        _ToyContainer.check_transforms([_ToyAdd(make_params(*G[3:]), 1.0), _ToyAdd(make_params(U + 32, P), 1.0)])
    except ValueError as e:
        assert str(e).startswith('_ToyContainer:'), str(e)
    else:
        raise AssertionError('check_transforms accepted a mixed geometry')


def _check_params(rng):
    """PipelineTransformParams: the copies, the rules, the optional parameters, and what a container does with them.

    A transform that needs an optional parameter must raise an exception if it is missing. In a container, transforms can
    have parameters that are missing in others, but not different ones."""

    given = dict(nt_node=int(rng.choice([32, 64, 128])), nfreq_intervals=int(rng.integers(1, 4)), seed=int(rng.integers(1, 1 << 63)))
    p = make_params(256, 128, **given)
    values = lambda p: {k: getattr(p, k) for k in p.names}
    assert values(p) == dict(nt_unpadded=256, nt_postpadding=128, detrender_nt_node=given['nt_node'],
                             detrender_nfreq_intervals=given['nfreq_intervals'], seed=given['seed'])
    t = _ToyAdd(p, 1.0)
    assert (t.nt_unpadded, t.nt_postpadding, t.nt_padded) == (256, 128, 384)
    assert values(t.params) == values(p)

    # replace() changes one value, and nothing else.
    assert values(p.replace(seed=5)) == {**values(p), 'seed': 5}
    _expect_raise(AttributeError, setattr, p, 'seed', 5)
    _expect_raise(TypeError, p.replace, no_such_parameter=1)

    # The splines must be given together.
    for bad in (dict(detrender_nt_node=0), dict(detrender_nfreq_intervals=0), dict(detrender_nt_node=-32)):
        _expect_raise(RuntimeError, _ToyAdd, p.replace(**bad), 1.0, match='detrender_nt_node')

    # Every transform with every parameter that it needs missing.
    (splines, seed) = (dict(detrender_nt_node=0, detrender_nfreq_intervals=0), dict(seed=0))
    cases = [(lambda p: BonsaiMaskFiller(p, 200.0, 400.0), (seed,)),
             (lambda p: MaskFillingJointDetrender(p, 200.0, 400.0, 0.02), (seed, splines)),
             (lambda p: CautiousVarianceEstimator(p, 200.0, 1.0), (splines,)),
             (lambda p: CautiousDetrender(p, 8.0, 0.02, 0.0), (seed, splines)),
             (lambda p: JointDetrender(p), (splines,)),
             (lambda p: JointDetrender(p, 'W'), (splines,)),
             (lambda p: AspirationalVarianceEstimator(p, 1.0, 0.2, 0.1, 0.0, 0.0), ()),
             (lambda p: GpuNestedBoxClipper(p, (16, 16), (16, 1), 4.5, None, (60.0, 0.003)), ())]
    for (make, needs) in cases:
        t = make(p)
        for missing in (seed, splines):
            if missing in needs:
                _expect_raise(RuntimeError, make, p.replace(**missing), match=f'{type(t).__name__}: the parameter')
            else:
                make(p.replace(**missing))

    # A container has what any of its transforms has.
    bare = make_params(256, 128)
    c = Pipeline([_ToyAdd(bare, 1.0), RfiMaskPipeline([_ToyAdd(bare, 1.0)]), JointDetrender(p.replace(seed=0), 'W'), BonsaiMaskFiller(p, 200.0, 400.0)])
    assert values(c.params) == values(p)
    assert values(RfiMaskPipeline([_ToyAdd(bare, 1.0), _ToyScale(p, 1.0)]).params) == values(p)
    for k in ('seed', 'detrender_nt_node', 'detrender_nfreq_intervals'):
        _expect_raise(ValueError, Pipeline, [_ToyAdd(p, 1.0), _ToyAdd(p.replace(**{k: getattr(p, k) + 1}), 1.0)], match=k)


class _ToyFlags(PythonTransform):
    """Does nothing, but has the given flags."""

    def __init__(self, params, weights, kernels):
        super().__init__(params)
        (self.uses_dedispersion_weights, self.uses_dedispersion_kernels) = (weights, kernels)

    def launch_checked(self, intensity, rfi_mask, ctx):
        pass


def _flags(t):
    return (t.uses_dedispersion_weights, t.uses_dedispersion_kernels)


def _check_initialize(rng):
    """PipelineTransform.initialize(): what a transform gets from the dedispersion plan, and which plans it refuses.

    Also the flags uses_dedispersion_{weights,kernels} in containers. (The flags of the transforms that are not toys:
    _check_config_files(). A transform that is initialized twice: test_pipeline_context.py.)"""

    from ..pirate_pybind11 import DedispersionPlan
    from . import ChimeDedisperser, ChimePipeline
    from .utils import check_no_search

    # What the plan says, inside and outside of an RfiMaskPipeline.
    (B, F, C, U, P) = (int(rng.integers(1, 4)), 128, 64, 256, 128)
    (dt, lo) = (float(rng.uniform(0.5e-3, 1.5e-3)), float(rng.uniform(300, 600)))
    params = make_params(U, P)
    plan = make_plan(B, F, C, U, dt_sample=dt, freq_range=(lo, 2*lo))
    (t, u) = (_ToyAdd(params, 1.0), _ToyAdd(params, 1.0))
    rfi = RfiMaskPipeline([Pipeline([u])])
    chain = Pipeline([t, rfi])
    assert not any(x.is_initialized for x in (t, u, rfi, chain))
    PipelineContext(chain, plan)
    for (x, nfreq) in ((t, F), (u, C), (rfi, F), (chain, F)):
        assert x.is_initialized and (x.nbeams, x.nfreq, x.nfreq_coarse, x.nt_unpadded, x.nt_postpadding, x.nt_padded) == (B, nfreq, C, U, P, U + P), x
        assert x.freq_range == (lo, 2*lo) and np.isclose(x.dt_sample, dt, rtol=1.0e-15, atol=0), x
        assert list(x.dedispersion_plan.config.zone_nfreq) == [nfreq], x
    assert chain.dedispersion_plan is t.dedispersion_plan is rfi.dedispersion_plan is plan
    assert plan.config.zone_nfreq == [F]                    # the RfiMaskPipeline has changed a copy

    # The rules for the config.
    def refused(match, **members):
        config = plan.config
        for (k, v) in members.items():
            setattr(config, k, v)
        bad = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
        for make in (lambda: _ToyAdd(params, 1.0), lambda: Pipeline([RfiMaskPipeline([_ToyAdd(params, 1.0)])])):
            _expect_raise(RuntimeError, PipelineContext, make(), bad, match=match)

    refused('beams_per_gpu == beams_per_batch', beams_per_gpu=2*B)
    refused('nt_unpadded to be time_samples_per_chunk', time_samples_per_chunk=2*U)
    refused('single frequency zone', zone_nfreq=[F//2, F//2], zone_nfreq_coarse=[C//2, C//2], zone_freq_edges=[lo, 1.5*lo, 2*lo])
    _expect_raise(TypeError, PipelineContext, _ToyAdd(params, 1.0), None)
    _expect_raise(TypeError, PipelineContext, _ToyAdd(params, 1.0), plan.config)
    _expect_raise(TypeError, PipelineContext, _ToyAdd(params, 1.0))

    # The flags of a container, at two depths.
    params = make_params(U, 0)
    config = make_plan(1, F, C, U).config
    minimal = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    complete = DedispersionPlan(config, input_freq_descending=True)
    ascending = DedispersionPlan(config)
    no_kernels = DedispersionPlan(config, gpu_kernels=False, input_freq_descending=True)
    plans = [(p.mega_ringbuf is not None, p.gpu_kernels, p.input_freq_descending) for p in (minimal, complete, ascending, no_kernels)]
    assert plans == [(False, False, False), (True, True, True), (True, True, False), (True, False, True)]

    assert _flags(_ToyAdd(params, 1.0)) == (False, False)
    for (weights, kernels) in ((False, False), (True, False), (True, True)):
        elements = [Pipeline([_ToyAdd(params, 1.0), _ToyFlags(params, weights, kernels)]), RfiMaskPipeline([_ToyAdd(params, 1.0)]),
                    _ToyFlags(params, bool(rng.integers(2)) and weights, False)]
        chain = Pipeline(elements[::-1] if rng.integers(2) else elements)
        assert _flags(elements[0]) == _flags(chain) == (weights, kernels)
        assert _flags(elements[1]) == (False, False)
        PipelineContext(chain, complete if kernels else minimal)
        ChimePipeline(chain=_ToyFlags(params, weights, kernels), plan=complete, prescale=1.0)
        if weights:
            _expect_raise(ValueError, check_no_search, chain, 'my_file.yml', match='my_file.yml: the chain has a transform')
        else:
            check_no_search(chain, 'my_file.yml')

    # A plan that isn't good enough, or contradictory flags.
    for (plan, weights, match) in ((minimal, True, '_ToyFlags: expected a dedispersion plan with'), (ascending, True, 'input_freq_descending=false'),
                                   (no_kernels, True, 'gpu_kernels=false'), (complete, False, 'implies')):
        make = lambda: _ToyFlags(params, weights, True)
        for f in (lambda: PipelineContext(make(), plan), lambda: ChimePipeline(make(), plan, 1.0)):
            _expect_raise(RuntimeError, f, match=match)
        _expect_raise(RuntimeError, PipelineContext, Pipeline([_ToyAdd(params, 1.0), make()]), plan, match=match.replace('_ToyFlags', 'Pipeline'))
        if plan is not complete:
            _expect_raise(RuntimeError, PipelineContext, ChimeDedisperser(params), plan, match='ChimeDedisperser: expected a dedispersion plan with')

    # The search needs the data at full resolution.
    _expect_raise(ValueError, RfiMaskPipeline, [_ToyAdd(params, 1.0), _ToyFlags(params, True, False)], match='_ToyFlags is a part of the search')


# Attributes of C++ transforms that are only known after the initialization, besides those of PipelineTransform.
_FIT_COUNTS = ('flag_counts', 'iteration_counts', 'failed_counts', 'limit_counts')
_LATE_ATTRIBUTES = {
    'GpuBadChannelMask': ('nmasked', 'keep'),
    'GpuStdDevClipper': ('F_ds', 'wrms_L', 'wrms_R'),
    'GpuIntensityClipper': ('F_ds', 'wrms_L', 'wrms_R'),
    'GpuSplineDetrender': ('nfrange', 'channels_per_range', 'solve_threads'),
    'BonsaiMaskFiller': ('var_weight', 'w_clamp'),
    'JointDetrender': _FIT_COUNTS,
    'MaskFillingJointDetrender': (*_FIT_COUNTS, 'var_weight', 'w_clamp', 'floored_counts'),
    'CautiousVarianceEstimator': (*_FIT_COUNTS, 'var_weight'),
    'CautiousDetrender': (*_FIT_COUNTS, 'kappa', 'floored_counts'),
    'AspirationalVarianceEstimator': ('line_halfwidth', 'nfreq_local'),
}


def _check_late_attributes():
    """An attribute that is only known after the initialization raises an exception before, instead of returning a meaningless number.

    And what a transform must have before: its yaml form, and its repr()."""

    params = make_params(1024, 128, nt_node=128, nfreq_intervals=2, seed=1)
    transforms = [
        GpuBadChannelMask(params, [(500.0, 520.0)]),
        GpuStdDevClipper(params, 'time', 3.0, 1, 1, True),
        GpuIntensityClipper(params, 'freq', 5.0, 1, 1, 2, 3.0, True),
        GpuNestedBoxClipper(params, (16, 16), (16, 1), 4.5, None, (60.0, 0.003)),
        GpuPolynomialDetrender(params, 2, 0.01, 128),
        GpuSplineDetrender(params, 3, 3.0e-4),
        BonsaiMaskFiller(params, 200.0, 400.0),
        JointDetrender(params),
        MaskFillingJointDetrender(params, 200.0, 400.0, 0.02),
        CautiousVarianceEstimator(params, 200.0, 1.0),
        CautiousDetrender(params, 8.0, 0.02, 0.0),
        AspirationalVarianceEstimator(params, 1.0, 0.2, 0.1, 0.0, 0.0),
        ExamplePythonTransform(params),
        Pipeline([_ToyAdd(params, 1.0)])]
    assert set(_LATE_ATTRIBUTES) <= {type(t).__name__ for t in transforms}

    plan = make_plan(1, 64, 64, 1024)
    for t in transforms:
        name = type(t).__name__
        late = ('nbeams', 'nfreq', 'nfreq_coarse', 'dt_sample', 'freq_range', 'dedispersion_plan', 'cuda_device_id', 'prelude_timescale',
                *_LATE_ATTRIBUTES.get(name, ()))
        for k in late:
            _expect_raise(RuntimeError, getattr, t, k, match=f'{name}.{k} is only known after')
        assert repr(t).startswith(f'{name}(nt_unpadded=1024, nt_postpadding=128, not initialized'), repr(t)
        d = t.to_yaml_dict()

        if name == 'CautiousDetrender':                  # it needs a global 'V'
            source = ToyGlobalSource(params, {'V': ((1, 64, 36), 'float32')})
            PipelineContext(Pipeline([source, t]), plan)
        else:
            PipelineContext(t, plan)
        for k in late:
            assert getattr(t, k) is not None, (name, k)
        assert repr(t).startswith(f'{name}(nbeams=1, nfreq=64, nfreq_coarse=64, nt_unpadded=1024, nt_postpadding=128'), repr(t)
        assert t.to_yaml_dict() == d, name


def _check_fail_fast():
    """The first stage of the initialization, for the pipeline files in configs/chimefrb/.

    It works in a process that can't see a GPU. And it refuses these files, after a typical mistake."""

    import glob
    import subprocess
    import sys
    from . import ChimePipelineConfig
    from .utils import source_configs_dir

    paths = sorted(glob.glob(os.path.join(source_configs_dir(), 'pipeline_*.yml')))
    if not paths:
        return           # (_check_config_files() explains this)

    dedispersion = os.path.join(source_configs_dir(), 'dedisperser_nosb.yml')
    code = ('import sys\n'
            'from pirate_frb.chimefrb import ChimePipelineConfig\n'
            'for path in sys.argv[2:]:\n'
            '    chain = ChimePipelineConfig.from_files(path, dedispersion=sys.argv[1]).build_chain()\n'
            '    assert chain.uses_dedispersion_kernels and not chain.is_initialized\n'
            '    chain.to_yaml_dict()\n')
    r = subprocess.run([sys.executable, '-c', code, dedispersion, *paths], env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}, capture_output=True, text=True)
    assert r.returncode == 0, f'test_pipeline: the chains of configs/chimefrb/ could not be built without a GPU:\n{r.stderr}'

    def refused(pipeline, old, new, match, role='pipeline'):
        config = ChimePipelineConfig.from_files(os.path.join(source_configs_dir(), pipeline), dedispersion=dedispersion)
        texts = dict(pipeline=config.pipeline_yaml, rfi=config.rfi_yaml)
        assert texts[role].count(old) >= 1, (pipeline, old)
        texts[role] = texts[role].replace(old, new, 1)
        f = lambda: ChimePipelineConfig(texts['pipeline'], texts['rfi'], config.dedispersion_yaml).build_chain()
        _expect_raise((ValueError, RuntimeError, TypeError), f, match=match)

    (cautious, aspirational, original) = ('pipeline_cautious.yml', 'pipeline_aspirational.yml', 'pipeline_fake_bonsai_original.yml')
    refused(cautious, 'detrender_nt_node: 512', 'detrender_nt_node: 768', 'multiples of nt_node')
    refused(cautious, 'nt_postpadding: 1024', 'nt_postpadding: 1000', 'nt_postpadding')
    refused(cautious, 'nt_postpadding: 1024', 'nt_postpadding: 0', 'nt_postpadding')
    refused(cautious, 'seed: 137', '', "'seed' is missing")
    refused(cautious, 'variance_correction: 1.0044', 'variance_correction: -1.0', 'variance_correction')
    refused(cautious, 'n_out_timescale: 8.0', 'n_out_timescal: 8.0', 'n_out_timescal')
    refused(cautious, 'guard: true', 'guard: 1', 'guard')
    refused(cautious, 'channel_correlation: [0.187,', 'channel_correlation: [', 'channel_correlation')
    refused(cautious, 'normalized_mean_square: true', 'normalized_mean_square: 1', 'normalized_mean_square')
    refused(aspirational, 'chime_typical_noise.npz', 'chime_typical_nois.npz', 'no such file')
    refused(aspirational, 'detrender_nfreq_intervals: 6', 'detrender_nfreq_intervals: 5', 'is for nfreq_intervals=6')       # of the loss correction
    refused(aspirational, 'max_drift: 0.5', 'max_drift: 0.0', 'max_drift')
    refused(original, 'variance_timescale: ', 'variance_timescale: -', 'variance_timescale')
    refused(original, 'class_name: ChimeDedisperser', 'class_name: ChimeDedispenser', 'ChimeDedispenser')
    refused(original, 'mask_ranges:', 'mask_range:', 'mask_range', role='rfi')
    refused(original, '- [440.2099609375, 440.4052734375]', '- [440.4052734375, 440.2099609375]', 'lo < hi', role='rfi')
    refused(cautious, '-   class_name: GpuBadChannelMask', '-   {class_name: ChimeDedisperser, output_variance: true, normalized_mean_square: false}\n-   class_name: GpuBadChannelMask',
            'ChimeDedisperser is a part of the search', role='rfi')


def _check_real_transforms(cp, rng):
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

    assert _count_transforms(p.to_yaml_dict()) == 1 + 1 + 1 + 5 + 1

    intensity = (100.0 + rng.standard_normal((B, F, T))).astype(np.float32)
    intensity[0, 14, 3] = 1.0e4                                  # a spike for the clippers
    good = (rng.uniform(size=(B, C, T)) < 0.9)
    intensity = fill_masked_samples(rng, intensity, np.repeat(good, F // C, axis=1))

    (gi, gg) = _run(cp, p, make_context(p, make_plan(B, F, C, U)), intensity, good)
    assert np.isfinite(gi[np.repeat(gg, F // C, axis=1)]).all(), 'the real chain produced non-finite output'
    assert (~gg).sum() > (~good).sum(), 'the real chain masked nothing'
    assert not (gg & ~good).any(), 'a masked sample became good'


def _check_example_transform(cp, rng):
    """ExamplePythonTransform on Gaussian data with eight planted 10-sigma outliers.

    The eight are masked, nothing within 2.5 sigma of its row mean is, the intensity is untouched, and
    a NaN at a masked sample changes nothing."""

    (B, F, T) = (2, 16, 256)
    intensity = rng.standard_normal((B, F, T)).astype(np.float32)
    good = np.ones((B, F, T), dtype=bool)

    flat = rng.choice(B * F * T, size=8, replace=False)
    planted = np.zeros(B * F * T, dtype=bool)
    planted[flat] = True
    planted = planted.reshape(B, F, T)
    intensity[planted] = 10.0 * rng.choice([-1.0, 1.0], size=8)

    ex = ExamplePythonTransform(make_params(T, 0), sigma=3.0)
    ctx = make_context(ex, make_plan(B, F, F, T))
    (gi, gg) = _run(cp, ex, ctx, intensity, good)

    assert np.array_equal(gi, intensity), 'ExamplePythonTransform modified the intensity'
    assert (~gg[planted]).all(), 'a planted 10-sigma outlier was not masked'
    d = np.abs(intensity - intensity.mean(axis=2, keepdims=True))
    assert gg[d < 2.5].all(), 'a sample within 2.5 sigma of its row mean was masked'

    good[0, 0, 5] = False
    (_, gg0) = _run(cp, ex, ctx, intensity, good)
    poisoned = intensity.copy()
    poisoned[0, 0, 5] = np.nan
    (_, gg1) = _run(cp, ex, ctx, poisoned, good)
    assert np.array_equal(gg0, gg1), 'a NaN at a masked sample changed the result'

    _expect_raise(RuntimeError, PipelineContext, ExamplePythonTransform(make_params(T, 0)), make_plan(B, F, F // 2, T))    # nfreq_coarse != nfreq

    d = ex.to_yaml_dict()
    assert transform_from_yaml_dict(d, make_params(T, 0)).to_yaml_dict() == d


# -------------------------------------------------------------------------------------------------


# GPU memory of three pipelines in configs/chimefrb/ with their default rfi files, in bytes: (scratch, pstate), without
# the last two transforms (BonsaiSnrmapWeights and ChimeDedisperser, whose arrays are larger than all others).
# _check_config_files() checks that these pipelines need no more than this. If a change of a transform makes a pipeline larger
# on purpose, then update the numbers.
_CHAIN_NBYTES = {'pipeline_fake_bonsai_original.yml': (34111488, 196608),
                 'pipeline_fake_bonsai_joint_detrender.yml': (108267264, 35979904),
                 'pipeline_fake_bonsai.yml': (154404736, 38077056)}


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

      - A pipeline file (class_name ChimePipeline) builds with its default rfi file, at CHIME's channel counts: with its
        default dedispersion file, or with each of the dedispersion files if it has no default. Two exceptions:
        BonsaiSnrmapWeights refuses a dedispersion file with early triggers, CautiousSnrmapWeights one whose weights don't
        have one value per 64 trial DMs, and the check is that they do.
      - An rfi file (class_name RfiMaskPipeline) is read, for blocks of 4096 samples with a postpadding of 1024, and its
        yaml form is the dict in the file.
      - Any other file is a dedispersion config, which ChimeDedisperser accepts.

    Some files are checked further:

      - The transforms of a pipeline have the right flags uses_dedispersion_{weights,kernels} (_SEARCH_TRANSFORMS).
      - The prelude_timescale of our pipelines is that of the slowest transform (_PRELUDE_TIMESCALES).
      - The last two transforms of the pipelines in _CHAIN_NBYTES are BonsaiSnrmapWeights and
        ChimeDedisperser. The others need no more GPU memory than in _CHAIN_NBYTES.
      - The files rfi_21_03_07_*.yml have the same bad channels and the same clippers, apart from GpuNestedBoxClippers.

    The directory is in the source tree, which a non-editable install does not have: then this
    says so (with ``verbose``) and checks nothing."""

    import glob
    from . import BonsaiSnrmapWeights, ChimeDedisperser, ChimePipelineConfig
    from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
    from .utils import read_yaml, source_configs_dir

    paths = sorted(glob.glob(os.path.join(source_configs_dir(), '*.yml')))
    if not paths:
        if verbose:
            atomic_print(f'    test_pipeline: no yaml files in {source_configs_dir()} (not an editable install?),'
                         f' the committed configs were not checked')
        return

    by_class = {}
    for path in paths:
        by_class.setdefault(read_yaml(path).get('class_name'), []).append(path)
    (pipelines, rfi_files, dedispersion) = (by_class.pop(k, []) for k in ('ChimePipeline', 'RfiMaskPipeline', None))
    assert not by_class, f'configs/chimefrb/ has files of an unknown kind: {by_class}'
    assert {os.path.basename(f) for f in pipelines} >= set(_PRELUDE_TIMESCALES) >= set(_CHAIN_NBYTES), pipelines

    clippers = []       # of the files rfi_21_03_07_*.yml
    for path in rfi_files:
        d = read_yaml(path)
        chain = RfiMaskPipeline.read_yaml_file(path, make_params(4096, 1024, nt_node=512, nfreq_intervals=6))
        PipelineContext(chain, make_plan(1, 16384, 1024, 4096))
        assert chain.to_yaml_dict() == d, f'{path}: the chain built from the file has a different yaml form'
        if os.path.basename(path).startswith('rfi_21_03_07_'):
            clippers.append([t for t in d['transforms'] if (t['class_name'] != 'GpuNestedBoxClipper') and ('Detrender' not in t['class_name'])])
    assert (len(clippers) >= 2) and all(c == clippers[0] for c in clippers), \
        'the files configs/chimefrb/rfi_21_03_07_*.yml have different bad channels or clippers'

    plans = {}          # text of a dedispersion file -> plan. A plan takes a second, and can be used for all chains
    for path in dedispersion:
        plan = plans[open(path).read()] = DedispersionPlan(DedispersionConfig.from_yaml(path), input_freq_descending=True)
        params = make_params(4096, 0)
        PipelineContext(Pipeline([ToyGlobalSource(params, weight_arrays(plan)), ChimeDedisperser(params)]), plan)

    for path in pipelines:
        d = read_yaml(path)
        classes = {t.get('class_name') for t in d['transforms']}
        for dd in ([None] if (d['default_files']['dedispersion'] is not None) else dedispersion):
            c = ChimePipelineConfig.from_files(path, dedispersion=dd)
            trees = c.dedispersion_config.primary_trees
            chain = c.build_chain()
            assert chain.uses_dedispersion_kernels, path
            plan = plans[c.dedispersion_yaml]
            if ('BonsaiSnrmapWeights' in classes) and any(pt.num_early_triggers for pt in trees):
                _expect_raise(ValueError, PipelineContext, chain, plan, match='expected no early triggers')
            elif ('CautiousSnrmapWeights' in classes) and any(pt.wt_dm_downsampling != 64 for pt in trees):
                _expect_raise(RuntimeError, PipelineContext, chain, plan, match='wt_dm_downsampling=')
            else:
                d1 = chain.to_yaml_dict()
                PipelineContext(chain, plan)
                assert chain.to_yaml_dict() == d1, path
                good = (c, chain, plan)
        (config, chain, plan) = good

        leaves = [x for t in chain.transforms for x in getattr(t, 'transforms', [t])]
        for t in leaves:
            assert _flags(t) == _SEARCH_TRANSFORMS.get(type(t).__name__, (False, False)), (path, t)
        assert _flags(chain) == (True, True), path

        want = _PRELUDE_TIMESCALES.get(os.path.basename(path))
        assert want in (None, chain.prelude_timescale), f'{path}: prelude_timescale={chain.prelude_timescale}, expected {want}'

        if os.path.basename(path) not in _CHAIN_NBYTES:
            continue

        assert [type(t) for t in chain.transforms[-2:]] == [BonsaiSnrmapWeights, ChimeDedisperser], path
        chain = config.build_chain(ntransforms=len(chain.transforms) - 2)
        ctx = PipelineContext(chain, plan)
        assert ctx.has_global('V') and ctx.has_global('W'), path
        (scratch, pstate) = _CHAIN_NBYTES[os.path.basename(path)]
        assert (ctx.scratch_nbytes <= scratch) and (ctx.pstate_nbytes <= pstate), \
            f'{path}: the chain needs {ctx.scratch_nbytes} bytes of scratch and {ctx.pstate_nbytes} of pstate'


def test_pipeline(iteration=0, rng=None, verbose=False):
    """One random pipeline of toy transforms, launched and checked against its closed-form result.

    It is then round-tripped through yaml; on iteration 0, also the legacy json reader, the
    committed configs/chimefrb/ files, the refused arguments, PythonTransform's contract for a
    python transform, the device rules, a smoke launch of the real transforms,
    ExamplePythonTransform, PipelineTransformParams, and the two stages of the initialization."""

    try:
        import cupy as cp
    except ImportError:
        if verbose:
            atomic_print('    test_pipeline: cupy not available, skipped')
        return

    rng = _default_rng(rng)

    (p, shape) = random_pipeline(rng)
    ctx = make_context(p, make_plan(*shape))
    (intensity, good) = random_data(rng, p)
    (want_i, want_g) = predict(p, intensity, good)
    tag = f'({p!r})'

    # (a) The pipeline against its prediction.
    (gi, gg) = _run(cp, p, ctx, intensity, good)
    _assert_equal(gi, want_i, f'intensity {tag}')
    _assert_equal(gg, want_g, f'mask {tag}')

    # (b) yaml round trip: the dict, and the reconstruction's output. The toys are not part of
    # pirate_frb.chimefrb, so the reader needs classes=; without it, it must say so.
    assert (p.nbeams, p.nfreq, p.nfreq_coarse, p.nt_unpadded, p.nt_postpadding) == shape, tag
    d = p.to_yaml_dict()
    d2 = yaml.safe_load(yaml.safe_dump(d, sort_keys=False))
    assert d2 == d, f'yaml.safe_dump/safe_load changed the dict {tag}'
    p2 = Pipeline.from_yaml_dict(d2, make_params(*shape[3:]), classes=TOY_CLASSES)
    assert p2.to_yaml_dict() == d, f'yaml round trip changed the pipeline {tag}'
    ctx2 = make_context(p2, make_plan(*shape))
    assert ctx2.scratch_nbytes == ctx.scratch_nbytes
    (gi, gg) = _run(cp, p2, ctx2, intensity, good)
    _assert_equal(gi, want_i, f'intensity after yaml round trip {tag}')
    _assert_equal(gg, want_g, f'mask after yaml round trip {tag}')
    _expect_raise(ValueError, Pipeline.from_yaml_dict, d2, make_params(*shape[3:]))

    # Several blocks: stateful transforms, and what the elements of a nested chain are told about the block.
    _check_stateful_toys(cp, rng)
    _check_launch_arguments(cp, rng)

    if iteration == 0:
        _check_legacy_json()
        _check_json2yaml()
        _check_yaml_files()
        _check_legacy_block_length()
        _check_config_files(verbose)
        _check_arguments()
        _check_base_class(cp)
        _check_globals(cp)
        _check_container_base(cp)
        _check_devices(cp)
        _check_real_transforms(cp, rng)
        _check_params(rng)
        _check_initialize(rng)
        _check_late_attributes()
        _check_fail_fast()
        _check_example_transform(cp, rng)

    if verbose:
        atomic_print(f'    test_pipeline: {p!r}: {int((good & ~want_g).sum())} of {int(good.sum())} good samples'
                     f' masked: ok')
