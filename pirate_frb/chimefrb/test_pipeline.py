"""Tests for Pipeline and RfiMaskPipeline (the containers of the chimefrb port), and for
GpuPythonTransform (the base class of every transform written in python) together with the
python side of GpuTransform underneath it.

Dispatched from ``python -m pirate_frb test --cfrb``.

WHAT IS TESTED, AND HOW. The transforms themselves are tested by their own files. The
containers are a few dozen lines of glue, and a mistake in that glue is GROSS: transforms
run in the wrong order or on the wrong arrays, a scratch region too small or overlapping
another, a sub-pipeline that touches the full-resolution intensity, downsamples it wrongly
or runs its transforms on the wrong mask, a yaml or json field dropped or misread. So this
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
it, with its mask filler and without (--no-mask-filler); the root keys of a chain file
(nt_unpadded, nt_postpadding) and the legacy json's block length; every committed yaml file in
configs/chimefrb/ (each chain builds and writes back its own dict); a list of arguments that
must be refused; the base class's contract for a python subclass (the arguments
launch_checked() receives, the stream, the error messages); one smoke launch of a chain of the
REAL transforms (which catches a scratch accounting error, since the C++ transforms assert
their scratch size); and ExamplePythonTransform on planted outliers.
"""

import copy
import os
import tempfile

import numpy as np
import yaml

from . import (ExamplePythonTransform, GpuBadChannelMask, GpuContainerBase,
               GpuIntensityClipper, GpuPolynomialDetrender, GpuPythonTransform,
               GpuSplineDetrender, GpuStdDevClipper, GpuTransform, RfiMaskPipeline,
               Pipeline)
from .utils import (legacy_chain_from_json, pack_rfi_mask, transform_from_json_dict, transform_from_yaml_dict,
                    unpack_rfi_mask, yaml_string)
from ..utils import atomic_print
from .cpp_transforms import GpuWiDownsamplingKernel
from .testutils import (ToyStatefulTransform, default_rng as _default_rng, fill_masked_samples, random_good_samples,
                        random_nt_postpadding)


# -------------------------------------------------------------------------------------------------
#
# Toy transforms. Each is a complete transform (GpuPythonTransform supplies the checked launch),
# so they also exercise the base class and the 'classes=' mechanism of the yaml reader, which
# is how the reader finds classes that are not part of pirate_frb.chimefrb.


class _ToyAdd(GpuPythonTransform):
    """intensity += c. Asks for scratch: inside an RfiMaskPipeline, a wrong scratch offset
    shows up as a too-small or overlapping scratch, which the base class's checks refuse."""

    SCRATCH_NELTS = 1024

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, c):
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, scratch_nelts=self.SCRATCH_NELTS)
        self.c = float(c)

    def launch_checked(self, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0):
        assert scratch.shape == (self.SCRATCH_NELTS,)
        intensity += self.c

    def to_yaml_dict(self):
        return {'class_name': '_ToyAdd', 'c': self.c}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        cls.check_yaml_keys(d, ['c'])
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, d['c'])


class _ToyScale(GpuPythonTransform):
    """intensity *= m."""

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, m):
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
        self.m = float(m)

    def launch_checked(self, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0):
        intensity *= self.m

    def to_yaml_dict(self):
        return {'class_name': '_ToyScale', 'm': self.m}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        cls.check_yaml_keys(d, ['m'])
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, d['m'])


class _ToyZeroChannels(GpuPythonTransform):
    """Masks every step-th channel of the mask: rfi_mask[:, ::step, :] = 0."""

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, step):
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
        self.step = int(step)

    def launch_checked(self, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0):
        rfi_mask[:, ::self.step, :] = 0

    def to_yaml_dict(self):
        return {'class_name': '_ToyZeroChannels', 'step': self.step}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        cls.check_yaml_keys(d, ['step'])
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, d['step'])


class _ToyThreshold(GpuPythonTransform):
    """Masks every sample whose intensity exceeds 'cutoff'. Needs nfreq == nfreq_rfi."""

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, cutoff):
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
        assert nfreq == nfreq_rfi
        self.cutoff = float(cutoff)

    def launch_checked(self, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0):
        rfi_mask &= pack_rfi_mask(~(intensity > self.cutoff))

    def to_yaml_dict(self):
        return {'class_name': '_ToyThreshold', 'cutoff': self.cutoff}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        cls.check_yaml_keys(d, ['cutoff'])
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, d['cutoff'])


class _ToyContainer(GpuContainerBase):
    """The smallest possible container: runs its elements in order, at its own geometry.

    It exercises GpuContainerBase's helpers, and it stands in for a container written
    OUTSIDE pirate_frb.chimefrb, which is the case chimefrb.utils has to get right (see
    _check_container_base)."""

    def __init__(self, transforms):
        (transforms, (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)) = self.check_transforms(transforms)
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding,
                         scratch_nelts=self.max_scratch_nelts(transforms),
                         pstate_nelts=self.pstate_layout(transforms)[1],
                         uses_variance_estimates=self.any_uses_variance_estimates(transforms))
        self.transforms = transforms

    def launch_checked(self, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0):
        self.launch_transforms(intensity, rfi_mask, bonsai_varest=bonsai_varest, pstate=pstate, scratch=scratch,
                               beam_id=beam_id, t0=t0)

    def to_yaml_dict(self):
        return {'class_name': '_ToyContainer', 'transforms': self.transforms_yaml_list()}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, classes=None, **context):
        cls.check_yaml_keys(d, ['transforms'])
        return cls(cls.transforms_from_yaml_list(d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, classes,
                                                 **context))


class _DuckTransform:
    """Has every attribute and method of a transform, but subclasses neither GpuPythonTransform
    nor GpuTransform. A pipeline must refuse it: the base class is where the launch
    checks live."""

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        (self.nbeams, self.nfreq, self.nfreq_rfi) = (nbeams, nfreq, nfreq_rfi)
        (self.nt_unpadded, self.nt_postpadding, self.nt_padded) = (nt_unpadded, nt_postpadding, nt_unpadded + nt_postpadding)
        (self.scratch_nelts, self.pstate_nelts, self.uses_variance_estimates) = (0, 0, False)

    def launch(self, intensity, rfi_mask, *, scratch, bonsai_varest=None, pstate=None, beam_id=None, t0=None, stream=None):
        pass

    def to_yaml_dict(self):
        return {'class_name': '_DuckTransform'}


class _ToySpy(GpuPythonTransform):
    """Records what its launch_checked() was handed -- the current stream, the shapes and
    dtypes of bonsai_varest, pstate and scratch, the mask's dtype, the five arrays' device pointers,
    beam_id and t0, and the first element of bonsai_varest on entry -- then adds 1 to every element of
    its pstate, and of bonsai_varest if it uses it, which is how a test sees that the state persists
    from launch to launch, that no other transform writes a pstate slice, and that bonsai_varest is
    one array shared in chain order. Modifies nothing else. This is the check of the base
    class's contract for a python subclass; give it distinct scratch_nelts and pstate_nelts, so
    that the two arrays cannot be mistaken for each other."""

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, scratch_nelts, pstate_nelts=0,
                 uses_variance_estimates=False):
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, scratch_nelts=scratch_nelts,
                         pstate_nelts=pstate_nelts, uses_variance_estimates=uses_variance_estimates)
        self.seen = None

    def launch_checked(self, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0):
        import cupy as cp
        self.seen = dict(stream_ptr=cp.cuda.get_current_stream().ptr,
                         scratch_shape=scratch.shape, scratch_dtype=scratch.dtype, mask_dtype=rfi_mask.dtype,
                         pstate_shape=pstate.shape, pstate_dtype=pstate.dtype,
                         bonsai_varest_shape=bonsai_varest.shape, bonsai_varest_dtype=bonsai_varest.dtype,
                         ptrs=(intensity.data.ptr, rfi_mask.data.ptr, bonsai_varest.data.ptr, pstate.data.ptr,
                               scratch.data.ptr),
                         beam_id=beam_id, t0=t0,
                         bonsai_varest_first=(float(bonsai_varest.ravel()[0]) if (bonsai_varest.size > 0) else None))
        pstate += 1
        if self.uses_variance_estimates:
            bonsai_varest += 1


TOY_CLASSES = [_ToyAdd, _ToyScale, _ToyZeroChannels, _ToyThreshold, _ToyContainer]


def predict(pipeline, intensity, good):
    """The closed-form effect of a pipeline of toys on numpy (intensity, good), where 'good' is a
    bool mask at nfreq_rfi channels: what the toys do, in order, with an RfiMaskPipeline written
    out -- its transforms see the mean of the good samples of each mask channel (0 where there
    are none), at full time resolution, and act on the caller's mask, and its changes to that
    intensity are discarded. Exact on integer data, as long as no threshold is near a mean of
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
            (C, r) = (t.nfreq_rfi, F // t.nfreq_rfi)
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
    """A random (nt_unpadded, nt_postpadding): nt_unpadded 32, 64 or 96, and nt_postpadding 0
    half of the time, else 32 or 64 (testutils.random_nt_postpadding()) -- so that both the
    plain block and a postpadded one are drawn often, and a postpadding longer than the block
    sometimes. The toys treat all nt_padded samples alike, so what this exercises is the
    containers' plumbing of the two numbers (e.g. RfiMaskPipeline's downsampled scratch, which
    covers nt_padded)."""
    nt_unpadded = 32 * int(rng.integers(1, 4))
    return (nt_unpadded, random_nt_postpadding(rng, max_words=2))


def random_pipeline(rng):
    """One random pipeline in the production's shape: a Pipeline holding, in a random order,
    a _ToyAdd, a _ToyScale, and an RfiMaskPipeline of [_ToyAdd, _ToyThreshold, _ToyZeroChannels],
    also in a random order, at a random time geometry (random_time_geometry()).

    Small integer constants, so that the full-resolution intensity is exact in float32. The
    mean of r integers is a multiple of 1/r, with r = 2, 3 or 4, and the threshold is an integer
    plus 0.4, at least 1/15 from any such mean, so that the float32 division of the downsampler
    cannot decide it.
    """

    nbeams = int(rng.integers(1, 3))
    nfreq_rfi = int(rng.choice([32, 64]))
    r = int(rng.choice([2, 3, 4]))
    (nt_unpadded, nt_postpadding) = random_time_geometry(rng)
    nfreq = r * nfreq_rfi

    g = (nbeams, nfreq_rfi, nfreq_rfi, nt_unpadded, nt_postpadding)
    inner = [_ToyAdd(*g, int(rng.integers(1, 6))),
             _ToyThreshold(*g, int(rng.integers(20, 200)) + 0.4),
             _ToyZeroChannels(*g, int(rng.integers(1, 4)))]
    inner = [inner[k] for k in rng.permutation(3)]

    G = (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
    outer = [_ToyAdd(*G, int(rng.integers(1, 6))),
             _ToyScale(*G, int(rng.integers(2, 5))),
             RfiMaskPipeline(inner, nfreq)]
    return Pipeline([outer[k] for k in rng.permutation(3)])


def random_data(rng, p):
    """Integer-valued float32 intensity in 0..100, of the shape of pipeline 'p', and a random mask
    at nfreq_rfi channels; half of the time, NaN, infinities or large numbers at the masked
    samples."""
    intensity = rng.integers(0, 101, size=(p.nbeams, p.nfreq, p.nt_padded)).astype(np.float32)
    good = random_good_samples(rng, p.nbeams, p.nfreq_rfi, p.nt_padded)
    if rng.uniform() < 0.5:
        intensity = fill_masked_samples(rng, intensity, np.repeat(good, p.nfreq // p.nfreq_rfi, axis=1))
    return (intensity, good)


def _run(cp, pipeline, intensity, good, scratch):
    """Launch on numpy inputs; returns (intensity, good) after the launch."""
    gi = cp.asarray(intensity)
    gm = cp.asarray(pack_rfi_mask(good))
    pipeline.launch(gi, gm, scratch=scratch)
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
# (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding) = (1, 512, 128, 1024, 0): an ignored
# element in each pipeline; a badchannel_mask (whose band is assumed); a wi_sub_pipeline in the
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
    (nbeams, nfreq, nfreq_rfi, ntime) = (1, 512, 128, 1024)
    geom = (nbeams, nfreq, nfreq_rfi, ntime, 0)
    p = Pipeline.from_json_dict(LEGACY_JSON, *geom)
    assert (p.nbeams, p.nfreq, p.nfreq_rfi, p.nt_unpadded, p.nt_postpadding) == geom
    assert len(p.transforms) == 4, 'mask_counter should have been skipped'

    (bcm, sub1, sub2, poly) = p.transforms
    assert isinstance(bcm, GpuBadChannelMask)
    assert bcm.freq_range == (400.0, 800.0) and bcm.mask_ranges == [(440.2099609375, 440.4052734375)]
    assert (bcm.nfreq, bcm.nfreq_rfi, bcm.nmasked) == (nfreq, nfreq_rfi, 1)

    assert isinstance(sub1, RfiMaskPipeline)
    assert (sub1.nbeams, sub1.nfreq, sub1.nfreq_rfi, sub1.nt_unpadded, sub1.nt_postpadding) == geom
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
    assert (poly.nfreq, poly.nfreq_rfi) == (nfreq, nfreq_rfi)

    # The real transforms' yaml methods: a dict round trip, and the file-level string.
    d = p.to_yaml_dict()
    d2 = yaml.safe_load(yaml.safe_dump(d, sort_keys=False))
    assert d2 == d, 'yaml.safe_dump/safe_load changed the dict (a non-plain type in to_yaml_dict?)'
    p2 = Pipeline.from_yaml_dict(d2, *geom)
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
        p3 = Pipeline.read_yaml_file(fname, nbeams=nbeams, nfreq=nfreq, nfreq_rfi=nfreq_rfi, nt_unpadded=ntime,
                                     nt_postpadding=0)
        assert p3.to_yaml_dict() == d, 'write_yaml_file/read_yaml_file changed the pipeline'
        assert open(fname).readline().startswith('#'), 'write_yaml_file should start with a comment header'
    assert _count_transforms(d) == 1 + 4 + 3 + 1, 'the legacy json produced the wrong nesting'

    # The consistency check when both spellings are given.
    both = dict(LEGACY_JSON['elements'][2], Df=4, Dt=1)
    assert len(RfiMaskPipeline.from_json_dict(both, *geom).transforms) == 3
    _expect_raise(ValueError, RfiMaskPipeline.from_json_dict, dict(both, Df=2), *geom)
    _expect_raise(ValueError, RfiMaskPipeline.from_json_dict, dict(both, nfreq_out=100, Df=0), *geom)

    # The legacy chains that cannot be read: each refused with a message that names the problem.
    sub = LEGACY_JSON['elements'][2]
    for (what, d, match) in [('downsampling in time', dict(sub, nds_out=2), 'Dt=2'),
                             ('downsampling in time, Df/Dt spelling', dict(sub, Df=4, Dt=2, nds_out=0), 'Dt=2'),
                             ('a nonzero cutoff', dict(sub, w_cutoff=1.5), 'w_cutoff'),
                             ('another frequency resolution', dict(sub, nfreq_out=256), 'nfreq_rfi=128')]:
        try:
            RfiMaskPipeline.from_json_dict(d, *geom)
        except ValueError as e:
            assert (match in str(e)) and ('cannot be read' in str(e)), f'{what}: unhelpful message: {e}'
        else:
            raise AssertionError(f'a legacy wi_sub_pipeline with {what} was accepted')

    # A clipper outside a sub-pipeline, at a geometry with nfreq != nfreq_rfi, and the same file
    # read at nfreq == nfreq_rfi, where it is fine.
    j = {'class_name': 'pipeline', 'name': 'p', 'elements': [sub['sub_pipeline']['elements'][0]]}
    _expect_raise(ValueError, Pipeline.from_json_dict, j, *geom, match='RfiMaskPipeline')
    assert isinstance(Pipeline.from_json_dict(j, nbeams, nfreq_rfi, nfreq_rfi, ntime, 0).transforms[0], GpuStdDevClipper)


def _check_json2yaml():
    """'pirate_frb cfrb json2yaml' (its command-line function, through the real parser) on
    LEGACY_JSON in a temporary file, with and without --no-mask-filler. By default the chain
    ends in a BonsaiMaskFiller with bonsai's production timescales, and the root has 'seed: 0'
    (after nt_postpadding); the file reads back, given dt_sample, into a chain that writes back
    the same dict, and without dt_sample is refused. With --no-mask-filler there is neither, the
    rest of the file is the same, and it reads back without dt_sample. The header's command line
    names --dt-sample, and --no-mask-filler when given."""

    import contextlib
    import io
    import json
    from ..__main__ import get_parser
    from . import BonsaiMaskFiller
    from .utils import BONSAI_MASK_FILLER_TIMESCALES, CHIME_DT_SAMPLE, chain_from_yaml_file_dict, chain_yaml_file_dict

    geom = ['--nbeams', '1', '--nfreq', '512', '--nfreq-rfi', '128', '--nt-unpadded', '1024']
    (texts, dicts) = ({}, {})
    with tempfile.TemporaryDirectory() as tmp:
        jpath = os.path.join(tmp, 'chain.json')
        with open(jpath, 'w') as f:
            json.dump(LEGACY_JSON, f)
        for nofill in (False, True):
            args = get_parser().parse_args(['cfrb', 'json2yaml', jpath] + geom + (['--no-mask-filler'] if nofill else []))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                args.func(args)
            texts[nofill] = buf.getvalue()
            dicts[nofill] = yaml.safe_load(texts[nofill])

    for (nofill, text) in texts.items():
        line = text.splitlines()[0]
        assert line.startswith('# Created with: pirate_frb cfrb json2yaml ') and (f' --dt-sample {CHIME_DT_SAMPLE!r} ' in line) \
            and (('--no-mask-filler' in line) == nofill), line

    (d, d0) = (dicts[False], dicts[True])
    assert list(d)[:4] == ['class_name', 'nt_unpadded', 'nt_postpadding', 'seed'] and d['seed'] == 0, list(d)
    assert d['transforms'][-1] == dict(class_name='BonsaiMaskFiller', **BONSAI_MASK_FILLER_TIMESCALES), d['transforms'][-1]
    assert ('seed' not in d0) and (d0['transforms'] == d['transforms'][:-1]), d0
    assert {k: v for (k, v) in d.items() if k not in ('seed', 'transforms')} == \
        {k: v for (k, v) in d0.items() if k != 'transforms'}

    G = dict(nbeams=1, nfreq=512, nfreq_rfi=128)
    chain = chain_from_yaml_file_dict(d, dt_sample=CHIME_DT_SAMPLE, **G)
    assert chain_yaml_file_dict(chain) == d
    f = chain.transforms[-1]
    assert isinstance(f, BonsaiMaskFiller) and (f.dt_sample, f.seed) == (CHIME_DT_SAMPLE, 0)
    assert (chain.seed, chain.prelude_timescale, chain.uses_variance_estimates) == (0, 400.0, True)
    _expect_raise(ValueError, chain_from_yaml_file_dict, d, match='dt_sample', **G)
    chain0 = chain_from_yaml_file_dict(d0, **G)
    assert chain_yaml_file_dict(chain0) == d0
    assert (chain0.seed, chain0.prelude_timescale, chain0.uses_variance_estimates) == (None, 0.0, False)


def _check_root_keys():
    """The root keys of a chain file, nt_unpadded and nt_postpadding (chimefrb.utils): written
    after class_name by write_yaml_file(), read back by read_yaml_file() with the arguments
    overriding them, required (nt_unpadded) or defaulted (nt_postpadding = 0), and refused
    anywhere but at the root. Also the legacy json's block length: the clippers' common
    nt_chunk."""

    (B, F, C) = (1, 64, 32)
    with tempfile.TemporaryDirectory() as tmp:
        fname = os.path.join(tmp, 'chain.yml')

        def write(d):
            with open(fname, 'w') as f:
                yaml.safe_dump(d, f, sort_keys=False)

        def read(**kw):
            return Pipeline.read_yaml_file(fname, nbeams=B, nfreq=F, nfreq_rfi=C, classes=TOY_CLASSES, **kw)

        p = Pipeline([_ToyAdd(B, F, C, 96, 64, 1.0), RfiMaskPipeline([_ToyScale(B, C, C, 96, 64, 2.0)], F)])
        p.write_yaml_file(fname)
        raw = yaml.safe_load(open(fname))
        assert list(raw)[:3] == ['class_name', 'nt_unpadded', 'nt_postpadding'], list(raw)
        assert (raw['nt_unpadded'], raw['nt_postpadding']) == (96, 64)
        assert {k: v for (k, v) in raw.items() if k not in ('nt_unpadded', 'nt_postpadding')} == p.to_yaml_dict()

        # The file's geometry, and the overrides, each on its own and together.
        for (kw, want) in [({}, (96, 64)), ({'nt_unpadded': 32}, (32, 64)), ({'nt_postpadding': 0}, (96, 0)),
                           ({'nt_unpadded': 128, 'nt_postpadding': 32}, (128, 32))]:
            q = read(**kw)
            assert (q.nt_unpadded, q.nt_postpadding) == want, (kw, q)
            assert (q.transforms[1].transforms[0].nt_unpadded, q.transforms[1].transforms[0].nt_postpadding) == want
            assert q.to_yaml_dict() == p.to_yaml_dict()

        # No nt_postpadding: 0. No nt_unpadded: only with the argument.
        write({k: v for (k, v) in raw.items() if k != 'nt_postpadding'})
        assert read().nt_postpadding == 0
        write({k: v for (k, v) in raw.items() if k != 'nt_unpadded'})
        _expect_raise(ValueError, read, match='nt_unpadded')
        assert read(nt_unpadded=64).nt_unpadded == 64
        write(dict(raw, nt_postpadding=32.0))
        _expect_raise(ValueError, read, match='integer')

        # The root keys belong at the root: a nested container with them is refused, and so is
        # a file's root dict handed to from_yaml_dict() directly.
        nested = dict(raw)
        nested['transforms'] = [raw['transforms'][0], dict(raw['transforms'][1], nt_unpadded=96)]
        write(nested)
        _expect_raise(ValueError, read, match='root')
        _expect_raise(ValueError, Pipeline.from_yaml_dict, raw, B, F, C, 96, 64, classes=TOY_CLASSES, match='root')

    # A clipper's yaml form has no nt_chunk; a file that has one is told what to do.
    clip = {'class_name': 'GpuStdDevClipper', 'axis': 'time', 'sigma': 3.0, 'Df': 1, 'Dt': 1, 'two_pass': True}
    assert transform_from_yaml_dict(clip, B, C, C, 64, 0).to_yaml_dict() == clip
    for name in ('GpuStdDevClipper', 'GpuIntensityClipper'):
        d = dict(clip, class_name=name, nt_chunk=64)
        if name == 'GpuIntensityClipper':
            d.update(niter=2, iter_sigma=3.0)
        _expect_raise(ValueError, transform_from_yaml_dict, d, B, C, C, 64, 0, match='nt_unpadded')

    # The legacy json's block length: the clippers' common nonzero nt_chunk (LEGACY_JSON has 0
    # and 1024), which a given nt_unpadded must equal; nt_postpadding defaults to 0.
    geom = (1, 512, 128)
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
    assert GpuPolynomialDetrender.from_json_dict(pd, B, F, C, 512, 512).nt_chunk == 1024


def _check_arguments():
    (B, F, C, T) = (1, 128, 64, 64)
    G = (B, F, C, T, 0)
    add = _ToyAdd(*G, 1)

    _expect_raise(ValueError, Pipeline, [])
    _expect_raise(ValueError, Pipeline, [add, _ToyAdd(B, 2*F, C, T, 0, 1)])               # mixed nfreq
    _expect_raise(ValueError, Pipeline, [add, _ToyAdd(B, F, 2*C, T, 0, 1)])               # mixed nfreq_rfi
    _expect_raise(TypeError, Pipeline, [add, 'not a transform'])
    _expect_raise(ValueError, RfiMaskPipeline, [_ToyAdd(B, C, C, T, 0, 1)], C)            # nothing to downsample
    _expect_raise(ValueError, RfiMaskPipeline, [_ToyAdd(B, C, C, T, 0, 1)], 3*C + 1)      # not a multiple
    _expect_raise(ValueError, RfiMaskPipeline, [add], 2*F)                                 # inner nfreq != nfreq_rfi
    _expect_raise(ValueError, RfiMaskPipeline, [_ToyAdd(B, 48, 48, T, 0, 1)], 96)         # inner nfreq % 32
    _expect_raise(RuntimeError, GpuPythonTransform, 0, F, C, T, 0)                         # nbeams < 1
    _expect_raise(RuntimeError, GpuPythonTransform, B, F, 0, T, 0)                         # nfreq_rfi < 1
    _expect_raise(RuntimeError, GpuPythonTransform, B, F, 48, T, 0)                        # nfreq_rfi does not divide nfreq
    _expect_raise(RuntimeError, GpuPythonTransform, B, F, C, 48, 0)                        # nt_unpadded % 32
    _expect_raise(RuntimeError, GpuPythonTransform, B, F, C, 0, 32)                        # nt_unpadded < 32
    _expect_raise(RuntimeError, GpuPythonTransform, B, F, C, T, -32)                       # nt_postpadding < 0
    _expect_raise(RuntimeError, GpuPythonTransform, B, F, C, T, 48)                        # nt_postpadding % 32
    _expect_raise(RuntimeError, GpuPythonTransform, B, F, C, T, 0, scratch_nelts=-1)       # scratch_nelts < 0
    _expect_raise(TypeError, GpuPythonTransform, B, F, C, T)                               # no default for nt_postpadding
    _expect_raise(TypeError, GpuPythonTransform, B, F, C, T, 0, 16)                        # scratch_nelts is keyword-only
    _expect_raise(TypeError, Pipeline, [add, _DuckTransform(*G)])                          # not a GpuTransform

    # A container refuses elements that see the same arrays (nt_padded) but split them
    # differently into the block and its postpadding: the full time geometry must agree.
    _expect_raise(ValueError, Pipeline, [_ToyAdd(B, F, C, T, 32, 1), _ToyAdd(B, F, C, T + 32, 0, 1)],
                  match='nt_postpadding')
    _expect_raise(ValueError, RfiMaskPipeline, [_ToyAdd(B, C, C, T, 32, 1), _ToyAdd(B, C, C, T + 32, 0, 1)], F,
                  match='nt_postpadding')

    _expect_raise(ValueError, transform_from_yaml_dict, {'class_name': 'NoSuchTransform'}, *G)
    _expect_raise(ValueError, transform_from_yaml_dict, {'class_name': '_ToyAdd', 'c': 1.0}, *G)  # no classes=
    _expect_raise(ValueError, _ToyAdd.from_yaml_dict, {'class_name': '_ToyAdd', 'c': 1.0, 'd': 2}, *G)  # extra key
    _expect_raise(ValueError, _ToyAdd.from_yaml_dict, {'class_name': '_ToyAdd'}, *G)              # missing key
    _expect_raise(ValueError, _ToyAdd.from_yaml_dict, {'class_name': '_ToyScale', 'c': 1.0}, *G)  # wrong class
    _expect_raise(ValueError, Pipeline.from_yaml_dict, {'class_name': 'Pipeline', 'transforms': []}, *G)
    _expect_raise(ValueError, GpuPolynomialDetrender.from_yaml_dict,
                  {'class_name': 'GpuPolynomialDetrender', 'polydeg': 4, 'epsilon': 0.01,
                   'nt_chunk': 64, 'axis': 'freq'}, *G)                                           # wrong axis

    # An RfiMaskPipeline in the yaml form with (Df, Dt, w_cutoff), which it does not take: refused,
    # with a message that says what to do.
    old = {'class_name': 'RfiMaskPipeline', 'Df': 2, 'Dt': 1, 'w_cutoff': 0.0,
           'transforms': [{'class_name': 'ExamplePythonTransform', 'sigma': 3.0}]}
    try:
        RfiMaskPipeline.from_yaml_dict(old, *G)
    except ValueError as e:
        assert ("'Df', 'Dt', 'w_cutoff'" in str(e)) and ('Delete these lines' in str(e)), f'unhelpful message: {e}'
    else:
        raise AssertionError('an RfiMaskPipeline with Df, Dt and w_cutoff was accepted')
    _expect_raise(ValueError, Pipeline.from_yaml_dict, {'class_name': 'Pipeline', 'transforms': [old]}, *G,
                  match='Delete these lines')
    del old['Df']
    _expect_raise(ValueError, RfiMaskPipeline.from_yaml_dict, old, *G, match="['Dt', 'w_cutoff']")

    # A clipper at a geometry where its mask would be coarser than its intensity.
    clip = {'class_name': 'GpuStdDevClipper', 'axis': 'time', 'sigma': 3.0, 'Df': 1, 'Dt': 1, 'two_pass': True}
    _expect_raise(ValueError, transform_from_yaml_dict, clip, *G, match='RfiMaskPipeline')
    assert isinstance(transform_from_yaml_dict(clip, B, C, C, T, 0), GpuStdDevClipper)

    _expect_raise(ValueError, transform_from_json_dict, {'class_name': 'mask_expander'}, *G)      # unported
    _expect_raise(ValueError, GpuStdDevClipper.from_json_dict,
                  {'class_name': 'std_dev_clipper', 'Df': 1, 'Dt': 1, 'sigma': 3, 'two_pass': True,
                   'axis': 'AXIS_TIME', 'nt_chunk': 32}, B, C, C, T, 0)                           # nt_chunk != nt_unpadded
    _expect_raise(ValueError, GpuPolynomialDetrender.from_json_dict,
                  {'class_name': 'polynomial_detrender', 'epsilon': 0.01, 'polydeg': 4.5,
                   'nt_chunk': 64, 'axis': 'AXIS_TIME'}, *G)                                      # non-integer polydeg


def _check_base_class(cp):
    """GpuPythonTransform's contract for a python transform, which goes through the C++ base
    class and back: launch_checked() runs on the launch stream, sees exactly scratch_nelts
    elements of scratch and pstate_nelts of pstate, the caller's whole bonsai_varest (or an empty
    array), beam_id and t0 exactly (-1 for None), and the caller's arrays (not copies); a failed
    check names the subclass; a missing launch_checked() is a NotImplementedError; a python class
    that skips GpuPythonTransform is refused at its first launch; the C++ constructor takes every
    argument by keyword; check_yaml_keys() checks by class name; and every transform, C++ or
    python, is a GpuTransform."""

    # The arrays are (B, F, T) with T = U + P = nt_padded: a transform with postpadding sees it.
    (B, F, C, U, P) = (2, 64, 16, 96, 32)
    T = U + P
    intensity = cp.zeros((B, F, T), dtype=cp.float32)
    rfi_mask = cp.full((B, C, T // 32), 0xffffffff, dtype=cp.uint32)

    # The stream and the arrays. The scratch and the pstate are oversized on purpose, and of
    # distinct sizes: launch_checked() must see exactly scratch_nelts elements of the one and
    # pstate_nelts of the other, each where it belongs, and bonsai_varest whole (a swap in the
    # trampoline or in _dispatch_launch_checked() would show here). Two launches: the state
    # persists, and only the pstate_nelts elements are touched. beam_id and t0 are distinct, so
    # that a swap of the two shows too.
    spy = _ToySpy(B, F, C, U, P, 100, 37, uses_variance_estimates=True)
    assert spy.uses_variance_estimates and not _ToySpy(B, F, C, U, P, 100, 37).uses_variance_estimates
    scratch = cp.empty(137, dtype=cp.float32)
    pstate = cp.zeros(53, dtype=cp.float32)
    bonsai_varest = cp.zeros((B, 3, F), dtype=cp.float32)
    stream = cp.cuda.Stream()
    for n in (1, 2):
        spy.launch(intensity, rfi_mask, scratch=scratch, bonsai_varest=bonsai_varest, pstate=pstate, beam_id=7, t0=3 * 4096,
                   stream=stream)
        stream.synchronize()
        assert spy.seen is not None, 'a python launch_checked() was not called'
        assert spy.seen['stream_ptr'] == stream.ptr, 'launch_checked() did not run with the launch stream current'
        assert spy.seen['scratch_shape'] == (100,) and spy.seen['scratch_dtype'] == cp.float32, spy.seen
        assert spy.seen['pstate_shape'] == (37,) and spy.seen['pstate_dtype'] == cp.float32, spy.seen
        assert spy.seen['bonsai_varest_shape'] == (B, 3, F) and spy.seen['bonsai_varest_dtype'] == cp.float32, spy.seen
        assert spy.seen['mask_dtype'] == cp.uint32
        assert spy.seen['ptrs'] == (intensity.data.ptr, rfi_mask.data.ptr, bonsai_varest.data.ptr, pstate.data.ptr,
                                    scratch.data.ptr), 'launch_checked() did not receive views of the caller\'s arrays'
        assert (spy.seen['beam_id'], spy.seen['t0']) == (7, 3 * 4096), spy.seen
        assert all(type(spy.seen[k]) is int for k in ('beam_id', 't0')), spy.seen
        want = np.concatenate([np.full(37, n), np.zeros(16)]).astype(np.float32)
        assert np.array_equal(cp.asnumpy(pstate), want), f'pstate after {n} launch(es): {cp.asnumpy(pstate)}'
        assert np.array_equal(cp.asnumpy(bonsai_varest), np.full((B, 3, F), n, dtype=np.float32)), 'bonsai_varest'

    # Nothing to give: empty arrays, and -1 for an unknown beam_id and t0.
    spy0 = _ToySpy(B, F, C, U, P, 0)
    spy0.launch(intensity, rfi_mask, scratch=None)
    assert spy0.seen['scratch_shape'] == (0,) and spy0.seen['scratch_dtype'] == cp.float32
    assert spy0.seen['pstate_shape'] == (0,) and spy0.seen['pstate_dtype'] == cp.float32
    assert spy0.seen['bonsai_varest_shape'] == (0,) and spy0.seen['bonsai_varest_dtype'] == cp.float32
    assert (spy0.seen['beam_id'], spy0.seen['t0']) == (-1, -1), spy0.seen

    # A failed check is a RuntimeError from C++, worded for a python reader, naming the class.
    try:
        spy.launch(intensity, cp.ones((B, C, T // 64), dtype=cp.uint32), scratch=None, bonsai_varest=bonsai_varest, pstate=pstate)
    except RuntimeError as e:
        msg = str(e)
        assert msg.startswith('_ToySpy.launch():') and "'rfi_mask'" in msg and '(2, 16, 4)' in msg, msg
    else:
        raise AssertionError('a wrong-shaped mask was accepted')
    ok = dict(bonsai_varest=bonsai_varest, pstate=pstate)
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=cp.empty(5, dtype=cp.float32), **ok,
                  match="'scratch' has 5")                                                          # too small
    _expect_raise(RuntimeError, spy.launch, intensity,
                  intensity.ravel()[:rfi_mask.size].view(cp.uint32).reshape(rfi_mask.shape), scratch=None, **ok,
                  match="'rfi_mask' overlaps 'intensity'")
    _expect_raise(RuntimeError, spy.launch, intensity, cp.asnumpy(rfi_mask), scratch=None, **ok)       # host array
    _expect_raise(TypeError, spy.launch, intensity, cp.ones((B, C, T // 32), dtype=cp.float32), scratch=None, **ok,
                  match='expects dtype uint32')                                                     # weights
    _check_pstate_arguments(cp, spy, spy0, intensity, rfi_mask, scratch, pstate, bonsai_varest, stream)
    _check_bonsai_varest_arguments(cp, spy, spy0, intensity, rfi_mask, scratch, pstate, bonsai_varest)

    # The stubs a subclass must replace, reached through the trampoline (launch_checked) or
    # directly (to_yaml_dict).
    bare = GpuPythonTransform(B, F, C, U, P)
    _expect_raise(NotImplementedError, bare.launch, intensity, rfi_mask, scratch=None)
    _expect_raise(NotImplementedError, bare.to_yaml_dict)

    # A python class that subclasses the C++ base directly, skipping GpuPythonTransform, is
    # constructible but has no dispatcher for the trampoline to call: its first launch is a
    # RuntimeError that says where to derive from, and its launch_checked() is never reached.
    # Its constructor passes every argument of the C++ constructor BY KEYWORD, with distinct
    # values, so that a py::arg name left stale by a change of the C++ argument list is a
    # TypeError, or a wrong attribute, here.
    class _Direct(GpuTransform):
        def __init__(self):
            super().__init__(class_name='_Direct', nbeams=B, nfreq=F, nfreq_rfi=C, nt_unpadded=U, nt_postpadding=P,
                             scratch_nelts=3, pstate_nelts=5, uses_variance_estimates=True)

        def launch_checked(self, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0):
            raise AssertionError('a launch_checked() defined outside GpuPythonTransform was called')

    d = _Direct()
    assert (d.nbeams, d.nfreq, d.nfreq_rfi, d.nt_unpadded, d.nt_postpadding, d.nt_padded, d.scratch_nelts,
            d.pstate_nelts, d.uses_variance_estimates) == (B, F, C, U, P, T, 3, 5, True), repr(d)
    for (t, kw) in ((GpuTransform('Bare', B, F, C, U, P, 0, 0), {}), (d, ok)):
        try:
            t.launch(intensity, rfi_mask, scratch=None, **kw)
        except RuntimeError as e:
            assert 'GpuPythonTransform' in str(e), str(e)
        else:
            raise AssertionError(f'{type(t).__name__}.launch() was accepted without a dispatcher')

    # check_yaml_keys() by name: the class's own name, exactly the given keys.
    _ToyAdd.check_yaml_keys({'class_name': '_ToyAdd', 'c': 1.0}, ['c'])
    _expect_raise(ValueError, _ToyAdd.check_yaml_keys, {'class_name': '_ToyScale', 'c': 1.0}, ['c'])
    _expect_raise(ValueError, _ToyAdd.check_yaml_keys, {'class_name': '_ToyAdd', 'c': 1.0, 'd': 2}, ['c'])
    _expect_raise(ValueError, _ToyAdd.check_yaml_keys, 'not a dict', ['c'])

    bcm = GpuBadChannelMask(B, F, C, U, P, [(500.0, 520.0)], (400.0, 800.0))
    assert not bcm.uses_variance_estimates
    for t in (bcm, spy, Pipeline([spy]), RfiMaskPipeline([_ToyAdd(B, 32, 32, U, P, 1.0)], 64)):
        assert isinstance(t, GpuTransform), f'{type(t).__name__} is not a GpuTransform'
    assert isinstance(spy, GpuPythonTransform) and isinstance(Pipeline([spy]), GpuPythonTransform)
    assert not isinstance(bcm, GpuPythonTransform)


def _check_pstate_arguments(cp, spy, spy0, intensity, rfi_mask, scratch, pstate, bonsai_varest, stream):
    """launch()'s checks on 'pstate' and its keyword-only arguments, with the arrays of
    _check_base_class(): 'spy' has pstate_nelts == 37 and uses bonsai_varest, 'spy0' neither. None is
    refused when there is state to keep (never a fresh array); anything after rfi_mask passed by
    position is a TypeError, for a C++ transform too (the realistic mistake: an old caller
    passing scratch third and pstate fourth); a pstate too small, not 1-d, on the host, of the
    wrong dtype, or overlapping another array, refused; any array is fine when pstate_nelts == 0."""

    (B, F, C, U, P) = (spy.nbeams, spy.nfreq, spy.nfreq_rfi, spy.nt_unpadded, spy.nt_postpadding)
    v = dict(bonsai_varest=bonsai_varest)
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=scratch, **v, match='pstate=None')
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=scratch, pstate=None, **v, match='pstate=None')
    for t in (spy, spy0, GpuBadChannelMask(B, F, C, U, P, [(500.0, 520.0)], (400.0, 800.0))):
        _expect_raise(TypeError, t.launch, intensity, rfi_mask, scratch, match='positional')
        _expect_raise(TypeError, t.launch, intensity, rfi_mask, scratch, pstate, match='positional')
        _expect_raise(TypeError, t.launch, intensity, rfi_mask, scratch, pstate, stream=stream, match='positional')
    _expect_raise(TypeError, spy.launch, intensity, rfi_mask, match='scratch')           # scratch is required
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=scratch, pstate=pstate[:36], **v,
                  match="'pstate' has 36")
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=scratch,
                  pstate=cp.zeros((2, 37), dtype=cp.float32), **v, match='1-d')
    _expect_raise(TypeError, spy.launch, intensity, rfi_mask, scratch=scratch, pstate=cp.asnumpy(pstate), **v,
                  match='pstate')
    _expect_raise(TypeError, spy.launch, intensity, rfi_mask, scratch=scratch, pstate=cp.zeros(37, dtype=cp.float64),
                  **v, match='expects dtype float32')
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=scratch, pstate=intensity.ravel()[:37], **v,
                  match="'pstate' overlaps 'intensity'")
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=scratch,
                  pstate=rfi_mask.ravel()[:37].view(cp.float32), **v, match="'pstate' overlaps 'rfi_mask'")
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=scratch, pstate=scratch[90:], **v,
                  match="'scratch' overlaps 'pstate'")
    spy0.launch(intensity, rfi_mask, scratch=None, pstate=cp.zeros(5, dtype=cp.float32))   # any array: no state
    _expect_raise(RuntimeError, _ToySpy, B, F, C, U, P, 0, -1, match='pstate_nelts')


def _check_bonsai_varest_arguments(cp, spy, spy0, intensity, rfi_mask, scratch, pstate, bonsai_varest):
    """launch()'s checks on 'bonsai_varest', 'beam_id' and 't0', with the arrays of
    _check_base_class(): 'spy' uses bonsai_varest, 'spy0' does not. A transform that uses bonsai_varest must
    get the (nbeams, 3, nfreq) array, never None; one that does not must get None (or an empty
    array), never an array it would ignore; bonsai_varest must not overlap another array; beam_id is
    -1 or in [0, 2^32), and t0 is -1 or >= 0."""

    (B, F) = (spy.nbeams, spy.nfreq)
    p = dict(pstate=pstate)
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=scratch, **p, match='bonsai_varest=None')
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=scratch, bonsai_varest=cp.empty(0, dtype=cp.float32),
                  **p, match="'bonsai_varest' must be the caller's")
    _expect_raise(RuntimeError, spy0.launch, intensity, rfi_mask, scratch=None, bonsai_varest=bonsai_varest,
                  match="'bonsai_varest' must be empty")
    spy0.launch(intensity, rfi_mask, scratch=None, bonsai_varest=cp.empty(0, dtype=cp.float32))     # empty is None
    for bad in (cp.zeros((B, 2, F), dtype=cp.float32), cp.zeros((B, 3, F + 1), dtype=cp.float32),
                cp.zeros((B + 1, 3, F), dtype=cp.float32), cp.zeros(3 * B * F, dtype=cp.float32)):
        _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=scratch, bonsai_varest=bad, **p,
                      match="'bonsai_varest' of shape")
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=scratch,
                  bonsai_varest=cp.zeros((B, 3, 2 * F), dtype=cp.float32)[:, :, ::2], **p, match='C-contiguous')
    _expect_raise(TypeError, spy.launch, intensity, rfi_mask, scratch=scratch, bonsai_varest=cp.asnumpy(bonsai_varest), **p,
                  match='bonsai_varest')
    _expect_raise(TypeError, spy.launch, intensity, rfi_mask, scratch=scratch,
                  bonsai_varest=cp.zeros((B, 3, F), dtype=cp.float64), **p, match='expects dtype float32')
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=scratch,
                  bonsai_varest=intensity.ravel()[:3*B*F].reshape(B, 3, F), **p, match="'bonsai_varest' overlaps 'intensity'")
    flat = cp.zeros(3 * B * F + spy.scratch_nelts, dtype=cp.float32)     # the tail is big enough for either
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=scratch, bonsai_varest=flat[:3*B*F].reshape(B, 3, F),
                  pstate=flat[3*B*F - 1:], match="'pstate' overlaps 'bonsai_varest'")
    _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, scratch=flat[3*B*F - 1:],
                  bonsai_varest=flat[:3*B*F].reshape(B, 3, F), **p, match="'scratch' overlaps 'bonsai_varest'")

    v = dict(scratch=scratch, bonsai_varest=bonsai_varest, pstate=pstate)
    for (beam_id, t0) in ((-2, 0), (1 << 32, 0), (0, -2)):
        _expect_raise(RuntimeError, spy.launch, intensity, rfi_mask, **v, beam_id=beam_id, t0=t0,
                      match=('t0' if (t0 < -1) else 'beam_id'))
    _expect_raise(TypeError, spy.launch, intensity, rfi_mask, **v, beam_id=1.5, t0=0,
                  match='incompatible function arguments')
    spy.launch(intensity, rfi_mask, **v, beam_id=(1 << 32) - 1, t0=(1 << 62))
    cp.cuda.get_current_stream().synchronize()
    assert (spy.seen['beam_id'], spy.seen['t0']) == ((1 << 32) - 1, 1 << 62), spy.seen


def random_spy_layout(rng):
    """The chain of _check_launch_arguments(), as a list of elements in launch order: ('spy',
    flag) is a _ToySpy whose uses_variance_estimates is 'flag'; ('pipeline', flags) a nested
    Pipeline of spies with those flags; ('rmp', n) an RfiMaskPipeline of n spies (never flagged:
    it refuses them) and a nested Pipeline of one more. One or two of each kind of spy, in a
    random order, each flagged with probability 1/2 ('pirate_frb dev coverage --cfrb' reports
    the rates)."""
    flags = lambda: [bool(rng.uniform() < 0.5) for _ in range(int(rng.integers(1, 3)))]
    elements = [('spy', f) for f in flags()] + [('pipeline', flags()), ('rmp', int(rng.integers(1, 3)))]
    return [elements[k] for k in rng.permutation(len(elements))]


def _check_launch_arguments(cp, rng):
    """What every element of a nested chain is handed, over several blocks: a Pipeline holding
    spies, a nested Pipeline of spies, and an RfiMaskPipeline holding spies and a Pipeline of
    one more (random_spy_layout()), with random scratch and pstate sizes. A container uses
    bonsai_varest if and only if an element at any depth does (any()), every spy that uses it gets the
    caller's WHOLE array, in chain order -- each adds 1 to it, so the j-th of n such spies sees
    k*n + j on entry at block k -- and every other spy an empty one; every spy gets the block's
    beam_id and t0 exactly (-1 when the caller gives None), however deep. An RfiMaskPipeline
    refuses a spy that uses bonsai_varest, at any depth."""

    (B, C, r) = (1, 32, 2)
    F = r * C
    (U, P) = random_time_geometry(rng)
    T = U + P
    draw = lambda: int(rng.choice([0, 1, 33, 100]))
    spy = lambda f, nfreq=F: _ToySpy(B, nfreq, C, U, P, draw(), draw(), uses_variance_estimates=f)

    layout = random_spy_layout(rng)
    (elements, users, others) = ([], [], [])         # users: the spies with the flag, in launch order
    for (kind, x) in layout:
        if kind == 'spy':
            elements.append(spy(x))
            (users if x else others).append(elements[-1])
        elif kind == 'pipeline':
            sub = [spy(f) for f in x]
            elements.append(Pipeline(sub))
            assert elements[-1].uses_variance_estimates == any(x)
            users += [t for t in sub if t.uses_variance_estimates]
            others += [t for t in sub if not t.uses_variance_estimates]
        else:
            sub = [spy(False, C) for _ in range(x)] + [Pipeline([spy(False, C)])]
            elements.append(RfiMaskPipeline(sub, F))
            assert not elements[-1].uses_variance_estimates
            others += sub[:-1] + list(sub[-1].transforms)
    chain = Pipeline(elements)
    tag = f'_check_launch_arguments: U={U} P={P} layout={layout}'
    assert chain.uses_variance_estimates == (len(users) > 0), tag

    # Refused at any depth: a flagged spy in an RfiMaskPipeline, directly or in a Pipeline.
    for sub in ([spy(True, C)], [spy(False, C), Pipeline([spy(True, C)])]):
        _expect_raise(ValueError, RfiMaskPipeline, sub, F, match='uses variance estimates')

    intensity = cp.zeros((B, F, T), dtype=cp.float32)
    rfi_mask = cp.full((B, C, T // 32), 0xffffffff, dtype=cp.uint32)
    bonsai_varest = cp.zeros((B, 3, F), dtype=cp.float32) if users else None
    pstate = cp.zeros(chain.pstate_nelts, dtype=cp.float32)
    scratch = cp.empty(chain.scratch_nelts, dtype=cp.float32)
    nblocks = int(rng.integers(2, 4))
    for k in range(nblocks):
        # The block's beam_id and t0: distinct values, or unknown in a quarter of the blocks.
        known = bool(rng.uniform() < 0.75)
        (beam_id, t0) = (int(rng.integers(0, 1 << 32)), int(rng.integers(0, 1 << 40)) * U) if known else (None, None)
        for t in users + others:
            t.seen = None
        chain.launch(intensity, rfi_mask, scratch=scratch, bonsai_varest=bonsai_varest, pstate=pstate, beam_id=beam_id, t0=t0)
        cp.cuda.get_current_stream().synchronize()

        want = (beam_id, t0) if known else (-1, -1)
        for t in users + others:
            assert t.seen is not None, f'{tag}: a spy was not launched'
            got = (t.seen['beam_id'], t.seen['t0'])
            assert got == want, f'{tag}: block {k}: (beam_id, t0) = {got}, want {want}'
            assert (t.seen['scratch_shape'], t.seen['pstate_shape']) == ((t.scratch_nelts,), (t.pstate_nelts,)), tag
        for (j, t) in enumerate(users):
            assert (t.seen['bonsai_varest_shape'], t.seen['ptrs'][2]) == ((B, 3, F), bonsai_varest.data.ptr), \
                f'{tag}: a spy that uses bonsai_varest was not given the whole of the caller\'s'
            assert t.seen['bonsai_varest_first'] == k * len(users) + j, \
                f'{tag}: block {k}, spy {j} of {len(users)} saw bonsai_varest = {t.seen["bonsai_varest_first"]} on entry'
        for t in others:
            assert t.seen['bonsai_varest_shape'] == (0,), f'{tag}: a spy that does not use bonsai_varest was given one'
    if users:
        assert np.array_equal(cp.asnumpy(bonsai_varest), np.full((B, 3, F), nblocks * len(users), dtype=np.float32)), tag


def _check_pstate_layout(cp, rng):
    """A container's pstate (GpuContainerBase.pstate_layout()): spies with random scratch and
    pstate sizes (some 0), in a Pipeline holding an RfiMaskPipeline, launched twice on one
    zeroed pstate. Each spy must see a slice of exactly its pstate_nelts at the offset of the
    layout -- 128-byte aligned, in element order, never overlapping another's -- which is the
    container's pstate_nelts in total (a SUM); after the two launches its slice holds 2 and
    every other element of the array 0; and element_pstates() gives the same slices."""

    (B, C, r) = (1, 32, 2)
    F = r * C
    (U, P) = random_time_geometry(rng)
    T = U + P
    draw = lambda: int(rng.choice([0, 0, 1, 31, 32, 33, 100]))
    inner = [_ToySpy(B, C, C, U, P, draw(), draw()) for _ in range(int(rng.integers(1, 4)))]
    outer = [_ToySpy(B, F, C, U, P, draw(), draw()) for _ in range(int(rng.integers(1, 4)))]
    rmp = RfiMaskPipeline(inner, F)
    k = int(rng.integers(0, len(outer) + 1))
    p = Pipeline(outer[:k] + [rmp] + outer[k:])

    # The layout by hand: one padded slice per element, in order, nested slices inside the
    # RfiMaskPipeline's own.
    pad = lambda n: 32 * ((n + 31) // 32)
    want = {}
    pos = 0
    for t in p.transforms:
        if t is rmp:
            q = pos
            for u in inner:
                want[id(u)] = (q, u.pstate_nelts)
                q += pad(u.pstate_nelts)
            assert rmp.pstate_nelts == q - pos, (rmp.pstate_nelts, q - pos)
            pos = q
        else:
            want[id(t)] = (pos, t.pstate_nelts)
            pos += pad(t.pstate_nelts)
    assert p.pstate_nelts == pos, (p.pstate_nelts, pos)
    assert p.scratch_nelts == max([rmp.scratch_nelts] + [t.scratch_nelts for t in outer])

    pstate = cp.zeros(p.pstate_nelts + int(rng.integers(0, 40)), dtype=cp.float32)
    intensity = cp.zeros((B, F, T), dtype=cp.float32)
    rfi_mask = cp.full((B, C, T // 32), 0xffffffff, dtype=cp.uint32)
    for _ in range(2):
        p.launch(intensity, rfi_mask, scratch=None, pstate=pstate)
    expected = np.zeros(pstate.size, dtype=np.float32)
    for t in inner + outer:
        (o, n) = want[id(t)]
        assert t.seen['pstate_shape'] == (n,), (t.seen, n)
        if n > 0:
            assert (o % 32 == 0) and (t.seen['ptrs'][3] == pstate.data.ptr + 4 * o), (o, t.seen['ptrs'][3] - pstate.data.ptr)
            expected[o:o+n] = 2
    assert np.array_equal(cp.asnumpy(pstate), expected), 'the spies\' slices of pstate overlap, or one was missed'

    for (t, e) in zip(p.transforms, p.element_pstates(pstate)):
        (o, n) = (want[id(t)] if (t is not rmp) else (want[id(inner[0])][0], rmp.pstate_nelts))
        assert (e is None) if (n == 0) else ((e.size, e.data.ptr) == (n, pstate.data.ptr + 4 * o)), (type(t).__name__, o, n)

    # A container that declares too little pstate for its elements is refused at construction.
    if p.pstate_nelts > 0:
        class _Short(_ToyContainer):
            def __init__(self, transforms):
                GpuContainerBase.__init__(self, B, F, C, U, P, pstate_nelts=0)
                self.transforms = transforms
        _expect_raise(ValueError, _Short, list(p.transforms), match='pstate_nelts')

    # Likewise a container without uses_variance_estimates, holding an element that has it.
    class _NoFlag(_ToyContainer):
        def __init__(self, transforms):
            GpuContainerBase.__init__(self, B, F, C, U, P, scratch_nelts=self.max_scratch_nelts(transforms),
                                      pstate_nelts=self.pstate_layout(transforms)[1])
            self.transforms = transforms
    _expect_raise(ValueError, _NoFlag, [_ToySpy(B, F, C, U, P, 0, uses_variance_estimates=True)],
                  match='uses_variance_estimates')


def _check_stateful_toys(cp, rng):
    """Containers carry each stateful element's own state from block to block: a Pipeline
    holding two ToyStatefulTransforms and an RfiMaskPipeline holding two more (with different
    periods, so that their states differ), in a random order, launched on a few random blocks
    with ONE pstate, against each toy launched alone, by hand, with a pstate of its own (the
    RfiMaskPipeline's downsampling done by hand too). Bitwise: the same cupy code runs on the
    same arrays in the same order. A container whose elements share state, or that gives an
    element fresh state at each launch, fails here."""

    (B, C, r) = (int(rng.integers(1, 3)), int(rng.choice([32, 64])), int(rng.choice([2, 4])))
    F = r * C
    (U, P) = random_time_geometry(rng)
    T = U + P
    periods = [int(x) for x in rng.choice(np.arange(2, 12), size=4, replace=False)]
    inner = [ToyStatefulTransform(B, C, C, U, P, periods[0]), ToyStatefulTransform(B, C, C, U, P, periods[1])]
    if rng.uniform() < 0.5:
        inner.insert(1, _ToyThreshold(B, C, C, U, P, 60.4))
    outer = [ToyStatefulTransform(B, F, C, U, P, periods[2]), ToyStatefulTransform(B, F, C, U, P, periods[3]),
             RfiMaskPipeline(inner, F)]
    outer = [outer[k] for k in rng.permutation(3)]
    p = Pipeline(outer)

    pstate = cp.zeros(p.pstate_nelts, dtype=cp.float32)
    own = {id(t): cp.zeros(t.pstate_nelts, dtype=cp.float32) for t in inner + outer if t.pstate_nelts > 0}
    downsampler = GpuWiDownsamplingKernel(r, 1, False)
    tag = f'_check_stateful_toys: B={B} F={F} C={C} U={U} P={P} {p!r}'

    (changed, any_good) = (False, False)
    for k in range(int(rng.integers(2, 5))):
        (intensity, good) = random_data(rng, p)
        any_good |= bool(good.any())
        (gi, gm) = (cp.asarray(intensity), cp.asarray(pack_rfi_mask(good)))
        (hi, hm) = (gi.copy(), gm.copy())

        p.launch(gi, gm, scratch=None, pstate=pstate)

        for t in outer:
            if isinstance(t, RfiMaskPipeline):
                i_ds = cp.empty((B, C, T), dtype=cp.float32)
                downsampler.launch_masked(i_ds, None, hi, hm)
                for u in inner:
                    u.launch(i_ds, hm, scratch=None, pstate=own.get(id(u)))
            else:
                t.launch(hi, hm, scratch=None, pstate=own[id(t)])

        _assert_equal(cp.asnumpy(gi), cp.asnumpy(hi), f'{tag}: block {k} intensity')
        assert np.array_equal(cp.asnumpy(gm), cp.asnumpy(hm)), f'{tag}: block {k} mask'
        changed |= not np.array_equal(cp.asnumpy(gm), pack_rfi_mask(good))

    # Not vacuous: the toys masked something (every row has a masked sample per period, at
    # most 11), unless every block was drawn fully masked already (a few percent of draws each).
    assert changed or not any_good, f'{tag}: the toys masked nothing'


def _check_devices(cp):
    """Every transform records the CUDA device current at its construction, where its GPU
    memory is; launch() raises on any other device, and a container refuses elements built on
    another device. With one GPU, only the recording is checked."""

    (B, F, C, T) = (1, 64, 64, 64)
    here = cp.cuda.Device().id
    t = _ToySpy(B, F, C, T, 0, 0)
    assert t.cuda_device_id == here, (t.cuda_device_id, here)
    assert Pipeline([t]).cuda_device_id == here

    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev < 2:
        return

    def arrays():
        return (cp.zeros((B, F, T), dtype=cp.float32), cp.full((B, C, T // 32), 0xffffffff, dtype=cp.uint32))

    other = (here + 1) % ndev
    with cp.cuda.Device(other):
        t = _ToySpy(B, F, C, T, 0, 0)
        p = Pipeline([t])
        p.launch(*arrays(), scratch=None)       # its own device: fine
        cp.cuda.get_current_stream().synchronize()
    assert (t.cuda_device_id, p.cuda_device_id) == (other, other)

    # Launched with 'here' current, on arrays that live there too (the conversion of a cupy
    # array to a C++ one already refuses an array from another device). What fails is the
    # transform's own memory, which is on 'other': without the check, an illegal memory access.
    for x in (t, p):
        try:
            x.launch(*arrays(), scratch=None)
        except RuntimeError as e:
            assert f'current CUDA device is {here}' in str(e) and f'device {other}' in str(e), str(e)
        else:
            raise AssertionError(f'{type(x).__name__} launched on device {here}, built on {other}')

    _expect_raise(ValueError, Pipeline, [t])     # a container built on 'here' with an element from 'other'


def _check_container_base(cp):
    """GpuContainerBase: the base class of a transform that runs other transforms.

    The case that matters is a container defined OUTSIDE pirate_frb.chimefrb.
    chimefrb.utils decides whether to pass 'classes' down to a factory by testing
    issubclass(cls, GpuContainerBase), so such a container must have its own elements
    resolved from the caller's list. Code that named the two pipeline classes instead would
    raise "unknown transform class_name '_ToyAdd'" here -- telling the caller to pass a class
    they had already passed."""

    (B, F, C, U, P) = (1, 64, 32, 64, 32)
    T = U + P
    G = (B, F, C, U, P)
    p = Pipeline([_ToyContainer([_ToyAdd(*G, 2.0), _ToyScale(*G, 3.0)])])
    d = p.to_yaml_dict()
    assert d['transforms'][0]['class_name'] == '_ToyContainer'
    assert _count_transforms(d) == 1 + 1 + 2

    back = Pipeline.from_yaml_dict(d, *G, classes=TOY_CLASSES)
    assert back.to_yaml_dict() == d, "a caller's own container did not round-trip through yaml"
    # ... and the classes= list really is what finds the nested toys.
    _expect_raise(ValueError, Pipeline.from_yaml_dict, d, *G)

    # It runs: (i + 2) * 3, through the container, on the caller's arrays.
    (gi, _) = _run(cp, back, np.ones((B, F, T), dtype=np.float32), np.ones((B, C, T), dtype=bool), None)
    _assert_equal(gi, 9.0 * np.ones((B, F, T), dtype=np.float32), 'intensity through _ToyContainer')

    # Containers are GpuContainerBase; leaf transforms are not.
    assert isinstance(p, GpuContainerBase) and isinstance(back.transforms[0], GpuContainerBase)
    assert isinstance(RfiMaskPipeline([_ToyAdd(B, C, C, U, P, 1.0)], F), GpuContainerBase)
    assert not isinstance(_ToyAdd(*G, 1.0), GpuContainerBase)
    assert not isinstance(GpuBadChannelMask(*G, [(500.0, 520.0)], (400.0, 800.0)), GpuContainerBase)

    # check_transforms(), called by name: it reports the class it was called on.
    (ts, geom) = _ToyContainer.check_transforms([_ToyAdd(*G, 1.0)])
    assert (geom == G) and (len(ts) == 1) and isinstance(ts, tuple)
    _expect_raise(ValueError, _ToyContainer.check_transforms, [])
    _expect_raise(TypeError, _ToyContainer.check_transforms, [_DuckTransform(*G)])
    try:
        _ToyContainer.check_transforms([_ToyAdd(*G, 1.0), _ToyAdd(B, 2 * F, C, U, P, 1.0)])
    except ValueError as e:
        assert str(e).startswith('_ToyContainer:'), str(e)
    else:
        raise AssertionError('check_transforms accepted a mixed geometry')


def _check_real_transforms(cp, rng):
    """One smoke launch of a chain of the real transforms, in the production's shape. Not a
    correctness check: the transforms have their own tests. It catches a scratch accounting
    error (the C++ transforms assert their scratch size) or a geometry mistake, which the
    toys, having no C++ side, could not."""

    # With postpadding half of the time: the arrays are (B, F, T), T = U + P = nt_padded.
    (B, F, C, T) = (1, 128, 64, 128)
    (U, P) = (T, 0) if (rng.uniform() < 0.5) else (T - 64, 64)
    g = (B, C, C, U, P)
    inner = [GpuStdDevClipper(B, C, U, P, 'time', 3.0, 1, 1, True),
             GpuIntensityClipper(B, C, U, P, 'freq', 5.0, 1, 1, 2, 3.0, True),
             GpuPolynomialDetrender(*g, 2, 0.01, 64),
             GpuSplineDetrender(*g, 3, 3.0e-4),
             ExamplePythonTransform(*g, 3.0)]
    p = Pipeline([GpuBadChannelMask(B, F, C, U, P, [(500.0, 520.0)], (400.0, 800.0)),
                  RfiMaskPipeline(inner, F),
                  GpuPolynomialDetrender(B, F, C, U, P, 2, 0.01, T)])

    assert p.scratch_nelts >= max(t.scratch_nelts for t in inner)
    assert _count_transforms(p.to_yaml_dict()) == 1 + 1 + 1 + 5 + 1

    intensity = (100.0 + rng.standard_normal((B, F, T))).astype(np.float32)
    intensity[0, 14, 3] = 1.0e4                                  # a spike for the clippers
    good = (rng.uniform(size=(B, C, T)) < 0.9)
    intensity = fill_masked_samples(rng, intensity, np.repeat(good, F // C, axis=1))

    (gi, gg) = _run(cp, p, intensity, good, None)
    assert np.isfinite(gi[np.repeat(gg, F // C, axis=1)]).all(), 'the real chain produced non-finite output'
    assert (~gg).sum() > (~good).sum(), 'the real chain masked nothing'
    assert not (gg & ~good).any(), 'a masked sample became good'


def _check_example_transform(cp, rng):
    """ExamplePythonTransform on Gaussian data with eight planted 10-sigma outliers: the eight
    are masked, nothing within 2.5 sigma of its row mean is, the intensity is untouched, and a
    NaN at a masked sample changes nothing."""

    (B, F, T) = (2, 16, 256)
    intensity = rng.standard_normal((B, F, T)).astype(np.float32)
    good = np.ones((B, F, T), dtype=bool)

    flat = rng.choice(B * F * T, size=8, replace=False)
    planted = np.zeros(B * F * T, dtype=bool)
    planted[flat] = True
    planted = planted.reshape(B, F, T)
    intensity[planted] = 10.0 * rng.choice([-1.0, 1.0], size=8)

    ex = ExamplePythonTransform(B, F, F, T, 0, sigma=3.0)
    (gi, gg) = _run(cp, ex, intensity, good, None)

    assert np.array_equal(gi, intensity), 'ExamplePythonTransform modified the intensity'
    assert (~gg[planted]).all(), 'a planted 10-sigma outlier was not masked'
    d = np.abs(intensity - intensity.mean(axis=2, keepdims=True))
    assert gg[d < 2.5].all(), 'a sample within 2.5 sigma of its row mean was masked'

    good[0, 0, 5] = False
    (_, gg0) = _run(cp, ex, intensity, good, None)
    poisoned = intensity.copy()
    poisoned[0, 0, 5] = np.nan
    (_, gg1) = _run(cp, ex, poisoned, good, None)
    assert np.array_equal(gg0, gg1), 'a NaN at a masked sample changed the result'

    _expect_raise(ValueError, ExamplePythonTransform, B, 2 * F, F, T, 0)    # nfreq_rfi != nfreq

    d = ex.to_yaml_dict()
    assert transform_from_yaml_dict(d, B, F, F, T, 0).to_yaml_dict() == d


# -------------------------------------------------------------------------------------------------


# The channel counts of CHIME's data, at which the committed chains are meant to run: one beam,
# 16384 channels, a mask of 1024 coarse channels (the defaults of pirate_frb cfrb json2yaml,
# joint_chain and time_pipeline). A chain file records only its time geometry.
_CHIME_CHANNELS = dict(nbeams=1, nfreq=16384, nfreq_rfi=1024)


def _check_config_files(verbose=False):
    """Every yaml file in configs/chimefrb/ is readable as what it is. A chain file (one with a
    root ``class_name``) must build at CHIME's channel counts and sample length and at its own
    time geometry and seed (its root keys), and write back exactly the dict in the file: so a
    committed chain that 'make' was not rerun on after a change of the format, or of a
    transform's yaml keys, fails here. The production chains (rfi_21_03_07*.yml) must end in a
    mask filler (rfi_21_03_07c.yml and 07d: a MaskFillingJointDetrender, the others a BonsaiMaskFiller)
    whose prelude_timescale is its reweighting_timescale (as long as its weights take to settle), and the
    chain's prelude_timescale must be the filler's. rfi_21_03_07d.yml must be 07c plus four
    GpuNestedBoxClippers. Any other file there is a dedispersion config (ChimeDedisperser's), which
    must parse.

    The directory is in the source tree, which a non-editable install does not have: then this
    says so (with ``verbose``) and checks nothing."""

    import glob
    from ..pirate_pybind11 import DedispersionConfig
    from . import BonsaiMaskFiller, MaskFillingJointDetrender
    from .utils import CHIME_DT_SAMPLE, chain_from_yaml_file_dict, chain_yaml_file_dict, read_yaml, source_configs_dir

    paths = sorted(glob.glob(os.path.join(source_configs_dir(), '*.yml')))
    if not paths:
        if verbose:
            atomic_print(f'    test_pipeline: no yaml files in {source_configs_dir()} (not an editable install?),'
                         f' the committed configs were not checked')
        return

    (nchains, nproduction) = (0, 0)
    for path in paths:
        d = read_yaml(path)
        if isinstance(d, dict) and ('class_name' in d):
            chain = chain_from_yaml_file_dict(d, where=path, dt_sample=CHIME_DT_SAMPLE, **_CHIME_CHANNELS)
            assert chain_yaml_file_dict(chain) == d, \
                f'{path}: the chain built from the file writes back a different dict (run make to regenerate it?)'
            if os.path.basename(path).startswith('rfi_21_03_07'):
                f = chain.transforms[-1]
                cls = MaskFillingJointDetrender if path.endswith(('07c.yml', '07d.yml')) else BonsaiMaskFiller
                assert isinstance(f, cls), f'{path}: expected the chain to end in a {cls.__name__}'
                assert f.prelude_timescale == f.reweighting_timescale == chain.prelude_timescale, \
                    (f'{path}: prelude_timescale {f.prelude_timescale} (chain: {chain.prelude_timescale}),'
                     f' reweighting_timescale {f.reweighting_timescale}')
                nproduction += 1
            nchains += 1
            del chain
        else:
            DedispersionConfig.from_yaml(path)

    # The four committed chains at least (rfi_21_03_07.yml, 07b, 07c and 07d), so that the check
    # cannot become vacuous unnoticed (e.g. if the chain files stopped being recognized above).
    assert nchains >= nproduction >= 4, f'expected at least 4 chain files in {source_configs_dir()}, found {nchains}'

    (c, d) = (read_yaml(os.path.join(source_configs_dir(), f'rfi_21_03_07{x}.yml')) for x in 'cd')
    ts = d['transforms'][0]['transforms']
    assert [t['class_name'] for t in ts[-5:]] == 4*['GpuNestedBoxClipper'] + ['RfiMaskExtractor']
    del ts[-5:-1]
    assert c == d, 'rfi_21_03_07d.yml is not rfi_21_03_07c.yml plus four GpuNestedBoxClippers'


def test_pipeline(iteration=0, rng=None, verbose=False):
    """One random pipeline of toy transforms, launched and checked against its closed-form
    result, then round-tripped through yaml; on iteration 0, also the legacy json reader, the
    committed configs/chimefrb/ files, the refused arguments, GpuPythonTransform's contract for a
    python transform, the device rules, a smoke launch of the real transforms, and
    ExamplePythonTransform."""

    try:
        import cupy as cp
    except ImportError:
        if verbose:
            atomic_print('    test_pipeline: cupy not available, skipped')
        return

    rng = _default_rng(rng)

    p = random_pipeline(rng)
    (intensity, good) = random_data(rng, p)
    (want_i, want_g) = predict(p, intensity, good)
    tag = f'({p!r})'

    # (a) The pipeline against its prediction, with an allocated scratch.
    (gi, gg) = _run(cp, p, intensity, good, None)
    _assert_equal(gi, want_i, f'intensity {tag}')
    _assert_equal(gg, want_g, f'mask {tag}')

    # (b) Scratch is really scratch: an oversized one, prefilled with NaN.
    scratch = cp.full(p.scratch_nelts + 37, np.nan, dtype=cp.float32)
    (gi, gg) = _run(cp, p, intensity, good, scratch)
    _assert_equal(gi, want_i, f'intensity with NaN scratch {tag}')
    _assert_equal(gg, want_g, f'mask with NaN scratch {tag}')

    # (c) yaml round trip: the dict, and the reconstruction's output. The toys are not part of
    # pirate_frb.chimefrb, so the reader needs classes=; without it, it must say so.
    shape = (p.nbeams, p.nfreq, p.nfreq_rfi, p.nt_unpadded, p.nt_postpadding)
    d = p.to_yaml_dict()
    d2 = yaml.safe_load(yaml.safe_dump(d, sort_keys=False))
    assert d2 == d, f'yaml.safe_dump/safe_load changed the dict {tag}'
    p2 = Pipeline.from_yaml_dict(d2, *shape, classes=TOY_CLASSES)
    assert p2.to_yaml_dict() == d, f'yaml round trip changed the pipeline {tag}'
    assert p2.scratch_nelts == p.scratch_nelts
    (gi, gg) = _run(cp, p2, intensity, good, None)
    _assert_equal(gi, want_i, f'intensity after yaml round trip {tag}')
    _assert_equal(gg, want_g, f'mask after yaml round trip {tag}')
    _expect_raise(ValueError, Pipeline.from_yaml_dict, d2, *shape)

    # The persistent state: the containers' layout, and stateful transforms over several blocks;
    # what the elements of a nested chain are handed (bonsai_varest, beam_id, t0) over several blocks.
    _check_pstate_layout(cp, rng)
    _check_stateful_toys(cp, rng)
    _check_launch_arguments(cp, rng)

    if iteration == 0:
        _check_legacy_json()
        _check_json2yaml()
        _check_root_keys()
        _check_config_files(verbose)
        _check_arguments()
        _check_base_class(cp)
        _check_container_base(cp)
        _check_devices(cp)
        _check_real_transforms(cp, rng)
        _check_example_transform(cp, rng)

    if verbose:
        atomic_print(f'    test_pipeline: {p!r}: {int((good & ~want_g).sum())} of {int(good.sum())} good samples'
                     f' masked: ok')
