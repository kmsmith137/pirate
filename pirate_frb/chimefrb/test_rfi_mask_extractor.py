"""Randomized unit tests for RfiMaskExtractor.

They also cover the legacy json rule that turns a chain's last mask_counter into an extractor.

Dispatched from ``python -m pirate_frb test --cfrb``.

The oracle re-implements nothing: the extractor copies the RFI mask that it sees, and in a chain
of toy transforms with a known effect, that mask is known. Every chain has a masking transform
before the extractor and another one after it, so that the mask is the one AT the extractor's
position, and not the chain's input or output. The chains are a plain Pipeline, and an
RfiMaskPipeline, whose transforms work on the caller's mask, at the resolution of the mask. The
expected bytes come from numpy's packbits(), not from utils.pack_rfi_mask().

Half of the draws have a postpadding (nt_postpadding > 0, see GpuTransform): the toys then act on
all nt_padded samples, and the extractor must copy the unpadded part of the mask only.
"""

import numpy as np

from . import GpuPythonTransform, Pipeline, PipelineContext, RfiMaskExtractor, RfiMaskPipeline
from ..utils import atomic_print
from .utils import LEGACY_EXTRACT_KEY, legacy_chain_from_json, pack_rfi_mask, unpack_rfi_mask
from .testutils import default_rng as _default_rng, make_context, random_good_samples, random_nt_postpadding, make_params, make_plan


class ToyClipper(GpuPythonTransform):
    """Toy transform: masks the samples where the intensity exceeds 'cutoff'.

    A sample of a mask channel is masked if the intensity of any of its r = nfreq/nfreq_coarse channels
    exceeds 'cutoff' there. Leaves intensity alone.

    File-local on purpose. These tests need a transform that changes the mask in a way they
    can predict; they are not testing any particular RFI algorithm, so they should not be
    coupled to one. A shared class would drag its own behavior (and its freedom to change)
    into every assertion here.

    The default cutoff sits between the two populations the tests generate: samples drawn
    around 100, and the ~1% deliberately bumped to ~150.
    """

    def __init__(self, params, cutoff=130.0):
        super().__init__(params)
        self.cutoff = float(cutoff)

    def launch_checked(self, intensity, rfi_mask, ctx):
        (B, C, T) = (self.nbeams, self.nfreq_coarse, self.nt_padded)
        bad = (intensity > self.cutoff).reshape(B, C, self.nfreq // C, T).any(axis=2)
        rfi_mask &= pack_rfi_mask(~bad)

    def to_yaml_dict(self):
        return {'class_name': 'ToyClipper', 'cutoff': self.cutoff}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['cutoff'])
        return cls(params, cutoff=d['cutoff'])


class ToyMaskEveryOther(GpuPythonTransform):
    """Toy transform: masks every other channel of the mask, starting at channel 1.

    It is the transform AFTER the extractor in the tests: its effect must not be in the extracted
    mask."""

    def launch_checked(self, intensity, rfi_mask, ctx):
        rfi_mask[:, 1::2, :] = 0

    def to_yaml_dict(self):
        return {'class_name': 'ToyMaskEveryOther'}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, [])
        return cls(params)


def _expect_raise(exc, f, *args, **kwds):
    try:
        f(*args, **kwds)
    except exc:
        return
    raise AssertionError(f'test_rfi_mask_extractor: expected {exc.__name__} from {f}')


def packed_reference(good, nt_unpadded):
    """The array that an extractor should create, from the bool mask it saw.

    The mask has shape (nbeams, nfreq_coarse, nt_padded). The array holds its first nt_unpadded samples
    only, as a uint32 array of shape (nbeams, nfreq_coarse, nt_unpadded//32), whose bytes are
    LSB-first, set bit = good (as in a data file's rfi_mask)."""
    packed = np.packbits(good[:, :, :nt_unpadded].astype(np.uint8), axis=-1, bitorder='little')
    return np.ascontiguousarray(packed).view(np.uint32)


def random_intensity(rng, shape):
    """Samples around 100, with ~1% bumped to ~150 (outliers for ToyClipper)."""
    intensity = (100.0 + rng.standard_normal(shape)).astype(np.float32)
    intensity[rng.uniform(size=shape) < 0.01] += 50.0
    return intensity


def _run(cp, pipeline, g, intensity, good):
    """Launch a newly constructed pipeline on numpy inputs. 'g' is the geometry (B, F, C, U, P).

    Returns (intensity, good, ctx) after the launch. make_context() fills the globals with junk, so a
    word that the extractor doesn't write is visible."""
    gi = cp.asarray(intensity)
    gm = cp.asarray(pack_rfi_mask(good))
    ctx = make_context(pipeline, make_plan(*g))
    pipeline.launch(gi, gm, ctx)
    cp.cuda.get_current_stream().synchronize()
    return (cp.asnumpy(gi), unpack_rfi_mask(cp.asnumpy(gm)), ctx)


def _check_mask(cp, got, want_mask, nt_unpadded, tag):
    """'got' (cupy) is what an extractor has created, where the mask was 'want_mask' (bool, all nt_padded samples)."""
    (got, want) = (cp.asnumpy(got), packed_reference(want_mask, nt_unpadded))
    assert (got.shape, got.dtype) == (want.shape, want.dtype), f'{tag}: got {got.shape} {got.dtype}, expected {want.shape}'
    bad = (got != want)
    assert not bad.any(), f'{tag}: {int(bad.sum())} of {bad.size} mask words differ'


def _check_plain(cp, rng, verbose):
    """Checks an extractor between two masking transforms, in a plain Pipeline.

    The first is a clipper. The Pipeline has r = nfreq/nfreq_coarse channels of intensity per mask channel
    (r = 1 half of the time; r = 3 and 5 are not powers of two): the mask is the clipper's output,
    and the extractor changes nothing."""

    B = int(rng.integers(1, 3))
    C = int(rng.integers(1, 40))
    r = 1 if (rng.uniform() < 0.5) else int(rng.choice([2, 3, 5, 16]))
    T = 32 * int(rng.integers(1, 100))
    P = random_nt_postpadding(rng)
    F = r * C

    intensity = random_intensity(rng, (B, F, T + P))
    good = random_good_samples(rng, B, C, T + P)
    g = (B, F, C, T, P)
    tag = f'plain (B,F,nfreq_coarse,T,P)=({B},{F},{C},{T},{P})'

    (gi, gg, ctx) = _run(cp, Pipeline([ToyClipper(make_params(*g[3:])), RfiMaskExtractor(make_params(*g[3:])), ToyMaskEveryOther(make_params(*g[3:]))]), g, intensity, good)
    (gi2, gg2, _) = _run(cp, Pipeline([ToyClipper(make_params(*g[3:])), ToyMaskEveryOther(make_params(*g[3:]))]), g, intensity, good)
    assert np.array_equal(gi, gi2) and np.array_equal(gg, gg2), f'{tag}: the extractor modified the data'

    # The mask at the extractor: a mask channel is clipped where any of its r channels is.
    want_mask = good & ~(intensity > 130.0).reshape(B, C, r, T + P).any(axis=2)
    _check_mask(cp, ctx.get_global('extracted_rfi_mask'), want_mask, T, tag)

    if verbose:
        atomic_print(f'    test_rfi_mask_extractor: {tag}: ok')


class ToyReadMask(GpuPythonTransform):
    """Attaches the global 'array_name', and keeps a copy of what it reads in the attribute 'seen'."""

    def __init__(self, params, array_name):
        super().__init__(params)
        self.array_name = array_name

    def initialize_checked(self, ctx):
        self.pa = self.attach_global(ctx, self.array_name, (self.nbeams, self.nfreq_coarse, self.nt_unpadded // 32), 'uint32')

    def launch_checked(self, intensity, rfi_mask, ctx):
        self.seen = ctx[self.pa].copy()


def _check_sub_pipeline(cp, rng, verbose):
    """Checks extractors inside and outside of an RfiMaskPipeline.

    There are two in the RfiMaskPipeline, before and after a clipper, and one in the Pipeline around it,
    after another masking transform. The clipper sees the mean of each mask channel's good samples,
    and the extractors copy the caller's mask (at nfreq_coarse channels) as it is at their positions. A
    later transform of the outer Pipeline, and the caller, can read all three masks."""

    B = int(rng.integers(1, 3))
    C = 32 * int(rng.integers(1, 3))
    r = int(rng.choice([2, 3, 4]))
    T = 32 * int(rng.integers(1, 100))
    P = random_nt_postpadding(rng)
    F = r * C

    # The same intensity in all r channels of a mask channel, so that the clipper's input is
    # exactly that intensity.
    coarse = random_intensity(rng, (B, C, T + P))
    intensity = np.repeat(coarse, r, axis=1)
    good = random_good_samples(rng, B, C, T + P)

    (g, G) = ((B, C, C, T, P), (B, F, C, T, P))
    inner = [RfiMaskExtractor(make_params(*g[3:]), array_name='before'), ToyClipper(make_params(*g[3:])), RfiMaskExtractor(make_params(*g[3:]))]
    readers = [ToyReadMask(make_params(*G[3:]), name) for name in ('before', 'extracted_rfi_mask', 'last')]
    p = Pipeline([RfiMaskPipeline(inner), ToyMaskEveryOther(make_params(*G[3:])), RfiMaskExtractor(make_params(*G[3:]), array_name='last')] + readers)
    tag = f'sub-pipeline (B,F,nfreq_coarse,T,P)=({B},{F},{C},{T},{P})'

    (gi, gg, ctx) = _run(cp, p, G, intensity, good)
    assert np.array_equal(gi, intensity), f'{tag}: RfiMaskPipeline modified the full-resolution intensity'

    clipped = good & ~(coarse > 130.0)
    want_out = clipped.copy()
    want_out[:, 1::2, :] = False
    assert np.array_equal(gg, want_out), f'{tag}: the chain\'s output mask is wrong'
    for (t, want) in zip(readers, (good, clipped, want_out)):
        _check_mask(cp, t.seen, want, T, f'{tag}, {t.array_name!r} read in the chain')
        _check_mask(cp, ctx.get_global(t.array_name), want, T, f'{tag}, {t.array_name!r} read by the caller')

    if verbose:
        atomic_print(f'    test_rfi_mask_extractor: {tag}: ok')


def _check_names():
    """Who can't read the mask: later transforms inside the RfiMaskPipeline. And two extractors need two names."""

    G = (1, 64, 32, 192, 64)
    plan = make_plan(*G)
    params = make_params(*G[3:])
    name = RfiMaskExtractor.DEFAULT_ARRAY_NAME

    _expect_raise(RuntimeError, PipelineContext, RfiMaskPipeline([RfiMaskExtractor(params), ToyReadMask(params, name)]), plan)
    _expect_raise(RuntimeError, PipelineContext, Pipeline([RfiMaskExtractor(params), RfiMaskExtractor(params)]), plan)
    _expect_raise(RuntimeError, PipelineContext, Pipeline([RfiMaskPipeline([RfiMaskExtractor(params)]), RfiMaskExtractor(params)]), plan)
    for bad in ('', None, 3):
        _expect_raise(ValueError, RfiMaskExtractor, params, array_name=bad)


def _check_yaml():
    """The yaml form, with and without an array name: a bare class_name for the default name.

    Both survive a round trip inside a sub-pipeline."""

    (B, F, C, T, P) = (1, 64, 32, 2048, 512)
    g = (B, C, C, T, P)
    inner = [RfiMaskExtractor(make_params(*g[3:]), array_name='before'), ToyClipper(make_params(*g[3:])), RfiMaskExtractor(make_params(*g[3:]))]
    p = Pipeline([RfiMaskPipeline(inner), ToyMaskEveryOther(make_params(T, P))])

    d = p.to_yaml_dict()
    assert d['transforms'][0]['transforms'][0] == {'class_name': 'RfiMaskExtractor', 'array_name': 'before'}, d
    assert d['transforms'][0]['transforms'][-1] == {'class_name': 'RfiMaskExtractor'}, d

    p2 = Pipeline.from_yaml_dict(d, make_params(T, P), classes=[ToyClipper, ToyMaskEveryOther])
    assert p2.to_yaml_dict() == d
    PipelineContext(p2, make_plan(B, F, C, T))
    (e1, _, e2) = p2.transforms[0].transforms
    assert (e1.array_name, e2.array_name) == ('before', 'extracted_rfi_mask')
    for e in (e1, e2):
        assert isinstance(e, RfiMaskExtractor)
        assert (e.nbeams, e.nfreq, e.nfreq_coarse, e.nt_unpadded, e.nt_postpadding) == g

    for bad in ({'class_name': 'RfiMaskExtractor', 'x': 1}, {'class_name': 'Pipeline'}, 'not a dict',
                {'class_name': 'RfiMaskExtractor', 'array_name': None}):
        _expect_raise(ValueError, RfiMaskExtractor.from_yaml_dict, bad, make_params(T, P))


def _legacy_clipper():
    return {'class_name': 'std_dev_clipper', 'nt_chunk': 1024, 'axis': 'AXIS_TIME',
            'sigma': 3.0, 'Df': 1, 'Dt': 1, 'two_pass': True}


def _legacy_counter(where):
    return {'class_name': 'mask_counter', 'nt_chunk': 1024, 'where': where}


def _legacy_sub(elements):
    return {'class_name': 'wi_sub_pipeline', 'Df': 2, 'Dt': 0, 'nfreq_out': 0, 'nds_out': 1,
            'w_cutoff': 0.0, 'sub_pipeline': {'class_name': 'pipeline', 'name': 'p', 'elements': elements}}


def _check_legacy_json():
    """Checks the legacy json rule for mask counters.

    The last mask_counter in document order becomes the extractor, at its own level; the
    others are skipped; a chain without one has no extractor; the caller's dict is untouched."""

    (B, F, C, T) = (1, 64, 32, 1024)     # T == the legacy clippers' nt_chunk, which the json reader requires
    G = (F, C, T, 0)
    plan = make_plan(B, F, C, T)

    # The production shape: a counter at the head of the inner chain and one at its tail.
    j = {'class_name': 'pipeline', 'name': 'p',
         'elements': [_legacy_sub([_legacy_counter('before'), _legacy_clipper(), _legacy_counter('after')])]}
    before = repr(j)
    chain = legacy_chain_from_json(j, *G)
    ctx = PipelineContext(chain, plan)
    assert repr(j) == before, 'legacy_chain_from_json modified its argument'
    sub = chain.transforms[0]
    assert isinstance(sub, RfiMaskPipeline)
    assert len(sub.transforms) == 2, 'the leading mask_counter should have been skipped'
    ext = sub.transforms[-1]
    assert isinstance(ext, RfiMaskExtractor) and (ext.nbeams, ext.nfreq, ext.nfreq_coarse, ext.nt_unpadded) == (B, C, C, T)
    assert ctx.has_global('extracted_rfi_mask')
    assert LEGACY_EXTRACT_KEY not in j['elements'][0]['sub_pipeline']['elements'][-1]

    # The last one at the top level, after the sub-pipeline: full geometry.
    j = {'class_name': 'pipeline', 'name': 'p',
         'elements': [_legacy_sub([_legacy_clipper(), _legacy_counter('inner')]), _legacy_counter('outer')]}
    chain = legacy_chain_from_json(j, *G)
    PipelineContext(chain, plan)
    ext = chain.transforms[-1]
    assert isinstance(ext, RfiMaskExtractor) and (ext.nbeams, ext.nfreq, ext.nfreq_coarse, ext.nt_unpadded) == (B, F, C, T)
    assert not any(isinstance(t, RfiMaskExtractor) for t in chain.transforms[0].transforms)

    # None at all.
    j = {'class_name': 'pipeline', 'name': 'p', 'elements': [_legacy_sub([_legacy_clipper()])]}
    assert not PipelineContext(legacy_chain_from_json(j, *G), plan).has_global('extracted_rfi_mask')

    # A lone mask_counter at the top level is the whole chain.
    assert isinstance(legacy_chain_from_json(_legacy_counter('x'), *G), RfiMaskExtractor)


# -------------------------------------------------------------------------------------------------


def test_rfi_mask_extractor(iteration=0, rng=None, verbose=False):
    """Tests extractors at random geometry, against the known mask at their position.

    There is an extractor in a plain Pipeline, and several with an RfiMaskPipeline. On iteration 0, also
    the names, the yaml form, and the legacy json rule."""

    try:
        import cupy as cp
    except ImportError:
        if verbose:
            atomic_print('    test_rfi_mask_extractor: cupy not available, skipped')
        return

    rng = _default_rng(rng)

    for _ in range(2):
        _check_plain(cp, rng, verbose)
    _check_sub_pipeline(cp, rng, verbose)

    if iteration == 0:
        _check_names()
        _check_yaml()
        _check_legacy_json()
