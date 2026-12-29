"""Randomized unit tests for RfiMaskExtractor, GpuTransform.get_mask_extractor(), and the
legacy json rule that turns a chain's last mask_counter into an extractor.

Dispatched from ``python -m pirate_frb test --cfrb``.

The oracle re-implements nothing: the extractor copies the RFI mask that it sees, and in a chain
of toy transforms with a known effect, that mask is known. Every chain has a masking transform
before the extractor and another one after it, so that the mask is the one AT the extractor's
position, and not the chain's input or output. The chains are a plain Pipeline with one channel
of intensity per mask channel, a plain Pipeline with several, and an RfiMaskPipeline, whose
transforms work on the caller's mask, at the resolution of the mask. The expected bytes come
from numpy's packbits(), not from utils.pack_rfi_mask().

Half of the draws have a postpadding (nt_postpadding > 0, see GpuTransform): the toys then act on
all nt_padded samples, and the extractor must copy the unpadded part of the mask only.
"""

import numpy as np

from . import (GpuBadChannelMask, GpuPythonTransform, Pipeline, RfiMaskExtractor,
               RfiMaskPipeline)
from ..utils import atomic_print
from .utils import LEGACY_EXTRACT_KEY, legacy_chain_from_json, pack_rfi_mask, unpack_rfi_mask
from .testutils import default_rng as _default_rng, make_context, random_good_samples, random_nt_postpadding


class ToyClipper(GpuPythonTransform):
    """Masks a sample of a mask channel if the intensity of any of its r = nfreq/nfreq_rfi
    channels exceeds 'cutoff' there. Leaves intensity alone.

    File-local on purpose. These tests need a transform that changes the mask in a way they
    can predict; they are not testing any particular RFI algorithm, so they should not be
    coupled to one. A shared class would drag its own behavior (and its freedom to change)
    into every assertion here.

    The default cutoff sits between the two populations the tests generate: samples drawn
    around 100, and the ~1% deliberately bumped to ~150.
    """

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, cutoff=130.0):
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
        self.cutoff = float(cutoff)

    def launch_checked(self, intensity, rfi_mask, ctx):
        (B, C, T) = (self.nbeams, self.nfreq_rfi, self.nt_padded)
        bad = (intensity > self.cutoff).reshape(B, C, self.nfreq // C, T).any(axis=2)
        rfi_mask &= pack_rfi_mask(~bad)

    def to_yaml_dict(self):
        return {'class_name': 'ToyClipper', 'cutoff': self.cutoff}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        cls.check_yaml_keys(d, ['cutoff'])
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, cutoff=d['cutoff'])


class ToyMaskEveryOther(GpuPythonTransform):
    """Masks every other channel of the mask, starting at channel 1. The transform AFTER the
    extractor in the tests: its effect must not be in the extracted mask."""

    def launch_checked(self, intensity, rfi_mask, ctx):
        rfi_mask[:, 1::2, :] = 0

    def to_yaml_dict(self):
        return {'class_name': 'ToyMaskEveryOther'}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        cls.check_yaml_keys(d, [])
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)


def _expect_raise(exc, f, *args, **kwds):
    try:
        f(*args, **kwds)
    except exc:
        return
    raise AssertionError(f'test_rfi_mask_extractor: expected {exc.__name__} from {f}')


def packed_reference(good, m, nt_unpadded):
    """The array an extractor planted with 'm' windows must hold, from the (nbeams, nfreq_rfi,
    nt_padded) bool mask it saw: its first nt_unpadded samples only, as an array of shape (m,
    nbeams, nfreq_rfi, nt_unpadded//(8*m)), uint8, LSB-first, set bit = good, the bytes of a data
    file's rfi_mask."""

    good = good[:, :, :nt_unpadded]
    (B, C, T) = good.shape
    w = T // m
    packed = np.packbits(good.astype(np.uint8), axis=-1, bitorder='little')    # (B, C, T/8)
    return np.ascontiguousarray(packed.reshape(B, C, m, w // 8).transpose(2, 0, 1, 3))


def random_intensity(rng, shape):
    """Samples around 100, with ~1% bumped to ~150 (outliers for ToyClipper)."""
    intensity = (100.0 + rng.standard_normal(shape)).astype(np.float32)
    intensity[rng.uniform(size=shape) < 0.01] += 50.0
    return intensity


def _run(cp, pipeline, intensity, good):
    """Launch a newly constructed pipeline on numpy inputs. Returns (intensity, good) after the launch."""
    gi = cp.asarray(intensity)
    gm = cp.asarray(pack_rfi_mask(good))
    pipeline.launch(gi, gm, make_context(pipeline))
    cp.cuda.get_current_stream().synchronize()
    return (cp.asnumpy(gi), unpack_rfi_mask(cp.asnumpy(gm)))


def _planted(cp, ext, m):
    """A destination for 'm' windows, prefilled so that an unwritten byte is visible."""
    dst = cp.full((m, ext.nbeams, ext.nfreq_rfi, ext.nt_unpadded // (8 * m)), 0xAA, dtype=cp.uint8)
    ext.set_dst_rfi_mask(dst)
    return dst


def random_windows(rng, T):
    """A number of windows m that divides T (the extractor's nt_unpadded, a multiple of 32) into
    multiples of 32 samples."""
    return int(rng.choice([m for m in (1, 2, 3, 4, 6) if (T % (32 * m) == 0)]))


def _check_plain(cp, rng, verbose):
    """An extractor between a clipper and another masking transform, in a plain Pipeline: the
    mask is the clipper's output, and the extractor changes nothing."""

    B = int(rng.integers(1, 3))
    F = int(rng.integers(1, 40))
    T = 32 * int(rng.integers(1, 100))
    P = random_nt_postpadding(rng)
    m = random_windows(rng, T)

    intensity = random_intensity(rng, (B, F, T + P))
    good = random_good_samples(rng, B, F, T + P)
    g = (B, F, F, T, P)

    ext = RfiMaskExtractor(*g)
    (clip, after) = (ToyClipper(*g), ToyMaskEveryOther(*g))
    dst = _planted(cp, ext, m)
    tag = f'plain (B,F,T,P)=({B},{F},{T},{P}) m={m}'

    (gi, gg) = _run(cp, Pipeline([clip, ext, after]), intensity, good)
    (gi2, gg2) = _run(cp, Pipeline([clip, after]), intensity, good)
    assert np.array_equal(gi, gi2) and np.array_equal(gg, gg2), f'{tag}: the extractor modified the data'

    want_mask = good & ~(intensity > clip.cutoff)
    got = cp.asnumpy(dst)
    bad = (got != packed_reference(want_mask, m, T))
    assert not bad.any(), f'{tag}: {int(bad.sum())} of {bad.size} mask bytes differ'
    assert ext.dst_rfi_mask is dst

    if verbose:
        atomic_print(f'    test_rfi_mask_extractor: {tag}: ok')


def _check_coarse(cp, rng, verbose):
    """An extractor between a clipper and another masking transform, in a plain Pipeline whose
    intensity has r = nfreq/nfreq_rfi > 1 channels per mask channel (r = 3 and 5 are not powers
    of two). The chain is launched once for every window count m that divides the block, with
    the destination replanted each time."""

    B = int(rng.integers(1, 3))
    C = int(rng.integers(1, 40))
    r = int(rng.choice([2, 3, 5, 16]))
    # Half of the time nt_unpadded is a multiple of 12 words, so that every window count is drawn.
    T = 32 * (12 * int(rng.integers(1, 9)) if (rng.uniform() < 0.5) else int(rng.integers(1, 100)))
    P = random_nt_postpadding(rng)
    F = r * C

    intensity = random_intensity(rng, (B, F, T + P))
    good = random_good_samples(rng, B, C, T + P)
    g = (B, F, C, T, P)
    ext = RfiMaskExtractor(*g)
    p = Pipeline([ToyClipper(*g), ext, ToyMaskEveryOther(*g)])
    assert p.get_mask_extractor() is ext

    # The mask at the extractor: a mask channel is clipped where any of its r channels is.
    want_mask = good & ~(intensity > 130.0).reshape(B, C, r, T + P).any(axis=2)
    want_out = want_mask.copy()
    want_out[:, 1::2, :] = False

    windows = [m for m in (1, 2, 3, 4, 6) if (T % (32 * m) == 0)]
    for m in rng.permutation(windows):
        m = int(m)
        tag = f'coarse (B,F,nfreq_rfi,T,P)=({B},{F},{C},{T},{P}) m={m}'
        dst = _planted(cp, ext, m)
        (gi, gg) = _run(cp, p, intensity, good)
        assert np.array_equal(gi, intensity), f'{tag}: the chain modified the intensity'
        assert np.array_equal(gg, want_out), f'{tag}: the chain\'s output mask is wrong'
        bad = (cp.asnumpy(dst) != packed_reference(want_mask, m, T))
        assert not bad.any(), f'{tag}: {int(bad.sum())} of {bad.size} mask bytes differ'

    if verbose:
        atomic_print(f'    test_rfi_mask_extractor: coarse (B,F,nfreq_rfi,T,P)=({B},{F},{C},{T},{P})'
                     f' m in {windows}: ok')


def _check_sub_pipeline(cp, rng, verbose):
    """An extractor between a clipper and another masking transform, in an RfiMaskPipeline: the
    clipper sees the mean of each mask channel's good samples, and the extractor copies the
    caller's mask (at nfreq_rfi channels) as the clipper left it."""

    B = int(rng.integers(1, 3))
    C = 32 * int(rng.integers(1, 3))
    r = int(rng.choice([2, 3, 4]))
    T = 32 * int(rng.integers(1, 100))
    P = random_nt_postpadding(rng)
    m = random_windows(rng, T)
    F = r * C

    # The same intensity in all r channels of a mask channel, so that the clipper's input is
    # exactly that intensity.
    coarse = random_intensity(rng, (B, C, T + P))
    intensity = np.repeat(coarse, r, axis=1)
    good = random_good_samples(rng, B, C, T + P)

    g = (B, C, C, T, P)
    ext = RfiMaskExtractor(*g)
    p = Pipeline([RfiMaskPipeline([ToyClipper(*g), ext, ToyMaskEveryOther(*g)], F)])
    assert p.get_mask_extractor() is ext
    dst = _planted(cp, ext, m)
    tag = f'sub-pipeline (B,F,nfreq_rfi,T,P)=({B},{F},{C},{T},{P}) m={m}'

    (gi, gg) = _run(cp, p, intensity, good)
    assert np.array_equal(gi, intensity), f'{tag}: RfiMaskPipeline modified the full-resolution intensity'

    want_mask = good & ~(coarse > 130.0)
    want_out = want_mask.copy()
    want_out[:, 1::2, :] = False
    assert np.array_equal(gg, want_out), f'{tag}: the chain\'s output mask is wrong'
    bad = (cp.asnumpy(dst) != packed_reference(want_mask, m, T))
    assert not bad.any(), f'{tag}: {int(bad.sum())} of {bad.size} mask bytes differ'

    if verbose:
        atomic_print(f'    test_rfi_mask_extractor: {tag}: ok')


def _check_arguments(cp, rng):
    """Planting rules, the unplanted launch, and replanting with a different window count. With
    a postpadding: the windows divide nt_unpadded, not nt_padded."""

    (B, F, C, T, P) = (1, 16, 8, 192, 64)
    ext = RfiMaskExtractor(B, F, C, T, P)
    intensity = cp.zeros((B, F, T + P), dtype=cp.float32)
    good = random_good_samples(rng, B, C, T + P)
    rfi_mask = cp.asarray(pack_rfi_mask(good))
    ctx = make_context(ext)

    _expect_raise(RuntimeError, ext.launch, intensity, rfi_mask, ctx)      # nothing planted
    assert ext.dst_rfi_mask is None

    ok = lambda shape: cp.zeros(shape, dtype=cp.uint8)
    _expect_raise(TypeError, ext.set_dst_rfi_mask, np.zeros((1, B, C, T // 8), dtype=np.uint8))   # host
    _expect_raise(TypeError, ext.set_dst_rfi_mask, cp.zeros((1, B, C, T // 8), dtype=cp.int8))    # dtype
    _expect_raise(ValueError, ext.set_dst_rfi_mask, ok((B, C, T // 8)))                            # 3-d
    _expect_raise(ValueError, ext.set_dst_rfi_mask, ok((1, B, C, T // 8 + 1)))                     # shape
    _expect_raise(ValueError, ext.set_dst_rfi_mask, ok((1, B, F, T // 8)))                         # nfreq, not nfreq_rfi
    _expect_raise(ValueError, ext.set_dst_rfi_mask, ok((5, B, C, T // 40)))                        # 192 % 5
    _expect_raise(ValueError, ext.set_dst_rfi_mask, ok((12, B, C, T // 96)))                       # 16-sample windows
    _expect_raise(ValueError, ext.set_dst_rfi_mask, ok((1, B, C, T // 4))[:, :, :, ::2])           # not contiguous
    _expect_raise(ValueError, ext.set_dst_rfi_mask, ok((1, B, C, (T + P) // 8)))                   # nt_padded, not nt_unpadded
    _expect_raise(ValueError, ext.set_dst_rfi_mask, ok((4, B, C, (T + P) // 32)))                  # 4 windows of nt_padded
    assert ext.dst_rfi_mask is None

    # Plant one window, launch; replant as three windows, launch: same bytes, rearranged.
    d1 = _planted(cp, ext, 1)
    ext.launch(intensity, rfi_mask, ctx)
    d3 = _planted(cp, ext, 3)
    ext.launch(intensity, rfi_mask, ctx)
    cp.cuda.get_current_stream().synchronize()
    assert np.array_equal(cp.asnumpy(d1), packed_reference(good, 1, T))
    assert np.array_equal(cp.asnumpy(d3), packed_reference(good, 3, T))

    ext.set_dst_rfi_mask(None)
    assert ext.dst_rfi_mask is None
    _expect_raise(RuntimeError, ext.launch, intensity, rfi_mask, ctx)


def _check_get_mask_extractor():
    """None for a leaf that is not one, the unique one for a container at any depth, self for
    the extractor, ValueError for two."""

    (B, F, C, T) = (1, 64, 32, 2048)
    ex = lambda: ToyMaskEveryOther(B, F, C, T, 0)
    ext = RfiMaskExtractor(B, F, C, T, 0)

    assert ex().get_mask_extractor() is None
    assert GpuBadChannelMask(B, F, C, T, 0, [(500.0, 520.0)], (400.0, 800.0)).get_mask_extractor() is None
    assert ext.get_mask_extractor() is ext
    assert Pipeline([ex(), ex()]).get_mask_extractor() is None
    assert Pipeline([ex(), ext]).get_mask_extractor() is ext
    assert Pipeline([Pipeline([ex(), ext]), ex()]).get_mask_extractor() is ext

    inner_ext = RfiMaskExtractor(B, C, C, T, 0)
    sub = RfiMaskPipeline([ToyClipper(B, C, C, T, 0), inner_ext], F)
    assert sub.get_mask_extractor() is inner_ext
    assert Pipeline([ex(), sub, ex()]).get_mask_extractor() is inner_ext

    _expect_raise(ValueError, Pipeline([ext, Pipeline([RfiMaskExtractor(B, F, C, T, 0)])]).get_mask_extractor)
    _expect_raise(ValueError, Pipeline([sub, ext]).get_mask_extractor)


def _check_yaml():
    """The yaml form is a bare class_name, and survives a round trip inside a sub-pipeline."""

    (B, F, C, T, P) = (1, 64, 32, 2048, 512)
    inner = [ToyClipper(B, C, C, T, P), RfiMaskExtractor(B, C, C, T, P)]
    p = Pipeline([RfiMaskPipeline(inner, F), ToyMaskEveryOther(B, F, C, T, P)])

    d = p.to_yaml_dict()
    assert d['transforms'][0]['transforms'][-1] == {'class_name': 'RfiMaskExtractor'}, d

    p2 = Pipeline.from_yaml_dict(d, B, F, C, T, P, classes=[ToyClipper, ToyMaskEveryOther])
    assert p2.to_yaml_dict() == d
    e2 = p2.get_mask_extractor()
    assert isinstance(e2, RfiMaskExtractor)
    assert (e2.nbeams, e2.nfreq, e2.nfreq_rfi, e2.nt_unpadded, e2.nt_postpadding) == (B, C, C, T, P)

    _expect_raise(ValueError, RfiMaskExtractor.from_yaml_dict, {'class_name': 'RfiMaskExtractor', 'x': 1}, B, F, C, T, P)
    _expect_raise(ValueError, RfiMaskExtractor.from_yaml_dict, {'class_name': 'Pipeline'}, B, F, C, T, P)


def _legacy_clipper():
    return {'class_name': 'std_dev_clipper', 'nt_chunk': 1024, 'axis': 'AXIS_TIME',
            'sigma': 3.0, 'Df': 1, 'Dt': 1, 'two_pass': True}


def _legacy_counter(where):
    return {'class_name': 'mask_counter', 'nt_chunk': 1024, 'where': where}


def _legacy_sub(elements):
    return {'class_name': 'wi_sub_pipeline', 'Df': 2, 'Dt': 0, 'nfreq_out': 0, 'nds_out': 1,
            'w_cutoff': 0.0, 'sub_pipeline': {'class_name': 'pipeline', 'name': 'p', 'elements': elements}}


def _check_legacy_json():
    """The last mask_counter in document order becomes the extractor, at its own level; the
    others are skipped; a chain without one has no extractor; the caller's dict is untouched."""

    (B, F, C, T) = (1, 64, 32, 1024)     # T == the legacy clippers' nt_chunk, which the json reader requires
    G = (B, F, C, T, 0)

    # The production shape: a counter at the head of the inner chain and one at its tail.
    j = {'class_name': 'pipeline', 'name': 'p',
         'elements': [_legacy_sub([_legacy_counter('before'), _legacy_clipper(), _legacy_counter('after')])]}
    before = repr(j)
    chain = legacy_chain_from_json(j, *G)
    assert repr(j) == before, 'legacy_chain_from_json modified its argument'
    ext = chain.get_mask_extractor()
    assert isinstance(ext, RfiMaskExtractor) and (ext.nbeams, ext.nfreq, ext.nfreq_rfi, ext.nt_unpadded) == (B, C, C, T)
    sub = chain.transforms[0]
    assert isinstance(sub, RfiMaskPipeline) and (sub.transforms[-1] is ext)
    assert len(sub.transforms) == 2, 'the leading mask_counter should have been skipped'
    assert LEGACY_EXTRACT_KEY not in j['elements'][0]['sub_pipeline']['elements'][-1]

    # The last one at the top level, after the sub-pipeline: full geometry.
    j = {'class_name': 'pipeline', 'name': 'p',
         'elements': [_legacy_sub([_legacy_clipper(), _legacy_counter('inner')]), _legacy_counter('outer')]}
    ext = legacy_chain_from_json(j, *G).get_mask_extractor()
    assert isinstance(ext, RfiMaskExtractor) and (ext.nbeams, ext.nfreq, ext.nfreq_rfi, ext.nt_unpadded) == (B, F, C, T)

    # None at all.
    j = {'class_name': 'pipeline', 'name': 'p', 'elements': [_legacy_sub([_legacy_clipper()])]}
    assert legacy_chain_from_json(j, *G).get_mask_extractor() is None

    # A lone mask_counter at the top level is the whole chain.
    assert isinstance(legacy_chain_from_json(_legacy_counter('x'), *G), RfiMaskExtractor)


# -------------------------------------------------------------------------------------------------


def test_rfi_mask_extractor(iteration=0, rng=None, verbose=False):
    """An extractor in a plain Pipeline at nfreq = nfreq_rfi, one at nfreq > nfreq_rfi, and one
    inside an RfiMaskPipeline, all at random geometry, against the known mask at their position;
    on iteration 0, also the planting rules, get_mask_extractor(), the yaml form, and the legacy
    json rule."""

    try:
        import cupy as cp
    except ImportError:
        if verbose:
            atomic_print('    test_rfi_mask_extractor: cupy not available, skipped')
        return

    rng = _default_rng(rng)

    _check_plain(cp, rng, verbose)
    _check_coarse(cp, rng, verbose)
    _check_sub_pipeline(cp, rng, verbose)

    if iteration == 0:
        _check_arguments(cp, rng)
        _check_get_mask_extractor()
        _check_yaml()
        _check_legacy_json()
