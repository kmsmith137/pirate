"""Randomized unit tests for BonsaiMaskFiller (the mask filler as a transform), and for the chain
reader's context (dt_sample, the seed), which BonsaiMaskFiller is the first transform to need.

Dispatched from ``python -m pirate_frb test --cfrb``.

The filler against its kernel (_check_against_kernel()): a stream of blocks, with a random
geometry (beams, channels, mask channels, a block of a multiple of 128 samples, postpadding or
none), launched through the transform (alone, or as the element of a Pipeline), must equal
BonsaiMaskFillingKernel run by hand on each beam's unpadded window, BIT FOR BIT: the same kernel
on the same inputs, in one process. That covers the filled samples, the filler's state (beam b's
kernel state is ``state[b]``), the globals ``V`` and ``W`` (the kernel's optional outputs), the beam ids and
the time samples (``t0`` of each block). The postpadding and the RFI mask must be left exactly as they were;
the postpadding holds junk (NaN, infinities) at its masked samples, so a filler that ran on the padded window
would change it.

The rates (_check_rates()): the filler's var_weight and w_clamp against
BonsaiMaskFillingKernel.from_timescales() at the same dt_sample and timescales. C++ and python
compute them with the same operations in the same order, but they are different code: the test
allows 4 ulps in double, and the float32 values that the kernel uses must be equal or 1 ulp
apart. How often they are exactly equal is printed once, as a diagnostic.

The reader context (_check_reader_context()): a random chain file, with containers (Pipeline,
RfiMaskPipeline, and a container written outside the package) nested up to two deep, and leaves
that take none, one or both of the context keys (yaml_context_keys), BonsaiMaskFiller among them.
Every leaf must get exactly its keys, with the reader's values, at any depth; the chain's seed
and prelude_timescale must be its elements' common seed and largest prelude; and the chain must
write back the file it was read from, root seed included. Then the refusals: a filler with no
dt_sample or no seed, a seed with no transform that draws random numbers (from the file or the
argument), a seed key in a nested container or in the filler's element, and seeds that are not
integers in [0, 2**64).
"""

import os
import tempfile

import numpy as np

from . import (BonsaiMaskFiller, BonsaiMaskFillingKernel, GpuContainerBase, GpuPythonTransform, Pipeline,
               PipelineContext, RfiMaskPipeline)
from ..utils import atomic_print
from .test_bonsai_mask_filling_kernel import random_intensity, random_state, random_stream
from .test_pipeline import _ToyContainer, _expect_raise
from .testutils import (assert_same_bits, default_rng as _default_rng, fill_masked_samples, make_context,
                        random_good_samples, random_nt_postpadding)
from .utils import chain_from_yaml_file_dict, chain_yaml_file_dict, pack_rfi_mask, read_yaml


# CHIME's time sample, as the drivers give it (DedispersionConfig.time_sample_ms * 1e-3).
CHIME_DT_SAMPLE = 0.98304 * 1e-3


# -------------------------------------------------------------------------------------------------
#
# The filler against BonsaiMaskFillingKernel run by hand


def random_timescales(rng):
    """(dt_sample, variance_timescale, reweighting_timescale, prelude_timescale) in seconds, with
    the kernel's rates spread over their useful range: var_weight log-uniform in [1e-3, 0.19]
    and w_clamp in [1e-6, 1]. The prelude is 0 one time in four."""
    dt = float(10.0 ** rng.uniform(-4.0, -2.5))
    var_weight = float(np.exp(rng.uniform(np.log(1.0e-3), np.log(0.19))))
    w_clamp = float(np.exp(rng.uniform(np.log(1.0e-6), np.log(1.0))))
    tv = dt * (32.0 / var_weight) ** 1.5
    tr = 32.0 * dt / w_clamp
    tp = 0.0 if (rng.uniform() < 0.25) else float(rng.uniform(0.0, 2.0 * tr))
    return (dt, tv, tr, tp)


def random_filler_case(rng):
    """The geometry and stream of _check_against_kernel(): returns a dict with nbeams B, nfreq F,
    nfreq_rfi C (F/C is 1, 16 or a random 2..15, a third of the time each), nt_unpadded U (a
    multiple of 128), nt_postpadding P (0 half the time, and otherwise a multiple of 32, which is
    a multiple of 128 a quarter of the time), the number of blocks, whether the filler is launched
    inside a Pipeline, and whether its state starts at zero (a new stream) or random."""
    C = int(rng.integers(1, 9))
    r = int(rng.choice([1, 16, int(rng.integers(2, 16))]))
    P = random_nt_postpadding(rng, max_words=16)
    return dict(B=int(rng.integers(1, 4)), F=C*r, C=C, U=128 * int(rng.integers(1, 4)), P=P,
                nblocks=int(rng.integers(1, 4)), in_pipeline=bool(rng.uniform() < 0.5),
                zero_state=bool(rng.uniform() < 0.5))


def _check_against_kernel(cp, rng):
    case = random_filler_case(rng)
    (B, F, C, U, P) = (case[k] for k in ('B', 'F', 'C', 'U', 'P'))
    T = U + P
    (seed, beam_id, t0) = random_stream(rng)
    beam_id = min(beam_id, 2**32 - B)
    (dt, tv, tr, tp) = random_timescales(rng)

    filler = BonsaiMaskFiller(B, F, C, U, P, dt, tv, tr, tp, seed)
    chain = Pipeline([filler]) if case['in_pipeline'] else filler
    ctx = make_context(chain)
    assert ctx.scratch_nbytes == 0

    # The oracle: the kernel, built from the filler's OWN rates (so both sides share every number),
    # run by hand on each beam's unpadded window, with a state of its own.
    kernel = BonsaiMaskFillingKernel(F, C, U, filler.var_weight, filler.w_clamp, seed)
    scale = 10.0 ** rng.uniform(-3.0, 3.0, size=F)
    zeros = np.zeros((3, F), dtype=np.float32)
    states = [zeros.copy() if case['zero_state'] else random_state(rng, scale) for _ in range(B)]
    ctx[filler.pa_state][...] = cp.asarray(np.stack(states))
    ctx.beam_ids = [beam_id + b for b in range(B)]

    for iblock in range(case['nblocks']):
        tag = f'test_bonsai_mask_filler: (B,F,C,U,P)=({B},{F},{C},{U},{P}), block {iblock}'
        tb = t0 + iblock * U
        good = random_good_samples(rng, B, C, T)
        intensity = np.stack([random_intensity(rng, F, T)[0] for _ in range(B)])
        intensity = fill_masked_samples(rng, intensity, np.repeat(good, F // C, axis=1))
        mask = pack_rfi_mask(good)

        (gi, gm) = (cp.asarray(intensity), cp.asarray(mask))
        ctx.t0 = tb
        ctx.poison_for_test()
        chain.launch(gi, gm, ctx)

        want = np.empty((B, F, U), dtype=np.float32)
        (gV, gW) = (cp.full((B, F, T // 32), np.nan, dtype=cp.float32) for _ in range(2))
        for b in range(B):
            go = cp.full((F, U), np.nan, dtype=cp.float32)
            gs = cp.asarray(states[b])
            kernel.launch(go, gs, cp.asarray(intensity[b, :, :U]), cp.asarray(pack_rfi_mask(good[b, :, :U])),
                          beam_id + b, tb, V=gV[b], W=gW[b])
            (want[b], states[b]) = (cp.asnumpy(go), cp.asnumpy(gs))

        got = cp.asnumpy(gi)
        assert_same_bits(got[:, :, :U], want, f'{tag}: the filled unpadded part')
        assert_same_bits(cp.asnumpy(ctx[filler.pa_state]), np.stack(states), f'{tag}: the state')
        assert_same_bits(cp.asnumpy(ctx.get_global('V')), cp.asnumpy(gV), f'{tag}: V')
        assert_same_bits(cp.asnumpy(ctx.get_global('W')), cp.asnumpy(gW), f'{tag}: W')
        assert_same_bits(got[:, :, U:], intensity[:, :, U:], f'{tag}: the postpadding (must be untouched)')
        assert np.array_equal(cp.asnumpy(gm), mask), f'{tag}: the RFI mask was modified'


def _check_rates(rng, ndraws=20):
    """Returns (number of draws, draws whose var_weight and w_clamp are exactly equal in double)."""
    nexact = 0
    for _ in range(ndraws):
        (dt, tv, tr, tp) = random_timescales(rng)
        if rng.uniform() < 0.2:
            (dt, tv, tr) = (CHIME_DT_SAMPLE, 200.0, 400.0)      # the production values
        filler = BonsaiMaskFiller(1, 32, 32, 128, 0, dt, tv, tr, tp, 1)
        k = BonsaiMaskFillingKernel.from_timescales(32, 32, 128, dt, tv, tr, 1)
        for (what, a, b) in (('var_weight', filler.var_weight, k.var_weight), ('w_clamp', filler.w_clamp, k.w_clamp)):
            assert abs(a - b) <= 4 * np.spacing(max(abs(a), abs(b))), \
                f'test_bonsai_mask_filler: {what}: BonsaiMaskFiller {a!r}, from_timescales() {b!r} (dt_sample={dt!r})'
            (ia, ib) = (int(np.array(x, dtype=np.float32).view(np.int32)) for x in (a, b))
            assert abs(ia - ib) <= 1, f'test_bonsai_mask_filler: {what}: float32 values {ia} and {ib} (as int32) differ'
        nexact += (filler.var_weight == k.var_weight) and (filler.w_clamp == k.w_clamp)
    return (ndraws, nexact)


# -------------------------------------------------------------------------------------------------
#
# The reader context


class _Plain(GpuPythonTransform):
    """A leaf that takes no reader context: its factory has the plain signature, so a dispatcher
    that handed it a context key would raise TypeError."""
    def launch_checked(self, intensity, rfi_mask, ctx):
        pass
    def to_yaml_dict(self):
        return {'class_name': type(self).__name__}
    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        cls.check_yaml_keys(d, [])
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)


class _SpyBoth(_Plain):
    """A leaf that takes both context keys, and records what it was given. Its seed (if it was
    given one) makes it a transform that draws random numbers, as far as the chain is concerned."""
    yaml_context_keys = ('dt_sample', 'seed')
    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, **context):
        cls.check_yaml_keys(d, [])
        t = cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
        t.context = dict(context)
        return t
    @property
    def seed(self):
        return self.context.get('seed')


class _SpyDt(_SpyBoth):
    yaml_context_keys = ('dt_sample',)


class _SpySeed(_SpyBoth):
    yaml_context_keys = ('seed',)


SPY_CLASSES = (_Plain, _SpyBoth, _SpyDt, _SpySeed, _ToyContainer)

# The geometry of the reader-context chains: an RfiMaskPipeline needs nfreq_rfi a multiple of
# 32 and nfreq a larger multiple of it, and BonsaiMaskFiller a block of a multiple of 128.
(_B, _F, _C, _U) = (1, 64, 32, 128)


def random_context_layout(rng, depth=0, in_rfi=False):
    """A random list of elements for a container's 'transforms', as yaml dicts: leaves (_Plain,
    the three spies, and BonsaiMaskFiller except inside an RfiMaskPipeline, where it doesn't belong) and,
    in the lists at depths 0 and 1 only, containers (Pipeline, RfiMaskPipeline, _ToyContainer)
    holding a list of their own. The filler's prelude_timescale is random."""
    out = []
    for _ in range(int(rng.integers(1, 4))):
        if (depth < 2) and (rng.uniform() < 0.4):
            kind = str(rng.choice(['Pipeline', '_ToyContainer'] + ([] if in_rfi else ['RfiMaskPipeline'])))
            out.append({'class_name': kind,
                        'transforms': random_context_layout(rng, depth + 1, in_rfi or (kind == 'RfiMaskPipeline'))})
        else:
            leaves = ['_Plain', '_SpyBoth', '_SpyDt', '_SpySeed'] + ([] if in_rfi else ['BonsaiMaskFiller'] * 2)
            kind = str(rng.choice(leaves))
            if kind == 'BonsaiMaskFiller':
                out.append({'class_name': kind, 'variance_timescale': 200.0, 'reweighting_timescale': 400.0,
                            'prelude_timescale': float(rng.choice([0.0, 50.0, 400.0, float(rng.uniform(0, 1000))]))})
            else:
                out.append({'class_name': kind})
    return out


def _leaves(t):
    """The leaves of a built chain, at any depth."""
    if isinstance(t, GpuContainerBase):
        return [x for e in t.transforms for x in _leaves(e)]
    return [t]


def _dicts(d):
    """The element dicts of a chain's yaml, at any depth."""
    return [d] + [x for e in d.get('transforms', []) for x in _dicts(e)]


def _check_reader_context(rng):
    d = {'class_name': 'Pipeline', 'nt_unpadded': _U, 'nt_postpadding': int(rng.choice([0, 128]))}
    d['transforms'] = random_context_layout(rng)
    kinds = [e['class_name'] for e in _dicts(d)]
    random = any(k in ('BonsaiMaskFiller', '_SpyBoth', '_SpySeed') for k in kinds)
    nfillers = kinds.count('BonsaiMaskFiller')

    dt = float(rng.choice([CHIME_DT_SAMPLE, float(10.0 ** rng.uniform(-4.0, -2.5))]))
    seed = int(rng.integers(1 << 62)) * 4 + int(rng.integers(4))
    if random:
        d = {**{k: d[k] for k in ('class_name', 'nt_unpadded', 'nt_postpadding')}, 'seed': seed,
             'transforms': d['transforms']}
    override = random and (rng.uniform() < 0.3)
    want_seed = (seed + 1) if override else (seed if random else None)

    read = lambda **kw: chain_from_yaml_file_dict(d, _B, _F, _C, classes=SPY_CLASSES, where='context test', **kw)
    chain = read(dt_sample=dt, seed=(want_seed if override else None))
    tag = f'test_bonsai_mask_filler: reader context, layout {kinds}'

    preludes = [0.0]
    for t in _leaves(chain):
        if isinstance(t, BonsaiMaskFiller):
            assert (t.dt_sample, t.seed) == (dt, want_seed), (tag, t.dt_sample, t.seed)
            preludes.append(t.prelude_timescale)
        elif isinstance(t, _SpyBoth):
            want = {'dt_sample': dt, 'seed': want_seed}
            assert t.context == {k: want[k] for k in type(t).yaml_context_keys}, (tag, type(t).__name__, t.context)
    assert chain.seed == want_seed, (tag, chain.seed, want_seed)
    assert chain.prelude_timescale == max(preludes), (tag, chain.prelude_timescale, preludes)
    if nfillers <= 1:
        assert PipelineContext(chain).has_global('V') == (nfillers == 1), tag
    else:
        _expect_raise(RuntimeError, PipelineContext, chain, match="'V'")     # both create it

    back = chain_yaml_file_dict(chain)
    assert back == (dict(d, seed=want_seed) if override else d), f'{tag}: wrote back\n{back}\nnot\n{d}'
    assert list(back) == ['class_name', 'nt_unpadded', 'nt_postpadding'] + (['seed'] if random else []) + ['transforms']

    if nfillers > 0:
        # The filler needs dt_sample and a seed, from the file or the argument.
        _expect_raise(ValueError, read, dt_sample=None, match='dt_sample=')
        no_seed = {k: v for (k, v) in d.items() if k != 'seed'}
        _expect_raise(ValueError, chain_from_yaml_file_dict, no_seed, _B, _F, _C, classes=SPY_CLASSES,
                      dt_sample=dt, match="root key 'seed'")
    if not random:
        # A seed with nothing to use it would be lost on writing back: refused from either place.
        _expect_raise(ValueError, read, dt_sample=dt, seed=seed, match='the seed= argument')
        _expect_raise(ValueError, chain_from_yaml_file_dict, dict(d, seed=seed), _B, _F, _C, classes=SPY_CLASSES,
                      dt_sample=dt, match="the file's root key 'seed'")


def _check_refusals(cp):
    """The constructor's, launch()'s and the reader's refusals, on fixed small cases."""

    g = (2, 64, 32, 256, 64)                     # (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
    ok = (CHIME_DT_SAMPLE, 200.0, 400.0, 400.0)

    # The constructor.
    _expect_raise(RuntimeError, BonsaiMaskFiller, 1, 64, 32, 96, 0, *ok, 0, match='multiple of 128')
    for (i, bad) in ((0, 0.0), (0, float('nan')), (1, -1.0), (2, 0.0), (2, float('inf')), (3, -1.0)):
        args = list(ok)
        args[i] = bad
        _expect_raise(RuntimeError, BonsaiMaskFiller, *g, *args, 0, match='BonsaiMaskFiller')
    _expect_raise(RuntimeError, BonsaiMaskFiller, *g, CHIME_DT_SAMPLE, 0.1, 400.0, 400.0, 0, match='var_weight')
    for bad in (-1, 2**64, 1.5, True, None):
        _expect_raise(ValueError, BonsaiMaskFiller, *g, *ok, bad, match='seed')
    f = BonsaiMaskFiller(*g, *ok, 2**64 - 1)
    assert (f.seed, f.prelude_timescale) == (2**64 - 1, 400.0)
    assert BonsaiMaskFiller(*g, CHIME_DT_SAMPLE, 200.0, 400.0, 0.0, np.int64(7)).seed == 7

    # launch(): the filler's rules on the beam ids and t0.
    (B, F, C, U, P) = g
    intensity = cp.zeros((B, F, U + P), dtype=cp.float32)
    rfi_mask = cp.zeros((B, C, (U + P) // 32), dtype=cp.uint32)
    ctx = make_context(f)

    def launch(beam_ids, t0):
        def g():
            (ctx.beam_ids, ctx.t0) = (beam_ids, t0)
            f.launch(intensity, rfi_mask, ctx)
        return g

    _expect_raise(RuntimeError, launch([], 0), match='expected known')
    _expect_raise(RuntimeError, launch([0, 1], -1), match='expected known')
    _expect_raise(RuntimeError, launch([0, 1], 64), match='multiple of 128')
    launch([2**32 - 2, 2**32 - 1], 128)()

    # The reader. A seed in the filler's element or in a nested container (root keys only), and
    # seeds that are not integers in [0, 2**64).
    filler = {'class_name': 'BonsaiMaskFiller', 'variance_timescale': 200.0, 'reweighting_timescale': 400.0,
              'prelude_timescale': 400.0}
    root = {'class_name': 'Pipeline', 'nt_unpadded': 256, 'seed': 3}
    read = lambda d, **kw: chain_from_yaml_file_dict(d, B, F, C, dt_sample=CHIME_DT_SAMPLE, **kw)
    assert read(dict(root, transforms=[filler])).seed == 3
    _expect_raise(ValueError, read, dict(root, transforms=[dict(filler, seed=3)]), match='belong at the root')
    nested = {'class_name': 'Pipeline', 'seed': 3, 'transforms': [filler]}
    _expect_raise(ValueError, read, dict(root, transforms=[nested]), match='belong at the root')
    for bad in (-1, 2**64, 1.5, True, '3'):
        _expect_raise(ValueError, read, dict(root, seed=bad, transforms=[filler]), match="root key 'seed'")
        if not isinstance(bad, str):
            _expect_raise(ValueError, read, dict(root, transforms=[filler]), seed=bad, match='seed= argument')
    _expect_raise(RuntimeError, read, dict(root, transforms=[dict(filler, prelude_timescale=-1.0)]),
                  match='prelude_timescale')

    # A filler three containers deep (Pipeline > Pipeline > Pipeline > filler) gets the reader's
    # dt_sample and the root seed.
    deep = {'class_name': 'Pipeline', 'transforms': [{'class_name': 'Pipeline', 'transforms': [filler]}]}
    c = read(dict(root, transforms=[deep]))
    f3 = c.transforms[0].transforms[0].transforms[0]
    assert isinstance(f3, BonsaiMaskFiller) and (f3.dt_sample, f3.seed, c.seed) == (CHIME_DT_SAMPLE, 3, 3), f3

    # Two fillers with different seeds can run in one chain, but it has no single seed to write.
    two = Pipeline([BonsaiMaskFiller(*g, *ok, 1), BonsaiMaskFiller(*g, *ok, 2)])
    _expect_raise(ValueError, lambda: two.seed, match='different seeds')

    # The file methods: read_yaml_file() takes the context, and checks the root class.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'chain.yml')
        Pipeline([BonsaiMaskFiller(*g, *ok, 5)]).write_yaml_file(path)
        assert read_yaml(path)['seed'] == 5
        c = Pipeline.read_yaml_file(path, nbeams=B, nfreq=F, nfreq_rfi=C, dt_sample=CHIME_DT_SAMPLE)
        assert (c.seed, c.nt_postpadding, c.transforms[0].dt_sample) == (5, P, CHIME_DT_SAMPLE)
        c = Pipeline.read_yaml_file(path, nbeams=B, nfreq=F, nfreq_rfi=C, dt_sample=CHIME_DT_SAMPLE, seed=6)
        assert c.seed == 6
        _expect_raise(ValueError, Pipeline.read_yaml_file, path, nbeams=B, nfreq=F, nfreq_rfi=C, match='dt_sample=')
        _expect_raise(ValueError, RfiMaskPipeline.read_yaml_file, path, nbeams=B, nfreq=F, nfreq_rfi=C,
                      dt_sample=CHIME_DT_SAMPLE, match='class_name')


def test_bonsai_mask_filler(iteration=0, rng=None, verbose=False):
    import cupy as cp

    rng = _default_rng(rng)

    if iteration == 0:
        _check_refusals(cp)
        (n, nexact) = _check_rates(rng, ndraws=200)
        atomic_print(f'    test_bonsai_mask_filler: var_weight and w_clamp, BonsaiMaskFiller against'
                     f' from_timescales(): {nexact} of {n} draws identical in double (diagnostic;'
                     f' the test allows 4 ulps)')
    else:
        _check_rates(rng)

    _check_against_kernel(cp, rng)
    _check_reader_context(rng)
