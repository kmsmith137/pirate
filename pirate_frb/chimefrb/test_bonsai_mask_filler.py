"""Randomized unit tests for BonsaiMaskFiller, and for the parameters that the yaml reader gives to the transforms of a chain.

BonsaiMaskFiller is the mask filler as a transform. It needs an optional member of PipelineTransformParams, the seed.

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

The parameters (_check_params_from_reader()): a random chain in yaml form, with containers (Pipeline,
RfiMaskPipeline, and a container written outside the package) nested up to two deep, and leaves
(BonsaiMaskFiller, and one that does nothing).
Every leaf must get the reader's PipelineTransformParams, at any depth, except that nfreq is the number of mask channels inside an
RfiMaskPipeline; the chain's prelude_timescale must be the largest of its elements'; and the chain's yaml form must
be the one that it was read from. Then the refusals: a filler with no
seed, and a seed key in a container or in the filler's element.
"""

import os
import tempfile

import numpy as np

from . import (BonsaiMaskFiller, BonsaiMaskFillingKernel, PipelineContainerBase, PythonTransform, Pipeline,
               PipelineContext)
from ..utils import atomic_print
from .test_bonsai_mask_filling_kernel import random_intensity, random_state, random_stream
from .test_pipeline import _ToyContainer, _expect_raise
from .testutils import (assert_same_bits, default_rng as _default_rng, fill_masked_samples, make_context,
                        random_good_samples, random_nt_postpadding, make_params, make_plan)
from .utils import pack_rfi_mask, transform_from_yaml_dict


# CHIME's time sample, as the drivers give it (DedispersionConfig.time_sample_ms * 1e-3).
CHIME_DT_SAMPLE = 0.98304 * 1e-3


# -------------------------------------------------------------------------------------------------
#
# The filler against BonsaiMaskFillingKernel run by hand


def random_timescales(rng):
    """Random (dt_sample, variance_timescale, reweighting_timescale), in seconds.

    The kernel's rates are spread over their useful range: var_weight log-uniform in [1e-3, 0.19]
    and w_clamp in [1e-6, 1]."""
    dt = float(10.0 ** rng.uniform(-4.0, -2.5))
    var_weight = float(np.exp(rng.uniform(np.log(1.0e-3), np.log(0.19))))
    w_clamp = float(np.exp(rng.uniform(np.log(1.0e-6), np.log(1.0))))
    tv = dt * (32.0 / var_weight) ** 1.5
    tr = 32.0 * dt / w_clamp
    return (dt, tv, tr)


def random_filler_case(rng):
    """The random geometry and stream of _check_against_kernel(), as a dict.

    The dict has nbeams B, nfreq F, nfreq_coarse C (F/C is 1, 16 or a random 2..15, a third of the time
    each), nt_unpadded U (a multiple of 128), nt_postpadding P (0 half the time, and otherwise a
    multiple of 32, which is a multiple of 128 a quarter of the time), the number of blocks, whether
    the filler is launched inside a Pipeline, and whether its state starts at zero (a new stream) or
    random."""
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
    (dt, tv, tr) = random_timescales(rng)

    filler = BonsaiMaskFiller(make_params(U, P, seed=seed), tv, tr)
    chain = Pipeline([filler]) if case['in_pipeline'] else filler
    ctx = make_context(chain, make_plan(B, F, C, U, dt_sample=dt))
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
        (dt, tv, tr) = random_timescales(rng)
        if rng.uniform() < 0.2:
            (dt, tv, tr) = (CHIME_DT_SAMPLE, 200.0, 400.0)      # the production values
        filler = BonsaiMaskFiller(make_params(128, 0, seed=1), tv, tr)
        PipelineContext(filler, make_plan(1, 32, 32, 128, dt_sample=dt))
        dt = filler.dt_sample                      # can differ in the last bit, since the config has milliseconds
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
# What the yaml reader gives to a transform at any depth: its PipelineTransformParams


class _Plain(PythonTransform):
    """A leaf that does nothing."""
    def launch_checked(self, intensity, rfi_mask, ctx):
        pass
    def to_yaml_dict(self):
        return {'class_name': type(self).__name__}
    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, [])
        return cls(params)


SPY_CLASSES = (_Plain, _ToyContainer)

# The geometry of these chains: an RfiMaskPipeline needs nfreq_coarse a multiple of
# 32 and nfreq a larger multiple of it, and BonsaiMaskFiller a block of a multiple of 128.
(_B, _F, _C, _U) = (1, 64, 32, 128)


def random_layout(rng, depth=0, in_rfi=False):
    """A random list of elements for a container's 'transforms', as yaml dicts.

    The elements are leaves (_Plain, and BonsaiMaskFiller except inside an
    RfiMaskPipeline, where it doesn't belong) and, in the lists at depths 0 and 1 only, containers
    (Pipeline, RfiMaskPipeline, _ToyContainer) holding a list of their own. The filler's
    reweighting_timescale, which is its prelude_timescale, is random."""
    out = []
    for _ in range(int(rng.integers(1, 4))):
        if (depth < 2) and (rng.uniform() < 0.4):
            kind = str(rng.choice(['Pipeline', '_ToyContainer'] + ([] if in_rfi else ['RfiMaskPipeline'])))
            out.append({'class_name': kind,
                        'transforms': random_layout(rng, depth + 1, in_rfi or (kind == 'RfiMaskPipeline'))})
        else:
            leaves = ['_Plain'] * 2 + ([] if in_rfi else ['BonsaiMaskFiller'])
            kind = str(rng.choice(leaves))
            if kind == 'BonsaiMaskFiller':
                out.append({'class_name': kind, 'variance_timescale': 200.0,
                            'reweighting_timescale': float(rng.choice([50.0, 400.0, float(rng.uniform(1, 1000))]))})
            else:
                out.append({'class_name': kind})
    return out


def _leaves(t):
    """The leaves of a built chain, at any depth."""
    if isinstance(t, PipelineContainerBase):
        return [x for e in t.transforms for x in _leaves(e)]
    return [t]


def _dicts(d):
    """The element dicts of a chain's yaml, at any depth."""
    return [d] + [x for e in d.get('transforms', []) for x in _dicts(e)]


def _check_params_from_reader(rng):
    d = {'class_name': 'Pipeline', 'transforms': random_layout(rng)}
    kinds = [e['class_name'] for e in _dicts(d)]
    nfillers = kinds.count('BonsaiMaskFiller')

    dt = float(rng.choice([CHIME_DT_SAMPLE, float(10.0 ** rng.uniform(-4.0, -2.5))]))
    seed = int(rng.integers(1 << 62)) * 4 + int(rng.integers(1, 4))
    (nt_node, nfreq_intervals) = (int(rng.integers(1, 1000)), int(rng.integers(1, 10)))
    params = make_params(_U, 0, seed=seed, nt_node=nt_node, nfreq_intervals=nfreq_intervals)
    plan = make_plan(_B, _F, _C, _U, dt_sample=dt)
    dt = 1.0e-3 * plan.config.time_sample_ms       # can differ in the last bit
    read = lambda p=params: transform_from_yaml_dict(d, p, SPY_CLASSES)
    chain = read()
    tag = f'test_bonsai_mask_filler: params from the reader, layout {kinds}'

    assert chain.to_yaml_dict() == d, tag
    if nfillers <= 1:
        assert PipelineContext(chain, plan).has_global('V') == (nfillers == 1), tag
    else:
        _expect_raise(RuntimeError, PipelineContext, chain, plan, match="'V'")     # both create it

    # Every leaf, at any depth, has these parameters. Inside an RfiMaskPipeline, nfreq is _C.
    preludes = [0.0]
    for t in _leaves(chain):
        p = t.params
        assert (p.seed, p.detrender_nt_node, p.detrender_nfreq_intervals) == (seed, nt_node, nfreq_intervals), (tag, p)
        if isinstance(t, BonsaiMaskFiller):
            assert t.seed == seed, (tag, t.seed)
        if nfillers > 1:
            continue                               # the initialization has failed
        assert (t.nbeams, t.nfreq_coarse, t.nt_unpadded, t.nt_postpadding) == (_B, _C, _U, 0) and (t.nfreq in (_F, _C)), (tag, t)
        assert t.dt_sample == dt, tag
        if isinstance(t, BonsaiMaskFiller):
            assert t.nfreq == _F, tag
            assert t.prelude_timescale == t.reweighting_timescale, tag
            preludes.append(t.prelude_timescale)
    if nfillers <= 1:
        assert chain.prelude_timescale == max(preludes), (tag, chain.prelude_timescale, preludes)

    if nfillers > 0:
        # The filler needs a seed.
        _expect_raise(RuntimeError, read, params.replace(seed=0), match="'seed' is missing")


def _check_refusals(cp):
    """The constructor's, launch()'s and the reader's refusals, on fixed small cases."""

    g = (2, 64, 32, 256, 64)                     # (nbeams, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding)
    ok = (200.0, 400.0)
    P5 = lambda U=256, P=64, seed=5: make_params(U, P, seed=seed)

    # The constructor.
    _expect_raise(RuntimeError, BonsaiMaskFiller, P5(96, 0), *ok, match='multiple of 128')
    for (i, bad) in ((0, -1.0), (1, 0.0), (1, float('inf'))):
        args = list(ok)
        args[i] = bad
        _expect_raise(RuntimeError, BonsaiMaskFiller, P5(), *args, match='BonsaiMaskFiller')
    _expect_raise(RuntimeError, PipelineContext, BonsaiMaskFiller(P5(), 0.1, 400.0), make_plan(*g), match='var_weight')     # depends on dt_sample
    f = BonsaiMaskFiller(P5(seed=2**64 - 1), *ok)
    ctx = make_context(f, make_plan(*g))
    assert (f.seed, f.prelude_timescale) == (2**64 - 1, 400.0)
    for bad in (-1, 2**64, 1.5, None):
        _expect_raise(TypeError, lambda: P5().replace(seed=bad))

    # launch(): the filler's rules on the beam ids and t0.
    (B, F, C, U, P) = g
    intensity = cp.zeros((B, F, U + P), dtype=cp.float32)
    rfi_mask = cp.zeros((B, C, (U + P) // 32), dtype=cp.uint32)

    def launch(beam_ids, t0):
        def g():
            (ctx.beam_ids, ctx.t0) = (beam_ids, t0)
            f.launch(intensity, rfi_mask, ctx)
        return g

    _expect_raise(RuntimeError, launch([], 0), match='expected known')
    _expect_raise(RuntimeError, launch([0, 1], -1), match='expected known')
    _expect_raise(RuntimeError, launch([0, 1], 64), match='multiple of 128')
    launch([2**32 - 2, 2**32 - 1], 128)()

    # The reader. A seed in the filler's element or in a container.
    filler = {'class_name': 'BonsaiMaskFiller', 'variance_timescale': 200.0, 'reweighting_timescale': 400.0}
    read = lambda *transforms: transform_from_yaml_dict({'class_name': 'Pipeline', 'transforms': list(transforms)}, P5())
    assert read(filler).transforms[0].seed == 5
    _expect_raise(ValueError, read, dict(filler, seed=3), match='belong at the root')
    _expect_raise(ValueError, read, {'class_name': 'Pipeline', 'seed': 3, 'transforms': [filler]}, match='belong at the root')
    _expect_raise(ValueError, read, dict(filler, prelude_timescale=400.0), match="delete the line with 'prelude_timescale'")

    # read_yaml_file() takes the params, and doesn't get them from the file.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'chain.yml')
        Pipeline([BonsaiMaskFiller(P5(), *ok)]).write_yaml_file(path)
        c = Pipeline.read_yaml_file(path, P5(seed=6))
        assert (c.params.seed, c.transforms[0].seed, c.nt_postpadding) == (6, 6, P)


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
    _check_params_from_reader(rng)
