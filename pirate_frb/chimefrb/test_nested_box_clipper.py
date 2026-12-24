"""Randomized unit tests for the nested-box clipper, GpuNestedBoxClipper, and its numpy reference.

Dispatched from ``python -m pirate_frb test --cfrb``.

``test_reference_nested_box_clipper()`` checks the two statistical properties that the definition is
built on (see ReferenceNestedBoxClipper): independent noise has significance 0 +- 1 whatever the mask,
and with lags, a narrow pulse has significance 0.

``test_gpu_nested_box_clipper()`` compares GpuNestedBoxClipper with the reference. The two can disagree
on a box whose significance is within rounding of the threshold. So the reference is run twice, with
a slightly lower and a slightly higher threshold, and the GPU's mask must lie between the two results.

``test_insert_transforms()`` checks insert_transforms_file_dict(), the conversion behind ``pirate_frb cfrb
insert_transforms``, which adds GpuNestedBoxClippers to a chain.
"""

import copy

import numpy as np
import yaml

from ..utils import atomic_print
from . import GpuNestedBoxClipper
from .ReferenceNestedBoxClipper import ReferenceNestedBoxClipper, box_significance
from .testutils import (assert_same_bits, default_rng as _default_rng, draw_within_budget, fill_masked_samples,
                        random_good_samples)
from .utils import (CHIME_DT_SAMPLE, chain_from_yaml_file_dict, chain_yaml_file_dict, insert_transforms_file_dict,
                    pack_rfi_mask, unpack_rfi_mask, yaml_string)


def _random_power_of_two(rng, lo, hi):
    """A random power of two in [lo, hi], where lo and hi are powers of two."""
    return 2 ** int(rng.integers(int(np.log2(lo)), int(np.log2(hi)) + 1))


def random_boxes(rng):
    """Random box sizes and lags, (outer, inner, lags), where lags is None half of the time or more."""
    outer = (_random_power_of_two(rng, 2, 64), _random_power_of_two(rng, 2, 1024))
    inner = tuple(_random_power_of_two(rng, 1, n) for n in outer)
    nlag = outer[1] // inner[1]
    lags = None
    if (nlag >= 2) and (rng.uniform() < 0.7):
        l0 = int(rng.integers(1, min(nlag, 5)))
        lags = (l0, int(rng.integers(l0, min(nlag, l0 + 12))))
    return (outer, inner, lags)


# -------------------------------------------------------------------------------------------------


def _check_noise(rng, outer, inner, lags):
    """Independent noise with a random mask. Every box has significance 0 +- 1, exactly, so the mean over
    independent boxes must be close to 0, and the mean square close to 1."""

    (F, T) = (outer[0] * max(1, 128 // outer[0]), outer[1] * max(1, 4096 // outer[1]))
    good = random_good_samples(rng, 1, F, T)
    s = np.where(good, rng.standard_normal((1, F, T)), 0.0)

    # Every second box along each axis: these don't overlap, so they are independent.
    z = box_significance(s, good, outer, inner, lags)[:, ::2, ::2]
    z = z[np.isfinite(z)]
    if len(z) < 100:
        return

    # The worst case for the scatter of these means is one inner box per outer box, where
    # z = (x^2 - 1) / sqrt(2) with x a normal number: then <z^4> = 15.
    tag = f'outer={outer}, inner={inner}, lags={lags}, {len(z)} boxes'
    (m1, m2) = (float(np.mean(z)), float(np.mean(z**2)))
    assert abs(m1) < 7.0 / np.sqrt(len(z)), f'noise: mean significance {m1}, expected 0 ({tag})'
    assert abs(m2 - 1.0) < 7.0 * np.sqrt(14.0 / len(z)), f'noise: mean square significance {m2}, expected 1 ({tag})'


def _check_narrow_pulse(rng, outer, inner, lags):
    """A pulse on a background of zeros, at a random time in each channel. If it is at most
    (l0 - 1) * Ti + 1 samples long, no pair of inner boxes sees it in both boxes, so the significance is
    exactly 0. A pulse that is longer by one sample is seen, if it starts at the end of an inner box."""

    (Fo, To) = outer
    Ti = inner[1]
    good = np.ones((1, Fo, To), dtype=bool)
    width = (lags[0] - 1) * Ti + 1

    s = np.zeros((1, Fo, To))
    for f in range(Fo):
        t = int(rng.integers(0, To - width + 1))
        s[0, f, t:t+width] = rng.uniform(0.5, 2.0)
    if inner[0] == 1:
        assert np.all(box_significance(s, good, outer, inner, lags) == 0.0)

    # In an inner box of several channels, a pulse has to be at the same time in all of them.
    s = np.zeros((1, Fo, To))
    t = int(rng.integers(0, To - width + 1))
    s[0, :, t:t+width] = 1.0
    assert np.all(box_significance(s, good, outer, inner, lags) == 0.0)

    s[:] = 0.0
    t = Ti * int(rng.integers(1, To // Ti - lags[0] + 1)) - 1
    s[0, :, t:t+width+1] = 1.0
    assert np.all(box_significance(s, good, outer, inner, lags) > 0.0)


def test_reference_nested_box_clipper(iteration=0, rng=None, verbose=False):
    """The statistical properties of ReferenceNestedBoxClipper, for one random choice of boxes and lags."""

    rng = _default_rng(rng)
    (outer, inner, lags) = random_boxes(rng)

    _check_noise(rng, outer, inner, lags)
    if lags is not None:
        _check_narrow_pulse(rng, outer, inner, lags)


# -------------------------------------------------------------------------------------------------
#
# The GPU against the reference.


# The boxes of configs/chimefrb/rfi_21_03_07d.yml: outer, inner, lags.
PRODUCTION_BOXES = (((16, 16), (16, 1), None),
                    ((64, 64), (64, 4), None),
                    ((16, 1024), (4, 64), None),
                    ((16, 1024), (4, 4), (3, 12)))


def random_clipper(rng):
    """Random arguments of a GpuNestedBoxClipper, as a dict, and a number of blocks to run it on. The boxes
    are those of the production chain in a third of the cases. All blocks together have at most 2^20
    samples, and 20000 outer boxes (the reference has a python loop over the boxes that it flags)."""

    if rng.uniform() < 0.33:
        (outer, inner, lags) = PRODUCTION_BOXES[int(rng.integers(len(PRODUCTION_BOXES)))]
    else:
        (outer, inner, lags) = random_boxes(rng)

    # The postpadding needs no relation to the box sizes.
    (Fo, To) = outer
    U0 = max(To, 32)
    shapes = [(B, Fo*kf, U0*kt, P) for B in (1, 2, 3) for kf in (1, 2, 3, 5) for kt in (1, 2, 3, 5)
              for P in (0, 32, 96, 256, 1024)]
    nsamples = lambda B, F, U, P: B * F * (U + P)
    cost = lambda s: max(nsamples(*s) / 2**20, nsamples(*s) / (Fo * To / 4) / 20000)
    has_memory = (rng.uniform() < 0.5)
    nblocks = 5 if has_memory else 1
    (B, F, U, P) = draw_within_budget(rng, shapes, cost, 1.0 / nblocks)

    # The time constant is 0.3 to 30 blocks. The fraction is mostly in the range of the running average
    # after a few blocks, so that the memory switches on during the stream, or in a part of the band.
    memory = None
    if has_memory:
        timescale = float(np.exp(rng.uniform(np.log(0.3), np.log(30.0)))) * U * CHIME_DT_SAMPLE
        fraction = float(np.exp(rng.uniform(np.log(1.0e-3), np.log(0.5)))) if (rng.uniform() < 0.9) else 0.0
        memory = (timescale, fraction)

    sigma = float(np.exp(rng.uniform(np.log(0.5), np.log(6.0))))
    args = dict(nbeams=B, nfreq=F, nt_unpadded=U, nt_postpadding=P, outer=outer, inner=inner, sigma=sigma,
                lags=lags, memory=memory, dt_sample=(CHIME_DT_SAMPLE if has_memory else None))
    return (args, nblocks)


def random_gain(rng, B, F):
    """The noise level of each channel, shape (B, F, 1): very different levels, and a few that are zero."""
    gain = np.exp(rng.uniform(np.log(1.0e-2), np.log(1.0e3), size=(B, F, 1)))
    gain[rng.uniform(size=gain.shape) < 0.03] = 0.0
    return gain


def random_block(rng, B, F, T, gain):
    """A random (intensity, good) for one block, of shape (B, F, T): noise with rms 'gain' in each channel,
    shape (B, F, 1); a few rectangles with an offset of 0.1 to 3 times the rms, which is what the clipper
    looks for; a few bright samples; and a random mask, with junk at the masked samples."""

    x = rng.standard_normal((B, F, T))
    for _ in range(int(rng.integers(0, 6))):
        (f0, t0) = (int(rng.integers(0, F)), int(rng.integers(0, T)))
        (f1, t1) = (f0 + int((F + 1) ** rng.uniform()), t0 + int((T + 1) ** rng.uniform()))
        x[int(rng.integers(0, B)), f0:f1, t0:t1] += np.exp(rng.uniform(np.log(0.1), np.log(3.0)))
    if rng.uniform() < 0.5:
        x += 30.0 * (rng.uniform(size=x.shape) < 1.0e-4)

    good = random_good_samples(rng, B, F, T)
    return (fill_masked_samples(rng, (gain * x).astype(np.float32), good), good)


def significance_tolerance(outer, inner, sigma, lags):
    """How far the significance of a box near the threshold can be from the reference's, from float32
    rounding. The significance is a sum over N terms of order one (products of inner boxes, in units of
    their expected rms), divided by about sqrt(N). Relative to each term, the errors are a few times 2^-24."""
    nterms = (outer[0] // inner[0]) * (outer[1] // inner[1]) * (1 if (lags is None) else (lags[1] - lags[0] + 1))
    return 1.0e-6 * (np.sqrt(nterms) + sigma)


def _run_gpu(cp, clipper, intensity, good, pstate):
    """Launch on numpy inputs, with a scratch array full of NaNs. Returns the new mask, as a bool array."""
    gi = cp.asarray(intensity)
    gm = cp.asarray(pack_rfi_mask(good))
    scratch = cp.full(clipper.scratch_nelts, np.nan, dtype=cp.float32)
    clipper.launch(gi, gm, scratch=scratch, pstate=pstate)
    cp.cuda.get_current_stream().synchronize()
    assert_same_bits(cp.asnumpy(gi), intensity, 'GpuNestedBoxClipper modified the intensity')
    return unpack_rfi_mask(cp.asnumpy(gm))


def _check_against_reference(cp, rng, args, nblocks, verbose):
    """One random stream of blocks through the GPU class and the two references: the mask after each block,
    and the running average in pstate."""

    clipper = GpuNestedBoxClipper(**args)
    (B, F, T) = (args['nbeams'], args['nfreq'], clipper.nt_padded)
    half_boxes = (B, F // (args['outer'][0] // 2))
    assert clipper.pstate_nelts == (half_boxes[0] * half_boxes[1] if args['memory'] else 0)

    tol = significance_tolerance(args['outer'], args['inner'], args['sigma'], args['lags'])
    state_tol = 1.0e-6     # float32 rounding of a number in [0,1], after a few updates

    def reference(sign):
        memory = args['memory']
        if memory is not None:
            memory = (memory[0], max(memory[1] + sign*state_tol, 0.0))
        return ReferenceNestedBoxClipper(args['nt_unpadded'], args['outer'], args['inner'], args['sigma'] + sign*tol,
                                         args['lags'], memory, args['dt_sample'])

    # 'lo' has the lower thresholds, so it flags more boxes, and its running average is higher. So it
    # masks more, in every block.
    (ref_lo, ref_hi) = (reference(-1), reference(1))
    (state_lo, state_hi) = (ref_lo.new_state(B, F), ref_hi.new_state(B, F))
    pstate = cp.zeros(clipper.pstate_nelts, dtype=cp.float32) if args['memory'] else None

    gain = random_gain(rng, B, F)
    (ngood, nmasked, nrounding) = (0, 0, 0)
    for k in range(nblocks):
        (intensity, good) = random_block(rng, B, F, T, gain)
        got = _run_gpu(cp, clipper, intensity, good, pstate)
        (good_lo, state_lo) = ref_lo.apply(intensity, good, state_lo)
        (good_hi, state_hi) = ref_hi.apply(intensity, good, state_hi)

        nbad = int((good_lo & ~got).sum() + (got & ~good_hi).sum())
        assert nbad == 0, f'block {k}: {nbad} of {got.size} samples are masked by one of the GPU and the reference only ({args})'
        if args['memory'] is not None:
            m = cp.asnumpy(pstate).reshape(half_boxes)
            assert np.all((m <= state_lo + state_tol) & (m >= state_hi - state_tol)), f'block {k}: wrong running average ({args})'

        ngood += int(good.sum())
        nmasked += int((good & ~got).sum())
        nrounding += int((good_lo != good_hi).sum())

    if verbose:
        atomic_print(f'    test_gpu_nested_box_clipper: {args}, {nblocks} block(s): masked {nmasked} of {ngood} good samples,'
                     f' {nrounding} within rounding of a threshold: ok')


def _check_yaml(args):
    """The yaml round trip, through text."""
    (B, F, U, P) = (args[k] for k in ('nbeams', 'nfreq', 'nt_unpadded', 'nt_postpadding'))
    c = GpuNestedBoxClipper(**args)
    d = yaml.safe_load(yaml.safe_dump(c.to_yaml_dict()))
    assert d == c.to_yaml_dict()
    c2 = GpuNestedBoxClipper.from_yaml_dict(d, B, F, F, U, P, dt_sample=args['dt_sample'])
    for (k, v) in args.items():
        v = tuple(v) if isinstance(v, (tuple, list)) else v
        w = getattr(c2, k)
        w = tuple(w) if isinstance(w, (tuple, list)) else w
        assert w == v, f'yaml round trip: {k} is {w!r}, expected {v!r}'
    assert (c2.nfreq_rfi, c2.scratch_nelts, c2.pstate_nelts) == (F, c.scratch_nelts, c.pstate_nelts)


def _check_refusals():
    """Arguments that the constructor and from_yaml_dict() must refuse, with a message that names the
    argument."""
    from .test_pipeline import _expect_raise

    ok = dict(nbeams=1, nfreq=64, nt_unpadded=128, nt_postpadding=32, outer=(16, 32), inner=(4, 8), sigma=4.0, lags=None,
              memory=None, dt_sample=CHIME_DT_SAMPLE)
    GpuNestedBoxClipper(**ok)

    for (k, bad, match) in [('outer', (12, 32), 'outer'), ('outer', (1, 32), 'outer'), ('outer', (16, 1), 'outer'),
                            ('outer', (0, 32), 'outer'), ('outer', (-16, 32), 'outer'),
                            ('inner', (3, 8), 'inner'), ('inner', (32, 8), 'inner'), ('inner', (4, 64), 'inner'),
                            ('inner', (0, 8), 'inner'), ('nfreq', 72, 'nfreq'), ('nt_unpadded', 48, 'nt_unpadded'),
                            ('nt_postpadding', 16, 'nt_postpadding'),
                            ('sigma', 0.0, 'sigma'), ('sigma', float('nan'), 'sigma'),
                            ('lags', (0, 2), 'lags'), ('lags', (2, 1), 'lags'), ('lags', (1, 4), 'lags'),
                            ('memory', (0.0, 0.1), 'memory'), ('memory', (float('inf'), 0.1), 'memory'),
                            ('memory', (60.0, -0.1), 'memory'), ('memory', (60.0, 1.0), 'memory'),
                            ('dt_sample', 0.0, 'dt_sample')]:
        _expect_raise(RuntimeError, lambda: GpuNestedBoxClipper(**{**ok, k: bad}), match=match)

    # 160 samples are allowed, but not for outer boxes of 64.
    _expect_raise(RuntimeError, lambda: GpuNestedBoxClipper(**{**ok, 'nt_unpadded': 160, 'outer': (16, 64)}), match='nt_unpadded')

    # The largest allowed lag, and a memory without dt_sample.
    GpuNestedBoxClipper(**{**ok, 'lags': (3, 3)})
    _expect_raise(RuntimeError, lambda: GpuNestedBoxClipper(**{**ok, 'memory': (60.0, 0.1), 'dt_sample': None}), match='dt_sample')

    # Wrong types are refused by pybind11: three numbers, floats, and a missing argument.
    for (k, bad) in [('outer', (16, 32, 1)), ('inner', (4.0, 8.5)), ('outer', None)]:
        _expect_raise(TypeError, lambda: GpuNestedBoxClipper(**{**ok, k: bad}))
    _expect_raise(TypeError, lambda: GpuNestedBoxClipper(**{k: v for (k, v) in ok.items() if k != 'lags'}))

    d = GpuNestedBoxClipper(**ok).to_yaml_dict()
    make = lambda d, F=64, C=64: (lambda: GpuNestedBoxClipper.from_yaml_dict(d, 1, F, C, 128, 32))
    make(d)()
    _expect_raise(ValueError, make({**d, 'memory': [60.0, 0.1]}), match='dt_sample')
    _expect_raise(ValueError, make(d, C=32), match='nfreq_rfi')
    _expect_raise(ValueError, make({k: v for (k, v) in d.items() if k != 'memory'}), match='memory')
    _expect_raise(ValueError, make({**d, 'overlap': 2}), match='overlap')


def test_gpu_nested_box_clipper(iteration=0, rng=None, verbose=False):
    """GpuNestedBoxClipper against ReferenceNestedBoxClipper, for a few random choices of the arguments, and
    its yaml form; on iteration 0, also the arguments that it must refuse."""

    try:
        import cupy as cp
    except ImportError:
        if verbose:
            atomic_print('    test_gpu_nested_box_clipper: cupy not available, skipped')
        return

    rng = _default_rng(rng)

    for _ in range(3):
        (args, nblocks) = random_clipper(rng)
        _check_against_reference(cp, rng, args, nblocks, verbose)
    _check_yaml(args)

    if iteration == 0:
        _check_refusals()


# -------------------------------------------------------------------------------------------------
#
# insert_transforms_file_dict() (pirate_frb cfrb insert_transforms).


def test_insert_transforms(iteration=0, rng=None):
    """insert_transforms_file_dict() on a random chain: the expected dict (and the arguments untouched), or
    ValueError if the chain doesn't have exactly one element to insert before. The result builds, through yaml
    text, and writes back the same dict."""

    from .test_pipeline import _expect_raise

    rng = _default_rng(rng)
    (B, C, U, P) = (int(rng.integers(1, 3)), 64, 64, 32 * int(rng.integers(0, 3)))
    F = C     # channels of the intensity; C is the channels of the mask

    def box():
        memory = [float(rng.uniform(10, 100)), float(rng.uniform(0, 0.1))] if (rng.uniform() < 0.5) else None
        return {'class_name': 'GpuNestedBoxClipper', 'outer': [16, 32], 'inner': [int(rng.choice([1, 4, 16])), 4],
                'sigma': float(rng.uniform(3, 6)), 'lags': [1, 5] if (rng.uniform() < 0.5) else None, 'memory': memory}

    other = {'class_name': 'GpuBadChannelMask', 'freq_range': [400.0, 800.0], 'mask_ranges': [[500.0, 510.0]]}
    others = lambda: int(rng.integers(0, 3)) * [other]
    target = {'class_name': 'RfiMaskExtractor'}
    new = [box() for _ in range(int(rng.integers(1, 4)))]

    # The element is at the root, or in a nested pipeline.
    ntargets = int(rng.choice([0, 1, 1, 1, 1, 2]))
    (head, tail) = (others(), others())
    (seq_in, seq_out) = (head + ntargets*[target] + tail, head + new + [target] + tail)
    if rng.uniform() < 0.5:
        F = 2*C
        (before, after) = (others(), others())
        (seq_in, seq_out) = (before + [{'class_name': 'RfiMaskPipeline', 'transforms': s}] + after for s in (seq_in, seq_out))

    root = {'class_name': 'Pipeline', 'nt_unpadded': U, 'nt_postpadding': P}
    d_in = copy.deepcopy({**root, 'transforms': seq_in})
    (saved, saved_new) = (copy.deepcopy(d_in), copy.deepcopy(new))
    if ntargets != 1:
        _expect_raise(ValueError, insert_transforms_file_dict, d_in, 'RfiMaskExtractor', new, match=f'found {ntargets}')
        return

    d_out = insert_transforms_file_dict(d_in, 'RfiMaskExtractor', new)
    assert (d_in, new) == (saved, saved_new), 'insert_transforms_file_dict modified its arguments'
    assert d_out == {**root, 'transforms': seq_out}

    # The yaml writer puts each box on a line of its own.
    text = yaml_string(d_out, width=200)
    assert text.count('{class_name: GpuNestedBoxClipper, outer: [16, 32], inner: [') == len(new), text
    chain = chain_from_yaml_file_dict(yaml.safe_load(text), B, F, C, dt_sample=CHIME_DT_SAMPLE)
    assert chain_yaml_file_dict(chain) == d_out

    for bad in ([], [{'outer': [16, 32]}], ['GpuNestedBoxClipper']):
        _expect_raise(ValueError, insert_transforms_file_dict, d_in, 'RfiMaskExtractor', bad, match='insert')
