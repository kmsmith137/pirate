"""Helpers shared by the randomized tests of pirate_frb.vibe_coded and pirate_frb.chimefrb ('pirate_frb test --vibe --cfrb').

Also used by 'pirate_frb dev coverage'. The helpers for tests of any transform are in pirate_frb/tests/pipeline_testutils.py."""

import collections

import numpy as np

from ..pipeline import PythonTransform
from ..pipeline.utils import register_transform
from ..tests.pipeline_testutils import make_params, make_plan


def make_transform(cls, geometry, **kwargs):
    """Returns (transform, plan), for :func:`make_context`.

    The transform is ``cls(make_params(...), ...)``, and each keyword argument goes to the function that has it: make_params(), make_plan()
    or the constructor."""
    pop = lambda keys: {k: kwargs.pop(k) for k in keys if k in kwargs}
    plan_args = pop(('config', 'dt_sample', 'freq_range'))
    params = make_params(*geometry[3:], **pop(('nt_node', 'nfreq_intervals', 'seed')))
    return (cls(params, **kwargs), make_plan(*geometry, **plan_args))


def draw_within_budget(rng, candidates, cost, budget):
    """Draw one of 'candidates' uniformly, among those whose 'cost' fits in 'budget'.

    Several shape draws here have a cost that is a PRODUCT of things drawn separately: the
    spline detrender costs nfreq*M*T, with nfreq from random_config() and (M, T) from
    random_geometry(). Drawing the factors independently lets a rare expensive corner run
    away with the whole suite's runtime, which is what notes/unit_tests.md item 4 means by
    bounding a machine-independent proxy for running time.

    The candidate shapes are ENUMERATED and filtered rather than drawn and retried: the set
    is small, a filter cannot loop, and a budget that excludes everything still yields the
    CHEAPEST candidate instead of raising. That last part is what keeps the degenerate
    shapes -- one beam, the shortest chunk -- reachable at every size, and those are the
    ones that break loop bounds.

    'cost' is called on each candidate and compared against 'budget', both in whatever
    units the caller finds natural.
    """
    affordable = [c for c in candidates if cost(c) <= budget]
    if not affordable:
        return min(candidates, key=cost)
    return affordable[int(rng.integers(len(affordable)))]


WiDraw = collections.namedtuple('WiDraw', 'intensity weights offset scale')


def random_wi_pair(rng, shape, offset_max=1.0e3, scale_range=(0.5, 20.0)):
    """The (intensity, weights) pair that the three statistic-bearing tests start from.

    Returns float64 arrays of 'shape', plus the two scalars the draw used.

    The intensity is Gaussian about a large random OFFSET, and the offset is the point.
    The variance-validity cutoff these transforms apply is proportional to the mean, so it
    is inert when the mean sits near zero; and a large mean is also what makes the
    single-pass variance cancel, which is the whole reason `two_pass` exists.

    The weights are a Bernoulli mask times a scale, with the mask probability drawn as
    clip(uniform(-0.1, 1.1), 0, 1) -- the idiom of notes/unit_tests.md item 6 -- so that a
    few percent of draws come out all-masked and a few percent all-unmasked.

    'offset' and 'scale' are returned because the callers need them: outlier amplitudes are
    multiples of the scale, and plant_degenerate_rows() plants rows AT the offset.
    """
    if len(scale_range) != 2 or not (0 < scale_range[0] <= scale_range[1]):
        raise ValueError(f'random_wi_pair: bad scale_range {scale_range!r}')

    offset = rng.uniform(-offset_max, offset_max)
    scale = rng.uniform(*scale_range)
    intensity = rng.normal(offset, scale, size=shape)

    p = np.clip(rng.uniform(-0.1, 1.1), 0.0, 1.0)
    weights = (rng.uniform(size=shape) < p) * rng.uniform(0.5, 1.5, size=shape)

    return WiDraw(intensity, weights, offset, scale)


def plant_degenerate_rows(rng, draw, nrows, sel, rate=0.05):
    """Plant the three kinds of degenerate row into 'draw', in place.

    Each kind is planted with probability 'rate' per row.

    THESE THREE AND NO OTHERS, because they are the three ways a weighted variance comes
    out INVALID, and a transform that rejects a row's variance masks every sample in that
    row -- a decision with a blast radius no tolerance can absorb, so a test that never
    reaches it is not testing the branch that matters most:

      constant                    the variance is exactly zero
      no weight at all            there is no variance to compute
      near-constant, large mean   the eps_2*mean cutoff is the operative one

    'sel' maps a row index to a numpy index tuple, because the callers mean different
    things by "row": a row of an (R, L) array, a whole channel of one beam, or a block of
    Df channels. A caller working beam by beam passes a selector closing over the beam.
    """
    for r in np.flatnonzero(rng.uniform(size=nrows) < rate):
        draw.intensity[sel(r)] = draw.offset
    for r in np.flatnonzero(rng.uniform(size=nrows) < rate):
        draw.weights[sel(r)] = 0.0
    for r in np.flatnonzero(rng.uniform(size=nrows) < rate):
        block = draw.intensity[sel(r)]
        draw.intensity[sel(r)] = draw.offset * (1.0 + 1.0e-6 * rng.normal(size=block.shape))


def random_seed_beam_time(rng):
    """Draw (seed, beam_id, t0), with t0 a multiple of 128.

    Every word of the Philox counter and key is nonzero an order-one fraction of the time:
    the seed has 64 bits, and half of the draws of t0 are above 2^34, where the 64-bit time
    count overflows its low word.
    """
    seed = int(rng.integers(1 << 32)) + (int(rng.integers(1 << 32)) << 32)
    beam_id = int(rng.integers(1 << 32)) if (rng.uniform() < 0.3) else int(rng.integers(2000))
    t0 = 128 * int(rng.integers(1 << 40 if (rng.uniform() < 0.5) else 1 << 24))
    return (seed, beam_id, t0)


def weight_arrays(plan):
    """The globals ``snrmap_weights_{i}`` that a ChimeDedisperser reads, for a :class:`ToyGlobalSource`."""
    shapes = [t.wt_shape(1)[1:] for t in plan.trees]
    return {f'snrmap_weights_{i}': (shape, 'float32') for (i, shape) in enumerate(shapes)}


@register_transform
class ToyClockTransform(PythonTransform):
    """A deterministic transform whose output depends on the chunk's beam ids and ``t0``, for tests.

    See :class:`~pirate_frb.pipeline.PipelineContext` for the two. It is for the tests that check that the right ones reach a
    chain: the drivers' (test_chime_pipeline_runner.py, test_chime_offline_dedisperser.py, both in chimefrb). It is
    not an RFI algorithm.

    A launch adds c(beam_ids[b], t0 + t) to the intensity of beam b at time t (counted from the
    start of the chunk, postpadding included), in every channel, masked samples included, where
    t0 + t is the sample's absolute index and

        c(beam, s) = ((s % 8191) * 37 + (beam % 8191) * 101) % 8191 / 8192,

    a number in [0, 1), exact in float32. It depends only on the absolute indices, so a
    chunk's postpadding gets the values that the next chunk's first samples get. Since 8191 is
    prime, any shift of t0 by less than 8191 samples (a neighbouring chunk's t0, say) changes
    every sample. The mask is not touched, and there is no state.
    """

    PERIOD = 8191

    def __init__(self, params):
        super().__init__(params)

    def clock(self, beam_ids, t0):
        """The cupy float32 array (nbeams, nt_padded) that a launch adds to every channel.

        The launch is one with these ``beam_ids`` and ``t0`` (see the class docstring)."""
        import cupy as cp

        n = self.PERIOD
        s = (t0 % n + cp.arange(self.nt_padded, dtype=cp.int64)) % n
        b = cp.asarray(beam_ids, dtype=cp.int64) % n
        return ((s[None, :] * 37 + b[:, None] * 101) % n).astype(cp.float32) * cp.float32(1.0 / 8192)

    def launch_inner(self, ctx):
        intensity = ctx.intensity
        intensity += self.clock(ctx.beam_ids, ctx.t0)[:, None, :]

    def to_yaml_dict(self):
        return {'class_name': 'ToyClockTransform'}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, [])
        return cls(params)
