"""Helpers shared by the randomized tests of pirate_frb.chimefrb. Most helpers are in pirate_frb/vibe_coded/testutils.py."""

import numpy as np

from ..vibe_coded import PythonTransform
from ..vibe_coded.testutils import make_context, random_good_samples, run_batch
from ..vibe_coded.utils import pack_rfi_mask, register_transform, unpack_rfi_mask
from .ChimeTreeAdapter import ChimeTreeAdapter


# The families random_weight_base() knows. A caller that lets a user name a "kind" which
# may be either a family or a structural pattern (a run, a gap) should test membership here
# before passing it on as a base.
BASE_KINDS = ('ones', 'binary', 'counts', 'continuous')


def random_weight_base(rng, n, kind):
    """One length-n float64 weight vector of the named family.

    This is before any structural mutation (a dead run, a gap) that the caller cuts into it.

    The families the two detrender tests draw from, and what makes each in the real chain:

      ones         every weight 1
      binary       Bernoulli {0,1} at a per-vector rate p in [0.3, 1] -- a clipper's mask
      counts       integers 0..16, Binomial(16, p) -- 16x-downsampled clipper output
      continuous   uniform in [0, 2] -- nothing in the pipeline makes these, but the
                   references accept them, and they are what pins the WEIGHTED fit down

    'p' is drawn only for the families that use it.
    """
    if kind == 'ones':
        return np.ones(n)
    p = rng.uniform(0.3, 1.0)
    if kind == 'binary':
        return (rng.uniform(size=n) < p).astype(np.float64)
    if kind == 'counts':
        return rng.binomial(16, p, size=n).astype(np.float64)
    if kind == 'continuous':
        return rng.uniform(0.0, 2.0, size=n)
    raise ValueError(f'random_weight_base: unknown kind {kind!r}')


def random_good(rng, good):
    """A random RFI mask for a test of one transform, as a bool array (True = good data).

    It is made from 'good', the mask that the transform's own generator drew (same shape).

    One third of the time 'good' is used as it is, since it has the transform's special cases
    (for example, a beam with only one good row). One third of the time the mask is a draw of
    random_good_samples() instead, and one third of the time a sample is good in both.
    """
    u = rng.uniform()
    if u < 1/3:
        return good.copy()
    other = random_good_samples(rng, *good.shape)
    return other if (u < 2/3) else (good & other)


class TransformRunner:
    """Launches one transform on numpy arrays. It constructs and allocates a context for the transform ``t``, ``run.ctx``::

        run = TransformRunner(t, plan)
        (intensity_out, good_out) = run(intensity, good)

    ``good`` is the RFI mask as a bool array (True = good data) of shape (nbeams, nfreq_coarse, nt_padded), and so is ``good_out``.
    It can be called many times, and each call is the next chunk. So this is for transforms without a state, for which
    the calls are independent."""

    def __init__(self, t, plan):
        (self.t, self.ctx, self.nchunks) = (t, make_context(t, plan), 0)

    def __call__(self, intensity, good):
        with run_batch(self.ctx, intensity, pack_rfi_mask(good), ichunk=self.nchunks) as b:
            self.t.launch(self.ctx)
        self.nchunks += 1
        return (b.intensity.get(), unpack_rfi_mask(b.rfi_mask.get()))


@register_transform
class ToySnrmapWeights(PythonTransform):
    """Takes the place of BonsaiSnrmapWeights in a test.

    It creates the globals ``snrmap_weights_{i}`` with random values, and if 'trigger_mask' is True,
    also ``trigger_mask_{i}`` with random bits. They depend only on 'toy_seed' and on the chunk's
    index (:meth:`values`)."""

    def __init__(self, params, toy_seed, trigger_mask):
        super().__init__(params)
        self.uses_dedispersion_weights = True
        (self.toy_seed, self.trigger_mask) = (int(toy_seed), bool(trigger_mask))

    def to_yaml_dict(self):
        return {'class_name': type(self).__name__, 'toy_seed': self.toy_seed, 'trigger_mask': self.trigger_mask}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['toy_seed', 'trigger_mask'])
        return cls(params, d['toy_seed'], d['trigger_mask'])

    def values(self, ichunk):
        """The arrays of one chunk, (weights, masks): two lists with one numpy array per tree."""
        rng = np.random.default_rng([self.toy_seed, ichunk])
        weights = [rng.uniform(0.0, 2.0, size=shape).astype(np.float32) for shape in self.wt_shapes]
        masks = [rng.integers(0, 2, size=(1, n), dtype=np.uint8) for n in self.ndm_out]
        return (weights, masks)

    def initialize_checked(self, ctx):
        adapter = ChimeTreeAdapter(self.dedispersion_plan.config)
        (self.wt_shapes, self.ndm_out) = (adapter.wt_shapes, adapter.ndm_out)
        ntrees = len(self.wt_shapes)
        self.pa_weights = [self.create_array(ctx, f'snrmap_weights_{i}', self.wt_shapes[i][1:], 'float32', is_global=True, persistent=False)
                           for i in range(ntrees)]
        self.pa_masks = [self.create_array(ctx, f'trigger_mask_{i}', (self.ndm_out[i],), 'uint8', is_global=True, persistent=False)
                         for i in range(ntrees if self.trigger_mask else 0)]

    def launch_checked(self, ctx):
        import cupy as cp
        (weights, masks) = self.values(ctx.ichunk)
        for (pa, a) in zip(self.pa_weights + self.pa_masks, weights + masks):
            ctx[pa][...] = cp.asarray(a)


@register_transform
class ToyFitCounters(PythonTransform):
    """Has the counters of a transform with a joint spline fit (:class:`~pirate_frb.vibe_coded.JointFitTransform`), and increases them by random numbers.

    There are 'nfits' fits, and if 'floor' is True, also a count of floored channels. The numbers depend only on 'toy_seed' and the chunk (:meth:`values`).
    Does nothing else."""

    def __init__(self, params, toy_seed, nfits, floor):
        super().__init__(params)
        (self.toy_seed, self.nfits, self.floor) = (int(toy_seed), int(nfits), bool(floor))

    def values(self, ichunk):
        """What one chunk adds to the counts of failed and flagged fits, two numpy arrays of length nfits, and of floored channels, an int."""
        rng = np.random.default_rng([self.toy_seed, ichunk])
        return (*rng.integers(0, 2, size=(2, self.nfits)), int(rng.integers(0, 100)))

    def initialize_checked(self, ctx):
        create = lambda name, shape: self.create_array(ctx, name, shape, 'int64', is_global=False, persistent=True)
        (self.pa_failed_counts, self.pa_flag_counts) = (create('failed_counts', (self.nfits,)), create('flag_counts', (self.nfits,)))
        if self.floor:
            self.pa_floored_counts = create('floored_counts', ())

    def launch_checked(self, ctx):
        import cupy as cp
        (failed, flagged, floored) = self.values(ctx.ichunk)
        ctx[self.pa_failed_counts][...] += cp.asarray(failed)
        ctx[self.pa_flag_counts][...] += cp.asarray(flagged)
        if self.floor:
            ctx[self.pa_floored_counts][...] += floored

    def to_yaml_dict(self):
        return {'class_name': 'ToyFitCounters', 'toy_seed': self.toy_seed, 'nfits': self.nfits, 'floor': self.floor}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['toy_seed', 'nfits', 'floor'])
        return cls(params, d['toy_seed'], d['nfits'], d['floor'])


@register_transform
class ToyCautiousWeights(ToySnrmapWeights):
    """Takes the place of a CautiousDetrender and a CautiousSnrmapWeights in a test.

    It creates what these two give to the run directory: the global ``N_out``, and :meth:`group_sums`.
    The values are random (:meth:`noise`), and have nothing to do with the weights. Many of the weights
    are 0, for a part of the chunk or for all of it. In the chunk ``nan_chunk``
    (an attribute for tests, None by default), one weight is NaN."""

    nan_chunk = None

    def values(self, ichunk):
        (weights, masks) = super().values(ichunk)
        rng = np.random.default_rng([self.toy_seed, ichunk, 1])
        out = []
        for w in weights:
            (_, ndm_wt, _, N, P) = w.shape
            out.append((w * (rng.uniform(size=w.shape) < 0.8) * (rng.uniform(size=(1, ndm_wt, 1, N, P)) < 0.7)).astype(np.float32))
        if ichunk == self.nan_chunk:
            out[-1][0, 0, 0, 0, 0] = np.nan
        return (out, masks)

    def noise(self, ichunk):
        """(N_out, group_sums) of one chunk, as numpy arrays: N_out has shape (1, nfreq, nt_padded/32)."""
        rng = np.random.default_rng([self.toy_seed, ichunk, 2])
        return (rng.uniform(0.0, 5.0, size=(1, self.nfreq, self.nt_padded // 32)).astype(np.float32),
                rng.uniform(size=(2 + self.toy_seed % 2, 256, self.nt_unpadded // 512)).astype(np.float32))

    def initialize_checked(self, ctx):
        super().initialize_checked(ctx)
        self.pa_N_out = self.create_array(ctx, 'N_out', (self.nfreq, self.nt_padded // 32), 'float32', is_global=True, persistent=False)

    def launch_checked(self, ctx):
        import cupy as cp
        super().launch_checked(ctx)
        ctx[self.pa_N_out][...] = cp.asarray(self.noise(ctx.ichunk)[0])

    def group_sums(self, ctx):
        import cupy as cp
        return cp.asarray(self.noise(ctx.ichunk)[1])
