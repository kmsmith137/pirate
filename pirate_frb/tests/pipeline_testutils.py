"""Helpers for the randomized tests of pirate_frb.pipeline, pirate_frb.vibe_coded and pirate_frb.chimefrb ('pirate_frb test --pipe --vibe --cfrb').

They make the parameters, the dedispersion plan and the context for a transform, random RFI masks, and toy transforms. Also used by
'pirate_frb dev coverage'.

This module registers transforms (@register_transform), which a yaml file of another command shouldn't find. So only tests should import it."""

import contextlib
import types

import numpy as np

from ..core import BumpAllocator, CudaStreamPool
from ..pipeline import Pipeline, PythonTransform, PipelineTransformParams, PipelineContext
from ..pipeline.utils import pack_rfi_mask, register_transform, transforms_from_yaml_list, unpack_rfi_mask


# The band (MHz) and the sample length (milliseconds) of the data in our tests, unless a test chooses others. They are CHIME's.
DEFAULT_FREQ_RANGE = (400.0, 800.0)
DEFAULT_TIME_SAMPLE_MS = 0.98304


def default_rng(rng=None):
    """A fresh numpy Generator for one test, seeded from the master --seed; or 'rng' itself, if given.

    NEVER call numpy's zero-argument default_rng() in these tests. It seeds itself from OS
    ENTROPY, which puts every draw outside __main__.seed_rngs(): a failing draw then cannot be
    replayed, and 'pirate_frb test' prints a seed that does not cover it. Seeded instead from
    numpy's global RandomState, which seed_rngs() pins -- so successive calls still differ (a
    long run explores different data) while the whole run replays from one integer. This is
    the same rule as varmap/tests.py's _rng().

    Passing a Generator in is how one draw is replayed on its own, without re-running the
    tests before it: e.g. test_std_dev_clipper(1, rng=np.random.default_rng(235)).
    """
    return np.random.default_rng(np.random.randint(0, 1 << 32)) if rng is None else rng


def expect_raise(exc, f, *args, match=None, **kwargs):
    """f(*args, **kwargs) must raise 'exc', with 'match' in its message if given."""
    try:
        f(*args, **kwargs)
    except exc as e:
        if (match is not None) and (match not in str(e)):
            raise AssertionError(f'expected the {exc.__name__} from {getattr(f, "__name__", f)}'
                                 f' to mention {match!r}, got: {e}')
        return
    raise AssertionError(f'expected {exc.__name__} from {getattr(f, "__name__", f)}')


def make_params(nt_unpadded, nt_postpadding, *, nt_node=0, nfreq_intervals=0, seed=0):
    """A PipelineTransformParams, with shorter names. If (B, F, C, U, P) is the geometry in our tests, this needs (U, P)."""
    return PipelineTransformParams(nt_unpadded=nt_unpadded, nt_postpadding=nt_postpadding, detrender_nt_node=nt_node,
                                   detrender_nfreq_intervals=nfreq_intervals, seed=int(seed))


def make_plan(nbeams, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding=0, *, nbatches=1, num_active_batches=1, config=None, dt_sample=None,
              freq_range=DEFAULT_FREQ_RANGE, complete=False):
    """The DedispersionPlan that a transform is initialized with, for the geometry in the order in which our tests draw it.

    (nt_postpadding is ignored. It is here so that a test can call ``make_plan(*geometry)``.)

    With 'config' (a DedispersionConfig with nfreq channels), the plan gets a copy that has these numbers of beams and batches, and nfreq_coarse
    coarse channels. Without it, a placeholder with the band 'freq_range' (MHz) and the sample length 'dt_sample' (seconds, None = DEFAULT_TIME_SAMPLE_MS).

    The plan is a minimal one, unless 'complete' is True. A transform that runs dedispersion kernels needs a complete one, which can take a second."""
    from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan

    if config is None:
        assert not complete
        time_sample_ms = DEFAULT_TIME_SAMPLE_MS if (dt_sample in (None, 1.0e-3 * DEFAULT_TIME_SAMPLE_MS)) else (1.0e3 * dt_sample)
        config = DedispersionConfig.make_placeholder_for_rfi(
            nfreq=nfreq, nfreq_coarse=nfreq_coarse, freq_min_MHz=freq_range[0], freq_max_MHz=freq_range[1], time_sample_ms=time_sample_ms,
            time_samples_per_chunk=nt_unpadded, nbeams=nbeams, nbatches=nbatches, num_active_batches=num_active_batches)
        return DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)

    assert dt_sample is None
    assert list(config.zone_nfreq) == [nfreq]
    config = config.clone()
    (config.beams_per_gpu, config.beams_per_batch, config.num_active_batches) = (nbeams * nbatches, nbeams, num_active_batches)
    config.zone_nfreq_coarse = [nfreq_coarse]
    return DedispersionPlan(config, mega_ringbuf=complete, gpu_kernels=complete, input_freq_descending=complete)


def random_batches(rng, max_batches=6, max_active=4):
    """Random numbers of batches of beams, for a test of the code that keeps them apart. Returns (nbatches, num_active_batches).

    The hardest case for the synchronization is that the first one is not a multiple of the second one. Then consecutive chunks of a
    batch are on different streams, if the driver uses several."""
    nbatches = int(rng.integers(1, max_batches + 1))
    return (nbatches, int(rng.integers(1, min(nbatches, max_active) + 1)))


def merge_zones(config):
    """Merges the frequency zones of a DedispersionConfig into one, since the transforms only accept one. Returns the config.

    DedispersionConfig.make_random() draws up to five. Merging them into one with the same channel count and band edges
    changes no tree."""
    config.zone_nfreq = config.zone_nfreq_coarse = [int(sum(config.zone_nfreq))]
    config.zone_freq_edges = [float(config.zone_freq_edges[0]), float(config.zone_freq_edges[-1])]
    config.validate()
    return config


def random_nt_postpadding(rng, max_words=64):
    """A random nt_postpadding: 0 half of the time, and otherwise 32*k samples.

    nt_postpadding is the samples after a chunk that a chain also sees (see PipelineTransform). 0 is a
    chunk without postpadding; k is uniform in 1..max_words."""
    if rng.uniform() < 0.5:
        return 0
    return 32 * int(rng.integers(1, max_words + 1))


def _random_run(rng, n):
    """A random nonempty range [i, j) in [0, n), with a log-uniform length.

    It is often one element, sometimes all n."""
    length = min(n, int((n + 1) ** rng.uniform()))
    i = int(rng.integers(0, n - length + 1))
    return (i, i + length)


def random_good_samples(rng, nbeams, nfreq_coarse, ntime):
    """A random RFI mask, as a bool array of shape (nbeams, nfreq_coarse, ntime), where True is good data.

    utils.pack_rfi_mask() turns it into the bit-packed array that a kernel takes.

    Designed for code that works on words of 32 time samples, and has special cases for rows
    with no good data, or little:

      - Each (beam, channel) row is all good, all masked, masked at random, or made of
        alternating good and masked runs. The random rate is anything from 1/1000 to 999/1000,
        and the mean run length anything from one sample to the whole row, with no alignment
        relative to the words.

      - In some beams, a few runs of consecutive channels are then masked, at all times or in a
        window of times. In some beams, a few time samples, or runs of them, are masked in
        every channel.

      - A few percent of arrays are all good, and a few percent all masked.

    'pirate_frb dev coverage --pipe' reports how often each case is drawn.
    """

    shape = (nbeams, nfreq_coarse, ntime)
    rows = (nbeams, nfreq_coarse, 1)

    u = rng.uniform()
    if u < 0.06:
        return np.full(shape, u < 0.03)

    # Rows masked at random. The rate is log-uniform in [0.001, 0.5], or one minus that.
    rate = 0.5 * 500.0 ** (-rng.uniform(size=rows))
    rate = np.where(rng.uniform(size=rows) < 0.5, rate, 1.0 - rate)
    scattered = (rng.uniform(size=shape) >= rate)

    # Rows made of runs: the state flips at each sample with probability 1/(mean run length).
    mean_run = ntime ** rng.uniform(size=rows)
    flips = (rng.uniform(size=shape) < 1.0 / mean_run)
    runs = (np.cumsum(flips, axis=-1) + rng.integers(0, 2, size=rows)) % 2 == 1

    kind = rng.choice(4, size=rows, p=[0.25, 0.1, 0.35, 0.3])
    good = np.select([kind == 0, kind == 1, kind == 2], [True, False, scattered], default=runs)

    for b in range(nbeams):
        if rng.uniform() < 0.3:
            for _ in range(rng.integers(1, 4)):
                (f0, f1) = _random_run(rng, nfreq_coarse)
                (t0, t1) = (0, ntime) if (rng.uniform() < 0.5) else _random_run(rng, ntime)
                good[b, f0:f1, t0:t1] = False

        if rng.uniform() < 0.3:
            for _ in range(rng.integers(1, 4)):
                (t0, t1) = _random_run(rng, ntime)
                good[b, :, t0:t1] = False

    return good


def fill_masked_samples(rng, intensity, good):
    """A copy of 'intensity' (float32), with junk at the samples where 'good' is False.

    The junk is values that must not reach any output: NaN, infinities, and large numbers."""
    junk = np.array([np.nan, np.inf, -np.inf, 1.0e30, -1.0e30], dtype=np.float32)
    return np.where(good, intensity, junk[rng.integers(0, len(junk), size=good.shape)])


def assert_same_bits(got, want, what):
    """Assert that two float32 arrays have the same shape and are equal bit for bit.

    (So +0.0 and -0.0 differ, and a NaN equals itself.)"""

    (got, want) = (np.ascontiguousarray(got), np.ascontiguousarray(want))
    assert got.dtype == want.dtype == np.float32, f'{what}: dtypes {got.dtype}, {want.dtype}'
    assert got.shape == want.shape, f'{what}: shapes {got.shape}, {want.shape}'

    bad = np.argwhere(got.view(np.uint32) != want.view(np.uint32))
    if len(bad) > 0:
        i = tuple(int(x) for x in bad[0])
        raise AssertionError(f'{what}: {len(bad)} of {got.size} elements differ, first at {i}:'
                             f' got {got[i]!r}, want {want[i]!r}')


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


def init_context(t, plan, beam_ids=None, initial_t0=0, *, pool_for_copy_streams=None):
    """A PipelineContext for the transform t and a DedispersionPlan, not allocated. This initializes t. The beam ids are 0, 1, 2, ... by default.

    If t runs dedispersion kernels, then it needs copy streams. By default, they are from a new pool."""
    if (pool_for_copy_streams is None) and t.uses_dedispersion_kernels:
        pool_for_copy_streams = CudaStreamPool(num_compute_streams=1)
    return PipelineContext(t, plan, list(range(plan.config.beams_per_gpu)) if (beam_ids is None) else beam_ids, initial_t0,
                           pool_for_copy_streams=pool_for_copy_streams)


def allocate_context(ctx, pool=False):
    """Allocates a PipelineContext. Checks that it takes the memory from the allocators that its resource_tracker says.

    If 'pool' is True, then the allocators are pools with exactly this capacity (rounded up to 4 KB on the host). Otherwise, each array is allocated separately."""
    (gpu, host) = (ctx.resource_tracker.get_gmem_footprint(), ctx.resource_tracker.get_hmem_footprint())
    gpu_allocator = BumpAllocator('af_gpu | af_zero', gpu if pool else -1, cuda_device=ctx.cuda_device_id)
    host_allocator = BumpAllocator('af_rhost | af_zero', host if pool else -1)
    ctx.allocate(gpu_allocator, host_allocator)
    got = (gpu_allocator.nbytes_allocated, host_allocator.nbytes_allocated)
    assert got == (gpu, host), f'PipelineContext.allocate() has allocated (gpu, host) = {got} bytes, but resource_tracker says {(gpu, host)}'


def make_context(t, plan, beam_ids=None, initial_t0=0):
    """Same as init_context(), and allocates the context.

    Once per transform: a fresh start needs a new transform."""
    ctx = init_context(t, plan, beam_ids, initial_t0)
    allocate_context(ctx)
    return ctx


@contextlib.contextmanager
def run_batch(ctx, intensity, rfi_mask, *, ichunk, ibatch=0, stream=None):
    """One batch of the context 'ctx', for tests. Everything that is done with the context's arrays must be inside::

        with run_batch(ctx, intensity, rfi_mask, ichunk=k) as b:
            ctx[t.pa_state][...] = ...                # optional: changes the state of a transform, e.g. before chunk 0
            t.launch(ctx)                             # the whole chain, or elements of it one after another
            V = ctx.get_global('V').get()             # results

    'intensity' and 'rfi_mask' are numpy or cupy arrays. They are copied to ctx.intensity and ctx.rfi_mask, which are also b.intensity and b.rfi_mask, to be read after the
    launch. Before that, the memory of the context, except for persistent arrays, is filled with NaNs. The batches of a context must come in order: ichunk = 0, 1, 2, ...

    'stream' is made current. None means the current stream."""
    import cupy as cp

    with ctx.batch(ichunk, ibatch, stream):
        ctx.poison_for_test()
        b = types.SimpleNamespace(intensity=ctx.intensity, rfi_mask=ctx.rfi_mask)
        for (dst, src) in ((b.intensity, intensity), (b.rfi_mask, rfi_mask)):
            assert (dst.shape, dst.dtype) == (src.shape, src.dtype)
            dst[...] = cp.asarray(src)
        yield b


def weight_arrays(plan):
    """The globals ``snrmap_weights_{i}`` that a PipelineDedisperser reads, for a :class:`ToyGlobalSource`."""
    shapes = [t.wt_shape(1)[1:] for t in plan.trees]
    return {f'snrmap_weights_{i}': (shape, 'float32') for (i, shape) in enumerate(shapes)}


class ToyGlobalSource(PythonTransform):
    """Takes the place of another transform in a test.

    It creates globals with given names (persistent ones if 'persistent' is True), and fills them at each launch with values
    that the test has set.

    'arrays' is a dict ``{name: (shape_per_beam, dtype)}``, or a function that returns it, which is called when the transform is initialized. Before the first launch, the test sets ``values[name]`` for every name: a
    numpy or cupy array that can be broadcast to the shape (nbeams, *shape_per_beam). It can change the values before any launch."""

    def __init__(self, params, arrays, persistent=False):
        super().__init__(params)
        (self.arrays, self.persistent) = (arrays, persistent)
        self.values = {}

    def initialize_inner(self, ctx):
        self.arrays = dict(self.arrays() if callable(self.arrays) else self.arrays)
        self.pa = {name: self.create_array(ctx, name, shape, dtype, is_global=True, persistent=self.persistent)
                   for (name, (shape, dtype)) in self.arrays.items()}

    def launch_inner(self, ctx):
        import cupy as cp
        for (name, pa) in self.pa.items():
            ctx[pa][...] = cp.asarray(self.values[name])


@register_transform
class ToyStatefulTransform(PythonTransform):
    """A deterministic transform that keeps state between chunks (pstate), for tests.

    It is for testing the code that carries that state: the containers (test_pipeline.py) and the
    drivers (test_chime_pipeline_runner.py, test_chime_offline_dedisperser.py, both in chimefrb). It is not an RFI algorithm.

    The state is one float32 number s per (beam, channel) row, zero at the start of a stream.
    A launch:

      1. adds s to the intensity of its row, at all nt_padded samples (masked ones included);
      2. masks the samples at times t (counted from the start of the chunk, postpadding
         included) where (t + phase) % period == 0, per (beam, mask channel), with phase =
         floor(|s|) % period, s taken at the mask channel's first row;
      3. sets s to half the mean of the (shifted) intensity at the good samples among the last
         32 samples of the chunk, the samples just before the next chunk's start, or to
         s/2 in a row with none.

    So it changes both arrays on every sample of the chunk and its postpadding, as a
    function of its state, and the state carries the chunk's data to the next chunk. A driver
    that reuses the chain's output on the postpadding instead of the original data, launches
    with fresh state, or gives two transforms one state, changes the result. Every operation is
    deterministic, so two runs of the same chain on the same chunks agree bit for bit, which is
    what the tests compare.
    """

    def __init__(self, params, period):
        super().__init__(params)
        if not (int(period) >= 1):
            raise ValueError(f'ToyStatefulTransform: expected period >= 1, got {period!r}')
        self.period = int(period)

    def initialize_inner(self, ctx):
        self.pa_s = self.create_array(ctx, 's', (self.nfreq,), 'float32', is_global=False, persistent=True)

    def launch_inner(self, ctx):
        import cupy as cp
        (intensity, rfi_mask) = (ctx.intensity, ctx.rfi_mask)

        (F, C, T, U) = (self.nfreq, self.nfreq_coarse, self.nt_padded, self.nt_unpadded)
        s = ctx[self.pa_s]

        intensity += s[:, :, None]

        sr = s[:, ::F // C]
        phase = cp.where(cp.isfinite(sr), cp.fmod(cp.floor(cp.abs(sr)), self.period), 0).astype(cp.int64)
        t = cp.arange(T, dtype=cp.int64)
        rfi_mask &= pack_rfi_mask(((t[None, None, :] + phase[:, :, None]) % self.period) != 0)

        good = unpack_rfi_mask(rfi_mask, F)[:, :, U-32:U]
        n = good.sum(axis=2)
        x = cp.where(good, intensity[:, :, U-32:U], cp.float32(0)).sum(axis=2)
        s[...] = cp.where(n > 0, cp.float32(0.5) * x / cp.maximum(n, 1).astype(cp.float32), cp.float32(0.5) * s)

    def to_yaml_dict(self):
        return {'class_name': 'ToyStatefulTransform', 'period': self.period}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['period'])
        return cls(params, d['period'])


@register_transform
class ToyContainer(PythonTransform):
    """The smallest possible container: runs its elements in order, on its own intensity.

    It stands in for a container written OUTSIDE pirate_frb.pipeline, and is made as docs/source/writing_a_transform.md says."""

    def __init__(self, transforms):
        pipeline = Pipeline(transforms)
        super().__init__(pipeline.params)
        self.pipeline = pipeline
        self.transforms = pipeline.transforms
        self.uses_dedispersion_weights = pipeline.uses_dedispersion_weights
        self.uses_dedispersion_kernels = pipeline.uses_dedispersion_kernels
        self.prelude_timescale = pipeline.prelude_timescale

    def initialize_inner(self, ctx):
        self.pipeline.initialize(self.dedispersion_plan, ctx)

    def launch_inner(self, ctx):
        self.pipeline.launch(ctx)

    def to_yaml_dict(self):
        return {'class_name': 'ToyContainer', 'transforms': [t.to_yaml_dict() for t in self.transforms]}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['transforms'])
        return cls(transforms_from_yaml_list('ToyContainer', d['transforms'], params))


class ToyFlags(PythonTransform):
    """Does nothing, but has the given flags."""

    def __init__(self, params, weights, kernels):
        super().__init__(params)
        (self.uses_dedispersion_weights, self.uses_dedispersion_kernels) = (weights, kernels)

    def launch_inner(self, ctx):
        pass


def flags(t):
    return (t.uses_dedispersion_weights, t.uses_dedispersion_kernels)


def count_transforms(d):
    """Nodes in a pipeline's yaml dict: the transform itself, plus its elements, recursively.

    Used to check that a chain came out with the nesting it should have."""
    return 1 + sum(count_transforms(e) for e in d.get('transforms', []))


# Arguments of PipelineTransformParams.replace() that remove a parameter.
(NO_SPLINES, NO_SEED) = (dict(detrender_nt_node=0, detrender_nfreq_intervals=0), dict(seed=0))


def check_missing_params(p, cases):
    """Every transform must refuse the missing parameters that it needs, and no others.

    'p' has all parameters. 'cases' is a list of (function that makes the transform from its params, parameters that it needs), where
    the second one has NO_SPLINES, NO_SEED, both or neither."""
    for (make, needs) in cases:
        t = make(p)
        for missing in (NO_SEED, NO_SPLINES):
            if missing in needs:
                expect_raise(RuntimeError, make, p.replace(**missing), match=f'{type(t).__name__}: the parameter')
            else:
                make(p.replace(**missing))


def check_late_attributes(transforms, late_attributes, needed_globals=None):
    """An attribute that is only known after the initialization raises an exception before, instead of returning a meaningless number.

    And what a transform must have before: its yaml form, and its repr(). The transforms have nt_unpadded=1024 and nt_postpadding=128.
    'late_attributes' has, for each class, the names of the attributes that are only known after the initialization, besides those of
    PipelineTransform. 'needed_globals' has, for each class that attaches globals, a dict {name: (shape_per_beam, dtype)} for :class:`ToyGlobalSource`."""

    needed_globals = needed_globals or {}
    assert set(late_attributes) | set(needed_globals) <= {type(t).__name__ for t in transforms}

    plan = make_plan(1, 64, 64, 1024)
    for t in transforms:
        name = type(t).__name__
        late = ('nbeams', 'nfreq', 'nfreq_coarse', 'dt_sample', 'freq_range', 'dedispersion_plan', 'cuda_device_id',
                *late_attributes.get(name, ()))
        for k in late:
            expect_raise(RuntimeError, getattr, t, k, match=f'{name}.{k} is only known after')
        assert repr(t).startswith(f'{name}(nt_unpadded=1024, nt_postpadding=128, not initialized'), repr(t)
        d = t.to_yaml_dict()

        if name in needed_globals:
            init_context(Pipeline([ToyGlobalSource(t.params, needed_globals[name]), t]), plan)
        else:
            init_context(t, plan)
        for k in late:
            assert getattr(t, k) is not None, (name, k)
        assert repr(t).startswith(f'{name}(nbeams=1, nfreq=64, nfreq_coarse=64, nt_unpadded=1024, nt_postpadding=128'), repr(t)
        assert t.to_yaml_dict() == d, name
