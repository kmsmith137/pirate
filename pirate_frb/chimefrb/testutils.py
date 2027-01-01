"""Helpers shared by the chimefrb port's randomized tests ('pirate_frb test --cfrb').

Also used by the port's section of 'pirate_frb dev coverage'."""

import collections

import numpy as np

from ..utils import no_stream_sync
from .PythonTransform import PythonTransform
from .cpp_transforms import PipelineTransformParams, PipelineContext
from .utils import CHIME_DT_SAMPLE, CHIME_FREQ_RANGE, make_placeholder_plan, pack_rfi_mask, unpack_rfi_mask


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


def make_params(nt_unpadded, nt_postpadding, *, nt_node=0, nfreq_intervals=0, seed=0):
    """A PipelineTransformParams, with shorter names. If (B, F, C, U, P) is the geometry in our tests, this needs (U, P)."""
    return PipelineTransformParams(nt_unpadded=nt_unpadded, nt_postpadding=nt_postpadding, detrender_nt_node=nt_node,
                                   detrender_nfreq_intervals=nfreq_intervals, seed=int(seed))


def make_plan(nbeams, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding=0, *, nbatches=1, num_active_batches=1, config=None, dt_sample=None,
              freq_range=CHIME_FREQ_RANGE, complete=False):
    """The DedispersionPlan that a transform is initialized with, for the geometry in the order in which our tests draw it.

    (nt_postpadding is ignored. It is here so that a test can call ``make_plan(*geometry)``.)

    With 'config' (a DedispersionConfig with nfreq channels), the plan gets a copy that has these numbers of beams and batches, and nfreq_coarse
    coarse channels. Without it, a placeholder with the band 'freq_range' (MHz) and the sample length 'dt_sample' (seconds, None = CHIME's).

    The plan is a minimal one, unless 'complete' is True. ChimeDedisperser needs a complete one, which can take a second."""
    from ..pirate_pybind11 import DedispersionPlan

    if config is None:
        assert not complete
        time_sample_ms = None if (dt_sample in (None, CHIME_DT_SAMPLE)) else (1.0e3 * dt_sample)
        return make_placeholder_plan(nbeams, nfreq, nfreq_coarse, nt_unpadded, nbatches=nbatches, num_active_batches=num_active_batches,
                                     freq_range=freq_range, time_sample_ms=time_sample_ms)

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


def random_streams(rng, num_active_batches):
    """Random CUDA streams for a driver. Returns (streams, description), where launch n should be on ``streams[n % num_active_batches]``.

    Usually, these are different streams. Sometimes it is one stream for everything, or a random choice for each element of the list.
    Some streams are non-blocking, i.e. they don't wait for the default stream. And sometimes, one is the default stream. This must
    work, but the test is less sensitive then, since the other streams wait for it."""
    import cupy as cp

    non_blocking = [bool(rng.uniform() < 0.3) for _ in range(num_active_batches)]
    streams = [cp.cuda.Stream(non_blocking=x) for x in non_blocking]
    names = [f'{i}' + ('n' if x else '') for (i, x) in enumerate(non_blocking)]
    if rng.uniform() < 0.1:
        i = int(rng.integers(num_active_batches))
        (streams[i], names[i]) = (cp.cuda.Stream(null=True), 'default')

    mode = str(rng.choice(['rotation', 'one stream', 'random'], p=[0.6, 0.15, 0.25]))
    k = {'rotation': np.arange(num_active_batches), 'one stream': np.zeros(num_active_batches, dtype=int),
         'random': rng.integers(0, num_active_batches, size=num_active_batches)}[mode]
    return ([streams[i] for i in k], ' '.join(names[i] for i in k))


def free_stream_memory():
    """To be called at the end of a test that has used :func:`random_streams`.

    cupy's memory pool is separate for each stream, and keeps the memory of a stream that doesn't exist any more. In a long test run,
    this would use up the GPU memory."""
    import cupy as cp
    cp.get_default_memory_pool().free_all_blocks()


class SlowKernels:
    """For tests of the synchronization between streams: kernels that do nothing, but take a few milliseconds.

    :meth:`maybe` queues one on the current stream, with a random probability, so that everything that is queued on this stream
    afterwards is late. Then a kernel on another stream that should have waited for it, but doesn't, gives a wrong result. For
    ``ncalls`` calls, the total time is ``seconds``, on average."""

    def __init__(self, rng, ncalls, seconds):
        import cupy as cp
        self.rng = rng
        self.ms = float(np.exp(rng.uniform(np.log(2.0), np.log(20.0))))
        self.prob = min(0.5, 1.0e3 * seconds / (self.ms * max(ncalls, 1)))
        self.arr = cp.zeros(32, dtype=cp.uint32)

    def maybe(self):
        if self.rng.uniform() < self.prob:
            self.launch(self.ms)

    def launch(self, ms):
        from ksgpu.tests import launch_busy_wait_kernel
        launch_busy_wait_kernel(no_stream_sync(self.arr), 1.0e-3 * ms)


def merge_zones(config):
    """Merges the frequency zones of a DedispersionConfig into one, since the transforms only accept one. Returns the config.

    DedispersionConfig.make_random() draws up to five. Merging them into one with the same channel count and band edges
    changes no tree."""
    config.zone_nfreq = config.zone_nfreq_coarse = [int(sum(config.zone_nfreq))]
    config.zone_freq_edges = [float(config.zone_freq_edges[0]), float(config.zone_freq_edges[-1])]
    config.validate()
    return config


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

    'pirate_frb dev coverage --cfrb' reports how often each case is drawn.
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


def make_context(t, plan):
    """An allocated PipelineContext for the transform t and a DedispersionPlan, with scratch and globals full of NaNs.

    Once per transform: a fresh start needs a new transform."""
    ctx = PipelineContext(t, plan)
    ctx.allocate()
    ctx.poison_for_test()
    return ctx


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

    def initialize_checked(self, ctx):
        self.arrays = dict(self.arrays() if callable(self.arrays) else self.arrays)
        self.pa = {name: self.create_array(ctx, name, shape, dtype, is_global=True, persistent=self.persistent)
                   for (name, (shape, dtype)) in self.arrays.items()}

    def launch_checked(self, intensity, rfi_mask, ctx):
        import cupy as cp
        for (name, pa) in self.pa.items():
            ctx[pa][...] = cp.asarray(self.values[name])


def weight_arrays(plan):
    """The globals ``snrmap_weights_{i}`` that a ChimeDedisperser reads, for a :class:`ToyGlobalSource`."""
    shapes = [(int(t.ndm_wt), int(t.nt_wt), int(t.frequency_subbands.N), int(t.nprofiles)) for t in plan.trees]
    return {f'snrmap_weights_{i}': (shape, 'float32') for (i, shape) in enumerate(shapes)}


class ToySnrmapWeights(PythonTransform):
    """Takes the place of BonsaiSnrmapWeights in a test.

    It creates the globals ``snrmap_weights_{i}`` with random values, and if 'trigger_mask' is True,
    also ``trigger_mask_{i}`` with random bits. They depend only on 'toy_seed' and on the chunk's
    index (:meth:`values`). A yaml reader needs ``classes=[ToySnrmapWeights]``."""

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
        from .ChimeTreeAdapter import ChimeTreeAdapter

        adapter = ChimeTreeAdapter(self.dedispersion_plan.config)
        (self.wt_shapes, self.ndm_out) = (adapter.wt_shapes, adapter.ndm_out)
        ntrees = len(self.wt_shapes)
        self.pa_weights = [self.create_array(ctx, f'snrmap_weights_{i}', self.wt_shapes[i][1:], 'float32', is_global=True, persistent=False)
                           for i in range(ntrees)]
        self.pa_masks = [self.create_array(ctx, f'trigger_mask_{i}', (self.ndm_out[i],), 'uint8', is_global=True, persistent=False)
                         for i in range(ntrees if self.trigger_mask else 0)]

    def launch_checked(self, intensity, rfi_mask, ctx):
        import cupy as cp
        (weights, masks) = self.values(ctx.ichunk)
        for (pa, a) in zip(self.pa_weights + self.pa_masks, weights + masks):
            ctx[pa][...] = cp.asarray(a)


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

    def launch_checked(self, intensity, rfi_mask, ctx):
        import cupy as cp
        super().launch_checked(intensity, rfi_mask, ctx)
        ctx[self.pa_N_out][...] = cp.asarray(self.noise(ctx.ichunk)[0])

    def group_sums(self, ctx):
        import cupy as cp
        return cp.asarray(self.noise(ctx.ichunk)[1])


class ToyStatefulTransform(PythonTransform):
    """A deterministic transform that keeps state between chunks (pstate), for tests.

    It is for testing the code that carries that state: the containers (test_pipeline.py) and the
    drivers (test_chime_pipeline_runner.py, test_chime_offline_dedisperser.py). It is not an RFI algorithm.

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

    Not part of pirate_frb.chimefrb, so a yaml reader needs ``classes=[ToyStatefulTransform]``.

    """

    def __init__(self, params, period):
        super().__init__(params)
        if not (int(period) >= 1):
            raise ValueError(f'ToyStatefulTransform: expected period >= 1, got {period!r}')
        self.period = int(period)

    def initialize_checked(self, ctx):
        self.pa_s = self.create_array(ctx, 's', (self.nfreq,), 'float32', is_global=False, persistent=True)

    def launch_checked(self, intensity, rfi_mask, ctx):
        import cupy as cp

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


class ToyClockTransform(PythonTransform):
    """A deterministic transform whose output depends on the chunk's beam ids and ``t0``, for tests.

    See :class:`PipelineContext` for the two. It is for the tests that check that the right ones reach a
    chain: the drivers' (test_chime_pipeline_runner.py, test_chime_offline_dedisperser.py). It is not an
    RFI algorithm.

    A launch adds c(beam_ids[b], t0 + t) to the intensity of beam b at time t (counted from the
    start of the chunk, postpadding included), in every channel, masked samples included, where
    t0 + t is the sample's absolute index and

        c(beam, s) = ((s % 8191) * 37 + (beam % 8191) * 101) % 8191 / 8192,

    a number in [0, 1), exact in float32. It depends only on the absolute indices, so a
    chunk's postpadding gets the values that the next chunk's first samples get. Since 8191 is
    prime, any shift of t0 by less than 8191 samples (a neighbouring chunk's t0, say) changes
    every sample. The mask is not touched, and there is no state.

    Refuses unknown beam ids or ``t0`` with a RuntimeError: a driver that launches
    without them fails loudly here. Not part of pirate_frb.chimefrb, so a yaml reader needs
    ``classes=[ToyClockTransform]``.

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

    def launch_checked(self, intensity, rfi_mask, ctx):
        if (len(ctx.beam_ids) == 0) or (ctx.t0 < 0):
            raise RuntimeError(f'ToyClockTransform: expected known beam_ids and t0, got beam_ids={ctx.beam_ids},'
                               f' t0={ctx.t0}: the caller did not set them')
        intensity += self.clock(ctx.beam_ids, ctx.t0)[:, None, :]

    def to_yaml_dict(self):
        return {'class_name': 'ToyClockTransform'}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, [])
        return cls(params)
