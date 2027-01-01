"""Test of whole pipelines with several batches of beams in one PipelineContext, against a pipeline and a context for each batch.

Dispatched from ``python -m pirate_frb test --cfrb``. vibe_coded/test_pipeline_context.py tests the same with toy transforms. Here, the
transforms are the real ones, from the RFI removal to the dedisperser. So this tests that their state is in the context, and that
the synchronization of the context works together with that of the GpuDedisperser.

Each iteration draws a small random config, random numbers of batches and active batches, and one of the pipelines in
_Case.PIPELINES: versions of those in configs/chimefrb/, with few RFI transforms. In the run with several batches, there are slow
kernels at random places of the pipeline, and the test doesn't wait for the GPU before the end. The input is different for each batch.

Without a joint spline fit, the outputs must agree bit for bit. The fits add up the channels in an order that varies, so with a fit,
two runs of the same code are different. Then 99% of the elements of each output must agree within a tolerance (TOL). For the other
elements there is none: if a spline is hardly constrained by the good samples, e.g. at the edge of a gap, then the rounding errors are
amplified, and can be as large as the noise. This only happens in a few channels. But if two batches used the same memory, then a
large part of the output would be wrong.

On iteration 0, also _check_overlap(): a launch doesn't make other streams wait.

MEASURED: in 750 random cases with a fit, the median of the differences was 1e-6, and the largest one 0.009. And the number of
iterations out of 100 that fail, if a mistake is planted in vibe_coded/PipelineContext.cpp. (With a fit, the differences are then larger than 0.1,
with few exceptions.)

  - A launch doesn't wait for the last launch of the same batch: 8 (40 in vibe_coded/test_pipeline_context.py, which has more slow kernels).
  - The scratch arrays, or the globals, have one copy, instead of one per slot: 41 and 43.
  - The persistent arrays have one copy, instead of one per batch: 89.
"""

import os
import tempfile

import numpy as np

from . import (BonsaiMaskFiller, CautiousVarianceEstimator, GpuIntensityClipper, GpuPolynomialDetrender, GpuSplineDetrender, GpuStdDevClipper,
               MaskFillingJointDetrender)
from ..vibe_coded import (AspirationalSnrmapWeights, AspirationalVarianceEstimator, CautiousDetrender, CautiousSnrmapWeights, ChimeDedisperser,
                          GpuNestedBoxClipper, JointDetrender, Pipeline, PythonTransform, RfiMaskExtractor, RfiMaskPipeline)
from ..GpuDedisperser import GpuDedisperser
from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan, PrimaryTree
from ..tests.utils import SlowKernels, free_stream_memory, random_streams
from ..utils import atomic_print
from ..vibe_coded.testutils import (default_rng as _default_rng, make_context, make_params, make_plan, merge_zones, pack_rfi_mask,
                                    random_batches, random_good_samples)


class _ToyWeights(PythonTransform):
    """Takes the place of BonsaiSnrmapWeights, which only takes one batch.

    Like there, the weights depend on the variance that the ChimeDedisperser has measured in the previous chunk of the same beams (a
    persistent global). They also depend on the data of this chunk."""

    def __init__(self, params):
        super().__init__(params)
        self.uses_dedispersion_weights = True

    def initialize_checked(self, ctx):
        (self.pa_weights, self.pa_variance) = ([], [])
        for (i, t) in enumerate(self.dedispersion_plan.trees):
            shape = (int(t.ndm_wt), int(t.nt_wt), int(t.frequency_subbands.N), int(t.nprofiles))
            self.pa_weights.append(self.create_array(ctx, f'snrmap_weights_{i}', shape, 'float32', is_global=True, persistent=False))
            self.pa_variance.append(self.attach_global(ctx, f'unweighted_dd_variance_{i}', shape, 'float32', persistent=True))

    def launch_checked(self, intensity, rfi_mask, ctx):
        x = abs(intensity[:, ::16, :self.nt_unpadded:16]).mean(axis=(1, 2))
        for (pa_weights, pa_variance) in zip(self.pa_weights, self.pa_variance):
            ctx[pa_weights][...] = 1 / (1 + x[:, None, None, None, None] + ctx[pa_variance])


class _ToySlow(PythonTransform):
    """Sometimes launches a slow kernel, if 'slow' (a SlowKernels) is not None."""

    slow = None

    def launch_checked(self, intensity, rfi_mask, ctx):
        if self.slow is not None:
            self.slow.maybe()


# The tolerance for pipelines with a joint spline fit, for the 99% quantile of the differences in one output array, divided by its rms.
TOL = 3.0e-2


class _Case:
    """A random case: the config, the numbers of batches, the input, and how to make the pipeline.

    Attributes: name (which pipeline), exact (whether two runs are identical), geometry, config, (nbatches, S), nchunks, beam_ids (per batch)."""

    PIPELINES = ('fake_bonsai_original', 'fake_bonsai', 'cautious', 'aspirational')

    def __init__(self, rng, name=None, batches=None):
        """By default, the pipeline and the numbers of batches (nbatches, S) are random."""
        import cupy as cp

        self.name = str(rng.choice(self.PIPELINES)) if (name is None) else name
        self.exact = (self.name == 'fake_bonsai_original')
        (self.nbatches, self.S) = random_batches(rng, max_batches=5, max_active=3) if (batches is None) else batches

        # The weights transforms take one beam per batch.
        B = 1 if (self.name in ('cautious', 'aspirational')) else int(rng.integers(1, 4))
        C = int(rng.choice([32, 64]))
        U = 512 * int(rng.choice([1, 2, 4]))
        self.nt_node = int(rng.choice([128, 256])) if (U < 2048) else 256       # the kernels have a largest number of nodes
        P = self.nt_node * int(rng.integers(1, 3))                              # the fits need a postpadding
        self.geometry = (B, 16*C, C, U, P)
        self.params = make_params(U, P, nt_node=self.nt_node, nfreq_intervals=int(rng.integers(1, 4)), seed=int(rng.integers(1, 1 << 62)))
        self.config = self._random_config(rng)
        self.nchunks = int(rng.integers(3, 9))

        # The RFI transforms: a random subset, in a random order.
        q = make_params(U, P)
        rfi = [lambda: GpuStdDevClipper(q, 'time', 3.0, 1, 1, True), lambda: GpuIntensityClipper(q, 'freq', 5.0, 1, 1, 2, 3.0, True),
               lambda: GpuNestedBoxClipper(q, (8, 32), (4, 8), 4.0, None, (60.0, 0.003)), lambda: GpuPolynomialDetrender(q, 2, 0.01, 128),
               lambda: GpuSplineDetrender(q, 3, 3.0e-4)]
        self.rfi = [rfi[k] for k in rng.permutation(len(rfi))[:int(rng.integers(1, len(rfi) + 1))]]
        self.slow_positions = [int(k) for k in rng.integers(0, 6, size=2)]

        # A file for AspirationalSnrmapWeights.
        self.dir = tempfile.TemporaryDirectory(prefix='pirate_test_')
        self.noise_file = os.path.join(self.dir.name, 'noise.npz')
        np.savez(self.noise_file, W=np.ones(16*C, dtype=np.float32), V=np.ones(16*C, dtype=np.float32), zone_nfreq=np.array(self.config.zone_nfreq),
                 zone_freq_edges=np.array(self.config.zone_freq_edges), description=np.array('a test'))

        # The input of each batch: one long array (B, nfreq, nchunks*U + P) for all chunks, and a mask for each chunk. Every channel has
        # a rms and a mean of its own. Some beams have bursts of RFI. With a joint fit, the channels are similar, so that the clippers
        # keep most of them (see _random_mask()).
        ids = rng.choice(1 << 20, size=B * self.nbatches, replace=False)
        self.beam_ids = [[int(x) for x in ids[b*B:(b+1)*B]] for b in range(self.nbatches)]
        self.t0 = 128 * int(rng.integers(1 << 20))
        noise = cp.random.RandomState(int(rng.integers(1 << 31)))
        (self.intensity, self.masks) = ([], [])
        (log_rms, mean) = (0.3, 3.0) if self.exact else (0.03, 0.3)
        for _ in range(self.nbatches):
            x = noise.standard_normal((B, 16*C, self.nchunks * U + P), dtype=cp.float32)
            x *= cp.asarray(10.0**rng.uniform(-log_rms, log_rms, size=(B, 16*C, 1)), dtype=cp.float32)
            x += cp.asarray(rng.uniform(-mean, mean, size=(B, 16*C, 1)), dtype=cp.float32)
            for _ in range(int(rng.integers(0, 10))):
                (b, f, t) = (int(rng.integers(n)) for n in x.shape)
                x[b, f:f+100, t:t+20] += 20
            self.intensity.append(x)
            self.masks.append([cp.asarray(pack_rfi_mask(self._random_mask(rng, (B, C, U + P)))) for _ in range(self.nchunks)])

    def __str__(self):
        plan = self.plan(self.nbatches, self.S)
        return (f'{self.name}, geometry={self.geometry}, nt_node={self.nt_node}, nbatches={self.nbatches}, num_active_batches={self.S}, {self.nchunks} chunks,'
                f' {len(self.rfi)} RFI transforms, r={self.config.toplevel_tree_rank}, {plan.ntrees} trees, host ringbuf segments={plan.mega_ringbuf.host_global_nseg}')

    def _random_mask(self, rng, shape):
        """A random RFI mask (True = good).

        With a joint fit, it only has dead channels and isolated bad samples, so that nearly all splines are well constrained."""
        if self.exact:
            return random_good_samples(rng, *shape)
        return (rng.uniform(size=shape[:2] + (1,)) < 0.9) & (rng.uniform(size=shape) < rng.uniform(0.7, 1))

    def _random_config(self, rng):
        """A random small config that the weights transforms accept, and whose kernels are compiled."""
        import cupy as cp

        # The weights transforms have a smallest rank. (A large one makes the test slow.)
        (_, F, C, U, _) = self.geometry
        (min_rank, max_rank) = {'cautious': (12, 12), 'aspirational': (8, 10)}.get(self.name, (1, 10))
        for _ in range(1000):
            config = merge_zones(DedispersionConfig.make_random(max_toplevel_rank=max_rank, max_early_triggers=2, force_float32=True, single_beam=True))
            if config.toplevel_tree_rank < min_rank:
                continue
            (config.zone_nfreq, config.zone_nfreq_coarse, config.zone_freq_edges) = ([F], [C], [400.0, 800.0])
            config.time_sample_ms = 0.98304
            config.time_samples_per_chunk = U
            if self.name in ('cautious', 'aspirational'):
                # AspirationalSnrmapWeights needs weights with a time resolution of 512 input samples.
                wt_dm = 64 if (self.name == 'cautious') else int(rng.choice([8, 16, 32]))
                config.primary_trees = [PrimaryTree(t.num_early_triggers, t.max_width, wt_dm, 512 >> i) for (i, t) in enumerate(config.primary_trees)]
            try:
                config.validate()
                GpuDedisperser(DedispersionPlan(config), cp.cuda.Device().id, unweighted_dd_variance=True)
                return config
            except RuntimeError:
                pass
        raise RuntimeError('test_pipeline_batches: no usable config in 1000 draws')

    def plan(self, nbatches, num_active_batches):
        (B, F, C, U, _) = self.geometry
        return make_plan(B, F, C, U, nbatches=nbatches, num_active_batches=num_active_batches, config=self.config, complete=True)

    def make_pipeline(self, slow):
        p = self.params
        transforms = [RfiMaskPipeline([f() for f in self.rfi] + [RfiMaskExtractor(make_params(p.nt_unpadded, p.nt_postpadding))])]
        if self.name == 'fake_bonsai_original':
            transforms += [BonsaiMaskFiller(p, 2.0, 4.0), _ToyWeights(p)]
        elif self.name == 'fake_bonsai':
            transforms += [MaskFillingJointDetrender(p, 2.0, 4.0, 0.02), _ToyWeights(p)]
        elif self.name == 'cautious':
            transforms += [CautiousVarianceEstimator(p, 200.0, 1.0044), CautiousDetrender(p, 8.0, 0.02, -1.0),
                           CautiousSnrmapWeights(p, guard=True, dm_min=0.0, channel_correlation=None)]
        else:
            transforms += [AspirationalVarianceEstimator(p, 2.0, 0.3, 0.1, 0.0003, -1.0), JointDetrender(p, weights='W'),
                           AspirationalSnrmapWeights(p, min_neff=0.1, channel_correlation=None, typical_noise=self.noise_file)]
        transforms.append(ChimeDedisperser(p, unweighted_dd_variance=True))
        for k in self.slow_positions:
            transforms.insert(min(k, len(transforms)), _ToySlow(p))
        for t in transforms:
            if isinstance(t, _ToySlow):
                t.slow = slow
        return Pipeline(transforms)

    def run(self, batches, S, streams, slow):
        """Runs the pipeline for some batches, with one context. Returns {(ichunk, batch): {name of the output: cupy array}}."""
        import cupy as cp

        (B, F, C, U, P) = self.geometry
        pipeline = self.make_pipeline(slow)
        ctx = make_context(pipeline, self.plan(len(batches), S))
        intensity = cp.empty((S, B, F, U + P), dtype=cp.float32)
        rfi_mask = cp.empty((S, B, C, (U + P) // 32), dtype=cp.uint32)
        names = [x for x in ('extracted_rfi_mask', 'V', 'W', 'N_out') if ctx.has_global(x)]
        names += [f'{x}_{i}' for x in ('snrmap_weights', 'coarse_snr', 'argmax_token') for i in range(pipeline.dedispersion_plan.ntrees)]
        cp.cuda.Device().synchronize()

        ret = {}
        for n in range(self.nchunks * len(batches)):
            (i, (k, j)) = (n % S, divmod(n, len(batches)))
            b = batches[j]
            with streams[i]:
                intensity[i] = self.intensity[b][:, :, k*U:(k+1)*U+P]
                rfi_mask[i] = self.masks[b][k]
                ctx.poison_for_test()
                (ctx.ichunk, ctx.ibatch, ctx.beam_ids, ctx.t0) = (k, j, self.beam_ids[b], self.t0 + k*U)
                pipeline.launch(intensity[i], rfi_mask[i], ctx)
                ret[k, b] = {'intensity': intensity[i].copy(), **{x: ctx.get_global(x).copy() for x in names}}
        cp.cuda.Device().synchronize()
        return ret


def _differences(a, b, exact):
    """Compares two return values of _Case.run(), for the keys in 'b'. Returns {name of the output: (difference, where)}, with the largest difference.

    The difference of two arrays is the 99% quantile of the absolute differences of their elements, divided by the rms of the second
    one. If 'exact' is true, or for integers, it is 0 or infinite instead: are the arrays equal bit for bit? For a name such as
    coarse_snr_2, the result is for coarse_snr."""
    import cupy as cp

    ret = {}
    for (key, arrays) in b.items():
        for (name, y) in arrays.items():
            x = a[key][name]
            if exact or (x.dtype != cp.float32):
                err = 0.0 if bool((x.view(cp.uint32) == y.view(cp.uint32)).all()) else np.inf
            else:
                (x, y) = (x.astype(cp.float64), y.astype(cp.float64))
                finite = cp.isfinite(x) & cp.isfinite(y)
                d = cp.where(finite, abs(x - y), cp.where(cp.isfinite(x) == cp.isfinite(y), 0, cp.inf))
                rms = float((cp.where(finite, y, 0)**2).mean())**0.5
                err = float(cp.sort(d.ravel())[int(0.99 * (d.size - 1))]) / max(rms, 1.0e-30)
            base = name.rstrip('0123456789').rstrip('_')
            if (base not in ret) or (err > ret[base][0]):
                ret[base] = (err, f'(chunk, batch) = {key}, {name}')
    return ret


def _check_overlap(rng):
    """A launch must not wait for the GPU, or make other streams wait. Otherwise, several streams would be useless. The second one can happen
    by accident, e.g. if passing a cupy array to C++ synchronizes the streams (see call_dlpack() in ksgpu's pybind11_utils.cpp).

    For each pipeline: after a slow kernel and a launch on one stream, a kernel on another stream must finish first."""
    import cupy as cp

    (a, b) = (cp.cuda.Stream(), cp.cuda.Stream())      # not non-blocking ones, which don't have this problem
    for name in _Case.PIPELINES:
        case = _Case(rng, name, (2, 2))
        (B, F, C, U, P) = case.geometry
        pipeline = case.make_pipeline(None)
        ctx = make_context(pipeline, case.plan(2, 2))
        (intensity, rfi_mask) = (cp.zeros((B, F, U + P), dtype=cp.float32), cp.zeros((B, C, (U + P) // 32), dtype=cp.uint32))
        slow = SlowKernels(rng, 1, 1)
        for n in range(5):                      # the first launches are slow, since cupy compiles its kernels
            (ctx.ichunk, ctx.ibatch, ctx.beam_ids, ctx.t0) = (n // 2, n % 2, case.beam_ids[n % 2], case.t0 + (n // 2) * U)
            with (a, b)[n % 2]:
                if n == 4:
                    cp.cuda.Device().synchronize()
                    slow.launch(300.0)
                    slow_done = a.record()
                pipeline.launch(intensity, rfi_mask, ctx)
        if slow_done.done:
            # The launch has waited for the slow kernel. This happens if more kernels are queued than fit into cuda's queue (about 1000).
            # CautiousSnrmapWeights has so many, if there are many trees and subbands. The other transforms may not wait.
            assert name == 'cautious', f'test_pipeline_batches: {name}: a launch waits for the GPU'
            continue
        with b:
            cp.zeros(10)
        b.synchronize()
        assert not slow_done.done, f'test_pipeline_batches: {name}: a launch on one stream makes another stream wait'
        a.synchronize()


def test_pipeline_batches(iteration=0, rng=None):
    """One random case (see the module docstring). On iteration 0, also _check_overlap()."""
    import cupy as cp

    rng = _default_rng(rng)
    if iteration == 0:
        _check_overlap(rng)
    case = _Case(rng)
    (streams, names) = random_streams(rng, case.S)
    slow = SlowKernels(rng, 2 * case.nchunks * case.nbatches, 0.1)
    out = case.run(list(range(case.nbatches)), case.S, streams, slow)

    diff = {}
    for b in range(case.nbatches):
        ref = case.run([b], 1, [cp.cuda.get_current_stream()], None)
        for (name, d) in _differences(out, ref, case.exact).items():
            diff[name] = max(diff.get(name, (0.0, '')), d)
    if not case.exact:
        del diff['argmax_token']       # can change if two trials have nearly the same SNR

    what = f'test_pipeline_batches: {case}, streams: {names}'
    for (name, (err, where)) in diff.items():
        tol = 0 if (case.exact or (name == 'extracted_rfi_mask')) else TOL
        assert err <= tol, f'{what}: {where} differs from the run without batches by {err:.3g}, more than {tol}'
    nonzero = float(np.mean([float((x != 0).mean()) for a in out.values() for (k, x) in a.items() if k.startswith('coarse_snr')]))
    atomic_print(f'{what}: {100*nonzero:.0f}% of the SNRs are not 0. Differences: ' + ', '.join(f'{k} {v[0]:.2g}' for (k, v) in diff.items()))
    del out, ref
    free_stream_memory()
