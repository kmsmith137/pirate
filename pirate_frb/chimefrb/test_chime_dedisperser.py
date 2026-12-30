"""Tests of ChimeDedisperser.

It is tested against the float32 GpuDedisperser and ReferenceDedisperser. There is also a test of
normalized_mean_square().

Dispatched from ``python -m pirate_frb test --cfrb`` (test_chime_dedisperser_random(), and
test_normalized_mean_square() and test_normalized_mean_square_global(), described at the end),
which runs the test body on a small random config. test_chime_dedisperser_random() also checks that no memory is allocated on a CUDA
device other than the one the transform was built on (with two or more
GPUs). The same body, test_chime_dedisperser(), is run
by hand on the CHIME configs, since at that size the CPU reference takes minutes::

    from pirate_frb.chimefrb.test_chime_dedisperser import test_chime_configs
    test_chime_configs('configs/chimefrb', nchunks=8)

The chain is a toy transform, which creates the weights, and ChimeDedisperser. The three dedispersers
get the same input and the same weights, including weights that change
mid-stream, and share one DedispersionPlan. GpuDedisperser runs the same kernels up to the ring
buffer, then CoalescedDdKernel2 in place of ChimeDedisperser's GpuSbDedispersionKernel ->
GpuPeakFindingKernel, and has no sb_out or output variance. ReferenceDedisperser (on the CPU) has an sb_out,
and ReferencePfSquare on it gives the reference for the output variance.

The chain has a random postpadding, whose samples are NaN, and starts with a random number of prelude
launches, whose input is all NaN. Before every launch, scratch and globals are filled with NaNs. In half
the draws, there is a second ChimeDedisperser, with no postpadding, no prelude and output_variance=False. Its
outputs must agree with the first one's bit for bit (the same kernels, on the same data, in the same order).

MEASURED, by mutating ChimeDedisperser by hand: the iterations out of 20 (default seed) that
fail. (Approximate: the draws have shifted since these were measured, so the same mutations
may now fail in other iterations, and the counts may differ a little.)

  - Skipping the lagged downsampler: 8 (it needs two or more primary trees).
  - iblock+1, or max(iblock-1, 0), passed to the stage-1 kernels: 16. (iblock-1 itself fails a
    C++ assert at block 0.)
  - The weights applied one block late, after block 0: 17 (it needs a weight change).
  - The plan built without input_freq_descending: 20 (the assert in _run()).
  - Two profiles swapped in expand_pf_weights(): 20, also with _test_weight_expansion() off.
  - sb_out flattened as (M, Dpf) for GpuPfSquare: 15 (it needs subbands).
  - GpuPfSquare launched with accumulate=True: 20 (every draw has two or more chunks).

test_normalized_mean_square() checks normalized_mean_square() (to float64 roundoff)
against a plain loop over the rows of ``output_variance``, with the row -> weight element mapping written
out here (_row_cells()), for every tree of a random config (with subbands in some draws), random
variances, and random weights that are constant along the weight grid's time axis, some of them zero. Also its
errors: weights that vary along the time axis, and wrong shapes. MEASURED, by
mutating normalized_mean_square() (20 iterations, default seed, this test alone): the time check removed: 20; the
rows per cell left out of the mean, or w not squared: 19 each; the
subbands in reverse order: 11.

test_normalized_mean_square_global() checks the globals ``normalized_mean_square_{i}`` of a ChimeDedisperser on a few
blocks of noise against their definition, in plain numpy: the kernels h_p applied to ``sb_out``, a weight for every sample, and a
loop over the rows. The weights change within the block, and some are 0, for a part of the block or for all of it. If their
time grid is finer than 512 input samples, some elements change too fast, and must be NaN. Elements with constant weights must
also agree with normalized_mean_square(). MEASURED, by mutating ChimeDedisperser (20 cases, this test alone): the pieces in reverse
order, the history lost at the start of a block, w not squared, or accumulate=True: 20 each; the weights of the next piece: 17; pieces
with weight 0 counted in the mean: 16; no NaN: 14; the subbands in reverse order: 10; coarse time cells in the wrong order: 2.
"""

import numpy as np

import ksgpu

from . import Pipeline, PipelineContext
from ..pirate_pybind11 import (DedispersionConfig, DedispersionPlan, ReferenceDedisperser,
                               peak_finding_test_tolerance)
from ..core import BumpAllocator, CudaStreamPool
from ..kernels import GpuPeakFindingKernel, ReferencePfSquare
from ..utils import atomic_print
from .ChimeDedisperser import ChimeDedisperser, expand_pf_weights, normalized_mean_square, strided_pf_weights
from .testutils import ToyGlobalSource, default_rng as _default_rng, make_context, make_params, merge_zones, random_nt_postpadding


# sb_out tolerance (epsabs and epsrel, in the sense of ksgpu.assert_arrays_equal()): the default
# of 'pirate_frb test --sbdd', 10 * float32 precision. The elements are O(1) (the tree
# normalizes each merge by 1/sqrt(2)), and the two sides are float32 trees summed in different
# orders, whose roundoff is about eps * sqrt(tree depth) ~ 1e-6 at CHIME's size. MEASURED: the
# largest difference is 3.6e-7 of max |out_sb|, over 100 random draws and the two CHIME configs.
SB_EPS = 1.0e-5

# Tolerance of the sum of squares over a block, i.e. of the output variance times nt_ds: that of
# 'pirate_frb test --pfsq' (GpuPfSquare.test_random()). Both sides sum the same non-negative
# squares in float32, in different orders, from sb_out arrays that agree to SB_EPS, so the error
# is float32 roundoff, well below 1e-4 relative. MEASURED: at most 2.4e-7 of the largest value,
# over the same runs.
ACC_EPS = 1.0e-4

# Tolerance of the globals normalized_mean_square_{i}, relative. They are sums of squares in float32, and rounded to
# float32 at the end. MEASURED: at most 2.3e-7 in 65 random cases.
NMSQ_EPS = 1.0e-6

# Cost cap for the wired test, on the number of input samples (nfreq * nt_in * nchunks), a proxy
# for the CPU reference's time. MEASURED over 100 iterations: median 0.2 s, at most 1.6 s.
MAX_INPUT_SAMPLES = 1 << 23


def _random_weights(rng, shape):
    """Random weights in [0,1), of which a random fraction is zero.

    The fraction is sometimes all, sometimes none: the probability p of keeping a weight is drawn
    from [0,1], clipped at both ends, as in notes/unit_tests.md item 6."""

    p = np.clip(rng.uniform(-0.1, 2.0), 0.0, 1.0)
    wt = rng.uniform(size=shape) * (rng.uniform(size=shape) < p)
    return wt.astype(np.float32)


class _MaxRel:
    """Running max of ``max|a-b| / max|b|`` over many array pairs, for the report."""

    def __init__(self):
        self.value = 0.0

    def add(self, a, b):
        scale = float(np.max(np.abs(b))) if b.size else 0.0
        diff = float(np.max(np.abs(a.astype(np.float64) - b))) if b.size else 0.0
        if scale > 0:
            self.value = max(self.value, diff / scale)


def test_chime_dedisperser(config, nchunks, *, sophistication=None, rng=None, verbose=True):
    """ChimeDedisperser against the float32 GpuDedisperser and ReferenceDedisperser.

    They are compared chunk by chunk, on random input and weights.

    Per chunk:

    - Weights: every tree gets random weights before chunk 0, and before a random subset of
      later chunks, a random subset of trees gets new ones. All three dedispersers get them at
      the same chunk, which checks that a weight change takes effect at exactly the next chunk.
    - Compares ``coarse_snr`` with both, at ``peak_finding_test_tolerance()``; ``argmax_token``
      through the reference peak-finder's ``eval_tokens()`` (ties make token equality too
      strict); ``sb_out`` with the reference's ``out_sb``; and ``output_variance`` with ReferencePfSquare
      (one chunk's sum) on ``out_sb``.
    - In half the draws (per run), the outputs must equal, bit for bit, those of a second
      ChimeDedisperser (module docstring). At CHIME's size, it doubles ChimeDedisperser's memory.
    - Sometimes, a launch with a wrong ``ctx.iblock`` comes first, which must be refused.

    Everything runs on a new non-blocking cupy stream, so that work left on the legacy default
    stream by mistake would race. GpuDedisperser is driven serially, one chunk in and one out,
    so that its weights are never changed under a chunk in flight.

    Parameters
    ----------
    config : DedispersionConfig
        A config that ChimeDedisperser accepts, whose cdd2 kernels are compiled.
    nchunks : int
        Chunks to process.
    sophistication : int, optional
        ReferenceDedisperser's (0, 1 or 2). Drawn if None.
    rng : numpy.random.Generator, optional
        For replaying one draw; see testutils.default_rng().
    verbose : bool, optional
        Print a summary line.

    Returns
    -------
    dict
        The largest ``max|a-b| / max|b|`` over trees and chunks, for ``coarse_snr``, ``sb_out``
        and ``output_variance`` against the reference (keys ``'coarse_snr_ref'``, ``'sb_out_ref'``,
        ``'variance_ref'``) and ``coarse_snr`` against GpuDedisperser (``'coarse_snr_gdd'``); and
        whether ``coarse_snr`` and ``argmax_token`` agree with GpuDedisperser's bit for bit
        (``'coarse_snr_gdd_exact'``, ``'argmax_token_gdd_exact'``).
    """

    import cupy as cp

    rng = _default_rng(rng)
    if sophistication is None:
        sophistication = int(rng.integers(0, 3))

    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        return _run(config, nchunks, sophistication, rng, stream, verbose)


def _run(config, nchunks, sophistication, rng, stream, verbose):
    import cupy as cp
    from ..GpuDedisperser import GpuDedisperser

    (nfreq, nt_in) = (int(config.get_total_nfreq()), int(config.time_samples_per_chunk))

    def new_chain(nt_postpadding, **kwds):
        """Returns (the toy transform that creates the weights, ChimeDedisperser, their chain, its context)."""
        G = (1, nfreq, 1, nt_in, nt_postpadding)
        cd = ChimeDedisperser(make_params(*G, config=config, complete=True), **kwds)
        source = ToyGlobalSource(make_params(*G, config=config), {f'snrmap_weights_{i}': (shape, 'float32') for (i, shape) in enumerate(cd.wt_shapes)})
        chain = Pipeline([source, cd])
        return (source, cd, chain, make_context(chain))

    def launch(chain, ctx, x, iblock, is_prelude=False):
        """Launches the chain on 'x' (NaN if None), with NaNs in the postpadding, scratch and globals."""
        intensity = cp.full((1, nfreq, chain.nt_padded), np.nan, dtype=cp.float32)
        if x is not None:
            intensity[:, :, :nt_in] = x
        ctx.poison_for_test()
        (ctx.iblock, ctx.is_prelude) = (iblock, is_prelude)
        chain.launch(intensity, cp.zeros((1, 1, chain.nt_padded // 32), dtype=cp.uint32), ctx)

    (source, cd, chain, ctx) = new_chain(random_nt_postpadding(rng))
    plan = cd.plan

    # The three dedispersers share this plan, so they would agree even if ChimeDedisperser
    # forgot input_freq_descending. Hence the assert, as in GpuDedisperser::test_one().
    assert plan.tree_gridding_kernel_params.input_freq_descending

    # In half the runs, a second one (module docstring).
    second = (rng.uniform() < 0.5)
    if second:
        (source2, cd2, chain2, ctx2) = new_chain(0, output_variance=False)
        assert ctx.has_global('output_variance_0') and not ctx2.has_global('output_variance_0')

    # The prelude, which changes nothing.
    nprelude = int(rng.integers(0, 3))
    source.values = {name: np.ones(1) for name in source.arrays}
    for _ in range(nprelude):
        launch(chain, ctx, None, -1, is_prelude=True)
        assert (cd.nblocks == 0) and bool(cp.isnan(ctx.get_global('coarse_snr_0')).all())

    # nbatches_out = nbatches_wt = 1: one chunk in flight, one weight slot.
    gdd = GpuDedisperser(plan, CudaStreamPool(1), cuda_device_id=cp.cuda.Device().id,
                         num_consumers=1, nbatches_out=1, nbatches_wt=1, initial_chunk=0)
    gdd.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost | af_zero', -1))

    # The standalone peak-finders and the cdd2 kernels come from the same makefile rows, so
    # their Dcores should agree. With the reference given the same Dcores, all three emit the
    # same argmax tokens up to ties.
    cd_dcores = [int(pf.Dcore) for pf in cd.pf_kernels]
    assert list(gdd.Dcores) == cd_dcores, (list(gdd.Dcores), cd_dcores)
    rdd = ReferenceDedisperser(plan, sophistication, Dcores=cd_dcores)

    ntrees, trees = cd.ntrees, cd.trees
    sb_shapes = [tuple(pa.shape[1:]) for pa in cd.pa_sb_out]      # (Dpf, M, nt_ds)
    ref_pfsq, acc_ref = [], []
    for (itree, tree) in enumerate(trees):
        (Dpf, M, nt_ds) = sb_shapes[itree]
        P = int(tree.nprofiles)
        ref_pfsq.append(ReferencePfSquare(int(tree.primary_tree.max_width), 1, 1, Dpf * M, nt_ds))
        acc_ref.append(np.zeros((1, Dpf * M, P)))

    # Weight changes happen at a rate drawn per run.
    p_change = rng.uniform(0.3, 0.8)
    nchanges = 0

    stats = {k: _MaxRel() for k in ('coarse_snr_ref', 'sb_out_ref', 'variance_ref', 'coarse_snr_gdd')}
    coarse_snr_exact, argmax_token_exact = True, True

    for ichunk in range(nchunks):
        if ichunk == 0:
            change = list(range(ntrees))
        elif rng.uniform() < p_change:
            change = [i for i in range(ntrees) if rng.uniform() < 0.5] or [int(rng.integers(ntrees))]
        else:
            change = []

        for itree in change:
            wt = _random_weights(rng, cd.wt_shapes[itree])
            source.values[f'snrmap_weights_{itree}'] = wt
            gdd.fill_all_weights(itree, wt[None])           # (nbatches_wt, 1, ...)
            np.asarray(rdd.wt_arrays[itree])[...] = wt
        nchanges += (len(change) > 0) and (ichunk > 0)

        # Uniform in [-1, 1], as in GpuDedisperser::test_one().
        x = rng.uniform(-1.0, 1.0, size=(1, nfreq, nt_in)).astype(np.float32)
        x_gpu = cp.asarray(x)

        if rng.uniform() < 0.1:
            _expect_raise(RuntimeError, launch, chain, ctx, x_gpu, ichunk + int(rng.choice([-1, 1])), match='iblock')
        launch(chain, ctx, x_gpu, ichunk)
        assert cd.nblocks == ichunk + 1
        if second:
            source2.values = source.values
            launch(chain2, ctx2, x_gpu, ichunk)

        with gdd.get_input(ichunk, stream) as arr:
            arr[...] = x_gpu
        with gdd.get_output(ichunk, stream) as snrmap:
            gdd_coarse_snr = [cp.asnumpy(a) for a in snrmap.coarse_snr]
            gdd_argmax_token = [cp.asnumpy(a) for a in snrmap.argmax_token]

        np.asarray(rdd.input_array)[...] = x
        rdd.dedisperse(ichunk, 0)

        for (itree, tree) in enumerate(trees):
            (Dpf, M, nt_ds) = sb_shapes[itree]
            where = f'chunk {ichunk}, tree {itree}'
            names = ['beam', 'dm', 't']

            cd_coarse_snr = cp.asnumpy(ctx.get_global(f'coarse_snr_{itree}'))
            cd_argmax_token = cp.asnumpy(ctx.get_global(f'argmax_token_{itree}'))
            cd_sb = cp.asnumpy(ctx[cd.pa_sb_out[itree]])
            cd_acc = cp.asnumpy(ctx.get_global(f'output_variance_{itree}')) * nt_ds

            ref_coarse_snr = np.asarray(rdd.coarse_snr[itree])
            ref_sb = np.ascontiguousarray(rdd.out_sb[itree])
            wt_ref = np.asarray(rdd.wt_arrays[itree])
            ref_pfsq[itree].apply(acc_ref[itree], ref_sb.reshape(1, Dpf * M, nt_ds), 0,
                                  accumulate=False)

            # coarse_snr: the tolerance of GpuDedisperser::test_one(), whose reasons are stated at
            # peak_finding_test_tolerance() in src_lib/GpuDedisperser.cpp. The comparison with
            # GpuDedisperser uses it too: the two are float32 GPU kernels doing the same sums, so
            # they should agree at least as well as either does with the reference. MEASURED:
            # bit for bit in 100 random draws and at CHIME's size with no subbands; with CHIME's
            # half-bands, 1-10 ulp in a few percent of elements, all of them won by the full
            # band (any profile), so the two kernels round the full band's rows differently.
            # With 16 subbands, the same for the full band and some of the wider subbands.
            n = int(tree.primary_tree_index) + int(tree.tree_rank)
            (epsabs, epsrel) = peak_finding_test_tolerance(np.float32, n,
                                                           float(np.max(np.abs(ref_coarse_snr))))
            _assert_equal(ref_coarse_snr, cd_coarse_snr, f'ref coarse_snr ({where})', 'cd coarse_snr',
                          names, epsabs, epsrel)
            _assert_equal(gdd_coarse_snr[itree], cd_coarse_snr, f'gdd coarse_snr ({where})',
                          'cd coarse_snr', names, epsabs, epsrel)

            tmp = np.zeros_like(ref_coarse_snr)
            rdd.pf_kernels[itree].eval_tokens(tmp, cd_argmax_token, wt_ref)
            _assert_equal(ref_coarse_snr, tmp, f'ref coarse_snr ({where})',
                          'eval_tokens(cd argmax_token)', names, epsabs, epsrel)

            _assert_equal(ref_sb, cd_sb, f'ref out_sb ({where})', 'cd sb_out',
                          ['beam', 'dpf', 'm', 't'], SB_EPS, SB_EPS)
            _assert_equal(acc_ref[itree], cd_acc, f'ReferencePfSquare ({where})', 'cd output_variance * nt_ds',
                          ['beam', 'row', 'p'], ACC_EPS, ACC_EPS)

            if second:
                for (name, a, b) in [('coarse_snr', cd_coarse_snr, ctx2.get_global(f'coarse_snr_{itree}')),
                                     ('argmax_token', cd_argmax_token, ctx2.get_global(f'argmax_token_{itree}')),
                                     ('sb_out', cd_sb, ctx2[cd2.pa_sb_out[itree]])]:
                    assert np.array_equal(a, cp.asnumpy(b)), \
                        f'{where}: {name} differs from that of the second ChimeDedisperser'

            stats['coarse_snr_ref'].add(cd_coarse_snr, ref_coarse_snr)
            stats['coarse_snr_gdd'].add(cd_coarse_snr, gdd_coarse_snr[itree])
            stats['sb_out_ref'].add(cd_sb, ref_sb)
            stats['variance_ref'].add(cd_acc, acc_ref[itree])
            coarse_snr_exact = (coarse_snr_exact
                                and np.array_equal(cd_coarse_snr, gdd_coarse_snr[itree]))
            argmax_token_exact = (argmax_token_exact
                                  and np.array_equal(cd_argmax_token, gdd_argmax_token[itree]))

    ret = {k: v.value for (k, v) in stats.items()}
    ret['coarse_snr_gdd_exact'] = bool(coarse_snr_exact)
    ret['argmax_token_gdd_exact'] = bool(argmax_token_exact)

    if verbose:
        K = [int(pf.K) for pf in cd.pf_kernels]
        atomic_print(f'test_chime_dedisperser: r={int(config.toplevel_tree_rank)},'
                     f' npri={cd.npri}, ntrees={ntrees}, K={K},'
                     f' subbands={list(config.frequency_subband_counts)},'
                     f' nfreq={nfreq}, nt_in={nt_in}, nt_postpadding={cd.nt_postpadding}, nchunks={nchunks},'
                     f' prelude={nprelude}, sophistication={sophistication}, weight changes={nchanges},'
                     f' second={second}:'
                     f' max rel diff coarse_snr'
                     f' {ret["coarse_snr_ref"]:.2g} (ref), {ret["coarse_snr_gdd"]:.2g} (gdd,'
                     f' {"bit for bit" if coarse_snr_exact else "not bit for bit"}),'
                     f' sb_out {ret["sb_out_ref"]:.2g}, output_variance {ret["variance_ref"]:.2g}')

    return ret


def _expect_raise(exc, f, *args, match, **kwds):
    try:
        f(*args, **kwds)
    except exc as e:
        assert match in str(e), f'expected the {exc.__name__} from {f.__name__}() to mention {match!r}, got: {e}'
        return
    raise AssertionError(f'expected {exc.__name__} from {f.__name__}()')


def _assert_equal(a, b, name_a, name_b, axis_names, epsabs, epsrel):
    ksgpu.assert_arrays_equal(a, b, name_a, name_b, axis_names, epsabs=epsabs, epsrel=epsrel)


####################################   the wired test   ####################################


def _draw_config(rng, tspc_multiple=1):
    """A random config for the wired tests, and a number of chunks: returns (config, nchunks).

    The config is small, float32, one frequency zone, one beam, ring buffer on the GPU, with every kernel compiled
    (gpu_valid).

    Every draw so far has had stage-2 dd_rank >= 3 (the registry's cdd2 kernels all do), and a chunk
    that is a multiple of 32 samples (a rule of GpuTransform), but
    the redraw costs nothing, and keeps the test from failing if a smaller kernel is added.

    nchunks is at least the deepest lag in chunks plus 2, so that the deepest-lagged data
    goes all the way through the ring buffer, and at most a few more, under MAX_INPUT_SAMPLES. The chunk is a
    multiple of 'tspc_multiple' samples.

    """

    while True:
        config = merge_zones(DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=2,
                                                            force_float32=True, no_host_mega_ringbuf=True,
                                                            single_beam=True, tspc_multiple=tspc_multiple))
        plan = DedispersionPlan(config)
        if (min(int(p.dd_rank) for p in plan.stage2_dd_kernel_params) >= 3) and (int(config.time_samples_per_chunk) % 32 == 0):
            break

    nt_in = int(config.time_samples_per_chunk)
    deepest_lag = 1 << (int(config.toplevel_tree_rank) + int(config.num_primary_trees) - 1)
    min_nchunks = deepest_lag // nt_in + 2
    max_nchunks = MAX_INPUT_SAMPLES // (int(config.get_total_nfreq()) * nt_in)
    max_nchunks = max(min_nchunks, min(max_nchunks, 2 * min_nchunks + 4))
    return config, int(rng.integers(min_nchunks, max_nchunks + 1))


def _test_weight_expansion(rng):
    """Checks expand_pf_weights() against GpuPfWeightLayout.to_gpu(), exactly.

    This is on one random tree of a random config.

    The config may be float16, whose layouts have Tinner and Pinner > 1 (and so padded
    profiles), which no float32 layout has. ChimeDedisperser only uses float32, but the
    padding path of expand_pf_weights() would otherwise never run. (test_gpu_pf_kernel_bindings()
    draws its layouts the same way.)
    """

    import cupy as cp

    config = DedispersionConfig.make_random()
    plan = DedispersionPlan(config)
    itree = int(rng.integers(plan.ntrees))
    pfp = plan.stage2_pf_params[itree]
    layout = GpuPeakFindingKernel(pfp).pf_weight_layout

    B = int(pfp.beams_per_batch)
    wt = _random_weights(rng, (B, int(pfp.ndm_wt), int(pfp.nt_wt), int(layout.N), int(layout.P)))
    want = layout.to_gpu(wt)

    # Into memory full of NaNs, which checks that every element of the view is written.
    nelts = B * int(layout.get_strides(*wt.shape[:3])[0])
    got = strided_pf_weights(layout, cp.full(nelts, np.nan, dtype=np.dtype(layout.dtype)), *wt.shape[:3])
    expand_pf_weights(layout, cp.asarray(wt), out=got)

    # The strides are compared too, since the kernel's launch() checks them exactly (and they
    # are padded, so they are not those of a contiguous array).
    assert (got.shape, got.strides, got.dtype) == (want.shape, want.strides, want.dtype), \
        ((got.shape, got.strides, got.dtype), (want.shape, want.strides, want.dtype))
    assert bool(cp.array_equal(got, want))

    atomic_print(f'test_chime_dedisperser: expand_pf_weights() = to_gpu() for'
                 f' {np.dtype(layout.dtype)}, P={layout.P}, N={layout.N},'
                 f' (Pouter, Pinner, Tinner)=({layout.Pouter}, {layout.Pinner}, {layout.Tinner}),'
                 f' shape {want.shape}')


def _geometry(config):
    return (1, int(config.get_total_nfreq()), 1, int(config.time_samples_per_chunk), 0)


def _test_constructor_rejects(good_config, rng):
    """Checks that the constructor rejects a wrong geometry, and a bad config.

    The geometry is one other than the config's. The error for a bad config must list every problem. The
    config has a random set of problems: float16, host ring-buffer segments, and stage-2
    dd_rank < 3.

    The first two are mutations of a good config. dd_rank < 3 needs a config with small
    trees, drawn with gpu_valid=False (whose kernels need not be compiled: the check comes
    before any kernel is built), and half the time the mutations are applied to that instead.

    """

    G = _geometry(good_config)
    for (exc, bad) in ((ValueError, (2,) + G[1:]), (RuntimeError, G[:3] + (G[3] + 32, 0))):
        _expect_raise(exc, ChimeDedisperser, make_params(*bad, config=good_config, complete=True), match='dedispersion config')
    if G[3] % 512:
        _expect_raise(RuntimeError, ChimeDedisperser, make_params(*G, config=good_config, complete=True), normalized_mean_square=True, match='multiple of 512')

    base, expected = good_config, []
    if rng.uniform() < 0.5:
        for _ in range(100):
            c = merge_zones(DedispersionConfig.make_random(max_toplevel_rank=6, max_early_triggers=2,
                                                           force_float32=True, no_host_mega_ringbuf=True,
                                                           single_beam=True, gpu_valid=False))
            if int(c.time_samples_per_chunk) % 32:
                continue
            if min(int(p.dd_rank) for p in DedispersionPlan(c).stage2_dd_kernel_params) < 3:
                (base, expected) = (c, ['dd_rank'])
                break

    def _dtype(c):
        c.dtype = np.float16
    def _clag(c):
        c.max_gpu_clag = 0

    mutations = {'dtype': _dtype, 'host segments': _clag}
    config = base.clone()
    for (key, f) in mutations.items():
        if rng.uniform() < 0.5:
            continue
        c = config.clone()
        f(c)
        try:
            c.validate()
        except RuntimeError:
            continue
        # max_gpu_clag = 0 puts every lagged segment on the host, but a config with no lag
        # longer than a chunk has none.
        if (key == 'host segments') and (int(DedispersionPlan(c).mega_ringbuf.host_global_nseg) == 0):
            continue
        (config, expected) = (c, expected + [key])

    if not expected:
        return

    try:
        ChimeDedisperser(make_params(*_geometry(config), config=config, complete=True))
    except RuntimeError as e:
        msg = str(e)
        missing = [k for k in expected if k not in msg]
        assert not missing, f'expected the message to mention {missing}:\n{msg}'
    else:
        raise AssertionError(f'ChimeDedisperser accepted a config with problems {expected}')


def _test_device(config):
    """Checks that ChimeDedisperser refuses to run on another CUDA device than its own.

    Its declare_arrays() allocates memory, so it raises an exception if the current CUDA device is not
    the one that the transform was built on. (With one GPU, this checks nothing.)"""

    import cupy as cp

    here = int(cp.cuda.Device().id)
    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev < 2:
        return
    with cp.cuda.Device((here + 1) % ndev):
        cd = ChimeDedisperser(make_params(*_geometry(config), config=config, complete=True))
    _expect_raise(RuntimeError, PipelineContext, cd, match='CUDA device')


def test_chime_dedisperser_random(iteration=0, rng=None):
    """The wired test: test_chime_dedisperser() on a random small config, and a few more checks.

    The others are the weight expansion against to_gpu(), the constructor's rejections, and the
    device check."""

    rng = _default_rng(rng)
    _test_weight_expansion(rng)

    (config, nchunks) = _draw_config(rng)
    _test_constructor_rejects(config, rng)
    _test_device(config)
    test_chime_dedisperser(config, nchunks, rng=rng)


#############################   normalized_mean_square   #####################################


def _row_cells(tree):
    """The row -> weight element mapping, written out.

    A row (c, mult) of sb_out, row c*M + mult of acc, is in weight DM cell c >>
    (log2(wt_dm_downsampling) - R) and subband m_to_n[mult]. Returns (Dpf, M, ndm_wt, cells), with
    cells[c, mult] = (d, n)."""

    fs = tree.frequency_subbands
    (r, R, M) = (int(tree.tree_rank), int(fs.pf_rank), int(fs.M))
    Dpf = 1 << (r - R)
    shift = int(np.log2(int(tree.primary_tree.wt_dm_downsampling))) - R
    m_to_n = np.asarray(fs.m_to_n)
    cells = [[(c >> shift, int(m_to_n[m])) for m in range(M)] for c in range(Dpf)]
    return (Dpf, M, Dpf >> shift, cells)


def _nmsq_reference(tree, var, wt):
    """normalized_mean_square(), by a plain loop over the rows.

    The arguments are numpy arrays without the beam axis: 'var' has shape (nrows, P), and 'wt' has shape
    (ndm_wt, N, P), without the time axis too."""

    (Dpf, M, ndm_wt, cells) = _row_cells(tree)
    assert ndm_wt == wt.shape[0]
    sums = np.zeros(wt.shape)
    count = np.zeros(wt.shape)
    for c in range(Dpf):
        for m in range(M):
            (d, n) = cells[c][m]
            sums[d, n, :] += var[c*M + m]
            count[d, n, :] += 1
    return sums / count * wt.astype(np.float64)**2


def test_normalized_mean_square(iteration=0, rng=None):
    """One random case of the normalized_mean_square() test (module docstring)."""

    import cupy as cp

    rng = _default_rng(rng)
    (config, _) = _draw_config(rng)

    for (itree, tree) in enumerate(DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False).trees):
        (Dpf, M, ndm_wt, _) = _row_cells(tree)
        (nt_wt, N, P) = (int(tree.nt_wt), int(tree.frequency_subbands.N), int(tree.nprofiles))
        var = rng.uniform(size=(Dpf*M, P)) * (rng.uniform(size=(Dpf*M, 1)) < rng.uniform(0.5, 1.5))      # some rows are zero
        w = _random_weights(rng, (ndm_wt, N, P))
        g_var = cp.asarray(var[None])
        g_wt = cp.asarray(np.ascontiguousarray(np.broadcast_to(w[None, :, None], (1, ndm_wt, nt_wt, N, P))))

        got = cp.asnumpy(normalized_mean_square(tree, g_var, g_wt))
        assert got.shape == (ndm_wt, N, P), (itree, got.shape)
        assert np.allclose(got, _nmsq_reference(tree, var, w), rtol=1e-12, atol=0), \
            f'tree {itree}: normalized_mean_square() is not the mean over the rows of output_variance, times w^2'

        _expect_raise(ValueError, normalized_mean_square, tree, g_var[:, 1:], g_wt, match='shape')
        _expect_raise(ValueError, normalized_mean_square, tree, g_var, g_wt[:, 1:], match='shape')
        if nt_wt > 1:
            g_wt[0, int(rng.integers(ndm_wt)), 1:, int(rng.integers(N)), int(rng.integers(P))] += 1.0
            _expect_raise(ValueError, normalized_mean_square, tree, g_var, g_wt, match='time axis')


def _random_block_weights(rng, tree, npieces):
    """Random weights for one block, some of them 0.

    The block has 'npieces' pieces of 512 input samples. The weights have shape (ndm_wt, nt_wt, N, P),
    float32. In a third of the calls, they are constant in the block. In half of the others, if
    there is more than one time cell per piece, some elements change within a piece."""

    (ndm_wt, nt_wt, N, P) = (int(tree.ndm_wt), int(tree.nt_wt), int(tree.frequency_subbands.N), int(tree.nprofiles))
    if rng.uniform() < 0.33:
        return np.repeat(_random_weights(rng, (ndm_wt, 1, N, P)), nt_wt, axis=1)

    ncoarse = min(nt_wt, npieces)
    w = np.repeat(_random_weights(rng, (ndm_wt, ncoarse, N, P)), nt_wt // ncoarse, axis=1)
    if (nt_wt > npieces) and (rng.uniform() < 0.5):
        some = (rng.uniform(size=(ndm_wt, N, P)) < rng.uniform())
        w[:, int(rng.integers(nt_wt)), :, :] += some
    return w


def _nmsq_from_definition(tree, sb, w, npieces, dcell):
    """The global normalized_mean_square_{i} of a ChimeDedisperser from its definition, for one DM cell of the weights: shape (N, P).

    'sb' is a list with the dedispersed subband arrays of the blocks so far, this one last, each of shape (Dpf, M, nt_ds). 'w' are
    the weights of this block in the DM cell 'dcell', shape (nt_wt, N, P)."""

    from ..varmap import PfVarianceConvolver

    (Dpf, M, _, cells) = _row_cells(tree)
    (nt_ds, P, Wmax) = (int(tree.nt_ds), int(tree.nprofiles), int(tree.primary_tree.max_width))
    rows = [(c, m) for c in range(Dpf) for m in range(M) if (cells[c][m][0] == dcell)]
    x = [np.concatenate([np.zeros(2*Wmax)] + [a[c, m] for a in sb[-3:]]) for (c, m) in rows]
    t0 = len(x[0]) - nt_ds                                          # where this block starts

    w = np.repeat(w.astype(np.float64), nt_ds // len(w), axis=0)    # one for every sample: (nt_ds, N, P)
    (sums, count) = (np.zeros(w.shape[1:]), np.zeros(w.shape[1:]))
    for (p, h) in enumerate(PfVarianceConvolver().kernels[:P]):
        for ((c, m), x1) in zip(rows, x):
            n = cells[c][m][1]
            y = np.convolve(x1[(t0-len(h)+1):], h, mode='valid')    # the output of the peak finder in this block
            sums[n, p] += np.sum((w[:, n, p] * y)**2)
            count[n, p] += np.count_nonzero(w[:, n, p] > 0)
    ret = np.divide(sums, count, out=np.zeros_like(sums), where=(count > 0))

    pieces = w.reshape((npieces, -1) + w.shape[1:])
    changes = (pieces.max(axis=1) != pieces.min(axis=1)).any(axis=0)
    return np.where(changes, np.nan, ret)


def _max_rel(a, b):
    """The largest relative difference of two arrays with nonnegative elements. (Two zeros have none.)"""
    d = np.abs(a.astype(np.float64) - b)
    return float(np.max(d / np.maximum(np.abs(b), 1e-300), initial=0.0))


def test_normalized_mean_square_global(iteration=0, rng=None):
    """One random case of the test of the globals normalized_mean_square_{i} (module docstring).

    On iteration 0, also a config that is refused with this option."""

    import cupy as cp
    import yaml
    from .test_chime_dedisperser_kernels import CHIME_CONFIG_YAML

    rng = _default_rng(rng)
    (config, nblocks) = _draw_config(rng, tspc_multiple=512)
    nblocks = min(nblocks, 4)
    nt = int(config.time_samples_per_chunk)
    npieces = nt // 512

    G = _geometry(config)
    cd = ChimeDedisperser(make_params(*G, config=config, complete=True), output_variance=True, normalized_mean_square=True)
    source = ToyGlobalSource(make_params(*G, config=config), {f'snrmap_weights_{i}': (shape, 'float32') for (i, shape) in enumerate(cd.wt_shapes)})
    chain = Pipeline([source, cd])
    ctx = make_context(chain)

    sb = [[] for _ in cd.trees]
    (nnan, npart, nelts, maxdiff, maxdiff_const) = (0, 0, 0, 0.0, 0.0)
    for k in range(nblocks):
        weights = [_random_block_weights(rng, tree, npieces) for tree in cd.trees]
        source.values = {f'snrmap_weights_{i}': w[None] for (i, w) in enumerate(weights)}
        ctx.poison_for_test()
        (ctx.iblock, ctx.is_prelude) = (k, False)
        chain.launch(cp.asarray(rng.normal(size=(1, G[1], nt)), dtype=cp.float32), cp.zeros((1, 1, nt // 32), dtype=cp.uint32), ctx)

        for (i, (tree, w)) in enumerate(zip(cd.trees, weights)):
            sb[i].append(cp.asnumpy(ctx[cd.pa_sb_out[i]])[0].astype(np.float64))
            got = cp.asnumpy(ctx.get_global(f'normalized_mean_square_{i}'))
            where = f'block {k}, tree {i}: normalized_mean_square_{i}'
            assert (got.shape == (1,) + w[:, 0].shape) and (got.dtype == np.float32), (where, got.shape, got.dtype)
            got = got[0]

            if np.all(w == w[:, :1]):
                f = normalized_mean_square(tree, ctx.get_global(f'output_variance_{i}'), ctx.get_global(f'snrmap_weights_{i}'))
                maxdiff_const = max(maxdiff_const, _max_rel(got, cp.asnumpy(f)))

            # A few of the DM cells, since numpy is slow.
            dcells = rng.choice(len(w), size=min(len(w), 2), replace=False)
            want = np.stack([_nmsq_from_definition(tree, sb[i], w[d], npieces, d) for d in dcells])
            (got, w) = (got[dcells], w[dcells])
            good = ~np.isnan(want)
            assert np.array_equal(~np.isnan(got), good), f'{where}: NaN in the wrong places'
            assert np.array_equal(got[good] == 0, want[good] == 0), f'{where}: 0 in the wrong places'
            maxdiff = max(maxdiff, _max_rel(got[good], want[good]))
            nnan += int((~good).sum())
            npart += int(((w == 0).any(axis=1) & (w != 0).any(axis=1)).sum())
            nelts += good.size

    atomic_print(f'test_normalized_mean_square_global: {len(cd.trees)} tree(s), nt_in={nt}, nt_wt={[int(t.nt_wt) for t in cd.trees]}, {nblocks} blocks,'
                 f' {nelts} elements, {nnan} of them NaN, {npart} with weight 0 in a part of the block: max rel diff {maxdiff:.2g}, constant weights'
                 f' {maxdiff_const:.2g}')
    assert maxdiff <= NMSQ_EPS, f'normalized_mean_square_i: relative difference {maxdiff:.2g} from the definition'
    assert maxdiff_const <= NMSQ_EPS, f'normalized_mean_square_i: relative difference {maxdiff_const:.2g} from normalized_mean_square()'

    if iteration == 0:
        d = yaml.safe_load(CHIME_CONFIG_YAML['dedisperser_nosb.yml'])
        d['primary_trees'] = 6 * [d['primary_trees'][-1]]
        c = DedispersionConfig.from_yaml_string(yaml.safe_dump(d))
        _expect_raise(RuntimeError, ChimeDedisperser, make_params(*_geometry(c), config=c, complete=True), normalized_mean_square=True, match='downsampled in time by 32')


####################################   by hand, CHIME size   ####################################


def test_chime_configs(config_dir, nchunks=8, sophistication=None):
    """test_chime_dedisperser() on the committed CHIME configs, by hand.

    'config_dir' is the directory with the dedispersion files (configs/chimefrb/ in the source tree,
    which is not packaged). First asserts that each file loads to the same config as the in-code
    copy in test_chime_dedisperser_kernels.py, so that the two cannot drift apart.

    Each config takes 6 to 10 GB of GPU memory for ChimeDedisperser (twice that in a draw with a
    second one), and 5.6 GB for the GpuDedisperser beside it. Returns {filename:
    test_chime_dedisperser()'s dict, plus 'seconds'}.
    """

    import os
    import time
    import cupy as cp
    from .test_chime_dedisperser_kernels import CHIME_CONFIG_YAML

    ret = {}
    for (name, text) in CHIME_CONFIG_YAML.items():
        config = DedispersionConfig.from_yaml(os.path.join(config_dir, name))
        ref = DedispersionConfig.from_yaml_string(text)
        assert config.to_yaml_string() == ref.to_yaml_string(), \
            f'{name} differs from the in-code copy in test_chime_dedisperser_kernels.py'

        t0 = time.time()
        ret[name] = test_chime_dedisperser(config, nchunks, sophistication=sophistication)
        ret[name]['seconds'] = time.time() - t0
        atomic_print(f'test_chime_configs: {name} passed, {ret[name]["seconds"]:.1f} s')

        # Free this config's GPU arrays before the next one is allocated.
        cp.get_default_memory_pool().free_all_blocks()

    return ret
