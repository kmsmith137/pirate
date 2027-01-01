"""Tests of ChimeDedisperser, and of two functions that belong to its global unweighted_dd_variance_{i}.

Dispatched from ``python -m pirate_frb test --cfrb``: test_chime_dedisperser_random(), and test_average_rows(),
test_unweighted_dd_variance() and test_normalized_mean_square(), which are described at the end.

test_chime_dedisperser_random() tests the class against the float32 GpuDedisperser and ReferenceDedisperser, on a small random
config. It also checks what the initialization refuses. The same body, test_chime_dedisperser(), is run
by hand on the CHIME configs, since at that size the CPU reference takes minutes::

    from pirate_frb.chimefrb.test_chime_dedisperser import test_chime_configs
    test_chime_configs('configs/chimefrb', nchunks=8)

The chain is a toy transform, which creates the weights, and ChimeDedisperser. The three dedispersers
get the same input and the same weights, including weights that change
mid-stream, and share one DedispersionPlan. GpuDedisperser runs the same kernels up to the ring
buffer, then CoalescedDdKernel2 in place of ChimeDedisperser's GpuSbDedispersionKernel ->
GpuPeakFindingKernel. Its unweighted_dd_variance comes from a second set of kernels, the same as ChimeDedisperser's
up to the average over rows, so it must agree within one float32 rounding. ReferenceDedisperser (on the CPU) has an sb_out,
and ReferencePfSquare on it gives the reference for unweighted_dd_variance.

The chain has a random postpadding, whose samples are NaN. Before every launch, scratch and globals are filled with NaNs. In half
the draws, there is a second ChimeDedisperser, with no postpadding and unweighted_dd_variance=False. Its
outputs must agree with the first one's bit for bit (the same kernels, on the same data, in the same order). In
about 15% of the draws, a weight cell is not a multiple of 32 samples. Then the first one has unweighted_dd_variance=False too.

MEASURED, by mutating ChimeDedisperser: the iterations out of 20 (seed 137) in which test_chime_dedisperser_random() fails.

  - Skipping the lagged downsampler: 6 (it needs two or more primary trees).
  - ichunk+1, or max(ichunk-1, 0), passed to the stage-1 kernels: 15. (ichunk-1 itself fails a
    C++ assert at chunk 0.)
  - The weights applied one chunk late, after chunk 0: 17 (it needs a weight change).
  - Two profiles swapped in expand_pf_weights(): 20, also with _test_weight_expansion() off.
  - sb_out flattened as (M, Dpf) for GpuPfSquare: 11 (it needs subbands).
  - GpuPfSquare launched with accumulate=True, or the time cells of unweighted_dd_variance shifted by one: 17.
  - No check that weight cells are multiples of 32 samples: 20.

test_average_rows() checks average_rows() (chimefrb/utils.py) against a plain loop over the rows, for numpy and cupy arrays with 0, 1
or 2 axes between the rows and the profiles. The map from rows to weights is written out here (_row_cells()).

test_unweighted_dd_variance() checks the globals ``unweighted_dd_variance_{i}`` on a few chunks of noise against their definition, in
plain numpy: the kernels h_p applied to ``sb_out``, and a loop over the rows and time cells. The weights are random, and change with
time, which must have no effect. A weight cell is between 32 samples and the whole chunk. Sometimes the weights of a tree are 0 except for one
of them. Then the SNR map must come from the rows and times that belong to this weight (_check_single_weight()). So the weight that the
peak finder uses for a row, sample and profile is the one in whose element unweighted_dd_variance counts them.

test_normalized_mean_square() checks normalized_mean_square() (ChimeRunWriter.py) against a plain loop over its elements. The weights change
with time, and some are 0, in some of the time cells or in all of them. Some elements are inf or NaN. Also wrong shapes.

MEASURED, by mutating the code: the iterations out of 20 (seed 137) that fail.

  - In ChimeDedisperser, test_unweighted_dd_variance(): the time cells shifted by one, or in reverse order, or a division by the samples
    of the chunk instead of those of a cell: 19 each (in the other draw, a chunk is one cell). The history lost at the start of a chunk,
    accumulate=True, or 0 where the weight is 0: 20 each.
  - In average_rows(), test_average_rows() and test_unweighted_dd_variance(): the rows of the next DM cell: 18 and 15; the subbands in
    reverse order: 14 and 12; a wrong number of rows in the mean: 15 and 13.
  - The same wrong order of the subbands in average_rows() and _row_cells(), test_unweighted_dd_variance(): 7, by the SNR maps with a single weight.
  - In normalized_mean_square(), test_normalized_mean_square(): the weights not squared: 20; the mean of weights^2 times the mean of
    the variance: 18; time cells with weight 0 counted in the mean: 10.
"""

import numpy as np

import ksgpu

from . import Pipeline, PipelineContext
from ..pirate_pybind11 import (DedispersionConfig, DedispersionPlan, ReferenceDedisperser,
                               peak_finding_test_tolerance)
from ..core import BumpAllocator, FrbSnrMap
from ..kernels import GpuPeakFindingKernel, ReferencePfSquare
from ..utils import atomic_print
from .ChimeDedisperser import ChimeDedisperser, expand_pf_weights, strided_pf_weights
from .ChimeRunWriter import normalized_mean_square
from .testutils import ToyGlobalSource, default_rng as _default_rng, make_context, make_params, make_plan, weight_arrays, merge_zones, random_nt_postpadding
from .utils import average_rows


# sb_out tolerance (epsabs and epsrel, in the sense of ksgpu.assert_arrays_equal()): the default
# of 'pirate_frb test --sbdd', 10 * float32 precision. The elements are O(1) (the tree
# normalizes each merge by 1/sqrt(2)), and the two sides are float32 trees summed in different
# orders, whose roundoff is about eps * sqrt(tree depth) ~ 1e-6 at CHIME's size. MEASURED: the
# largest difference is 3.6e-7 of max |out_sb|, over 100 random draws and the two CHIME configs.
SB_EPS = 1.0e-5

# Tolerance of unweighted_dd_variance_{i} (epsabs and epsrel) against ReferencePfSquare on the reference's sb_out. Both sides sum
# the same non-negative squares in float32, in different orders, from sb_out arrays that agree to SB_EPS. MEASURED: at most
# 6.1e-7 of the largest value, over 1800 random draws, and 2.1e-7 for the CHIME configs.
VAR_EPS = 1.0e-5

# Tolerance (epsrel) of unweighted_dd_variance_{i} against GpuDedisperser's. Both sides average the same float64 numbers, in a
# different order, and round to float32.
VAR_EPS_GDD = float(np.finfo(np.float32).eps)

# Tolerance of unweighted_dd_variance_{i}, relative, against a float64 computation from the same sb_out. The global is a sum of squares in
# float32, and rounded to float32 at the end. MEASURED: at most 5.9e-7 in 1800 random cases.
VAR_EPS_SAME_INPUT = 2.0e-6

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
      strict); ``sb_out`` with the reference's ``out_sb``; and ``unweighted_dd_variance`` with ReferencePfSquare
      on ``out_sb``, averaged over the rows of each weight, and with GpuDedisperser's.
    - In half the draws (per run), the outputs must equal, bit for bit, those of a second
      ChimeDedisperser (module docstring). At CHIME's size, it doubles ChimeDedisperser's memory.
    - Sometimes, a launch with a wrong ``ctx.ichunk`` comes first, which must be refused.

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
        and ``unweighted_dd_variance`` against the reference (keys ``'coarse_snr_ref'``, ``'sb_out_ref'``,
        ``'variance_ref'``), and for ``coarse_snr`` and ``unweighted_dd_variance`` against GpuDedisperser (``'coarse_snr_gdd'``,
        ``'variance_gdd'``), where the numbers for ``unweighted_dd_variance`` are 0 if it isn't computed; and
        whether ``coarse_snr`` and ``argmax_token`` agree with GpuDedisperser's bit for bit
        (``'coarse_snr_gdd_exact'``, ``'argmax_token_gdd_exact'``).
    """

    import cupy as cp

    rng = _default_rng(rng)
    if sophistication is None:
        sophistication = int(rng.integers(0, 3))

    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        return _run(config, nchunks, sophistication, rng, verbose)


def _run(config, nchunks, sophistication, rng, verbose):
    import cupy as cp
    from ..GpuDedisperser import GpuDedisperser

    (nfreq, nt_in) = (int(config.get_total_nfreq()), int(config.time_samples_per_chunk))

    def new_chain(nt_postpadding, unweighted_dd_variance):
        """Returns (the toy transform that creates the weights, ChimeDedisperser, their chain, its context)."""
        G = (1, nfreq, 1, nt_in, nt_postpadding)
        plan = make_plan(*G, config=config, complete=True)
        cd = ChimeDedisperser(make_params(*G[3:]), unweighted_dd_variance=unweighted_dd_variance)
        source = ToyGlobalSource(make_params(*G[3:]), weight_arrays(plan))
        chain = Pipeline([source, cd])
        ctx = make_context(chain, plan)
        assert source.arrays == {f'snrmap_weights_{i}': (shape[1:], 'float32') for (i, shape) in enumerate(cd.wt_shapes)}
        return (source, cd, chain, ctx)

    def launch(chain, ctx, x, ctx_ichunk):
        """Launches the chain on 'x', with NaNs in the postpadding, scratch and globals."""
        intensity = cp.full((1, nfreq, chain.nt_padded), np.nan, dtype=cp.float32)
        intensity[:, :, :nt_in] = x
        ctx.poison_for_test()
        ctx.ichunk = ctx_ichunk
        chain.launch(intensity, cp.zeros((1, 1, chain.nt_padded // 32), dtype=cp.uint32), ctx)

    has_variance = not small_weight_cells(config)
    (source, cd, chain, ctx) = new_chain(random_nt_postpadding(rng), has_variance)
    plan = cd.plan

    # The three dedispersers share this plan, so they would agree even if ChimeDedisperser
    # forgot input_freq_descending. Hence the assert, as in GpuDedisperser::test_one().
    assert plan.tree_gridding_kernel_params.input_freq_descending

    # In half the runs, a second one (module docstring).
    second = (rng.uniform() < 0.5)
    if second:
        (source2, cd2, chain2, ctx2) = new_chain(0, False)
        assert not ctx2.has_global('unweighted_dd_variance_0')
    assert ctx.has_global('unweighted_dd_variance_0') == has_variance

    gpu_allocator = BumpAllocator('af_gpu | af_zero', -1)
    gdd = GpuDedisperser(plan, cuda_device_id=cp.cuda.Device().id, unweighted_dd_variance=has_variance)
    gdd_weights = gdd.allocate_weights(gpu_allocator)
    gdd_snrmap = FrbSnrMap.make_unallocated(plan, 1)
    gdd_snrmap.allocate(gpu_allocator)
    gdd_variance = [cp.full(shape, np.nan, dtype=cp.float32) for shape in cd.wt_shapes] if has_variance else None
    gdd.allocate(gpu_allocator, BumpAllocator('af_rhost | af_zero', -1))    # last: waits until the arrays above are zeroed

    # The standalone peak-finders and the cdd2 kernels come from the same makefile rows, so
    # their Dcores should agree. With the reference given the same Dcores, all three emit the
    # same argmax tokens up to ties.
    cd_dcores = [int(pf.Dcore) for pf in cd.pf_kernels]
    assert list(gdd.Dcores) == cd_dcores, (list(gdd.Dcores), cd_dcores)
    rdd = ReferenceDedisperser(plan, sophistication, Dcores=cd_dcores)

    ntrees, trees = cd.ntrees, cd.trees
    sb_shapes = [pa.shape_per_beam for pa in cd.pa_sb_out]        # (Dpf, M, nt_ds)
    ref_pfsq, acc_ref = [], []
    for (itree, tree) in enumerate(trees):
        (Dpf, M, nt_ds) = sb_shapes[itree]
        ref_pfsq.append(ReferencePfSquare(int(tree.primary_tree.max_width), 1, 1, Dpf * M, nt_ds, nt_out=int(tree.nt_wt)))
        acc_ref.append(np.zeros((1, Dpf * M, int(tree.nt_wt), int(tree.nprofiles))))

    # Weight changes happen at a rate drawn per run.
    p_change = rng.uniform(0.3, 0.8)
    nchanges = 0

    stats = {k: _MaxRel() for k in ('coarse_snr_ref', 'sb_out_ref', 'variance_ref', 'coarse_snr_gdd', 'variance_gdd')}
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
            gdd.fill_weights(gdd_weights, itree, wt)
            np.asarray(rdd.wt_arrays[itree])[...] = wt
        nchanges += (len(change) > 0) and (ichunk > 0)

        # Uniform in [-1, 1], as in GpuDedisperser::test_one().
        x = rng.uniform(-1.0, 1.0, size=(1, nfreq, nt_in)).astype(np.float32)
        x_gpu = cp.asarray(x)

        if rng.uniform() < 0.1:
            _expect_raise(RuntimeError, launch, chain, ctx, x_gpu, ichunk + int(rng.choice([-1, 1])), match='ichunk')
        launch(chain, ctx, x_gpu, ichunk)
        assert cd.nchunks == ichunk + 1
        if second:
            source2.values = source.values
            launch(chain2, ctx2, x_gpu, ichunk)

        gdd.launch(x_gpu, gdd_weights, gdd_snrmap.coarse_snr, gdd_snrmap.argmax_token, ichunk, 0, unweighted_dd_variance=gdd_variance)
        gdd_coarse_snr = [cp.asnumpy(a) for a in gdd_snrmap.coarse_snr]
        gdd_argmax_token = [cp.asnumpy(a) for a in gdd_snrmap.argmax_token]

        np.asarray(rdd.input_array)[...] = x
        rdd.dedisperse(ichunk, 0)

        for (itree, tree) in enumerate(trees):
            (Dpf, M, nt_ds) = sb_shapes[itree]
            where = f'chunk {ichunk}, tree {itree}'
            names = ['beam', 'dm', 't']

            cd_coarse_snr = cp.asnumpy(ctx.get_global(f'coarse_snr_{itree}'))
            cd_argmax_token = cp.asnumpy(ctx.get_global(f'argmax_token_{itree}'))
            cd_sb = cp.asnumpy(ctx[cd.pa_sb_out[itree]])

            ref_coarse_snr = np.asarray(rdd.coarse_snr[itree])
            ref_sb = np.ascontiguousarray(rdd.out_sb[itree])
            wt_ref = np.asarray(rdd.wt_arrays[itree])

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

            if has_variance:
                ref_pfsq[itree].apply(acc_ref[itree], ref_sb.reshape(1, Dpf * M, nt_ds), 0, accumulate=False)
                ref_var = _average_rows_by_hand(tree, acc_ref[itree][0])[None] / (nt_ds // int(tree.nt_wt))
                cd_var = cp.asnumpy(ctx.get_global(f'unweighted_dd_variance_{itree}'))
                _assert_equal(ref_var, cd_var, f'ReferencePfSquare ({where})', 'cd unweighted_dd_variance',
                              ['beam', 'dm_wt', 't_wt', 'n', 'p'], VAR_EPS, VAR_EPS)
                gdd_var = cp.asnumpy(gdd_variance[itree])
                _assert_equal(gdd_var, cd_var, f'gdd unweighted_dd_variance ({where})', 'cd unweighted_dd_variance',
                              ['beam', 'dm_wt', 't_wt', 'n', 'p'], 0.0, VAR_EPS_GDD)
                stats['variance_ref'].add(cd_var, ref_var)
                stats['variance_gdd'].add(cd_var, gdd_var)

            if second:
                for (name, a, b) in [('coarse_snr', cd_coarse_snr, ctx2.get_global(f'coarse_snr_{itree}')),
                                     ('argmax_token', cd_argmax_token, ctx2.get_global(f'argmax_token_{itree}')),
                                     ('sb_out', cd_sb, ctx2[cd2.pa_sb_out[itree]])]:
                    assert np.array_equal(a, cp.asnumpy(b)), \
                        f'{where}: {name} differs from that of the second ChimeDedisperser'

            stats['coarse_snr_ref'].add(cd_coarse_snr, ref_coarse_snr)
            stats['coarse_snr_gdd'].add(cd_coarse_snr, gdd_coarse_snr[itree])
            stats['sb_out_ref'].add(cd_sb, ref_sb)
            coarse_snr_exact = (coarse_snr_exact
                                and np.array_equal(cd_coarse_snr, gdd_coarse_snr[itree]))
            argmax_token_exact = (argmax_token_exact
                                  and np.array_equal(cd_argmax_token, gdd_argmax_token[itree]))

    ret = {k: v.value for (k, v) in stats.items()}
    ret['coarse_snr_gdd_exact'] = bool(coarse_snr_exact)
    ret['argmax_token_gdd_exact'] = bool(argmax_token_exact)

    if verbose:
        K = [int(pf.K) for pf in cd.pf_kernels]
        variance_str = f'{ret["variance_ref"]:.2g} (ref), {ret["variance_gdd"]:.2g} (gdd)' if has_variance else 'not computed'
        atomic_print(f'test_chime_dedisperser: r={int(config.toplevel_tree_rank)},'
                     f' npri={cd.npri}, ntrees={ntrees}, K={K},'
                     f' subbands={list(config.frequency_subband_counts)},'
                     f' nfreq={nfreq}, nt_in={nt_in}, nt_postpadding={cd.nt_postpadding}, nchunks={nchunks},'
                     f' sophistication={sophistication}, weight changes={nchanges},'
                     f' second={second}:'
                     f' max rel diff coarse_snr'
                     f' {ret["coarse_snr_ref"]:.2g} (ref), {ret["coarse_snr_gdd"]:.2g} (gdd,'
                     f' {"bit for bit" if coarse_snr_exact else "not bit for bit"}),'
                     f' sb_out {ret["sb_out_ref"]:.2g}, unweighted_dd_variance {variance_str}')

    return ret


def small_weight_cells(config):
    """The trees of 'config' whose weight cells are not multiples of 32 samples of the tree: {tree index: samples per cell}.

    ChimeDedisperser accepts these only with unweighted_dd_variance=False."""

    trees = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False).trees
    cells = {i: int(t.nt_ds) // int(t.nt_wt) for (i, t) in enumerate(trees)}
    return {i: n for (i, n) in cells.items() if n % 32}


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
    that is a multiple of 32 samples (a rule of PipelineTransform), but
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


def _test_rejects(good_config, rng):
    """Checks that the initialization rejects a wrong geometry, and a bad config.

    The geometry is one other than the config's. The error for a bad config must list every problem. The
    config has a random set of problems: float16, host ring-buffer segments, stage-2
    dd_rank < 3, and (only a problem with unweighted_dd_variance=True) weight cells that are not
    multiples of 32 samples.

    The first two are mutations of a good config. dd_rank < 3 needs a config with small
    trees, drawn with gpu_valid=False (whose kernels need not be compiled: the check comes
    before any kernel is built), and half the time the mutations are applied to that instead. The weight
    cells are those of the config (see also _test_small_weight_cells()).

    """

    G = _geometry(good_config)
    for (exc, bad) in ((ValueError, (2,) + G[1:]), (RuntimeError, G[:3] + (G[3] + 32, 0))):
        plan = make_plan(bad[0], *G[1:4], config=good_config, complete=True)
        cd = ChimeDedisperser(make_params(*bad[3:]), unweighted_dd_variance=bool(rng.integers(2)))
        _expect_raise(exc, PipelineContext, cd, plan, match='dedispersion config')

    # The flag has no default, and must be given by name.
    _expect_raise(TypeError, ChimeDedisperser, make_params(*G[3:]), match='unweighted_dd_variance')
    _expect_raise(TypeError, ChimeDedisperser, make_params(*G[3:]), True, match='positional')
    _expect_raise(ValueError, ChimeDedisperser, make_params(*G[3:]), unweighted_dd_variance=1, match='must be true or false')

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

    flag = (rng.uniform() < 0.5)
    small = small_weight_cells(config) if flag else {}
    if not (expected or small):
        return

    cd = ChimeDedisperser(make_params(*_geometry(config)[3:]), unweighted_dd_variance=flag)
    try:
        PipelineContext(cd, make_plan(*_geometry(config), config=config, complete=True))
    except RuntimeError as e:
        msg = str(e)
        missing = [k for k in expected if k not in msg]
        assert not missing, f'expected the message to mention {missing}:\n{msg}'
        _check_small_cell_message(msg, small)
    else:
        raise AssertionError(f'ChimeDedisperser accepted a config with problems {expected}, small weight cells {small}')


def _check_small_cell_message(msg, small):
    """The error message has one line for each tree in 'small' (small_weight_cells()), and no other line about weight cells."""

    lines = [x for x in msg.split('\n') if 'wt_time_downsampling' in x]
    assert len(lines) == len(small), f'expected {len(small)} line(s) about the trees {small}:\n{msg}'
    for ((itree, n), line) in zip(small.items(), lines):
        assert (f'tree {itree} ' in line) and (f'{n} ' in line), f'expected a line about tree {itree} with {n} samples:\n{msg}'


def _test_small_weight_cells(rng):
    """A config with weight cells that are not multiples of 32 samples is refused with unweighted_dd_variance=True, and accepted with False.

    (test_chime_dedisperser() runs on such configs too, with False.)"""

    while True:
        (config, _) = _draw_config(rng)
        small = small_weight_cells(config)
        if small:
            break

    G = _geometry(config)
    plan = make_plan(*G, config=config, complete=True)

    def initialize(flag):
        params = make_params(*G[3:])
        PipelineContext(Pipeline([ToyGlobalSource(params, weight_arrays(plan)), ChimeDedisperser(params, unweighted_dd_variance=flag)]), plan)

    initialize(False)
    try:
        initialize(True)
    except RuntimeError as e:
        assert 'the config is not usable' in str(e), str(e)
        _check_small_cell_message(str(e), small)
    else:
        raise AssertionError(f'ChimeDedisperser accepted weight cells of {small} samples with unweighted_dd_variance=True')


def test_chime_dedisperser_random(iteration=0, rng=None):
    """The wired test: test_chime_dedisperser() on a random small config, and a few more checks.

    The others are the weight expansion against to_gpu(), and what the initialization rejects."""

    rng = _default_rng(rng)
    _test_weight_expansion(rng)

    (config, nchunks) = _draw_config(rng)
    _test_rejects(config, rng)
    _test_small_weight_cells(rng)
    test_chime_dedisperser(config, nchunks, rng=rng)


####################################   unweighted_dd_variance   ####################################


def _row_cells(tree):
    """The row -> weight element mapping, written out.

    A row (c, mult) of sb_out is in weight DM cell c >> (log2(wt_dm_downsampling) - R) and subband
    m_to_n[mult]. Returns (Dpf, M, ndm_wt, cells), with cells[c][mult] = (d, n)."""

    fs = tree.frequency_subbands
    (r, R, M) = (int(tree.tree_rank), int(fs.pf_rank), int(fs.M))
    Dpf = 1 << (r - R)
    shift = int(np.log2(int(tree.primary_tree.wt_dm_downsampling))) - R
    m_to_n = np.asarray(fs.m_to_n)
    cells = [[(c >> shift, int(m_to_n[m])) for m in range(M)] for c in range(Dpf)]
    return (Dpf, M, Dpf >> shift, cells)


def _average_rows_by_hand(tree, x):
    """average_rows(), by a plain loop over the rows.

    'x' is a numpy array of shape (nrows, ..., P), whose rows are those of sb_out: row c*M + m is sb_out[0, c, m].
    Returns shape (ndm_wt, ..., N, P)."""

    (Dpf, M, ndm_wt, cells) = _row_cells(tree)
    N = int(tree.frequency_subbands.N)
    assert x.shape[0] == Dpf * M
    sums = np.zeros((ndm_wt, N) + x.shape[1:])
    count = np.zeros((ndm_wt, N) + (1,) * (x.ndim - 1))
    for c in range(Dpf):
        for m in range(M):
            sums[cells[c][m]] += x[c*M + m]
            count[cells[c][m]] += 1
    return np.moveaxis(sums / count, 1, -2)


def test_average_rows(iteration=0, rng=None):
    """One random case of the test of average_rows() (module docstring)."""

    import cupy as cp

    rng = _default_rng(rng)
    (config, _) = _draw_config(rng)

    for (itree, tree) in enumerate(DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False).trees):
        (Dpf, M, _, _) = _row_cells(tree)
        between = tuple(int(n) for n in rng.integers(1, 5, size=int(rng.integers(3))))
        x = rng.uniform(size=(Dpf*M,) + between + (int(tree.nprofiles),)).astype(rng.choice([np.float32, np.float64]))
        want = _average_rows_by_hand(tree, x)

        for a in (x, cp.asarray(x)):
            got = average_rows(tree, a)
            where = f'average_rows(), tree {itree}, {type(a)} {a.dtype} of shape {a.shape}'
            assert (type(got) is type(a)) and (got.shape, got.dtype) == (want.shape, np.float64), (where, type(got), got.shape, got.dtype)
            assert np.allclose(cp.asnumpy(got), want, rtol=1e-12, atol=0), f'{where}: not the mean over the rows'
            assert bool((average_rows(tree, a) == got).all()), f'{where}: a second call gives a different result'
            _expect_raise(ValueError, average_rows, tree, a[1:], match='shape')


def _draw_variance_config(rng):
    """A random config for test_unweighted_dd_variance(), and a number of chunks: returns (config, nchunks).

    It is a config from _draw_config(), whose weight cells were made longer by a random power of 2 (the same for all trees: validate()
    wants the ratios of their lengths to be 1 or 2). They have at least 32 samples of their tree, and at most the whole chunk."""

    while True:
        (config, nchunks) = _draw_config(rng, tspc_multiple=int(rng.choice([32, 1024])))
        trees = config.primary_trees
        cells = [(int(config.time_samples_per_chunk) >> i, int(t.wt_time_downsampling)) for (i, t) in enumerate(trees)]
        factors = [1 << k for k in range(14) if all((nt_ds % (n << k) == 0) and ((n << k) % 32 == 0) for (nt_ds, n) in cells)]
        if factors:
            factor = [factors[0], factors[-1], int(rng.choice(factors))][rng.choice(3, p=[0.4, 0.1, 0.5])]
            for t in trees:
                t.wt_time_downsampling *= factor
            config.primary_trees = trees
            config.validate()
            return (config, nchunks)


def _convolve(x, p, nt):
    """The peak finder's output for the profile 'p' before weights are applied, at the last 'nt' samples of the rows 'x', shape (nrows, *)."""

    from ..varmap import PfVarianceConvolver

    h = PfVarianceConvolver().kernels[p]
    t0 = x.shape[1] - nt
    return sum(h[j] * x[:, (t0-j):(t0-j+nt)] for j in range(len(h)))


def _variance_from_definition(tree, sb, dcell):
    """unweighted_dd_variance in one chunk, from its definition, for the weight DM cell 'dcell': shape (nt_wt, N, P).

    'sb' has shape (Dpf, M, nt): the dedispersed array of the chunk, after at least 2*max_width samples from before it."""

    (Dpf, M, _, cells) = _row_cells(tree)
    (nt_ds, nt_wt, N, P) = (int(tree.nt_ds), int(tree.nt_wt), int(tree.frequency_subbands.N), int(tree.nprofiles))
    rows = [(c, m) for c in range(Dpf) for m in range(M) if (cells[c][m][0] == dcell)]
    x = np.stack([sb[c, m] for (c, m) in rows])

    (sums, count) = (np.zeros((nt_wt, N, P)), np.zeros(N))
    for (c, m) in rows:
        count[cells[c][m][1]] += nt_ds // nt_wt
    for p in range(P):
        y2 = (_convolve(x, p, nt_ds)**2).reshape(len(rows), nt_wt, -1).sum(axis=2)
        for ((c, m), s) in zip(rows, y2):
            sums[:, cells[c][m][1], p] += s
    return sums / count[:, None]


def _max_rel(a, b):
    """The largest relative difference of two arrays with nonnegative elements. (Two zeros have none.)"""
    d = np.abs(a.astype(np.float64) - b)
    return float(np.max(d / np.maximum(np.abs(b), 1e-300), initial=0.0))


def _check_single_weight(tree, Dcore, sb, coarse_snr, element, where):
    """The SNR map, if the weight 'element' = (DM cell, time cell, subband, profile) is 1, and all others are 0.

    It must be 0 except in the part that belongs to this weight, whose largest element must be the largest output of the peak finder among
    the weight's rows and times. The peak finder evaluates a profile of level l (3*l+1, 3*l+2 or 3*l+3) at the last of every min(2^l, Dcore)
    samples. 'sb' is as in _variance_from_definition()."""

    (dcell, tcell, n, p) = element
    (Dpf, M, ndm_wt, cells) = _row_cells(tree)
    (nt_ds, nt_wt) = (int(tree.nt_ds), int(tree.nt_wt))

    x = np.stack([sb[c, m] for c in range(Dpf) for m in range(M) if cells[c][m] == (dcell, n)])
    step = min(1 << max((p - 1) // 3, 0), Dcore)
    y = _convolve(x, p, nt_ds).reshape(len(x), nt_wt, -1)[:, tcell, (step-1)::step]

    (k, nt) = (coarse_snr.shape[0] // ndm_wt, coarse_snr.shape[1] // nt_wt)
    part = coarse_snr[dcell*k:(dcell+1)*k, tcell*nt:(tcell+1)*nt]
    (got, want) = (part.max(), max(y.max(), 0))
    assert abs(got - want) <= 1.0e-5 * np.abs(x).max(), f'{where}: single weight {element}: expected the largest SNR {want}, got {got}'
    assert np.count_nonzero(coarse_snr) == np.count_nonzero(part), f'{where}: single weight {element}: the SNR map is not 0 in other cells'


# Cost cap for test_unweighted_dd_variance(): multiplications in _variance_from_definition() per case.
MAX_CONVOLUTION = 3.0e8


def test_unweighted_dd_variance(iteration=0, rng=None):
    """One random case of the test of the globals unweighted_dd_variance_{i} (module docstring)."""

    import cupy as cp

    rng = _default_rng(rng)
    (config, nchunks) = _draw_variance_config(rng)
    nt = int(config.time_samples_per_chunk)

    G = _geometry(config)
    plan = make_plan(*G, config=config, complete=True)
    cd = ChimeDedisperser(make_params(*G[3:]), unweighted_dd_variance=True)
    source = ToyGlobalSource(make_params(*G[3:]), weight_arrays(plan))
    chain = Pipeline([source, cd])
    ctx = make_context(chain, plan)

    # The end of the dedispersed array of the chunks before, long enough for the longest kernel.
    history = [np.zeros(pa.shape_per_beam[:2] + (2 * int(tree.primary_tree.max_width),)) for (pa, tree) in zip(cd.pa_sb_out, cd.trees)]
    (nelts, nsingle, maxdiff) = (0, 0, 0.0)

    for k in range(nchunks):
        (weights, single) = ([], {})
        for (i, tree) in enumerate(cd.trees):
            shape = (int(tree.ndm_wt), int(tree.nt_wt), int(tree.frequency_subbands.N), int(tree.nprofiles))
            w = _random_weights(rng, shape)
            if rng.uniform() < 0.3:
                single[i] = tuple(int(rng.integers(n)) for n in shape)
                w[:] = 0
                w[single[i]] = 1
            weights.append(w)
        source.values = {f'snrmap_weights_{i}': w[None] for (i, w) in enumerate(weights)}
        ctx.poison_for_test()
        ctx.ichunk = k
        chain.launch(cp.asarray(rng.normal(size=(1, G[1], nt)), dtype=cp.float32), cp.zeros((1, 1, nt // 32), dtype=cp.uint32), ctx)

        for (i, tree) in enumerate(cd.trees):
            (ndm_wt, nt_wt, N, P) = weights[i].shape
            where = f'chunk {k}, tree {i}'
            sb = np.concatenate([history[i], cp.asnumpy(ctx[cd.pa_sb_out[i]])[0]], axis=2)
            history[i] = sb[:, :, -history[i].shape[2]:]
            if i in single:
                _check_single_weight(tree, int(cd.pf_kernels[i].Dcore), sb, cp.asnumpy(ctx.get_global(f'coarse_snr_{i}'))[0], single[i], where)
                nsingle += 1

            got = cp.asnumpy(ctx.get_global(f'unweighted_dd_variance_{i}'))
            assert (got.shape, got.dtype) == ((1, ndm_wt, nt_wt, N, P), np.float32), (where, got.shape, got.dtype)

            # Some of the DM cells, since numpy is slow. The kernels have 9 * max_width samples in total.
            cost = 9 * int(tree.primary_tree.max_width) * sb.size / ndm_wt
            ncells = int(np.clip(MAX_CONVOLUTION / (nchunks * cd.ntrees) / cost, 1, ndm_wt))
            for d in rng.choice(ndm_wt, size=ncells, replace=False):
                diff = _max_rel(got[0, d], _variance_from_definition(tree, sb, d))       # NaN if 'got' has one
                assert diff <= VAR_EPS_SAME_INPUT, (f'{where}: unweighted_dd_variance_{i}, DM cell {d} of {ndm_wt}: relative difference'
                                                    f' {diff:.2g} from the definition')
                maxdiff = max(maxdiff, diff)
                nelts += nt_wt * N * P

    atomic_print(f'test_unweighted_dd_variance: {cd.ntrees} tree(s), nt_in={nt}, nt_wt={[int(t.nt_wt) for t in cd.trees]}, {nchunks} chunks,'
                 f' {nelts} elements: max rel diff {maxdiff:.2g}; {nsingle} SNR maps with a single weight')


####################################   normalized_mean_square   ####################################


def test_normalized_mean_square(iteration=0, rng=None):
    """One random case of the test of normalized_mean_square() (module docstring)."""

    import cupy as cp

    rng = _default_rng(rng)
    shape = (1,) + tuple(int(rng.integers(1, n + 1)) for n in (12, 16, 6, 8))        # (1, ndm_wt, nt_wt, N, P)
    (_, ndm_wt, nt_wt, N, P) = shape

    # Some weights are 0, and in some elements all of them.
    w = _random_weights(rng, shape) * (rng.uniform(size=(1, ndm_wt, 1, N, P)) < 0.8)
    v = rng.uniform(size=shape) * (rng.uniform(size=shape) < 0.9) * 10.0**rng.uniform(-3, 3)

    # Sometimes, a few elements are inf or NaN.
    for a in (w, v):
        if rng.uniform() < 0.5:
            some = (rng.uniform(size=shape) < rng.choice([0.002, 0.05]))
            a[some] = rng.choice([np.inf, np.nan], size=int(some.sum()))
    (w, v) = (w.astype(np.float32), v.astype(np.float32))

    want = np.zeros((ndm_wt, N, P))
    for (d, n, p) in np.ndindex(want.shape):
        x = [float(w[0, d, k, n, p])**2 * float(v[0, d, k, n, p]) for k in range(nt_wt) if (w[0, d, k, n, p] != 0)]
        want[d, n, p] = (sum(x) / len(x)) if x else 0

    got = normalized_mean_square(cp.asarray(v), cp.asarray(w))
    assert isinstance(got, cp.ndarray) and (got.shape, got.dtype) == (want.shape, np.float64), (type(got), got.shape, got.dtype)
    assert np.allclose(got.get(), want, rtol=1e-12, atol=0, equal_nan=True), \
        f'normalized_mean_square(): not the mean of weights^2 * variance over the times when the weight is not 0, for shape {shape}'

    # A wrong shape, of one of the arguments or of both.
    (g_v, g_w) = (cp.asarray(v), cp.asarray(w))
    axis = int(rng.integers(5))
    longer = lambda a: cp.concatenate([a, a], axis=axis)
    _expect_raise(ValueError, normalized_mean_square, longer(g_v), g_w, match='shape')
    _expect_raise(ValueError, normalized_mean_square, g_v, longer(g_w), match='shape')
    _expect_raise(ValueError, normalized_mean_square, g_v[0], g_w[0], match='shape')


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
