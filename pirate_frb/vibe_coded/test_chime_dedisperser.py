"""Tests of ChimeDedisperser, and of normalized_mean_square(), which the run directory gets from its global unweighted_dd_variance_{i}.

Dispatched from ``python -m pirate_frb test --vibe``. ChimeDedisperser is a thin wrapper around GpuDedisperser, which has its own
test against ReferenceDedisperser (``test --dd``).

test_chime_dedisperser_random() runs the wrapper in a pipeline, and compares it with a GpuDedisperser that is called directly, on a small
random config, with random numbers of beams, batches and streams. The outputs must agree bit for bit. It also checks expand_pf_weights(), and what the initialization
refuses. The same body, test_chime_dedisperser(), can be run by hand on the CHIME configs::

    from pirate_frb.vibe_coded.test_chime_dedisperser import test_chime_configs
    test_chime_configs('configs/chimefrb', nchunks=8)

test_unweighted_dd_variance() checks the globals ``unweighted_dd_variance_{i}`` on a few chunks of noise against their definition, in
plain numpy: the kernels h_p applied to the dedispersed array ``sb_out`` of ReferenceDedisperser (on the CPU), and a loop over the rows and
time cells. The weights are random, and change with
time, which must have no effect. A weight cell is between 32 samples and the whole chunk. Sometimes the weights of a tree are 0 except for one
of them. Then the SNR map must come from the rows and times that belong to this weight (_check_single_weight()). So the weight that the
peak finder uses for a row, sample and profile is the one in whose element unweighted_dd_variance counts them.

test_normalized_mean_square() checks normalized_mean_square() (ChimeDedisperser.py) against a plain loop over its elements. The weights change
with time, and some are 0, in some of the time cells or in all of them. Some elements are inf or NaN. Also wrong shapes.

MEASURED, by mutating the code: the iterations out of 20 (seed 137) that fail.

  - In ChimeDedisperser, test_chime_dedisperser_random(): the weights of the last launch: 18; the weights of the last launch of the same batch: 16; the
    weights of the first beam for all beams: 10; the last samples of the array passed on, with the postpadding, instead of the first ones: 12.
  - Two profiles swapped in expand_pf_weights(), test_chime_dedisperser_random(): 20.
  - In the global unweighted_dd_variance_{i}, test_unweighted_dd_variance(): the time cells shifted by one, or in reverse order: 17 each (in the
    other draws, a chunk is one cell); the DM cells shifted by one: 18; the subbands in reverse order: 13; 0 where the weight is 0: 19.
  - The same wrong order in the global and in _row_cells(), test_unweighted_dd_variance(), by the SNR maps with a single weight: DM cells: 13;
    subbands: 9.
  - In normalized_mean_square(), test_normalized_mean_square(): the weights not squared: 20; the mean of weights^2 times the mean of
    the variance: 18; time cells with weight 0 counted in the mean: 10.
"""

import numpy as np

from . import Pipeline, PipelineContext
from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan, ReferenceDedisperser
from ..GpuDedisperser import GpuDedisperser
from ..core import BumpAllocator
from ..kernels import GpuPeakFindingKernel
from ..tests.utils import SlowKernels, free_stream_memory, random_streams
from ..utils import atomic_print
from .ChimeDedisperser import ChimeDedisperser, expand_pf_weights, normalized_mean_square, strided_pf_weights
from .testutils import (ToyGlobalSource, default_rng as _default_rng, draw_within_budget, make_context, make_params, make_plan, merge_zones,
                        random_nt_postpadding, weight_arrays)


# Tolerance of unweighted_dd_variance_{i}, relative, against a float64 computation from the sb_out of ReferenceDedisperser, which is float32, and
# sums the channels in a different order. MEASURED: at most 1.7e-6 in 300 random cases.
VAR_EPS = 1.0e-5

# Cost cap for the wired tests, on the number of input samples (nfreq * nt_in * nchunks).
MAX_INPUT_SAMPLES = 1 << 23


def _random_weights(rng, shape):
    """Random weights in [0,1), of which a random fraction is zero.

    The fraction is sometimes all, sometimes none: the probability p of keeping a weight is drawn
    from [0,1], clipped at both ends, as in notes/unit_tests.md item 6."""

    p = np.clip(rng.uniform(-0.1, 2.0), 0.0, 1.0)
    wt = rng.uniform(size=shape) * (rng.uniform(size=shape) < p)
    return wt.astype(np.float32)


def test_chime_dedisperser(config, nchunks, *, batches=(1, 1, 1), rng=None, verbose=True):
    """ChimeDedisperser in a pipeline, against a GpuDedisperser that is called directly: the outputs must agree bit for bit.

    - The pipeline is a toy transform, which creates the weights, and the ChimeDedisperser. It has a random postpadding, whose samples are
      NaN. Before every launch, all arrays of the context that the launch uses, except persistent ones, are filled with NaNs.
    - Both dedispersers get the same launches, on the same random streams (tests/utils.py: random_streams()). There are slow kernels at random
      places, and the test doesn't wait for the GPU before the end. So if the wrapper used the arrays of another launch, then the results would be wrong.
    - There are a few random sets of weights, and every launch uses a random one. So a weight change must take effect in exactly this launch.
      The direct call gets its weights from GpuDedisperser.fill_weights().
    - If the config can have the output unweighted_dd_variance, then the GpuDedisperser computes it, and the ChimeDedisperser in most runs. The
      other outputs must not depend on this.
    - Sometimes, a launch with a wrong ``ctx.ichunk`` comes first. It must be refused, and change nothing.

    Parameters
    ----------
    config : DedispersionConfig
        A config that ChimeDedisperser accepts, whose kernels are compiled. Its numbers of beams are ignored.
    nchunks : int
        Chunks to process.
    batches : tuple, optional
        The numbers of beams: (beams_per_batch, number of batches, num_active_batches).
    rng : numpy.random.Generator, optional
        For replaying one draw; see testutils.default_rng().
    verbose : bool, optional
        Print a summary line.
    """

    import cupy as cp

    rng = _default_rng(rng)
    (B, nbatches, S) = batches
    G = (B, int(config.get_total_nfreq()), 1, int(config.time_samples_per_chunk), random_nt_postpadding(rng))
    (_, nfreq, _, nt_in, nt_postpadding) = G
    gdd_has_variance = not small_weight_cells(config)
    cd_has_variance = gdd_has_variance and (rng.uniform() < 0.8)

    plan = make_plan(*G, nbatches=nbatches, num_active_batches=S, config=config, complete=True)
    source = ToyGlobalSource(make_params(*G[3:]), weight_arrays(plan))
    cd = ChimeDedisperser(make_params(*G[3:]), unweighted_dd_variance=cd_has_variance)
    chain = Pipeline([source, cd])
    ctx = make_context(chain, plan)
    assert source.arrays == {f'snrmap_weights_{i}': (shape[1:], 'float32') for (i, shape) in enumerate(cd.wt_shapes)}
    assert ctx.has_global('unweighted_dd_variance_0') == cd_has_variance

    gdd = GpuDedisperser(plan, cuda_device_id=cp.cuda.Device().id, unweighted_dd_variance=gdd_has_variance)
    gdd.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost | af_zero', -1))

    # The sets of weights: for the toy, and in the GPU layout.
    nsets = int(rng.integers(1, 6))
    wt_sets = [[_random_weights(rng, shape) for shape in cd.wt_shapes] for _ in range(nsets)]
    gdd_weights = [gdd.allocate_weights(BumpAllocator('af_gpu | af_zero', -1)) for _ in range(nsets)]
    for k in range(nsets):
        for itree in range(cd.ntrees):
            gdd.fill_weights(gdd_weights[k], itree, wt_sets[k][itree])
    wt_sets = [{f'snrmap_weights_{i}': cp.asarray(wt) for (i, wt) in enumerate(wts)} for wts in wt_sets]

    nlaunches = nchunks * nbatches
    (streams, stream_names) = random_streams(rng, S)
    slow = SlowKernels(rng, 2 * nlaunches, 0.1)
    noise = cp.random.RandomState(int(rng.integers(1 << 31)))
    intensity = cp.empty((S, B, nfreq, nt_in + nt_postpadding), dtype=cp.float32)
    rfi_mask = cp.zeros((S, B, 1, (nt_in + nt_postpadding) // 32), dtype=cp.uint32)
    trees = plan.trees
    tag = (f'r={int(config.toplevel_tree_rank)}, npri={int(plan.num_primary_trees)}, ntrees={cd.ntrees},'
           f' subbands={list(config.frequency_subband_counts)}, host ringbuf segments={int(plan.mega_ringbuf.host_global_nseg)},'
           f' nfreq={nfreq}, nt_in={nt_in}, nt_postpadding={nt_postpadding}, nbeams={B}, nbatches={nbatches}, num_active_batches={S},'
           f' streams: {stream_names}, nchunks={nchunks}, {nsets} sets of weights,'
           f' unweighted_dd_variance: {cd_has_variance} (GpuDedisperser: {gdd_has_variance})')

    # The input of all launches, or of the first few, if it is large. It is computed before the loop, since cupy's random numbers would make the streams wait.
    ninputs = min(nlaunches, max(1, 4 * MAX_INPUT_SAMPLES // (B * nfreq * nt_in)))
    inputs = [noise.standard_normal((B, nfreq, nt_in), dtype=cp.float32) for _ in range(ninputs)]
    cp.cuda.Device().synchronize()

    checks = []
    for n in range(nlaunches):
        (ichunk, ibatch) = divmod(n, nbatches)
        (x, k) = (intensity[n % S], int(rng.integers(nsets)))
        with streams[n % S]:
            slow.maybe()
            x[...] = cp.nan
            x[:, :, :nt_in] = inputs[n % ninputs]
            source.values = wt_sets[k]
            ctx.poison_for_test()
            if rng.uniform() < 0.1:
                (ctx.ichunk, ctx.ibatch) = (ichunk + int(rng.choice([-1, 1])), ibatch)
                _expect_raise(RuntimeError, chain.launch, x, rfi_mask[n % S], ctx, match='expected (ctx.ichunk, ctx.ibatch) =')
            (ctx.ichunk, ctx.ibatch) = (ichunk, ibatch)
            chain.launch(x, rfi_mask[n % S], ctx)

            slow.maybe()
            want = {'coarse_snr': [cp.empty((B, t.ndm_out, t.nt_out), dtype=cp.float32) for t in trees],
                    'argmax_token': [cp.empty((B, t.ndm_out, t.nt_out), dtype=cp.uint32) for t in trees]}
            variance = [cp.empty(shape, dtype=cp.float32) for shape in cd.wt_shapes] if gdd_has_variance else None
            gdd.launch(x[:, :, :nt_in], gdd_weights[k], want['coarse_snr'], want['argmax_token'], ichunk, ibatch, unweighted_dd_variance=variance)

            if cd_has_variance and (nbatches % S == 0):           # otherwise, the context doesn't allow to read this array
                want['unweighted_dd_variance'] = variance
            for (name, arrays) in want.items():
                for (itree, a) in enumerate(arrays):
                    got = ctx.get_global(f'{name}_{itree}')
                    assert (got.shape, got.dtype) == (a.shape, a.dtype), (name, itree, got.shape, got.dtype, a.shape, a.dtype)
                    checks.append((cp.count_nonzero(got != a), f'chunk {ichunk}, batch {ibatch}, tree {itree}: elements of {name}'))

    cp.cuda.Device().synchronize()
    for (ndiff, what) in checks:
        assert int(ndiff) == 0, (f'test_chime_dedisperser: {what} that differ from GpuDedisperser: {int(ndiff)} ({tag}), for the'
                                 f' config\n{config.to_yaml_string()}')
    if verbose:
        atomic_print(f'test_chime_dedisperser: {tag}')
    free_stream_memory()


def _random_num_beams(rng, config, nchunks):
    """Random numbers of beams for test_chime_dedisperser(): (beams_per_batch, number of batches, num_active_batches). Fewer if the chunks are large."""
    candidates = [(B, nbatches, S) for B in range(1, 4) for nbatches in range(1, 6) for S in range(1, min(nbatches, 3) + 1)]
    cost = int(config.get_total_nfreq()) * int(config.time_samples_per_chunk) * nchunks
    return draw_within_budget(rng, candidates, lambda c: c[0] * c[1] * cost, 4 * MAX_INPUT_SAMPLES)


def small_weight_cells(config):
    """True if 'config' has a tree in which one weight covers a number of time samples that is not a multiple of 32.

    Then the ChimeDedisperser needs unweighted_dd_variance=False."""

    trees = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False).trees
    return any((int(t.nt_ds) // int(t.nt_wt)) % 32 for t in trees)


def _expect_raise(exc, f, *args, match, **kwds):
    try:
        f(*args, **kwds)
    except exc as e:
        assert match in str(e), f'expected the {exc.__name__} from {f.__name__}() to mention {match!r}, got: {e}'
        return
    raise AssertionError(f'expected {exc.__name__} from {f.__name__}()')


####################################   the wired test   ####################################


def _draw_config(rng, tspc_multiple=32):
    """A random config for the wired tests, and a number of chunks: returns (config, nchunks).

    The config is small, float32, one frequency zone, one beam, with every kernel compiled
    (gpu_valid). Sometimes, a part of the ring buffer is on the host.

    nchunks is at least the deepest lag in chunks plus 2, so that the deepest-lagged data
    goes all the way through the ring buffer, and at most a few more, under MAX_INPUT_SAMPLES. The chunk is a
    multiple of 'tspc_multiple' samples. (PipelineTransform needs a multiple of 32.)

    """

    config = merge_zones(DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=2, force_float32=True, single_beam=True,
                                                        tspc_multiple=tspc_multiple))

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
    padding path of expand_pf_weights() would otherwise never run. The layout is the one of GpuPeakFindingKernel, which is the same
    as GpuDedisperser's. (test_gpu_pf_kernel_bindings() draws its layouts the same way.)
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


def _test_rejects(config, rng):
    """Checks what the constructor and the initialization refuse, if 'config' is a good config with unweighted_dd_variance=False."""

    # The flag has no default, and must be given by name.
    G = _geometry(config)
    params = make_params(*G[3:])
    _expect_raise(TypeError, ChimeDedisperser, params, match='unweighted_dd_variance')
    _expect_raise(TypeError, ChimeDedisperser, params, True, match='positional')
    _expect_raise(ValueError, ChimeDedisperser, params, unweighted_dd_variance=1, match='must be true or false')

    def refused(exc, match, G, config, flag):
        plan = make_plan(*G[:3], int(config.time_samples_per_chunk), config=config, complete=True)
        params = make_params(*G[3:])
        chain = Pipeline([ToyGlobalSource(params, weight_arrays(plan)), ChimeDedisperser(params, unweighted_dd_variance=flag)])
        _expect_raise(exc, PipelineContext, chain, plan, match=match)

    # Chunks of another length than in the config.
    flag = bool(rng.integers(2))
    refused(RuntimeError, 'time_samples_per_chunk', G[:3] + (G[3] + 32, 0), config, flag)

    fp16 = config.clone()
    fp16.dtype = np.float16
    try:
        fp16.validate()
    except RuntimeError:
        pass
    else:
        refused(ValueError, 'float32', G, fp16, flag)

    # Weight cells that are not multiples of 32 samples. (Without the flag, test_chime_dedisperser() runs on such configs.)
    if small_weight_cells(config):
        refused(RuntimeError, 'wt_time_downsampling', G, config, True)


def test_chime_dedisperser_random(iteration=0, rng=None):
    """The wired test: test_chime_dedisperser() on a random small config, and a few more checks.

    The others are the weight expansion against to_gpu(), and what the constructor and the initialization refuse."""

    rng = _default_rng(rng)
    _test_weight_expansion(rng)

    (config, nchunks) = _draw_config(rng)
    _test_rejects(config, rng)
    test_chime_dedisperser(config, nchunks, batches=_random_num_beams(rng, config, nchunks), rng=rng)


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
    """average_rows() (chimefrb/ChimeTransferMatrix.py), by a plain loop over the rows.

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


def _draw_variance_config(rng):
    """A random config for test_unweighted_dd_variance(), and a number of chunks: returns (config, nchunks).

    It is a config from _draw_config(), whose weight cells were made longer by a random power of 2 (the same for all trees: validate()
    wants the ratios of their lengths to be 1 or 2). They have at least 32 samples of their tree, and at most the whole chunk.

    The length of the cells can change which stage-2 kernels are needed. If one isn't compiled, then the config is redrawn."""

    import cupy as cp

    while True:
        (config, nchunks) = _draw_config(rng, tspc_multiple=int(rng.choice([32, 1024])))
        trees = config.primary_trees
        cells = [(int(config.time_samples_per_chunk) >> i, int(t.wt_time_downsampling)) for (i, t) in enumerate(trees)]
        factors = [1 << k for k in range(14) if all((nt_ds % (n << k) == 0) and ((n << k) % 32 == 0) for (nt_ds, n) in cells)]
        if not factors:
            continue

        factor = [factors[0], factors[-1], int(rng.choice(factors))][rng.choice(3, p=[0.4, 0.1, 0.5])]
        for t in trees:
            t.wt_time_downsampling *= factor
        config.primary_trees = trees
        config.validate()

        try:
            GpuDedisperser(DedispersionPlan(config), cp.cuda.Device().id, unweighted_dd_variance=True)
        except RuntimeError as e:
            if 'Kernel not found in registry' not in str(e):
                raise
        else:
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
    rdd = ReferenceDedisperser(plan, sophistication=1)

    # The end of the dedispersed array of the chunks before, long enough for the longest kernel.
    history = [np.zeros(sb.shape[1:3] + (2 * int(tree.primary_tree.max_width),)) for (sb, tree) in zip(rdd.out_sb, cd.trees)]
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
        x = rng.normal(size=(1, G[1], nt)).astype(np.float32)
        chain.launch(cp.asarray(x), cp.zeros((1, 1, nt // 32), dtype=cp.uint32), ctx)
        np.asarray(rdd.input_array)[...] = x
        rdd.dedisperse(k, 0)

        for (i, tree) in enumerate(cd.trees):
            (ndm_wt, nt_wt, N, P) = weights[i].shape
            where = f'chunk {k}, tree {i}'
            sb = np.concatenate([history[i], np.asarray(rdd.out_sb[i])[0]], axis=2)
            history[i] = sb[:, :, -history[i].shape[2]:]
            if i in single:
                _check_single_weight(tree, int(cd.dd.Dcores[i]), sb, cp.asnumpy(ctx.get_global(f'coarse_snr_{i}'))[0], single[i], where)
                nsingle += 1

            got = cp.asnumpy(ctx.get_global(f'unweighted_dd_variance_{i}'))
            assert (got.shape, got.dtype) == ((1, ndm_wt, nt_wt, N, P), np.float32), (where, got.shape, got.dtype)

            # Some of the DM cells, since numpy is slow. The kernels have 9 * max_width samples in total.
            cost = 9 * int(tree.primary_tree.max_width) * sb.size / ndm_wt
            ncells = int(np.clip(MAX_CONVOLUTION / (nchunks * cd.ntrees) / cost, 1, ndm_wt))
            for d in rng.choice(ndm_wt, size=ncells, replace=False):
                diff = _max_rel(got[0, d], _variance_from_definition(tree, sb, d))       # NaN if 'got' has one
                assert diff <= VAR_EPS, (f'{where}: unweighted_dd_variance_{i}, DM cell {d} of {ndm_wt}: relative difference'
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


def test_chime_configs(config_dir, nchunks=8, batches=(1, 1, 1)):
    """test_chime_dedisperser() on the committed CHIME configs, by hand.

    'config_dir' is the directory with the dedispersion files (configs/chimefrb/ in the source tree,
    which is not packaged). First asserts that each file loads to the same config as the in-code
    copy in test_chime_dedisperser_kernels.py, so that the two cannot drift apart.

    Needs up to 18 GB of GPU memory with one beam, and 34 GB with batches=(1, 2, 2)."""

    import os
    from .test_chime_dedisperser_kernels import CHIME_CONFIG_YAML

    for (name, text) in CHIME_CONFIG_YAML.items():
        config = DedispersionConfig.from_yaml(os.path.join(config_dir, name))
        ref = DedispersionConfig.from_yaml_string(text)
        assert config.to_yaml_string() == ref.to_yaml_string(), \
            f'{name} differs from the in-code copy in test_chime_dedisperser_kernels.py'

        test_chime_dedisperser(config, nchunks, batches=batches)
        atomic_print(f'test_chime_configs: {name} passed')
