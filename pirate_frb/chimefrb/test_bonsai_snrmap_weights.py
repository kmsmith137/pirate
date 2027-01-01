"""Tests of BonsaiSnrmapWeights.

Dispatched from ``python -m pirate_frb test --cfrb``. Needs a GPU. Two tests:

  1. Against its pieces, run by hand in bonsai's order (_test_against_pieces). A random config and random arguments
     (nfreq_bins, nbins, nclip0). The chain is a toy transform that creates the globals V and W, with random values,
     and then BonsaiSnrmapWeights. There is no dedisperser. In its place, another toy transform creates the globals
     unweighted_dd_variance_{i}, with random values. The test launches a few prelude chunks, and then the data chunks.

     By hand, the four pieces (ChimeTreeAdapter, ChimeTransferMatrix, ChimeVarianceRingbuf, and one
     ChimeVarianceEstimator per tree) run in bonsai's order: the whole update of chunk k, the prediction included,
     is after chunk k. Everything must be EQUAL: each chunk's weights, its entry of the variance record, m, Omega and
     vhat, since the same code runs on the same numbers.

     The trigger mask has one exception. By hand, a row is masked where Omega = 0. The transform computes the
     mask before m is known, from the stability of the predictions. The two are the same if m is positive
     everywhere. Where m = 0, Omega is 0 too, so more rows can be masked by hand, but never fewer. (In real data, that
     is a subband whose channels are all masked, and its output is 0 anyway.)

     Also: the prelude launches change nothing; the last chunk is finished with finish_chunk(); and the errors.

  2. On noise (_test_noise): the whole feedback loop, as in a real chain. The chain is a toy transform that
     creates the globals V and W, then BonsaiSnrmapWeights, then ChimeDedisperser, whose unweighted_dd_variance_{i}
     BonsaiSnrmapWeights reads in the next launch. A random small config (no early
     triggers, one zone, every tree's chunk at least MIN_NT_PER_WMAX times its widest
     profile), Gaussian noise with variance vbar[fbar] in every channel of the record's
     frequency bin fbar, and constant globals V = vbar[fbar] and W = 1: vbar has a slope of a factor 100
     across the band, in either direction, and in 30% of draws a run of zero bins. Once every Omega is a median over
     nt_max chunks whose sweeps see only the constant record, over NMEAS chunks:

       - exactly: vhat = T vbar in both brackets, and T vbar = E[m], the variance from
         compute_detrender_free_varfine() binned like m (the identity of ChimeTransferMatrix,
         since the variance is constant over each frequency bin); m = 0 where E[m] = 0 (a
         subband that sees only zero bins), and there the weights and nmsq are 0 too; no
         masked row if E[m] > 0 everywhere (otherwise the zero subband masks every row, as the
         rule says);
       - (a) the measurement against the prediction: the mean of m / E[m] is 1, for every DM
         bin, subband and profile, within NSIGMA standard errors;
       - (b) the normalization with the weights in force: the mean of nmsq - E[nmsq | w] is 0
         within NSIGMA standard errors, per weight element, where E[nmsq | w] is the mean over
         the element's rows of var_row * w^2, var_row from compute_detrender_free_varfine();
       - (c) Omega against the exact value E[m]^(-1/2) = (T vbar)^(-1/2): the median over
         chunks of Omega / E[m]^(-1/2) is within a multiple of s of 1, s being the measured
         scatter of m from chunk to chunk (OMEGA_C). (ChimeTreeAdapter.weights() turns Omega
         into the weights, as test 1 checks exactly.)

     (b) and (c) together say that nmsq converges to its expected value with the exact
     weights. They are separate because the running weights carry the estimator's own noise
     and bias: Omega is 1/sqrt of a median of 11 noisy m's, which is correlated over 11 chunks
     and biased (the median of a skewed distribution sits below its mean). (b) is then a clean
     test of independent chunks, and (c) bounds the estimator's error by its expected size. A constant record
     cancels out of a converged Omega (it is median(r) / sqrt(vhat) with r = sqrt(vhat / m)),
     so only the checks on vhat and m see the record.

MEASURED, by mutating the code: the iterations out of 20 (seed 137) in which test 2 alone fails. The record entry in the wrong
frequency order (vbar reversed): 17, by the exact check on vhat (with one frequency bin, it changes nothing). In average_rows(), the rows of the
next weight cell: 17; two subbands swapped: 14. In normalized_mean_square(), the weights not squared: 20. Since the noise is
stationary, a variance or a weight that is one chunk late is invisible in test 2. Test 1 detects it (20 of 20), and so
does test_chime_offline_dedisperser.py.
"""

import numpy as np

from . import BonsaiSnrmapWeights, Pipeline, PipelineContext
from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
from ..utils import atomic_print
from .ChimeDedisperser import ChimeDedisperser
from .ChimeRunWriter import normalized_mean_square
from .ChimeTransferMatrix import ChimeTransferMatrix
from .ChimeTreeAdapter import ChimeTreeAdapter
from .ChimeVarianceEstimator import ChimeVarianceEstimator
from .ChimeVarianceRingbuf import ChimeVarianceRingbuf, make_delim, variance_record
from .test_chime_transfer_matrix import random_nbins
from .test_pipeline import _expect_raise
from .testutils import ToyGlobalSource, default_rng as _default_rng, make_params, make_plan, merge_zones, random_nt_postpadding


def _random_rw_kwargs(rng, config):
    """Random arguments of BonsaiSnrmapWeights for 'config', which it accepts.

    They are nfreq_bins up to 16, nbins up to 8, nclip0 up to 32 (bonsai's values are the maxima). nclip0
    is at most the center of the last weight cell of tree 0, so that at least one DM bin is possible."""
    nfreq = int(config.get_total_nfreq())
    ndm0 = 1 << int(config.toplevel_tree_rank)
    nclip0 = int(rng.integers(0, min(32, ndm0 - int(config.primary_trees[0].wt_dm_downsampling)//2 - 1) + 1))
    return dict(nfreq_bins=int(rng.integers(1, min(16, nfreq) + 1)),
                nbins=random_nbins(rng, config, ChimeTreeAdapter(config, nclip0=nclip0).nclip), nclip0=nclip0)


def _first_good(ad, nbins):
    """The first chunk whose prediction is not affected by the startup, per tree and DM bin.

    It is the first chunk whose sweeps lie entirely after the end of chunk 0, where the record ramps up
    from zero (the record is constant after that, for a constant record). As in
    test_chime_variance_estimator._first_good(), with the DM offset."""
    ret = []
    for itree in range(ad.ntrees):
        kw = ad.estimator_kwargs(itree)
        edges = make_delim(kw['nclip'], kw['ndm'], nbins)
        x = (ad.nt_chunk / kw['dsfac'] + kw['t_pad'] + kw['dm_offset'] + edges[1:]) / kw['nt_iter']
        ret.append(np.ceil(x).astype(int))
    return ret


####################################   1. against the pieces   ####################################


def toy_variance_source(params, nfreq):
    """In the place of a mask filler: a ToyGlobalSource for the globals V and W, for one beam."""
    shape = (1, nfreq, (params.nt_unpadded + params.nt_postpadding) // 32)
    return ToyGlobalSource(params, {'V': (shape, 'float32'), 'W': (shape, 'float32')})


def toy_measured_variances(t):
    """In the place of a ChimeDedisperser: a ToyGlobalSource for the globals unweighted_dd_variance_{i} that 't' reads.

    't' is a BonsaiSnrmapWeights. It must come before the ToyGlobalSource in the chain, since its trees are only known after it was
    initialized."""
    return ToyGlobalSource(t.params, lambda: {f'unweighted_dd_variance_{i}': (t.adapter.wt_shapes[i], 'float32') for i in range(t.ntrees)})


def random_config_and_kwargs(rng):
    """A random config, and arguments that BonsaiSnrmapWeights accepts.

    Returns a config whose chunks are a multiple of 32 samples (a rule of PipelineTransform), and arguments
    that BonsaiSnrmapWeights accepts."""
    from .test_chime_tree_adapter import _random_config

    for _ in range(500):
        config = _random_config(rng, gpu_valid=bool(rng.uniform() < 0.5))
        if int(config.time_samples_per_chunk) % 32 == 0:
            return (config, _random_rw_kwargs(rng, config))
    raise RuntimeError('test_bonsai_snrmap_weights: no usable config in 500 draws')


def random_measured_variances(rng, base):
    """The globals unweighted_dd_variance_{i} of one chunk, with random values: one array per tree.

    'base' is the list of the trees' typical values, of the same shapes. In a few percent of the trees and
    chunks, all of it is zero, or one profile (then m = 0 only in some elements)."""
    ret = []
    for b in base:
        a = b * rng.uniform(0.8, 1.25, size=b.shape)
        u = rng.uniform()
        if u < 0.03:
            a[:] = 0.0
        elif u < 0.06:
            a[..., int(rng.integers(b.shape[-1]))] = 0.0
        ret.append(a.astype(np.float32))
    return ret


def _test_against_pieces(rng):
    """Test 1 (module docstring), one random run. Returns a summary string."""
    import cupy as cp

    (config, kw) = random_config_and_kwargs(rng)
    (nfreq, nt) = (int(config.get_total_nfreq()), int(config.time_samples_per_chunk))
    G = (1, nfreq, 1, nt, random_nt_postpadding(rng, max_words=4))         # nfreq_coarse doesn't matter
    nfb = kw['nfreq_bins']

    # By hand.
    ad = ChimeTreeAdapter(config, nclip0=kw['nclip0'])
    ctm = ChimeTransferMatrix(config, nfreq_bins=nfb, nbins=kw['nbins'], nclip=ad.nclip)
    vrb = ChimeVarianceRingbuf(ad.freq_lo, ad.freq_hi, nfb, nt_chunk=ad.nt_chunk, max_delay=ad.max_delay)
    est = [ChimeVarianceEstimator(ctm.T[i], vrb, **ad.estimator_kwargs(i)) for i in range(ad.ntrees)]

    # The chain. The values of 'measured' are NaN in the prelude, where nobody should read them.
    source = toy_variance_source(make_params(*G[3:]), nfreq)
    t = BonsaiSnrmapWeights(make_params(*G[3:]), **kw)
    measured = toy_measured_variances(t)
    chain = Pipeline([source, t, measured])
    ctx = PipelineContext(chain, make_plan(*G, config=config))
    measured.values = {name: np.nan for name in measured.arrays}
    var_shapes = [shape for (shape, _) in measured.arrays.values()]
    ctx.allocate()
    (intensity, rfi_mask) = (cp.zeros((1, nfreq, G[3] + G[4]), dtype=cp.float32), cp.zeros((1, 1, (G[3] + G[4])//32), dtype=cp.uint32))
    assert (t.ntrees, t.nfreq_bins, t.nbins, t.nchunks, t.record) == (ad.ntrees, nfb, kw['nbins'], 0, None)

    # Long enough that the sweeps of every bin lie inside the run, plus a ring buffer of chunks and a few more, so
    # that stable runs and nonzero weights occur.
    nchunks = max(int(g.max()) for g in _first_good(ad, kw['nbins'])) + est[0].nt_max + int(rng.integers(2, 12))

    # V and W: typical values per channel, times a factor per record bin that varies from chunk to chunk: a random
    # walk, with steps by a factor 3 and zeros.
    edges = make_delim(0, nfreq, nfb)
    walk = np.exp(np.cumsum(rng.normal(0.0, rng.uniform(0.0, 0.08), size=(nchunks, nfb)), axis=0))
    walk *= np.cumprod(np.where(rng.uniform(size=(nchunks, 1)) < 0.05, rng.choice([3.0, 1/3.0]), 1.0), axis=0)
    walk[rng.uniform(size=walk.shape) < 0.02] = 0.0
    walk = np.repeat(walk, np.diff(edges), axis=1)                         # (nchunks, nfreq)
    (V0, W0) = (rng.uniform(0.5, 2.0, size=nfreq), rng.uniform(size=nfreq))
    s = nt // 32 - 1                                                       # the vbin (32 samples) that counts

    def random_VW():
        """Large values, which must have no effect, except in the vbin that counts, which the caller sets."""
        return tuple(rng.uniform(10.0, 1000.0, size=(nfreq, (G[3] + G[4])//32)).astype(np.float32) for _ in range(2))

    def launch(ichunk, is_prelude=False):
        (ctx.ichunk, ctx.is_prelude) = (ichunk, is_prelude)
        chain.launch(intensity, rfi_mask, ctx)

    # The prelude: nothing changes, and the globals are not written.
    for _ in range(int(rng.integers(0, 4))):
        (source.values['V'], source.values['W']) = random_VW()
        ctx.poison_for_test()
        launch(-1, is_prelude=True)
        assert (t.nchunks, t.vrb.nchunks, t.record) == (0, 0, None) and all(e.niter == 0 for e in t.estimators)
        for i in range(ad.ntrees):
            assert cp.isnan(ctx.get_global(f'snrmap_weights_{i}')).all() and (ctx.get_global(f'trigger_mask_{i}') == 0xff).all()
    _expect_raise(RuntimeError, t.finish_chunk, ctx, match='finish_chunk')

    # In half of the trees, some of the (weight cell, subband) pairs are always 0. (If a DM bin has nothing else, then m = 0.)
    base = [rng.uniform(0.5, 2.0, size=shape) * (rng.uniform(size=shape[:4] + (1,)) > rng.choice([0, 0.05])) for shape in var_shapes]
    masks = None                # the previous chunk's trigger masks, from the transform
    (nonzero, nexceptions) = (0, 0)

    def check_finished(k):
        """Chunk k was finished: its m, Omega and vhat (in 'est' by hand), and the trigger mask."""
        nonlocal nexceptions
        for i in range(ad.ntrees):
            where = f'test_bonsai_snrmap_weights: chunk {k} of {nchunks}, tree {i} of {ad.ntrees}'
            assert np.array_equal(t.m[i], m[i]), f'{where}: m differs'
            assert np.array_equal(t.estimators[i].omega, est[i].omega), f'{where}: Omega differs'
            assert np.array_equal(t.estimators[i].vhat, est[i].vhat), f'{where}: vhat differs'

            want = ad.mask_rows(i, est[i])
            if np.all(m[i] > 0):
                assert np.array_equal(masks[i], want), f'{where}: the trigger masks differ'
            else:
                assert not np.any(masks[i] & ~want), f'{where}: a row is masked only by the transform'
                nexceptions += int(np.count_nonzero(want & ~masks[i]))

    for k in range(nchunks):
        (V, W) = random_VW()
        (V[:, s], W[:, s]) = (V0 * walk[k], W0)
        (source.values['V'], source.values['W']) = (V, W)
        var = [cp.asarray(x) for x in random_measured_variances(rng, base)]
        measured.values = {f'unweighted_dd_variance_{i}': x for (i, x) in enumerate(var)}

        if rng.uniform() < 0.05:
            # A wrong chunk index is refused, before anything changes.
            _expect_raise(RuntimeError, launch, k + int(rng.choice([-1, 1])), match='ichunk')
        ctx.poison_for_test()
        launch(k)

        if k > 0:
            check_finished(k - 1)
        assert (t.nchunks, t.vrb.nchunks) == (k + 1, k + 1)
        vbar = variance_record(V[:, s], W[:, s], nfb)
        assert np.array_equal(t.record, vbar), f'test_bonsai_snrmap_weights: chunk {k}: the variance record differs'

        # The weights for chunk k are those from the update after chunk k-1, zeros for chunk 0.
        for i in range(ad.ntrees):
            (got, want) = (cp.asnumpy(ctx.get_global(f'snrmap_weights_{i}')), ad.weights(i, est[i]))
            assert (got.shape, got.dtype) == (want.shape, want.dtype) and np.array_equal(got, want), \
                f'test_bonsai_snrmap_weights: chunk {k} of {nchunks}, tree {i} of {ad.ntrees}: the weights differ'
            nonzero += int(np.any(got > 0))
        masks = [cp.asnumpy(ctx.get_global(f'trigger_mask_{i}'))[0] for i in range(ad.ntrees)]
        assert all(np.all(x <= 1) for x in masks)
        masks = [x.astype(bool) for x in masks]
        assert (k > 0) or all(np.all(x) for x in masks), 'test_bonsai_snrmap_weights: chunk 0 is not masked'

        # The update by hand.
        vrb.push(vbar)
        m = [ctm.binned_mean_square(i, x) for (i, x) in enumerate(var)]
        for (e, x) in zip(est, m):
            e.update(x)

    t.finish_chunk(ctx)
    check_finished(nchunks - 1)
    _expect_raise(RuntimeError, t.finish_chunk, ctx, match='finish_chunk')
    _expect_raise(RuntimeError, launch, nchunks, match='finish_chunk')

    return (f'{ad.ntrees} tree(s), subbands {list(config.frequency_subband_counts)}, {kw}, {nchunks} chunks,'
            f' {nonzero} (chunk, tree) pairs with nonzero weights, {nexceptions} rows masked only by hand, where m = 0')


def _check_errors(rng):
    """The refusals of the initialization, a bad measured variance, and bad weights."""
    import cupy as cp

    (config, kw) = random_config_and_kwargs(rng)
    G = (1, int(config.get_total_nfreq()), 1, int(config.time_samples_per_chunk), 0)
    new = lambda: BonsaiSnrmapWeights(make_params(*G[3:]), **kw)

    for (exc, bad) in ((ValueError, (2,) + G[1:]), (RuntimeError, G[:3] + (G[3] + 32, 0))):
        t = BonsaiSnrmapWeights(make_params(*bad[3:]), **kw)
        _expect_raise(exc, PipelineContext, t, make_plan(bad[0], *G[1:4], config=config), match='dedispersion config')
    for bad in ('nfreq_bins', 'nbins'):
        _expect_raise(ValueError, BonsaiSnrmapWeights, make_params(*G[3:]), **{**kw, bad: 0}, match='positive')

    plan = make_plan(*G, config=config)

    # No mask filler; nobody creates the measured variances (a ChimeDedisperser without them: test_pipeline_files.py);
    # and they have a wrong shape or dtype.
    _expect_raise(RuntimeError, PipelineContext, Pipeline([new()]), plan, match="'V'")
    source = toy_variance_source(make_params(*G[3:]), G[1])
    _expect_raise(RuntimeError, PipelineContext, Pipeline([source, new()]), plan, match="'unweighted_dd_variance_0'")
    shape = ChimeTreeAdapter(config, nclip0=kw['nclip0']).wt_shapes[0]
    axis = int(rng.integers(1, 5))
    longer = shape[:axis] + (shape[axis] + 1,) + shape[axis+1:]
    for bad in ((longer, 'float32'), (shape[:2] + shape[3:], 'float32'), (shape, 'float64')):
        source = toy_variance_source(make_params(*G[3:]), G[1])
        measured = ToyGlobalSource(source.params, {'unweighted_dd_variance_0': bad})
        _expect_raise(RuntimeError, PipelineContext, Pipeline([source, new(), measured]), plan, match="'unweighted_dd_variance_0'")

    (intensity, rfi_mask) = (cp.zeros((1, G[1], G[3]), dtype=cp.float32), cp.zeros((1, 1, G[3]//32), dtype=cp.uint32))

    def new_chain():
        """Returns (BonsaiSnrmapWeights, its chain, the chain's context)."""
        (source, t) = (toy_variance_source(make_params(*G[3:]), G[1]), new())
        source.values = {'V': np.ones(1), 'W': np.ones(1)}
        measured = toy_measured_variances(t)
        chain = Pipeline([source, t, measured])
        ctx = PipelineContext(chain, plan)
        measured.values = {name: 1.0 for name in measured.arrays}
        ctx.allocate()
        return (t, chain, ctx)

    # The caller doesn't set ichunk; then a measured variance that is NaN or negative.
    (t, chain, ctx) = new_chain()
    _expect_raise(RuntimeError, chain.launch, intensity, rfi_mask, ctx, match='ichunk')
    ctx.ichunk = 0
    chain.launch(intensity, rfi_mask, ctx)
    for bad in (np.nan, -1.0):
        ctx.get_global('unweighted_dd_variance_0')[...] = bad
        _expect_raise(ValueError, t.finish_chunk, ctx, match="'unweighted_dd_variance_0'")
    ctx.get_global('unweighted_dd_variance_0')[...] = 1.0
    t.finish_chunk(ctx)

    # Weights that are not finite.
    (t, chain, ctx) = new_chain()
    ctx.ichunk = 0
    t.adapter.weights = lambda i, est: np.full(t.adapter.wt_shapes[i], np.nan, dtype=np.float32)
    _expect_raise(RuntimeError, chain.launch, intensity, rfi_mask, ctx, match='negative, inf or nan')


####################################   2. on noise   ####################################


# Float64, few terms: roundoff.
RTOL = 1.0e-12

# T vbar against E[m]: the same float64 sums of a few thousand terms, in different orders.
RTOL_SUM = 1.0e-10

# Cost cap: input samples per chunk times chunks, a proxy for the time of one draw.
MAX_INPUT_SAMPLES = 1 << 27

# The tolerance of checks (a) and (b), in standard errors of the mean over NMEAS chunks, the
# standard error estimated per element from the scatter of its per-chunk values. The per-chunk
# values are nearly independent: m depends on the chunk's own samples (MEASURED lag-1
# autocorrelation -0.02 over 5528 elements), and in (b) the weights' slow variation is taken out
# by the conditioning. MEASURED over 20 draws: z-scores with standard deviation 0.95 (a) and 1.02
# (b); over 300 draws, the largest |z| per draw is at most 4.6 (a) and 4.7 (b). A few hundred
# elements per draw, and a 6-sigma event of the t distribution with NMEAS-1 degrees of freedom is
# about 1e-7.
NSIGMA = 6.0

# Check (c), the estimator's own error: |median Omega / Omega_exact - 1| <= OMEGA_C * s + s^2,
# with s the measured relative scatter of m from chunk to chunk, per (DM bin, subband, profile).
# Omega = median_11(m)^(-1/2), so its relative error per chunk is about half that of a median of
# nt_max = 11 m's, 1.25 s / sqrt(11) / 2 = 0.19 s; the median of Omega over NMEAS = 64 chunks,
# correlated over 11, has about 6 independent values, so its standard error is about 0.1 s, and
# OMEGA_C is 6 of those. The s^2 term allows for the median's bias: the median of a skewed m sits
# below its mean, by about s^2/3 for a chi-square-like m. MEASURED over 400 draws (21000
# elements): s has median 0.06 and maximum 0.46; |median Omega / Omega_exact - 1| / s is at most
# 0.36 (99.9th percentile 0.29), and the left side over the right at most 0.56. (A fixed ceiling
# of 15% on the weights failed once in 20 draws, at 18% with s = 0.35: a draw whose m happened to
# sit 3 standard errors low over the measured chunks, in every DM bin at once, since the bins
# share the input.)
OMEGA_C = 0.6

# Chunks measured after convergence.
NMEAS = 64

# Each tree's samples per chunk, at least this many times its widest profile (max_width): a
# shorter chunk leaves m too few independent samples, its scatter s large, and check (c) loose
# (see OMEGA_C). CHIME's trees have 128.
MIN_NT_PER_WMAX = 16


def _draw_noise_case(rng):
    """A random case for _test_noise(): a small config, and the transforms built from it.

    Returns a config that ChimeDedisperser and BonsaiSnrmapWeights both accept, the arguments of
    BonsaiSnrmapWeights, the toy transform that creates V and W, the BonsaiSnrmapWeights, the chain of these two and a
    ChimeDedisperser, its context, and the convergence chunk c_conv: the first update
    after which every Omega is a median over nt_max chunks whose sweeps see only the constant
    record. Redrawn if the run is over budget."""

    for _ in range(200):
        config = DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=0, force_float32=True,
                                                no_host_mega_ringbuf=True, single_beam=True)
        config = merge_zones(config)
        plan = DedispersionPlan(config)
        if min(int(p.dd_rank) for p in plan.stage2_dd_kernel_params) < 3:
            continue
        if any(int(t.nt_ds) < MIN_NT_PER_WMAX * int(t.primary_tree.max_width) for t in plan.trees):
            continue

        kw = _random_rw_kwargs(rng, config)
        first_good = _first_good(ChimeTreeAdapter(config, nclip0=kw['nclip0']), kw['nbins'])
        nt_max = 11
        c_conv = max(int(g.max()) for g in first_good) + nt_max - 1
        nsamples = int(config.get_total_nfreq()) * int(config.time_samples_per_chunk)
        if nsamples * (c_conv + 1 + NMEAS) > MAX_INPUT_SAMPLES:
            continue

        G = (1, int(config.get_total_nfreq()), 1, int(config.time_samples_per_chunk), 0)
        try:
            source = toy_variance_source(make_params(*G[3:]), G[1])
            bsw = BonsaiSnrmapWeights(source.params, **kw)
            cd = ChimeDedisperser(source.params, unweighted_dd_variance=True)
            chain = Pipeline([source, bsw, cd])
            ctx = PipelineContext(chain, make_plan(*G, config=config, complete=True))
        except (RuntimeError, ValueError):
            continue
        assert bsw.estimators[0].nt_max == nt_max
        return (config, kw, source, bsw, chain, ctx, c_conv)

    raise RuntimeError('test_bonsai_snrmap_weights: no affordable config in 200 draws')


def _draw_record(rng, nfreq_bins):
    """The constant record entry, one variance per frequency bin, highest frequency first.

    It is a slope of a factor 100 across the band, in either direction, times a factor in [0.5, 1.5] per
    bin; in 30% of draws, a run of bins (not all of them) is zero, as masked channels are."""
    slope = np.linspace(0.0, 2.0, nfreq_bins) * rng.choice([-1, 1])
    vbar = 10.0 ** slope * rng.uniform(0.5, 1.5, size=nfreq_bins)
    if (nfreq_bins > 1) and (rng.uniform() < 0.3):
        n = int(rng.integers(1, nfreq_bins))
        a = int(rng.integers(0, nfreq_bins - n + 1))
        vbar[a:a+n] = 0.0
    return vbar


def _expected(config, bsw, sigma2):
    """The exact expectations on noise with a given variance per channel.

    The variance is sigma2[f] in channel f (highest frequency first, as ChimeDedisperser's input). 'bsw'
    is the BonsaiSnrmapWeights. Per tree: (m_exp, w_exact, nmsq_exp), where

    - m_exp, (nbins, N, P): E[m], the variance of each row from compute_detrender_free_varfine(),
      binned as ChimeTransferMatrix.binned_mean_square() bins them. If sigma2 is constant over
      each of the record's frequency bins, this is T vbar (ChimeTransferMatrix's identity);
      otherwise the record, which averages over the bins, only approximates it;
    - w_exact, (ndm_wt, N, P): ChimeTreeAdapter.weights() of Omega = m_exp^(-1/2) (0 where
      m_exp = 0), the converged weights of a noise-free estimator. (With a constant record, the
      record cancels from a converged Omega: it is median(r) / sqrt(vhat), with r = sqrt(vhat /
      m), so it tends to E[m]^(-1/2).);
    - nmsq_exp, (ndm_wt, N, P): E[nmsq] with the weights w_exact: the mean over the cell's rows of
      var_row * w_exact^2.

    """
    from ..fast_varmap import compute_detrender_free_varfine
    from .test_chime_dedisperser import _average_rows_by_hand

    ctm = bsw.transfer_matrix
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    varfine = compute_detrender_free_varfine(plan, np.ascontiguousarray(np.asarray(sigma2, dtype=np.float64)[::-1]))

    ret = []
    for (itree, tree) in enumerate(plan.trees):
        v = np.asarray(varfine[itree])                                        # (Dpf, M, P)
        mean = _average_rows_by_hand(tree, v.reshape(-1, v.shape[2]))         # (ndm_wt, N, P)
        m_exp = ctm.binned_mean_square(itree, mean[None, :, None])

        est = bsw.estimators[itree]
        scratch = ChimeVarianceEstimator(est.T, ChimeVarianceRingbuf(bsw.vrb.freq_lo, bsw.vrb.freq_hi, bsw.nfreq_bins,
                                                                      bsw.vrb.nt_chunk, capacity=3),
                                         **bsw.adapter.estimator_kwargs(itree))
        scratch.omega = np.divide(1.0, np.sqrt(m_exp), out=np.zeros_like(m_exp), where=(m_exp > 0))
        w_exact = bsw.adapter.weights(itree, scratch)[0, :, 0].astype(np.float64)    # (ndm_wt, N, P)
        ret.append((m_exp, w_exact, mean * w_exact**2))
    return ret


def _test_noise(rng):
    """Test 2 (module docstring): Gaussian noise through BonsaiSnrmapWeights and ChimeDedisperser.

    Returns a summary string."""
    import cupy as cp

    (config, kw, source, bsw, chain, ctx, c_conv) = _draw_noise_case(rng)
    vbar = _draw_record(rng, bsw.nfreq_bins).astype(np.float32)            # float32, as the global V
    sigma2 = np.repeat(vbar, np.diff(bsw.transfer_matrix.freq_bin_edges))  # highest frequency first
    exp = _expected(config, bsw, sigma2)
    nchunks = c_conv + 1 + NMEAS
    ntrees = bsw.ntrees

    # Per tree, over the NMEAS chunks after c_conv: the chunk's m, vhat and Omega, its nmsq, the weights in force
    # (which come from the previous chunk's Omega), and its trigger mask.
    rec = {key: [[] for _ in range(ntrees)] for key in ('m', 'vhat', 'nmsq', 'w', 'mask', 'omega')}

    source.values = {'V': sigma2[:, None], 'W': np.ones(1)}

    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        ctx.allocate()
        ctx.poison_for_test()
        crng = cp.random.RandomState(int(rng.integers(1 << 31)))
        rms = cp.asarray(np.sqrt(sigma2), dtype=cp.float32)[None, :, None]
        rfi_mask = cp.zeros((1, 1, bsw.nt_unpadded//32), dtype=cp.uint32)

        def record_estimator():
            """The results of the last finished chunk."""
            for i in range(ntrees):
                rec['m'][i].append(bsw.m[i])
                rec['vhat'][i].append(bsw.estimators[i].vhat)
                rec['omega'][i].append(bsw.estimators[i].omega)

        for c in range(nchunks):
            ctx.ichunk = c
            chain.launch(crng.standard_normal((1, bsw.nfreq, bsw.nt_unpadded), dtype=cp.float32) * rms, rfi_mask, ctx)
            if c - 1 > c_conv:
                record_estimator()                 # chunk c-1
            if c > c_conv:
                for i in range(ntrees):
                    (var, w) = (ctx.get_global(f'unweighted_dd_variance_{i}'), ctx.get_global(f'snrmap_weights_{i}'))
                    rec['nmsq'][i].append(cp.asnumpy(normalized_mean_square(var, w)))
                    rec['w'][i].append(cp.asnumpy(w[0, :, 0]).astype(np.float64))
                    rec['mask'][i].append(cp.asnumpy(ctx.get_global(f'trigger_mask_{i}')[0]))
        bsw.finish_chunk(ctx)
        record_estimator()

    worst = dict(a=0.0, b=0.0, c=0.0)
    for i in range(ntrees):
        (m_exp, w_exact, nmsq_exp) = exp[i]
        vpred = np.einsum('fbsp,f->bsp', bsw.estimators[i].T, vbar)
        where = (f'tree {i} of {ntrees}, subbands {list(config.frequency_subband_counts)}, {kw},'
                 f' nt_in={int(config.time_samples_per_chunk)}')
        (m, vhat, nmsq, w, mask, om) = (np.array(rec[key][i]) for key in ('m', 'vhat', 'nmsq', 'w', 'mask', 'omega'))
        live = (m_exp > 0)

        # Exact: the prediction is T vbar in both brackets, which is E[m] (sigma2 is constant
        # over each frequency bin); where it is 0, so is m (a subband that sees only
        # zero-variance bins), and the weights.
        assert np.allclose(vpred, m_exp, rtol=RTOL_SUM, atol=0), f'{where}: T vbar is not E[m]'
        for k in range(2):
            assert np.allclose(vhat[..., k], vpred[None], rtol=RTOL, atol=0), f'{where}: vhat is not T vbar'
        assert np.all(m[:, ~live] == 0), f'{where}: m != 0 where E[m] = 0'
        assert np.all(w[:, w_exact == 0] == 0) and np.all(nmsq[:, nmsq_exp == 0] == 0), \
            f'{where}: nonzero weights or nmsq where the exact weights are 0'
        if np.all(live):
            assert not np.any(mask), f'{where}: masked rows after convergence'

        # (a) The measurement against its expectation, which is also the prediction.
        if np.any(live):
            x = m[:, live] / m_exp[live]
            z = (x.mean(axis=0) - 1.0) / (x.std(axis=0, ddof=1) / np.sqrt(NMEAS))
            worst['a'] = max(worst['a'], float(np.abs(z).max()))
            assert np.all(np.abs(z) <= NSIGMA), (f'{where}: the mean of m / E[m] differs from 1 by {np.abs(z).max():.1f}'
                                                 f' sigma (> {NSIGMA}); e.g. {x.mean(axis=0)[np.argmax(np.abs(z))]:.4f}')

        # (b) nmsq against its expectation with the weights in force.
        ok = (w_exact > 0)
        if np.any(ok):
            d = nmsq[:, ok] - nmsq_exp[ok] * (w[:, ok] / w_exact[ok])**2
            z = d.mean(axis=0) / np.maximum(d.std(axis=0, ddof=1) / np.sqrt(NMEAS), 1e-300)
            worst['b'] = max(worst['b'], float(np.abs(z).max()))
            assert np.all(np.abs(z) <= NSIGMA), f'{where}: nmsq differs from its expectation by {np.abs(z).max():.1f} sigma (> {NSIGMA})'

        # (c) Omega against the exact value, E[m]^(-1/2), within a multiple of the measured
        # scatter of m (see OMEGA_C).
        if np.any(live):
            q = np.abs(np.median(om[:, live] * np.sqrt(m_exp[live]), axis=0) - 1.0)
            sm = x.std(axis=0)
            r = q / (OMEGA_C * sm + sm**2)
            worst['c'] = max(worst['c'], float(r.max()))
            j = int(np.argmax(r))
            assert np.all(r <= 1.0), (f'{where}: the median of Omega is {q[j]:.1%} from the exact value, beyond'
                                      f' {OMEGA_C} s + s^2 = {OMEGA_C * sm[j] + sm[j]**2:.1%} (s = {sm[j]:.3f}, the scatter of m)')

    return (f'{ntrees} tree(s), subbands {list(config.frequency_subband_counts)}, {kw}, nt_in={int(config.time_samples_per_chunk)},'
            f' {c_conv + 1} + {NMEAS} chunks: worst |z| (a) {worst["a"]:.2f}, (b) {worst["b"]:.2f}, (c) {worst["c"]:.2f} of the'
            f' tolerance')


def test_bonsai_snrmap_weights(iteration=0, rng=None):
    """One random draw of each test in the module docstring; on iteration 0, also the errors."""

    rng = _default_rng(rng)
    if iteration == 0:
        _check_errors(rng)
    s1 = _test_against_pieces(rng)
    s2 = _test_noise(rng)
    if iteration == 0:
        atomic_print(f'    test_bonsai_snrmap_weights: against the pieces: {s1}')
        atomic_print(f'    test_bonsai_snrmap_weights: on noise: {s2}')
