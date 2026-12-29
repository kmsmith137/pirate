"""Test of BonsaiSnrmapWeights, against its pieces run by hand in bonsai's order.

Dispatched from ``python -m pirate_frb test --cfrb``. Needs a GPU.

A random config and random arguments, as in test 1 of test_chime_running_weights.py. The chain is a toy transform that
creates the globals V and W, with random values, and then BonsaiSnrmapWeights. There is no dedisperser. The test creates the
globals output_variance_{i} in its place, launches a few prelude blocks and then the data blocks, and writes
random variances after every launch.

By hand, the four pieces (ChimeTreeAdapter, ChimeTransferMatrix, ChimeVarianceRingbuf, and one
ChimeVarianceEstimator per tree) run in bonsai's order: the whole update of block k, the prediction included,
is after block k. Everything must be EQUAL: each block's weights, its entry of the variance record, m, Omega and
vhat, since the same code runs on the same numbers.

The trigger mask has one exception. By hand, a row is masked where Omega = 0. The transform computes the
mask before m is known, from the stability of the predictions. The two are the same if m is positive
everywhere. Where m = 0, Omega is 0 too, so more rows can be masked by hand, but never fewer. (In real data, that
is a subband whose channels are all masked, and its output is 0 anyway.)

Also: the prelude launches change nothing; the last block is finished with finish_block(); and the errors.
"""

import numpy as np

from . import BonsaiSnrmapWeights, Pipeline, PipelineContext
from ..utils import atomic_print
from .ChimeTransferMatrix import ChimeTransferMatrix
from .ChimeTreeAdapter import ChimeTreeAdapter
from .ChimeVarianceEstimator import ChimeVarianceEstimator
from .ChimeVarianceRingbuf import ChimeVarianceRingbuf, make_delim, variance_record
from .test_chime_running_weights import _first_good, _random_rw_kwargs
from .test_pipeline import _expect_raise
from .testutils import ToyGlobalSource, default_rng as _default_rng, random_nt_postpadding


def toy_variance_source(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
    """In the place of a mask filler: a ToyGlobalSource for the globals V and W."""
    shape = (nbeams, nfreq, (nt_unpadded + nt_postpadding) // 32)
    return ToyGlobalSource(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, {'V': (shape, 'float32'), 'W': (shape, 'float32')})


def random_config_and_kwargs(rng):
    """A random config whose blocks are a multiple of 32 samples (a rule of GpuTransform), and arguments that
    BonsaiSnrmapWeights accepts."""
    from .test_chime_tree_adapter import _random_config

    for _ in range(500):
        config = _random_config(rng, gpu_valid=bool(rng.uniform() < 0.5))
        kw = _random_rw_kwargs(rng, config)
        if int(config.time_samples_per_chunk) % 32:
            continue
        try:
            ad = ChimeTreeAdapter(config, nclip0=kw['nclip0'])
            ChimeTransferMatrix(config, nfreq_bins=kw['nfreq_bins'], nbins=kw['nbins'], nclip=ad.nclip)
        except ValueError:
            continue     # a DM bin with no row of some subband, or too few DMs for the bins
        return (config, kw)
    raise RuntimeError('test_bonsai_snrmap_weights: no usable config in 500 draws')


def random_measured_variances(rng, base):
    """One block's output variances, one array per tree. 'base' is the list of the trees' typical values, shape (nrows,
    P). In a few percent of the trees and blocks, all of it is zero, or one profile (then m = 0 only in some
    elements)."""
    ret = []
    for b in base:
        a = b * rng.uniform(0.8, 1.25, size=b.shape)
        u = rng.uniform()
        if u < 0.03:
            a[:] = 0.0
        elif u < 0.06:
            a[:, int(rng.integers(b.shape[1]))] = 0.0
        ret.append(a)
    return ret


def _check_run(cp, rng):
    """One random run (see the module docstring). Returns a summary string."""

    (config, kw) = random_config_and_kwargs(rng)
    (nfreq, nt) = (int(config.get_total_nfreq()), int(config.time_samples_per_chunk))
    G = (1, nfreq, 1, nt, random_nt_postpadding(rng, max_words=4))         # nfreq_rfi doesn't matter
    nfb = kw['nfreq_bins']

    # By hand.
    ad = ChimeTreeAdapter(config, nclip0=kw['nclip0'])
    ctm = ChimeTransferMatrix(config, nfreq_bins=nfb, nbins=kw['nbins'], nclip=ad.nclip)
    vrb = ChimeVarianceRingbuf(ad.freq_lo, ad.freq_hi, nfb, nt_chunk=ad.nt_chunk, max_delay=ad.max_delay)
    est = [ChimeVarianceEstimator(ctm.T[i], vrb, **ad.estimator_kwargs(i)) for i in range(ad.ntrees)]

    # The chain, and what a driver does.
    source = toy_variance_source(*G)
    t = BonsaiSnrmapWeights(*G, config, **kw)
    chain = Pipeline([source, t])
    ctx = PipelineContext(chain)
    var_shapes = [(1, ctm.nrows[i], ad.wt_shapes[i][4]) for i in range(ad.ntrees)]
    for (i, shape) in enumerate(var_shapes):
        ctx.create_global(f'output_variance_{i}', shape, 'float64')
    ctx.allocate()
    (intensity, rfi_mask) = (cp.zeros((1, nfreq, G[3] + G[4]), dtype=cp.float32), cp.zeros((1, 1, (G[3] + G[4])//32), dtype=cp.uint32))
    assert (t.ntrees, t.nfreq_bins, t.nbins, t.nblocks, t.record) == (ad.ntrees, nfb, kw['nbins'], 0, None)

    # Long enough that the sweeps of every bin lie inside the run, plus a ring buffer of blocks and a few more, so
    # that stable runs and nonzero weights occur.
    nblocks = max(int(g.max()) for g in _first_good(ad, kw['nbins'])) + est[0].nt_max + int(rng.integers(2, 12))

    # V and W: typical values per channel, times a factor per record bin that varies as the record in
    # test_chime_running_weights.py: a random walk, with steps by a factor 3 and zeros.
    edges = make_delim(0, nfreq, nfb)
    walk = np.exp(np.cumsum(rng.normal(0.0, rng.uniform(0.0, 0.08), size=(nblocks, nfb)), axis=0))
    walk *= np.cumprod(np.where(rng.uniform(size=(nblocks, 1)) < 0.05, rng.choice([3.0, 1/3.0]), 1.0), axis=0)
    walk[rng.uniform(size=walk.shape) < 0.02] = 0.0
    walk = np.repeat(walk, np.diff(edges), axis=1)                         # (nblocks, nfreq)
    (V0, W0) = (rng.uniform(0.5, 2.0, size=nfreq), rng.uniform(size=nfreq))
    s = nt // 32 - 1                                                       # the segment that counts

    def random_VW():
        """Large values, which must have no effect, except in the segment that counts, which the caller sets."""
        return tuple(rng.uniform(10.0, 1000.0, size=(nfreq, (G[3] + G[4])//32)).astype(np.float32) for _ in range(2))

    def launch(iblock, is_prelude=False):
        (ctx.iblock, ctx.is_prelude) = (iblock, is_prelude)
        chain.launch(intensity, rfi_mask, ctx)

    # The prelude: nothing changes, and the globals are not written.
    for _ in range(int(rng.integers(0, 4))):
        (source.values['V'], source.values['W']) = random_VW()
        ctx.poison_for_test()
        launch(-1, is_prelude=True)
        assert (t.nblocks, t.vrb.nchunks, t.record) == (0, 0, None) and all(e.niter == 0 for e in t.estimators)
        for i in range(ad.ntrees):
            assert cp.isnan(ctx.get_global(f'snrmap_weights_{i}')).all() and (ctx.get_global(f'trigger_mask_{i}') == 0xff).all()
    _expect_raise(RuntimeError, t.finish_block, ctx, match='finish_block')

    base = [rng.uniform(0.5, 2.0, size=shape[1:]) * (rng.uniform(size=(shape[1], 1)) > 0.05) for shape in var_shapes]
    masks = None                # the previous block's trigger masks, from the transform
    (nonzero, nexceptions) = (0, 0)

    def check_finished(k):
        """Block k was finished: its m, Omega and vhat (in 'est' by hand), and the trigger mask."""
        nonlocal nexceptions
        for i in range(ad.ntrees):
            where = f'test_bonsai_snrmap_weights: block {k} of {nblocks}, tree {i} of {ad.ntrees}'
            assert np.array_equal(t.m[i], m[i]), f'{where}: m differs'
            assert np.array_equal(t.estimators[i].omega, est[i].omega), f'{where}: Omega differs'
            assert np.array_equal(t.estimators[i].vhat, est[i].vhat), f'{where}: vhat differs'

            want = ad.mask_rows(i, est[i])
            if np.all(m[i] > 0):
                assert np.array_equal(masks[i], want), f'{where}: the trigger masks differ'
            else:
                assert not np.any(masks[i] & ~want), f'{where}: a row is masked only by the transform'
                nexceptions += int(np.count_nonzero(want & ~masks[i]))

    for k in range(nblocks):
        (V, W) = random_VW()
        (V[:, s], W[:, s]) = (V0 * walk[k], W0)
        (source.values['V'], source.values['W']) = (V, W)

        if rng.uniform() < 0.05:
            # A wrong block index is refused, before anything changes.
            _expect_raise(RuntimeError, launch, k + int(rng.choice([-1, 1])), match='iblock')
        ctx.poison_for_test()
        launch(k)

        if k > 0:
            check_finished(k - 1)
        assert (t.nblocks, t.vrb.nchunks) == (k + 1, k + 1)
        vbar = variance_record(V[:, s], W[:, s], nfb)
        assert np.array_equal(t.record, vbar), f'test_bonsai_snrmap_weights: block {k}: the variance record differs'

        # The weights for block k are those from the update after block k-1, zeros for block 0.
        for i in range(ad.ntrees):
            (got, want) = (cp.asnumpy(ctx.get_global(f'snrmap_weights_{i}')), ad.weights(i, est[i]))
            assert (got.shape, got.dtype) == (want.shape, want.dtype) and np.array_equal(got, want), \
                f'test_bonsai_snrmap_weights: block {k} of {nblocks}, tree {i} of {ad.ntrees}: the weights differ'
            nonzero += int(np.any(got > 0))
        masks = [cp.asnumpy(ctx.get_global(f'trigger_mask_{i}'))[0] for i in range(ad.ntrees)]
        assert all(np.all(x <= 1) for x in masks)
        masks = [x.astype(bool) for x in masks]
        assert (k > 0) or all(np.all(x) for x in masks), 'test_bonsai_snrmap_weights: block 0 is not masked'

        # "Dedispersion", then the update by hand.
        var = [cp.asarray(x[None]) for x in random_measured_variances(rng, base)]
        for (i, x) in enumerate(var):
            ctx.get_global(f'output_variance_{i}')[...] = x
        vrb.push(vbar)
        m = [ctm.binned_mean_square(i, x, 1) for (i, x) in enumerate(var)]
        for (e, x) in zip(est, m):
            e.update(x)

    t.finish_block(ctx)
    check_finished(nblocks - 1)
    _expect_raise(RuntimeError, t.finish_block, ctx, match='finish_block')
    _expect_raise(RuntimeError, launch, nblocks, match='finish_block')

    return (f'{ad.ntrees} tree(s), subbands {list(config.frequency_subband_counts)}, {kw}, {nblocks} blocks,'
            f' {nonzero} (block, tree) pairs with nonzero weights, {nexceptions} rows masked only by hand, where m = 0')


def _check_errors(cp, rng):
    """The constructor's and the context's refusals, a bad measured variance, and bad weights."""

    (config, kw) = random_config_and_kwargs(rng)
    G = (1, int(config.get_total_nfreq()), 1, int(config.time_samples_per_chunk), 0)
    new = lambda: BonsaiSnrmapWeights(*G, config, **kw)

    for bad in ((2,) + G[1:], (1, 2*G[1]) + G[2:], G[:3] + (G[3] + 32, 0)):
        _expect_raise(ValueError, BonsaiSnrmapWeights, *bad, config, **kw, match='dedispersion config')

    # No mask filler; and nobody creates the measured variances.
    _expect_raise(RuntimeError, PipelineContext, Pipeline([new()]), match="'V'")
    _expect_raise(RuntimeError, PipelineContext(Pipeline([toy_variance_source(*G), new()])).allocate, match="'output_variance_0'")

    (intensity, rfi_mask) = (cp.zeros((1, G[1], G[3]), dtype=cp.float32), cp.zeros((1, 1, G[3]//32), dtype=cp.uint32))

    def new_chain():
        """Returns (BonsaiSnrmapWeights, its chain, the chain's context)."""
        (source, t) = (toy_variance_source(*G), new())
        source.values = {'V': np.ones(1), 'W': np.ones(1)}
        chain = Pipeline([source, t])
        ctx = PipelineContext(chain)
        for i in range(t.ntrees):
            ctx.create_global(f'output_variance_{i}', (1, t.transfer_matrix.nrows[i], t.adapter.wt_shapes[i][4]), 'float64')
        ctx.allocate()
        return (t, chain, ctx)

    # The caller doesn't set iblock; then a measured variance that is NaN or negative.
    (t, chain, ctx) = new_chain()
    _expect_raise(RuntimeError, chain.launch, intensity, rfi_mask, ctx, match='iblock')
    ctx.iblock = 0
    chain.launch(intensity, rfi_mask, ctx)
    for bad in (np.nan, -1.0):
        ctx.get_global('output_variance_0')[...] = bad
        _expect_raise(ValueError, t.finish_block, ctx, match="'output_variance_0'")
    ctx.get_global('output_variance_0')[...] = 1.0
    t.finish_block(ctx)

    # Weights that are not finite.
    (t, chain, ctx) = new_chain()
    ctx.iblock = 0
    t.adapter.weights = lambda i, est: np.full(t.adapter.wt_shapes[i], np.nan, dtype=np.float32)
    _expect_raise(RuntimeError, chain.launch, intensity, rfi_mask, ctx, match='negative, inf or nan')


def test_bonsai_snrmap_weights(iteration=0, rng=None):
    """One random run against the pieces by hand (see the module docstring); on iteration 0, also the errors."""
    import cupy as cp

    rng = _default_rng(rng)
    if iteration == 0:
        _check_errors(cp, rng)
    s = _check_run(cp, rng)
    if iteration == 0:
        atomic_print(f'    test_bonsai_snrmap_weights: {s}')
