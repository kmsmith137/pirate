"""Tests of ChimeRunningWeights, and of BonsaiSnrmapWeights with ChimeDedisperser.

Dispatched from ``python -m pirate_frb test --cfrb``. Needs a GPU. Two tests:

  1. Against its pieces (_test_against_pieces): ChimeRunningWeights against the per-chunk loop
     written out with the four classes it holds (ChimeTreeAdapter, ChimeTransferMatrix,
     ChimeVarianceRingbuf, one ChimeVarianceEstimator per tree), on a random config and
     random arguments (nfreq_bins, nbins, nclip0), over a random run of record entries and output
     variances with drifts, steps and zeros, the variances numpy or (30%) cupy. Every output must be
     EQUAL at every chunk: the weights, the mask rows, m, and each estimator's Omega and vhat.
     The two sides run the same code on the same inputs, so any difference is in the wiring.
     Also: the outputs before the first update (zero weights, every row masked, m = 0), that
     an update leaves the previous outputs unchanged, and that bad arguments raise and change
     nothing.

  2. On noise (_test_noise): the whole feedback loop, as in a real chain. The chain is a toy transform that
     creates the globals V and W, then BonsaiSnrmapWeights, then ChimeDedisperser, whose output variance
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

MEASURED, 20 iterations of test 2 after seed_rngs(137): with the record entry in the wrong frequency order (vbar
reversed), 19 fail, by the exact check on vhat. Since the noise is stationary, a variance or a weight that is one block
late is invisible here. test_chime_offline_dedisperser.py detects that.
"""

import numpy as np

from . import BonsaiSnrmapWeights, Pipeline
from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
from ..utils import atomic_print
from .ChimeDedisperser import ChimeDedisperser, normalized_mean_square
from .ChimeRunningWeights import ChimeRunningWeights
from .ChimeTransferMatrix import ChimeTransferMatrix
from .ChimeTreeAdapter import ChimeTreeAdapter
from .ChimeVarianceEstimator import ChimeVarianceEstimator
from .ChimeVarianceRingbuf import ChimeVarianceRingbuf, make_delim
from .testutils import ToyGlobalSource, default_rng as _default_rng, make_context


def _expect_raise(exc, f, *args, **kwds):
    try:
        f(*args, **kwds)
    except exc:
        return
    raise AssertionError(f'expected {getattr(f, "__name__", f)}() to raise {exc.__name__}')


def _merge_zones(config):
    """make_random() draws up to five frequency zones; ChimeTreeAdapter needs one. Merging them
    into one with the same channel count and band edges changes no tree."""
    config.zone_nfreq = [int(sum(config.zone_nfreq))]
    config.zone_freq_edges = [float(config.zone_freq_edges[0]), float(config.zone_freq_edges[-1])]
    config.validate()
    return config


def _random_rw_kwargs(rng, config):
    """Random arguments of ChimeRunningWeights for 'config': nfreq_bins up to 16, nbins up to 8,
    nclip0 up to 32 (bonsai's values are the maxima)."""
    nfreq = int(config.get_total_nfreq())
    ndm0 = 1 << int(config.toplevel_tree_rank)
    return dict(nfreq_bins=int(rng.integers(1, min(16, nfreq) + 1)), nbins=int(rng.integers(1, 9)),
                nclip0=int(rng.integers(0, min(32, ndm0 - 1) + 1)))


def _first_good(ad, nbins):
    """Per tree, per DM bin: the first chunk whose sweeps lie entirely after the end of chunk 0,
    where the record ramps up from zero (the record is constant after that, for a constant
    record). As in test_chime_variance_estimator._first_good(), with the DM offset."""
    ret = []
    for itree in range(ad.ntrees):
        kw = ad.estimator_kwargs(itree)
        edges = make_delim(kw['nclip'], kw['ndm'], nbins)
        x = (ad.nt_chunk / kw['dsfac'] + kw['t_pad'] + kw['dm_offset'] + edges[1:]) / kw['nt_iter']
        ret.append(np.ceil(x).astype(int))
    return ret


####################################   1. against the pieces   ####################################


def _test_against_pieces(rng):
    """Test 1 (module docstring). Returns a summary string."""
    import cupy as cp
    from .test_chime_tree_adapter import _random_config

    for _ in range(100):
        config = _random_config(rng, gpu_valid=bool(rng.uniform() < 0.5))
        kw = _random_rw_kwargs(rng, config)
        try:
            rw = ChimeRunningWeights(config, **kw)
        except ValueError:
            continue     # a DM bin with no row of some subband, or too few DMs for the bins
        break
    else:
        raise RuntimeError('test_chime_running_weights: no usable config in 100 draws')

    # The pieces, as in ChimeTreeAdapter's class docstring.
    ad = ChimeTreeAdapter(config, nclip0=kw['nclip0'])
    ctm = ChimeTransferMatrix(config, nfreq_bins=kw['nfreq_bins'], nbins=kw['nbins'], nclip=ad.nclip)
    vrb = ChimeVarianceRingbuf(ad.freq_lo, ad.freq_hi, kw['nfreq_bins'], nt_chunk=ad.nt_chunk, max_delay=ad.max_delay)
    est = [ChimeVarianceEstimator(ctm.T[i], vrb, **ad.estimator_kwargs(i)) for i in range(ad.ntrees)]
    plan = DedispersionPlan(config)
    trees = plan.trees

    assert (rw.ntrees, rw.nfreq_bins, rw.nbins, rw.nchunks) == (ad.ntrees, kw['nfreq_bins'], kw['nbins'], 0)
    for i in range(ad.ntrees):
        assert np.array_equal(rw.transfer_matrix.T[i], ctm.T[i]), f'tree {i}: T differs'
        (w, mr, m) = (rw.weights[i], rw.mask_rows[i], rw.m[i])
        assert (w.shape, w.dtype) == (ad.wt_shapes[i], np.float32) and np.all(w == 0), f'tree {i}: initial weights'
        assert (mr.shape, mr.dtype) == ((int(trees[i].ndm_out),), bool) and np.all(mr), f'tree {i}: initial mask rows'
        assert m.shape == est[i].omega.shape and np.all(m == 0), f'tree {i}: initial m'

    # The run: long enough that the sweeps of every bin lie inside it, plus a ring buffer of
    # chunks and a few more, so that stable runs and nonzero weights occur.
    first_good = _first_good(ad, kw['nbins'])
    nchunks = max(int(g.max()) for g in first_good) + est[0].nt_max + int(rng.integers(2, 12))
    nfb = kw['nfreq_bins']

    # Record entries: a random walk, steps by a factor 3 (which break the stable runs), and
    # zeros (as in test_chime_variance_estimator._check_scaling()).
    sigma = rng.uniform(0.0, 0.08)
    rec = np.exp(np.cumsum(rng.normal(0.0, sigma, size=(nchunks, nfb)), axis=0)) * rng.uniform(0.5, 2.0, size=nfb)
    rec *= np.cumprod(np.where(rng.uniform(size=(nchunks, 1)) < 0.05, rng.choice([3.0, 1/3.0]), 1.0), axis=0)
    rec[rng.uniform(size=rec.shape) < 0.02] = 0.0

    # The output variances: random positive rows with steps in time, zero rows, and in some chunks a tree whose
    # variances are zero (m = 0, "no data"). numpy or cupy (reduced on the GPU), the same for both sides.
    use_cupy = bool(rng.uniform() < 0.3)
    xp = cp if use_cupy else np
    shapes = [tuple(ctm._shapes[i]) for i in range(ad.ntrees)]       # (Dpf, M, N, P)
    base = [rng.uniform(0.5, 2.0, size=(1, D*M, P)) for (D, M, N, P) in shapes]
    for b in base:
        b[0, rng.uniform(size=b.shape[1]) < 0.05, :] = 0.0

    nonzero = 0
    for c in range(nchunks):
        var = []
        for i in range(ad.ntrees):
            a = base[i] * rng.uniform(0.8, 1.25, size=base[i].shape)
            if rng.uniform() < 0.03:
                a = 0.0 * a
            var.append(xp.asarray(a))

        # Earlier outputs are new arrays, which an update does not change.
        prev = [(rw.weights[i], rw.mask_rows[i], rw.m[i]) for i in range(ad.ntrees)]
        prev_copy = [tuple(np.array(x) for x in p) for p in prev]

        if c == 0:
            # Bad arguments raise, and change nothing.
            _expect_raise(ValueError, rw.update, rec[c][:-1] if (nfb > 1) else np.zeros(2), var)
            _expect_raise(ValueError, rw.update, -1.0 - rec[c], var)
            _expect_raise(ValueError, rw.update, rec[c], var[:-1])
            _expect_raise(ValueError, rw.update, rec[c], [-1.0 - a for a in var])
            assert (rw.nchunks, rw.vrb.nchunks) == (0, 0) and all(e.niter == 0 for e in rw.estimators)

        rw.update(rec[c], var)

        vrb.push(rec[c])
        for i in range(ad.ntrees):
            m = ctm.binned_mean_square(i, var[i], 1)
            est[i].update(m)
            where = f'chunk {c} of {nchunks}, tree {i} of {ad.ntrees}, {"cupy" if use_cupy else "numpy"} variances'
            assert np.array_equal(rw.m[i], m), f'{where}: m differs'
            assert np.array_equal(rw.estimators[i].vhat, est[i].vhat), f'{where}: vhat differs'
            assert np.array_equal(rw.estimators[i].omega, est[i].omega), f'{where}: Omega differs'
            assert np.array_equal(rw.weights[i], ad.weights(i, est[i])), f'{where}: weights differ'
            assert np.array_equal(rw.mask_rows[i], ad.mask_rows(i, est[i])), f'{where}: mask rows differ'
            assert all(np.array_equal(x, y) for (x, y) in zip(prev[i], prev_copy[i])), f'{where}: an update changed an earlier output'
            nonzero += int(np.any(est[i].omega > 0))
        assert (rw.nchunks, rw.vrb.nchunks) == (c + 1, c + 1)

    return (f'{ad.ntrees} tree(s), subbands {list(config.frequency_subband_counts)}, {kw}, {nchunks} chunks,'
            f' {"cupy" if use_cupy else "numpy"} variances, {nonzero} (chunk, tree) pairs with Omega > 0')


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
    """A random small config that ChimeDedisperser and BonsaiSnrmapWeights both accept, the arguments of
    BonsaiSnrmapWeights, the two transforms, and the convergence chunk c_conv: the first update after which
    every Omega is a median over nt_max chunks whose sweeps see only the constant record.
    Redrawn if the run is over budget."""

    for _ in range(200):
        config = DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=0, force_float32=True,
                                                no_host_mega_ringbuf=True, single_beam=True)
        config = _merge_zones(config)
        plan = DedispersionPlan(config)
        if min(int(p.dd_rank) for p in plan.stage2_dd_kernel_params) < 3:
            continue
        if any(int(t.nt_ds) < MIN_NT_PER_WMAX * int(t.primary_tree.max_width) for t in plan.trees):
            continue

        kw = _random_rw_kwargs(rng, config)
        try:
            ad = ChimeTreeAdapter(config, nclip0=kw['nclip0'])
            first_good = _first_good(ad, kw['nbins'])
        except ValueError:
            continue
        nt_max = 11
        c_conv = max(int(g.max()) for g in first_good) + nt_max - 1
        nsamples = int(config.get_total_nfreq()) * int(config.time_samples_per_chunk)
        if nsamples * (c_conv + 1 + NMEAS) > MAX_INPUT_SAMPLES:
            continue

        G = (1, int(config.get_total_nfreq()), 1, int(config.time_samples_per_chunk), 0)
        try:
            cd = ChimeDedisperser(*G, config)
            bsw = BonsaiSnrmapWeights(*G, config, **kw)
        except (RuntimeError, ValueError):
            continue
        assert bsw.estimators[0].nt_max == nt_max
        return (config, kw, bsw, cd, c_conv)

    raise RuntimeError('test_chime_running_weights: no affordable config in 200 draws')


def _draw_record(rng, nfreq_bins):
    """The constant record entry, one variance per frequency bin, highest frequency first: a
    slope of a factor 100 across the band, in either direction, times a factor in [0.5, 1.5]
    per bin; in 30% of draws, a run of bins (not all of them) is zero, as masked channels are."""
    slope = np.linspace(0.0, 2.0, nfreq_bins) * rng.choice([-1, 1])
    vbar = 10.0 ** slope * rng.uniform(0.5, 1.5, size=nfreq_bins)
    if (nfreq_bins > 1) and (rng.uniform() < 0.3):
        n = int(rng.integers(1, nfreq_bins))
        a = int(rng.integers(0, nfreq_bins - n + 1))
        vbar[a:a+n] = 0.0
    return vbar


def _expected(config, bsw, sigma2):
    """The exact expectations on noise with variance sigma2[f] in channel f (highest frequency
    first, as ChimeDedisperser's input). 'bsw' is the BonsaiSnrmapWeights. Per tree: (m_exp, w_exact, nmsq_exp), where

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
    from .test_chime_dedisperser import _row_cells

    ctm = bsw.transfer_matrix
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    varfine = compute_detrender_free_varfine(plan, np.ascontiguousarray(np.asarray(sigma2, dtype=np.float64)[::-1]))

    ret = []
    for (itree, tree) in enumerate(plan.trees):
        (N, P) = (int(tree.frequency_subbands.N), int(tree.nprofiles))
        (Dpf, M, ndm_wt, cells) = _row_cells(tree)
        v = np.asarray(varfine[itree]).reshape(Dpf, M, P)
        m_exp = ctm.binned_mean_square(itree, v.reshape(Dpf * M, P), 1)

        est = bsw.estimators[itree]
        scratch = ChimeVarianceEstimator(est.T, ChimeVarianceRingbuf(bsw.vrb.freq_lo, bsw.vrb.freq_hi, bsw.nfreq_bins,
                                                                      bsw.vrb.nt_chunk, capacity=3),
                                         **bsw.adapter.estimator_kwargs(itree))
        scratch.omega = np.divide(1.0, np.sqrt(m_exp), out=np.zeros_like(m_exp), where=(m_exp > 0))
        w_exact = bsw.adapter.weights(itree, scratch)[0, :, 0].astype(np.float64)    # (ndm_wt, N, P)

        cell_sum = np.zeros((ndm_wt, N, P))
        cell_n = np.zeros((ndm_wt, N))
        for c in range(Dpf):
            for mu in range(M):
                (d, n) = cells[c][mu]
                cell_sum[d, n] += v[c, mu]
                cell_n[d, n] += 1
        mean = cell_sum / cell_n[:, :, None]                                  # (ndm_wt, N, P)
        ret.append((m_exp, w_exact, mean * w_exact**2))
    return ret


def _test_noise(rng):
    """Test 2: Gaussian noise through BonsaiSnrmapWeights and ChimeDedisperser. See the module docstring.
    Returns a summary string."""
    import cupy as cp

    (config, kw, bsw, cd, c_conv) = _draw_noise_case(rng)
    vbar = _draw_record(rng, bsw.nfreq_bins).astype(np.float32)            # float32, as the global V
    sigma2 = np.repeat(vbar, np.diff(bsw.transfer_matrix.freq_bin_edges))  # highest frequency first
    exp = _expected(config, bsw, sigma2)
    nchunks = c_conv + 1 + NMEAS
    ntrees = bsw.ntrees

    # Per tree, over the NMEAS chunks after c_conv: the chunk's m, vhat and Omega, its nmsq, the weights in force
    # (which come from the previous chunk's Omega), and its trigger mask.
    rec = {key: [[] for _ in range(ntrees)] for key in ('m', 'vhat', 'nmsq', 'w', 'mask', 'omega')}

    G = (1, bsw.nfreq, 1, bsw.nt_unpadded, 0)
    source = ToyGlobalSource(*G, {name: ((1, bsw.nfreq, bsw.nt_unpadded//32), 'float32') for name in ('V', 'W')})
    source.values = {'V': sigma2[:, None], 'W': np.ones(1)}
    chain = Pipeline([source, bsw, cd])

    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        ctx = make_context(chain)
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
            ctx.iblock = c
            chain.launch(crng.standard_normal((1, bsw.nfreq, bsw.nt_unpadded), dtype=cp.float32) * rms, rfi_mask, ctx)
            if c - 1 > c_conv:
                record_estimator()                 # chunk c-1
            if c > c_conv:
                for (i, tree) in enumerate(cd.trees):
                    (var, w) = (ctx.get_global(f'output_variance_{i}'), ctx.get_global(f'snrmap_weights_{i}'))
                    rec['nmsq'][i].append(cp.asnumpy(normalized_mean_square(tree, var, w)))
                    rec['w'][i].append(cp.asnumpy(w[0, :, 0]).astype(np.float64))
                    rec['mask'][i].append(cp.asnumpy(ctx.get_global(f'trigger_mask_{i}')[0]))
        bsw.finish_block(ctx)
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


def test_chime_running_weights(iteration=0, rng=None):
    """One random draw of each test in the module docstring."""
    rng = _default_rng(rng)
    s1 = _test_against_pieces(rng)
    s2 = _test_noise(rng)
    atomic_print(f'test_chime_running_weights: against the pieces: {s1}')
    atomic_print(f'test_chime_running_weights: on noise: {s2}')
