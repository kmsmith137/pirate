"""Randomized unit tests for ChimeTreeAdapter.

They also test the dm_offset argument of ChimeVarianceEstimator, which the adapter relies on.

Dispatched from ``python -m pirate_frb test --cfrb``. Four tests, each of one piece of the
adapter's conventions (see the ChimeTreeAdapter class docstring):

  1. The offset, against a shifted tree (_test_offset_twin): an estimator with dm_offset = k
     against a twin whose DM indices start k lower, with nclip raised by k. This ties the
     offset to the code path with offset 0, which bonsai checked (the stage-2 spot checks).
  2. The conventions, through ReferenceDedisperser (_test_conventions): a one-hot in the tree
     domain comes out where the adapter's dsfac and dm_offset, and "output time = arrival at
     the bottom of the band", say it should.
  3. Startup (_test_startup): the first chunk in which the estimator predicts a DM bin,
     against DedispersionPlan.compute_steady_state_it0(). This is what t_pad is chosen for.
  4. Weights and mask (_test_weights_and_mask): weights() and mask_rows() against plain loops
     over cells and rows, which do not use trigger_mask()'s range mapping.

MEASURED, by mutating the code by hand (monkeypatched, 20 iterations after seed_rngs(137)): the
iterations that fail, and in which test.

  - dm_offset dropped from ndm_valid in ChimeVarianceEstimator._update_vbuf(): 18 (test 1; also
    9 in test 3). The other two drew k = 0, where the mutation changes nothing.
  - dm_offset dropped from the sweeps (ns_d) in _update_vbuf(): 18 (test 1), likewise.
  - t_pad = 0 in the adapter: 16 (test 3). It shows only where a bin edge falls within 4*Wmax
    samples below a chunk boundary (see _test_startup()).
  - dsfac off by a factor 2 in the adapter: 20 (test 2, and test 3).
  - weights() at the cell's first DM index instead of its centre: 20 (test 4).
  - P and N swapped in weights() (each cell's (N, P) block filled in (P, N) order): 20 (test 4).
  - mask_rows() reducing over profiles only (subband 0's flags): 20 (test 4).
"""

import numpy as np

from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan, ReferenceDedisperser
from ..utils import atomic_print
from .ChimeTreeAdapter import ChimeTreeAdapter
from .ChimeVarianceEstimator import ChimeVarianceEstimator
from .ChimeVarianceRingbuf import ChimeVarianceRingbuf
from .testutils import default_rng as _default_rng


# Float64 throughout, and nothing is summed over many terms: roundoff.
RTOL = 1.0e-12

# Cost cap for test 2, on (tree-domain channels) x (samples per chunk) x (chunks), a proxy for
# ReferenceDedisperser's time, which is single-threaded. MEASURED: at this cap, about 0.1 s
# per draw, at most about 1 s.
MAX_INPUT_SAMPLES = 1 << 22


def _expect_raise(exc, f, *args, **kwds):
    try:
        f(*args, **kwds)
    except exc:
        return
    raise AssertionError(f'expected {getattr(f, "__name__", f)}() to raise {exc.__name__}')


def _random_config(rng, max_toplevel_rank=8, gpu_valid=True, single_beam=True):
    """A random DedispersionConfig that ChimeTreeAdapter accepts.

    It has no early triggers, and one frequency zone. make_random() draws up to five zones; they are
    merged into one with the same channel count and band edges, which changes no tree.

    (The config is drawn by DedispersionConfig.make_random(), from the C++ RNG.)
    """
    config = DedispersionConfig.make_random(max_toplevel_rank=max_toplevel_rank, max_early_triggers=0,
                                            single_beam=single_beam, gpu_valid=gpu_valid)
    config.zone_nfreq = config.zone_nfreq_coarse = [int(sum(config.zone_nfreq))]
    config.zone_freq_edges = [float(config.zone_freq_edges[0]), float(config.zone_freq_edges[-1])]
    config.validate()
    return config


def _random_nclip0(rng, config):
    """nclip0 for ChimeTreeAdapter: up to bonsai's 32, and below the base tree's ndm."""
    return int(rng.integers(0, min(32, (1 << int(config.toplevel_tree_rank)) - 1) + 1))


def _random_estimator(rng, ad, itree, *, nfreq_bins=None, nbins=None):
    """An estimator for tree 'itree' of adapter 'ad', with its own record and a random T.

    The tests here do not depend on what T is. Returns (est, vrb)."""
    (_, _, _, N, P) = ad.wt_shapes[itree]
    kw = ad.estimator_kwargs(itree)
    nfb = int(rng.integers(1, 17)) if (nfreq_bins is None) else nfreq_bins
    if nbins is None:
        nbins = int(rng.integers(1, min(9, kw['ndm'] - kw['nclip']) + 1))

    vrb = ChimeVarianceRingbuf(ad.freq_lo, ad.freq_hi, nfb, ad.nt_chunk, max_delay=ad.max_delay)
    T = rng.uniform(0.1, 1.0, size=(nfb, nbins, N, P))
    return (ChimeVarianceEstimator(T, vrb, **kw), vrb)


####################################   1. the offset, against a shifted tree   ##############################


def _random_offset_pair(rng):
    """An estimator with dm_offset = k, and its twin with dm_offset = 0.

    The twin is the same tree with k more DM indices at the bottom, all clipped (ndm + k, nclip + k,
    dm_offset = 0). Both share T and the record.

    The geometry is drawn as in test_chime_variance_estimator._random_estimator(): a sweep
    covers at most 20 iterations, and the chunks and iterations are aligned in one of three
    ways. k is 0 sometimes, equal to ndm often (as in pirate's downsampled trees), and
    otherwise random.
    """
    nbins = int(rng.integers(1, 10))
    (nspec, nprof) = (int(rng.integers(1, 4)), int(rng.integers(1, 5)))
    nt_max = int(rng.integers(1, 14))
    nt_min = int(rng.integers(1, nt_max + 1))
    if (nt_min == nt_max) and (nt_max % 2 == 0):
        nt_min -= 1     # an even nt_min == nt_max is an error

    nclip = 0 if (rng.uniform() < 0.3) else int(rng.integers(1, 41))
    ndm = nclip + nbins + (0 if (rng.uniform() < 0.1) else int(rng.integers(0, 600)))
    u = rng.uniform()
    k = 0 if (u < 0.1) else (ndm if (u < 0.4) else int(rng.integers(1, 600)))
    t_pad = 0 if (rng.uniform() < 0.3) else int(rng.integers(1, 65))
    dsfac = float(rng.choice([0.25, 0.5, 1.0, 1.0, 2.0, 4.0, 8.0]))
    thr = float(rng.uniform(0.05, 0.5))

    # nt_iter is a multiple of 4, so that an iteration is a whole number of data samples.
    sweep_iters = int(rng.integers(1, 21))
    nt_iter = 4 * int(np.ceil((k + ndm + t_pad) / (4 * sweep_iters)))
    L = int(nt_iter * dsfac)     # data samples per iteration

    m = int(rng.integers(1, 5))
    kind = int(rng.integers(3))
    if (kind == 1) and (L % m == 0):
        nt_chunk = L // m                                 # an iteration spans m chunks
    elif kind == 2:
        nt_chunk = int(rng.integers(1, 4 * L + 1))        # unaligned
    else:
        nt_chunk = m * L                                  # a chunk holds m iterations

    # The capacity rule of the ChimeVarianceRingbuf constructor, with the iteration added since
    # it may span chunks, and 0.01 chunk of slack.
    nfb = int(rng.integers(1, 17))
    capacity = int(np.floor(dsfac * (k + ndm + nt_iter) / nt_chunk + 0.01)) + 4 + int(rng.integers(0, 3))
    freq_lo = rng.uniform(100.0, 1000.0)
    vrb = ChimeVarianceRingbuf(freq_lo, freq_lo * rng.uniform(1.05, 4.0), nfb, nt_chunk, capacity=capacity)

    T = rng.uniform(0.1, 1.0, size=(nfb, nbins, nspec, nprof))
    T[rng.uniform(size=T.shape) < 0.1] = 0.0
    T[0] = np.maximum(T[0], 0.05)

    kw = dict(nt_iter=nt_iter, t_pad=t_pad, dsfac=dsfac, nt_min=nt_min, nt_max=nt_max, stability_threshold=thr)
    est = ChimeVarianceEstimator(T, vrb, ndm, nclip=nclip, dm_offset=k, **kw)
    twin = ChimeVarianceEstimator(T, vrb, ndm + k, nclip=nclip + k, dm_offset=0, **kw)
    return (est, twin, k)


def _test_offset_twin(rng):
    """Test 1: an estimator with a dm_offset against its twin without one.

    The two estimators of _random_offset_pair() bin the same DM indices (make_delim() is
    shift-invariant), sweep the same delays and start predicting at the same iteration, so over the
    same random run they must agree exactly:

    - Omega, at every update. Also the predictions (vhat^-, vhat^+), ``vhat``: Omega is 0 in
      much of a random run, which would hide a disagreement there.
    - interpolate(dm) against the twin's interpolate(dm + k): exactly at integer and
      half-integer positions (weight-cell centres are half-integers), where dm + k is exact,
      and to roundoff at random positions.

    The run is stage 2's random run (test_chime_variance_estimator._check_scaling()): a record
    that drifts, steps and has zeros, and a random m with zeros, so that stable and unstable
    stretches both occur.
    """
    (est, twin, k) = _random_offset_pair(rng)
    vrb = est.vrb
    (C, nfb, shape) = (vrb.nt_chunk, vrb.nfreq_bins, est.omega.shape)
    assert np.array_equal(est.bin_edges + k, twin.bin_edges)

    # Iterations until every bin's sweeps lie past the record's first chunk, and three ring
    # buffers more (as in _check_scaling(), with the sweep lengthened by k).
    first_good = np.ceil((C / est.dsfac + est.t_pad + k + est.bin_edges[1:]) / est.nt_iter).astype(int)
    niter = int(first_good.max()) + 3 * est.nt_max
    nchunks = int(np.ceil(est.dsfac * ((niter + 1) * est.nt_iter) / C)) + 1

    sigma = rng.uniform(0.0, 0.1)
    rec = np.exp(np.cumsum(rng.normal(0.0, sigma, size=(nchunks, nfb)), axis=0))
    rec *= np.where(rng.uniform(size=(nchunks, 1)) < 0.05, 3.0, 1.0)
    rec[rng.uniform(size=rec.shape) < 0.02] = 0.0
    m = rng.uniform(0.5, 2.0, size=(niter,) + shape)
    m[rng.uniform(size=m.shape) < 0.02] = 0.0

    # DM positions: every integer, every half-integer, and random ones.
    ndm = est.ndm
    dm_exact = np.arange(2 * ndm + 1) / 2.0
    dm_random = rng.uniform(0, ndm, size=50)

    nonzero = 0
    for l in range(niter):
        # Push the record entries this iteration needs (ChimeVarianceEstimator.update()).
        while vrb.nchunks * C < est.dsfac * ((l + 1) * est.nt_iter - est.t_pad):
            vrb.push(rec[vrb.nchunks])

        om1 = est.update(m[l])
        om2 = twin.update(m[l])
        assert np.array_equal(est.vhat, twin.vhat), f'test 1: predictions differ at iteration {l}, k={k}'
        assert np.array_equal(om1, om2), f'test 1: Omega differs at iteration {l}, k={k}'
        nonzero += int(np.any(om1 > 0))

        assert np.array_equal(est.interpolate(dm_exact), twin.interpolate(dm_exact + k)), \
            f'test 1: interpolate() differs at iteration {l}, k={k}'
        (a, b) = (est.interpolate(dm_random), twin.interpolate(dm_random + k))
        assert np.all(np.abs(a - b) <= RTOL * max(1.0, np.abs(b).max(initial=0.0))), \
            f'test 1: interpolate() at random positions differs at iteration {l}, k={k}'

    return (k, niter, nonzero)


####################################   2. the conventions, through ReferenceDedisperser   #################


def _test_conventions(rng):
    """Test 2: a one-hot in the tree domain comes out where the adapter says it should.

    A unit one-hot at one tree-frequency channel j and data sample s, through ReferenceDedisperser
    with tree_domain_input=True, in a chunk after the first. In every tree, each row of the subband
    array out_sb that belongs to the full band (fine DM index d) is nonzero at exactly one tree
    sample T:

    - T = floor(s / dsfac) for the bottom channel of the band (the highest tree-freq index);
    - T = floor(s / dsfac) + dm_offset + d for the top channel (index 0).

    dsfac and dm_offset are the adapter's. This checks the output time reference (the arrival
    at the bottom of the band, with no latency), the DM offset and the downsampling phase in one
    go. Being in the tree domain, it does not involve the gridding (the spot check
    pulse_localization covers frequency space). out_sb is before peak finding, so the profiles'
    reach does not enter either.

    Returns a summary string, or None if no draw fitted the cost cap.
    """
    for _ in range(20):
        config = _random_config(rng)
        ad = ChimeTreeAdapter(config, nclip0=_random_nclip0(rng, config))
        nt_in = ad.nt_chunk
        ntree = 1 << int(config.toplevel_tree_rank)

        # The sample s is in chunk 1 or 2. Chunks run until every tree's top-channel response,
        # at the largest delay, has come out.
        s = int(rng.integers(nt_in, 3 * nt_in))
        last = 0
        for itree in range(ad.ntrees):
            kw = ad.estimator_kwargs(itree)
            g = int(kw['dsfac'])
            last = max(last, ((s // g) + kw['dm_offset'] + kw['ndm'] - 1) * g + g - 1)
        nchunks = last // nt_in + 1

        if ntree * nt_in * nchunks <= MAX_INPUT_SAMPLES:
            break
    else:
        return None

    plan = DedispersionPlan(config)
    trees = plan.trees
    sophistication = int(rng.integers(0, 3))
    rdd = ReferenceDedisperser(plan, sophistication, tree_domain_input=True)
    for w in rdd.wt_arrays:
        np.asarray(w)[...] = 1.0

    j = int(rng.choice([0, ntree - 1]))
    out = [[] for _ in range(ad.ntrees)]
    inp = np.asarray(rdd.input_array)

    for ichunk in range(nchunks):
        inp[...] = 0.0
        if (s // nt_in) == ichunk:
            inp[0, j, s % nt_in] = 1.0
        rdd.dedisperse(ichunk, 0)
        for itree in range(ad.ntrees):
            out[itree].append(np.array(rdd.out_sb[itree][0]))     # (Dpf, M, nt_ds), copied

    nrows = 0
    for (itree, tree) in enumerate(trees):
        kw = ad.estimator_kwargs(itree)
        (g, off) = (int(kw['dsfac']), kw['dm_offset'])
        y = np.concatenate(out[itree], axis=-1)                    # (Dpf, M, nchunks * nt_ds)
        fs = tree.frequency_subbands
        R = int(fs.pf_rank)

        for n in range(int(fs.N)):
            if (tree.n_to_toplevel_flo(n), tree.n_to_toplevel_fhi(n)) != (0, ntree):
                continue
            for mu in [mu for mu in range(int(fs.M)) if int(fs.m_to_n[mu]) == n]:
                for c in range(y.shape[0]):
                    d = (c << R) + int(fs.m_to_d[mu])
                    want = (s // g) + (off + d if (j == 0) else 0)
                    got = np.flatnonzero(y[c, mu])
                    assert list(got) == [want], (f'test 2: tree {itree} (dsfac {g}, dm_offset {off}), DM index {d},'
                                                 f' one-hot at tree-freq {j} of {ntree}, data sample {s}:'
                                                 f' response at tree samples {list(got[:5])}, expected [{want}]'
                                                 f' (sophistication {sophistication})')
                    nrows += 1

    return (f'{ad.ntrees} tree(s), {ntree} tree channels, nt_in={nt_in}, {nchunks} chunks,'
            f' {"top" if (j == 0) else "bottom"} channel, sophistication {sophistication}, {nrows} rows')


####################################   3. startup, against compute_steady_state_it0()   ###################


def _startup_chunks(rng, ad, itree, nbins, nextra=3):
    """The first chunk in which the estimator has a prediction, per DM bin of tree 'itree'.

    This is c_est(b), for DM bin b. A prediction is a nonzero vhat^+ (T and the record are positive,
    so a bin that is predicted gets a positive vhat^+). One estimator iteration per chunk, with a
    constant record pushed before each update, as the adapter's conventions say.

    The run continues 'nextra' chunks past the last bin's first prediction, so that the
    longest sweeps are evaluated from a full record: if the adapter's max_delay were too small
    for the record's capacity, ChimeVarianceRingbuf.eval() would raise.

    Returns (est, c_est).
    """
    (est, vrb) = _random_estimator(rng, ad, itree, nbins=nbins)
    m = np.ones(est.omega.shape)
    c_est = np.full(est.nbins, -1)
    v = rng.uniform(0.5, 2.0, size=vrb.nfreq_bins)

    c = 0
    while (np.any(c_est < 0) or (c <= c_est.max() + nextra)):
        vrb.push(v)
        est.update(m)
        predicted = np.any(est.vhat[..., 1] > 0, axis=(1, 2))
        c_est[(c_est < 0) & predicted] = c
        c += 1

    return (est, c_est)


def _check_startup(rng, ad, plan, nbins=None, max_nbins=8):
    """Test 3, for every tree of one adapter. For every DM bin b:

    - every coarse_snr row whose DM indices all lie below bin_edges[b+1] is steady from the start
      of chunk c_est(b);
    - the row holding DM index bin_edges[b+1] - 1 is not steady before chunk c_est(b);

    where row r is steady from chunk c if c * nt_out >= compute_steady_state_it0()[r]. Together:
    the estimator predicts a bin from the first chunk in which all of the bin's rows are
    steady, and not before.

    The estimators have 'nbins' DM bins, or a random number up to 'max_nbins' if it is None.
    Returns the list of c_est arrays, one per tree.
    """
    trees = plan.trees
    ret = []

    for itree in range(ad.ntrees):
        tree = trees[itree]
        kw = ad.estimator_kwargs(itree)
        nb = int(rng.integers(1, min(max_nbins, kw['ndm'] - kw['nclip']) + 1)) if (nbins is None) else nbins
        (est, c_est) = _startup_chunks(rng, ad, itree, nb)
        it0 = np.asarray(plan.compute_steady_state_it0(itree))
        (D, nt_out) = (int(tree.dm_downsampling), int(tree.nt_out))
        rows = np.arange(int(tree.ndm_out))

        for b in range(est.nbins):
            hi = int(est.bin_edges[b+1])
            below = rows[(rows + 1) * D <= hi]
            r = (hi - 1) // D
            ok1 = np.all(c_est[b] * nt_out >= it0[below])
            ok2 = ((c_est[b] - 1) * nt_out < it0[r])
            assert ok1 and ok2, (f'test 3: tree {itree}, DM bin {b} (DM indices {est.bin_edges[b]} to {hi}):'
                                 f' first predicted in chunk {c_est[b]}, but rows {list(below[-3:])} become steady'
                                 f' at output samples {list(it0[below][-3:])}, and row {r} at {it0[r]}'
                                 f' ({nt_out} per chunk)')
        ret.append(c_est)

    return ret


def chime_configs():
    """The two committed CHIME configs without early triggers, as a dict {name: config}.

    (ChimeTreeAdapter refuses early triggers.) They are from the in-code copy (the files are not
    packaged)."""
    from .test_chime_dedisperser_kernels import CHIME_CONFIG_YAML
    return {name: DedispersionConfig.from_yaml_string(CHIME_CONFIG_YAML[f'dedisperser_{name}.yml']) for name in ('nosb', 'sb')}


def _test_startup(rng, chime=False):
    """Test 3 on a random config, and on the CHIME geometry if 'chime' is True.

    The random config needs no GPU, only the minimal plan.

    The test can only tell t_pad apart from 0 where some bin edge falls within 4*Wmax samples
    below a chunk boundary, i.e. with a chance of about 4*Wmax / nt_ds per bin. So it runs on
    two random configs, with up to 16 DM bins, and the configs have several beams, which the
    adapter ignores, so that their chunks are short. MEASURED over 300 draws: 4*Wmax / nt_ds
    has median 0.06, and exceeds 0.1 in 43% of trees (single-beam draws: median 0.01, 7%).
    """
    configs = [_random_config(rng, max_toplevel_rank=10, gpu_valid=False, single_beam=False) for _ in range(2)]
    if chime:
        configs.append(chime_configs()['nosb'])

    for config in configs:
        ad = ChimeTreeAdapter(config, nclip0=_random_nclip0(rng, config))
        _check_startup(rng, ad, DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False), max_nbins=16)


####################################   4. weights and mask, by plain loops   ################################


def _random_omega(rng, est):
    """Random bin weights, spread over a factor 10, with zeros.

    With that spread, the extrapolation below the first bin's centre is sometimes negative.

    The zeros are in a few of the bins (sometimes none; and in 3% of draws every weight is
    zero): one random (subband, profile) element of such a bin, or a few, or all of them. A
    zero in a single element of one bin is what distinguishes a mask reduced over subbands and
    profiles from one reduced over profiles only; with many bins zeroed, every row is masked
    either way.
    """
    (nbins, N, P) = est.omega.shape
    om = np.exp(rng.uniform(np.log(0.3), np.log(3.0), size=(nbins, N, P)))
    if rng.uniform() < 0.03:
        return 0.0 * om

    # The number of bins with zeros: none, one or two (usually), or a random number.
    nbad = min(int(rng.choice([0, 1, 1, 1, 2, 2, rng.integers(0, nbins + 1)])), nbins)
    for b in rng.choice(nbins, size=nbad, replace=False):
        u = rng.uniform()
        if u < 0.15:
            om[b] = 0.0
        else:
            nzero = 1 if (u < 0.75) else int(rng.integers(1, N*P + 1))
            for i in rng.choice(N*P, size=nzero, replace=False):
                om[b, i // P, i % P] = 0.0
    return om


def _check_weights_and_mask(rng, ad, plan, itree):
    """Test 4, for one tree: weights() and mask_rows() against plain loops.

    The loops are over cells, subbands, profiles and rows. They call interpolate() at every DM
    index, and do not use trigger_mask()'s range mapping, which is what weights() and mask_rows()
    are built on. Both comparisons are exact.

    The random bin weights here differ by up to a factor 4 between neighbouring bins, so the
    extrapolation below the first bin's centre is often negative, which weights() sets to 0.
    Returns (fraction of rows masked, number of negative centres)."""
    tree = plan.trees[itree]
    (_, ndm_wt, nt_wt, N, P) = ad.wt_shapes[itree]
    (est, _) = _random_estimator(rng, ad, itree)
    est.omega = _random_omega(rng, est)

    ndm = est.ndm
    k = ndm // ndm_wt
    w_all = est.interpolate(np.arange(ndm))                       # (ndm, N, P)

    want = np.zeros((ndm_wt, N, P), dtype=np.float32)
    nneg = 0
    for i in range(ndm_wt):
        centre = est.interpolate([i * k + (k - 1) / 2.0])[0]      # (N, P)
        for n in range(N):
            for p in range(P):
                if np.all(w_all[i*k : (i+1)*k, n, p] != 0):
                    want[i, n, p] = max(centre[n, p], 0.0)
                    nneg += int(centre[n, p] < 0)

    got = ad.weights(itree, est)
    assert (got.shape == ad.wt_shapes[itree]) and (got.dtype == np.float32) and not got.flags.writeable
    for t in range(nt_wt):
        assert np.array_equal(got[0, :, t], want), f'test 4: tree {itree}, weights() disagrees with the loop'

    D = int(tree.dm_downsampling)
    want = np.array([np.any(w_all[r*D : (r+1)*D] == 0) for r in range(int(tree.ndm_out))])
    got = ad.mask_rows(itree, est)
    assert (got.dtype == bool) and np.array_equal(got, want), f'test 4: tree {itree}, mask_rows() disagrees with the loop'

    # With the argument 'flags', the weights don't matter.
    (flags, est.omega) = (est.omega > 0, _random_omega(rng, est))
    got = ad.mask_rows(itree, est, flags)
    assert (got.dtype == bool) and np.array_equal(got, want), f'test 4: tree {itree}, mask_rows(flags) disagrees with the loop'

    return (float(np.mean(want)), nneg)


def _test_weights_and_mask(rng):
    """Test 4 on every tree of a random config.

    The config has a tree with N > 1 subbands and P > 1 profiles, P != N, so that a swap of the two
    axes shows. (Redrawn until one does; two thirds of the draws have one, MEASURED.) Each tree gets
    three draws of the bin weights: the test is cheap, and a mask reduced over profiles only shows
    in about half of the draws (MEASURED), since it needs a zero in a subband other than 0 that no
    other zero hides.

    Returns (ntrees, fraction of rows masked, number of negative centres)."""
    for _ in range(100):
        config = _random_config(rng, gpu_valid=bool(rng.uniform() < 0.5))
        plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
        if any((int(t.frequency_subbands.N) > 1) and (int(t.nprofiles) > 1)
               and (int(t.nprofiles) != int(t.frequency_subbands.N)) for t in plan.trees):
            break
    else:
        raise RuntimeError('test 4: no config with N > 1, P > 1 and P != N in 100 draws')

    ad = ChimeTreeAdapter(config, nclip0=_random_nclip0(rng, config))
    res = [_check_weights_and_mask(rng, ad, plan, itree) for itree in range(ad.ntrees) for _ in range(3)]
    return (ad.ntrees, float(np.mean([x[0] for x in res])), sum(x[1] for x in res))


def _test_bad_arguments(rng):
    """The adapter rejects early triggers, several zones, and an estimator of another tree."""
    config = DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=0, single_beam=True)
    if len(config.zone_nfreq) > 1:
        _expect_raise(ValueError, ChimeTreeAdapter, config)

    config = _random_config(rng)
    ad = ChimeTreeAdapter(config, nclip0=_random_nclip0(rng, config))
    (est, _) = _random_estimator(rng, ad, 0)
    _expect_raise(ValueError, ad.weights, ad.ntrees, est)
    _expect_raise(TypeError, ad.mask_rows, 0, None)
    _expect_raise(ValueError, ad.mask_rows, 0, est, np.ones(est.omega.shape[:2], dtype=bool))

    # Another dm_offset, and another nclip: one more or one less, whichever the estimator's own
    # constructor accepts (it needs ndm - nclip >= nbins).
    kw = ad.estimator_kwargs(0)
    nclips = [n for n in (kw['nclip'] + 1, kw['nclip'] - 1) if (n >= 0) and (kw['ndm'] - n >= est.nbins)]
    for (key, value) in [('dm_offset', kw['dm_offset'] + 1)] + [('nclip', n) for n in nclips[:1]]:
        bad = ChimeVarianceEstimator(est.T, est.vrb, **dict(kw, **{key: value}))
        _expect_raise(ValueError, ad.weights, 0, bad)
        _expect_raise(ValueError, ad.mask_rows, 0, bad)

    for _ in range(100):
        c = DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=2, single_beam=True)
        if any(int(pt.num_early_triggers) > 0 for pt in c.primary_trees):
            c.zone_nfreq = c.zone_nfreq_coarse = [int(sum(c.zone_nfreq))]
            c.zone_freq_edges = [float(c.zone_freq_edges[0]), float(c.zone_freq_edges[-1])]
            _expect_raise(ValueError, ChimeTreeAdapter, c)
            break


def test_chime_tree_adapter(iteration=0, rng=None):
    rng = _default_rng(rng)

    (k, niter, nonzero) = _test_offset_twin(rng)
    conv = _test_conventions(rng)
    _test_startup(rng, chime=(iteration % 10 == 0))
    (ntrees, masked, nneg) = _test_weights_and_mask(rng)
    if iteration == 0:
        _test_bad_arguments(rng)

    atomic_print(f'test_chime_tree_adapter: offset twin k={k}, {niter} iterations ({nonzero} with Omega > 0);'
                 f' conventions: {conv}; weights and mask on {ntrees} tree(s), {masked:.0%} of rows masked,'
                 f' {nneg} negative centre(s)')


####################################   by hand, CHIME size   ####################################


def show_chime_tables(rng=None):
    """Prints tables of the adapter's startup and converged weights, for both CHIME configs.

    These are the section-9 tables, by hand: the adapter's table for both CHIME configs, c_est(b)
    per tree and bin (in chunks and seconds), and the converged weights against the exact ones.

    The converged weights are ad.weights() from an estimator fed a constant record V = 1 and
    m = T V, run until every Omega has settled (then Omega = (T V)^(-1/2)). The exact ones are
    fill_host_weights()'s, 1/sqrt(variance), with the variance from
    compute_detrender_free_varcoarse() at unit variance in every channel: the largest variance
    in each weight cell. Prints the distribution of their ratio per tree. Takes a minute or so.
    """
    from ..fast_varmap import compute_detrender_free_varcoarse
    from .ChimeTransferMatrix import ChimeTransferMatrix

    rng = _default_rng(rng)
    for (name, config) in chime_configs().items():
        ad = ChimeTreeAdapter(config)
        plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
        dt = 1.0e-3 * float(config.time_sample_ms) * ad.nt_chunk
        cap = int(np.floor(ad.max_delay / ad.nt_chunk)) + 4
        print(f'\n{name}: max_delay = {ad.max_delay}, record capacity = {cap} chunks, chunk = {dt:.3f} s')
        print('  tree  g  ndm    nt_iter dsfac dm_offset nclip Wmax t_pad  longest sweep')
        for (i, tree) in enumerate(plan.trees):
            kw = ad.estimator_kwargs(i)
            sweep = int((kw['t_pad'] + kw['dm_offset'] + kw['ndm']) * kw['dsfac'])
            print(f'  {i:4d} {int(tree.primary_tree_index):2d} {kw["ndm"]:6d} {kw["nt_iter"]:7d} {int(kw["dsfac"]):5d}'
                  f' {kw["dm_offset"]:9d} {kw["nclip"]:5d} {int(tree.primary_tree.max_width):4d} {kw["t_pad"]:5d}'
                  f' {sweep:13d}')

        c_est = _check_startup(rng, ad, plan, nbins=8)
        print('  c_est(b), chunks [seconds] (passes test 3):')
        for (i, c) in enumerate(c_est):
            print(f'    tree {i}: ' + ' '.join(f'{int(x)} [{x*dt:.1f}]' for x in c))

        ctm = ChimeTransferMatrix(config, nclip=ad.nclip)
        exact = compute_detrender_free_varcoarse(plan, np.ones(int(config.get_total_nfreq())))
        print('  converged weights / exact weights, per tree: min, 1%, 50%, 99%, max (cells with weight > 0):')
        for i in range(ad.ntrees):
            vrb = ChimeVarianceRingbuf(ad.freq_lo, ad.freq_hi, ctm.nfreq_bins, ad.nt_chunk, max_delay=ad.max_delay)
            est = ChimeVarianceEstimator(ctm.T[i], vrb, **ad.estimator_kwargs(i))
            m = np.einsum('fbsp,f->bsp', est.T, np.ones(vrb.nfreq_bins))
            first_good = np.ceil((ad.nt_chunk / est.dsfac + est.t_pad + est.dm_offset + est.bin_edges[1:])
                                 / est.nt_iter).astype(int)
            for _ in range(int(first_good.max()) + est.nt_max):
                vrb.push(np.ones(vrb.nfreq_bins))
                est.update(m)
            assert np.allclose(est.omega, m**-0.5, rtol=1e-12, atol=0.0), i

            w = ad.weights(i, est)[0, :, 0]                                  # (ndm_wt, N, P)
            w_ex = np.asarray(exact[i]) ** -0.5                              # (ndm_wt, N, P)
            r = (w / w_ex)[w > 0]
            q = np.percentile(r, [0, 1, 50, 99, 100])
            print(f'    tree {i}: ' + ', '.join(f'{x:.4f}' for x in q)
                  + f'   ({int(np.sum(w == 0))} cells of {w.size} with weight 0)')
