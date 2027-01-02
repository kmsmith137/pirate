"""Randomized noise test of ChimeTransferMatrix: E[m] = T V on Gaussian noise.

Dispatched from ``python -m pirate_frb test --cfrb``. Needs a GPU.

Gaussian noise, with variance V[fbar] in every channel of frequency bin fbar, goes through
pirate's dedisperser and GpuPfSquare (varmap's _GpuPipeline). The mean squares of the rows, averaged over the rows
of each weight, are what ChimeTransferMatrix.binned_mean_square() gets from a PipelineDedisperser. The V are all
different and spread over a factor 10, so T V depends strongly on getting the frequency bins
right. Four checks, for every tree, DM bin, subband and profile:

  1. E[m] = T V, within 6 sigma (sigma from batch means) and within a ceiling of 5%; and m = 0
     exactly where T V = 0. This is what catches a convention error in T or m that the bonsai
     spot check cannot reach: subbands, the frequency order, and m's normalization. The
     ceiling is what makes a small convention error fail even where sigma is large; the run
     is long enough that sigma is well below it (see SIGMA_TARGET).
  2. Zero bins: in some draws, some of the V are exactly 0. A subband that sees only
     zero-variance channels must have m = 0 exactly, and one that sees a nonzero channel well
     inside its band must have m > 0.
  3. binned_mean_square() of the same array, with cupy and with numpy, agrees to roundoff, and done twice with
     cupy, it gives the same bits.
  4. The DM binning: ChimeTransferMatrix.T against T recomputed by a plain loop over
     varfine()'s rows (_check_binning()), to float64 roundoff. Checks 1-3 cannot see the DM
     binning, which T and m share, and the bonsai spot check
     (misc/chimefrb/spot_checks/transfer_matrix/) sees it only to bonsai's float32 rounding.
     Also: which weight cells binned_mean_square() averages, and that it averages over time (_check_weight_cells()),
     and the constructor refuses a number of DM bins that leaves a bin without a weight cell.

T gets its means over rows from average_rows(), and m from a plain loop (_average_rows_by_hand()). So check 1 also
sees if average_rows() takes the wrong rows.

MEASURED, by mutating the code: the iterations out of 40 (seed 137) that fail, with checks 1-3 alone. The frequency order reversed: 38 (with
one frequency bin, it changes nothing). In average_rows(), two subbands swapped or the rows of the next weight cell: 31 each; a wrong number of
rows in the mean: 38. Checks 1-3 don't see a wrong DM bin, as expected. With all checks: each weight cell in the DM bin of the next
one: 32 (with one DM bin, this often changes nothing); in the DM bin of its first fine DM, instead of its center: 34; only the first time cell
used in binned_mean_square(): 40; no error for an empty DM bin: 34.
"""

import numpy as np

from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
from ..utils import atomic_print
from .ChimeTransferMatrix import ChimeTransferMatrix
from .ChimeVarianceEstimator import ChimeVarianceEstimator
from .ChimeVarianceRingbuf import ChimeVarianceRingbuf, make_delim
from ..tests.test_pipeline_dedisperser import _row_cells
from ..tests.pipeline_testutils import default_rng as _default_rng, expect_raise


# 6 sigma rather than 5, because of how many cells one run checks: a few hundred per draw, so
# 4e5 per 1000 iterations. MEASURED over 600 draws (2.5e5 cells), the z-scores are Gaussian to
# the precision available (standard deviation 1.00, 670 beyond 3 sigma against 667 expected,
# 1 beyond 4 against 16), and at 5 sigma that is 0.25 false failures per 1000 iterations,
# against 1e-3 at 6. (Two 1000-iteration runs at 5 sigma did fail once, at 5.08 sigma.)
NSIGMA = 6.0

# The ceiling, and the relative standard error that the run length aims for in the cell with
# the fewest independent samples. At SIGMA_TARGET = CEILING/7, noise alone reaches the ceiling
# only in a 7-sigma event, so the ceiling never fails where the 6-sigma test would pass.
CEILING = 0.05
SIGMA_TARGET = CEILING / 7

# Batch means: the mean squares are averaged over groups of consecutive chunks ("batches"). Each
# batch is longer than the longest sweep, so that batches are nearly independent (MEASURED: the
# correlation of consecutive batches is consistent with zero, and merging batches four at a time
# leaves sigma unchanged). 128 batches make the estimated sigma good to about 6%, so that the
# tails are close to Gaussian (Student's t at 127 degrees of freedom).
NBATCHES = 128

# Upper bound on the chunks of one run (startup included). Each chunk costs about 0.3 ms on the
# GPU at these sizes, and a draw that needs more is redrawn (see _draw_config()).
MAX_CHUNKS = 6000


####################################   drawing the case   ####################################


def _samples_needed(geom):
    """Input samples that bring every tree's worst cell to SIGMA_TARGET.

    The mean square of n independent Gaussian samples has relative variance 2/n. A tree that
    downsamples by 2^g sees 1/2^g of the input samples, and its widest profile, 2*max_width
    tree samples long, correlates its output over about that many. Averaging over the DMs of a
    bin helps little for the widest profile, so it is left out. (MEASURED over 768 draws, the
    worst sigma comes out at 0.25 to 1.25 times SIGMA_TARGET, median 0.75.)
    """
    n = 0.0
    for itree in range(geom.ntrees):
        tree = geom.plan.trees[itree]
        w = 2 * int(tree.primary_tree.max_width)
        n = max(n, 2.0 * (1 << geom.tree_gamma[itree]) * w / SIGMA_TARGET**2)
    return n


def _settle_chunks(geom):
    """Chunks to skip before every output of every tree is in steady state.

    compute_steady_state_it0() gives, per peak-finder DM, the first steady output sample;
    the conversion to whole chunks, with one chunk of margin, is varmap/mc.py's.
    """
    settle = 0
    for itree in range(geom.ntrees):
        tree = geom.plan.trees[itree]
        it0 = int(np.max(geom.plan.compute_steady_state_it0(itree)))
        nt_out = int(tree.nt_out)
        settle = max(settle, (it0 + nt_out - 1) // nt_out + 1)
    return settle


def _draw_config():
    """A random config, its sweep geometry, and an allocated _GpuPipeline; and the run length.

    float32, one beam, and the ring buffer on the GPU, as varmap's GPU sweep draws them, but
    with single_beam=True, which gives the whole chunk budget to time_samples_per_chunk: the
    run is a fixed number of samples, and long chunks make it fewer launches. Measured over
    300 draws: some tree has subbands in 78%, several primary trees in 45%, early triggers in
    32%. (The config is drawn by DedispersionConfig.make_random(), from the C++ RNG.)

    Returns (config, geom, pipe, batch_chunks, settle_chunks). A draw whose run would exceed
    MAX_CHUNKS, or that the GPU pipeline refuses, is redrawn whole.
    """
    from ..varmap.brute_force import _SweepGeometry, _GpuPipeline

    for _ in range(100):
        config = DedispersionConfig.make_random(max_toplevel_rank=9, max_early_triggers=2, single_beam=True,
                                                force_float32=True, no_host_mega_ringbuf=True)
        try:
            geom = _SweepGeometry(config)
            pipe = _GpuPipeline(geom)
        except RuntimeError:
            continue

        # Each batch is longer than the longest sweep (geom.ndata_chunks covers it), and long
        # enough that NBATCHES of them reach _samples_needed().
        nt_in = geom.nt_in
        batch_chunks = max(geom.ndata_chunks + 1, int(np.ceil(_samples_needed(geom) / (NBATCHES * nt_in))))
        settle_chunks = _settle_chunks(geom)

        if settle_chunks + NBATCHES * batch_chunks <= MAX_CHUNKS:
            pipe.allocate()
            return (config, geom, pipe, batch_chunks, settle_chunks)

    raise RuntimeError('test_chime_transfer_matrix: no affordable config in 100 draws')


def _minimal_trees(config):
    """The trees of 'config', from a plan without ring buffer and kernels."""
    return DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False).trees


def _weight_cell_bins(tree, edges):
    """The DM bin of each weight cell of 'tree', None for a cell that is in no bin.

    This is the rule of ChimeTransferMatrix's docstring, with a linear scan over the bins: a weight cell is
    in the bin that holds its center. 'edges' are the tree's ``dm_bin_edges``."""
    k = int(tree.primary_tree.wt_dm_downsampling)            # fine DMs per weight cell
    ret = []
    for first in range(0, 1 << int(tree.tree_rank), k):
        center = (first + (first + k - 1)) / 2
        bins = [b for b in range(len(edges) - 1) if edges[b] <= center < edges[b+1]]
        ret.append(bins[0] if bins else None)
    return ret


def usable_nbins(config, nclip, max_nbins=8):
    """The numbers of DM bins, up to 'max_nbins', with which every DM bin of every tree holds a weight cell.

    ChimeTransferMatrix accepts these, and no others. 'nclip' is a list with one element per tree. The
    result is a list, which can be empty."""
    trees = _minimal_trees(config)

    def usable(nbins):
        for (tree, n) in zip(trees, nclip):
            ndm = 1 << int(tree.tree_rank)
            if (ndm - n < nbins) or (set(range(nbins)) - set(_weight_cell_bins(tree, make_delim(n, ndm, nbins)))):
                return False
        return True

    return [nbins for nbins in range(1, max_nbins + 1) if usable(nbins)]


def random_nbins(rng, config, nclip, max_nbins=8):
    """One of :func:`usable_nbins`, of which there must be at least one.

    It is the largest one half of the time: many random configs have a tree with only a few weight cells."""
    n = usable_nbins(config, nclip, max_nbins)
    return int(n[-1] if (rng.uniform() < 0.5) else rng.choice(n))


def _draw_binning(rng, config, geom):
    """(nfreq_bins, nbins, nclip) for ChimeTransferMatrix.

    nfreq_bins rarely divides the channel count, so that make_delim()'s unequal bins are the
    usual case. nclip is one value for every tree, or one per tree, each about half the time. It is at
    most the center of the last weight cell, so that at least one DM bin is possible.
    """
    nfreq_bins = int(rng.integers(1, min(geom.nfreq, 32) + 1))

    nclip_max = [(1 << int(t.tree_rank)) - int(t.primary_tree.wt_dm_downsampling)//2 - 1 for t in geom.plan.trees]
    if rng.uniform() < 0.5:
        nclip = [int(rng.integers(0, min(min(nclip_max), 64) + 1))] * geom.ntrees
        return (nfreq_bins, random_nbins(rng, config, nclip), nclip[0])
    else:
        nclip = [int(rng.integers(0, min(n, 64) + 1)) for n in nclip_max]
        return (nfreq_bins, random_nbins(rng, config, nclip), nclip)


def _draw_variances(rng, config, geom, ctm):
    """One random variance per frequency bin of 'ctm', spread over a factor 10.

    In 60% of the draws, some of them are exactly 0, but never all of them.

    Three patterns of zeros, equally often. A random subset of the bins puts zeros inside a
    subband's band. A contiguous run of bins, often from one end of the band, and the bins
    that one randomly chosen subband sees, blank whole subbands: that is what check 2 needs
    in order to tell subbands apart.
    """
    (nfreq, nfreq_bins, e) = (ctm.nfreq, ctm.nfreq_bins, ctm.freq_bin_edges)
    V = 10.0 ** rng.uniform(0.0, 1.0, size=nfreq_bins)

    if (nfreq_bins == 1) or (rng.uniform() >= 0.6):
        return V

    zero = np.zeros(nfreq_bins, dtype=bool)
    u = rng.uniform()

    if u < 1/3:
        zero = rng.uniform(size=nfreq_bins) < rng.uniform(0.2, 0.8)
    elif u < 2/3:
        n = int(rng.integers(1, nfreq_bins))       # run length, 1 to nfreq_bins-1
        a = int(rng.choice([0, nfreq_bins - n, rng.integers(0, nfreq_bins - n + 1)]))
        zero[a:a+n] = True
    else:
        tree = geom.plan.trees[int(rng.integers(geom.ntrees))]
        (lo, hi, _, _) = _subband_channels(config, tree, int(rng.integers(tree.frequency_subbands.N)))
        # Pirate channels [lo, hi) are record channels [nfreq-hi, nfreq-lo), which overlap the
        # bins [b0, b1).
        b0 = np.searchsorted(e, nfreq - hi, side='right') - 1
        b1 = np.searchsorted(e, nfreq - lo, side='left')
        zero[b0:b1] = True

    if np.all(zero):
        zero[rng.integers(nfreq_bins)] = False

    V[zero] = 0.0
    return V


####################################   running the noise   ####################################


def _binned_mean_square(ctm, itree, variance):
    """ctm.binned_mean_square(itree, variance) for a numpy array 'variance', after check 3: the same with cupy."""
    import cupy as cp

    m = ctm.binned_mean_square(itree, variance)
    (gpu, again) = (ctm.binned_mean_square(itree, cp.asarray(variance)) for _ in range(2))
    for x in (m, gpu):
        assert isinstance(x, np.ndarray) and (x.shape, x.dtype) == (ctm.T[itree].shape[1:], np.float64), (itree, type(x), x.shape, x.dtype)
    assert np.allclose(gpu, m, rtol=1.0e-12, atol=0.0), (itree, np.abs(gpu - m).max())
    assert np.array_equal(gpu, again), f'tree {itree}: the GPU reduction is not deterministic'
    return m


def _run_noise(rng, geom, pipe, ctm, V, batch_chunks, settle_chunks):
    """Feed Gaussian noise through the pipeline, and return each batch's m.

    Returns a list over trees of arrays of shape (NBATCHES, nbins, N, P)."""
    import cupy as cp

    # The noise is drawn in pirate's channel order (lowest frequency first), and V is in the
    # record's (highest first): record channel j is pirate channel nfreq-1-j.
    var_record = np.repeat(V, np.diff(ctm.freq_bin_edges))
    sigma = cp.asarray(np.sqrt(var_record[::-1]).astype(np.float32)[None, :, None])
    crng = cp.random.default_rng(int(rng.integers(1 << 62)))

    def run_chunk(ichunk):
        pipe.stream_in[...] = sigma * crng.standard_normal(pipe.stream_in.shape, dtype=cp.float32)
        pipe.run_chunk(ichunk)

    for ichunk in range(settle_chunks):
        run_chunk(ichunk)

    for acc in pipe.acc:
        acc.fill(0.0)

    acc = [[] for _ in range(geom.ntrees)]      # the sums over the samples of each batch, shape (nrows, P)
    ichunk = settle_chunks

    for _ in range(NBATCHES):
        for _ in range(batch_chunks):
            run_chunk(ichunk)
            ichunk += 1
        for itree in range(geom.ntrees):
            acc[itree].append(cp.asnumpy(pipe.acc[itree])[0])
            pipe.acc[itree].fill(0.0)

    # The mean squares as a PipelineDedisperser gives them, shape (1, ndm_wt, nt_wt, N, P), but with a single time cell for each batch.
    m = []
    for (itree, tree) in enumerate(geom.plan.trees):
        var = _average_rows_by_hand(tree, np.stack(acc[itree], axis=1)) / (batch_chunks * geom.tree_nt_ds[itree])      # (ndm_wt, NBATCHES, N, P)
        m.append(np.array([_binned_mean_square(ctm, itree, var[None, :, k:k+1]) for k in range(NBATCHES)]))
    return m


####################################   the checks   ####################################


def _subband_channels(config, tree, n):
    """The pirate channels (lowest frequency first) that subband n of 'tree' sees.

    Returns an outer range [lo, hi) that holds every channel that can reach it, and an inner one
    [ilo, ihi) of channels that certainly do.

    The subband's band comes from its toplevel tree-freq range, which is a range of delays.
    Gridding shares a channel among the tree channels it overlaps, so a channel that straddles
    an edge of the range reaches the subband, and that edge is located through
    delay_to_frequency(), which agrees with the gridding's channel map only to about 1e-5
    (DedispersionConfig::make_channel_map()). One channel of slop on each side covers both.
    """
    nfreq = int(config.get_total_nfreq())
    x0 = config.frequency_to_index(config.delay_to_frequency(float(tree.n_to_toplevel_fhi(n))))
    x1 = config.frequency_to_index(config.delay_to_frequency(float(tree.n_to_toplevel_flo(n))))

    lo = max(int(np.floor(x0)) - 1, 0)
    hi = min(int(np.ceil(x1)) + 1, nfreq)
    ilo = int(np.ceil(x0)) + 1
    ihi = int(np.floor(x1)) - 1
    return (lo, hi, ilo, ihi)


def _classify_subbands(config, geom, ctm, V):
    """What check 2 expects of m: for each tree, a list over its subbands.

    An element is 'zero' if the subband sees only zero-variance channels, 'positive' if it sees a
    nonzero channel well inside its band, and None if its only nonzero channels are within the slop
    of an edge."""
    nfreq = geom.nfreq
    var_pirate = np.repeat(V, np.diff(ctm.freq_bin_edges))[::-1]
    ret = []

    for itree in range(geom.ntrees):
        tree = geom.plan.trees[itree]
        ret.append([])
        for n in range(int(tree.frequency_subbands.N)):
            (lo, hi, ilo, ihi) = _subband_channels(config, tree, n)
            if np.all(var_pirate[lo:hi] == 0.0):
                ret[-1].append('zero')
            elif np.any(var_pirate[max(ilo, 0):min(ihi, nfreq)] > 0.0):
                ret[-1].append('positive')
            else:
                ret[-1].append(None)

    return ret


def _check_zero_bins(config, geom, ctm, V, m):
    """Check 2: which subbands have m = 0, when some channels have zero variance.

    A subband that sees only zero-variance channels has m = 0 exactly, and one with a nonzero
    channel well inside its band has m > 0, in every batch.

    Returns the number of trees in which the check could catch two subbands swapped: those with
    both kinds of subband."""
    ndecisive = 0

    for (itree, kinds) in enumerate(_classify_subbands(config, geom, ctm, V)):
        for (n, kind) in enumerate(kinds):
            mn = m[itree][:, :, n, :]
            if kind == 'zero':
                assert np.all(mn == 0.0), (itree, n, 'subband sees only zero-variance channels, but m != 0')
            elif kind == 'positive':
                assert np.all(mn > 0.0), (itree, n, 'subband sees a nonzero channel, but m == 0 somewhere')
        ndecisive += int(('zero' in kinds) and ('positive' in kinds))

    return ndecisive


def _check_expectation(geom, ctm, V, m):
    """Check 1: E[m] = T V. Returns the largest sigma (relative to T V) over the cells."""
    worst_sigma = 0.0

    for itree in range(geom.ntrees):
        pred = np.tensordot(V, ctm.T[itree], axes=(0, 0))       # (nbins, N, P)
        mean = m[itree].mean(axis=0)
        sigma = m[itree].std(axis=0, ddof=1) / np.sqrt(NBATCHES)

        # Cells that see only zero-variance channels have pred = 0 and m = 0 (check 2).
        live = (pred > 0.0)
        assert np.all(mean[~live] == 0.0), (itree, 'T V = 0 but m != 0')

        eps = mean[live] / pred[live] - 1.0
        rel_sigma = sigma[live] / pred[live]
        worst_sigma = max(worst_sigma, float(rel_sigma.max(initial=0.0)))

        # Written without a division: a wrong T can predict noise in a cell that has none, where
        # m = 0 in every batch and so sigma = 0.
        bad = ~(np.abs(eps) < NSIGMA * rel_sigma) | ~(np.abs(eps) < CEILING)
        if np.any(bad):
            i = np.flatnonzero(bad)[np.argmax(np.abs(eps[bad]))]
            raise AssertionError(f'test_chime_transfer_matrix: tree {itree}: m / (T V) - 1 = {eps[i]:.4g},'
                                 f' with sigma = {rel_sigma[i]:.3g} (limits: {NSIGMA:g} sigma, and {CEILING:g})')

    return worst_sigma


def _average_rows_by_hand(tree, x):
    """average_rows() (ChimeTransferMatrix.py), by a plain loop over the rows.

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


def _check_binning(config, ctm):
    """ChimeTransferMatrix.T against T recomputed by a plain loop over varfine()'s rows.

    The loop is over the rows (coarse DM c, multiplet mu) of varfine()'s (Dpf, M, P) output. The weight cell of each row is
    that of the test of the peak finder's weights (test_pipeline_dedisperser._row_cells()), and the DM bin of
    each weight cell is found by a linear scan. The rule is the class docstring's, so this checks the
    implementation, not the rule: an off-by-one in a row's weight cell or DM bin, the row flattening,
    nclip, and the means. It is the exact check of the DM
    binning, which neither check 1 (T and m share the binning) nor the bonsai spot check (whose
    tolerance on T is bonsai's float32 rounding, about 1e-3) can make.
    """
    from ..fast_varmap import compute_detrender_free_varfine

    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    trees = plan.trees
    (nfreq, e) = (ctm.nfreq, ctm.freq_bin_edges)

    for fbar in range(ctm.nfreq_bins):
        # Unit variance in record channels [e[fbar], e[fbar+1]), which are pirate channels
        # counted from the top of the band.
        v = np.zeros(nfreq)
        v[nfreq - e[fbar+1] : nfreq - e[fbar]] = 1.0
        varfine = compute_detrender_free_varfine(plan, v)

        for itree in range(ctm.ntrees):
            y = np.asarray(varfine[itree])                   # (Dpf, M, P)
            (D, M, P) = y.shape
            N = int(trees[itree].frequency_subbands.N)
            (_, _, _, cells) = _row_cells(trees[itree])
            bins = _weight_cell_bins(trees[itree], ctm.dm_bin_edges[itree])

            sums = np.zeros((ctm.nbins, N, P))
            counts = np.zeros((ctm.nbins, N))

            for c in range(D):
                for mu in range(M):
                    (i, n) = cells[c][mu]                    # weight cell, subband
                    if bins[i] is not None:
                        sums[bins[i], n] += y[c, mu]
                        counts[bins[i], n] += 1

            want = sums / counts[:, :, None]
            got = ctm.T[itree][fbar]
            if not np.allclose(got, want, rtol=1e-12, atol=0.0):
                i = np.unravel_index(np.argmax(np.abs(got - want)), want.shape)
                raise AssertionError(f'test_chime_transfer_matrix: tree {itree}, frequency bin {fbar}: T{list(i)} ='
                                     f' {got[i]:.17g}, but the loop over rows gives {want[i]:.17g}')


def _check_weight_cells(rng, ctm):
    """binned_mean_square() of a random array is the mean over the weight cells of each DM bin, and over time.

    The array is float32, as the one from a PipelineDedisperser. A factor that depends on the weight cell makes them all very
    different, so that the result tells which cells were used."""
    for (itree, tree) in enumerate(_minimal_trees(ctm.config)):
        (ndm_wt, nt_wt) = (int(tree.ndm_wt), int(tree.nt_wt))
        bins = _weight_cell_bins(tree, ctm.dm_bin_edges[itree])
        (_, nbins, N, P) = ctm.T[itree].shape

        x = rng.uniform(size=(1, ndm_wt, nt_wt, N, P)) * 10.0**rng.uniform(-3, 3, size=(1, ndm_wt, 1, 1, 1))
        x = x.astype(np.float32)
        want = np.zeros((nbins, N, P))
        for i in range(ndm_wt):
            if bins[i] is not None:
                want[bins[i]] += x[0, i].mean(axis=0, dtype=np.float64) / bins.count(bins[i])

        got = _binned_mean_square(ctm, itree, x)
        assert np.allclose(got, want, rtol=1e-12, atol=0.0), \
            (f'test_chime_transfer_matrix: tree {itree}: binned_mean_square() is not the mean over the weight cells of each DM bin'
             f' ({ndm_wt} weight cells in the DM bins {bins}; largest relative difference {np.abs(got/want - 1).max():.2g})')


def _check_empty_bin(rng, config, nclip):
    """The constructor refuses a random number of DM bins with which some bin holds no weight cell.

    'nclip' is a list with one element per tree. Does nothing if there is no such number up to 16."""
    nmax = min([16] + [(1 << int(t.tree_rank)) - n for (t, n) in zip(_minimal_trees(config), nclip)])
    bad = sorted(set(range(1, nmax + 1)) - set(usable_nbins(config, nclip, nmax)))
    if bad:
        expect_raise(ValueError, ChimeTransferMatrix, config, nfreq_bins=1, nbins=int(rng.choice(bad)), nclip=nclip,
                      match='does not hold the center of any weight cell')


def _check_estimator_conventions(ctm):
    """T plugs into ChimeVarianceEstimator, whose DM bins are the same as ChimeTransferMatrix's."""
    vrb = ChimeVarianceRingbuf(400.0, 800.0, ctm.nfreq_bins, capacity=3)
    for itree in range(ctm.ntrees):
        est = ChimeVarianceEstimator(ctm.T[itree], vrb, ctm.ndm[itree], nt_iter=1, t_pad=0, dsfac=1.0,
                                     nclip=ctm.nclip[itree])
        assert np.array_equal(est.bin_edges, ctm.dm_bin_edges[itree]), (itree, est.bin_edges, ctm.dm_bin_edges[itree])


def _check_bad_arguments(config, ctm):
    """The argument checks of the constructor and of binned_mean_square()."""
    def expect_raise(f, *args, **kwds):
        try:
            f(*args, **kwds)
        except ValueError:
            return
        raise AssertionError(f'expected a ValueError from {args}, {kwds}')

    tree = _minimal_trees(config)[0]
    x = np.zeros(tree.wt_shape(1))
    ndm = ctm.ndm[0]

    expect_raise(ChimeTransferMatrix, config, nfreq_bins=0)
    expect_raise(ChimeTransferMatrix, config, nfreq_bins=ctm.nfreq + 1)
    expect_raise(ChimeTransferMatrix, config, nbins=0)
    expect_raise(ChimeTransferMatrix, config, nbins=1, nclip=-1)
    expect_raise(ChimeTransferMatrix, config, nbins=1, nclip=ndm)
    expect_raise(ChimeTransferMatrix, config, nbins=1, nclip=[0] * (ctm.ntrees + 1))
    ctm.binned_mean_square(0, x)
    expect_raise(ctm.binned_mean_square, 0, x[0])
    for axis in (0, 1, 3, 4):                   # the time axis can have any length
        expect_raise(ctm.binned_mean_square, 0, np.concatenate([x, x], axis=axis))


def test_chime_transfer_matrix(iteration=0, rng=None):
    rng = _default_rng(rng)

    (config, geom, pipe, batch_chunks, settle_chunks) = _draw_config()
    (nfreq_bins, nbins, nclip) = _draw_binning(rng, config, geom)
    ctm = ChimeTransferMatrix(config, nfreq_bins=nfreq_bins, nbins=nbins, nclip=nclip)
    V = _draw_variances(rng, config, geom, ctm)
    _check_binning(config, ctm)
    _check_weight_cells(rng, ctm)
    _check_empty_bin(rng, config, ctm.nclip)
    _check_estimator_conventions(ctm)

    m = _run_noise(rng, geom, pipe, ctm, V, batch_chunks, settle_chunks)
    ndecisive = _check_zero_bins(config, geom, ctm, V, m)
    worst_sigma = _check_expectation(geom, ctm, V, m)

    if iteration == 0:
        _check_bad_arguments(config, ctm)

    atomic_print(f'test_chime_transfer_matrix: {geom.ntrees} tree(s), N={geom.tree_N}, nfreq={geom.nfreq},'
                 f' nfreq_bins={nfreq_bins}, nbins={nbins}, {int(np.sum(V == 0))} zero bin(s),'
                 f' {ndecisive} tree(s) with zero and nonzero subbands; {NBATCHES} batches of {batch_chunks}'
                 f' chunk(s) of {geom.nt_in}; worst sigma {worst_sigma:.2g}')
