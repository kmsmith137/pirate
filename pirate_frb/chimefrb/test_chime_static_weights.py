"""Noise test of static_weights() and ChimeDedisperser.normalized_mean_square().

Dispatched from ``python -m pirate_frb test --cfrb``. Needs a GPU.

Gaussian noise, with variance sigma2[f] in input channel f, goes through ChimeDedisperser with
the weights static_weights(config, sigma2), on a small random config (with subbands in two
thirds of the draws). sigma2 is in ChimeDedisperser's input order, highest frequency first, and has
a steep slope across the band, a factor of 100 in either direction, times a random factor
between 0.5 and 1.5 per channel; in 30% of the draws a random run of channels is zero, as
masked channels are. After every output is in steady state, normalized_mean_square() is
averaged over many chunks, for every tree and weight element (weight DM cell, profile,
subband). Two checks, both within a statistical tolerance (NSIGMA below):

  1. The mean is the exact fraction expected: the mean over the cell's rows of
     var_row / max(var_row), where var_row is each row's variance from
     compute_detrender_free_varfine(). (The weight is 1/sqrt of the largest variance in the
     cell, so each row's SNR has variance var_row / max(var_row).) Where the largest variance
     is 0, the weight and the output are 0, and the mean must be exactly 0.
  2. The mean is at most 1 everywhere. (Implied by 1, but the property the weights promise.)

Also, exactly or to float64 roundoff:

  - the largest varfine() over each cell's rows, with the row -> cell mapping written out here,
    equals compute_detrender_free_varcoarse(). That ties the mapping to the one the weights were
    computed with;
  - normalized_mean_square() of the last chunk equals a plain loop over the rows of 'acc' with
    that mapping, so the statistical checks above test the weights, not the reduction;
  - with weights that vary along the weight grid's time axis, normalized_mean_square() raises;
    and it judges, and uses, the weights the last chunk was dedispersed with, not any set since.

MEASURED, by mutating static_weights() by hand: the iterations out of 20 (default seed, this
test alone) that fail.

  - sigma2 not reversed (pirate's variance code given CHIME's order): 19. The one that passes
    has one tree and no subbands: the full band's variance depends on the channel order only
    through the tree's gridding, which 7 of the 8 such draws still see.
  - The (P, N) axes swapped (a reshape in place of the transpose): 11, which is every draw
    with subbands; with one subband the two are the same array.
  - One tree's weights given to the next (the list of variances rotated by one): 8, which is
    every draw with two or more trees (all of them in set_weights(), on the shape).
"""

import numpy as np

from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
from ..utils import atomic_print
from .ChimeDedisperser import ChimeDedisperser, static_weights
from .testutils import default_rng as _default_rng


# The tolerance, in standard errors of the mean, estimated per weight element from the scatter
# of its per-chunk values. Many elements are checked per draw (a few thousand), and the
# per-chunk values of one element are nearly independent: an output depends on one input
# sample per channel, so outputs at different times share input only through the width of the
# profile and the spread of delays within a weight cell, a few percent of a chunk here.
# MEASURED over 200 draws (1.5e5 elements): the z-scores have standard deviation 1.01, and
# the largest |z| is 4.2. At 6 sigma, a false failure needs a 6-sigma event of the t
# distribution with NMEAS-1 degrees of freedom, about 1e-7 per element.
NSIGMA = 6.0

# Chunks averaged, after the settling chunks.
NMEAS = 64

# Cost cap: input samples per chunk times chunks, a proxy for the time of one draw.
MAX_INPUT_SAMPLES = 1 << 27


def _draw_config(rng):
    """A random small config that ChimeDedisperser accepts (see test_chime_dedisperser's
    _draw_config()), and its settling chunks: one chunk more than it takes every output of every
    tree to be in steady state (compute_steady_state_it0()). Redrawn if the run is over budget."""

    for _ in range(100):
        config = DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=2,
                                                force_float32=True, no_host_mega_ringbuf=True,
                                                single_beam=True)
        plan = DedispersionPlan(config)
        if min(int(p.dd_rank) for p in plan.stage2_dd_kernel_params) < 3:
            continue

        settle = 0
        for itree in range(int(plan.ntrees)):
            nt_out = int(plan.trees[itree].nt_out)
            it0 = int(np.max(plan.compute_steady_state_it0(itree)))
            settle = max(settle, (it0 + nt_out - 1) // nt_out + 1)

        nsamples = int(config.get_total_nfreq()) * int(config.time_samples_per_chunk)
        if nsamples * (settle + NMEAS) <= MAX_INPUT_SAMPLES:
            return (config, settle)

    raise RuntimeError('test_chime_static_weights: no affordable config in 100 draws')


def _draw_sigma2(rng, nfreq):
    """Channel variances, highest frequency first: a slope of a factor 100 across the band, in
    either direction, times a factor in [0.5, 1.5] per channel; in 30% of draws a run of zeros."""

    slope = np.linspace(0.0, 2.0, nfreq) * rng.choice([-1, 1])
    sigma2 = 10.0 ** slope * rng.uniform(0.5, 1.5, size=nfreq)
    if rng.uniform() < 0.3:
        n = int(rng.integers(1, nfreq))
        a = int(rng.integers(0, nfreq - n + 1))
        sigma2[a:a+n] = 0.0
    return sigma2


def _row_cells(tree):
    """The row -> weight element mapping, written out: a row (c, mult) of sb_out, row c*M + mult
    of acc, is in weight DM cell c >> (log2(wt_dm_downsampling) - R) and subband m_to_n[mult].
    Returns (Dpf, M, ndm_wt, cells), with cells[c, mult] = (d, n)."""

    fs = tree.frequency_subbands
    (r, R, M) = (int(tree.tree_rank), int(fs.pf_rank), int(fs.M))
    Dpf = 1 << (r - R)
    shift = int(np.log2(int(tree.primary_tree.wt_dm_downsampling))) - R
    m_to_n = np.asarray(fs.m_to_n)
    cells = [[(c >> shift, int(m_to_n[m])) for m in range(M)] for c in range(Dpf)]
    return (Dpf, M, Dpf >> shift, cells)


def _nmsq_reference(cd, itree, wt):
    """normalized_mean_square() of the last chunk, by a plain loop over the rows of acc.
    'wt' is the tree's weights, as given to set_weights()."""

    import cupy as cp
    (Dpf, M, ndm_wt, cells) = _row_cells(cd.trees[itree])
    acc = cp.asnumpy(cd.acc[itree])[0]                                   # (Dpf*M, P)
    (P, N) = cd.wt_shapes[itree][3:]
    sums = np.zeros((ndm_wt, P, N))
    count = np.zeros((ndm_wt, P, N))
    for c in range(Dpf):
        for m in range(M):
            (d, n) = cells[c][m]
            sums[d, :, n] += acc[c*M + m]
            count[d, :, n] += 1
    w = wt[0, :, 0, :, :].astype(np.float64)
    return sums / (count * int(cd.trees[itree].nt_ds)) * w * w


def _cell_stats(config, sigma2):
    """Per tree: the expected mean of normalized_mean_square(), (ndm_wt, P, N), and the largest
    variance of each weight element, (ndm_wt, N, P), from varfine() by _row_cells()."""

    from ..fast_varmap import compute_detrender_free_varfine
    from ..varmap.VarianceMap import make_plan

    plan = make_plan(config)
    varfine = compute_detrender_free_varfine(plan, np.ascontiguousarray(sigma2[::-1]))

    ret = []
    for (itree, tree) in enumerate(plan.trees):
        (N, P) = (int(tree.frequency_subbands.N), int(tree.nprofiles))
        (Dpf, M, ndm_wt, cells) = _row_cells(tree)

        v = np.asarray(varfine[itree]).reshape(Dpf, M, P)
        cell_sum = np.zeros((ndm_wt, N, P))
        cell_max = np.zeros((ndm_wt, N, P))
        cell_n = np.zeros((ndm_wt, N))
        for c in range(Dpf):
            for m in range(M):
                (d, n) = cells[c][m]
                cell_sum[d, n] += v[c, m]
                cell_max[d, n] = np.maximum(cell_max[d, n], v[c, m])
                cell_n[d, n] += 1

        mean = cell_sum / cell_n[:, :, None]
        expected = np.divide(mean, cell_max, out=np.zeros_like(mean), where=(cell_max > 0))
        ret.append((expected.transpose(0, 2, 1), cell_max))
    return ret


def test_chime_static_weights(iteration=0, rng=None, verbose=False):
    """One random draw of the noise test in the module docstring."""

    import cupy as cp
    from ..fast_varmap import compute_detrender_free_varcoarse
    from ..varmap.VarianceMap import make_plan

    rng = _default_rng(rng)
    (config, settle) = _draw_config(rng)
    nfreq = int(config.get_total_nfreq())
    sigma2 = _draw_sigma2(rng, nfreq)
    stats = _cell_stats(config, sigma2)

    # The test's mapping against the one the weights use.
    varcoarse = compute_detrender_free_varcoarse(make_plan(config), np.ascontiguousarray(sigma2[::-1]))
    for (itree, (_, cell_max)) in enumerate(stats):
        vc = np.asarray(varcoarse[itree])
        assert np.allclose(cell_max, vc, rtol=1e-12, atol=0), \
            f'tree {itree}: the max of varfine() over the cells is not varcoarse()'

    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        cd = ChimeDedisperser(config)
        cd.allocate()
        weights = static_weights(config, sigma2)
        for (itree, wt) in enumerate(weights):
            assert wt.shape == cd.wt_shapes[itree], (itree, wt.shape, cd.wt_shapes[itree])
            cd.set_weights(itree, wt)

        crng = cp.random.RandomState(int(rng.integers(1 << 31)))
        rms = cp.asarray(np.sqrt(sigma2), dtype=cp.float32)[None, :, None]
        shape = (1, nfreq, cd.nt_in)
        nmsq = [[] for _ in range(cd.ntrees)]

        for ichunk in range(settle + NMEAS):
            x = crng.standard_normal(shape, dtype=cp.float32) * rms
            cd.process_chunk(x)
            if ichunk >= settle:
                for itree in range(cd.ntrees):
                    nmsq[itree].append(cd.normalized_mean_square(itree))

        nmsq = [cp.asnumpy(cp.stack(a)) for a in nmsq]        # (NMEAS, ndm_wt, P, N) per tree

        # The reduction, exactly: the last chunk against a plain loop over acc's rows.
        for itree in range(cd.ntrees):
            ref = _nmsq_reference(cd, itree, weights[itree])
            assert np.allclose(nmsq[itree][-1], ref, rtol=1e-12, atol=0), \
                f'tree {itree}: normalized_mean_square() is not the mean over the rows of acc'

        # Weights that vary in time: acc cannot give the normalized mean square. (Added to,
        # not scaled: all of a tree's weights can be 0, e.g. an early-trigger tree that sees
        # only zero-variance channels.)
        if int(cd.wt_shapes[0][2]) > 1:
            wt = weights[0].copy()
            wt[:, :, 1:] += 1.0
            cd.set_weights(0, wt)
            cd.process_chunk(crng.standard_normal(shape, dtype=cp.float32) * rms)
            try:
                cd.normalized_mean_square(0)
            except RuntimeError:
                pass
            else:
                raise AssertionError('normalized_mean_square() accepted weights that vary in time')

            # What counts is the weights the last chunk was dedispersed with, not the weights
            # set since: constant weights set after that chunk must not hide its varying ones,
            # and varying weights set after a chunk with constant ones must not block it.
            cd.set_weights(0, weights[0])
            try:
                cd.normalized_mean_square(0)
            except RuntimeError:
                pass
            else:
                raise AssertionError('normalized_mean_square() accepted a chunk dedispersed with weights'
                                     ' that vary in time, after constant weights were set')
            cd.process_chunk(crng.standard_normal(shape, dtype=cp.float32) * rms)
            cd.set_weights(0, wt)
            got = cp.asnumpy(cd.normalized_mean_square(0))
            assert np.allclose(got, _nmsq_reference(cd, 0, weights[0]), rtol=1e-12, atol=0), \
                'normalized_mean_square() did not use the weights the last chunk was dedispersed with'

    worst = 0.0
    for itree in range(cd.ntrees):
        (expected, cell_max) = stats[itree]
        a = nmsq[itree]
        mean = a.mean(axis=0)
        sigma = a.std(axis=0, ddof=1) / np.sqrt(NMEAS)
        where = f'tree {itree} of {cd.ntrees}, subbands {list(config.frequency_subband_counts)}'

        zero = (cell_max.transpose(0, 2, 1) == 0)
        assert np.all(a[:, zero] == 0), f'{where}: nonzero output where every variance is 0'

        live = ~zero
        z = np.abs(mean[live] - expected[live]) / np.maximum(sigma[live], 1e-300)
        bad = (z > NSIGMA)
        assert not bad.any(), \
            (f'{where}: the mean of normalized_mean_square() differs from the expected fraction by'
             f' {z.max():.1f} sigma (> {NSIGMA}) in {int(bad.sum())} of {int(live.sum())} elements;'
             f' e.g. mean {mean[live][bad][0]:.4f}, expected {expected[live][bad][0]:.4f}')
        over = mean > 1.0 + NSIGMA * sigma
        assert not over.any(), f'{where}: the mean exceeds 1 in {int(over.sum())} elements'
        if z.size:
            worst = max(worst, float(z.max()))

    if verbose:
        atomic_print(f'    test_chime_static_weights: nfreq={nfreq}, nt_in={cd.nt_in},'
                     f' ntrees={cd.ntrees}, subbands={list(config.frequency_subband_counts)},'
                     f' {settle} + {NMEAS} chunks: worst |z| = {worst:.2f}')
