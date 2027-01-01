"""Test of DetrenderLossTable.

Dispatched from ``python -m pirate_frb test --vibe``.
"""

import numpy as np

from .DetrenderLossTable import DetrenderLossTable
from .ExactDetrendedRows import ExactDetrendedRows
from ..varmap.PfVarianceConvolver import PfVarianceConvolver
from ..varmap.tests import _make_test_config, _rng
from .test_detrended_varmap import _explicit_detrended_row, _random_detrender, _random_map_config, _random_noise
from ..utils import atomic_print


def _random_few_channel_config(rng):
    """A random DedispersionConfig with so few channels (8 to 32) that DetrenderLossTable makes no approximation.

    The triangular functions then distinguish all channels."""

    from ..pirate_pybind11 import FrequencySubbands

    rank, num_primary, max_early = (int(rng.integers(a, b)) for (a, b) in [(6, 10), (1, 4), (0, 3)])
    max_pf_rank = (rank + (2 if (num_primary > 1) else 3)) // 4                   # required by DedispersionConfig.validate()
    subband_counts = FrequencySubbands.make_random_subband_counts(int(rng.integers(0, max_pf_rank + 1)))
    num_early = 0
    while (num_early < max_early) and FrequencySubbands.can_early_trigger(subband_counts, num_early + 1):
        num_early += 1
    return _make_test_config(rank, subband_counts, num_primary, num_early, max_width=int(rng.choice([1, 2, 4, 8, 16])),
                             nfreq=int(rng.integers(8, 33)))


def _random_weights(rng, nfreq, K):
    """K random sets of weights W[F,k]. Up to 60% of the channels have W = 0, and in a few percent of the sets, all of them."""

    W = rng.uniform(0.3, 1, size=(nfreq, K)) * 10**rng.uniform(-3, 3, size=K)
    return W * (rng.random((nfreq, K)) < np.clip(rng.uniform(0.4, 1.4, size=K), 0, 1)) * (rng.random(K) > 0.05)


def _check_against_explicit_fits(rng):
    """surviving_share() and exact_share() with few channels, for random weights and noise, against dense matrices.

    At random nodes of each primary tree, the time fit and the frequency fit are applied to the response of the output. Returns
    a description of the case, the table, a noise state, and the largest error. (With few channels, both methods are exact.)"""

    config = _random_few_channel_config(rng)
    detrender = _random_detrender(rng, config)
    table = DetrenderLossTable(config, **detrender)
    r = table.response
    assert np.allclose(table.H @ table.H_dual.T, np.eye(r.nfreq), rtol=0, atol=1.0e-9)          # see _random_few_channel_config()

    W = _random_weights(rng, r.nfreq, 3)
    V = rng.uniform(0.1, 1, size=W.shape) * 10**rng.uniform(-3, 3, size=3)
    v = W**2 * V
    state = table.noise_state(W, v)
    exact = ExactDetrendedRows(r)
    err = 0.0

    # If the channels with W > 0 hardly constrain some combination of frequency splines, then the small number that is added to the
    # diagonal of G matters. (If they do not constrain it at all, it does not.) Such weights are not compared.
    G = np.einsum('fk,fi,fj->kij', W, r.phi_hat, r.phi_hat)
    eigenvalues = np.linalg.eigvalsh(G) / np.maximum(np.trace(G, axis1=1, axis2=2), 1.0e-30)[:, None]
    good_weights = ~np.any((eigenvalues > 1.0e-12) & (eigenvalues < 1.0e-4), axis=1)
    k0 = int(rng.integers(3))                                        # exact_share() is for one noise state
    q_exact = table.exact_share(W[:, k0], v[:, k0])

    for (gamma, nprofiles) in enumerate(r.nprofiles):
        q = table.surviving_share(gamma, state)
        kernels = PfVarianceConvolver.peak_finding_kernels(config.primary_trees[gamma].max_width)
        for i in rng.integers(len(q), size=2):
            n, delta, p = int(table.node_subband[gamma][i]), int(table.node_delay[gamma][i]), int(rng.integers(nprofiles))
            free = exact.free_rows(gamma, n, delta)[p] @ v
            for k in np.flatnonzero(good_weights):
                row = _explicit_detrended_row(config, detrender, gamma, int(r.flo[n]), int(r.fhi[n]), delta, kernels[p], W[:, k])
                want = (row @ V[:, k]) / free[k] if (free[k] > 0) else 1
                err = max(err, abs(q[i, p, k] - want))
                if k == k0:
                    err = max(err, abs(q_exact[gamma][i, p] - want))

    return f'nfreq={r.nfreq}, {r.plan.ntrees} trees, {detrender}', table, state, err


def _check_cells(rng, table, state):
    """max_over_cells() against interpolation with np.interp(), and all methods with cupy against numpy, in one random tree.

    Returns the largest error of each."""

    import cupy as cp

    r = table.response
    itree = int(rng.integers(r.plan.ntrees))
    tree = r.plan.trees[itree]
    (gamma, e, ndm) = (int(tree.primary_tree_index), int(tree.early_trigger_level), 1 << int(tree.tree_rank))
    ndm_cell = 4 << int(rng.integers(int(tree.tree_rank) - 1))
    q = table.surviving_share(gamma, state)
    cells = table.max_over_cells(itree, q, ndm_cell)
    assert cells.shape == (ndm // ndm_cell, tree.frequency_subbands.N, tree.nprofiles, q.shape[2])
    err = 0.0

    for _ in range(10):
        (c, i, p, k) = (int(rng.integers(x)) for x in cells.shape)
        [n] = [n for n in range(len(r.c)) if (r.flo[n], r.fhi[n]) == (tree.n_to_toplevel_flo(i), tree.n_to_toplevel_fhi(i))]
        s = (table.node_subband[gamma] == n)
        delay = (np.linspace(c, c+1, 5) * ndm_cell + (ndm if gamma else 0)) * 2**e              # over the full band
        y = np.interp(np.log(1 + delay), np.log(1 + table.node_delay[gamma][s] * 2.0**(r.rank - r.c[n])), q[s, p, k])
        err = max(err, abs(cells[c, i, p, k] - y.max()))

    gpu = table.to_cupy([gamma])
    W, v = (rng.random((r.nfreq, 2)) for _ in range(2))
    q = table.surviving_share(gamma, table.noise_state(W, v))
    q_gpu = gpu.surviving_share(gamma, gpu.noise_state(cp.asarray(W), cp.asarray(v)))
    diff = [q_gpu.get() - q, gpu.max_over_cells(itree, q_gpu, ndm_cell).get() - table.max_over_cells(itree, q, ndm_cell)]
    return err, max(np.max(np.abs(x)) for x in diff)


def _check_accuracy(rng):
    """The largest q in cells of 16 trial DMs, for 1000 to 4096 channels, against exact values from ExactDetrendedRows.

    With so many channels, the triangular functions are an approximation, and so is the interpolation between the nodes. All
    weights are equal, since ExactDetrendedRows needs this. Returns the smallest and the largest value of 1/sqrt(q) relative to
    the exact one, minus 1."""

    config = _random_map_config(rng)
    table = DetrenderLossTable(config, nt_node=128, nfreq_intervals=int(rng.integers(1, 7)), nt_unpadded=1024, nt_postpadding=256)
    r = table.response
    v = _random_noise(rng, r.nfreq, 4)
    state = table.noise_state(np.ones(v.shape), v)
    exact = ExactDetrendedRows(r)
    out = [np.zeros(1)]

    for gamma in range(len(r.nprofiles)):
        cells = table.max_over_cells(r.plan.dedispersion_tree_index(gamma, 0), table.surviving_share(gamma, state), 16)
        for _ in range(8):
            c, n = int(len(cells) * rng.random()**2), int(rng.integers(len(r.c)))              # more often at low DM
            edges = 16 * np.array([c, c+1]) + (16 * len(cells) if gamma else 0)               # delays over the full band
            (lo, hi) = edges / 2.0**(r.rank - r.c[n])
            want = 0
            for delta in np.unique(np.linspace(np.ceil(lo), min(np.floor(hi), 2**r.c[n] - 1), 4).astype(int)):
                free = exact.free_rows(gamma, n, int(delta)) @ v
                want = np.maximum(want, exact.rows(gamma, n, int(delta)) @ v / np.where(free > 0, free, 1))
            # Leave out subbands with little noise, and cells where nothing but DM 0 is a delay of the subband.
            good = (free > 0.05 * r.A[:len(free), :1] * v.mean(axis=0)) & (want > 1.0e-3)
            out.append(np.sqrt(want[good] / cells[c, n][good]) - 1)

    out = np.concatenate(out)
    return out.min(), out.max()


def _check_correction_factors(rng):
    """surviving_share() with the factors from correction_factors(), for 1000 to 4096 channels, against ExactDetrendedRows.

    All weights are equal, since ExactDetrendedRows needs this. For the noise that the factors belong to, q must be exact at the delay nodes.
    Returns the largest error, and the largest relative error of q without the factors."""

    config = _random_map_config(rng)
    table = DetrenderLossTable(config, nt_node=128, nfreq_intervals=int(rng.integers(1, 7)), nt_unpadded=1024, nt_postpadding=256)
    r = table.response
    v = _random_noise(rng, r.nfreq, 1)[:, 0]
    W = np.full(r.nfreq, 10**rng.uniform(-3, 3))                     # only ratios matter
    factors = table.correction_factors(W, v)
    state = table.noise_state(W[:, None], v[:, None])
    exact = ExactDetrendedRows(r)
    (err, err0) = (0.0, 0.0)

    for gamma in range(len(r.nprofiles)):
        q0 = table.surviving_share(gamma, state)[:, :, 0]
        q = table.surviving_share(gamma, state, factors[gamma])[:, :, 0]
        assert factors[gamma].shape == q.shape
        for i in rng.integers(len(q), size=10):
            (n, delta) = (int(x[gamma][i]) for x in (table.node_subband, table.node_delay))
            free = exact.free_rows(gamma, n, delta) @ v
            want = exact.rows(gamma, n, delta) @ v / np.where(free > 0, free, 1)
            good = (want > 1.0e-3) & (free > 1.0e-6 * r.nfreq * v.mean())        # the others are not corrected
            err = max(err, np.max(np.abs(q[i] / want - 1), where=good, initial=0))
            err0 = max(err0, np.max(np.abs(q0[i] / want - 1), where=good, initial=0))

    return err, err0


def test_detrender_loss_table(verbose=True):
    """DetrenderLossTable: exact with few channels, and a good approximation with many. See the functions _check_xxx().

    Needs a GPU."""

    rng = _rng()
    (description, table, state, err) = _check_against_explicit_fits(rng)
    (err_cells, err_gpu) = _check_cells(rng, table, state)
    (low, high) = _check_accuracy(rng)
    (err_corrected, err_uncorrected) = _check_correction_factors(rng)

    if verbose:
        atomic_print(f'    test_detrender_loss_table({description}): q to {err:.2g}; cells to {err_cells:.2g}; cupy to {err_gpu:.2g};'
                     f' with many channels, 1/sqrt(q) from {100*low:.2g}% to {100*high:.2g}%;'
                     f' q at the nodes to {err_uncorrected:.2g}, with correction factors to {err_corrected:.2g}')
    assert (err < 1.0e-5) and (err_cells < 1.0e-5) and (err_gpu < 1.0e-5), (err, err_cells, err_gpu)
    assert err_corrected < 1.0e-4, err_corrected
    assert (high < 0.1) and (low > -0.2), (high, low)
