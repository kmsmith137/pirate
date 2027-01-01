"""Tests of the variance map for a dedisperser with a detrender in front of it.

Dispatched from ``python -m pirate_frb test --vibe``.

A chain of three classes: DetrendedResponse has the inputs, ExactDetrendedRows is compared with
explicit matrices at a small size, and DetrendedVarianceMap with ExactDetrendedRows at CHIME's size.
A fourth class, DetrenderLossTable, has its own file: test_detrender_loss_table.py.

The variance map without a detrender is in pirate_frb.varmap. Its tests (varmap/tests.py) have some helpers that are used here.
"""

import numpy as np

from ..utils import atomic_print
from ..varmap.PfVarianceConvolver import PfVarianceConvolver
from ..varmap.SparseTile import SparseTile
from ..varmap.VarianceMap import VarianceMap
from ..varmap.tests import _itree, _random_config, _rng
from .DetrendedResponse import DetrendedResponse, lag_function
from .DetrendedVarianceMap import DetrendedVarianceMap
from .ExactDetrendedRows import ExactDetrendedRows
from .ReferenceJointSplineFit import one_pass_detrend


def _random_detrender(rng, config):
    """Random keyword arguments for DetrendedResponse(config, ...), for a small config."""

    ds = 1 << (int(config.num_primary_trees) - 1)           # must divide nt_node
    nt_node = ds * int(rng.integers(max(1, 4//ds), 32//ds + 1))
    nfreq = int(config.get_total_nfreq())
    return dict(nt_node = nt_node,
                nfreq_intervals = int(rng.integers(1, min(6, nfreq//4) + 1)),
                nt_unpadded = nt_node * int(rng.integers(1, 5)),
                nt_postpadding = nt_node * int(rng.integers(0, 4)),
                input_freq_descending = bool(rng.integers(2)))


def _explicit_detrended_row(config, detrender, gamma, flo, fhi, delta, h, W=None):
    """One exact row of the variance map with a detrender, from explicit matrices. Shape (nfreq,).

    The output is that of kernel 'h', in the tree 'gamma', for the tree-freq channels flo <= f < fhi and
    the delay 'delta' across them. If W (nfreq,) is given, then the detrender's fit has these weights, and its
    output is multiplied by them. The only code in common with ExactDetrendedRows is the channel map and
    the spline basis: the response of the output comes from the recursive definition of tree dedispersion,
    and the detrender is one_pass_detrend(), applied to the response in one window after another.
    """


    (Nh, Nu, Np) = (detrender['nt_node'], detrender['nt_unpadded'], detrender['nt_postpadding'])
    nfreq = int(config.get_total_nfreq())
    ds, Nb = 1 << gamma, Nu >> gamma                        # Nb: tree samples per chunk of the detrender (nt_unpadded)

    # Impulse response: resp[F,s] is the output at tree sample s, if the input is 1 in channel F and tree sample 0.
    cmap = np.asarray(config.make_channel_map())
    F = np.arange(nfreq)[:, None]
    w = np.maximum(np.minimum(cmap[flo:fhi], F+1) - np.maximum(cmap[flo+1:fhi+1], F), 0.0)      # (nfreq, fhi-flo)
    x = np.zeros((nfreq * (fhi-flo), 1, delta+1))
    x[:, 0, 0] = w.reshape(-1)
    for k in range(int(np.log2(fhi-flo))):
        x = SparseTile._dense_dd(x, k)
    resp = np.array([np.convolve(row, h) for row in x[:, delta, :]])
    if detrender['input_freq_descending']:
        resp = resp[::-1]

    # The outputs at all times t0 in the detrender's chunk 0, as linear functionals of the detrender's output: L[t0,F,t],
    # where t runs over its chunks -B, ..., 0.
    B = -(-(resp.shape[1] - 1) // Nb)
    L = np.zeros((Nb, nfreq, (B+1) * Nb))
    for t0 in range(Nb):
        for s in range(resp.shape[1]):
            L[t0, :, B*Nb + t0 - s] = resp[:, s]
    L = np.repeat(L, ds, axis=2) / ds**0.5

    # The detrender's output in a chunk is W times a projection of its window. This is a symmetric matrix, since the
    # projection is orthogonal with respect to the weights W. So the adjoint is easy.
    W = np.ones(nfreq) if (W is None) else W
    adj = np.zeros((Nb, nfreq, (B+1)*Nu + Nh + Np))
    for b in range(B+1):
        win = np.zeros((Nb, nfreq, Nh + Nu + Np))
        win[:, :, Nh:Nh+Nu] = L[:, :, b*Nu:(b+1)*Nu]
        adj[:, :, b*Nu : (b+1)*Nu + Nh + Np] += W[:, None] * one_pass_detrend(win, np.tile(W[:, None], win.shape[2]), Nh,
                                                                                    detrender['nfreq_intervals'])

    return np.sum(adj**2, axis=(0, 2)) / Nb


def test_exact_detrended_rows(verbose=True):
    """ExactDetrendedRows, on a drawn config and a drawn detrender. No GPU.

    Without the detrender, its rows are those of VarianceMap, for every tree (an output of an
    early-trigger tree is looked up in the tree without early trigger). With the detrender, a row
    equals the one from explicit matrices, _explicit_detrended_row(). Errors are relative to the largest
    element of the row without detrender, since the detrender can remove almost everything. The worst
    errors in 600 draws were 2e-14 without the detrender, and 3e-14 with it.
    """


    rng = _rng()
    config = _random_config(rng)
    while config.get_total_nfreq() < 4:         # too few for the frequency splines (1% of the draws)
        config = _random_config(rng)
    detrender = _random_detrender(rng, config)
    response = DetrendedResponse(config, **detrender)
    exact = ExactDetrendedRows(response)
    vm = VarianceMap(config, coarse=False)
    order = slice(None, None, -1) if detrender['input_freq_descending'] else slice(None)
    err_free = err_det = 0.0

    for (itree, tree) in enumerate(vm.plan.trees):
        fs, gamma = tree.frequency_subbands, int(tree.primary_tree_index)
        D, M, P = 1 << (int(tree.tree_rank) - int(fs.pf_rank)), int(fs.M), int(tree.nprofiles)
        n_map = vm.plan.n_index_mapping(_itree(config, gamma), itree)
        dense = vm.dense(itree).reshape(D, M, P, -1)[..., order]

        for _ in range(4):
            d, m = int(rng.integers(D)), int(rng.integers(M))
            n, delta = int(fs.m_to_n[m]), (d + (D if gamma else 0))
            delta = (delta << int(fs.n_to_level[n])) + int(fs.m_to_d[m])
            free = exact.free_rows(gamma, n_map[n], delta)
            err_free = max(err_free, np.max(np.abs(free - dense[d, m]) / free.max(axis=1, keepdims=True)))

        # The last output of each tree also with the detrender, for one kernel.
        n, p = n_map[n], int(rng.integers(P))
        h = PfVarianceConvolver.peak_finding_kernels(int(tree.primary_tree.max_width))[p]
        want = _explicit_detrended_row(config, detrender, gamma, int(response.flo[n]), int(response.fhi[n]), delta, h)
        got = exact.rows(gamma, n, delta)[p]
        err_det = max(err_det, np.max(np.abs(got - want)) / free[p].max())

    if verbose:
        atomic_print(f'    test_exact_detrended_rows(nfreq={response.nfreq}, {vm.ntrees} trees, {detrender}): error'
                     f' {err_free:.2g} without the detrender, {err_det:.2g} with it')
    if (err_free > 1.0e-11) or (err_det > 1.0e-11):
        atomic_print(f'test_exact_detrended_rows: FAILED. The config was:\n{config.to_yaml_string()}')
        raise AssertionError((err_free, err_det))


def _map_config(rank, nfreq, subband_counts, max_widths, num_early_triggers):
    """A DedispersionConfig that DetrendedVarianceMap accepts. The last two arguments have one element per primary tree."""

    from ..pirate_pybind11 import DedispersionConfig, PrimaryTree

    config = DedispersionConfig()
    config.zone_nfreq = config.zone_nfreq_coarse = [int(nfreq)]
    config.zone_freq_edges = [400.0, 800.0]
    config.time_sample_ms = 0.98304
    config.dtype = np.float32
    config.toplevel_tree_rank = rank
    config.time_samples_per_chunk = 4096
    config.frequency_subband_counts = [int(x) for x in subband_counts]
    config.primary_trees = [PrimaryTree(int(e), int(w), 64, 64) for (e, w) in zip(num_early_triggers, max_widths)]
    config.beams_per_gpu = config.beams_per_batch = config.num_active_batches = 1
    config.validate()
    return config


def _random_map_config(rng):
    """A small random config for DetrendedVarianceMap: tree rank 12, the smallest that it accepts."""

    from ..pirate_pybind11 import FrequencySubbands

    subband_counts = FrequencySubbands.make_random_subband_counts(int(rng.integers(0, 4)))
    max_early = 0
    while (max_early < 3) and FrequencySubbands.can_early_trigger(subband_counts, max_early + 1):
        max_early += 1

    # From one primary tree to the next, max_width is constant or drops by a factor 2, and num_early_triggers is constant or
    # increases by 1.
    (widths, num_early) = ([int(rng.choice([4, 8, 16, 32]))], [int(rng.integers(min(max_early, 1) + 1))])
    for _ in range(rng.integers(4)):
        widths.append(max(widths[-1] >> int(rng.integers(2)), 1))
        num_early.append(min(num_early[-1] + int(rng.integers(2)), max_early))
    return _map_config(12, rng.integers(1000, 4097), subband_counts, widths, num_early)


def _random_noise(rng, nfreq, K):
    """K random noise spectra v[F,k], similar to those of CHIME.

    Each has a ripple and a slope, small random differences between neighbors, and up to half of the
    band masked, in pieces of at least 16 channels."""

    x = np.arange(nfreq) / nfreq
    v = np.zeros((nfreq, K))
    for k in range(K):
        ripple = 1 + rng.uniform(0, 0.65) * np.sin(2*np.pi * (13*x + rng.random()))
        v[:, k] = ripple * np.exp(rng.uniform(-1, 1) * x + rng.uniform(0, 0.1) * rng.normal(size=nfreq))
        v[(rng.random(nfreq//16 + 1) < rng.uniform(0, 0.5))[np.arange(nfreq) // 16], k] = 0
        for _ in range(rng.integers(5)):
            lo = rng.random()
            v[(x > lo) & (x < lo + rng.uniform(0, 0.1)), k] = 0
    return v


def _variance_by_loops(m, itree, dc, i, p, state, V_outside):
    """One element (dc, i, p) of DetrendedVarianceMap.variances() and flag(), with plain loops, for noise that changes with time.

    i is the subband. 'state' has shape (nq, ncells, ngroups_tree) and V_outside has shape (ncells, 256). Returns (variance,
    flag, scale), where 'scale' is an upper limit for the variance without a detrender: rounding errors are relative to it.
    """

    r = m.response
    tree = r.plan.trees[itree]
    gamma, e = int(tree.primary_tree_index), int(tree.early_trigger_level)
    flo, fhi = int(tree.n_to_toplevel_flo(i)), int(tree.n_to_toplevel_fhi(i))
    [n] = [n for n in range(len(r.c)) if (r.flo[n], r.fhi[n]) == (flo, fhi)]
    group_size = r.ntree // 256
    inside = range(flo // group_size, fhi // group_size)
    C_in, C_guard, C_out, weights = (x[gamma][n] for x in (m.C_in, m.C_guard, m.C_out, m.node_weights))
    first = 0 if (gamma == 0) else r.ntree // 128
    out, flag, scale = -np.inf, False, 0.0

    # The weights array's cell dc covers 2^e cells of the tree without early trigger.
    for c in range(dc * 2**e, (dc+1) * 2**e):
        y = guard = pairs = V_sum = Q_sum = nchan = outside = 0.0
        for (jj, j) in enumerate(inside):
            y += float(C_in[c, p, jj]) * float(state[0, c, j])
            guard += float(C_guard[c, p, jj]) * float(state[1, c, j]) if m.guard else 0.0
            pairs += float(m.pair_acf[first + c, p, j]) * float(state[2, c, j]) if (m.pair_acf is not None) else 0.0
            V_sum += float(state[0, c, j])
            Q_sum += float(state[1, c, j])
            nchan += m.group_share[[j]].sum()
        for j in range(256):
            if j not in inside:
                outside += sum(float(weights[c, u]) * float(C_out[u, p, j]) for u in range(weights.shape[1])) * float(V_outside[c, j])
        y = (y + np.sqrt(guard) + outside) / (fhi - flo)
        if V_sum > 0:
            y *= 1 + pairs / V_sum

        mean_all = sum(float(x) for x in V_outside[c]) / r.nfreq
        flag |= not (np.all(np.isfinite(state[:, c])) and np.isfinite(mean_all) and (V_sum > 0) and (V_sum**2 >= 200 * Q_sum)
                     and (V_sum / nchan >= 0.01 * mean_all))
        out = max(out, y)
        scale = max(scale, float(r.A[p, 0]) * (V_sum + mean_all * r.nfreq) / (fhi - flo))

    return out, flag, scale


def _check_free_variances(config, m, rng):
    """T^free, the variance of single channels without the detrender, against VarianceMap. All cells, and a few channels.

    Returns the largest error, relative to |h_p|^2."""

    r = m.response
    descending = (r.channel_map[0] < r.channel_map[-1])
    pieces = m._find_pieces()
    T = np.array([m._free_variances(c, pieces) for c in range(r.ntree // 64)])         # [cell, p, element of group_share]
    vm = VarianceMap(config, coarse=True)
    err = 0.0

    for F in rng.integers(r.nfreq, size=8):
        f = r.w[:, [F]].nonzero()[0]
        T_F = T[:, :, m.group_share.tocoo().col == F].sum(axis=2)
        for (tree, A) in zip(r.plan.trees, vm.column(r.nfreq-1-F if descending else F)):
            first = r.ntree // 128 if (tree.primary_tree_index > 0) else 0
            want = T_F[first::(1 << tree.early_trigger_level), :A.shape[2]]
            for i in range(A.shape[1]):
                flo, fhi = tree.n_to_toplevel_flo(i), tree.n_to_toplevel_fhi(i)
                if flo <= f.min() and f.max() < fhi:             # T^free is for channels inside the subband
                    err = max(err, np.max(np.abs(A[:, i] * (fhi-flo) - want) / r.A[:A.shape[2], 0]))
    return err


def _check_lags(m, rng):
    """lags() against the exact lag function of tree dedispersion, averaged over each group, in a few cells of each tree.

    Returns the largest difference, in samples of the tree."""


    r = m.response
    err = 0.0
    for (itree, tree) in enumerate(r.plan.trees):
        gamma, e = int(tree.primary_tree_index), int(tree.early_trigger_level)
        ncells, ngroups, N = int(tree.ndm_wt) << e, 256 >> e, int(tree.frequency_subbands.N)
        tau, tau_mid = m.lags(itree)
        assert (tau.shape == (ncells, ngroups)) and (tau_mid.shape == (ncells, N))
        for c in rng.integers(ncells, size=4):
            delta = 64 * (int(c) + (r.ntree // 128 if gamma else 0)) + 32              # over the full band, middle of the cell
            lag = lag_function(r.rank - e, np.arange(r.ntree >> e), delta >> e) * 2**gamma
            errs = list(tau[c] - lag.reshape(ngroups, -1).mean(axis=1))
            for i in range(N):
                f = (tree.n_to_toplevel_flo(i) + tree.n_to_toplevel_fhi(i)) // 2       # middle of the subband
                errs.append(tau_mid[c, i] - (lag[f-1] + lag[f]) / 2)
            err = max(err, np.max(np.abs(errs)) / 2**gamma)
    return err


def _check_evaluation(m, rng):
    """noise_state(), variances() and flag(), with numpy and cupy, against _variance_by_loops(). A few elements of each tree.

    The noise is either constant, or it changes with time in a random way: each cell and group has the noise state of a random
    spectrum. Returns (error with numpy, error with cupy, number of elements, number of flagged ones). The errors are relative
    to the variance without the detrender.
    """

    import cupy as cp

    r = m.response
    m_gpu = m.to_cupy()

    # 12 noise spectra. In some, parts of the band have less noise or none, and one of them can have a channel with much
    # noise, or infinite noise.
    v = _random_noise(rng, r.nfreq, 12)
    v *= rng.choice([1, 1, 1.0e-3, 0], size=(8, 12))[np.arange(r.nfreq) * 8 // r.nfreq]
    v[rng.integers(r.nfreq), rng.integers(12)] = rng.choice([1, 1.0e4, np.inf])

    with np.errstate(invalid='ignore'):                          # 0 * inf
        ring = m.noise_state(v)                                  # [q,j,k]
        ring_gpu = m_gpu.noise_state(cp.asarray(v)).get()
    assert np.allclose(ring, ring_gpu, rtol=1.0e-6, atol=0, equal_nan=True)
    err = err_gpu = 0.0
    nloops = nflag = 0

    for (itree, tree) in enumerate(r.plan.trees):
        e, N, K = int(tree.early_trigger_level), int(tree.frequency_subbands.N), 3
        ncells, ngroups = int(tree.ndm_wt) << e, 256 >> e

        # 'state' and 'V_outside' are what the loops use. In 'args', constant noise has no axis for the cells.
        if rng.random() < 0.3:
            args = (ring[:, :, :K], None)
            state = np.broadcast_to(ring[:, None, :, :K], (len(ring), ncells, 256, K))
            V_outside = np.broadcast_to(ring[0, :, :K], (ncells, N, 256, K))
        else:
            k_in = np.sort(rng.integers(12, size=(ncells, ngroups, K)), axis=1)        # which noise state each group has
            k_out = rng.integers(12, size=(ncells, N, 1, K))
            state = ring[:, np.arange(ngroups)[:, None], k_in]
            V_outside = ring[0][np.arange(256)[:, None], k_out]
            args = (state, V_outside)

        args_gpu = [None if (x is None) else cp.asarray(x) for x in args]
        with np.errstate(invalid='ignore'):
            y, bad = m.variances(itree, *args), m.flag(itree, *args)
        y_gpu, bad_gpu = m_gpu.variances(itree, *args_gpu).get(), m_gpu.flag(itree, *args_gpu).get()

        assert y.shape == y_gpu.shape == (tree.ndm_wt, N, tree.nprofiles, K)
        assert np.array_equal(bad, bad_gpu)
        assert np.all(np.isfinite(y) | bad[:, :, None])

        for _ in range(4):
            (dc, i, p, k) = (int(rng.integers(x)) for x in y.shape)
            with np.errstate(invalid='ignore'):
                (want, flag, scale) = _variance_by_loops(m, itree, dc, i, p, state[..., k], V_outside[:, i, :, k])
            assert flag == bad[dc, i, k], (itree, dc, i, k)
            nloops, nflag = nloops + 1, nflag + int(flag)
            if np.isfinite(scale) and (scale > 0):
                err = max(err, abs(y[dc, i, p, k] - want) / scale)
                err_gpu = max(err_gpu, abs(y_gpu[dc, i, p, k] - want) / scale)

    return err, err_gpu, nloops, nflag


def test_detrended_variance_map(verbose=True):
    """DetrendedVarianceMap at a small size, on a drawn config and a drawn detrender.

    Tests everything but its accuracy, which is poor at this size and is tested in
    test_detrended_variance_map_accuracy().

    The parts are in the functions _check_xxx(). In addition, both channel orders must give the same arrays.

    """


    rng = _rng()
    config = _random_map_config(rng)
    nt_node = 8 * int(rng.integers(4, 65))
    kwargs = dict(nt_node = nt_node,
                  nfreq_intervals = int(rng.integers(1, 7)),
                  nt_unpadded = nt_node * int(rng.integers(1, 9)),
                  nt_postpadding = nt_node * int(rng.integers(0, 3)),
                  guard = bool(rng.random() < 0.8))
    descending = bool(rng.integers(2))
    rho = rng.uniform(0, 0.2, size=16) if (rng.random() < 0.7) else None
    m = DetrendedVarianceMap(config, input_freq_descending=descending, channel_correlation=rho, **kwargs)
    nfreq = m.response.nfreq

    err_free = _check_free_variances(config, m, rng)
    err_lag = _check_lags(m, rng)
    (err, err_gpu, nloops, nflag) = _check_evaluation(m, rng)

    if verbose:
        atomic_print(f'    test_detrended_variance_map({nfreq=}, {m.response.plan.ntrees} trees, {kwargs}): T^free to {err_free:.2g};'
                     f' lags to {err_lag:.2g} samples; variances to {err:.2g} (numpy), {err_gpu:.2g} (cupy);'
                     f' {nflag} of {nloops} elements flagged')

    # Largest values in 120 draws: 3e-15, 0.56, 2e-7, 2e-7.
    assert (err_free < 1.0e-10) and (err_lag < 1.0) and (err < 1.0e-5) and (err_gpu < 1.0e-5), (err_free, err_lag, err, err_gpu)

    # Another map is slow, so not in every iteration. The pair (F, F+16) is (F', F'+16) in the other order, where
    # F' = nfreq - 17 - F.
    if rng.random() < 0.5:
        rho2 = None if (rho is None) else rho[(nfreq - 17 - np.arange(16)) % 16]
        m2 = DetrendedVarianceMap(config, input_freq_descending=(not descending), channel_correlation=rho2, **kwargs)
        v = _random_noise(rng, nfreq, 3)
        pairs = [(m.noise_state(v), m2.noise_state(v[::-1]))]
        for name in ['C_in', 'C_guard', 'C_out']:
            pairs += [(a, b) for (x, y) in zip(getattr(m, name), getattr(m2, name)) for (a, b) in zip(x, y) if a is not None]
        if rho is not None:
            pairs.append((m.pair_acf, m2.pair_acf))
        for (a, b) in pairs:
            assert np.allclose(a, b, rtol=1.0e-6, atol=1.0e-5*a.max())


def _correlation_factor(response, n, delta, p, rho, v):
    """The factor by which correlations between channels change the variance of an output.

    This is the variance if the channels F and F+16 have correlation rho[F % 16], divided by the
    variance for independent channels. Both without the detrender. 'v' has shape (nfreq, K), and the
    result has shape (K,)."""

    import scipy.sparse

    # resp[F,l]: response to channel F at lag l. The covariance of two channels is a sum over pairs of lags.
    w = response.w[response.flo[n] : response.fhi[n]].tocoo()
    lag = lag_function(int(response.c[n]), w.row, delta)
    A = response.A[p]
    nlag = delta + len(A)
    resp = scipy.sparse.csr_matrix((w.data, (w.col, lag)), shape=(response.nfreq, nlag))
    acf = scipy.sparse.diags_array(np.concatenate([A[:0:-1], A]), offsets=np.arange(1-len(A), len(A)), shape=(nlag, nlag))
    resp_acf = scipy.sparse.csr_matrix(resp @ acf)
    own = np.asarray(resp_acf.multiply(resp).sum(axis=1)).ravel()
    pair = np.asarray(resp_acf[:-16].multiply(resp[16:]).sum(axis=1)).ravel()
    return 1 + 2 * (pair * np.resize(rho, len(pair))) @ np.sqrt(v[:-16] * v[16:]) / (own @ v)


def test_detrended_variance_map_accuracy(verbose=True):
    """DetrendedVarianceMap at the size of CHIME, against exact variances from ExactDetrendedRows, for random outputs.

    The map must be close to the largest exact variance in each cell.

      - Noise similar to CHIME's: at most 2% too low, or 4% in the 8 lowest cells, which have no guard. Below cell 64 (a delay of
        4096 samples of the tree), 95% of the values are less than 10% too high, and all are less than 40% too high. Above, 4%
        and 16%. The largest values are for long kernels, if the detrender removes most of their variance.
      - A single channel has all the noise: at most 5% too low, except in the 8 lowest cells. All channels are tried.
      - The factor for correlated channels: within 0.02 of the exact factor without a detrender.

    In the first four cells (below DM 13 in CHIME), the variance changes by large factors inside a cell, and only the lower limits
    are checked. The config and the detrender are those of CHIME's pipeline, not random, since the algorithm has constants that were chosen
    for them. Takes about 7 seconds, so it is not run in every iteration. The worst values in 100 runs were 0.5 to 0.8 of the limits.
    """

    import copy

    rng = _rng()
    subband_counts = [0, 0, 0, 3, 1] if (rng.random() < 0.5) else [0, 5, 7, 3, 1]
    config = _map_config(15, 16384, subband_counts, [32, 16, 8, 4], [0, 0, 0, 0])
    rho = rng.uniform(0, 0.2, size=16)
    m_corr = DetrendedVarianceMap(config, nt_node=512, nfreq_intervals=6, nt_unpadded=4096, nt_postpadding=1024, channel_correlation=rho)
    m = copy.copy(m_corr)                                        # the same map for independent channels
    m.pair_acf = None
    r = m.response
    exact = ExactDetrendedRows(r)

    noise = _random_noise(rng, r.nfreq, 20)
    state = m.noise_state(noise)
    group_share = m.group_share.toarray()
    err_low = err_single = err_corr = 0.0
    err_high = []                                                # in units of the limits 40% and 16%

    for itree in [0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3]:
        y, y_corr = m.variances(itree, state), m_corr.variances(itree, state)
        n, c = int(rng.integers(len(r.c))), int(len(y) * rng.random()**2)              # more often at low DM
        cell = c + (len(y) if (itree > 0) else 0)                # trees with itree > 0 have the upper half of the delays

        # The exact variances, for all delays of the subband in this cell, or for four of them if the delays are long.
        ndelays = 64 >> (r.rank - r.c[n])
        delays = np.arange(cell * ndelays, (cell+1) * ndelays)
        if cell >= 8:
            delays = np.unique(np.concatenate([delays[[0, -1]], rng.choice(delays, size=2)]))
        rows = np.array([exact.rows(itree, n, int(d)) for d in delays])                # [delay, p, F]

        good = ~m.flag(itree, state)[c, n]
        if good.any():
            err = y[c, n][:, good] / np.max(rows @ noise[:, good], axis=0) - 1
            err_low = min(err_low, err.min() if (cell >= 8) else err.min() / 2)
            if cell >= 4:
                err_high.append(err.ravel() / (0.4 if (cell < 64) else 0.16))
            p, d = int(rng.integers(err.shape[0])), int(delays[len(delays)//2])
            factor = _correlation_factor(r, n, d, p, rho, noise[:, good])
            err_corr = max(err_corr, np.max(np.abs(y_corr[c, n, p, good] / y[c, n, p, good] - factor)))

        # Noise with v_F = 1 in a single channel, for all channels that are completely inside the subband. Then V_j and Q_j are
        # both equal to the share of the channel in group j, and there is no noise from outside.
        if cell >= 8:
            inside = np.asarray(r.w[r.flo[n]:r.fhi[n]].sum(axis=0)).ravel() > 1 - 1.0e-9
            g = group_share[r.flo[n]//128 : r.fhi[n]//128, inside]
            y1 = (m.C_in[itree][n][c] @ g + np.sqrt(m.C_guard[itree][n][c] @ g)) / 2.0**r.c[n]
            err_single = min(err_single, np.min(y1 / np.max(rows[:, :, inside], axis=0)) - 1)

    err_high = np.concatenate(err_high)
    (q95, worst) = (np.quantile(err_high, 0.95), np.max(err_high))
    if verbose:
        atomic_print(f'    test_detrended_variance_map_accuracy({len(r.c)} subbands), measured (limit): ordinary noise {-100*err_low:.2f}% (2%)'
                     f' too low; too high by {q95:.2f} (0.25) for 95% of the values, {worst:.2f} (1) in the worst case;'
                     f' single channels {-100*err_single:.1f}% (5%) too low; correlated channels to {err_corr:.2g} (0.02)')
    assert err_low > -0.02
    assert (q95 < 0.25) and (worst < 1)
    assert err_single > -0.05
    assert err_corr < 0.02


def test_detrended_varmap(iteration=0):
    """All tests of this file. The one at the size of CHIME (about 7 seconds) runs on iteration 0 only."""
    if iteration == 0:
        test_detrended_variance_map_accuracy()
    test_exact_detrended_rows()
    test_detrended_variance_map()
