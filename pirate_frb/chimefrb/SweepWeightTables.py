"""SweepWeightTables: everything that AspirationalSnrmapWeights can compute before it has seen any data.

The formulas are at the top of AspirationalSnrmapWeights.py, and this file uses the same names. The tables depend on the
dedispersion config, the detrender's geometry, and two small data files, which are described at the functions that read
them, read_typical_noise() and read_loss_correction().

The tests are in test_aspirational_snrmap_weights.py.
"""

import os
from types import SimpleNamespace

import numpy as np
import scipy.sparse

from ..fast_varmap import compute_detrender_free_varcoarse
from ..varmap import DetrenderLossTable
from ..varmap.DetrendedResponse import lag_function


NT_CELL = 512                # samples in a time cell of the peak-finding weights
NGROUPS = 256                # groups of channels, with equal steps of dispersion delay

# The factors q and Y of a tree that starts at DM 0 are computed in every DM cell of the weights array. In the other trees they
# change slowly with DM, and are computed in cells of this many trial DMs.
NDM_CELL_HIGH_DM = 64

Q_MAX = 20.0                 # upper limit of q, only against garbage. The largest correct values are about 3

# The correlation of the noise is given for pairs of channels with this distance.
CORRELATED_DISTANCE = 16

# The fit in _fit_coherence().
_NTERMS = 3
_NFREQ_BINS = 256
_NDELAYS = 512
_NITER = 20
_NSWEEPS = 30


####################################   the data files   ####################################


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def _read_npz(filename, keys):
    """The arrays of an .npz file, as a dict. A name without a directory is a file in pirate_frb/chimefrb/data/."""

    path = str(filename)
    if not os.path.dirname(path):
        path = os.path.join(DATA_DIR, path)
    if not os.path.isfile(path):
        raise ValueError(f'AspirationalSnrmapWeights: no such file: {path}')
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if missing := sorted(set(keys) - set(d)):
        raise ValueError(f'AspirationalSnrmapWeights: {path} has no array(s) {missing}. It has {sorted(d)}')
    return d


def _check_band(filename, d, config):
    """The file must be for the frequency channels of the config."""

    (nfreq, edges) = (np.asarray(config.zone_nfreq), np.asarray(config.zone_freq_edges, dtype=float))
    if not (np.array_equal(d['zone_nfreq'], nfreq) and (d['zone_freq_edges'].shape == edges.shape)
            and np.allclose(d['zone_freq_edges'], edges, rtol=1.0e-6)):
        raise ValueError(f"AspirationalSnrmapWeights: {filename} is for another band: zone_nfreq={d['zone_nfreq'].tolist()} and"
                         f" zone_freq_edges={d['zone_freq_edges'].tolist()}, but the dedispersion config has {nfreq.tolist()} and"
                         f" {edges.tolist()}")


def read_typical_noise(filename):
    """Reads the noise of an ordinary beam, which AspirationalSnrmapWeights calls its "typical noise".

    The file is a numpy .npz file with these arrays:

    - ``W``, ``V``, shape (nfreq,) -- for each channel, the weight of the detrender's fit, and the noise variance of the
      intensity. Only ratios between channels matter. 0 is a channel that is not used. Channel 0 has the highest frequency.
    - ``zone_nfreq``, ``zone_freq_edges`` -- the channels, as in a dedispersion config.
    - ``description`` -- a string that says where the numbers come from.

    Returns a dict with the arrays, where W and V are float64. Raises ValueError if something is wrong with the file. Whether it is for the
    right channels is checked by check_typical_noise(), when they are known."""

    d = _read_npz(filename, ['W', 'V', 'zone_nfreq', 'zone_freq_edges', 'description'])
    (W, V) = (d[k].astype(np.float64) for k in ['W', 'V'])
    nfreq = int(np.sum(d['zone_nfreq']))
    if (W.shape != (nfreq,)) or (V.shape != (nfreq,)):
        raise ValueError(f'AspirationalSnrmapWeights: {filename}: expected W and V to have shape ({nfreq},), got {W.shape} and {V.shape}')
    if not (np.all(np.isfinite(W)) and np.all(np.isfinite(V)) and (W.min() >= 0) and (V.min() >= 0) and np.any(W*V > 0)):
        raise ValueError(f'AspirationalSnrmapWeights: {filename}: W and V must be finite, not negative, and not all zero')
    return {**d, 'W': W, 'V': V}


def check_typical_noise(filename, d, config):
    """Raises ValueError if the file is not for the frequency channels of the dedispersion config. 'd' is from read_typical_noise()."""
    _check_band(filename, d, config)


def read_loss_correction(filename, **detrender):
    """Reads correction factors for the approximations in DetrenderLossTable.

    That class computes the factor q, the share of the noise that survives the detrender, approximately. The file has
    the ratio (exact q) / (approximate q), for noise similar to that of real beams. It is a numpy .npz file with these arrays, where
    i is the tree:

    - ``correction_{i}``, shape (nnodes, nprofiles) -- the factors.
    - ``subband_{i}``, ``delay_{i}``, shape (nnodes,) -- the outputs that they are for: subband of the tree, and delay across the
      subband in samples of the tree. They must be the delay nodes of DetrenderLossTable.
    - ``zone_nfreq``, ``zone_freq_edges``, ``toplevel_tree_rank``, ``nt_node``, ``nfreq_intervals``, ``nt_unpadded``,
      ``nt_postpadding`` -- the dedispersion config and the detrender that the factors are for.
    - ``description`` -- a string that says where the numbers come from.

    Returns a dict with zone_nfreq, zone_freq_edges, toplevel_tree_rank, and 'trees', a list with one namespace (subband, delay, correction)
    per tree. Raises ValueError if the file is for another detrender. ('detrender' has nt_node, nfreq_intervals, nt_unpadded and
    nt_postpadding.) Whether it is for the right dedispersion config is checked by check_loss_correction(), when the config is known, and
    the nodes are checked in SweepWeightTables."""

    d = _read_npz(filename, ['zone_nfreq', 'zone_freq_edges', 'toplevel_tree_rank', 'description', *detrender])
    for (k, want) in detrender.items():
        _check_loss_parameter(filename, d, k, want)
    out = []
    while f'correction_{len(out)}' in d:
        i = len(out)
        t = SimpleNamespace(**{k: d.get(f'{k}_{i}', np.zeros(0)) for k in ['subband', 'delay', 'correction']})
        if (t.correction.ndim != 2) or (t.subband.shape != t.correction.shape[:1]) or (t.delay.shape != t.subband.shape):
            raise ValueError(f'AspirationalSnrmapWeights: {filename}: the arrays of tree {i} have the shapes {t.subband.shape},'
                             f' {t.delay.shape} and {t.correction.shape}, expected (n,), (n,) and (n, nprofiles)')
        if not (np.all(np.isfinite(t.correction)) and (t.correction.min() > 0)):
            raise ValueError(f'AspirationalSnrmapWeights: {filename}: correction_{i} must be finite and positive')
        out.append(t)
    return {'trees': out, **{k: d[k] for k in ['zone_nfreq', 'zone_freq_edges', 'toplevel_tree_rank']}}


def _check_loss_parameter(filename, d, k, want):
    if int(d[k]) != want:
        raise ValueError(f'AspirationalSnrmapWeights: {filename} is for {k}={int(d[k])}, but here {k}={want}. (The file is only'
                         f' valid for one dedispersion config and one detrender. loss_correction: null does without it.)')


def check_loss_correction(filename, d, config):
    """Raises ValueError if the file is for another dedispersion config. 'd' is from read_loss_correction()."""
    _check_band(filename, d, config)
    _check_loss_parameter(filename, d, 'toplevel_tree_rank', int(config.toplevel_tree_rank))


####################################   the tables   ####################################


class SweepWeightTables:
    """The tables of :class:`AspirationalSnrmapWeights`, as numpy arrays in host memory.

    Attributes (read-only):

    - ``loss`` -- the :class:`~pirate_frb.varmap.DetrenderLossTable`, from which q is computed.
    - ``group_matrix`` (3*256, nfreq) -- a scipy.sparse matrix, float32: element (256*a + j, F) is ``g_jF rho_a(F)``.
    - ``trees`` -- one namespace per tree, see below.

    A tree has ``N`` subbands and ``P`` profiles. The factors of the variance are constant in cells of ``ndm_cell`` trial DMs, which
    can be larger than the DM cells of the weights array. For the d-th of these cells, subband n and profile p:

    - ``ncells``, ``ndm_cell`` (int) -- the number of cells, and trial DMs per cell.
    - ``gamma``, ``early_trigger_level`` (int) -- the tree has a time resolution of ``2^gamma`` samples, and uses the upper
      ``1/2^early_trigger_level`` of the band (in terms of dispersion delay).
    - ``ngroups``, ``nsegments`` (int) -- the tree's band is the first ``ngroups`` groups of channels. In ``nsegments`` equal parts, ...
    - ``n_to_flo``, ``n_to_fhi`` (N,) -- ... subband n has the parts ``n_to_flo[n]`` to ``n_to_fhi[n]-1``. int32.
    - ``delay0``, ``ddelay`` (int) -- cell d has the delays from ``delay0 + d*ddelay`` to ``delay0 + (d+1)*ddelay``, over the tree's
      band, in input samples.
    - ``kernel_length`` (int) -- length of the longest peak-finding kernel, in input samples.
    - ``kernel_delay`` (int) -- on average, the kernels look at the noise this many input samples before the time of the output.
    - ``first_cell`` (ncells, N) -- int32: the first time cell, counted from the start of the stream, whose sweeps don't
      reach back to before the start.
    - ``U`` (ncells, N, P, 3), ``Y_flat``, ``c``, ``q_typ`` (ncells, N, P) -- float32, contiguous.
    - ``correction`` (nnodes, P) -- float32: the correction factors at the delay nodes of ``loss``, or None. It is 1 at the nodes of
      subbands that the tree doesn't have.
    """

    def __init__(self, config, *, nt_node, nfreq_intervals, nt_unpadded, nt_postpadding, channel_correlation, typical_noise,
                 loss_correction):
        """Compute the tables. This takes about 10 seconds at CHIME's size, on the current GPU.

        Parameters
        ----------
        config : DedispersionConfig
            As in AspirationalSnrmapWeights.
        nt_node, nfreq_intervals, nt_unpadded, nt_postpadding : int
            The geometry of the detrender, see DetrendedResponse.
        channel_correlation : array of shape (16,)
            See AspirationalSnrmapWeights.
        typical_noise : pair of arrays of shape (nfreq,)
            (W, V), from :func:`read_typical_noise`.
        loss_correction : list or None
            From :func:`read_loss_correction`.
        """

        self.loss = DetrenderLossTable(config, nt_node=nt_node, nfreq_intervals=nfreq_intervals, nt_unpadded=nt_unpadded,
                                       nt_postpadding=nt_postpadding, input_freq_descending=True)
        r = self._response = self.loss.response
        self.trees = [self._describe_tree(t) for t in r.plan.trees]

        g = r.group_share(NGROUPS)
        (Q_delays, Q, rho) = _fit_coherence(r)
        self.group_matrix = scipy.sparse.vstack([g.multiply(x[None, :]) for x in rho]).tocsr().astype(np.float32)
        group_sums = np.stack([g @ x for x in rho])                  # C_aj for v=1

        (W, V) = typical_noise
        v = W**2 * V
        state = self.loss.noise_state(W[:, None], v[:, None])
        free = compute_detrender_free_varcoarse(r.plan, np.ones(r.nfreq))

        if (loss_correction is not None) and (len(loss_correction) != len(self.trees)):
            raise ValueError(f'AspirationalSnrmapWeights: the file for loss_correction is for {len(loss_correction)} trees, but the'
                             f' dedispersion config has {len(self.trees)}')

        for (i, (t, dtree)) in enumerate(zip(self.trees, r.plan.trees)):
            # The variance without the detrender for v=1, exactly. It is largest at the first trial DM of each cell.
            Y_flat = np.asarray(free[i], dtype=np.float64)[::t.ndm_cell // int(dtree.primary_tree.wt_dm_downsampling)]
            U = self._pulse_shape_factors(t, Y_flat, Q_delays, Q, group_sums)

            t.correction = None if (loss_correction is None) else self._map_correction(i, t, dtree, loss_correction[i])
            q = self.loss.surviving_share(t.gamma, state, t.correction)
            q = self.loss.max_over_cells(i, q, t.ndm_cell)[:, :, :, 0]
            t.q_typ = np.clip(q, 1.0e-6, Q_MAX)
            t.c = self._correlation_factor(t, channel_correlation, v)
            (t.U, t.Y_flat) = (U, Y_flat)
            for k in ['q_typ', 'c', 'U', 'Y_flat']:
                setattr(t, k, np.ascontiguousarray(getattr(t, k), dtype=np.float32))


    def _describe_tree(self, tree):
        """The geometry of a tree, see the class docstring. 'tree' is a DedispersionTree."""

        fs = tree.frequency_subbands
        (gamma, e, ndm) = (int(tree.primary_tree_index), int(tree.early_trigger_level), 1 << int(tree.tree_rank))
        ndm_cell = int(tree.primary_tree.wt_dm_downsampling)
        if gamma > 0:
            ndm_cell = max(ndm_cell, min(NDM_CELL_HIGH_DM, ndm))

        t = SimpleNamespace(gamma=gamma, ndm_cell=ndm_cell, ncells=ndm//ndm_cell, N=int(fs.N), P=int(tree.nprofiles))
        (t.ngroups, t.nsegments) = (NGROUPS >> e, 1 << int(fs.pf_rank))
        (t.n_to_flo, t.n_to_fhi) = (np.array(x, dtype=np.int32) for x in (fs.n_to_flo, fs.n_to_fhi))

        # A tree with gamma > 0 has the upper half of the delays.
        (t.delay0, t.ddelay) = ((ndm << gamma) if (gamma > 0) else 0, ndm_cell << gamma)
        t.early_trigger_level = e
        t.kernel_length = 2 * int(tree.primary_tree.max_width) << gamma
        t.kernel_delay = 8 << gamma

        # From the top of the subband to the lowest frequency of the tree's band, at the upper edge of the DM cell. Then the kernel,
        # and a margin of one time cell.
        delay = t.delay0 + (np.arange(t.ncells) + 1) * t.ddelay
        sweep = delay[:, None] * (1 - t.n_to_flo / t.nsegments)
        t.first_cell = np.ceil((sweep + t.kernel_length + NT_CELL) / NT_CELL).astype(np.int32)
        return t


    def _pulse_shape_factors(self, t, Y_flat, Q_delays, Q, group_sums):
        """U_beta,a, shape (ncells, N, P, 3).

        They are proportional to the factors Q of _fit_coherence(), at the first delay of each cell. (With the time resolution of
        the tree, its kernels and delays are those of the first tree.) The normalization is such that v=1 gives exactly Y_flat."""

        delay = (t.delay0 + np.arange(t.ncells) * t.ddelay) >> t.gamma << t.early_trigger_level     # over the full band, in samples of the tree
        Q = np.array([[np.interp(delay, Q_delays, y) for y in x.T] for x in Q[:, :t.P].transpose(1, 0, 2)])      # [p, a, d]

        per_segment = group_sums[:, :t.ngroups].reshape(_NTERMS, t.nsegments, -1).sum(axis=2)
        flat_sums = np.array([per_segment[:, lo:hi].sum(axis=1) for (lo, hi) in zip(t.n_to_flo, t.n_to_fhi)])    # [n, a]
        U = np.einsum('pad->dpa', Q)[:, None]
        return U * (Y_flat / np.einsum('dpa,na->dnp', U[:, 0], flat_sums))[:, :, :, None]


    def _map_correction(self, itree, t, dtree, corr):
        """From the nodes of the file to those of DetrenderLossTable, which has the same nodes for all trees with the same gamma."""

        r = self._response
        out = np.ones((len(self.loss.node_subband[t.gamma]), t.P), dtype=np.float32)
        subbands = r.plan.n_index_mapping(r.plan.dedispersion_tree_index(t.gamma, 0), itree)
        nodes = [np.flatnonzero(self.loss.node_subband[t.gamma] == n) for n in subbands]
        subband = np.repeat(np.arange(t.N), [len(x) for x in nodes])
        nodes = np.concatenate(nodes)
        if not (np.array_equal(corr.subband, subband) and np.array_equal(corr.delay, self.loss.node_delay[t.gamma][nodes])
                and (corr.correction.shape == (len(nodes), t.P))):
            raise ValueError(f'AspirationalSnrmapWeights: the file for loss_correction is for another dedispersion config: the delays,'
                             f' subbands or profiles of tree {itree} are different')
        out[nodes] = corr.correction
        return out


    def _correlation_factor(self, t, rho, v):
        """c_beta, shape (ncells, N, P): how much the correlation of the channels F and F+16 raises the variance, for the noise v[F].

        A pulse crosses the two channels at times that differ by 'lag'. So the variance has the additional term

           2 rho_F sqrt(v_F v_F+16) A_p(lag)

        where A_p is the autocorrelation of the kernel. The result is averaged over the DM cell, and at least 1."""

        import cupy as cp

        r = self._response
        D = CORRELATED_DISTANCE
        out = np.ones((t.ncells, t.N, t.P), dtype=np.float32)
        if (r.nfreq <= D) or not np.any(rho):
            return out

        # Distance of the two channels, as a fraction of the delay over the full band.
        edges = np.interp(np.arange(r.nfreq + 1), r.channel_map, np.arange(r.ntree + 1))
        center = 0.5 * (edges[1:] + edges[:-1])
        distance = cp.asarray((center[D:] - center[:-D]) / r.ntree)
        covariance = cp.asarray(2 * np.resize(rho, r.nfreq - D) * np.sqrt(v[:-D] * v[D:]))

        # The autocorrelation is linear between integer lags (in samples of the tree), and ends with two zeros.
        acf = np.pad(r.A[:t.P], ((0, 0), (0, 2))) / r.A[:t.P, :1]
        acf = cp.asarray(acf[:, :np.flatnonzero(acf[-1])[-1] + 3])

        segment = (r.ntree >> t.early_trigger_level) // t.nsegments
        bands = []
        for (lo, hi) in zip(t.n_to_flo * segment, t.n_to_fhi * segment):
            F = r.w[lo:hi].indices
            bands.append((F.min(), F.max() + 1))
        total = np.array([v[F0:F1].sum() for (F0, F1) in bands])

        for d in range(0, t.ncells, 32):                             # 32 cells at a time, to save GPU memory
            cells = np.arange(d, min(d+32, t.ncells))
            x = 0
            for fraction in (1/6, 1/2, 5/6):
                delay = (t.delay0 + (cells + fraction) * t.ddelay) * 0.5**t.gamma * 2**t.early_trigger_level
                lag = cp.asarray(delay)[:, None] * distance
                i = cp.minimum(lag.astype(cp.int64), acf.shape[1] - 2)
                y = cp.minimum(lag - i, 1)
                x = x + (acf[:, i] * (1-y) + acf[:, i+1] * y) / 3    # [p, d, F]
            x = x * covariance
            for (n, (F0, F1)) in enumerate(bands):
                if (F1 - D > F0) and (total[n] > 0):
                    out[cells, n] = np.maximum(1 + (x[:, :, F0:F1-D].sum(axis=2) / total[n]).T.get(), 1)
        return out


def _coherence(r, delays):
    """The "coherence" s_p(delta, F) of the noise in a channel, averaged over bins of channels.

    A pulse needs some time to cross a channel. If this is much shorter than the peak-finding kernel p, then all of the noise of
    the channel is in the output at the same time, and s_p = 1. If it takes longer, the output has an average over independent noise, and s_p
    is smaller. The contribution of the channel to the variance of an output is (its share in the subband) * 2^(-c_n) A_p(0) s_p v_F.

    'r' is a DetrendedResponse, and 'delays' has the delays over the full band, in samples. Returns an array of
    shape (len(delays), nprofiles, _NFREQ_BINS), and a boolean array that says which bins have any channels."""

    (f1, f2, F, ww) = (x[r.pairs[0] <= r.pairs[1]] for x in r.pairs)
    ww = ww * np.where(f1 < f2, 2, 1)
    bins = F * _NFREQ_BINS // r.nfreq
    norm = np.bincount(np.arange(r.nfreq) * _NFREQ_BINS // r.nfreq, minlength=_NFREQ_BINS)
    acf = np.pad(r.A, ((0, 0), (0, 1))) / r.A[:, :1]
    out = np.zeros((len(delays), len(acf), _NFREQ_BINS))

    for (i, delta) in enumerate(delays):
        lag = lag_function(r.rank, np.arange(r.ntree), int(delta))
        dlag = np.minimum(np.abs(lag[f1] - lag[f2]), acf.shape[1] - 1)
        nlag = dlag.max() + 1
        weight = np.bincount(bins * nlag + dlag, ww, minlength=_NFREQ_BINS * nlag).reshape(-1, nlag)
        out[i] = acf[:, :nlag] @ weight.T / np.maximum(norm, 1)
    return out, (norm > 0)


def _fit_coherence(r):
    """Separates the coherence into a sum of 3 products:  s_p(delta, F) = sum_a Q_a(delta, p) rho_a(F), with Q, rho >= 0.

    Then the sums over channels don't depend on p and delta, and are much less work. The factors are not negative, so that errors can't add
    up. At CHIME's size, the error of the sum over a is 0.7% rms, and 13% in the worst case (one frequency bin, the
    shortest kernel, low DM).

    'r' is a DetrendedResponse. Returns

      delays   (ndelays,): delays over the full band, in samples
      Q        (ndelays, nprofiles, 3), numpy, float64
      rho      (3, nfreq), numpy, float64
    """

    import cupy as cp

    delays = np.arange(0, r.ntree, max(r.ntree // _NDELAYS, 1))
    (s, good) = _coherence(r, delays)
    (nrows, nbins) = (s.shape[0] * s.shape[1], int(np.sum(good)))
    y = cp.asarray(s[:, :, good].reshape(nrows, nbins), dtype=cp.float32)

    # Alternating least squares: Q for given rho, then rho for given Q. The errors are relative, i.e. divided by y. The first
    # rho are three rows of y, equally spaced in the mean of log(y).
    level = cp.log(y).mean(axis=1)
    order = cp.argsort(level)
    anchors = cp.searchsorted(level[order], cp.linspace(level.min(), level.max(), _NTERMS))
    rho = y[order[cp.clip(anchors, 0, nrows-1)]].astype(cp.float64)
    Q = cp.full((nrows, _NTERMS), 1/_NTERMS)
    weight = cp.ones_like(y)
    smallest = np.inf

    for it in range(_NITER):
        Q = _nonnegative_least_squares(rho, y, weight / y**2, Q)
        rho = _nonnegative_least_squares(Q.T, y.T, (weight / y**2).T, rho.T).T
        norm = cp.sqrt(cp.mean(rho**2, axis=1))
        (Q, rho) = (Q * norm, rho / norm[:, None])

        # Keep the solution with the smallest maximum error. After 10 iterations, give more weight to the elements with large errors.
        err = cp.abs((Q.astype(cp.float32) @ rho.astype(cp.float32)) / y - 1)
        largest = float(err.max())
        if largest < smallest:
            (smallest, best) = (largest, (Q.copy(), rho.copy()))
        if it >= _NITER // 2:
            weight = weight * (0.02 + err / largest)**0.7
            weight = cp.clip(weight / weight.mean(), 1.0e-4, 1.0e4)

    # From bins to channels: linear between the centers of the bins.
    (Q, rho) = (x.get() for x in best)
    F = np.arange(r.nfreq)
    bins = F * _NFREQ_BINS // r.nfreq
    center = (np.bincount(bins, F, minlength=_NFREQ_BINS)[good] / np.bincount(bins, minlength=_NFREQ_BINS)[good])
    return delays, Q.reshape(s.shape[:2] + (_NTERMS,)), np.array([np.interp(F, center, x) for x in rho])


def _nonnegative_least_squares(basis, y, weight, x):
    """For each row i, the coefficients x[i,:] >= 0 that minimize sum_k weight[i,k] (y[i,k] - sum_a x[i,a] basis[a,k])^2.

    'x' has the starting values. All arrays are cupy arrays. (Coordinate descent, with a fixed number of sweeps.)"""

    import cupy as cp

    n = len(basis)
    b = basis.astype(cp.float32)
    A = (weight @ (b[:, None] * b[None]).reshape(n*n, -1).T).reshape(-1, n, n).astype(cp.float64)
    rhs = ((weight * y) @ b.T).astype(cp.float64)
    x = x.copy()
    for _ in range(_NSWEEPS):
        for a in range(n):
            x[:, a] = cp.maximum((rhs[:, a] - cp.sum(A[:, a] * x, axis=1)) / A[:, a, a] + x[:, a], 0)
    return x
