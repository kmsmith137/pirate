"""class DetrendedVarianceMap: the variances of all outputs of the dedisperser, with a detrender in front.

This is the fast approximate algorithm of notes/variance_map.tex, section "Variance map with a
detrender: a fast low-rank algorithm" ("the notes" in this file). Names and formulas are the same
as there. ExactDetrendedRows.py computes single variances exactly, and is what this class is
tested against. Equations of the notes are cited by their labels in the tex file.

INDICES. The first four are those of the arguments and results of the class.

  itree    dedispersion tree, in the order of plan.trees. It has a downsampling level gamma (the
           primary tree index) and an early-trigger level e.
  n, p     frequency subband and peak-finding kernel
  j        group of ntree/256 neighboring tree-freq channels, 0 <= j < 256. j=0 is the highest
           frequency. Every subband consists of whole groups.
  c        cell of 64 tree DMs, the DM resolution of the peak-finder's weights. The cells here are
           those of the tree with the same gamma and e=0. In that tree, cell c covers the delays
           64*(c+c0) <= delta < 64*(c+c0+1) over the full band, in samples of the tree, where c0 is
           0 for gamma=0. For gamma > 0, the tree has only the upper half of the delays, and c0 is
           half of the number of cells in the full band.
  u        row of the table for the noise from outside the subband. Most rows belong to delay
           nodes, i.e. delays at which the effect of the detrender is computed.
"""

import copy
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import scipy.sparse
from numpy.lib.stride_tricks import sliding_window_view

from .DetrendedResponse import DetrendedResponse, lag_function


_NGROUPS = 256       # groups of tree-freq channels
_CELL = 64           # tree DMs per cell
_NLOW = 8            # number of cells (for gamma=0, from delta=0) in which the variances are computed exactly
_NPOINTS = 8         # points inside each group, at which the effect of the detrender is computed

# With the guard, a single channel is allowed to be too low by about 2*_TOLERANCE. The noise from
# outside the subband is raised by the factor _OUTSIDE. See the notes, "the guard for single channels".
_TOLERANCE = 0.02
_OUTSIDE = 1.1

# Thresholds of DetrendedVarianceMap.flag().
_MIN_EFFECTIVE_CHANNELS = 200
_MIN_RELATIVE_NOISE = 0.01

_CORRELATED_DISTANCE = 16    # channel_correlation is the correlation of the channels F and F+16

_NTHREADS = 8        # python threads in the constructor


class DetrendedVarianceMap:
    """The variance of every element of the peak-finder's weights array, if the data are detrended first.

    The input of the detrender is independent noise with variance v_F in channel F. The detrender has
    equal weights in all channels, and no mask (see DetrendedResponse). For each element of the weights
    array, the result is close to the largest variance of the outputs that the element covers::

        m = DetrendedVarianceMap(config, nt_node=512, nfreq_intervals=6, nt_unpadded=4096, nt_postpadding=1024)
        state = m.noise_state(v)              # v has shape (nfreq, K), for K different noise states
        y = m.variances(itree, state)         # shape (ndm_wt, nsubbands, nprofiles, K)
        bad = m.flag(itree, state)            # shape (ndm_wt, nsubbands, K)

    ALWAYS APPLY THE FLAG. Where it is True, there is too little noise in the subband to trust the
    variance. It can be much too small, and the weight 1/sqrt(y) must be replaced by 0.

    **Noise that changes with time.** At high DM, a pulse needs minutes to cross the band, and different
    channels contribute their noise at different times. The noise enters only through a few sums over the
    256 groups of channels, the "noise state". So the caller can keep noise states in a ring buffer, and
    combine groups from different times. For an output at time t (its arrival time at the lowest frequency
    of the tree), :meth:`lags` tells when the pulse has crossed each group and each subband::

        (tau, tau_mid) = m.lags(itree)        # shapes (ncells, ngroups_tree) and (ncells, nsubbands)
        state = ...                           # (nq, ncells, ngroups_tree, K): group j at the time t - tau[c,j]
        V_outside = ...                       # (ncells, nsubbands, 256, K): V_j at the time t - tau_mid[c,n]
        y = m.variances(itree, state, V_outside)
        bad = m.flag(itree, state, V_outside)

    Here K is the number of output times. The cells c are those of the tree without early trigger. It has
    ``ncells = ndm_wt * 2^e`` cells, and the ``2^e`` cells that one element of the weights array covers are
    combined at the end. The tree itself has only the first ``ngroups_tree = 256 / 2^e`` groups.

    The arrays of the class are numpy arrays, and the noise states must be too. To work on the GPU, use
    :meth:`to_cupy`.

    **Accuracy** at CHIME's size, compared with the largest exact variance in each cell. For noise spectra
    similar to CHIME's: at most 2% too low, usually a few percent too high or less. At low DM, single
    elements are up to 30% too high, where the detrender removes most of the variance of a long kernel. If a
    single channel has all the noise: at most 4% too low, except in the 8 lowest cells. Trees with a rank below
    15 are less accurate, and meant for tests.

    Attributes (read-only). ``[gamma][n]`` means a list of lists. ``|n|`` is the number of groups of
    subband n. All arrays are float32 except the first.

    - ``response`` -- the DetrendedResponse, i.e. the detrender and the dedisperser.
    - ``guard`` (bool), ``channel_correlation`` (array or None) -- the constructor's arguments.
    - ``group_share`` (256, nfreq) -- g_jF, a sparse matrix, float64: the share of channel F in group j.
    - ``C_in[gamma][n]`` (ncells, nprofiles, |n|) -- C^free - C^sub: contribution of the noise in the subband.
    - ``C_guard[gamma][n]`` (ncells, nprofiles, |n|) -- (Delta C^free + Delta C^sub)^2: how much more than
      its share a single channel can contribute. None if guard=False.
    - ``C_out[gamma][n]`` (nrows, nprofiles, 256) -- contribution of the noise outside the subband, which the
      detrender's frequency fit carries into the subband. Zero for the groups of the subband.
    - ``node_weights[gamma][n]`` (ncells, nrows) -- interpolation from the rows of C_out to cells.
    - ``pair_acf`` (cells of the full band, nprofiles, 256) -- effect of correlated channels. None if
      there is no channel_correlation.
    """

    def __init__(self, config, *, nt_node, nfreq_intervals, nt_unpadded, nt_postpadding, guard=True,
                 input_freq_descending=False, channel_correlation=None):
        """Compute all arrays. This takes about 3 seconds at CHIME's size, and needs no GPU.

        Parameters
        ----------
        config : DedispersionConfig
            With ``toplevel_tree_rank >= 12``, and ``wt_dm_downsampling = 64`` in all primary trees.
        nt_node, nfreq_intervals, nt_unpadded, nt_postpadding : int
            The geometry of the detrender, see DetrendedResponse.
        guard : bool
            If True, the variance is raised by an amount that matters if few channels have most of the noise.
            Without it, a single channel can be 60% too low, and ordinary noise is slightly more accurate.
        input_freq_descending : bool
            Whether channel F=0 is the highest frequency. This is the order of ``v`` and of
            ``channel_correlation``.
        channel_correlation : array of length 16, or None
            Correlation coefficient of the channels F and F+16, for F mod 16 = 0, ..., 15. None means that
            all channels are independent.
        """

        for pt in config.primary_trees:
            if int(pt.wt_dm_downsampling) != _CELL:
                raise RuntimeError(f'DetrendedVarianceMap: wt_dm_downsampling={pt.wt_dm_downsampling}, expected {_CELL}')
        if int(config.toplevel_tree_rank) < 12:
            raise RuntimeError(f'DetrendedVarianceMap: toplevel_tree_rank={config.toplevel_tree_rank}, expected >= 12')

        self.response = r = DetrendedResponse(config, nt_node=nt_node, nfreq_intervals=nfreq_intervals, nt_unpadded=nt_unpadded,
                                              nt_postpadding=nt_postpadding, input_freq_descending=input_freq_descending)
        self.guard = bool(guard)
        self._xp = np
        self._ncells_full = r.ntree // _CELL

        # Subband n consists of the groups jlo[n] <= j < jhi[n].
        group_size = r.ntree // _NGROUPS
        assert np.all(r.flo % group_size == 0) and np.all(r.fhi % group_size == 0)
        (self._jlo, self._jhi) = (r.flo // group_size, r.fhi // group_size)
        j = np.arange(_NGROUPS)
        self._in_band = ((j >= self._jlo[:, None]) & (j < self._jhi[:, None])).astype(np.float64)      # (nsubbands, 256)

        self.group_share = self._sum_over_blocks(_NGROUPS) @ r.w
        self.group_share.sort_indices()
        self._gbar = np.asarray(self.group_share.sum(axis=1)).ravel()    # number of channels in each group
        self._a_tilde = [r.a_tilde(gamma) for gamma in range(len(r.nprofiles))]
        self._A_padded = np.pad(r.A, ((0, 0), (0, 1)))               # A_p is 0 at the last lag and beyond

        # Steps 1-4 of the notes.
        (C_free, dC_free) = self._compute_free_tables()
        node_tables = [self._compute_node_tables(gamma) for gamma in range(len(r.nprofiles))]
        C_low = self._compute_low_tables()
        self._combine_tables(C_free, dC_free, node_tables, C_low)

        self.channel_correlation = self._rho = self.pair_acf = None
        if channel_correlation is not None:
            self._init_correlation(np.asarray(channel_correlation, dtype=np.float64))


    def to_cupy(self):
        """A copy of this object with its arrays on the current GPU. Its noise states are cupy arrays."""

        import cupy
        import cupyx.scipy.sparse

        out = copy.copy(self)
        out._xp = cupy
        out.group_share = cupyx.scipy.sparse.csr_matrix(self.group_share)
        for name in ['C_in', 'C_guard', 'C_out', 'node_weights']:
            setattr(out, name, [[None if (x is None) else cupy.asarray(x) for x in xs] for xs in getattr(self, name)])
        for name in ['_gbar', '_in_band', '_rho', 'pair_acf']:
            x = getattr(self, name)
            setattr(out, name, None if (x is None) else cupy.asarray(x))
        return out


    # ---------------- step 1: without a detrender ----------------


    def _sum_over_blocks(self, nblocks):
        """Sparse matrix of shape (nblocks, ntree): sums over blocks of consecutive tree-freq channels."""
        f = np.arange(self.response.ntree)
        return scipy.sparse.csr_matrix((np.ones(len(f)), (f // (len(f) // nblocks), f)), shape=(nblocks, len(f)))


    def _compute_free_tables(self):
        """C^free and Delta C^free, Eqs. (lr_Cfree) and (lr_dCfree), each of shape (cells of the full band, nprofiles, 256)."""

        r = self.response
        g = self.group_share.tocoo()                                 # sorted by group
        start = np.searchsorted(g.row, np.arange(_NGROUPS))
        pieces = self._find_pieces()

        def compute(c):
            T = self._free_variances(c, pieces)
            mean = np.add.reduceat(T, start, axis=1) / self._gbar
            largest = np.maximum.reduceat(T / g.data, start, axis=1)
            return (mean, np.maximum((1 - _TOLERANCE) * largest - mean, 0))

        tables = _parallel_map(compute, range(self._ncells_full))
        return tuple(np.array(x) for x in zip(*tables))


    def _find_pieces(self):
        """For each pair in response.pairs: the position of (group of f1, channel) among the nonzero elements of group_share."""

        r = self.response
        (f1, _, F, _) = r.pairs
        g = self.group_share.tocoo()
        return np.searchsorted(g.row * r.nfreq + g.col, (f1 // (r.ntree // _NGROUPS)) * r.nfreq + F)


    def _free_variances(self, c, pieces):
        """T^free_pjF at the first delay of cell c, for each nonzero element (j,F) of group_share: shape (nprofiles, nnz)."""

        r = self.response
        (f1, f2, _, ww) = r.pairs
        lag = lag_function(r.rank, np.arange(r.ntree), _CELL * c)
        dlag = np.minimum(np.abs(lag[f1] - lag[f2]), self._A_padded.shape[1] - 1)
        nlag = dlag.max() + 1
        weight = np.bincount(pieces * nlag + dlag, ww, minlength=self.group_share.nnz * nlag)
        return self._A_padded[:, :nlag] @ weight.reshape(-1, nlag).T


    # ---------------- step 2: what the detrender subtracts, at the delay nodes ----------------


    def _delay_nodes(self, gamma):
        """The delays delta_i: two per octave from 256 to ntree for gamma=0, three from ntree/2 to ntree for gamma > 0."""
        (rank, ntree) = (self.response.rank, self.response.ntree)
        return 256 * 2**(np.arange(2*(rank-8) + 1) / 2) if (gamma == 0) else (ntree/2) * 2**(np.arange(4) / 3)


    def _compute_node_tables(self, gamma):
        """A list over subbands n of (C^sub, Delta C^sub, C^out), at the delay nodes.

        The shapes are (nnodes, nprofiles, |n|) for the first two, and (nnodes, nprofiles, 256) for C^out.
        """

        points = self._find_points()

        def compute(delta):
            averages = self._average_over_groups(gamma, delta, points.s)
            return [self._reduce_points(*self._subtracted_part(gamma, n, points, averages), n, gamma, delta)
                    for n in range(len(self._jlo))]

        nodes = _parallel_map(compute, self._delay_nodes(gamma))
        return [tuple(np.array(x) for x in zip(*tables)) for tables in zip(*nodes)]


    def _find_points(self):
        """The points x on the tree-freq axis where step 2 is evaluated, and the frequency splines there.

        Each group has 10 points: its lower end, the centers of 8 equal parts, and its upper end. Returns

          s        (10,): the positions of the points inside the group, from 0 to 1
          phi      (256, 10, nsplines): phi-hat_k(x)
          phi_bar  (256, nsplines): sums of phi-hat_k over the channels of each group
          phi_phi  (256, 10, 256): sum_k phi-hat_k(x) phi-bar_jk
        """

        r = self.response
        s = np.concatenate([[0], (np.arange(_NPOINTS) + 0.5) / _NPOINTS, [1]])
        x = (np.arange(_NGROUPS)[:, None] + s) * (r.ntree // _NGROUPS)

        # Position on the channel axis. The splines are given at the centers of the channels, and np.interp() holds
        # them constant beyond the centers of the first and last one.
        F = np.interp(x, np.arange(r.ntree + 1), r.channel_map)
        phi = np.stack([np.interp(F, np.arange(r.nfreq) + 0.5, y) for y in r.phi_hat.T], axis=-1)
        phi_bar = self.group_share @ r.phi_hat
        return SimpleNamespace(s=s, phi=phi, phi_bar=phi_bar, phi_phi=(phi @ phi_bar.T))


    def _average_over_groups(self, gamma, delta, s):
        """Averages of functions of the lag difference, for straight-line lags with the delay 'delta' across the band.

        In the first two arrays, one end of the lag difference is a point x = (j,s), and the average is over
        the other end, in group j'. They depend on j' - j only, and are views of smaller arrays. The method is explained
        around Eq. (lr_antider).

          acf_x    [p,s,j,j']: average of A-tilde
          slope_x  [p,s,j,j']: average of |slope of A_p|
          acf_jj   [p,j,j']: average of A-tilde over both groups
        """

        J = _NGROUPS
        h = delta / J                                                # delay across one group
        z = h * (np.arange(-J, J+1) - s[:, None])                    # lag difference between x and the lower end of group j'

        # Second antiderivative of A-tilde, at the integers. It includes the first lag where A-tilde is 0, and is
        # constant beyond.
        acf = np.pad(self._a_tilde[gamma], ((0, 0), (0, 1)))
        acf1 = np.cumsum(acf, axis=1) - acf[:, :1] / 2
        acf2 = np.cumsum(acf1, axis=1) - acf1

        def expand(antiderivative):
            average = np.diff(antiderivative, axis=2) / h            # [p,s,j'-j+J]
            return sliding_window_view(average, J, axis=2)[:, :, :0:-1]

        A = self._A_padded[:len(acf)]
        acf_x = expand(_interp_even(acf2, z + 0.5) - _interp_even(acf2, z - 0.5))
        slope_x = expand(np.sign(z) * _interp_even(A[:, :1] - A, z))

        w = _interp_even(acf2, h * np.arange(-J, J+1))
        average = (w[:, 2:] - 2*w[:, 1:-1] + w[:, :-2]) / h**2       # [p,j'-j+J-1]
        acf_jj = sliding_window_view(average, J, axis=1)[:, ::-1]
        return SimpleNamespace(acf_x=acf_x, slope_x=slope_x, acf_jj=acf_jj)


    def _subtracted_part(self, gamma, n, points, averages):
        """What the detrender does to the variance, for subband n, at the points of _find_points().

        Returns T^sub and Delta T^cross, Eqs. (lr_Tsub) and (lr_dcross), for the groups inside the subband, shape
        (nprofiles, |n|, 10), and T^fit, Eq. (lr_fit), for all groups, shape (nprofiles, 256, 10).
        """

        band = slice(self._jlo[n], self._jhi[n])
        phi_bar = points.phi_bar[band]
        phi_phi = points.phi_phi[band][:, :, band]
        a_tilde = self._a_tilde[gamma]
        C_loc = self._A_padded[:len(a_tilde), 0] - a_tilde[:, 0]

        H = phi_bar.T @ (averages.acf_jj[:, band, band] @ phi_bar)
        T_fit = np.sum((points.phi @ H[:, None]) * points.phi, axis=3)
        T_cross = np.einsum('psjb,jsb->pjs', averages.acf_x[:, :, band, band], phi_phi)
        dT_cross = 0.5 * np.einsum('psjb,jsb->pjs', averages.slope_x[:, :, band, band], np.abs(phi_phi))
        return (C_loc[:, None, None] + 2*T_cross - T_fit[:, band], dT_cross, T_fit)


    def _reduce_points(self, T_sub, dT_cross, T_fit, n, gamma, delta):
        """From the points in each group to the tables (C^sub, Delta C^sub, C^out) of one delay node.

        These are Eqs. (lr_Csub), (lr_dCsub), (lr_Cout), or plain means over the 8 inner points if guard=False.
        """

        r = self.response
        (lo, hi) = (self._jlo[n], self._jhi[n])
        centers = slice(1, -1)                                       # without the ends of the group
        mean = np.mean(T_sub[:, :, centers], axis=2)
        if not self.guard:
            return (mean, np.zeros_like(mean), np.mean(T_fit[:, :, centers], axis=2))

        # A lower limit for T^free: A_p at the largest lag difference inside one channel.
        f = (2*np.arange(lo, hi) + 1) * (r.ntree // _NGROUPS) // 2   # centers of the groups
        nu = 2 / np.abs(r.channel_map[f+1] - r.channel_map[f-1])     # tree-freq channels per channel
        lag = np.ceil(delta * (1 + nu) / r.ntree).astype(np.int64)
        A = self._A_padded[:len(T_sub)]
        limit = A[:, np.minimum(lag, A.shape[1] - 1)]

        def at_most(T):
            return np.minimum(mean, (1 - _TOLERANCE) * np.min(T, axis=2) + _TOLERANCE * limit)

        C_sub = at_most(T_sub)
        dC_sub = C_sub - at_most(T_sub - 2*dT_cross)

        # In the two groups next to the subband, the ends are left out.
        C_out = np.max(T_fit, axis=2)
        for j in (lo-1, hi):
            if 0 <= j < _NGROUPS:
                C_out[:, j] = np.max(T_fit[:, j, centers], axis=1)
        return (C_sub, dC_sub, _OUTSIDE * C_out)


    # ---------------- step 3: the lowest DMs, exactly ----------------


    def _compute_low_tables(self):
        """C^low for gamma=0: a list over subbands of arrays with shape (_NLOW, nprofiles, 256).

        The delays are so small that the lag is constant on blocks of tree-freq channels. There are 512 blocks (index u)
        in the full band. So the exact variance, averaged over each group, is a sum over blocks.
        """

        r = self.response
        nblocks = _NLOW * _CELL
        acf = np.pad(self._a_tilde[0], ((0, 0), (0, nblocks)))[:, :nblocks]
        lags = np.arange(nblocks)
        acf_matrix = acf[:, np.abs(lags[:, None] - lags)]            # A-tilde(l - l')

        w = self._sum_over_blocks(nblocks) @ r.w                     # w_uF
        phi_bar = w @ r.phi_hat                                      # (nblocks, nsplines)
        ww = (w @ w.T).tocoo()                                       # sum_F w_uF w_u'F: few pairs (u,u') share a channel

        # phi2[k,j,k'] = sum_F g_jF phi-hat_k(F) phi-hat_k'(F)
        phi2 = np.array([self.group_share @ (r.phi_hat * y[:, None]) for y in r.phi_hat.T])

        def compute(n, delta):
            """Eq. (lr_low) for the delay 'delta' across the subband, shape (nprofiles, 256)."""

            (ulo, uhi) = (self._jlo[n] * nblocks // _NGROUPS, self._jhi[n] * nblocks // _NGROUPS)
            lag = lag_function(int(r.c[n]), np.arange(uhi - ulo) * (r.ntree // nblocks), delta)

            # The sums over the second block u' only depend on its lag.
            eta = np.zeros((delta + 1, phi_bar.shape[1]))
            np.add.at(eta, lag, phi_bar[ulo:uhi])
            zeta = acf_matrix[:, :delta+1, :delta+1] @ eta

            fit = np.tensordot(eta.T @ zeta, phi2, axes=([1, 2], [0, 2]))
            cross = np.sum(zeta[:, lag] * phi_bar[ulo:uhi], axis=2)
            s = (ww.row >= ulo) & (ww.row < uhi) & (ww.col >= ulo) & (ww.col < uhi)
            (u1, u2) = (ww.row[s] - ulo, ww.col[s] - ulo)
            own = scipy.sparse.csr_matrix((ww.data[s], (u1, np.abs(lag[u1] - lag[u2]))), shape=(uhi-ulo, nblocks)) @ acf.T

            band = slice(self._jlo[n], self._jhi[n])
            fit[:, band] += (own.T - 2*cross).reshape(len(acf), -1, nblocks // _NGROUPS).sum(axis=2)
            return fit / self._gbar

        out = []
        for n in range(len(r.c)):
            ndelays = nblocks >> (r.rank - r.c[n])                   # subband n only has every (2^(rank-c_n))-th full-band delay
            C = np.array(_parallel_map(compute, [n] * ndelays, range(ndelays)))
            out.append(C.reshape(_NLOW, -1, len(acf), _NGROUPS).max(axis=1))
        return out


    # ---------------- step 4: from delay nodes to cells ----------------


    def _first_cell(self, gamma):
        """The first full-band cell of the trees with this gamma (c0 in the module docstring)."""
        return 0 if (gamma == 0) else (self._ncells_full // 2)


    def _interpolation(self, gamma, n):
        """Weights of the delay nodes for each cell, shape (ncells, nnodes): four-point interpolation in log(delta).

        Each cell is evaluated at the last delay that subband n has in it.
        """

        r = self.response
        nodes = self._delay_nodes(gamma)
        delta = _CELL * np.arange(self._first_cell(gamma) + 1, self._ncells_full + 1) - (r.ntree >> r.c[n])
        x = np.interp(np.log(np.maximum(delta, 1)), np.log(nodes), np.arange(len(nodes)))
        i = np.clip(x.astype(np.int64) - 1, 0, len(nodes) - 4)       # first of the four nodes

        out = np.zeros((len(x), len(nodes)))
        for k in range(4):
            out[np.arange(len(x)), i+k] = np.prod([(x - i - l) / (k - l) for l in range(4) if l != k], axis=0)
        return out


    def _combine_tables(self, C_free, dC_free, node_tables, C_low):
        """Make the arrays C_in, C_guard, C_out, node_weights from the results of steps 1-3."""

        (self.C_in, self.C_guard, self.C_out, self.node_weights) = ([], [], [], [])

        for (gamma, tables) in enumerate(node_tables):
            (C_in, C_guard, C_out, node_weights) = ([], [], [], [])

            for (n, (C_sub, dC_sub, out)) in enumerate(tables):
                band = slice(self._jlo[n], self._jhi[n])
                s = np.s_[self._first_cell(gamma):, :self.response.nprofiles[gamma], band]
                weights = self._interpolation(gamma, n)
                inside = C_free[s] - np.tensordot(weights, C_sub, axes=1)
                excess = dC_free[s] + np.maximum(np.tensordot(weights, dC_sub, axes=1), 0)

                if gamma == 0:
                    # In the lowest cells, the exact values replace everything else.
                    inside[:_NLOW] = C_low[n][:, :, band]
                    excess[:_NLOW] = 0
                    weights[:_NLOW] = 0
                    weights = np.concatenate([np.eye(len(weights), _NLOW), weights], axis=1)
                    out = np.concatenate([C_low[n], out])

                out[:, :, band] = 0
                C_in.append(inside.astype(np.float32))
                C_guard.append((excess**2).astype(np.float32) if self.guard else None)
                C_out.append(out.astype(np.float32))
                node_weights.append(weights.astype(np.float32))

            self.C_in.append(C_in)
            self.C_guard.append(C_guard)
            self.C_out.append(C_out)
            self.node_weights.append(node_weights)


    # ---------------- correlated channels ----------------


    def _init_correlation(self, rho):
        """The arrays for the factor s, Eq. (lr_corr)."""

        r = self.response
        D = _CORRELATED_DISTANCE
        if (rho.shape != (D,)) or not np.all(np.abs(rho) < 1):
            raise RuntimeError(f'DetrendedVarianceMap: expected {D} correlation coefficients between -1 and 1, got {rho}')

        self.channel_correlation = rho
        rho = np.resize(rho, r.nfreq - D)                            # the pair (F, F+D) has the index F
        self._rho = rho[:, None]

        # Distance of the two channels on the tree-freq axis, and its average over the pairs of each group.
        order = np.argsort(r.channel_map)
        f = np.interp(np.arange(r.nfreq) + 0.5, r.channel_map[order], order)
        share = self.group_share[:, D//2 : r.nfreq - D//2] @ scipy.sparse.diags(np.abs(rho))
        distance = (share @ np.abs(f[D:] - f[:-D])) / np.maximum(np.asarray(share.sum(axis=1)).ravel(), 1.0e-30)

        lag = _CELL * (np.arange(self._ncells_full)[:, None] + 0.5) * distance / r.ntree
        self.pair_acf = np.stack([2 * _interp_even(A[None], lag)[0] / A[0] for A in self._A_padded], axis=1).astype(np.float32)


    # ---------------- evaluation ----------------


    def noise_state(self, v):
        """The noise state, a float32 array of shape (nq, 256, K), of the K noise spectra v[F,k] >= 0.

        The first axis is (V_j, Q_j), or (V_j, Q_j, K_j) if there is a channel_correlation: the sums over the channels
        of group j of v_F, of v_F^2, and of the covariance of the channels F-8 and F+8.
        """

        xp = self._xp
        nfreq = self.response.nfreq
        v = xp.asarray(v, dtype=xp.float64)                          # v_F can range over many orders of magnitude
        if (v.ndim != 2) or (v.shape[0] != nfreq):
            raise RuntimeError(f'DetrendedVarianceMap.noise_state: expected an array of shape ({nfreq}, K), got {v.shape}')

        state = [self.group_share @ v, self.group_share @ v**2]
        if self._rho is not None:
            # A pair is counted in the group(s) of the channel halfway between the two.
            D = _CORRELATED_DISTANCE
            cov = xp.zeros_like(v)
            cov[D//2 : nfreq - D//2] = self._rho * xp.sqrt(v[:-D] * v[D:])
            state.append(self.group_share @ cov)
        return xp.stack(state).astype(xp.float32)


    def lags(self, itree):
        """When the pulse crosses each group and each subband: (tau, tau_mid), in input samples before the output time.

        ``tau[c,j]`` is for the middle of group j, shape (ncells, 256 / 2^e). ``tau_mid[c,n]`` is for the middle of subband n,
        shape (ncells, nsubbands). Both are for the delay in the middle of cell c. The output time is the arrival time at
        the lowest frequency of the tree. See the class docstring.
        """

        (gamma, e, n_map) = self._get_tree(itree)
        delta = _CELL * (np.arange(self._first_cell(gamma), self._ncells_full) + 0.5)
        x = (np.arange(_NGROUPS >> e) + 0.5) / _NGROUPS              # position in the band, from 0 to 1
        x_mid = (self._jlo[n_map] + self._jhi[n_map]) / (2 * _NGROUPS)
        return tuple(self._xp.asarray(2**gamma * delta[:, None] * (2.0**-e - y)) for y in (x, x_mid))


    def variances(self, itree, state, V_outside=None):
        """The variances for one tree, a float32 array of shape (ndm_wt, nsubbands, nprofiles, K).

        If the noise is constant, then 'state' is what :meth:`noise_state` returns. Otherwise, 'state' and 'V_outside'
        are combined from the noise states at different times: see the class docstring.
        """

        xp = self._xp
        (gamma, e, n_map) = self._get_tree(itree)
        (state, V_outside) = self._check_states(itree, state, V_outside)
        nprof = self.response.nprofiles[gamma]
        y = xp.empty((len(self.C_in[gamma][0]), len(n_map), nprof, state.shape[3]), dtype=xp.float32)

        for (i, n) in enumerate(n_map):
            (V, Q) = state[:2, :, self._jlo[n]:self._jhi[n]]
            C_out = self.C_out[gamma][n]
            C_out = (self.node_weights[gamma][n] @ C_out.reshape(len(C_out), -1)).reshape((-1,) + C_out.shape[1:])
            out = (self.C_in[gamma][n] @ V) + (C_out @ V_outside[:, i])
            if self.guard:
                out += xp.sqrt(self.C_guard[gamma][n] @ Q)
            if self.pair_acf is not None:
                pair_acf = self.pair_acf[self._first_cell(gamma):, :nprof, self._jlo[n]:self._jhi[n]]
                total = xp.sum(V, axis=1, keepdims=True)
                out *= 1 + (pair_acf @ state[2, :, self._jlo[n]:self._jhi[n]]) / xp.where(total > 0, total, 1)
            y[:, i] = out / 2.0**self.response.c[n]

        # An element of the weights array of an early-trigger tree covers 2^e cells.
        return y.reshape((-1, 2**e) + y.shape[1:]).max(axis=1)


    def flag(self, itree, state, V_outside=None):
        """Where the variances cannot be trusted: a boolean array of shape (ndm_wt, nsubbands, K).

        The arguments are those of :meth:`variances`.

        An output is flagged if its subband has no noise, or less than 200 effective channels, or if its mean variance per
        channel is below 1% of the mean over the band, or if any of the noise in its 'state' or 'V_outside' is not finite.

        """

        xp = self._xp
        (gamma, e, n_map) = self._get_tree(itree)
        (state, V_outside) = self._check_states(itree, state, V_outside)

        # Sums over the groups of each subband, shape (nsubbands, C, K).
        in_band = self._in_band[n_map]
        (V, Q) = (xp.tensordot(in_band[:, :state.shape[2]], x.astype(xp.float64), axes=(1, 1)) for x in state[:2])
        mean = V / (in_band @ self._gbar)[:, None, None]
        mean_all = xp.sum(V_outside, axis=2, dtype=xp.float64).transpose(1, 0, 2) / self.response.nfreq

        good = (V > 0) & (V**2 >= _MIN_EFFECTIVE_CHANNELS * Q) & (mean >= _MIN_RELATIVE_NOISE * mean_all)
        good &= xp.isfinite(state).all(axis=(0, 2))                  # if mean_all is not finite, 'good' is False already
        bad = xp.broadcast_to(~good.transpose(1, 0, 2), (len(self.C_in[gamma][0]), len(n_map), state.shape[3]))
        return bad.reshape((-1, 2**e) + bad.shape[1:]).any(axis=1)


    def _get_tree(self, itree):
        """(gamma, e, n_map) of a tree, where n_map[i] is the index of its subband i in the tree with the same gamma and e=0."""

        plan = self.response.plan
        if not (0 <= itree < plan.ntrees):
            raise RuntimeError(f'DetrendedVarianceMap: itree={itree} is out of range [0, {plan.ntrees})')
        tree = plan.trees[itree]
        (gamma, e) = (int(tree.primary_tree_index), int(tree.early_trigger_level))
        return (gamma, e, np.array(plan.n_index_mapping(plan.dedispersion_tree_index(gamma, 0), itree)))


    def _check_states(self, itree, state, V_outside):
        """Error-check the arguments of variances() and flag(), and give them their full shapes.

        The shapes are (nq, C, >=ngroups_tree, K) and (C, nsubbands, 256, K), where C is ncells, or 1 if the
        noise is constant."""

        (gamma, e, n_map) = self._get_tree(itree)
        nq = 2 if (self._rho is None) else 3

        if V_outside is None:
            if (state.ndim != 3) or (state.shape[:2] != (nq, _NGROUPS)):
                raise RuntimeError(f'DetrendedVarianceMap: expected a constant noise state of shape ({nq}, {_NGROUPS}, K),'
                                   f' got {state.shape} (a noise state that changes with time needs V_outside)')
            K = state.shape[2]
            return (state[:, None], self._xp.broadcast_to(state[0], (1, len(n_map), _NGROUPS, K)))

        want = (nq, len(self.C_in[gamma][0]), _NGROUPS >> e)
        if (state.ndim != 4) or (state.shape[:3] != want):
            raise RuntimeError(f'DetrendedVarianceMap: tree {itree}: expected a noise state of shape {want + ("K",)},'
                               f' got {state.shape}')
        want = (want[1], len(n_map), _NGROUPS, state.shape[3])
        if V_outside.shape != want:
            raise RuntimeError(f'DetrendedVarianceMap: tree {itree}: expected V_outside of shape {want}, got {V_outside.shape}')
        return (state, V_outside)


def _parallel_map(func, *args):
    """list(map(func, *args)), in several threads."""
    with ThreadPoolExecutor(_NTHREADS) as pool:
        return list(pool.map(func, *args))


def _interp_even(table, z):
    """Interpolates even functions, given at the integers 0, 1, 2, ..., at real arguments.

    'table' has shape (P, L), and the result has shape (P,) + z.shape. The functions are linear between the integers, and
    constant beyond the last one.
    """
    z = np.minimum(np.abs(z), table.shape[1] - 1)
    i = np.minimum(z.astype(np.int64), table.shape[1] - 2)
    return table[:, i] + (table[:, i+1] - table[:, i]) * (z - i)
