"""FootprintGrouper: the CPU reference implementation of the study's footprint rules, as a
PythonGrouper. See README.md in this directory for the rules and the results.

Importing this module registers the grouper type 'footprint' (pirate_frb.register_grouper_class()),
so that pirate_frb.make_grouper() builds a FootprintGrouper from a 'footprint' block.
"""

import collections
import math

import numpy as np

from pirate_frb import FrbEventList, register_grouper_class
from pirate_frb.kernels import PythonGrouper


# The bowtie test's tolerance, in ms. Cell coordinates are multiples of h/2 (>= 8 ms), so this
# only absorbs roundoff. A GPU version should test in integer cell units instead.
BOWTIE_EPS = 1.0e-3

RULES = ('fixed', 'adaptive', 'adaptive_floor', 'uniform', 'width_only', 'snr_scaled')


class FootprintRule:
    """A footprint rule and its params (see FootprintGrouper): ``rule`` (one of RULES),
    ``rho`` and ``omega`` (floats), and ``cap_s`` (float, snr_scaled only; else None)."""

    def __init__(self, rule, rho, omega, cap_s=None):
        self.rule = rule
        self.rho = float(rho)
        self.omega = float(omega)
        self.cap_s = None if (cap_s is None) else float(cap_s)


class TreeGeometry:
    """The constants of a plan's trees that the footprint rules use, as numpy arrays indexed by
    tree (or, for the group constants, by early-trigger level e). Times are in ms.

    Attributes (read-only):

    - ``ntrees`` (int), ``dt_ms`` (float, the sample time), ``rtop`` (int, the top-level tree rank)
    - ``gamma``, ``e``, ``ndm_out``, ``nt_out``, ``t_ds``, ``dm_min``, ``dm_max`` -- per tree
    - ``h`` -- per tree, the cell size: ``t_ds * 2**gamma * dt_ms``
    - ``ddm`` -- per tree, the DM step of a row
    - ``kappa`` -- per group, ms of delay per DM unit (``h / ddm``, the same for every tree
      of a group)
    - ``wmax_tree``, ``phimin_tree``, ``umax_tree`` -- per tree: the widest profile (1.5 *
      max_width downsampled samples), the narrowest subband as a fraction of the group's band,
      and their ratio
    - ``wmax``, ``umax``, ``phimin`` -- per group: the max (or min) over the group's trees
    - ``groups`` (list of int) -- the early-trigger levels present
    - ``chunk_ms`` -- the length of a chunk (``nt_out * h``, the same for every tree)
    """

    def __init__(self, plan):
        trees = plan.trees
        self.ntrees = len(trees)
        self.dt_ms = float(plan.config.time_sample_ms)
        self.rtop = int(plan.config.toplevel_tree_rank)

        g = lambda f: np.array([f(t) for t in trees])
        self.gamma = g(lambda t: t.primary_tree_index)
        self.e = g(lambda t: t.early_trigger_level)
        self.ndm_out = g(lambda t: t.ndm_out)
        self.nt_out = g(lambda t: t.nt_out)
        self.t_ds = g(lambda t: t.time_downsampling)
        self.dm_min = g(lambda t: t.dm_min)
        self.dm_max = g(lambda t: t.dm_max)
        max_width = g(lambda t: t.primary_tree.max_width)

        self.h = self.t_ds * 2.0**self.gamma * self.dt_ms
        self.ddm = (self.dm_max - self.dm_min) / self.ndm_out
        self.groups = sorted(set(self.e.tolist()))

        chunk_ms = self.nt_out * self.h
        assert np.all(chunk_ms == chunk_ms[0]), chunk_ms
        self.chunk_ms = float(chunk_ms[0])

        # The subband fractions: the narrowest subband of each tree, in units of the group's band
        # (2^(rtop - e) top-level frequency channels).
        def narrowest(t):
            fs = t.frequency_subbands
            return min(t.n_to_toplevel_fhi(n) - t.n_to_toplevel_flo(n) for n in range(fs.N))

        self.wmax_tree = max_width * 1.5 * 2.0**self.gamma * self.dt_ms
        self.phimin_tree = g(narrowest) / 2.0**(self.rtop - self.e)
        self.umax_tree = self.wmax_tree / self.phimin_tree

        ngroups = max(self.groups) + 1
        self.kappa = np.zeros(ngroups)
        self.wmax = np.zeros(ngroups)
        self.umax = np.zeros(ngroups)
        self.phimin = np.zeros(ngroups)
        kappa_tree = self.h / self.ddm

        for e in self.groups:
            m = (self.e == e)
            k = kappa_tree[m]
            assert np.all(np.abs(k / k[0] - 1) < 1e-6), (e, k)
            self.kappa[e] = k[0]
            self.wmax[e] = self.wmax_tree[m].max()
            self.umax[e] = self.umax_tree[m].max()
            self.phimin[e] = self.phimin_tree[m].min()


def reach_waist(rule, geom, h, w, u, e, snr=None, tau=None):
    """The reach R and waist W (ms) of cells under 'rule' (a FootprintRule): arrays shaped like
    'h'. The inputs are per-cell arrays: the cell size h, the width w, u = w/phi, and the group e;
    snr_scaled also needs the cells' S/N and the threshold tau. With snr=None, snr_scaled returns
    its worst case (the cap)."""

    (rho, omega) = (rule.rho, rule.omega)

    if rule.rule == 'fixed':
        return rho * h, omega * h
    if rule.rule == 'uniform':
        return rho * geom.umax[e] + h, omega * geom.wmax[e] + h

    W = omega * w + h
    if rule.rule == 'adaptive':
        return rho * u + h, W
    if rule.rule == 'adaptive_floor':
        return np.maximum(rho * u + h, 8 * h), W
    if rule.rule == 'width_only':
        return rho * w / geom.phimin[e] + h, W
    if rule.rule == 'snr_scaled':
        cap = 1000.0 * rule.cap_s
        if snr is None:
            return np.full(np.shape(h), cap) + h, W
        return np.minimum(rho * u * np.maximum(snr / tau, 1.0), cap) + h, W
    raise ValueError(f'unknown footprint rule {rule.rule!r}')


def max_time_reach(rule, geom, e):
    """The largest R + W (ms) that any cell of group e can have under 'rule': each tree's widest
    profile (w = wmax_tree, u = umax_tree), with snr_scaled at its cap."""

    best = 0.0
    for t in np.nonzero(geom.e == e)[0]:
        (R, W) = reach_waist(rule, geom, np.array([geom.h[t]]), np.array([geom.wmax_tree[t]]),
                             np.array([geom.umax_tree[t]]), np.array([e]))
        best = max(best, float(R[0] + W[0]))
    return best


def in_bowtie(dy, dt, R, W):
    """True where the offset (dy, dt) (ms) lies in the bowtie F(R, W) (with tolerance BOWTIE_EPS)."""
    eps = BOWTIE_EPS
    return ((np.abs(dy) <= R + eps) & (dt >= np.minimum(0, dy) - W - eps)
            & (dt <= np.maximum(0, dy) + W + eps))


def key_rank(snr, t, y, tree):
    """Each cell's rank under the key (0 = best): higher S/N, then earlier t, then smaller y,
    then lower tree."""
    order = np.lexsort((tree, y, t, -snr))
    rank = np.empty(len(snr), np.int64)
    rank[order] = np.arange(len(snr))
    return rank


def find_events(c, idecide, geom):
    """The peak rule. 'c' is a dict of per-candidate arrays (y, t, h, e, R, W, snr, tree), and
    'idecide' indexes the candidates to decide. Returns a bool array over 'idecide': True for
    an event, i.e. a candidate that beats every candidate neighbour in 'c'.

    The neighbour test is exact, in two passes for speed: first against the candidates within
    a short (Chebyshev) radius, where most of a burst's cells meet a brighter neighbour, then
    each survivor against every candidate within the group's largest R + W.
    """
    from scipy.spatial import cKDTree

    (y, t, h, e, R, W) = (c[k] for k in ('y', 't', 'h', 'e', 'R', 'W'))
    rank = key_rank(c['snr'], t, y, c['tree'])
    suppressed = np.zeros(len(idecide), bool)

    for g in np.unique(e[idecide]):
        gi = np.nonzero(e == g)[0]               # the group's candidates
        gd = np.nonzero(e[idecide] == g)[0]      # the group's candidates to decide (into idecide)
        kd = cKDTree(np.column_stack([y[gi], t[gi]]))

        r1 = 3.0 * float(h[gi].min())
        rmax = float(np.max(R[gi] + W[gi]))

        for (radius, todo) in ((r1, gd), (rmax, None)):
            if todo is None:
                todo = gd[~suppressed[gd]]       # pass 2: the survivors of pass 1
            for i0 in range(0, len(todo), 256):
                jj = todo[i0:i0+256]
                A = idecide[jj]
                lists = kd.query_ball_point(np.column_stack([y[A], t[A]]), radius + 1e-2, p=np.inf)
                lens = np.array([len(x) for x in lists])
                if lens.sum() == 0:
                    continue
                Ja = np.repeat(jj, lens)
                Aa = idecide[Ja]
                B = gi[np.concatenate([np.asarray(x, dtype=np.int64) for x in lists])]
                keep = rank[B] < rank[Aa]        # only better cells can suppress A
                (Ja, Aa, B) = (Ja[keep], Aa[keep], B[keep])
                dy = y[B] - y[Aa]
                dt = t[B] - t[Aa]
                nb = in_bowtie(dy, dt, R[Aa], W[Aa]) | in_bowtie(dy, dt, R[B], W[B])
                suppressed[Ja[nb]] = True

    return ~suppressed


class FootprintGrouper(PythonGrouper):
    """The CPU reference implementation of the footprint rules of the December 2026 grouper
    injection study: a PythonGrouper whose hook copies each batch to the host and finds the
    events there. Its config is a GrouperConfig of type 'footprint', for example::

        grouper:
            type: footprint
            snr_threshold: 8.0
            rule: width_only      # fixed, adaptive, adaptive_floor, uniform, width_only, snr_scaled
            rho: 1.5
            omega: 2.0
            cap_s: 3.0            # snr_scaled only

    Notation (all times in ms; README.md has the same, with formulas):

    - A cell of a tree has size h = T_ds * 2^gamma * dt (the tree's time downsampling, primary
      tree index, and the sample time). Its position is the time t = (gcol + 1/2) * h, where
      gcol is its global time column, and the delay y = kappa_e * DM_cell: the DM at the centre
      of its row, times the group's ms of delay per DM unit (h = kappa_e times the row's DM step).
    - From its argmax token: the width w, the subband fraction phi = (f_max + 1 - f_min) /
      2^(rtop - e) (the subband as a fraction of the group's band), and u = w / phi.
    - Group constants (see TreeGeometry): w_max(e), u_max(e) and phi_min(e), the widest profile,
      the largest u, and the narrowest subband of early-trigger group e.

    The bowtie F(R, W) is the set of offsets (dy, dt) with |dy| <= R and
    min(0, dy) - W <= dt <= max(0, dy) + W. Two candidates A, B of the same early-trigger group
    are neighbours if B - A is in F(R_A, W_A) or in F(R_B, W_B). The test is between cell centres
    in (y, t), so the trees of a group need no seam rule. Each rule gives a cell its own R and W
    (S is its S/N, tau the threshold, cap = 1000 * cap_s):

    - fixed:          R = rho * h,                                W = omega * h
    - adaptive:       R = rho * u + h,                            W = omega * w + h
    - adaptive_floor: R = max(rho * u + h, 8 * h),                W = omega * w + h
    - uniform:        R = rho * u_max(e) + h,                     W = omega * w_max(e) + h
    - width_only:     R = rho * w / phi_min(e) + h,               W = omega * w + h
    - snr_scaled:     R = min(rho * u * max(S / tau, 1), cap) + h,  W = omega * w + h

    So the fixed rule spans rho rows and omega columns of the cell's own tree, like the GPU
    bowtie (GpuBowtieGrouper), except at DM seams, where the GPU bowtie compares cells on the
    coarser tree's grid.

    A candidate is a cell with finite S/N >= snr_threshold and a nonzero Dcore field in its
    token (the bowtie grouper's rule). It is an event if it beats every candidate neighbour
    under the key: higher S/N, then earlier t, then smaller y, then lower tree.

    Latency: let L be the largest R + W that any cell can have under the rule. The call for chunk
    C decides the candidates of chunk C - nlag, where nlag = ceil(L / chunk length), against the
    candidates of chunks C - 2*nlag to C, which contain every possible neighbour. So the events
    are exactly those of a whole-stream evaluation. ``flush_nchunks`` is nlag. Each beam's
    ``coarse_snr_max`` is the largest finite positive S/N of the decided chunk (0 if none), and
    None for the first nlag calls.

    There is no steady-state mask, as in pirate's groupers.

    Constructor::

        FootprintGrouper(plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None,
                         grouper_config=None)

    The arguments are PythonGrouper's (``xmd`` is required); ``grouper_config=None`` means the
    plan's. Or build it with pirate_frb.make_grouper(), which knows the type 'footprint' once this
    module is imported.

    Attributes (read-only): those of PythonGrouper, plus ``rule`` (a FootprintRule), ``geom`` (a
    TreeGeometry), ``snr_threshold``, ``lag_ms`` (L) and ``nlag``.
    """

    def __init__(self, plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None, grouper_config=None):
        # PythonGrouper checks the config with validate_config(); this call is for the rule it
        # returns. flush_nchunks depends on the config, so it is set below.
        super().__init__(plan, cuda_device_id, initial_chunk, xmd, sifter_client, grouper_config)

        rule = self.validate_config(self.grouper_config, plan)
        geom = TreeGeometry(plan)
        lag_ms = max(max_time_reach(rule, geom, e) for e in geom.groups)

        # A neighbour's t differs by at most R + W (plus twice BOWTIE_EPS) from the cell's.
        nlag = int(math.ceil((lag_ms + 2 * BOWTIE_EPS) / geom.chunk_ms))
        self.flush_nchunks = nlag

        self.rule = rule
        self.geom = geom
        self.snr_threshold = float(self.grouper_config.snr_threshold)
        self.lag_ms = lag_ms
        self.nlag = nlag

        # Per beam (global index): a deque of (ichunk, candidates, coarse_snr_max), one per chunk
        # still needed, oldest first. 'candidates' is a dict of per-candidate arrays.
        self._windows = collections.defaultdict(collections.deque)

    @classmethod
    def validate_config(cls, grouper_config, plan=None):
        """Check a GrouperConfig of type 'footprint', and return its FootprintRule. Raises
        ValueError. ``plan`` adds no checks."""

        gc = grouper_config
        if gc.type != 'footprint':
            raise ValueError(f"FootprintGrouper: expected a grouper config of type 'footprint', got {gc.type!r}")
        if not (np.isfinite(gc.snr_threshold) and (gc.snr_threshold > 0)):
            raise ValueError(f'FootprintGrouper: snr_threshold must be finite and > 0, got {gc.snr_threshold}')

        p = gc.params
        rule = p.get('rule')
        if rule not in RULES:
            raise ValueError(f"FootprintGrouper: 'rule' must be one of {', '.join(RULES)}, got {rule!r}")

        keys = ('rule', 'rho', 'omega') + (('cap_s',) if (rule == 'snr_scaled') else ())
        missing = [k for k in keys if k not in p]
        unknown = [k for k in p if k not in keys]
        if missing or unknown:
            raise ValueError(f"FootprintGrouper: rule {rule!r} takes the keys {', '.join(keys)}; missing: {missing},"
                             f" unknown: {unknown}")

        for k in keys[1:]:
            v = p[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (np.isfinite(v) and (v > 0)):
                raise ValueError(f'FootprintGrouper: {k!r} must be a number, finite and > 0, got {v!r}')

        return FootprintRule(rule, p['rho'], p['omega'], p.get('cap_s'))

    def _candidates(self, batch):
        # Copies the batch to the host, and returns its candidates (a dict of 1-d arrays, with the
        # beam index within the batch as 'b'), and each beam's largest finite positive S/N.
        import cupy as cp

        bpb = self.beams_per_batch
        tau = np.float32(self.snr_threshold)
        csm = np.zeros(bpb)
        parts = []

        for itree in range(self.ntrees):
            snr = cp.asnumpy(batch.coarse_snr[itree]).astype(np.float32)   # (beams_per_batch, ndm_out, nt_out)
            tok = cp.asnumpy(batch.argmax_token[itree])
            finite = np.isfinite(snr)
            csm = np.maximum(csm, np.where(finite & (snr > 0), snr, 0).reshape(bpb, -1).max(axis=1))
            (b, row, col) = np.nonzero(finite & (snr >= tau) & (((tok >> 13) & 7) != 0))
            parts.append(dict(tree=np.full(len(b), itree, np.int64), b=b.astype(np.int64), row=row.astype(np.int64),
                              col=col.astype(np.int64), snr=snr[b, row, col].astype(np.float64), token=tok[b, row, col]))

        c = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

        # The cell's position (t, y), and the token's width and subband (w, u), which give R and W.
        geom = self.geom
        (tree, row, col) = (c['tree'], c['row'], c['col'])
        e = geom.e[tree]
        h = geom.h[tree]
        gcol = batch.ichunk_zero_based * geom.nt_out[tree] + col
        c['e'] = e
        c['h'] = h
        c['t'] = (gcol + 0.5) * h
        c['y'] = geom.kappa[e] * (geom.dm_min[tree] + (row + 0.5) * geom.ddm[tree])

        if len(tree) == 0:
            (c['R'], c['W']) = (np.zeros(0), np.zeros(0))
            return c, csm

        (fmin, fmax, tlo, thi, p) = (np.asarray(x) for x in self.plan.decode_argmax_batch(c['token'], tree, row, col))
        width = np.asarray(self.plan.decode_argmax2_batch(tree, fmin, fmax, tlo, thi, p)[4])
        w = width * geom.dt_ms
        u = w / ((fmax + 1 - fmin) / 2.0**(geom.rtop - e))
        (c['R'], c['W']) = reach_waist(self.rule, geom, h, w, u, e, snr=c['snr'], tau=self.snr_threshold)

        # The lag (nlag) assumes that no cell reaches further than L.
        if np.any(c['R'] + c['W'] > self.lag_ms):
            raise RuntimeError(f'FootprintGrouper: a candidate has R + W = {np.max(c["R"] + c["W"])} ms, more than the'
                               f' worst case {self.lag_ms} ms that the lag assumes')
        return c, csm

    def _process_batch(self, batch):
        # The hook: see the PythonGrouper docstring.
        bpb = self.beams_per_batch
        ichunk = batch.ichunk_zero_based
        idecide = ichunk - self.nlag      # the chunk that this call decides
        (c, csm) = self._candidates(batch)

        ev = {k: [] for k in ('tree', 'ibeam', 'row', 'col', 'snr', 'token')}
        coarse_snr_max = np.zeros(bpb) if (idecide >= 0) else None

        for b in range(bpb):
            ibeam = batch.ibeam + b
            window = self._windows[ibeam]
            m = (c['b'] == b)
            window.append((ichunk, {k: v[m] for k, v in c.items()}, csm[b]))

            # Chunks before (idecide - nlag) hold no neighbour of a cell that this call, or a later
            # one, decides.
            while window[0][0] < idecide - self.nlag:
                window.popleft()

            if idecide < 0:
                continue

            (ichunks, cands, maxima) = zip(*window)
            j = ichunks.index(idecide)
            coarse_snr_max[b] = maxima[j]

            if len(cands[j]['snr']) == 0:
                continue

            w = {k: np.concatenate([x[k] for x in cands]) for k in cands[0]}
            i0 = sum(len(x['snr']) for x in cands[:j])
            ii = np.arange(i0, i0 + len(cands[j]['snr']))
            ii = ii[find_events(w, ii, self.geom)]

            # Best first, under the key.
            ii = ii[np.lexsort((w['tree'][ii], w['y'][ii], w['t'][ii], -w['snr'][ii]))]
            for k in ('tree', 'row', 'col', 'snr', 'token'):
                ev[k].append(w[k][ii])
            ev['ibeam'].append(np.full(len(ii), ibeam, np.int64))

        if not ev['tree']:
            return FrbEventList(), coarse_snr_max

        (tree, ibeam, row, col, snr, token) = (np.concatenate(ev[k]) for k in ('tree', 'ibeam', 'row', 'col', 'snr', 'token'))
        return self.create_events(idecide, tree, ibeam, row, col, snr, token), coarse_snr_max


register_grouper_class('footprint', FootprintGrouper)
