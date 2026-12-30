"""class VarianceMap: the variance map of every tree of a DedispersionConfig, with no detrender.

The variance map A of one dedispersion tree is the nonnegative matrix with

    y_alpha = sum_F A[alpha, F] v_F,

where v_F is the noise variance of input channel F and y_alpha is the variance of peak-finding
output alpha. See notes/variance_map.tex, section "Variance map part 1: detrender-free case".

Index conventions, which nothing else in this package restates
--------------------------------------------------------------
Per tree, with tree_rank = r, pf_rank = R, nmultiplets = M, nsubbands = N, nprofiles = P:

  - A multiplet 0 <= m < M is a (frequency subband, fine DM) pair. Subband n sits at level l
    and owns 2^l consecutive multiplets, so M = sum_l C_l 2^l and N = sum_l C_l, where
    C_l = subband_counts[l].
  - FINE index:   alpha = (d*M + m)*P + p,   0 <= d < 2^(r-R), 0 <= m < M, 0 <= p < P.
    So nalpha = 2^(r-R) * M * P, DM slowest and profile fastest. This is the layout of the
    subband array the peak-finder reads, and of one column of the brute-force sweep.
  - COARSE index: beta = (dc*N + n)*P + p,   dc = d >> (L-R) and n = m_to_n[m], for a
    coarse-graining rank R <= L <= r. So nbeta = 2^(r-L) * N * P. A coarse value is the MAX
    over its group of fine values, so that it never underestimates an output it covers.

The peak-finder's weights array is coarse in this sense, at L = log2(wt_dm_downsampling) of
the tree's primary tree: its (ndm_wt, N, P) per tree is beta's (2^(r-L), N, P). (The weights
array itself is laid out (ndm_wt, nt_wt, N, P), with beta's order of subband and profile.)
"""

import numpy as np
import scipy.linalg

from .detrender_free import SdPlan
from ..utils import integer_log2


####################################   index helpers   ####################################


def _subband_tables(tree):
    """(m_to_n, n_level, n_to_mbase) for a tree, from its FrequencySubbands.

    m_to_n is the frequency subband of each multiplet. The other two are derived from it:
    subband n owns the 2^n_level[n] multiplets starting at n_to_mbase[n].

    BOTH DERIVED ARRAYS ASSUME m_to_n IS NON-DECREASING -- a count and a cumulative sum only
    give the right multiplet base if each subband owns a contiguous run of multiplets IN
    INCREASING SUBBAND ORDER. FrequencySubbands builds them that way, so the check below is a
    tripwire on that C++ ordering rather than a real case. A violation would be silent
    downstream: coarse_grain_vector() and the coarse row tables of VarianceMap would simply
    read the wrong multiplets.
    """

    fs = tree.frequency_subbands
    m_to_n = np.asarray(fs.m_to_n, dtype=np.int64)

    if np.any(np.diff(m_to_n) < 0):
        raise RuntimeError(f'VarianceMap: this tree has a non-monotone m_to_n ({list(m_to_n)}),'
                           ' so a subband does not own a contiguous run of multiplets in'
                           ' increasing order, which the index convention requires')

    # Subband n owns 2^level(n) consecutive multiplets, so its level and multiplet base fall
    # out of a count and a cumulative sum.
    counts = np.bincount(m_to_n, minlength=int(fs.N))
    n_level = np.round(np.log2(counts)).astype(np.int64)
    n_to_mbase = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)

    if not np.array_equal(counts, 1 << n_level):
        raise RuntimeError(f'VarianceMap: per-subband multiplet counts {counts} are not all'
                           ' powers of two, which the index convention requires')
    return m_to_n, n_level, n_to_mbase


def coarse_grain_vector(tree, y, L):
    """Max-reduce a length-nalpha vector to the length-nbeta coarse groups at rank L.

    ``out[beta] = max over alpha in beta of y[alpha]``, with the module docstring's index
    conventions and ``R <= L <= r``. Use it for anything indexed by alpha: one column of A,
    an ``A v``, a per-row statistic.

    A reshape and two reductions, which relies on the index convention's two fixed shapes:
    y is ``(D, M, P)`` in C order, subband n owns a CONTIGUOUS multiplet range, and the coarse
    DM index is a dyadic block of d. Multiplets must therefore be ordered BY SUBBAND, which
    _subband_tables() checks.
    """

    fs = tree.frequency_subbands
    r, R = int(tree.tree_rank), int(fs.pf_rank)
    N, M, P = int(fs.N), int(fs.M), int(tree.nprofiles)
    D = 1 << (r - R)

    L = int(L)
    if not (R <= L <= r):
        raise RuntimeError(f'coarse_grain_vector: L={L} is out of range [R, r] ='
                           f' [{R}, {r}]')

    y = np.asarray(y)
    if y.shape != (D * M * P,):
        raise RuntimeError(f'coarse_grain_vector: expected a length-{D * M * P} vector'
                           f' (2^(r-R) * M * P, the FINE index), got shape {y.shape}')

    _, _, mbase = _subband_tables(tree)                # also checks the multiplet ordering

    x = np.maximum.reduceat(y.reshape(D, M, P), mbase, axis=1)          # (D, N, P)
    f = 1 << (L - R)
    if f > 1:
        x = x.reshape(D // f, f, N, P).max(axis=1)                      # (2^(r-L), N, P)
    return x.reshape(-1)


def restrict_fine_vector(y, plan, iparent, ichild):
    """Restrict tree 'iparent''s FINE (length-nalpha) vector to tree 'ichild''s rows.

    'y' is indexed by ``alpha = (d*M_parent + m)*P + p`` (the module docstring), and the return
    value is the child's ``(D, M_child, P)`` array, i.e. the same convention with the multiplet
    axis restricted. 'plan' may have any completeness: only its trees are read.

    This is the row map of Proposition 1 of the appendix "Variance maps of a config's trees
    are row-restrictions of one another" in notes/variance_map.tex: the child's variance map
    is a subset of the parent's ROWS, so anything indexed by the parent's rows (A v, a column
    of A, a table of row indices) restricts to the child by the same gather.

    This is the only place that turns the subband mapping into a row map, and the only place
    that checks the two quantities m_index_mapping() deliberately does not: the coarse-DM
    count and the profile count. Both are equal for every tree of a primary-tree family --
    see the appendix's Observation (b) for D, and DedispersionTree.primary_tree (an exact copy
    of config.primary_trees[ipri]) for nprofiles -- so these are tripwires against a future
    change to the tree construction, not validation of the caller.
    """

    trees = plan.trees          # plan.trees builds a new list on each access
    parent_tree, child_tree = trees[iparent], trees[ichild]

    D_p = 1 << (int(parent_tree.tree_rank) - int(parent_tree.frequency_subbands.pf_rank))
    D_c = 1 << (int(child_tree.tree_rank) - int(child_tree.frequency_subbands.pf_rank))
    P_p, P_c = int(parent_tree.nprofiles), int(child_tree.nprofiles)

    if D_c != D_p:
        raise RuntimeError(f'restrict_fine_vector: coarse-DM count is {D_c} in the child tree'
                           f' and {D_p} in the parent. An early trigger removes subband levels'
                           ' and tree rank in equal measure, so these must agree.')
    if P_c != P_p:
        raise RuntimeError(f'restrict_fine_vector: nprofiles is {P_c} in the child tree and'
                           f' {P_p} in the parent. Both come from the same'
                           ' config.primary_trees entry, so these must agree.')

    M_p = int(parent_tree.frequency_subbands.M)
    y = np.asarray(y)
    if y.shape != (D_p * M_p * P_p,):
        raise RuntimeError(f'restrict_fine_vector: expected a length-{D_p*M_p*P_p} FINE vector'
                           f' for the parent tree, got shape {y.shape}')

    m_map = plan.m_index_mapping(iparent, ichild)
    return y.reshape(D_p, M_p, P_p)[:, m_map, :]


def expand_fine_vectors(plan, per_primary):
    """Length-ntrees list of (D, M, P) arrays from one FINE vector per PRIMARY tree.

    'per_primary' is one flat, length-nalpha array per primary tree, in gamma order; the
    result is indexed by ITREE, and each entry is in its own tree's geometry. A parent's
    entry is a reshaped view of what the caller passed in, and a child's is a copy.

    THE CHILD TREES COME FROM PROPOSITION 1 of the appendix "Variance maps of a config's trees
    are row-restrictions of one another" in notes/variance_map.tex: an early-trigger tree's
    map is a subset of its parent's ROWS. See restrict_fine_vector(), which is the row map.
    Nothing here assumes anything about the upstream chain, so unlike Proposition 2 this
    holds with a detrender too.

    THE PARENT IS THE LAST TREE OF ITS FAMILY, not the first: early_trigger_level DESCENDS
    within a family, so iparent is NOT itree - e. That trap is the reason this is one function
    rather than a loop each caller writes.

    'plan' may have any completeness -- only its config and trees are read.
    """

    config = plan.config
    npri = int(config.num_primary_trees)
    per_primary = list(per_primary)
    if len(per_primary) != npri:
        raise RuntimeError(f'expand_fine_vectors: got {len(per_primary)} vectors for {npri}'
                           ' primary trees. One per PRIMARY tree is required, in gamma order'
                           ' -- a short list would leave holes in the result.')

    ntrees = int(plan.ntrees)
    trees = plan.trees          # plan.trees builds a new list on each access
    out = [None] * ntrees

    for gamma in range(npri):
        # See the appendix's fact (a): every primary tree HAS an e == 0 tree, so this lookup
        # cannot fail.
        iparent = int(plan.dedispersion_tree_index(gamma, 0))
        parent = trees[iparent]
        y = np.asarray(per_primary[gamma])

        D = 1 << (int(parent.tree_rank) - int(parent.frequency_subbands.pf_rank))
        M, P = int(parent.frequency_subbands.M), int(parent.nprofiles)
        if y.shape != (D * M * P,):
            raise RuntimeError(f'expand_fine_vectors: primary tree {gamma} needs a flat'
                               f' length-{D*M*P} FINE vector, got shape {y.shape}')
        out[iparent] = y.reshape(D, M, P)

        net = int(config.primary_trees[gamma].num_early_triggers)
        for e in range(1, net + 1):
            ichild = int(plan.dedispersion_tree_index(gamma, e))
            out[ichild] = restrict_fine_vector(y, plan, iparent, ichild)

    assert all(x is not None for x in out)
    return out


def _svd(X):
    """Thin SVD ``(U, s, Vt)``, retrying with LAPACK's slower, more robust 'gesvd' driver.

    numpy's default driver (gesdd) can raise "SVD did not converge" on rare inputs; gesvd
    is a different algorithm and does not share that failure. Only ever called on small
    matrices here.
    """
    try:
        return np.linalg.svd(X, full_matrices=False)
    except np.linalg.LinAlgError:
        return scipy.linalg.svd(X, full_matrices=False, lapack_driver='gesvd')


####################################   class VarianceMap   ####################################


class VarianceMap:
    """The variance map of every tree of a DedispersionConfig, assuming no detrender.

    Usage::

        vm = VarianceMap(config, coarse=True)
        ys = vm.apply(v)            # A v, one array per tree
        Qs, s, W = vm.factorize()   # Qs[itree] @ np.diag(s) @ W.T ~= vm.dense(itree)

    THE GRANULARITY IS FIXED AT CONSTRUCTION. "Coarse" here means the granularity of the
    peak-finder's weights array, and is a different thing from the "coarse DM" index d, which
    both granularities have (see the module docstring):

    - ``coarse=False`` -- one row per peak-finding output. A tree's rows have shape
      ``(2^(r-R), M, P)``: coarse DM, multiplet, profile.
    - ``coarse=True`` -- one row per element of the tree's weights array, holding the max of
      the rows that element covers. A tree's rows have shape ``(ndm_wt, N, P)``: weight DM,
      subband, profile. With these rows, ``apply(v)`` is what the C++
      ``compute_detrender_free_varcoarse()`` returns, which is what production computes.

    Every method returns per-tree results in these shapes, in ``plan.trees`` order. To look at
    both granularities, build two objects.

    NO DETRENDER is assumed upstream of the dedisperser, and two facts the representation is
    built on depend on that (notes/variance_map.tex, appendices "Variance maps of a config's trees
    are row-restrictions of one another" and "Monotonicity of the variance map"). Every tree's map is
    a subset of the ROWS of the base tree's map A_0, the map of the tree with
    (primary_tree_index, early_trigger_level) == (0, 0). And the max over a weights-array
    element's rows is attained at its first row (lowest coarse DM, first multiplet of the
    subband), for every input channel, so a coarse map is also a subset of the rows of A_0.

    So the object stores A_0 exactly, in the form the analytic algorithm produces it
    (detrender_free.SdPlan: one block of rows per group of input channels that share a path
    through the tree; a few MiB at CHORD), plus a table per tree of which rows of A_0 it uses.
    The constructor runs the SdPlan's tile pass, which is milliseconds at test sizes and
    about 15 seconds at CHORD. With coarse=False the row tables at CHORD take a few hundred
    MiB, against a few MiB for the rows themselves.

    The object is immutable: its attributes cannot be reassigned, and the stored map (the
    per-group rows and the row tables) is read-only. One footgun: ``config`` is the caller's
    object, not a copy, so modifying it afterwards leaves the map describing the old config.

    Attributes (read-only):

    - ``config`` -- the DedispersionConfig.
    - ``plan`` -- a "minimal" DedispersionPlan of ``config`` (no GPU), which defines the
      trees and their order.
    - ``coarse`` (bool) -- the granularity; see above.
    - ``nfreq`` (int) -- the number of input frequency channels.
    - ``ntrees`` (int) -- the number of dedispersion trees, i.e. the length of every
      per-tree list.
    """

    def __init__(self, config, *, coarse):
        if not isinstance(coarse, (bool, np.bool_)):
            raise RuntimeError(f'VarianceMap: coarse={coarse!r}, expected True or False')

        sd = SdPlan(config)       # calls config.validate(); runs the tile pass
        plan = sd.plan

        self.config = config
        self.plan = plan
        self.coarse = bool(coarse)
        self.nfreq = int(sd.nfreq)
        self.ntrees = int(plan.ntrees)

        self._sd = sd
        self._groups = sd.groups      # list of SdGroup: the base tree's map, as stored rows

        # Per input channel, the (group, row) pairs it appears in.
        chan = [[] for _ in range(self.nfreq)]
        for (g, grp) in enumerate(self._groups):
            for (j, f) in enumerate(grp.freq_indices):
                chan[int(f)].append((g, j))
        self._chan = tuple(tuple(c) for c in chan)

        # Each tree's rows, as row indices of A_0 in the tree's own shape.
        alpha = self._fine_tables(sd)
        if self.coarse:
            alpha = [self._coarse_table(itree, a) for (itree, a) in enumerate(alpha)]

        # The union of the rows any tree uses. apply(), column() and factorize() work on
        # these rows only, and _tables[itree] is each tree's rows as positions in _alpha.
        self._alpha = np.unique(np.concatenate([a.reshape(-1) for a in alpha]))
        self._tables = [np.searchsorted(self._alpha, a) for a in alpha]
        self._rows = sd.rows(self._alpha)

        for t in self._tables:
            t.flags.writeable = False
        self._alpha.flags.writeable = False


    def _fine_tables(self, sd):
        """Each tree's fine rows as row indices of A_0, in the tree's (2^(r-R), M, P) shape.

        Proposition 2 gives the primary trees and Proposition 1 (expand_fine_vectors()) the
        early-trigger trees; see notes/variance_map.tex, appendix "Variance maps of a config's
        trees are row-restrictions of one another". Both are row selections, so applying them
        to the base tree's table of row indices gives each tree's table.
        """

        plan, trees = self.plan, self.plan.trees     # plan.trees builds a new list per access
        npri = int(self.config.num_primary_trees)
        D0, M0, P0 = sd.ndm, sd.M, sd.P
        base = np.arange(D0 * M0 * P0, dtype=np.int64).reshape(D0, M0, P0)

        per_primary = [base.reshape(-1)]
        for gamma in range(1, npri):
            itree = int(plan.dedispersion_tree_index(gamma, 0))
            t = trees[itree]
            fs = t.frequency_subbands
            D, Pg = 1 << (int(t.tree_rank) - int(fs.pf_rank)), int(t.nprofiles)

            # Proposition 2: a downsampled primary tree's map is the upper half of the base
            # tree's coarse-DM axis, every multiplet, and the first P_gamma profiles. Its
            # three preconditions: the rank drops by one with R unchanged (so D = D0/2), the
            # profile count does not increase (config.validate() enforces non-increasing
            # max_width), and the multiplet index is carried over unchanged. The last would
            # be silent if violated -- every shape would still match -- so it is checked
            # explicitly; it is a tripwire on DedispersionPlan.cpp, where both trees get the
            # same FrequencySubbands.
            assert (D == D0 // 2) and (int(fs.M) == M0) and (Pg <= P0), (gamma, D, D0, Pg, P0)
            m_map = np.asarray(plan.m_index_mapping(sd.itree0, itree))
            assert np.array_equal(m_map, np.arange(M0)), (gamma, m_map)
            per_primary.append(base[D0 // 2:, :, :Pg].reshape(-1))

        return [np.ascontiguousarray(a) for a in expand_fine_vectors(plan, per_primary)]


    def _coarse_table(self, itree, fine):
        """Tree 'itree''s coarse rows as row indices of A_0, shape (ndm_wt, N, P).

        'fine' is the tree's fine table. A weights-array element (dc, n, p) covers the fine
        rows with coarse DM in [dc*2^(L-R), (dc+1)*2^(L-R)), multiplet in subband n, and
        profile p; with no detrender its max is attained at its FIRST row (notes/variance_map.tex,
        appendix "Monotonicity of the variance map in the DM bits"), so it is that row.
        """

        tree = self.plan.trees[itree]
        fs = tree.frequency_subbands
        r, R = int(tree.tree_rank), int(fs.pf_rank)

        # The weights array's rank. ndm_wt is computed by the DedispersionPlan constructor as
        # 2^r / wt_dm_downsampling, so this ties the rank to the shape the weights array has.
        L = integer_log2(int(tree.primary_tree.wt_dm_downsampling))
        assert R <= L <= r, (itree, R, L, r)
        assert (1 << (r - L)) == int(tree.ndm_wt), (itree, L, int(tree.ndm_wt))

        _, _, mbase = _subband_tables(tree)
        return np.ascontiguousarray(fine[::1 << (L - R)][:, mbase, :])


    def __setattr__(self, k, v):
        if k in self.__dict__:
            raise AttributeError(f'VarianceMap is immutable (tried to set {k!r})')
        object.__setattr__(self, k, v)

    def __repr__(self):
        return (f'VarianceMap(coarse={self.coarse}, ntrees={self.ntrees}, nfreq={self.nfreq},'
                f' {self._alpha.size} rows of A_0 in use, {len(self._groups)} groups)')


    # ---------------- accessors ----------------


    def apply(self, v):
        """``A v`` for every tree: a list over itree, each array in the tree's shape.

        'v' is the length-nfreq vector of input-channel variances, and must be nonnegative.
        With coarse=True a row is the max over a weights-array element only because v >= 0
        (the max of A v over the element's rows is then attained at its first row, as for
        each column).

        The same numbers as the C++ compute_detrender_free_varfine() (coarse=False) or
        compute_detrender_free_varcoarse() (coarse=True), up to the summation order. The
        arrays are fresh and writeable.
        """

        v = np.asarray(v, dtype=np.float64)
        if v.shape != (self.nfreq,):
            raise RuntimeError(f'VarianceMap.apply: expected v of shape ({self.nfreq},), got'
                               f' {v.shape}')
        if not np.all(np.isfinite(v)) or np.any(v < 0.0):
            raise RuntimeError('VarianceMap.apply: v must be finite and nonnegative')

        out = np.zeros((self._alpha.size, 1))
        terms = [(grp.sdbits, grp.rows.T @ v[grp.freq_indices], slice(0, 1))
                 for grp in self._groups]
        self._sd.lift(self._rows, terms, out)
        return [out[t, 0] for t in self._tables]


    def column(self, ifreq):
        """Column 'ifreq' of every tree's map: a list over itree, each array in the tree's shape.

        Bitwise equal to ``apply(v)`` with v the one-hot at 'ifreq'. The arrays are fresh and
        writeable.
        """

        ifreq = int(ifreq)
        if not (0 <= ifreq < self.nfreq):
            raise RuntimeError(f'VarianceMap.column: ifreq={ifreq} is out of range'
                               f' [0, {self.nfreq})')

        out = np.zeros((self._alpha.size, 1))
        terms = [(self._groups[g].sdbits, self._groups[g].rows[j], slice(0, 1))
                 for (g, j) in self._chan[ifreq]]
        self._sd.lift(self._rows, terms, out)
        return [out[t, 0] for t in self._tables]


    def dense(self, itree, *, max_bytes=1 << 31):
        """Tree 'itree''s map as a dense (nrows, nfreq) array.

        The rows are the tree's shape (see the class docstring) flattened in C order. Raises
        if the array would exceed 'max_bytes': the map at CHORD is terabytes.
        """

        itree = int(itree)
        if not (0 <= itree < self.ntrees):
            raise RuntimeError(f'VarianceMap.dense: itree={itree} is out of range'
                               f' [0, {self.ntrees})')

        alpha = self._alpha[self._tables[itree].reshape(-1)]
        nbytes = 8 * alpha.size * self.nfreq
        if nbytes > max_bytes:
            raise RuntimeError(f'VarianceMap.dense: tree {itree} is ({alpha.size}, {self.nfreq}),'
                               f' {nbytes / 2**30:.2f} GiB, over max_bytes ='
                               f' {max_bytes / 2**30:.2f} GiB')

        out = np.zeros((alpha.size, self.nfreq))
        terms = [(grp.sdbits, grp.rows.T, grp.freq_indices) for grp in self._groups]
        self._sd.lift(self._sd.rows(alpha), terms, out)
        return out


    # ---------------- factorization ----------------


    def _factor_groups(self, rtol):
        """Stage 1 of factorize(): each group's rows, factored and truncated.

        Returns a list of ``(g, U_g * s_g, V_g)``, one per group with a nonzero block: the
        truncated SVD ``rows_g.T ~= (U_g * s_g) @ V_g.T``, keeping the singular values above
        rtol times the group's largest.
        """

        out = []
        for (g, grp) in enumerate(self._groups):
            U, s, Vt = _svd(grp.rows.T)                 # (D*P, r), (r,), (r, n_g)
            if (s.size == 0) or (s[0] <= 0.0):
                continue
            k = int(np.sum(s > rtol * s[0]))
            out.append((g, U[:, :k] * s[:k], Vt[:k].T))
        return out


    def factorize(self, rtol=1e-11):
        """A rank-minimized factorization of every tree's map: ``(Qs, s, W)``.

        ``Qs[itree] @ np.diag(s) @ W.T`` approximates ``dense(itree)``: ``Qs[itree]`` is
        ``(nrows, K)`` with rows in dense()'s order, and ``s`` (K,) and ``W`` (nfreq, K) are
        shared by all trees. Applying the factorization to a new v costs ``W.T @ v`` once and
        then one small product per tree.

        The result is in SVD form. Stacking the rows of every tree, with each row of A_0
        counted once (trees share rows, and each tree's Qs holds a copy of the ones it uses),
        gives a Q with orthonormal columns; W's columns are orthonormal too; and s is positive
        and descending. So truncating to a lower rank K' is taking the first K' columns.

        'rtol' governs both of the two places anything is dropped. Each group's block of rows
        is first factored by its own SVD, dropping singular values below rtol times the
        group's largest; the groups are then assembled into ``Q0 @ W0.T`` at rank K0 (the sum
        of the per-group ranks); and that is reduced to its own numerical rank K, dropping
        singular values below rtol times the largest. The default, 1e-11, is far below the
        float32 precision anything downstream works at.

        The rank reduction takes thin QRs of the two tall factors ``Q0`` and ``W0`` and an SVD
        of the small K0-by-K0 product of their R factors. Householder QR is backward stable,
        like the SVD, and a direct algorithm, so it cannot fail to converge. Do not replace it
        with a shortcut that squares the condition number -- the Gram matrix ``Q0.T @ Q0``,
        Cholesky-QR or classical Gram-Schmidt -- since these spectra span more than ten
        decades and such a shortcut silently drops real content. The SVDs here are all of
        small matrices, and retry with LAPACK's 'gesvd' driver if the default one fails.

        Memory: ``Q0`` is (rows in use, K0) float64. With coarse=True at CHORD that is a few
        GiB; with coarse=False it is tens of GiB.
        """

        rtol = float(rtol)
        if not (0.0 < rtol < 1.0):
            raise RuntimeError(f'VarianceMap.factorize: rtol={rtol}, expected 0 < rtol < 1')

        # Stage 1: per group.
        blocks = self._factor_groups(rtol)
        K0 = sum(b[1].shape[1] for b in blocks)

        # Stage 2: assemble Q0 (rows in use, K0) and W0 (nfreq, K0), each group owning a
        # block of columns. Q0 is built in Fortran order so that scipy's QR can work on it in
        # place, without a copy; that is also what makes scipy's QR faster than numpy's here.
        Q0 = np.zeros((self._alpha.size, K0), order='F')
        W0 = np.zeros((self.nfreq, K0), order='F')
        terms, k0 = [], 0
        for (g, US, V) in blocks:
            k = US.shape[1]
            grp = self._groups[g]
            terms.append((grp.sdbits, US, slice(k0, k0 + k)))
            W0[grp.freq_indices, k0:k0+k] = V
            k0 += k
        self._sd.lift(self._rows, terms, Q0)

        # Stage 3: Q0 = Q1 R1 and W0 = W1 R2, so Q0 W0^T = Q1 (R1 R2^T) W1^T, and an SVD of the
        # middle gives an SVD of the whole. The middle is K0-by-K0 unless a factor has fewer
        # rows than K0 (nfreq < K0 is common on small configs), in which case the economic R
        # is short and wide; the algebra is the same.
        Q1, R1 = scipy.linalg.qr(Q0, mode='economic', overwrite_a=True, check_finite=False)
        del Q0
        W1, R2 = scipy.linalg.qr(W0, mode='economic', overwrite_a=True, check_finite=False)
        U, s, Vt = _svd(R1 @ R2.T)

        if (s.size == 0) or (s[0] <= 0.0):
            raise RuntimeError('VarianceMap.factorize: the map is identically zero')
        K = int(np.sum(s > rtol * s[0]))

        Q = Q1 @ U[:, :K]
        W = W1 @ Vt[:K].T
        return [Q[t.reshape(-1)] for t in self._tables], s[:K].copy(), W
