"""The analytic variance map of a DedispersionConfig's base tree, with no detrender.

The base tree is the one with (primary_tree_index, early_trigger_level) == (0, 0). With no
detrender every other tree's map is a subset of the base tree's ROWS (notes/variance_map.tex,
appendix "Variance maps of a config's trees are row-restrictions of one another"), so the base
tree's map determines them all; VarianceMap (VarianceMap.py) does that bookkeeping. This file
computes the base tree's map -- no dedisperser run and no GPU -- in the form class SdPlan
stores it.

The algorithm, in outline:

  1. Per input channel, work out which frequency subbands see it, and over what tree-freq
     range. Group those (channel, subband-set) entries by a key 'sdbits' which packs the
     delay-bit mask and the subband set, so that ONE tile computation and ONE convolution
     serve every subband seeing the same range. Measured, that is 2.9x to 5.7x fewer
     convolutions than one tile per (channel, multiplet) pair.
  2. For each entry, compute one short row of variances, one per (delay, profile) pair of its
     group, and store the rows group by group. At chord_sb2_et.yml (nalpha = 5.96e6) this
     runs in about 15 seconds and the rows take 16 MiB, against 1.2 TiB for the dense map.
  3. LIFT the rows to rows of the map: a fixed broadcast over coarse DMs and multiplets, with
     a factor 2^(R-l) per subband at level l. SdPlan.lift() evaluates it at any set of rows,
     for any array indexed like a stored row, which is what VarianceMap's apply(), column(),
     dense() and factorize() are all built on.

THIS FILE IS THE REFERENCE for the C++ port in src_lib/varmap.cpp, reachable as
pirate_frb.fast_varmap.compute_detrender_free_{varfine,varcoarse}, which is what production
runs. The C++ is tested by asserting agreement with VarianceMap.apply(). If you change the
algorithm, change it here first.

TWO THINGS HERE ARE NON-OBVIOUS, and getting either wrong gives a wrong ANSWER rather than a
crash. Both are derived at the code that implements them.

  - Every row is stored in a common "level-r" normalization, and the lift undoes it per
    subband with a factor 2^(R-l). See SdPlan._emit() and SdPlan.lift(). Measured: omitting
    it moves apply() by 75% on toy.yml.
  - Half-aligned subbands whose footprint straddles the subband midpoint need their own
    branch. See SdPlan._tile_pass(). Measured: omitting it moves apply() by 1.6e-3 on
    toy.yml -- rare (1 row of 645) but not negligible.
"""


import dataclasses

import numpy as np

from .SparseTile import SparseTile, SparseTileTriple
from .PfVarianceConvolver import PfVarianceConvolver
from ..utils import atomic_print


# The sdbits key is (dbits << _SBITS_WIDTH) | sbits. The split is chosen so the key would
# still fit a uint64 in a future C++ port: N <= 42 subbands (notes/dedispersion.tex, section
# "Subbanded dedispersion", at R <= constants::max_peak_finding_rank == 4) and r <= 16
# (constants::max_tree_rank), so 42 + 16 < 64. SdPlan asserts both bounds up front, because
# raising either would silently corrupt keys rather than fail.
_SBITS_WIDTH = 42
_SBITS_MASK = (1 << _SBITS_WIDTH) - 1


def _iter_bits(bits):
    """The set bit positions of 'bits', ascending.

    DELIBERATELY KNOWS NOTHING ABOUT THE sdbits PACKING. A caller iterating a group's subbands
    passes 'sdbits & _SBITS_MASK' explicitly, so that the mask reads as the load-bearing step
    it is: without it the delay bits would arrive as subband indices. Other callers pass a
    plain subband mask, and a name promising to unpack an sdbits would be wrong for them.
    """
    out = []
    while bits:
        b = bits & (-bits)
        out.append(b.bit_length() - 1)
        bits ^= b
    return out


def _coarsen_sdbits(sdbits, L):
    """The group key after coarse-graining at rank L: clear the dbits below L, keep sbits.

    L is None for a fine map, in which case this is the identity -- so the L = None path keys,
    sizes and pools exactly as it did before L existed.

    Both boundaries behave: L = 0 gives an empty mask (right, since coarse-graining at R = 0
    removes no delay bits), and L = r clears every delay bit, leaving D == 1.
    """
    if L is None:
        return sdbits
    mask = (1 << (L + _SBITS_WIDTH)) - (1 << _SBITS_WIDTH)    # dbits 0..L-1, shifted into place
    return sdbits & ~mask


####################################   the plan entries   ####################################


@dataclasses.dataclass(slots=True)
class _UnstraddledEntry:
    """One (input channel, subband set) group on the common path of _plan_pass().

    Mirrors C++ SdPlan::UnstraddledEntry. 'ifreq' is a field and not merely the loop variable
    that produced it: the tile pass walks the flat plan and needs it to rebuild the channel's
    gridding triple and to write freq_indices.

    'sbits' inside 'sdbits' may have several bits set -- ONE tile computation and ONE
    convolution serve every subband that sees the same [lo, hi).
    """
    ifreq: int
    lo: int
    hi: int
    sdbits: int


@dataclasses.dataclass(slots=True)
class _StraddledEntry:
    """A case-2 subband whose footprint straddles its own midpoint; see _tile_pass().

    Mirrors C++ SdPlan::StraddledEntry. Carries no (lo, hi) because (ifreq, n) already
    determines them, via the same intersect() the tile pass calls. A straddling subband always
    gets a row to itself, so 'sdbits' has sbits == (1 << n) -- which _size_pass() asserts.
    """
    ifreq: int
    n: int
    sdbits: int


@dataclasses.dataclass(slots=True)
class _LocalEntry:
    """One entry of _plan_pass()'s per-channel scratch list.

    Mutated in place as later subbands sharing the same [lo, hi) are merged into 'sbits',
    which is why this is not frozen. Never escapes _plan_pass(): the merged result becomes an
    _UnstraddledEntry.
    """
    lo: int
    hi: int
    sbits: int


####################################   class SdMatrix   ####################################


class SdMatrix:
    """One term of the map: every (input channel, subband set) entry sharing one 'sdbits'.

    The rows are input channels and the columns are (delay, profile) pairs, so the stored
    matrix is the TRANSPOSE of the corresponding block of A. See factorize() for the
    factorization convention, which is easy to get backwards.

    Members
    -------
      sdbits        (dbits << 42) | sbits, the group key.
                    sbits = bit n set iff subband n is served by this term.
                    dbits = the delay-bit mask, IN THE LEVEL-r LABELLING (see the module
                    docstring). A python int, not a numpy integer: numpy's fixed-width types
                    would only add overflow warnings at these widths.
      D             1 << popcount(dbits), the length of the delay axis. NOT the same quantity
                    as 'ndm' = 2^(r-R), the alpha convention's coarse-DM count.
      P             number of peak-finding profiles.
      capacity      final row count, known before any row is filled.
      F             rows filled so far.
      freq_indices  (capacity,) int64: the input channel of each row. DISTINCT within a
                    matrix, which is what makes the W lift a plain scatter.
      dense_matrix  (capacity, D*P) float64, the rows.
      epsilon       the relative singular-value threshold factorize() actually used.
      is_factored, factor_rank, Q_factor (D*P, K), W_factor (F, K)

    Note there is no row-sum member here. y_true is FINE whatever the coarse-graining rank,
    so its terms are accumulated in the FULL delay-bit basis, in SdPlan's 'sd_vectors' --
    which this matrix's columns are a slice of once Lmat is set.
    """

    def __init__(self, sdbits, capacity, D, P):
        self.sdbits = int(sdbits)
        self.capacity = int(capacity)
        self.D, self.P = int(D), int(P)
        assert self.capacity >= 1 and self.D >= 1 and self.P >= 1

        self.F = 0
        self.freq_indices = np.zeros(self.capacity, dtype=np.int64)
        self.dense_matrix = np.zeros((self.capacity, self.D * self.P), dtype=np.float64)

        self.epsilon = None
        self.is_factored = False
        self.factor_rank = None
        self.Q_factor = None
        self.W_factor = None

    def __repr__(self):
        return (f'SdMatrix(dbits={self.sdbits >> _SBITS_WIDTH:#x},'
                f' sbits={self.sdbits & _SBITS_MASK:#x}, shape=({self.capacity},'
                f' {self.D * self.P}), K={self.factor_rank})')

    @staticmethod
    def default_epsilon(nrow, ncol):
        """Relative singular-value threshold for an (nrow, ncol) matrix.

        Truncating at eps*S_max perturbs the reconstruction at the eps level, so eps is an
        accuracy knob -- but it is only meaningful above the float64 noise floor on singular
        values, which numpy's matrix_rank estimates as max(shape) * eps_f64 * S_max. At the
        variance maps' sizes that floor can exceed the 1e-11 which is safe for smaller
        matrices, so we take whichever is larger. See notes/variance_map.tex, subsection
        "Truncation threshold".
        """
        return max(1.0e-11, 16.0 * max(int(nrow), int(ncol)) * float(np.finfo(np.float64).eps))

    def factorize(self, epsilon=None):
        """Truncated SVD of dense_matrix, in the TRANSPOSED convention

            dense_matrix.T ~= Q_factor @ W_factor.T

        i.e. Q_factor is indexed by (delay*P + profile) and W_factor by input channel. That
        is the orientation the lift wants, and a transpose slip here is SILENT whenever
        D*P == F, since the shapes still match -- so it is checked by a test.

        The square root of each singular value is split between the two factors. Neither
        factor is semiorthogonal afterwards, which costs nothing: the globally stacked
        factors are not orthogonal anyway (different groups overlap in their rows of A).
        """

        assert self.F == self.capacity, (self.F, self.capacity)
        assert not self.is_factored

        eps = (self.default_epsilon(*self.dense_matrix.shape) if (epsilon is None)
               else float(epsilon))
        assert eps > 0.0, eps
        self.epsilon = eps          # recorded: with epsilon=None it varies per group

        u, s, vh = np.linalg.svd(self.dense_matrix, full_matrices=False)
        K = int(np.sum(s > eps * s[0])) if ((s.size > 0) and (s[0] > 0.0)) else 0

        rs = np.sqrt(s[:K])
        self.Q_factor = vh[:K].T * rs                # (D*P, K)
        self.W_factor = u[:, :K] * rs                # (F,   K)
        self.factor_rank = K
        self.is_factored = True


####################################   the algorithm   ####################################


class SdPlan:
    """The base tree's map of 'config', stored as per-group rows, and the lift to its rows.

    The constructor runs the four passes -- planning, sizing, tiles, factorization -- and
    leaves two parallel accumulators. THE CONSTRUCTOR DOES NO LIFTING: rows() and lift(), and
    lift_sd_vectors(), are separate steps, so that a caller can lift to just the rows it needs.

    THE TWO ACCUMULATORS DO NOT SHARE A KEY SPACE, and that is the one thing to get right
    here:

      sd_matrices   COARSE sdbits -> SdMatrix, each (capacity, D_coarse * P). None when
                    init_sd_matrices is False.
      sd_vectors    FULL   sdbits -> (D_full * P,) float64, the summed rows.

    'Lmat' is spelled differently from the callers' 'L' to keep that asymmetry visible: the
    rank governs sd_matrices AND NOTHING ELSE -- it selects their coarse key space and slices
    the rows written into them -- while sd_vectors is accumulated in the full delay-bit basis
    whatever Lmat is, because y_true is FINE whatever the map's coarse-graining rank. At
    Lmat = None the two key spaces COINCIDE, so indexing one with the other's key passes every
    fine test. It is also a QUIET bug with Lmat set: a coarse key is a syntactically valid
    full key whenever the full dbits happen to have no bits below Lmat, so the lookup can
    succeed and return another group's data. Hence every use site names which key it is using,
    and the sizing pass asserts len(sd_vectors) >= len(sd_matrices) -- coarsening can only
    merge keys, never split them.

    Parameters
    ----------
    Lmat : int or None
        Coarse-graining rank of sd_matrices, R <= Lmat <= r, or None. This is the callers'
        'L'; see above for why it is named differently here.
    epsilon : float or None
        Relative singular-value threshold, per group. None uses SdMatrix.default_epsilon().
    freq_variances : array or None
        Length-nfreq input-channel variances, or None for all-ones. THE WEIGHT REACHES
        sd_vectors ONLY, NEVER THE SdMatrix ROWS -- see _emit(). With weights set,
        lift_sd_vectors() returns ``A v`` rather than y_true.
    init_sd_matrices : bool
        False skips the capacity counting, the SdMatrix allocation, the row writes and the
        SVD, leaving sd_matrices None. sd_vectors is unaffected. Lmat and epsilon are then
        meaningless and are rejected rather than ignored.
    debug : bool
        Turn on the O(subbands) planning-pass cross-checks: that every subband of an entry
        predicts the same dbits, and that no input channel contributes two entries with the
        same key. Both are statements the shared-row pooling depends on, and both are too
        expensive to leave on at production scale.

    Members
    -------
      config, itree0, tree0:
          which tree this is a plan for. NOTE itree0 IS NOT ALWAYS ZERO: early_trigger_level
          DESCENDS within a primary-tree family, so the e = 0 tree is the LAST of its family.
          It is 0 for every shipped config -- which is exactly what would make an assertion
          to that effect a trap -- and 1 for _make_test_config(7, [2,2,1],
          num_early_triggers=1).

      r, R, N, M, P, nfreq, ndm, nalpha:
          the base tree's geometry, with ndm = 2^(r-R) and nalpha = ndm*M*P.

      lev, c, I_lo, I_hi, I_mid, case1, mbase:
          the length-N per-subband tables; see _subband_geometry().

      m_to_n:
          the (M,) subband of each multiplet.

      Lmat, epsilon, freq_variances, debug:
          the constructor's arguments, kept. Read self.Lmat rather than stats['Lmat']: it is
          the int()-ed, range-checked value, and stats mirrors it only for the record.

      cmap, convolver, footprint:
          the (nfreq+1,) input-channel edges in tree-freq units, one shared
          PfVarianceConvolver for the whole run, and each channel's UNCLIPPED [f0, f1) as
          (nfreq, 2) int64. See _tile_pass() for why the footprint is worth caching.

      unstraddled_plan, straddled_plan:
          the two plans, as lists of _UnstraddledEntry / _StraddledEntry; see _plan_pass().

      sd_matrices, sd_vectors:
          the two accumulators above.

      stats:
          dict of counts, for reports and for 'pirate_frb dev coverage'.
    """

    def __init__(self, config, *, Lmat=None, epsilon=None, freq_variances=None,
                 init_sd_matrices=True, progress=False, debug=False):
        """Calls config.validate(), so an invalid config raises here rather than deeper in."""

        from ..pirate_pybind11 import constants, DedispersionPlan

        # EVERY ENTRY POINT IN THIS MODULE GOES THROUGH HERE, so this is the one place the
        # config is checked. const and microseconds.
        #
        # The alpha convention assumes 2^R coarse DM channels per multiplet. That needs no
        # tripwire: DedispersionTree.dm_downsampling is pinned to 2^dd_rank1 by the
        # DedispersionPlan constructor and is not a config field at all, so no config can ask
        # for anything else.
        config.validate()

        self.config = config
        # The "minimal" plan: it allocates nothing and needs no GPU, and it is all the
        # geometry this class reads.
        self.plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
        self.itree0 = int(self.plan.dedispersion_tree_index(0, 0))
        self.tree0 = self.plan.trees[self.itree0]
        fs = self.tree0.frequency_subbands

        self.r, self.R = int(self.tree0.tree_rank), int(fs.pf_rank)
        self.N, self.M, self.P = int(fs.N), int(fs.M), int(self.tree0.nprofiles)
        self.nfreq = int(config.get_total_nfreq())
        self.ndm = 1 << (self.r - self.R)
        self.nalpha = self.ndm * self.M * self.P

        # The sdbits packing has exactly these two headrooms; see _SBITS_WIDTH.
        assert self.N <= _SBITS_WIDTH, (self.N, _SBITS_WIDTH)
        assert self.r <= constants.max_tree_rank, (self.r, constants.max_tree_rank)

        if Lmat is not None:
            Lmat = int(Lmat)
            # Below R is meaningless because beta's definition uses dc = d >>
            # (Lmat-R); above r is impossible because there are only 2^(r-R) coarse DMs to
            # merge. The message names the caller's spelling as well as this class's: nobody
            # outside SdPlan types 'Lmat'.
            if not (self.R <= Lmat <= self.r):
                raise RuntimeError(f"SdPlan: Lmat (the caller's L) = {Lmat} is out of range"
                                   f" [R, r] = [{self.R}, {self.r}] for this config's base"
                                   " tree")

        if (not init_sd_matrices) and ((Lmat is not None) or (epsilon is not None)):
            raise RuntimeError('SdPlan: init_sd_matrices=False leaves nothing for Lmat or'
                               ' epsilon to act on -- Lmat selects the coarse key space of'
                               ' sd_matrices and slices the rows written into them, epsilon'
                               ' is their SVD threshold, and sd_vectors is FULL and'
                               ' untruncated whatever either of them is. Accepting them'
                               ' silently would hand back a fine, untruncated result to a'
                               ' caller who asked for a coarse or truncated one.')

        self.Lmat, self.epsilon = Lmat, epsilon
        self.debug = bool(debug)

        self.freq_variances = None
        if freq_variances is not None:
            self.freq_variances = np.asarray(freq_variances, dtype=np.float64)
            if self.freq_variances.shape != (self.nfreq,):
                raise RuntimeError(f'SdPlan: expected freq_variances of shape'
                                   f' ({self.nfreq},), got'
                                   f' {self.freq_variances.shape}')

        self._subband_geometry()

        self.cmap = np.asarray(config.make_channel_map(), dtype=np.float64)
        self.convolver = PfVarianceConvolver()     # ONE shared instance for the whole run

        self.unstraddled_plan, self.straddled_plan = [], []
        self.footprint = np.zeros((self.nfreq, 2), dtype=np.int64)
        self.sd_matrices, self.sd_vectors = None, {}
        self.stats = {}
        self._n_sliced = 0                         # folded into stats by _tile_pass()

        self._plan_pass()
        self._size_pass(init_sd_matrices, progress)
        self._tile_pass()
        if init_sd_matrices:
            self._factorize(progress)


    def __repr__(self):
        what = ('sd_matrices=None' if (self.sd_matrices is None)
                else f'{len(self.sd_matrices)} matrices')
        return (f'SdPlan(itree0={self.itree0}, r={self.r}, R={self.R}, N={self.N},'
                f' M={self.M}, P={self.P}, nfreq={self.nfreq},'
                f' n_entries={self.stats["n_entries"]}, {what})')


    def _subband_geometry(self):
        """Set the length-N per-subband tables of the algorithm, as array members.

        All in TOPLEVEL TREE-FREQ units: a coarse channel is 2^(r-R) tree-freqs wide, so
        subband n occupies [I_lo[n], I_hi[n]), of width 2^c[n] with c[n] = r-R+l[n] its own
        tree depth.
        """

        fs = self.tree0.frequency_subbands
        r, R = self.r, self.R

        self.lev = np.asarray(fs.n_to_level, dtype=np.int64)
        self.m_to_n = np.asarray(fs.m_to_n, dtype=np.int64)
        self.c = (r - R) + self.lev
        self.mbase = np.asarray(fs.n_to_mbase, dtype=np.int64)

        flo = np.asarray(fs.n_to_flo, dtype=np.int64)
        fhi = np.asarray(fs.n_to_fhi, dtype=np.int64)
        self.I_lo = flo << (r - R)
        self.I_hi = fhi << (r - R)

        # Case 1 (aligned): I_n is a node of the toplevel tree at level c, so ordinary aligned
        # iteration reproduces the subband's merges. Case 2 (half-aligned, l > 0 and odd
        # index): I_n starts at an odd multiple of 2^(c-1) and is NOT a node of the tree. See
        # notes/dedispersion.tex, section "Subbanded dedispersion".
        self.case1 = (flo & ((1 << self.lev) - 1)) == 0

        # Exact: I_hi - I_lo = 2^c, and the only branch that reads I_mid has l >= 1 hence
        # c >= 1, so I_mid = I_lo + 2^(c-1). Note the midpoint is generic -- a case-1
        # subband's top merge joins its two halves at the same point -- but for case 1 the
        # halves are the ALIGNED pair, which SparseTileTriple.iterate() already merges
        # correctly, so there is nothing to detect and I_mid is never consulted there.
        self.I_mid = (self.I_lo + self.I_hi) // 2


    # ---------------- the four passes ----------------

    def intersect(self, j0, j1, n):
        """This channel's footprint [j0, j1) intersected with subband n. Empty iff lo >= hi.

        Shared by the planning pass and the tile pass so the two cannot drift.
        """
        return max(j0, int(self.I_lo[n])), min(j1, int(self.I_hi[n]))


    def predict_dbits_r(self, lo, hi, n):
        """The level-r dbits of the range [lo, hi), for any subband n of its entry.

        _predict_dbits() is called in SUBBAND-LOCAL f-coordinates (f - I_lo[n]), run for the
        subband's own depth c[n], and then shifted into the level-r labelling.

        Local coordinates are the right ones on BOTH branches, because I_lo[n] is a multiple
        of 2^(c-1) in every case (a multiple of 2^c in case 1). Subtracting it preserves the
        block structure at every level up to c-1, and the subband's own top merge -- the
        aligned merge of local blocks 0 and 1 -- is the aligned merge _predict_dbits()
        assumes. In other words THE SUBBAND'S DEDISPERSION TREE IS THE ORDINARY ALIGNED TREE
        IN LOCAL COORDINATES, for case 2 as much as for case 1. That is also why the straddle
        branch can use SparseTile.iterate_singletons(), which reads only the relative order of
        its two arguments and not their absolute f-index.
        """
        cc = int(self.c[n])
        return SparseTile._predict_dbits(cc, lo - int(self.I_lo[n]), hi - lo) << (self.r - cc)


    def _plan_pass(self):
        """Per input channel, which subbands see it, over what range, and with what dbits.

        Two plans rather than one plan with a nullable discriminant:

          unstraddled_plan: list of _UnstraddledEntry     the common path
          straddled_plan:   list of _StraddledEntry       case-2 midpoint straddles

        See those two classes for what each field is for.
        """

        r, R, N = self.r, self.R, self.N
        I_mid, case1, lev = self.I_mid, self.case1, self.lev
        seen_subbands = 0

        for ifreq in range(self.nfreq):
            tri = SparseTileTriple.make_tree_gridding_output(self.cmap, ifreq)
            j0, j1 = int(tri.f0), int(tri.f0 + tri.nf)
            self.footprint[ifreq] = (j0, j1)

            # A LIST OF [lo, hi, sbits], NOT A DICT KEYED BY (lo, hi). It holds at most one
            # entry per unstraddled subband seeing this channel, and measured it is almost
            # always length 1 and never longer than 3 (at chord_sb2_et.yml, N = 25), so a
            # linear scan beats hashing a composite key. Appending also makes the entry order
            # explicit rather than a property of the container: entries come out in
            # ascending-n order, which is the order they reach unstraddled_plan and therefore
            # the row order of every dense_matrix.
            local_unstraddled_plan = []
            u0, s0 = len(self.unstraddled_plan), len(self.straddled_plan)

            for n in range(N):
                lo, hi = self.intersect(j0, j1, n)
                if lo >= hi:
                    continue                       # this subband does not see this channel
                seen_subbands |= (1 << n)
                if (not case1[n]) and (lo < I_mid[n] < hi):
                    dbits = self.predict_dbits_r(lo, hi, n)
                    self.straddled_plan.append(
                        _StraddledEntry(ifreq, n, (dbits << _SBITS_WIDTH) | (1 << n)))
                else:
                    for e in local_unstraddled_plan:
                        if (e.lo == lo) and (e.hi == hi):
                            e.sbits |= (1 << n)
                            break
                    else:
                        local_unstraddled_plan.append(_LocalEntry(lo, hi, 1 << n))

            for e in local_unstraddled_plan:
                lo, hi, sbits = e.lo, e.hi, e.sbits
                n0 = (sbits & -sbits).bit_length() - 1    # any subband of the entry will do
                dbits = self.predict_dbits_r(lo, hi, n0)

                # The rule agrees with the simpler GLOBAL form on this branch: [lo,hi) lies
                # inside a single 2^(c-1)-aligned block, so neither f0's low bits nor the XOR
                # of the two endpoints is changed by the shift of origin. This is the cheapest
                # available check that the entry was classified as unstraddled correctly.
                assert dbits == SparseTile._predict_dbits(r, lo, hi - lo), (ifreq, lo, hi, n0)

                if self.debug:
                    # One shared row is legitimate only because every subband of the entry
                    # predicts the same dbits -- they may differ in l and in I_lo, and they
                    # all agree because they all agree with the global form above.
                    for n in _iter_bits(sbits):
                        assert self.predict_dbits_r(lo, hi, n) == dbits, (ifreq, lo, hi, n, n0)

                self.unstraddled_plan.append(
                    _UnstraddledEntry(ifreq, lo, hi, (dbits << _SBITS_WIDTH) | sbits))

            if self.debug:
                # NO SdMatrix EVER GETS TWO ROWS FROM ONE INPUT CHANNEL, which is what makes
                # freq_indices distinct and the W lift a plain scatter (see the assignment in
                # _emit()). The reason is a property of the plan, checkable here: within one
                # ifreq, distinct entries carry DISJOINT sbits -- each seen subband is
                # assigned to exactly one entry of exactly one plan -- so their full sdbits
                # are distinct, and since _coarsen_sdbits() clears only dbits and preserves
                # sbits, their COARSE keys are distinct too, for EVERY Lmat.
                #
                # Checking it here rather than against a filling SdMatrix makes the statement
                # Lmat-free, cheap (a few entries per channel, not an O(F) scan), and true in
                # the init_sd_matrices=False mode as well -- where a duplicate would silently
                # DOUBLE-COUNT into sd_vectors rather than merely overwrite a row.
                keys = [e.sdbits for e in self.unstraddled_plan[u0:]]
                keys += [e.sdbits for e in self.straddled_plan[s0:]]
                assert len(set(keys)) == len(keys), (ifreq, keys)

        # A subband seeing no channel at all would give identically-zero rows of A: outputs
        # with no variance, whose peak-finding weight 1/sqrt(variance) would be infinite.
        # (The C++ twin asserts the same thing per subband rather than per multiplet; see
        # SdPlan::plan_pass() in src_lib/varmap.cpp.)
        assert seen_subbands == ((1 << N) - 1), \
            f'subband(s) {_iter_bits(((1 << N) - 1) & ~seen_subbands)} see no input channel'

        # Every subband of an entry must have R - l[n] zero low bits in the entry's dbits,
        # since the lift's virtual level-r delay index (d << R) | (e << (R-l)) has none there.
        # The argument that this holds is EXACTLY the straddle discriminant, which is why the
        # assertion cannot fire for any other reason:
        #
        #   Write [lo,hi) for the intersection and use the closed form of _predict_dbits().
        #   The leading run occupies bit positions [r-j1, r-1], so it dips below R-l iff
        #   j1 > c; the isolated bit sits at r-1-h, so it dips iff h >= c. Now j1 <=
        #   bit_length(hi-lo-1) <= c always, since [lo,hi) is contained in I_n and I_n has
        #   width 2^c -- the run never dips. And h is the highest bit at which lo and hi-1
        #   differ. In case 1, I_n is 2^c-aligned, so lo and hi-1 agree above bit c-1 and
        #   h <= c-1. In case 2, I_n spans the two 2^(c-1)-aligned blocks either side of its
        #   midpoint: if [lo,hi) lies in one of them, again h <= c-2; if it STRADDLES, then
        #   lo >> (c-1) and (hi-1) >> (c-1) differ, so h >= c and the assertion fails.
        #
        # So assertion failures and midpoint straddles are the same set. With the straddle
        # branch taken explicitly the assertion now holds everywhere -- trivially so on that
        # branch, where the << (r - c) supplies R - l[n] zero low bits. Keep it: it is the
        # statement that makes the lift's index formula well defined.
        for e in self.unstraddled_plan:
            dbits = e.sdbits >> _SBITS_WIDTH
            for n in _iter_bits(e.sdbits & _SBITS_MASK):
                assert (dbits & ((1 << (R - int(lev[n]))) - 1)) == 0, (dbits, n, int(lev[n]))


    def _count(self, sdbits, sd_capacities):
        """One plan entry's contribution to the two accumulators' sizes.

        'sd_capacities' is None when init_sd_matrices is off; sd_vectors is preallocated
        either way, since it is FULL and untruncated in both modes.
        """

        if sd_capacities is not None:
            # Keying sd_matrices by the COARSE sdbits is where the extra pooling comes from:
            # entries whose full dbits differ only below Lmat now share a matrix. Measured,
            # that is worth 0.2% of Ktot at Lmat = R and 26% at Lmat = R+6 -- small at the
            # interesting end, but free, and it is the natural key.
            key = _coarsen_sdbits(sdbits, self.Lmat)
            sd_capacities[key] = sd_capacities.get(key, 0) + 1

        if sdbits not in self.sd_vectors:
            D_full = 1 << (sdbits >> _SBITS_WIDTH).bit_count()
            self.sd_vectors[sdbits] = np.zeros(D_full * self.P)


    def _size_pass(self, init_sd_matrices, progress):
        """Allocate both accumulators.

        ONE capacity dict, fed by both plans: nothing stops a straddled entry's sdbits from
        coinciding with an unstraddled one's (measured, it never does, but two dicts merged
        with update() would silently drop a group).
        """

        sd_capacities = {} if init_sd_matrices else None       # COARSE sdbits -> row count

        for e in self.unstraddled_plan:
            self._count(e.sdbits, sd_capacities)
        for e in self.straddled_plan:
            # A straddling subband always gets a row to itself, so the two fields of its
            # sdbits are redundant with each other -- and checkable.
            assert (e.sdbits & _SBITS_MASK) == (1 << e.n), (e.sdbits, e.n)
            self._count(e.sdbits, sd_capacities)

        if init_sd_matrices:
            self.sd_matrices = {}
            for (sdbits, capacity) in sd_capacities.items():
                dbits = sdbits >> _SBITS_WIDTH
                self.sd_matrices[sdbits] = SdMatrix(sdbits, capacity,
                                                    1 << dbits.bit_count(), self.P)

            # Coarsening can only merge keys, never split them, so this holds always -- and
            # fails loudly if the two dicts are ever indexed with each other's key. See the
            # class docstring.
            assert len(self.sd_vectors) >= len(self.sd_matrices), \
                (len(self.sd_vectors), len(self.sd_matrices))

        n_entries = len(self.unstraddled_plan) + len(self.straddled_plan)
        self.stats.update(n_entries=n_entries, n_straddled=len(self.straddled_plan),
                          n_groups=len(self.sd_vectors), Lmat=self.Lmat)

        if progress:
            atomic_print(f'  SdPlan: r={self.r} R={self.R} N={self.N} M={self.M} P={self.P}'
                         f' nfreq={self.nfreq}: {n_entries} entries'
                         f' ({len(self.straddled_plan)} straddled) -> {len(self.sd_vectors)}'
                         f' y_true groups, {n_entries/self.nfreq:.2f} rows per input channel')


    def _emit(self, ifreq, tile, klev, sdbits):
        """The level-r normalization, then one term of each accumulator.

        A subband's tile lives at its own level c = r-R+l, but rows from subbands of DIFFERENT
        levels share a matrix, so they must be stored in a COMMON labelling -- and level r is
        it. Lifting a tile from level c to level r is r-c = R-l single-leg dedispersion steps
        (the other half of each merge is absent, since no subband sees a footprint wider than
        itself), and a single-leg step leaves 'data' untouched, shifts dbits left by one, and
        multiplies 'scale' by 1/sqrt(2). Time shifts change, but the variance does not see
        them. So

            dbits(level r) = dbits(level c) << (R-l)
            var  (level r) = var  (level c) *  2^-(R-l)

        The lift undoes the second line per subband, with a factor 2^(R-l[n]). It CANNOT be
        folded into the stored row: two subbands sharing a row have different l.

        THE FOUR STEPS BELOW HAVE AN ORDER THAT MATTERS, and it is the reason this is one
        method with a branch rather than a row generator two consumers each accumulate from.
        sd_vectors must see the FULL, un-sliced, WEIGHTED row; the SdMatrix must see the
        possibly-sliced, UNWEIGHTED one.
        """

        # This is the assert that closes the loop between the planning pass's closed form and
        # the actual iteration, on both plans. It reads the FULL sdbits, as does every other
        # assertion here -- plan entries carry the full mask whatever Lmat is, and the coarse
        # key is derived only where it is needed. Everything downstream -- the sizing, the
        # shared rows, the lift -- is built on that prediction being right.
        assert (tile.dbits << (self.r - klev)) == (sdbits >> _SBITS_WIDTH), \
            (ifreq, klev, tile.dbits, sdbits >> _SBITS_WIDTH)

        # scale**2 because variance is quadratic (this is what PfVariance.add_tile() does);
        # the [0] drops the length-1 nf axis. Omitting scale**2 is silently wrong wherever an
        # edge tile deferred its 1/sqrt(2).
        P = self.P
        var = (tile.scale ** 2) * self.convolver.variance(tile.data, P)[0]    # (D_full, P)
        var *= 2.0 ** (-(self.r - klev))

        # y_true is FINE whatever Lmat is, so its terms accumulate in the FULL dbits basis,
        # under the FULL key, BEFORE the slice below.
        #
        # THE WEIGHT GOES HERE AND NOWHERE ELSE. sd_matrices factorizes A itself, whose W
        # factor is indexed by input channel, so folding v into its rows would corrupt the
        # factorization -- and it would be INVISIBLE under the default, where w is exactly
        # 1.0. Scaling 'var' in place before the slice would hit both, which is the mistake
        # this ordering is written to prevent.
        w = 1.0 if (self.freq_variances is None) else self.freq_variances[ifreq]
        self.sd_vectors[sdbits] += w * var.reshape(-1)

        if self.sd_matrices is None:
            return

        if self.Lmat is not None:
            # COARSE-GRAINING IS A SLICE, NOT A MAX, and this is where that is cashed in.
            #
            # Group beta = (dc, n, p) contains the fine rows whose subband DM index d_m runs
            # over an aligned dyadic block of size 2^(Lmat-R+l): d = dc*2^(Lmat-R) +
            # [0, 2^(Lmat-R)), e = [0, 2^l). With NO DETRENDER the variance is antitone in the
            # bits of d_m, so the max over an aligned dyadic block is attained at its BOTTOM --
            # see notes/variance_map.tex, appendix "Monotonicity of the variance map in the DM
            # bits (no detrender)", eq:dyadic_property, which says in as many words that a map
            # resolving only the top DM bits "can simply be evaluated at the bottom of each
            # dyadic DM block: no maximization over the block is needed, and the resulting
            # bound is tight".
            #
            # THE NO-DETRENDER HYPOTHESIS IS LOAD-BEARING. The same appendix shows the
            # property is false with a GpuDetrenderLps2d in front, so the day someone adds a
            # detrender path is the day this slice silently becomes wrong.
            #
            # In the level-r labelling the block bottom is "all bits below Lmat zero", since
            # d_full = d_m << (R-l) turns d_m's low (Lmat-R+l) bits into d_full's low Lmat.
            # And _remap_d() packs selected bits in order, so those bits occupy the LOWEST
            # n_rm packed positions, contiguously -- hence a reshape and a slice. Taking
            # [:, -1, :] instead of [:, 0, :] would give a min-envelope.
            #
            # The max commutes with the group structure per column: at fixed F every alpha in
            # beta gets its value from ONE plan entry (they share the subband, and each
            # subband is assigned to exactly one entry per channel), so this may be done
            # row-by-row, before any summation over channels and before the SVD.
            n_rm = ((sdbits >> _SBITS_WIDTH) & ((1 << self.Lmat) - 1)).bit_count()
            self._n_sliced += int(n_rm > 0)
            var = var.reshape(-1, 1 << n_rm, P)[:, 0, :]           # (D_coarse, P)

        sdm = self.sd_matrices[_coarsen_sdbits(sdbits, self.Lmat)]     # COARSE key
        assert sdm.F < sdm.capacity, (sdm.F, sdm.capacity)
        sdm.dense_matrix[sdm.F, :] = var.reshape(-1)
        # DISTINCT within a matrix, which is what makes the W lift a plain scatter. That is a
        # property of the plan, and _plan_pass()'s debug branch is where it is checked.
        sdm.freq_indices[sdm.F] = ifreq
        sdm.F += 1


    def _tile_pass(self):
        """Build the tiles and fill the accumulators. Two straight-line loops, one per plan.

        Two calls to make_tree_gridding_output() are in play and they are NOT the same call:
        the planning pass needed the UNCLIPPED footprint once per channel (cached in
        'footprint'), while these need a triple CLIPPED to the entry's own [lo, hi), which
        cannot be hoisted. Its repeated searchsorted over cmap is negligible at these sizes.
        """

        for e in self.unstraddled_plan:
            ifreq = e.ifreq
            tri = SparseTileTriple.make_tree_gridding_output(self.cmap, ifreq, flo=e.lo, fhi=e.hi)
            for _ in range(self.r):
                tri = tri.iterate()
            assert tri.nf == 1 and len(tri.tiles) == 1, (tri.nf, len(tri.tiles))
            self._emit(ifreq, tri.tiles[0], self.r, e.sdbits)

        for e in self.straddled_plan:
            ifreq, n, sdbits = e.ifreq, e.n, e.sdbits
            j0, j1 = int(self.footprint[ifreq, 0]), int(self.footprint[ifreq, 1])
            lo, hi = self.intersect(j0, j1, n)
            cc = int(self.c[n])
            tri = SparseTileTriple.make_tree_gridding_output(self.cmap, ifreq, flo=lo, fhi=hi)
            for _ in range(cc - 1):
                tri = tri.iterate()

            # The subband's top merge combines the level-(cc-1) blocks either side of its
            # midpoint, which is NOT an aligned pair -- aligned pairs are (2F, 2F+1). Ordinary
            # iteration would merge the lower block with its (absent) left neighbour and the
            # upper with its (absent) right one, producing two tiles that never combine the
            # way the dedisperser combines them. Indexing the pair off the midpoint is the
            # same pair as the "2f+1, 2f+2" of notes/dedispersion.tex Case 2, without needing
            # that section's 'f' convention. Both halves are present by the definition of
            # "straddle", which the default allow_none=False makes an implicit assertion.
            ublk = int(self.I_mid[n]) >> (cc - 1)
            lower = tri.get_singleton(ublk - 1)
            upper = tri.get_singleton(ublk)
            self._emit(ifreq, SparseTile.iterate_singletons(lower, upper), cc, sdbits)

        if self.sd_matrices is None:
            return

        # Exact allocation: there is no growth and no reallocation, so 'capacity' is never an
        # upper bound that a row count falls short of.
        for sdm in self.sd_matrices.values():
            assert sdm.F == sdm.capacity, (sdm.sdbits, sdm.F, sdm.capacity)
        self.stats['n_sliced'] = self._n_sliced


    def _factorize(self, progress):
        """Per-group truncated SVD.

        Note that "rows are in channel order" is NOT true: the tile pass runs its two loops in
        sequence, so a matrix fed by both gets its straddled rows after all its unstraddled
        ones. Nothing depends on row order -- the SVD does not, the W lift scatters by
        freq_indices, and y_true sums over rows -- but it is an easy thing to assume.

        NO COLUMN PRECONDITIONER. The superseded slow_avar.TmpVmapExact divided by a per-channel
        scale before its SVD, because it stacked CHANNELS AS COLUMNS of a per-multiplet matrix, where a
        barely-overlapping edge channel contributes an anomalously small column that a
        relative threshold would delete. Here channels are ROWS of a much more finely divided
        set of groups, and it is measured to make no difference. On toy.yml and chime_sb2.yml,
        preconditioning by each row's mean leaves Ktot bit-identical (361 and 836) and moves
        the worst per-row relative reconstruction error from 2.68e-11 to 2.71e-11 and from
        6.36e-14 to 5.67e-14 -- i.e. one gets slightly worse and one slightly better.
        """

        for sdm in self.sd_matrices.values():
            sdm.factorize(self.epsilon)

        Ftot = sum(sdm.F for sdm in self.sd_matrices.values())
        Ktot = sum(sdm.factor_rank for sdm in self.sd_matrices.values())
        eps_max = max(sdm.epsilon for sdm in self.sd_matrices.values())
        nbeta = (((1 << (self.r - self.R)) * self.M * self.P) if (self.Lmat is None)
                 else ((1 << (self.r - self.Lmat)) * self.N * self.P))

        self.stats.update(Ftot=Ftot, Ktot=Ktot, n_matrices=len(self.sd_matrices),
                          nbeta=nbeta, eps_max=eps_max)

        if progress:
            atomic_print(f'  SdPlan: Lmat={self.Lmat}, {len(self.sd_matrices)} SdMatrices,'
                         f' Ftot={Ftot} rows -> Ktot={Ktot}'
                         f' ({Ftot/max(Ktot,1):.1f}x compression), nbeta={nbeta},'
                         f' eps_max={eps_max:.3g}, {self._n_sliced} rows sliced')


    # ---------------- the lift ----------------

    def lift_sd_vectors(self):
        """The FINE (ndm, M, P) vector that sd_vectors' per-group terms add up to.

        With freq_variances None that is y_true, the base tree's untruncated row sums; with
        freq_variances set it is ``A v``. Either way it is UNTRUNCATED -- no SVD is involved --
        and it is FINE whatever Lmat is, which is why it runs over sd_vectors (keyed by the
        FULL sdbits) rather than over sd_matrices.

        An explicit method rather than part of the constructor: a caller who wants only the
        per-group factors would otherwise be handed an O(nalpha) array to discard.
        """

        r, R, ndm, P = self.r, self.R, self.ndm, self.P
        out = np.zeros((ndm, self.M, P))

        # ACCUMULATE, not assign: one alpha receives contributions from many groups. The body
        # is the fine Q lift's index arithmetic, over one vector per group instead of one
        # factor block.
        for (sdbits, yg) in self.sd_vectors.items():
            dbits = sdbits >> _SBITS_WIDTH                          # FULL key
            yg = yg.reshape(1 << dbits.bit_count(), P)
            for n in _iter_bits(sdbits & _SBITS_MASK):
                ll, mb = int(self.lev[n]), int(self.mbase[n])
                dfull = ((np.arange(ndm)[:, None] << R)
                         | (np.arange(1 << ll)[None, :] << (R - ll)))
                idx = SparseTile._remap_d(dfull, (1 << r) - 1, dbits)         # (ndm, 2^ll)
                out[:, mb:mb + (1 << ll), :] += (2.0 ** (R - ll)) * yg[idx]

        return out


    def rows(self, alpha):
        """A set of rows of the base tree's map, prepared for lift().

        'alpha' is an integer array of base-tree row indices in the FINE convention
        ``alpha = (d*M + m)*P + p`` (VarianceMap's module docstring). It is flattened, and
        lift() writes row ``alpha.ravel()[i]`` at output position i. Rows may come in any order
        and may repeat.
        """
        return _SdRows(self, alpha)


    def lift(self, rows, terms, out):
        """Add the lift of per-group arrays to 'out', at the rows of 'rows' (from rows()).

        Group g stores one row per input channel F in its channel list, indexed by (delay,
        profile) in the group's own delay basis and in the level-r normalization (see
        _emit()). The base tree's map is assembled from these rows by the LIFT, which takes an
        array X indexed like one stored row to the vector over rows alpha = (d, m, p) of the map:

            lift_g(X)[alpha] = 2^(R - l[n]) * X[delay_g(d, m), p]   if n = m_to_n[m] is a
                                                                     subband of the group,
                             = 0                                     otherwise,

        where delay_g(d, m) is the group's delay index of multiplet m at coarse DM d. The
        lift is linear, and a column of the map is the lift of one stored row: every (input
        channel, subband) pair belongs to exactly one group, so for each channel F and row
        alpha exactly one group contributes.

        'terms' is an iterable of ``(sdbits, X, cols)``: a group key, an array of shape
        ``(D*P, k)`` (or ``(D*P,)`` for k = 1) in that group's (delay, profile) indexing, and
        the k columns of 'out' to add the result to, as a slice or an int array of distinct
        columns. 'out' has one row per row of 'rows'.
        """

        full = (1 << self.r) - 1
        for (sdbits, X, cols) in terms:
            dbits = sdbits >> _SBITS_WIDTH
            X = np.asarray(X).reshape(1 << dbits.bit_count(), self.P, -1)
            for n in _iter_bits(sdbits & _SBITS_MASK):
                pos, du, inv, p = rows.by_subband[n]
                if pos.size == 0:
                    continue
                # The virtual level-r delay index of each row, remapped into the group's
                # basis -- the same index arithmetic as lift_sd_vectors().
                idx = SparseTile._remap_d(du, full, dbits)[inv]
                val = (2.0 ** (self.R - int(self.lev[n]))) * X[idx, p]       # (len(pos), k)
                if isinstance(cols, slice):
                    out[pos, cols] += val
                else:
                    out[pos[:, None], np.asarray(cols)[None, :]] += val


class _SdRows:
    """Rows of the base tree's map, sorted by subband for SdPlan.lift(). See SdPlan.rows().

    by_subband[n] is ``(pos, du, inv, p)``: the output positions of the rows in subband n,
    their distinct virtual level-r delay indices 'du' (the lift remaps each of these once
    per group, rather than once per profile), 'inv' with ``du[inv]`` the delay index of each
    row, and each row's profile.
    """

    def __init__(self, sdp, alpha):
        alpha = np.asarray(alpha, dtype=np.int64).reshape(-1)
        if alpha.size and ((alpha.min() < 0) or (alpha.max() >= sdp.nalpha)):
            raise RuntimeError(f'SdPlan.rows(): row index out of range [0, {sdp.nalpha})')

        M, P, R = sdp.M, sdp.P, sdp.R
        self.size = int(alpha.size)
        p = alpha % P
        m = (alpha // P) % M
        d = alpha // (M * P)
        n = sdp.m_to_n[m]

        order = np.argsort(n, kind='stable')
        bounds = np.searchsorted(n[order], np.arange(sdp.N + 1))
        self.by_subband = []
        for nn in range(sdp.N):
            pos = order[bounds[nn]:bounds[nn + 1]]
            ll, mb = int(sdp.lev[nn]), int(sdp.mbase[nn])
            # Same virtual delay index as lift_sd_vectors(): (d << R) | (e << (R-l)), with
            # e = m - mbase[n] the multiplet's fine DM within its subband.
            dfull = (d[pos] << R) | ((m[pos] - mb) << (R - ll))
            du, inv = np.unique(dfull, return_inverse=True)
            self.by_subband.append((pos, du, inv.reshape(-1), p[pos]))
