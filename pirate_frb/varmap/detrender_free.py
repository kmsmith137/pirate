"""The analytic variance map of a DedispersionConfig's base tree, with no detrender.

The base tree is the one with (primary_tree_index, early_trigger_level) == (0, 0). With no
detrender every other tree's map is a subset of the base tree's ROWS 
(notes/tex_sections/variance_map_tree_restrictions.tex), so the base
tree's map determines them all; VarianceMap (VarianceMap.py) does that bookkeeping. This file
computes the base tree's map -- no dedisperser run and no GPU -- in the form class SdPlan
stores it.

The algorithm, in outline:

  1. Per input channel, work out which frequency subbands see it, and over what tree-freq
     range. Group those (channel, subband-set) entries by a key 'sdbits' which packs the
     delay-bit mask and the subband set, so that ONE tile computation and ONE convolution
     serve every subband seeing the same range. Measured, that is 2.6x to 5.7x fewer
     convolutions than one tile per (channel, subband) pair.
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
# still fit a uint64 in a future C++ port: N <= 42 subbands 
# (notes/tex_sections/dedispersion_theory.tex, section "Subbanded dedispersion", at R <= constants::max_peak_finding_rank == 4) and r <= 16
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


####################################   class SdGroup   ####################################


@dataclasses.dataclass(slots=True)
class SdGroup:
    """Every (input channel, subband set) entry sharing one 'sdbits': one block of the map.

    Members
    -------
      sdbits        (dbits << 42) | sbits, the group key. sbits has bit n set iff subband n is
                    served by this group. dbits is the delay-bit mask, IN THE LEVEL-r
                    LABELLING (see SdPlan._emit()). A python int, not a numpy integer: numpy's
                    fixed-width types would only add overflow warnings at these widths.
      freq_indices  (n,) int64: the input channel of each row. DISTINCT within a group, which
                    is what makes scattering a group's rows to channels a plain assignment.
      rows          (n, D*P) float64: row j holds input channel freq_indices[j]'s variances,
                    indexed by (delay, profile), with D = 2^popcount(dbits). D is NOT the
                    coarse-DM count 2^(r-R).

    Rows are not in channel order: the tile pass runs its two loops in sequence, so a group
    fed by both gets its straddled rows after all its unstraddled ones. Nothing depends on
    row order, but it is an easy thing to assume.
    """
    sdbits: int
    freq_indices: np.ndarray
    rows: np.ndarray


####################################   the algorithm   ####################################


class SdPlan:
    """The base tree's map of 'config', stored as per-group rows, and the lift to its rows.

    The constructor runs three passes -- planning, sizing, tiles -- and leaves 'groups': one
    SdGroup per distinct sdbits key, holding one row of variances per (input channel, subband
    set) entry. Together they ARE the base tree's map A_0, exactly: lift() turns any array
    indexed like a stored row into a vector over rows of A_0, and a column of A_0 is the lift
    of one stored row. The constructor does no lifting, so that a caller can lift to just the
    rows it needs; rows() prepares them.

    Parameters
    ----------
    debug : bool
        Turn on the O(subbands) planning-pass cross-checks: that every subband of an entry
        predicts the same dbits, and that no input channel contributes two entries with the
        same key. Both are statements the row storage depends on, and both are too expensive
        to leave on at production scale. The C++ port (src_lib/varmap.cpp) makes the same
        plan, so the checks cover it too.

    Members
    -------
      config, plan, itree0, tree0:
          which tree this is a plan for, and the minimal DedispersionPlan it comes from.
          NOTE itree0 IS NOT ALWAYS ZERO: early_trigger_level DESCENDS within a primary-tree
          family, so the e = 0 tree is the LAST of its family. It is 0 for every shipped
          config -- which is exactly what would make an assertion to that effect a trap -- and
          1 for _make_test_config(7, [2,2,1], num_early_triggers=1).

      r, R, N, M, P, nfreq, ndm, nalpha:
          the base tree's geometry, with ndm = 2^(r-R) and nalpha = ndm*M*P.

      lev, c, I_lo, I_hi, I_mid, case1, mbase:
          the length-N per-subband tables; see _subband_geometry().

      m_to_n:
          the (M,) subband of each multiplet.

      cmap, convolver, footprint:
          the (nfreq+1,) input-channel edges in tree-freq units, one shared
          PfVarianceConvolver for the whole run, and each channel's UNCLIPPED [f0, f1) as
          (nfreq, 2) int64. See _tile_pass() for why the footprint is worth caching.

      unstraddled_plan, straddled_plan:
          the two plans, as lists of _UnstraddledEntry / _StraddledEntry; see _plan_pass().

      groups:
          list of SdGroup, in the order their keys first appear in the plans.

      stats:
          dict of counts (n_entries, n_straddled, n_groups), for reports and for
          'pirate_frb dev coverage'.
    """

    def __init__(self, config, *, progress=False, debug=False):
        """Calls config.validate(), so an invalid config raises here rather than deeper in."""

        from ..pirate_pybind11 import constants, DedispersionPlan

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

        self.debug = bool(debug)
        self._subband_geometry()

        self.cmap = np.asarray(config.make_channel_map(), dtype=np.float64)
        self.convolver = PfVarianceConvolver()     # ONE shared instance for the whole run

        self.unstraddled_plan, self.straddled_plan = [], []
        self.footprint = np.zeros((self.nfreq, 2), dtype=np.int64)
        self.groups = []
        self.stats = {}

        self._plan_pass()
        self._size_pass(progress)
        self._tile_pass()


    def __repr__(self):
        return (f'SdPlan(itree0={self.itree0}, r={self.r}, R={self.R}, N={self.N},'
                f' M={self.M}, P={self.P}, nfreq={self.nfreq},'
                f' n_entries={self.stats["n_entries"]}, n_groups={len(self.groups)})')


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
        # notes/tex_sections/dedispersion_theory.tex, section "Subbanded dedispersion".
        self.case1 = (flo & ((1 << self.lev) - 1)) == 0

        # Exact: I_hi - I_lo = 2^c, and the only branch that reads I_mid has l >= 1 hence
        # c >= 1, so I_mid = I_lo + 2^(c-1). Note the midpoint is generic -- a case-1
        # subband's top merge joins its two halves at the same point -- but for case 1 the
        # halves are the ALIGNED pair, which SparseTileTriple.iterate() already merges
        # correctly, so there is nothing to detect and I_mid is never consulted there.
        self.I_mid = (self.I_lo + self.I_hi) // 2


    # ---------------- the three passes ----------------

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
                # NO GROUP EVER GETS TWO ROWS FROM ONE INPUT CHANNEL, which is what makes
                # freq_indices distinct and scattering rows to channels a plain assignment
                # (see _emit()). The reason is a property of the plan, checkable here: within
                # one ifreq, distinct entries carry DISJOINT sbits -- each seen subband is
                # assigned to exactly one entry of exactly one plan -- so their sdbits are
                # distinct. Checking it here rather than against the filled groups makes it
                # cheap: a few entries per channel, not an O(rows) scan.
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


    def _size_pass(self, progress):
        """Allocate one SdGroup per distinct sdbits key, with its exact row count.

        ONE count dict, fed by both plans: nothing stops a straddled entry's sdbits from
        coinciding with an unstraddled one's (measured, it never does, but two dicts merged
        with update() would silently drop a group).
        """

        counts = {}
        for e in self.unstraddled_plan:
            counts[e.sdbits] = counts.get(e.sdbits, 0) + 1
        for e in self.straddled_plan:
            # A straddling subband always gets a row to itself, so the two fields of its
            # sdbits are redundant with each other -- and checkable.
            assert (e.sdbits & _SBITS_MASK) == (1 << e.n), (e.sdbits, e.n)
            counts[e.sdbits] = counts.get(e.sdbits, 0) + 1

        self._group_index = {}
        for (sdbits, n) in counts.items():
            D = 1 << (sdbits >> _SBITS_WIDTH).bit_count()
            self._group_index[sdbits] = len(self.groups)
            self.groups.append(SdGroup(sdbits, np.zeros(n, dtype=np.int64),
                                       np.zeros((n, D * self.P), dtype=np.float64)))
        self._nfilled = [0] * len(self.groups)

        n_entries = len(self.unstraddled_plan) + len(self.straddled_plan)
        self.stats.update(n_entries=n_entries, n_straddled=len(self.straddled_plan),
                          n_groups=len(self.groups))

        if progress:
            nbytes = sum(g.rows.nbytes for g in self.groups)
            atomic_print(f'  SdPlan: r={self.r} R={self.R} N={self.N} M={self.M} P={self.P}'
                         f' nfreq={self.nfreq}: {n_entries} entries'
                         f' ({len(self.straddled_plan)} straddled) in {len(self.groups)}'
                         f' groups, {n_entries/self.nfreq:.2f} rows per input channel,'
                         f' {nbytes / 2**20:.1f} MiB of rows')


    def _emit(self, ifreq, tile, klev, sdbits):
        """The level-r normalization, then one row of the entry's group.

        A subband's tile lives at its own level c = r-R+l, but rows from subbands of DIFFERENT
        levels share a group, so they must be stored in a COMMON labelling -- and level r is
        it. Lifting a tile from level c to level r is r-c = R-l single-leg dedispersion steps
        (the other half of each merge is absent, since no subband sees a footprint wider than
        itself), and a single-leg step leaves 'data' untouched, shifts dbits left by one, and
        multiplies 'scale' by 1/sqrt(2). Time shifts change, but the variance does not see
        them. So

            dbits(level r) = dbits(level c) << (R-l)
            var  (level r) = var  (level c) *  2^-(R-l)

        lift() undoes the second line per subband, with a factor 2^(R-l[n]). It CANNOT be
        folded into the stored row: two subbands sharing a row have different l.
        """

        # This is the assert that closes the loop between the planning pass's closed form and
        # the actual iteration, on both plans. Everything downstream -- the sizing, the shared
        # rows, the lift -- is built on that prediction being right.
        assert (tile.dbits << (self.r - klev)) == (sdbits >> _SBITS_WIDTH), \
            (ifreq, klev, tile.dbits, sdbits >> _SBITS_WIDTH)

        # scale**2 because variance is quadratic; the [0] drops the length-1 nf axis. Omitting
        # scale**2 is silently wrong wherever an edge tile deferred its 1/sqrt(2).
        var = (tile.scale ** 2) * self.convolver.variance(tile.data, self.P)[0]    # (D, P)
        var *= 2.0 ** (-(self.r - klev))

        g = self._group_index[sdbits]
        grp, j = self.groups[g], self._nfilled[g]
        assert j < grp.rows.shape[0], (j, grp.rows.shape)
        grp.rows[j, :] = var.reshape(-1)
        # DISTINCT within a group, which is what makes scattering a group's rows to channels a
        # plain assignment. That is a property of the plan, and _plan_pass()'s debug branch is
        # where it is checked.
        grp.freq_indices[j] = ifreq
        self._nfilled[g] = j + 1


    def _tile_pass(self):
        """Build the tiles and fill the groups' rows. Two straight-line loops, one per plan.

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
            # same pair as the "2f+1, 2f+2" of Case 2 in
            # notes/tex_sections/dedispersion_theory.tex, without needing that section's 'f' convention. Both halves are present by the definition of
            # "straddle", which the default allow_none=False makes an implicit assertion.
            ublk = int(self.I_mid[n]) >> (cc - 1)
            lower = tri.get_singleton(ublk - 1)
            upper = tri.get_singleton(ublk)
            self._emit(ifreq, SparseTile.iterate_singletons(lower, upper), cc, sdbits)

        # Exact allocation: there is no growth and no reallocation, so a group's row count is
        # never an upper bound that the rows filled fall short of.
        for (g, grp) in enumerate(self.groups):
            assert self._nfilled[g] == grp.rows.shape[0], (grp.sdbits, self._nfilled[g])
        del self._nfilled

        # The groups are the map itself (VarianceMap holds them), so they are read-only from
        # here on.
        for grp in self.groups:
            grp.rows.flags.writeable = False
            grp.freq_indices.flags.writeable = False


    # ---------------- the lift ----------------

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
                # The virtual level-r delay index of each row (see _SdRows), remapped into
                # the group's delay basis, and the factor 2^(R-l) that undoes the level-r
                # normalization of _emit(). Sanity: at l == R (a full-band subband) the factor
                # is 1 and (d << R) | e is the honest r-bit index; at l == 0 it is 2^R,
                # matching the fact that a level-0 subband sums 2^(r-R) tree-freqs with
                # normalization 2^-((r-R)/2) while the level-r tile carries 2^-(r/2).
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
            # The virtual level-r delay index of multiplet m = mbase[n] + e at coarse DM d:
            # (d << R) | (e << (R-l)), with e the multiplet's fine DM within its subband. Its
            # low R-l bits are zero, which is why _plan_pass() requires a group's dbits to have
            # none there.
            dfull = (d[pos] << R) | ((m[pos] - mb) << (R - ll))
            du, inv = np.unique(dfull, return_inverse=True)
            arrs = (pos, du, inv.reshape(-1), p[pos])
            for a in arrs:
                a.flags.writeable = False
            self.by_subband.append(arrs)
