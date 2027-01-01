"""Unit tests for pirate_frb.varmap.

TWO HALVES OF ONE JOB, both run by 'python -m pirate_frb test --varmap':

  - IS THE VARIANCE-MAP CODE RIGHT? Everything checkable WITHOUT running a dedisperser: the
    index arithmetic, VarianceMap's row tables, access paths and factorization, the
    primitives (SparseTile, PfVarianceConvolver) and their C++ ports, and the C++
    compute_detrender_free_{varfine,varcoarse} against VarianceMap.apply(). Also the variances
    with a detrender in front of the dedisperser: the exact ones against explicit matrices, and
    the approximate map against the exact ones.
  - IS THE ANALYTIC MAP TRUE? Push a one-hot through the REAL dedisperser once per input
    channel, measure the variance that comes out, and compare. This is the brute-force
    sweep group, and it is why the flag needs a DedispersionPlan and a GPU. It is the ONLY
    numerical oracle for the analytic map and for the C++ compute_detrender_free_varfine();
    test_varmap_vs_sweep() is where both comparisons live, and the other sweep tests check
    the sweep itself.

Those two fail independently and are debugged differently, so the distinction is worth
keeping in mind -- but a single flag is the right granularity for a command line. The sweep
group is not separately dispatchable: call run_once(), run_all(), or an individual test
directly from python while bisecting.

ONE ENTRY POINT, THREE CADENCES. run_tests(iteration) is what '--varmap' calls, and it owns
every cadence decision. The parts are named for WHEN they run, not for what they cover:

  - run_once() runs once per invocation, for two distinct reasons -- an exhausted parameter
    space (item 11), or too expensive to repeat. See its docstring; the reasons matter.
  - run_all() runs on EVERY '-n' iteration.
  - EVERY TENTH ITERATION: test_sweep_gpu_vs_cpu_random(), the only check on the GPU sweep
    driver and the most expensive test here, and test_sweep_column_norms_random(), which
    costs more than a whole sweep per channel.

EVERY TEST OUTSIDE run_once() DRAWS ITS OWN GEOMETRY, from DedispersionConfig::make_random()
via _random_config(). Nothing here pins a config or an RNG seed, so a long run explores
rather than repeating, and the run's printed seed replays it.

Note there is deliberately NO test of the per-tree geometry itself. It comes verbatim from
the C++ DedispersionPlan constructor, so any such test would compare the C++ to itself. The
plan constructor and its yaml round-trip are tested in
pirate_frb/tests/test_decode_argmax.py.

TWO BARS THAT ANY NEW TEST HERE SHOULD INHERIT, both of which cost something to learn.

  - A UNIFORM SCALING IS WORTHLESS AS A CHECK ON THE INDEX CONVENTION. Scaling A by c scales
    every row by c under ANY permutation of the rows, so a test built on one passes with the
    index map completely broken. A geometry spot-check has to be ROW-DEPENDENT.
  - COMPARE ELEMENTWISE, NOT IN AGGREGATE, and prefer an EXACT bar to a tolerance wherever one
    is available. Max is exact, so anything built on the coarse-graining reduction can be
    required to agree to the last bit; a norm would hide a permutation. Where a tolerance is
    needed, derive it from the computation's own parameters rather than setting it by hand.
"""


import numpy as np

from .VarianceMap import VarianceMap, coarse_grain_vector
from ..utils import atomic_print


####################################   helpers   ####################################


def _plan(config):
    """The "minimal" DedispersionPlan of 'config': it allocates nothing and needs no GPU."""
    from ..pirate_pybind11 import DedispersionPlan
    return DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)


def _tree(config, itree):
    """One tree of 'config'.

    Tests are the one place a throwaway tree copy is the right tool -- library code should
    hold the plan and index plan.trees.
    """
    return _plan(config).trees[int(itree)]


def _itree(config, primary_tree_index, early_trigger_level=0):
    """The 'itree' of one tree of 'config', named by (primary_tree_index, early_trigger_level).

    Same throwaway-plan convention as _tree() above: library code should hold the plan and
    call DedispersionPlan.dedispersion_tree_index() on it.
    """
    return int(_plan(config).dedispersion_tree_index(primary_tree_index,
                                                        early_trigger_level))


def _ntrees(config):
    """The number of dedispersion trees of 'config' (= plan.ntrees). See _tree() above."""
    return int(_plan(config).ntrees)


def _restriction_pairs(config):
    """Every (parent, child) pair of 'config', with the child's multiplet map into the parent.

    Returns a list of (gamma, e, iparent, ichild, m_map), one entry per early-trigger tree,
    where m_map[mc] is the parent multiplet that child multiplet mc restricts to. The list is
    empty when no primary tree has an early trigger.

    THE ROW MAP IS REBUILT HERE from toplevel band ranges, not taken from a production index
    mapping, and that is what makes its two callers tests of Proposition 1 (see
    notes/tex_sections/variance_map_tree_restrictions.tex) rather than tests of the plumbing.
    A map that is not the contiguous prefix 0, 1, ... is where a wrong row map would show up at all, so a caller
    that cares reports how many of its pairs have one.
    """

    plan = _plan(config)
    trees = plan.trees           # a new list per access; take it once
    out = []

    for gamma in range(int(config.num_primary_trees)):
        iparent = int(plan.dedispersion_tree_index(gamma, 0))
        parent = trees[iparent]
        fsp = parent.frequency_subbands
        pband = {(parent.n_to_toplevel_flo(n), parent.n_to_toplevel_fhi(n)): n
                 for n in range(int(fsp.N))}

        for e in range(1, int(config.primary_trees[gamma].num_early_triggers) + 1):
            ichild = int(plan.dedispersion_tree_index(gamma, e))
            child = trees[ichild]
            fsc = child.frequency_subbands

            m_map = []
            for mc in range(int(fsc.M)):
                nc = int(fsc.m_to_n[mc])
                n_p = pband[(child.n_to_toplevel_flo(nc), child.n_to_toplevel_fhi(nc))]
                m_map.append(int(fsp.n_to_mbase[n_p]) + int(fsc.m_to_d[mc]))

            out.append((gamma, e, iparent, ichild, m_map))

    return out


def _rng(seed=None):
    """A fresh numpy Generator for one test, seeded from the master --seed.

    NEVER draw from numpy's zero-argument default_rng() in this file. It seeds itself from OS
    ENTROPY, which puts the draw outside __main__.seed_rngs(): a failing draw then cannot be
    replayed from the printed seed, which is the property this file's docstring claims. The
    C++ side is covered either way -- DedispersionConfig::make_random() draws through the
    seeded ksgpu::default_rng() -- so what an unseeded call loses is everything numpy draws,
    INCLUDING _random_config()'s gpu_valid coin flip.

    Seeded from numpy's global RandomState, which seed_rngs() pins, so successive calls still
    differ (a long run explores) while the whole sequence replays from one integer.

    An explicit 'seed' is passed straight through, for the helpers that pin one. Take the
    seed argument through here rather than calling default_rng(seed) directly: seed=None is
    the DEFAULT for those helpers, and default_rng(None) is the unseeded case again -- so a
    helper that forwards its seed straight to numpy silently leaves the master seed whenever
    its caller omits one.
    """

    if seed is not None:
        return np.random.default_rng(seed)
    return np.random.default_rng(np.random.randint(0, 1 << 32))


def _random_config(rng=None, **kwargs):
    """A random DedispersionConfig for the tests here.

    DedispersionConfig::make_random(), with this file's standard draw settings filled in.

    NOT A FILTER, and deliberately so. It applies no rejection sampling and enforces no
    structural property -- it forwards to make_random() and returns whatever comes back. If a
    test needs a structure the draw does not always supply (an early trigger, a
    non-contiguous multiplet map, more than one primary tree), the fix is in the TEST -- guard
    the assertion and report the count -- not here. 'pirate_frb dev coverage' is where those rates
    are tracked. Adding constraint keywords to this function would put the filtering back and
    is the thing to resist.

    Two defaults are worth their justification:

      max_toplevel_rank=7 is the cost knob, and it is the only one needed. Measured over 400
      draws per setting, the implied dense (nalpha, nfreq) map is p90 1.2 MiB / max 3.3 MiB at
      6, p90 13.9 / max 71.3 at 7, and p90 305 / max 1074 at 9. Rank 6 is cheaper but starves
      the properties the tests care about: early triggers drop from 30% to 13% and a
      non-contiguous multiplet map from 5.7% to 2%, because a small toplevel rank leaves no
      room for toplevel_tree_rank - net.

      gpu_valid is DRAWN, not fixed, because the two settings reach disjoint corners. R == 0
      occurs only at True; subband_counts[0] == 0 and R == 3 only at False; and False reaches
      122 distinct subband vectors against a handful, since the True path can only draw
      vectors the cdd2 registry stocks.
    """

    rng = _rng() if (rng is None) else rng
    from ..pirate_pybind11 import DedispersionConfig

    kwargs.setdefault('max_toplevel_rank', 7)
    kwargs.setdefault('max_early_triggers', 2)
    gv = kwargs.pop('gpu_valid', None)
    min_nalpha = kwargs.pop('min_nalpha', 32)

    # A SIZE FLOOR, NOT A STRUCTURE FILTER, and the distinction matters. make_random() draws
    # toplevel_tree_rank down to 2, which gives maps with one or two rows -- and a test cannot
    # say anything about a one-row map: an SVD has one mode, a 'group sizes differ' check has
    # one group, and 'all outputs have no variance' becomes the normal case rather than the
    # corner. So redraw until there is enough content to measure, exactly as item 4 bounds a
    # draw by a proxy for what it costs, run the other way.
    #
    # This does NOT filter on structure. Whether the draw has early triggers, more than one
    # primary tree, or a non-contiguous multiplet map is left entirely to chance, and the
    # tests report those rather than demanding them.
    for _ in range(200):
        config = DedispersionConfig.make_random(
            gpu_valid=(bool(rng.integers(2)) if (gv is None) else gv), **kwargs)
        if _nalpha_of(config, 0) >= min_nalpha:
            return config
    return config


def _make_test_config(toplevel_tree_rank, subband_counts, num_primary_trees=1,
                      num_early_triggers=0, max_width=4, nfreq=None):
    """A small DedispersionConfig.

    Every tree gets 2^R coarse DM channels per multiplet (DedispersionTree.dm_downsampling,
    not a config field), which is what the variance map's index convention assumes.
    """

    from ..pirate_pybind11 import DedispersionConfig, PrimaryTree

    nfreq = nfreq if (nfreq is not None) else (1 << toplevel_tree_rank)
    nt_in = max(1 << (toplevel_tree_rank - 1), 32 << (num_primary_trees - 1))
    min_tree_rank = toplevel_tree_rank - num_early_triggers - (1 if num_primary_trees > 1 else 0)

    config = DedispersionConfig()
    config.zone_nfreq = config.zone_nfreq_coarse = [nfreq]
    config.zone_freq_edges = [400.0, 800.0]
    config.time_sample_ms = 1.0
    config.dtype = np.float32
    config.toplevel_tree_rank = toplevel_tree_rank
    config.time_samples_per_chunk = nt_in
    config.frequency_subband_counts = subband_counts
    config.primary_trees = [
        PrimaryTree(num_early_triggers, max_width,
                    1 << min_tree_rank, nt_in >> ipri)
        for ipri in range(num_primary_trees)
    ]
    config.beams_per_gpu = 1
    config.beams_per_batch = 1
    config.num_active_batches = 1
    config.validate()
    return config


def _obvious_labels(tree, L):
    """The alpha -> beta map of a DedispersionTree, computed the long way round.

    Goes through the FULL-RESOLUTION DM of each output rather than through the index
    arithmetic the code under test uses, and derives each multiplet's subband and fine DM
    from the tree's subband counts rather than from the C++ FrequencySubbands tables.

    A row's physical DM is a function of BOTH the coarse DM index d and the multiplet m,

        dm_full = d * 2^R + fine_dm(m) * 2^(R - level(subband(m)))

    and the notes' coarse-graining groups a contiguous range of dm_full. That is a genuinely
    different route to the same answer -- it mixes d and m, where the code under test shifts
    d alone -- so an off-by-one in the multiplet decomposition shows up here and nowhere else.
    """

    fs = tree.frequency_subbands
    M, N, P, R = int(fs.M), int(fs.N), int(tree.nprofiles), int(fs.pf_rank)
    nalpha = (1 << (int(tree.tree_rank) - R)) * M * P

    # m -> (subband, fine DM), derived independently of the C++ FrequencySubbands.
    m_to_n, m_to_d, n_level = [], [], []
    for level, count in enumerate(fs.subband_counts):
        for _ in range(int(count)):
            n = len(n_level)
            for d in range(1 << level):
                m_to_n.append(n)
                m_to_d.append(d)
            n_level.append(level)
    m_to_n = np.array(m_to_n, dtype=np.int64)
    m_to_d = np.array(m_to_d, dtype=np.int64)
    n_level = np.array(n_level, dtype=np.int64)

    alpha = np.arange(nalpha, dtype=np.int64)
    p = alpha % P
    mi = (alpha // P) % M
    d = alpha // (P * M)
    n = m_to_n[mi]
    dm_full = (d << R) + (m_to_d[mi] << (R - n_level[n]))

    return (dm_full >> L, n, p)


def _obvious_beta(tree, L):
    """The composite label beta, from _obvious_labels().

    Tests that need a label array use THIS rather than the code under test, so that they
    stay end-to-end checks: taking the labels from the code under test would make a
    transposed or shifted beta self-consistent, and invisible.
    """
    dm_key, n, p = _obvious_labels(tree, L)
    return ((dm_key * int(tree.frequency_subbands.N) + n) * int(tree.nprofiles) + p)


def _nalpha_of(config, itree):
    """nalpha for one tree, without building a map.

    Used where a caller has to size 'nzero' against the drawn geometry.
    """

    tree = _tree(config, itree)
    fs = tree.frequency_subbands
    return (1 << (int(tree.tree_rank) - int(fs.pf_rank))) * int(fs.M) * int(tree.nprofiles)


####################################   tests   ####################################


def test_index_arithmetic():
    """coarse_grain_vector(), against a label array built the long way. No GPU.

    coarse_grain_vector() is a reshape and two reductions that rely on the index convention's
    two fixed shapes. _obvious_beta() instead derives each row's group from its
    FULL-RESOLUTION DM, and each multiplet's subband from the tree's subband counts rather
    than from the C++ FrequencySubbands, so it is a genuinely independent oracle -- and the
    tripwire on the multiplet ordering convention, which lives in C++. EXACT equality is the
    right bar: max is exact, so the reduction order cannot matter.

    Every tree of a drawn config, at every legal rank R <= L <= r rather than only the
    weights array's, since varmap bf and VarianceMap's tests both lean on this function.
    """

    rng = _rng()
    config = _random_config(rng)
    trees = _plan(config).trees
    ncase = 0

    for (itree, tree) in enumerate(trees):
        fs = tree.frequency_subbands
        R, r = int(fs.pf_rank), int(tree.tree_rank)
        N, P = int(fs.N), int(tree.nprofiles)
        nalpha = (1 << (r - R)) * int(fs.M) * P

        for L in range(R, r + 1):
            beta = _obvious_beta(tree, L)
            nbeta = (1 << (r - L)) * N * P
            assert beta.shape == (nalpha,), (itree, L, beta.shape)
            assert np.all(np.bincount(beta, minlength=nbeta) > 0), (itree, L)   # all occupied
            assert beta.max() == nbeta - 1, (itree, L)

            y = rng.uniform(0.5, 1.5, size=nalpha)
            want = np.full(nbeta, -np.inf)
            np.maximum.at(want, beta, y)
            assert np.array_equal(coarse_grain_vector(tree, y, L), want), (itree, L)
            ncase += 1

    atomic_print(f'    test_index_arithmetic(r={int(config.toplevel_tree_rank)},'
                 f' subbands={[int(x) for x in config.frequency_subband_counts]}):'
                 f' coarse_grain_vector exact on {ncase} (tree, L) pairs')


def _shrink_nfreq(config, rng):
    """Divide every zone's channel count by a drawn power of two (1 to 16), in place.

    make_random() draws each zone with 2^r/4 to 2^r channels, which makes the number of input
    channels large next to the rank of the variance map. VarianceMap.factorize() has a
    branch-free but shape-sensitive case when it is the other way round (nfreq < K0, see its
    stage 3), which an unshrunk draw reaches about 5% of the time and a shrunk one about 40%.
    Only the channel counts change. (zone_nfreq_coarse, which must divide zone_nfreq and is irrelevant here, is set equal to it.)
    """
    k = int(rng.integers(1, 5))
    config.zone_nfreq = [max(1, int(z) >> k) for z in config.zone_nfreq]
    config.zone_nfreq_coarse = config.zone_nfreq
    config.validate()


def _group_bounds(vm, rtol):
    """(K0, G1) for VarianceMap.factorize()'s error bar; see test_variance_map().

    K0 is the stacked rank after stage 1. G1 is the largest ``2^(R - l) * ||rows_g||_2``
    over groups g and their subbands' levels l: the spectral norm of a group's lifted block,
    which bounds what stage 1 can drop from it. Reads private state: the bar is a statement
    about the algorithm's stages, which the public interface hides.
    """
    from .detrender_free import _iter_bits, _SBITS_MASK
    sd = vm._sd
    fac = [max(2.0 ** (sd.R - int(sd.lev[n])) for n in _iter_bits(grp.sdbits & _SBITS_MASK))
           for grp in vm._groups]
    blocks = vm._factor_groups(rtol)
    K0 = sum(b[1].shape[1] for b in blocks)
    G1 = max(fac[g] * float(np.linalg.norm(vm._groups[g].rows, 2)) for (g, _, _) in blocks)
    return K0, G1


def test_variance_map(verbose=True):
    """The VarianceMap class, on a drawn config: row tables, access paths, factorize(). No GPU.

    Ground truth for the map itself is test_varmap_vs_sweep(), which compares the fine dense()
    with the brute-force sweep. This test checks everything that comparison takes for granted.

    COARSE ROWS ARE THE MAX OVER EACH WEIGHTS-ARRAY ELEMENT, per input channel and EXACTLY:
    every column of the coarse map's dense() must equal coarse_grain_vector() of the same
    column of the fine map's, at the tree's own L = log2(wt_dm_downsampling). The coarse map
    selects each element's first row rather than taking a max, so this is the per-channel test
    of the no-detrender monotonicity theorem 
    (notes/tex_sections/variance_map_monotonicity.tex) at whatever L each drawn config has. coarse_grain_vector() itself
    is checked against an independent label oracle in test_index_arithmetic(). A failure here is a
    failure of the theorem or of the coarse row tables, never a tolerance problem. The coarse shape
    is read back from the TREE, (ndm_wt, N, P), since that is where the weights array gets its shape.

    SdPlan(config, debug=True), whose planning-pass cross-checks nothing else turns on, gives
    bitwise the same stored rows as the map's own SdPlan.

    THE ACCESS PATHS AGREE, at both granularities: column(F) is bitwise apply(e_F) and the
    F-th column of dense(); apply(v) is dense() @ v to roundoff. 'v' is drawn as the C++
    comparison draws it, with exact zeros.

    factorize(), at both granularities and a drawn rtol (half the default 1e-11, half
    log-uniform in [1e-12, 1e-5], so that both cuts sometimes bite):

      - s is positive and descending, and the stacked Q (every row of A_0 in use, once) and W
        have orthonormal columns to 1e-12. Rows shared between trees are identical copies.
      - Every tree's ``Qs[itree] @ diag(s) @ W.T`` matches dense(itree) in sup norm within a
        bar DERIVED FROM rtol, never set by hand. Elementwise, stage 1 drops less than
        ``rtol * G1`` (G1: the largest spectral norm of a group's lifted block, see
        _group_bounds()) and stage 3 less than ``rtol * s[0]``, since an element of a matrix
        is bounded by its spectral norm; ``100 * K0 * eps * s[0]`` covers the QR and SVD
        roundoff. The bar is 4x their sum. Measured worst ratio to the bar over 200 draws:
        0.041.
      - K is the numerical rank of the stacked dense rows at the same rtol, allowing for one
        singular value at the cut. This is the "minimal rank" claim. Measured over 200
        draws: exactly equal every time.
      - Half the draws shrink zone_nfreq (_shrink_nfreq()) so that nfreq < K0, stage 3's
        short-and-wide case, is reached on purpose; how often is reported.
    """

    from ..fast_varmap.test_fast_varmap import random_freq_variances
    from .detrender_free import SdPlan

    rng = _rng()
    config = _random_config(rng)
    if rng.random() < 0.5:
        _shrink_nfreq(config, rng)

    fine = VarianceMap(config, coarse=False)
    coarse = VarianceMap(config, coarse=True)
    trees = fine.plan.trees
    nfreq = fine.nfreq
    v = random_freq_variances(config, rng)
    eps = float(np.finfo(np.float64).eps)

    # SdPlan's planning-pass cross-checks (debug=True), which nothing else turns on. They are
    # statements about the plan, which the C++ port makes too, so they cover it as well. The
    # stored rows must not depend on them.
    sd = SdPlan(config, debug=True)
    assert len(sd.groups) == len(fine._groups)
    for (a, b) in zip(sd.groups, fine._groups):
        assert (a.sdbits == b.sdbits) and np.array_equal(a.freq_indices, b.freq_indices)
        assert np.array_equal(a.rows, b.rows), a.sdbits

    # The stored map is read-only (the class docstring promises it).
    for arr in (fine._groups[0].rows, fine._groups[0].freq_indices, fine._tables[0]):
        assert not arr.flags.writeable

    # ---- coarse rows, shapes, and apply() against dense()
    yf, yc = fine.apply(v), coarse.apply(v)
    assert len(yf) == len(yc) == fine.ntrees == _ntrees(config)
    for (itree, tree) in enumerate(trees):
        fs = tree.frequency_subbands
        r, R, P = int(tree.tree_rank), int(fs.pf_rank), int(tree.nprofiles)
        L = int(np.log2(int(tree.primary_tree.wt_dm_downsampling)))
        assert yf[itree].shape == (1 << (r - R), int(fs.M), P), (itree, yf[itree].shape)
        assert yc[itree].shape == (int(tree.ndm_wt), int(fs.N), P), (itree, yc[itree].shape)

        Af, Ac = fine.dense(itree), coarse.dense(itree)
        for F in range(nfreq):
            want = coarse_grain_vector(tree, Af[:, F], L)
            if not np.array_equal(Ac[:, F], want):
                atomic_print(f'test_variance_map: FAILED: tree {itree}, channel {F}: a coarse row'
                             ' is not the max over its weights-array element (worst gap'
                             f' {float(np.abs(Ac[:, F] - want).max()):.3g}). The config'
                             f' was:\n{config.to_yaml_string()}')
                raise AssertionError((itree, F))

        for (A, y) in [(Af, yf[itree]), (Ac, yc[itree])]:
            want = A @ v
            assert np.allclose(y.reshape(-1), want, rtol=1e-12, atol=0.0), \
                (itree, float(np.abs(y.reshape(-1) - want).max()))

    # ---- column(F), bitwise
    for F in rng.choice(nfreq, size=min(nfreq, 3), replace=False):
        e = np.zeros(nfreq)
        e[F] = 1.0
        for vm in (fine, coarse):
            for (itree, (a, c)) in enumerate(zip(vm.apply(e), vm.column(F))):
                assert np.array_equal(a, c), (vm.coarse, itree, F)
                assert np.array_equal(c.reshape(-1), vm.dense(itree)[:, F]), (vm.coarse, itree, F)

    # ---- factorize()
    report = []
    for vm in (fine, coarse):
        rtol = 1e-11 if (rng.random() < 0.5) else float(10.0 ** rng.uniform(-12, -5))
        Qs, s, W = vm.factorize(rtol)
        K = s.size
        assert len(Qs) == vm.ntrees and W.shape == (nfreq, K), (len(Qs), W.shape)
        assert np.all(s > 0.0) and np.all(np.diff(s) <= 0.0), s

        # Stacked Q and dense rows, each row of A_0 in use once. Every row in use belongs to
        # some tree, and a row shared by several trees must come out identical in each.
        nS = vm._alpha.size
        QS, AS, seen = np.zeros((nS, K)), np.zeros((nS, nfreq)), np.zeros(nS, dtype=bool)
        dense = [vm.dense(itree) for itree in range(vm.ntrees)]
        for itree in range(vm.ntrees):
            pos = vm._tables[itree].reshape(-1)
            assert Qs[itree].shape == (pos.size, K), (itree, Qs[itree].shape)
            old = seen[pos]
            assert np.array_equal(QS[pos[old]], Qs[itree][old]), itree
            QS[pos], AS[pos], seen[pos] = Qs[itree], dense[itree], True
        assert np.all(seen)

        orth = max(float(np.abs(QS.T @ QS - np.eye(K)).max()),
                   float(np.abs(W.T @ W - np.eye(K)).max()))
        assert orth < 1.0e-12, (vm.coarse, orth)

        K0, G1 = _group_bounds(vm, rtol)
        bar = 4.0 * (rtol * (s[0] + G1) + 100.0 * K0 * eps * s[0])
        err = max(float(np.abs((Qs[i] * s) @ W.T - dense[i]).max()) for i in range(vm.ntrees))
        if err > bar:
            atomic_print(f'test_variance_map: FAILED: factorize(rtol={rtol:.3g}) at'
                         f' coarse={vm.coarse}: reconstruction error {err:.3g} over the bar'
                         f' {bar:.3g} (K0={K0}, K={K}, s0={s[0]:.3g}, G1={G1:.3g}). The config'
                         f' was:\n{config.to_yaml_string()}')
            raise AssertionError((vm.coarse, err, bar))

        sd = np.linalg.svd(AS, compute_uv=False)
        krank = int(np.sum(sd > rtol * sd[0]))
        if abs(K - krank) > 1:
            atomic_print(f'test_variance_map: FAILED: factorize(rtol={rtol:.3g}) at'
                         f' coarse={vm.coarse} returned rank {K}, but the dense rows have'
                         f' numerical rank {krank}. Singular values near the cut, over s0:'
                         f' {sd[max(0, min(K, krank) - 2):max(K, krank) + 2] / sd[0]}. The'
                         f' config was:\n{config.to_yaml_string()}')
            raise AssertionError((vm.coarse, K, krank))

        report.append(f"{'coarse' if vm.coarse else 'fine'}: rtol={rtol:.2g}, {nS} rows,"
                      f" K0={K0} -> K={K}{' (nfreq < K0)' if nfreq < K0 else ''},"
                      f" err/bar {err / bar:.2g}")

    if verbose:
        atomic_print(f'    test_variance_map(nfreq={nfreq}, {fine.ntrees} trees): coarse rows'
                     f' exact, access paths agree; ' + '; '.join(report))


def test_apply_restriction():
    """The row map of Proposition 1, as restrict_fine_vector() and VarianceMap apply it. No GPU.

    Proposition 1 (notes/tex_sections/variance_map_tree_restrictions.tex): an early-trigger tree's map is a subset of its
    parent's ROWS. Whether that is TRUE is checked against the brute-force sweep by
    test_varmap_vs_sweep(); this test checks the index bookkeeping, with no dedisperser in the
    loop. The row map is rebuilt here from toplevel band ranges (_restriction_pairs()), so the
    production m_index_mapping() is not in the loop, and the expected values are written out
    element by element rather than by the fancy indexing the code under test uses.

    Two consumers of the row map: restrict_fine_vector()'s gather, on a random vector; and
    VarianceMap's fine row tables, where a child's table must be the parent's restricted.

    THE CASE THAT MAKES THE GATHER VISIBLE is a multiplet map that is not a contiguous
    prefix, which needs the restriction to clamp a level that still has populated levels
    above it (subbands [4,2,1] restricting to [2,1] gives m_map = [0,1,4,5]). When every map
    IS a prefix, a wrong gather passes unnoticed. The draw supplies it in a minority of
    draws, so the count is REPORTED rather than demanded; 'pirate_frb dev coverage' tracks the
    rate.
    """

    from .VarianceMap import restrict_fine_vector

    rng = _rng()
    config = _random_config(rng)
    plan = _plan(config)
    trees = plan.trees
    vm = VarianceMap(config, coarse=False)
    tables = [vm._alpha[t] for t in vm._tables]     # each tree's rows of A_0, in its shape

    def restrict(x, m_map):
        # The expected restriction, element by element.
        D, _, P = x.shape
        out = np.empty((D, len(m_map), P), dtype=x.dtype)
        for d in range(D):
            for (mc, mp) in enumerate(m_map):
                for p in range(P):
                    out[d, mc, p] = x[d, mp, p]
        return out

    npairs = nontrivial = 0
    for (gamma, e, iparent, ichild, m_map) in _restriction_pairs(config):
        parent = trees[iparent]
        D = 1 << (int(parent.tree_rank) - int(parent.frequency_subbands.pf_rank))
        M_p, P = int(parent.frequency_subbands.M), int(parent.nprofiles)

        y = rng.uniform(0.5, 2.0, size=D * M_p * P)
        got = restrict_fine_vector(y, plan, iparent, ichild)
        assert np.array_equal(got, restrict(y.reshape(D, M_p, P), m_map)), \
            f'gamma={gamma}, e={e}: restrict_fine_vector() disagrees with the row map'

        assert np.array_equal(tables[ichild], restrict(tables[iparent], m_map)), \
            f'gamma={gamma}, e={e}: VarianceMap\'s child table is not its parent\'s restricted'

        npairs += 1
        nontrivial += int(m_map != list(range(len(m_map))))

    nets = [int(pt.num_early_triggers) for pt in config.primary_trees]
    atomic_print(f'    test_apply_restriction(npri={int(config.num_primary_trees)}, nets={nets}):'
                 f' {npairs} (parent, child) pairs, {nontrivial} with a non-contiguous'
                 ' multiplet map')


####################################   with a detrender   ####################################
#
# A chain of three classes: DetrendedResponse has the inputs, ExactDetrendedRows is compared with
# explicit matrices at a small size, and DetrendedVarianceMap with ExactDetrendedRows at CHIME's size.
# A fourth class, DetrenderLossTable, has its own file: test_detrender_loss_table.py.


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

    from ..vibe_coded.ReferenceJointSplineFit import one_pass_detrend
    from .SparseTile import SparseTile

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

    from .DetrendedResponse import DetrendedResponse
    from .ExactDetrendedRows import ExactDetrendedRows
    from .PfVarianceConvolver import PfVarianceConvolver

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

    from .DetrendedResponse import lag_function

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

    from .DetrendedVarianceMap import DetrendedVarianceMap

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
    from .DetrendedResponse import lag_function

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
    from .DetrendedVarianceMap import DetrendedVarianceMap
    from .ExactDetrendedRows import ExactDetrendedRows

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


####################################   the brute-force sweep   ###################################
#
# These need a DedispersionPlan and (for the GPU sweep) a device, which the rest of this file
# deliberately does not. Each one runs at least one full sweep over every input channel, so
# they do NOT all run at the same cadence: run_tests() and run_once() are where the
# per-iteration / every-tenth / once split is decided.


# Work-unit ceiling for the randomized part of test_varmap_vs_sweep(). The budget is in
# WORK UNITS, not seconds, so that the same draws are accepted on every machine and a slow
# machine runs the same test rather than a different one. The measured conversion is about
# 2.0 ns per unit for the GPU sweep (72 ns for the CPU one), so this is a ~5-second ceiling
# per accepted config on the GPU.
#
# A budget is NOT optional here: over unfiltered draws the predicted sweep cost has a mean 17x
# its median, so an unbudgeted five-draw loop averages tens of minutes with a multi-hour tail.
# Rejection sampling is free by comparison -- drawing a config and building its _SweepGeometry
# costs well under a millisecond.
#
# And the budget costs almost nothing in coverage, for a structural reason: sweep cost scales
# with nfreq, while geometric depth scales with 2^r / nfreq. The wide footprints that produce
# deep dbits and straddles come from having FEW input channels per tree-freq, which is also
# the cheap direction for the sweep. Budgeting throws away the big, SHALLOW configs.
SWEEP_WORK_BUDGET = 2.5e9


def _sweep_work(geom):
    """Predicted sweep cost of '_SweepGeometry' geom, in the work units of SWEEP_WORK_BUDGET."""
    return geom.nfreq * (geom.ndata_chunks * geom.nt_in) * sum(1 << r for r in geom.tree_r)


def test_varmap_vs_sweep(device='gpu', nrandom=5, verbose=True):
    """The analytic map and the C++ varfine against the brute-force sweep, EVERY tree.

    Needs a plan, and by default a GPU.

    THE ONLY NUMERICAL CHECK ON THE ANALYTIC MAP AGAINST ANYTHING OUTSIDE
    detrender_free.py, and the only one that ties it to the actual kernels. The sweep is the
    right oracle for that job precisely because it shares no code with detrender_free.py, and
    because it can be drawn wide (max_toplevel_rank=9, against _random_config()'s 7). Three
    arms, all on matrices the sweep has already built (sweep_all_trees_dense() computes every
    tree, since they share one dedisperser):

      - THE MAP: VarianceMap(config, coarse=False).dense(itree) against the sweep's matrix,
        column by column, every tree. Off the sweep's support (a channel and multiplet that
        do not overlap at all) the map must be EXACTLY zero: dense() is assembled from the
        stored rows by a lift that only writes where a channel's group serves the row's
        subband, so a nonzero there is a misdirected write, not roundoff.
      - VARFINE: the C++ compute_detrender_free_varfine(), which is what production runs
        (GpuDedisperser::fill_analytic_weights() calls its varcoarse sibling), against the
        sweep's ``A v``, every tree. Same exact-zero bar off-support.
      - PROPOSITION 1, sweep against sweep; see below.

    WHY THE MAP ARM CANNOT BE REPLACED BY THE A v ONE. A v averages over channels, so an
    error confined to one input channel is diluted by that channel's share of the sum:
    measured, perturbing 1 channel of 575 by 1e-4 moves the map comparison by 1.0e-4 and the
    A v one by 3.7e-7. What the A v arm catches that the map arm does not is a fault in the C++
    port itself, which the map does not go through.

    THE 1e-5 BAR IS WIDE ENOUGH TO BE THE ONLY BAR, and it was measured rather than assumed.
    Deliberately breaking detrender_free.py, on a config with r=8, R=2, subbands (2,2,1),
    npri=3 and one straddled entry: scaling the straddled rows by 1.001 --
    the ~0.1% that pirate_frb/tests/coverage.py attributes to a port that never takes the
    half-aligned branch -- moves this comparison to 1.0e-3, 100x the bar; dropping _emit()'s
    scale**2 moves it to 255; perturbing ONE input channel of 575 by 1e-4 moves it to 1.0e-4.
    The floor is between 1e-6 and 1e-4 on a single-channel error, and nothing structural
    lives in that band. If the bars here are ever revisited, redo that measurement.

    It is also the only check on Proposition 2 of
    notes/tex_sections/variance_map_tree_restrictions.tex against the sweep,
    since the downsampled primary trees' rows are a slice of the base tree's.

    'device' selects which sweep is checked. The GPU sweep is the default because it is 36x
    faster, which is what lets the cost budget be large enough for the random sample to be
    much less biased. device='cpu' still works and needs none of the make_random() flags below
    -- keep it reachable, since it is the fallback if the GPU sweep is ever the thing under
    suspicion.

    Tolerance 1e-5, because the dedispersion chain is float32. Measured over nine runs of this
    test, the worst agreement across every primary tree ranged over 4.9e-7 to 1.3e-6, so there
    is roughly an order of headroom.

    RANDOM CONFIGS ONLY, and no pinned ones: make_random() reaches every geometry a pinned
    config would, including a primary-tree-dependent max_width. Measured over 250-400 draws
    from this test's exact distribution: npri > 1 in 53%, a varying max_width (hence
    P_gamma < P_0) in 23-29%, R == 0 in 39%, nfreq < 2^r in 27%, K > 0 (dm_downsampling >
    2^R) in 92%, and some primary tree with early triggers in 25%.
    The sampling is deliberately left non-deterministic: a different config covers each case
    on each run, which is worth more over many runs than one config pinned forever.
    'nrandom' is the knob if a single run's coverage ever needs to be denser.

    ONE GAP. At max_toplevel_rank=9 the drawn R never exceeds 2 (measured histogram
    {0: 97, 1: 97, 2: 56} over 250 draws), because R <= dd_rank1 and a small tree caps it. So
    the R = 3, 4 geometry of every shipped config is not swept here. 'pirate_frb varmap bf'
    on a shipped config covers it.

    THE PROPOSITION 1 ARM. Neither side goes through the varmap, and that is the whole point:
    row-restriction is hardwired into how VarianceMap is built, so a check routed through it
    would be tautological. Here the child's matrix comes from the sweep running the real
    dedispersion chain AT THE CHILD'S OWN RANK, against a row subset of the parent's, with
    the multiplet map rebuilt from toplevel band ranges rather than imported. The two sides
    are therefore computed by different trees, different subband tables and different
    ReferenceTree / ReferencePfSquare instances -- which is what makes it a test of the
    PROPOSITION rather than of the plumbing.

    THE BAR THERE IS 1e-5, THE SAME AS ABOVE, AND IT IS NOT SLACK. On a config with ONE
    primary tree the two sides come out bit-identical or within an ulp of float64 (measured
    7 of 10 multiplet comparisons exactly equal, worst 1.78e-16 at r=6, subbands (4,2,1)),
    which invites a much tighter bar. That is a property of npri == 1 only. A DOWNSAMPLED
    primary tree reaches its early-trigger child through a different float32 path, and there
    the difference is ~1e-7 -- measured 1.73e-7 at gamma=1 on a random draw, which is what a
    1e-12 bar fails on. Loose enough for that, tight enough that a wrong row map (which
    mismatches whole bands) cannot pass.
    """

    from ..pirate_pybind11 import DedispersionConfig
    from ..fast_varmap import compute_detrender_free_varfine
    from .brute_force import sweep_all_trees_dense, _SweepGeometry

    configs = []
    rng = _rng()

    # Random draws, cost-bounded. Four details here cost time to rediscover:
    #
    #  - LEAVE gpu_valid AT ITS DEFAULT True. _GpuSweep has a third requirement the two flags
    #    below do not cover -- every tree needs stage-2 dd_rank >= 3 -- and a config drawn from
    #    the cdd2 registry satisfies it for free. With gpu_valid=False it fails on 80% of draws.
    #  - The two make_random() flags are what make the GPU sweep usable on a random config at
    #    all. Without them only about 40% of draws get through _GpuSweep (blocked by float16
    #    and by the MegaRingbuf host-segment count), and filtering the sample down to the
    #    configs it happens to accept would bias it toward exactly the geometry already best
    #    covered elsewhere. With them, 60 of 60 draws were usable.
    #  - The beam fields, the redraw-whole rule and why this is NOT single_beam=True are all
    #    in _draw_sweep_case(). Measured acceptance here: 0.86, at 1.9 ms per attempt.
    for _ in range(nrandom):
        config, _n = _draw_sweep_case(
            rng,
            lambda r: DedispersionConfig.make_random(max_toplevel_rank=9, max_early_triggers=2,
                                                     force_float32=(device == 'gpu'),
                                                     no_host_mega_ringbuf=(device == 'gpu')),
            lambda geom, cfg: _sweep_work(geom), SWEEP_WORK_BUDGET,
            label='test_varmap_vs_sweep')
        configs.append((config, 'random'))

    worst, n_straddled, ntrees_total = 0.0, 0, 0
    n_multi, n_varying, n_r0, n_wide, n_et = 0, 0, 0, 0, 0
    worst_p1, n_p1_pairs, n_nontrivial = 0.0, 0, 0
    worst_vf, n_vf = 0.0, 0

    for (config, label) in configs:
        As = sweep_all_trees_dense(config, device=device)
        vm = VarianceMap(config, coarse=False)
        trees = vm.plan.trees
        ntrees = vm.ntrees
        tree0 = trees[int(vm.plan.dedispersion_tree_index(0, 0))]

        npri = int(config.num_primary_trees)
        P = [int(trees[int(vm.plan.dedispersion_tree_index(g, 0))].nprofiles)
             for g in range(npri)]
        n_multi += int(npri > 1)
        n_varying += int(len(set(P)) > 1)
        n_r0 += int(int(tree0.frequency_subbands.pf_rank) == 0)
        n_wide += int(int(config.get_total_nfreq()) < (1 << int(tree0.tree_rank)))
        n_et += int(any(int(pt.num_early_triggers) > 0 for pt in config.primary_trees))
        n_straddled += int(vm._sd.stats['n_straddled'])

        # ---- the map, every tree.
        for itree in range(ntrees):
            A = np.asarray(As[itree])
            # The sweep above has already materialized a matrix of exactly this shape, so
            # dense()'s size guard has nothing left to protect.
            got = vm.dense(itree, max_bytes=np.inf)
            assert got.shape == A.shape, (label, itree, got.shape, A.shape)

            nz = (A != 0.0)
            assert np.any(nz), (label, itree)
            scale = float(np.abs(A).max())

            # THE DENOMINATOR IS FLOORED AT 1e-2 OF max|A|, and it has to be. A plain relative
            # comparison over every nonzero entry is not well posed against a float32 sweep:
            # A spans several decades within one tree, and an entry at 1e-7 of the maximum is
            # not known to any relative precision at all. Measured on the draw that first
            # failed an unfloored bar: worst relative error 4.9e-05, at an entry with
            # A = 1.1e-07 of max, where the two maps differed by 8.3e-13 OF max|A| -- i.e. the
            # bar was measuring the sweep's inability to resolve that entry, not a
            # disagreement.
            #
            # So the score is |got - A| / max(|A|, 1e-2*max|A|): a true relative error on the
            # entries that carry the matrix, and an absolute one in units of max|A| below
            # that. It costs no teeth -- a misdirected write moves an entry by O(max|A|),
            # which is 1e2 in these units, and even wholly losing an entry at 1e-4 of max
            # scores 1e-2 against a 1e-5 bar. It touches few entries: measured over 22 trees,
            # 0.2% of nonzero entries lie below the floor (worst tree 0.9%).
            denom = np.maximum(np.abs(A[nz]), 1.0e-2 * scale)
            e = float((np.abs(got[nz] - A[nz]) / denom).max())
            e0 = float(np.abs(got[~nz]).max()) if np.any(~nz) else 0.0

            if (e >= 1.0e-5) or (e0 != 0.0):
                atomic_print(f'test_varmap_vs_sweep: FAILED on {label}, tree {itree} of'
                             f' {ntrees} (P={P}), with on-support error {e:.3g} and'
                             f' off-support value {e0:.3g} (which must be exactly zero).'
                             f' The config was:\n{config.to_yaml_string()}')
                raise AssertionError((label, itree, e, e0))

            worst = max(worst, e)
            ntrees_total += 1

        # ---- the C++ varfine, every tree. 'v' is drawn rather than all-ones so that a
        # weight reaching the wrong rows is visible. Same bars as the map arm.
        v = rng.uniform(0.5, 1.5, size=int(config.get_total_nfreq()))
        yf = compute_detrender_free_varfine(vm.plan, v)
        for itree in range(ntrees):
            A = np.asarray(As[itree])
            want = A @ v
            got = np.asarray(yf[itree]).reshape(-1)
            assert got.shape == want.shape, (label, itree, got.shape, want.shape)
            nz = (want != 0.0)
            assert np.any(nz), (label, itree)
            # Same floored denominator as the map arm, for the same reason, though A v is far
            # better conditioned (measured smallest |want| 2.1e-05 of max, against 1.1e-07 for
            # a single matrix entry).
            sc = float(np.abs(want).max())
            e = float((np.abs(got[nz] - want[nz])
                       / np.maximum(np.abs(want[nz]), 1.0e-2 * sc)).max())
            e0 = float(np.abs(got[~nz]).max()) if np.any(~nz) else 0.0
            if (e >= 1.0e-5) or (e0 != 0.0):
                atomic_print(f'test_varmap_vs_sweep: FAILED varfine on {label}, tree'
                             f' {itree} of {ntrees}, with'
                             f' on-support error {e:.3g} and off-support leakage {e0:.3g}'
                             f' (which must be exactly zero). The config'
                             f' was:\n{config.to_yaml_string()}')
                raise AssertionError((label, itree, e, e0))
            worst_vf = max(worst_vf, e)
            n_vf += 1

        # ---- Proposition 1, sweep against sweep. See the docstring.
        # The row map comes from _restriction_pairs(), which rebuilds it from toplevel band
        # ranges. A non-contiguous map, the case where a wrong row map is visible at all, is
        # reached by the five draws here on about 45% of calls.
        for (gamma, e, iparent, ichild, m_map) in _restriction_pairs(config):
            parent, child = trees[iparent], trees[ichild]
            fsp, fsc = parent.frequency_subbands, child.frequency_subbands
            D = 1 << (int(parent.tree_rank) - int(fsp.pf_rank))
            M_p, M_c, P = int(fsp.M), int(fsc.M), int(parent.nprofiles)
            nf = As[iparent].shape[1]

            assert (1 << (int(child.tree_rank) - int(fsc.pf_rank))) == D
            assert int(child.nprofiles) == P

            Ap = np.asarray(As[iparent]).reshape(D, M_p, P, nf)
            Ac = np.asarray(As[ichild]).reshape(D, M_c, P, nf)
            n_nontrivial += int(m_map != list(range(M_c)))

            for mc in range(M_c):
                got, want = Ac[:, mc], Ap[:, m_map[mc]]
                scale = max(float(np.max(np.abs(want))), 1e-300)
                d = float(np.max(np.abs(got - want))) / scale
                if d >= 1.0e-5:
                    atomic_print(f'test_varmap_vs_sweep: FAILED Proposition 1 on'
                                 f' {label}, (gamma, e, m_child) = ({gamma}, {e}, {mc}):'
                                 f' relative difference {d:.3g}. The config'
                                 f' was:\n{config.to_yaml_string()}')
                    raise AssertionError((label, gamma, e, mc, d))
                worst_p1 = max(worst_p1, d)
            n_p1_pairs += 1

    if verbose:
        atomic_print(f'    test_varmap_vs_sweep(device={device}, {len(configs)} random'
                     f' configs, {ntrees_total} trees): {n_straddled} straddled entries,'
                     f' map worst floored-relative error {worst:.3g} (exact zeros'
                     f' off-support); C++ varfine over {n_vf} trees, worst'
                     f' {worst_vf:.3g}; Proposition 1 over {n_p1_pairs}'
                     f' (parent, child) pairs ({n_nontrivial} with a non-contiguous multiplet'
                     f' map), worst {worst_p1:.3g}; coverage: {n_multi} npri>1,'
                     f' {n_varying} varying max_width, {n_r0} R=0, {n_wide} wide-footprint,'
                     f' {n_et} with early triggers')


def _draw_sweep_case(rng, draw_config, cost, budget, *, accept=None, max_attempts=500,
                     label='_draw_sweep_case'):
    """Draw a config for one of the sweep tests, under a cost cap.

    THE SWEEP TESTS ALL NEED THE SAME LOOP. What varies between them is genuinely per-test --
    the make_random() settings, the cost model, the budget, and what structural property the
    test needs -- so those are arguments; the loop, the beam-field boilerplate, the
    RuntimeError handling and the exhaustion report are not, and live here.

    Returns (config, nattempts). RAISES on exhaustion rather than looping, with the implied
    acceptance bound in the message: a filter that has quietly gone to zero is worth a
    message rather than a hang.

    Arguments:

      draw_config(rng) -> config.  Each caller's own make_random() settings; see each.

      cost(geom, config) -> number, compared against 'budget'.  Evaluated on the geometry
        THIS FUNCTION built, so the number the budget sees is the one the test will pay.

      accept(config) -> bool, optional.  A structural property make_random() cannot be asked
        for, checked after the beam fields are set and before the (more expensive) geometry
        is built.

    ALL THREE BEAM FIELDS ARE SET TO 1 HERE.  The sweep requires beams_per_gpu ==
    beams_per_batch, and setting only those two leaves num_active_batches at its drawn value,
    which fails a C++ assertion inside validate() -- measured, on 55% of draws.  Note this is
    NOT make_random(single_beam=True): that flag does the same three assignments but also
    gives the whole chunk budget to time_samples_per_chunk, which takes the median from 256 to
    ~4000, P(ndata_chunks == 1) from 0.28 to 0.89, and the predicted sweep work up 4x.
    Streaming across chunk boundaries is most of what these comparisons check, so the short
    chunk is the corner worth keeping.

    Rejection is REDRAW-WHOLE, not downscale: an over-budget config is discarded outright.
    """
    from .brute_force import _SweepGeometry

    for nattempt in range(1, int(max_attempts) + 1):
        config = draw_config(rng)
        config.beams_per_gpu = 1
        config.beams_per_batch = 1
        config.num_active_batches = 1
        config.validate()

        if (accept is not None) and not accept(config):
            continue

        geom = _SweepGeometry(config)
        if cost(geom, config) <= budget:
            return config, nattempt

    raise RuntimeError(f'{label}: no draw met the budget in {max_attempts} attempts '
                       f'(acceptance rate is below {1.0/max_attempts:.1e}; the filters or the '
                       f'budget have drifted)')


def _abcd_all(config, As):
    """sweep_all_trees_dense()'s output, reshaped to the analytic references' index order.

    Returns, keyed by itree, the (2^(r-R), M, P, nfreq) array the analytic references are
    indexed by. The sweep's own (nalpha, nfreq) layout is that array with its first three axes
    flattened, so this is a reshape and not a transpose.

    """

    out = []
    for (itree, A) in enumerate(As):
        tree = _tree(config, itree)
        fs = tree.frequency_subbands
        D = 1 << (int(tree.tree_rank) - int(fs.pf_rank))
        out.append(np.asarray(A).reshape(D, int(fs.M), int(tree.nprofiles), A.shape[1]))
    return out


def test_sweep_phase_collapse(r=7, verbose=True):
    """With no detrender, the 2^gamma polyphase passes of a time-downsampled tree must agree.

    That is notes/tex_sections/variance_map_brute_force.tex: everything upstream of the downsampler is instantaneous in
    time. This is the sharpest available test of the polyphase logic, and of the single-pass
    shortcut the sweep takes when there is no detrender.

    Agreement is not bit-exact, even though the float32 output samples themselves are:
    shifting the one-hot moves the response relative to the chunk boundaries, so the same set
    of squared samples is accumulated in a different order. The tolerance below is still six
    orders of magnitude below the float32 noise floor of the dedispersion chain.
    """

    from .brute_force import _CpuSweep, _SweepGeometry

    # Three primary trees => gamma = 0, 1, 2, so the phase loop has something to collapse.
    geom = _SweepGeometry(_make_test_config(r, [2, 2, 1], num_primary_trees=3))
    assert geom.gamma_max == 2, geom.gamma_max

    sweep = _CpuSweep(geom)
    nphases = 1 << geom.gamma_max
    chain = sweep.make_chain()
    worst = 0.0

    for (ipass, ifreq) in enumerate([0, geom.nfreq // 3, geom.nfreq - 1]):
        ref = None
        for iphase in range(nphases):
            acc = sweep.run_pass(chain, ifreq, iphase, ipass*nphases + iphase)
            if ref is None:
                ref = acc
                continue
            for itree in range(geom.ntrees):
                # Phases c and c + 2^gamma are the same residue class mod 2^gamma, so they
                # must agree for every tree; with W = 0 all 2^gamma_max phases do.
                scale = float(np.abs(ref[itree]).max())
                e = float(np.abs(acc[itree] - ref[itree]).max()) / scale if (scale > 0) else 0.0
                if e > 1.0e-12:
                    raise RuntimeError(f'test_sweep_phase_collapse: tree {itree}, channel'
                                       f' {ifreq}: phase {iphase} differs from phase 0'
                                       f' (relative {e:.4g})')
                worst = max(worst, e)

    if verbose:
        atomic_print(f'    test_sweep_phase_collapse(r={r}): {nphases} phases agree for all'
                     f' {geom.ntrees} trees, worst relative difference {worst:.3g}')


# Cost cap for the randomized test_sweep_column_norms() draw. Its cost model is NOT
# _sweep_work(): that prices one sweep, while this test runs (ntime + nt_in) passes per
# channel -- more than a whole sweep -- so it needs its own.
#
# The proxy is (ntime + nt_in) * (ndata_chunks + 3) * sum(2^r over trees): passes, times
# chunks per pass, times the per-chunk chain work. Measured about 30 us per unit
# (0.83 s at 3.6e4, 1.28 s at 4.4e4, 40.7 s at 8.6e5), so this cap is a ~3 s ceiling.
# Measured acceptance 35%, i.e. ~3 draws per case, and a draw costs well under a millisecond.
COLUMN_NORMS_BUDGET = 1.0e5


def test_sweep_column_norms_random(verbose=True, max_attempts=500):
    """test_sweep_column_norms() on a random config, under a cost cap.

    ONE DRAWN GEOMETRY PER INVOCATION, rather than a pinned one: the core identity this test
    checks is a statement about every tree shape, and evaluating it at one fixed shape forever
    says nothing about the others. Run once every ten iterations, since at ~3 s it is too
    expensive for every one.
    """

    rng = _rng()

    def _cost(geom, config):
        return ((geom.ntime + geom.nt_in) * (geom.ndata_chunks + 3)
                * sum(1 << r for r in geom.tree_r))

    config, _n = _draw_sweep_case(
        rng, _random_config, _cost, COLUMN_NORMS_BUDGET,
        max_attempts=max_attempts, label='test_sweep_column_norms_random')

    test_sweep_column_norms(config=config, nifreq=1, verbose=verbose)


def test_sweep_column_norms(config, nifreq=2, verbose=True):
    """The sweep against a LITERAL evaluation of the defining identity for A.

    The identity is ``A[alpha,F] = sum_{t'} L[alpha t, F t']^2``, and evaluating it literally
    is one pass per input time t', reading the output of one fixed chunk; the sweep instead
    sums over output times for one input time.

    This is the test of the core math: the row-norm/column-norm exchange, the polyphase sum
    over 2^gamma phases, and the ntime/t0 sizing. It costs (ntime + nt_in) passes per
    channel, i.e. more than a whole sweep, so it runs at toy scale on a few channels.

    Note that the sum over t' below runs over EVERY input time, with no phase weighting: the
    polyphase decomposition is a way of organizing this sum, and summing it directly is what
    makes this an independent check of that organization.
    """

    from .brute_force import _CpuSweep, _SweepGeometry, sweep_all_trees_dense

    A = _abcd_all(config, sweep_all_trees_dense(config, device='cpu'))

    geom = _SweepGeometry(config)
    sweep = _CpuSweep(geom)

    # The probe chunk sits far enough into the stream that every t' able to reach it lies in
    # [tlo, thi), and one chunk short of the end so that t' AFTER the probe chunk is covered
    # too. Both extremes of the range are asserted to contribute nothing, which is what makes
    # the range wide enough.
    nchunks = geom.ndata_chunks + 3
    kprobe = nchunks - 2
    tlo = kprobe*geom.nt_in - geom.ntime
    thi = nchunks*geom.nt_in
    assert tlo >= 0, tlo

    ifreqs = [(i * geom.nfreq) // nifreq + geom.nfreq // (2*nifreq) for i in range(nifreq)]
    worst, worst_where = 0.0, None

    for ifreq in ifreqs:
        col = [np.zeros((geom.tree_D[i], geom.tree_M[i], geom.tree_P[i]))
               for i in range(geom.ntrees)]

        for t_in in range(tlo, thi):
            # A fresh chain per t', rather than one continuous stream: a t' near the end of
            # the interval would otherwise leak into the next one, and here correctness
            # matters more than the (toy-scale) cost.
            chain = sweep.make_chain()
            edge = (t_in == tlo) or (t_in == thi-1)
            for j in range(nchunks):
                chain.input_array[...] = 0.0
                geom.write_one_hot(chain.input_array, ifreq, t_in, j)
                sumsq = chain.dedisperse(j)
                if j != kprobe:
                    continue
                for itree in range(geom.ntrees):
                    # Each of the chunk's nt_ds output times is in steady state, hence equal to
                    # the same column norm, so dividing the chunk's sum of squares by nt_ds
                    # recovers that single value -- and summing THAT over t' gives A directly.
                    # (run_pass() keeps the raw sum, because it sums one response over time
                    # rather than over t'.)
                    ov = sumsq[itree] / geom.tree_nt_ds[itree]
                    col[itree] += ov
                    if edge and np.any(ov != 0.0):
                        raise RuntimeError(f"test_sweep_column_norms: input time t'={t_in}"
                                           f' still reaches the probe chunk in tree {itree},'
                                           " so the sum over t' is incomplete")

        for itree in range(geom.ntrees):
            want, got = A[itree][:, :, :, ifreq], col[itree]
            scale = float(np.abs(want).max())
            if scale == 0.0:
                assert not np.any(got != 0.0), (itree, ifreq)
                continue
            e = float(np.abs(got - want).max()) / scale
            if e > worst:
                worst, worst_where = e, (itree, ifreq)

    if verbose:
        # Read the geometry back from the CONFIG: on a drawn config the arguments say
        # nothing, and a report line describing the wrong geometry is worse than none.
        sbc = [int(x) for x in config.frequency_subband_counts]
        net = max(int(pt.num_early_triggers) for pt in config.primary_trees)
        atomic_print(f'    test_sweep_column_norms(r={int(config.toplevel_tree_rank)},'
                     f' subbands={sbc}, npri={int(config.num_primary_trees)}, net={net}):'
                     f' {len(ifreqs)} columns x {thi-tlo} input'
                     f' times, worst relative difference {worst:.3g} at'
                     f' (tree,ifreq)={worst_where}')

    # float32 dedispersion, and the two sides accumulate different numbers of terms.
    assert worst < 1.0e-5, (worst, worst_where)


# Cost cap for the RANDOMIZED test_sweep_gpu_vs_cpu() draw, in the work units of
# _sweep_work(). ~17x tighter than SWEEP_WORK_BUDGET, and for a specific reason: that budget
# governs test_varmap_vs_sweep(), which runs a GPU sweep only, whereas this test runs a CPU
# sweep as well -- and the CPU arm is 20-50x the GPU one, so it IS the cost. Measured at
# 0.8-1.0x of a 2.5e8 budget, a draw took 4.5-5.8 s; at this value the mean over draws is
# well under 2 s, since the work distribution is heavily skewed and most draws are nowhere
# near the cap.
#
# Note the rank does most of the work here: toplevel_tree_rank explains 86% of the variance
# in log(cost) (median cost rises ~8x per rank), so this cap is mostly a rank cap.
GPU_VS_CPU_WORK_BUDGET = 1.5e8


def _draw_gpu_vs_cpu_case(max_attempts=500, nbeams=None, rng=None):
    """A random (config, nbeams) for test_sweep_gpu_vs_cpu(), under the cost cap.

    Returns (config, nbeams, nattempts). THE TWO AXES ARE DRAWN SEPARATELY, BECAUSE ONLY ONE
    OF THEM IS A CONFIG PROPERTY. 'nbeams' is an argument this test supplies -- a random config
    has nothing to say about it -- and it matters: the lds kernel uses one beam stride for
    input and output, so a stride error cannot show at nbeams == 1. The two config-level
    properties that matter come free from the draw: npri > 1 (time-downsampled trees) and
    nfreq != 2^r, the latter in essentially every draw since zone_nfreq is drawn per zone in
    [2^r/4, 2^r] over 1..5 zones.

    The make_random() flags are test_varmap_vs_sweep()'s, for its reasons: the two flags
    are what make a random config usable by the GPU sweep at all. Measured acceptance 0.73, at
    0.35 ms per attempt.
    """

    from ..pirate_pybind11 import DedispersionConfig

    rng = _rng() if rng is None else rng
    nb = int(rng.integers(1, 5)) if (nbeams is None) else int(nbeams)

    def _accept(config):
        # The test raises beams_per_{gpu,batch} to nbeams before the GPU sweep, so a draw
        # whose config cannot carry that many is rejected here rather than midway through.
        try:
            config.beams_per_gpu = config.beams_per_batch = nb
            config.validate()
        except RuntimeError:
            return False
        finally:
            config.beams_per_gpu = config.beams_per_batch = 1
        config.validate()
        return True

    config, nattempt = _draw_sweep_case(
        rng,
        lambda r: DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=2,
                                                 force_float32=True, no_host_mega_ringbuf=True),
        lambda geom, cfg: _sweep_work(geom), GPU_VS_CPU_WORK_BUDGET,
        accept=_accept, max_attempts=max_attempts, label='_draw_gpu_vs_cpu_case')

    # 'nattempt' is returned, not discarded, so that 'pirate_frb dev coverage' can report this
    # loop's acceptance rate.
    return config, nb, nattempt


def test_sweep_gpu_vs_cpu_random(verbose=True, nbeams=None):
    """test_sweep_gpu_vs_cpu() on a random (config, nbeams), under a cost cap.

    'nbeams' PINS the test-level knob; None draws it. The config is always drawn. That split
    is the point: nbeams is not a property of a DedispersionConfig -- this test supplies it --
    so it can be covered deterministically while the geometry underneath still varies from
    run to run.

    Run every ten iterations (run_tests()), plus a pinned sweep of nbeams at iteration 0
    (run_once()).
    """

    config, nbeams, _n = _draw_gpu_vs_cpu_case(nbeams=nbeams)
    test_sweep_gpu_vs_cpu(config=config, nbeams=nbeams, verbose=verbose)


def test_sweep_gpu_vs_cpu(config, nbeams=1, verbose=True):
    """The GPU sweep against the CPU one, element by element, on the same config, every tree.

    Both GPU kernels are separately validated against their reference implementations
    ('pirate_frb test --sbdd' and '--pfsq'), so a discrepancy here points at the driver rather
    than at a kernel.

    _draw_gpu_vs_cpu_case() draws the config, and says there which geometries matter and
    which of them come free from the draw. 'nbeams' is the one knob this test supplies that a
    config has nothing to say about, and it is worth raising: the lds kernel reads and writes
    with a single beam stride, so a stride error is invisible at nbeams == 1.
    """

    from .brute_force import sweep_all_trees_dense

    cpu = sweep_all_trees_dense(config, device='cpu')

    config.beams_per_gpu = config.beams_per_batch = nbeams
    gpu = sweep_all_trees_dense(config, device='gpu')

    worst, worst_where = 0.0, None
    for (itree, (want, got)) in enumerate(zip(cpu, gpu)):
        assert got.shape == want.shape, (itree, got.shape, want.shape)
        scale = float(np.abs(want).max())
        e = float(np.abs(got - want).max()) / scale if (scale > 0) else 0.0
        if e > worst:
            worst, worst_where = e, itree

    if verbose:
        # Read the geometry back from the CONFIG, not from the arguments: on a drawn config
        # the arguments say nothing, and a report line that describes the wrong geometry is
        # worse than none.
        sbc = [int(x) for x in config.frequency_subband_counts]
        net = max(int(pt.num_early_triggers) for pt in config.primary_trees)
        atomic_print(f'    test_sweep_gpu_vs_cpu(r={int(config.toplevel_tree_rank)},'
                     f' subbands={sbc}, npri={int(config.num_primary_trees)}, net={net},'
                     f' nbeams={nbeams}, nfreq={int(config.get_total_nfreq())},'
                     f' {len(cpu)} trees): worst relative difference {worst:.3g} at tree'
                     f' {worst_where}')

    # Both sides are float32 pipelines, but they are different float32 pipelines (the GPU tree
    # is not the reference tree), so this is a float32-roundoff comparison.
    assert worst < 1.0e-4, (worst, worst_where)


def test_lds_bindings(r=8, subband_counts=(2,2,1), num_primary_trees=3, nbeams=4):
    """The GpuLaggedDownsamplingKernel / DedispersionBuffer bindings, without a sweep.

    --gldk tests the KERNEL (against its reference implementation). This tests the BINDING:
    that the plan's params reach python, that a DedispersionBuffer allocates the shapes those
    params predict, and that launch() fills the downsampled buffers.

    THE BEAM STRIDE IS THE POINT. The kernel reads its input and writes every output with a
    SINGLE beam stride, so all of bufs[] must be sub-arrays of one allocation. That is why the
    binding takes a DedispersionBuffer rather than a list of arrays, and it is invisible at
    nbeams == 1 (where the stride is degenerate), so this runs at nbeams > 1.
    """

    import cupy as cp

    from ..pirate_pybind11 import (DedispersionPlan, DedispersionBuffer,
                                   GpuLaggedDownsamplingKernel)
    from ..core import BumpAllocator

    config = _make_test_config(r, subband_counts, num_primary_trees=num_primary_trees)
    config.beams_per_gpu = config.beams_per_batch = nbeams
    config.num_active_batches = 1
    config.validate()

    plan = DedispersionPlan(config)
    bp, lp = plan.stage1_dd_buf_params, plan.lds_params

    npri = int(config.num_primary_trees)
    assert int(bp.nbuf) == npri and int(lp.num_primary_trees) == npri
    assert int(lp.input_toplevel_rank) == int(config.toplevel_tree_rank)

    allocator = BumpAllocator('af_gpu | af_zero', -1)
    buf = DedispersionBuffer(bp)
    buf.allocate(allocator)
    kernel = GpuLaggedDownsamplingKernel(lp)
    kernel.allocate(allocator)
    assert buf.is_allocated and kernel.is_allocated and buf.on_gpu()

    # Shapes are the plan's, and every buffer shares ONE beam stride.
    bstride = None
    for ipri in range(npri):
        b = buf.bufs[ipri]
        want = (nbeams, 1 << int(bp.buf_rank[ipri]), int(bp.buf_ntime[ipri]))
        assert tuple(b.shape) == want, (ipri, tuple(b.shape), want)
        assert want[1] == (1 << (int(config.toplevel_tree_rank) - (1 if ipri else 0))), ipri
        assert want[2] == int(config.time_samples_per_chunk) >> ipri, ipri
        # Non-contiguous beam axis: the arrays are interleaved in one allocation.
        assert b.strides[0] != b.shape[1] * b.shape[2] * 4, ipri
        bstride = b.strides[0] if (bstride is None) else bstride
        assert b.strides[0] == bstride, (ipri, b.strides[0], bstride)

    # launch() reads bufs[0] and fills the rest.
    rng = _rng()
    b0 = cp.asarray(buf.bufs[0])
    b0[...] = cp.asarray(rng.normal(size=b0.shape).astype(np.float32))
    for ipri in range(1, npri):
        assert not bool((cp.asarray(buf.bufs[ipri]) != 0).any()), ipri

    kernel.launch(buf, 0, 0, cp.cuda.get_current_stream().ptr)
    cp.cuda.Stream.null.synchronize()

    for ipri in range(1, npri):
        assert bool((cp.asarray(buf.bufs[ipri]) != 0).any()), \
            f'test_lds_bindings: launch() left bufs[{ipri}] all zero'

    atomic_print(f'    test_lds_bindings(r={r}, npri={npri}, nbeams={nbeams}): shapes match the'
                 f' plan, one beam stride ({bstride}) shared by all {npri} buffers, launch'
                 ' fills the downsampled buffers')


####################   varmap/SparseTile.py, varmap/PfVarianceConvolver.py   ####################
#
# The low-level primitives, and the C++ port of them in src_lib/varmap.cpp. They are
# dispatched from '--varmap' rather than from a flag of their own, because everything here is
# a varmap primitive and whoever edits one runs '--varmap'.
#
# The tests themselves stay as staticmethods on the classes they test, where their docstrings
# are. Only the cadence decision lives here, and it is the same split the classes document:
# the randomized ones every iteration, the deterministic ones once.
#
# Each compares LIVE code against something outside it -- a dense reference, or a production
# kernel (ReferenceTreeGriddingKernel, ReferencePeakFindingKernel) -- so none of this is the
# old-vs-new comparison that the slow_avar deletion was about. Cost: ~0.07 s per iteration,
# measured, against this file's ~28 s.


def run_primitive_tests(once):
    """SparseTile / SparseTileTriple / PfVarianceConvolver, and their C++ ports."""

    from .SparseTile import SparseTile, SparseTileTriple
    from .PfVarianceConvolver import PfVarianceConvolver
    from ..fast_varmap import test_fast_varmap

    SparseTileTriple.test_random_tree_gridding()
    SparseTile.test_random_iterate_aligned()
    SparseTile.test_random_iterate_singletons()
    SparseTile.test_random_remap_d()
    SparseTile.test_random_scale()
    SparseTile.test_random_predict_dbits()
    PfVarianceConvolver.test_reduces_to_norms()
    PfVarianceConvolver.test_random_variance()

    test_fast_varmap.test_cpp_convolver()
    test_fast_varmap.test_cpp_sparse_tile_triple()

    if once:
        # All three are run_once()'s "reason 1": the parameter space is exhausted, not merely
        # expensive. Both convolver tests are deterministic (they say so), and
        # test_cpp_predict_dbits is a 57792-case exhaustive sweep plus 10000 wide random draws.
        PfVarianceConvolver.test_kernels_match_reference()
        PfVarianceConvolver.test_unimodality()
        test_fast_varmap.test_cpp_predict_dbits()


####################################   entry point   ####################################


def run_tests(iteration=0):
    """Every pirate_frb.varmap test, at its cadence. This is what '--varmap' calls.

    THREE CADENCES, AND THEY ARE THE ONLY ORGANIZING PRINCIPLE HERE. The functions are named
    for when they run, not for what they cover, because "when" is the only thing the caller
    or this function has to decide; what each test covers is the business of its own
    docstring.
    """

    if iteration == 0:
        run_once()

    run_all()

    # test_sweep_gpu_vs_cpu is the only check on the GPU sweep DRIVER and the most expensive
    # test in the package, so it runs every tenth iteration rather than every one. See
    # test_sweep_gpu_vs_cpu_random(), and run_once() for the knob sweep that complements it.
    # test_sweep_column_norms costs more than a whole sweep per channel, for the same reason.
    if (iteration % 10) == 0:
        test_sweep_gpu_vs_cpu_random()
        test_sweep_column_norms_random()


def run_once():
    """Everything that runs ONCE PER INVOCATION, for one of two distinct reasons.

    REASON 1: the parameter space really is exhausted -- notes/unit_tests.md item 11. These
    are the deterministic primitive tests and an exhaustive sweep; see run_primitive_tests().

    REASON 2: too expensive to repeat. Each brute-force sweep test pushes a one-hot through
    the real dedisperser once per input channel. Those are pinned or knob-swept rather than
    exhausted, and each says below why it is not randomized.

    The two reasons are worth keeping distinct: a test here for reason 1 should stay here
    forever, and a test here for reason 2 is a candidate to randomize if it ever gets cheap.
    """

    # ---- reason 1: exhausted ----
    run_primitive_tests(once=True)

    # ---- reason 2: too expensive to repeat ----
    # THE KNOB SWEEP. Three driver paths have to be covered here -- the lds kernel's single
    # beam stride (invisible at nbeams == 1), time-downsampled trees, and nfreq != 2^r -- and
    # a drawn case reaches all three, but only probabilistically: measured over 400 accepted
    # draws, nbeams > 1 in 75% and npri > 1 in 34%. Over an '-n 100' run that is
    # near-certain; over ONE iteration it is not.
    #
    # So pin the axis that is a TEST KNOB rather than a config property -- nbeams -- and
    # sweep it, leaving the geometry drawn. npri and nfreq stay emergent: neither is a knob
    # this test supplies, and test_varmap_vs_sweep() reports both.
    for _nb in (1, 4):
        test_sweep_gpu_vs_cpu_random(nbeams=_nb)

    # THE SIZE OF CHIME, about 7 seconds. The outputs and the noise are random, the config is not.
    test_detrended_variance_map_accuracy()

    # ---- ONCE PER INVOCATION, ON FIXED CONFIGS ----
    #
    # Everything below still pins its geometry, and each group says why. The rule this file
    # now follows is that a test draws its config; these are the exceptions, and an exception
    # needs a reason that is not "it was written that way".

    # STRUCTURALLY PINNED: it asserts gamma_max == 2, i.e. exactly three primary trees, so
    # the phase loop has something to collapse. A drawn config gives npri > 1 about half the
    # time and npri == 3 rather less, so randomizing this means a redraw loop around a 0.09 s
    # test with one thing to say.
    test_sweep_phase_collapse(7)

    # A BINDING CONTRACT, not a numerical one: that the plan's params reach python, that a
    # DedispersionBuffer allocates the shapes they predict, and that launch() fills the
    # downsampled buffers. THE BEAM STRIDE IS THE POINT -- the lds kernel reads and writes
    # with a single beam stride, so a stride error is invisible at nbeams == 1. nbeams is a
    # knob and could be drawn; npri >= 2 is not, and the test needs it to check anything.
    test_lds_bindings()


def run_all():
    """Everything else, ONCE PER '-n' ITERATION, in dependency order.

    The index arithmetic runs first, since the rest is built on it.

    Each test here draws its own geometry, so a long run explores rather than repeating. See
    run_once() for the handful that deliberately does not.
    """

    from .test_detrender_loss_table import test_detrender_loss_table     # here, because it imports this file

    run_primitive_tests(once=False)
    test_index_arithmetic()
    test_apply_restriction()
    test_variance_map()
    test_exact_detrended_rows()
    test_detrended_variance_map()
    test_detrender_loss_table()

    # The C++ compute_detrender_free_{varfine,varcoarse} (src_lib/varmap.cpp), checked against
    # VarianceMap.apply(). It lives in fast_varmap with the other C++-vs-python comparisons, but
    # it is dispatched from HERE rather than from run_primitive_tests() because the reference it
    # guards is detrender_free.py: whoever edits that file runs '--varmap', and a port that has
    # silently diverged is exactly what they need to be told about.
    from ..fast_varmap.test_fast_varmap import test_cpp_detrender_free
    test_cpp_detrender_free()

    # The brute-force sweep test that draws its own config and is cheap enough to run every
    # iteration -- about 1.4 s. The rest of the sweep group is in run_once() (pinned or knob
    # swept) or in run_tests()'s every-tenth tier; see this module's docstring for what the
    # sweep half is FOR.
    test_varmap_vs_sweep()
