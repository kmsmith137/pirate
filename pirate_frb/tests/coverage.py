"""Coverage analysis of the randomization utilities the unit tests draw from.

NOT A TEST: nothing here asserts. It is a diagnostic, reached as 'pirate_frb dev coverage',
and it answers one question -- how often does a randomized unit test actually get the
structure it needs? Many tests in this suite draw a config or a shape and REPORT rather than
assert what they covered, precisely because a fair draw misses some cases (notes/unit_tests.md
item 8: a test that asserts it was handed a structure is asserting a property of the draw,
not of the code). This is where those rates live.

EVERY LINE PRINTED HERE HAS A CONSUMER. If you add one, say which test needs the structure;
if a line no longer has a test behind it, delete it.

ORGANIZED BY RANDOMIZATION FUNCTION, NOT BY TEST, and that is the load-bearing choice. A row
is measured on the draws of exactly one named randomizer and is printed under it, so a rate
cannot drift onto a population no test samples -- which is a mistake this file has made
before, reporting a rate measured on one config draw as though it described a test that draws
from another.

THREE KINDS OF ROW, because they fail differently and are fixed in different places:

  rate   a probability over draws. A rate at 0% or 100% on a row that should be neither is
         the failure signal -- the structure has become unreachable, or the "corner" has
         become the only case.
  dist   percentiles of a drawn quantity. This is the kind that catches a cost blowup or a
         starved range, neither of which shows up as a probability.
  enum   a static property of what this build COMPILED -- the kernel registries. Not a draw
         at all, and split out because the fix lives in makefile_helper.py, never in a test.

Every row carries an expected band. The bands are deliberately WIDE: they are tripwires
against a structure becoming unreachable, not assertions about a number. Each was set from a
measured value, then widened. A row outside its band is not necessarily a bug -- it is a
number that has moved far enough to be worth a look. The run ends with 'NN rows, M outside
band' and, when M > 0, NAMES the offending rows with their section and expected band, so that
nobody has to scroll back through a few hundred lines to find which one moved. That count is
the hook for asserting on this some day.

ONE SECTION NEEDS A GPU, AND ONLY ONE. Every plan this file builds itself passes
mega_ringbuf=False, gpu_kernels=False, and the registry section reads static key tables
rather than instantiating kernels -- so the report runs on a laptop. The exception is the
sweep-loop section, whose whole subject is a rejection rate defined by a cost model evaluated
on a real _SweepGeometry, and that builds a full plan. It is skipped, with a message, when
there is no device.

WHAT IS NOT HERE. The per-kernel-test shape draws -- TestInstanceLDS::make_random() and its
siblings behind test --gldk, --gtgk, --grck, --gdqk -- are not reported, because each is still
written inline in its own test_random() rather than being a function this file could call.
random_kernel_shape() in utils.hpp is the shared half of that draw and could be sampled, but
sampling it in isolation would report a budget the callers each divide differently, which is
not the number anyone needs. notes/unit_tests.md item 8 anticipates the refactor: "You may
need to refactor your randomization logic into its own function, so that it is callable from
coverage."
"""

import time
from collections import Counter

import ksgpu
import numpy as np

from ..utils import atomic_print, integer_log2, print_separator


####################################################################################################
#
# Report primitives.


class _Report:
    """Accumulates rows, prints them as it goes, and counts how many left their band.

    Printing as we go (rather than at the end) matters: the expensive sections take tens of
    seconds, and a report that appears all at once looks like a hang.
    """

    def __init__(self):
        self.nrows = 0
        # (section title, kind, label, measured value, band) for every row that left its
        # band. The section title is part of the identity: section A prints the same ten row
        # labels under four different make_random() settings, so a label alone would not say
        # which one moved.
        self.bad = []
        self.section_title = '(no section)'
        self.t0 = time.time()

    def section(self, title, subtitle=None, consumer=None):
        self.section_title = title
        print_separator(title)
        if subtitle is not None:
            atomic_print(f'  {subtitle}')
        if consumer is not None:
            atomic_print(f'  consumers: {consumer}')
        atomic_print('')

    def rate(self, label, count, n, band, consumer):
        """A probability, printed as a percentage with its (count/n).

        'band' is (lo, hi) in percent; a rate outside it is flagged."""

        pct = (100.0 * count / n) if (n > 0) else float('nan')
        lo, hi = band
        ok = (n > 0) and (lo <= pct <= hi)
        self._emit('rate', label, f'{pct:5.1f}% ({count}/{n})', f'[{lo:g},{hi:g}]', ok, consumer)

    def dist(self, label, values, band, consumer, fmt='{:.3g}'):
        """Percentiles of a drawn quantity.

        'band' is (stat, lo, hi) where 'stat' is one of 'p10', 'p50', 'p90', 'max', 'min' --
        the one percentile worth a tripwire. Reporting the whole spread but banding one
        number keeps the row readable."""

        v = np.asarray(list(values), dtype=float)
        if v.size == 0:
            self._emit('dist', label, 'no draws', '--', False, consumer)
            return
        p10, p50, p90, vmax = np.percentile(v, [10, 50, 90]).tolist() + [float(v.max())]
        stat, lo, hi = band
        got = {'p10': p10, 'p50': p50, 'p90': p90,
               'max': vmax, 'min': float(v.min())}[stat]
        text = (f'p10 {fmt.format(p10)}  p50 {fmt.format(p50)}'
                f'  p90 {fmt.format(p90)}  max {fmt.format(vmax)}')
        self._emit('dist', label, text, f'{stat} in [{lo:g},{hi:g}]', lo <= got <= hi, consumer)

    def enum(self, label, value, band, consumer, text=None):
        """A count or a set size that is a property of the build. 'band' is (lo, hi)."""

        lo, hi = band
        self._emit('enum', label, text if (text is not None) else str(value),
                   f'[{lo:g},{hi:g}]', lo <= value <= hi, consumer)

    def note(self, text):
        """A histogram or similar, printed for context.

        Carries no band and is not counted: it is here to EXPLAIN a row above it when that
        row moves."""

        atomic_print(f'          {text}')

    def _emit(self, kind, label, value, band, ok, consumer):
        self.nrows += 1
        if not ok:
            self.bad.append((self.section_title, kind, label, value.strip(), band))
        atomic_print(f'  {kind:4s}  {label:<52s} {value:<30s} {band:<15s}'
                     f' {"ok" if ok else "OUT":3s}  {consumer}')

    def finish(self):
        atomic_print('')
        print_separator('summary')
        atomic_print(f'  {self.nrows} rows, {len(self.bad)} outside band'
                     f'   ({time.time() - self.t0:.1f} s)\n')
        if not self.bad:
            return

        # NAME THEM. The rows scroll past by the hundred, so a bare count means scrolling back
        # to find which one moved -- and in section A the same label appears four times, under
        # four different settings, so the section has to be named too.
        atomic_print('  Outside band:\n')
        last = None
        for (section, kind, label, value, band) in self.bad:
            if section != last:
                atomic_print(f'    {section}')
                last = section
            atomic_print(f'      {kind:4s}  {label:<52s} {value}')
            atomic_print(f'            expected {band}')
        atomic_print('\n  A row outside its band is a number that has MOVED, not necessarily a\n'
                     '  bug. Read it against the consumer named on the row: the question is\n'
                     '  always whether that test still gets the structure it needs.\n')


def _hist(values, top=None):
    c = Counter(values)
    items = sorted(c.items())
    if (top is not None) and (len(items) > top):
        items = sorted(c.items(), key=lambda kv: -kv[1])[:top]
        items = sorted(items)
        return dict(items) | {'...': f'{len(c) - top} more'}
    return dict(items)


def _plan(config):
    """A "minimal" DedispersionPlan.

    Every section here needs the trees and nothing else, and a minimal plan needs no GPU.
    """

    from ..pirate_pybind11 import DedispersionPlan
    return DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)


####################################################################################################
#
# Section A: DedispersionConfig::make_random(), at the settings its callers actually use.


# The geometry rows below are the same at every setting, and that is the point: a setting
# that starves one of them shows up as the SAME row reading differently, rather than as a row
# someone forgot to add. WHAT EACH ROW GATES, once, here rather than repeated in every row:
#
#   npri > 1              The multi-tree paths: the Proposition 2 slice in VarianceMap's row
#                         tables (test_variance_map, test_varmap_vs_sweep), and
#                         test_primary_tree_chains' four chains.
#   max_width varies      Makes the profile restriction P_gamma < P_0 something other than a
#                         no-op (test_variance_map, test_varmap_vs_sweep). On the gpu_valid path
#                         it needs the cdd2 registry to stock two Wmax for the DOWNSAMPLED
#                         tree's key, so it is partly a property of what this build compiled.
#   early triggers        Proposition 1: the early-trigger trees, restrict_fine_vector(),
#                         VarianceMap's row tables (test_apply_restriction, test_variance_map).
#   R == 0                Degenerate subband geometry, N = M = 1, no coarse DM axis to speak
#                         of (test_varmap_vs_sweep, test_index_arithmetic).
#   nfreq < 2^r           The production-like regime -- chord_sb2_et.yml grids 30208 channels
#                         onto 65536 tree-freqs -- and the one that widens footprints.
#   N > 1                 More than one subband, so that selecting a subband's multiplets --
#                         VarianceMap's coarse row tables, coarse_grain_vector() -- has
#                         something to get wrong (test_variance_map, test_index_arithmetic).
#   K > 0                 The extra-DM-bit path. Nothing in varmap READS K, but K > 0 is
#                         precisely where 2^(r-R) and ndm_out diverge, so it is the only case
#                         where a row count taken from the wrong one is visible
#                         (test_varmap_vs_sweep). For test_decode_argmax it is sharper
#                         still: the argmax token's 'mu' byte is a no-op at K == 0, so a run
#                         that draws no K > 0 tree says nothing about the token format.
#   rank over bound       toplevel_tree_rank > the max_toplevel_rank that was asked for. Was
#                         possible for ODD caps until the clamp landed, since the cap entered
#                         only through max_stage2_rank = (cap+1)/2 while the toplevel rank was
#                         drawn up to 2*dd_rank. Must be 0 everywhere.
#   variance possible     The optional output unweighted_dd_variance of GpuDedisperser, which test_one()
#                         and test_chime_dedisperser test in part of the draws where it is possible:
#                         float32, and every peak-finding weight covers a multiple of 32 samples.
#   dense map MiB         Cost tripwire. nalpha * nfreq * 8 bytes for the parent tree, the
#                         array the varmap tests actually allocate.
#   distinct sbc          The tripwire on the cdd2 registry: it was 3 before (4,2,1) was
#                         stocked, which is why the non-contiguous multiplet-map rate under
#                         section C was zero.
#
# BANDS ARE PER SETTING, because the settings reach genuinely different populations and a
# band copied across them would be meaningless. Where a band admits 0%, the setting simply
# does not reach that structure and no test drawing from it needs to -- see _SETTING_NOTES.
_DEFAULT_BANDS = {
    'npri':    (20, 90),
    'maxw':    (5, 70),
    'wdds':    (5, 70),
    'wtds':    (2, 70),
    'nets':    (2, 70),
    'early':   (5, 80),
    'r0':      (0, 70),
    'wide':    (5, 80),
    'nsub':    (10, 95),
    'K':       (10, 100),
    'f32':     (10, 100),
    'var':     (10, 100),
    'mib':     (0.0, 512.0),
    'sbc':     (2, 200),
}


def _draw_config_rows(rep, configs, consumer, bands=None):
    b = dict(_DEFAULT_BANDS, **(bands or {}))
    n = len(configs)

    npri, ranks, wtds, mw, pfr = [], [], [], [], []
    n_vary = n_early = n_r0 = n_wide = n_multi = n_f32 = n_K = n_var = 0
    n_vary_wdds = n_vary_wtds = n_vary_nets = 0
    mib, sbc = [], set()

    def _steps(pts, attr):
        """True if the per-primary-tree chain of 'attr' is not flat.

        validate() constrains each of the four chains to a single step size, so "does it vary"
        is the same question as "does this chain ever take its step" -- and a flat chain is the
        degenerate case, the one a consumer of per-tree variation sees nothing from."""
        return len(set(int(getattr(pt, attr)) for pt in pts)) > 1

    for c in configs:
        pts = c.primary_trees
        npri.append(int(c.num_primary_trees))
        ranks.append(int(c.toplevel_tree_rank))
        wtds.extend(int(pt.wt_time_downsampling) for pt in pts)
        mw.extend(int(pt.max_width) for pt in pts)
        n_vary += int(_steps(pts, 'max_width'))
        n_vary_wdds += int(_steps(pts, 'wt_dm_downsampling'))
        n_vary_wtds += int(_steps(pts, 'wt_time_downsampling'))
        n_vary_nets += int(_steps(pts, 'num_early_triggers'))
        n_early += int(max(int(pt.num_early_triggers) for pt in pts) > 0)
        n_f32 += int(np.dtype(c.dtype) == np.float32)
        sbc.add(tuple(int(x) for x in c.frequency_subband_counts))

        plan = _plan(c)
        trees = plan.trees
        t0 = trees[int(plan.dedispersion_tree_index(0, 0))]
        fs = t0.frequency_subbands
        R, r = int(fs.pf_rank), int(t0.tree_rank)
        pfr.append(R)
        nfreq = int(c.get_total_nfreq())
        n_r0 += int(R == 0)
        n_wide += int(nfreq < (1 << r))
        n_multi += int(int(fs.N) > 1)
        # K = the peak-finder's extra-DM rank, from dm_downsampling = 2^(pf_rank + K).
        n_K += int(any((integer_log2(t.dm_downsampling)
                        - int(t.frequency_subbands.pf_rank)) > 0 for t in trees))
        n_var += int((np.dtype(c.dtype) == np.float32)
                     and all((int(t.nt_ds) // int(t.nt_wt)) % 32 == 0 for t in trees))
        # nalpha as varmap.tests._nalpha_of() computes it, times nfreq, times 8 bytes.
        nalpha = (1 << (r - R)) * int(fs.M) * int(t0.nprofiles)
        mib.append(nalpha * nfreq * 8.0 / 2**20)

    rep.rate('npri > 1', sum(1 for x in npri if x > 1), n, b['npri'], consumer)
    rep.rate('max_width varies across primary trees', n_vary, n, b['maxw'], consumer)
    rep.rate('wt_dm_downsampling varies across primary trees', n_vary_wdds, n, b['wdds'], consumer)
    rep.rate('wt_time_downsampling varies across primary trees', n_vary_wtds, n, b['wtds'], consumer)
    rep.rate('num_early_triggers varies across primary trees', n_vary_nets, n, b['nets'], consumer)
    rep.rate('some primary tree has early triggers', n_early, n, b['early'], consumer)
    rep.rate('R == 0 (N = M = 1)', n_r0, n, b['r0'], consumer)
    rep.rate('nfreq < 2^r (wide footprints)', n_wide, n, b['wide'], consumer)
    rep.rate('N > 1 (coarse-graining groups differ in size)', n_multi, n, b['nsub'], consumer)
    rep.rate('K > 0 in some tree (extra-DM bits)', n_K, n, b['K'], consumer)
    rep.rate('dtype is float32', n_f32, n, b['f32'], consumer)
    rep.rate('unweighted_dd_variance is possible', n_var, n, b['var'], consumer)
    rep.dist('implied dense map, MiB', mib, ('p90',) + b['mib'], consumer)
    rep.enum('distinct subband_counts drawn', len(sbc), b['sbc'], consumer)

    rep.note(f'npri {_hist(npri)}   tree pf_rank {_hist(pfr)}'
             f'   config pf_rank {_hist([len(x) - 1 for x in sbc])} over the'
             f' {len(sbc)} distinct vectors   toplevel_tree_rank {_hist(ranks)}')
    rep.note(f'max_width {_hist(mw)}   wt_time_downsampling {_hist(wtds, top=6)}')


# What is KNOWN to be unreachable at a setting, and why. A band that admits 0% needs one of
# these lines behind it, or it is just a band nobody set.
_SETTING_NOTES = {
    'novalid': [
        'R == 0 IS UNREACHABLE HERE, and the tree-level pf_rank is 1 or 2 on every draw.',
        'That is the documented complement of the gpu_valid=True path, not a',
        'defect: varmap._random_config() draws gpu_valid PER CONFIG precisely because the two',
        'settings reach disjoint corners -- R == 0 only at True, subband_counts[0] == 0 and',
        'R == 3 only at False. See its docstring. Section C reports the mixture.',
        'unweighted_dd_variance is often impossible here, which is fine: this loop runs no kernels.',
    ],
    'loopback': [
        'NO EARLY TRIGGERS AT ALL. max_toplevel_rank=6 pins the toplevel',
        'rank at 5 or 6 against a stage-1 dd_rank of 3, leaving no room for one. The loopback',
        'tests do not need one -- they check assembly and transport, not the tree -- but it',
        'does mean test --net and test --serv never carry an early-trigger tree, and neither',
        'does anything downstream of them. The zero on the num_early_triggers chain row is',
        'the same fact seen from the other side: a chain pinned at 0 cannot step.',
    ],
}


# (name, note key, make_random kwargs, full consumer for the header, short per-row tag, bands)
_MAKE_RANDOM_SETTINGS = [
    ('defaults', None, dict(),
     'test --dd (GpuDedisperser::test_random), show random_config', 'test --dd',
     dict()),
    ('gpu_valid=False, max_toplevel_rank=8, max_early_triggers=4', 'novalid',
     dict(gpu_valid=False, max_toplevel_rank=8, max_early_triggers=4),
     'test --dd (the make_random()/validate() stress loop)', 'test --dd',
     dict(r0=(0, 70), K=(5, 100), var=(0, 100))),
    ('max_toplevel_rank=6, tspc_multiple=256, max_beams_per_gpu=8', 'loopback',
     dict(max_toplevel_rank=6, tspc_multiple=256, max_beams_per_gpu=8),
     'test --net, test --serv (tests/utils.py:make_random_subscale_config)',
     'test --net, --serv',
     dict(early=(0, 80), nets=(0, 70))),
    ('max_toplevel_rank drawn in 6..10', None, None,
     'test --amax (test_decode_argmax._make_random_config)', 'test --amax',
     dict()),
]


def _sec_make_random(rep, ndraw):
    import random

    from ..pirate_pybind11 import DedispersionConfig

    for (name, note_key, kwargs, consumer, tag, bands) in _MAKE_RANDOM_SETTINGS:
        rep.section(f'DedispersionConfig::make_random({name})',
                    subtitle=f'{ndraw} draws', consumer=consumer)
        if kwargs is None:
            # The --amax setting redraws the cap per config, so the bound is per config too.
            caps = [random.randint(6, 10) for _ in range(ndraw)]
            configs = [DedispersionConfig.make_random(max_toplevel_rank=m) for m in caps]
        else:
            configs = [DedispersionConfig.make_random(**kwargs) for _ in range(ndraw)]
            caps = [kwargs.get('max_toplevel_rank', 10)] * ndraw

        _draw_config_rows(rep, configs, tag, bands)

        # Computed here rather than in _draw_config_rows(), because only the caller knows what
        # bound was asked for.
        n_over = sum(1 for (c, m) in zip(configs, caps) if int(c.toplevel_tree_rank) > m)
        rep.rate('toplevel_tree_rank exceeded the requested bound', n_over, ndraw, (0, 0), tag)

        if note_key == 'loopback':
            # test --serv: FrbServer's ring buffer of SNR maps has 2*num_active_batches slots,
            # so FrbGrouperServer's output ring spans time chunks when that exceeds the beam-batches
            # per chunk. The one-beam server is the extreme case.
            n_span = sum(1 for c in configs
                         if 2 * c.num_active_batches > c.beams_per_gpu // c.beams_per_batch)
            n_one = sum(1 for c in configs if c.beams_per_gpu == 1)
            rep.rate('output ring spans time chunks (test --serv)', n_span, ndraw, (40, 90), tag)
            rep.rate('beams_per_gpu == 1', n_one, ndraw, (2, 15), tag)

        for line in _SETTING_NOTES.get(note_key, []):
            rep.note(line)
        atomic_print('')


def _dm_seams(config):
    """The DM seams of a config's trees, as a list of (early_trigger_level, factor).

    A seam joins trees (p, e) and (p+1, e) of the same early-trigger group; its factor is the
    ratio of their cell sides 2^p * time_downsampling, which is 1 or 2.
    """

    trees = {(int(t.primary_tree_index), int(t.early_trigger_level)): t for t in _plan(config).trees}
    ret = []
    for (p, e), t in trees.items():
        u = trees.get((p+1, e))
        if u is not None:
            ret.append((e, (2 * int(u.time_downsampling)) // int(t.time_downsampling)))
    return ret


def _sec_bowtie_config(rep, ndraw):
    """The config draw of test_bowtie_grouper() (test --gbg).

    The test then draws the grouper params (which don't change the trees), and redraws when it
    would be too slow, which this section does not mirror. The grouper's trickiest code is at
    DM seams: the ghost cells and the fine-side scan of rule A, the deeper ring band, and the seam
    rows' longer lag. A factor-1 seam (an odd toplevel_tree_rank) and a seam between early-trigger
    trees each exercise a different case of that code.
    """

    from .test_bowtie_grouper import random_bowtie_test_config

    tag = 'test --gbg'
    rep.section('DedispersionConfig::make_random(max_toplevel_rank=9, min_primary_trees=2 or 1)',
                subtitle=f'{ndraw} draws', consumer='test --gbg (random_bowtie_test_config)')

    seams = []
    for _ in range(ndraw):
        seams.append(_dm_seams(random_bowtie_test_config()))

    rep.rate('at least one DM seam', sum(1 for s in seams if s), ndraw, (60, 100), tag)
    rep.rate('a factor-1 DM seam', sum(1 for s in seams if any(f == 1 for (e, f) in s)), ndraw, (8, 60), tag)
    rep.rate('a DM seam in an early-trigger group', sum(1 for s in seams if any(e > 0 for (e, f) in s)), ndraw, (8, 70), tag)
    rep.note(f'seams per config {_hist([len(s) for s in seams])}')
    atomic_print('')


####################################################################################################
#
# Section B: the kernel registries. A property of what this build compiled, not of any draw.


# Which caller passes which max_toplevel_rank. Spelled out so the reachability rows below
# name a test rather than a number.
_CAP_CONSUMER = {
    6:  'test --net/--serv, test --amax (low end of its draw)',
    7:  'test --varmap (_random_config)',
    8:  'test --dd validate loop, the gpu-vs-cpu sweep, test --amax',
    9:  'test_varmap_vs_sweep',
    10: 'make_random() default: GpuDedisperser::test_random() (test --dd)',
    12: 'test --sb (test_subband_property)',
}


def _sec_registries(rep):
    """What the compiled kernel list makes reachable.

    THE ONLY SECTION HERE THAT IS NOT A DRAW, and the only one whose fix is a build change.
    A kernel test that picks a random registry key can never reach a (dtype, rank, Wmax, ...)
    combination the build did not stock, so a combination that is absent is one no amount of
    test iterations will cover. Nothing else in the suite surfaces that.
    """

    from .. import kernels as K

    rep.section('Kernel registries (a property of this build, not of a draw)',
                subtitle='marginals over every registered key',
                consumer='test --cdd2, --gddk, --sbdd, --gpfk, --pfwr, --pfom')

    specs = [
        ('CoalescedDdKernel2', K.CoalescedDdKernel2, (40, 400), 'test --cdd2, test --dd'),
        ('GpuDedispersionKernel', K.GpuDedispersionKernel, (8, 200), 'test --gddk'),
        ('GpuSbDedispersionKernel', K.GpuSbDedispersionKernel, (8, 200), 'test --sbdd'),
        ('GpuPeakFindingKernel', K.GpuPeakFindingKernel, (8, 200), 'test --gpfk'),
        ('PfWeightReaderMicrokernel', K.PfWeightReaderMicrokernel, (8, 200), 'test --pfwr'),
        ('PfOutputMicrokernel', K.PfOutputMicrokernel, (2, 100), 'test --pfom'),
    ]

    keys = {}
    for (name, cls, band, consumer) in specs:
        keys[name] = cls.registry_keys()
        rep.enum(f'{name} size', len(keys[name]), band, consumer)

    atomic_print('')
    for (name, _cls, _band, _consumer) in specs:
        kk = keys[name]
        if not kk:
            continue
        fields = [f for f in kk[0] if f != 'subband_counts']
        parts = [f'{f} {_hist([str(np.dtype(k[f])) if f == "dtype" else k[f] for k in kk], top=8)}'
                 for f in fields]
        rep.note(f'{name}:')
        for s in parts:
            rep.note(f'    {s}')
        if 'subband_counts' in kk[0]:
            sb = sorted(set(tuple(k['subband_counts']) for k in kk))
            rep.note(f'    subband_counts: {len(sb)} distinct, pf_rank'
                     f' {_hist([len(s) - 1 for s in sb])}')
    atomic_print('')

    # Derived rows: the two facts the marginals above imply but do not say out loud.

    # K > 0 is the extra-DM-bit folding path. The generated code differs substantially
    # between K == 0 and K > 0, so a registry stocked entirely at one value would leave the
    # other completely untested however many iterations run.
    cdd2 = keys['CoalescedDdKernel2']
    n_k = sum(1 for k in cdd2 if (-(-k['dd_rank'] // 2) - (len(k['subband_counts']) - 1)) > 0)
    rep.rate('cdd2 keys with K > 0', n_k, len(cdd2), (15, 85),
             'test --cdd2; K > 0 is the extra-DM-bit path')

    gpfk = keys['GpuPeakFindingKernel']
    rep.rate('peak-finding keys with K > 0', sum(1 for k in gpfk if k['K'] > 0), len(gpfk),
             (15, 85), 'test --gpfk, test --pfwr')

    # THE "45 UNREACHABLE KERNELS" ROW. make_random() draws its base cdd2 key only from those
    # with dd_rank <= max_stage2_rank = (max_toplevel_rank+1)/2, so a config-driven test can
    # never reach the rest -- however many iterations it runs, and whatever else is randomized.
    # Reported at the caps callers actually pass. Note 7 and 8 read the same, as do 9 and 10:
    # the cap enters only through max_stage2_rank = (m+1)/2, so an odd cap is an exact alias
    # for the even one above it.
    for m in (6, 7, 8, 9, 10, 12):
        reach = sum(1 for k in cdd2 if k['dd_rank'] <= (m + 1) // 2)
        rep.rate(f'cdd2 keys a config can reach at max_toplevel_rank={m}',
                 reach, len(cdd2), (5, 100), _CAP_CONSUMER[m])

    atomic_print('')


####################################################################################################
#
# Section C: varmap.tests._random_config(), the varmap suite's own wrapper.


def _sec_varmap_config(rep, ndraw, nstraddle):
    """Coverage rows for varmap.tests._random_config(), the varmap suite's config wrapper.

    _random_config() is make_random() plus a SIZE FLOOR and a drawn gpu_valid, and both move
    the population enough that it needs its own section rather than a row under A.
    """

    from ..varmap.tests import _random_config, _rng

    rep.section('varmap.tests._random_config()',
                subtitle=f'{ndraw} draws (max_toplevel_rank=7, max_early_triggers=2,'
                         f' gpu_valid drawn, nalpha floor 32)',
                consumer='test --varmap: every test outside run_once() draws its geometry here')

    consumer = 'test --varmap'
    rng = _rng()
    configs = [_random_config(rng) for _ in range(ndraw)]

    # The size floor lifts npri and the early-trigger rate relative to a bare make_random()
    # at the same cap, and drawing gpu_valid mixes the two disjoint corners -- so these bands
    # are not the ones in section A even where the row is.
    _draw_config_rows(rep, configs, consumer,
                      dict(early=(10, 70), r0=(5, 60), K=(20, 100), mib=(0.0, 64.0)))

    # The non-contiguous multiplet map is the only case where a wrong gather is visible at
    # all -- with a prefix map an off-by-one moves nothing. It is defined only on configs that
    # HAVE an early trigger, so it is reported against that count: a low absolute rate then
    # reads as "few early triggers" or "few of them clamp", which are different problems.
    n_early, n_nc, n_pairs, n_nc_pairs = 0, 0, 0, 0
    for config in configs:
        nets = [int(pt.num_early_triggers) for pt in config.primary_trees]
        if max(nets) == 0:
            continue
        n_early += 1
        plan, found = _plan(config), False
        for g in range(int(config.num_primary_trees)):
            iparent = int(plan.dedispersion_tree_index(g, 0))
            for e in range(1, nets[g] + 1):
                ichild = int(plan.dedispersion_tree_index(g, e))
                m_map = np.asarray(plan.m_index_mapping(iparent, ichild))
                n_pairs += 1
                if not np.array_equal(m_map, np.arange(m_map.size)):
                    n_nc_pairs += 1
                    found = True
        n_nc += int(found)

    rep.rate('non-contiguous multiplet map, given an early trigger', n_nc, n_early, (2, 80),
             consumer)
    rep.note(f'over {n_pairs} (parent, child) pairs, {n_nc_pairs} non-contiguous')

    # The straddle row costs an SdPlan per config, orders of magnitude more than a draw, so
    # it is measured on a subsample and reported against that count.
    n_str, n_tot = _straddle_rate(configs[:nstraddle])
    rep.rate('a straddled (channel, subband) entry', n_str, n_tot, (3, 90),
             'test --varmap, fast_varmap.test_cpp_detrender_free')
    atomic_print('')


def _straddle_rate(configs):
    """Returns (n_with_a_straddle, n_examined).

    Its own function because it is the one statistic in section C that costs real work.
    """

    import contextlib
    import io

    from ..varmap.detrender_free import SdPlan

    n = 0
    for config in configs:
        with contextlib.redirect_stdout(io.StringIO()):
            n += int(int(SdPlan(config).stats['n_straddled']) > 0)
    return n, len(configs)


####################################################################################################
#
# Section D: the brute-force sweep draws.


def _sec_sweep(rep, ncase):
    """Acceptance rates for the sweep tests' rejection loops.

    THE ONE THING NOTHING ELSE MEASURES. Each of these loops draws a config, builds a full
    DedispersionPlan inside _SweepGeometry to price it, and discards it if it is over budget --
    so a filter that has quietly tightened costs plan builds, and one that has gone to zero
    raises rather than hangs but only after max_attempts. The rates live in comments today,
    which is exactly where a measured number goes stale.

    Only the draw that is a NAMED FUNCTION is reported. test_varmap_vs_sweep and
    test_sweep_column_norms_random build their arguments inline, so there is nothing to call;
    factoring them out is what it would take to add them here.

    THE ONE SECTION THAT NEEDS A GPU: _SweepGeometry builds a full DedispersionPlan, and the
    acceptance rate is defined by a cost model evaluated on it. Skipped without a device.
    """

    from ..varmap.tests import _draw_gpu_vs_cpu_case, _rng

    rep.section('varmap.tests: the sweep rejection loops',
                subtitle=f'{ncase} accepted cases each (every attempt builds a DedispersionPlan)',
                consumer='test --varmap: test_sweep_gpu_vs_cpu_random')

    # Skip only when there is no device. Anything else the draws raise is a bug, and must
    # propagate rather than be reported as a skip.
    try:
        ndev = int(ksgpu.get_cuda_num_devices())
    except Exception:
        ndev = 0
    if ndev == 0:
        rep.note('SKIPPED: no CUDA device')
        atomic_print('')
        return

    rng = _rng()

    for (label, fn, band, consumer) in [
        ('_draw_gpu_vs_cpu_case', lambda: _draw_gpu_vs_cpu_case(rng=rng)[2], (20, 100),
         'test_sweep_gpu_vs_cpu_random'),
    ]:
        t0 = time.time()
        attempts = [fn() for _ in range(ncase)]
        dt = time.time() - t0
        rep.rate(f'{label}: acceptance', ncase, sum(attempts), band, consumer)
        rep.dist(f'{label}: attempts per case', attempts, ('max', 1, 500),
                 'a case near max_attempts is one filter tightening from raising',
                 fmt='{:.0f}')
        rep.note(f'{dt / ncase * 1e3:.0f} ms per accepted case')
    atomic_print('')


####################################################################################################
#
# Entry point.


_SECTIONS = ('config', 'reg', 'varmap', 'pipe', 'vibe', 'cfrb')


def _joint_fit_kernels(rep, rng, nwin, nlarge, tests):
    """The records of check_kernels() of transforms with a joint spline fit.

    'tests' is a list of (test module, name of the transform, kinds of extra rows)."""
    from ..vibe_coded import joint_fit_testutils as jft

    for (mod, name, extra) in tests:
        flag = '--vibe' if ('vibe_coded' in mod.__name__) else '--cfrb'
        rep.section(f'{".".join(mod.__name__.split(".")[-2:])}: check_kernels()', subtitle=f'the windows of {nwin} streams through the kernels, and of {nlarge} large ones',
                    consumer=f'test {flag}: {name} against its numpy reference')
        streams = []
        for _ in range(nwin):
            streams.append([])
            mod.check_kernels(rng, measure=streams[-1])
        recs = sum(streams, [])
        (n, nfits) = (len(recs), len(recs[0]['well']))
        rate = lambda label, f, band, why: rep.rate(label, sum(bool(f(r)) for r in recs), n, band, why)
        for i in range(nfits):
            rate(f'fit {i+1} is compared', lambda r: r['well'][i] and not r['fail'][:i+1].any(), ((25 if (name == 'CautiousDetrender') else 40, 85), (25, 80))[i],
                 'the window is well constrained, and the fit has not failed')
        rate('the same for fit 1, with a lookback', lambda r: r['well'][0] and r['lookback'] and not r['fail'][0], (12, 60), 'the persistent state')
        rate('well constrained, after a failure in the chunk before', lambda r: r['well'][0] and (r['k'] > 0) and not r['lookback'], (0.5, 15), 'fitted without a lookback')
        rate('NaN or infinity at a good sample', lambda r: not r['finite'], (3, 25), 'the fit must fail')
        rate('a fit really fails, on finite data', lambda r: r['finite'] and r['failed'].any(), (2, 30), '')
        rate('well constrained and flagged', lambda r: any(w and f for (w, f) in zip(r['well'], r['flags'])), (3, 35), 'a slow fit: the tolerance depends on the number of iterations')
        rate('must converge', lambda r: all(r['must_converge']), (5, 60), 'a flag is then an error')
        mixed = sum(any(len({r['fail'].any() for r in stream if r['k'] == k}) == 2 for k in range(jft.STREAM_NCHUNKS)) for stream in streams)
        rep.rate('streams in which only some beams fail in a launch', mixed, nwin, (3, 40), 'a failure must not touch the other beams')
        if 'slow' in extra:
            rate('more than 16 iterations', lambda r: r['iterations'].max() > 16, (0.5, 12), 'above the limit without weights')
        if 'two fits' in extra:
            rate('fit 2 alone really fails', lambda r: (r['failed'][0] == 0) and (r['failed'][1] > 0), (0.3, 10), 'after a good fit 1')
        if 'floored' in extra:
            rate('a channel at the variance floor', lambda r: r['floored'] > 0, (60, 98) if (name == 'CautiousDetrender') else (35, 75), 'the variances V and Nhat differ')
        if 'V = 0' in extra:
            rate('V > 0 in the whole chunk', lambda r: r['v_zero'] == 0, (10, 50), 'only the RFI mask matters')
            rate('V = 0 in 1 to 50% of the chunk', lambda r: 0.01 <= r['v_zero'] <= 0.5, (25, 75), 'these vbins count as masked')
            rate('V = 0 in the whole chunk', lambda r: r['v_zero'] == 1, (2, 25), 'there is no typical V, and the output is noise')
        recs = []
        for _ in range(nlarge):
            mod.check_kernels(rng, large=True, measure=recs)
        for i in range(nfits):
            rep.rate(f'large windows: fit {i+1} is compared', sum(r['well'][i] and not r['fail'][:i+1].any() for r in recs), len(recs), (30, 100), '')


def _sec_pipeline(rep, ndraw):
    from . import test_pipeline as ppt
    from .pipeline_testutils import default_rng, random_batches, random_good_samples, random_nt_postpadding
    from .utils import random_streams

    rng = default_rng()

    # ---- The random RFI mask

    rep.section('pipeline_testutils.random_good_samples()',
                subtitle=f'{ndraw} draws of random_good_samples() at a random shape',
                consumer='test --pipe --vibe --cfrb: every test of a kernel that takes a bit-packed RFI mask')

    array_good, array_masked, time_masked, chan_masked = 0, 0, 0, 0
    row_good, row_masked, row_sparse, word_mixed, nrows, nwords = 0, 0, 0, 0, 0, 0

    for _ in range(ndraw):
        shape = (int(rng.integers(1, 4)), int(rng.integers(4, 65)), 32 * int(rng.integers(1, 33)))
        good = random_good_samples(rng, *shape)
        array_good += good.all()
        array_masked += not good.any()

        ngood = good.sum(axis=2)                     # shape (nbeams, nfreq_coarse)
        nrows += ngood.size
        row_good += int(np.sum(ngood == shape[2]))
        row_masked += int(np.sum(ngood == 0))
        row_sparse += int(np.sum((ngood > 0) & (ngood <= 4)))

        wgood = good.reshape(shape[:2] + (-1, 32)).sum(axis=3)
        nwords += wgood.size
        word_mixed += int(np.sum((wgood > 0) & (wgood < 32)))

        dead_t = ~good.any(axis=1)                   # shape (nbeams, ntime)
        time_masked += bool(np.any(dead_t.any(axis=1) & ~dead_t.all(axis=1)))
        dead_f = (ngood == 0)
        pairs = dead_f[:, 1:] & dead_f[:, :-1]
        chan_masked += bool(np.any(pairs.any(axis=1) & ~dead_f.all(axis=1)))

    rep.rate('every sample good', array_good, ndraw, (0.4, 10), 'the kernel must then change nothing')
    rep.rate('every sample masked', array_masked, ndraw, (0.4, 10), 'no statistic anywhere')
    rep.rate('rows with every sample good', row_good, nrows, (10, 35), 'the most common row in real data')
    rep.rate('rows with every sample masked', row_masked, nrows, (10, 35), 'rows with no statistic')
    rep.rate('rows with 1 to 4 good samples', row_sparse, nrows, (1, 15),
             'rows with too little data to fit, or with a zero variance')
    rep.rate('words with both good and masked samples', word_mixed, nwords, (15, 60),
             'the order of the bits in a word')
    rep.rate('some time sample masked in every channel', time_masked, ndraw, (25, 70),
             'a statistic along frequency with no data')
    rep.rate('two or more consecutive channels masked', chan_masked, ndraw, (30, 85),
             'a frequency range with no data, as a bad-channel mask makes')

    # ---- Several batches of beams in one PipelineContext

    rep.section('pipeline_testutils: batches of beams', subtitle=f'{ndraw} draws of random_batches() + random_streams()',
                consumer='test --pipe: test_pipeline_context and other tests with several batches')

    one, race = 0, 0
    for _ in range(ndraw):
        (nbatches, active) = random_batches(rng)
        ids = [s.ptr for s in random_streams(rng, active)[0]]
        one += (nbatches == 1)
        race += any(ids[n % active] != ids[(n + nbatches) % active] for n in range(active))

    rep.rate('one batch', one, ndraw, (8, 30), 'the case of all drivers that process one beam')
    rep.rate('consecutive chunks of a batch on different streams', race, ndraw, (8, 30),
             'PipelineContext: needs the wait for the last launch of the same batch')

    # ---- The time geometry (nt_unpadded, nt_postpadding) of the tests of the containers and the extractor

    rep.section('pipeline time geometry draws (nt_unpadded U, nt_postpadding P)',
                subtitle=f'{ndraw} draws each of test_pipeline.random_time_geometry(), pipeline_testutils.random_nt_postpadding()',
                consumer='test --pipe: test_pipeline, test_rfi_mask_extractor')

    pipe_p0, pipe_long, ext_p0 = 0, 0, 0
    for _ in range(ndraw):
        (U, P) = ppt.random_time_geometry(rng)
        pipe_p0 += (P == 0)
        pipe_long += (P > U)
        ext_p0 += (random_nt_postpadding(rng) == 0)

    rep.rate('test_pipeline: P = 0', pipe_p0, ndraw, (35, 65), 'the chunk alone, as in pipeline_fake_bonsai_original.yml')
    rep.rate('test_pipeline: P > 0', ndraw - pipe_p0, ndraw, (35, 65),
             "the containers' plumbing of the postpadding (RfiMaskPipeline's downsampled scratch)")
    # 1/12 by construction (U = 32 and P = 64), so 17 of 200 on average: a band starting at 1%
    # catches the draw disappearing without tripping on chance.
    rep.rate('test_pipeline: P > U', pipe_long, ndraw, (1, 20), 'a postpadding longer than the chunk')
    rep.rate('test_rfi_mask_extractor: P = 0', ext_p0, ndraw, (35, 65), 'the whole array is copied')
    rep.rate('test_rfi_mask_extractor: P > 0', ndraw - ext_p0, ndraw, (35, 65),
             'the extractor must copy the chunk only')


def _sec_vibe_coded(rep, ndraw):
    from .pipeline_testutils import default_rng

    rng = default_rng()

    # ---- GpuWrmsKernel

    from ..vibe_coded import test_wrms_kernel as wr
    from ..vibe_coded import ReferenceWrmsKernel

    rep.section('vibe_coded.test_wrms_kernel randomization',
                subtitle=f'{ndraw} draws of random_config() + random_arrays()',
                consumer='test --vibe: GpuWrmsKernel against ReferenceWrmsKernel')

    shared, refined, twopass = 0, 0, 0
    any_dead, any_clipped = 0, 0
    dead_frac = []

    for _ in range(ndraw):
        (L, R, niter, iter_sigma, two_pass, _tpb) = wr.random_config(rng)
        (I, W) = wr.random_arrays(rng, R, L)

        shared += (L <= wr.L_SHARED_MAX)
        refined += (niter > 1)
        twopass += bool(two_pass)

        (mean, var) = ReferenceWrmsKernel(1, iter_sigma, two_pass).apply(I, W)
        frac = float(np.mean(var <= 0))
        dead_frac.append(frac)
        any_dead += (frac > 0)

        # Does the first refinement actually discard anything? On clean Gaussian data a
        # 2-6 sigma clip discards nothing, so without injected outliers every niter > 1
        # draw would silently test the same thing as niter = 1.
        ok = var > 0
        if ok.any():
            d = np.abs(I[ok].astype(np.float64) - mean[ok][:, None])
            any_clipped += bool(np.any(d >= (iter_sigma * np.sqrt(var[ok]))[:, None]))

    rep.rate('shared-memory path', shared, ndraw, (50, 90),
             'the fast path: row staged on-chip, input read once')
    rep.rate('global-memory path', ndraw - shared, ndraw, (10, 50),
             "the axis='none' path: row re-read once per refinement")
    rep.rate('niter > 1 (refinements run)', refined, ndraw, (55, 90),
             'test_wrms_kernel: the inductive branch, and the only user of iter_sigma')
    rep.rate('two_pass', twopass, ndraw, (30, 70),
             'the stabler first pass; its absence is what makes the variance cancel')

    # The validity cutoffs are the kernel's sharpest decision and the reason the test
    # brackets at all. If random_arrays() ever stops drawing degenerate rows, this
    # collapses and the bracketing silently stops being exercised.
    rep.rate('>= 1 row with no usable statistic', any_dead, ndraw, (40, 100),
             'test_wrms_kernel: the eps_2/eps_3 variance cutoffs, and the dead-row check')
    rep.rate('first refinement discards something', any_clipped, ndraw, (40, 100),
             'test_wrms_kernel: without this, niter > 1 tests nothing that niter = 1 does not')
    rep.dist('fraction of rows with no statistic', dead_frac, ('p90', 0.001, 1.0),
             'test_wrms_kernel', fmt='{:.3g}')

    (shared, at_threshold) = (0, 0)
    for _ in range(ndraw):
        L = wr.random_masked_config(rng)[0]
        shared += (L <= wr.L_SHARED_MAX)
        at_threshold += (abs(L - wr.L_SHARED_MAX) < 32)

    rep.rate('random_masked_config(): shared-memory path', shared, ndraw, (45, 85), 'test_wrms_kernel_masked: both paths')
    rep.rate('random_masked_config(): L next to the threshold', at_threshold, ndraw, (3, 20), 'both values of L, on the two sides of it')

    # ---- GpuNestedBoxClipper

    from ..vibe_coded import test_nested_box_clipper as nbt
    from ..vibe_coded import ReferenceNestedBoxClipper

    rep.section('vibe_coded.test_nested_box_clipper randomization',
                subtitle=f'{ndraw} draws of random_clipper(), and streams of random_chunk(), run through the reference',
                consumer='test --vibe: GpuNestedBoxClipper against ReferenceNestedBoxClipper')

    has_lags, has_memory, two_cells, small_boxes, leftover = 0, 0, 0, 0, 0
    some_masked, none_masked, memory_mixed = 0, 0, 0

    for _ in range(ndraw):
        (a, nchunks) = nbt.random_clipper(rng)
        (B, F, _, U, P) = a['geometry']
        T = U + P
        (outer, inner) = (a['outer'], a['inner'])
        has_lags += (a['lags'] is not None)
        has_memory += (a['memory'] is not None)
        two_cells += (inner[0] == outer[0]) or (inner[1] == outer[1])
        small_boxes += (outer[1] < 64)
        leftover += (T % (outer[1] // 2)) != 0

        # The same data with and without the memory.
        box_args = (U, outer, inner, a['sigma'], a['lags'])
        ref = ReferenceNestedBoxClipper(*box_args, a['memory'], a['dt_sample'])
        ref0 = ReferenceNestedBoxClipper(*box_args)
        state = ref.new_state(B, F)
        gain = nbt.random_gain(rng, B, F)
        (ngood, nmasked, nflagged) = (0, 0, 0)
        for _ in range(nchunks):
            (x, good) = nbt.random_chunk(rng, B, F, T, gain)
            (out, state) = ref.apply(x, good, state)
            ngood += int(good.sum())
            nmasked += int((good & ~out).sum())
            nflagged += int((good & ~ref0.apply(x, good)[0]).sum())
        some_masked += (0 < nmasked < ngood)
        none_masked += (nmasked == 0)
        memory_mixed += (a['memory'] is not None) and (0 < nmasked < nflagged)

    rep.rate('lags', has_lags, ndraw, (25, 65), 'the products of inner boxes at different times')
    rep.rate('memory', has_memory, ndraw, (35, 65), 'state that is kept from chunk to chunk')
    rep.rate('some good samples masked, but not all', some_masked, ndraw, (45, 95), 'the case with both decisions')
    rep.rate('nothing masked', none_masked, ndraw, (3, 50), 'the ordinary case in clean data')
    rep.rate('memory: some of the flags are ignored', memory_mixed, has_memory, (25, 90),
             'the running average is above the threshold only later in the stream, or in a part of the band')
    rep.rate('an inner box as large as the outer one, along an axis', two_cells, ndraw, (20, 80),
             'an inner box is then two cells, since outer boxes overlap by half')
    rep.rate('outer box shorter than 64 samples', small_boxes, ndraw, (15, 65), 'several half boxes in a mask word')
    rep.rate('samples after the last half box', leftover, ndraw, (5, 50), 'they are not masked')

    # ---- The random configs for ChimeDedisperser. Its unweighted_dd_variance needs weight cells of multiples of 32 samples

    from ..vibe_coded import test_chime_dedisperser as cddt
    from ..pirate_pybind11 import DedispersionPlan

    rep.section('vibe_coded.test_chime_dedisperser: _draw_config(), _draw_variance_config()', subtitle=f'{ndraw} draws each',
                consumer='test --vibe: test_chime_dedisperser_random(); test_unweighted_dd_variance()')
    configs = [cddt._draw_config(rng)[0] for _ in range(ndraw)]
    small = [cddt.small_weight_cells(c) for c in configs]
    rep.rate('_draw_config: a weight cell that is not a multiple of 32 samples', sum(small), ndraw, (6, 30), 'a ChimeDedisperser without unweighted_dd_variance')
    nhost = sum(int(DedispersionPlan(c).mega_ringbuf.host_global_nseg) > 0 for c in configs)
    rep.rate('_draw_config: a part of the ring buffer is on the host', nhost, ndraw, (20, 70), 'copies between GPU and host')
    draws = [DedispersionPlan(cddt._draw_variance_config(rng)[0], mega_ringbuf=False, gpu_kernels=False).trees for _ in range(ndraw)]
    cells = [[(int(t.nt_ds) // int(t.nt_wt), t) for t in trees] for trees in draws]
    for (label, f, band, why) in (('a cell of 32 samples', lambda n, t: n == 32, (25, 75), 'the shortest that is possible'),
                                  ('a cell shorter than the longest profile', lambda n, t: n < 2 * t.primary_tree.max_width, (4, 35), 'it reaches back over more than one cell'),
                                  ('a cell of the whole chunk', lambda n, t: t.nt_wt == 1, (5, 40), 'no time dependence'),
                                  ('5 or more cells per chunk', lambda n, t: t.nt_wt >= 5, (45, 95), 'the order of the cells'),
                                  ('subbands, and several DM cells', lambda n, t: (t.frequency_subbands.N > 1) and (t.ndm_wt > 1), (25, 80), 'the map from rows to weights')):
        rep.rate(f'_draw_variance_config: in some tree, {label}', sum(any(f(n, t) for (n, t) in x) for x in cells), ndraw, band, why)

    # ---- The joint spline fit, and the transforms that use it. Many rows need the kernels on the GPU, and a fit in float64: the tests'
    # own check functions make a record of every comparison.

    from ..vibe_coded import joint_fit_testutils as jft
    from ..vibe_coded import test_cautious_detrender as cdt
    from ..vibe_coded import test_joint_detrender as jdt
    from ..vibe_coded import test_joint_spline_fit as jsft

    rep.section('vibe_coded.joint_fit_testutils: random_geometry(), random_stream()', subtitle=f'{ndraw} draws',
                consumer='test --vibe: check_stream(), for every transform with a joint spline fit')
    streams = [jft.random_stream(rng, nfits=2, noise=(i % 2 == 0)) for i in range(ndraw)]
    geometries = [s.geometry for s in streams]
    rep.rate('nfreq_coarse = nfreq', sum(C == F for (B, F, C, U, P, h, nf) in geometries), ndraw, (30, 70), 'the kernels for one channel per mask channel, as in the RFI removal')
    rep.rate('nt_node = 64', sum(g[5] == 64 for g in geometries), ndraw, (20, 50), 'a second node spacing below 128')
    rep.rate('nt_node = 128', sum(g[5] == 128 for g in geometries), ndraw, (7, 25), 'the kernels\' path for the node spacings in production')
    rep.rate('2 or more beams', sum(g[0] > 1 for g in geometries), ndraw, (35, 65), 'beams with different masks in one launch')
    rep.rate('nfreq_intervals >= 5', sum(g[6] >= 5 for g in geometries), ndraw, (15, 45), 'up to the kernels\' 7 (production: 6)')
    for (kind, band) in zip(jft.MASK_KINDS, ((30, 60), (10, 30), (3, 15), (3, 15), (3, 15), (3, 15), (1, 12))):
        rep.rate(f'mask of beam 0: {kind}', sum(s.kinds[0] == kind for s in streams), ndraw, band, '')
    rep.rate('a fit made to fail', sum(s.fail.any() for s in streams), ndraw, (12, 40), 'what follows a failure')
    rep.rate('a limit of 1 or 2 iterations', sum(s.max_iterations > 0 for s in streams), ndraw, (10, 32), 'fits really fail, or are only flagged')
    rep.rate('t0 = 0', sum(s.t0 == 0 for s in streams), ndraw, (7, 25), 'a lookback before the time origin')
    in_two = [any(not np.isfinite(s.data[b, :, k*s.geometry[3]:k*s.geometry[3] + s.geometry[4]]).all() for b in range(s.geometry[0]) for k in (1, 2)) for s in streams]
    rep.rate('NaN or infinity in the postpadding of one chunk and in the next one', sum(in_two), ndraw, (3, 25), 'both chunks fail, if the masks keep it')

    big = [jft.random_geometry(rng, large=True) for _ in range(ndraw)]
    rep.rate('large: window > 1024 samples, nfreq > 256, nt_node > 128', sum((h + U + P > 1024) and (F > 256) and (h > 128) for (B, F, C, U, P, h, nf) in big), ndraw, (100, 100),
             'the second thread block of every kernel in time and frequency; more than 32 mask words (vbins)')
    rep.rate('large: nfreq not a multiple of 256', sum((g[1] % 256) > 0 for g in big), ndraw, (100, 100), 'a last thread block that is not full')
    rep.rate('large: nfreq > 1000', sum(g[1] > 1000 for g in big), ndraw, (10, 35), '')

    nwin = max(1, ndraw // 5)
    nlarge = max(1, ndraw // 50)
    _joint_fit_kernels(rep, rng, nwin, nlarge, ((jdt, 'JointDetrender', ('slow',)), (cdt, 'CautiousDetrender', ('floored', 'V = 0'))))

    rep.section('vibe_coded.test_joint_spline_fit: check_against_exact_fit(), check_hard_masks(), check_solver_info()',
                subtitle=f'{nwin} draws with weights and {nwin} without; {nwin} hard masks; {nwin} fits that stop after 1 or 2 iterations',
                consumer='test --vibe: test_joint_spline_fit')
    for (weighted, what) in ((False, 'no weights'), (True, 'weights')):
        recs = []
        for _ in range(nwin):
            jsft.check_against_exact_fit(rng, weighted, measure=recs)
        well = [r for r in recs if r['well']]
        rep.rate(f'{what}: windows well constrained', len(well), len(recs), (45, 95), 'compared with the exact fits')
        rep.rate(f'{what}: 7 to 15 node intervals, and well constrained', sum(r['is_long'] for r in well), len(recs), (5, 35), 'the longest windows')
        rep.rate(f'{what}: not well constrained, but converged', sum('orthogonal' in r for r in recs), len(recs), (3, 40), 'only orthogonality to the frequency splines is checked')
        rep.rate(f'{what}: the joint and the sequential fit differ by more than the tolerance',
                 sum(r['difference'] > r['tol'] for r in well), len(recs), (20, 85), 'masks and weights that tell the two apart')
    recs = []
    for _ in range(nwin):
        jsft.check_hard_masks(rng, measure=recs)
    rep.rate('hard mask: variance checked (64 or more beams of noise have converged)', sum(r['nconverged'] >= 64 for r in recs), len(recs), (40, 100), '')
    rep.rate('hard mask: some beams have not converged', sum(r['flagged'] for r in recs), len(recs), (15, 95), '')
    recs = []
    for _ in range(nwin):
        jsft.check_solver_info(rng, measure=recs)
    rep.rate('1 or 2 iterations: the fit has failed', sum(r['failed'] for r in recs), len(recs), (50, 95), 'its residual is returned all the same')

    # ---- The variance estimator (test_intensity_variance_estimator)

    from ..vibe_coded import test_intensity_variance_estimator as ivt

    rep.section('vibe_coded.test_intensity_variance_estimator: random_estimator_stream(), check_estimator_stream()',
                subtitle=f'the chunks of {nwin} streams through the kernels', consumer='test --vibe: test_intensity_variance_estimator')
    recs = []
    for _ in range(nwin):
        ivt.check_estimator_stream(ivt.random_estimator_stream(rng), measure=recs)
    rep.rate('no usable V at all', sum(r['empty'] for r in recs), len(recs), (3, 35), 'V = 0, and no medians')
    rep.rate('V > 0 before the test for dead channels, in more than half of the vbins', sum(r['usable'] > 0.5 for r in recs), len(recs), (15, 60), 'ordinary data')
    rep.rate('a vbin with good samples and V = 0', sum(r['sigma_rule'] for r in recs), len(recs), (60, 98), 'the relative error is above max_sigma')
    rep.rate('V is the lowest possible value somewhere', sum(r['limited'] for r in recs), len(recs), (55, 97), 'instead of the line')
    rep.rate('a vbin below the local limit', sum(r['local_rule'] for r in recs), len(recs), (35, 85), 'a dead channel: V is set to 0')
    rep.rate('a vbin below the limit of the band only', sum(r['band_rule'] for r in recs), len(recs), (8, 45), 'the same')
    rep.rate('more than 1% of the vbins not compared', sum(r['skipped'] > 0.01 for r in recs), len(recs), (0, 20),
             'sigma is at the threshold')



def _sec_chimefrb(rep, ndraw):
    from .pipeline_testutils import default_rng, random_good_samples

    rng = default_rng()

    # ---- The random files for an RFI mask at the coarse frequency resolution

    from ..chimefrb.test_msgpack_file import make_random_file

    rep.section('chimefrb.test_msgpack_file.make_random_file(coarse_missing=True)',
                subtitle=f'{ndraw} draws. A fine channel is missing at a time sample if the data are 0 or 255',
                consumer='test --cfrb: ChimeDequantizationKernel, which masks a coarse channel if any of its fine'
                         ' channels is missing')

    none, one, some, full, ncells, nmulti = 0, 0, 0, 0, 0, 0
    words_good, nwords, partial_tile, single, odd = 0, 0, 0, 0, 0

    for _ in range(ndraw):
        c = make_random_file(coarse_missing=True)
        missing = (c.data == 0) | (c.data == 255)
        nmiss = missing.reshape(c.nfreq_coarse, c.nupfreq, c.nt).sum(axis=1)      # (nfreq_coarse, nt)

        ncells += nmiss.size
        none += int(np.sum(nmiss == 0))
        full += int(np.sum(nmiss == c.nupfreq))
        if c.nupfreq > 2:
            nmulti += nmiss.size
            one += int(np.sum(nmiss == 1))
            some += int(np.sum((nmiss > 1) & (nmiss < c.nupfreq)))

        good_words = (nmiss == 0).reshape(c.nfreq_coarse, -1, 32).all(axis=2)
        nwords += good_words.size
        words_good += int(good_words.sum())
        partial_tile += (c.nt % 128) != 0
        single += (c.nupfreq == 1)
        odd += (c.nupfreq > 1) and (c.nupfreq % 2 == 1)

    rep.rate('coarse samples: no fine channel missing', none, ncells, (25, 60), 'a good sample of the mask')
    rep.rate('coarse samples: all fine channels missing', full, ncells, (20, 60), 'almost all masked samples in real data')
    rep.rate('coarse samples: one missing (nupfreq > 2)', one, nmulti, (5, 25), 'masked because of one fine channel')
    rep.rate('coarse samples: several, not all (nupfreq > 2)', some, nmulti, (5, 25), 'masked because of some fine channels')
    rep.rate('mask words with no masked sample', words_good, nwords, (4, 35), 'the most common word in real data')
    rep.rate('nt not a multiple of 128', partial_tile, ndraw, (50, 90), 'the last tile of a row is not full')
    rep.rate('nupfreq = 1', single, ndraw, (2, 15), 'one fine channel per coarse channel')
    rep.rate('nupfreq odd and > 1', odd, ndraw, (25, 65), 'nupfreq is 16 in real data')

    # ---- GpuWiDownsamplingKernel

    from ..chimefrb import test_wi_downsampling_kernel as wd

    rep.section('chimefrb.test_wi_downsampling_kernel randomization',
                subtitle=f'{ndraw} draws of random_config() + random_geometry() + random_arrays()',
                consumer='test --cfrb: GpuWiDownsamplingKernel against ReferenceWiDownsamplingKernel')

    production, transposed, strided = 0, 0, 0
    any_masked, all_masked, none_masked = 0, 0, 0
    masked_frac = []

    for _ in range(ndraw):
        (Df, Dt, transpose) = wd.random_config(rng)
        (B, F, T) = wd.random_geometry(rng, Df, Dt)
        (_, w) = wd.random_arrays(rng, B, F, T)

        production += (Df, Dt, transpose) in wd.PRODUCTION_CONFIGS
        transposed += bool(transpose)
        strided += (Dt > 1)

        # Downsampled weights, which is all the out_w <= 0 branch depends on.
        out_w = w.reshape(B, F//Df, Df, T//Dt, Dt).sum(axis=(2, 4))
        frac = float(np.mean(out_w <= 0))
        masked_frac.append(frac)
        any_masked += (frac > 0)
        all_masked += (frac == 1)
        none_masked += (frac == 0)

    rep.rate('config drawn from the production four', production, ndraw, (50, 90),
             'spends most iterations on the (Df,Dt,transpose) the port will actually use')
    rep.rate('transpose', transposed, ndraw, (30, 70),
             'the shared-memory staging path, and the swapaxes structural check')
    rep.rate('Dt > 1 (strided per-lane read)', strided, ndraw, (25, 70),
             'the access pattern the kernel design was least sure of')

    # The guarded divide (out_i = 0 where the cell has no weight) is the kernel's only
    # branch, so a draw with no fully-masked cell tests it not at all. This row is the
    # tripwire on that: if random_arrays() ever stops drawing low unmask probabilities,
    # it collapses to zero and the branch silently stops being covered.
    rep.rate('>= 1 fully-masked output cell', any_masked, ndraw, (25, 85),
             'test_wi_downsampling_kernel: the out_w <= 0 branch (out_i is 0, not a NaN)')
    rep.rate('every cell masked (all-zero weights)', all_masked, ndraw, (1, 30),
             'the degenerate extreme: whole output is zero')
    rep.rate('no cell masked', none_masked, ndraw, (15, 75),
             'the ordinary case, which must stay the common one')
    rep.dist('fraction of cells fully masked', masked_frac, ('p90', 0.001, 1.0),
             'test_wi_downsampling_kernel', fmt='{:.3g}')

    (odd_r, split_mask, split_word) = (0, 0, 0)
    for _ in range(ndraw):
        (Df, Dt, _, F, _, nfreq_coarse) = wd.random_masked_config(rng)
        r = F // nfreq_coarse
        odd_r += (r & (r - 1)) != 0
        split_mask += (r % Df) != 0                  # some cell has several mask channels
        split_word += (32 % Dt) != 0                 # some cell crosses a word boundary

    rep.rate('random_masked_config(): r not a power of two', odd_r, ndraw, (4, 40), 'r = F/nfreq_coarse is any divisor of F')
    rep.rate('random_masked_config(): a cell covers several mask channels', split_mask, ndraw, (15, 60),
             'the mask channel then changes inside the loop over a cell')
    rep.rate('random_masked_config(): a cell crosses a word boundary', split_word, ndraw, (4, 30),
             'only at Dt = 3 or 5, which is only drawn off the production menu')

    # ---- GpuIntensityClipper

    from ..chimefrb import test_intensity_clipper as ict
    from ..vibe_coded import test_wrms_kernel as wr
    from ..vibe_coded import ReferenceWrmsKernel
    from ..chimefrb import ReferenceWiDownsamplingKernel
    from ..chimefrb.ReferenceIntensityClipper import intensity_clip, wrms_view

    rep.section('chimefrb.test_intensity_clipper randomization',
                subtitle=f'{ndraw} draws of random_config() + random_geometry() + random_arrays()',
                consumer='test --cfrb: GpuIntensityClipper against ReferenceIntensityClipper')

    production, downsampled, refined, global_path, split_word = 0, 0, 0, 0, 0
    ic_cost = []
    per_axis = {'freq': 0, 'time': 0, 'none': 0}
    any_clipped, any_dead, sigma_differs = 0, 0, 0
    clip_frac = []

    for _ in range(ndraw):
        (axis, Df, Dt, niter, sigma, iter_sigma, two_pass, _w) = ict.random_config(rng)
        (B, F, T) = ict.random_geometry(rng, axis, Df, Dt)
        (I, good) = ict.random_arrays(rng, B, F, T)
        W = good.astype(np.float64)
        ic_cost.append(B * F * T)

        production += (axis, Df, Dt) in ict.PRODUCTION_CONFIGS
        per_axis[axis] += 1
        downsampled += (Df, Dt) != (1, 1)
        split_word += (32 % Dt) != 0
        refined += (niter > 1)
        sigma_differs += (abs(sigma - iter_sigma) > 0.5)

        # The three steps of the reference, at niter=1 (cheap, and enough to say which
        # corner cases the draw reaches). Done here rather than through
        # ReferenceIntensityClipper.apply() because this needs the variance as well as
        # the clipped weights.
        (i_ds, w_ds) = ReferenceWiDownsamplingKernel(Df, Dt, transpose=False).apply(I, W)
        (mean, var) = ReferenceWrmsKernel(1, iter_sigma, two_pass).apply(
            wrms_view(i_ds, axis), wrms_view(w_ds, axis))

        global_path += (var.shape[0] > 0) and (wrms_view(i_ds, axis).shape[1] > wr.L_SHARED_MAX)
        any_dead += bool(np.any(var <= 0))

        w_out = intensity_clip(i_ds, W, mean, var, sigma, axis, Df, Dt)
        nw = int(np.sum(W > 0))
        frac = float(np.sum((w_out == 0) & (W > 0))) / max(nw, 1)
        clip_frac.append(frac)
        any_clipped += (frac > 0)

    rep.rate('config drawn from the production four', production, ndraw, (40, 80),
             'spends most iterations on the (axis, Df, Dt) the port will actually use')
    for ax in ('freq', 'time', 'none'):
        label = f"axis={ax!r}"
        rep.rate(label, per_axis[ax], ndraw, (15, 55),
                 'all three axes must be sampled: they differ in the reshape and in'
                 ' which arrays get materialized')
    rep.rate('(Df,Dt) != (1,1) (downsampler runs)', downsampled, ndraw, (30, 75),
             'test_intensity_clipper: the Df/Dt write loop and the cell-uniformity check')
    rep.rate('a cell crosses a word boundary of an RFI mask', split_word, ndraw, (8, 40),
             'only at Dt = 3 or 5: rfi_mask_clear_cells() must then mask it in two words')
    rep.rate('niter > 1 (refinements run)', refined, ndraw, (40, 80),
             'the GPU-supplied-(mean,var) comparison is the only one that runs here')
    rep.rate('GpuWrmsKernel global-memory path', global_path, ndraw, (3, 40),
             "only axis='none' reaches it; random_geometry() straddles the threshold on"
             " purpose")
    rep.rate('sigma and iter_sigma differ by > 0.5', sigma_differs, ndraw, (55, 95),
             'a kernel that confused the two is invisible when they are drawn equal')

    # The tripwire on vacuity. A draw where the clip fires on nothing compares two
    # untouched masks and tests almost nothing, so this must stay high. It is
    # sensitive to the injected-outlier amplitudes in random_arrays(), which have to stay
    # clear of the rms they themselves inflate -- see the comment there.
    rep.rate('>= 1 good sample clipped', any_clipped, ndraw, (60, 100),
             'test_intensity_clipper: without this the comparison is vacuous')
    rep.rate('>= 1 row with no usable statistic', any_dead, ndraw, (30, 100),
             'the var == 0 path, where a whole row is masked')
    rep.dist('fraction of good samples clipped', clip_frac, ('p90', 0.001, 1.0),
             'test_intensity_clipper', fmt='{:.3g}')

    # THE COST TRIPWIRE. random_geometry() bounds the TILE counts, not their product, so the
    # size of the array the float64 reference runs on has a long tail -- and nothing else
    # here would notice it growing. MEASURED p50 7.4e4, p90 7.9e5, max 4.7e6. The band
    # leaves 3x over p90: enough that an ordinary geometry change does not trip it, tight
    # enough to catch one that makes the suite crawl.
    rep.dist('B * F * T (the reference array)', ic_cost, ('p90', 0, 2.5e6),
             'test_intensity_clipper: the float64 reference runs on every element',
             fmt='{:.3g}')


    # ---- GpuStdDevClipper

    from ..chimefrb import test_std_dev_clipper as sdt
    from ..chimefrb import ReferenceStdDevClipper
    from ..chimefrb.ReferenceStdDevClipper import clip_1d

    rep.section('chimefrb.test_std_dev_clipper randomization',
                subtitle=f'{ndraw} draws of random_config() + random_geometry() + random_arrays()',
                consumer='test --cfrb: GpuStdDevClipper against ReferenceStdDevClipper')

    production, per_axis, downsampled, twopass, low_sigma, split_word = 0, {}, 0, 0, 0, 0
    sd_cost = []
    any_clipped, any_beam_killed, any_rejected, samuelson, illcond = 0, 0, 0, 0, 0
    clip_frac = []

    for _ in range(ndraw):
        (axis, Df, Dt, sigma, two_pass, _w) = sdt.random_config(rng)
        (B, F, T) = sdt.random_geometry(rng, axis, Df, Dt)
        (I, good) = sdt.random_arrays(rng, B, F, T, axis, Df, Dt)
        W = good.astype(np.float64)
        sd_cost.append(B * F * T)

        production += (axis, Df, Dt) in sdt.PRODUCTION_CONFIGS
        per_axis[axis] = per_axis.get(axis, 0) + 1
        downsampled += (Df, Dt) != (1, 1)
        split_word += (32 % Dt) != 0
        twopass += bool(two_pass)
        low_sigma += (sigma < 2.5)

        # Stage 1 from the float64 reference, then stage 2: enough to say which corners the
        # draw reaches.
        (_, v) = ReferenceStdDevClipper(axis, sigma, Df, Dt, two_pass).variances(I, W)
        out = clip_1d(v, sigma)
        valid = (v > 0)
        n = valid.sum(axis=1)

        illcond += bool(sdt.ill_conditioned(v).any())
        any_rejected += bool((~valid).any())
        any_beam_killed += bool((n <= 1).any())
        samuelson += bool(((n >= 2) & (sigma >= np.sqrt(np.maximum(n - 1, 1)))).any())

        clipped = valid & (out == 0) & (n >= 2)[:, None]
        nv = int(valid[n >= 2].sum())
        clip_frac.append(float(clipped.sum()) / max(nv, 1))
        any_clipped += bool(clipped.any())

    rep.rate('config drawn from the production two', production, ndraw, (40, 85),
             "most iterations on (axis='time' or 'freq', (1,1)), which is all the chain uses")
    for ax in ('time', 'freq'):
        label = f"axis={ax!r}"
        rep.rate(label, per_axis.get(ax, 0), ndraw, (30, 70),
                 'both axes: they differ in the transpose and in which way rows are zeroed')
    rep.rate('(Df,Dt) != (1,1)', downsampled, ndraw, (15, 55),
             'the downsampler, and Df/Dt blocks in the apply')
    rep.rate('a cell crosses a word boundary of an RFI mask', split_word, ndraw, (6, 35),
             'only at Dt = 3 or 5: rfi_mask_clear_cells() must then mask it in two words')
    rep.rate('two_pass', twopass, ndraw, (30, 70), 'the stabler form of the stage-1 variance')
    rep.rate('sigma < 2.5', low_sigma, ndraw, (10, 35),
             'stage 2 clips a large fraction of rows, exercising the apply hard')

    # The vacuity tripwire: a draw in which stage 2 clips nothing tests stage 2 not at all.
    rep.rate('stage 2 clips >= 1 row', any_clipped, ndraw, (50, 100),
             'test_std_dev_clipper: without this, the sigma bracket is vacuous')
    # Wide on top: draws whose mask is all masked (a few percent, by random_arrays()'s design)
    # count here too, since every beam then has no valid row.
    rep.rate('>= 1 beam with at most one valid row', any_beam_killed, ndraw, (2, 45),
             'the whole-beam branch (the old code\'s acc0 < 1.5)')
    rep.rate('stage 1 rejects >= 1 row', any_rejected, ndraw, (30, 100),
             'the epsilon cutoffs, and the conditioning in the end-to-end check')
    rep.rate('some beam cannot clip (Samuelson)', samuelson, ndraw, (0, 15),
             'sigma >= sqrt(n-1): should stay rare, or stage 2 silently tests nothing')
    rep.rate('ill-conditioned (all valid variances equal)', illcond, ndraw, (0, 1),
             'must not be drawn: no bracket covers it, and the test skips such draws')
    rep.dist('fraction of valid rows clipped by stage 2', clip_frac, ('p90', 0.001, 1.0),
             'test_std_dev_clipper', fmt='{:.3g}')

    # The cost tripwire, as under the intensity clipper. This draw has the heavier tail of
    # the two -- MEASURED p50 1.6e4, p90 2.0e5, max 6.3e6 -- because random_geometry() puts
    # the row count and the statistic length on separate axes, so the band is set from p90
    # rather than the max, which a single draw dominates.
    rep.dist('B * F * T (the reference array)', sd_cost, ('p90', 0, 1.0e6),
             'test_std_dev_clipper: the float64 reference runs on every element',
             fmt='{:.3g}')


    # ---- GpuBadChannelMask

    from ..chimefrb import test_badchannel_mask as bct

    rep.section('chimefrb.test_badchannel_mask randomization',
                subtitle=f'{ndraw} draws of random_kernel_case(), and {ndraw} of random_range_case()',
                consumer='test --cfrb: GpuBadChannelMask against ReferenceBadChannelMask, and'
                         ' badchannel_keep() against keep_by_rule()')

    keep_kinds, production, odd_C, short_T, fine_ranges, per_r = {}, 0, 0, 0, 0, {}

    for _ in range(ndraw):
        c = bct.random_kernel_case(rng)
        keep_kinds[c['keep_kind']] = keep_kinds.get(c['keep_kind'], 0) + 1
        production += (c['F'], c['nfreq_coarse'], c['T']) == (16384, 1024, 4096)
        odd_C += (c['nfreq_coarse'] % 32) != 0
        short_T += (c['T'] == 32)
        fine_ranges += (c['where'] == 'intensity channels')
        r = c['F'] // c['nfreq_coarse']
        per_r[r] = per_r.get(r, 0) + 1

    # 'all kept' and 'all masked' are drawn at 5% each, so 200 draws has a mean of 10 counts
    # and an sd of 3.1. A band of (2, 10) -- 4 to 20 counts -- would put its lower edge under
    # 2 sd from the mean: measured over 200 seeds, it trips on 1.0% ('all masked') and 1.5%
    # ('all kept') of them by chance alone. (1, 12) still catches what the
    # row is for -- a kind that stops being drawn at all, 0 or 1 of 200 -- at a false-alarm
    # rate under 0.1%. Do not re-tighten it without re-measuring.
    for kind in ('all kept', 'all masked', 'independent', 'runs'):
        band = (1, 12) if kind.startswith('all') else (30, 60)
        rep.rate(f'keep: {kind}', keep_kinds.get(kind, 0), ndraw, band,
                 'masks of every shape, and launch()\'s early return when nothing is masked')
    rep.rate('production (nfreq, nfreq_coarse, ntime) = (16384, 1024, 4096)', production, ndraw, (4, 18),
             'the geometry the chain runs at')
    for r in (1, 2, 3, 16):
        rep.rate(f'r = nfreq/nfreq_coarse = {r}', per_r.get(r, 0), ndraw, (12, 40),
                 'the kernel works on the channels of the mask, and must not see the intensity\'s')
    rep.rate('nfreq_coarse % 32 != 0', odd_C, ndraw, (50, 85),
             'the kernel has no divisibility rule of its own, unlike most chimefrb kernels')
    # MEASURED 31% over 20000 draws, above the 24% at which random_geometry() draws T = 32: its
    # size limit rejects long rows more often than short ones.
    rep.rate('ntime = 32 (one word per row)', short_T, ndraw, (15, 45), 'rows shorter than a warp\'s loop')
    rep.rate('ranges drawn at the channels of the intensity', fine_ranges, ndraw, (20, 55),
             'a range can cover a mask channel in part, which masks the whole mask channel')

    kinds, nranges, empty, everything, near = {}, 0, 0, 0, 0

    for _ in range(ndraw):
        (ranges, rkinds, nfreq, flo, fhi) = bct.random_range_case(rng)
        for k in rkinds:
            kinds[k] = kinds.get(k, 0) + 1
        nranges += len(rkinds)
        empty += (len(rkinds) == 0)

        if bct.near_fudge_boundary(ranges, nfreq, flo, fhi):
            near += 1
            continue

        everything += (nfreq > 8) and not bct.keep_by_rule(ranges, nfreq, flo, fhi).any()

    for k in bct.RANGE_KINDS:
        rep.rate(f'range kind: {k}', kinds.get(k, 0), max(nranges, 1), (1, 5) if (k == 'covering') else (6, 17),
                 'badchannel_keep(): the clipping, and the corners in its docstring')
    rep.rate('no ranges at all', empty, ndraw, (4, 15), 'an empty mask')
    rep.rate('all channels masked', everything, ndraw, (2, 25), "a 'covering' range hides all others, so this should not happen often")
    rep.rate('skipped, near a fudge boundary', near, ndraw, (0, 1),
             'must essentially never happen: such draws are not compared')

    # ---- GpuSplineDetrender

    from ..chimefrb import test_spline_detrender as spd
    from ..chimefrb.ReferenceSplineDetrender import bin_edges

    rep.section('chimefrb.test_spline_detrender randomization',
                subtitle=f'{ndraw} draws of random_config_r() + random_geometry()'
                         f' + random_weights(binary=True), ANDed with random_good_samples() as the test does,'
                         f' at the mask\'s channels',
                consumer='test --cfrb: GpuSplineDetrender against ReferenceSplineDetrender')

    rng = default_rng()
    production, big, few, ncols, coarse, r16, anded = 0, 0, 0, 0, 0, 0, 0
    spd_cost = []
    zero, single, dead_bin, full = 0, 0, 0, 0

    for _ in range(ndraw):
        (nfreq, nfreq_coarse, nbins, epsilon, kind) = spd.random_config_r(rng)
        (M, T) = spd.random_geometry(rng, nfreq)
        production += (kind == 'binary')
        big += (nfreq >= 4096)
        few += (nfreq < 200)
        coarse += (nfreq > nfreq_coarse)
        r16 += (nfreq == 16 * nfreq_coarse)
        spd_cost.append(nfreq * M * T)

        # The mask, drawn as in test_spline_detrender(). Its 'random_good_samples(...) |
        # (rng.uniform() < 0.5)' leaves the mask alone half of the time, so a quarter of the
        # draws are ANDed.
        nb = min(nbins, nfreq_coarse)
        good = spd.random_weights(rng, M, nfreq_coarse, nb, T, kind, binary=True) > 0
        if rng.uniform() < 0.5:
            other = random_good_samples(rng, M, nfreq_coarse, T)
            if not (rng.uniform() < 0.5):
                good &= other
                anded += 1

        # The column patterns, over every (beam, time) column of the draw.
        edges = bin_edges(nfreq_coarse, nb)
        nz = good.sum(axis=1)                                            # (M, T)
        bins = np.stack([good[:, edges[b]:edges[b+1]].any(axis=1) for b in range(nb)])
        ncols += nz.size
        zero += int(np.sum(nz == 0))
        single += int(np.sum(nz == 1))
        full += int(np.sum(nz == nfreq_coarse))
        dead_bin += int(np.sum((nz > 0) & ~bins.all(axis=0)))

    rep.rate('config drawn from the production two', production, ndraw, (25, 50),
             'spends iterations at the shapes the port will run at')
    # MEASURED at 29.0% +/- 0.3 over 20000 draws of random_config_r(), so a floor of 30 would
    # sit BELOW the mean, and the row would read OUT about half the time. The
    # band is a tripwire on the full-band corner becoming unreachable, not a claim about the
    # rate, so it belongs several sigma clear on both sides.
    rep.rate('nfreq >= 4096', big, ndraw, (15, 50),
             'full-band scale: freq-ranges of hundreds of channels, the longest accumulations')
    rep.rate('nfreq < 200', few, ndraw, (12, 45),
             'bins of a few channels: utils.random_nfreq() is log-uniform to reach them')
    rep.rate('nfreq > nfreq_coarse (a coarse mask)', coarse, ndraw, (45, 85),
             'the mask\'s channel f/r, and the comparison with the same transform at r = 1')
    rep.rate('nfreq = 16 nfreq_coarse', r16, ndraw, (15, 45), 'the production full-band instance, and more')
    rep.rate('mask ANDed with random_good_samples()', anded, ndraw, (12, 40),
             'scattered and time-run masking, which the column patterns alone do not make')

    # THE COST TRIPWIRE, and the reason random_geometry() takes nfreq at all: nfreq comes
    # from random_config_r() and (M, T) from random_geometry(), so their product is the one
    # number no single randomizer controls -- and it is what a draw costs. Banded on the MAX,
    # because random_geometry() enforces COST_BUDGET exactly: a max above it means the
    # budget has been bypassed, not that one draw got unlucky.
    rep.dist('nfreq * M * T (the reference batch)', spd_cost, ('max', 0, spd.COST_BUDGET),
             f'test_spline_detrender: COST_BUDGET = {spd.COST_BUDGET:g}', fmt='{:.3g}')

    # The column patterns, each of which is a code path or a structural check in
    # test_spline_detrender(); a row collapsing to zero means that check has gone vacuous.
    # The columns of a draw are correlated, so these rates scatter more than their counts
    # suggest: MEASURED 13.1% and 12.5% (all masked, all good) over 2000 draws, and 10.9-17.7%
    # and 9.6-14.3% at 200 draws over 40 seeds.
    rep.rate('column: all masked', zero, ncols, (4, 25),
             'test_spline_detrender: the untouched-sample path')
    rep.rate('column: exactly one good mask channel', single, ncols, (1, 12),
             'the fit passes through few points; the regulator sets everything else')
    rep.rate('column: a whole bin masked (and not all of it)', dead_bin, ncols, (10, 50),
             'coefficients set by the regulator alone -- a bad-channel run covering a bin')
    rep.rate('column: all good', full, ncols, (5, 45),
             'the ordinary case, which must stay common')

    # ---- GpuPolynomialDetrender

    from ..chimefrb import test_polynomial_detrender as pdt
    from ..chimefrb import ReferencePolynomialDetrender

    rep.section('chimefrb.test_polynomial_detrender randomization',
                subtitle=f'{ndraw} draws of random_config(binary=True) + random_geometry_r()'
                         f' + random_weights(binary=True), ANDed with random_good_samples() as the test does,'
                         f' + epsilon_at_threshold() + random_noise_level() + inject_nans()',
                consumer='test --cfrb: GpuPolynomialDetrender against ReferencePolynomialDetrender')

    production, deg4, deg0, deg6, multiwindow, coarse, r16, nan_planted = 0, 0, 0, 0, 0, 0, 0, 0
    nulling, at_threshold, anded = 0, 0, 0
    any_masked, any_singular, any_zero, any_full, prod_masked, nprod = 0, 0, 0, 0, 0, 0
    masked_frac, band_frac = [], []

    for _ in range(ndraw):
        # The draws of test_polynomial_detrender(), in its order.
        (polydeg, epsilon, nt_window, kind, _W) = pdt.random_config(rng, binary=True)
        (M, nfreq, nfreq_coarse, nwindow) = pdt.random_geometry_r(rng)
        T = nwindow * nt_window
        ref = ReferencePolynomialDetrender(polydeg, epsilon, nt_window)
        is_prod = (polydeg, epsilon, nt_window, kind) in pdt.PRODUCTION_CONFIGS

        # The test's 'random_good_samples(...) | (rng.uniform() < 0.5)' leaves the mask alone
        # half of the time, so a quarter of the draws are ANDed.
        good = pdt.random_weights(rng, ref, (M, nfreq_coarse, T), kind, binary=True) > 0
        if rng.uniform() < 0.5:
            other = random_good_samples(rng, M, nfreq_coarse, T)
            if not (rng.uniform() < 0.5):
                good &= other
                anded += 1

        # Half of the time, epsilon is moved onto a row's pivot (when a row has one in range),
        # and the gate is then decided at that epsilon.
        if rng.uniform() < 0.5:
            e = pdt.epsilon_at_threshold(rng, ref, good)
            if e is not None:
                at_threshold += 1
                ref = ReferencePolynomialDetrender(polydeg, e, nt_window)
                is_prod = False

        noise = pdt.random_noise_level(rng)
        intensity = pdt.random_intensity(rng, ref, (M, nfreq, T), noise)
        fine = np.repeat(good, nfreq // nfreq_coarse, axis=1)
        (_, junk, rows_nan) = pdt.inject_nans(rng, ref, intensity, fine)

        production += (kind is not None)
        deg4 += (polydeg == 4)
        deg0 += (polydeg == 0)
        deg6 += (polydeg >= 6)
        multiwindow += (nwindow > 1)
        coarse += (nfreq > nfreq_coarse)
        r16 += (nfreq == 16 * nfreq_coarse)
        nan_planted += bool(junk.any() or rows_nan.any())
        nulling += (noise == 0.0)

        # The gate decision and its roundoff band, from the reference, at the test's epsilon;
        # the row patterns that reach the kernels' branches.
        w = good.astype(np.float32)
        (surely_masked, _, band) = pdt.gate_bracket(ref, w)
        nz = good.reshape(M, nfreq_coarse, nwindow, nt_window).sum(axis=3)
        any_masked += bool(surely_masked.any())
        masked_frac.append(float(surely_masked.mean()))
        band_frac.append(float(band.mean()))
        any_singular += bool(((nz > 0) & (nz <= polydeg)).any())
        any_zero += bool((nz == 0).any())
        any_full += bool((nz == nt_window).any())
        if is_prod:
            nprod += 1
            prod_masked += bool(surely_masked.any())

    rep.rate('config drawn from production', production, ndraw, (30, 55),
             'spends iterations at the configuration the port will run at')
    rep.rate('polydeg = 4', deg4, ndraw, (35, 65), 'the production degree (N = 5)')
    rep.rate('polydeg = 0', deg0, ndraw, (2, 15), 'a weighted mean; the gate is sum(w) > 0')
    rep.rate('polydeg >= 6', deg6, ndraw, (10, 35),
             'the register-heavy instantiations, and the pivots that compound roundoff')
    rep.rate('nwindow > 1', multiwindow, ndraw, (45, 85), 'test_polynomial_detrender: window independence')
    rep.rate('nfreq > nfreq_coarse (a coarse mask)', coarse, ndraw, (55, 90),
             'one gate per mask channel, and the comparison with the same transform at r = 1')
    rep.rate('nfreq = 16 nfreq_coarse', r16, ndraw, (10, 40), 'the production full-band instance')
    rep.rate('NaN planted somewhere', nan_planted, ndraw, (35, 75),
             'junk under the mask (the select), and the all-NaN row')
    rep.rate('mask ANDed with random_good_samples()', anded, ndraw, (12, 40),
             'scattered and time-run masking, which the row patterns alone do not make')
    rep.rate('epsilon at the pivot of a row', at_threshold, ndraw, (25, 65),
             'a gate decided by float32 roundoff, where only the bitwise checks have teeth')
    # The nulling draw, at one in ten by construction. Reportable at all only because the
    # level is drawn by a named randomizer rather than inline in the test.
    rep.rate('noise = 0 (a nulling draw)', nulling, ndraw, (3, 20),
             'test_polynomial_detrender: the fit must recover the planted polynomial exactly')

    # The tripwire on the gate. A draw that masks no row tests the transform\'s main
    # behaviour not at all; and the production configuration reaches it only through the
    # dead runs random_weights() cuts into production rows.
    rep.rate('>= 1 row masked by the gate', any_masked, ndraw, (60, 100),
             'test_polynomial_detrender: without this the gate sandwich is vacuous')
    rep.rate('production draw (epsilon 0.01) with >= 1 masked row', prod_masked, max(nprod, 1), (70, 100),
             'the gate at (degree 4, epsilon 0.01, 1024 samples): the dead-run rows')
    rep.rate('>= 1 exactly singular row (1..polydeg good samples)', any_singular, ndraw, (25, 70),
             'the sparse kind: the old test\'s only gate case')
    rep.rate('>= 1 row with no good sample', any_zero, ndraw, (30, 85), 'pivot 0 fails; untouched')
    rep.rate('>= 1 row with every sample good', any_full, ndraw, (40, 100), 'the ordinary case, which must stay common')
    rep.dist('fraction of rows masked', masked_frac, ('p90', 0.01, 1.0),
             'test_polynomial_detrender', fmt='{:.3g}')
    # Rows inside the band are accepted either way, so the band must stay a small fraction
    # of rows for the sandwich to have teeth. It is not rare per DRAW: at small epsilon and
    # high degree float32 cannot decide many rows (see GATE_BAND), and those draws are meant
    # to be drawn; and an epsilon moved onto a row's pivot puts the rows like it in the band.
    # MEASURED p90 0.20 over 2000 draws, and up to 0.25 at 200 draws over 40 seeds.
    rep.dist('fraction of rows inside the gate band', band_frac, ('p90', 0.0, 0.35),
             'test_polynomial_detrender: accepted either way (see GATE_BAND)', fmt='{:.3g}')

    # ---- BonsaiMaskFillingKernel

    from ..chimefrb import test_bonsai_mask_filling_kernel as mft
    from ..chimefrb import ReferenceBonsaiMaskFillingKernel
    from ..chimefrb.testutils import random_good
    from ..vibe_coded.testutils import random_seed_beam_time

    rep.section('chimefrb.test_bonsai_mask_filling_kernel randomization',
                subtitle=f'{ndraw} draws of random_config() + random_r() + random_seed_beam_time()'
                         f' + random_weights(binary=True) + random_good() + random_intensity() + random_state()',
                consumer='test --cfrb: BonsaiMaskFillingKernel against ReferenceBonsaiMaskFillingKernel')

    big_t0, zero_state, per_r = 0, 0, {'1': 0, '16': 0, 'other': 0}
    nvbin, masked, unmasked, first, up, down = 0, 0, 0, 0, 0, 0
    nchan, dead, revived = 0, 0, 0
    nsamp, filled = 0, 0

    for _ in range(ndraw):
        (nfreq_coarse, nt, var_weight, w_clamp, _) = mft.random_config(rng)
        r = mft.random_r(rng)
        (seed, beam_id, t0) = random_seed_beam_time(rng)
        # The mask as the test draws it (testutils.random_good()), as weights 0 and 1.
        w = mft.random_weights(rng, nfreq_coarse, nt, 0.5, binary=True)
        w = random_good(rng, w[None] > 0)[0].astype(np.float32)
        (intensity, scale) = mft.random_intensity(rng, nfreq_coarse, nt)
        state0 = mft.random_state(rng, scale)

        per_r[str(r) if (r in (1, 16)) else 'other'] += 1
        big_t0 += (t0 >= 2**34)
        zero_state += (not state0.any())
        nsamp += w.size
        filled += int(np.sum(w == 0))

        # The state before and after every vbin (32 samples), and the mask of every vbin. The rates
        # below depend on the mask of a channel alone, so the reference runs at the mask's channels,
        # as if r = 1.
        ref1 = ReferenceBonsaiMaskFillingKernel(nfreq_coarse, 32, var_weight, w_clamp, 0.5, seed)
        (_, after) = mft.reference_history(ref1, state0, intensity, w, beam_id, t0)
        before = np.concatenate([state0[:, :, None], after[:, :, :-1]], axis=2)
        wb = w.reshape(nfreq_coarse, nt//32, 32).astype(np.float64)
        wbar = wb.mean(axis=2)
        is_masked = (wbar == 0)

        nvbin += wbar.size
        masked += int(is_masked.sum())
        unmasked += int(np.all(wb > 0, axis=2).sum())
        first += int(((before[1] == 0) & ~is_masked).sum())
        up += int((wbar > before[2] + w_clamp).sum())
        down += int((wbar < before[2] - w_clamp).sum())

        nchan += nfreq_coarse
        dead += int(is_masked.all(axis=1).sum())
        # Live, then masked for at least two vbins, then live.
        for m in is_masked:
            live = np.flatnonzero(~m)
            revived += bool(len(live) >= 2 and np.max(np.diff(live)) > 2)

    rep.rate('initial state is zero', zero_state, ndraw, (35, 65), 'a new stream; the rest are random states')
    rep.rate('t0 >= 2^34', big_t0, ndraw, (35, 65), 'the high word of the 64-bit time count in the Philox counter')
    for (k, label) in (('1', 'r = 1'), ('16', 'r = 16'), ('other', 'r in 2..15')):
        rep.rate(label, per_r[k], ndraw, (15, 55), 'the mask channel f/r of channel f')
    rep.rate('vbin: fully masked', masked, nvbin, (20, 60), 'b = 0, V unchanged')
    rep.rate('vbin: unmasked', unmasked, nvbin, (20, 70), 'the ordinary case')
    rep.rate('vbin: partly masked', nvbin - masked - unmasked, nvbin, (5, 40), 'the ordinary case')
    rep.rate('vbin: first live vbin of a channel (a = 0)', first, nvbin, (1, 15),
             'V is set to the variance of the vbin')
    rep.rate('vbin: W clamped up', up, nvbin, (10, 60), 'the weight update')
    rep.rate('vbin: W clamped down', down, nvbin, (10, 60), 'the weight update')
    rep.rate('vbin: W not clamped', nvbin - up - down, nvbin, (10, 60), 'the weight update')
    rep.rate('channel: entirely masked', dead, nchan, (5, 30), 'never unmasked: V = D = W = 0 if the state was')
    rep.rate('channel: live, masked for >= 2 vbins, live', revived, nchan, (10, 50), 'a channel that comes back')
    rep.rate('sample: filled', filled, nsamp, (30, 80), 'test_bonsai_mask_filling_kernel')

    # ---- BonsaiMaskFiller, and the parameters from the chain reader

    from ..chimefrb import test_bonsai_mask_filler as bmf

    rep.section('chimefrb.test_bonsai_mask_filler randomization',
                subtitle=f'{ndraw} draws each of random_filler_case() and random_layout()',
                consumer='test --cfrb: BonsaiMaskFiller against BonsaiMaskFillingKernel, and the params from the reader')

    (p0, p128, multi, in_pipe, zero, r1, r16) = (0, 0, 0, 0, 0, 0, 0)
    (fillers, deep_filler, rfi_users, ext) = (0, 0, 0, 0)
    for _ in range(ndraw):
        c = bmf.random_filler_case(rng)
        p0 += (c['P'] == 0)
        p128 += (c['P'] > 0) and (c['P'] % 128 == 0)
        multi += (c['B'] > 1)
        in_pipe += c['in_pipeline']
        zero += c['zero_state']
        r1 += (c['F'] == c['C'])
        r16 += (c['F'] == 16 * c['C'])

        # Walk the layout: (depth below the root, inside an RfiMaskPipeline, the element dict).
        (stack, kinds) = ([(1, False, e) for e in bmf.random_layout(rng)], [])
        (has_deep, has_rfi_user) = (False, False)
        while stack:
            (depth, in_rfi, e) = stack.pop()
            kinds.append(e['class_name'])
            has_deep |= (e['class_name'] == 'BonsaiMaskFiller') and (depth >= 3)
            has_rfi_user |= in_rfi and (e['class_name'] == '_Plain')
            stack += [(depth + 1, in_rfi or (e['class_name'] == 'RfiMaskPipeline'), x) for x in e.get('transforms', [])]
        fillers += ('BonsaiMaskFiller' in kinds)
        deep_filler += has_deep
        rfi_users += has_rfi_user
        ext += ('ToyContainer' in kinds)

    rep.rate('filler: P = 0', p0, ndraw, (35, 65), 'the chunk alone')
    rep.rate('filler: P > 0, a multiple of 128', p128, ndraw, (5, 25),
             'a filler run on the padded array would still build (planted fault F9)')
    rep.rate('filler: nbeams > 1', multi, ndraw, (50, 80), 'beam b has its own state and beam id')
    rep.rate('filler: launched inside a Pipeline', in_pipe, ndraw, (35, 65), 'the chunk\'s beam ids and t0 passed on by the container')
    rep.rate('filler: the state starts at zero', zero, ndraw, (35, 65), 'a new stream; the rest are random states')
    rep.rate('filler: nfreq = nfreq_coarse', r1, ndraw, (25, 50), 'the mask at the resolution of the intensity')
    rep.rate('filler: nfreq = 16 nfreq_coarse', r16, ndraw, (25, 50), "CHIME's ratio")
    rep.rate('params: a BonsaiMaskFiller in the chain', fillers, ndraw, (50, 90), 'the filler gets dt_sample and seed')
    rep.rate('params: a BonsaiMaskFiller two containers deep', deep_filler, ndraw, (3, 30),
             'containers pass the params on')
    rep.rate('params: a leaf inside an RfiMaskPipeline', rfi_users, ndraw, (10, 50),
             'RfiMaskPipeline passes the params on, with another nfreq')
    rep.rate('params: a container written outside the package', ext, ndraw, (20, 60), 'ToyContainer')

    # ---- The time geometry (nt_unpadded, nt_postpadding) of test_transform_geometry

    from ..chimefrb import test_transform_geometry as tgt

    rep.section('chimefrb.test_transform_geometry.random_geometry()', subtitle=f'{ndraw} draws', consumer='test --cfrb: test_transform_geometry')
    geom_long = sum(P > U for (_, _, _, U, P) in (tgt.random_geometry(rng) for _ in range(ndraw)))
    rep.rate('test_transform_geometry: P > U', geom_long, ndraw, (25, 60),
             '(U, P) against (U+P, 0) with a postpadding longer than the chunk')

    # ---- The driver tests' streams: postpadding, the end of the stream, the stateful toy

    from ..chimefrb import test_chime_pipeline_runner as cpt

    rep.section('chimefrb ChimePipelineRunner test draws',
                subtitle=f'{ndraw} draws each of test_chime_pipeline_runner.random_run_geometry() and'
                         f' random_chain_layout() (with and without a sub-pipeline)',
                consumer='test --cfrb: test_chime_pipeline_runner, test_chime_offline_dedisperser (P only),'
                         ' test_compare_runs, test_show_run (through _draw_case)')

    (p0, pmid, pfull, partial, none) = (0, 0, 0, 0, 0)
    for _ in range(ndraw):
        (_, fpch, p, nfiles) = cpt.random_run_geometry(rng)
        p0 += (p == 0)
        pmid += (0 < p < fpch)
        pfull += (p >= fpch)
        partial += (nfiles % fpch != 0)
        none += ((nfiles - p) // fpch <= 0)
    rep.rate('random_run_geometry: P = 0', p0, ndraw, (35, 65), 'the chunk alone')
    rep.rate('random_run_geometry: 0 < P < U', pmid, ndraw, (5, 30), 'the arrays of consecutive chunks overlap in part')
    rep.rate('random_run_geometry: P >= U', pfull, ndraw, (15, 50), 'every file is decoded at least twice')
    rep.rate('random_run_geometry: a partial chunk at the end', partial, ndraw, (20, 55),
             'finish() drops more than the last chunk')
    rep.rate('random_run_geometry: no chunk processed', none, ndraw, (3, 30),
             'too few files for one chunk and its postpadding: no mask at all')

    (none_, outer, inner, clock, no_ext) = (0, 0, 0, 0, 0)
    for _ in range(ndraw):
        (toy, extractor, c) = cpt.random_chain_layout(rng, bool(rng.uniform() < 0.5))
        no_ext += (not extractor)
        none_ += (toy is None)
        outer += (toy == 'outer')
        inner += (toy == 'inner')
        clock += c
    rep.rate('random_chain_layout: no stateful toy', none_, ndraw, (20, 50), 'a stateless chain, as the RFI removal in rfi_21_03_07_original.yml')
    rep.rate('random_chain_layout: stateful toy in the Pipeline', outer, ndraw, (30, 70),
             'it changes the full-resolution intensity and the mask, postpadding included')
    rep.rate('random_chain_layout: stateful toy in the RfiMaskPipeline', inner, ndraw, (5, 30),
             'its pstate array, declared two containers deep')
    rep.rate('random_chain_layout: ToyClockTransform in the Pipeline', clock, ndraw, (35, 65),
             'the driver must launch the chain with the chunk\'s own beam_id and t0')
    rep.rate('random_chain_layout: no RfiMaskExtractor', no_ext, ndraw, (8, 35), 'a chain that only changes the data')

    # ---- Where the last mask_counter of a random legacy json chain is. In the files of the old search, it is at the end of the wi_sub_pipeline.

    from ..chimefrb import test_pipeline_yaml_from_legacy_json as pyt

    rep.section('chimefrb pipeline_yaml_from_legacy_json(): the last mask_counter',
                subtitle=f'{ndraw} draws of test_pipeline_yaml_from_legacy_json._random_chain(), 10 per iteration',
                consumer='test --cfrb: test_pipeline_yaml_from_legacy_json')
    (moved, refused) = (0, 0)
    for _ in range(ndraw):
        (j, _, want) = pyt._random_chain(rng)
        refused += (want is None)
        moved += (want is not None) and pyt.last_counter_in_sub_pipeline(j)
    rep.rate('at the end of a wi_sub_pipeline', moved, ndraw, (10, 50), 'the extractor moves to the toplevel pipeline')
    rep.rate('in a wi_sub_pipeline, but not at its end', refused, ndraw, (3, 30), 'the chain is refused')

    # ---- The DM bins of bonsai's variance estimator: each must hold a weight cell, so small configs allow only a few

    from ..chimefrb import test_bonsai_snrmap_weights as bst
    from ..chimefrb import test_chime_offline_dedisperser as odt

    rep.section('chimefrb BonsaiSnrmapWeights: the number of DM bins',
                subtitle=f'{ndraw} draws each of test_bonsai_snrmap_weights.random_config_and_kwargs() and'
                         f' test_chime_offline_dedisperser.random_search_nbins()',
                consumer='test --cfrb: test_bonsai_snrmap_weights; test_chime_offline_dedisperser, test_pipeline_files,'
                         ' test_compare_runs, test_show_run')
    nbins1 = [bst.random_config_and_kwargs(rng)[1]['nbins'] for _ in range(ndraw)]
    nbins2 = [odt.random_search_nbins(rng, odt.random_search_config(rng)[0]) for _ in range(ndraw)]
    for (name, nbins) in (('random_config_and_kwargs', nbins1), ('random_search_nbins', nbins2)):
        rep.rate(f'{name}: 1 DM bin', nbins.count(1), ndraw, (20, 65), 'nothing to interpolate')
        rep.rate(f'{name}: 2 to 7 DM bins', ndraw - nbins.count(1) - nbins.count(8), ndraw, (25, 65), 'the ordinary case')
        rep.rate(f'{name}: 8 DM bins', nbins.count(8), ndraw, (5, 40), 'as in the pipeline files')

    # ---- The transform with joint spline fits that also runs bonsai's variance estimator

    from ..chimefrb import test_mask_filling_joint_detrender as mft2

    (nwin, nlarge) = (max(1, ndraw // 5), max(1, ndraw // 50))
    _joint_fit_kernels(rep, rng, nwin, nlarge, ((mft2, 'MaskFillingJointDetrender', ('two fits', 'floored')),))

    rep.section('chimefrb.test_mask_filling_joint_detrender: random_recipe(), check_invisibility()', subtitle=f'{ndraw} draws; {nlarge} Monte Carlo runs',
                consumer='test --cfrb: test_mask_filling_joint_detrender')
    recs = []
    for _ in range(ndraw):
        (ref, m, V, W) = mft2.random_recipe(rng)
        end = np.sort(V[V[:, -1] > 0, -1])
        recs.append((((V > 0) & (V < ref.variance_floor * end[(len(end) - 1) // 2])).any(), (V == 0).any(), m.mean() < 0.98, (W == 0).any()))
    for (label, k, band, why) in zip(('the variance floor binds somewhere', 'a channel without an estimate (V = 0)', 'more than 2% masked', 'a dead channel (W = 0)'),
                                     np.sum(recs, axis=0), ((40, 90), (12, 40), (70, 100), (30, 70)),
                                     ("the variance of n'' differs from V and from Nhat only then", 'gets the median, not the floor', 'a mask that could be visible', 'left out of the last fit')):
        rep.rate(label, int(k), ndraw, band, why)
    recs = []
    for _ in range(2 * nlarge):
        mft2.check_invisibility(rng, measure=recs)
    rep.rate('invisibility: boxcars compared', round(100 * sum(r['safe'] for r in recs)), 100 * len(recs), (60, 100), 'the others touch a sample whose frequency fit may drop a mode')


def report_coverage(select=(), scale=1.0):
    """Print the coverage report. 'select' is a subset of _SECTIONS (empty = all).

    'scale' multiplies every draw count. The defaults are chosen so a full run is well under
    a minute; scale it up when a rate is close to a band edge and you want to know whether it
    really moved.
    """

    sel = set(select) if select else set(_SECTIONS)
    rep = _Report()

    def n(x):
        return max(1, int(round(x * scale)))

    atomic_print('')
    # Draw counts. Chosen so that a full run is a few tens of seconds -- cheap enough to run
    # on a whim, which is the point of a diagnostic nobody is forced to look at. The straddle
    # subsample and the sweep case count are much smaller because each costs a plan build.
    if 'config' in sel:
        _sec_make_random(rep, n(600))
        _sec_bowtie_config(rep, n(600))
    if 'reg' in sel:
        _sec_registries(rep)
    if 'varmap' in sel:
        _sec_varmap_config(rep, n(600), n(150))
        _sec_sweep(rep, n(40))
    if 'pipe' in sel:
        _sec_pipeline(rep, n(200))
    if 'vibe' in sel:
        _sec_vibe_coded(rep, n(200))
    if 'cfrb' in sel:
        _sec_chimefrb(rep, n(200))

    rep.finish()
