"""
Tests of DedispersionConfig::validate() and ::make_random(), run via 'test --dd'.

Covers the cases that random configs cannot exercise on their own.

  - test_primary_tree_chains(): the four per-primary-tree fields that validate() CHAINS across
    primary trees. max_width, wt_dm_downsampling and wt_time_downsampling must each equal their
    predecessor's value or be half of it; num_early_triggers must equal its predecessor's or be
    one more. Each rule and its justification are in validate()'s exception text; briefly, all
    four are quantities in a primary tree's OWN (2^i-downsampled) units, so the two legal steps
    are the two ways of scaling the underlying physical quantity deliberately.

    The POSITIVE side of these rules is covered elsewhere and is not repeated here beyond a
    handful of sanity chains: make_random() builds four legal chains on every draw (so every
    config the --dd and --amax tests generate is a positive case), and test_subband_property()
    in test_subbands.py loads every shipped config, all nine of which satisfy all four. What is
    left, and what this file is for, is the negative side: a config that breaks a rule must
    throw, and say which two primary trees disagree.

  - test_random_args_flags(): make_random()'s force_float32 / no_host_mega_ringbuf really do
    constrain what they promise. Both exist so that a random config is usable by the GPU
    brute-force variance-map sweep, which lives two packages away and is dispatched by a
    different flag -- so without this, a change to the key-selection logic could silently stop
    honouring them and only the varmap sweep tests would notice.

  - test_zone_nfreq_coarse(): 'zone_nfreq_coarse', in DedispersionConfig and in XEngineMetadata: it
    survives a yaml round trip, and validate() refuses it if it's missing or doesn't divide
    'zone_nfreq'.

  - test_placeholder_for_rfi(): make_placeholder_for_rfi() gives a valid config with the data that it was asked for,
    for any number of channels up to 65536.

  - test_grouper_config(): the config's 'grouper:' block (GrouperConfig). It is part of the
    grouper framework, so 'test --pyg' runs it, not 'test --dd'.
"""

import re

import numpy as np

from ..core import XEngineMetadata
from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
from ..utils import atomic_print
from .grouper_utils import grouper_file_text
from .utils import expect_raises


def _random_base(npri):
    """A random config with at least 'npri' primary trees, for the max_width chains.

    max_width is the one chained field with no per-tree bound to collide with (validate() asks
    only for a power of two in (0, max_pf_width]), so an arbitrary chain can be installed on an
    arbitrary config and the only rule left to trip is the chain rule. The other three fields
    have per-tree bounds that depend on toplevel_tree_rank -- at toplevel_tree_rank=2 a
    downsampled tree's wt_dm_downsampling is pinned to a single value -- so they use
    _chord_base() instead.

    Built from make_random() rather than a shipped config: configs/ is not packaged with
    pirate_frb, and a negative test should not be best-effort.  gpu_valid=False because no
    kernels are launched, and because the chain we install would not match a registry key
    anyway.

    ASKED FOR AS A MINIMUM AND THEN TRUNCATED by the caller, rather than drawn and rejected.
    make_random() honours min_primary_trees by construction, so this returns on the first draw;
    the old rejection loop wanted an exact count, which the unconstrained draw supplies about
    16% of the time for npri == 3. Truncation is safe because validate() only gets EASIER to
    satisfy as trees are dropped -- its 'min_nt' divisor falls by a factor of two per dropped
    tree, dropping to a single tree relaxes the pf_rank bound rather than tightening it, and a
    prefix of a legal chain is a legal chain.
    """

    return DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=2,
                                          gpu_valid=False, min_primary_trees=npri)


def _chord_base(npri):
    """A production-shaped config with at least 'npri' primary trees, for the other three chains.

    make_mini_chord() rather than make_random(), because those three fields DO have per-tree
    bounds and this test has to be sure it is tripping the chain rule and not one of them. At
    toplevel_tree_rank=16 the wt_* window is [16, 32768] at every primary tree, which leaves
    room for an illegal step in either direction; a random config can draw
    toplevel_tree_rank=2, where the window is a single point and no illegal chain is even
    expressible.

    The subband counts are replaced because make_mini_chord() has none (frequency_subband_counts
    = [0,0,0,0,1]), and validate() rejects ANY early trigger against a zero count at the level
    it truncates to -- which would mask the num_early_triggers chain rule behind a different
    exception on every legal chain.
    """

    assert npri <= 4
    config = DedispersionConfig.make_mini_chord(np.float32)
    config.frequency_subband_counts = [5, 9, 7, 3, 1]   # chord_sb2_et.yml's, pf_rank 4
    return config


def _config_with_chain(base, field, values):
    """'base', truncated to len(values) primary trees, with 'field' set to 'values'."""

    config = base(len(values))

    # config.primary_trees converts to a fresh python list, so mutate and assign back.
    pts = list(config.primary_trees)[:len(values)]
    for (pt, v) in zip(pts, values):
        setattr(pt, field, int(v))
    config.primary_trees = pts
    return config


# (field, base, legal chains, illegal chains as (values, ipri of the first offending step)).
#
# The max_width row's legal chains cover max_width=1, whose only legal successor is 1 (halving
# would give 0, which the per-primary-tree loop in validate() rejects), and its illegal chains
# cover stepping off that boundary.
_CHAIN_CASES = [
    ('max_width', _random_base,
     [[16, 16], [16, 8], [32, 16, 8, 4], [4, 4, 2, 1], [1, 1]],
     [([8, 16], 1),            # increasing
      ([16, 4], 1),            # decreasing, but not by a factor of two
      ([1, 2], 1),             # increasing off the max_width=1 boundary
      ([8, 8, 32], 2),         # legal first step, illegal second
      ([4, 2, 4], 2)]),        # halves, then increases back

    ('wt_dm_downsampling', _chord_base,
     [[64, 64], [64, 32], [128, 64, 32, 32], [32, 16]],
     [([64, 128], 1),
      ([64, 16], 1),
      ([64, 64, 16], 2),
      ([64, 32, 64], 2)]),

    ('wt_time_downsampling', _chord_base,
     [[64, 64], [64, 32], [128, 64, 32, 32], [32, 16]],
     [([64, 128], 1),
      ([64, 16], 1),
      ([64, 64, 16], 2),
      ([64, 32, 64], 2)]),

    # num_early_triggers steps UP by one rather than halving, so its illegal chains are the
    # mirror image: any decrease, and any increase by more than one.
    ('num_early_triggers', _chord_base,
     [[0, 0], [0, 1], [0, 1, 2, 3], [1, 1, 2, 2], [4, 4]],
     [([0, 2], 1),
      ([1, 0], 1),
      ([2, 0], 1),
      ([0, 1, 3], 2),
      ([0, 1, 1, 3], 3)]),
]


def test_primary_tree_chains():
    """A per-primary-tree chain that takes an illegal step must be rejected by validate()."""

    nlegal = nbad = 0

    for (field, base, legal, bad) in _CHAIN_CASES:
        for values in legal:
            _config_with_chain(base, field, values).validate()
        nlegal += len(legal)

        for (values, ipri) in bad:
            config = _config_with_chain(base, field, values)
            try:
                config.validate()
            except RuntimeError as e:
                # The message must be enough to find the typo without opening the source: it
                # names both primary trees and both values.
                msg = str(e)
                for s in [f"primary tree {ipri} has {field}={values[ipri]}",
                          f"primary tree {ipri-1} has {field}={values[ipri-1]}"]:
                    assert s in msg, (field, values, s, msg)
                continue
            raise AssertionError(f"DedispersionConfig.validate() should have thrown"
                                 f" ({field} chain {values})")
        nbad += len(bad)

    atomic_print(f"test_primary_tree_chains: {nlegal} legal and {nbad} illegal chains"
                 f" over {len(_CHAIN_CASES)} fields")


def test_random_args_flags(ndraw=4):
    """make_random()'s force_float32 and no_host_mega_ringbuf, on both draw paths."""

    for gpu_valid in [True, False]:
        for _ in range(ndraw):
            config = DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=2,
                                                    gpu_valid=gpu_valid, force_float32=True,
                                                    no_host_mega_ringbuf=True)
            config.validate()

            # force_float32 FILTERS the candidate cdd2 keys rather than patching ret.dtype
            # afterwards, because later code re-derives quantities from the (key, dtype) pair.
            # So a float16 config here means the filter was bypassed, not that a patch was
            # missed -- and the validate() above is what would catch the desynchronization a
            # patch would cause.
            assert np.dtype(config.dtype) == np.float32, (gpu_valid, np.dtype(config.dtype))

            # 10000 is the member's own default, i.e. "no limit, pure-GPU ring buffer".
            assert config.max_gpu_clag == 10000, (gpu_valid, config.max_gpu_clag)

    atomic_print(f'test_random_args_flags: {2*ndraw} draws, all float32 with'
                 ' max_gpu_clag=10000')


def test_zone_nfreq_coarse():
    """'zone_nfreq_coarse' in a random DedispersionConfig and a random XEngineMetadata (see the module docstring)."""

    for x in (DedispersionConfig.make_random(max_toplevel_rank=8, gpu_valid=False), XEngineMetadata.make_random()):
        (cls, nfreq, good) = (type(x), list(x.zone_nfreq), list(x.zone_nfreq_coarse))
        assert (len(good) == len(nfreq)) and all((nc > 0) and (n % nc == 0) for (n, nc) in zip(nfreq, good)), (nfreq, good)

        text = x.to_yaml_string()
        y = cls.from_yaml_string(text)
        assert (list(y.zone_nfreq), list(y.zone_nfreq_coarse)) == (nfreq, good), text

        (without_key, n) = re.subn(r'^zone_nfreq_coarse:.*\n', '', text, flags=re.MULTILINE)
        assert n == 1, text
        expect_raises(RuntimeError, cls.from_yaml_string, without_key, words='zone_nfreq_coarse')

        # One zone gets a number that isn't a positive divisor. (2*n + 1 is odd and larger than n.)
        i = int(np.random.randint(len(nfreq)))
        bad = [good[:i] + [b] + good[i+1:] for b in (0, -good[i], 2 * nfreq[i] + 1)]
        nondivisors = [b for b in range(1, nfreq[i]) if nfreq[i] % b]
        if nondivisors:
            bad.append(good[:i] + [int(np.random.choice(nondivisors))] + good[i+1:])
        for b in bad:
            x.zone_nfreq_coarse = b
            expect_raises(RuntimeError, x.validate, words=[f'{cls.__name__}::validate()', f'zone_nfreq_coarse[{i}]={b[i]}'], what=str((nfreq, b)))
        for b in ([], good + [1]):
            x.zone_nfreq_coarse = b
            expect_raises(RuntimeError, x.validate, words=f'zone_nfreq_coarse has length {len(b)}')
        x.zone_nfreq_coarse = good
        x.validate()


####################################################################################################
#
# test_placeholder_for_rfi()


def test_placeholder_for_rfi(iteration=0):
    """DedispersionConfig.make_placeholder_for_rfi() with random arguments (see the module docstring). On iteration 0, also what it refuses."""

    make = DedispersionConfig.make_placeholder_for_rfi
    max_nfreq = 1 << 16

    # The special cases are near a power of two, since the rank of the tree is ceil(log2(nfreq)).
    nfreq_coarse = 2**int(np.random.randint(0, 13)) if (np.random.uniform() < 0.5) else int(np.random.randint(1, 4097))
    r = int(np.random.randint(1, min(max_nfreq // nfreq_coarse, 64) + 1))
    nfreq = nfreq_coarse * r
    if np.random.uniform() < 0.3:
        nfreq = int(np.clip(2**int(np.random.randint(0, 17)) + int(np.random.randint(-1, 2)), 1, max_nfreq))
        nfreq_coarse = nfreq
    lo = float(np.random.uniform(100, 1000))
    args = dict(nfreq=nfreq, nfreq_coarse=nfreq_coarse, freq_min_MHz=lo, freq_max_MHz=lo * float(np.random.uniform(1.01, 4)),
                time_sample_ms=float(np.random.uniform(0.1, 3)), time_samples_per_chunk=32 * int(np.random.randint(1, 200)), nbeams=int(np.random.randint(1, 5)))

    # The number of batches is often left at its default value.
    (nbatches, active) = (1, 1)
    if np.random.uniform() < 0.5:
        nbatches = int(np.random.randint(1, 5))
        active = int(np.random.randint(1, nbatches + 1))
        args.update(nbatches=nbatches, num_active_batches=active)

    c = make(**args)
    c.validate()
    assert (list(c.zone_nfreq), list(c.zone_nfreq_coarse)) == ([nfreq], [nfreq_coarse]), args
    assert list(c.zone_freq_edges) == [args['freq_min_MHz'], args['freq_max_MHz']], args
    assert (c.time_sample_ms, c.time_samples_per_chunk) == (args['time_sample_ms'], args['time_samples_per_chunk']), args
    assert (c.beams_per_gpu, c.beams_per_batch, c.num_active_batches) == (args['nbeams'] * nbatches, args['nbeams'], active), args
    rank = c.toplevel_tree_rank
    assert (rank == 1) if (nfreq <= 2) else (2**(rank-1) < nfreq <= 2**rank), (rank, args)
    assert DedispersionConfig.from_yaml_string(c.to_yaml_string()).to_yaml_string() == c.to_yaml_string(), args
    DedispersionPlan(c)                      # it has a plan too

    if iteration == 0:
        ok = dict(nfreq=1024, nfreq_coarse=64, freq_min_MHz=400.0, freq_max_MHz=800.0, time_sample_ms=1.0, time_samples_per_chunk=1024, nbeams=1)
        for nfreq in (1, max_nfreq):
            make(**{**ok, 'nfreq': nfreq, 'nfreq_coarse': 1})
        for bad in (dict(nfreq=max_nfreq + 1, nfreq_coarse=1), dict(nfreq=0), dict(nfreq_coarse=0), dict(nfreq_coarse=60), dict(freq_min_MHz=0.0),
                    dict(freq_max_MHz=400.0), dict(time_sample_ms=0.0), dict(time_samples_per_chunk=0), dict(time_samples_per_chunk=48), dict(nbeams=0),
                    dict(nbatches=0), dict(nbatches=2, num_active_batches=3), dict(num_active_batches=0)):
            expect_raises(RuntimeError, make, words=[], what=str(bad), **{**ok, **bad})


####################################################################################################
#
# test_grouper_config(): the 'grouper:' block (GrouperConfig).


def _render_block(items, indent='    '):
    """A 'grouper:' block, as yaml text, from a list of (key, yaml text) pairs.

    The input is a list of pairs so that a test can write duplicate keys, or values that aren't
    scalars."""
    return 'grouper:\n' + ''.join(f'{indent}{k}: {v}\n' for (k, v) in items)


def _block_items(gc):
    """The (key, yaml text) pairs of a GrouperConfig, in the order to_yaml_string() emits them."""
    return [('type', gc.type), ('snr_threshold', repr(float(gc.snr_threshold)))] + sorted(gc._params)





def test_grouper_config():
    """Tests the 'grouper:' block (GrouperConfig), for C++ and python grouper types.

    Covers round trips, grouper-only files, and single mutations that must raise, for C++ grouper
    types (the bowtie, _test_cpp_grouper_config()) and python grouper types
    (_test_python_grouper_config())."""

    _test_cpp_grouper_config()
    _test_python_grouper_config()


def _random_param_value():
    """A random python scalar for a grouper param: an int, a float, a bool, or a string.

    Some of the strings read back as another type unless quoted, e.g. '16' or 'true'."""
    u = np.random.uniform()
    if u < 0.3:
        return int(np.random.randint(-1000, 1000))
    if u < 0.55:
        return float(np.random.choice([np.random.uniform(-10, 10), 10.0 ** np.random.uniform(-30, 30), 0.5, 1e20]))
    if u < 0.65:
        return bool(np.random.randint(2))
    return str(np.random.choice(['discard', 'emit_partial', '16', '1.5', 'true', 'null', 'a b', '', 'x:y']))


def _test_python_grouper_config():
    """The half of test_grouper_config() for python grouper types.

    Blocks that C++ doesn't interpret round-trip unchanged, and python's GrouperConfig.validate()
    checks them."""

    import os
    import tempfile

    from ..pirate_pybind11 import DedispersionPlan
    from ..GrouperConfig import GrouperConfig
    from ..make_grouper import GROUPER_CLASSES

    config = DedispersionConfig.make_random(max_toplevel_rank=8, gpu_valid=False)
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    thr = float(np.random.choice([9.0, np.random.uniform(0.1, 50)]))

    # A random python type: the toy, or an unregistered type with random params.
    if np.random.uniform() < 0.3:
        gc = GrouperConfig('toy', thr)
    else:
        name = 'pyg_' + ''.join(np.random.choice(list('abcxyz019_'), size=np.random.randint(1, 8)))
        params = {f'k{i}_' + str(np.random.randint(100)): _random_param_value() for i in range(np.random.randint(0, 7))}
        gc = GrouperConfig(name, thr, params)

    # Round trip through C++: config -> yaml -> config, and a grouper-only file.
    config.grouper = gc
    s = config.to_yaml_string()
    c2 = DedispersionConfig.from_yaml_string(s)
    assert c2.to_yaml_string() == s
    assert c2.grouper.to_yaml_string() == gc.to_yaml_string()
    assert c2.grouper.params == gc.params, (c2.grouper.params, gc.params)
    assert (c2.grouper.type, c2.grouper.snr_threshold) == (gc.type, gc.snr_threshold)

    with tempfile.TemporaryDirectory(prefix='pirate_test_grouper_config_') as tmpdir:
        fn = os.path.join(tmpdir, 'g.yml')
        with open(fn, 'w') as f:
            f.write(grouper_file_text(gc))
        g3 = GrouperConfig.from_yaml_file(fn)
        assert g3.to_yaml_string() == gc.to_yaml_string()
        assert g3.params == gc.params

    # Python's validate(): the toy passes (and a toy with any other key fails); an unknown type
    # fails, naming the known types. Neither depends on the plan.
    p = plan if (np.random.uniform() < 0.5) else None
    if gc.type == 'toy':
        gc.validate(p)
        k = 'k' + str(np.random.randint(100))
        expect_raises(Exception, lambda: GrouperConfig('toy', thr, {k: 1}).validate(p), words=[k], what='test_grouper_config: a toy key')
    else:
        expect_raises(Exception, lambda: gc.validate(p), words=[gc.type] + sorted(GROUPER_CLASSES), what='test_grouper_config: an unknown type')


def _test_cpp_grouper_config():
    """The half for C++ grouper types (the bowtie)."""

    import os
    import tempfile

    from ..pirate_pybind11 import DedispersionPlan
    from ..GrouperConfig import GrouperConfig
    from ..kernels import GpuBowtieGrouper

    # A random config, with no grouper (1 in 4) or a random bowtie block.
    config = DedispersionConfig.make_random(max_toplevel_rank=8, gpu_valid=False)
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    if np.random.uniform() < 0.75:
        config.grouper = GpuBowtieGrouper.make_random_config(plan, low_threshold=bool(np.random.randint(2)))

    # Round trip: yaml -> config -> yaml.
    s = config.to_yaml_string()
    c2 = DedispersionConfig.from_yaml_string(s)
    assert c2.to_yaml_string() == s
    assert c2.grouper.to_yaml_string() == config.grouper.to_yaml_string()
    assert c2.has_grouper() == config.has_grouper() == (not config.grouper.empty())

    base = config.clone()
    base.grouper = GrouperConfig()
    base_yaml = base.to_yaml_string() + '\n'    # (to_yaml_string() has no final newline)
    assert 'grouper' not in base_yaml

    with tempfile.TemporaryDirectory(prefix='pirate_test_grouper_config_') as tmpdir:
        fn = os.path.join(tmpdir, 'x.yml')

        def from_file(text):
            with open(fn, 'w') as f:
                f.write(text)
            return GrouperConfig.from_yaml_file(fn)

        if not config.has_grouper():
            expect_raises(Exception, lambda: from_file(base_yaml), words=['grouper'], what='test_grouper_config: a file with no grouper block')
            return

        gc = config.grouper
        items = _block_items(gc)

        # The same block from a grouper-only file (with unrelated keys, which are ignored), and
        # from a full config.
        extra = 'notes: [1, 2, {a: b}]\n' if (np.random.uniform() < 0.5) else ''
        assert from_file(extra + _render_block(items)).to_yaml_string() == gc.to_yaml_string()
        assert from_file(s).to_yaml_string() == gc.to_yaml_string()

        # Single mutations of the block, which must raise when the config is read.
        R = int(gc.params['dm_reach'])
        rmax = GpuBowtieGrouper.max_dm_reach(plan)
        drop = lambda k: [(a, b) for (a, b) in items if a != k]
        swap = lambda k, v: [(a, (v if (a == k) else b)) for (a, b) in items]

        mutations = [
            ('missing type', drop('type'), ['type']),
            ('missing snr_threshold', drop('snr_threshold'), ['snr_threshold']),
            ('zero threshold', swap('snr_threshold', '0'), ['snr_threshold']),
            ('negative threshold', swap('snr_threshold', str(-np.random.uniform(0.1, 10))), ['snr_threshold']),
            ('infinite threshold', swap('snr_threshold', np.random.choice(['.inf', '-.inf', '.nan'])), ['snr_threshold']),
            ('duplicate key', items + [items[np.random.randint(len(items))]], ['duplicate']),
            ('non-scalar param', swap('waist_bins', np.random.choice(['[1, 2]', '{a: 1}'])), ['waist_bins']),
            ('missing bowtie key', drop(np.random.choice(['dm_reach', 'waist_bins', 'max_events_per_beam'])), []),
            ('unknown key', items + [('dm_range', '3')], ['dm_range']),
            ('float bowtie key', swap('waist_bins', '1.5'), ['waist_bins']),
            ('boolean bowtie key', swap('max_events_per_beam', 'true'), ['max_events_per_beam']),
            ('dm_reach out of range', swap('dm_reach', str(np.random.choice([-1, 33, 100]))), ['dm_reach']),
            ('waist_bins out of range', swap('waist_bins', str(np.random.choice([-1, 17]))), ['waist_bins']),
            ('max_events_per_beam out of range', swap('max_events_per_beam', str(np.random.choice([0, 33]))), ['max_events_per_beam']),
            ('threshold that overflows float32', swap('snr_threshold', '1.0e+39'), ['snr_threshold']),
            ('bad type', swap('type', np.random.choice(['"two stage"', '"3d"', '"bow-tie"'])), ['type']),
        ]

        for (what, mitems, words) in mutations:
            text = base_yaml + _render_block(mitems)
            expect_raises(Exception, lambda: DedispersionConfig.from_yaml_string(text), words=words, what=f'test_grouper_config: {what}')
            expect_raises(Exception, lambda: from_file(text), words=words, what=f'test_grouper_config: {what} (grouper-only file)')

        # The old flat keys get a targeted error.
        k = np.random.choice(['grouper_snr_threshold', 'grouper_dm_reach', 'grouper_waist_bins', 'grouper_max_events_per_beam'])
        expect_raises(Exception, lambda: DedispersionConfig.from_yaml_string(s + f'\n{k}: 3\n'), words=[k, 'grouper:'], what='test_grouper_config: an old flat key')

        # A dm_reach over the seam limit passes the plan-free checks, and fails with the plan.
        if rmax < 32:
            r = int(np.random.randint(rmax + 1, 33))
            c3 = DedispersionConfig.from_yaml_string(base_yaml + _render_block(swap('dm_reach', str(r))))
            expect_raises(Exception, lambda: DedispersionPlan(c3, mega_ringbuf=False, gpu_kernels=False), words=['dm_reach'], what='test_grouper_config: dm_reach over the seam limit')
            expect_raises(Exception, lambda: c3.grouper.validate(plan), words=['dm_reach'], what='test_grouper_config: dm_reach over the seam limit (validate)')
            c3.grouper.validate()    # plan-free: passes
        else:
            assert R <= rmax
