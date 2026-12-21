"""Choosing a grouper, outside a stream (run by 'test --pyg').

test_grouper_selection(): make_grouper() builds every registered grouper type from its block,
and refuses unknown types and foreign options; 'run server' refuses a python grouper in-process
(unless -x or -G); 'run grouper' refuses the toy-only options for another grouper;
register_grouper_class() adds a python grouper type at runtime; and select_grouper(), the
commands' rule for which grouper runs, against a direct statement of the rule.
"""

import numpy as np

from .. import DedispersionConfig, DedispersionPlan, FrbEventList, GrouperConfig
from ..core import XEngineMetadata
from ..kernels import GpuBowtieGrouper, PythonGrouper


# An example block of each registered grouper type, for test_grouper_selection(): a function of
# the plan. (When a type is added to make_grouper.GROUPER_CLASSES, add it here.)
_EXAMPLE_BLOCKS = {
    'bowtie': lambda plan: GpuBowtieGrouper.make_random_config(plan),
    'toy': lambda plan: GrouperConfig('toy', float(np.random.choice([7.5, 9.0, 10.0]))),
    'two_stage': lambda plan: GrouperConfig('two_stage', 10.0, dict(dm_reach=8, waist_bins=1, halo_size=2, dm_tolerance=1.5,
                                                                    time_tolerance=1.5, timeout_ms=400,
                                                                    timeout_policy='discard')),
}


def test_grouper_selection():
    """Choosing a grouper, outside the replay: make_grouper() builds every registered type with its
    config, and refuses unknown types and foreign options; 'run server' refuses a python grouper
    in-process (unless -x or -G); 'run grouper' refuses the toy-only options for another grouper;
    and register_grouper_class() adds a python grouper type at runtime (_check_registration())."""

    import cupy as cp
    from ..make_grouper import GROUPER_CLASSES, make_grouper
    from ..run_server import check_grouper_mode
    from ..run_grouper import check_toy_only_options

    assert set(_EXAMPLE_BLOCKS) == set(GROUPER_CLASSES), (sorted(_EXAMPLE_BLOCKS), sorted(GROUPER_CLASSES))

    config = DedispersionConfig.make_random(max_toplevel_rank=8, single_beam=True)
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    xmd = XEngineMetadata.make_fiducial(list(config.zone_nfreq), list(config.zone_freq_edges), [7], 1.0)
    xmd.seq_per_frb_time_sample = 1
    xmd.dt_ns_per_seq = int(round(config.time_sample_ms * 1.0e6))
    config.time_sample_ms = xmd.dt_ns_per_seq / 1.0e6
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    dev = cp.cuda.runtime.getDevice()

    for (t, cls) in GROUPER_CLASSES.items():
        gc = _EXAMPLE_BLOCKS[t](plan)
        g = make_grouper(gc, plan, dev, 0, xmd)
        assert isinstance(g, cls) and (g.grouper_config.to_yaml_string() == gc.to_yaml_string()), (t, g.grouper_config)

        # A runtime option that the class doesn't take.
        try:
            make_grouper(gc, plan, dev, 0, xmd, no_such_option=1)
        except (ValueError, TypeError) as e:
            assert 'no_such_option' in str(e), str(e)
        else:
            raise AssertionError(f'make_grouper({t!r}) should have refused a foreign option')

        # 'run server': in-process needs a C++ grouper; -e and -G take any. 'run grouper': the
        # toy-only options are refused for another grouper.
        c = config.clone()
        c.grouper = gc
        server_config = {'sifter_ip_addr': '127.0.0.1:1', 'grouper_ip_addrs': ['127.0.0.1:2']}
        assert check_grouper_mode('external', server_config, c) == 'external'
        assert check_grouper_mode('none', server_config, c) == 'none'
        if gc.is_cpp_type():
            assert check_grouper_mode('in_process', server_config, c) == 'in_process'
        else:
            _expect_raise(lambda: check_grouper_mode('in_process', server_config, c), ['-x', t])
        for kw in (dict(delay=0.5), dict(histogram_stem='h')):
            if t == 'toy':
                check_toy_only_options(gc, **kw)
            else:
                _expect_raise(lambda: check_toy_only_options(gc, **kw), list(kw))

    _expect_raise(lambda: make_grouper(GrouperConfig('nope', 9.0), plan, dev, 0, xmd), ['nope'] + sorted(GROUPER_CLASSES))
    _check_registration(plan, dev, xmd)
    _check_select_grouper(plan)
    c = config.clone()
    c.grouper = GrouperConfig()
    _expect_raise(lambda: check_grouper_mode('in_process', {'sifter_ip_addr': '127.0.0.1:1'}, c), ['grouper:'])


class _RegisteredGrouper(PythonGrouper):
    """A minimal python grouper (no events), registered at runtime by _check_registration(). Its
    blocks take no params besides snr_threshold."""

    def __init__(self, plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None, grouper_config=None):
        super().__init__(plan, cuda_device_id, initial_chunk, xmd, sifter_client, grouper_config)

    @classmethod
    def validate_config(cls, grouper_config, plan=None):
        if grouper_config.params:
            raise ValueError(f"_RegisteredGrouper: unexpected key(s) {', '.join(grouper_config.params)}")

    def _process_batch(self, batch):
        return FrbEventList(), None


def _check_registration(plan, dev, xmd):
    """register_grouper_class(): a registered type is built by make_grouper() and checked by
    GrouperConfig.validate(); registering it again is a no-op; bad names, classes, and names that
    are taken are refused. The registry is restored afterwards."""

    from ..make_grouper import GROUPER_CLASSES, make_grouper, register_grouper_class

    t = 'test_registered_grouper'
    gc = GrouperConfig(t, 9.0)
    assert t not in GROUPER_CLASSES
    _expect_raise(lambda: gc.validate(plan), [t])

    try:
        register_grouper_class(t, _RegisteredGrouper)
        register_grouper_class(t, _RegisteredGrouper)     # the same class again: a no-op
        gc.validate(plan)
        g = make_grouper(gc, plan, dev, 0, xmd)
        assert type(g) is _RegisteredGrouper, type(g)
        _expect_raise(lambda: GrouperConfig(t, 9.0, dict(x=1)).validate(plan), ['unexpected', 'x'])

        class Other(_RegisteredGrouper):
            pass

        _expect_raise(lambda: register_grouper_class(t, Other), [t, '_RegisteredGrouper'])
        _expect_raise(lambda: register_grouper_class('bowtie', Other), ['bowtie', 'GpuBowtieGrouper'])
        _expect_raise(lambda: register_grouper_class('1abc', Other), ['identifier'])
        _expect_raise(lambda: register_grouper_class('other', GpuBowtieGrouper), ['PythonGrouper subclass'])
        _expect_raise(lambda: register_grouper_class('other', int), ['PythonGrouper subclass'])
    finally:
        # Registration lasts for the process: undo it, so that later iterations start clean.
        GROUPER_CLASSES.pop(t, None)



def _check_select_grouper(plan):
    """select_grouper(): the -c block if given, else the default; an error naming -c (and the
    hint) if there is neither; -t replaces the threshold of either; the inputs are unchanged;
    and a block that fails its checks is refused. Four random cases."""

    from ..make_grouper import select_grouper

    for _ in range(4):
        default = np.random.choice(['none', 'toy', 'bowtie'])
        default_gc = {'none': lambda: GrouperConfig(), 'toy': lambda: _EXAMPLE_BLOCKS['toy'](plan),
                      'bowtie': lambda: _EXAMPLE_BLOCKS['bowtie'](plan)}[default]()
        override = None if (np.random.uniform() < 0.5) else _EXAMPLE_BLOCKS['toy'](plan)
        snr_threshold = None if (np.random.uniform() < 0.5) else float(np.random.uniform(5, 15))
        hint = None if (np.random.uniform() < 0.5) else 'or run without one with -G'
        (d0, o0) = (default_gc.to_yaml_string(), None if (override is None) else override.to_yaml_string())

        f = lambda: select_grouper(default_gc, 'the test config', override, snr_threshold, who='test', hint=hint)
        if (override is None) and default_gc.empty():
            _expect_raise(f, ['test:', 'the test config', '-c'] + ([hint] if hint else []))
        else:
            gc = f()
            want = (default_gc if (override is None) else override).clone()
            if snr_threshold is not None:
                want.snr_threshold = snr_threshold
            assert gc.to_yaml_string() == want.to_yaml_string(), (gc, want)

        assert default_gc.to_yaml_string() == d0
        assert (override is None) or (override.to_yaml_string() == o0)

    # A block that fails its checks (here, a toy block with a param the toy doesn't take).
    _expect_raise(lambda: select_grouper(GrouperConfig('toy', 9.0, dict(x=1)), 'the test config', who='test'),
                  ['ToyGrouper', 'x'])


def _expect_raise(f, words):
    try:
        f()
    except (ValueError, RuntimeError, TypeError) as e:
        assert all(w in str(e) for w in words), (words, str(e))
        return
    raise AssertionError(f'should have raised, naming {words}')
