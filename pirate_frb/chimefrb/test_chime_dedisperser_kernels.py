"""Check that every GPU kernel of the chimefrb port's dedispersion chain is compiled.

Dispatched from ``python -m pirate_frb test --cfrb``.

The chain, for each target config, is::

    GpuTreeGriddingKernel -> GpuDedispersionKernel (stage 1, per primary tree)
        [+ GpuLaggedDownsamplingKernel] -> MegaRingbuf
        -> GpuSbDedispersionKernel -> sb_out -> GpuPeakFindingKernel  (per tree)
                                            -> GpuPfSquare

and the target configs are the dedispersion files in configs/chimefrb/: 4096-sample chunks of
CHIME's 0.98304 ms samples, float32, one beam, the ring buffer entirely on the GPU. They are
written out below (CHIME_CONFIG_YAML) rather than read from configs/, which is not packaged with
pirate_frb. test_chime_dedisperser.test_chime_configs() checks that the two agree.

Nothing is launched: the check constructs and allocates every kernel, which is enough to
fail, with the kernel registry's message, if a row is missing from makefile_helper.py.
"""

import numpy as np

from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
from ..core import BumpAllocator
from ..kernels import (GpuDedispersionKernel, GpuLaggedDownsamplingKernel, GpuPeakFindingKernel,
                       GpuPfSquare, GpuSbDedispersionKernel, GpuTreeGriddingKernel)
from ..utils import atomic_print


def _config_yaml(subband_counts, num_early_triggers, wt_dm_downsampling, wt_time_downsampling):
    """A dedispersion config of configs/chimefrb/, as yaml text.

    'num_early_triggers' and 'wt_time_downsampling' are lists with one element per primary tree."""

    trees = [f'  - {{num_early_triggers: {e}, max_width: {w}, wt_dm_downsampling: {wt_dm_downsampling}, wt_time_downsampling: {t}}}'
             for (e, w, t) in zip(num_early_triggers, [32, 16, 8, 4], wt_time_downsampling)]

    return f"""
zone_nfreq: [16384]
zone_nfreq_coarse: [1024]
zone_freq_edges: [400, 800]
time_sample_ms: 0.98304
toplevel_tree_rank: 15
time_samples_per_chunk: 4096
dtype: float32
frequency_subband_counts: {subband_counts}
primary_trees:
""" + '\n'.join(trees) + """
beams_per_gpu: 1
beams_per_batch: 1
num_active_batches: 1
future_write_max_samples: 0
max_gpu_clag: 10000
"""


# The dedispersion files in configs/chimefrb/: {filename: yaml text}. No subbands; three overlapping half-bands plus the
# full band; 16 subbands and early triggers, with peak-finding weights per 64 or 16 trial DMs.
CHIME_CONFIG_YAML = {
    'dedisperser_nosb.yml': _config_yaml([0,0,0,0,1], [0,0,0,0], 64, [64,64,64,64]),
    'dedisperser_sb.yml': _config_yaml([0,0,0,3,1], [0,0,0,0], 64, [64,64,64,64]),
    'dedisperser_sb2_et_wt64.yml': _config_yaml([0,5,7,3,1], [0,1,2,3], 64, [512,256,128,64]),
    'dedisperser_sb2_et_wt16.yml': _config_yaml([0,5,7,3,1], [0,1,2,3], 16, [512,256,128,64]),
}


def _construct(tag, what, cls, *args):
    """Construct a kernel, adding the config and the kernel to the registry's message."""

    try:
        return cls(*args)
    except Exception as e:
        raise RuntimeError(f'test_chime_dedisperser_kernels: {tag}: {what}: {e}') from e


def _check_config(tag):
    """'tag' is a key of CHIME_CONFIG_YAML."""

    config = DedispersionConfig.from_yaml_string(CHIME_CONFIG_YAML[tag])
    plan = DedispersionPlan(config)
    npri = plan.num_primary_trees
    B = plan.beams_per_batch

    assert np.dtype(plan.dtype) == np.float32
    assert plan.mega_ringbuf.host_global_nseg == 0

    kernels = [ _construct(tag, 'GpuTreeGriddingKernel', GpuTreeGriddingKernel,
                           plan.tree_gridding_kernel_params) ]

    for ipri in range(npri):
        kernels.append(_construct(tag, f'stage-1 GpuDedispersionKernel, ipri={ipri}',
                                  GpuDedispersionKernel, plan.stage1_dd_kernel_params[ipri]))

    if npri > 1:
        kernels.append(_construct(tag, 'GpuLaggedDownsamplingKernel',
                                  GpuLaggedDownsamplingKernel, plan.lds_params))

    for itree in range(plan.ntrees):
        tree = plan.trees[itree]
        pf_params = plan.stage2_pf_params[itree]
        what = f'itree={itree}'

        sb = _construct(tag, f'GpuSbDedispersionKernel, {what}', GpuSbDedispersionKernel,
                        plan.stage2_dd_kernel_params[itree], tree.frequency_subbands)
        pf = _construct(tag, f'GpuPeakFindingKernel, {what}', GpuPeakFindingKernel, pf_params)

        # The peak-finder reads sb_out (B, Dpf, M, nt_ds) as it stands, and GpuPfSquare sees
        # it with (Dpf, M) flattened.
        M = tree.frequency_subbands.M
        assert sb.Dpf == (pf_params.ndm_out << pf.K)
        assert tree.nt_ds == pf_params.nt_out * pf_params.time_downsampling
        assert pf.fs.M == M

        sq = _construct(tag, f'GpuPfSquare, {what}', GpuPfSquare,
                        tree.primary_tree.max_width, plan.beams_per_gpu, B,
                        sb.Dpf * M, tree.nt_ds, 1)          # nt_out=1

        kernels += [sb, pf, sq]

    allocator = BumpAllocator('af_gpu | af_zero', -1)
    for k in kernels:
        k.allocate(allocator)

    atomic_print(f'test_chime_dedisperser_kernels: {tag}: {len(kernels)} kernels constructed'
                 f' and allocated ({npri} primary trees, {plan.ntrees} trees)')


def test_chime_dedisperser_kernels(iteration=0):
    """Deterministic, so it runs on iteration 0 only (see notes/unit_tests.md)."""

    if iteration != 0:
        return

    for name in CHIME_CONFIG_YAML:
        _check_config(name)
