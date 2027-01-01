"""Check that every GPU kernel that ChimeDedisperser needs for the CHIME configs is compiled.

Dispatched from ``python -m pirate_frb test --vibe``.

The configs are the dedispersion files in configs/chimefrb/: 4096-sample chunks of
CHIME's 0.98304 ms samples, float32, one beam, the ring buffer entirely on the GPU. They are
written out below (CHIME_CONFIG_YAML) rather than read from configs/, which is not packaged with
pirate_frb. test_chime_dedisperser.test_chime_configs() checks that the two agree.

Nothing is allocated or launched: the check constructs a GpuDedisperser, which is enough to
fail, with the kernel registry's message, if a row is missing from makefile_helper.py.
"""

from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
from ..GpuDedisperser import GpuDedisperser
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


def test_chime_dedisperser_kernels(iteration=0):
    """Deterministic, so it runs on iteration 0 only (see notes/unit_tests.md)."""

    import cupy as cp

    if iteration != 0:
        return

    for (name, text) in CHIME_CONFIG_YAML.items():
        plan = DedispersionPlan(DedispersionConfig.from_yaml_string(text), input_freq_descending=True)
        assert plan.mega_ringbuf.host_global_nseg == 0
        try:
            GpuDedisperser(plan, cp.cuda.Device().id, unweighted_dd_variance=True)
        except Exception as e:
            raise RuntimeError(f'test_chime_dedisperser_kernels: {name}: {e}') from e

    atomic_print(f'test_chime_dedisperser_kernels: all kernels are compiled for {", ".join(CHIME_CONFIG_YAML)}')
