"""What every transform has in common, tested for the transforms of pirate_frb.vibe_coded.

Dispatched from ``python -m pirate_frb test --vibe``.

The tests of the base classes and of the pipelines, in pirate_frb/tests/test_pipeline.py, use toy transforms. Here, the same checks run for the real
ones: which parameters they need, and which attributes are only known after the initialization. Nothing is launched.
"""

from . import (AspirationalDataWeights, CautiousDetrender, GpuNestedBoxClipper, IntensityVarianceEstimator, JointDetrender)
from .utils import check_no_search
from ..pipeline import Pipeline, PipelineDedisperser, RfiMaskPipeline
from ..tests.pipeline_testutils import (NO_SEED, NO_SPLINES, ToyFlags, check_late_attributes, check_missing_params, default_rng, expect_raise,
                                        init_context, make_params, make_plan)


def _check_missing_params(rng):
    """Every transform with every parameter that it needs missing."""
    p = make_params(256, 128, nt_node=int(rng.choice([32, 64, 128])), nfreq_intervals=int(rng.integers(1, 4)), seed=int(rng.integers(1, 1 << 63)))
    check_missing_params(p, [(lambda p: CautiousDetrender(p, 8.0, 0.02, 0.0), (NO_SEED, NO_SPLINES)),
                             (lambda p: JointDetrender(p), (NO_SPLINES,)),
                             (lambda p: JointDetrender(p, 'W'), (NO_SPLINES,)),
                             (lambda p: IntensityVarianceEstimator(p, 1.0, 0.2, 0.1, 0.0), ()),
                             (lambda p: AspirationalDataWeights(p, -1.0), ()),
                             (lambda p: GpuNestedBoxClipper(p, (16, 16), (16, 1), 4.5, None, (60.0, 0.003)), ())])


def _check_late_attributes():
    """The attributes that are only known after the initialization."""
    params = make_params(1024, 128, nt_node=128, nfreq_intervals=2, seed=1)
    transforms = [
        GpuNestedBoxClipper(params, (16, 16), (16, 1), 4.5, None, (60.0, 0.003)),
        JointDetrender(params),
        CautiousDetrender(params, 8.0, 0.02, 0.0),
        IntensityVarianceEstimator(params, 1.0, 0.2, 0.1, 0.0),
        AspirationalDataWeights(params, -1.0)]
    V = {'V': ((64, 40), 'float32')}
    check_late_attributes(transforms, {'CautiousDetrender': ('kappa',), 'IntensityVarianceEstimator': ('line_halfwidth', 'nfreq_local')},
                          needed_globals={'CautiousDetrender': V, 'AspirationalDataWeights': V})


def _check_search_plans(rng):
    """PipelineDedisperser refuses a plan without the ring buffer or the kernels, or for the other order of the channels. And check_no_search()."""

    from ..pirate_pybind11 import DedispersionPlan

    params = make_params(256, 0)
    config = make_plan(1, 128, 64, 256).config
    for kwargs in (dict(mega_ringbuf=False, gpu_kernels=False), dict(), dict(gpu_kernels=False, input_freq_descending=True)):
        t = PipelineDedisperser(params, unweighted_dd_variance=bool(rng.integers(2)))
        expect_raise(RuntimeError, init_context, t, DedispersionPlan(config, **kwargs), match='PipelineDedisperser: expected a dedispersion plan with')

    clipper = lambda: GpuNestedBoxClipper(params, (16, 16), (16, 1), 4.5, None, None)
    check_no_search(Pipeline([RfiMaskPipeline([clipper()]), clipper()]), 'my_file.yml')
    for kernels in (False, True):
        chain = Pipeline([clipper(), Pipeline([ToyFlags(params, True, kernels)])])
        expect_raise(ValueError, check_no_search, chain, 'my_file.yml', match='my_file.yml: the chain has a transform')


def test_transform_interface(iteration=0, rng=None):
    """Everything is checked in the first iteration."""
    if iteration > 0:
        return
    rng = default_rng(rng)
    _check_missing_params(rng)
    _check_late_attributes()
    _check_search_plans(rng)
