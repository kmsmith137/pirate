"""Randomized unit test for AspirationalDataWeights, and for the function channel_frequencies() that it uses.

Dispatched from ``python -m pirate_frb test --vibe``."""

import numpy as np
import yaml

from ..pirate_pybind11 import DedispersionConfig
from ..pipeline import Pipeline
from . import AspirationalDataWeights
from ..tests.pipeline_testutils import ToyGlobalSource, default_rng, expect_raise, init_context, make_context, make_params, make_plan, run_batch
from ..pipeline.utils import transform_from_yaml_dict, yaml_string
from .utils import CHIME_FREQ_RANGE, channel_frequencies


def _check_weights(rng):
    """The weights for a random V, against the formula in float64, on two launches.

    Also: the yaml form (a round trip through text), and that the intensity and the mask are not changed. In some channels and vbins, V is 0. In some
    of the draws, a few values of V are so small that 1/V is not a float32: there, W must be finite."""
    import cupy as cp

    (B, F, h) = (int(rng.integers(1, 3)), int(rng.integers(1, 300)), 32 * int(rng.integers(0, 9)))
    (U, P) = (32 * int(rng.integers(max(h//32, 1), 20)), 32 * int(rng.integers(h//32, 12)))
    params = make_params(U, P, nt_node=h, nfreq_intervals=int(h > 0))
    (lo, hi) = (float(rng.uniform(300, 600)), float(rng.uniform(700, 1500)))
    d = {'class_name': 'AspirationalDataWeights', 'spectral_index': float(rng.uniform(-3, 3)) * int(rng.uniform() < 0.9)}
    where = f'AspirationalDataWeights: {(B, F, U, P, h)=}, band=({lo}, {hi}), {d=}'

    t = transform_from_yaml_dict(yaml.safe_load(yaml_string(d)), params)
    assert isinstance(t, AspirationalDataWeights) and (t.to_yaml_dict() == d), where
    shape = (F, (h + U + P) // 32)
    source = ToyGlobalSource(params, {'V': (shape, 'float32')})
    ctx = make_context(Pipeline([source, t]), make_plan(B, F, F, U, freq_range=(lo, hi)))

    f = hi - (np.arange(F) + 0.5) * (hi - lo) / F                     # the highest frequency is first
    factor = (f / np.sqrt(lo * hi))**d['spectral_index']
    for k in range(2):
        V = 10.0**rng.uniform(-12, 12, size=(B, *shape)) * (rng.uniform(size=(B, *shape)) < 0.8)
        V *= rng.uniform(size=(B, F, 1)) < 0.8
        tiny = (rng.uniform(size=V.shape) < 0.01) & (rng.uniform() < 0.3)
        V = np.where(tiny, 1.2e-38, V).astype(np.float32)             # close to the smallest normal float32
        source.values['V'] = V
        x = cp.asarray(rng.normal(size=(B, F, U + P)), dtype=cp.float32)
        m = cp.asarray(rng.integers(0, 1 << 32, size=(B, F, (U + P) // 32), dtype=np.uint32))
        with run_batch(ctx, x, m, ichunk=k) as b:
            source.launch(ctx)
            t.launch(ctx)
            W = cp.asnumpy(ctx.get_global('W')).astype(np.float64)
        assert (b.intensity == x).all() and (b.rfi_mask == m).all(), f'{where}: the input has changed'
        assert W.shape == V.shape and np.isfinite(W).all() and (W[V == 0] == 0).all(), where
        want = np.divide(factor[:, None], V.astype(np.float64), out=np.zeros(V.shape), where=(V > 0))
        ok = want < 1.0e38
        assert np.allclose(W[ok], want[ok], rtol=1.0e-6, atol=0), where
        assert ((W[~ok] == 0) | (np.abs(W[~ok] / want[~ok] - 1) < 1.0e-6)).all(), where


def _check_channel_frequencies(rng):
    """channel_frequencies() with several frequency zones, against a loop, and at CHIME's band."""
    def config(zone_nfreq, edges):
        c = DedispersionConfig()
        (c.zone_nfreq, c.zone_freq_edges) = (list(zone_nfreq), list(edges))
        return c

    zone_nfreq = [int(n) for n in rng.integers(1, 50, size=int(rng.integers(1, 5)))]
    edges = np.sort(rng.uniform(300, 1500, size=len(zone_nfreq) + 1))
    want = [lo + (i + 0.5) * (hi - lo) / n for (n, lo, hi) in zip(zone_nfreq, edges[:-1], edges[1:]) for i in range(n)]
    assert np.allclose(channel_frequencies(config(zone_nfreq, edges)), want[::-1], rtol=1.0e-12, atol=0)
    chime = channel_frequencies(config([16384], CHIME_FREQ_RANGE))
    assert np.allclose(chime[[0, 1, 16383]], [800 - 400/32768, 800 - 3*400/32768, 400 + 400/32768], rtol=1.0e-12, atol=0)


def _check_refusals():
    """Arguments that the constructor refuses, and a chain without V."""
    params = make_params(1024, 128)
    for bad in (float('nan'), float('inf')):
        expect_raise(ValueError, AspirationalDataWeights, params, bad, match='spectral_index')
    expect_raise(TypeError, AspirationalDataWeights, params, '-1')
    expect_raise(RuntimeError, init_context, AspirationalDataWeights(params, -1.0), make_plan(1, 64, 64, 1024), match="global 'V'")


def test_aspirational_data_weights(iteration=0, rng=None):
    """One random draw of each check, and on iteration 0 the refusals."""
    rng = default_rng(rng)
    _check_weights(rng)
    _check_channel_frequencies(rng)
    if iteration == 0:
        _check_refusals()
