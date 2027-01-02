"""The test of normalized_mean_square(), which the run directory gets from the globals unweighted_dd_variance_{i} and the weights.

Dispatched from ``python -m pirate_frb test --cfrb``. It compares with a plain loop over the elements. The weights change
with time, and some are 0, in some of the time cells or in all of them. Some elements are inf or NaN. Also wrong shapes.

MEASURED, by mutating the code: the iterations out of 20 (seed 137) that fail. The weights not squared: 20; the mean of weights^2 times the mean of
the variance: 18; time cells with weight 0 counted in the mean: 10.
"""

import numpy as np

from ..tests.pipeline_testutils import default_rng, expect_raise
from ..tests.test_pipeline_dedisperser import random_weights
from .normalized_mean_square import normalized_mean_square


def test_normalized_mean_square(iteration=0, rng=None):
    """One random case of the test of normalized_mean_square() (module docstring)."""

    import cupy as cp

    rng = default_rng(rng)
    shape = (1,) + tuple(int(rng.integers(1, n + 1)) for n in (12, 16, 6, 8))        # (1, ndm_wt, nt_wt, N, P)
    (_, ndm_wt, nt_wt, N, P) = shape

    # Some weights are 0, and in some elements all of them.
    w = random_weights(rng, shape) * (rng.uniform(size=(1, ndm_wt, 1, N, P)) < 0.8)
    v = rng.uniform(size=shape) * (rng.uniform(size=shape) < 0.9) * 10.0**rng.uniform(-3, 3)

    # Sometimes, a few elements are inf or NaN.
    for a in (w, v):
        if rng.uniform() < 0.5:
            some = (rng.uniform(size=shape) < rng.choice([0.002, 0.05]))
            a[some] = rng.choice([np.inf, np.nan], size=int(some.sum()))
    (w, v) = (w.astype(np.float32), v.astype(np.float32))

    want = np.zeros((ndm_wt, N, P))
    for (d, n, p) in np.ndindex(want.shape):
        x = [float(w[0, d, k, n, p])**2 * float(v[0, d, k, n, p]) for k in range(nt_wt) if (w[0, d, k, n, p] != 0)]
        want[d, n, p] = (sum(x) / len(x)) if x else 0

    got = normalized_mean_square(cp.asarray(v), cp.asarray(w))
    assert isinstance(got, cp.ndarray) and (got.shape, got.dtype) == (want.shape, np.float64), (type(got), got.shape, got.dtype)
    assert np.allclose(got.get(), want, rtol=1e-12, atol=0, equal_nan=True), \
        f'normalized_mean_square(): not the mean of weights^2 * variance over the times when the weight is not 0, for shape {shape}'

    # A wrong shape, of one of the arguments or of both.
    (g_v, g_w) = (cp.asarray(v), cp.asarray(w))
    axis = int(rng.integers(5))
    longer = lambda a: cp.concatenate([a, a], axis=axis)
    expect_raise(ValueError, normalized_mean_square, longer(g_v), g_w, match='shape')
    expect_raise(ValueError, normalized_mean_square, g_v, longer(g_w), match='shape')
    expect_raise(ValueError, normalized_mean_square, g_v[0], g_w[0], match='shape')
