"""Randomized unit test for CautiousVarianceEstimator.

Dispatched from ``python -m pirate_frb test --cfrb``.

check_kernels() compares the CUDA kernels with the numpy reference on a random stream (check_stream() in
vibe_coded/joint_fit_testutils.py). It checks

  - THE SUMS OF SQUARES, against those of the exact fit, on well-constrained windows. The kernels' residual differs from the exact one by a
    vector e, whose length is at most ExactFit.tolerance(). The square root of a sum of squares is the length of a vector, too. So if
    q is the square root of the sum of one (channel, vbin of 32 samples), and q' that of the reference, then the sum of (q - q')^2 is at most |e|^2.
  - THE RUNNING VARIANCE V, against the reference's recursion on the KERNELS' sums since the first chunk, within float32 rounding.

The yaml form and the arguments are tested in test_bonsai_joint_fit_transforms.py.
"""

import numpy as np

from . import CautiousVarianceEstimator, ReferenceCautiousVarianceEstimator
from ..vibe_coded import JointSplineFitSettings
from ..vibe_coded.joint_fit_testutils import EPS32, LARGE_EVERY, NUM_STREAMS, check_stream, geometry_params, geometry_plan, random_stream
from .test_bonsai_mask_filling_kernel import TOL_VD, random_state
from .test_mask_filling_joint_detrender import random_rates
from ..vibe_coded.testutils import default_rng


# A corrected sum of squares that overflows float32 counts as masked. With this correction, and noise of rms 1, that
# happens in about half of the vbins without masked samples: a sum of 34 or more overflows.
OVERFLOW_CORRECTION = 1.0e37

# The largest difference of V from that of a reference that runs on its own, relative to its 2-norm. MEASURED (3000 streams): at most 1.7e-4.
OWN_TOL = 1.0e-3


def check_kernels(rng, large=False, measure=None):
    """A random stream, with a random correction. In a tenth of the draws, it makes many sums overflow."""
    s = random_stream(rng, large=large)
    (B, F, C, U, P, h, nf) = s.geometry
    correction = float(rng.uniform(0.5, 2.0)) if (rng.uniform() < 0.9) else OVERFLOW_CORRECTION
    (dt, var_weight) = (1.0e-3, random_rates(rng)[0])
    t = CautiousVarianceEstimator(geometry_params(s.geometry), dt * (32.0 / var_weight)**1.5, correction,
                                  settings=JointSplineFitSettings(max_iterations=s.max_iterations))
    state = np.stack([random_state(rng, x)[:2] for x in s.sigma])

    def compare(c, name, got, want):
        if name == 'squares':
            if c.record is not None:
                c.record['overflow'] = bool((got * correction > np.finfo(np.float32).max).any())
            if not want.any():
                assert not got.any(), f'the sums of squares should be 0, {c.where}'        # the fit has failed, or there are no data
            elif c.fits[0].well:
                c.require('squares', float(np.sqrt(((np.sqrt(got) - np.sqrt(want))**2).sum())), c.fits[0].tolerance(c.flags[0], c.iterations[0]))
        else:
            # V and its denominator D are averages of numbers >= 0. Every vbin since the first chunk adds a few roundings.
            assert name in ('V', 'state'), name
            c.require(name, float((np.abs(got - want) / np.maximum(want, 1.0e-300)).max()), TOL_VD * EPS32 * (1 + (c.k + 1) * U // 32))

    make_reference = lambda joint_fit: ReferenceCautiousVarianceEstimator(F, U, P, h, nf, t.var_weight, correction, joint_fit)
    own_tolerance = OWN_TOL if (correction < OVERFLOW_CORRECTION) else None      # a tiny error of a sum can decide whether it overflows
    check_stream(rng, s, t, make_reference, compare, state=('pa_state', 'state', state), own_tolerance=own_tolerance, measure=measure,
                 plan=geometry_plan(s.geometry, dt_sample=dt))
    assert np.isclose(t.var_weight, var_weight, rtol=1.0e-12)


def test_cautious_variance_estimator(iteration=0, rng=None):
    """Random streams through the kernels, against the reference."""
    rng = default_rng(rng)
    for _ in range(NUM_STREAMS):
        check_kernels(rng)
    if iteration % LARGE_EVERY == 0:
        check_kernels(rng, large=True)
