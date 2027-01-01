"""The joint spline fits of the two transforms that also run bonsai's variance estimator: MaskFillingJointDetrender and CautiousVarianceEstimator.

The checks are those of vibe_coded/test_joint_fit_transform.py, which says what they are. What is special to each transform is
tested in test_mask_filling_joint_detrender.py and test_cautious_variance_estimator.py.

Dispatched from ``python -m pirate_frb test --cfrb``.
"""

from ..vibe_coded.test_joint_fit_transform import check_transforms, time_transforms
from ..vibe_coded.testutils import default_rng
from ..vibe_coded.utils import CHIME_DT_SAMPLE
from . import CautiousVarianceEstimator, MaskFillingJointDetrender


(NAN, INF) = (float('nan'), float('inf'))

# See TRANSFORMS in vibe_coded/test_joint_fit_transform.py.
TRANSFORMS = {
    'MaskFillingJointDetrender': dict(
        cls=MaskFillingJointDetrender, nfits=2, limit=16, reads=(), creates=('V', 'W'),
        args=dict(variance_timescale=200.0, reweighting_timescale=400.0, mask_fill_variance_floor=0.02, seed=137), prelude=400.0,
        refused=[('variance_timescale', -1.0), ('reweighting_timescale', INF), ('mask_fill_variance_floor', 0.0), ('mask_fill_variance_floor', 1.01), ('mask_fill_variance_floor', NAN)]),
    'CautiousVarianceEstimator': dict(
        cls=CautiousVarianceEstimator, nfits=1, limit=16, reads=(), creates=('V',),
        args=dict(variance_timescale=200.0, variance_correction=1.0044), prelude=(200.0**2 * CHIME_DT_SAMPLE)**(1/3),      # 3.4 s
        refused=[('variance_timescale', -1.0), ('variance_correction', 0.0), ('variance_correction', NAN), ('variance_correction', INF)]),
}


def test_bonsai_joint_fit_transforms(iteration=0, rng=None):
    """All checks of vibe_coded/test_joint_fit_transform.py, for these two transforms."""
    check_transforms(iteration, default_rng(rng), TRANSFORMS)


def time_selected():
    """The time per launch of these two transforms, for one beam of CHIME data."""
    time_transforms(TRANSFORMS, [(name, 16384) for name in TRANSFORMS])
