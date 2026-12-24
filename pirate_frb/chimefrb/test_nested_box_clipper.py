"""Randomized unit tests for the nested-box clipper, GpuNestedBoxClipper, and its numpy reference.

Dispatched from ``python -m pirate_frb test --cfrb``.

``test_reference_nested_box_clipper()`` checks the two statistical properties that the definition is
built on (see ReferenceNestedBoxClipper): independent noise has significance 0 +- 1 whatever the mask,
and with lags, a narrow pulse has significance 0.
"""

import numpy as np

from .ReferenceNestedBoxClipper import box_significance
from .testutils import default_rng as _default_rng, random_good_samples


def _random_power_of_two(rng, lo, hi):
    """A random power of two in [lo, hi], where lo and hi are powers of two."""
    return 2 ** int(rng.integers(int(np.log2(lo)), int(np.log2(hi)) + 1))


def random_boxes(rng):
    """Random box sizes and lags, (outer, inner, lags), where lags is None half of the time or more."""
    outer = (_random_power_of_two(rng, 2, 64), _random_power_of_two(rng, 2, 1024))
    inner = tuple(_random_power_of_two(rng, 1, n) for n in outer)
    nlag = outer[1] // inner[1]
    lags = None
    if (nlag >= 2) and (rng.uniform() < 0.7):
        l0 = int(rng.integers(1, min(nlag, 5)))
        lags = (l0, int(rng.integers(l0, min(nlag, l0 + 12))))
    return (outer, inner, lags)


# -------------------------------------------------------------------------------------------------


def _check_noise(rng, outer, inner, lags):
    """Independent noise with a random mask. Every box has significance 0 +- 1, exactly, so the mean over
    independent boxes must be close to 0, and the mean square close to 1."""

    (F, T) = (outer[0] * max(1, 128 // outer[0]), outer[1] * max(1, 4096 // outer[1]))
    good = random_good_samples(rng, 1, F, T)
    s = np.where(good, rng.standard_normal((1, F, T)), 0.0)

    # Every second box along each axis: these don't overlap, so they are independent.
    z = box_significance(s, good, outer, inner, lags)[:, ::2, ::2]
    z = z[np.isfinite(z)]
    if len(z) < 100:
        return

    # The worst case for the scatter of these means is one inner box per outer box, where
    # z = (x^2 - 1) / sqrt(2) with x a normal number: then <z^4> = 15.
    tag = f'outer={outer}, inner={inner}, lags={lags}, {len(z)} boxes'
    (m1, m2) = (float(np.mean(z)), float(np.mean(z**2)))
    assert abs(m1) < 7.0 / np.sqrt(len(z)), f'noise: mean significance {m1}, expected 0 ({tag})'
    assert abs(m2 - 1.0) < 7.0 * np.sqrt(14.0 / len(z)), f'noise: mean square significance {m2}, expected 1 ({tag})'


def _check_narrow_pulse(rng, outer, inner, lags):
    """A pulse on a background of zeros, at a random time in each channel. If it is at most
    (l0 - 1) * Ti + 1 samples long, no pair of inner boxes sees it in both boxes, so the significance is
    exactly 0. A pulse that is longer by one sample is seen, if it starts at the end of an inner box."""

    (Fo, To) = outer
    Ti = inner[1]
    good = np.ones((1, Fo, To), dtype=bool)
    width = (lags[0] - 1) * Ti + 1

    s = np.zeros((1, Fo, To))
    for f in range(Fo):
        t = int(rng.integers(0, To - width + 1))
        s[0, f, t:t+width] = rng.uniform(0.5, 2.0)
    if inner[0] == 1:
        assert np.all(box_significance(s, good, outer, inner, lags) == 0.0)

    # In an inner box of several channels, a pulse has to be at the same time in all of them.
    s = np.zeros((1, Fo, To))
    t = int(rng.integers(0, To - width + 1))
    s[0, :, t:t+width] = 1.0
    assert np.all(box_significance(s, good, outer, inner, lags) == 0.0)

    s[:] = 0.0
    t = Ti * int(rng.integers(1, To // Ti - lags[0] + 1)) - 1
    s[0, :, t:t+width+1] = 1.0
    assert np.all(box_significance(s, good, outer, inner, lags) > 0.0)


def test_reference_nested_box_clipper(iteration=0, rng=None, verbose=False):
    """The statistical properties of ReferenceNestedBoxClipper, for one random choice of boxes and lags."""

    rng = _default_rng(rng)
    (outer, inner, lags) = random_boxes(rng)

    _check_noise(rng, outer, inner, lags)
    if lags is not None:
        _check_narrow_pulse(rng, outer, inner, lags)
