"""Numpy reference for GpuBadChannelMask, and the conversion from MHz ranges to channels.

The conversion is badchannel_keep().

rf_pipelines::badchannel_mask zeroes whole frequency channels, chosen by a list of (freq_lo,
freq_hi) ranges in MHz. The zeroing is trivial. The conversion from MHz to channel indices is
not: GpuBadChannelMask's constructor does it in C++ (src_lib/chimefrb/BadChannelMask.cu), and
badchannel_keep() below is the python version of the same arithmetic, which the unit
test holds the C++ to exactly.

The arithmetic is that of _bind_transform() in
../../extern/rf_pipelines/badchannel_mask.cpp, except for ranges at or beyond the edges of the band (see
badchannel_keep()). The old code has no reference implementation
of that arithmetic (its python transform in rf_pipelines/retirement_home follows different
rules), so misc/chimefrb/spot_checks/rfi_badchannel_mask/ runs the real transform to compare.
"""

import math
import operator

import numpy as np


# The old code's allowance for a frequency that is meant to be a channel edge but is off by
# roundoff, in CHANNEL units (not MHz). See badchannel_keep().
FUDGE = 1.0e-3


def badchannel_keep(mask_ranges, nfreq, freq_lo_MHz, freq_hi_MHz):
    """The per-channel ``keep`` array for a list of MHz ranges.

    Channel 0 is the HIGHEST frequency: channel ``i`` holds the frequencies ``x`` whose
    channel coordinate ``u(x) = (freq_hi_MHz - x) * nfreq / (freq_hi_MHz - freq_lo_MHz)``
    lies in ``[i, i+1)``. Each range is first clipped to the band; then channel ``i`` is
    masked iff the range reaches more than 1e-3 of a channel into it from both sides::

        u(lo) > i + 1e-3   and   u(hi) + 1e-3 < i + 1

    The 1e-3 stops a range whose ends are channel edges, up to roundoff, from masking a
    neighbouring channel. It also means that a range narrower than 1e-3 of a channel can mask
    nothing. A range outside the band masks nothing, and one that covers the band masks everything. So
    one list of ranges can be used with different bands.

    This is the rule of the old code, rf_pipelines::badchannel_mask, with two differences:

    - The old code raises an exception on a range entirely outside the band, and on one that
      covers the whole band.
    - In the old code, a range that ends at the bottom of the band masks the bottom channel, although
      they only touch: at 400-800 MHz, ``(390, 400)`` masks channel ``nfreq - 1``. Here it masks nothing,
      like ``(800, 810)`` at the top.

    Parameters
    ----------
    mask_ranges : sequence of (lo, hi) pairs
        Frequency ranges to mask, in MHz, each with lo < hi. Order and overlaps do not
        matter: the result is the union.
    nfreq : int
        Number of frequency channels.
    freq_lo_MHz, freq_hi_MHz : float
        The band.

    Returns
    -------
    numpy.ndarray
        Shape ``(nfreq,)``, dtype uint8: 1 = keep, 0 = mask.

    Raises
    ------
    ValueError
        If a range has lo >= hi, if nfreq < 1, or if freq_lo_MHz >= freq_hi_MHz.
    """

    nfreq = operator.index(nfreq)
    (flo, fhi) = (float(freq_lo_MHz), float(freq_hi_MHz))

    if nfreq < 1:
        raise ValueError(f'badchannel_keep: expected nfreq >= 1, got {nfreq}')
    if not (flo < fhi):
        raise ValueError(f'badchannel_keep: expected freq_lo_MHz < freq_hi_MHz, got ({flo}, {fhi})')

    # Step 1: clip each range to the band. Ranges outside the band are dropped.
    clipped = []
    for r in mask_ranges:
        if len(r) != 2:
            raise ValueError(f'badchannel_keep: expected each mask range to be a (lo, hi) pair, got {r!r}')
        (lo, hi) = (float(r[0]), float(r[1]))
        if not (lo < hi):
            raise ValueError(f'badchannel_keep: expected lo < hi, got the range ({lo}, {hi})')
        (lo, hi) = (max(lo, flo), min(hi, fhi))
        if lo < hi:
            clipped.append((lo, hi))

    # Step 2: to channel indices. The expressions and their order of evaluation are the old
    # code's, in double precision, so that floor() and ceil() see the same values. (The old
    # build may contract 'factor - x*scale' into a fused multiply-add, which rounds once where
    # this rounds twice. That can change the answer only when a value lands within an ulp of
    # an integer +/- FUDGE; see near_fudge_boundary() in test_badchannel_mask.py.)
    scale = nfreq / (fhi - flo)
    factor = scale * fhi
    keep = np.ones(nfreq, dtype=np.uint8)

    for (lo, hi) in clipped:
        start = int(math.floor((factor - hi*scale) + FUDGE))
        end = int(math.ceil((factor - lo*scale) - FUDGE))

        start = max(start, 0)
        end = min(end, nfreq)
        if start < end:       # (not if the range is narrower than 1e-3 of a channel)
            keep[start:end] = 0

    return keep


class ReferenceBadChannelMask:
    """Numpy reference for GpuBadChannelMask (src_lib/chimefrb/BadChannelMask.cu).

    Zeroes the weights of every channel whose ``keep`` entry is 0. Trivial on purpose. The part of
    badchannel_mask that is hard to get right is the conversion from MHz ranges, and its references
    are the old code (misc/chimefrb/spot_checks/rfi_badchannel_mask/) and a second statement of the
    rule (test_badchannel_mask.keep_by_rule()), not a second implementation.
    """

    def __init__(self, keep):
        keep = np.asarray(keep)
        assert (keep.ndim == 1) and (keep.size >= 1)
        self.keep = (keep != 0)

    @classmethod
    def from_mask_ranges(cls, mask_ranges, nfreq, freq_lo_MHz, freq_hi_MHz):
        return cls(badchannel_keep(mask_ranges, nfreq, freq_lo_MHz, freq_hi_MHz))

    def apply(self, weights):
        """Returns a copy of 'weights', shape (B, F, T), with every masked channel set to 0.

        Does not modify its argument."""

        w = np.array(weights, copy=True)
        assert (w.ndim == 3) and (w.shape[1] == self.keep.size)
        w[:, ~self.keep, :] = 0
        return w
