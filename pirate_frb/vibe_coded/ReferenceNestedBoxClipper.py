"""Numpy reference for GpuNestedBoxClipper.

The clipper masks boxes in the (frequency, time) plane that contain RFI too weak to be seen in
single samples. Each OUTER box is divided into INNER boxes, whose sums are compared with what
independent noise would give. The class docstring of ReferenceNestedBoxClipper defines the
operation exactly. It is written for clarity: every step works on whole outer boxes, and
overlapping boxes are computed independently.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def normalize_channels(intensity, good):
    """Step 1: the intensity divided by its rms per (beam, channel).

    The rms is over the good samples, and the result is 0 at masked samples. No mean is subtracted.
    Shapes (B, F, T)."""
    x = np.where(good, intensity, 0.0).astype(np.float64)
    n = np.maximum(good.sum(axis=2, keepdims=True), 1)
    rms = np.sqrt((x * x).sum(axis=2, keepdims=True) / n)
    return x / np.where(rms > 0, rms, 1.0)


def inner_box_sums(a, outer, inner):
    """The sums of 'a', shape (B, F, T), over the inner boxes of every outer box.

    The result has shape (B, F', T', MF, MT). Outer box (i, j) starts at channel i*(Fo/2) and time
    j*(To/2), F' and T' count the boxes that fit into the array, and MF x MT are the inner boxes of
    one outer box."""
    ((Fo, To), (Fi, Ti)) = (outer, inner)
    boxes = sliding_window_view(a, (Fo, To), axis=(1, 2))[:, ::Fo//2, ::To//2]
    return boxes.reshape(boxes.shape[:3] + (Fo//Fi, Fi, To//Ti, Ti)).sum(axis=(4, 6))


def box_significance(s, good, outer, inner, lags):
    """Steps 2-4: the significance of every outer box, shape (B, F', T').

    (See inner_box_sums() for the shape.) It is minus infinity for a box without data. 's' are the
    normalized samples, 0 where masked."""
    S = inner_box_sums(s, outer, inner)
    n = inner_box_sums(good.astype(np.float64), outer, inner)

    if lags is None:
        (num, den, den2) = ((S*S).sum(axis=(3, 4)), n.sum(axis=(3, 4)), (n*n).sum(axis=(3, 4)))
        ok = (den > 0)
        (den, den2) = (np.where(ok, den, 1.0), np.where(ok, den2, 1.0))
        w = num / den
        nu = den**2 / den2
        return np.where(ok, (w - 1.0) * np.sqrt(nu / 2.0), -np.inf)

    (num, den) = (0.0, 0.0)
    for l in range(lags[0], lags[1] + 1):
        num = num + (S[..., :-l] * S[..., l:]).sum(axis=(3, 4))
        den = den + (n[..., :-l] * n[..., l:]).sum(axis=(3, 4))
    ok = (den > 0)
    return np.where(ok, num / np.sqrt(np.where(ok, den, 1.0)), -np.inf)


class ReferenceNestedBoxClipper:
    r"""Numpy reference for GpuNestedBoxClipper (src_lib/vibe_coded/NestedBoxClipper.cu).

    In float64, with the same parameters. Box sizes are (channels, time samples): ``outer`` =
    (Fo, To) and ``inner`` = (Fi, Ti).

    1. Each channel is divided by its rms over the good samples of the whole array, i.e. of the chunk and
       its postpadding. No mean is subtracted: the data are assumed to be detrended.
    2. In each inner box, S is the sum of the good samples, and n is their number.
    3. Outer boxes start at every multiple of (Fo/2, To/2), so they overlap by half. A box that does not
       fit into the array is left out. All boxes see the same input mask.
    4. The significance of an outer box, where the sums run over its inner boxes, is

       - without lags: ``(w - 1) * sqrt(nu/2)``, with ``w = sum(S^2) / sum(n)`` and
         ``nu = sum(n)^2 / sum(n^2)``;
       - with ``lags`` = (l0, l1): ``sum(S S') / sqrt(sum(n n'))``, over the pairs of inner boxes in the
         same channels that are l0, l0 + 1, ..., or l1 inner boxes apart in time.

       For independent noise it has mean 0 and variance 1, whatever the mask. The box is flagged if it
       is above ``sigma``. A box without good samples (or without good pairs) is not flagged.
    5. With ``memory`` = (tau, eps): in each half box of Fo/2 channels, let m be the fraction of the first
       nt_unpadded samples that lie in flagged boxes. The state e is updated once per chunk,
       ``e += alpha * (m - e)`` with ``alpha = 1 - exp(-nt_unpadded * dt_sample / tau)``, and the flags in
       the array are ignored in the half boxes where the new e is not above ``eps``. A stream
       starts with e = 0.
    6. All samples in flagged boxes are masked, in the postpadding too.
    """

    def __init__(self, nt_unpadded, outer, inner, sigma, lags=None, memory=None, dt_sample=None):
        ((Fo, To), (Fi, Ti)) = (outer, inner)
        assert (Fo >= 2) and (To >= 2) and (Fo % 2 == 0) and (To % 2 == 0)
        assert (Fo % Fi == 0) and (To % Ti == 0) and (nt_unpadded % To == 0) and (sigma > 0)
        assert (lags is None) or (1 <= lags[0] <= lags[1] < To // Ti)
        assert (memory is None) or ((memory[0] > 0) and (memory[1] >= 0) and (dt_sample > 0))

        self.nt_unpadded = int(nt_unpadded)
        self.outer = (int(Fo), int(To))
        self.inner = (int(Fi), int(Ti))
        self.sigma = float(sigma)
        self.lags = None if (lags is None) else tuple(int(l) for l in lags)
        self.memory = None if (memory is None) else tuple(float(x) for x in memory)
        self.alpha = None if (memory is None) else (1.0 - np.exp(-nt_unpadded * dt_sample / memory[0]))

    def new_state(self, nbeams, nfreq):
        """The state e at the start of a stream, shape (nbeams, nfreq/(Fo/2)); None without memory."""
        return None if (self.memory is None) else np.zeros((nbeams, nfreq // (self.outer[0] // 2)))

    def apply(self, intensity, good, state=None):
        """Run the clipper on one chunk and its postpadding.

        'intensity' and the bool mask 'good' have shape (B, F, T), and T can be longer than
        nt_unpadded (the postpadding). Returns the new mask, and the new state. The arguments are
        not modified."""

        (B, F, T) = intensity.shape
        (Fo, To) = self.outer
        (hf, ht) = (Fo // 2, To // 2)
        assert (good.shape == intensity.shape) and (F % Fo == 0) and (T >= self.nt_unpadded)

        s = normalize_channels(intensity, good)
        z = box_significance(s, good, self.outer, self.inner, self.lags)

        flagged = np.zeros((B, F, T), dtype=bool)
        for (b, i, j) in np.argwhere(z > self.sigma):
            flagged[b, i*hf : i*hf + Fo, j*ht : j*ht + To] = True

        if self.memory is not None:
            m = flagged[:, :, :self.nt_unpadded].reshape(B, F // hf, -1).mean(axis=2)
            state = state + self.alpha * (m - state)
            flagged &= np.repeat(state > self.memory[1], hf, axis=1)[:, :, None]

        return (good & ~flagged, state)
