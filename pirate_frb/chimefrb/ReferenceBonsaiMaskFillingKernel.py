"""Numpy reference for BonsaiMaskFillingKernel.

The mask filler is transcribed from the AVX2 kernel _online_mask_fill() in
../../extern/rf_kernels/online_mask_filler.cpp, NOT from the scalar function
scalar_mask_fill_in_place() in the same file. The two disagree in a channel that has never
been unmasked, where the scalar function divides 0 by 0 and leaves V = NaN. The spot check
misc/chimefrb/spot_checks/rfi_mask_fill/ compares this file with the AVX2 kernel.

The random numbers are not the old code's: see fill_uniform() in vibe_coded/reference_inlines.py.
"""

import numpy as np

from ..vibe_coded.reference_inlines import VBIN, fill_uniform


class ReferenceBonsaiMaskFillingKernel:
    """Numpy reference for BonsaiMaskFillingKernel.

    The kernel's docstring defines the operation and the constructor arguments, except
    ``w_cutoff``. The kernel takes an RFI mask; this class takes real-valued weights, as the old
    code does, and replaces a sample whose weight is not above ``w_cutoff``. On weights 0 and 1,
    with ``0 <= w_cutoff < 1``, it is the kernel's operation.

    float64 arithmetic, except that the comparison of a weight with the cutoff is made in
    float32, against ``float32(w_cutoff)``, as it is in the old code. The
    random numbers are exactly the kernel's, so its filled samples can be compared with the
    kernel's one by one.

    Unlike the kernel, which processes 128 samples at a time, it accepts any ``nt`` that is a
    multiple of 32, and any ``t0``. With ``nt = 32`` a caller sees the state after every vbin.
    """

    def __init__(self, nfreq, nt, var_weight, w_clamp, w_cutoff, seed):
        assert (nfreq >= 1) and (nt >= 1) and (nt % VBIN == 0)
        assert (0 < var_weight < 0.2) and (w_clamp > 0) and (w_cutoff >= 0)
        self.nfreq = int(nfreq)
        self.nt = int(nt)
        self.var_weight = float(var_weight)
        self.w_clamp = float(w_clamp)
        self.w_cutoff = float(w_cutoff)
        self.seed = int(seed)

    def apply(self, state, intensity, weights, beam_id, t0):
        """Returns ``(out, new_state)``, both float64, of shapes (nfreq, nt) and (3, nfreq).

        Does not modify its arguments."""

        shape = (self.nfreq, self.nt)
        assert np.shape(state) == (3, self.nfreq)
        assert np.shape(intensity) == np.shape(weights) == shape

        (V, D, W) = np.array(state, dtype=np.float64)     # copies
        w32 = np.asarray(weights, dtype=np.float32)
        u = fill_uniform(self.seed, beam_id, np.arange(self.nfreq), t0, self.nt)

        # A NaN weight compares false, so it is treated as masked in both comparisons.
        positive = (w32 > 0)
        keep = (w32 > np.float32(self.w_cutoff))

        # A select rather than a product, so that a NaN or inf intensity under the mask
        # contributes nothing. (The old code multiplies, and V becomes NaN.)
        w = np.where(positive, w32, 0.0).astype(np.float64)
        i = np.where(positive, intensity, 0.0).astype(np.float64)

        out = np.empty(shape)

        for b in range(self.nt // VBIN):
            s = slice(b * VBIN, (b+1) * VBIN)

            # Step 1: sums over the vbin.
            Sw = np.sum(w[:, s], axis=1)
            Sv = np.sum(w[:, s] * i[:, s]**2, axis=1)
            wbar = Sw / VBIN

            # Step 2: the variance. If the vbin has no weight, only D changes.
            alpha = (1.0 - self.var_weight) * D
            beta = self.var_weight * wbar
            D = alpha + beta
            live = (beta > 0)
            v1 = np.divide(Sv, Sw, out=np.zeros(self.nfreq), where=live)
            V = np.divide(alpha*V + beta*v1, D, out=V.copy(), where=live)

            # Step 3: the weight follows wbar, changing by at most w_clamp per vbin.
            W = np.minimum(np.maximum(wbar, W - self.w_clamp), W + self.w_clamp)

            # Step 4: the output, with the updated V and W.
            fill = np.sqrt(3.0 * V)[:, None] * u[:, s]
            out[:, s] = W[:, None] * np.where(keep[:, s], intensity[:, s], fill)

        return (out, np.stack([V, D, W]))
