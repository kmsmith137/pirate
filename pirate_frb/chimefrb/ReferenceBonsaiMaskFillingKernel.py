"""Numpy reference for BonsaiMaskFillingKernel.

The mask filler is transcribed from the AVX2 kernel _online_mask_fill() in
../../extern/rf_kernels/online_mask_filler.cpp, NOT from the scalar function
scalar_mask_fill_in_place() in the same file. The two disagree in a channel that has never
been unmasked, where the scalar function divides 0 by 0 and leaves V = NaN. The spot check
misc/chimefrb/spot_checks/rfi_mask_fill/ compares this file with the AVX2 kernel.

The random numbers are not the old code's: see fill_uniform().
"""

import numpy as np

# A "vbin" is 32 samples in time. The variance and the weight are updated once per vbin.
VBIN = 32


def philox4x32_10(ctr, key):
    """The counter-based random number generator Philox4x32-10 (Salmon et al, SC11).

    It maps a 128-bit counter and a 64-bit key to 128 random bits.

    Parameters
    ----------
    ctr : array_like
        Shape ``(..., 4)``: the four 32-bit words of each counter.
    key : array_like
        Shape ``(..., 2)``: the two 32-bit words of each key. The leading axes broadcast
        against those of ``ctr``.

    Returns
    -------
    numpy.ndarray
        Shape ``(..., 4)``, uint32.
    """
    mask = np.uint64(0xffffffff)
    shift = np.uint64(32)
    ctr = np.asarray(ctr, dtype=np.uint64)
    key = np.asarray(key, dtype=np.uint64)

    (c0, c1, c2, c3) = (ctr[..., i] for i in range(4))
    (k0, k1) = (key[..., i] for i in range(2))

    # Every word is held in a uint64, with the high 32 bits zero. The products below do not
    # overflow 64 bits.
    for _ in range(10):
        p0 = np.uint64(0xD2511F53) * c0
        p1 = np.uint64(0xCD9E8D57) * c2
        (c0, c1, c2, c3) = ((p1 >> shift) ^ c1 ^ k0, p1 & mask,
                            (p0 >> shift) ^ c3 ^ k1, p0 & mask)
        k0 = (k0 + np.uint64(0x9E3779B9)) & mask
        k1 = (k1 + np.uint64(0xBB67AE85)) & mask

    return np.stack(np.broadcast_arrays(c0, c1, c2, c3), axis=-1).astype(np.uint32)


def fill_uniform(seed, beam_id, freqs, t0, nt):
    """The uniform random numbers u, on [-1, 1], that the mask filler puts under the mask.

    Each element is a function of (seed, beam_id, frequency channel, absolute time sample)
    and nothing else, so the result does not depend on how the time axis is split into calls.
    BonsaiMaskFillingKernel uses exactly these values (bit for bit, before it scales them).

    Parameters
    ----------
    seed : int
        The kernel's seed, 64 bits.
    beam_id : int
        In [0, 2^32).
    freqs : array_like
        1-d array of channel indices.
    t0, nt : int
        The time samples are ``t0 <= t < t0 + nt``. There is no alignment rule.

    Returns
    -------
    numpy.ndarray
        Shape ``(len(freqs), nt)``, float32.
    """
    freqs = np.asarray(freqs, dtype=np.uint64)
    assert (freqs.ndim == 1) and (0 <= seed < 2**64) and (0 <= beam_id < 2**32)
    assert (t0 >= 0) and (nt > 0)

    # One Philox call makes four words, which are four samples spaced 32 samples apart. So
    # write t = 128*q + 32*j + l, with 0 <= j < 4 and 0 <= l < 32. Then (q, l) counts the
    # calls, and j selects the word.
    q0 = int(t0) // 128
    nq = (int(t0) + int(nt) - 1) // 128 - q0 + 1
    c = np.array([32 * (q0 + i) for i in range(nq)], dtype=np.uint64)        # (nq,)
    c = c[:, None] + np.arange(32, dtype=np.uint64)                          # (nq, 32)

    ctr = np.empty((len(freqs), nq, 32, 4), dtype=np.uint64)
    ctr[..., 0] = c & np.uint64(0xffffffff)
    ctr[..., 1] = c >> np.uint64(32)
    ctr[..., 2] = freqs[:, None, None]
    ctr[..., 3] = beam_id
    key = np.array([seed & 0xffffffff, seed >> 32], dtype=np.uint64)

    r = philox4x32_10(ctr, key)                                              # (nf, nq, 32, 4)
    r = r.transpose(0, 1, 3, 2).reshape(len(freqs), nq * 128)                # time order
    i = int(t0) - 128 * q0
    r = r[:, i:i+nt]

    # int32 -> float32 rounds, and multiplying by a power of two is exact.
    return r.astype(np.int32).astype(np.float32) * np.float32(2.0**-31)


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
