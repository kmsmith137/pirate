"""What several numpy references share: the length of a vbin, and random numbers.

The C++ version of the random numbers is in include/pirate/vibe_coded/device_inlines.hpp.
"""

import numpy as np

# A "vbin" is 32 samples in time. Noise variances and weights have one value per channel and vbin.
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
    """The uniform random numbers, on [-1, 1], that are put under a mask.

    Each element is a function of (seed, beam_id, frequency channel, absolute time sample)
    and nothing else, so the result does not depend on how the time axis is split into calls.
    The kernels that fill a mask use exactly these values (bit for bit, before they scale them).

    Parameters
    ----------
    seed : int
        The transform's seed, 64 bits.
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
