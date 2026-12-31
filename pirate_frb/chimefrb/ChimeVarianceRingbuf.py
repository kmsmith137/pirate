"""ChimeVarianceRingbuf: the old CHIME search's variance record, evaluated along dispersion sweeps.

A port of the record part of bonsai's ``online_mask_filler``
(../../extern/bonsai/online_mask_filler.cpp), described in notes/chimefrb.tex, section 5.3.

The record is what ChimeVarianceEstimator (one per tree) predicts its variances from. The spot
check misc/chimefrb/spot_checks/variance_record/ compares this file with bonsai.
"""

import numpy as np


def make_delim(i0, i1, nbins):
    """Divides the index range ``[i0, i1)`` into ``nbins`` bins whose sizes differ by at most one.

    This is bonsai's ``make_delim()``. Returns a length ``nbins+1`` int64 array ``v``, with
    ``v[0] = i0`` and ``v[nbins] = i1``. Bin ``b`` holds the indices ``v[b] <= i < v[b+1]``. Raises
    ``ValueError`` unless every bin is nonempty.
    """
    (i0, i1, nbins) = (int(i0), int(i1), int(nbins))
    if (nbins < 1) or (i1 < i0 + nbins):
        raise ValueError(f'make_delim(): cannot divide [{i0}, {i1}) into {nbins} nonempty bins')
    return np.array([i0 + (b * (i1 - i0)) // nbins for b in range(nbins + 1)], dtype=np.int64)


def variance_record(V, W, nfreq_bins):
    """One entry of the variance record, from the mask filler's state.

    It is computed from the filler's variance V and weight W of one beam's channels.

    The entry is the predicted variance of the mask filler's output, averaged over frequency
    bins: the mean of ``W^2 V`` over the channels of each bin (notes/chimefrb.tex, section
    5.3). The bins hold equal numbers of channels (:func:`make_delim`), and keep the
    channel order of V and W, so bin 0 is the top of the band in CHIME's order.

    Parameters
    ----------
    V, W : numpy.ndarray or cupy.ndarray
        Shape ``(nfreq,)``: the values at the end of the chunk, i.e. of the last vbin (32 samples) of the
        block's unpadded part (see the globals ``V`` and ``W`` of :class:`BonsaiMaskFiller`). Cupy arrays
        are reduced on the GPU, and only the result is copied (which synchronizes). numpy and cupy sum in
        different orders, so they agree only to float64 roundoff.
    nfreq_bins : int
        Number of frequency bins, ``1 <= nfreq_bins <= nfreq``.

    Returns
    -------
    numpy.ndarray
        Shape ``(nfreq_bins,)``, float64: the argument of :meth:`ChimeVarianceRingbuf.push`.

    """
    xp = np
    if type(V).__module__.split('.')[0] == 'cupy':
        import cupy as xp
    else:
        (V, W) = (np.asarray(V), np.asarray(W))

    if (V.ndim != 1) or (V.shape != W.shape):
        raise ValueError(f'variance_record(): expected V and W of the same shape (nfreq,), got {V.shape} and {W.shape}')

    edges = make_delim(0, V.shape[0], nfreq_bins)
    V = V.astype(xp.float64)
    W = W.astype(xp.float64)
    y = W * W * V

    sums = xp.stack([y[edges[b]:edges[b+1]].sum() for b in range(nfreq_bins)])
    ret = sums / xp.asarray(np.diff(edges), dtype=xp.float64)
    return ret.get() if (xp is not np) else ret


class ChimeVarianceRingbuf:
    """The variance record of the old CHIME search (notes/chimefrb.tex, section 5.3).

    It is a short history of the predicted variance of the dedisperser's input, in a few frequency bins,
    with its evaluation along a dispersion sweep. A port of the record part of bonsai's
    ``online_mask_filler``.

    One per beam, shared by the beam's trees (one :class:`ChimeVarianceEstimator` each). After
    each chunk of ``nt_chunk`` data samples has gone through the mask filler, the caller pushes
    one entry, computed from the filler's V and W by :func:`variance_record`.

    Times are in data samples since the start of the stream. Entry k is the record at the end of
    chunk k, i.e. at time ``(k+1) * nt_chunk``, and :meth:`eval` interpolates linearly between
    entries. The record is zero at time 0, so it ramps up from zero during chunk 0, and it is
    zero at all times ``<= 0``.

    Bins follow bonsai: bin 0 is the top of the band, the bins hold equal numbers of channels,
    and ``frac_delay`` puts the bin edges linearly in frequency.

    Typically the ``vrb`` of a :class:`BonsaiSnrmapWeights`, which constructs it with the band, chunk
    length and maximum delay of a :class:`ChimeTreeAdapter`.

    Attributes (read-only):

    - ``freq_lo``, ``freq_hi`` (float) -- the band, in any unit.
    - ``nfreq_bins`` (int) -- frequency bins.
    - ``nt_chunk`` (int) -- data samples per entry.
    - ``capacity`` (int) -- entries kept.
    - ``nchunks`` (int) -- entries pushed so far.
    - ``frac_delay`` -- shape ``(nfreq_bins+1,)``, float64: the dispersion delay at each bin
      edge, as a fraction of the delay across the band, and counted back from the bottom of the
      band: 1 at the top edge (edge 0), and 0 at the bottom edge.

    """

    def __init__(self, freq_lo, freq_hi, nfreq_bins=16, nt_chunk=4096, *, max_delay=None, capacity=None):
        """Create an empty record.

        The capacity must cover the longest sweep that will be evaluated. Bonsai's rule is
        ``capacity = floor(max_delay / nt_chunk) + 4``, where ``max_delay`` is the largest
        ``(t_pad + dm_offset + ndm) * dsfac`` over the trees, in
        :class:`ChimeVarianceEstimator`'s notation (bonsai's trees have ``dm_offset = 0``;
        ``ChimeTreeAdapter.max_delay`` is this, for pirate's trees). The rule assumes that a
        tree iteration never spans more than one chunk, as in bonsai. If it can, add the
        iteration's length, ``nt_iter * dsfac``, to ``max_delay``.

        Parameters
        ----------
        freq_lo, freq_hi : float
            Edges of the band, ``0 < freq_lo < freq_hi``, in any unit.
        nfreq_bins : int, optional
            Frequency bins. The default is CHIME's 16.
        nt_chunk : int, optional
            Data samples per entry. The default is the old pipeline's, one entry per
            4096-sample block.
        max_delay : float, optional
            The longest sweep, in data samples, from which the capacity is computed by
            bonsai's rule (above).
        capacity : int, optional
            The capacity, given directly (at least 3). Exactly one of ``max_delay`` and
            ``capacity`` must be given.
        """
        (freq_lo, freq_hi) = (float(freq_lo), float(freq_hi))
        if not (0 < freq_lo < freq_hi < np.inf):
            raise ValueError(f'ChimeVarianceRingbuf: expected 0 < freq_lo < freq_hi, got ({freq_lo}, {freq_hi})')
        if int(nfreq_bins) < 1:
            raise ValueError(f'ChimeVarianceRingbuf: expected nfreq_bins >= 1, got {nfreq_bins}')
        if int(nt_chunk) < 1:
            raise ValueError(f'ChimeVarianceRingbuf: expected nt_chunk >= 1, got {nt_chunk}')
        if (max_delay is None) == (capacity is None):
            raise ValueError('ChimeVarianceRingbuf: exactly one of max_delay and capacity must be given')

        if max_delay is not None:
            if not (0 <= float(max_delay) < np.inf):
                raise ValueError(f'ChimeVarianceRingbuf: expected max_delay >= 0, got {max_delay}')
            capacity = int(np.floor(float(max_delay) / int(nt_chunk))) + 4

        # eval()'s valid range, (nchunks - capacity + 2.001, nchunks + 0.001) in chunks, is empty
        # below 3.
        if int(capacity) < 3:
            raise ValueError(f'ChimeVarianceRingbuf: expected capacity >= 3, got {capacity}')

        self.freq_lo = freq_lo
        self.freq_hi = freq_hi
        self.nfreq_bins = int(nfreq_bins)
        self.nt_chunk = int(nt_chunk)
        self.capacity = int(capacity)
        self.nchunks = 0

        # Bin edges linear in frequency, as in bonsai (not equally spaced in delay). The two ends
        # are set exactly, since the arithmetic can miss them by an ulp.
        n = self.nfreq_bins
        i = np.arange(n + 1)
        freq = (i * freq_lo + (n - i) * freq_hi) / n
        self.frac_delay = (freq_lo**-2 - freq**-2) / (freq_lo**-2 - freq_hi**-2)
        self.frac_delay[0] = 1.0
        self.frac_delay[n] = 0.0

        # Entry k is in row (k % capacity).
        self._rb = np.zeros((self.capacity, n))

    def push(self, vbar):
        """Append one entry: the record at the end of the chunk just processed.

        Parameters
        ----------
        vbar : array_like
            Shape ``(nfreq_bins,)``, finite and ``>= 0``, usually from
            :func:`variance_record`.
        """
        vbar = np.asarray(vbar, dtype=np.float64)
        if vbar.shape != (self.nfreq_bins,):
            raise ValueError(f'ChimeVarianceRingbuf.push(): expected shape ({self.nfreq_bins},), got {vbar.shape}')
        if not np.all(np.isfinite(vbar) & (vbar >= 0)):
            raise ValueError('ChimeVarianceRingbuf.push(): expected finite values >= 0')

        self._rb[self.nchunks % self.capacity] = vbar
        self.nchunks += 1

    def eval(self, ifbar, ns):
        """The record in frequency bin ``ifbar`` at time ``ns`` (data samples).

        Interpolates linearly between entries. Returns 0 if ``ns <= 0``. Raises ``ValueError``
        unless ``ns / nt_chunk`` lies in ``(nchunks - capacity + 2.001, nchunks + 0.001)``, the
        range bonsai allows: entries that may have been overwritten are not used, and the last entry
        is extrapolated by at most 0.001 chunks. This check comes first, so a time ``<= 0`` can
        raise too.
        """
        ifbar = int(ifbar)
        if not (0 <= ifbar < self.nfreq_bins):
            raise ValueError(f'ChimeVarianceRingbuf.eval(): expected 0 <= ifbar < {self.nfreq_bins}, got {ifbar}')
        return float(self._eval(np.array(ifbar), np.array(float(ns))))

    def eval_sweep(self, ns_d, ns_f, out=None, update=False):
        """The smallest and largest value of the record along a dispersion sweep, per frequency bin.

        In each bin, the record is evaluated at the two times at which the sweep crosses the
        bin's edges, so its excursions between them are not seen. That is bonsai's rule, and it
        makes a difference when a bin's part of the sweep is longer than a chunk.

        FOOTGUN: ``ns_f`` is the time at which the sweep reaches the BOTTOM of the band, as in
        bonsai's arithmetic. (Bonsai's comments say "the upper edge", which is wrong.) The sweep
        crosses the edge between bins ``i-1`` and ``i`` at time ``ns_f - ns_d * frac_delay[i]``.

        ``ns_d`` and ``ns_f`` are broadcast against each other. The result has shape
        ``S + (nfreq_bins, 2)``, where ``S`` is their broadcast shape (``()`` for scalars), and
        the last axis is (min, max).

        Parameters
        ----------
        ns_d : float or array_like
            Dispersion delay across the band, in data samples, ``>= 0``.
        ns_f : float or array_like
            Arrival time at the bottom of the band, in data samples since the start of the
            stream.
        out : numpy.ndarray, optional
            If given, the result is written here (shape ``S + (nfreq_bins, 2)``, float64), and
            returned.
        update : bool, optional
            If True, ``out`` must hold a previous result, and is updated to cover both sweeps:
            its mins become the smaller of the two, and its maxes the larger. This is how
            bonsai brackets several sweeps.

        Returns
        -------
        numpy.ndarray
            Float64, shape ``S + (nfreq_bins, 2)``.
        """
        (ns_d, ns_f) = np.broadcast_arrays(np.asarray(ns_d, dtype=np.float64), np.asarray(ns_f, dtype=np.float64))
        if not np.all(ns_d >= 0):
            raise ValueError('ChimeVarianceRingbuf.eval_sweep(): expected ns_d >= 0')

        shape = ns_d.shape + (self.nfreq_bins, 2)
        if (out is not None) and (out.shape != shape):
            raise ValueError(f'ChimeVarianceRingbuf.eval_sweep(): expected out of shape {shape}, got {out.shape}')
        if update and (out is None):
            raise ValueError('ChimeVarianceRingbuf.eval_sweep(): update=True needs an out array')

        # Times of the sweep at the bin edges, shape S + (nfreq_bins+1,). Bin i is evaluated at
        # its own two edges, i and i+1.
        t = ns_f[..., None] - ns_d[..., None] * self.frac_delay
        ifbar = np.arange(self.nfreq_bins)
        v0 = self._eval(ifbar, t[..., :-1])
        v1 = self._eval(ifbar, t[..., 1:])
        vmin = np.minimum(v0, v1)
        vmax = np.maximum(v0, v1)

        if out is None:
            return np.stack([vmin, vmax], axis=-1)

        if update:
            vmin = np.minimum(out[..., 0], vmin)
            vmax = np.maximum(out[..., 1], vmax)

        out[..., 0] = vmin
        out[..., 1] = vmax
        return out

    def _eval(self, ifbar, ns):
        """eval() on arrays: 'ifbar' (ints) and 'ns' broadcast together.

        Checks the range of every time, but not 'ifbar'."""

        nc = ns / self.nt_chunk
        (lo, hi) = (self.nchunks - self.capacity + 2.001, self.nchunks + 0.001)

        if (nc.size > 0) and not (np.all(nc > lo) and np.all(nc < hi)):
            raise ValueError(f'ChimeVarianceRingbuf.eval(): times {float(ns.min())}..{float(ns.max())} (in chunks,'
                             f' {float(nc.min()):.4f}..{float(nc.max()):.4f}) are outside the valid range'
                             f' ({lo:.3f}, {hi:.3f}), with {self.nchunks} entries pushed and capacity'
                             f' {self.capacity}: the record does not reach this time yet, or no longer'
                             f' holds it')

        # Interpolate between entries ic-1 and ic, where entry -1 is zero (at time 0). Entry
        # ic is clamped to the last one pushed, which extrapolates by at most 0.001 chunks.
        # (Times <= 0 are zeroed below, so 'ic' for them is only kept in range.)
        ic = np.minimum(np.trunc(nc), self.nchunks - 1).astype(np.int64)
        v0 = np.where(ic > 0, self._rb[(ic - 1) % self.capacity, ifbar], 0.0)
        v1 = self._rb[ic % self.capacity, ifbar]
        xc = nc - ic

        return np.where(ns > 0, (1.0 - xc) * v0 + xc * v1, 0.0)
