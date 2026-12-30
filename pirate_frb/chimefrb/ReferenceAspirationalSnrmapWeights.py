"""Numpy reference for AspirationalSnrmapWeights, in float64.

It is written for clarity rather than speed. The transform is tested against it."""

import math

import numpy as np

from .SweepWeightTables import Q_MAX


class ReferenceAspirationalSnrmapWeights:
    """Computes single elements of the arrays ``snrmap_weights_{i}`` of :class:`AspirationalSnrmapWeights`.

    The formulas, with the same names and the same steps A to E, are at the top of AspirationalSnrmapWeights.py. Usage::

        ref = ReferenceAspirationalSnrmapWeights(tables, nt_unpadded, min_neff)
        ref.apply(good, V, W)                          # one block after another
        (w, neff) = ref.weight(itree, dc, tc, n, p)    # an element of the last block's weights array [dc, tc, n, p]

    ``tables`` is a :class:`~pirate_frb.chimefrb.SweepWeightTables.SweepWeightTables`. The arrays of the config (g, rho, U, ...) are taken
    from there, and tested separately.
    """

    def __init__(self, tables, nt_unpadded, min_neff):
        self.tables = tables
        self.nt_unpadded = nt_unpadded
        self.min_neff = min_neff
        self.C = np.zeros((2, 3, 256, 0))         # C[m,a,j] for every 32 samples since the start of the stream
        self.C_coarse = np.zeros((2, 3, 256, 0))  # the same for every 128 samples
        self.q = {}


    def apply(self, good, V, W):
        """Steps A, B and E for one block.

        'good' has the number of good samples (0 to 32) in each channel and 32 samples. All arrays have shape (nfreq, nt_unpadded/32)."""

        w = good / 32 * W
        with np.errstate(invalid='ignore', over='ignore'):
            v = w * W * V
        v[~(v < 1.0e15)] = 1.0e15                                    # too large, or not a number
        G = self.tables.group_matrix.toarray().astype(np.float64).reshape(3, 256, -1)
        self.C = np.concatenate([self.C, np.array([[G[a] @ v**m for a in range(3)] for m in (1, 2)])], axis=3)
        self.C_coarse = self.C.reshape(2, 3, 256, -1, 4).mean(axis=4)

        # Not computed with loops here: DetrenderLossTable has a test of its own.
        loss = self.tables.loss
        w = np.where(np.isfinite(w), w, 0)
        q = loss.surviving_share(0, loss.noise_state(w.mean(axis=1)[:, None], v.mean(axis=1)[:, None]))
        for (i, t) in enumerate(self.tables.trees):
            self.q[i] = t.q_typ
            if t.gamma == 0:
                corr = 1 if (t.correction is None) else t.correction[:, :, None]
                corr = np.where(q == 1, 1, corr)                     # q=1 means that there is no noise
                self.q[i] = np.clip(loss.max_over_cells(i, q * corr, t.ndm_cell)[:, :, :, 0], 0.5 * t.q_typ, Q_MAX)


    def sum_along_sweep(self, t, m, a, n, delay, tout):
        """T[m,a,n](D,tout) of step C, for one delay D over the tree's band, and one output time, relative to the start of the stream."""

        (step, C) = (32, self.C) if (t.gamma == 0) else (128, self.C_coarse)     # length of the time steps in samples
        groups_per_segment = t.ngroups // t.nsegments
        j = np.arange(t.n_to_flo[n] * groups_per_segment, t.n_to_fhi[n] * groups_per_segment)
        s = np.floor((tout - t.kernel_delay - delay * (1 - (j + 0.5) / t.ngroups)) / step).astype(int)
        s = np.minimum(s, C.shape[3] - 1)                            # after the block: the last time step
        good = (s >= 0)                                              # before the stream: no noise
        return np.sum(C[m-1, a, j[good], s[good]])


    def variance(self, itree, d, tc, n, p, m=1):
        """Y[m]_beta of step C. 'd' is a DM cell of SweepWeightTables.trees, and 'tc' a time cell of the last block."""

        t = self.tables.trees[itree]
        (step, grid) = (32, 32) if (t.gamma == 0) else (128, 64)
        t0 = 32 * self.C.shape[3] - self.nt_unpadded + 512 * tc      # first sample of the time cell
        before = math.ceil((t.kernel_length + step) / grid) * grid
        Y = 0.0
        for a in range(3):
            largest = 0.0
            for delay in (t.delay0 + d * t.ddelay, t.delay0 + (d+1) * t.ddelay):
                for tout in range(t0 - before, t0 + 512 + step + 1, grid):
                    largest = max(largest, self.sum_along_sweep(t, m, a, n, delay, tout))
            Y += float(t.U[d, n, p, a]) * largest
        return Y


    def weight(self, itree, dc, tc, n, p):
        """Step D. Returns the weight, and the effective number of channels divided by the number of channels."""

        t = self.tables.trees[itree]
        wt_dm = int(self.tables.loss.response.plan.trees[itree].primary_tree.wt_dm_downsampling)
        d = dc * wt_dm // t.ndm_cell

        # The start of the time cell must be later than the start of the stream by: the time from the top of the subband to the bottom of the
        # tree's band, the kernel, and 512 samples.
        sweep = (t.delay0 + (d+1) * t.ddelay) * (1 - t.n_to_flo[n] / t.nsegments)
        filled = (32 * self.C.shape[3] - self.nt_unpadded + 512 * tc >= sweep + t.kernel_length + 512)

        (Y, Y2) = (self.variance(itree, d, tc, n, p, m) for m in (1, 2))
        neff = (Y**2 / (Y2 * float(t.Y_flat[d, n, p]))) if (Y2 > 0) else 0.0
        if not (filled and (neff > self.min_neff)):
            return 0.0, neff
        return (float(t.c[d, n, p]) * float(self.q[itree][d, n, p]) * Y)**-0.5, neff
