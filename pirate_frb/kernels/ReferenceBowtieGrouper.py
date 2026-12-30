"""Numpy reference for GpuBowtieGrouper, for tests."""

import numpy as np

from ..pirate_pybind11 import GpuBowtieGrouper


# One event. 'ichunk' is the call that reports it (counting from 0, flush calls included), 'ibeam'
# is the beam index, 'idm' the coarse DM index, and 'it' the coarse time index since the start of
# the stream (columns of tree 'itree').
EVENT_DTYPE = np.dtype([('ichunk', np.int64), ('ibeam', np.int64), ('itree', np.int64), ('idm', np.int64),
                        ('it', np.int64), ('snr', np.float32), ('argmax_token', np.uint32)])


class _Tree:
    """What the grouper needs to know about one tree. See the constructor of ReferenceBowtieGrouper."""

    def __init__(self, tree, toplevel_tree_rank):
        (p, e) = (tree.primary_tree_index, tree.early_trigger_level)
        self.key = (p, e)
        self.e = e
        self.ndm = tree.ndm_out
        self.nt = tree.nt_out
        self.side = 2**p * tree.time_downsampling                               # cell side, in native samples
        self.ylo = 2**(toplevel_tree_rank - e + p - 1) if (p > 0) else 0        # delay at the bottom of the DM range
        self.coarser = None                                                     # index of tree (p+1,e), if any
        self.finer = None                                                       # index of tree (p-1,e), if any
        self.lag = None                                                         # shape (ndm,)


class ReferenceBowtieGrouper:
    """Numpy reference for GpuBowtieGrouper. Not used in production, only in tests.

    Implements the definitions in the long comment at the top of
    ``include/pirate/GpuBowtieGrouper.hpp`` (read it first). Unlike the GPU grouper, it sees the
    whole stream at once: it finds the events of the stream, and then works out which call
    reports each one.

    Constructor: ``ReferenceBowtieGrouper(plan, grouper_config=None)``. The grouper params are
    ``grouper_config``, or the plan's if None (as for GpuBowtieGrouper).
    """

    def __init__(self, plan, grouper_config=None):
        params = GpuBowtieGrouper.validate_config(plan.config.grouper if (grouper_config is None) else grouper_config, plan)
        self.snr_threshold = np.float32(params['snr_threshold'])
        self.max_events_per_beam = params['max_events_per_beam']
        (self.R, self.W) = (params['dm_reach'], params['waist_bins'])
        self.L = self.R + self.W

        # The bowtie: every offset (dy,dt) between neighbours. It is symmetric under (dy,dt) -> (-dy,-dt).
        self.bowtie = [(dy, dt) for dy in range(-self.R, self.R + 1)
                       for dt in range(min(0, dy) - self.W, max(0, dy) + self.W + 1)]

        self.trees = [_Tree(t, plan.config.toplevel_tree_rank) for t in plan.trees]
        index = {t.key: itree for (itree, t) in enumerate(self.trees)}

        for t in self.trees:
            (p, e) = t.key
            t.coarser = index.get((p+1, e))
            t.finer = index.get((p-1, e))
            t.lag = np.full(t.ndm, self.L)
            if t.coarser is not None:
                fac = self.trees[t.coarser].side // t.side
                t.lag[(t.ndm - fac * self.R):] = fac * self.L

        # The number of chunks of zeros that end the stream.
        self.flush_nchunks = max(-(-int(t.lag.max()) // t.nt) for t in self.trees)

    def process_stream(self, coarse_snr, argmax_token):
        """Find the events of a whole stream, including those that the flush calls report.

        Parameters
        ----------
        coarse_snr : list of numpy.ndarray
            One float16 or float32 array per tree, of shape ``(nbeams, ndm_out, nchunks * nt_out)``.
        argmax_token : list of numpy.ndarray
            One uint32 array per tree, of the same shape.

        Returns
        -------
        events : numpy.ndarray
            Every event (not truncated to ``max_events_per_beam``), as a 1-d structured array with
            fields ichunk, ibeam, itree, idm, it, snr and argmax_token. Sorted by ichunk, then
            ibeam, then best first.
        coarse_snr_max : numpy.ndarray
            float32, shape ``(nchunks + flush_nchunks, nbeams)``.
        """
        (nbeams, _, ncols) = coarse_snr[0].shape
        nchunks = ncols // self.trees[0].nt
        coarse_snr = [np.asarray(x, dtype=np.float32) for x in coarse_snr]
        for (t, x, tok) in zip(self.trees, coarse_snr, argmax_token, strict=True):
            assert x.shape == tok.shape == (nbeams, t.ndm, nchunks * t.nt)

        # The S/N of the candidates. Other cells get -inf, so that they never beat a candidate.
        cand_snr = [np.where(np.isfinite(x) & (x >= self.snr_threshold), x, -np.inf) for x in coarse_snr]

        events = []
        coarse_snr_max = np.zeros((nchunks + self.flush_nchunks, nbeams), dtype=np.float32)

        for (itree, t) in enumerate(self.trees):
            (ibeam, idm, it) = self._find_events(cand_snr, itree)
            ev = np.zeros(len(it), dtype=EVENT_DTYPE)
            ev['ichunk'] = (it + t.lag[idm]) // t.nt
            ev['ibeam'] = ibeam
            ev['itree'] = itree
            ev['idm'] = idm
            ev['it'] = it
            ev['snr'] = coarse_snr[itree][ibeam, idm, it]
            ev['argmax_token'] = argmax_token[itree][ibeam, idm, it]
            events.append(ev)

            # Each cell counts in the call that decides it.
            (ibeam, idm, it) = np.nonzero(np.isfinite(coarse_snr[itree]) & (coarse_snr[itree] > 0))
            np.maximum.at(coarse_snr_max, ((it + t.lag[idm]) // t.nt, ibeam), coarse_snr[itree][ibeam, idm, it])

        events = np.concatenate(events)
        side = np.array([t.side for t in self.trees])[events['itree']]
        ylo = np.array([t.ylo for t in self.trees])[events['itree']]
        e = np.array([t.e for t in self.trees])[events['itree']]
        time = (2 * events['it'] + 1) * side
        dm = 2 * ylo + (2 * events['idm'] + 1) * side
        order = np.lexsort((e, dm, time, -events['snr'], events['ibeam'], events['ichunk']))    # last key first
        return (events[order], coarse_snr_max)

    def _find_events(self, cand_snr, itree):
        """The candidates of tree 'itree' that beat all of their neighbours.

        Returns index arrays (ibeam, idm, it)."""

        t = self.trees[itree]
        cells = np.array(np.nonzero(cand_snr[itree] > -np.inf))    # shape (3,n)

        # Compare each cell A = (i,j) with one neighbour B at a time, dropping the cells that lose.
        # (Nearest neighbours first, for speed.)
        for (dy, dt) in sorted(self.bowtie, key=lambda d: d[0]**2 + d[1]**2):
            (_, i, j) = cells
            cells = self._drop_beaten(cand_snr, itree, cells, itree, i + dy, j + dt)

            if t.coarser is not None:
                # B = P(A) + (dy,dt), where P(A) is A's cell in the coarser tree's grid.
                fac = self.trees[t.coarser].side // t.side
                (_, i, j) = cells
                cells = self._drop_beaten(cand_snr, itree, cells, t.coarser, (i - t.ndm) // fac + dy, j // fac + dt)

            if t.finer is not None:
                # Every B with P(B) = A + (dy,dt). (B is out of range unless P(B) is below the seam.)
                tf = self.trees[t.finer]
                fac = t.side // tf.side
                for a in range(fac):
                    for b in range(fac):
                        (_, i, j) = cells
                        cells = self._drop_beaten(cand_snr, itree, cells, t.finer,
                                                  tf.ndm + fac * (i + dy) + a, fac * (j + dt) + b)
        return cells

    def _drop_beaten(self, cand_snr, itree, cells, jtree, i2, j2):
        """Compares each cell A of 'cells' (in tree 'itree') with a cell B = (i2,j2) of tree 'jtree',
        in the same beam. Returns the cells A that B doesn't beat. B may be out of range."""

        (_, n2, m2) = cand_snr[jtree].shape
        (k,) = np.nonzero((i2 >= 0) & (i2 < n2) & (j2 >= 0) & (j2 < m2))
        if len(k) == 0:
            return cells

        (ibeam, i, j) = cells[:,k]
        (i2, j2) = (i2[k], j2[k])
        (t, t2) = (self.trees[itree], self.trees[jtree])
        (snr, snr2) = (cand_snr[itree][ibeam, i, j], cand_snr[jtree][ibeam, i2, j2])
        (time, time2) = ((2*j + 1) * t.side, (2*j2 + 1) * t2.side)
        (dm, dm2) = (2*t.ylo + (2*i + 1) * t.side, 2*t2.ylo + (2*i2 + 1) * t2.side)

        # Higher S/N, then earlier time, then lower DM. (Neighbours have the same early_trigger_level.)
        beaten = (snr2 > snr) | ((snr2 == snr) & ((time2 < time) | ((time2 == time) & (dm2 < dm))))
        return np.delete(cells, k[beaten], axis=1)
