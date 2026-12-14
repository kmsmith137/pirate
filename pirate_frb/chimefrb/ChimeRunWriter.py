"""ChimeRunWriter: writes the per-chunk arrays of a run directory that ChimeRunReader reads.

Used by ChimeOfflineDedisperser.run(), and by the noise runs of misc/chimefrb/04-check-offline.py.
"""

import os

import numpy as np


class ChimeRunWriter:
    """Writes the per-chunk arrays of a run directory (see :class:`ChimeRunReader`), one chunk
    of a :class:`ChimeDedisperser` at a time: ``out_max_tree<i>.npy``,
    ``out_argmax_tree<i>.npy``, ``weights_tree<i>.npy`` and ``nmsq_tree<i>.npy``; and with
    running weights (a :class:`ChimeRunningWeights` given to the constructor), also
    ``mask_tree<i>.npy``, ``omega_tree<i>.npy``, ``m_tree<i>.npy`` and ``vhat_tree<i>.npy``.

    The files are memory-mapped ``.npy`` files of the full size, created by the constructor.
    Call :meth:`write_chunk` after each chunk, then :meth:`close`.
    """

    def __init__(self, rundir, cd, nchunks, rw=None):
        """
        Parameters
        ----------
        rundir : str
            An existing directory.
        cd : ChimeDedisperser
            Allocated; it fixes the shapes.
        nchunks : int
            Chunks to be written.
        rw : ChimeRunningWeights, optional
            With running weights: it fixes the shapes of the estimator's files, and
            :meth:`write_chunk` must then be given it.
        """
        from numpy.lib.format import open_memmap

        self.rundir = rundir
        self.nchunks = int(nchunks)
        self.ntrees = cd.ntrees
        self.running = (rw is not None)
        self._arrays = {key: [] for key in ('out_max', 'out_argmax', 'weights', 'nmsq', 'mask', 'omega', 'm', 'vhat')}

        def mm(key, itree, dtype, shape):
            a = open_memmap(os.path.join(rundir, f'{key}_tree{itree}.npy'), mode='w+', dtype=dtype,
                            shape=(self.nchunks,) + tuple(shape))
            self._arrays[key].append(a)

        if self.running and (rw.ntrees != cd.ntrees):
            raise ValueError(f'ChimeRunWriter: the ChimeRunningWeights has {rw.ntrees} trees, the'
                             f' ChimeDedisperser {cd.ntrees}')

        for (itree, tree) in enumerate(cd.trees):
            (_, ndm_wt, _, P, N) = cd.wt_shapes[itree]
            out_shape = (int(tree.ndm_out), int(tree.nt_out))
            mm('out_max', itree, np.float32, out_shape)
            mm('out_argmax', itree, np.uint32, out_shape)
            mm('weights', itree, np.float32, (ndm_wt, P, N))
            mm('nmsq', itree, np.float32, (ndm_wt, P, N))
            if self.running:
                shape = rw.estimators[itree].omega.shape        # (nbins, N, P)
                mm('mask', itree, bool, (int(tree.ndm_out),))
                mm('omega', itree, np.float64, shape)
                mm('m', itree, np.float64, shape)
                mm('vhat', itree, np.float64, shape + (2,))

    def write_chunk(self, ichunk, cd, weights, rw=None):
        """Copy chunk 'ichunk' of 'cd' to the files: its ``out_max`` and ``out_argmax``, the
        weights it used, and :meth:`ChimeDedisperser.normalized_mean_square`; and with running
        weights, the trigger mask and the estimator's state from 'rw'. The copies are queued on
        the current stream, which must be the one the chunk ran on, and wait for it.

        Parameters
        ----------
        ichunk : int
        cd : ChimeDedisperser
            Right after its ``process_chunk()`` for this chunk.
        weights : list of numpy.ndarray
            The weights in force for the chunk, per tree, as given to ``set_weights()``. They
            must be the same at every time of the weight grid (time index 0 is written).
        rw : ChimeRunningWeights, optional
            Given if and only if the constructor was given one: right after its ``update()``
            for this chunk. Its ``mask_rows`` (this chunk's trigger mask), the estimators'
            ``omega`` and ``vhat``, and ``m`` are written.
        """
        if self.running != (rw is not None):
            raise ValueError('ChimeRunWriter.write_chunk(): expected rw if and only if the constructor had one')

        a = self._arrays
        for itree in range(self.ntrees):
            cd.out_max[itree][0].get(out=a['out_max'][itree][ichunk])
            cd.out_argmax[itree][0].get(out=a['out_argmax'][itree][ichunk])
            a['nmsq'][itree][ichunk] = cd.normalized_mean_square(itree).get()
            a['weights'][itree][ichunk] = np.asarray(weights[itree])[0, :, 0, :, :]
            if self.running:
                est = rw.estimators[itree]
                a['mask'][itree][ichunk] = rw.mask_rows[itree]
                a['omega'][itree][ichunk] = est.omega
                a['m'][itree][ichunk] = rw.m[itree]
                a['vhat'][itree][ichunk] = est.vhat

    def close(self):
        """Flush and close the files. Returns their total size in bytes."""
        nbytes = 0
        for arrays in self._arrays.values():
            for a in arrays:
                a.flush()
                nbytes += os.path.getsize(a.filename)
        self._arrays = None
        return nbytes
