"""ChimeRunWriter: writes the per-chunk arrays of a run directory that ChimeRunReader reads.

Used by ChimeOfflineDedisperser.run().
"""

import os

import numpy as np


class ChimeRunWriter:
    """Writes the per-chunk arrays of a run directory (see :class:`ChimeRunReader`), one chunk
    of a :class:`ChimeDedisperser` and its :class:`ChimeRunningWeights` at a time:
    ``coarse_snr_tree<i>.npy``, ``argmax_token_tree<i>.npy``, ``weights_tree<i>.npy``,
    ``nmsq_tree<i>.npy``, ``mask_tree<i>.npy``, ``omega_tree<i>.npy``, ``m_tree<i>.npy`` and
    ``vhat_tree<i>.npy``.

    The files are memory-mapped ``.npy`` files of the full size, created by the constructor.
    Call :meth:`write_chunk` after each chunk, then :meth:`close`.

    ``FORMAT_VERSION`` is the version of the run-directory format (``manifest.json`` and the
    ``.npy`` files): ChimeOfflineDedisperser writes it as ``manifest['format_version']``, and
    ChimeRunReader refuses a run directory with any other value. Increment it whenever a change
    would make ChimeRunReader misread a run directory written before the change.
    """

    FORMAT_VERSION = 2

    def __init__(self, rundir, cd, nchunks, rw):
        """
        Parameters
        ----------
        rundir : str
            An existing directory.
        cd : ChimeDedisperser
            Allocated; it fixes the shapes.
        nchunks : int
            Chunks to be written.
        rw : ChimeRunningWeights
            The running weights of 'cd': it fixes the shapes of the estimator's files.
        """
        from numpy.lib.format import open_memmap

        self.rundir = rundir
        self.nchunks = int(nchunks)
        self.ntrees = cd.ntrees
        self._arrays = {key: [] for key in ('coarse_snr', 'argmax_token', 'weights', 'nmsq', 'mask', 'omega', 'm', 'vhat')}

        def mm(key, itree, dtype, shape):
            a = open_memmap(os.path.join(rundir, f'{key}_tree{itree}.npy'), mode='w+', dtype=dtype,
                            shape=(self.nchunks,) + tuple(shape))
            self._arrays[key].append(a)

        if rw.ntrees != cd.ntrees:
            raise ValueError(f'ChimeRunWriter: the ChimeRunningWeights has {rw.ntrees} trees, the'
                             f' ChimeDedisperser {cd.ntrees}')

        for (itree, tree) in enumerate(cd.trees):
            (_, ndm_wt, _, N, P) = cd.wt_shapes[itree]
            out_shape = (int(tree.ndm_out), int(tree.nt_out))
            mm('coarse_snr', itree, np.float32, out_shape)
            mm('argmax_token', itree, np.uint32, out_shape)
            mm('weights', itree, np.float32, (ndm_wt, N, P))
            mm('nmsq', itree, np.float32, (ndm_wt, N, P))
            shape = rw.estimators[itree].omega.shape            # (nbins, N, P)
            mm('mask', itree, bool, (int(tree.ndm_out),))
            mm('omega', itree, np.float64, shape)
            mm('m', itree, np.float64, shape)
            mm('vhat', itree, np.float64, shape + (2,))

    def write_chunk(self, ichunk, cd, weights, rw):
        """Copy chunk 'ichunk' of 'cd' to the files: its ``coarse_snr`` and ``argmax_token``, the
        weights it used, :meth:`ChimeDedisperser.normalized_mean_square`, and the trigger mask
        and the estimator's state from 'rw'. The copies are queued on the current stream, which
        must be the one the chunk ran on, and wait for it.

        Parameters
        ----------
        ichunk : int
        cd : ChimeDedisperser
            Right after its ``process_chunk()`` for this chunk.
        weights : list of numpy.ndarray
            The weights in force for the chunk, per tree, as given to ``set_weights()``. They
            must be the same at every time of the weight grid (time index 0 is written).
        rw : ChimeRunningWeights
            Right after its ``update()`` for this chunk. Its ``mask_rows`` (this chunk's
            trigger mask), the estimators' ``omega`` and ``vhat``, and ``m`` are written.
        """
        a = self._arrays
        for itree in range(self.ntrees):
            cd.coarse_snr[itree][0].get(out=a['coarse_snr'][itree][ichunk])
            cd.argmax_token[itree][0].get(out=a['argmax_token'][itree][ichunk])
            a['nmsq'][itree][ichunk] = cd.normalized_mean_square(itree).get()
            a['weights'][itree][ichunk] = np.asarray(weights[itree])[0, :, 0, :, :]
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
