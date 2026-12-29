"""ChimeRunWriter: writes the per-chunk arrays of a run directory that ChimeRunReader reads.

Used by ChimeOfflineDedisperser.run().
"""

import os

import numpy as np

from ..SnrMapFile import SnrMapWriter
from .ChimeDedisperser import normalized_mean_square


class ChimeRunWriter:
    """Writes the per-chunk arrays of a run directory (see :class:`ChimeRunReader`), one chunk at a time:
    ``snrmap.asdf`` (every tree's ``coarse_snr`` and ``argmax_token``), ``weights_tree<i>.npy``,
    ``nmsq_tree<i>.npy`` and ``mask_tree<i>.npy``, from the globals of a chain that ends in a
    :class:`BonsaiSnrmapWeights` and a :class:`ChimeDedisperser` (:meth:`write_chunk`); and
    ``omega_tree<i>.npy``, ``m_tree<i>.npy`` and ``vhat_tree<i>.npy``, from the BonsaiSnrmapWeights
    itself (:meth:`write_estimator`).

    The per-tree ``.npy`` files are memory-mapped, and created full size by the constructor.
    The SNR maps go to ``snrmap.asdf`` through a :class:`SnrMapWriter`, in pirate's snrmap file
    format (notes/snrmap_format.md); the file is named ``snrmap.asdf.tmp`` until :meth:`close`.
    Call both methods for each chunk, then :meth:`close`, or :meth:`abort` on an error.

    ``FORMAT_VERSION`` is the version of the run-directory format (``manifest.json``, the
    ``.npy`` files and ``snrmap.asdf``): ChimeOfflineDedisperser writes it as
    ``manifest['format_version']``, and ChimeRunReader refuses a run directory with any other
    value. Increment it whenever a change would make ChimeRunReader misread a run directory
    written before the change. (``snrmap.asdf`` also has versions of its own, which
    :class:`SnrMapFile` checks.)

    Attributes (read-only):

    - ``nchunks`` (int) -- the constructor's.
    - ``trees`` (list of DedispersionTree) -- the config's trees.
    """

    FORMAT_VERSION = 3

    def __init__(self, rundir, config, nchunks, weights, *, beam_id, ichunk_first, seq_per_frb_time_sample,
                 dt_ns_per_seq, unix_ns_at_seq_0, input_path):
        """
        Parameters
        ----------
        rundir : str
            An existing directory.
        config : ChimePipelineConfig
            Its dedispersion config fixes the shapes. The three texts go into ``snrmap.asdf``.
        nchunks : int
            Chunks to be written.
        weights : BonsaiSnrmapWeights
            The chain's: it fixes the shapes of the estimator's files.
        beam_id, ichunk_first, seq_per_frb_time_sample, dt_ns_per_seq, unix_ns_at_seq_0, input_path
            The metadata of ``snrmap.asdf``, as in :class:`SnrMapWriter`. ``ichunk_first`` is
            the absolute chunk index of the run's chunk 0, where the dedisperser starts (the
            file's ``ichunk_producer_start``).
        """
        from numpy.lib.format import open_memmap
        from ..pirate_pybind11 import DedispersionPlan

        self.rundir = rundir
        self.nchunks = int(nchunks)
        dd_config = config.dedispersion_config
        self.trees = DedispersionPlan(dd_config, mega_ringbuf=False, gpu_kernels=False).trees      # the minimal plan (no GPU)
        self._arrays = {key: [] for key in ('weights', 'nmsq', 'mask', 'omega', 'm', 'vhat')}

        def mm(key, itree, dtype, shape):
            a = open_memmap(os.path.join(rundir, f'{key}_tree{itree}.npy'), mode='w+', dtype=dtype,
                            shape=(self.nchunks,) + tuple(shape))
            self._arrays[key].append(a)

        if weights.ntrees != len(self.trees):
            raise ValueError(f'ChimeRunWriter: the BonsaiSnrmapWeights has {weights.ntrees} trees, the config {len(self.trees)}')

        for (itree, tree) in enumerate(self.trees):
            (ndm_wt, N, P) = (int(tree.ndm_wt), int(tree.frequency_subbands.N), int(tree.nprofiles))
            mm('weights', itree, np.float32, (ndm_wt, N, P))
            mm('nmsq', itree, np.float32, (ndm_wt, N, P))
            shape = weights.estimators[itree].omega.shape       # (nbins, N, P)
            mm('mask', itree, bool, (int(tree.ndm_out),))
            mm('omega', itree, np.float64, shape)
            mm('m', itree, np.float64, shape)
            mm('vhat', itree, np.float64, shape + (2,))

        # Created last, so that nothing above can fail with the file open. (If the constructor
        # fails, the npy files are left behind, but a run directory without manifest.json is
        # not a run.)
        self._snrmap = SnrMapWriter(os.path.join(rundir, 'snrmap.asdf'), dd_config, self.nchunks,
                                    beam_id=beam_id, ichunk_first=ichunk_first, ichunk_producer_start=ichunk_first,
                                    seq_per_frb_time_sample=seq_per_frb_time_sample, dt_ns_per_seq=dt_ns_per_seq,
                                    unix_ns_at_seq_0=unix_ns_at_seq_0, xengine_metadata_yaml=None,
                                    input_path=input_path, pipeline_yaml=config.pipeline_yaml, rfi_yaml=config.rfi_yaml)

    def write_chunk(self, ichunk, ctx):
        """Copy chunk 'ichunk' to the files: its ``coarse_snr`` and ``argmax_token``, the weights
        it used, their :func:`~pirate_frb.chimefrb.ChimeDedisperser.normalized_mean_square`, and its trigger mask. The
        copies are queued on the current stream, which must be the one the chain was launched on, and wait for it.

        Parameters
        ----------
        ichunk : int
            The chunk's index in the run (0 for the run's first chunk). The chunks must be
            written in order.
        ctx : PipelineContext
            The chain's, between the launch for this chunk and the next one. The weights (the globals
            ``snrmap_weights_{i}``) must be the same at every time of the weight grid (time index 0 is written).
        """
        get = lambda name: [ctx.get_global(f'{name}_{itree}') for itree in range(len(self.trees))]
        self._snrmap.write_chunk(get('coarse_snr'), get('argmax_token'), ichunk=self._snrmap.ichunk_first + ichunk)

        a = self._arrays
        (weights, masks, variances) = (get('snrmap_weights'), get('trigger_mask'), get('output_variance'))
        for (itree, tree) in enumerate(self.trees):
            a['nmsq'][itree][ichunk] = normalized_mean_square(tree, variances[itree], weights[itree]).get()
            a['weights'][itree][ichunk] = weights[itree][0, :, 0].get()
            a['mask'][itree][ichunk] = masks[itree][0].get()

    def write_estimator(self, ichunk, weights):
        """Copy the estimator's results for chunk 'ichunk' to the files: Omega, m and vhat. 'weights' is the
        :class:`BonsaiSnrmapWeights`, whose last finished block must be this chunk. That is the case after
        the launch for the next chunk, or after :meth:`BonsaiSnrmapWeights.finish_block`."""
        a = self._arrays
        for (itree, est) in enumerate(weights.estimators):
            a['omega'][itree][ichunk] = est.omega
            a['m'][itree][ichunk] = weights.m[itree]
            a['vhat'][itree][ichunk] = est.vhat

    def close(self):
        """Finish ``snrmap.asdf`` (which raises RuntimeError, and deletes it, unless all
        ``nchunks`` chunks were written), then flush and close the ``.npy`` files. Returns the
        total size of the files in bytes."""
        self._snrmap.close()
        nbytes = os.path.getsize(self._snrmap.filename)
        for arrays in self._arrays.values():
            for a in arrays:
                a.flush()
                nbytes += os.path.getsize(a.filename)
        self._arrays = None
        return nbytes

    def abort(self):
        """Delete the unfinished ``snrmap.asdf.tmp`` (:meth:`SnrMapWriter.abort`). The ``.npy``
        files are left as they are. Safe to call more than once, and after :meth:`close`."""
        self._snrmap.abort()
