"""ChimeRunWriter: writes the per-chunk arrays of a run directory that ChimeRunReader reads.

Used by ChimeOfflineDedisperser.run().
"""

import os

import numpy as np

from ..SnrMapFile import SnrMapWriter
from .BonsaiSnrmapWeights import BonsaiSnrmapWeights
from .ChimeDedisperser import normalized_mean_square


class ChimeRunWriter:
    """Writes the per-chunk arrays of a run directory (see :class:`ChimeRunReader`).

    Callers do not normally construct one: ``ChimeOfflineDedisperser.run()`` does. It writes one chunk
    at a time:

    - ``snrmap.asdf``: every tree's ``coarse_snr`` and ``argmax_token``, from the chain's globals with these names.
    - ``mask_tree<i>.npy``, if the chain creates the globals ``trigger_mask_{i}``.
    - ``nmsq_tree<i>.npy``, if the chain creates the globals ``normalized_mean_square_{i}``, or if it has a
      :class:`BonsaiSnrmapWeights`.
    - If the chain has a :class:`BonsaiSnrmapWeights`, its other diagnostics: ``filler.npy``, ``record.npy`` and
      ``weights_tree<i>.npy``; and ``omega_tree<i>.npy``, ``m_tree<i>.npy`` and ``vhat_tree<i>.npy``, which are known one
      block later (:meth:`write_estimator`).
    - ``group_sums.npy``, if a transform of the chain has a method ``group_sums(ctx)``, as :class:`CautiousSnrmapWeights`
      has; and with it ``v_nout.npy``, from the globals ``V`` and ``N_out``.

    The ``.npy`` files are memory-mapped, and created full size by the constructor.
    The SNR maps go to ``snrmap.asdf`` through a :class:`SnrMapWriter`, in pirate's snrmap file
    format (notes/snrmap_format.md); the file is named ``snrmap.asdf.tmp`` until :meth:`close`.
    Call :meth:`write_chunk` for each chunk (and :meth:`write_estimator`, if ``bonsai`` is not None), then
    :meth:`close`, or :meth:`abort` on an error.

    ``FORMAT_VERSION`` is the version of the run-directory format (``manifest.json``, the
    ``.npy`` files and ``snrmap.asdf``): ChimeOfflineDedisperser writes it as
    ``manifest['format_version']``, and ChimeRunReader refuses a run directory with any other
    value. Increment it whenever a change would make ChimeRunReader misread a run directory
    written before the change. (``snrmap.asdf`` also has versions of its own, which
    :class:`SnrMapFile` checks.)

    Attributes (read-only):

    - ``nchunks`` (int) -- the constructor's.
    - ``trees`` (list of DedispersionTree) -- the config's trees.
    - ``bonsai`` -- the chain's BonsaiSnrmapWeights, or None if it has none.
    - ``cautious`` -- the transform of the chain with a method ``group_sums()``, or None if it has none.
    - ``has_nmsq`` (bool) -- whether there are files ``nmsq_tree<i>.npy``.

    """

    FORMAT_VERSION = 3

    def __init__(self, rundir, config, nchunks, chain, ctx, *, beam_id, ichunk_first, seq_per_frb_time_sample,
                 dt_ns_per_seq, unix_ns_at_seq_0, input_path):
        """Create the per-chunk files in 'rundir'.

        Parameters
        ----------
        rundir : str
            An existing directory.
        config : ChimePipelineConfig
            Its dedispersion config fixes the shapes. The three texts go into ``snrmap.asdf``.
        nchunks : int
            Chunks to be written.
        chain : Pipeline
            The chain that is run.
        ctx : PipelineContext
            The chain's. The two must have passed :meth:`check_globals`.
        beam_id, ichunk_first, seq_per_frb_time_sample, dt_ns_per_seq, unix_ns_at_seq_0, input_path
            The metadata of ``snrmap.asdf``, as in :class:`SnrMapWriter`. ``ichunk_first`` is
            the absolute chunk index of the run's chunk 0, where the dedisperser starts (the
            file's ``ichunk_producer_start``).
        """
        from ..pirate_pybind11 import DedispersionPlan

        self.rundir = rundir
        self.nchunks = int(nchunks)
        dd_config = config.dedispersion_config
        self._nt_chunk = chain.nt_unpadded
        self.trees = DedispersionPlan(dd_config, mega_ringbuf=False, gpu_kernels=False).trees      # the minimal plan (no GPU)
        bonsai = [t for t in chain.transforms if isinstance(t, BonsaiSnrmapWeights)]
        self.bonsai = bonsai[0] if bonsai else None             # (two would create the same globals, which is an error)
        self.cautious = self._find_cautious(chain)
        self._arrays = {}       # {name of the npy file, without .npy: memory-mapped array}
        mm = self._create

        self._has_trigger_mask = ctx.has_global('trigger_mask_0')
        if self._has_trigger_mask:
            for (itree, tree) in enumerate(self.trees):
                mm(f'mask_tree{itree}', bool, (int(tree.ndm_out),))

        self.has_nmsq = (self.bonsai is not None) or ctx.has_global('normalized_mean_square_0')
        if self.has_nmsq:
            for (itree, tree) in enumerate(self.trees):
                mm(f'nmsq_tree{itree}', np.float32, self._weight_shape(tree))

        if self.cautious is not None:
            mm('v_nout', np.float32, (2, chain.nfreq))          # V, N_out. (group_sums.npy: see write_chunk().)

        if self.bonsai is not None:
            mm('filler', np.float32, (2, self.bonsai.nfreq))    # W, V
            mm('record', np.float64, (self.bonsai.nfreq_bins,))
            for (itree, tree) in enumerate(self.trees):
                mm(f'weights_tree{itree}', np.float32, self._weight_shape(tree))
                shape = self.bonsai.estimators[itree].omega.shape       # (nbins, N, P)
                mm(f'omega_tree{itree}', np.float64, shape)
                mm(f'm_tree{itree}', np.float64, shape)
                mm(f'vhat_tree{itree}', np.float64, shape + (2,))

        # Created last, so that nothing above can fail with the file open. (If the constructor
        # fails, the npy files are left behind, but a run directory without manifest.json is
        # not a run.)
        self._snrmap = SnrMapWriter(os.path.join(rundir, 'snrmap.asdf'), dd_config, self.nchunks,
                                    beam_id=beam_id, ichunk_first=ichunk_first, ichunk_producer_start=ichunk_first,
                                    seq_per_frb_time_sample=seq_per_frb_time_sample, dt_ns_per_seq=dt_ns_per_seq,
                                    unix_ns_at_seq_0=unix_ns_at_seq_0, xengine_metadata_yaml=None,
                                    input_path=input_path, pipeline_yaml=config.pipeline_yaml, rfi_yaml=config.rfi_yaml)

    def _create(self, name, dtype, shape):
        """Creates the file 'name'.npy, for arrays of this shape and dtype, one per chunk."""
        from numpy.lib.format import open_memmap
        self._arrays[name] = open_memmap(os.path.join(self.rundir, f'{name}.npy'), mode='w+', dtype=dtype,
                                         shape=(self.nchunks,) + tuple(shape))

    @staticmethod
    def _weight_shape(tree):
        """The shape of an array with one element per peak-finding weight of a tree, without a time axis."""
        return (int(tree.ndm_wt), int(tree.frequency_subbands.N), int(tree.nprofiles))

    @staticmethod
    def _find_cautious(chain):
        """See the attribute ``cautious``."""
        found = [t for t in chain.transforms if hasattr(t, 'group_sums')]
        return found[0] if found else None

    @staticmethod
    def check_globals(config, chain, ctx):
        """Raises ValueError unless a run directory can be written from the globals of 'chain'.

        'config' is the chain's ChimePipelineConfig, and 'ctx' its PipelineContext. The globals must include
        ``coarse_snr_{i}`` and ``argmax_token_{i}`` for every tree of the dedispersion config, as
        :class:`ChimeDedisperser` creates them. For every tree or for none: ``trigger_mask_{i}``, as
        :class:`BonsaiSnrmapWeights` creates it, and ``normalized_mean_square_{i}``
        (ChimeDedisperser). And ``V`` and ``N_out``, if a transform has a method
        ``group_sums()``."""
        from ..pirate_pybind11 import DedispersionPlan

        def check(want):
            for (name, (shape, dtype)) in want.items():
                if not ctx.has_global(name):
                    raise ValueError(f"no transform of the pipeline creates the global '{name}', which is needed for the run directory")
                a = ctx.get_global(name)
                if (a.shape, a.dtype) != (shape, dtype):
                    raise ValueError(f"the global '{name}' has shape {a.shape} and dtype {a.dtype}, but the run directory needs"
                                     f' {shape} and {dtype}')

        if ChimeRunWriter._find_cautious(chain) is not None:
            check({name: ((1, chain.nfreq, chain.nt_padded // 32), np.dtype(np.float32)) for name in ('V', 'N_out')})

        plan = DedispersionPlan(config.dedispersion_config, mega_ringbuf=False, gpu_kernels=False)
        for (itree, tree) in enumerate(plan.trees):
            (ndm_out, nt_out) = (int(tree.ndm_out), int(tree.nt_out))
            want = {f'coarse_snr_{itree}': ((1, ndm_out, nt_out), np.dtype(plan.dtype)),
                    f'argmax_token_{itree}': ((1, ndm_out, nt_out), np.dtype(np.uint32))}
            if ctx.has_global('trigger_mask_0'):
                want[f'trigger_mask_{itree}'] = ((1, ndm_out), np.dtype(np.uint8))
            if ctx.has_global('normalized_mean_square_0'):
                want[f'normalized_mean_square_{itree}'] = ((1,) + ChimeRunWriter._weight_shape(tree), np.dtype(np.float32))
            check(want)

    def write_chunk(self, ichunk, ctx):
        """Copy chunk 'ichunk' to the files.

        These are all the files in the class docstring, except those of :meth:`write_estimator`. The copies
        are queued on the current stream, which must be the one the chain was launched on, and wait
        for it.

        Parameters
        ----------
        ichunk : int
            The chunk's index in the run (0 for the run's first chunk). The chunks must be
            written in order.
        ctx : PipelineContext
            The chain's, between the launch for this chunk and the next one.

        Raises
        ------
        RuntimeError
            If a global ``normalized_mean_square_{i}`` has an element that is inf or NaN. Then the peak-finding
            weights are wrong, or change faster than :class:`ChimeDedisperser` allows.

        """
        import cupy as cp

        a = self._arrays
        get = lambda name: [ctx.get_global(f'{name}_{itree}') for itree in range(len(self.trees))]
        self._snrmap.write_chunk(get('coarse_snr'), get('argmax_token'), ichunk=self._snrmap.ichunk_first + ichunk)

        if self._has_trigger_mask:
            for (itree, mask) in enumerate(get('trigger_mask')):
                a[f'mask_tree{itree}'][ichunk] = mask[0].get()

        # The last segment of the unpadded part, in the globals with a value for every 32 samples.
        s = self._nt_chunk // 32 - 1

        if self.cautious is not None:
            a['v_nout'][ichunk] = cp.stack([ctx.get_global('V')[0, :, s], ctx.get_global('N_out')[0, :, s]]).get()
            sums = self.cautious.group_sums(ctx).get()
            if 'group_sums' not in a:
                self._create('group_sums', np.float32, sums.shape)     # the number of sums depends on the transform's parameters
            a['group_sums'][ichunk] = sums

        if self.has_nmsq and (self.bonsai is None):
            for (itree, x) in enumerate(get('normalized_mean_square')):
                x = x[0].get()
                if not np.all(np.isfinite(x)):
                    (d, n, p) = np.argwhere(~np.isfinite(x))[0]
                    raise RuntimeError(f"ChimeRunWriter: chunk {ichunk}: the global 'normalized_mean_square_{itree}' is {x[d, n, p]} in"
                                       f' DM cell {d}, subband {n}, profile {p}. So the peak-finding weight there is inf or NaN, or it'
                                       f' changes within a piece of 512 samples (see ChimeDedisperser)')
                a[f'nmsq_tree{itree}'][ichunk] = x

        if self.bonsai is not None:
            a['filler'][ichunk] = cp.stack([ctx.get_global('W')[0, :, s], ctx.get_global('V')[0, :, s]]).get()
            a['record'][ichunk] = self.bonsai.record
            (weights, variances) = (get('snrmap_weights'), get('output_variance'))
            for (itree, tree) in enumerate(self.trees):
                a[f'nmsq_tree{itree}'][ichunk] = normalized_mean_square(tree, variances[itree], weights[itree]).get()
                # BonsaiSnrmapWeights gives all times of the block the same weights.
                a[f'weights_tree{itree}'][ichunk] = weights[itree][0, :, 0].get()

    def write_estimator(self, ichunk):
        """Copy the results of the BonsaiSnrmapWeights for chunk 'ichunk' to the files.

        They are Omega, m and vhat. The transform's last finished block must be this chunk. That is the case
        after the launch for the next chunk, or after :meth:`BonsaiSnrmapWeights.finish_block`."""
        for (itree, est) in enumerate(self.bonsai.estimators):
            self._arrays[f'omega_tree{itree}'][ichunk] = est.omega
            self._arrays[f'm_tree{itree}'][ichunk] = self.bonsai.m[itree]
            self._arrays[f'vhat_tree{itree}'][ichunk] = est.vhat

    def close(self):
        """Finish ``snrmap.asdf``, then flush and close the ``.npy`` files.

        Raises RuntimeError, and deletes ``snrmap.asdf``, unless all ``nchunks`` chunks were
        written. Returns the total size of the files in bytes."""
        self._snrmap.close()
        nbytes = os.path.getsize(self._snrmap.filename)
        for a in self._arrays.values():
            a.flush()
            nbytes += os.path.getsize(a.filename)
        self._arrays = None
        return nbytes

    def abort(self):
        """Delete the unfinished ``snrmap.asdf.tmp`` (:meth:`SnrMapWriter.abort`).

        The ``.npy`` files are left as they are. Safe to call more than once, and after
        :meth:`close`."""
        self._snrmap.abort()
