"""ChimeRunWriter: writes the per-chunk arrays of a run directory that ChimeRunReader reads.

Used by ChimeOfflineDedisperser.run(). Also normalized_mean_square(), the check of the peak-finding weights that
goes into the run directory.
"""

import os

import numpy as np

from ..SnrMapFile import SnrMapWriter
from .BonsaiSnrmapWeights import BonsaiSnrmapWeights
from .utils import yaml_string


def normalized_mean_square(variance, weights):
    """The variance of the signal-to-noise ratio in one chunk of one tree, per peak-finding weight.

    This is the measured variance divided by the predicted one, for weights that are meant to be 1/sqrt(variance).
    So for noise, it is 1 if the weights are right. It is ``weights^2 * variance``, averaged over the time cells of the chunk
    in which the weight is not 0. If the weight is 0 in the whole chunk, then it is 0. A value that is inf or NaN gives
    inf or NaN, if the weight is not 0.

    Parameters
    ----------
    variance : cupy.ndarray
        The tree's global ``unweighted_dd_variance_{i}`` (:class:`ChimeDedisperser`), shape (1, ndm_wt, nt_wt, N, P).
    weights : cupy.ndarray
        The tree's global ``snrmap_weights_{i}``, with which the chunk was dedispersed. The same shape.

    Returns
    -------
    cupy.ndarray
        Shape (ndm_wt, N, P), float64.
    """
    import cupy as cp

    if (weights.ndim != 5) or (weights.shape[0] != 1) or (variance.shape != weights.shape):
        raise ValueError(f'normalized_mean_square: expected two arrays of the same shape (1, ndm_wt, nt_wt, N, P), got {variance.shape}'
                         f' and {weights.shape}')

    w = weights[0].astype(cp.float64)
    nonzero = (w != 0)
    total = cp.where(nonzero, w * w * variance[0], 0.0).sum(axis=1)
    return total / cp.maximum(nonzero.sum(axis=1), 1)


class ChimeRunWriter:
    """Writes the per-chunk arrays of a run directory (see :class:`ChimeRunReader`).

    Callers do not normally construct one: ``ChimeOfflineDedisperser.run()`` does. It writes one chunk
    at a time:

    - ``snrmap.asdf``: every tree's ``coarse_snr`` and ``argmax_token``, from the chain's globals with these names.
    - ``mask_tree<i>.npy``, if the chain creates the globals ``trigger_mask_{i}``.
    - ``nmsq_tree<i>.npy``, if the chain creates the globals ``unweighted_dd_variance_{i}``: a check of the
      weights, see :func:`~pirate_frb.chimefrb.ChimeRunWriter.normalized_mean_square`.
    - If the chain has a :class:`BonsaiSnrmapWeights`, its other diagnostics: ``filler.npy``, ``record.npy`` and
      ``weights_tree<i>.npy``; and ``omega_tree<i>.npy``, ``m_tree<i>.npy`` and ``vhat_tree<i>.npy``, which are known one
      chunk later (:meth:`write_estimator`).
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

    FORMAT_VERSION = 5

    def __init__(self, rundir, nchunks, chain, ctx, *, beam_id, ichunk_first, ichunk_producer_start, seq_per_frb_time_sample,
                 dt_ns_per_seq, unix_ns_at_seq_0, input_path):
        """Create the per-chunk files in 'rundir'.

        Parameters
        ----------
        rundir : str
            An existing directory.
        nchunks : int
            Chunks to be written.
        chain : Pipeline
            The chain that is run. Its dedispersion config fixes the shapes. The yaml forms of both go into ``snrmap.asdf``.
        ctx : PipelineContext
            The chain's. The two must have passed :meth:`check_globals`.
        beam_id, ichunk_first, ichunk_producer_start, seq_per_frb_time_sample, dt_ns_per_seq, unix_ns_at_seq_0, input_path
            The metadata of ``snrmap.asdf``, as in :class:`SnrMapWriter`. ``ichunk_first`` is the absolute chunk index
            of the run's chunk 0, and ``ichunk_producer_start`` that of the first chunk that was dedispersed, i.e. the
            first chunk of the prelude.
        """
        self.rundir = rundir
        self.nchunks = int(nchunks)
        dd_config = chain.dedispersion_plan.config
        self._nt_chunk = chain.nt_unpadded
        self.trees = chain.dedispersion_plan.trees
        bonsai = [t for t in chain.transforms if isinstance(t, BonsaiSnrmapWeights)]
        self.bonsai = bonsai[0] if bonsai else None             # (two would create the same globals, which is an error)
        self.cautious = self._find_cautious(chain)
        self._arrays = {}       # {name of the npy file, without .npy: memory-mapped array}
        mm = self._create

        self._has_trigger_mask = ctx.has_global('trigger_mask_0')
        if self._has_trigger_mask:
            for (itree, tree) in enumerate(self.trees):
                mm(f'mask_tree{itree}', bool, (int(tree.ndm_out),))

        self.has_nmsq = ctx.has_global('unweighted_dd_variance_0')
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
                                    beam_id=beam_id, ichunk_first=ichunk_first, ichunk_producer_start=ichunk_producer_start,
                                    seq_per_frb_time_sample=seq_per_frb_time_sample, dt_ns_per_seq=dt_ns_per_seq,
                                    unix_ns_at_seq_0=unix_ns_at_seq_0, xengine_metadata_yaml=None,
                                    input_path=input_path, pipeline_yaml=yaml_string(chain.to_yaml_dict()))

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
    def check_globals(chain, ctx):
        """Raises ValueError unless a run directory can be written from the globals of 'chain'.

        'ctx' is the chain's PipelineContext. The globals must include
        ``coarse_snr_{i}`` and ``argmax_token_{i}`` for every tree of the dedispersion config, as
        :class:`ChimeDedisperser` creates them. For every tree or for none: ``trigger_mask_{i}``, as
        :class:`BonsaiSnrmapWeights` creates it, and ``unweighted_dd_variance_{i}``
        (ChimeDedisperser), which also needs ``snrmap_weights_{i}``. And ``V`` and ``N_out``, if a
        transform has a method ``group_sums()``."""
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

        plan = chain.dedispersion_plan
        for (itree, tree) in enumerate(plan.trees):
            (ndm_out, nt_out) = (int(tree.ndm_out), int(tree.nt_out))
            want = {f'coarse_snr_{itree}': ((1, ndm_out, nt_out), np.dtype(plan.dtype)),
                    f'argmax_token_{itree}': ((1, ndm_out, nt_out), np.dtype(np.uint32))}
            if ctx.has_global('trigger_mask_0'):
                want[f'trigger_mask_{itree}'] = ((1, ndm_out), np.dtype(np.uint8))
            if ctx.has_global('unweighted_dd_variance_0'):
                shape = (1, int(tree.ndm_wt), int(tree.nt_wt), int(tree.frequency_subbands.N), int(tree.nprofiles))
                want[f'unweighted_dd_variance_{itree}'] = want[f'snrmap_weights_{itree}'] = (shape, np.dtype(np.float32))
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
            If the result of :func:`~pirate_frb.chimefrb.ChimeRunWriter.normalized_mean_square` has an element that is
            inf or NaN. Then a peak-finding weight or the dedispersed data are inf or NaN.

        """
        import cupy as cp

        a = self._arrays
        get = lambda name: [ctx.get_global(f'{name}_{itree}') for itree in range(len(self.trees))]
        self._snrmap.write_chunk(get('coarse_snr'), get('argmax_token'), ichunk=self._snrmap.ichunk_first + ichunk)

        if self._has_trigger_mask:
            for (itree, mask) in enumerate(get('trigger_mask')):
                a[f'mask_tree{itree}'][ichunk] = mask[0].get()

        # The last vbin of the chunk, in the globals with a value for every vbin (32 samples).
        s = self._nt_chunk // 32 - 1

        if self.cautious is not None:
            a['v_nout'][ichunk] = cp.stack([ctx.get_global('V')[0, :, s], ctx.get_global('N_out')[0, :, s]]).get()
            sums = self.cautious.group_sums(ctx).get()
            if 'group_sums' not in a:
                self._create('group_sums', np.float32, sums.shape)     # the number of sums depends on the transform's parameters
            a['group_sums'][ichunk] = sums

        if self.has_nmsq:
            for (itree, (v, w)) in enumerate(zip(get('unweighted_dd_variance'), get('snrmap_weights'))):
                x = normalized_mean_square(v, w).astype(cp.float32).get()
                if not np.all(np.isfinite(x)):
                    (d, n, p) = np.argwhere(~np.isfinite(x))[0]
                    raise RuntimeError(f'ChimeRunWriter: chunk {ichunk}, tree {itree}: the variance of the SNR is {x[d, n, p]} in weight DM'
                                       f" cell {d}, subband {n}, profile {p}. So there is an inf or NaN in 'snrmap_weights_{itree}' or"
                                       f" 'unweighted_dd_variance_{itree}'")
                a[f'nmsq_tree{itree}'][ichunk] = x

        if self.bonsai is not None:
            a['filler'][ichunk] = cp.stack([ctx.get_global('W')[0, :, s], ctx.get_global('V')[0, :, s]]).get()
            a['record'][ichunk] = self.bonsai.record
            for (itree, w) in enumerate(get('snrmap_weights')):
                # BonsaiSnrmapWeights gives all times of the chunk the same weights.
                a[f'weights_tree{itree}'][ichunk] = w[0, :, 0].get()

    def write_estimator(self, ichunk):
        """Copy the results of the BonsaiSnrmapWeights for chunk 'ichunk' to the files.

        They are Omega, m and vhat. The transform's last finished chunk must be this one. That is the case
        after the launch for the next chunk, or after :meth:`BonsaiSnrmapWeights.finish_chunk`."""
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
