"""ChimeOfflineDedisperser: one beam of CHIME's saved data through all of pirate (the front
end, the dedisperser, static peak-finding weights), written to a run directory; and
ChimeOfflineRun, which reads one.

The class docstring of ChimeOfflineDedisperser describes the run, and ChimeOfflineRun's the
run directory. ChimeOfflineRunWriter writes the per-chunk arrays of a run directory, and is
shared with the noise runs of misc/chimefrb/04-check-offline.py. The command line is
'pirate_frb cfrb offline_dedisperser'. The test is test_chime_offline_dedisperser.py.
"""

import datetime
import json
import os
import socket
import sys
import time

import numpy as np

from ..utils import atomic_print


# The mask filler's parameters in CHIME's production bonsai config
# (bonsai_production_fixed_coarse_graining_hybrid_0.8_0.015.txt), and the cutoff that bonsai
# hardcodes; see notes/chimefrb.tex, "The mask filler".
BONSAI_DT_SAMPLE = 0.00098304
BONSAI_VARIANCE_TIMESCALE = 200.0
BONSAI_REWEIGHTING_TIMESCALE = 400.0
BONSAI_W_CUTOFF = 0.5

# The L1 server's 'intensity_prescale' (ch_frb_l1/l1_configs/l1_production_8beam.yaml).
REALTIME_PRESCALE = 1.0e-4

# Frequency bins of the variance record (bonsai's variance_nfreq_bins).
NFREQ_BINS = 16

# rf_pipelines::chime_file_stream_base::chime_seconds_per_fpga_count, as in the old pipeline's
# run directories (misc/chimefrb/02-run-oldpipe.py), whose time reference these share.
SECONDS_PER_FPGA_COUNT = 2.56e-6


def _count_mask_differences(new, saved):
    """The number of mask samples (bits) where the masks of one block differ: 'new' and 'saved'
    are lists of bit-packed masks, one per file. None if a file has no saved mask, or one at a
    resolution other than the chain's extractor's."""
    saved = [None if (s is None) else np.asarray(s) for s in saved]
    if any((s is None) or (s.shape != n.shape) for (n, s) in zip(new, saved)):
        return None
    return int(sum(int(np.bitwise_count(np.bitwise_xor(n, s)).sum()) for (n, s) in zip(new, saved)))


class ChimeOfflineRunWriter:
    """Writes the per-chunk arrays of a run directory (see :class:`ChimeOfflineRun`), one chunk
    of a :class:`ChimeDedisperser` at a time: ``out_max_tree<i>.npy``,
    ``out_argmax_tree<i>.npy``, ``weights_tree<i>.npy`` and ``nmsq_tree<i>.npy``.

    The files are memory-mapped ``.npy`` files of the full size, created by the constructor.
    Call :meth:`write_chunk` after each chunk, then :meth:`close`.
    """

    def __init__(self, rundir, cd, nchunks):
        """
        Parameters
        ----------
        rundir : str
            An existing directory.
        cd : ChimeDedisperser
            Allocated; it fixes the shapes.
        nchunks : int
            Chunks to be written.
        """
        from numpy.lib.format import open_memmap

        self.rundir = rundir
        self.nchunks = int(nchunks)
        self.ntrees = cd.ntrees
        self.out_max, self.out_argmax, self.weights, self.nmsq = [], [], [], []

        def mm(name, dtype, shape):
            return open_memmap(os.path.join(rundir, name), mode='w+', dtype=dtype, shape=(self.nchunks,) + tuple(shape))

        for (itree, tree) in enumerate(cd.trees):
            (_, ndm_wt, _, P, N) = cd.wt_shapes[itree]
            out_shape = (int(tree.ndm_out), int(tree.nt_out))
            self.out_max.append(mm(f'out_max_tree{itree}.npy', np.float32, out_shape))
            self.out_argmax.append(mm(f'out_argmax_tree{itree}.npy', np.uint32, out_shape))
            self.weights.append(mm(f'weights_tree{itree}.npy', np.float32, (ndm_wt, P, N)))
            self.nmsq.append(mm(f'nmsq_tree{itree}.npy', np.float32, (ndm_wt, P, N)))

    def write_chunk(self, ichunk, cd, weights):
        """Copy chunk 'ichunk' of 'cd' to the files: its ``out_max`` and ``out_argmax``, the
        weights it used, and :meth:`ChimeDedisperser.normalized_mean_square`. The copies are
        queued on the current stream, which must be the one the chunk ran on, and wait for it.

        Parameters
        ----------
        ichunk : int
        cd : ChimeDedisperser
            Right after its ``process_chunk()`` for this chunk.
        weights : list of numpy.ndarray
            The weights in force for the chunk, per tree, as given to ``set_weights()``. They
            must be the same at every time of the weight grid (time index 0 is written).
        """
        for itree in range(self.ntrees):
            cd.out_max[itree][0].get(out=self.out_max[itree][ichunk])
            cd.out_argmax[itree][0].get(out=self.out_argmax[itree][ichunk])
            self.nmsq[itree][ichunk] = cd.normalized_mean_square(itree).get()
            self.weights[itree][ichunk] = np.asarray(weights[itree])[0, :, 0, :, :]

    def close(self):
        """Flush and close the files. Returns their total size in bytes."""
        nbytes = 0
        for arrays in (self.out_max, self.out_argmax, self.weights, self.nmsq):
            for a in arrays:
                a.flush()
                nbytes += os.path.getsize(a.filename)
        self.out_max = self.out_argmax = self.weights = self.nmsq = None
        return nbytes


class ChimeOfflineDedisperser:
    """Searches one beam of CHIME's saved data with pirate: the files go through the front end
    (:class:`ChimePreDedisperser`: decode, RFI chain, mask filler) and the dedisperser
    (:class:`ChimeDedisperser`), with static peak-finding weights, and the triggers go to a run
    directory, read by :class:`ChimeOfflineRun`. Usage::

        files = select_files(acqdir)                                  # (pirate_frb.chimefrb.acquisition)
        s = ChimeOfflineDedisperser(dd_config, rfi_chain, seed=0)
        s.run(files, rundir)

    The command line is ``pirate_frb cfrb offline_dedisperser``. The class is pirate's
    counterpart of misc/chimefrb/02-run-oldpipe.py, which runs the old search on the same
    files, and both choose them with :func:`select_files`.

    THE PRELUDE. The mask filler starts from a zero state, and its weight W_f then takes up to
    the reweighting timescale (400 s) to settle, during which the variance of the
    dedisperser's input grows. Static weights computed for the steady state would make every
    SNR too low until then. So before the data, :meth:`run` feeds the front end a prelude:
    the first files of the data, played backwards (the files in reverse order, each reversed
    by ``AssembledChunk.time_reversed()``), with timestamps that end exactly where the data
    begin. The front end sees one continuous stream, the mirror image of the data's
    beginning and then the data, so the filler reaches its steady state by the time the data
    start. The filler's rules work the same way in either direction of time, and so does the
    RFI chain, which has no state between blocks and works on aligned windows (up to a few
    decisions near a clipper's threshold, which roundoff can flip). The prelude is only run
    through the front end: it is not dedispersed.

    - Length: the first ``min(T, 2 tau)`` of the data, in whole blocks, where T is the data's
      length and tau the reweighting timescale. Data shorter than tau raise ValueError, since
      W_f could not settle. Longer than 2 tau would only cost time: W_f forgets its start
      within tau.
    - The timestamps must stay >= 0, i.e. the data must start at least the prelude's length
      after FPGA count 0 (true of any real acquisition).

    STATIC WEIGHTS. From the filler's state during the prelude, each channel's noise variance
    is ``sigma2[f] = W_f^2 * median(V_f)``: W_f at the junction (the end of the prelude, where
    the data begin), and the median of V_f, the filler's running variance, over the prelude's
    blocks after the channel was first unmasked (0 for a channel never unmasked). The weights
    are :func:`static_weights` of ``sigma2``, set before the first data block and kept for the
    whole run.

    A run takes about 7 GB of GPU memory, mostly for one :class:`ChimeDedisperser`, which is
    made by each run and freed afterwards (it has no reset). Everything runs on one
    non-blocking stream of the run's own. A 13-minute beam takes about 20 s, and its run
    directory 1.2 GB, almost all of it triggers.

    Attributes (read-only):

    - ``config`` -- the DedispersionConfig, and ``rfi_chain`` -- the chain (a GpuTransform).
    - ``seed`` (int) -- the mask filler's seed: it selects the noise put under the mask.
    - ``prescale`` (float) -- multiplies the intensity at decode time.
    - ``dt_sample``, ``variance_timescale``, ``reweighting_timescale``, ``w_cutoff`` (float)
      -- the mask filler's parameters (see :meth:`GpuMaskFillingKernel.from_timescales`).
    - ``nfreq_bins`` (int) -- frequency bins of the variance record.
    - ``nfreq``, ``ntime`` (int) -- channels, and samples per block.
    - ``nthreads`` (int), ``verbose`` (bool).
    - ``cuda_device_id`` (int) -- the GPU the run uses: the one the chain was built on.
    """

    def __init__(self, dd_config, rfi_chain, seed=0, *, prescale=REALTIME_PRESCALE,
                 dt_sample=BONSAI_DT_SAMPLE, variance_timescale=BONSAI_VARIANCE_TIMESCALE,
                 reweighting_timescale=BONSAI_REWEIGHTING_TIMESCALE, w_cutoff=BONSAI_W_CUTOFF,
                 nfreq_bins=NFREQ_BINS, nthreads=4, cuda_device_id=None, verbose=False):
        """
        Parameters
        ----------
        dd_config : DedispersionConfig
            For :class:`ChimeDedisperser`, e.g. ``configs/chimefrb/dedisperser_nosb.yml``.
        rfi_chain : GpuTransform
            The RFI chain, e.g. a :class:`Pipeline` read from ``configs/chimefrb/rfi_21_03_07.yml``,
            with ``nbeams = 1``, the config's channels, and one block of the config's
            ``time_samples_per_chunk`` samples. It must contain an :class:`RfiMaskExtractor`.
            The run uses the GPU the chain was built on (its ``cuda_device_id``): a transform
            keeps its GPU memory there.
        seed : int, optional
            The mask filler's seed.
        prescale : float, optional
            As in :class:`ChimePreDedisperser`. The default is the L1 server's.
        dt_sample, variance_timescale, reweighting_timescale, w_cutoff : float, optional
            The mask filler's parameters, in seconds where they are times. The defaults are
            bonsai's production values. The reweighting timescale also sets the prelude's
            length, and must be at least half a block.
        nfreq_bins : int, optional
            Frequency bins of the variance record (``record.npy``).
        nthreads : int, optional
            File-reading threads.
        cuda_device_id : int or None, optional
            None means the chain's device; any other value must equal it.
        verbose : bool, optional
            Print progress.
        """
        from . import GpuTransform

        if not isinstance(rfi_chain, GpuTransform):
            raise TypeError(f'ChimeOfflineDedisperser: expected rfi_chain to be a GpuTransform, got {type(rfi_chain).__name__}')

        nfreq = int(dd_config.get_total_nfreq())
        ntime = int(dd_config.time_samples_per_chunk)
        if (rfi_chain.nbeams, rfi_chain.nfreq, rfi_chain.ntime) != (1, nfreq, ntime):
            raise ValueError(f'ChimeOfflineDedisperser: the chain has (nbeams, nfreq, ntime) ='
                             f' ({rfi_chain.nbeams}, {rfi_chain.nfreq}, {rfi_chain.ntime}), and the'
                             f' dedisperser needs (1, {nfreq}, {ntime})')

        (dt_sample, variance_timescale, reweighting_timescale, w_cutoff) = \
            (float(dt_sample), float(variance_timescale), float(reweighting_timescale), float(w_cutoff))
        if not (dt_sample > 0) or not (variance_timescale > 0) or not (reweighting_timescale > 0):
            raise ValueError('ChimeOfflineDedisperser: expected dt_sample, variance_timescale and'
                             ' reweighting_timescale > 0')
        if 2 * reweighting_timescale < ntime * dt_sample:
            raise ValueError(f'ChimeOfflineDedisperser: the reweighting timescale ({reweighting_timescale} s)'
                             f' is shorter than half a block ({ntime * dt_sample / 2} s), so the'
                             f' prelude would have no block')

        self.config = dd_config
        self.rfi_chain = rfi_chain
        self.seed = int(seed)
        self.prescale = float(prescale)
        self.dt_sample = dt_sample
        self.variance_timescale = variance_timescale
        self.reweighting_timescale = reweighting_timescale
        self.w_cutoff = w_cutoff
        self.nfreq_bins = int(nfreq_bins)
        self.nfreq = nfreq
        self.ntime = ntime
        self.nthreads = int(nthreads)
        self.cuda_device_id = rfi_chain.cuda_device_id if (cuda_device_id is None) else int(cuda_device_id)
        if self.cuda_device_id != rfi_chain.cuda_device_id:
            raise ValueError(f'ChimeOfflineDedisperser: cuda_device_id={self.cuda_device_id}, but the chain was'
                             f' built on device {rfi_chain.cuda_device_id}, where its GPU memory is')
        self.verbose = bool(verbose)

    def prelude_blocks(self, nblocks):
        """The number of prelude blocks for data of 'nblocks' blocks: ``min(T, 2 tau)`` in whole
        blocks. Raises ValueError if the data are shorter than tau."""
        t_block = self.ntime * self.dt_sample
        if nblocks * t_block < self.reweighting_timescale:
            raise ValueError(f'ChimeOfflineDedisperser: the data are {nblocks} blocks ({nblocks * t_block:.1f} s),'
                             f' shorter than the reweighting timescale ({self.reweighting_timescale:g} s),'
                             f' so the mask filler\'s weights could not settle')
        # The small margin keeps an exact multiple of a block from rounding down.
        return min(int(nblocks), int(np.floor(2 * self.reweighting_timescale / t_block * (1 + 1e-12))))

    def run(self, files, rundir):
        """Run the prelude, then the search, on one beam's files, and write the run directory.

        Parameters
        ----------
        files : FileSelection or list of str
            The files, consecutive and in time order, from one beam: a :class:`FileSelection`
            from :func:`select_files` (whose dropped files and report go in the manifest), or
            a list of paths. Blocks start at the first file, so the first file must be aligned
            (``ichunk % files_per_block == 0``, which ChimePreDedisperser checks), and the
            count must be a whole number of blocks.
        rundir : str
            The run directory to write. It must not exist, or be empty.

        Returns
        -------
        dict
            The run's manifest (also written as ``manifest.json``).
        """
        import cupy as cp
        from . import AssembledChunk
        from .acquisition import FileSelection

        t_start = time.time()
        selection = files if isinstance(files, FileSelection) else None
        paths = [os.path.abspath(p) for p in (files.paths if (selection is not None) else files)]
        if not paths:
            raise ValueError('ChimeOfflineDedisperser.run(): no files')

        first = AssembledChunk.from_msgpack(paths[0], metadata_only=True)
        if self.ntime % first.nt:
            raise ValueError(f'ChimeOfflineDedisperser.run(): a block of {self.ntime} samples is not a whole'
                             f' number of files of {first.nt}')
        cpb = self.ntime // first.nt
        if len(paths) % cpb:
            raise ValueError(f'ChimeOfflineDedisperser.run(): {len(paths)} files are not a whole number of'
                             f' blocks of {cpb} files')
        nblocks = len(paths) // cpb
        nprelude = self.prelude_blocks(nblocks)

        # The prelude's files are the data's first n, played backwards, and its timestamps end
        # at b0, where the data start. n is a whole number of blocks and b0 is aligned, so the
        # prelude's blocks are aligned too.
        n = nprelude * cpb
        b0 = int(first.fpga_begin)
        span = int(first.fpga_end) - b0
        if b0 < n * span:
            raise ValueError(f'ChimeOfflineDedisperser.run(): the data start at fpga_begin={b0}, less than'
                             f' the prelude\'s length ({n} files of {span} FPGA counts) after count 0,'
                             f' so the prelude\'s timestamps would be negative')

        rundir = os.path.abspath(rundir)
        if os.path.exists(rundir) and os.listdir(rundir):
            raise ValueError(f'ChimeOfflineDedisperser.run(): {rundir} exists and is not empty')
        os.makedirs(rundir, exist_ok=True)

        with cp.cuda.Device(self.cuda_device_id):
            # One stream for everything: ChimePreDedisperser, ChimeDedisperser and every copy
            # run on it, since each is made or called inside this block.
            with cp.cuda.Stream(non_blocking=True):
                try:
                    m = self._run(paths, rundir, cpb, nblocks, nprelude, b0, span, first)
                finally:
                    cp.get_default_memory_pool().free_all_blocks()

        tr = m['time_reference']
        m['inputs'] = {
            'acqdir': os.path.dirname(paths[0]),
            'nfiles': len(paths),
            'first_file': os.path.basename(paths[0]),
            'last_file': os.path.basename(paths[-1]),
            'files_dropped': (selection.dropped if (selection is not None) else None),
            'check_acq_report': (selection.report if (selection is not None) else None),
            'dd_config_yaml': self.config.to_yaml_string(),
            'rfi_chain': self.rfi_chain.to_yaml_dict(),
            'prescale': self.prescale,
            'seed': self.seed,
            'filler': {'dt_sample': self.dt_sample, 'variance_timescale': self.variance_timescale,
                       'reweighting_timescale': self.reweighting_timescale, 'w_cutoff': self.w_cutoff},
            'nfreq_bins': self.nfreq_bins,
            'host': socket.gethostname(),
            'started': datetime.datetime.fromtimestamp(t_start).isoformat(timespec='seconds'),
            'command': sys.argv,
        }
        m['wall_time'] = time.time() - t_start
        tr['t0'] = tr['fpga0'] * SECONDS_PER_FPGA_COUNT

        with open(os.path.join(rundir, 'files.txt'), 'w') as f:
            f.write(''.join(p + '\n' for p in paths))
        with open(os.path.join(rundir, 'manifest.json'), 'w') as f:
            json.dump(m, f, indent=2)
            f.write('\n')
        return m

    def _run(self, paths, rundir, cpb, nblocks, nprelude, b0, span, first):
        """The GPU part of run(), on the current device and stream. Returns the manifest so far."""
        import cupy as cp
        from . import AssembledChunkReader, ChimePreDedisperser, GpuMaskFillingKernel
        from .ChimeDedisperser import ChimeDedisperser, static_weights
        from .ChimeVarianceRingbuf import variance_record_from_state

        nfreq = self.nfreq
        n = nprelude * cpb
        fpc = int(first.fpga_counts_per_sample)
        (free0, total) = cp.cuda.runtime.memGetInfo()

        filler = GpuMaskFillingKernel.from_timescales(nfreq, self.ntime, self.dt_sample, self.variance_timescale,
                                                      self.reweighting_timescale, self.seed, self.w_cutoff)
        cpd = ChimePreDedisperser(self.rfi_chain, self.prescale, filler=filler, cuda_device_id=self.cuda_device_id)
        cd = ChimeDedisperser(self.config)
        cd.allocate()
        mask_out = None      # cpd.get_rfimask()'s 'out' arrays, made after the first chunk

        def take_masks(saved):
            nonlocal mask_out
            if mask_out is None:
                mask_out = [np.empty((cpd.nrfifreq, cpd.nt_mask // 8), dtype=np.uint8) for _ in range(cpb)]
            new = [cpd.get_rfimask(out=mask_out[j]) for j in range(cpb)]
            return _count_mask_differences(new, saved)

        # The prelude: files n-1, ..., 0, each reversed, the i-th starting at b0 - (n-i)*span.
        # After each block, the filler's state is copied (which waits for the stream), and the
        # masks are compared with the files' saved masks, reversed with them.
        t0 = time.time()
        prelude_filler = np.zeros((nprelude, 2, nfreq), dtype=np.float32)     # W, V
        seen = np.zeros((nprelude, nfreq), dtype=bool)                        # unmasked so far
        prelude_mask_diff = []
        saved = []
        with AssembledChunkReader(paths[:n][::-1], self.nthreads) as reader:
            for (i, chunk) in enumerate(reader):
                rc = chunk.time_reversed(b0 - (n - i) * span)
                del chunk
                cpd.put_chunk(rc)
                saved.append(rc.rfi_mask)
                if len(saved) < cpb:
                    continue
                k = i // cpb
                (V, D, W) = cpd.state.get()
                prelude_filler[k] = (W, V)
                seen[k] = (D > 0) | (seen[k-1] if (k > 0) else False)
                prelude_mask_diff.append(take_masks(saved))
                saved = []
                if self.verbose and ((k + 1) % 50 == 0):
                    atomic_print(f'    prelude: {k+1} / {nprelude} blocks, {time.time() - t0:.1f} s')
        t_prelude = time.time() - t0

        # sigma2 = W^2 at the junction, times the median of V over the blocks after the channel
        # was first unmasked.
        med = np.zeros(nfreq)
        live = seen.any(axis=0)
        V = np.where(seen, prelude_filler[:, 1, :].astype(np.float64), np.nan)
        med[live] = np.nanmedian(V[:, live], axis=0)
        W = prelude_filler[-1, 0, :].astype(np.float64)
        sigma2 = W * W * med

        weights = static_weights(self.config, sigma2)
        for (itree, wt) in enumerate(weights):
            cd.set_weights(itree, wt)

        # The data, forwards: the front end, the dedisperser, and the writer, block by block.
        t0 = time.time()
        writer = ChimeOfflineRunWriter(rundir, cd, nblocks)
        data_filler = np.zeros((nblocks, 2, nfreq), dtype=np.float32)        # W, V
        record = np.zeros((nblocks, self.nfreq_bins))
        data_mask_diff = []
        saved = []
        with AssembledChunkReader(paths, self.nthreads) as reader:
            for (i, chunk) in enumerate(reader):
                cpd.put_chunk(chunk)
                saved.append(chunk.rfi_mask)
                del chunk
                if len(saved) < cpb:
                    continue
                k = i // cpb
                if cpd.block_t0 != b0 // fpc + k * self.ntime:
                    raise RuntimeError(f'ChimeOfflineDedisperser: block {k} has block_t0={cpd.block_t0},'
                                       f' expected {b0 // fpc + k * self.ntime}')
                cd.process_chunk(cpd.x)
                writer.write_chunk(k, cd, weights)
                state = cpd.state.get()
                data_filler[k] = (state[2], state[0])
                record[k] = variance_record_from_state(state, self.nfreq_bins)
                data_mask_diff.append(take_masks(saved))
                saved = []
                if self.verbose and ((k + 1) % 50 == 0):
                    atomic_print(f'    data: {k+1} / {nblocks} blocks, {time.time() - t0:.1f} s')
        cpd.finish()
        nbytes = writer.close()
        t_data = time.time() - t0
        (free1, _) = cp.cuda.runtime.memGetInfo()

        for (name, a) in (('sigma2.npy', sigma2), ('prelude_filler.npy', prelude_filler),
                          ('filler.npy', data_filler), ('record.npy', record)):
            np.save(os.path.join(rundir, name), a)
            nbytes += os.path.getsize(os.path.join(rundir, name))

        trees = []
        for (itree, tree) in enumerate(cd.trees):
            trees.append({'ndm_out': int(tree.ndm_out), 'nt_out': int(tree.nt_out),
                          'ndm_wt': int(tree.ndm_wt), 'nt_wt': int(tree.nt_wt),
                          'nprofiles': int(tree.nprofiles), 'nsubbands': int(tree.frequency_subbands.N),
                          'nt_ds': int(tree.nt_ds), 'dm_min': float(tree.dm_min), 'dm_max': float(tree.dm_max),
                          'Dcore': int(cd.Dcores[itree])})

        return {
            'kind': 'ChimeOfflineDedisperser',
            'mode': 'files',
            'nchunks': nblocks,
            'nt_chunk': self.ntime,
            'nfreq': nfreq,
            'files_per_chunk': cpb,
            'dt_sample': self.dt_sample,
            'ntrees': cd.ntrees,
            'trees': trees,
            # Sample 0 of the run is the first sample of the first data file (t0 is filled in
            # by run()).
            'time_reference': {'beam_id': int(first.beam_id), 'fpga0': b0, 'fpga_counts_per_sample': fpc,
                               'seconds_per_fpga_count': SECONDS_PER_FPGA_COUNT,
                               'frame0_nano': int(first.frame0_nano), 'dt_sample': self.dt_sample},
            'prelude': {'nblocks': nprelude, 'nfiles': n, 'fpga_begin': b0 - n * span,
                        'mask_mismatch_samples': prelude_mask_diff,
                        'wall_time': t_prelude, 'seconds_per_block': t_prelude / nprelude},
            'data': {'mask_mismatch_samples': data_mask_diff,
                     'wall_time': t_data, 'seconds_per_block': t_data / nblocks},
            'gpu_memory_gb': (free0 - free1) / 1.0e9,
            'disk_bytes': nbytes,
        }


class ChimeOfflineRun:
    """Reads a run directory written by :meth:`ChimeOfflineDedisperser.run` (or a noise run of
    misc/chimefrb/04-check-offline.py, which has the same layout without the front end's files).

    The run directory, for a run of ``nchunks`` data blocks (chunks) of ``nt_chunk`` samples:

    - ``manifest.json`` -- what was run (files, configs, seed, prescale, the filler's
      parameters), the time reference, the per-tree geometry, and per block of the prelude and
      the data, the number of mask samples where the RFI chain's mask differs from the one saved
      in the files (in the prelude, both reversed), or None where a file has no saved mask or
      one at another resolution; timings, GPU memory and disk.
    - ``files.txt`` -- the data files, in order.
    - ``out_max_tree<i>.npy``, ``out_argmax_tree<i>.npy`` -- ``(nchunks, ndm_out, nt_out)``,
      float32 and uint32: the triggers of each chunk, and the tokens that say which trial won.
    - ``weights_tree<i>.npy`` -- ``(nchunks, ndm_wt, P, N)`` float32: the weights in force for
      each chunk (the same at every time of the weight grid).
    - ``nmsq_tree<i>.npy`` -- ``(nchunks, ndm_wt, P, N)`` float32: the variance of the SNR in each
      chunk, per weight element (:meth:`ChimeDedisperser.normalized_mean_square`). 1 is a
      perfect normalization.
    - ``sigma2.npy`` -- ``(nfreq,)`` float64: each channel's noise variance from the prelude,
      highest frequency first, from which the weights were computed.
    - ``prelude_filler.npy`` -- ``(nprelude, 2, nfreq)`` float32: the mask filler's W and V after
      each prelude block, in the order processed (backwards in time). ``filler.npy`` is the same
      for the data blocks, ``(nchunks, 2, nfreq)``; both are laid out like the old pipeline's
      ``filler.npy``.
    - ``record.npy`` -- ``(nchunks, nfreq_bins)`` float64: the variance record after each chunk
      (:func:`variance_record_from_state`).

    Times are in seconds after FPGA count 0, as in the old pipeline's run directories
    (``manifest['time_reference']``); add ``frame0_nano / 1e9`` for a unix time. Chunk c is the
    old pipeline's chunk c of the same files. A pulse's time is its arrival at the BOTTOM of the
    band (400 MHz).

    Attributes (read-only):

    - ``rundir``, ``manifest`` (dict).
    - ``config`` -- the DedispersionConfig, and ``plan`` -- its minimal DedispersionPlan (built
      with ``input_freq_descending=True``, as ChimeDedisperser's).
    - ``nchunks``, ``nt_chunk``, ``nfreq``, ``ntrees`` (int), ``dt_sample``, ``t0`` (float).
    - ``Dcores`` (list of int) -- for ``plan.decode_argmax()``.
    """

    def __init__(self, rundir):
        from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan

        self.rundir = os.path.abspath(rundir)
        with open(os.path.join(self.rundir, 'manifest.json')) as f:
            self.manifest = m = json.load(f)

        self.config = DedispersionConfig.from_yaml_string(m['inputs']['dd_config_yaml'])
        self.plan = DedispersionPlan(self.config, mega_ringbuf=False, gpu_kernels=False, input_freq_descending=True)
        self.nchunks = int(m['nchunks'])
        self.nt_chunk = int(m['nt_chunk'])
        self.nfreq = int(m['nfreq'])
        self.ntrees = int(m['ntrees'])
        self.dt_sample = float(m['dt_sample'])
        self.t0 = float(m['time_reference']['t0'])
        self.Dcores = [int(t['Dcore']) for t in m['trees']]
        self._trees = self.plan.trees     # plan.trees copies on every access

    def _load(self, name):
        path = os.path.join(self.rundir, name)
        return np.load(path, mmap_mode='r') if os.path.exists(path) else None

    def out_max(self, itree):
        """``(nchunks, ndm_out, nt_out)`` float32, memory-mapped."""
        return self._load(f'out_max_tree{itree}.npy')

    def out_argmax(self, itree):
        """``(nchunks, ndm_out, nt_out)`` uint32, memory-mapped."""
        return self._load(f'out_argmax_tree{itree}.npy')

    def weights(self, itree):
        """``(nchunks, ndm_wt, P, N)`` float32, memory-mapped."""
        return self._load(f'weights_tree{itree}.npy')

    def nmsq(self, itree):
        """``(nchunks, ndm_wt, P, N)`` float32, memory-mapped."""
        return self._load(f'nmsq_tree{itree}.npy')

    def sigma2(self):
        return self._load('sigma2.npy')

    def prelude_filler(self):
        """None for a noise run."""
        return self._load('prelude_filler.npy')

    def filler(self):
        """None for a noise run."""
        return self._load('filler.npy')

    def record(self):
        """None for a noise run."""
        return self._load('record.npy')

    def steady_it0(self, itree):
        """For each DM row of ``out_max``, the first steady output time, counted from the start
        of the run in ``out_max`` time samples (``ichunk * nt_out + it``): before it, the row's
        sweeps reach back before the run, and its triggers are low artifacts.
        ``DedispersionPlan.compute_steady_state_it0()``."""
        return np.asarray(self.plan.compute_steady_state_it0(itree))

    def steady(self, itree):
        """Bool, ``(nchunks, ndm_out, nt_out)``: which triggers are steady (see :meth:`steady_it0`)."""
        tree = self._trees[itree]
        nt_out = int(tree.nt_out)
        t = np.arange(self.nchunks)[:, None, None] * nt_out + np.arange(nt_out)[None, None, :]
        return t >= self.steady_it0(itree)[None, :, None]

    def trigger_time(self, itree, ichunk, it):
        """The arrival time at the bottom of the band of a pulse whose trigger is at time index
        'it' of chunk 'ichunk' in tree 'itree': the centre of the coarse time cell. Works on
        arrays. (The profiles are anchored at their trailing edge, so a wide pulse's centre is
        a little earlier; :meth:`decode` gives the fine time.)"""
        nt_out = int(self._trees[itree].nt_out)
        dt = self.nt_chunk / nt_out * self.dt_sample
        return self.t0 + (np.asarray(ichunk) * nt_out + np.asarray(it) + 0.5) * dt

    def trigger_dm(self, itree, idm):
        """The DM at the centre of coarse DM cell 'idm' of tree 'itree'. Works on arrays."""
        tree = self._trees[itree]
        return float(tree.dm_min) + (np.asarray(idm) + 0.5) * (float(tree.dm_max) - float(tree.dm_min)) / int(tree.ndm_out)

    def decode(self, itree, ichunk, idm, it):
        """The winning trial of one trigger, from its token: a dict with ``dm``, ``time`` (the
        pulse centre's arrival at the bottom of the band, seconds after FPGA count 0),
        ``width`` (seconds), ``profile`` and the subband's ``freq_lo``, ``freq_hi`` (MHz)."""
        token = int(self.out_argmax(itree)[ichunk, idm, it])
        (fmin, fmax, tlo, thi, p) = self.plan.decode_argmax(token, itree, self.Dcores[itree], int(idm), int(it))
        (flo, fhi, dm, tsamp, wsamp) = self.plan.decode_argmax2(itree, fmin, fmax, tlo, thi, p)
        return {'dm': dm, 'time': self.t0 + (int(ichunk) * self.nt_chunk + tsamp) * self.dt_sample,
                'width': wsamp * self.dt_sample, 'profile': int(p), 'freq_lo': flo, 'freq_hi': fhi}

    def global_max(self, steady=True):
        """The largest trigger of the run, over every tree (only steady ones by default): a dict
        with ``snr``, ``tree``, ``chunk``, ``idm``, ``it``, and :meth:`decode`'s keys."""
        best = None
        for itree in range(self.ntrees):
            a = np.asarray(self.out_max(itree))
            if steady:
                a = np.where(self.steady(itree), a, -np.inf)
            j = int(np.argmax(a))
            if (best is None) or (a.flat[j] > best[0]):
                best = (float(a.flat[j]), itree) + np.unravel_index(j, a.shape)
        (snr, itree, c, idm, it) = best
        ret = {'snr': snr, 'tree': itree, 'chunk': int(c), 'idm': int(idm), 'it': int(it)}
        ret.update(self.decode(itree, c, idm, it))
        return ret
