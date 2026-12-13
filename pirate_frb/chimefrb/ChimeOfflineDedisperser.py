"""ChimeOfflineDedisperser: one beam of CHIME's saved data through all of pirate (the front
end, the dedisperser, and bonsai's running peak-finding weights), written to a run directory;
and ChimeOfflineRun, which reads one.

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


def _live_rows(mask, weights, ndm_out):
    """The rows of one tree's ``out_max`` that are live in each chunk, ``(nchunks, ndm_out)``
    bool: see :meth:`ChimeOfflineRun.live`. 'mask' is the trigger mask, ``(nchunks, ndm_out)``
    bool with True = zeroed, or None for a run without one; 'weights' are the weights in force,
    ``(nchunks, ndm_wt, P, N)``."""
    w = np.asarray(weights)
    cell = np.arange(ndm_out) * w.shape[1] // ndm_out
    live = (w > 0).all(axis=(2, 3))[:, cell]
    if mask is not None:
        live &= ~np.asarray(mask, dtype=bool)
    return live


def _trigger_mask_percentage(masks, lives, c_min=0):
    """The percentage of coarse trigger cells that the trigger mask zeroes after the burn-in,
    from each tree's mask and live rows (both ``(nchunks, ndm_out)`` bool; True = zeroed, and
    True = live), for :meth:`ChimeOfflineRun.trigger_mask_percentage`. Each row is counted from
    its first live chunk on, and from chunk ``c_min`` on. A row's mask covers the whole chunk, so
    counting (chunk, row) pairs counts coarse cells."""
    pct = lambda m, n: (100.0 * m / n) if n else None
    (per_tree, mtot, ntot, never) = ([], 0, 0, 0)
    for (mask, live) in zip(masks, lives):
        (mask, live) = (np.asarray(mask, dtype=bool), np.asarray(live, dtype=bool))
        nchunks = mask.shape[0]
        first = np.where(live.any(axis=0), live.argmax(axis=0), nchunks)      # (ndm_out,)
        start = np.where(first < nchunks, np.maximum(first, c_min), nchunks)
        after = np.arange(nchunks)[:, None] >= start[None, :]
        (m, n) = (int(np.count_nonzero(mask & after)), int(np.count_nonzero(after)))
        per_tree.append(pct(m, n))
        (mtot, ntot, never) = (mtot + m, ntot + n, never + int(np.count_nonzero(first == nchunks)))
    return {'trees': per_tree, 'all': pct(mtot, ntot), 'rows_never_live': never}


class ChimeOfflineRunWriter:
    """Writes the per-chunk arrays of a run directory (see :class:`ChimeOfflineRun`), one chunk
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
            raise ValueError(f'ChimeOfflineRunWriter: the ChimeRunningWeights has {rw.ntrees} trees, the'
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
            raise ValueError('ChimeOfflineRunWriter.write_chunk(): expected rw if and only if the constructor had one')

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


class ChimeOfflineDedisperser:
    """Searches one beam of CHIME's saved data with pirate: the files go through the front end
    (:class:`ChimePreDedisperser`: decode, RFI chain, mask filler) and the dedisperser
    (:class:`ChimeDedisperser`), normalized by bonsai's running estimator
    (:class:`ChimeRunningWeights`), and the triggers go to a run directory, read by
    :class:`ChimeOfflineRun`. Usage::

        files = select_files(acqdir)                                  # (pirate_frb.chimefrb.acquisition)
        s = ChimeOfflineDedisperser(dd_config, rfi_chain, seed=0)     # or prelude=False
        s.run(files, rundir)

    The command line is ``pirate_frb cfrb offline_dedisperser``. The class is pirate's
    counterpart of misc/chimefrb/02-run-oldpipe.py, which runs the old search on the same
    files, and both choose them with :func:`select_files`.

    THE PRELUDE. The mask filler starts from a zero state, and its weight W_f then takes up to
    the reweighting timescale (400 s) to settle, during which the variance of the
    dedisperser's input grows, and the running estimator's stability test fails. So before the
    data, :meth:`run` feeds the front end a prelude:
    the first files of the data, played backwards (the files in reverse order, each reversed
    by ``AssembledChunk.time_reversed()``), with timestamps that end exactly where the data
    begin. The front end sees one continuous stream, the mirror image of the data's
    beginning and then the data, so the filler reaches its steady state by the time the data
    start. The filler's rules work the same way in either direction of time, and so does the
    RFI chain, which has no state between blocks and works on aligned windows (up to a few
    decisions near a clipper's threshold, which roundoff can flip). The prelude is only run
    through the front end: it is not dedispersed, and the dedisperser starts at the first data
    block with an empty memory (outputs whose sweeps reach back before the data are not
    steady: :meth:`ChimeOfflineRun.steady`).

    - Length: the first ``min(T, 2 tau)`` of the data, in whole blocks, where T is the data's
      length and tau the reweighting timescale. Data shorter than tau raise ValueError, since
      W_f could not settle. Longer than 2 tau would only cost time: W_f forgets its start
      within tau.
    - The timestamps must stay >= 0, i.e. the data must start at least the prelude's length
      after FPGA count 0 (true of any real acquisition).

    THE WEIGHTS. Bonsai's running estimator, :class:`ChimeRunningWeights`, updated after every
    data block from the variance record (the filler's state) and the dedisperser's ``acc``: its
    weights apply from the next block, and its trigger mask to the block's own triggers. The
    weights start at zero, so each DM bin has a startup: its sweeps must lie inside the data,
    and the prediction must then be stable for 5 blocks. The record and the estimators start at
    the first data block, as the dedisperser does. With ``prelude=True`` (the default) the
    filler is settled by then; with ``prelude=False``, the whole search starts from zero at the
    first data block, as bonsai did, the filler's ramp lengthens the startup, and there is no
    minimum length. The run directory keeps ``out_max`` unmasked, and saves the trigger mask
    beside it (:meth:`ChimeOfflineRun.trigger_mask`).

    THE NOISE VARIANCE. With a prelude, each channel's noise variance is also estimated from
    the filler's state during it, and saved (``sigma2.npy``) for the noise runs of
    misc/chimefrb/04-check-offline.py; the search itself does not use it. It is
    ``sigma2[f] = W_f^2 * median(V_f)``: W_f at the junction (the end of the prelude, where the
    data begin), and the median of V_f, the filler's running variance, over the prelude's
    blocks after the channel was first unmasked (0 for a channel never unmasked).

    A run takes about 7 GB of GPU memory, mostly for one :class:`ChimeDedisperser`, which is
    made by each run and freed afterwards (it has no reset). Everything runs on one
    non-blocking stream of the run's own. A 13-minute beam takes about 20 s, and its run
    directory 1.3 GB, almost all of it triggers, and 100 MB the RFI chain's masks (see
    ``save_rfimask``). Each run also builds a :class:`ChimeRunningWeights`, whose transfer
    matrix takes a second or two.

    Attributes (read-only):

    - ``config`` -- the DedispersionConfig, and ``rfi_chain`` -- the chain (a GpuTransform).
    - ``seed`` (int) -- the mask filler's seed: it selects the noise put under the mask.
    - ``prescale`` (float) -- multiplies the intensity at decode time.
    - ``dt_sample``, ``variance_timescale``, ``reweighting_timescale``, ``w_cutoff`` (float)
      -- the mask filler's parameters (see :meth:`GpuMaskFillingKernel.from_timescales`).
    - ``nfreq_bins`` (int) -- frequency bins of the variance record.
    - ``save_rfimask`` (bool) -- whether the run directory gets the RFI chain's masks.
    - ``nfreq``, ``ntime`` (int) -- channels, and samples per block.
    - ``prelude`` (bool).
    - ``nthreads`` (int), ``verbose`` (bool).
    - ``cuda_device_id`` (int) -- the GPU the run uses: the one the chain was built on.
    """

    def __init__(self, dd_config, rfi_chain, seed=0, *, prelude=True, prescale=REALTIME_PRESCALE,
                 dt_sample=BONSAI_DT_SAMPLE, variance_timescale=BONSAI_VARIANCE_TIMESCALE,
                 reweighting_timescale=BONSAI_REWEIGHTING_TIMESCALE, w_cutoff=BONSAI_W_CUTOFF,
                 nfreq_bins=NFREQ_BINS, save_rfimask=True, nthreads=4, cuda_device_id=None, verbose=False):
        """
        Parameters
        ----------
        dd_config : DedispersionConfig
            For :class:`ChimeDedisperser`, e.g. ``configs/chimefrb/dedisperser_nosb.yml``. It
            must have one frequency zone and no early triggers (:class:`ChimeTreeAdapter`), as
            the CHIME configs do.
        rfi_chain : GpuTransform
            The RFI chain, e.g. a :class:`Pipeline` read from ``configs/chimefrb/rfi_21_03_07.yml``,
            with ``nbeams = 1``, the config's channels, and one block of the config's
            ``time_samples_per_chunk`` samples. It must contain an :class:`RfiMaskExtractor`.
            The run uses the GPU the chain was built on (its ``cuda_device_id``): a transform
            keeps its GPU memory there.
        seed : int, optional
            The mask filler's seed.
        prelude : bool, optional
            Whether the front end is fed the time-reversed prelude before the data. See the
            class docstring.
        prescale : float, optional
            As in :class:`ChimePreDedisperser`. The default is the L1 server's.
        dt_sample, variance_timescale, reweighting_timescale, w_cutoff : float, optional
            The mask filler's parameters, in seconds where they are times. The defaults are
            bonsai's production values. The reweighting timescale also sets the prelude's
            length, and must be at least half a block.
        nfreq_bins : int, optional
            Frequency bins of the variance record (``record.npy``), which the running
            estimator reads.
        save_rfimask : bool, optional
            Whether to save the RFI chain's mask of every data file (``rfimask.npy``, read by
            :meth:`ChimeOfflineRun.rfimask`): about 100 MB for a 13-minute beam.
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

        # Rejects early triggers and several zones here, rather than in run(). The rest of
        # ChimeRunningWeights is built by each run, since it has state.
        from .ChimeTreeAdapter import ChimeTreeAdapter
        ChimeTreeAdapter(dd_config)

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
        self.prelude = bool(prelude)
        self.prescale = float(prescale)
        self.dt_sample = dt_sample
        self.variance_timescale = variance_timescale
        self.reweighting_timescale = reweighting_timescale
        self.w_cutoff = w_cutoff
        self.nfreq_bins = int(nfreq_bins)
        self.save_rfimask = bool(save_rfimask)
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
        """Run the prelude (if any), then the search, on one beam's files, and write the run
        directory.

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
        nprelude = self.prelude_blocks(nblocks) if self.prelude else 0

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
        load = lambda key, i: np.load(os.path.join(rundir, f'{key}_tree{i}.npy'), mmap_mode='r')
        masks = [load('mask', i) for i in range(m['ntrees'])]
        lives = [_live_rows(masks[i], load('weights', i), t['ndm_out']) for (i, t) in enumerate(m['trees'])]
        m['trigger_mask_percentage'] = _trigger_mask_percentage(masks, lives)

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
        from .ChimeDedisperser import ChimeDedisperser
        from .ChimeRunningWeights import ChimeRunningWeights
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
        if nprelude > 0:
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
        sigma2 = None
        if nprelude > 0:
            med = np.zeros(nfreq)
            live = seen.any(axis=0)
            V = np.where(seen, prelude_filler[:, 1, :].astype(np.float64), np.nan)
            med[live] = np.nanmedian(V[:, live], axis=0)
            W = prelude_filler[-1, 0, :].astype(np.float64)
            sigma2 = W * W * med

        # The weights for the first data block: the running estimator's zeros.
        t0 = time.time()
        rw = ChimeRunningWeights(self.config, nfreq_bins=self.nfreq_bins)
        weights = rw.weights
        for (itree, wt) in enumerate(weights):
            cd.set_weights(itree, wt)
        t_weights = time.time() - t0

        # The data, forwards: the front end, the dedisperser, the running estimator, and the
        # writer, block by block. Block k is dedispersed with the weights from block k-1's
        # update ('weights'), and its own update gives its trigger mask and the weights for
        # block k+1.
        t0 = time.time()
        t_est = 0.0
        writer = ChimeOfflineRunWriter(rundir, cd, nblocks, rw=rw)
        data_filler = np.zeros((nblocks, 2, nfreq), dtype=np.float32)        # W, V
        record = np.zeros((nblocks, self.nfreq_bins))
        data_mask_diff = []
        saved = []
        rfimask = None        # rfimask.npy, made after the first data block (the masks' shape is known then)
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
                state = cpd.state.get()
                data_filler[k] = (state[2], state[0])
                record[k] = variance_record_from_state(state, self.nfreq_bins)
                t1 = time.time()
                rw.update(record[k], cd.acc)
                t_est += time.time() - t1
                writer.write_chunk(k, cd, weights, rw=rw)
                weights = rw.weights
                for (itree, wt) in enumerate(weights):
                    cd.set_weights(itree, wt)
                data_mask_diff.append(take_masks(saved))
                saved = []
                if self.save_rfimask:
                    if rfimask is None:
                        from numpy.lib.format import open_memmap
                        rfimask = open_memmap(os.path.join(rundir, 'rfimask.npy'), mode='w+', dtype=np.uint8,
                                              shape=(len(paths),) + mask_out[0].shape)
                    rfimask[k*cpb:(k+1)*cpb] = mask_out       # take_masks() just filled mask_out
                if self.verbose and ((k + 1) % 50 == 0):
                    atomic_print(f'    data: {k+1} / {nblocks} blocks, {time.time() - t0:.1f} s')
        cpd.finish()
        nbytes = writer.close()
        if rfimask is not None:
            rfimask.flush()
            nbytes += os.path.getsize(rfimask.filename)
            del rfimask
        t_data = time.time() - t0
        (free1, _) = cp.cuda.runtime.memGetInfo()

        arrays = [('filler.npy', data_filler), ('record.npy', record)]
        if nprelude > 0:
            arrays += [('sigma2.npy', sigma2), ('prelude_filler.npy', prelude_filler)]
        for (name, a) in arrays:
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
            'weights': 'running',
            'prelude': ({'nblocks': nprelude, 'nfiles': n, 'fpga_begin': b0 - n * span,
                         'mask_mismatch_samples': prelude_mask_diff,
                         'wall_time': t_prelude, 'seconds_per_block': t_prelude / nprelude}
                        if (nprelude > 0) else None),
            'data': {'mask_mismatch_samples': data_mask_diff,
                     'wall_time': t_data, 'seconds_per_block': t_data / nblocks},
            'estimator': {'nfreq_bins': rw.nfreq_bins, 'nbins': rw.nbins, 'nclip': rw.adapter.nclip,
                          'nt_min': rw.estimators[0].nt_min, 'nt_max': rw.estimators[0].nt_max,
                          'stability_threshold': rw.estimators[0].stability_threshold,
                          'setup_time': t_weights, 'seconds_per_block': t_est / nblocks},
            'gpu_memory_gb': (free0 - free1) / 1.0e9,
            'disk_bytes': nbytes,
        }


class ChimeOfflineRun:
    """Reads a run directory written by :meth:`ChimeOfflineDedisperser.run` (or a noise run of
    misc/chimefrb/04-check-offline.py, which has the same layout without the front end's files).
    A run of ChimeOfflineDedisperser has running weights; a noise run can instead have static
    weights (:func:`static_weights` of ``sigma2``), and then lacks the files and values that
    belong to the running estimator.

    The run directory, for a run of ``nchunks`` data blocks (chunks) of ``nt_chunk`` samples:

    - ``manifest.json`` -- what was run (files, configs, seed, prescale, the filler's
      parameters, the weights and the prelude), the time reference, the per-tree geometry, and
      per block of the prelude and the data, the number of mask samples where the RFI chain's
      mask differs from the one saved in the files (in the prelude, both reversed), or None
      where a file has no saved mask or one at another resolution; timings, GPU memory and
      disk; with running weights, ``trigger_mask_percentage`` (:meth:`trigger_mask_percentage`
      with ``tmin=0``).
    - ``files.txt`` -- the data files, in order.
    - ``out_max_tree<i>.npy``, ``out_argmax_tree<i>.npy`` -- ``(nchunks, ndm_out, nt_out)``,
      float32 and uint32: the triggers of each chunk, and the tokens that say which trial won.
      Saved before the trigger mask (see :meth:`out_max`).
    - ``weights_tree<i>.npy`` -- ``(nchunks, ndm_wt, P, N)`` float32: the weights in force for
      each chunk (the same at every time of the weight grid). With running weights, chunk c's
      are those from the update after chunk c-1.
    - ``nmsq_tree<i>.npy`` -- ``(nchunks, ndm_wt, P, N)`` float32: the variance of the SNR in each
      chunk, per weight element (:meth:`ChimeDedisperser.normalized_mean_square`), with the
      weights in force. 1 is a perfect normalization.
    - ``sigma2.npy`` -- ``(nfreq,)`` float64: each channel's noise variance from the prelude,
      highest frequency first (see :class:`ChimeOfflineDedisperser`). Only with a prelude.
    - ``prelude_filler.npy`` -- ``(nprelude, 2, nfreq)`` float32: the mask filler's W and V after
      each prelude block, in the order processed (backwards in time); only with a prelude.
      ``filler.npy`` is the same for the data blocks, ``(nchunks, 2, nfreq)``; both are laid
      out like the old pipeline's ``filler.npy``.
    - ``record.npy`` -- ``(nchunks, nfreq_bins)`` float64: the variance record after each chunk
      (:func:`variance_record_from_state`), which the running estimator reads.
    - ``rfimask.npy`` -- ``(nfiles, nrfifreq, nt_mask // 8)`` uint8: the RFI chain's mask of each
      data file, bit-packed as in the file's ``rfi_mask`` (:meth:`rfimask`). Not in runs with
      ``save_rfimask=False``, or made before 2026-12-13.

    With running weights only (:class:`ChimeRunningWeights`), per chunk, from the update after
    it, where the estimator has ``nbins`` DM bins:

    - ``mask_tree<i>.npy`` -- ``(nchunks, ndm_out)`` bool: the trigger mask, True where a row of
      the chunk's ``out_max`` is zeroed.
    - ``omega_tree<i>.npy``, ``m_tree<i>.npy`` -- ``(nchunks, nbins, N, P)`` float64: the bin
      weights Omega (which give the next chunk's weights), and the measured mean square of the
      unweighted output.
    - ``vhat_tree<i>.npy`` -- ``(nchunks, nbins, N, P, 2)`` float64: the predicted variance,
      ``(vhat^-, vhat^+)``.

    Times are in seconds after FPGA count 0, as in the old pipeline's run directories
    (``manifest['time_reference']``); add ``frame0_nano / 1e9`` for a unix time. Chunk c is the
    old pipeline's chunk c of the same files. A pulse's time is its arrival at the BOTTOM of the
    band (400 MHz).

    Attributes (read-only):

    - ``rundir``, ``manifest`` (dict).
    - ``weights_mode`` (str) -- ``'running'``, or ``'static'`` (a noise run with static
      weights), and ``has_prelude`` (bool).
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

        # A run made before running weights existed has no 'weights' key.
        self.weights_mode = m.get('weights', 'static')
        self.has_prelude = (m.get('prelude') is not None)

        self.config = DedispersionConfig.from_yaml_string(m['inputs']['dd_config_yaml'])
        self.plan = DedispersionPlan(self.config, mega_ringbuf=False, gpu_kernels=False, input_freq_descending=True)
        self.nchunks = int(m['nchunks'])
        self.nt_chunk = int(m['nt_chunk'])
        self.nfreq = int(m['nfreq'])
        self.ntrees = int(m['ntrees'])
        self.dt_sample = float(m['dt_sample'])
        self.t0 = float(m['time_reference']['t0'])
        self.Dcores = [int(t['Dcore']) for t in m['trees']]
        self._trees = self.plan.trees     # plan.trees builds a new list on each access

    def _load(self, name):
        path = os.path.join(self.rundir, name)
        return np.load(path, mmap_mode='r') if os.path.exists(path) else None

    def out_max(self, itree, masked=True):
        """``(nchunks, ndm_out, nt_out)`` float32: the triggers. With running weights and
        ``masked=True`` (the default), the rows of the trigger mask are zero, as in bonsai,
        and the array is a new one in memory (400 MB for tree 0 of a 13-minute run). Otherwise
        the saved, unmasked triggers, memory-mapped."""
        a = self._load(f'out_max_tree{itree}.npy')
        mask = self.trigger_mask(itree) if masked else None
        return a if (mask is None) else np.where(mask[:, :, None], np.float32(0), a)

    def trigger_mask(self, itree):
        """``(nchunks, ndm_out)`` bool, memory-mapped: True where a row of ``out_max`` is zeroed
        by the trigger mask. None with static weights."""
        return self._load(f'mask_tree{itree}.npy')

    def live(self, itree):
        """``(nchunks, ndm_out)`` bool: True where a DM row of ``out_max`` is searching in the
        chunk, i.e. the trigger mask does not zero it, and every weight in force in the row's
        weight cell (all profiles and subbands) is nonzero.

        "Unmasked" alone is not enough. The update after chunk c gives chunk c's trigger mask
        but chunk c+1's weights, so at the end of a row's startup the mask clears one chunk
        before the row's weights in force become nonzero, and in that chunk the row's triggers
        are still zero.

        Steadiness is separate (:meth:`steady`): a live row's triggers in its first chunks can
        still come from sweeps that reach back before the run."""
        return _live_rows(self.trigger_mask(itree), self.weights(itree), int(self._trees[itree].ndm_out))

    def trigger_mask_percentage(self, tmin=0.0):
        """The percentage of coarse trigger cells that the trigger mask zeroes after the
        burn-in: each DM row of ``out_max`` is counted from its first live chunk on
        (:meth:`live`; its startup is left out), and only from the first chunk that starts at
        least ``tmin`` seconds into the run. A dict: ``trees``, one percentage per tree;
        ``all``, over every tree's cells; ``rows_never_live``, the rows left out because they
        are never live. A percentage is None where nothing is counted. None with static
        weights.

        The run saves the value for ``tmin=0`` in ``manifest['trigger_mask_percentage']``.
        ``trigger_mask_percentage()`` in misc/chimefrb/oldpipe_runner/read_run.py computes
        bonsai's, for comparison."""
        if self.weights_mode != 'running':
            return None
        c_min = int(np.ceil(float(tmin) / (self.nt_chunk * self.dt_sample) - 1e-9))
        return _trigger_mask_percentage([self.trigger_mask(i) for i in range(self.ntrees)],
                                        [self.live(i) for i in range(self.ntrees)], c_min)

    def omega(self, itree):
        """``(nchunks, nbins, N, P)`` float64, memory-mapped: the running estimator's bin
        weights after each chunk, which give the next chunk's weights. None with static
        weights."""
        return self._load(f'omega_tree{itree}.npy')

    def m(self, itree):
        """``(nchunks, nbins, N, P)`` float64, memory-mapped: the running estimator's measured
        mean square of the unweighted output in each chunk. None with static weights."""
        return self._load(f'm_tree{itree}.npy')

    def vhat(self, itree):
        """``(nchunks, nbins, N, P, 2)`` float64, memory-mapped: the running estimator's
        predicted variance ``(vhat^-, vhat^+)`` in each chunk, zero where it had no prediction.
        None with static weights."""
        return self._load(f'vhat_tree{itree}.npy')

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
        """None for a run without a prelude."""
        return self._load('sigma2.npy')

    def prelude_filler(self):
        """None for a noise run, or a run without a prelude."""
        return self._load('prelude_filler.npy')

    def filler(self):
        """None for a noise run."""
        return self._load('filler.npy')

    def record(self):
        """None for a noise run."""
        return self._load('record.npy')

    def rfimask(self):
        """The RFI chain's mask of each data file, ``(nfiles, nrfifreq, nt_mask // 8)`` uint8,
        memory-mapped, or None if the run did not save it. Each row is bit-packed like a data
        file's ``rfi_mask`` (bit i of byte j is sample 8j + i, set where the data are good), so
        a file's saved mask, or the old pipeline's ``rfimask.npy`` of the same files
        (misc/chimefrb/oldpipe_runner/read_run.py), compares with it byte for byte. File i is
        line i of ``files.txt``."""
        return self._load('rfimask.npy')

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

    def global_max(self, steady=True, masked=True):
        """The largest trigger of the run, over every tree (only steady ones by default, and
        after the trigger mask with running weights unless ``masked=False``): a dict with
        ``snr``, ``tree``, ``chunk``, ``idm``, ``it``, and :meth:`decode`'s keys.

        None if no trigger is above zero (masked triggers are zero), for example a run without
        the prelude that is shorter than the running estimator's startup."""
        best = None
        for itree in range(self.ntrees):
            a = np.asarray(self.out_max(itree, masked=masked))
            if steady:
                a = np.where(self.steady(itree), a, -np.inf)
            j = int(np.argmax(a))
            if (best is None) or (a.flat[j] > best[0]):
                best = (float(a.flat[j]), itree) + np.unravel_index(j, a.shape)
        (snr, itree, c, idm, it) = best
        if not (snr > 0):
            return None
        ret = {'snr': snr, 'tree': itree, 'chunk': int(c), 'idm': int(idm), 'it': int(it)}
        ret.update(self.decode(itree, c, idm, it))
        return ret
