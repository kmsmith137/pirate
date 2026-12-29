"""ChimeOfflineDedisperser: one beam of CHIME's saved data through all of pirate (the front
end, the dedisperser, and bonsai's running peak-finding weights), written to a run directory.

The class docstring describes the run. ChimeRunReader reads the run directory (its docstring
describes it), and ChimeRunWriter writes its per-chunk arrays. The command line is
'pirate_frb cfrb run_acq'. The test is test_chime_offline_dedisperser.py.
"""

import datetime
import json
import os
import socket
import sys
import time

import numpy as np

from ..utils import atomic_print
from .ChimeRunReader import _live_rows, _trigger_mask_percentage
from .ChimeRunWriter import ChimeRunWriter


# The L1 server's 'intensity_prescale' (ch_frb_l1/l1_configs/l1_production_8beam.yaml).
REALTIME_PRESCALE = 1.0e-4

# Frequency bins of the variance record (bonsai's variance_nfreq_bins).
NFREQ_BINS = 16

# rf_pipelines::chime_file_stream_base::chime_seconds_per_fpga_count, as in the old pipeline's
# run directories (misc/chimefrb/02-run-oldpipe.py), whose time reference these share.
SECONDS_PER_FPGA_COUNT = 2.56e-6

# The same quantity as an exact integer, for the timing in snrmap.asdf (SnrMapWriter's
# dt_ns_per_seq).
NANOSECONDS_PER_FPGA_COUNT = 2560


def _count_mask_differences(new, saved):
    """The number of mask samples (bits) where the masks of one block differ: 'new' and 'saved'
    are lists of bit-packed masks, one per file. None if a file has no saved mask, or one at a
    resolution other than the chain's extractor's."""
    saved = [None if (s is None) else np.asarray(s) for s in saved]
    if any((s is None) or (s.shape != n.shape) for (n, s) in zip(new, saved)):
        return None
    return int(sum(int(np.bitwise_count(np.bitwise_xor(n, s)).sum()) for (n, s) in zip(new, saved)))


class ChimeOfflineDedisperser:
    """Searches one beam of CHIME's saved data with pirate: the files go through the front end
    (:class:`ChimePreDedisperser`: decode, and the RFI chain, which ends in the mask filler) and
    the dedisperser (:class:`ChimeDedisperser`), normalized by bonsai's running estimator
    (:class:`BonsaiSnrmapWeights`), and the triggers go to a run directory, read by
    :class:`ChimeRunReader`. Usage::

        files = select_files(acqdir)                       # (pirate_frb.chimefrb.acquisition)
        rfi_chain = Pipeline.read_yaml_file('configs/chimefrb/rfi_21_03_07.yml', nbeams=1, nfreq=16384,
                                            nfreq_rfi=1024, dt_sample=dd_config.time_sample_ms * 1e-3)
        s = ChimeOfflineDedisperser(dd_config, rfi_chain)  # or prelude=False
        s.run(files, rundir)

    :meth:`run` can be called once, since a chain keeps state from block to block. To search another beam,
    make a new chain and a new ChimeOfflineDedisperser.

    The chain must end in a mask filler (a :class:`BonsaiMaskFiller` or a
    :class:`MaskFillingJointDetrender`), whose output is what is dedispersed, and whose variance and
    weight (the globals ``V`` and ``W``) the running estimator reads. Its parameters, and the
    seed that selects the noise put under the mask, are the chain's (in a chain file, the filler's element and the root key
    ``seed``).

    The command line is ``pirate_frb cfrb run_acq``. The class is pirate's
    counterpart of misc/chimefrb/02-run-oldpipe.py, which runs the old search on the same
    files, and both choose them with :func:`select_files`.

    POSTPADDING. With a chain whose ``nt_postpadding`` is not 0, every block is processed with
    the data after it as context (see :class:`ChimePreDedisperser`), so the run's last block,
    which has none, is not processed: of N selected blocks, N-1 are searched. The run directory
    covers those: ``files.txt``, ``rfimask.npy`` and the manifest's ``nchunks`` describe the
    processed blocks only, while ``inputs.nfiles``, ``first_file`` and ``last_file`` keep
    describing the selected files. The manifest records ``nt_postpadding``, and the last block's
    files as ``inputs.files_without_postpadding`` (distinct from ``inputs.files_dropped``, the
    files that :func:`select_files` left out).

    THE PRELUDE. The mask filler starts from a zero state, and its weight W_f then takes up to
    the reweighting timescale (400 s) to settle, during which the variance of the
    dedisperser's input grows, and the running estimator's stability test fails. So before the
    data, :meth:`run` feeds the front end a prelude, sized by the chain's
    ``prelude_timescale`` (the filler's, normally equal to its reweighting timescale):
    the first files of the data, played backwards (the files in reverse order, each reversed
    by ``AssembledChunk.time_reversed()``), with timestamps that end exactly where the data
    begin. The front end sees one continuous stream, the mirror image of the data's
    beginning and then the data, so the filler reaches its steady state by the time the data
    start. The filler's rules work the same way in either direction of time, and so does the
    production RFI chain (configs/chimefrb/rfi_21_03_07.yml), which has no state between
    blocks, no postpadding, and works on aligned windows (up to a few decisions near a
    clipper's threshold, which roundoff can flip).
    A chain with postpadding or persistent state sees its context on the other side of a block
    in the prelude, so its decisions there are not those it makes on the same data played
    forwards; the prelude only has to settle the filler. The prelude flows
    straight into the data, as one stream of chunks: with postpadding, the last prelude block's
    postpadding is the data's first chunks. The prelude is only run through the front end: it is
    not dedispersed, and the dedisperser starts at the first data block with an empty memory
    (outputs whose sweeps reach back before the data are not steady:
    :meth:`ChimeRunReader.steady`).

    - Length: the first ``min(T, 2 tau)`` of the data, in whole blocks, where T is the length of
      the selected data (all N blocks, also with postpadding) and tau the chain's
      ``prelude_timescale`` (no prelude if it is 0). Data shorter than tau raise ValueError,
      since W_f could not settle. Longer than 2 tau would only cost time: W_f forgets its start
      within the reweighting timescale, except in a channel that is fully masked in a large
      fraction of its 32-sample segments, where it drifts more slowly and can take several
      times that (see notes/chimefrb.tex, "The mask filler").
    - The timestamps must stay >= 0, i.e. the data must start at least the prelude's length
      after FPGA count 0 (true of any real acquisition).

    THE WEIGHTS. The run appends a :class:`BonsaiSnrmapWeights`, bonsai's running estimator, to the RFI chain.
    For each data block, it computes the block's weights and trigger mask before the block is
    dedispersed, from the mask filler's globals ``V`` and ``W``, and from the output variance of the
    blocks before, which the run hands back to it after each block (the globals
    ``output_variance_{i}``). The weights start at zero, so each DM bin has a startup: its sweeps must
    lie inside the data, and the prediction must then be stable for 5 blocks. The record and the
    estimators start at the first data block, as the dedisperser does. With ``prelude=True`` (the
    default) the filler is settled by then; with ``prelude=False``, the whole search starts from
    zero at the first data block, as bonsai did, the filler's ramp lengthens the startup, and there
    is no minimum length. The run directory keeps ``coarse_snr`` unmasked, and saves the trigger
    mask beside it (:meth:`ChimeRunReader.trigger_mask`).

    A run takes about 7 GB of GPU memory, mostly for one :class:`ChimeDedisperser`, which is
    made by the run and freed afterwards. Everything runs on one
    non-blocking stream of the run's own. A 13-minute beam takes about 20 s, and its run
    directory 1.3 GB, almost all of it triggers, and 100 MB the RFI chain's masks (see
    ``save_rfimask``). The transfer matrix of the BonsaiSnrmapWeights takes a second or two.

    Attributes (read-only):

    - ``config`` -- the DedispersionConfig, and ``rfi_chain`` -- the chain (a GpuTransform).
    - ``seed`` (int or None) -- the chain's ``seed``: it selects the noise put under the mask.
    - ``prescale`` (float) -- multiplies the intensity at decode time.
    - ``dt_sample`` (float) -- the length of a time sample in seconds, the config's
      ``time_sample_ms`` in seconds.
    - ``prelude_timescale`` (float) -- the chain's, in seconds: sets the prelude's length.
    - ``nfreq_bins`` (int) -- frequency bins of the variance record.
    - ``save_rfimask`` (bool) -- whether the run directory gets the RFI chain's masks.
    - ``nfreq``, ``nfreq_rfi``, ``ntime`` (int) -- channels of the intensity and of the RFI
      mask, and samples per block (the chain's ``nt_unpadded``, the dedisperser's chunk).
    - ``nt_postpadding`` (int) -- the chain's: the samples after each block that it sees.
    - ``prelude`` (bool).
    - ``nthreads`` (int), ``verbose`` (bool).
    - ``cuda_device_id`` (int) -- the GPU the run uses: the one the chain was built on.
    """

    def __init__(self, dd_config, rfi_chain, *, prelude=True, prescale=REALTIME_PRESCALE, nfreq_bins=NFREQ_BINS,
                 save_rfimask=True, nthreads=4, cuda_device_id=None, verbose=False):
        """
        Parameters
        ----------
        dd_config : DedispersionConfig
            For :class:`ChimeDedisperser`, e.g. ``configs/chimefrb/dedisperser_nosb.yml``. It
            must have one frequency zone and no early triggers (:class:`ChimeTreeAdapter`), as
            the CHIME configs do.
        rfi_chain : GpuTransform
            The RFI chain, newly constructed, e.g. a :class:`Pipeline` read from ``configs/chimefrb/rfi_21_03_07.yml``,
            with ``nbeams = 1``, the config's channels, ``nt_unpadded`` equal to the config's
            ``time_samples_per_chunk`` (one block), ``nt_postpadding`` at most that and a
            multiple of the files' length (see POSTPADDING in the class docstring), and the data
            files' coarse channels as ``nfreq_rfi``. It must contain an :class:`RfiMaskExtractor`,
            and end in a mask filler (:meth:`run` raises an exception if not): see the class docstring.
            Its ``prelude_timescale`` sets the prelude's length, and with ``prelude=True`` must be
            0 or at least half a block. The run uses the GPU the chain was built on (its
            ``cuda_device_id``): a transform keeps its GPU memory there.
        prelude : bool, optional
            Whether the front end is fed the time-reversed prelude before the data. See the
            class docstring.
        prescale : float, optional
            As in :class:`ChimePreDedisperser`. The default is the L1 server's.
        nfreq_bins : int, optional
            Frequency bins of the variance record (``record.npy``), which the running
            estimator reads.
        save_rfimask : bool, optional
            Whether to save the RFI chain's mask of every data file (``rfimask.npy``, read by
            :meth:`ChimeRunReader.rfimask`): about 100 MB for a 13-minute beam.
        nthreads : int, optional
            File-reading threads.
        cuda_device_id : int or None, optional
            None means the chain's device; any other value must equal it.
        verbose : bool, optional
            Print progress.

        Raises
        ------
        TypeError
            If ``rfi_chain`` is not a :class:`GpuTransform`.
        ValueError
            If the chain has the wrong geometry (above), elements with different
            seeds (from ``rfi_chain.seed``), or a positive ``prelude_timescale`` shorter than half
            a block (with ``prelude``), or the config's ``time_sample_ms`` is not positive, or
            ``cuda_device_id`` is not None and not the chain's device.
        """
        from . import GpuTransform

        if not isinstance(rfi_chain, GpuTransform):
            raise TypeError(f'ChimeOfflineDedisperser: expected rfi_chain to be a GpuTransform, got {type(rfi_chain).__name__}')

        # Rejects early triggers and several zones here, rather than in run(), which builds the
        # BonsaiSnrmapWeights.
        from .ChimeTreeAdapter import ChimeTreeAdapter
        ChimeTreeAdapter(dd_config)

        nfreq = int(dd_config.get_total_nfreq())
        ntime = int(dd_config.time_samples_per_chunk)
        if (rfi_chain.nbeams, rfi_chain.nfreq, rfi_chain.nt_unpadded) != (1, nfreq, ntime):
            raise ValueError(f'ChimeOfflineDedisperser: the chain has (nbeams, nfreq, nt_unpadded) ='
                             f' ({rfi_chain.nbeams}, {rfi_chain.nfreq}, {rfi_chain.nt_unpadded}), and the'
                             f' dedisperser needs (1, {nfreq}, {ntime})')
        if rfi_chain.nt_postpadding > ntime:
            raise ValueError(f'ChimeOfflineDedisperser: the chain has nt_postpadding={rfi_chain.nt_postpadding},'
                             f' more than one block ({ntime}), which ChimePreDedisperser does not support')

        # The config's sample time, in seconds (it is also the one that run() checks against the
        # files, through SnrMapWriter).
        dt_sample = float(dd_config.time_sample_ms) * 1e-3
        if not (dt_sample > 0) or not np.isfinite(dt_sample):
            raise ValueError(f'ChimeOfflineDedisperser: expected the config\'s time_sample_ms > 0, got'
                             f' {dd_config.time_sample_ms}')
        prelude_timescale = float(rfi_chain.prelude_timescale)
        if prelude and (prelude_timescale > 0) and (2 * prelude_timescale < ntime * dt_sample):
            raise ValueError(f'ChimeOfflineDedisperser: the chain\'s prelude_timescale ({prelude_timescale} s)'
                             f' is shorter than half a block ({ntime * dt_sample / 2} s), so the'
                             f' prelude would have no block')

        self.config = dd_config
        self.rfi_chain = rfi_chain
        self.seed = rfi_chain.seed
        self.prelude = bool(prelude)
        self.prescale = float(prescale)
        self.dt_sample = dt_sample
        self.prelude_timescale = prelude_timescale
        self.nfreq_bins = int(nfreq_bins)
        self.save_rfimask = bool(save_rfimask)
        self.nfreq = nfreq
        self.nfreq_rfi = int(rfi_chain.nfreq_rfi)
        self.ntime = ntime
        self.nt_postpadding = int(rfi_chain.nt_postpadding)
        self.nthreads = int(nthreads)
        self.cuda_device_id = rfi_chain.cuda_device_id if (cuda_device_id is None) else int(cuda_device_id)
        if self.cuda_device_id != rfi_chain.cuda_device_id:
            raise ValueError(f'ChimeOfflineDedisperser: cuda_device_id={self.cuda_device_id}, but the chain was'
                             f' built on device {rfi_chain.cuda_device_id}, where its GPU memory is')
        self.verbose = bool(verbose)
        self._was_run = False

    def prelude_blocks(self, nblocks):
        """The number of prelude blocks for data of 'nblocks' blocks: ``min(T, 2 tau)`` in whole
        blocks, tau the chain's ``prelude_timescale`` (0 if tau is 0). Raises ValueError if the
        data are shorter than tau. (Whether :meth:`run` has a prelude at all is the
        ``prelude`` attribute.)"""
        tau = self.prelude_timescale
        if tau == 0:
            return 0
        t_block = self.ntime * self.dt_sample
        if nblocks * t_block < tau:
            raise ValueError(f'ChimeOfflineDedisperser: the data are {nblocks} blocks ({nblocks * t_block:.1f} s),'
                             f' shorter than the chain\'s prelude timescale ({tau:g} s), so the mask'
                             f' filler\'s weights could not settle')
        # The small margin keeps an exact multiple of a block from rounding down.
        return min(int(nblocks), int(np.floor(2 * tau / t_block * (1 + 1e-12))))

    def run(self, files, rundir):
        """Run the prelude (if any), then the search, on one beam's files, and write the run
        directory.

        Parameters
        ----------
        files : FileSelection or list of str
            The files, consecutive and in time order, from one beam: a :class:`FileSelection`
            from :func:`select_files` (whose dropped files and report go in the manifest), or
            a list of paths. Blocks start at the first file, so the first file must be aligned
            (``ichunk % files_per_block == 0``, which ChimePreDedisperser checks, and its
            ``fpga_begin`` a multiple of a block's FPGA counts, which this checks), and the
            count must be a whole number of blocks: two at least with postpadding, since the last
            one is not processed then.
        rundir : str
            The run directory to write. It must not exist, or be empty.

        Returns
        -------
        dict
            The run's manifest (also written as ``manifest.json``).

        Raises
        ------
        RuntimeError
            If run() was called before (see the class docstring), or if the chain has no mask filler: then
            nothing creates the global ``V``, which BonsaiSnrmapWeights reads.
        ValueError
            If the files break the rules above, or if the chain has no RfiMaskExtractor.
        """
        import cupy as cp
        from . import AssembledChunk
        from .acquisition import FileSelection

        if self._was_run:
            raise RuntimeError('ChimeOfflineDedisperser.run(): called twice. The chain has state from the first run'
                               ' (or from a run that failed): make a new chain and a new ChimeOfflineDedisperser')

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
        if self.nt_postpadding % first.nt:
            raise ValueError(f'ChimeOfflineDedisperser.run(): the chain\'s nt_postpadding ({self.nt_postpadding}) is'
                             f' not a whole number of files of {first.nt}')
        nblocks = len(paths) // cpb
        # The blocks processed (searched): all but the last if there is postpadding, since the
        # last block's postpadding would be the data after the last file.
        nproc = nblocks - (1 if (self.nt_postpadding > 0) else 0)
        if nproc < 1:
            raise ValueError(f'ChimeOfflineDedisperser.run(): {len(paths)} files are {nblocks} block(s); with'
                             f' nt_postpadding={self.nt_postpadding}, the last block is not processed, so at'
                             f' least 2 are needed')
        # The prelude's length is computed from the selected blocks, not the processed ones, so
        # that runs of the same files with and without postpadding have the same prelude.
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
        # snrmap.asdf numbers the run's chunks on the absolute grid of chunks since FPGA count 0
        # (its ichunk_first), so the first block must start on that grid.
        fpc = int(first.fpga_counts_per_sample)
        if b0 % (fpc * self.ntime):
            raise ValueError(f'ChimeOfflineDedisperser.run(): the data start at fpga_begin={b0}, which is not a'
                             f' multiple of {fpc * self.ntime} FPGA counts (one block): the data do not start'
                             f' on a chunk boundary of the FPGA count grid')

        rundir = os.path.abspath(rundir)
        if os.path.exists(rundir) and os.listdir(rundir):
            raise ValueError(f'ChimeOfflineDedisperser.run(): {rundir} exists and is not empty')
        self._was_run = True

        with cp.cuda.Device(self.cuda_device_id):
            # One stream for everything: ChimePreDedisperser, ChimeDedisperser and every copy
            # run on it, since each is made or called inside this block.
            with cp.cuda.Stream(non_blocking=True):
                try:
                    m = self._run(paths, rundir, cpb, nblocks, nproc, nprelude, b0, span, first)
                finally:
                    cp.get_default_memory_pool().free_all_blocks()

        tr = m['time_reference']
        m['inputs'] = {
            'acqdir': os.path.dirname(paths[0]),
            'nfiles': len(paths),
            'first_file': os.path.basename(paths[0]),
            'last_file': os.path.basename(paths[-1]),
            'files_dropped': (selection.dropped if (selection is not None) else None),
            'files_without_postpadding': [os.path.basename(p) for p in paths[nproc * cpb:]],
            'check_acq_report': (selection.report if (selection is not None) else None),
            'dd_config_yaml': self.config.to_yaml_string(),
            'rfi_chain': self.rfi_chain.to_yaml_dict(),
            'prescale': self.prescale,
            'seed': self.seed,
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

        # The processed data files only (see POSTPADDING in the class docstring).
        with open(os.path.join(rundir, 'files.txt'), 'w') as f:
            f.write(''.join(p + '\n' for p in paths[:nproc * cpb]))
        with open(os.path.join(rundir, 'manifest.json'), 'w') as f:
            json.dump(m, f, indent=2)
            f.write('\n')
        return m

    def _run(self, paths, rundir, cpb, nblocks, nproc, nprelude, b0, span, first):
        """The GPU part of run(), on the current device and stream. Returns the manifest so far.

        The front end sees ONE stream of chunks: the prelude's, then the data's. Each
        put_chunk() that launches a block is followed by that block's handling, in the stream's
        order: block g < nprelude is a prelude block (its masks are compared with the saved
        ones), and block g >= nprelude is data block k = g - nprelude (dedispersed and
        written). With postpadding, a block is launched by the first chunks of the next one, so
        the last prelude block is handled during the data's first chunks, and the last data
        block is never launched (cpd.finish() drops it): nproc data blocks are handled."""
        import cupy as cp
        from . import AssembledChunkReader, BonsaiSnrmapWeights, ChimePreDedisperser, Pipeline, PipelineContext
        from .ChimeDedisperser import ChimeDedisperser

        nfreq = self.nfreq
        n = nprelude * cpb
        fpc = int(first.fpga_counts_per_sample)
        (free0, total) = cp.cuda.runtime.memGetInfo()

        # The chain: the RFI chain, then the weights for the dedisperser. The weights are computed from the
        # variance of the previous block's output, which is not known in the chain: the globals
        # 'output_variance_{i}' are created here, and written after each block (see put() below).
        t0 = time.time()
        weights = BonsaiSnrmapWeights(1, nfreq, self.nfreq_rfi, self.ntime, self.nt_postpadding, self.config,
                                      nfreq_bins=self.nfreq_bins)
        t_weights = time.time() - t0
        chain = Pipeline([self.rfi_chain, weights])
        ctx = PipelineContext(chain)

        cd = ChimeDedisperser(self.config)
        cd.allocate()
        nt_ds = [int(tree.nt_ds) for tree in cd.trees]
        for (i, acc) in enumerate(cd.acc):
            ctx.create_global(f'output_variance_{i}', acc.shape, 'float64')
        ctx.allocate()

        cpd = ChimePreDedisperser(chain, self.prescale, ctx=ctx, cuda_device_id=self.cuda_device_id)
        (gV, gW) = (ctx.get_global('V'), ctx.get_global('W'))       # (1, nfreq, nt_padded/32)
        s_last = self.ntime // 32 - 1                               # the last segment of the unpadded part

        # Not before the chain is known to be usable: a refused chain leaves no empty directory.
        os.makedirs(rundir, exist_ok=True)
        mask_out = None      # cpd.get_rfimask()'s 'out' arrays, made after the first chunk

        def take_masks(saved):
            nonlocal mask_out
            if mask_out is None:
                mask_out = [np.empty((cpd.nfreq_rfi, cpd.nt // 8), dtype=np.uint8) for _ in range(cpb)]
            new = [cpd.get_rfimask(out=mask_out[j]) for j in range(cpb)]
            return _count_mask_differences(new, saved)

        saved = []               # the saved masks of the chunks put whose block is not handled yet, in order
        nhandled = 0             # blocks handled so far, prelude first
        prelude_mask_diff = []
        data_mask_diff = []
        rfimask = None           # rfimask.npy, made after the first data block (the masks' shape is known then)

        def put(chunk, saved_mask, prelude):
            """put_chunk(), then the handling of the block it launched, if any (see above). The
            data blocks need 'writer' and the rest, which exist before the first data chunk."""
            nonlocal nhandled, rfimask

            saved.append(saved_mask)
            if not cpd.put_chunk(chunk, prelude=prelude):
                return
            (g, block_saved) = (nhandled, saved[:cpb])
            del saved[:cpb]
            nhandled += 1

            if g < nprelude:
                prelude_mask_diff.append(take_masks(block_saved))
                if self.verbose and ((g + 1) % 50 == 0):
                    atomic_print(f'    prelude: {g+1} / {nprelude} blocks, {time.time() - t_start:.1f} s')
                return

            k = g - nprelude
            if cpd.block_t0 != b0 // fpc + k * self.ntime:
                raise RuntimeError(f'ChimeOfflineDedisperser: block {k} has block_t0={cpd.block_t0},'
                                   f' expected {b0 // fpc + k * self.ntime}')
            for i in range(cd.ntrees):
                cd.set_weights(i, ctx.get_global(f'snrmap_weights_{i}'))
            cd.process_chunk(cpd.x)
            for i in range(cd.ntrees):
                # The mean over the block's tree samples. The next launch reads it.
                cp.divide(cd.acc[i], nt_ds[i], out=ctx.get_global(f'output_variance_{i}'))

            (V, W) = cp.stack([gV[0, :, s_last], gW[0, :, s_last]]).get()
            data_filler[k] = (W, V)
            record[k] = weights.record
            writer.write_chunk(k, cd, ctx)
            if k > 0:
                writer.write_estimator(k - 1, weights)      # the launch for block k has finished block k-1
            data_mask_diff.append(take_masks(block_saved))
            if self.save_rfimask:
                if rfimask is None:
                    from numpy.lib.format import open_memmap
                    rfimask = open_memmap(os.path.join(rundir, 'rfimask.npy'), mode='w+', dtype=np.uint8,
                                          shape=(nproc * cpb,) + mask_out[0].shape)
                rfimask[k*cpb:(k+1)*cpb] = mask_out       # take_masks() just filled mask_out
            if self.verbose and ((k + 1) % 50 == 0):
                atomic_print(f'    data: {k+1} / {nproc} blocks, {time.time() - t_start:.1f} s')

        # The prelude: files n-1, ..., 0, each reversed, the i-th starting at b0 - (n-i)*span.
        # After each block, the masks are compared with the files' saved masks, reversed with
        # them.
        t0 = t_start = time.time()
        if nprelude > 0:
            with AssembledChunkReader(paths[:n][::-1], self.nthreads) as reader:
                for (i, chunk) in enumerate(reader):
                    rc = chunk.time_reversed(b0 - (n - i) * span)
                    del chunk
                    put(rc, rc.rfi_mask, True)
        t_prelude = time.time() - t0

        # The data, forwards: the front end, the dedisperser, and the writer, block by block.
        t0 = t_start = time.time()
        # The run's chunk 0 is absolute chunk b0 / (fpc * ntime) (run() checks that b0 is a
        # multiple), and the dedisperser starts there: the prelude is never dedispersed.
        writer = ChimeRunWriter(rundir, cd, nproc, weights, beam_id=int(first.beam_id),
                                ichunk_first=b0 // (fpc * self.ntime), seq_per_frb_time_sample=fpc,
                                dt_ns_per_seq=NANOSECONDS_PER_FPGA_COUNT, unix_ns_at_seq_0=int(first.frame0_nano),
                                input_path=os.path.dirname(paths[0]))
        data_filler = np.zeros((nproc, 2, nfreq), dtype=np.float32)        # W, V
        record = np.zeros((nproc, self.nfreq_bins))
        # On any exception (KeyboardInterrupt included), snrmap.asdf.tmp is deleted, so that no
        # unfinished snrmap file is left in the run directory.
        try:
            with AssembledChunkReader(paths, self.nthreads) as reader:
                for chunk in reader:
                    put(chunk, chunk.rfi_mask, False)
                    del chunk
            cpd.finish()
            if (nhandled, cpd.nchunks_dropped) != (nprelude + nproc, (nblocks - nproc) * cpb):
                raise RuntimeError(f'ChimeOfflineDedisperser: {nhandled} blocks handled and {cpd.nchunks_dropped}'
                                   f' chunks dropped, expected {nprelude + nproc} and {(nblocks - nproc) * cpb}')
            # No launch follows the last block, to finish it.
            weights.finish_block(ctx)
            writer.write_estimator(nproc - 1, weights)
        except BaseException:
            writer.abort()
            raise
        nbytes = writer.close()
        if rfimask is not None:
            rfimask.flush()
            nbytes += os.path.getsize(rfimask.filename)
            del rfimask
        t_data = time.time() - t0
        (free1, _) = cp.cuda.runtime.memGetInfo()

        for (name, a) in [('filler.npy', data_filler), ('record.npy', record)]:
            np.save(os.path.join(rundir, name), a)
            nbytes += os.path.getsize(os.path.join(rundir, name))

        trees = []
        for (itree, tree) in enumerate(cd.trees):
            trees.append({'ndm_out': int(tree.ndm_out), 'nt_out': int(tree.nt_out),
                          'ndm_wt': int(tree.ndm_wt), 'nt_wt': int(tree.nt_wt),
                          'nprofiles': int(tree.nprofiles), 'nsubbands': int(tree.frequency_subbands.N),
                          'nt_ds': int(tree.nt_ds), 'dm_min': float(tree.dm_min), 'dm_max': float(tree.dm_max)})

        return {
            'kind': 'ChimeOfflineDedisperser',
            'format_version': ChimeRunWriter.FORMAT_VERSION,
            'nchunks': nproc,
            'nt_chunk': self.ntime,
            'nt_postpadding': self.nt_postpadding,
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
            'prelude': ({'nblocks': nprelude, 'nfiles': n, 'fpga_begin': b0 - n * span,
                         'mask_mismatch_samples': prelude_mask_diff,
                         'wall_time': t_prelude, 'seconds_per_block': t_prelude / nprelude}
                        if (nprelude > 0) else None),
            'data': {'mask_mismatch_samples': data_mask_diff,
                     'wall_time': t_data, 'seconds_per_block': t_data / nproc},
            'estimator': {'nfreq_bins': weights.nfreq_bins, 'nbins': weights.nbins, 'nclip': weights.adapter.nclip,
                          'nt_min': weights.estimators[0].nt_min, 'nt_max': weights.estimators[0].nt_max,
                          'stability_threshold': weights.estimators[0].stability_threshold,
                          'setup_time': t_weights},
            'gpu_memory_gb': (free0 - free1) / 1.0e9,
            'disk_bytes': nbytes,
        }

