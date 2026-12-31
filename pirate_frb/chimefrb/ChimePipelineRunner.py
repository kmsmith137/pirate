"""ChimePipelineRunner: runs a chain of chimefrb transforms on a stream of MsgpackFiles.

Files go in (e.g. from a MsgpackReader), are decoded on the GPU (ChimeDequantizationKernel), and are
assembled into chunks, on which the chain is launched. The results are in the chain's global arrays. The class
knows nothing about what the chain computes. See the class docstring.

ChimeOfflineDedisperser uses it to search saved data, and 'pirate_frb cfrb reproduce_rfimask' to compare the
RFI mask of a chain with the masks that the telescope saved. The test is test_chime_pipeline_runner.py.
"""

import threading

import numpy as np

from .cpp_transforms import PipelineTransform, PipelineContext
from .ChimeDequantizationKernel import ChimeDequantizationKernel
from .RfiMaskExtractor import RfiMaskExtractor


class ChimePipelineRunner:
    """Runs a chain of transforms on one beam's stream of :class:`MsgpackFile` objects. Usage::

        pipe = ChimePipelineRunner(chain, plan, 1.0e-4)    # constructs and allocates the chain's context, pipe.ctx
        for file in files:                                 # in time order
            if pipe.put_file(file):                        # True: a chunk was launched
                snr = pipe.ctx.get_global('coarse_snr_0')
                ...                                        # read the chunk's results, on the same CUDA stream
        pipe.finish()

    The chain can be anything from RFI removal alone to a whole search. The class only knows its geometry (see
    :class:`PipelineTransform`), and that it may contain an :class:`RfiMaskExtractor`.

    **Chunks.** The files are decoded into GPU arrays of intensity and RFI mask, which hold one chunk and its postpadding.
    Chunk k is the ``files_per_chunk = nt_unpadded // nt_per_file`` files starting at file ``k * files_per_chunk``, and its
    postpadding is the ``files_postpadding = nt_postpadding // nt_per_file`` files after them (which the
    chain sees as context), where ``nt_per_file`` is the number of samples in a file. So the arrays of consecutive chunks
    overlap by the postpadding, and a chunk is launched once its last postpadding file has arrived. With postpadding, a
    stream's last chunk is never launched: :meth:`finish` drops it, and any partial chunk, and :attr:`nfiles_dropped` says
    how many files that were.

    Files must arrive without gaps, and have the same parameters. The first file of every chunk must start at a whole
    sample (``fpga_begin`` a multiple of ``fpga_counts_per_sample``, as in every CHIME file). By default, it must also be
    aligned the way the CHIME L1 server aligned its 4096-sample chunks: ``ifile % files_per_chunk == 0``, with
    ``ifile = fpga_begin // (fpga_counts_per_sample * nt_per_file)``. All of this is checked.

    The RFI mask has one channel per coarse channel of the files (``nfreq_coarse``), which must be the chain's
    ``nfreq_coarse``. A coarse channel is masked at a time sample if any of its fine channels is missing there
    (:class:`ChimeDequantizationKernel`).

    **The context.** A chain belongs to one :class:`PipelineContext`, which this class constructs, and keeps state from
    chunk to chunk. So a second stream of files (another beam, or data after a gap) needs a new chain and a new
    ChimePipelineRunner. Before each launch, the class sets ``ctx.beam_ids``, ``ctx.t0``, ``ctx.is_prelude`` and
    ``ctx.ichunk``.

    **Prelude.** A stream can start with chunks that are only there to let slow transforms settle (see ``is_prelude`` in
    :class:`PipelineContext`). Their files are put with ``put_file(file, prelude=True)``.

    **RFI masks.** If the chain has an RfiMaskExtractor with the default ``array_name`` (``has_rfimask``), its mask
    can be taken with :meth:`get_rfimask`, one file at a time, in the format of the masks in CHIME's data files. Then
    ALL masks of a chunk must be taken: the ``put_file()`` call that would launch the next chunk waits until they are.
    There are two ways to do this:

    - On the same thread, as soon as ``put_file()`` has returned True::

          if pipe.put_file(file):
              masks = [pipe.get_rfimask() for _ in range(pipe.files_per_chunk)]

      Any later is too late: the ``put_file()`` that launches the next chunk would wait forever.
    - On a second thread, which calls ``get_rfimask()`` until it returns None. This is the only method (besides
      :meth:`stop`) that a second thread may call, and ``ctx`` is for the first thread only.

    Without an extractor, there is nothing to take, and ``put_file()`` doesn't wait.

    **CUDA streams.** Everything is queued on ``stream``: the constructor's argument, or by default the cupy stream
    that is current when the class is built. The results of a chunk (``intensity``, ``rfi_mask``, and the chain's globals) are valid
    on that stream, after the ``put_file()`` call that launched it, and until the next call of ``put_file()``. So the
    simple way to be correct is to construct the class, and to run everything that reads its arrays, inside one
    ``with stream:`` (or no ``with`` at all, i.e. on the default stream). The class's next writes are then queued behind
    that work. Work on any other stream is not ordered with respect to the class's. (cupy's current stream is per
    thread.) In detail, ``intensity`` and ``rfi_mask`` are overwritten by the next ``put_file()`` call, which starts to
    assemble the next chunk in the same arrays, and the globals by the call that launches the next chunk.

    **Errors** latch: after an exception in :meth:`put_file` or :meth:`get_rfimask`, every later call reports the same
    error. :meth:`stop` wakes a thread that is blocked in either. Used as a context manager, the class calls ``stop()`` at the
    end.

    **Memory.** On the GPU: one (1, nfreq, nt_padded) array of intensity and its RFI mask, the chain's context, and the raw
    arrays of one file and of the postpadding's files (about 17 MB each for CHIME). In pinned host memory: one chunk's
    extracted RFI mask. The caller may drop a file as soon as ``put_file()`` returns. Files in pinned
    memory make the copies to the GPU faster: ``MsgpackReader(paths, allocator=SlabAllocator('af_rhost'))``.

    Attributes (read-only):

    - ``chain`` -- the constructor's argument, and ``ctx`` -- its PipelineContext.
    - ``nbeams`` (always 1), ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``,
      ``nt_padded`` -- the geometry of a chunk and its postpadding, from the chain.
    - ``prescale`` (float) -- multiplies every intensity at decode time; the L1 server used
      1e-4 (its ``intensity_prescale``).
    - ``stream`` (``cupy.cuda.Stream``) -- where everything runs.
    - ``cuda_device_id`` (int) -- the GPU, which is the chain's.
    - ``has_rfimask`` (bool) -- whether the chain has an RfiMaskExtractor with the default ``array_name``.
    - ``intensity`` -- (1, nfreq, nt_padded) float32 cupy array, and ``rfi_mask`` -- (1,
      nfreq_coarse, nt_padded//32) uint32 cupy array: the current chunk (the last one launched) and its postpadding, as the
      chain has left them.
    - ``beam_id`` (int) -- the beam id of every file; None until the first file.
    - ``chunk_t0`` (int) -- the absolute index of the current chunk's first sample,
      ``fpga_begin / fpga_counts_per_sample`` of its first file. None until the first chunk is launched.
    - ``nt_per_file``, ``files_per_chunk``, ``files_postpadding`` -- samples per file, files per chunk and files of
      postpadding; None until the first file, which fixes them (and the parameters every later file must match).
    - ``nfiles_put``, ``nfiles_got`` (the files whose mask was taken with :meth:`get_rfimask`), ``nchunks_launched``,
      ``is_stopped``.
    - ``nfiles_dropped`` -- the files put that are not in any launched chunk (but maybe in the postpadding of one): 0 until
      :meth:`finish` is called.
    """

    def __init__(self, chain, plan, prescale, *, stream=None, check_alignment=True, cuda_device_id=None):
        """Create a ChimePipelineRunner.

        Parameters
        ----------
        chain : PipelineTransform
            Newly constructed: a :class:`Pipeline` (or any transform), for one beam. Its
            ``nt_unpadded`` is the chunk length and its ``nt_postpadding`` the postpadding, both
            multiples of the length of a file (checked at the first file), with ``nt_postpadding <=
            nt_unpadded``.
        plan : DedispersionPlan
            Initializes the chain, see :class:`PipelineContext`. For one beam. The channels in its config must be the
            files', ``nfreq`` and ``nfreq_coarse``.
        prescale : float
            Multiplies every intensity at decode time (:class:`ChimeDequantizationKernel`'s
            ``scale``), the way the CHIME L1 server's ``intensity_prescale`` did. No default:
            pass 1e-4 to reproduce the real-time masks, 1 to see whether they reproduce
            without it.
        stream : cupy.cuda.Stream or None, optional
            Where all of the class's GPU work is queued (see the class docstring),
            on the device ``cuda_device_id``. None means the stream that is current on that
            device when the class is built (the default stream, outside any ``with``).
        check_alignment : bool, optional
            Require the first file of every chunk to have ``ifile % files_per_chunk == 0``
            (see the class docstring). On by default; turn off for data that was not
            produced by an L1 server with a matching ``nt_align``.
        cuda_device_id : int or None, optional
            The GPU that the class runs on. The chain is initialized there. None means the current one.

        Raises
        ------
        ValueError
            If there is more than one beam, or ``nt_postpadding > nt_unpadded``, or ``prescale``
            is not a positive number, or the stream is on another device.
        RuntimeError
            If the chain can't be initialized (see :meth:`PipelineTransform.initialize`), e.g. because it was used before.
        """
        import cupy as cp

        if not isinstance(chain, PipelineTransform):
            raise TypeError(f'ChimePipelineRunner: expected a transform (a PipelineTransform subclass),'
                            f' got {type(chain).__name__}')
        if plan.config.beams_per_batch != 1:
            raise ValueError(f'ChimePipelineRunner: expected a dedispersion plan for one beam (this version'
                             f' drives one beam), got {plan.config.beams_per_batch}')
        # A longer postpadding would have three chunks or more in assembly at once, which the
        # single padded array (see put_file()) does not support.
        if chain.nt_postpadding > chain.nt_unpadded:
            raise ValueError(f'ChimePipelineRunner: expected a chain with nt_postpadding <= nt_unpadded, got'
                             f' nt_unpadded={chain.nt_unpadded}, nt_postpadding={chain.nt_postpadding}')

        prescale = float(prescale)
        if not (prescale > 0.0) or not np.isfinite(prescale):
            raise ValueError(f'ChimePipelineRunner: expected a positive finite prescale, got {prescale!r}')

        self.cuda_device_id = int(cp.cuda.Device().id) if (cuda_device_id is None) else int(cuda_device_id)
        with cp.cuda.Device(self.cuda_device_id):
            self.ctx = PipelineContext(chain, plan)       # initializes the chain, so its geometry is known below

        self.chain = chain
        self.nbeams = 1
        self.nfreq = chain.nfreq
        self.nfreq_coarse = chain.nfreq_coarse
        self.nt_unpadded = chain.nt_unpadded
        self.nt_postpadding = chain.nt_postpadding
        self.nt_padded = chain.nt_padded
        self.prescale = prescale
        self.check_alignment = bool(check_alignment)

        # Fixed by the first file (see _initialize()).
        self.nt_per_file = None
        self.files_per_chunk = None
        self.files_postpadding = None
        self._first = None             # the parameters every later file must match
        self._next_fpga_begin = None   # where the next file must start
        self._dqk = None
        self._g_scales = self._g_offsets = self._g_data = None
        self.beam_id = None

        # Producer side only. The absolute time of each chunk's first sample, and whether it is a prelude
        # chunk, recorded at its first file and taken when the chunk is launched: with postpadding, the
        # next chunk's first file has been put by then, so two chunks are in assembly at once.
        self._t0_by_chunk = {}
        self._prelude_by_chunk = {}
        # Also producer side only: the prelude flag of the last file put, the data chunks (not prelude)
        # launched so far, and whether the previous put_file() launched a chunk whose postpadding must be
        # decoded again.
        self._last_prelude = True
        self._ndata_chunks = 0
        self._redecode = False

        # Published when a chunk is launched (under the condition, so a consumer woken by the
        # launch sees it).
        self.chunk_t0 = None

        # The producer/consumer handshake. Everything below the condition is protected by it.
        # Waiters and predicates:
        #   put_file(), before launching chunk k:  no extractor, or _chunks_consumed >= k, or stopped
        #   get_rfimask(), for file i:  chunks launched * files_per_chunk > i, or (finished and
        #     no chunk holding file i will be launched), or stopped
        # Signaled with notify_all on every change, since the two predicates differ.
        self._cond = threading.Condition()
        self._nput = 0
        self._ngot = 0
        self._chunks_launched = 0
        self._chunks_consumed = 0
        self._ndropped = 0
        self._finished = False
        self._stopped = False
        self._error = None

        # cupy imports cupyx lazily: the module is loaded at its first attribute access. Done
        # for the first time in get_rfimask(), on a consumer thread, while the producer
        # thread's chain runs cupy code, that load can deadlock with the producer on python's
        # import locks (seen in the unit test). So it is done here, on the constructing thread.
        import cupyx
        self._empty_pinned = cupyx.empty_pinned

        with cp.cuda.Device(self.cuda_device_id):
            if stream is None:
                stream = cp.cuda.get_current_stream()
            elif not isinstance(stream, (cp.cuda.Stream, cp.cuda.ExternalStream)):
                raise TypeError(f'ChimePipelineRunner: expected stream to be a cupy stream or None,'
                                f' got {type(stream).__name__}')
            # The legacy default stream has device_id -1: it is every device's.
            if stream.device_id not in (-1, self.cuda_device_id):
                raise ValueError(f'ChimePipelineRunner: the stream is on device {stream.device_id},'
                                 f' and cuda_device_id is {self.cuda_device_id}')
            self.stream = stream
            self.intensity = cp.empty((1, self.nfreq, self.nt_padded), dtype=cp.float32)
            self.rfi_mask = cp.empty((1, self.nfreq_coarse, self.nt_padded // 32), dtype=cp.uint32)
            self.ctx.allocate()

            # Only the producer thread uses the context after this. The global that an RfiMaskExtractor creates
            # stays at the same address, so the consumer can use one view of it for all chunks.
            self.has_rfimask = self.ctx.has_global(RfiMaskExtractor.DEFAULT_ARRAY_NAME)
            if self.has_rfimask:
                self._g_mask = self._get_extracted_mask()
                # The consumer's copy of the current chunk's mask (see get_rfimask()).
                self._h_mask = self._empty_pinned(self._g_mask.shape[1:], dtype=np.uint32)
            # Blocking-sync events sleep a waiting thread instead of spinning it.
            self._event = cp.cuda.Event(block=True, disable_timing=True)
            self._h2d_event = cp.cuda.Event(block=True, disable_timing=True)

    def _get_extracted_mask(self):
        """The global that the chain's RfiMaskExtractor has created, after checks."""
        name = RfiMaskExtractor.DEFAULT_ARRAY_NAME
        a = self.ctx.get_global(name)
        want = (1, self.nfreq_coarse, self.nt_unpadded // 32)
        if (a.shape != want) or (a.dtype != np.uint32):
            raise ValueError(f'ChimePipelineRunner: expected the global {name!r} to be a uint32 array of shape'
                             f' {want}, got {a.dtype} {a.shape}')
        return a

    # ---------------------------------------------------------------------------------
    #
    # File validation

    @staticmethod
    def _ifile(file):
        return file.fpga_begin // (file.fpga_counts_per_sample * file.nt)

    def _initialize(self, file):
        """Fix the length of a file and the numbers of files from the first file, and allocate what depends on them."""
        import cupy as cp

        who = 'ChimePipelineRunner'
        if file.nfreq != self.nfreq:
            raise ValueError(f'{who}: the file has {file.nfreq} channels, the chain {self.nfreq}')
        if file.nfreq_coarse != self.nfreq_coarse:
            raise ValueError(f'{who}: the file has {file.nfreq_coarse} coarse channels, but the chain\'s'
                             f' RFI mask has nfreq_coarse={self.nfreq_coarse}; the decode makes one mask channel'
                             f' per coarse channel. (In a dedispersion config file, the number of coarse channels is zone_nfreq_coarse)')
        for (name, n) in (('nt_unpadded', self.nt_unpadded), ('nt_postpadding', self.nt_postpadding)):
            if n % file.nt != 0:
                raise ValueError(f'{who}: the chain\'s {name} ({n}) is not a multiple of the length of a file'
                                 f' ({file.nt})')

        nt = file.nt
        fpch = self.nt_unpadded // nt
        p = self.nt_postpadding // nt

        # The kernel's constructor checks nt_per_packet == 16, that nt is a multiple of 32, and the
        # coarse geometry.
        self._dqk = ChimeDequantizationKernel(self.nfreq, nt, file.nfreq_coarse, file.nt_coarse)

        # The files' raw arrays on the GPU, in p+1 slots: slot q < p holds the q-th postpadding
        # file of the chunk in assembly, which is decoded again for the next chunk (see
        # put_file()); slot p holds any other file, for its one decode.
        with cp.cuda.Device(self.cuda_device_id):
            self._g_scales = cp.empty((p + 1, file.nfreq_coarse, file.nt_coarse), dtype=cp.float32)
            self._g_offsets = cp.empty((p + 1, file.nfreq_coarse, file.nt_coarse), dtype=cp.float32)
            self._g_data = cp.empty((p + 1, self.nfreq, nt), dtype=cp.uint8)

        self.nt_per_file = nt
        self.files_per_chunk = fpch
        self.files_postpadding = p
        self.beam_id = file.beam_id
        self._first = dict(beam_id=file.beam_id, nupfreq=file.nupfreq, nt_per_packet=file.nt_per_packet,
                           fpga_counts_per_sample=file.fpga_counts_per_sample, nt=file.nt,
                           nfreq_coarse=file.nfreq_coarse, binning=file.binning)

    def _validate(self, file, i, prelude):
        """Checks a file (the i-th of the stream) against the ones before it.

        The checks: the arrays are present, the parameters match the first file's, it starts where the
        previous one ended, and (at a chunk start) it starts at a whole sample and is aligned. The
        flag 'prelude' only changes at a chunk start, and only from True to False. At a chunk start,
        also records the chunk's absolute time and its flag."""

        who = 'ChimePipelineRunner.put_file()'
        if file.metadata_only:
            raise ValueError(f'{who}: {file.filename!r} was read with metadata_only=True and has no arrays')
        if file.binning != 1:
            raise ValueError(f'{who}: {file.filename!r} has binning={file.binning}; only'
                             f' undownsampled files (binning 1) can be run through the chain')

        if self._first is None:
            self._initialize(file)
        else:
            for (key, want) in self._first.items():
                got = getattr(file, key)
                if got != want:
                    raise ValueError(f'{who}: {file.filename!r} has {key}={got}, but the first file'
                                     f' had {key}={want}; every file must come from the same'
                                     f' beam with the same parameters')

        if (self._next_fpga_begin is not None) and (file.fpga_begin != self._next_fpga_begin):
            gap = (int(file.fpga_begin) - int(self._next_fpga_begin)) / float(file.fpga_counts_per_sample * file.nt)
            raise ValueError(f'{who}: {file.filename!r} starts at fpga_begin={file.fpga_begin}, but the'
                             f' previous file ended at {self._next_fpga_begin} (a gap of {gap:g}'
                             f' files); files must be consecutive')

        (k, j) = divmod(i, self.files_per_chunk)
        if (j != 0) and (prelude != self._last_prelude):
            raise ValueError(f'{who}: {file.filename!r} has prelude={prelude}, but the file before it, in the same'
                             f' chunk, had prelude={self._last_prelude}')
        if prelude and not self._last_prelude:
            raise ValueError(f'{who}: {file.filename!r} has prelude=True, but it follows data that are not prelude')
        self._last_prelude = prelude

        if self.check_alignment and (j == 0):
            ifile = self._ifile(file)
            if ifile % self.files_per_chunk != 0:
                raise ValueError(f'{who}: {file.filename!r} (ifile={ifile}) starts a chunk, but'
                                 f' ifile % files_per_chunk = {ifile % self.files_per_chunk} != 0:'
                                 f' the L1 server aligned its chunks to ifile % {self.files_per_chunk}'
                                 f' == 0, so the masks would not correspond. Start the stream at an'
                                 f' aligned file, or pass check_alignment=False')

        if j == 0:
            # The chain is launched with the chunk's absolute sample index t0, which must be
            # exact: a transform may depend on it (BonsaiMaskFiller's random numbers are a
            # function of it, and it checks that t0 is a multiple of 128 itself).
            fpc = file.fpga_counts_per_sample
            if file.fpga_begin % fpc != 0:
                raise ValueError(f'{who}: {file.filename!r} starts a chunk at fpga_begin={file.fpga_begin},'
                                 f' which is not a multiple of fpga_counts_per_sample={fpc}, so the'
                                 f' chunk has no absolute sample index t0 for the chain')
            self._t0_by_chunk[k] = int(file.fpga_begin // fpc)
            self._prelude_by_chunk[k] = prelude

    # ---------------------------------------------------------------------------------
    #
    # Stop / error handling. _raise_if_unusable() is called with the condition held.

    def _raise_if_unusable(self, where):
        if self._error is not None:
            raise RuntimeError(f'ChimePipelineRunner.{where}(): a previous call raised'
                               f' ({self._error!r}); the GPU state may be out of sync, so construct'
                               f' a fresh ChimePipelineRunner') from self._error
        if self._stopped:
            raise RuntimeError(f'ChimePipelineRunner.{where}(): called on a stopped instance')

    def stop(self, e=None):
        """Put the instance in the stopped state, and wake any blocked thread.

        A thread blocked in :meth:`put_file` or :meth:`get_rfimask` then raises. With ``e``, an
        exception, that is what later calls report; without, they report a plain stop."""
        with self._cond:
            if (e is not None) and (self._error is None):
                self._error = e
            self._stopped = True
            self._cond.notify_all()

    @property
    def is_stopped(self):
        with self._cond:
            return self._stopped

    @property
    def nfiles_put(self):
        with self._cond:
            return self._nput

    @property
    def nfiles_got(self):
        with self._cond:
            return self._ngot

    @property
    def nchunks_launched(self):
        with self._cond:
            return self._chunks_launched

    @property
    def nfiles_dropped(self):
        with self._cond:
            return self._ndropped

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    # ---------------------------------------------------------------------------------
    #
    # The two entry points

    def _decode(self, slot, pos):
        """Decode the raw arrays in 'slot' into file number 'pos' of the chunk and its postpadding.

        Writes the intensity and the mask, on the class's stream."""
        (t0, t1) = (pos * self.nt_per_file, (pos + 1) * self.nt_per_file)
        self._dqk.launch(self.intensity[0, :, t0:t1], self.rfi_mask[0, :, t0//32:t1//32],
                         self._g_scales[slot], self._g_offsets[slot], self._g_data[slot],
                         scale=self.prescale, stream=self.stream)

    def put_file(self, file, prelude=False):
        """Feed the next file (producer side).

        Copies the file's arrays to the GPU and decodes them into the chunk in assembly or its
        postpadding; the call that completes a chunk's postpadding (the chunk itself when there is
        none) also launches the chain -- if the chain has an extractor, after waiting until every mask of the
        previous chunk was taken. Returns once the file's arrays are no longer needed (the copies to the
        GPU are complete), so the caller may drop the file. Work queued on ``stream`` before
        is waited for too, since the copies are queued behind it.

        Parameters
        ----------
        file : MsgpackFile
            Fully read (not ``metadata_only``), with the same parameters as the first file,
            starting where the previous one ended.
        prelude : bool, optional
            Whether the chunk that holds the file (not as postpadding) is a prelude chunk (see the
            class docstring). It must be the same for all files of a chunk, and prelude chunks can only come
            first. (With postpadding, the last prelude chunk is launched by the first files after the prelude,
            and is still a prelude chunk.)

        Returns
        -------
        bool
            True if this call launched a chunk, whose results are now available: the globals in ``ctx``,
            ``intensity``, ``rfi_mask``, ``chunk_t0``, and the masks for :meth:`get_rfimask`. False otherwise.

        Raises
        ------
        ValueError
            If the file fails the checks in the class docstring, or ``prelude`` breaks the rules above.
        RuntimeError
            If the instance is stopped, or a previous call raised.
        """
        import cupy as cp

        prelude = bool(prelude)
        with self._cond:
            self._raise_if_unusable('put_file')
            if self._finished:
                raise RuntimeError('ChimePipelineRunner.put_file(): called after finish()')
            i = self._nput

        try:
            with cp.cuda.Device(self.cuda_device_id):
                # _validate() also initializes from the first file, which fixes files_per_chunk and files_postpadding.
                self._validate(file, i, prelude)
                (fpch, p) = (self.files_per_chunk, self.files_postpadding)
                s = self.stream

                # The chunk in assembly is the oldest one not yet launched, b: the files in its padded array
                # are fpch*b ... fpch*b + fpch + p - 1, the last p being its postpadding. This file goes
                # to position 'pos' of the array. Since p <= fpch, the file belongs to chunk b only, or
                # (pos >= fpch) to chunk b's postpadding and to chunk b+1.
                b = max(0, (i - p) // fpch)
                pos = i - fpch * b

                if self._redecode:
                    # The previous call launched chunk b-1, whose postpadding files are chunk
                    # b's first p files. The chain modified them in place, so they are decoded
                    # again, from their raw arrays, now rather than in that call: the caller can read
                    # chunk b-1's 'intensity' and 'rfi_mask' until this call.
                    for q in range(p):
                        self._decode(q, q)
                    self._redecode = False

                # A postpadding file's raw arrays stay in a slot of their own until the next
                # chunk is assembled. Every write below is queued on 's', behind the decodes
                # (and the chain) that read the slot before.
                slot = (pos - fpch) if (pos >= fpch) else p
                self._g_scales[slot].set(np.asarray(file.scales), stream=s)
                self._g_offsets[slot].set(np.asarray(file.offsets), stream=s)
                self._g_data[slot].set(np.asarray(file.data), stream=s)
                self._decode(slot, pos)
                self._h2d_event.record(s)

                launched = (pos == fpch + p - 1)
                if launched:
                    # The chain is about to overwrite the extractor's array: wait until the
                    # consumer has taken every mask of the previous chunk.
                    with self._cond:
                        while self.has_rfimask and (self._chunks_consumed < b):
                            self._raise_if_unusable('put_file')
                            self._cond.wait()
                    # Chunk b's own t0 and flag, taken BEFORE the launch: with postpadding, chunk b+1's first
                    # file has been put by now, and 'chunk_t0' still holds chunk b-1's.
                    t0 = self._t0_by_chunk.pop(b)
                    is_prelude = self._prelude_by_chunk.pop(b)
                    self.ctx.beam_ids = [self.beam_id]
                    self.ctx.t0 = t0
                    self.ctx.is_prelude = is_prelude
                    self.ctx.ichunk = -1 if is_prelude else self._ndata_chunks
                    self._ndata_chunks += (0 if is_prelude else 1)
                    self.chain.launch(self.intensity, self.rfi_mask, self.ctx, stream=s)
                    self._event.record(s)       # for get_rfimask(), which waits for the whole chain
                    self._redecode = (p > 0)
                    with self._cond:
                        self.chunk_t0 = t0
                        self._chunks_launched += 1
                        self._cond.notify_all()

                self._next_fpga_begin = file.fpga_end
                with self._cond:
                    self._nput += 1
                    self._cond.notify_all()

                # The event was recorded before the chain was launched, so this waits for the
                # copies only -- which on one stream includes the previous chunk's chain, the
                # "room in the GPU buffer" this class needs before overwriting the array.
                self._h2d_event.synchronize()
                return launched
        except BaseException as e:
            self.stop(e)
            raise

    def get_rfimask(self, out=None):
        """Take the next file's mask (consumer side).

        Blocks until the chain has run on the chunk containing the next file. For the first file of a
        chunk, the mask of the whole chunk is then copied from the GPU.

        Parameters
        ----------
        out : numpy.ndarray or None, optional
            A uint8, C-contiguous array of shape ``(nfreq_coarse, nt_per_file // 8)`` to write into;
            None allocates a pinned one (``cupyx.empty_pinned``).

        Returns
        -------
        numpy.ndarray or None
            The mask, bit-packed LSB-first with a SET bit meaning GOOD data (the layout of a
            data file's ``rfi_mask``): ``out``, or the new array. None once :meth:`finish` has
            been called and every mask of the launched chunks has been taken (the files it
            dropped have none).

        Raises
        ------
        RuntimeError
            If the chain has no extractor (see ``has_rfimask``), or the instance is stopped, or a previous call raised.
        """
        import cupy as cp

        if not self.has_rfimask:
            raise RuntimeError(f'ChimePipelineRunner.get_rfimask(): the chain has no RfiMaskExtractor with the default array_name'
                               f' ({RfiMaskExtractor.DEFAULT_ARRAY_NAME!r}), so there are no masks to take')

        with self._cond:
            self._raise_if_unusable('get_rfimask')
            i = self._ngot
            while True:
                self._raise_if_unusable('get_rfimask')
                fpch = self.files_per_chunk
                nready = self._chunks_launched * (fpch or 0)
                if nready > i:
                    break
                if self._finished:
                    return None
                self._cond.wait()
            (k, j) = divmod(i, fpch)

        try:
            shape = (self.nfreq_coarse, self.nt_per_file // 8)
            if out is None:
                out = self._empty_pinned(shape, dtype=np.uint8)
            elif (not isinstance(out, np.ndarray)) or (out.dtype != np.uint8) \
                    or (tuple(out.shape) != shape) or (not out.flags.c_contiguous):
                raise ValueError(f'ChimePipelineRunner.get_rfimask(): expected out to be a C-contiguous'
                                 f' uint8 numpy array of shape {shape}, got {type(out).__name__}'
                                 + (f' {out.dtype} {tuple(out.shape)}' if isinstance(out, np.ndarray) else ''))

            if j == 0:
                with cp.cuda.Device(self.cuda_device_id):
                    self._event.synchronize()          # the chain that wrote the extractor's array is done
                    self._g_mask[0].get(out=self._h_mask)       # one contiguous array, synchronous copy

            # A file's mask is a range of columns of the chunk's mask, seen as bytes.
            nb = self.nt_per_file // 8
            out[...] = self._h_mask.view(np.uint8)[:, j*nb:(j+1)*nb]

            with self._cond:
                self._ngot += 1
                if j == fpch - 1:
                    self._chunks_consumed += 1
                self._cond.notify_all()
            return out
        except BaseException as e:
            self.stop(e)
            raise

    def finish(self):
        """Declare the end of the stream (producer side).

        The files put that are not in a launched chunk -- the last chunk's, whose postpadding
        never came, and those of a partial chunk -- are dropped, and counted in
        :attr:`nfiles_dropped`. :meth:`get_rfimask` returns None once every mask of the launched
        chunks has been taken."""
        with self._cond:
            self._raise_if_unusable('finish')
            self._ndropped = self._nput - self._chunks_launched * (self.files_per_chunk or 0)
            self._finished = True
            self._cond.notify_all()

    def __repr__(self):
        return (f'ChimePipelineRunner(nfreq={self.nfreq}, nt_unpadded={self.nt_unpadded},'
                f' nt_postpadding={self.nt_postpadding}, nt_per_file={self.nt_per_file}, prescale={self.prescale:g},'
                f' put={self.nfiles_put}, got={self.nfiles_got})')
