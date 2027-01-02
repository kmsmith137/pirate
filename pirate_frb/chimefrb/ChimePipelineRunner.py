"""ChimePipelineRunner: runs a chain of transforms on a stream of MsgpackFiles.

Files go in (e.g. from a MsgpackReader), are decoded on the GPU (ChimeDequantizationKernel), and are
assembled into chunks, on which the chain is launched. The results are in the chain's global arrays. The class
knows nothing about what the chain computes. See the class docstring.

ChimeOfflineDedisperser uses it to search saved data, and 'pirate_frb cfrb reproduce_rfimask' to compare the
RFI mask of a chain with the masks that the telescope saved. The test is test_chime_pipeline_runner.py.
"""

import numpy as np

from ..core import BumpAllocator, CudaStreamPool
from ..pipeline import PipelineTransform, PipelineContext
from .ChimeDequantizationKernel import ChimeDequantizationKernel


def get_file_masks(ctx, files_per_chunk):
    """For ``process_chunk()`` of a :class:`ChimePipelineRunner`: the chunk's RFI mask, in the format of CHIME's data files.

    This is the mask that the chain's :class:`~pirate_frb.pipeline.RfiMaskExtractor` has copied. Returns a list with one numpy array for each of the ``files_per_chunk`` files of the chunk (without the postpadding): uint8, shape (nfreq_coarse, nt_per_file // 8), bit-packed LSB-first, where a SET bit means
    GOOD data, as ``MsgpackFile.rfi_mask``. Waits for the GPU. Raises an exception if the chain has no extractor."""

    mask = ctx.get_global('extracted_rfi_mask')
    if (mask.ndim != 3) or (len(mask) != 1) or (mask.dtype != np.uint32) or (mask.shape[2] % files_per_chunk):
        raise ValueError(f'get_file_masks(): expected a uint32 array for one beam and {files_per_chunk} files, got {mask.dtype} {mask.shape}')

    # A file's mask is a range of columns of the chunk's mask, seen as bytes.
    return np.split(mask[0].get().view(np.uint8), files_per_chunk, axis=1)


class ChimePipelineRunner:
    """Runs a chain of transforms on one beam's stream of :class:`MsgpackFile` objects. Usage::

        def process_chunk(ichunk, ctx):                    # called for every chunk, after the chain was launched
            snr = ctx.get_global('coarse_snr_0')
            ...                                            # use the chunk's results, on the current CUDA stream

        pipe = ChimePipelineRunner(chain, plan, 1.0e-4, beam_id, initial_t0, process_chunk)
        for file in files:                                 # in time order
            pipe.put_file(file)
        pipe.finish()

    The chain can be anything from RFI removal alone to a whole search. The class only knows its geometry (see
    :class:`~pirate_frb.pipeline.PipelineTransform`), and that it may contain an :class:`~pirate_frb.pipeline.RfiMaskExtractor`.

    **Chunks.** The files are decoded into GPU arrays of intensity and RFI mask, which hold one chunk and its postpadding.
    Chunk k is the ``files_per_chunk = nt_unpadded // nt_per_file`` files starting at file ``k * files_per_chunk``, and its
    postpadding is the ``files_postpadding = nt_postpadding // nt_per_file`` files after them (which the
    chain sees as context), where ``nt_per_file`` is the number of samples in a file. So the arrays of consecutive chunks
    overlap by the postpadding, and a chunk is launched once its last postpadding file has arrived. With postpadding, a
    stream's last chunk is never launched: :meth:`finish` drops it, and any partial chunk, and :attr:`nfiles_dropped` says
    how many files that were.

    Files must arrive without gaps, and have the same parameters. The first one must start at a whole
    sample (``fpga_begin`` a multiple of ``fpga_counts_per_sample``, as in every CHIME file). By default, the first file of every chunk must
    be aligned the way the CHIME L1 server aligned its 4096-sample chunks: ``ifile % files_per_chunk == 0``, with
    ``ifile = fpga_begin // (fpga_counts_per_sample * nt_per_file)``. All of this is checked.

    The RFI mask has one channel per coarse channel of the files (``nfreq_coarse``), which must be the chain's
    ``nfreq_coarse``. A coarse channel is masked at a time sample if any of its fine channels is missing there
    (:class:`ChimeDequantizationKernel`).

    **The context.** A chain belongs to one :class:`~pirate_frb.pipeline.PipelineContext`, which this class constructs, and keeps state from
    chunk to chunk. So a second stream of files (another beam, or data after a gap) needs a new chain and a new
    ChimePipelineRunner.

    **Results.** The class calls ``process_chunk(ichunk, ctx)`` for every chunk, inside the chunk's ``with ctx.batch(...)``, after it has launched the chain.
    Here, ``ichunk`` = 0, 1, 2, ... counts the chunks of the stream, like ``ctx.ichunk``. The results are the chain's globals, ``ctx.get_global(name)``.
    In addition, ``ctx.intensity`` and ``ctx.rfi_mask`` are the chunk and its postpadding, as the chain has left them, and ``ctx.t0`` is the time of the chunk.
    The results are ready on the current stream, which is the class's (see "CUDA streams" below), and can only be used there and in this function, except for copies. An exception in this function
    comes out of :meth:`put_file`, and then the instance can't be used any more.

    **RFI masks.** If the chain has an RfiMaskExtractor, then ``process_chunk()`` can get the chunk's mask from :func:`get_file_masks`, in the
    format of the masks in CHIME's data files.

    **CUDA streams.** Everything is queued on ``stream``: the constructor's argument, or by default the cupy stream
    that is current when the class is built. It is current in ``process_chunk()``, whatever stream is current where ``put_file()`` is called. Work on
    any other stream is not ordered with respect to the class's.

    **Errors** latch: after an exception in :meth:`put_file` (for example, a file that fails a check, or an exception in ``process_chunk()``), every later call
    raises an exception that reports this error.

    One thread at a time may use the class.

    **Memory.** On the GPU: the chain's context, and the raw
    arrays of the files of one chunk and its postpadding (about 17 MB for each file of CHIME). The caller may drop a file as soon as ``put_file()`` returns. Files in pinned
    memory make the copies to the GPU faster: ``MsgpackReader(paths, allocator=SlabAllocator('af_rhost'))``.

    Attributes (read-only):

    - ``chain`` -- the constructor's argument, and ``ctx`` -- its PipelineContext.
    - ``nbeams`` (always 1), ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``,
      ``nt_padded`` -- the geometry of a chunk and its postpadding, from the chain.
    - ``prescale`` (float) -- multiplies every intensity at decode time; the L1 server used
      1e-4 (its ``intensity_prescale``).
    - ``stream`` (``cupy.cuda.Stream``) -- where everything runs.
    - ``cuda_device_id`` (int) -- the GPU, which is the chain's.
    - ``beam_id`` (int), ``initial_t0`` (int) -- the constructor's arguments.
    - ``nt_per_file``, ``files_per_chunk``, ``files_postpadding`` -- samples per file, files per chunk and files of
      postpadding; None until the first file, which fixes them (and the parameters every later file must match).
    - ``nfiles_put``, ``nchunks_launched`` (int).
    - ``nfiles_dropped`` -- the files put that are not in any launched chunk (but maybe in the postpadding of one): 0 until
      :meth:`finish` is called.
    """

    def __init__(self, chain, plan, prescale, beam_id, initial_t0, process_chunk, *, stream=None, check_alignment=True, cuda_device_id=None):
        """Create a ChimePipelineRunner.

        Parameters
        ----------
        chain : PipelineTransform
            Newly constructed: a :class:`~pirate_frb.pipeline.Pipeline` (or any transform), for one beam. Its
            ``nt_unpadded`` is the chunk length and its ``nt_postpadding`` the postpadding, both
            multiples of the length of a file (checked at the first file).
        plan : DedispersionPlan
            Initializes the chain, see :class:`~pirate_frb.pipeline.PipelineContext`. For one beam. The channels in its config must be the
            files', ``nfreq`` and ``nfreq_coarse``.
        prescale : float
            Multiplies every intensity at decode time (:class:`ChimeDequantizationKernel`'s
            ``scale``), the way the CHIME L1 server's ``intensity_prescale`` did. No default:
            pass 1e-4 to reproduce the real-time masks, 1 to see whether they reproduce
            without it.
        beam_id : int
            The beam id of all files.
        initial_t0 : int
            The absolute index of the first sample of the first file, ``fpga_begin / fpga_counts_per_sample``.
        process_chunk : callable
            ``process_chunk(ichunk, ctx)`` uses the results of a chunk, see "results" in the class docstring.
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
            If there is more than one beam, or ``prescale``
            is not a positive number, or the stream is on another device.
        RuntimeError
            If the chain can't be initialized (see :meth:`PipelineTransform.initialize <pirate_frb.pipeline.PipelineTransform.initialize>`), e.g.
            because it was used before.
        """
        import cupy as cp

        if not isinstance(chain, PipelineTransform):
            raise TypeError(f'ChimePipelineRunner: expected a transform (a PipelineTransform subclass),'
                            f' got {type(chain).__name__}')
        if plan.config.beams_per_gpu != 1:
            raise ValueError(f'ChimePipelineRunner: expected a dedispersion plan for one beam (this version'
                             f' drives one beam), got beams_per_gpu={plan.config.beams_per_gpu}')
        if not callable(process_chunk):
            raise TypeError(f'ChimePipelineRunner: expected process_chunk to be a function, got {type(process_chunk).__name__}')

        prescale = float(prescale)
        if not (prescale > 0.0) or not np.isfinite(prescale):
            raise ValueError(f'ChimePipelineRunner: expected a positive finite prescale, got {prescale!r}')

        self.cuda_device_id = int(cp.cuda.Device().id) if (cuda_device_id is None) else int(cuda_device_id)
        with cp.cuda.Device(self.cuda_device_id):
            # The pool is for a chain with a dedisperser. Its compute stream is not used, since the chain runs on 'stream'.
            pool = CudaStreamPool(num_compute_streams=1)
            self.ctx = PipelineContext(chain, plan, [beam_id], initial_t0, pool_for_copy_streams=pool)      # initializes the chain, so its geometry is known below

        self.chain = chain
        self._process_chunk = process_chunk      # None after finish(), or after an error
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
        (self.beam_id, self.initial_t0) = (int(beam_id), int(initial_t0))

        self.nfiles_put = 0
        self.nchunks_launched = 0
        self.nfiles_dropped = 0
        self._finished = False
        self._error = None            # repr() of the first exception in put_file()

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
            self.ctx.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost | af_zero', -1))

            # Blocking-sync events sleep a waiting thread instead of spinning it.
            self._h2d_event = cp.cuda.Event(block=True, disable_timing=True)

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

        # The files' raw arrays on the GPU. This is a ring: file i is in slot (i % nring), see put_file().
        nring = fpch + p
        with cp.cuda.Device(self.cuda_device_id):
            self._g_scales = cp.empty((nring, file.nfreq_coarse, file.nt_coarse), dtype=cp.float32)
            self._g_offsets = cp.empty((nring, file.nfreq_coarse, file.nt_coarse), dtype=cp.float32)
            self._g_data = cp.empty((nring, self.nfreq, nt), dtype=cp.uint8)

        self.nt_per_file = nt
        self.files_per_chunk = fpch
        self.files_postpadding = p
        self._first = dict(beam_id=file.beam_id, nupfreq=file.nupfreq, nt_per_packet=file.nt_per_packet,
                           fpga_counts_per_sample=file.fpga_counts_per_sample, nt=file.nt,
                           nfreq_coarse=file.nfreq_coarse, binning=file.binning)

    def _validate(self, file, i):
        """Checks a file (the i-th of the stream) against the ones before it.

        The checks: the arrays are present, the parameters match the first file's, it starts where the
        previous one ended, and (at a chunk start) it is aligned. The first file must have the constructor's
        ``beam_id`` and ``initial_t0``."""

        who = 'ChimePipelineRunner.put_file()'
        if file.metadata_only:
            raise ValueError(f'{who}: {file.filename!r} was read with metadata_only=True and has no arrays')
        if file.binning != 1:
            raise ValueError(f'{who}: {file.filename!r} has binning={file.binning}; only'
                             f' undownsampled files (binning 1) can be run through the chain')

        if self._first is None:
            # The chain is told the time of every chunk, which must be exact: for example, BonsaiMaskFiller's random numbers
            # are a function of it. The files are consecutive, so the first one determines all others.
            if (file.beam_id != self.beam_id) or (file.fpga_begin != self.initial_t0 * file.fpga_counts_per_sample):
                raise ValueError(f'{who}: expected the first file to have beam_id={self.beam_id} and to start at the time sample'
                                 f' initial_t0={self.initial_t0} (fpga_begin={self.initial_t0 * file.fpga_counts_per_sample}), but'
                                 f' {file.filename!r} has beam_id={file.beam_id} and fpga_begin={file.fpga_begin}')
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

        if self.check_alignment and (i % self.files_per_chunk == 0):
            ifile = self._ifile(file)
            if ifile % self.files_per_chunk != 0:
                raise ValueError(f'{who}: {file.filename!r} (ifile={ifile}) starts a chunk, but'
                                 f' ifile % files_per_chunk = {ifile % self.files_per_chunk} != 0:'
                                 f' the L1 server aligned its chunks to ifile % {self.files_per_chunk}'
                                 f' == 0, so the masks would not correspond. Start the stream at an'
                                 f' aligned file, or pass check_alignment=False')

    # ---------------------------------------------------------------------------------
    #
    # The two entry points

    def _decode_chunk(self, b):
        """Decodes the raw arrays of chunk b and its postpadding into the context's intensity and RFI mask, on the current stream."""
        (intensity, rfi_mask, nt) = (self.ctx.intensity, self.ctx.rfi_mask, self.nt_per_file)
        nring = len(self._g_data)
        for j in range(nring):
            slot = (b * self.files_per_chunk + j) % nring
            self._dqk.launch(intensity[0, :, j*nt:(j+1)*nt], rfi_mask[0, :, j*nt//32:(j+1)*nt//32],
                             self._g_scales[slot], self._g_offsets[slot], self._g_data[slot], scale=self.prescale)

    def put_file(self, file):
        """Feeds the next file.

        Copies the file's arrays to the GPU. The call that completes a chunk's postpadding (the chunk itself when there is
        none) also decodes the chunk's files, launches the chain, and calls ``process_chunk()``. Returns once the file's arrays are no longer needed (the copies to the
        GPU are complete), so the caller may drop the file. Work queued on ``stream`` before
        is waited for too, since the copies are queued behind it.

        Parameters
        ----------
        file : MsgpackFile
            Fully read (not ``metadata_only``), with the same parameters as the first file,
            starting where the previous one ended.

        Raises
        ------
        ValueError
            If the file fails the checks in the class docstring.
        RuntimeError
            If a previous call raised, or :meth:`finish` was called.
        """
        import cupy as cp

        self._raise_if_broken('put_file')
        if self._finished:
            raise RuntimeError('ChimePipelineRunner.put_file(): called after finish()')
        i = self.nfiles_put

        try:
            with cp.cuda.Device(self.cuda_device_id):
                # _validate() also initializes from the first file, which fixes files_per_chunk and files_postpadding.
                self._validate(file, i)
                (fpch, p) = (self.files_per_chunk, self.files_postpadding)
                s = self.stream

                # The chunk that is launched next is b = (i - nring + 1) / fpch, rounded up. It needs the files fpch*b, ..., fpch*b + nring - 1,
                # which are the last ones in the ring when the last of them is put. This file overwrites file (i - nring), which comes before file fpch*b. So
                # all chunks that contain it have been decoded. (More precisely: this is queued on the same stream.)
                nring = fpch + p
                slot = i % nring
                self._g_scales[slot].set(np.asarray(file.scales), stream=s)
                self._g_offsets[slot].set(np.asarray(file.offsets), stream=s)
                self._g_data[slot].set(np.asarray(file.data), stream=s)
                self._h2d_event.record(s)

                (b, r) = divmod(i - nring + 1, fpch)
                if (b >= 0) and (r == 0):
                    with self.ctx.batch(b, 0, s):
                        self._decode_chunk(b)
                        self.chain.launch(self.ctx)
                        self.nchunks_launched += 1
                        self._process_chunk(b, self.ctx)

                self._next_fpga_begin = file.fpga_end
                self.nfiles_put += 1

                # The event was recorded before the chain was launched, so this waits for the
                # copies only -- which on one stream includes the previous chunk's chain, the
                # "room in the GPU buffer" this class needs before overwriting the array.
                self._h2d_event.synchronize()
        except BaseException as e:
            # (Not the exception itself: its traceback refers to this instance. See finish() for the next line.)
            self._error = repr(e)
            self._process_chunk = None
            raise

    def finish(self):
        """Declares the end of the stream.

        The files put that are not in a launched chunk -- the last chunk's, whose postpadding
        never came, and those of a partial chunk -- are dropped, and counted in
        :attr:`nfiles_dropped`."""
        self._raise_if_broken('finish')
        self.nfiles_dropped = self.nfiles_put - self.nchunks_launched * (self.files_per_chunk or 0)
        self._finished = True
        # The function often refers to this instance, or to its context. Without this line, such a cycle would keep the GPU memory until python's
        # garbage collector finds it.
        self._process_chunk = None

    def _raise_if_broken(self, where):
        if self._error is not None:
            raise RuntimeError(f'ChimePipelineRunner.{where}(): a previous call raised'
                               f' ({self._error}); the GPU state may be out of sync, so construct'
                               f' a fresh ChimePipelineRunner')

    def __repr__(self):
        return (f'ChimePipelineRunner(nfreq={self.nfreq}, nt_unpadded={self.nt_unpadded},'
                f' nt_postpadding={self.nt_postpadding}, nt_per_file={self.nt_per_file}, prescale={self.prescale:g},'
                f' nfiles_put={self.nfiles_put})')
