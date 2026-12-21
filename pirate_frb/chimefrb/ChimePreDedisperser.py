"""ChimePreDedisperser: runs a chimefrb transform chain on a stream of AssembledChunks, hands
back, one chunk at a time, the RFI mask the chain's RfiMaskExtractor produces, and optionally
runs the mask filler on the chain's output, making the dedisperser's input.

The driver that turns the pieces of this subpackage into the front half of the old CHIME
search: chunks in (AssembledChunkReader), decode (ChimeDequantizationKernel), the chain
(Pipeline), the mask out (RfiMaskExtractor), and the mask filler (GpuMaskFillingKernel), whose
output goes to ChimeDedisperser. See the class docstring for the contract, and
'pirate_frb cfrb reproduce_rfimask' for the comparison against the masks the telescope saved.
"""

import threading

import numpy as np

from .cpp_transforms import GpuTransform
from .ChimeDequantizationKernel import ChimeDequantizationKernel
from .GpuMaskFillingKernel import GpuMaskFillingKernel


class ChimePreDedisperser:
    """Runs a chimefrb transform chain on a stream of AssembledChunks, hands back, one chunk
    at a time, the RFI mask the chain's :class:`RfiMaskExtractor` produces, and optionally
    runs the mask filler on the chain's output, making the input of :class:`ChimeDedisperser`.

    Chunks go in with :meth:`put_chunk`, masks come out with :meth:`get_rfimask`, each covering
    one chunk's ``nt`` samples. Inside, ``chunks_per_block = pipeline.nt_unpadded // nt`` consecutive
    chunks are decoded into one GPU block of intensity and RFI mask, the chain runs on it, and
    the extractor copies each chunk's window of the block's mask into its own slice of one GPU
    array, from which :meth:`get_rfimask` copies. So chunks must arrive in time order, without
    gaps, and by default the first chunk of every block must be aligned the way the CHIME L1
    server aligned its 4096-sample blocks (``ichunk % chunks_per_block == 0``, with ``ichunk =
    fpga_begin // (fpga_counts_per_sample * nt)``) -- all of which is checked, so that a
    mistake is an exception rather than a silently shifted mask.

    The RFI mask has one channel per coarse channel of the chunks (``nfreq_coarse``), which
    must be the chain's ``nfreq_rfi``, and a coarse channel is masked at a time sample if any
    of its fine channels is missing there (see :class:`ChimeDequantizationKernel`).

    Meant for one producer thread calling ``put_chunk()`` and one consumer thread calling
    ``get_rfimask()``. The two alternate block by block: the ``put_chunk()`` call that
    launches a block's chain first waits until every mask of the previous block has been
    taken. So a SINGLE thread can drive it -- put ``chunks_per_block`` chunks, then get that
    many masks -- but must keep that order: putting a second block before taking the first
    block's masks waits for a consumer that never comes. Errors latch: after any failure every
    later call raises the same error, and :meth:`stop` wakes a thread blocked in either call.
    Use it as a context manager to have ``stop()`` called on the way out.

    THE MASK FILLER. With a ``filler`` (a :class:`GpuMaskFillingKernel`), every block's chain
    is followed by one launch of the filler, with the block's beam id and absolute time
    (``beam_id``, ``block_t0``), and a ``state`` that is zero at the start and carried from
    block to block. Its output ``x`` is what :meth:`ChimeDedisperser.process_chunk` takes, and
    ``state`` is what the variance record is computed from
    (:func:`variance_record_from_state`). A driver that dedisperses does::

        with stream:                             # or no 'with' at all: the default stream
            cpd = ChimePreDedisperser(chain, 1.0e-4, filler=filler)
            ...                                  # and the ChimeDedisperser 'cd'
            for block in blocks:
                for chunk in block:              # chunks_per_block chunks
                    cpd.put_chunk(chunk)         # the last one launches the chain and the filler
                cd.process_chunk(cpd.x)
                vbar = variance_record_from_state(cpd.state, 16)   # synchronizes the stream
                masks = [cpd.get_rfimask() for chunk in block]

    STREAMS. All of the class's GPU work is queued on ``stream``: the constructor's argument,
    or by default the cupy stream that is current when the class is built, as for
    :class:`ChimeDedisperser`. The GPU arrays ``x``, ``state``, ``intensity`` and ``rfi_mask``
    are valid ON THAT STREAM, from the ``put_chunk()`` that completes a block. So the simple
    way to be correct is the one above: build the class, and run everything that reads its
    arrays, on one stream. The ordering is then free, since the class's next writes are queued
    behind that work. Work on any other stream is not ordered with respect to the class's, and
    races it silently. Note that cupy's current stream is per thread: on a thread other than
    the one that built the class, use ``with cpd.stream:``.

    - ``x`` and ``state`` are overwritten by the ``put_chunk()`` that completes the NEXT block.
      That call first waits until this block's masks are taken, so work queued on the producer
      thread between the two calls is always in time, as above. A consumer on another thread
      would have to queue its work before taking the block's last mask.
    - ``intensity`` and ``rfi_mask`` are overwritten from the next ``put_chunk()`` on, which
      decodes the next chunk into the same block.

    MEMORY. A chunk read the default way lives in unpinned host memory, and its copy to the
    GPU is then staged by the CUDA runtime. Pinned chunks make the copies plain DMAs; the
    simplest way to get them is a dummy-mode allocator handed to the reader,
    ``AssembledChunkReader(paths, allocator=SlabAllocator('af_rhost'))``. Likewise on the way
    out: ``get_rfimask(out=None)`` returns a pinned array (``cupyx.empty_pinned``), and a
    caller allocating its own ``out`` can do the same. Neither is required.

    On the GPU: one (1, nfreq, nt_unpadded) block of intensity and its RFI mask, the chain's scratch
    and its persistent state (``pstate``, zeroed at construction and carried from block to block),
    staging arrays for one chunk, and the extractor's array; with a filler, ``x`` (one more
    block) and ``state``. Nothing is ring-buffered, which is what the block-by-block alternation above
    buys.

    Attributes (read-only):

    - ``pipeline`` -- the chain, and ``extractor`` -- its RfiMaskExtractor.
    - ``filler`` -- the GpuMaskFillingKernel, or None.
    - ``nbeams`` (always 1), ``nfreq``, ``nfreq_rfi``, ``nt_unpadded`` -- the block's geometry,
      from the chain, whose ``nt_postpadding`` must be 0 for now.
    - ``prescale`` (float) -- multiplies every intensity at decode time; the L1 server used
      1e-4 (its ``intensity_prescale``).
    - ``stream`` (``cupy.cuda.Stream``) -- where everything runs; see STREAMS.
    - ``x`` -- (1, nfreq, nt_unpadded) float32 cupy array: the filler's output for the current block
      (the last one completed), highest frequency first. None without a filler.
    - ``state`` -- (3, nfreq) float32 cupy array: the filler's state after the current block,
      rows V, D, W. None without a filler.
    - ``intensity`` -- (1, nfreq, nt_unpadded) float32 cupy array, and ``rfi_mask`` -- (1,
      nfreq_rfi, nt_unpadded//32) uint32 cupy array: the chain's output for the current block. These are the
      block itself (see STREAMS).
    - ``beam_id`` (int) -- the beam id of every chunk; None until the first chunk.
    - ``block_t0`` (int) -- the absolute index of the current block's first sample,
      ``fpga_begin / fpga_counts_per_sample`` of its first chunk: the ``t0`` the filler gets,
      and the time reference of anything computed from the block. None until the first block
      is complete.
    - ``nt``, ``chunks_per_block`` -- samples per chunk and chunks per block; None until the
      first chunk, which fixes them (and the chunk parameters every later one must match).
    - ``nchunks_put``, ``nchunks_got``, ``is_stopped``.
    """

    def __init__(self, pipeline, prescale, filler=None, stream=None, check_alignment=True, cuda_device_id=None):
        """Create a ChimePreDedisperser.

        Parameters
        ----------
        pipeline : GpuTransform
            The chain: a :class:`Pipeline` (or any transform) with ``nbeams == 1`` whose
            ``get_mask_extractor()`` finds exactly one :class:`RfiMaskExtractor`. Its
            ``nt_unpadded`` is the block length, and must be a multiple of the chunk length; its
            ``nt_postpadding`` must be 0 (overlapping blocks are not implemented yet); and its
            ``nfreq_rfi`` must be the chunks' ``nfreq_coarse``.
        prescale : float
            Multiplies every intensity at decode time (:class:`ChimeDequantizationKernel`'s
            ``scale``), the way the CHIME L1 server's ``intensity_prescale`` did. No default:
            pass 1e-4 to reproduce the real-time masks, 1 to see whether they reproduce
            without it.
        filler : GpuMaskFillingKernel or None, optional
            The mask filler to run after the chain on every block (see the class docstring),
            with ``(nfreq, nfreq_rfi, nt)`` equal to the chain's ``(nfreq, nfreq_rfi, nt_unpadded)``. Its seed is the
            caller's choice. With a filler, every chunk's ``fpga_begin`` must be a whole number
            of samples (a multiple of ``fpga_counts_per_sample``), as in every CHIME file.
        stream : cupy.cuda.Stream or None, optional
            Where all of the class's GPU work is queued (see STREAMS in the class docstring),
            on the device ``cuda_device_id``. None means the stream that is current on that
            device when the class is built (the default stream, outside any ``with``).
        check_alignment : bool, optional
            Require the first chunk of every block to have ``ichunk % chunks_per_block == 0``
            (see the class docstring). On by default; turn off for data that was not
            produced by an L1 server with a matching ``nt_align``.
        cuda_device_id : int or None, optional
            The GPU that the class runs on. None means the chain's (``pipeline.cuda_device_id``,
            the device it was built on); a transform keeps its GPU memory there, so any other
            value is an error.

        Raises
        ------
        ValueError
            If the chain has ``nbeams != 1`` or ``nt_postpadding != 0``, or no extractor, or
            ``prescale`` is not a positive number, or the filler's shape is not the chain's, or
            ``cuda_device_id`` or the stream is on a device other than the chain's.
        """
        import cupy as cp

        if not isinstance(pipeline, GpuTransform):
            raise TypeError(f'ChimePreDedisperser: expected a transform (a GpuTransform subclass),'
                            f' got {type(pipeline).__name__}')
        if pipeline.nbeams != 1:
            raise ValueError(f'ChimePreDedisperser: expected a chain with nbeams == 1 (this version'
                             f' drives one beam), got nbeams={pipeline.nbeams}')
        if pipeline.nt_postpadding != 0:
            raise ValueError(f'ChimePreDedisperser: expected a chain with nt_postpadding == 0 (this'
                             f' version does not assemble overlapping blocks), got'
                             f' nt_postpadding={pipeline.nt_postpadding}')

        extractor = pipeline.get_mask_extractor()
        if extractor is None:
            raise ValueError('ChimePreDedisperser: the chain contains no RfiMaskExtractor, so there'
                             ' is no mask to hand back; add one at the point where the mask is'
                             ' to be taken (see RfiMaskExtractor)')
        # The full time geometry, not only nt_padded: the extractor copies the unpadded part.
        eg = (extractor.nt_unpadded, extractor.nt_postpadding, extractor.nfreq_rfi)
        pg = (pipeline.nt_unpadded, pipeline.nt_postpadding, pipeline.nfreq_rfi)
        if eg != pg:
            raise ValueError(f'ChimePreDedisperser: the extractor has (nt_unpadded, nt_postpadding, nfreq_rfi) ='
                             f' {eg}, but the chain has {pg}; the extractor must see the chain\'s RFI mask')

        prescale = float(prescale)
        if not (prescale > 0.0) or not np.isfinite(prescale):
            raise ValueError(f'ChimePreDedisperser: expected a positive finite prescale, got {prescale!r}')

        if filler is not None:
            if not isinstance(filler, GpuMaskFillingKernel):
                raise TypeError(f'ChimePreDedisperser: expected filler to be a GpuMaskFillingKernel'
                                f' or None, got {type(filler).__name__}')
            if (filler.nfreq, filler.nfreq_rfi, filler.nt) != (pipeline.nfreq, pipeline.nfreq_rfi, pipeline.nt_unpadded):
                raise ValueError(f'ChimePreDedisperser: the filler has (nfreq, nfreq_rfi, nt) = ({filler.nfreq},'
                                 f' {filler.nfreq_rfi}, {filler.nt}), but the chain has (nfreq, nfreq_rfi,'
                                 f' nt_unpadded) = ({pipeline.nfreq}, {pipeline.nfreq_rfi}, {pipeline.nt_unpadded});'
                                 f' the filler runs on the unpadded part of one block')

        self.pipeline = pipeline
        self.extractor = extractor
        self.nbeams = 1
        self.nfreq = pipeline.nfreq
        self.nfreq_rfi = pipeline.nfreq_rfi
        self.nt_unpadded = pipeline.nt_unpadded
        self.prescale = prescale
        self.filler = filler
        self.check_alignment = bool(check_alignment)
        self.cuda_device_id = pipeline.cuda_device_id if (cuda_device_id is None) else int(cuda_device_id)
        if self.cuda_device_id != pipeline.cuda_device_id:
            raise ValueError(f'ChimePreDedisperser: cuda_device_id={self.cuda_device_id}, but the chain was'
                             f' built on device {pipeline.cuda_device_id}, where its GPU memory is')

        # Fixed by the first chunk (see _initialize()).
        self.nt = None
        self.chunks_per_block = None
        self._first = None             # the parameters every later chunk must match
        self._next_fpga_begin = None   # where the next chunk must start
        self._dqk = None
        self._g_scales = self._g_offsets = self._g_data = None
        self._g_extracted = None
        self.beam_id = None

        # Set by the producer at the first chunk of a block, and published as block_t0 when
        # the block is launched (under the condition, so a consumer woken by the launch sees it).
        self._pending_t0 = None
        self.block_t0 = None

        # The producer/consumer handshake. Everything below the condition is protected by it.
        # Waiters and predicates:
        #   put_chunk(), before launching block k:  _blocks_consumed >= k, or stopped
        #   get_rfimask(), for chunk i:  chunks launched > i, or (finished and i >= _nput), or stopped
        # Signaled with notify_all on every change, since the two predicates differ.
        self._cond = threading.Condition()
        self._nput = 0
        self._ngot = 0
        self._blocks_launched = 0
        self._blocks_consumed = 0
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
                raise TypeError(f'ChimePreDedisperser: expected stream to be a cupy stream or None,'
                                f' got {type(stream).__name__}')
            # The legacy default stream has device_id -1: it is every device's.
            if stream.device_id not in (-1, self.cuda_device_id):
                raise ValueError(f'ChimePreDedisperser: the stream is on device {stream.device_id},'
                                 f' and cuda_device_id is {self.cuda_device_id}')
            self.stream = stream
            self.intensity = cp.empty((1, self.nfreq, self.nt_unpadded), dtype=cp.float32)
            self.rfi_mask = cp.empty((1, self.nfreq_rfi, self.nt_unpadded // 32), dtype=cp.uint32)
            self._scratch = cp.empty(int(pipeline.scratch_nelts), dtype=cp.float32)
            self.x = self.state = None
            # The chain's persistent state, zeroed (no history) on the class's stream, and passed
            # to every launch: one array for the whole stream of blocks.
            with self.stream:
                self._pstate = cp.zeros(int(pipeline.pstate_nelts), dtype=cp.float32)
            if filler is not None:
                self.x = cp.empty((1, self.nfreq, self.nt_unpadded), dtype=cp.float32)
                # Zeroed on the class's stream, which need not be the current one.
                with self.stream:
                    self.state = filler.make_state()
            # Blocking-sync events sleep a waiting thread instead of spinning it.
            self._event = cp.cuda.Event(block=True, disable_timing=True)
            self._h2d_event = cp.cuda.Event(block=True, disable_timing=True)

    # ---------------------------------------------------------------------------------
    #
    # Chunk validation

    @staticmethod
    def _ichunk(chunk):
        return chunk.fpga_begin // (chunk.fpga_counts_per_sample * chunk.nt)

    def _initialize(self, chunk):
        """Fix the chunk geometry from the first chunk, and allocate what depends on it."""
        import cupy as cp

        who = 'ChimePreDedisperser'
        if chunk.nfreq != self.nfreq:
            raise ValueError(f'{who}: the chunk has {chunk.nfreq} channels, the chain {self.nfreq}')
        if chunk.nfreq_coarse != self.nfreq_rfi:
            raise ValueError(f'{who}: the chunk has {chunk.nfreq_coarse} coarse channels, but the chain\'s'
                             f' RFI mask has nfreq_rfi={self.nfreq_rfi}; the decode makes one mask channel'
                             f' per coarse channel')
        if self.nt_unpadded % chunk.nt != 0:
            raise ValueError(f'{who}: the chain\'s nt_unpadded ({self.nt_unpadded}) is not a multiple of the'
                             f' chunk length ({chunk.nt})')

        nt = chunk.nt
        cpb = self.nt_unpadded // nt

        # The kernel's constructor checks nt_per_packet == 16, that nt is a multiple of 32, and the
        # coarse geometry.
        self._dqk = ChimeDequantizationKernel(self.nfreq, nt, chunk.nfreq_coarse, chunk.nt_coarse)

        with cp.cuda.Device(self.cuda_device_id):
            self._g_scales = cp.empty((chunk.nfreq_coarse, chunk.nt_coarse), dtype=cp.float32)
            self._g_offsets = cp.empty((chunk.nfreq_coarse, chunk.nt_coarse), dtype=cp.float32)
            self._g_data = cp.empty((self.nfreq, nt), dtype=cp.uint8)
            self._g_extracted = cp.empty((cpb, 1, self.nfreq_rfi, nt // 8), dtype=cp.uint8)

        self.extractor.set_dst_rfi_mask(self._g_extracted)
        self.nt = nt
        self.chunks_per_block = cpb
        self.beam_id = chunk.beam_id
        self._first = dict(beam_id=chunk.beam_id, nupfreq=chunk.nupfreq, nt_per_packet=chunk.nt_per_packet,
                           fpga_counts_per_sample=chunk.fpga_counts_per_sample, nt=chunk.nt,
                           nfreq_coarse=chunk.nfreq_coarse, binning=chunk.binning)

    def _validate(self, chunk, j):
        """Every chunk: the arrays are present, the parameters match the first chunk's, it
        starts where the previous one ended, and (at a block start) it is aligned, and starts
        at a whole sample if there is a filler."""

        who = 'ChimePreDedisperser.put_chunk()'
        if chunk.metadata_only:
            raise ValueError(f'{who}: {chunk.filename!r} was read with metadata_only=True and has no arrays')
        if chunk.binning != 1:
            raise ValueError(f'{who}: {chunk.filename!r} has binning={chunk.binning}; only'
                             f' undownsampled chunks (binning 1) can be run through the chain')

        if self._first is None:
            self._initialize(chunk)
        else:
            for (key, want) in self._first.items():
                got = getattr(chunk, key)
                if got != want:
                    raise ValueError(f'{who}: {chunk.filename!r} has {key}={got}, but the first chunk'
                                     f' had {key}={want}; every chunk must come from the same'
                                     f' beam with the same parameters')

        if (self._next_fpga_begin is not None) and (chunk.fpga_begin != self._next_fpga_begin):
            gap = (int(chunk.fpga_begin) - int(self._next_fpga_begin)) / float(chunk.fpga_counts_per_sample * chunk.nt)
            raise ValueError(f'{who}: {chunk.filename!r} starts at fpga_begin={chunk.fpga_begin}, but the'
                             f' previous chunk ended at {self._next_fpga_begin} (a gap of {gap:g}'
                             f' chunks); chunks must be consecutive')

        if self.check_alignment and (j == 0):
            ichunk = self._ichunk(chunk)
            if ichunk % self.chunks_per_block != 0:
                raise ValueError(f'{who}: {chunk.filename!r} (ichunk={ichunk}) starts a block, but'
                                 f' ichunk % chunks_per_block = {ichunk % self.chunks_per_block} != 0:'
                                 f' the L1 server aligned its blocks to ichunk % {self.chunks_per_block}'
                                 f' == 0, so the masks would not correspond. Start the stream at an'
                                 f' aligned chunk, or pass check_alignment=False')

        if j == 0:
            # The filler's random numbers are a function of the absolute sample index, so it
            # needs an exact one (and checks that it is a multiple of 128 itself).
            fpc = chunk.fpga_counts_per_sample
            if (self.filler is not None) and (chunk.fpga_begin % fpc != 0):
                raise ValueError(f'{who}: {chunk.filename!r} starts a block at fpga_begin={chunk.fpga_begin},'
                                 f' which is not a multiple of fpga_counts_per_sample={fpc}, so the'
                                 f' block has no absolute sample index for the mask filler')
            self._pending_t0 = int(chunk.fpga_begin // fpc)

    # ---------------------------------------------------------------------------------
    #
    # Stop / error handling. _raise_if_unusable() is called with the condition held.

    def _raise_if_unusable(self, where):
        if self._error is not None:
            raise RuntimeError(f'ChimePreDedisperser.{where}(): a previous call raised'
                               f' ({self._error!r}); the GPU state may be out of sync, so construct'
                               f' a fresh ChimePreDedisperser') from self._error
        if self._stopped:
            raise RuntimeError(f'ChimePreDedisperser.{where}(): called on a stopped instance')

    def stop(self, e=None):
        """Put the instance in the stopped state and wake any thread blocked in
        :meth:`put_chunk` or :meth:`get_rfimask`, which then raises. With ``e``, an exception,
        that is what later calls report; without, they report a plain stop."""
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
    def nchunks_put(self):
        with self._cond:
            return self._nput

    @property
    def nchunks_got(self):
        with self._cond:
            return self._ngot

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
        return False

    # ---------------------------------------------------------------------------------
    #
    # The two entry points

    def put_chunk(self, chunk):
        """Feed the next chunk (producer side).

        Copies the chunk's arrays to the GPU and decodes them into the current block; every
        ``chunks_per_block``-th call also launches the chain, and the filler if there is one --
        after waiting until the consumer has taken every mask of the previous block. Returns
        once the chunk's arrays are no longer needed (the copies to the GPU are complete), so
        the caller may drop the chunk. Work queued on ``stream`` since the previous block
        (e.g. a dedisperser reading ``x``) is waited for too, since the copies are queued
        behind it.

        Parameters
        ----------
        chunk : AssembledChunk
            Fully read (not ``metadata_only``), with the same parameters as the first chunk,
            starting where the previous one ended.

        Raises
        ------
        ValueError
            If the chunk fails the checks in the class docstring.
        RuntimeError
            If the instance is stopped, or a previous call raised.
        """
        import cupy as cp

        with self._cond:
            self._raise_if_unusable('put_chunk')
            if self._finished:
                raise RuntimeError('ChimePreDedisperser.put_chunk(): called after finish()')
            i = self._nput

        try:
            with cp.cuda.Device(self.cuda_device_id):
                # _validate() also initializes from the first chunk, which fixes chunks_per_block.
                j = 0 if (self.chunks_per_block is None) else (i % self.chunks_per_block)
                self._validate(chunk, j)
                (k, j) = divmod(i, self.chunks_per_block)
                s = self.stream
                (t0, t1) = (j * self.nt, (j + 1) * self.nt)

                self._g_scales.set(np.asarray(chunk.scales), stream=s)
                self._g_offsets.set(np.asarray(chunk.offsets), stream=s)
                self._g_data.set(np.asarray(chunk.data), stream=s)
                self._dqk.launch(self.intensity[0, :, t0:t1], self.rfi_mask[0, :, t0//32:t1//32],
                                 self._g_scales, self._g_offsets, self._g_data,
                                 scale=self.prescale, stream=s)
                self._h2d_event.record(s)

                if j == self.chunks_per_block - 1:
                    # The chain is about to overwrite the extractor's array: wait until the
                    # consumer has copied every mask of the previous block out of it.
                    with self._cond:
                        while self._blocks_consumed < k:
                            self._raise_if_unusable('put_chunk')
                            self._cond.wait()
                    self.pipeline.launch(self.intensity, self.rfi_mask, self._scratch, self._pstate, stream=s)
                    self._event.record(s)       # before the filler: get_rfimask() needs only the chain
                    if self.filler is not None:
                        self.filler.launch(self.x[0], self.state, self.intensity[0], self.rfi_mask[0],
                                           self.beam_id, self._pending_t0, stream=s)
                    with self._cond:
                        self.block_t0 = self._pending_t0
                        self._blocks_launched += 1
                        self._cond.notify_all()

                self._next_fpga_begin = chunk.fpga_end
                with self._cond:
                    self._nput += 1
                    self._cond.notify_all()

                # The event was recorded before the chain was launched, so this waits for the
                # copies only -- which on one stream includes the previous block's chain and
                # filler, the "room in the GPU buffer" this class needs before overwriting the
                # block.
                self._h2d_event.synchronize()
        except BaseException as e:
            self.stop(e)
            raise

    def get_rfimask(self, out=None):
        """Take the next chunk's mask (consumer side).

        Blocks until the chain has run on the block containing the next chunk, then copies
        that chunk's slice of the mask out with one plain device-to-host copy.

        Parameters
        ----------
        out : numpy.ndarray or None, optional
            A uint8, C-contiguous array of shape ``(nfreq_rfi, nt // 8)`` to write into;
            None allocates a pinned one (``cupyx.empty_pinned``).

        Returns
        -------
        numpy.ndarray or None
            The mask, bit-packed LSB-first with a SET bit meaning GOOD data (the layout of a
            data file's ``rfi_mask``): ``out``, or the new array. None once :meth:`finish` has
            been called and every mask has been taken.

        Raises
        ------
        RuntimeError
            If the instance is stopped, or a previous call raised.
        """
        import cupy as cp

        with self._cond:
            self._raise_if_unusable('get_rfimask')
            i = self._ngot
            while True:
                self._raise_if_unusable('get_rfimask')
                cpb = self.chunks_per_block
                if (cpb is not None) and (self._blocks_launched * cpb > i):
                    break
                if self._finished and (i >= self._nput):
                    return None
                self._cond.wait()
            (k, j) = divmod(i, cpb)

        try:
            shape = (self.nfreq_rfi, self.nt // 8)
            if out is None:
                out = self._empty_pinned(shape, dtype=np.uint8)
            elif (not isinstance(out, np.ndarray)) or (out.dtype != np.uint8) \
                    or (tuple(out.shape) != shape) or (not out.flags.c_contiguous):
                raise ValueError(f'ChimePreDedisperser.get_rfimask(): expected out to be a C-contiguous'
                                 f' uint8 numpy array of shape {shape}, got {type(out).__name__}'
                                 + (f' {out.dtype} {tuple(out.shape)}' if isinstance(out, np.ndarray) else ''))

            with cp.cuda.Device(self.cuda_device_id):
                self._event.synchronize()             # the chain that wrote the extractor's array is done
                self._g_extracted[j, 0].get(out=out)  # one contiguous slice, synchronous copy

            with self._cond:
                self._ngot += 1
                if j == cpb - 1:
                    self._blocks_consumed += 1
                self._cond.notify_all()
            return out
        except BaseException as e:
            self.stop(e)
            raise

    def finish(self):
        """Declare the end of the stream (producer side): :meth:`get_rfimask` returns None once
        every mask has been taken. Raises ``ValueError`` if a partial block is pending, since
        the chain runs on whole blocks only: feed whole blocks, or drop the trailing chunks
        (the rule script 01 applies by trimming the file list)."""
        with self._cond:
            self._raise_if_unusable('finish')
            cpb = self.chunks_per_block
            pending = (self._nput % cpb) if cpb else 0
            if pending:
                e = ValueError(f'ChimePreDedisperser.finish(): {pending} chunk(s) of an incomplete block'
                               f' are pending (put_chunk() was called {self._nput} times,'
                               f' chunks_per_block is {cpb}); feed whole blocks, or drop the'
                               f' trailing chunks')
                self._error = e
                self._stopped = True
                self._cond.notify_all()
                raise e
            self._finished = True
            self._cond.notify_all()

    def __repr__(self):
        return (f'ChimePreDedisperser(nfreq={self.nfreq}, nt_unpadded={self.nt_unpadded}, nt={self.nt},'
                f' prescale={self.prescale:g}, put={self.nchunks_put}, got={self.nchunks_got})')
