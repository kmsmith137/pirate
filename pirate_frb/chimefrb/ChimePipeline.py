"""ChimePipeline: runs a chain of chimefrb transforms on a stream of AssembledChunks.

Chunks go in (e.g. from an AssembledChunkReader), are decoded on the GPU (ChimeDequantizationKernel), and are
assembled into blocks, on which the chain is launched. The results are in the chain's global arrays. The class
knows nothing about what the chain computes. See the class docstring.

ChimeOfflineDedisperser uses it to search saved data, and 'pirate_frb cfrb reproduce_rfimask' to compare the
RFI mask of a chain with the masks that the telescope saved. The test is test_chime_pipeline.py.
"""

import threading

import numpy as np

from .cpp_transforms import GpuTransform, PipelineContext
from .ChimeDequantizationKernel import ChimeDequantizationKernel
from .RfiMaskExtractor import RfiMaskExtractor


class ChimePipeline:
    """Runs a chain of transforms on one beam's stream of :class:`AssembledChunk` objects. Usage::

        pipe = ChimePipeline(chain, 1.0e-4)          # constructs and allocates the chain's context, pipe.ctx
        for chunk in chunks:                         # in time order
            if pipe.put_chunk(chunk):                # True: a block was launched
                snr = pipe.ctx.get_global('coarse_snr_0')
                ...                                  # read the block's results, on the same CUDA stream
        pipe.finish()

    The chain can be anything from RFI removal alone to a whole search. The class only knows its geometry (see
    :class:`GpuTransform`), and that it may contain an :class:`RfiMaskExtractor`.

    **Blocks.** The chunks are decoded into GPU blocks of intensity and RFI mask. Block k is the
    ``chunks_per_block = nt_unpadded // nt`` chunks starting at chunk ``k * chunks_per_block`` (its unpadded part),
    followed by the ``chunks_postpadding = nt_postpadding // nt`` chunks after them (its postpadding, which the
    chain sees as context), where ``nt`` is the number of samples in a chunk. So consecutive blocks overlap by the
    postpadding, and a block is launched once its last postpadding chunk has arrived. With postpadding, a stream's
    last block is never launched: :meth:`finish` drops it, and any partial block, and :attr:`nchunks_dropped` says how
    many chunks that were.

    Chunks must arrive without gaps, and have the same parameters. The first chunk of every block must start at a whole
    sample (``fpga_begin`` a multiple of ``fpga_counts_per_sample``, as in every CHIME file). By default, it must also be
    aligned the way the CHIME L1 server aligned its 4096-sample blocks: ``ichunk % chunks_per_block == 0``, with
    ``ichunk = fpga_begin // (fpga_counts_per_sample * nt)``. All of this is checked.

    The RFI mask has one channel per coarse channel of the chunks (``nfreq_coarse``), which must be the chain's
    ``nfreq_coarse``. A coarse channel is masked at a time sample if any of its fine channels is missing there
    (:class:`ChimeDequantizationKernel`).

    **The context.** A chain belongs to one :class:`PipelineContext`, which this class constructs, and keeps state from
    block to block. So a second stream of chunks (another beam, or data after a gap) needs a new chain and a new
    ChimePipeline. Before each launch, the class sets ``ctx.beam_ids``, ``ctx.t0``, ``ctx.is_prelude`` and
    ``ctx.iblock``.

    **Prelude.** A stream can start with blocks that are only there to let slow transforms settle (see ``is_prelude`` in
    :class:`PipelineContext`). Their chunks are put with ``put_chunk(chunk, prelude=True)``.

    **RFI masks.** If the chain has an RfiMaskExtractor with the default ``array_name`` (``has_rfimask``), its mask
    can be taken with :meth:`get_rfimask`, one chunk at a time, in the format of the masks in CHIME's data files. Then
    ALL masks of a block must be taken: the ``put_chunk()`` call that would launch the next block waits until they are.
    There are two ways to do this:

    - On the same thread, as soon as ``put_chunk()`` has returned True::

          if pipe.put_chunk(chunk):
              masks = [pipe.get_rfimask() for _ in range(pipe.chunks_per_block)]

      Any later is too late: the ``put_chunk()`` that launches the next block would wait forever.
    - On a second thread, which calls ``get_rfimask()`` until it returns None. This is the only method (besides
      :meth:`stop`) that a second thread may call, and ``ctx`` is for the first thread only.

    Without an extractor, there is nothing to take, and ``put_chunk()`` doesn't wait.

    **CUDA streams.** Everything is queued on ``stream``: the constructor's argument, or by default the cupy stream
    that is current when the class is built. The results of a block (``intensity``, ``rfi_mask``, and the chain's globals) are valid
    on that stream, after the ``put_chunk()`` call that launched it, and until the next call of ``put_chunk()``. So the
    simple way to be correct is to construct the class, and to run everything that reads its arrays, inside one
    ``with stream:`` (or no ``with`` at all, i.e. on the default stream). The class's next writes are then queued behind
    that work. Work on any other stream is not ordered with respect to the class's. (cupy's current stream is per
    thread.) In detail, ``intensity`` and ``rfi_mask`` are overwritten by the next ``put_chunk()`` call, which starts to
    assemble the next block in the same arrays, and the globals by the call that launches the next block.

    **Errors** latch: after an exception in :meth:`put_chunk` or :meth:`get_rfimask`, every later call reports the same
    error. :meth:`stop` wakes a thread that is blocked in either. Used as a context manager, the class calls ``stop()`` at the
    end.

    **Memory.** On the GPU: one (1, nfreq, nt_padded) block of intensity and its RFI mask, the chain's context, and the raw
    arrays of one chunk and of the postpadding's chunks (about 17 MB each for CHIME). In pinned host memory: one block's
    extracted RFI mask. The caller may drop a chunk as soon as ``put_chunk()`` returns. Chunks in pinned
    memory make the copies to the GPU faster: ``AssembledChunkReader(paths, allocator=SlabAllocator('af_rhost'))``.

    Attributes (read-only):

    - ``chain`` -- the constructor's argument, and ``ctx`` -- its PipelineContext.
    - ``nbeams`` (always 1), ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``,
      ``nt_padded`` -- the block's geometry, from the chain.
    - ``prescale`` (float) -- multiplies every intensity at decode time; the L1 server used
      1e-4 (its ``intensity_prescale``).
    - ``stream`` (``cupy.cuda.Stream``) -- where everything runs.
    - ``cuda_device_id`` (int) -- the GPU, which is the chain's.
    - ``has_rfimask`` (bool) -- whether the chain has an RfiMaskExtractor with the default ``array_name``.
    - ``intensity`` -- (1, nfreq, nt_padded) float32 cupy array, and ``rfi_mask`` -- (1,
      nfreq_coarse, nt_padded//32) uint32 cupy array: the current block (the last one launched), as the chain has left it,
      postpadding included.
    - ``beam_id`` (int) -- the beam id of every chunk; None until the first chunk.
    - ``block_t0`` (int) -- the absolute index of the current block's first sample (the first
      of its unpadded part), ``fpga_begin / fpga_counts_per_sample`` of its first chunk. None
      until the first block is launched.
    - ``nt``, ``chunks_per_block``, ``chunks_postpadding`` -- samples per chunk, chunks per
      block (its unpadded part) and chunks of postpadding; None until the first chunk, which
      fixes them (and the chunk parameters every later one must match).
    - ``nchunks_put``, ``nchunks_got``, ``nblocks_launched``, ``is_stopped``.
    - ``nchunks_dropped`` -- the chunks put that are not in the unpadded part of any launched block: 0 until
      :meth:`finish` is called.
    """

    def __init__(self, chain, prescale, *, stream=None, check_alignment=True, cuda_device_id=None):
        """Create a ChimePipeline.

        Parameters
        ----------
        chain : GpuTransform
            Newly constructed: a :class:`Pipeline` (or any transform) with ``nbeams == 1``. Its
            ``nt_unpadded`` is the block length and its ``nt_postpadding`` the postpadding, both
            multiples of the chunk length (checked at the first chunk), with ``nt_postpadding <=
            nt_unpadded``; and its ``nfreq_coarse`` must be the chunks' ``nfreq_coarse``.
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
            Require the first chunk of every block to have ``ichunk % chunks_per_block == 0``
            (see the class docstring). On by default; turn off for data that was not
            produced by an L1 server with a matching ``nt_align``.
        cuda_device_id : int or None, optional
            The GPU that the class runs on. None means the chain's (``chain.cuda_device_id``,
            the device it was built on); a transform keeps its GPU memory there, so any other
            value is an error.

        Raises
        ------
        ValueError
            If the chain has ``nbeams != 1`` or ``nt_postpadding > nt_unpadded``, or ``prescale``
            is not a positive number, or ``cuda_device_id`` or the stream is not on the chain's device.
        RuntimeError
            If the chain's arrays can't be declared, e.g. because it was used before. Or if it runs dedispersion kernels, but its
            dedispersion plan has none (:meth:`GpuTransform.check_dedispersion_plan`).
        """
        import cupy as cp

        if not isinstance(chain, GpuTransform):
            raise TypeError(f'ChimePipeline: expected a transform (a GpuTransform subclass),'
                            f' got {type(chain).__name__}')
        if chain.nbeams != 1:
            raise ValueError(f'ChimePipeline: expected a chain with nbeams == 1 (this version'
                             f' drives one beam), got nbeams={chain.nbeams}')
        # A longer postpadding would have three blocks or more in assembly at once, which the
        # single block buffer (see put_chunk()) does not support.
        if chain.nt_postpadding > chain.nt_unpadded:
            raise ValueError(f'ChimePipeline: expected a chain with nt_postpadding <= nt_unpadded, got'
                             f' nt_unpadded={chain.nt_unpadded}, nt_postpadding={chain.nt_postpadding}')

        # (Also checked by the PipelineContext, but that is after a part of the GPU memory has been allocated.)
        chain.check_dedispersion_plan()

        prescale = float(prescale)
        if not (prescale > 0.0) or not np.isfinite(prescale):
            raise ValueError(f'ChimePipeline: expected a positive finite prescale, got {prescale!r}')

        self.chain = chain
        self.nbeams = 1
        self.nfreq = chain.nfreq
        self.nfreq_coarse = chain.nfreq_coarse
        self.nt_unpadded = chain.nt_unpadded
        self.nt_postpadding = chain.nt_postpadding
        self.nt_padded = chain.nt_padded
        self.prescale = prescale
        self.check_alignment = bool(check_alignment)
        self.cuda_device_id = chain.cuda_device_id if (cuda_device_id is None) else int(cuda_device_id)
        if self.cuda_device_id != chain.cuda_device_id:
            raise ValueError(f'ChimePipeline: cuda_device_id={self.cuda_device_id}, but the chain was'
                             f' built on device {chain.cuda_device_id}, where its GPU memory is')

        # Fixed by the first chunk (see _initialize()).
        self.nt = None
        self.chunks_per_block = None
        self.chunks_postpadding = None
        self._first = None             # the parameters every later chunk must match
        self._next_fpga_begin = None   # where the next chunk must start
        self._dqk = None
        self._g_scales = self._g_offsets = self._g_data = None
        self.beam_id = None

        # Producer side only. The absolute time of each block's first sample, and whether it is a prelude
        # block, recorded at its first chunk and taken when the block is launched: with postpadding, the
        # next block's first chunk has been put by then, so two blocks are in assembly at once.
        self._t0_by_block = {}
        self._prelude_by_block = {}
        # Also producer side only: the prelude flag of the last chunk put, the data blocks (not prelude)
        # launched so far, and whether the previous put_chunk() launched a block whose postpadding must be
        # decoded again.
        self._last_prelude = True
        self._ndata_blocks = 0
        self._redecode = False

        # Published when a block is launched (under the condition, so a consumer woken by the
        # launch sees it).
        self.block_t0 = None

        # The producer/consumer handshake. Everything below the condition is protected by it.
        # Waiters and predicates:
        #   put_chunk(), before launching block k:  no extractor, or _blocks_consumed >= k, or stopped
        #   get_rfimask(), for chunk i:  blocks launched * chunks_per_block > i, or (finished and
        #     no block holding chunk i will be launched), or stopped
        # Signaled with notify_all on every change, since the two predicates differ.
        self._cond = threading.Condition()
        self._nput = 0
        self._ngot = 0
        self._blocks_launched = 0
        self._blocks_consumed = 0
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
                raise TypeError(f'ChimePipeline: expected stream to be a cupy stream or None,'
                                f' got {type(stream).__name__}')
            # The legacy default stream has device_id -1: it is every device's.
            if stream.device_id not in (-1, self.cuda_device_id):
                raise ValueError(f'ChimePipeline: the stream is on device {stream.device_id},'
                                 f' and cuda_device_id is {self.cuda_device_id}')
            self.stream = stream
            self.intensity = cp.empty((1, self.nfreq, self.nt_padded), dtype=cp.float32)
            self.rfi_mask = cp.empty((1, self.nfreq_coarse, self.nt_padded // 32), dtype=cp.uint32)
            self.ctx = PipelineContext(chain)
            self.ctx.allocate()

            # Only the producer thread uses the context after this. The global that an RfiMaskExtractor creates
            # stays at the same address, so the consumer can use one view of it for all blocks.
            self.has_rfimask = self.ctx.has_global(RfiMaskExtractor.DEFAULT_ARRAY_NAME)
            if self.has_rfimask:
                self._g_mask = self._get_extracted_mask()
                # The consumer's copy of the current block's mask (see get_rfimask()).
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
            raise ValueError(f'ChimePipeline: expected the global {name!r} to be a uint32 array of shape'
                             f' {want}, got {a.dtype} {a.shape}')
        return a

    # ---------------------------------------------------------------------------------
    #
    # Chunk validation

    @staticmethod
    def _ichunk(chunk):
        return chunk.fpga_begin // (chunk.fpga_counts_per_sample * chunk.nt)

    def _initialize(self, chunk):
        """Fix the chunk geometry from the first chunk, and allocate what depends on it."""
        import cupy as cp

        who = 'ChimePipeline'
        if chunk.nfreq != self.nfreq:
            raise ValueError(f'{who}: the chunk has {chunk.nfreq} channels, the chain {self.nfreq}')
        if chunk.nfreq_coarse != self.nfreq_coarse:
            raise ValueError(f'{who}: the chunk has {chunk.nfreq_coarse} coarse channels, but the chain\'s'
                             f' RFI mask has nfreq_coarse={self.nfreq_coarse}; the decode makes one mask channel'
                             f' per coarse channel. (In a dedispersion file, the number of coarse channels is zone_nfreq_coarse)')
        for (name, n) in (('nt_unpadded', self.nt_unpadded), ('nt_postpadding', self.nt_postpadding)):
            if n % chunk.nt != 0:
                raise ValueError(f'{who}: the chain\'s {name} ({n}) is not a multiple of the chunk length'
                                 f' ({chunk.nt})')

        nt = chunk.nt
        cpb = self.nt_unpadded // nt
        p = self.nt_postpadding // nt

        # The kernel's constructor checks nt_per_packet == 16, that nt is a multiple of 32, and the
        # coarse geometry.
        self._dqk = ChimeDequantizationKernel(self.nfreq, nt, chunk.nfreq_coarse, chunk.nt_coarse)

        # The chunks' raw arrays on the GPU, in p+1 slots: slot q < p holds the q-th postpadding
        # chunk of the block in assembly, which is decoded again into the next block (see
        # put_chunk()); slot p holds any other chunk, for its one decode.
        with cp.cuda.Device(self.cuda_device_id):
            self._g_scales = cp.empty((p + 1, chunk.nfreq_coarse, chunk.nt_coarse), dtype=cp.float32)
            self._g_offsets = cp.empty((p + 1, chunk.nfreq_coarse, chunk.nt_coarse), dtype=cp.float32)
            self._g_data = cp.empty((p + 1, self.nfreq, nt), dtype=cp.uint8)

        self.nt = nt
        self.chunks_per_block = cpb
        self.chunks_postpadding = p
        self.beam_id = chunk.beam_id
        self._first = dict(beam_id=chunk.beam_id, nupfreq=chunk.nupfreq, nt_per_packet=chunk.nt_per_packet,
                           fpga_counts_per_sample=chunk.fpga_counts_per_sample, nt=chunk.nt,
                           nfreq_coarse=chunk.nfreq_coarse, binning=chunk.binning)

    def _validate(self, chunk, i, prelude):
        """Checks a chunk (the i-th of the stream) against the ones before it.

        The checks: the arrays are present, the parameters match the first chunk's, it starts where the
        previous one ended, and (at a block start) it starts at a whole sample and is aligned. The
        flag 'prelude' only changes at a block start, and only from True to False. At a block start,
        also records the block's absolute time and its flag."""

        who = 'ChimePipeline.put_chunk()'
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

        (k, j) = divmod(i, self.chunks_per_block)
        if (j != 0) and (prelude != self._last_prelude):
            raise ValueError(f'{who}: {chunk.filename!r} has prelude={prelude}, but the chunk before it, in the same'
                             f' block, had prelude={self._last_prelude}')
        if prelude and not self._last_prelude:
            raise ValueError(f'{who}: {chunk.filename!r} has prelude=True, but it follows data that are not prelude')
        self._last_prelude = prelude

        if self.check_alignment and (j == 0):
            ichunk = self._ichunk(chunk)
            if ichunk % self.chunks_per_block != 0:
                raise ValueError(f'{who}: {chunk.filename!r} (ichunk={ichunk}) starts a block, but'
                                 f' ichunk % chunks_per_block = {ichunk % self.chunks_per_block} != 0:'
                                 f' the L1 server aligned its blocks to ichunk % {self.chunks_per_block}'
                                 f' == 0, so the masks would not correspond. Start the stream at an'
                                 f' aligned chunk, or pass check_alignment=False')

        if j == 0:
            # The chain is launched with the block's absolute sample index t0, which must be
            # exact: a transform may depend on it (BonsaiMaskFiller's random numbers are a
            # function of it, and it checks that t0 is a multiple of 128 itself).
            fpc = chunk.fpga_counts_per_sample
            if chunk.fpga_begin % fpc != 0:
                raise ValueError(f'{who}: {chunk.filename!r} starts a block at fpga_begin={chunk.fpga_begin},'
                                 f' which is not a multiple of fpga_counts_per_sample={fpc}, so the'
                                 f' block has no absolute sample index t0 for the chain')
            self._t0_by_block[k] = int(chunk.fpga_begin // fpc)
            self._prelude_by_block[k] = prelude

    # ---------------------------------------------------------------------------------
    #
    # Stop / error handling. _raise_if_unusable() is called with the condition held.

    def _raise_if_unusable(self, where):
        if self._error is not None:
            raise RuntimeError(f'ChimePipeline.{where}(): a previous call raised'
                               f' ({self._error!r}); the GPU state may be out of sync, so construct'
                               f' a fresh ChimePipeline') from self._error
        if self._stopped:
            raise RuntimeError(f'ChimePipeline.{where}(): called on a stopped instance')

    def stop(self, e=None):
        """Put the instance in the stopped state, and wake any blocked thread.

        A thread blocked in :meth:`put_chunk` or :meth:`get_rfimask` then raises. With ``e``, an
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
    def nchunks_put(self):
        with self._cond:
            return self._nput

    @property
    def nchunks_got(self):
        with self._cond:
            return self._ngot

    @property
    def nblocks_launched(self):
        with self._cond:
            return self._blocks_launched

    @property
    def nchunks_dropped(self):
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
        """Decode the raw arrays in 'slot' into the block's chunk window 'pos'.

        Writes the intensity and the mask, on the class's stream."""
        (t0, t1) = (pos * self.nt, (pos + 1) * self.nt)
        self._dqk.launch(self.intensity[0, :, t0:t1], self.rfi_mask[0, :, t0//32:t1//32],
                         self._g_scales[slot], self._g_offsets[slot], self._g_data[slot],
                         scale=self.prescale, stream=self.stream)

    def put_chunk(self, chunk, prelude=False):
        """Feed the next chunk (producer side).

        Copies the chunk's arrays to the GPU and decodes them into the block in assembly; the
        call that completes a block's postpadding (its unpadded part when there is none) also
        launches the chain -- if the chain has an extractor, after waiting until every mask of the
        previous block was taken. Returns once the chunk's arrays are no longer needed (the copies to the
        GPU are complete), so the caller may drop the chunk. Work queued on ``stream`` before
        is waited for too, since the copies are queued behind it.

        Parameters
        ----------
        chunk : AssembledChunk
            Fully read (not ``metadata_only``), with the same parameters as the first chunk,
            starting where the previous one ended.
        prelude : bool, optional
            Whether the block whose UNPADDED part holds the chunk is a prelude block (see the
            class docstring). It must be the same for all chunks of a block, and prelude blocks can only come
            first. (With postpadding, the last prelude block is launched by the first chunks after the prelude,
            and is still a prelude block.)

        Returns
        -------
        bool
            True if this call launched a block, whose results are now available: the globals in ``ctx``,
            ``intensity``, ``rfi_mask``, ``block_t0``, and the masks for :meth:`get_rfimask`. False otherwise.

        Raises
        ------
        ValueError
            If the chunk fails the checks in the class docstring, or ``prelude`` breaks the rules above.
        RuntimeError
            If the instance is stopped, or a previous call raised.
        """
        import cupy as cp

        prelude = bool(prelude)
        with self._cond:
            self._raise_if_unusable('put_chunk')
            if self._finished:
                raise RuntimeError('ChimePipeline.put_chunk(): called after finish()')
            i = self._nput

        try:
            with cp.cuda.Device(self.cuda_device_id):
                # _validate() also initializes from the first chunk, which fixes the chunk counts.
                self._validate(chunk, i, prelude)
                (cpb, p) = (self.chunks_per_block, self.chunks_postpadding)
                s = self.stream

                # The block in assembly is the oldest one not yet launched, b: its chunks are
                # cpb*b ... cpb*b + cpb + p - 1, the last p being its postpadding. This chunk goes
                # to position 'pos' of it. Since p <= cpb, the chunk belongs to block b only, or
                # (pos >= cpb) to block b's postpadding and to block b+1's unpadded part.
                b = max(0, (i - p) // cpb)
                pos = i - cpb * b

                if self._redecode:
                    # The previous call launched block b-1, whose postpadding chunks are block
                    # b's first p chunks. The chain modified them in place, so they are decoded
                    # again, from their raw arrays, now rather than in that call: the caller can read
                    # block b-1's 'intensity' and 'rfi_mask' until this call.
                    for q in range(p):
                        self._decode(q, q)
                    self._redecode = False

                # A postpadding chunk's raw arrays stay in a slot of their own until the next
                # block is assembled. Every write below is queued on 's', behind the decodes
                # (and the chain) that read the slot before.
                slot = (pos - cpb) if (pos >= cpb) else p
                self._g_scales[slot].set(np.asarray(chunk.scales), stream=s)
                self._g_offsets[slot].set(np.asarray(chunk.offsets), stream=s)
                self._g_data[slot].set(np.asarray(chunk.data), stream=s)
                self._decode(slot, pos)
                self._h2d_event.record(s)

                launched = (pos == cpb + p - 1)
                if launched:
                    # The chain is about to overwrite the extractor's array: wait until the
                    # consumer has taken every mask of the previous block.
                    with self._cond:
                        while self.has_rfimask and (self._blocks_consumed < b):
                            self._raise_if_unusable('put_chunk')
                            self._cond.wait()
                    # Block b's own t0 and flag, taken BEFORE the launch: with postpadding, block b+1's first
                    # chunk has been put by now, and 'block_t0' still holds block b-1's.
                    t0 = self._t0_by_block.pop(b)
                    is_prelude = self._prelude_by_block.pop(b)
                    self.ctx.beam_ids = [self.beam_id]
                    self.ctx.t0 = t0
                    self.ctx.is_prelude = is_prelude
                    self.ctx.iblock = -1 if is_prelude else self._ndata_blocks
                    self._ndata_blocks += (0 if is_prelude else 1)
                    self.chain.launch(self.intensity, self.rfi_mask, self.ctx, stream=s)
                    self._event.record(s)       # for get_rfimask(), which waits for the whole chain
                    self._redecode = (p > 0)
                    with self._cond:
                        self.block_t0 = t0
                        self._blocks_launched += 1
                        self._cond.notify_all()

                self._next_fpga_begin = chunk.fpga_end
                with self._cond:
                    self._nput += 1
                    self._cond.notify_all()

                # The event was recorded before the chain was launched, so this waits for the
                # copies only -- which on one stream includes the previous block's chain, the
                # "room in the GPU buffer" this class needs before overwriting the block.
                self._h2d_event.synchronize()
                return launched
        except BaseException as e:
            self.stop(e)
            raise

    def get_rfimask(self, out=None):
        """Take the next chunk's mask (consumer side).

        Blocks until the chain has run on the block containing the next chunk. For the first chunk of a
        block, the mask of the whole block is then copied from the GPU.

        Parameters
        ----------
        out : numpy.ndarray or None, optional
            A uint8, C-contiguous array of shape ``(nfreq_coarse, nt // 8)`` to write into;
            None allocates a pinned one (``cupyx.empty_pinned``).

        Returns
        -------
        numpy.ndarray or None
            The mask, bit-packed LSB-first with a SET bit meaning GOOD data (the layout of a
            data file's ``rfi_mask``): ``out``, or the new array. None once :meth:`finish` has
            been called and every mask of the launched blocks has been taken (the chunks it
            dropped have none).

        Raises
        ------
        RuntimeError
            If the chain has no extractor (see ``has_rfimask``), or the instance is stopped, or a previous call raised.
        """
        import cupy as cp

        if not self.has_rfimask:
            raise RuntimeError(f'ChimePipeline.get_rfimask(): the chain has no RfiMaskExtractor with the default array_name'
                               f' ({RfiMaskExtractor.DEFAULT_ARRAY_NAME!r}), so there are no masks to take')

        with self._cond:
            self._raise_if_unusable('get_rfimask')
            i = self._ngot
            while True:
                self._raise_if_unusable('get_rfimask')
                cpb = self.chunks_per_block
                nready = self._blocks_launched * (cpb or 0)
                if nready > i:
                    break
                if self._finished:
                    return None
                self._cond.wait()
            (k, j) = divmod(i, cpb)

        try:
            shape = (self.nfreq_coarse, self.nt // 8)
            if out is None:
                out = self._empty_pinned(shape, dtype=np.uint8)
            elif (not isinstance(out, np.ndarray)) or (out.dtype != np.uint8) \
                    or (tuple(out.shape) != shape) or (not out.flags.c_contiguous):
                raise ValueError(f'ChimePipeline.get_rfimask(): expected out to be a C-contiguous'
                                 f' uint8 numpy array of shape {shape}, got {type(out).__name__}'
                                 + (f' {out.dtype} {tuple(out.shape)}' if isinstance(out, np.ndarray) else ''))

            if j == 0:
                with cp.cuda.Device(self.cuda_device_id):
                    self._event.synchronize()          # the chain that wrote the extractor's array is done
                    self._g_mask[0].get(out=self._h_mask)       # one contiguous array, synchronous copy

            # A chunk's mask is a range of columns of the block's mask, seen as bytes.
            nb = self.nt // 8
            out[...] = self._h_mask.view(np.uint8)[:, j*nb:(j+1)*nb]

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
        """Declare the end of the stream (producer side).

        The chunks put that are not in a launched block -- the last block's, whose postpadding
        never came, and those of a partial block -- are dropped, and counted in
        :attr:`nchunks_dropped`. :meth:`get_rfimask` returns None once every mask of the launched
        blocks has been taken."""
        with self._cond:
            self._raise_if_unusable('finish')
            self._ndropped = self._nput - self._blocks_launched * (self.chunks_per_block or 0)
            self._finished = True
            self._cond.notify_all()

    def __repr__(self):
        return (f'ChimePipeline(nfreq={self.nfreq}, nt_unpadded={self.nt_unpadded},'
                f' nt_postpadding={self.nt_postpadding}, nt={self.nt}, prescale={self.prescale:g},'
                f' put={self.nchunks_put}, got={self.nchunks_got})')
