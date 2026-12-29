"""ChimePreDedisperser: runs a chimefrb transform chain on a stream of AssembledChunks, and
hands back, one chunk at a time, the RFI mask the chain's RfiMaskExtractor produces. With a
chain that ends in a mask filler, the chain's output is also the dedisperser's input.

The driver that turns the pieces of this subpackage into the front half of the old CHIME
search: chunks in (AssembledChunkReader), decode (ChimeDequantizationKernel), the chain
(Pipeline, normally ending in a mask filler), the mask out
(RfiMaskExtractor), and the filled block to ChimeDedisperser. See the class docstring for the
contract, and 'pirate_frb cfrb reproduce_rfimask' for the comparison against the masks the
telescope saved.
"""

import threading

import numpy as np

from .cpp_transforms import GpuTransform, PipelineContext
from .ChimeDequantizationKernel import ChimeDequantizationKernel
from .RfiMaskExtractor import RfiMaskExtractor


class ChimePreDedisperser:
    """Runs a chimefrb transform chain on a stream of AssembledChunks, and hands back, one
    chunk at a time, the RFI mask the chain's :class:`RfiMaskExtractor` produces. With a chain
    that ends in a mask filler (:class:`BonsaiMaskFiller` or
    :class:`MaskFillingJointDetrender`), the chain's output is also the input
    of :class:`ChimeDedisperser`.

    Chunks go in with :meth:`put_chunk`, masks come out with :meth:`get_rfimask`, each covering
    one chunk's ``nt`` samples. Inside, the chunks are decoded into GPU blocks of intensity and
    RFI mask, of the chain's geometry (see :class:`GpuTransform`): block k is the
    ``chunks_per_block = pipeline.nt_unpadded // nt`` chunks starting at chunk
    ``k * chunks_per_block`` (its unpadded part), followed by the ``chunks_postpadding =
    pipeline.nt_postpadding // nt`` chunks after them (its postpadding, which the chain sees as
    context), so that consecutive blocks overlap by the postpadding. The chain runs on a block
    once its last postpadding chunk has arrived (with the block's ``beam_id`` and ``block_t0`` in
    ``ctx.beam_ids`` and ``ctx.t0``: see :class:`PipelineContext`), and the extractor copies the mask of the
    unpadded part to a global array, which :meth:`get_rfimask` copies to the host and cuts into the
    chunks' masks. So chunks must arrive in time order, without gaps; the first
    chunk of every block must start at a whole sample (``fpga_begin`` a multiple of
    ``fpga_counts_per_sample``, as in every CHIME file), so that ``t0`` is exact; and by default
    it must be aligned the way the CHIME L1 server aligned its 4096-sample blocks (``ichunk %
    chunks_per_block == 0``, with ``ichunk = fpga_begin // (fpga_counts_per_sample * nt)``) --
    all of which is checked, so that a mistake is an exception rather than a silently shifted
    mask.

    The RFI mask has one channel per coarse channel of the chunks (``nfreq_coarse``), which
    must be the chain's ``nfreq_rfi``, and a coarse channel is masked at a time sample if any
    of its fine channels is missing there (see :class:`ChimeDequantizationKernel`).

    THE LAST BLOCK. With postpadding, a stream's last block never gets its postpadding, so it is
    never processed: :meth:`finish` drops it, and any partial block, and :attr:`nchunks_dropped`
    counts the chunks put whose masks will never come. A stream of N whole blocks thus gives the
    masks of N-1 blocks (all N if ``nt_postpadding`` is 0).

    THREADS. Meant for one producer thread calling ``put_chunk()`` and one consumer thread
    calling ``get_rfimask()``. The two alternate block by block: the ``put_chunk()`` call that
    launches a block's chain first waits until every mask of the previous block has been taken.
    ``put_chunk()`` returns True when it launched a block, so a SINGLE thread can drive it -- put
    chunks until ``put_chunk()`` returns True, then get ``chunks_per_block`` masks, and repeat --
    but must keep that order: putting chunks until the next launch before taking the masks waits
    for a consumer that never comes. (With postpadding, the first chunks of the next block are
    put before a block launches, so "put a block, then take its masks" is not that order.) Errors
    latch: after any failure every later call raises the same error, and :meth:`stop` wakes a
    thread blocked in either call. Use it as a context manager to have ``stop()`` called on the
    way out.

    THE CONTEXT. A chain belongs to one :class:`PipelineContext`, ``ctx``, so it can't be used by anything
    else, and a second stream of chunks needs a new chain. The class constructs the context, unless the caller
    gives one (e.g. with globals of its own: :meth:`PipelineContext.create_global`). The caller can read
    the chain's globals with ``ctx.get_global()``.

    THE PRELUDE. A stream can start with blocks that are only there to let slow transforms settle: see
    ``is_prelude`` in :class:`PipelineContext`. Their chunks are put with ``put_chunk(chunk, prelude=True)``.
    The class sets ``ctx.is_prelude`` and ``ctx.iblock`` before each launch.

    DEDISPERSION. ``x``, the unpadded part of the chain's output (a view of ``intensity``, no copy), is what
    :meth:`ChimeDedisperser.process_chunk` takes, if the chain ends in a mask filler, which leaves no
    masked samples. A driver that dedisperses does::

        with stream:                             # or no 'with' at all: the default stream
            cpd = ChimePreDedisperser(chain, 1.0e-4)    # a chain that ends in a BonsaiMaskFiller
            ...                                  # and the ChimeDedisperser 'cd'
            for chunk in chunks:
                if cpd.put_chunk(chunk):         # True: a block's chain was launched
                    cd.process_chunk(cpd.x)
                    V = cpd.ctx.get_global('V')  # what the mask filler tells about the block
                    ...
                    masks = [cpd.get_rfimask() for _ in range(cpd.chunks_per_block)]
            cpd.finish()                         # drops the last block, if it has no postpadding

    STREAMS. All of the class's GPU work is queued on ``stream``: the constructor's argument,
    or by default the cupy stream that is current when the class is built, as for
    :class:`ChimeDedisperser`. The GPU arrays ``x``, ``intensity``, ``rfi_mask`` and the chain's globals
    are valid ON THAT STREAM, from the ``put_chunk()`` that launches a block. So the simple
    way to be correct is the one above: build the class, and run everything that reads its
    arrays, on one stream. The ordering is then free, since the class's next writes are queued
    behind that work. Work on any other stream is not ordered with respect to the class's, and
    races it silently. Note that cupy's current stream is per thread: on a thread other than
    the one that built the class, use ``with cpd.stream:``.

    - ``intensity``, ``rfi_mask`` and ``x`` (a view of ``intensity``) are overwritten from the
      next ``put_chunk()`` on, which starts assembling the next block in the same arrays. So a
      consumer on another thread must queue its work on them (e.g. the dedisperser's call)
      before the producer's next ``put_chunk()``. (The chain modifies the postpadding in place,
      so the next block's first chunks are decoded again then, from raw copies kept on the GPU,
      rather than taken from the chain's output.)
    - The chain's globals are overwritten by the ``put_chunk()`` that launches the NEXT block. That call
      first waits until this block's masks are taken, so work queued on the producer thread
      between the two calls is always in time, as above. A consumer on another thread would
      have to queue its work before taking the block's last mask, and take its views of the globals
      (``ctx.get_global()``) before the first block, since ``ctx`` is for one thread at a time.

    MEMORY. A chunk read the default way lives in unpinned host memory, and its copy to the
    GPU is then staged by the CUDA runtime. Pinned chunks make the copies plain DMAs; the
    simplest way to get them is a dummy-mode allocator handed to the reader,
    ``AssembledChunkReader(paths, allocator=SlabAllocator('af_rhost'))``. Likewise on the way
    out: ``get_rfimask(out=None)`` returns a pinned array (``cupyx.empty_pinned``), and a
    caller allocating its own ``out`` can do the same. Neither is required.

    On the GPU: one (1, nfreq, nt_padded) block of intensity and its RFI mask, the arrays in the
    chain's context, and the raw arrays of one chunk and of the postpadding's chunks (about 17 MB each
    for CHIME). In pinned host memory: one block's RFI mask. The caller may drop a chunk as soon as
    ``put_chunk()`` returns. Nothing else is buffered, which is what the block-by-block alternation above buys.

    Attributes (read-only):

    - ``pipeline`` -- the chain, and ``ctx`` -- its PipelineContext.
    - ``nbeams`` (always 1), ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``,
      ``nt_padded`` -- the block's geometry, from the chain.
    - ``prescale`` (float) -- multiplies every intensity at decode time; the L1 server used
      1e-4 (its ``intensity_prescale``).
    - ``stream`` (``cupy.cuda.Stream``) -- where everything runs; see STREAMS.
    - ``x`` -- (1, nfreq, nt_unpadded) float32 cupy array, the view ``intensity[:, :,
      :nt_unpadded]`` (its rows are strided when there is postpadding): the chain's output on
      the current block's unpadded part (the last block launched), highest frequency first
      (see DEDISPERSION).
    - ``intensity`` -- (1, nfreq, nt_padded) float32 cupy array, and ``rfi_mask`` -- (1,
      nfreq_rfi, nt_padded//32) uint32 cupy array: the chain's output for the current block,
      postpadding included. These are the block itself (see STREAMS).
    - ``beam_id`` (int) -- the beam id of every chunk; None until the first chunk.
    - ``block_t0`` (int) -- the absolute index of the current block's first sample (the first
      of its unpadded part), ``fpga_begin / fpga_counts_per_sample`` of its first chunk: the
      ``t0`` the chain gets, and the time reference of anything computed from the block. None
      until the first block is launched.
    - ``nt``, ``chunks_per_block``, ``chunks_postpadding`` -- samples per chunk, chunks per
      block (its unpadded part) and chunks of postpadding; None until the first chunk, which
      fixes them (and the chunk parameters every later one must match).
    - ``nchunks_put``, ``nchunks_got``, ``nblocks_launched``, ``is_stopped``.
    - ``nchunks_dropped`` -- the chunks put whose masks will never come (see THE LAST BLOCK):
      0 until :meth:`finish` is called.
    """

    def __init__(self, pipeline, prescale, *, ctx=None, stream=None, check_alignment=True, cuda_device_id=None):
        """Create a ChimePreDedisperser.

        Parameters
        ----------
        pipeline : GpuTransform
            The chain, newly constructed: a :class:`Pipeline` (or any transform) with ``nbeams == 1`` that
            contains an :class:`RfiMaskExtractor` with the default ``array_name``. Its
            ``nt_unpadded`` is the block length and its ``nt_postpadding`` the postpadding, both
            multiples of the chunk length (checked at the first chunk), with ``nt_postpadding <=
            nt_unpadded``; and its ``nfreq_rfi`` must be the chunks' ``nfreq_coarse``.
        prescale : float
            Multiplies every intensity at decode time (:class:`ChimeDequantizationKernel`'s
            ``scale``), the way the CHIME L1 server's ``intensity_prescale`` did. No default:
            pass 1e-4 to reproduce the real-time masks, 1 to see whether they reproduce
            without it.
        ctx : PipelineContext or None, optional
            The context that was constructed from ``pipeline``, allocated, and not used yet. None means
            that the class constructs one.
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
            If the chain has ``nbeams != 1`` or ``nt_postpadding > nt_unpadded``, or no
            extractor, or ``prescale`` is not a positive number, or ``cuda_device_id``, the
            stream or ``ctx`` is on a device other than the chain's, or ``ctx`` is not allocated.
        RuntimeError
            If the chain's arrays can't be declared, e.g. because it was used before.
        """
        import cupy as cp

        if not isinstance(pipeline, GpuTransform):
            raise TypeError(f'ChimePreDedisperser: expected a transform (a GpuTransform subclass),'
                            f' got {type(pipeline).__name__}')
        if pipeline.nbeams != 1:
            raise ValueError(f'ChimePreDedisperser: expected a chain with nbeams == 1 (this version'
                             f' drives one beam), got nbeams={pipeline.nbeams}')
        # A longer postpadding would have three blocks or more in assembly at once, which the
        # single block buffer (see put_chunk()) does not support.
        if pipeline.nt_postpadding > pipeline.nt_unpadded:
            raise ValueError(f'ChimePreDedisperser: expected a chain with nt_postpadding <= nt_unpadded, got'
                             f' nt_unpadded={pipeline.nt_unpadded}, nt_postpadding={pipeline.nt_postpadding}')

        prescale = float(prescale)
        if not (prescale > 0.0) or not np.isfinite(prescale):
            raise ValueError(f'ChimePreDedisperser: expected a positive finite prescale, got {prescale!r}')

        self.pipeline = pipeline
        self.nbeams = 1
        self.nfreq = pipeline.nfreq
        self.nfreq_rfi = pipeline.nfreq_rfi
        self.nt_unpadded = pipeline.nt_unpadded
        self.nt_postpadding = pipeline.nt_postpadding
        self.nt_padded = pipeline.nt_padded
        self.prescale = prescale
        self.check_alignment = bool(check_alignment)
        self.cuda_device_id = pipeline.cuda_device_id if (cuda_device_id is None) else int(cuda_device_id)
        if self.cuda_device_id != pipeline.cuda_device_id:
            raise ValueError(f'ChimePreDedisperser: cuda_device_id={self.cuda_device_id}, but the chain was'
                             f' built on device {pipeline.cuda_device_id}, where its GPU memory is')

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
        #   put_chunk(), before launching block k:  _blocks_consumed >= k, or stopped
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
                raise TypeError(f'ChimePreDedisperser: expected stream to be a cupy stream or None,'
                                f' got {type(stream).__name__}')
            # The legacy default stream has device_id -1: it is every device's.
            if stream.device_id not in (-1, self.cuda_device_id):
                raise ValueError(f'ChimePreDedisperser: the stream is on device {stream.device_id},'
                                 f' and cuda_device_id is {self.cuda_device_id}')
            self.stream = stream
            self.intensity = cp.empty((1, self.nfreq, self.nt_padded), dtype=cp.float32)
            self.rfi_mask = cp.empty((1, self.nfreq_rfi, self.nt_padded // 32), dtype=cp.uint32)
            # Only the producer thread uses the context after this. A global stays at the same address, so one
            # view of it, made here, serves all blocks.
            if ctx is None:
                ctx = PipelineContext(pipeline)
                ctx.allocate()
            elif not isinstance(ctx, PipelineContext):
                raise TypeError(f'ChimePreDedisperser: expected ctx to be a PipelineContext or None, got {type(ctx).__name__}')
            elif (not ctx.is_allocated) or (ctx.cuda_device_id != self.cuda_device_id):
                raise ValueError(f'ChimePreDedisperser: expected ctx to be allocated, and on device {self.cuda_device_id}'
                                 f' as the chain, got is_allocated={ctx.is_allocated}, cuda_device_id={ctx.cuda_device_id}')
            self.ctx = ctx
            self._g_mask = self._get_extracted_mask()
            # The consumer's copy of the current block's mask (see get_rfimask()).
            self._h_mask = self._empty_pinned(self._g_mask.shape[1:], dtype=np.uint32)
            # The dedisperser reads the unpadded part of the block in place (ChimeDedisperser
            # takes strided rows), so 'x' is a view, valid until the next put_chunk().
            self.x = self.intensity[:, :, :self.nt_unpadded]
            # Blocking-sync events sleep a waiting thread instead of spinning it.
            self._event = cp.cuda.Event(block=True, disable_timing=True)
            self._h2d_event = cp.cuda.Event(block=True, disable_timing=True)

    def _get_extracted_mask(self):
        """The global that the chain's RfiMaskExtractor creates, after checks."""
        name = RfiMaskExtractor.DEFAULT_ARRAY_NAME
        if not self.ctx.has_global(name):
            raise ValueError(f'ChimePreDedisperser: the chain creates no global {name!r}, so there is no RFI mask to'
                             f' hand back. Add an RfiMaskExtractor at the point where the mask is to be taken'
                             f' ("pirate_frb cfrb json2yaml" places one at the last mask_counter of a legacy chain)')
        a = self.ctx.get_global(name)
        want = (1, self.nfreq_rfi, self.nt_unpadded // 32)
        if (a.shape != want) or (a.dtype != np.uint32):
            raise ValueError(f'ChimePreDedisperser: expected the global {name!r} to be a uint32 array of shape'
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

        who = 'ChimePreDedisperser'
        if chunk.nfreq != self.nfreq:
            raise ValueError(f'{who}: the chunk has {chunk.nfreq} channels, the chain {self.nfreq}')
        if chunk.nfreq_coarse != self.nfreq_rfi:
            raise ValueError(f'{who}: the chunk has {chunk.nfreq_coarse} coarse channels, but the chain\'s'
                             f' RFI mask has nfreq_rfi={self.nfreq_rfi}; the decode makes one mask channel'
                             f' per coarse channel')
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
        """Every chunk (the i-th of the stream): the arrays are present, the parameters match
        the first chunk's, it starts where the previous one ended, and (at a block start) it
        starts at a whole sample and is aligned. The flag 'prelude' only changes at a block start, and
        only from True to False. At a block start, also records the block's absolute time and its flag."""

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
        """Decode the raw arrays in 'slot' into the block's chunk window 'pos', intensity and
        mask, on the class's stream."""
        (t0, t1) = (pos * self.nt, (pos + 1) * self.nt)
        self._dqk.launch(self.intensity[0, :, t0:t1], self.rfi_mask[0, :, t0//32:t1//32],
                         self._g_scales[slot], self._g_offsets[slot], self._g_data[slot],
                         scale=self.prescale, stream=self.stream)

    def put_chunk(self, chunk, prelude=False):
        """Feed the next chunk (producer side).

        Copies the chunk's arrays to the GPU and decodes them into the block in assembly; the
        call that completes a block's postpadding (its unpadded part when there is none) also
        launches the chain -- after waiting until the consumer has taken every mask of the
        previous block. Returns once the chunk's arrays are no longer needed (the copies to the
        GPU are complete), so the caller may drop the chunk.
        Work queued on ``stream`` since the previous block (e.g. a dedisperser reading ``x``)
        is waited for too, since the copies are queued behind it.

        Parameters
        ----------
        chunk : AssembledChunk
            Fully read (not ``metadata_only``), with the same parameters as the first chunk,
            starting where the previous one ended.
        prelude : bool, optional
            Whether the block whose UNPADDED part holds the chunk is a prelude block (see THE PRELUDE in the
            class docstring). It must be the same for all chunks of a block, and prelude blocks can only come
            first. (With postpadding, the last prelude block is launched by the first chunks after the prelude,
            and is still a prelude block.)

        Returns
        -------
        bool
            True if this call launched a block (whose masks :meth:`get_rfimask` then returns,
            and whose ``x``, ``intensity``, ``rfi_mask``, ``block_t0`` and globals are now the
            current ones); False otherwise.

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
                raise RuntimeError('ChimePreDedisperser.put_chunk(): called after finish()')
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
                    # again, from their raw arrays, now rather than in that call: 'intensity' and
                    # 'rfi_mask' kept block b-1's chain output until this call (see STREAMS).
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
                        while self._blocks_consumed < b:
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
                    self.pipeline.launch(self.intensity, self.rfi_mask, self.ctx, stream=s)
                    self._event.record(s)       # get_rfimask() waits for the whole chain, filler included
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
            A uint8, C-contiguous array of shape ``(nfreq_rfi, nt // 8)`` to write into;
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
            If the instance is stopped, or a previous call raised.
        """
        import cupy as cp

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
            shape = (self.nfreq_rfi, self.nt // 8)
            if out is None:
                out = self._empty_pinned(shape, dtype=np.uint8)
            elif (not isinstance(out, np.ndarray)) or (out.dtype != np.uint8) \
                    or (tuple(out.shape) != shape) or (not out.flags.c_contiguous):
                raise ValueError(f'ChimePreDedisperser.get_rfimask(): expected out to be a C-contiguous'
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
        """Declare the end of the stream (producer side). The chunks put that are not in a
        launched block -- the last block's, whose postpadding never came, and those of a partial
        block -- are dropped, and counted in :attr:`nchunks_dropped`. :meth:`get_rfimask` returns
        None once every mask of the launched blocks has been taken."""
        with self._cond:
            self._raise_if_unusable('finish')
            self._ndropped = self._nput - self._blocks_launched * (self.chunks_per_block or 0)
            self._finished = True
            self._cond.notify_all()

    def __repr__(self):
        return (f'ChimePreDedisperser(nfreq={self.nfreq}, nt_unpadded={self.nt_unpadded},'
                f' nt_postpadding={self.nt_postpadding}, nt={self.nt}, prescale={self.prescale:g},'
                f' put={self.nchunks_put}, got={self.nchunks_got})')
