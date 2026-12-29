"""Randomized unit tests for ChimePreDedisperser.

Dispatched from ``python -m pirate_frb test --cfrb``.

The chain has a random postpadding of p chunks (0 half of the time, up to the block's
chunks_per_block = cpb), so block k is the chunks cpb*k ... cpb*k + cpb + p - 1, and the stream
has a random number of chunks: whole blocks, or a partial block at the end, or too few for any
block. The oracle is the same chain run WITHOUT the driver: the chunks of each processed block,
its postpadding included, decoded on the CPU (with the same prescale, and the RFI mask from the
CPU's weights, a coarse channel masked wherever any of its fine channels has weight 0),
concatenated along time, run through a second copy of the pipeline, built once for the whole
sequence and launched block by block with a context of its own (the chain sometimes holds a
ToyStatefulTransform, which keeps state between blocks and changes the intensity and the mask on
every sample, the postpadding included), with the beam id and the block's absolute time taken
from the test's own draw (the chain sometimes holds a ToyClockTransform, whose output depends on
both), and its extracted mask sliced per chunk of the unpadded part. Half of the chains end with a mask filler (a BonsaiMaskFiller, random parameters and
seed), which the oracle's copy runs too. What the driver adds on top of that -- the staged copies, the decode
into a column window of the intensity and of the mask, the decode of the postpadding a second
time into the next block, the block-by-block handshake, the per-chunk copy out, the chain's
context, the blocks dropped at the end -- must change nothing, so every comparison is
BITWISE: the masks, and the chain's output (filled, with a filler), the dedisperser's input x
(which must be a view of the driver's intensity, not a copy) and the filler's globals V and W after every block.
Those GPU arrays are copied right after the put_chunk() that launched the block (the one that
returned True), on the CURRENT stream, with no 'with cpd.stream:', and compared at the end; the
next put_chunk(), which assembles the next block in the same arrays, must not have touched them
by then. That is how the class's stream
rule says a consumer should use it, in one of three ways drawn at random: a stream passed to
the constructor and made current around the loop; no stream passed, the class built inside
'with s:'; or no stream at all (the default stream). A race between the class and its consumer
cannot be caught reliably at these sizes, so this checks the plumbing (which stream the class
runs on), not the ordering. The chunks come from test_assembled_chunk.py's writer, in sequences
with contiguous fpga_begin.

A random number of blocks at the start of the stream are put as prelude blocks (none, half of the time), and a
spy at the end of the driver's chain records what ctx.is_prelude and ctx.iblock are at each launch. In half of the
draws, the context is constructed by the test, and passed to the class.

Also a wiring test of reproduce_rfimask(), the driver behind 'pirate_frb cfrb reproduce_rfimask':
it must return, or raise, rather than hang (test_reproduce_rfimask()).
"""

import contextlib
import threading

import numpy as np

from . import (AssembledChunk, AssembledChunkReader, BonsaiMaskFiller, ChimePreDedisperser,
               ExamplePythonTransform, GpuPythonTransform, Pipeline, PipelineContext, RfiMaskExtractor,
               RfiMaskPipeline)
from .testutils import ToyClockTransform, ToyStatefulTransform, make_context
from ..core import SlabAllocator
from ..utils import atomic_print
from .test_assembled_chunk import Chunk, random_chunk_data
from .test_assembled_chunk_reader import TempChunkFiles
from .testutils import default_rng as _default_rng
from .utils import pack_rfi_mask


class ToyBlockSpy(GpuPythonTransform):
    """Appends (ctx.is_prelude, ctx.iblock) to the list 'seen' in every launch, and does nothing else."""

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
        self.seen = []

    def launch_checked(self, intensity, rfi_mask, ctx):
        self.seen.append((ctx.is_prelude, ctx.iblock))


def _expect_raise(exc, f, *args, **kwds):
    try:
        f(*args, **kwds)
    except exc:
        return
    raise AssertionError(f'test_chime_pre_dedisperser: expected {exc.__name__} from {f}')


# -------------------------------------------------------------------------------------------------
#
# Chunk sequences


def make_chunk_sequence(rng, nchunks, nfreq_coarse, nupfreq, nt_coarse, ichunk0, beam_id=7,
                        fpga_counts_per_sample=384):
    """'nchunks' chunks with identical parameters, contiguous in time, the first at absolute
    chunk index 'ichunk0'. nt_per_packet is 16 (the decode kernels' requirement), and the RFI
    mask, which the driver ignores, is random.

    As in CHIME's data, a sample is missing (data 0 or 255) mostly in all fine channels of its
    coarse channel at once, and rarely in only some of them (test_assembled_chunk.random_chunk_data()),
    which the decode masks in the whole coarse channel. The other samples are in 1..254."""

    nt = 16 * nt_coarse
    nfreq = nfreq_coarse * nupfreq
    chunks = []
    for c in range(nchunks):
        scales = rng.uniform(0.1, 900.0, size=(nfreq_coarse, nt_coarse)).astype(np.float32)
        offsets = rng.uniform(-7300.0, 7300.0, size=(nfreq_coarse, nt_coarse)).astype(np.float32)
        zero = rng.uniform(size=scales.shape) < 0.2
        scales[zero] = 0.0
        offsets[zero] = 0.0

        data = random_chunk_data(rng, nfreq_coarse, nupfreq, nt, 0.005, 0.005, 0.05)
        data = data.reshape(nfreq_coarse, nupfreq, nt_coarse, 16)
        data[zero[:, None, :, None].repeat(nupfreq, 1).repeat(16, 3)] = 0
        data = data.reshape(nfreq, nt)

        rfi_mask = rng.integers(0, 256, size=(nfreq_coarse, nt // 8), dtype=np.uint8)
        chunks.append(Chunk(beam_id=beam_id, nupfreq=nupfreq, nt_per_packet=16,
                            fpga_counts_per_sample=fpga_counts_per_sample, binning=1,
                            nfreq_coarse=nfreq_coarse, nt_coarse=nt_coarse,
                            fpga_begin=(ichunk0 + c) * nt * fpga_counts_per_sample,
                            frame0_nano=123456789, nrfifreq=nfreq_coarse, has_rfi_mask=True,
                            scales=scales, offsets=offsets, data=data, rfi_mask=rfi_mask))
    return chunks


def random_postpadding_chunks(rng, cpb):
    """A random postpadding for a ChimePreDedisperser test, in chunks: 0 half of the time, the
    plain block that every chain in configs/ runs at, and otherwise uniform in 1..cpb, so that a
    postpadding as long as the block (the most the driver allows) is drawn too."""
    if rng.uniform() < 0.5:
        return 0
    return int(rng.integers(1, cpb + 1))


def random_run_geometry(rng):
    """A random stream for check_run(): (nt_coarse, cpb, p, nchunks), with chunks of nt =
    16*nt_coarse = 1024 or 2048 samples, cpb chunks per block (1..4), p chunks of postpadding
    (random_postpadding_chunks()), and nchunks chunks in all: 1 to 3 whole blocks, plus, half of
    the time, a partial block of 1 to cpb+p-1 chunks (which may complete a postpadding, or not).
    The blocks processed are the first (nchunks - p) // cpb, which is 0 in some draws."""
    nt_coarse = 64 * int(rng.integers(1, 3))
    cpb = int(rng.integers(1, 5))
    p = random_postpadding_chunks(rng, cpb)
    nchunks = cpb * int(rng.integers(1, 4))
    if (rng.uniform() < 0.5) and (cpb + p > 1):
        nchunks += int(rng.integers(1, cpb + p))
    return (nt_coarse, cpb, p, nchunks)


def random_coarse_geometry(rng):
    """Draw (nfreq_coarse, nupfreq) for a chain that random_chain() can build: with one fine channel
    per coarse channel, 2, 4 or 32 coarse channels; otherwise 32 (an RfiMaskPipeline needs a
    multiple of 32)."""
    nupfreq = int(rng.choice([1, 2, 16]))
    nfreq_coarse = int(rng.choice([2, 4, 32])) if (nupfreq == 1) else 32
    return (nfreq_coarse, nupfreq)


def random_chain_layout(rng, sub_pipeline):
    """Where random_chain() puts its pieces: (toy, extractor, clock), where 'toy' is None, 'outer'
    or 'inner' (a ToyStatefulTransform in the Pipeline, inside the RfiMaskPipeline, or none),
    'extractor' is 'outer' or 'inner', and 'clock' is a bool (a ToyClockTransform in the
    Pipeline, or none). Without a sub-pipeline 'toy' and 'extractor' are 'outer' or None. The
    stateful toy is in two thirds of the draws and the clock in half ('pirate_frb dev coverage
    --cfrb' reports the rates)."""
    places = ['outer', 'inner'] if sub_pipeline else ['outer']
    u = rng.uniform()
    toy = None if (u < 1/3) else places[int(rng.integers(len(places)))]
    extractor = str(rng.choice(places))
    clock = bool(rng.uniform() < 0.5)
    return (toy, extractor, clock)


def random_chain(rng, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
    """A chain with one extractor, at geometry (1, nfreq, nfreq_rfi, nt_unpadded,
    nt_postpadding). With nfreq == nfreq_rfi, a plain Pipeline of an ExamplePythonTransform and
    the extractor. Otherwise a Pipeline wrapping an RfiMaskPipeline (which needs nfreq_rfi to be a
    multiple of 32) of an ExamplePythonTransform, with the extractor inside it or after it. In
    two thirds of the draws a ToyStatefulTransform (testutils), which keeps state between blocks
    and changes the intensity and the mask on every sample, sits at a random position in the
    Pipeline (before or after the extractor) or in the RfiMaskPipeline (random_chain_layout()).
    Its period is random, 2 to 11. In half of the draws a ToyClockTransform (testutils), whose
    output depends on the launch's beam_id and t0, sits at a random position in the Pipeline
    (where its change to the intensity is visible: inside the RfiMaskPipeline it would be
    discarded)."""

    (toy, extractor, clock) = random_chain_layout(rng, nfreq != nfreq_rfi)
    period = int(rng.integers(2, 12))

    def insert(elements, t):
        k = int(rng.integers(0, len(elements) + 1))
        return elements[:k] + [t] + elements[k:]

    G = (1, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
    if nfreq == nfreq_rfi:
        outer = [ExamplePythonTransform(*G, sigma=3.0), RfiMaskExtractor(*G)]
        if toy == 'outer':
            outer = insert(outer, ToyStatefulTransform(*G, period))
        if clock:
            outer = insert(outer, ToyClockTransform(*G))
        return Pipeline(outer)

    g = (1, nfreq_rfi, nfreq_rfi, nt_unpadded, nt_postpadding)
    inner = [ExamplePythonTransform(*g, sigma=3.0)]
    if extractor == 'inner':
        inner.append(RfiMaskExtractor(*g))
    if toy == 'inner':
        inner = insert(inner, ToyStatefulTransform(*g, period))
    outer = [RfiMaskPipeline(inner, nfreq)]
    if extractor == 'outer':
        outer.append(RfiMaskExtractor(*G))
    if toy == 'outer':
        outer = insert(outer, ToyStatefulTransform(*G, period))
    if clock:
        outer = insert(outer, ToyClockTransform(*G))
    return Pipeline(outer)


def random_filler(rng, chain):
    """A BonsaiMaskFiller at the geometry of 'chain', with a random sample length (about 1 ms),
    random timescales, log-uniform in samples -- the variance timescale from about 2100 samples
    (var_weight just below its limit 0.2) to 10^6, the reweighting timescale from 10 to 10^6
    (w_clamp from 3.2 down to 3.2e-5) -- so that a few blocks move the state, and a random seed
    of up to 64 bits. Its prelude_timescale is random too: nothing here reads it."""
    dt_sample = float(rng.uniform(0.5e-3, 2.0e-3))
    tvar = dt_sample * float(np.exp(rng.uniform(np.log(2100.0), np.log(1.0e6))))
    trw = dt_sample * float(np.exp(rng.uniform(np.log(10.0), np.log(1.0e6))))
    seed = int(rng.integers(0, 1 << 63)) * 2 + int(rng.integers(0, 2))
    G = (chain.nbeams, chain.nfreq, chain.nfreq_rfi, chain.nt_unpadded, chain.nt_postpadding)
    return BonsaiMaskFiller(*G, dt_sample, tvar, trw, float(rng.uniform(0, 2 * trw)), seed)


def append_filler(chain, filler):
    """A new Pipeline: the elements of 'chain' (a Pipeline), then 'filler', the chain's last
    element (where a mask filler goes)."""
    return Pipeline(list(chain.transforms) + [filler])


def copy_chain(pipeline):
    """A second, independent copy of a random_chain() chain, with or without a filler at its end
    (append_filler()), through its yaml form, with the filler's dt_sample and the chain's seed
    as the reader context (each is None without a filler, which needs neither)."""
    last = pipeline.transforms[-1]
    dt_sample = last.dt_sample if isinstance(last, BonsaiMaskFiller) else None
    return Pipeline.from_yaml_dict(pipeline.to_yaml_dict(), pipeline.nbeams, pipeline.nfreq, pipeline.nfreq_rfi,
                                   pipeline.nt_unpadded, pipeline.nt_postpadding,
                                   classes=[ToyStatefulTransform, ToyClockTransform], dt_sample=dt_sample,
                                   seed=pipeline.seed)


def decode_block(chunks, prescale, reverse=False):
    """A sequence of chunks decoded on the CPU, concatenated along time, each reversed in time
    first if 'reverse' (a bool, or one bool per chunk): (intensity, good), shapes (1, nfreq, T)
    float32 and (1, nfreq_coarse, T) bool, T the total samples of the chunks, where a coarse
    channel is masked wherever any of its fine channels has weight 0."""
    reverse = [reverse] * len(chunks) if isinstance(reverse, bool) else list(reverse)
    (ilist, glist) = ([], [])
    for (c, rev) in zip(chunks, reverse):
        s = slice(None, None, -1) if rev else slice(None)
        ilist.append(np.asarray(c.decode_intensity(apply_rfimask=False, scale=prescale))[:, s])
        w = np.asarray(c.decode_weights(apply_rfimask=False))[:, s]
        glist.append((w > 0).reshape(c.nfreq_coarse, c.nupfreq, -1).all(axis=1))
    return (np.concatenate(ilist, axis=1)[None], np.concatenate(glist, axis=1)[None])


# -------------------------------------------------------------------------------------------------
#
# The oracle


class OracleChain:
    """The oracle's side of a run: a second copy of the chain (copy_chain()), with its own
    context. 'cpb' is the number of chunks in the unpadded part of a block."""

    def __init__(self, cp, pipeline, cpb):
        self.cp = cp
        self.cpb = cpb
        self.chain = copy_chain(pipeline)
        self.ctx = make_context(self.chain)

    def launch(self, intensity, good, beam_id, t0):
        """One padded block, numpy (intensity, good) from decode_block(), through the chain,
        launched with the given beam_id and t0 (the absolute index of the block's first sample).
        Returns (masks, intensity, rfi_mask): the per-chunk masks of the unpadded part (numpy),
        and the chain's output on the whole padded block, cupy arrays of shapes (1, nfreq,
        nt_padded) and (1, nfreq_rfi, nt_padded//32). The chain's globals are then in 'ctx'."""
        cp = self.cp
        (gi, gm) = (cp.asarray(intensity), cp.asarray(pack_rfi_mask(good)))
        (self.ctx.beam_ids, self.ctx.t0) = ([beam_id], t0)
        self.ctx.poison_for_test()
        self.chain.launch(gi, gm, self.ctx)
        cp.cuda.get_current_stream().synchronize()
        mask = cp.asnumpy(self.ctx.get_global('extracted_rfi_mask'))[0].view(np.uint8)      # (nfreq_rfi, nt_unpadded/8)
        return (np.split(mask, self.cpb, axis=1), gi, gm)


def _compare(got, want, tag):
    assert got.shape == want.shape and got.dtype == np.uint8, f'{tag}: got {got.shape} {got.dtype}'
    bad = (got != want)
    assert not bad.any(), f'{tag}: {int(bad.sum())} of {bad.size} mask bytes differ'


def _compare_gpu(cp, got, want, tag):
    """Bitwise, NaN included (a NaN must be the same NaN, in the same place)."""
    (g, w) = (cp.asnumpy(got), cp.asnumpy(want))
    assert (g.shape, g.dtype) == (w.shape, w.dtype), f'{tag}: got {g.shape} {g.dtype}, want {w.shape} {w.dtype}'
    bad = (g.view(np.uint32) != w.view(np.uint32))
    assert not bad.any(), f'{tag}: {int(bad.sum())} of {bad.size} elements differ'


# -------------------------------------------------------------------------------------------------
#
# Runs


def snapshot(cp, cpd):
    """What a consumer sees after the put_chunk() that launched a block: (block_t0, beam_id,
    intensity, rfi_mask, x, V, W), the arrays copied on the current stream and not
    synchronized (the globals V and W are None without a filler). The current stream must be the
    driver's, which is the caller's job (see the module docstring). Also checks that x is the
    view intensity[:, :, :nt_unpadded], as the class docstring says: the dedisperser reads the
    filled block in place."""
    assert cp.cuda.get_current_stream().ptr == cpd.stream.ptr, 'snapshot() off the driver\'s stream'
    (x, a) = (cpd.x, cpd.intensity)
    assert (x.data.ptr, x.strides, x.shape) == (a.data.ptr, a.strides, (1, cpd.nfreq, cpd.nt_unpadded)), \
        f'x is not the view intensity[:, :, :nt_unpadded]: x {x.shape} {x.strides}, intensity {a.shape} {a.strides}'
    (V, W) = (cpd.ctx.get_global(name).copy() if cpd.ctx.has_global(name) else None for name in ('V', 'W'))
    return (cpd.block_t0, cpd.beam_id, a.copy(), cpd.rfi_mask.copy(), x.copy(), V, W)


def run_single_threaded(cp, cpd, filenames, nprelude, verbose, tag):
    """The protocol of the class docstring: put chunks until put_chunk() returns True (it
    launched a block), snapshot the block, get its masks, repeat; then finish() and the two
    trailing Nones. The first 'nprelude' chunks are put as prelude. Returns (masks, snapshots, launches), 'launches' the indices of the chunks
    whose put_chunk() returned True."""

    got = []
    snaps = []
    launches = []
    for (i, fn) in enumerate(filenames):
        launched = cpd.put_chunk(AssembledChunk.from_msgpack(fn), prelude=(i < nprelude))
        assert isinstance(launched, bool), f'{tag}: put_chunk() returned {launched!r}'
        if launched:
            launches.append(i)
            snaps.append(snapshot(cp, cpd))
            for _ in range(cpd.chunks_per_block):
                got.append(cpd.get_rfimask())
    cpd.finish()
    assert cpd.get_rfimask() is None and cpd.get_rfimask() is None, f'{tag}: expected None after finish()'
    return (got, snaps, launches)


def run_two_threads(cp, cpd, filenames, nprelude, nthreads, allocator, stream_context, verbose, tag):
    """A producer thread feeding from an AssembledChunkReader, and taking a snapshot after each
    put_chunk() that launched a block (the producer thread is where the class's stream rule
    puts that), inside 'stream_context' (cupy's current stream is per thread); the caller's
    thread consumes the masks, alternating between a caller-supplied 'out' and the pinned
    default, until get_rfimask() returns None. 'nprelude' and the return value (masks, snapshots,
    launches) are as in run_single_threaded()."""

    failure = []
    snaps = []
    launches = []

    # The current CUDA device is per thread, and a new thread starts on device 0, so the
    # producer selects the test's device before entering a stream that may live on it.
    device = cp.cuda.Device().id

    def producer():
        try:
            with cp.cuda.Device(device), stream_context(), AssembledChunkReader(filenames, nthreads, allocator) as reader:
                for (i, chunk) in enumerate(reader):
                    if cpd.put_chunk(chunk, prelude=(i < nprelude)):
                        launches.append(i)
                        snaps.append(snapshot(cp, cpd))
            cpd.finish()
        except BaseException as e:
            # An exception from put_chunk() is already latched, but one from the reader or
            # snapshot() is not: without stop(), the consumer would wait forever.
            failure.append(e)
            cpd.stop(e)

    t = threading.Thread(target=producer, name='test_cpd_producer')
    t.start()
    got = []
    while True:
        if len(got) % 2:
            out = np.zeros((cpd.nfreq_rfi, cpd.nt // 8), dtype=np.uint8) if cpd.nt else None
            m = cpd.get_rfimask(out=out) if (out is not None) else cpd.get_rfimask()
            if (m is not None) and (out is not None):
                assert m is out, f'{tag}: out= was not written in place'
        else:
            m = cpd.get_rfimask()
        if m is None:
            break
        got.append(m)
    t.join()
    assert not failure, f'{tag}: the producer raised {failure[0]!r}'
    return (got, snaps, launches)


def check_run(cp, rng, verbose):
    """One random stream through one random chain, with or without a mask filler,
    single-threaded or two-threaded, on a stream chosen in one of three ways, against the
    oracle."""

    (nfreq_coarse, nupfreq) = random_coarse_geometry(rng)
    nfreq = nfreq_coarse * nupfreq
    (nt_coarse, cpb, p, nchunks) = random_run_geometry(rng)
    nt = 16 * nt_coarse
    (U, P) = (cpb * nt, p * nt)
    nproc = max(0, (nchunks - p) // cpb)                # the blocks with their whole postpadding
    ichunk0 = cpb * int(rng.integers(0, 1000))
    prescale = float(rng.choice([1.0, 1.0e-4, rng.uniform(0.01, 100.0)]))
    two_threads = bool(rng.uniform() < 0.5)
    pinned = bool(rng.uniform() < 0.5)
    beam_id = int(rng.integers(0, 1 << 31))
    npre = int(rng.integers(1, nproc + 2)) if (rng.uniform() < 0.5) else 0      # prelude blocks
    own_ctx = bool(rng.uniform() < 0.5)

    # How the class gets its stream (see the module docstring), and the context in which the
    # loop runs: the stream's own, or none for the default stream.
    stream_mode = str(rng.choice(['explicit', 'with', 'default']))
    s = cp.cuda.Stream(non_blocking=True) if (stream_mode != 'default') else None
    stream_context = (lambda: s) if (s is not None) else contextlib.nullcontext

    pipeline = random_chain(rng, nfreq, nfreq_coarse, U, P)
    filler = random_filler(rng, pipeline) if (rng.uniform() < 0.5) else None
    if filler is not None:
        pipeline = append_filler(pipeline, filler)
    chunks = make_chunk_sequence(rng, nchunks, nfreq_coarse, nupfreq, nt_coarse, ichunk0, beam_id)
    tag = (f'nfreq={nfreq} nt={nt} cpb={cpb} p={p} nchunks={nchunks} nproc={nproc} prescale={prescale:g}'
           f' two_threads={two_threads} pinned={pinned} stream={stream_mode} npre={npre} own_ctx={own_ctx}'
           f' filler={filler is not None} chain={pipeline!r}')

    # The driver's chain has a spy at the end, which the oracle's copy of 'pipeline' doesn't have.
    spy = ToyBlockSpy(1, nfreq, nfreq_coarse, U, P)
    chain = Pipeline([pipeline, spy])
    ctx = None
    if own_ctx:
        ctx = PipelineContext(chain)
        ctx.allocate()

    with TempChunkFiles(chunks, rng) as filenames:
        if stream_mode == 'explicit':
            cpd = ChimePreDedisperser(chain, prescale, ctx=ctx, stream=s)
        else:
            with stream_context():
                cpd = ChimePreDedisperser(chain, prescale, ctx=ctx)
        assert (ctx is None) or (cpd.ctx is ctx), tag
        assert cpd.stream.ptr == (s.ptr if (s is not None) else cp.cuda.get_current_stream().ptr), tag
        assert cpd.cuda_device_id == cp.cuda.Device().id, tag
        assert (cpd.nfreq, cpd.nfreq_rfi, cpd.nt_unpadded, cpd.nt_postpadding, cpd.nt, cpd.chunks_per_block) == \
            (nfreq, nfreq_coarse, U, P, None, None), tag
        assert (cpd.beam_id, cpd.block_t0) == (None, None)
        assert cpd.ctx.has_global('V') == cpd.ctx.has_global('W') == (filler is not None), tag

        if two_threads:
            allocator = SlabAllocator('af_rhost') if pinned else None
            (got, snaps, launches) = run_two_threads(cp, cpd, filenames, npre * cpb, int(rng.integers(1, 4)), allocator,
                                                     stream_context, verbose, tag)
        else:
            with stream_context():
                (got, snaps, launches) = run_single_threaded(cp, cpd, filenames, npre * cpb, verbose, tag)

        # Block k is launched by its last postpadding chunk; the chunks after the last
        # processed block are dropped.
        assert (cpd.nt, cpd.chunks_per_block, cpd.chunks_postpadding) == (nt, cpb, p), tag
        assert launches == [cpb * k + cpb + p - 1 for k in range(nproc)], f'{tag}: blocks launched at chunks {launches}'
        assert (cpd.nchunks_put, cpd.nchunks_got, cpd.nblocks_launched, cpd.nchunks_dropped) == \
            (nchunks, nproc * cpb, nproc, nchunks - nproc * cpb), \
            f'{tag}: (put, got, launched, dropped) = {(cpd.nchunks_put, cpd.nchunks_got, cpd.nblocks_launched, cpd.nchunks_dropped)}'
        assert len(got) == nproc * cpb, f'{tag}: got {len(got)} masks'
        # The flag is that of the block launched, also if (with postpadding) a later chunk launched it.
        want = [(True, -1) if (k < npre) else (False, k - npre) for k in range(nproc)]
        assert spy.seen == want, f'{tag}: (is_prelude, iblock) = {spy.seen}, expected {want}'
        cpd.stream.synchronize()

        # The oracle's copy of the chain (filler included) has its own context, one
        # each for the whole sequence, starting at zero.
        oracle = OracleChain(cp, pipeline, cpb)
        for k in range(nproc):
            t0 = ichunk0 * nt + k * cpb * nt
            block = [AssembledChunk.from_msgpack(fn) for fn in filenames[cpb*k : cpb*k + cpb + p]]
            (masks, intensity, rfi_mask) = oracle.launch(*decode_block(block, prescale), beam_id, t0)
            for (j, want) in enumerate(masks):
                _compare(got[k*cpb + j], want, f'{tag} block {k} chunk {j}')

            (s_t0, s_beam, s_intensity, s_mask, s_x, s_V, s_W) = snaps[k]
            assert (s_t0, s_beam) == (t0, beam_id), f'{tag} block {k}: (block_t0, beam_id) = {(s_t0, s_beam)}, expected {(t0, beam_id)}'
            _compare_gpu(cp, s_intensity, intensity, f'{tag} block {k} intensity')
            _compare_gpu(cp, s_mask, rfi_mask, f'{tag} block {k} rfi_mask')
            _compare_gpu(cp, s_x, intensity[:, :, :U], f'{tag} block {k} x')
            if filler is not None:
                _compare_gpu(cp, s_V, oracle.ctx.get_global('V'), f'{tag} block {k} V')
                _compare_gpu(cp, s_W, oracle.ctx.get_global('W'), f'{tag} block {k} W')

    if verbose:
        atomic_print(f'    test_chime_pre_dedisperser: {tag}: ok')


def check_errors(cp, rng):
    """Construction errors, the chunk checks, the partial block (dropped by finish()), the
    latch, and stop()."""

    (nfreq_coarse, nupfreq, nt_coarse, cpb) = (2, 2, 64, 2)
    nfreq = nfreq_coarse * nupfreq
    nt = 16 * nt_coarse
    chain = lambda: Pipeline([RfiMaskExtractor(1, nfreq, nfreq_coarse, cpb * nt, 0)])

    # Construction.
    _expect_raise(ValueError, ChimePreDedisperser, Pipeline([ExamplePythonTransform(1, nfreq, nfreq, cpb * nt, 0)]), 1.0)  # no extractor
    _expect_raise(ValueError, ChimePreDedisperser, Pipeline([RfiMaskExtractor(1, nfreq, nfreq_coarse, cpb * nt, 0, 'other_name')]), 1.0)
    _expect_raise(ValueError, ChimePreDedisperser, Pipeline([RfiMaskExtractor(2, nfreq, nfreq_coarse, cpb * nt, 0)]), 1.0)     # nbeams
    _expect_raise(ValueError, ChimePreDedisperser, Pipeline([RfiMaskExtractor(1, nfreq, nfreq_coarse, cpb * nt, cpb * nt + nt)]), 1.0)  # P > U
    _expect_raise(ValueError, ChimePreDedisperser, chain(), 0.0)                                              # prescale
    _expect_raise(TypeError, ChimePreDedisperser, 'not a chain', 1.0)
    _expect_raise(TypeError, ChimePreDedisperser, chain(), 1.0, stream='not a stream')
    # The device is the chain's: by default, and as a check of an explicit one or a stream's.
    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev > 1:
        other = (cp.cuda.Device().id + 1) % ndev
        with cp.cuda.Device(other):
            s_other = cp.cuda.Stream(non_blocking=True)
            chain_other = chain()
        _expect_raise(ValueError, ChimePreDedisperser, chain(), 1.0, stream=s_other)
        _expect_raise(ValueError, ChimePreDedisperser, chain(), 1.0, cuda_device_id=other)
        assert ChimePreDedisperser(chain_other, 1.0).cuda_device_id == other

    # The arguments after prescale are keyword-only.
    _expect_raise(TypeError, ChimePreDedisperser, chain(), 1.0, None)

    # A context of the caller's: not a context, not allocated, on another device.
    c = chain()
    _expect_raise(TypeError, ChimePreDedisperser, c, 1.0, ctx='not a context')
    _expect_raise(ValueError, ChimePreDedisperser, c, 1.0, ctx=PipelineContext(c))
    if ndev > 1:
        with cp.cuda.Device(other):
            ctx_other = make_context(chain())
        _expect_raise(ValueError, ChimePreDedisperser, chain(), 1.0, ctx=ctx_other)

    chunks = make_chunk_sequence(rng, 3 * cpb, nfreq_coarse, nupfreq, nt_coarse, ichunk0=4 * cpb)
    other = make_chunk_sequence(rng, 1, nfreq_coarse, nupfreq, nt_coarse, ichunk0=4 * cpb + 1, beam_id=8)[0]
    wide = make_chunk_sequence(rng, 1, nfreq_coarse, nupfreq + 1, nt_coarse, ichunk0=4 * cpb)[0]

    # A chunk that does not start at a whole sample: fpga_begin is one count late.
    odd = make_chunk_sequence(rng, 1, nfreq_coarse, nupfreq, nt_coarse, ichunk0=4 * cpb)[0]
    odd.fpga_begin += 1
    odd.fpga_end += 1

    with TempChunkFiles(chunks + [other, wide, odd], rng) as names:
        read = lambda i: AssembledChunk.from_msgpack(names[i])

        # A block must start at a whole sample, since the chain gets its absolute time t0: with
        # a filler or without one.
        G = (1, nfreq, nfreq_coarse, cpb * nt, 0)
        for c in (chain(), Pipeline([RfiMaskExtractor(*G), BonsaiMaskFiller(*G, 1.0e-3, 10.0, 1.0, 1.0, 137)])):
            cpd = ChimePreDedisperser(c, 1.0)
            _expect_raise(ValueError, cpd.put_chunk, read(len(chunks) + 2))
            assert cpd.is_stopped

        # A gap, then the latch: every later call reports the first error.
        cpd = ChimePreDedisperser(chain(), 1.0)
        cpd.put_chunk(read(0))
        _expect_raise(ValueError, cpd.put_chunk, read(2))
        assert cpd.is_stopped
        _expect_raise(RuntimeError, cpd.put_chunk, read(1))
        _expect_raise(RuntimeError, cpd.get_rfimask)
        _expect_raise(RuntimeError, cpd.finish)

        # The prelude flag: it must be the same in all chunks of a block, and can't come back after data.
        for flags in ((True, False), (False, True), (False, False, True), (True, True, False, False, True)):
            cpd = ChimePreDedisperser(chain(), 1.0)
            for (i, flag) in enumerate(flags[:-1]):
                if cpd.put_chunk(read(i), prelude=flag):
                    assert (cpd.get_rfimask() is not None) and (cpd.get_rfimask() is not None)
            _expect_raise(ValueError, cpd.put_chunk, read(len(flags) - 1), prelude=flags[-1])

        # Misaligned first chunk, unless the check is off.
        _expect_raise(ValueError, ChimePreDedisperser(chain(), 1.0).put_chunk, read(1))
        cpd = ChimePreDedisperser(chain(), 1.0, check_alignment=False)
        cpd.put_chunk(read(1))
        cpd.put_chunk(read(2))
        assert cpd.get_rfimask().shape == (nfreq_coarse, nt // 8)

        # A chain whose mask does not have one channel per coarse channel; one whose postpadding
        # is not a whole number of chunks.
        cpd = ChimePreDedisperser(Pipeline([RfiMaskExtractor(1, nfreq, nfreq, cpb * nt, 0)]), 1.0)
        _expect_raise(ValueError, cpd.put_chunk, read(0))
        cpd = ChimePreDedisperser(Pipeline([RfiMaskExtractor(1, nfreq, nfreq_coarse, cpb * nt, 32)]), 1.0)
        _expect_raise(ValueError, cpd.put_chunk, read(0))

        # Another beam; other parameters; the wrong channel count; metadata only; a partial block.
        _expect_raise(ValueError, ChimePreDedisperser(chain(), 1.0).put_chunk, read(len(chunks) + 1))
        cpd = ChimePreDedisperser(chain(), 1.0)
        cpd.put_chunk(read(0))
        _expect_raise(ValueError, cpd.put_chunk, read(len(chunks)))          # beam 8 where 7 is expected
        cpd = ChimePreDedisperser(chain(), 1.0)
        _expect_raise(ValueError, cpd.put_chunk, AssembledChunk.from_msgpack(names[0], metadata_only=True))
        # A partial block is dropped by finish(), not an error; put_chunk() after finish() is.
        cpd = ChimePreDedisperser(chain(), 1.0)
        assert cpd.put_chunk(read(0)) is False
        assert cpd.nchunks_dropped == 0
        cpd.finish()
        assert (cpd.nchunks_dropped, cpd.get_rfimask(), cpd.is_stopped) == (1, None, False)
        _expect_raise(RuntimeError, cpd.put_chunk, read(1))

        # A bad 'out'.
        cpd = ChimePreDedisperser(chain(), 1.0)
        assert cpd.put_chunk(read(0)) is False
        assert cpd.put_chunk(read(1)) is True
        _expect_raise(ValueError, cpd.get_rfimask, out=np.zeros((nfreq_coarse, nt // 8 + 1), dtype=np.uint8))
        _expect_raise(RuntimeError, cpd.get_rfimask)                          # latched by the bad out

        # stop() wakes a consumer parked in get_rfimask().
        cpd = ChimePreDedisperser(chain(), 1.0)
        outcome = []

        def consumer():
            try:
                cpd.get_rfimask()
                outcome.append('returned')
            except RuntimeError:
                outcome.append('raised')

        t = threading.Thread(target=consumer, name='test_cpd_consumer')
        t.start()
        t.join(timeout=0.2)
        assert t.is_alive(), 'the consumer should be blocked with nothing launched'
        cpd.stop()
        t.join(timeout=5.0)
        assert outcome == ['raised'], f'stop() did not wake the consumer: {outcome}'
        assert cpd.is_stopped

        # The context manager stops on exit.
        with ChimePreDedisperser(chain(), 1.0) as cpd:
            cpd.put_chunk(read(0))
        assert cpd.is_stopped
        _expect_raise(RuntimeError, cpd.put_chunk, read(1))


# -------------------------------------------------------------------------------------------------


def test_chime_pre_dedisperser(iteration=0, rng=None, verbose=False):
    """One random stream against the oracle in the module docstring; on iteration 0, also
    every error path."""

    try:
        import cupy as cp
    except ImportError:
        if verbose:
            atomic_print('    test_chime_pre_dedisperser: cupy not available, skipped')
        return

    rng = _default_rng(rng)
    check_run(cp, rng, verbose)

    if iteration == 0:
        check_errors(cp, rng)


# -------------------------------------------------------------------------------------------------
#
# reproduce_rfimask()


def test_reproduce_rfimask(iteration=0, rng=None, verbose=False):
    """reproduce_rfimask() on a short synthetic acquisition, written to a scratch directory as
    chunk_NNNNNNNN.msg files: it runs to the end when the files' saved masks have one channel per
    coarse channel, which is the chain's mask, and raises, rather than hanging, when they have one
    channel per fine channel.

    The second case is the one that can hang: the comparison (the consumer, on the calling thread)
    raises on the first file, while the producer thread is blocked in put_chunk() waiting for
    masks that will never be taken, and only the consumer's cpd.stop() releases it. A watchdog
    turns a hang into a failure."""

    import os
    import shutil
    import sys
    import tempfile

    import cupy as cp
    from .reproduce_rfimask import reproduce_rfimask
    from .test_assembled_chunk import _SCRATCH_DIR

    # An RfiMaskPipeline, with 32 coarse channels (its rule) of 16 fine channels, and a random
    # postpadding of p chunks.
    rng = _default_rng(rng)
    (nfreq_coarse, nupfreq) = (32, 16)
    nfreq = nfreq_coarse * nupfreq
    (nt, cpb) = (1024, int(rng.integers(1, 4)))
    nt_coarse = nt // 16
    p = random_postpadding_chunks(rng, cpb)
    # Enough blocks that the producer blocks in the case that raises. There the consumer takes
    # one mask of block 0 and raises, and the put_chunk() that launches block k waits until
    # every mask of block k-1 is taken: it waits forever at block 1 if a block has two chunks or
    # more, and at block 2 if it has one. With postpadding, block k is launched by block k+1's
    # chunks, and the last block not at all: one block more.
    nlo = (2 if (cpb > 1) else 3) + (1 if (p > 0) else 0)
    nblocks = int(rng.integers(nlo, nlo + 2))
    (nt_unpadded, nt_postpadding) = (cpb * nt, p * nt)
    ichunk0 = cpb * int(rng.integers(0, 1000))

    chunks = make_chunk_sequence(rng, cpb * nblocks, nfreq_coarse, nupfreq, nt_coarse, ichunk0)
    g = (1, nfreq_coarse, nfreq_coarse, nt_unpadded, nt_postpadding)
    chain = Pipeline([RfiMaskPipeline([ExamplePythonTransform(*g, sigma=3.0), RfiMaskExtractor(*g)], nfreq)])

    d = tempfile.mkdtemp(prefix=f'pirate_rrm_{os.getpid()}_', dir=_SCRATCH_DIR)
    try:
        def run(nrfifreq):
            # The files, with saved masks of 'nrfifreq' channels.
            for (k, c) in enumerate(chunks):
                c.nrfifreq = nrfifreq
                c.rfi_mask = rng.integers(0, 256, size=(nrfifreq, nt // 8), dtype=np.uint8)
                with open(os.path.join(d, f'chunk_{ichunk0 + k:08d}.msg'), 'wb') as f:
                    f.write(c.to_msgpack(rng=rng))

            # The file's root keys carry the chain's time geometry; half of the time the
            # arguments repeat it.
            path = os.path.join(d, 'chain.yml')
            chain.write_yaml_file(path)
            geometry = dict(nt_unpadded=nt_unpadded, nt_postpadding=nt_postpadding) if (rng.uniform() < 0.5) else {}
            out = []

            def target():
                try:
                    out.append(reproduce_rfimask(d, path, nthreads=nthreads, gpu=gpu, **geometry))
                except BaseException as e:
                    out.append(e)

            # reproduce_rfimask() prints through atomic_print(), compiled code that writes to
            # file descriptor 1 directly, so sys.stdout cannot catch it.
            (nthreads, gpu) = (int(rng.integers(1, 4)), cp.cuda.Device().id)
            th = threading.Thread(target=target, daemon=True)
            sys.stdout.flush()
            fd1 = os.dup(1)
            try:
                with open(os.devnull, 'w') as null:
                    os.dup2(null.fileno(), 1)
                th.start()
                th.join(timeout=120)
            finally:
                os.dup2(fd1, 1)
                os.close(fd1)
            assert not th.is_alive(), 'test_reproduce_rfimask: reproduce_rfimask() did not return within 120 s'
            return out[0]

        status = run(nfreq_coarse)
        assert status in (0, 2), f'test_reproduce_rfimask: expected exit status 0 or 2, got {status!r}'
        err = run(nfreq)
        assert isinstance(err, ValueError), f'test_reproduce_rfimask: expected a ValueError, got {err!r}'
    finally:
        shutil.rmtree(d, ignore_errors=True)

    if verbose:
        atomic_print(f'    test_reproduce_rfimask: nfreq={nfreq} nt={nt} cpb={cpb} p={p} nblocks={nblocks}: ok')
