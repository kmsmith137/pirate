"""Randomized unit tests for ChimePipelineRunner.

Dispatched from ``python -m pirate_frb test --cfrb``.

The chain has a random postpadding of p files (0 half of the time, up to files_per_chunk = fpch),
so chunk k and its postpadding are the files fpch*k ... fpch*k + fpch + p - 1, and the stream
has a random number of files: whole chunks, or a partial chunk at the end, or too few for any
chunk. The oracle is the same chain run WITHOUT the driver: the files of each processed chunk,
its postpadding included, decoded on the CPU (with the same prescale, and the RFI mask from the
CPU's weights, a coarse channel masked wherever any of its fine channels has weight 0),
concatenated along time, run through a second copy of the pipeline, built once for the whole
sequence and launched chunk by chunk with a context of its own (the chain sometimes holds a
ToyStatefulTransform, which keeps state between chunks and changes the intensity and the mask on
every sample, the postpadding included), with the beam id and the chunk's absolute time taken
from the test's own draw (the chain sometimes holds a ToyClockTransform, whose output depends on
both), and its extracted mask sliced per file of the chunk. Half of the chains end with a mask filler (a BonsaiMaskFiller, random parameters and
seed), which the oracle's copy runs too. What the driver adds on top of that -- the staged copies, the decode
into a column window of the intensity and of the mask, the decode of the postpadding a second
time into the next chunk, the chunk-by-chunk handshake, the per-file copy out, the chain's
context, the files dropped at the end -- must change nothing, so every comparison is
BITWISE: the masks, and the chain's output (filled, with a filler) and the filler's globals V and W after every chunk.
A fifth of the chains have no extractor. Then nobody takes masks, and the rest is compared.
Those GPU arrays are copied right after the put_file() that launched the chunk (the one that
returned True), on the CURRENT stream, with no 'with pipe.stream:', and compared at the end; the
next put_file(), which assembles the next chunk in the same arrays, must not have touched them
by then. That is how the class's stream
rule says a consumer should use it, in one of three ways drawn at random: a stream passed to
the constructor and made current around the loop; no stream passed, the class built inside
'with s:'; or no stream at all (the default stream). A race between the class and its consumer
cannot be caught reliably at these sizes, so this checks the plumbing (which stream the class
runs on), not the ordering. The files come from test_msgpack_file.py's writer, in sequences
with contiguous fpga_begin.

A random number of chunks at the start of the stream are put as prelude chunks (none, half of the time), and a
spy at the end of the driver's chain records what ctx.is_prelude and ctx.ichunk are at each launch.

Also a wiring test of reproduce_rfimask(), the driver behind 'pirate_frb cfrb reproduce_rfimask':
it must return, or raise, rather than hang (test_reproduce_rfimask()).
"""

import contextlib
import threading

import numpy as np

from . import (MsgpackFile, MsgpackReader, BonsaiMaskFiller, ChimeDedisperser, ChimePipelineRunner,
               ExamplePythonTransform, PythonTransform, Pipeline, RfiMaskExtractor,
               RfiMaskPipeline)
from .testutils import ToyClockTransform, ToyStatefulTransform, make_context, make_params, make_plan
from ..core import SlabAllocator
from ..utils import atomic_print
from .test_msgpack_file import FileContents, random_file_data
from .test_msgpack_reader import TempMsgpackFiles
from .testutils import default_rng as _default_rng
from .utils import pack_rfi_mask


class ToyChunkSpy(PythonTransform):
    """Appends (ctx.is_prelude, ctx.ichunk) to the list 'seen' in every launch, and does nothing else."""

    def __init__(self, params):
        super().__init__(params)
        self.seen = []

    def launch_checked(self, intensity, rfi_mask, ctx):
        self.seen.append((ctx.is_prelude, ctx.ichunk))


def _expect_raise(exc, f, *args, **kwds):
    try:
        f(*args, **kwds)
    except exc:
        return
    raise AssertionError(f'test_chime_pipeline_runner: expected {exc.__name__} from {f}')


# -------------------------------------------------------------------------------------------------
#
# File sequences


def make_file_sequence(rng, nfiles, nfreq_coarse, nupfreq, nt_coarse, ifile0, beam_id=7,
                       fpga_counts_per_sample=384):
    """A sequence of 'nfiles' files with identical parameters, contiguous in time.

    The first is at absolute file index 'ifile0'. nt_per_packet is 16 (the decode kernels'
    requirement), and the RFI mask, which the driver ignores, is random.

    As in CHIME's data, a sample is missing (data 0 or 255) mostly in all fine channels of its
    coarse channel at once, and rarely in only some of them (test_msgpack_file.random_file_data()),
    which the decode masks in the whole coarse channel. The other samples are in 1..254."""

    nt = 16 * nt_coarse
    nfreq = nfreq_coarse * nupfreq
    files = []
    for c in range(nfiles):
        scales = rng.uniform(0.1, 900.0, size=(nfreq_coarse, nt_coarse)).astype(np.float32)
        offsets = rng.uniform(-7300.0, 7300.0, size=(nfreq_coarse, nt_coarse)).astype(np.float32)
        zero = rng.uniform(size=scales.shape) < 0.2
        scales[zero] = 0.0
        offsets[zero] = 0.0

        data = random_file_data(rng, nfreq_coarse, nupfreq, nt, 0.005, 0.005, 0.05)
        data = data.reshape(nfreq_coarse, nupfreq, nt_coarse, 16)
        data[zero[:, None, :, None].repeat(nupfreq, 1).repeat(16, 3)] = 0
        data = data.reshape(nfreq, nt)

        rfi_mask = rng.integers(0, 256, size=(nfreq_coarse, nt // 8), dtype=np.uint8)
        files.append(FileContents(beam_id=beam_id, nupfreq=nupfreq, nt_per_packet=16,
                                  fpga_counts_per_sample=fpga_counts_per_sample, binning=1,
                                  nfreq_coarse=nfreq_coarse, nt_coarse=nt_coarse,
                                  fpga_begin=(ifile0 + c) * nt * fpga_counts_per_sample,
                                  frame0_nano=123456789, nrfifreq=nfreq_coarse, has_rfi_mask=True,
                                  scales=scales, offsets=offsets, data=data, rfi_mask=rfi_mask))
    return files


def random_postpadding_files(rng, fpch):
    """A random postpadding for a ChimePipelineRunner test, in files.

    It is 0 half of the time, and otherwise uniform in 1..fpch, so that a postpadding as long as the
    chunk (the most the driver allows) is drawn too."""
    if rng.uniform() < 0.5:
        return 0
    return int(rng.integers(1, fpch + 1))


def random_run_geometry(rng):
    """A random stream for check_run(), returned as (nt_coarse, fpch, p, nfiles).

    It has files of nt = 16*nt_coarse = 1024 or 2048 samples, fpch files per chunk (1..4), p files
    of postpadding (random_postpadding_files()), and nfiles files in all: 1 to 3 whole chunks,
    plus, half of the time, a partial chunk of 1 to fpch+p-1 files (which may complete a
    postpadding, or not). The chunks processed are the first (nfiles - p) // fpch, which is 0 in
    some draws."""
    nt_coarse = 64 * int(rng.integers(1, 3))
    fpch = int(rng.integers(1, 5))
    p = random_postpadding_files(rng, fpch)
    nfiles = fpch * int(rng.integers(1, 4))
    if (rng.uniform() < 0.5) and (fpch + p > 1):
        nfiles += int(rng.integers(1, fpch + p))
    return (nt_coarse, fpch, p, nfiles)


def random_coarse_geometry(rng):
    """Draw (nfreq_coarse, nupfreq) for a chain that random_chain() can build.

    With one fine channel per coarse channel, 2, 4 or 32 coarse channels; otherwise 32 (an
    RfiMaskPipeline needs a multiple of 32)."""
    nupfreq = int(rng.choice([1, 2, 16]))
    nfreq_coarse = int(rng.choice([2, 4, 32])) if (nupfreq == 1) else 32
    return (nfreq_coarse, nupfreq)


def random_chain_layout(rng, sub_pipeline):
    """Where random_chain() puts its pieces, returned as (toy, extractor, clock).

    Here, 'toy' is None, 'outer' or 'inner' (a ToyStatefulTransform in the Pipeline, inside the
    RfiMaskPipeline, or none), 'extractor' is None, 'outer' or 'inner', and 'clock' is a bool (a
    ToyClockTransform in the Pipeline, or none). Without a sub-pipeline 'toy' and 'extractor' are
    'outer' or None. The stateful toy is in two thirds of the draws, the clock in half, and there is
    no extractor in a fifth ('pirate_frb dev coverage --cfrb' reports the rates)."""
    places = ['outer', 'inner'] if sub_pipeline else ['outer']
    u = rng.uniform()
    toy = None if (u < 1/3) else places[int(rng.integers(len(places)))]
    extractor = None if (rng.uniform() < 0.2) else str(rng.choice(places))
    clock = bool(rng.uniform() < 0.5)
    return (toy, extractor, clock)


def random_chain(rng, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding):
    """A random chain with one extractor, or in a fifth of the draws none.

    Its geometry is (1, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding). With nfreq == nfreq_coarse, a plain
    Pipeline of an ExamplePythonTransform and the extractor. Otherwise a Pipeline wrapping an
    RfiMaskPipeline (which needs nfreq_coarse to be a multiple of 32) of an ExamplePythonTransform,
    with the extractor inside it or after it. In two thirds of the draws a ToyStatefulTransform
    (testutils), which keeps state between chunks and changes the intensity and the mask on every
    sample, sits at a random position in the Pipeline (before or after the extractor) or in the
    RfiMaskPipeline (random_chain_layout()). Its period is random, 2 to 11. In half of the draws a
    ToyClockTransform (testutils), whose output depends on the launch's beam_id and t0, sits at a
    random position in the Pipeline (where its change to the intensity is visible: inside the
    RfiMaskPipeline it would be discarded)."""

    (toy, extractor, clock) = random_chain_layout(rng, nfreq != nfreq_coarse)
    period = int(rng.integers(2, 12))

    def insert(elements, t):
        k = int(rng.integers(0, len(elements) + 1))
        return elements[:k] + [t] + elements[k:]

    G = (1, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding)
    if nfreq == nfreq_coarse:
        outer = [ExamplePythonTransform(make_params(*G[3:]), sigma=3.0)]
        if extractor is not None:
            outer.append(RfiMaskExtractor(make_params(*G[3:])))
        if toy == 'outer':
            outer = insert(outer, ToyStatefulTransform(make_params(*G[3:]), period))
        if clock:
            outer = insert(outer, ToyClockTransform(make_params(*G[3:])))
        return Pipeline(outer)

    g = (1, nfreq_coarse, nfreq_coarse, nt_unpadded, nt_postpadding)
    inner = [ExamplePythonTransform(make_params(*g[3:]), sigma=3.0)]
    if extractor == 'inner':
        inner.append(RfiMaskExtractor(make_params(*g[3:])))
    if toy == 'inner':
        inner = insert(inner, ToyStatefulTransform(make_params(*g[3:]), period))
    outer = [RfiMaskPipeline(inner)]
    if extractor == 'outer':
        outer.append(RfiMaskExtractor(make_params(*G[3:])))
    if toy == 'outer':
        outer = insert(outer, ToyStatefulTransform(make_params(*G[3:]), period))
    if clock:
        outer = insert(outer, ToyClockTransform(make_params(*G[3:])))
    return Pipeline(outer)


def random_filler(rng, chain):
    """(filler, dt_sample): a BonsaiMaskFiller for the chunk length of 'chain', with random parameters.

    It is meant for a random sample length dt_sample (about 1 ms), and has random timescales, log-uniform in samples -- the
    variance timescale from 4200 samples (var_weight = 0.12, see below) to 10^6, the reweighting
    timescale from 10 to 10^6 (w_clamp from 3.2 down to 3.2e-5) -- so that a few chunks move the
    state, and a random seed of up to 64 bits."""
    dt_sample = float(rng.uniform(0.5e-3, 2.0e-3))
    # The filler needs var_weight = 32 * (dt_sample / tvar)^(2/3) < 0.2, i.e. tvar > 2024 * dt_sample. This must also hold
    # with CHIME's dt_sample = 0.983 ms, up to 1.97 times ours, since test_pipeline_files.py uses the filler
    # with that one.
    tvar = dt_sample * float(np.exp(rng.uniform(np.log(4200.0), np.log(1.0e6))))
    trw = dt_sample * float(np.exp(rng.uniform(np.log(10.0), np.log(1.0e6))))
    seed = max(1, int(rng.integers(0, 1 << 63)) * 2 + int(rng.integers(0, 2)))
    return (BonsaiMaskFiller(make_params(chain.nt_unpadded, chain.nt_postpadding, seed=seed), tvar, trw), dt_sample)


def append_filler(chain, filler):
    """A new Pipeline: a copy of 'chain' (a random_chain()), then 'filler'.

    The filler is the chain's last element, which is where a mask filler goes."""
    return Pipeline(list(chain.clone().transforms) + [filler])


def decode_chunk(files, prescale, reverse=False):
    """A sequence of files decoded on the CPU, concatenated along time.

    Each file is reversed in time first if 'reverse' (a bool, or one bool per file). Returns
    (intensity, good), shapes (1, nfreq, T) float32 and (1, nfreq_coarse, T) bool, T the total
    samples of the files, where a coarse channel is masked wherever any of its fine channels has
    weight 0."""
    reverse = [reverse] * len(files) if isinstance(reverse, bool) else list(reverse)
    (ilist, glist) = ([], [])
    for (c, rev) in zip(files, reverse):
        s = slice(None, None, -1) if rev else slice(None)
        ilist.append(np.asarray(c.decode_intensity(apply_rfimask=False, scale=prescale))[:, s])
        w = np.asarray(c.decode_weights(apply_rfimask=False))[:, s]
        glist.append((w > 0).reshape(c.nfreq_coarse, c.nupfreq, -1).all(axis=1))
    return (np.concatenate(ilist, axis=1)[None], np.concatenate(glist, axis=1)[None])


# -------------------------------------------------------------------------------------------------
#
# The oracle


class OracleChain:
    """The oracle's side of a run: a second copy of the chain, with its own state.

    It has its own context, with the DedispersionPlan 'plan'. 'fpch' is the number of files per
    chunk."""

    def __init__(self, cp, pipeline, plan, fpch):
        self.cp = cp
        self.fpch = fpch
        self.chain = pipeline.clone()
        self.ctx = make_context(self.chain, plan)

    def launch(self, intensity, good, beam_id, t0):
        """Launches the chain on one chunk and its postpadding, and returns its output.

        The arrays are numpy (intensity, good) from decode_chunk(), and the chain is launched with the given
        beam_id and t0 (the absolute index of the chunk's first sample). Returns (masks, intensity,
        rfi_mask): the per-file masks of the chunk (numpy; an empty list if the chain has
        no extractor), and the chain's output with the postpadding, cupy arrays of shapes (1,
        nfreq, nt_padded) and (1, nfreq_coarse, nt_padded//32). The chain's globals are then in
        'ctx'."""
        cp = self.cp
        (gi, gm) = (cp.asarray(intensity), cp.asarray(pack_rfi_mask(good)))
        (self.ctx.beam_ids, self.ctx.t0) = ([beam_id], t0)
        self.ctx.poison_for_test()
        self.chain.launch(gi, gm, self.ctx)
        cp.cuda.get_current_stream().synchronize()
        if not self.ctx.has_global('extracted_rfi_mask'):
            return ([], gi, gm)
        mask = cp.asnumpy(self.ctx.get_global('extracted_rfi_mask'))[0].view(np.uint8)      # (nfreq_coarse, nt_unpadded/8)
        return (np.split(mask, self.fpch, axis=1), gi, gm)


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


def snapshot(cp, pipe):
    """What a consumer sees after the put_file() that launched a chunk.

    Returns (chunk_t0, beam_id, intensity, rfi_mask, V, W), the arrays copied on the current stream and
    not synchronized (the globals V and W are None without a filler). The current stream must be the
    driver's, which is the caller's job (see the module docstring)."""
    assert cp.cuda.get_current_stream().ptr == pipe.stream.ptr, 'snapshot() off the driver\'s stream'
    (V, W) = (pipe.ctx.get_global(name).copy() if pipe.ctx.has_global(name) else None for name in ('V', 'W'))
    return (pipe.chunk_t0, pipe.beam_id, pipe.intensity.copy(), pipe.rfi_mask.copy(), V, W)


def run_single_threaded(cp, pipe, filenames, nprelude, verbose, tag):
    """Runs the driver single-threaded, following the protocol of its class docstring.

    That is, put files until put_file() returns True (it launched a chunk), snapshot the chunk, get
    its masks (if the chain has an extractor), repeat; then finish() and the two trailing Nones. The
    first 'nprelude' files are put as prelude. Returns (masks, snapshots, launches), 'launches' the
    indices of the files whose put_file() returned True."""

    got = []
    snaps = []
    launches = []
    for (i, fn) in enumerate(filenames):
        launched = pipe.put_file(MsgpackFile.read(fn), prelude=(i < nprelude))
        assert isinstance(launched, bool), f'{tag}: put_file() returned {launched!r}'
        if launched:
            launches.append(i)
            snaps.append(snapshot(cp, pipe))
            if pipe.has_rfimask:
                got += [pipe.get_rfimask() for _ in range(pipe.files_per_chunk)]
    pipe.finish()
    if pipe.has_rfimask:
        assert pipe.get_rfimask() is None and pipe.get_rfimask() is None, f'{tag}: expected None after finish()'
    return (got, snaps, launches)


def run_two_threads(cp, pipe, filenames, nprelude, nthreads, allocator, stream_context, verbose, tag):
    """Runs the driver with a producer thread, and the caller's thread as the consumer.

    The producer feeds from a MsgpackReader, and takes a snapshot after each put_file() that
    launched a chunk (the producer thread is where the class's stream rule puts that), inside
    'stream_context' (cupy's current stream is per thread); the caller's thread consumes the masks,
    alternating between a caller-supplied 'out' and the pinned default, until get_rfimask() returns
    None (without an extractor, it does nothing). 'nprelude' and the return value (masks, snapshots,
    launches) are as in run_single_threaded()."""

    failure = []
    snaps = []
    launches = []

    # The current CUDA device is per thread, and a new thread starts on device 0, so the
    # producer selects the test's device before entering a stream that may live on it.
    device = cp.cuda.Device().id

    def producer():
        try:
            with cp.cuda.Device(device), stream_context(), MsgpackReader(filenames, nthreads, allocator) as reader:
                for (i, file) in enumerate(reader):
                    if pipe.put_file(file, prelude=(i < nprelude)):
                        launches.append(i)
                        snaps.append(snapshot(cp, pipe))
            pipe.finish()
        except BaseException as e:
            # An exception from put_file() is already latched, but one from the reader or
            # snapshot() is not: without stop(), the consumer would wait forever.
            failure.append(e)
            pipe.stop(e)

    t = threading.Thread(target=producer, name='test_pipe_producer')
    t.start()
    got = []
    while pipe.has_rfimask:
        if len(got) % 2:
            out = np.zeros((pipe.nfreq_coarse, pipe.nt_per_file // 8), dtype=np.uint8) if pipe.nt_per_file else None
            m = pipe.get_rfimask(out=out) if (out is not None) else pipe.get_rfimask()
            if (m is not None) and (out is not None):
                assert m is out, f'{tag}: out= was not written in place'
        else:
            m = pipe.get_rfimask()
        if m is None:
            break
        got.append(m)
    t.join()
    assert not failure, f'{tag}: the producer raised {failure[0]!r}'
    return (got, snaps, launches)


def check_run(cp, rng, verbose):
    """Checks one random stream through one random chain against the oracle.

    The chain is with or without a mask filler, single-threaded or two-threaded, on a stream chosen
    in one of three ways."""

    (nfreq_coarse, nupfreq) = random_coarse_geometry(rng)
    nfreq = nfreq_coarse * nupfreq
    (nt_coarse, fpch, p, nfiles) = random_run_geometry(rng)
    nt = 16 * nt_coarse
    (U, P) = (fpch * nt, p * nt)
    nproc = max(0, (nfiles - p) // fpch)                # the chunks with their whole postpadding
    ifile0 = fpch * int(rng.integers(0, 1000))
    prescale = float(rng.choice([1.0, 1.0e-4, rng.uniform(0.01, 100.0)]))
    two_threads = bool(rng.uniform() < 0.5)
    pinned = bool(rng.uniform() < 0.5)
    beam_id = int(rng.integers(0, 1 << 31))
    npre = int(rng.integers(1, nproc + 2)) if (rng.uniform() < 0.5) else 0      # prelude chunks

    # How the class gets its stream (see the module docstring), and the context in which the
    # loop runs: the stream's own, or none for the default stream.
    stream_mode = str(rng.choice(['explicit', 'with', 'default']))
    s = cp.cuda.Stream(non_blocking=True) if (stream_mode != 'default') else None
    stream_context = (lambda: s) if (s is not None) else contextlib.nullcontext

    pipeline = random_chain(rng, nfreq, nfreq_coarse, U, P)
    (filler, dt_sample) = random_filler(rng, pipeline) if (rng.uniform() < 0.5) else (None, None)
    plan = make_plan(1, nfreq, nfreq_coarse, U, dt_sample=dt_sample)
    if filler is not None:
        pipeline = append_filler(pipeline, filler)
    files = make_file_sequence(rng, nfiles, nfreq_coarse, nupfreq, nt_coarse, ifile0, beam_id)
    tag = (f'nfreq={nfreq} nt={nt} fpch={fpch} p={p} nfiles={nfiles} nproc={nproc} prescale={prescale:g}'
           f' two_threads={two_threads} pinned={pinned} stream={stream_mode} npre={npre}'
           f' filler={filler is not None} chain={pipeline!r}')

    # The driver's chain has a spy at the end, which the oracle's copy of 'pipeline' doesn't have.
    spy = ToyChunkSpy(pipeline.params)
    chain = Pipeline([pipeline, spy])

    with TempMsgpackFiles(files, rng) as filenames:
        if stream_mode == 'explicit':
            pipe = ChimePipelineRunner(chain, plan, prescale, stream=s)
        else:
            with stream_context():
                pipe = ChimePipelineRunner(chain, plan, prescale)
        assert pipe.has_rfimask == pipe.ctx.has_global('extracted_rfi_mask'), tag
        nmasks = nproc * fpch if pipe.has_rfimask else 0
        assert pipe.stream.ptr == (s.ptr if (s is not None) else cp.cuda.get_current_stream().ptr), tag
        assert pipe.cuda_device_id == cp.cuda.Device().id, tag
        assert (pipe.nfreq, pipe.nfreq_coarse, pipe.nt_unpadded, pipe.nt_postpadding, pipe.nt_per_file, pipe.files_per_chunk) == \
            (nfreq, nfreq_coarse, U, P, None, None), tag
        assert (pipe.beam_id, pipe.chunk_t0) == (None, None)
        assert pipe.ctx.has_global('V') == pipe.ctx.has_global('W') == (filler is not None), tag

        if two_threads:
            allocator = SlabAllocator('af_rhost') if pinned else None
            (got, snaps, launches) = run_two_threads(cp, pipe, filenames, npre * fpch, int(rng.integers(1, 4)), allocator,
                                                     stream_context, verbose, tag)
        else:
            with stream_context():
                (got, snaps, launches) = run_single_threaded(cp, pipe, filenames, npre * fpch, verbose, tag)

        # Chunk k is launched by its last postpadding file; the files after the last
        # processed chunk are dropped.
        assert (pipe.nt_per_file, pipe.files_per_chunk, pipe.files_postpadding) == (nt, fpch, p), tag
        assert launches == [fpch * k + fpch + p - 1 for k in range(nproc)], f'{tag}: chunks launched at files {launches}'
        assert (pipe.nfiles_put, pipe.nfiles_got, pipe.nchunks_launched, pipe.nfiles_dropped) == \
            (nfiles, nmasks, nproc, nfiles - nproc * fpch), \
            f'{tag}: (put, got, launched, dropped) = {(pipe.nfiles_put, pipe.nfiles_got, pipe.nchunks_launched, pipe.nfiles_dropped)}'
        assert len(got) == nmasks, f'{tag}: got {len(got)} masks'
        # The flag is that of the chunk launched, also if (with postpadding) a later file launched it.
        want = [(True, -1) if (k < npre) else (False, k - npre) for k in range(nproc)]
        assert spy.seen == want, f'{tag}: (is_prelude, ichunk) = {spy.seen}, expected {want}'
        pipe.stream.synchronize()

        # The oracle's copy of the chain (filler included) has its own context, one
        # each for the whole sequence, starting at zero.
        oracle = OracleChain(cp, pipeline, plan, fpch)
        for k in range(nproc):
            t0 = ifile0 * nt + k * fpch * nt
            chunk = [MsgpackFile.read(fn) for fn in filenames[fpch*k : fpch*k + fpch + p]]      # with the postpadding
            (masks, intensity, rfi_mask) = oracle.launch(*decode_chunk(chunk, prescale), beam_id, t0)
            for (j, want) in enumerate(masks):
                _compare(got[k*fpch + j], want, f'{tag} chunk {k} file {j}')

            (s_t0, s_beam, s_intensity, s_mask, s_V, s_W) = snaps[k]
            assert (s_t0, s_beam) == (t0, beam_id), f'{tag} chunk {k}: (chunk_t0, beam_id) = {(s_t0, s_beam)}, expected {(t0, beam_id)}'
            _compare_gpu(cp, s_intensity, intensity, f'{tag} chunk {k} intensity')
            _compare_gpu(cp, s_mask, rfi_mask, f'{tag} chunk {k} rfi_mask')
            if filler is not None:
                _compare_gpu(cp, s_V, oracle.ctx.get_global('V'), f'{tag} chunk {k} V')
                _compare_gpu(cp, s_W, oracle.ctx.get_global('W'), f'{tag} chunk {k} W')

    if verbose:
        atomic_print(f'    test_chime_pipeline_runner: {tag}: ok')


def check_errors(cp, rng):
    """Checks the errors that a ChimePipelineRunner raises, and its shutdown.

    Covers construction errors, the file checks, the partial chunk (dropped by finish()), the
    latch, and stop()."""

    (nfreq_coarse, nupfreq, nt_coarse, fpch) = (2, 2, 64, 2)
    nfreq = nfreq_coarse * nupfreq
    nt = 16 * nt_coarse
    chain = lambda: Pipeline([RfiMaskExtractor(make_params(fpch * nt, 0))])

    plan = make_plan(1, nfreq, nfreq_coarse, fpch * nt)
    new = lambda c, x=1.0, **kwargs: ChimePipelineRunner(c, plan, x, **kwargs)

    # Construction.
    _expect_raise(ValueError, ChimePipelineRunner, chain(), make_plan(2, nfreq, nfreq_coarse, fpch * nt), 1.0)           # nbeams
    _expect_raise(RuntimeError, ChimePipelineRunner, chain(), make_plan(1, nfreq, nfreq_coarse, 2 * fpch * nt), 1.0)     # another chunk length
    _expect_raise(ValueError, new, Pipeline([RfiMaskExtractor(make_params(fpch * nt, fpch * nt + nt))]))            # P > U
    _expect_raise(ValueError, new, chain(), 0.0)                                              # prescale
    _expect_raise(TypeError, new, 'not a chain')
    _expect_raise(TypeError, new, chain(), stream='not a stream')
    # The device is the current one by default. A stream must be on the same one.
    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev > 1:
        other = (cp.cuda.Device().id + 1) % ndev
        with cp.cuda.Device(other):
            s_other = cp.cuda.Stream(non_blocking=True)
            assert new(chain()).cuda_device_id == other
        _expect_raise(ValueError, new, chain(), stream=s_other)
        pipe = new(chain(), stream=s_other, cuda_device_id=other)
        assert pipe.cuda_device_id == pipe.ctx.cuda_device_id == pipe.chain.cuda_device_id == other

    # The arguments after prescale are keyword-only.
    _expect_raise(TypeError, ChimePipelineRunner, chain(), plan, 1.0, None)

    # Without an extractor of the default name, there are no masks to take.
    for c in (Pipeline([ToyChunkSpy(make_params(fpch * nt, 0))]),
              Pipeline([RfiMaskExtractor(make_params(fpch * nt, 0), 'other_name')])):
        pipe = new(c)
        assert not pipe.has_rfimask
        _expect_raise(RuntimeError, pipe.get_rfimask)

    files = make_file_sequence(rng, 3 * fpch, nfreq_coarse, nupfreq, nt_coarse, ifile0=4 * fpch)
    other = make_file_sequence(rng, 1, nfreq_coarse, nupfreq, nt_coarse, ifile0=4 * fpch + 1, beam_id=8)[0]
    wide = make_file_sequence(rng, 1, nfreq_coarse, nupfreq + 1, nt_coarse, ifile0=4 * fpch)[0]

    # A file that does not start at a whole sample: fpga_begin is one count late.
    odd = make_file_sequence(rng, 1, nfreq_coarse, nupfreq, nt_coarse, ifile0=4 * fpch)[0]
    odd.fpga_begin += 1
    odd.fpga_end += 1

    with TempMsgpackFiles(files + [other, wide, odd], rng) as names:
        read = lambda i: MsgpackFile.read(names[i])

        # A chunk must start at a whole sample, since the chain gets its absolute time t0: with
        # a filler or without one.
        G = (1, nfreq, nfreq_coarse, fpch * nt, 0)
        for c in (chain(), Pipeline([RfiMaskExtractor(make_params(*G[3:])), BonsaiMaskFiller(make_params(*G[3:], seed=137), 10.0, 1.0)])):
            pipe = new(c)
            _expect_raise(ValueError, pipe.put_file, read(len(files) + 2))
            assert pipe.is_stopped

        # A gap, then the latch: every later call reports the first error.
        pipe = new(chain())
        pipe.put_file(read(0))
        _expect_raise(ValueError, pipe.put_file, read(2))
        assert pipe.is_stopped
        _expect_raise(RuntimeError, pipe.put_file, read(1))
        _expect_raise(RuntimeError, pipe.get_rfimask)
        _expect_raise(RuntimeError, pipe.finish)

        # The prelude flag: it must be the same in all files of a chunk, and can't come back after data.
        for flags in ((True, False), (False, True), (False, False, True), (True, True, False, False, True)):
            pipe = new(chain())
            for (i, flag) in enumerate(flags[:-1]):
                if pipe.put_file(read(i), prelude=flag):
                    assert (pipe.get_rfimask() is not None) and (pipe.get_rfimask() is not None)
            _expect_raise(ValueError, pipe.put_file, read(len(flags) - 1), prelude=flags[-1])

        # Misaligned first file, unless the check is off.
        _expect_raise(ValueError, new(chain()).put_file, read(1))
        pipe = new(chain(), check_alignment=False)
        pipe.put_file(read(1))
        pipe.put_file(read(2))
        assert pipe.get_rfimask().shape == (nfreq_coarse, nt // 8)

        # A chain whose mask does not have one channel per coarse channel; one whose postpadding
        # is not a whole number of files.
        pipe = ChimePipelineRunner(chain(), make_plan(1, nfreq, nfreq, fpch * nt), 1.0)
        _expect_raise(ValueError, pipe.put_file, read(0))
        pipe = new(Pipeline([RfiMaskExtractor(make_params(fpch * nt, 32))]))
        _expect_raise(ValueError, pipe.put_file, read(0))

        # Another beam; other parameters; the wrong channel count; metadata only; a partial chunk.
        _expect_raise(ValueError, new(chain()).put_file, read(len(files) + 1))
        pipe = new(chain())
        pipe.put_file(read(0))
        _expect_raise(ValueError, pipe.put_file, read(len(files)))          # beam 8 where 7 is expected
        pipe = new(chain())
        _expect_raise(ValueError, pipe.put_file, MsgpackFile.read(names[0], metadata_only=True))
        # A partial chunk is dropped by finish(), not an error; put_file() after finish() is.
        pipe = new(chain())
        assert pipe.put_file(read(0)) is False
        assert pipe.nfiles_dropped == 0
        pipe.finish()
        assert (pipe.nfiles_dropped, pipe.get_rfimask(), pipe.is_stopped) == (1, None, False)
        _expect_raise(RuntimeError, pipe.put_file, read(1))

        # A bad 'out'.
        pipe = new(chain())
        assert pipe.put_file(read(0)) is False
        assert pipe.put_file(read(1)) is True
        _expect_raise(ValueError, pipe.get_rfimask, out=np.zeros((nfreq_coarse, nt // 8 + 1), dtype=np.uint8))
        _expect_raise(RuntimeError, pipe.get_rfimask)                          # latched by the bad out

        # stop() wakes a consumer parked in get_rfimask().
        pipe = new(chain())
        outcome = []

        def consumer():
            try:
                pipe.get_rfimask()
                outcome.append('returned')
            except RuntimeError:
                outcome.append('raised')

        t = threading.Thread(target=consumer, name='test_pipe_consumer')
        t.start()
        t.join(timeout=0.2)
        assert t.is_alive(), 'the consumer should be blocked with nothing launched'
        pipe.stop()
        t.join(timeout=5.0)
        assert outcome == ['raised'], f'stop() did not wake the consumer: {outcome}'
        assert pipe.is_stopped

        # The context manager stops on exit.
        with new(chain()) as pipe:
            pipe.put_file(read(0))
        assert pipe.is_stopped
        _expect_raise(RuntimeError, pipe.put_file, read(1))


# -------------------------------------------------------------------------------------------------


def test_chime_pipeline_runner(iteration=0, rng=None, verbose=False):
    """One random stream against the oracle in the module docstring.

    On iteration 0, also every error path."""

    try:
        import cupy as cp
    except ImportError:
        if verbose:
            atomic_print('    test_chime_pipeline_runner: cupy not available, skipped')
        return

    rng = _default_rng(rng)
    check_run(cp, rng, verbose)

    if iteration == 0:
        check_errors(cp, rng)


# -------------------------------------------------------------------------------------------------
#
# reproduce_rfimask()


def test_reproduce_rfimask(iteration=0, rng=None, verbose=False):
    """Tests reproduce_rfimask() on a short synthetic acquisition.

    The acquisition is written to a scratch directory as chunk_NNNNNNNN.msg files. reproduce_rfimask()
    runs to the end when the files' saved masks have one channel per coarse channel, which is the
    chain's mask, and raises, rather than hanging, when they have one channel per fine channel. It
    also refuses a chain without RfiMaskExtractor.

    The second case is the one that can hang: the comparison (the consumer, on the calling thread)
    raises on the first file, while the producer thread is blocked in put_file() waiting for
    masks that will never be taken, and only the consumer's pipe.stop() releases it. A watchdog
    turns a hang into a failure."""

    import os
    import shutil
    import sys
    import tempfile

    import cupy as cp
    from .reproduce_rfimask import reproduce_rfimask
    from .test_msgpack_file import _SCRATCH_DIR

    # An RfiMaskPipeline, with 32 coarse channels (its rule) of 16 fine channels, and a random
    # postpadding of p files.
    rng = _default_rng(rng)
    (nfreq_coarse, nupfreq) = (32, 16)
    nfreq = nfreq_coarse * nupfreq
    (nt, fpch) = (1024, int(rng.integers(1, 4)))
    nt_coarse = nt // 16
    p = random_postpadding_files(rng, fpch)
    # Enough chunks that the producer blocks in the case that raises. There the consumer takes
    # one mask of chunk 0 and raises, and the put_file() that launches chunk k waits until
    # every mask of chunk k-1 is taken: it waits forever at chunk 1 if a chunk has two files or
    # more, and at chunk 2 if it has one. With postpadding, chunk k is launched by chunk k+1's
    # files, and the last chunk not at all: one chunk more.
    nlo = (2 if (fpch > 1) else 3) + (1 if (p > 0) else 0)
    nchunks = int(rng.integers(nlo, nlo + 2))
    (nt_unpadded, nt_postpadding) = (fpch * nt, p * nt)
    ifile0 = fpch * int(rng.integers(0, 1000))

    files = make_file_sequence(rng, fpch * nchunks, nfreq_coarse, nupfreq, nt_coarse, ifile0)
    g = (1, nfreq_coarse, nfreq_coarse, nt_unpadded, nt_postpadding)
    params = make_params(*g[3:])
    chain = RfiMaskPipeline([ExamplePythonTransform(params, sigma=3.0), RfiMaskExtractor(params)])

    d = tempfile.mkdtemp(prefix=f'pirate_rrm_{os.getpid()}_', dir=_SCRATCH_DIR)
    try:
        def run(nrfifreq, chain):
            # The files, with saved masks of 'nrfifreq' channels.
            for (k, c) in enumerate(files):
                c.nrfifreq = nrfifreq
                c.rfi_mask = rng.integers(0, 256, size=(nrfifreq, nt // 8), dtype=np.uint8)
                with open(os.path.join(d, f'chunk_{ifile0 + k:08d}.msg'), 'wb') as f:
                    f.write(c.to_msgpack(rng=rng))

            # The transforms before the extractor are run, and those after it are not: a search would be refused.
            path = os.path.join(d, 'p.yml')
            Pipeline([RfiMaskPipeline([ExamplePythonTransform(params, sigma=5.0)]), chain,
                      ChimeDedisperser(params, unweighted_dd_variance=False)]).write_yaml_file(path)
            out = []

            def target():
                try:
                    out.append(reproduce_rfimask(d, path, nthreads=nthreads, gpu=gpu))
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

        status = run(nfreq_coarse, chain)
        assert status in (0, 2), f'test_reproduce_rfimask: expected exit status 0 or 2, got {status!r}'
        err = run(nfreq, chain)
        assert isinstance(err, ValueError), f'test_reproduce_rfimask: expected a ValueError, got {err!r}'
        err = run(nfreq_coarse, RfiMaskPipeline([ExamplePythonTransform(params, sigma=3.0)]))
        assert isinstance(err, ValueError) and ('p.yml: the pipeline has no RfiMaskExtractor' in str(err)), \
            f'test_reproduce_rfimask: expected a ValueError about the missing extractor, got {err!r}'
    finally:
        shutil.rmtree(d, ignore_errors=True)

    if verbose:
        atomic_print(f'    test_reproduce_rfimask: nfreq={nfreq} nt={nt} fpch={fpch} p={p} nchunks={nchunks}: ok')
