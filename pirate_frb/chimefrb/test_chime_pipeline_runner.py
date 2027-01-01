"""Randomized unit tests for ChimePipelineRunner.

Dispatched from ``python -m pirate_frb test --cfrb``.

The chain has a random postpadding of p files (0 half of the time, sometimes more than files_per_chunk = fpch),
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
seed), which the oracle's copy runs too. What the driver adds on top of that -- the ring of raw files on the GPU, the decode
into a column window of the intensity and of the mask, the decode of the postpadding's files for more than one
chunk, the per-file copy out of the mask, the chain's
context, the files dropped at the end -- must change nothing, so every comparison is
BITWISE: the masks, and the chain's output (filled, with a filler) and the filler's globals V and W after every chunk.
A fifth of the chains have no extractor. Then there are no masks, and the rest is compared.
Those GPU arrays are copied in process_chunk(), on the current stream, which must be the class's, and compared at the end. The class
gets its stream in one of three ways drawn at random: a stream passed to
the constructor; no stream passed, the class built inside
'with s:'; or no stream at all (the default stream). Then another stream is current in the calls of put_file(). A race between the class and process_chunk()
cannot be caught reliably at these sizes, so this checks the plumbing (which stream the class
runs on), not the ordering. The files come from test_msgpack_file.py's writer, in sequences
with contiguous fpga_begin.

Also a wiring test of reproduce_rfimask(), the driver behind 'pirate_frb cfrb reproduce_rfimask':
it must return, or raise, rather than hang (test_reproduce_rfimask()).
"""

import contextlib
import gc
import threading
import weakref

import numpy as np

from . import MsgpackFile, MsgpackReader, BonsaiMaskFiller, ChimePipelineRunner, get_file_masks
from ..vibe_coded import ChimeDedisperser, ExamplePythonTransform, PythonTransform, Pipeline, RfiMaskExtractor, RfiMaskPipeline
from ..vibe_coded.testutils import ToyClockTransform, ToyStatefulTransform, make_context, make_params, make_plan, run_batch
from ..core import SlabAllocator
from ..utils import atomic_print
from .test_msgpack_file import FileContents, random_file_data
from .test_msgpack_reader import TempMsgpackFiles
from ..vibe_coded.testutils import default_rng as _default_rng
from ..vibe_coded.utils import pack_rfi_mask


class ToyNothing(PythonTransform):
    """Does nothing."""

    def launch_checked(self, ctx):
        pass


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


def random_postpadding_files(rng, pmax):
    """A random postpadding for a ChimePipelineRunner test, in files: 0 half of the time, and otherwise uniform in 1..pmax."""
    if rng.uniform() < 0.5:
        return 0
    return int(rng.integers(1, pmax + 1))


def random_run_geometry(rng):
    """A random stream for check_run(), returned as (nt_coarse, fpch, p, nfiles).

    It has files of nt = 16*nt_coarse = 1024 or 2048 samples, fpch files per chunk (1..4), p files
    of postpadding (random_postpadding_files(), up to fpch+2), and nfiles files in all: 1 to 3 whole chunks,
    plus, half of the time, a partial chunk of 1 to fpch+p-1 files (which may complete a
    postpadding, or not). The chunks processed are the first (nfiles - p) // fpch, which is 0 in
    some draws."""
    nt_coarse = 64 * int(rng.integers(1, 3))
    fpch = int(rng.integers(1, 5))
    p = random_postpadding_files(rng, fpch + 2)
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

    It has its own context, with the DedispersionPlan 'plan', for the given beam and time of the first sample. 'fpch' is the number of files per
    chunk."""

    def __init__(self, cp, pipeline, plan, fpch, beam_id, initial_t0):
        self.cp = cp
        self.fpch = fpch
        self.chain = pipeline.clone()
        self.ctx = make_context(self.chain, plan, [beam_id], initial_t0)

    def launch(self, intensity, good, ichunk):
        """Launches the chain on one chunk and its postpadding, and returns its output.

        The arrays are numpy (intensity, good) from decode_chunk(). Returns (masks, outputs): the per-file
        masks of the chunk (numpy; an empty list if the chain has no extractor), and a dict of numpy arrays. It has the chain's output with the
        postpadding, 'intensity' (1, nfreq, nt_padded) and 'rfi_mask' (1, nfreq_coarse, nt_padded//32), and the globals 'V' and 'W' if
        there is a mask filler."""
        ctx = self.ctx
        with run_batch(ctx, intensity, pack_rfi_mask(good), ichunk=ichunk) as b:
            self.chain.launch(ctx)
            outputs = {'intensity': b.intensity.get(), 'rfi_mask': b.rfi_mask.get()}
            outputs.update({name: ctx.get_global(name).get() for name in ('V', 'W') if ctx.has_global(name)})
            if not ctx.has_global('extracted_rfi_mask'):
                return ([], outputs)
            mask = ctx.get_global('extracted_rfi_mask').get()[0].view(np.uint8)      # (nfreq_coarse, nt_unpadded/8)
        return (np.split(mask, self.fpch, axis=1), outputs)


def _compare(got, want, tag):
    assert got.shape == want.shape and got.dtype == np.uint8, f'{tag}: got {got.shape} {got.dtype}'
    bad = (got != want)
    assert not bad.any(), f'{tag}: {int(bad.sum())} of {bad.size} mask bytes differ'


def _compare_gpu(cp, got, want, tag):
    """Bitwise, NaN included (a NaN must be the same NaN, in the same place). 'got' is a cupy array."""
    (g, w) = (cp.asnumpy(got), want)
    assert (g.shape, g.dtype) == (w.shape, w.dtype), f'{tag}: got {g.shape} {g.dtype}, want {w.shape} {w.dtype}'
    bad = (g.view(np.uint32) != w.view(np.uint32))
    assert not bad.any(), f'{tag}: {int(bad.sum())} of {bad.size} elements differ'


# -------------------------------------------------------------------------------------------------
#
# Runs


class Recorder:
    """The function process_chunk() of a run, which records what it sees.

    The caller sets 'pipe', and 'ifile', the index of the file in the current call of put_file()."""

    def __init__(self, cp):
        self.cp = cp
        (self.pipe, self.ifile) = (None, None)
        self.launches = []       # the indices of the files which launched a chunk
        self.masks = []          # one list per chunk, from get_file_masks()
        self.snaps = []          # one tuple per chunk (ichunk, t0, beam_ids, intensity, rfi_mask, V, W). The arrays are copied, and not synchronized

    def __call__(self, ichunk, ctx):
        pipe = self.pipe
        assert (ctx is pipe.ctx) and (self.cp.cuda.get_current_stream().ptr == pipe.stream.ptr)
        (V, W) = (ctx.get_global(name).copy() if ctx.has_global(name) else None for name in ('V', 'W'))
        self.launches.append(self.ifile)
        self.snaps.append((ichunk, ctx.t0, ctx.beam_ids, ctx.intensity.copy(), ctx.rfi_mask.copy(), V, W))
        self.masks.append(get_file_masks(ctx, pipe.files_per_chunk) if ctx.has_global('extracted_rfi_mask') else [])


def check_run(cp, rng, verbose):
    """Checks one random stream through one random chain against the oracle.

    The chain is with or without a mask filler, on a stream chosen in one of three ways."""

    (nfreq_coarse, nupfreq) = random_coarse_geometry(rng)
    nfreq = nfreq_coarse * nupfreq
    (nt_coarse, fpch, p, nfiles) = random_run_geometry(rng)
    nt = 16 * nt_coarse
    (U, P) = (fpch * nt, p * nt)
    nproc = max(0, (nfiles - p) // fpch)                # the chunks with their whole postpadding
    ifile0 = fpch * int(rng.integers(0, 1000))
    prescale = float(rng.choice([1.0, 1.0e-4, rng.uniform(0.01, 100.0)]))
    reader = [None, 'af_uhost', 'af_rhost'][int(rng.integers(3))]        # the files are from a MsgpackReader with such an allocator, or read one by one
    beam_id = int(rng.integers(0, 1 << 31))

    # How the class gets its stream (see the module docstring).
    stream_mode = str(rng.choice(['explicit', 'with', 'default']))
    s = cp.cuda.Stream(non_blocking=True) if (stream_mode != 'default') else None

    pipeline = random_chain(rng, nfreq, nfreq_coarse, U, P)
    (filler, dt_sample) = random_filler(rng, pipeline) if (rng.uniform() < 0.5) else (None, None)
    plan = make_plan(1, nfreq, nfreq_coarse, U, dt_sample=dt_sample)
    if filler is not None:
        pipeline = append_filler(pipeline, filler)
    files = make_file_sequence(rng, nfiles, nfreq_coarse, nupfreq, nt_coarse, ifile0, beam_id)
    tag = (f'nfreq={nfreq} nt={nt} fpch={fpch} p={p} nfiles={nfiles} nproc={nproc} prescale={prescale:g}'
           f' reader={reader} stream={stream_mode}'
           f' filler={filler is not None} chain={pipeline!r}')

    chain = pipeline.clone()
    recorder = Recorder(cp)

    with TempMsgpackFiles(files, rng) as filenames:
        if stream_mode == 'explicit':
            pipe = ChimePipelineRunner(chain, plan, prescale, beam_id, ifile0 * nt, recorder, stream=s)
        else:
            with (s if (s is not None) else contextlib.nullcontext()):
                pipe = ChimePipelineRunner(chain, plan, prescale, beam_id, ifile0 * nt, recorder)
        recorder.pipe = pipe
        assert pipe.stream.ptr == (s.ptr if (s is not None) else cp.cuda.get_current_stream().ptr), tag
        assert pipe.cuda_device_id == cp.cuda.Device().id, tag
        assert (pipe.nfreq, pipe.nfreq_coarse, pipe.nt_unpadded, pipe.nt_postpadding, pipe.nt_per_file, pipe.files_per_chunk) == \
            (nfreq, nfreq_coarse, U, P, None, None), tag
        assert (pipe.beam_id, pipe.initial_t0, pipe.nchunks_launched) == (beam_id, ifile0 * nt, 0)
        assert pipe.ctx.has_global('V') == pipe.ctx.has_global('W') == (filler is not None), tag

        with contextlib.nullcontext() if (reader is None) else MsgpackReader(filenames, int(rng.integers(1, 4)), SlabAllocator(reader)) as r:
            for (i, file) in enumerate((MsgpackFile.read(fn) for fn in filenames) if (reader is None) else r):
                recorder.ifile = i
                assert pipe.put_file(file) is None
        pipe.finish()

        # Chunk k is launched by its last postpadding file; the files after the last
        # processed chunk are dropped.
        assert (pipe.nt_per_file, pipe.files_per_chunk, pipe.files_postpadding) == (nt, fpch, p), tag
        assert recorder.launches == [fpch * k + fpch + p - 1 for k in range(nproc)], f'{tag}: chunks launched at files {recorder.launches}'
        assert (pipe.nfiles_put, pipe.nchunks_launched, pipe.nfiles_dropped) == (nfiles, nproc, nfiles - nproc * fpch), \
            f'{tag}: (put, launched, dropped) = {(pipe.nfiles_put, pipe.nchunks_launched, pipe.nfiles_dropped)}'
        pipe.stream.synchronize()

        # The oracle's copy of the chain (filler included) has its own context, one
        # each for the whole sequence, starting at zero.
        oracle = OracleChain(cp, pipeline, plan, fpch, beam_id, ifile0 * nt)
        for k in range(nproc):
            t0 = ifile0 * nt + k * fpch * nt
            chunk = [MsgpackFile.read(fn) for fn in filenames[fpch*k : fpch*k + fpch + p]]      # with the postpadding
            (masks, outputs) = oracle.launch(*decode_chunk(chunk, prescale), k)
            assert len(recorder.masks[k]) == len(masks), tag
            for (j, want) in enumerate(masks):
                _compare(recorder.masks[k][j], want, f'{tag} chunk {k} file {j}')

            (*got_ids, s_intensity, s_mask, s_V, s_W) = recorder.snaps[k]
            assert got_ids == [k, t0, [beam_id]], f'{tag} chunk {k}: (ichunk, t0, beam_ids) = {got_ids}, expected {(k, t0, [beam_id])}'
            _compare_gpu(cp, s_intensity, outputs['intensity'], f'{tag} chunk {k} intensity')
            _compare_gpu(cp, s_mask, outputs['rfi_mask'], f'{tag} chunk {k} rfi_mask')
            if filler is not None:
                _compare_gpu(cp, s_V, outputs['V'], f'{tag} chunk {k} V')
                _compare_gpu(cp, s_W, outputs['W'], f'{tag} chunk {k} W')

    if verbose:
        atomic_print(f'    test_chime_pipeline_runner: {tag}: ok')


def check_errors(cp, rng):
    """Checks the errors that a ChimePipelineRunner raises.

    Covers construction errors, the file checks, the partial chunk (dropped by finish()), the
    latch, and what is freed at the end."""

    (nfreq_coarse, nupfreq, nt_coarse, fpch) = (2, 2, 64, 2)
    nfreq = nfreq_coarse * nupfreq
    nt = 16 * nt_coarse
    chain = lambda: Pipeline([RfiMaskExtractor(make_params(fpch * nt, 0))])

    plan = make_plan(1, nfreq, nfreq_coarse, fpch * nt)
    first = (7, 4 * fpch * nt)          # beam_id and initial_t0 of the files below
    nothing = lambda ichunk, ctx: None
    new = lambda c, x=1.0, first=first, process_chunk=nothing, **kwargs: ChimePipelineRunner(c, plan, x, *first, process_chunk, **kwargs)

    # Construction.
    _expect_raise(ValueError, ChimePipelineRunner, chain(), make_plan(2, nfreq, nfreq_coarse, fpch * nt), 1.0, *first, nothing)           # nbeams
    _expect_raise(RuntimeError, ChimePipelineRunner, chain(), make_plan(1, nfreq, nfreq_coarse, 2 * fpch * nt), 1.0, *first, nothing)     # another chunk length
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

    # The arguments after process_chunk are keyword-only. process_chunk must be a function.
    _expect_raise(TypeError, ChimePipelineRunner, chain(), plan, 1.0, *first, nothing, None)
    _expect_raise(TypeError, new, chain(), process_chunk=None)

    files = make_file_sequence(rng, 3 * fpch, nfreq_coarse, nupfreq, nt_coarse, ifile0=4 * fpch)
    other = make_file_sequence(rng, 1, nfreq_coarse, nupfreq, nt_coarse, ifile0=4 * fpch + 1, beam_id=8)[0]
    wide = make_file_sequence(rng, 1, nfreq_coarse, nupfreq + 1, nt_coarse, ifile0=4 * fpch)[0]

    # A file that does not start at a whole sample: fpga_begin is one count late.
    odd = make_file_sequence(rng, 1, nfreq_coarse, nupfreq, nt_coarse, ifile0=4 * fpch)[0]
    odd.fpga_begin += 1
    odd.fpga_end += 1

    with TempMsgpackFiles(files + [other, wide, odd], rng) as names:
        read = lambda i: MsgpackFile.read(names[i])

        # The first file must start at a whole sample: with a filler or without one.
        G = (1, nfreq, nfreq_coarse, fpch * nt, 0)
        for c in (chain(), Pipeline([RfiMaskExtractor(make_params(*G[3:])), BonsaiMaskFiller(make_params(*G[3:], seed=137), 10.0, 1.0)])):
            pipe = new(c)
            _expect_raise(ValueError, pipe.put_file, read(len(files) + 2))
            _expect_raise(RuntimeError, pipe.put_file, read(0))

        # A gap, then the latch: every later call reports the first error.
        pipe = new(chain())
        pipe.put_file(read(0))
        _expect_raise(ValueError, pipe.put_file, read(2))
        _expect_raise(RuntimeError, pipe.put_file, read(1))
        _expect_raise(RuntimeError, pipe.finish)

        # Misaligned first file, unless the check is off.
        second = (7, first[1] + nt)
        _expect_raise(ValueError, new(chain(), first=second).put_file, read(1))
        pipe = new(chain(), first=second, check_alignment=False)
        pipe.put_file(read(1))
        pipe.put_file(read(2))
        assert pipe.nchunks_launched == 1

        # A chain whose mask does not have one channel per coarse channel; one whose postpadding
        # is not a whole number of files.
        pipe = ChimePipelineRunner(chain(), make_plan(1, nfreq, nfreq, fpch * nt), 1.0, *first, nothing)
        _expect_raise(ValueError, pipe.put_file, read(0))
        pipe = new(Pipeline([RfiMaskExtractor(make_params(fpch * nt, 32))]))
        _expect_raise(ValueError, pipe.put_file, read(0))

        # A first file with another beam id or time than the constructor was told.
        for wrong in ((8, first[1]), second):
            _expect_raise(ValueError, new(chain(), first=wrong).put_file, read(0))

        # Another beam; other parameters; the wrong channel count; metadata only; a partial chunk.
        _expect_raise(ValueError, new(chain()).put_file, read(len(files) + 1))
        pipe = new(chain())
        pipe.put_file(read(0))
        _expect_raise(ValueError, pipe.put_file, read(len(files)))          # beam 8 where 7 is expected
        pipe = new(chain())
        _expect_raise(ValueError, pipe.put_file, MsgpackFile.read(names[0], metadata_only=True))
        # A partial chunk is dropped by finish(), not an error; put_file() after finish() is.
        pipe = new(chain())
        pipe.put_file(read(0))
        assert (pipe.nchunks_launched, pipe.nfiles_dropped) == (0, 0)
        pipe.finish()
        assert (pipe.nfiles_put, pipe.nfiles_dropped) == (1, 1)
        _expect_raise(RuntimeError, pipe.put_file, read(1))

        # get_file_masks(): without an extractor of the default name, and for a number of files that doesn't divide the chunk.
        for c in (Pipeline([ToyNothing(make_params(fpch * nt, 0))]), Pipeline([RfiMaskExtractor(make_params(fpch * nt, 0), 'other_name')])):
            pipe = new(c, process_chunk=lambda ichunk, ctx: get_file_masks(ctx, fpch))
            pipe.put_file(read(0))
            _expect_raise(RuntimeError, pipe.put_file, read(1))
        pipe = new(chain(), process_chunk=lambda ichunk, ctx: get_file_masks(ctx, 5))
        pipe.put_file(read(0))
        _expect_raise(ValueError, pipe.put_file, read(1))

        # An exception in process_chunk() comes out of put_file(), and latches.
        def fail(ichunk, ctx):
            raise KeyError('hello')
        pipe = new(chain(), process_chunk=fail)
        pipe.put_file(read(0))
        _expect_raise(KeyError, pipe.put_file, read(1))
        _expect_raise(RuntimeError, pipe.put_file, read(2))

        # A process_chunk() that refers to the instance: the GPU memory is freed without python's garbage collector, after finish() and after an error.
        gc.collect()
        gc.disable()
        try:
            for bad in (False, True):
                def process_chunk(ichunk, ctx):
                    assert (pipe.ctx is ctx) and not bad
                pipe = new(chain(), process_chunk=process_chunk)
                pipe.put_file(read(0))
                if bad:
                    _expect_raise(AssertionError, pipe.put_file, read(1))
                    pipe._error = None              # (its traceback refers to the instance)
                else:
                    pipe.put_file(read(1))
                    pipe.finish()
                ref = weakref.ref(pipe)
                del pipe
                assert ref() is None, f'a ChimePipelineRunner was not freed ({bad=})'
        finally:
            gc.enable()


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

    In the second case, the exception is on the second thread of reproduce_rfimask(), which compares the masks. A watchdog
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
    # Sometimes more than 4 chunks are processed. Then the exception of a comparison comes out of put_file(), and otherwise at the end.
    nchunks = int(rng.integers(1, 8)) + (1 if (p > 0) else 0)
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
