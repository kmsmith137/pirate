"""The 'pirate_frb cfrb reproduce_rfimask' subcommand: reproduce an acquisition's saved RFI masks.

It runs the RFI removal of a pipeline file on the acquisition, on the GPU, with ChimePipelineRunner, and
compares the mask with the one the CHIME L1 server saved in real time.

The GPU counterpart of misc/chimefrb/01-reproduce-rfimask.py, which does the same with the
old code, and whose file rules and report format this follows so that the two read side by
side: the files must be consecutive, they are trimmed at either end to whole chunks aligned
the way the L1 server aligned them, and the result is the fraction of mask samples in each
of the four (saved, new) x (masked, unmasked) combinations. With postpadding, the last chunk
is not processed, since it has none (see ChimePipelineRunner): its
files are listed, and not compared.
"""

import os
import queue
import re
import threading
import time

import numpy as np

from ..utils import atomic_print


# The L1 server's 'intensity_prescale' (ch_frb_l1/l1_configs/l1_production_8beam.yaml), for
# the reminder at the end of the report.
REALTIME_PRESCALE = 1.0e-4

_FILENAME_RE = re.compile(r'^chunk_(\d{8})\.msg$')


def list_msgpack_files(acqdir):
    """Sorted (name, ifile) pairs for the chunk_NNNNNNNN.msg files in 'acqdir'. ifile is the number in the filename.

    Raises ValueError if there are none, or if any ifile is skipped: a gap would silently shift
    every later chunk boundary, so it is refused rather than papered over."""

    if not os.path.isdir(acqdir):
        raise ValueError(f'{acqdir} is not a directory')

    pairs = []
    for name in sorted(os.listdir(acqdir)):
        m = _FILENAME_RE.match(name)
        if m:
            pairs.append((name, int(m.group(1))))
    if not pairs:
        raise ValueError(f'no chunk_NNNNNNNN.msg files in {acqdir}')

    for ((n0, i0), (n1, i1)) in zip(pairs[:-1], pairs[1:]):
        if i1 != i0 + 1:
            raise ValueError(f'files are not consecutive: {n0} is followed by {n1}'
                             f' ({i1 - i0 - 1} file(s) missing)')
    return pairs


def trim_to_chunks(pairs, files_per_chunk, nfiles=0, quiet=False):
    """Drop the files at either end that do not belong to a complete, aligned chunk.

    A chunk is 'files_per_chunk' files, aligned to ifile % files_per_chunk == 0 (the L1
    server's alignment). Prints what was dropped (unless 'quiet'). 'nfiles', if nonzero, then keeps
    only the first that many (a multiple of files_per_chunk)."""

    n = files_per_chunk
    starts = [k for (k, (_, i)) in enumerate(pairs) if i % n == 0]
    ends = [k for (k, (_, i)) in enumerate(pairs) if i % n == n - 1]
    if (not starts) or (not ends) or (ends[-1] < starts[0]):
        raise ValueError(f'no complete chunk: need {n} consecutive files, the first with ifile % {n} == 0 (ifile is the number in the filename)')

    (k0, k1) = (starts[0], ends[-1] + 1)
    for (where, dropped) in (('start', pairs[:k0]), ('end', pairs[k1:])):
        if dropped and not quiet:
            atomic_print(f'Trimmed {len(dropped)} file(s) at the {where}, to align with the'
                         f' chunks of {n} files: ' + ' '.join(name for (name, _) in dropped))

    kept = pairs[k0:k1]
    if nfiles:
        if nfiles % n:
            raise ValueError(f'--nfiles must be a multiple of files_per_chunk = {n}')
        kept = kept[:nfiles]
    return kept


def _unpack(packed):
    """(nchannels, nt/8) packed bytes -> (nchannels, nt) bool, LSB-first, True = unmasked."""
    return np.unpackbits(packed, axis=1, bitorder='little').astype(bool)


def _rfi_removal(filename):
    """The beginning of the Pipeline in a file, up to the transform that has the RfiMaskExtractor whose mask ChimePipelineRunner.get_rfimask() returns."""

    from ..vibe_coded import Pipeline, RfiMaskExtractor

    def has_extractor(t):
        return (isinstance(t, RfiMaskExtractor) and (t.array_name == RfiMaskExtractor.DEFAULT_ARRAY_NAME)) or \
            any(has_extractor(x) for x in getattr(t, 'transforms', ()))

    pipeline = Pipeline.read_yaml_file(filename)
    for (i, t) in enumerate(pipeline.transforms):
        if has_extractor(t):
            return Pipeline(pipeline.transforms[:i+1])
    raise ValueError(f"{filename}: the pipeline has no RfiMaskExtractor (with the default array_name), so there is no RFI mask to compare. Add"
                     f" one at the point where the mask is to be taken")


def reproduce_rfimask(acqdir, pipeline_file, prescale=1.0, nfiles=0, nthreads=4, gpu=0, pinned=False, verbose=False):
    """Run the comparison; returns the exit status (0 identical, 2 different).

    Only the transforms up to the one with the RfiMaskExtractor are run. The files of the last chunk are not compared if the pipeline has
    postpadding."""

    from . import MsgpackFile, MsgpackReader, ChimePipelineRunner
    from .ChimeOfflineDedisperser import SECONDS_PER_FPGA_COUNT
    from ..vibe_coded.utils import check_no_search, make_placeholder_plan
    from ..core import SlabAllocator

    pairs = list_msgpack_files(acqdir)

    # The first file's header fixes the length of a file, the channel counts and the sample length,
    # which the chain is initialized for: the RFI mask has one channel per coarse channel. Every later
    # file must match (ChimePipelineRunner checks).
    md = MsgpackFile.read(os.path.join(acqdir, pairs[0][0]), metadata_only=True)

    chain = _rfi_removal(pipeline_file)
    check_no_search(chain, pipeline_file)
    (nt_unpadded, nt_postpadding) = (chain.nt_unpadded, chain.nt_postpadding)
    plan = make_placeholder_plan(1, md.nfreq, md.nfreq_coarse, nt_unpadded, time_sample_ms=1.0e3*md.fpga_counts_per_sample*SECONDS_PER_FPGA_COUNT)
    if nt_unpadded % md.nt:
        raise ValueError(f'the chunk length {nt_unpadded} is not a multiple of the length of a file, {md.nt}')
    files_per_chunk = nt_unpadded // md.nt

    pairs = trim_to_chunks(pairs, files_per_chunk, nfiles)
    names = [name for (name, _) in pairs]
    paths = [os.path.join(acqdir, name) for name in names]
    atomic_print(f'Using {len(names)} files ({len(names) // files_per_chunk} chunks of {nt_unpadded}'
                 f' samples): {names[0]} .. {names[-1]}')
    atomic_print(f'Chain: the first {len(chain.transforms)} transform(s) of {pipeline_file} at (nbeams, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding) = (1,'
                 f' {md.nfreq}, {md.nfreq_coarse}, {nt_unpadded}, {nt_postpadding}), {files_per_chunk}'
                 f' files per chunk, of {md.nt} samples each')
    if nt_postpadding > 0:
        atomic_print(f'Each chunk is processed with the {nt_postpadding} samples after it, so the last chunk'
                     f' ({files_per_chunk} files) is not processed')

    # A non-blocking stream of its own, so that the driver's work is not ordered with
    # anything else on the GPU (the default stream would be). Nothing here reads the driver's
    # GPU arrays, so no other code needs to know which stream it is.
    import cupy as cp
    with cp.cuda.Device(gpu):
        stream = cp.cuda.Stream(non_blocking=True)
    first = MsgpackFile.read(paths[0], metadata_only=True)
    pipe = ChimePipelineRunner(chain, plan, prescale, first.beam_id, first.fpga_begin // first.fpga_counts_per_sample,
                               process_chunk=lambda ichunk, ctx: None, stream=stream, cuda_device_id=gpu)

    # The producer: reads the files and puts them into the driver, passing each file's saved mask to the
    # consumer through a queue (the MsgpackFile itself is dropped once put_file() returns).
    saved_masks = queue.Queue()
    producer_error = []

    def producer():
        try:
            allocator = SlabAllocator('af_rhost') if pinned else None
            with MsgpackReader(paths, nthreads, allocator) as reader:
                for file in reader:
                    if not file.has_rfi_mask:
                        raise ValueError(f'{file.filename}: no RFI mask saved (nrfifreq={file.nrfifreq});'
                                         f' the L1 server that wrote this acquisition was not saving masks')
                    saved_masks.put(np.array(file.rfi_mask))
                    pipe.put_file(file)
            pipe.finish()
        except BaseException as e:
            producer_error.append(e)
            pipe.stop(e)

    t0 = time.time()
    thread = threading.Thread(target=producer, name='reproduce_rfimask_producer')
    thread.start()

    # The consumer: one mask per file, against the saved one. counts[saved][new], 1 = unmasked.
    counts = np.zeros((2, 2), dtype=np.int64)
    disagreements = []
    nfiles_done = 0
    try:
        while True:
            new = pipe.get_rfimask()
            if new is None:
                break
            saved = saved_masks.get()
            if np.shape(saved) != np.shape(new):
                raise ValueError(f'{names[nfiles_done]}: the saved mask has shape {np.shape(saved)}, but the'
                                 f' chain\'s extractor gives {np.shape(new)}, one channel per coarse channel'
                                 f' (the file has nrfifreq={np.shape(saved)[0]})')
            (s, n) = (_unpack(saved), _unpack(new))
            n11 = int(np.count_nonzero(s & n))
            n10 = int(np.count_nonzero(s & ~n))
            n01 = int(np.count_nonzero(~s & n))
            n00 = s.size - n11 - n10 - n01
            counts += np.array([[n00, n01], [n10, n11]], dtype=np.int64)

            name = names[nfiles_done]
            if n10 + n01:
                nrows = int(np.count_nonzero((s != n).all(axis=1)))
                disagreements.append((name, n10 + n01, nrows))
            nfiles_done += 1
            if verbose:
                atomic_print(f'    {name}: {n10 + n01} samples disagree, unmasked fraction saved'
                             f' {s.mean():.4f} new {n.mean():.4f}')
            elif nfiles_done % 200 == 0:
                atomic_print(f'    {nfiles_done} / {len(names)} files, {time.time() - t0:.0f} s')
    except BaseException as e:
        # Wake the producer, which may be blocked in put_file() waiting for masks that this
        # thread will no longer take: without this, join() below would wait forever.
        pipe.stop(e)
        raise
    finally:
        thread.join()
    run_time = time.time() - t0

    if producer_error:
        raise producer_error[0]
    # The files whose chunk was not processed (the last chunk, with postpadding) have no mask.
    ndropped = pipe.nfiles_dropped
    if nfiles_done + ndropped != len(names):
        raise RuntimeError(f'got {nfiles_done} masks for {len(names)} files, of which {ndropped} were dropped')
    ncompared = len(names) - ndropped

    total = float(counts.sum())
    lines = [f'Compared {ncompared} files ({ncompared // files_per_chunk} chunks), {int(total)} mask'
             f' samples, run time {run_time:.0f} s']
    if ndropped:
        lines.append(f'  Not compared: the last {ndropped} file(s), whose chunk has no postpadding: '
                     + ' '.join(names[ncompared:]))
    for (label, c) in (('Unmasked in both saved files and new run  ', counts[1, 1]),
                       ('Masked in both saved files and new run    ', counts[0, 0]),
                       ('Unmasked in saved files, masked in new run', counts[1, 0]),
                       ('Masked in saved files, unmasked in new run', counts[0, 1])):
        lines.append(f'  {label} = {100.0 * c / total:11.6f}%  ({c} samples)')

    if not disagreements:
        lines.append('  The masks are identical.')
    else:
        lines.append(f'  The masks differ in {len(disagreements)} of {ncompared} files.')
        listed = disagreements if len(disagreements) <= 10 else sorted(disagreements, key=lambda x: -x[1])[:10]
        for (name, nsamples, nrows) in listed:
            lines.append(f'    {name}: {nsamples} samples, of which {nrows * md.nt} whole {md.nt}-sample rows')
        if len(disagreements) > 10:
            lines.append('    (the 10 worst; -v lists every file)')
        lines.append('  (Whole rows point at std_dev_clipper decisions, scattered samples at intensity_clippers or detrenders.)')

    lines.append('')
    lines.append(f'prescale used in this run: {prescale:g}  (the real-time pipeline used'
                 f' intensity_prescale = {REALTIME_PRESCALE:g})')
    atomic_print('\n'.join(lines))

    return 0 if not disagreements else 2
