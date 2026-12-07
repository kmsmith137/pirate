#!/usr/bin/env python3
"""Compare pirate's front end with the old CHIME pipeline's, on real data, through the run
directories of 02-run-oldpipe.py.

    misc/chimefrb/03-compare-frontend.py <rundir> [<rundir> ...] [--prescale-after-decode]
            [--seed N] [--gpu G] [-j J] [-v]

    rundir   one beam's run directory of 02-run-oldpipe.py, e.g.
             /scratch/oldpipe_runs/frb_B0458+46_2026-07-08-10-56/beam_2121

Pirate's front end is ChimePreDedisperser with a GpuMaskFillingKernel: files -> decode
(x prescale) -> RFI chain -> mask filler. It is run on exactly the files of the run (its
files.txt), in the same order, so that pirate's block k is bonsai's chunk k. The chain is built
from the run's RFI json and the filler from its bonsai config (the files named in the manifest,
which must still have the manifest's sha256), with the run's prescale. The first file must start
at the manifest's time reference, and be from its beam.

Three comparisons, each with its tolerance (the constants below say why):

  masks    every file's mask, as the chain's RfiMaskExtractor packs it, against the mask the L1
           server saved in the file, as 'pirate_frb cfrb reproduce_rfimask' does: identical, or
           which blocks and coarse channels differ (-v lists them as they come).

  filler   the mask filler's state after every block, against bonsai's (filler.npy), and the
           variance record entry computed from it (variance_record_from_state()). W exactly;
           V and the record to a relative TOL_V. Channels whose mask has differed from the
           saved one in some block so far are judged and reported separately: from that block
           on, the two fillers had different inputs. (The old chain's own masks are not in the
           run directory, so a block where only the OLD chain misses the saved mask goes
           unrecognized, and shows as a V difference; 01-reproduce-rfimask.py finds those.)

  chain    for each chunk dumped with 02-run-oldpipe.py --dump-chunks, the chain's final 16K
           output against bonsai's input (input_c<k>.npy): the weights exactly, the intensity
           at samples unmasked in both to the detrender spot checks' tolerances, and the
           non-finite intensities in either.

Where the prescale is applied can matter. Pirate decodes with the prescale inside (as the L1
server did), and 02-run-oldpipe.py multiplies the decoded intensity by it. The two differ by
float32 rounding (up to 1.7e-7 relative), which can flip a clipper's decision near its
threshold. With --prescale-after-decode, pirate decodes with prescale 1 and multiplies
afterwards, so that its chain's input is bonsai's bit for bit, and what still differs comes from
the chains themselves.

The filler's seed (--seed) selects the noise in the masked samples only, which none of the
comparisons see. About 5 s per 13-minute beam with its files in the page cache, plus 4 s per
dumped chunk.

Exit status: 0 if everything agrees within tolerance, 2 if anything differs, 1 for a usage or
data error.
"""

import argparse
import hashlib
import os
import re
import sys
import time

import numpy as np

# With PYTHONSAFEPATH set (as in pirate's venv), a script's own directory is not on sys.path.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'oldpipe_runner'))
from read_run import OldpipeRun


# The chain's intensity, relative to two scales, one per detrender at the end of the chain. The
# allowed difference at a sample is TOL_TIME_FIT * level + TOL_FREQ_BASELINE * baseline:
#
#   - 'level' is the largest |intensity| before the chain, over the samples unmasked in both
#     outputs of the sample's 1024-sample row of the polynomial detrender (one channel). The
#     rfi_polynomial_detrender spot check allows 2e-4 of the row's largest fit for the old code's
#     float32 fit, and the fit follows the data's level.
#
#   - 'baseline' is the largest |frequency baseline| that pirate's spline detrender subtracted at
#     the sample's time, over the channels unmasked in both. The rfi_spline_detrender spot check
#     allows 5e-4 of the baseline.
#
# The prescale's place in the decode (bonsai multiplies after decoding, pirate inside) adds
# 1.7e-7 relative, far below both.
TOL_TIME_FIT = 2.0e-4
TOL_FREQ_BASELINE = 5.0e-4
NT_POLY = 1024          # the polynomial detrender's row length (nt_chunk) in the production chain

# V and the record entries, relative, after a channel's first unmasked block. Fixed from the
# chain comparison on the five dumped blocks of beams 0121 and 2121 of B0458+46 (chunks 0, 5;
# 0, 97, 194), where the largest intensity difference at an unmasked sample was r = 1.1e-4 of the
# channel's rms in the block. V is a running mean of I^2, so by Cauchy-Schwarz its relative
# difference is at most 2r + r^2, whatever the window. r is doubled to 2.2e-4, since 5 blocks
# sample a run of ~200 and r varied by a factor 1.8 among them; that gives 4.4e-4. Then the
# float32 roundoff of the two fillers' running averages: 4 EPS per 32-sample segment (the unit
# test's TOL_VD), over the 1/var_weight = 108 segments that V remembers, 5e-5. Total 5e-4. A
# record entry is a mean of W^2 V with W equal in both, so the same bound holds for it.
TOL_V = 5.0e-4


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_bonsai_config(path):
    """The scalar 'key = value' lines of a bonsai config .txt, as floats ('#' starts a comment;
    lists, and anything that is not a number, are skipped)."""
    ret = {}
    with open(path) as f:
        for line in f:
            line = line.split('#', 1)[0]
            m = re.match(r'\s*(\w+)\s*=\s*([-+.0-9eE]+)\s*$', line)
            if m:
                ret[m.group(1)] = float(m.group(2))
    return ret


def unpack_mask(packed):
    """(nrfifreq, nt/8) bit-packed mask -> (nrfifreq, nt) bool, LSB-first, True = unmasked."""
    return np.unpackbits(np.asarray(packed), axis=1, bitorder='little').astype(bool)


def ranges(ints):
    """'1-3, 7' for [1, 2, 3, 7]."""
    (ret, ints) = ([], sorted(ints))
    for i in ints:
        if ret and (i == ret[-1][1] + 1):
            ret[-1][1] = i
        else:
            ret.append([i, i])
    return ', '.join(f'{a}' if (a == b) else f'{a}-{b}' for (a, b) in ret)


def max_ratio(num, den, where):
    """max(num / den) over 'where', with den > 0 there; 0 if 'where' is empty."""
    if not where.any():
        return 0.0
    return float(np.max(num[where] / den[where]))


# -------------------------------------------------------------------------------------------------


class RunSetup:
    """What a run directory says to run: the files, the chain, the filler's parameters, the
    prescale and the time reference, all checked against the manifest."""

    def __init__(self, rundir):
        from pirate_frb.chimefrb import AssembledChunk

        self.run = run = OldpipeRun(rundir)
        m = run.manifest
        if m.get('mode') != 'files':
            raise ValueError(f'{rundir}: a {m.get("mode")!r} run, not a run on files')

        # The configs the run used, unchanged since.
        inputs = m['inputs']
        for key in ('rfi_json', 'bonsai_config'):
            (path, want) = (inputs[key]['path'], inputs[key]['sha256'])
            if sha256(path) != want:
                raise ValueError(f'{rundir}: {path} has changed since the run (sha256 differs from'
                                 f' the manifest\'s), so it cannot be compared against')
        self.rfi_json = inputs['rfi_json']['path']
        self.prescale = float(inputs['prescale'])

        bc = read_bonsai_config(inputs['bonsai_config']['path'])
        self.dt_sample = bc['dt_sample']
        self.variance_timescale = bc['variance_timescale']
        self.reweighting_timescale = bc['reweighting_timescale']
        if (int(bc['nfreq']), int(bc['nt_chunk'])) != (run.nfreq, run.nt_chunk):
            raise ValueError(f'{rundir}: the bonsai config has (nfreq, nt_chunk) = ({bc["nfreq"]:g},'
                             f' {bc["nt_chunk"]:g}), the manifest ({run.nfreq}, {run.nt_chunk})')
        self.nfreq_bins = int(m['variance_nfreq_bins'])

        with open(os.path.join(run.rundir, 'files.txt')) as f:
            self.files = f.read().split()

        # Chunk k of bonsai is files 4k .. 4k+3 (nt_chunk = 4096 samples, 1024 per file).
        first = AssembledChunk.from_msgpack(self.files[0], metadata_only=True)
        self.files_per_block = run.nt_chunk // first.nt
        if len(self.files) != self.files_per_block * run.nchunks:
            raise ValueError(f'{rundir}: {len(self.files)} files for {run.nchunks} chunks of'
                             f' {self.files_per_block} files')

        tr = m['time_reference']
        got = (first.fpga_begin, first.beam_id, first.fpga_counts_per_sample)
        want = (tr['fpga0'], tr['beam_id'], tr['fpga_counts_per_sample'])
        if got != want:
            raise ValueError(f'{rundir}: the first file has (fpga_begin, beam_id,'
                             f' fpga_counts_per_sample) = {got}, the manifest\'s time reference {want}')
        self.t0 = tr['fpga0'] // tr['fpga_counts_per_sample']
        self.beam_id = tr['beam_id']


# -------------------------------------------------------------------------------------------------


def make_prescale_transform(nfreq, nt, prescale):
    """A transform that multiplies the intensity by float32(prescale): the first step of the
    chain that 02-run-oldpipe.py runs (see --prescale-after-decode)."""
    from pirate_frb.chimefrb import GpuPythonTransform

    class PrescaleAfterDecode(GpuPythonTransform):
        def __init__(self):
            super().__init__(1, nfreq, nt)
            self.prescale = np.float32(prescale)

        def launch_checked(self, intensity, weights, scratch):
            intensity *= self.prescale

    return PrescaleAfterDecode()


def compare_chain(cp, setup, k, chunks, intensity, weights, step_chain, prescale_after):
    """The 'chain' comparison of dumped block k. 'intensity' and 'weights' are pirate's chain
    output (nfreq, nt) for the block, and 'chunks' its files. Returns (ok, line)."""

    run = setup.run
    (nfreq, nt) = intensity.shape
    old = np.asarray(run.dump('input', k))
    raw = np.asarray(run.dump('raw', k)[0])
    (oi, ow) = (old[0], old[1])

    # Pirate's chain again, one transform at a time, for the spline detrender's baseline. This
    # also checks that the run through ChimePreDedisperser is the chain itself, bit for bit.
    scale = 1.0 if prescale_after else setup.prescale
    gi = cp.asarray(np.concatenate([np.asarray(c.decode_intensity(apply_rfimask=False, scale=scale))
                                    for c in chunks], axis=1)[None])
    if prescale_after:
        gi *= np.float32(setup.prescale)
    gw = cp.asarray(np.concatenate([np.asarray(c.decode_weights(apply_rfimask=False)) for c in chunks], axis=1)[None])
    (head, spline) = (step_chain.transforms[:-1], step_chain.transforms[-1])
    for t in head:
        t.launch(gi, gw, None)
    before_spline = cp.asnumpy(gi[0]).astype(np.float64)
    spline.launch(gi, gw, None)
    same = np.array_equal(cp.asnumpy(gi[0]), intensity) and np.array_equal(cp.asnumpy(gw[0]), weights)

    # Weights. A differing whole row of NT_POLY samples would be the polynomial detrender's gate
    # deciding the other way inside its roundoff band.
    wdiff = (weights != ow)
    nwdiff = int(np.count_nonzero(wdiff))
    rows = wdiff.reshape(nfreq, nt // NT_POLY, NT_POLY)
    nrows = int(np.count_nonzero(rows.all(axis=2)))

    # Non-finite intensities, masked and unmasked (pirate's filler ignores a masked one; the old
    # filler turns it into a NaN variance that never recovers).
    def nonfinite(i, w):
        bad = ~np.isfinite(i)
        return (int(np.count_nonzero(bad & (w == 0))), int(np.count_nonzero(bad & (w != 0))))
    (nf_p, nf_o) = (nonfinite(intensity, weights), nonfinite(oi, ow))

    # Intensity at samples unmasked in both, against the two scales of TOL_TIME_FIT and
    # TOL_FREQ_BASELINE, and the channel's rms.
    both = (weights > 0) & (ow > 0) & np.isfinite(intensity) & np.isfinite(oi)
    diff = np.abs(intensity.astype(np.float64) - oi)
    level = np.where(both, np.abs(raw), 0).reshape(nfreq, nt // NT_POLY, NT_POLY).max(axis=2)
    level = np.repeat(level, NT_POLY, axis=1)
    baseline = np.where(both, np.abs(before_spline - intensity), 0).max(axis=0)
    rms = np.sqrt(np.sum(np.where(both, oi.astype(np.float64)**2, 0), axis=1) / np.maximum(both.sum(axis=1), 1))
    tol = TOL_TIME_FIT * level + TOL_FREQ_BASELINE * baseline[None, :]

    r_level = max_ratio(diff, level, both & (level > 0))
    r_rms = max_ratio(diff, np.broadcast_to(rms[:, None], diff.shape), both & (rms[:, None] > 0))
    r_tol = max_ratio(diff, tol, both & (tol > 0))
    nzero_tol = int(np.count_nonzero(both & (tol == 0) & (diff > 0)))

    ok = same and (nwdiff == 0) and (nf_p[1] == 0) and (nf_o == (0, 0)) and (r_tol <= 1.0) and (nzero_tol == 0)
    line = (f'  {"ok  " if ok else "FAIL"} chain, chunk {k}: weights differ in {nwdiff} of {weights.size}'
            f' samples ({nrows} whole {NT_POLY}-sample rows); intensity unmasked in both ({both.mean():.3f}'
            f' of samples): max |diff| = {r_level:.2e} x level, {r_rms:.2e} x channel rms, {r_tol:.3f} x'
            f' tolerance; non-finite (masked, unmasked): pirate {nf_p}, old {nf_o}'
            + ('' if same else '; PIRATE\'S CHAIN RUN STEP BY STEP DIFFERS FROM ChimePreDedisperser\'S'))
    return (ok, line)


def compare_run(rundir, prescale_after, seed, gpu, nthreads, verbose):
    """All three comparisons for one run directory. Returns (ok, lines)."""

    import cupy as cp
    with cp.cuda.Device(gpu):
        return _compare_run(cp, rundir, prescale_after, seed, gpu, nthreads, verbose)


def _compare_run(cp, rundir, prescale_after, seed, gpu, nthreads, verbose):
    from pirate_frb.chimefrb import (AssembledChunkReader, ChimePreDedisperser, GpuMaskFillingKernel,
                                     GpuPolynomialDetrender, GpuSplineDetrender, Pipeline)
    from pirate_frb.chimefrb.ChimeVarianceRingbuf import variance_record_from_state

    t_start = time.time()
    setup = RunSetup(rundir)
    run = setup.run
    (nfreq, nt, nchunks) = (run.nfreq, run.nt_chunk, run.nchunks)
    dumps = set(run.manifest.get('dump_chunks', []))
    filler_old = run.filler()                 # (nchunks, 2, nfreq): W, V
    if filler_old.shape != (nchunks, 2, nfreq):
        raise ValueError(f'{rundir}: filler.npy has shape {filler_old.shape}, expected {(nchunks, 2, nfreq)}')

    chain = Pipeline.read_json_file(setup.rfi_json, nbeams=1, nfreq=nfreq, ntime=nt)
    step_chain = None
    if dumps:
        # compare_chain() takes the spline detrender's baseline from the last transform, and
        # the input level over the rows of the one before.
        (t1, t2) = chain.transforms[-2:]
        if not (isinstance(t1, GpuPolynomialDetrender) and (t1.nt_chunk == NT_POLY)
                and isinstance(t2, GpuSplineDetrender)):
            raise ValueError(f'{rundir}: the chain does not end with a GpuPolynomialDetrender'
                             f' (nt_chunk={NT_POLY}) and a GpuSplineDetrender, as compare_chain()'
                             f' expects')
        # A second copy of the chain, with an extractor planted on an array of its own, for
        # compare_chain().
        step_chain = Pipeline.from_yaml_dict(chain.to_yaml_dict(), 1, nfreq, nt)
        ext = step_chain.get_mask_extractor()
        ext.set_rfi_mask(cp.zeros((setup.files_per_block, 1, ext.nfreq, ext.ntime // setup.files_per_block // 8),
                                  dtype=cp.uint8))

    filler = GpuMaskFillingKernel.from_timescales(nfreq, nt, setup.dt_sample, setup.variance_timescale,
                                                  setup.reweighting_timescale, seed)
    if prescale_after:
        chain = Pipeline([make_prescale_transform(nfreq, nt, setup.prescale)] + list(chain.transforms))
    # A non-blocking stream of the script's own, made current around everything that reads
    # the driver's GPU arrays (the 'with cpd.stream:' below).
    cpd = ChimePreDedisperser(chain, 1.0 if prescale_after else setup.prescale, filler=filler,
                              stream=cp.cuda.Stream(non_blocking=True), cuda_device_id=gpu)

    # The record's bins, and the old record, which needs W and V only.
    rec_old = np.stack([variance_record_from_state(np.stack([filler_old[c, 1], np.zeros(nfreq, np.float32),
                                                             filler_old[c, 0]]), setup.nfreq_bins)
                        for c in range(nchunks)])
    rec_new = np.zeros_like(rec_old)

    # "After startup" for the record: the first chunk at which every channel of the bin that
    # is unmasked at some point in the run has W > 0 (permanently masked channels never do).
    edges = np.linspace(0, nfreq, setup.nfreq_bins + 1).astype(int)
    w_pos = (np.asarray(filler_old[:, 0]) > 0)                          # (nchunks, nfreq)
    ever = w_pos.any(axis=0)
    started = np.stack([np.all(w_pos[:, e0:e1] | ~ever[None, e0:e1], axis=1)
                        for (e0, e1) in zip(edges[:-1], edges[1:])], axis=1)   # (nchunks, nbins)

    chain_lines = []
    ok = True
    mask_counts = np.zeros((2, 2), dtype=np.int64)        # [saved][new], 1 = unmasked
    nmask_files_differ = 0
    seen = np.zeros(nfreq, dtype=bool)                    # channels with an unmasked sample so far
    t_frontend = 0.0

    # The filler's comparisons are split by whether the channel's mask has differed from the
    # saved one in some block so far ('touched'): after that, the two fillers had different
    # inputs, and their states differ for a reason that the masks line already reports. Per
    # class (0 = clean, 1 = touched): W's differing count and largest difference, V's largest
    # relative difference and where, and the count of V zero in one only.
    touched = np.zeros(nfreq, dtype=bool)
    nW = [0, 0]
    dW = [0.0, 0.0]
    dV = [0.0, 0.0]
    dV_where = [None, None]
    dV_chunks = [[], []]                                  # chunks in which V exceeds TOL_V
    dW_chunks = [[], []]                                  # chunks in which W differs
    mask_chunks = []                                      # chunks in which the masks differ
    nVzero = [0, 0]

    with AssembledChunkReader(setup.files, nthreads) as reader:
        block = []
        for chunk in reader:
            t = time.time()
            cpd.put_chunk(chunk)
            t_frontend += time.time() - t
            block.append(chunk)
            if len(block) < setup.files_per_block:
                continue

            k = cpd.nchunks_put // setup.files_per_block - 1
            if (cpd.block_t0, cpd.beam_id) != (setup.t0 + k * nt, setup.beam_id):
                raise RuntimeError(f'block {k}: (block_t0, beam_id) = ({cpd.block_t0}, {cpd.beam_id}),'
                                   f' expected ({setup.t0 + k * nt}, {setup.beam_id})')

            # Everything that reads the block's GPU arrays is queued on cpd.stream (the class's
            # stream rule; the stream is not current elsewhere), and the .get() calls
            # synchronize it.
            t = time.time()
            with cpd.stream:
                rec_new[k] = variance_record_from_state(cpd.state, setup.nfreq_bins)
                state = cpd.state.get()
                if k in dumps:
                    (intensity, weights) = (cpd.intensity[0].get(), cpd.weights[0].get())
            masks = [cpd.get_rfimask() for _ in block]
            t_frontend += time.time() - t

            # Masks, against the saved ones.
            differ = False
            for (c, new) in zip(block, masks):
                (s, n) = (unpack_mask(c.rfi_mask), unpack_mask(new))
                n11 = int(np.count_nonzero(s & n))
                n10 = int(np.count_nonzero(s)) - n11
                n01 = int(np.count_nonzero(n)) - n11
                mask_counts += np.array([[s.size - n11 - n10 - n01, n01], [n10, n11]])
                if n10 + n01 > 0:
                    differ = True
                    rows = (s != n).any(axis=1)
                    touched |= np.repeat(rows, nfreq // len(rows))
                    if verbose:
                        print(f'    block {k}: {os.path.basename(c.filename)}: the mask differs from the saved one'
                              f' in {n10 + n01} samples, coarse channels {np.flatnonzero(rows).tolist()[:10]}'
                              + (' ...' if rows.sum() > 10 else ''), flush=True)
            nmask_files_differ += differ
            if differ:
                mask_chunks.append(k)

            # The filler's state. Pirate's rows are V, D, W; bonsai's W, V.
            (V, D, W) = state
            (Wo, Vo) = (np.asarray(filler_old[k, 0]), np.asarray(filler_old[k, 1]))
            # A channel's V is compared from its first unmasked block on (D > 0 from then,
            # until it underflows after minutes of masking); before that, both must be zero.
            seen |= (D > 0)
            for (cls, sel) in enumerate((~touched, touched)):
                n = int(np.count_nonzero((W != Wo) & sel))
                nW[cls] += n
                if n:
                    dW_chunks[cls].append(k)
                if sel.any():
                    dW[cls] = max(dW[cls], float(np.max(np.abs(W[sel].astype(np.float64) - Wo[sel]))))
                nVzero[cls] += int(np.count_nonzero(sel & ~seen & ((V != 0) | (Vo != 0))))
                nVzero[cls] += int(np.count_nonzero(sel & seen & ((Vo == 0) != (V == 0))))
                both = sel & seen & (Vo != 0) & (V != 0)
                if both.any():
                    rel = np.abs(V[both].astype(np.float64) - Vo[both]) / np.abs(Vo[both])
                    i = int(np.argmax(rel))
                    if rel[i] > TOL_V:
                        dV_chunks[cls].append(k)
                    if rel[i] > dV[cls]:
                        (dV[cls], dV_where[cls]) = (float(rel[i]), (k, int(np.flatnonzero(both)[i])))

            if k in dumps:
                (ok_chain, line) = compare_chain(cp, setup, k, block, intensity, weights, step_chain, prescale_after)
                ok &= ok_chain
                chain_lines.append(line)
                del intensity, weights

            if verbose and ((k + 1) % 20 == 0):
                print(f'    {os.path.basename(run.rundir)}: {k+1} / {nchunks} blocks, {time.time() - t_start:.0f} s', flush=True)
            block = []

    cpd.finish()
    assert cpd.get_rfimask() is None

    # The record: relative difference where either entry is nonzero (one zero is infinite).
    nz = (rec_old != 0) | (rec_new != 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = np.where(nz, np.abs(rec_new - rec_old) / np.abs(rec_old), 0)
    dRall = float(rel.max())
    dRstart = float(rel[started].max()) if started.any() else 0.0
    dR_chunks = np.flatnonzero(rel.max(axis=1) > TOL_V).tolist()

    total = int(mask_counts.sum())
    ok_masks = (nmask_files_differ == 0)
    ok_W = (nW[0] == 0)
    ok_V = (dV[0] <= TOL_V) and (nVzero[0] == 0)
    ok_R = (dRall <= TOL_V)
    ok &= ok_masks and ok_W and ok_V and ok_R

    def where(w):
        return f' (chunk {w[0]}, channel {w[1]})' if w else ''

    ntouched = int(np.count_nonzero(touched))
    head = (f'{os.path.basename(run.rundir)} ({run.rundir}): {nchunks} blocks, {len(setup.files)} files,'
            f' {time.time() - t_start:.0f} s wall ({t_frontend:.1f} s in the front end\'s calls)'
            + (', prescale after decoding' if prescale_after else ''))
    lines = [head,
             f'  {"ok  " if ok_masks else "FAIL"} masks: '
             + ('identical to the saved ones' if ok_masks else
                f'differ from the saved ones in {nmask_files_differ} blocks ({ranges(mask_chunks)}), in'
                f' {ntouched // (nfreq // cpd.nrfifreq)} coarse channels')
             + f' ({total} samples: unmasked in both {mask_counts[1, 1] / total:.4%}, masked in both'
             f' {mask_counts[0, 0] / total:.4%}, saved only {mask_counts[1, 0]}, new only {mask_counts[0, 1]})',
             f'  {"ok  " if ok_W else "FAIL"} filler W: differs in {nW[0]} (chunk, channel), largest difference'
             f' {dW[0]:.3g} (exact equality expected)' + (f', in chunks {ranges(dW_chunks[0])}' if dW_chunks[0] else ''),
             f'  {"ok  " if ok_V else "FAIL"} filler V: largest relative difference {dV[0]:.3g}{where(dV_where[0])},'
             f' tolerance {TOL_V:g}' + (f', exceeded in chunks {ranges(dV_chunks[0])}' if dV_chunks[0] else '')
             + f'; {nVzero[0]} (chunk, channel) zero in one only']
    if ntouched:
        lines.append(f'       downstream of a mask difference ({ntouched} channels, from the block of their first'
                     f' difference on): W differs in {nW[1]} (chunk, channel), largest {dW[1]:.3g}'
                     + (f' (chunks {ranges(dW_chunks[1])})' if dW_chunks[1] else '') + f'; V largest'
                     f' relative difference {dV[1]:.3g}{where(dV_where[1])}'
                     + (f', above {TOL_V:g} in chunks {ranges(dV_chunks[1])}' if dV_chunks[1] else '')
                     + f'; {nVzero[1]} zero in one only')
    lines.append(f'  {"ok  " if ok_R else "FAIL"} record: largest relative difference {dRall:.3g} over all chunks,'
                 f' {dRstart:.3g} after every bin\'s startup, tolerance {TOL_V:g}'
                 + (f', exceeded in chunks {ranges(dR_chunks)}' if dR_chunks else ''))
    lines += chain_lines
    return (ok, lines)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Exit status 1 for a usage error, since 2 means "differ".
        self.print_usage(sys.stderr)
        self.exit(1, f'{self.prog}: error: {message}\n')


def main():
    parser = _Parser(
        description='Compare pirate\'s front end (ChimePreDedisperser with a mask filler) with the old'
                    ' pipeline\'s, on the run directories of 02-run-oldpipe.py. See the docstring.')
    parser.add_argument('rundir', nargs='+', help='a run directory of 02-run-oldpipe.py (one beam, a run on files)')
    parser.add_argument('--prescale-after-decode', action='store_true',
                        help='decode with prescale 1 and multiply afterwards, as 02-run-oldpipe.py does'
                             ' (see the docstring)')
    parser.add_argument('--seed', type=int, default=1, help='the mask filler\'s seed (default 1); changes nothing compared')
    parser.add_argument('--gpu', type=int, default=0, help='GPU to use (default 0)')
    parser.add_argument('-j', '--nthreads', type=int, default=4, help='file-reading threads (default 4)')
    parser.add_argument('-v', '--verbose', action='store_true', help='progress every 20 blocks')
    args = parser.parse_args()

    status = 0
    for rundir in args.rundir:
        try:
            (ok, lines) = compare_run(rundir, args.prescale_after_decode, args.seed, args.gpu,
                                      args.nthreads, args.verbose)
        except (ValueError, OSError, KeyError) as e:
            print(f'{rundir}: error: {e}', file=sys.stderr)
            return 1
        print('\n'.join(lines), flush=True)
        status = max(status, 0 if ok else 2)
    print('All comparisons agree within tolerance.' if status == 0 else 'Some comparisons differ (FAIL above).')
    return status


if __name__ == '__main__':
    sys.exit(main())
