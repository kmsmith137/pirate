"""Wiring test of ChimeOfflineDedisperser, on a short synthetic acquisition.

Dispatched from ``python -m pirate_frb test --cfrb``. Needs a GPU.

A random small config, a random chain (test_chime_pre_dedisperser.random_chain()), and a few
blocks of random chunks (its make_chunk_sequence()) go through ChimeOfflineDedisperser.run(),
with a reweighting timescale of a few blocks, so that the prelude is sometimes the whole of the
data and sometimes capped at twice the timescale. The run directory is then compared, BIT FOR
BIT, with the same pieces run by hand, which share nothing with the driver but the kernels:

  - the prelude: the files in reverse order, each decoded on the CPU and reversed in time with
    numpy (not AssembledChunk.time_reversed()), through a second copy of the chain and a
    second GpuMaskFillingKernel, with one state; the filler's W and V after every block
    (prelude_filler.npy), and the masks compared with the saved masks reversed by numpy (the
    manifest's counts);
  - sigma2 (W^2 at the junction times the median of V after the channel is first unmasked),
    and static_weights() of it;
  - the data, forwards, through the same chain and filler, and a second ChimeDedisperser:
    out_max, out_argmax, nmsq (normalized_mean_square()), weights, the record and filler.npy,
    and the mask counts.

Also the length rules: the number of prelude blocks is min(T, 2 tau) in whole blocks, and data
shorter than tau raise before anything is written. And ChimeOfflineRun reads the directory back.

MEASURED, by mutating ChimeOfflineDedisperser by hand: the iterations out of 20 (default seed,
this test alone) that fail.

  - The prelude's files in forward order (each still reversed): 18; the others have a prelude
    of one file.
  - The mean of V in place of the median: 10; the others have one or two prelude blocks.
  - W from the first prelude block rather than the last: 15; the others have one.
  - A channel counted from its first unmasked block on only while D > 0 (not cumulatively): 0.
    D underflows only after minutes of masking, beyond these runs.
"""

import os
import shutil

import numpy as np

from ..utils import atomic_print
from .testutils import default_rng as _default_rng


def _draw_case(rng):
    """A random case: (config, chain, chunks, nblocks, tau, prescale, seed). The config is a small
    random one (as in test_chime_dedisperser) with the chunks' channel count and a block of
    cpb chunks; a draw that ChimeDedisperser rejects is redrawn."""

    from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
    from .ChimeDedisperser import ChimeDedisperser
    from .test_chime_pre_dedisperser import make_chunk_sequence, random_chain

    for _ in range(100):
        nfreq_coarse = int(rng.choice([2, 4]))
        nupfreq = int(rng.choice([1, 2, 16]))
        nfreq = nfreq_coarse * nupfreq
        nt_coarse = 64 * int(rng.integers(1, 3))            # nt = 1024 or 2048
        nt = 16 * nt_coarse
        cpb = int(rng.integers(1, 5))

        config = DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=2,
                                                force_float32=True, no_host_mega_ringbuf=True,
                                                single_beam=True)
        config.zone_nfreq = [nfreq]
        config.zone_freq_edges = [400.0, 800.0]
        config.time_samples_per_chunk = cpb * nt
        try:
            config.validate()
            if min(int(p.dd_rank) for p in DedispersionPlan(config).stage2_dd_kernel_params) < 3:
                continue
            ChimeDedisperser(config)
        except RuntimeError:
            continue
        break
    else:
        raise RuntimeError('test_chime_offline_dedisperser: no usable config in 100 draws')

    nblocks = int(rng.integers(2, 6))
    beam_id = int(rng.integers(0, 1 << 31))
    ichunk0 = cpb * int(rng.integers(nblocks, 1000))      # the prelude's timestamps stay >= 0
    chunks = make_chunk_sequence(rng, cpb * nblocks, nfreq_coarse, nupfreq, nt_coarse, ichunk0, beam_id)
    chain = random_chain(rng, nfreq, cpb * nt)

    # Saved masks at the resolution of the chain's extractor, as in CHIME's files, so that the
    # mask counts are always compared. Random bits: a mask compared without its reversal, or
    # reversed twice, gives a different count.
    nr = chain.get_mask_extractor().nfreq
    for c in chunks:
        c.nrfifreq = nr
        c.rfi_mask = rng.integers(0, 256, size=(nr, nt // 8), dtype=np.uint8)

    # tau between half a block and the whole of the data, so that the prelude is 1 to nblocks
    # blocks, and capped at 2 tau about half the time.
    from .ChimeOfflineDedisperser import BONSAI_DT_SAMPLE
    t_block = cpb * nt * BONSAI_DT_SAMPLE
    tau = t_block * rng.uniform(0.5, nblocks)
    prescale = float(rng.choice([1.0, 1.0e-4, rng.uniform(0.01, 100.0)]))
    seed = int(rng.integers(0, 1 << 62))
    return (config, chain, chunks, nblocks, tau, prescale, seed)


def _decode_block(chunks, prescale, reverse):
    """One block on the CPU: (intensity, weights), (1, nfreq, ntime) float32, the chunks
    concatenated in the order given, each reversed in time first if 'reverse'."""
    s = slice(None, None, -1) if reverse else slice(None)
    i = np.concatenate([np.asarray(c.decode_intensity(apply_rfimask=False, scale=prescale))[:, s] for c in chunks], axis=1)
    w = np.concatenate([np.asarray(c.decode_weights(apply_rfimask=False))[:, s] for c in chunks], axis=1)
    return (i[None], w[None])


def _mask_diff(new, saved, reverse):
    """Mask samples where the chain's masks of a block ('new', bit-packed) differ from the
    files' saved masks, reversed in time first if 'reverse'; None if a saved mask is missing or
    has another shape (make_chunk_sequence()'s masks are at the coarse resolution, the chain's
    extractor need not be)."""
    if any((b is None) or (np.shape(b) != a.shape) for (a, b) in zip(new, saved)):
        return None
    n = 0
    for (a, b) in zip(new, saved):
        bits_b = np.unpackbits(np.asarray(b), axis=1, bitorder='little')
        if reverse:
            bits_b = bits_b[:, ::-1]
        n += int(np.count_nonzero(np.unpackbits(a, axis=1, bitorder='little') != bits_b))
    return n


def _bitwise_equal(a, b, what):
    (a, b) = (np.asarray(a), np.asarray(b))
    assert (a.shape, a.dtype) == (b.shape, b.dtype), f'{what}: {a.shape} {a.dtype} vs {b.shape} {b.dtype}'
    assert a.tobytes() == b.tobytes(), f'{what}: {int(np.count_nonzero(a != b))} of {a.size} elements differ'


def _by_hand(cp, config, chain, filenames, nblocks, nprelude, cpb, tau, prescale, seed, nfreq_bins):
    """The run done by hand (module docstring). Returns a dict of what the run directory
    should hold."""

    from . import AssembledChunk, GpuMaskFillingKernel, Pipeline
    from .ChimeDedisperser import ChimeDedisperser, static_weights
    from .ChimeOfflineDedisperser import BONSAI_DT_SAMPLE, BONSAI_VARIANCE_TIMESCALE, BONSAI_W_CUTOFF
    from .ChimeVarianceRingbuf import variance_record_from_state

    chunks = [AssembledChunk.from_msgpack(fn) for fn in filenames]
    (nfreq, ntime) = (chain.nfreq, chain.ntime)
    (nt, fpc, beam_id) = (chunks[0].nt, chunks[0].fpga_counts_per_sample, chunks[0].beam_id)
    n = nprelude * cpb
    t_data = chunks[0].fpga_begin // fpc                  # the data's first sample
    t_prelude = t_data - n * nt                           # the prelude's

    p2 = Pipeline.from_yaml_dict(chain.to_yaml_dict(), 1, nfreq, ntime)
    ext = p2.get_mask_extractor()
    gmask = cp.zeros((cpb, 1, ext.nfreq, ext.ntime // cpb // 8), dtype=cp.uint8)
    ext.set_rfi_mask(gmask)
    filler = GpuMaskFillingKernel.from_timescales(nfreq, ntime, BONSAI_DT_SAMPLE, BONSAI_VARIANCE_TIMESCALE,
                                                  tau, seed, BONSAI_W_CUTOFF)
    state = filler.make_state()

    def front_end(block, reverse, t0):
        (i, w) = _decode_block(block, prescale, reverse)
        (gi, gw) = (cp.asarray(i), cp.asarray(w))
        p2.launch(gi, gw, None)
        x = cp.empty_like(gi)
        filler.launch(x[0], state, gi[0], gw[0], beam_id, t0)
        masks = [cp.asnumpy(gmask[j, 0]) for j in range(cpb)]
        return (x, masks, cp.asnumpy(state))

    ret = {'prelude_filler': np.zeros((nprelude, 2, nfreq), np.float32), 'prelude_masks': []}
    seen = np.zeros((nprelude, nfreq), dtype=bool)
    order = chunks[:n][::-1]                              # the prelude's files
    for j in range(nprelude):
        block = order[j*cpb:(j+1)*cpb]
        (_, masks, (V, D, W)) = front_end(block, True, t_prelude + j * ntime)
        ret['prelude_filler'][j] = (W, V)
        seen[j] = (D > 0) | (seen[j-1] if j else False)
        ret['prelude_masks'].append(_mask_diff(masks, [c.rfi_mask for c in block], True))

    med = np.zeros(nfreq)
    for f in range(nfreq):
        v = ret['prelude_filler'][:, 1, f].astype(np.float64)[seen[:, f]]
        med[f] = np.median(v) if v.size else 0.0
    W = ret['prelude_filler'][-1, 0].astype(np.float64)
    ret['sigma2'] = W * W * med

    weights = static_weights(config, ret['sigma2'])
    cd = ChimeDedisperser(config)
    cd.allocate()
    for (itree, wt) in enumerate(weights):
        cd.set_weights(itree, wt)

    ret.update(out_max=[[] for _ in weights], out_argmax=[[] for _ in weights], nmsq=[[] for _ in weights],
               weights=[wt[0, :, 0] for wt in weights], filler=[], record=[], masks=[])
    for k in range(nblocks):
        block = chunks[k*cpb:(k+1)*cpb]
        (x, masks, state_h) = front_end(block, False, t_data + k * ntime)
        cd.process_chunk(x)
        for itree in range(cd.ntrees):
            ret['out_max'][itree].append(cp.asnumpy(cd.out_max[itree][0]))
            ret['out_argmax'][itree].append(cp.asnumpy(cd.out_argmax[itree][0]))
            ret['nmsq'][itree].append(cp.asnumpy(cd.normalized_mean_square(itree)).astype(np.float32))
        ret['filler'].append(np.stack([state_h[2], state_h[0]]))
        ret['record'].append(variance_record_from_state(state_h, nfreq_bins))
        ret['masks'].append(_mask_diff(masks, [c.rfi_mask for c in block], False))
    return ret


def test_chime_offline_dedisperser(iteration=0, rng=None, verbose=False):
    """One random case of the comparison in the module docstring."""

    import cupy as cp
    from .ChimeOfflineDedisperser import ChimeOfflineDedisperser, ChimeOfflineRun
    from .test_assembled_chunk import _SCRATCH_DIR
    from .test_assembled_chunk_reader import TempChunkFiles

    rng = _default_rng(rng)
    (config, chain, chunks, nblocks, tau, prescale, seed) = _draw_case(rng)
    (nt, ntime) = (chunks[0].nt, chain.ntime)
    cpb = ntime // nt
    nfreq_bins = int(rng.integers(1, min(16, chain.nfreq) + 1))
    s = ChimeOfflineDedisperser(config, chain, seed, prescale=prescale, reweighting_timescale=tau,
                                nfreq_bins=nfreq_bins, nthreads=int(rng.integers(1, 4)))

    # The length rules.
    t_block = ntime * s.dt_sample
    nprelude = min(nblocks, int(np.floor(2 * tau / t_block)))
    assert s.prelude_blocks(nblocks) == nprelude, (s.prelude_blocks(nblocks), nprelude)
    nshort = int(np.ceil(tau / t_block)) - 1               # the most blocks shorter than tau
    if nshort >= 1:
        try:
            s.prelude_blocks(nshort)
        except ValueError:
            pass
        else:
            raise AssertionError(f'prelude_blocks({nshort}) accepted data shorter than tau={tau}')

    tag = (f'nfreq={chain.nfreq} nt={nt} cpb={cpb} nblocks={nblocks} nprelude={nprelude}'
           f' tau={tau / t_block:.2f} blocks prescale={prescale:g} ntrees={config.num_primary_trees}+et'
           f' subbands={list(config.frequency_subband_counts)}')

    d = _SCRATCH_DIR if (_SCRATCH_DIR is not None) else __import__('tempfile').gettempdir()
    rundir = os.path.join(d, f'pirate_cod_{os.getpid()}_{iteration}')
    shutil.rmtree(rundir, ignore_errors=True)

    try:
        with TempChunkFiles(chunks, rng) as filenames:
            # Data shorter than tau raise before anything is written.
            if nshort >= 1:
                try:
                    s.run(filenames[:nshort * cpb], rundir)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f'{tag}: run() accepted {nshort} blocks, shorter than tau')
                assert not os.path.exists(rundir), tag

            m = s.run(filenames, rundir)
            want = _by_hand(cp, config, chain, filenames, nblocks, nprelude, cpb, tau, prescale, seed, nfreq_bins)

        run = ChimeOfflineRun(rundir)
        assert (run.nchunks, m['prelude']['nblocks']) == (nblocks, nprelude), tag
        assert None not in want['prelude_masks'] + want['masks'], tag      # the counts are compared
        assert m['prelude']['mask_mismatch_samples'] == want['prelude_masks'], \
            f"{tag}: prelude mask counts {m['prelude']['mask_mismatch_samples']}, by hand {want['prelude_masks']}"
        assert m['data']['mask_mismatch_samples'] == want['masks'], \
            f"{tag}: data mask counts {m['data']['mask_mismatch_samples']}, by hand {want['masks']}"

        _bitwise_equal(run.prelude_filler(), want['prelude_filler'], f'{tag}: prelude_filler')
        _bitwise_equal(run.sigma2(), want['sigma2'], f'{tag}: sigma2')
        _bitwise_equal(run.filler(), np.stack(want['filler']), f'{tag}: filler')
        _bitwise_equal(run.record(), np.stack(want['record']), f'{tag}: record')
        for itree in range(run.ntrees):
            t = f'{tag}: tree {itree}'
            _bitwise_equal(run.out_max(itree), np.stack(want['out_max'][itree]), f'{t}: out_max')
            _bitwise_equal(run.out_argmax(itree), np.stack(want['out_argmax'][itree]), f'{t}: out_argmax')
            _bitwise_equal(run.nmsq(itree), np.stack(want['nmsq'][itree]), f'{t}: nmsq')
            _bitwise_equal(run.weights(itree), np.broadcast_to(want['weights'][itree], run.weights(itree).shape),
                           f'{t}: weights')
    finally:
        shutil.rmtree(rundir, ignore_errors=True)

    if verbose:
        atomic_print(f'    test_chime_offline_dedisperser: {tag}: ok')
