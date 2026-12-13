"""Wiring test of ChimeOfflineDedisperser, on a short synthetic acquisition.

Dispatched from ``python -m pirate_frb test --cfrb``. Needs a GPU.

A random small config, a random chain (test_chime_pre_dedisperser.random_chain()), and a few
blocks of random chunks (its make_chunk_sequence()) go through ChimeOfflineDedisperser.run(),
with a reweighting timescale of a few blocks, so that the prelude is sometimes the whole of the
data and sometimes capped at twice the timescale. One of three modes is drawn: static weights
(half the draws), running weights with the prelude, and running weights without it. The run
directory is then compared, BIT FOR BIT, with the same pieces run by hand, which share nothing
with the driver but the kernels and ChimeRunningWeights (tested on its own):

  - the prelude: the files in reverse order, each decoded on the CPU and reversed in time with
    numpy (not AssembledChunk.time_reversed()), through a second copy of the chain and a
    second GpuMaskFillingKernel, with one state; the filler's W and V after every block
    (prelude_filler.npy), and the masks compared with the saved masks reversed by numpy (the
    manifest's counts);
  - sigma2 (W^2 at the junction times the median of V after the channel is first unmasked),
    and static_weights() of it;
  - the data, forwards, through the same chain and filler, and a second ChimeDedisperser:
    out_max, out_argmax, nmsq (normalized_mean_square()), the weights in force, the record and
    filler.npy, the mask counts, and the chain's mask of every file (rfimask.npy; in a fifth of
    the draws the run does not save it, and the reader gives None);
  - with running weights, a second ChimeRunningWeights, updated after every block from the
    record entry and acc, its weights set for the next block: also the trigger mask, Omega, m
    and vhat of every block. Its chunks have stationary statistics and it has more blocks, so
    that the estimator's weights become nonzero within the run. Without the prelude, there is
    no prelude, sigma2 or prelude_filler.npy.

Also the argument rules: with the prelude, the number of prelude blocks is min(T, 2 tau) in whole
blocks, and data shorter than tau raise before anything is written; without the prelude, data
shorter than tau run; static weights without the prelude, and running weights with early
triggers, raise in the constructor. And ChimeOfflineRun reads the directory back, the trigger
mask applied to out_max and global_max() by default.

MEASURED, by mutating ChimeOfflineDedisperser by hand: the iterations out of 20 (default seed,
this test alone) that fail. Of the 20 draws, 12 are static, 2 running with the prelude and 6
running without it; 14 have a prelude (11 of two blocks or more, 8 of three or more); 5 of the
running draws have nonzero weights in force within the run, and one more after its last update.

  - The prelude's files in forward order (each still reversed): 12, every prelude of more than
    one file.
  - The mean of V in place of the median: 8, every prelude of three blocks or more (the median
    of two is their mean).
  - W from the first prelude block rather than the last: 11, every prelude of two or more.
  - A channel counted from its first unmasked block on only while D > 0 (not cumulatively): 0.
    D underflows only after minutes of masking, beyond these runs.
  - Running weights: the estimator updated before the block is dedispersed (so from the
    previous block's acc): 8, every running draw.
  - The new weights set one block late: 5, every running draw with nonzero weights in force.
  - The weights recorded for a block taken from its own update rather than the previous one: 6,
    the 5 and the one whose last update has nonzero weights.
"""

import os
import shutil

import numpy as np

from ..utils import atomic_print
from .testutils import default_rng as _default_rng


def _draw_case(rng, running):
    """A random case: (config, chain, chunks, nblocks, tau, prescale, seed). The config is a small
    random one (as in test_chime_dedisperser) with the chunks' channel count and a block of
    cpb chunks; a draw that ChimeDedisperser rejects is redrawn, and with 'running' (running
    weights) one that ChimeRunningWeights rejects (early triggers, or a tree too small for its
    default DM bins)."""

    from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
    from .ChimeDedisperser import ChimeDedisperser
    from .ChimeTreeAdapter import ChimeTreeAdapter
    from .ChimeTransferMatrix import ChimeTransferMatrix
    from .test_chime_pre_dedisperser import make_chunk_sequence, random_chain

    for _ in range(200):
        nfreq_coarse = int(rng.choice([2, 4]))
        nupfreq = int(rng.choice([1, 2, 16]))
        nfreq = nfreq_coarse * nupfreq
        nt_coarse = 64 * int(rng.integers(1, 3))            # nt = 1024 or 2048
        nt = 16 * nt_coarse
        cpb = int(rng.integers(1, 5))

        config = DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=(0 if running else 2),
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
            if running:
                # ChimeRunningWeights' defaults (8 DM bins, nclip0 = 32), as the driver uses them.
                ad = ChimeTreeAdapter(config)
                ChimeTransferMatrix(config, nfreq_bins=1, nclip=ad.nclip)
        except (RuntimeError, ValueError):
            continue
        break
    else:
        raise RuntimeError('test_chime_offline_dedisperser: no usable config in 200 draws')

    # With running weights, enough blocks for some of the estimator's weights to become nonzero:
    # a bin's first prediction comes once its sweeps lie inside the data, and its first weights
    # 4 blocks later.
    nblocks = int(rng.integers(8, 15)) if running else int(rng.integers(2, 6))
    beam_id = int(rng.integers(0, 1 << 31))
    ichunk0 = cpb * int(rng.integers(nblocks, 1000))      # the prelude's timestamps stay >= 0
    chunks = make_chunk_sequence(rng, cpb * nblocks, nfreq_coarse, nupfreq, nt_coarse, ichunk0, beam_id)
    chain = random_chain(rng, nfreq, cpb * nt)

    if running:
        # Stationary statistics, so that the record is stable enough for the estimator: each
        # channel keeps one scale and offset in every chunk (make_chunk_sequence() draws them
        # per coarse sample, which makes the variance jump by orders of magnitude).
        scale = rng.uniform(0.5, 2.0, size=(nfreq_coarse, 1)).astype(np.float32)
        offset = rng.uniform(-100.0, 100.0, size=(nfreq_coarse, 1)).astype(np.float32)
        for c in chunks:
            live = (np.asarray(c.scales) != 0)
            c.scales = np.where(live, scale, 0).astype(np.float32)
            c.offsets = np.where(live, offset, 0).astype(np.float32)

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


def _expect_raise(exc, f, *args, **kwds):
    try:
        f(*args, **kwds)
    except exc:
        return
    raise AssertionError(f'expected {getattr(f, "__name__", f)}() to raise {exc.__name__}')


def _bitwise_equal(a, b, what):
    (a, b) = (np.asarray(a), np.asarray(b))
    assert (a.shape, a.dtype) == (b.shape, b.dtype), f'{what}: {a.shape} {a.dtype} vs {b.shape} {b.dtype}'
    assert a.tobytes() == b.tobytes(), f'{what}: {int(np.count_nonzero(a != b))} of {a.size} elements differ'


def _by_hand(cp, config, chain, filenames, nblocks, nprelude, cpb, tau, prescale, seed, nfreq_bins, running):
    """The run done by hand (module docstring), with running weights if 'running', and a prelude
    of 'nprelude' blocks (0 for none). Returns a dict of what the run directory should hold."""

    from . import AssembledChunk, ChimeRunningWeights, GpuMaskFillingKernel, Pipeline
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

    ret['sigma2'] = None
    if nprelude > 0:
        med = np.zeros(nfreq)
        for f in range(nfreq):
            v = ret['prelude_filler'][:, 1, f].astype(np.float64)[seen[:, f]]
            med[f] = np.median(v) if v.size else 0.0
        W = ret['prelude_filler'][-1, 0].astype(np.float64)
        ret['sigma2'] = W * W * med

    rw = ChimeRunningWeights(config, nfreq_bins=nfreq_bins) if running else None
    weights = rw.weights if running else static_weights(config, ret['sigma2'])
    cd = ChimeDedisperser(config)
    cd.allocate()
    for (itree, wt) in enumerate(weights):
        cd.set_weights(itree, wt)

    keys = ('out_max', 'out_argmax', 'nmsq', 'weights', 'mask', 'omega', 'm', 'vhat')
    ret.update({key: [[] for _ in weights] for key in keys})
    ret.update(filler=[], record=[], masks=[], rfimask=[])
    for k in range(nblocks):
        block = chunks[k*cpb:(k+1)*cpb]
        (x, masks, state_h) = front_end(block, False, t_data + k * ntime)
        cd.process_chunk(x)
        vbar = variance_record_from_state(state_h, nfreq_bins)
        if running:
            rw.update(vbar, cd.acc)
        for itree in range(cd.ntrees):
            ret['out_max'][itree].append(cp.asnumpy(cd.out_max[itree][0]))
            ret['out_argmax'][itree].append(cp.asnumpy(cd.out_argmax[itree][0]))
            ret['nmsq'][itree].append(cp.asnumpy(cd.normalized_mean_square(itree)).astype(np.float32))
            ret['weights'][itree].append(np.array(weights[itree][0, :, 0]))       # in force for block k
            if running:
                ret['mask'][itree].append(rw.mask_rows[itree])
                ret['omega'][itree].append(rw.estimators[itree].omega)
                ret['m'][itree].append(rw.m[itree])
                ret['vhat'][itree].append(rw.estimators[itree].vhat)
        if running:
            weights = rw.weights
            for (itree, wt) in enumerate(weights):
                cd.set_weights(itree, wt)
        ret['filler'].append(np.stack([state_h[2], state_h[0]]))
        ret['record'].append(vbar)
        ret['masks'].append(_mask_diff(masks, [c.rfi_mask for c in block], False))
        ret['rfimask'] += masks
    return ret


def test_chime_offline_dedisperser(iteration=0, rng=None, verbose=False):
    """One random case of the comparison in the module docstring."""

    import cupy as cp
    from .ChimeOfflineDedisperser import BONSAI_DT_SAMPLE, ChimeOfflineDedisperser, ChimeOfflineRun
    from .test_assembled_chunk import _SCRATCH_DIR
    from .test_assembled_chunk_reader import TempChunkFiles

    rng = _default_rng(rng)
    u = rng.uniform()
    (weights, prelude) = ('static', True) if (u < 0.5) else (('running', True) if (u < 0.75) else ('running', False))
    running = (weights == 'running')
    (config, chain, chunks, nblocks, tau, prescale, seed) = _draw_case(rng, running)
    (nt, ntime) = (chunks[0].nt, chain.ntime)
    cpb = ntime // nt
    if running:
        # In two thirds of the draws, tau of at most 2 blocks: the filler then settles within
        # the run (or the prelude), the record becomes stable, and the estimator's weights become
        # nonzero. Otherwise up to the data's length (as for static weights), or without the
        # prelude up to twice that, so that the data are often shorter than tau: no minimum
        # length then.
        tmax = 2.0 if (rng.uniform() < 2/3) else (nblocks if prelude else 2 * nblocks)
        tau = ntime * BONSAI_DT_SAMPLE * rng.uniform(0.5, tmax)
    nfreq_bins = int(rng.integers(1, min(16, chain.nfreq) + 1))
    save_rfimask = (rng.uniform() < 0.8)
    s = ChimeOfflineDedisperser(config, chain, seed, weights=weights, prelude=prelude, prescale=prescale,
                                reweighting_timescale=tau, nfreq_bins=nfreq_bins, save_rfimask=save_rfimask,
                                nthreads=int(rng.integers(1, 4)))
    assert (s.weights, s.prelude, s.save_rfimask) == (weights, prelude, save_rfimask)

    # The argument rules of the constructor.
    _expect_raise(ValueError, ChimeOfflineDedisperser, config, chain, weights='static', prelude=False)
    _expect_raise(ValueError, ChimeOfflineDedisperser, config, chain, weights='bogus')
    if any(int(pt.num_early_triggers) > 0 for pt in config.primary_trees):
        _expect_raise(ValueError, ChimeOfflineDedisperser, config, chain, weights='running')

    # The length rules, with the prelude.
    t_block = ntime * s.dt_sample
    nprelude = min(nblocks, int(np.floor(2 * tau / t_block))) if prelude else 0
    if prelude:
        assert s.prelude_blocks(nblocks) == nprelude, (s.prelude_blocks(nblocks), nprelude)
    nshort = int(np.ceil(tau / t_block)) - 1               # the most blocks shorter than tau
    if prelude and (nshort >= 1):
        _expect_raise(ValueError, s.prelude_blocks, nshort)

    tag = (f'{weights} weights{"" if prelude else ", no prelude"}: nfreq={chain.nfreq} nt={nt} cpb={cpb}'
           f' nblocks={nblocks} nprelude={nprelude} tau={tau / t_block:.2f} blocks prescale={prescale:g}'
           f' ntrees={config.num_primary_trees}+et subbands={list(config.frequency_subband_counts)}')

    d = _SCRATCH_DIR if (_SCRATCH_DIR is not None) else __import__('tempfile').gettempdir()
    rundir = os.path.join(d, f'pirate_cod_{os.getpid()}_{iteration}')
    shutil.rmtree(rundir, ignore_errors=True)

    try:
        with TempChunkFiles(chunks, rng) as filenames:
            # With the prelude, data shorter than tau raise before anything is written. Without
            # it, there is no minimum length: the main run below is often shorter than tau.
            if prelude and (nshort >= 1):
                _expect_raise(ValueError, s.run, filenames[:nshort * cpb], rundir)
                assert not os.path.exists(rundir), tag

            m = s.run(filenames, rundir)
            want = _by_hand(cp, config, chain, filenames, nblocks, nprelude, cpb, tau, prescale, seed, nfreq_bins, running)

        run = ChimeOfflineRun(rundir)
        assert (run.nchunks, run.weights_mode, run.has_prelude) == (nblocks, weights, prelude), tag
        assert None not in want['prelude_masks'] + want['masks'], tag      # the counts are compared
        if prelude:
            assert m['prelude']['nblocks'] == nprelude, tag
            assert m['prelude']['mask_mismatch_samples'] == want['prelude_masks'], \
                f"{tag}: prelude mask counts {m['prelude']['mask_mismatch_samples']}, by hand {want['prelude_masks']}"
            _bitwise_equal(run.prelude_filler(), want['prelude_filler'], f'{tag}: prelude_filler')
            _bitwise_equal(run.sigma2(), want['sigma2'], f'{tag}: sigma2')
        else:
            assert (m['prelude'] is None) and (run.prelude_filler() is None) and (run.sigma2() is None), tag
        assert m['data']['mask_mismatch_samples'] == want['masks'], \
            f"{tag}: data mask counts {m['data']['mask_mismatch_samples']}, by hand {want['masks']}"

        _bitwise_equal(run.filler(), np.stack(want['filler']), f'{tag}: filler')
        if save_rfimask:
            _bitwise_equal(run.rfimask(), np.stack(want['rfimask']), f'{tag}: rfimask')
        else:
            assert run.rfimask() is None, tag
        _bitwise_equal(run.record(), np.stack(want['record']), f'{tag}: record')
        nonzero = 0
        for itree in range(run.ntrees):
            t = f'{tag}: tree {itree}'
            _bitwise_equal(run.out_max(itree, masked=False), np.stack(want['out_max'][itree]), f'{t}: out_max')
            _bitwise_equal(run.out_argmax(itree), np.stack(want['out_argmax'][itree]), f'{t}: out_argmax')
            _bitwise_equal(run.nmsq(itree), np.stack(want['nmsq'][itree]), f'{t}: nmsq')
            _bitwise_equal(run.weights(itree), np.stack(want['weights'][itree]), f'{t}: weights')
            if running:
                for key in ('omega', 'm', 'vhat'):
                    _bitwise_equal(getattr(run, key)(itree), np.stack(want[key][itree]), f'{t}: {key}')
                mask = np.stack(want['mask'][itree])
                _bitwise_equal(run.trigger_mask(itree), mask, f'{t}: trigger mask')
                masked = np.where(mask[:, :, None], np.float32(0), np.stack(want['out_max'][itree]))
                _bitwise_equal(run.out_max(itree), masked, f'{t}: masked out_max')
                nonzero += int(np.count_nonzero(run.weights(itree)))
            else:
                assert run.trigger_mask(itree) is None and run.omega(itree) is None, t
                _bitwise_equal(run.out_max(itree), np.stack(want['out_max'][itree]), f'{t}: out_max (static)')

        # global_max() masks by default, and is None if no trigger is above zero (a fully
        # masked run, which the short running draws without the prelude often are).
        for (g, kw) in ((run.global_max(steady=False), {}), (run.global_max(steady=False, masked=False), {'masked': False})):
            top = max(float(np.max(run.out_max(i, **kw))) for i in range(run.ntrees))
            assert (g is None) if (top <= 0) else (g['snr'] == top), (tag, kw, top, g)

        # The trigger mask's percentage after the burn-in (in the manifest, and from the reader
        # with a time cut), against a count by hand from the by-hand masks: each row counted
        # from its first unmasked chunk on, and from chunk c_min on.
        if running:
            def by_hand(c_min):
                (per, mtot, ntot, never) = ([], 0, 0, 0)
                for itree in range(run.ntrees):
                    mask = np.stack(want['mask'][itree])
                    (mm, nn) = (0, 0)
                    for row in range(mask.shape[1]):
                        live = np.flatnonzero(~mask[:, row])
                        if len(live) == 0:
                            never += 1
                            continue
                        c0 = max(int(live[0]), c_min)
                        (mm, nn) = (mm + int(np.count_nonzero(mask[c0:, row])), nn + max(mask.shape[0] - c0, 0))
                    per.append(100.0 * mm / nn if nn else None)
                    (mtot, ntot) = (mtot + mm, ntot + nn)
                return {'trees': per, 'all': (100.0 * mtot / ntot if ntot else None), 'rows_never_live': never}
            want_pct = by_hand(0)
            assert m['trigger_mask_percentage'] == want_pct, (tag, m['trigger_mask_percentage'], want_pct)
            assert run.manifest['trigger_mask_percentage'] == want_pct, tag
            t_chunk = run.nt_chunk * run.dt_sample
            for c_min in (0, 2, nblocks + 1):
                got = run.trigger_mask_percentage(tmin=c_min * t_chunk)
                assert got == by_hand(c_min), (tag, c_min, got, by_hand(c_min))
        else:
            assert 'trigger_mask_percentage' not in run.manifest, tag
            assert run.trigger_mask_percentage() is None, tag
    finally:
        shutil.rmtree(rundir, ignore_errors=True)

    if verbose:
        short = (not prelude) and (nblocks * t_block < tau)
        atomic_print(f'    test_chime_offline_dedisperser: {tag}: ok'
                     + (f'; {nonzero} nonzero weights' if running else '') + ('; shorter than tau' if short else ''))
