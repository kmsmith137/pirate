"""Wiring test of ChimeOfflineDedisperser, on a short synthetic acquisition.

Dispatched from ``python -m pirate_frb test --cfrb``. Needs a GPU.

A random small config, a random chain (test_chime_pipeline_runner.random_chain(), with a random
postpadding of p files, 0 half of the time) with a BonsaiMaskFiller with the drawn seed
and a reweighting timescale (= its prelude timescale, except as below) of a few chunks, then BonsaiSnrmapWeights and
ChimeDedisperser, make a pipeline (search_pipeline()). A
few chunks of random files (test_chime_pipeline_runner.make_file_sequence()) go through
ChimeOfflineDedisperser.run(), so that the prelude is sometimes the whole of the data and
sometimes capped at twice the timescale. Half the draws have the prelude, and half start from
zero without it. The run directory is then compared, BIT FOR BIT, with the same pieces run by
hand, which share nothing with the driver but the kernels and the classes that the estimator consists of (tested
on their own): the driver has a BonsaiSnrmapWeights in its chain, and by hand it is a ReferenceBonsaiSnrmapWeights. (A
chunk has fpch = 1 to 4 files.) A third of the draws have a testutils.ToySnrmapWeights instead of the BonsaiSnrmapWeights:
random weights, and half of the time a random trigger mask. Then the run directory has no diagnostics of
BonsaiSnrmapWeights, and ChimeRunReader must say so when it is asked for them. Another third have a testutils.ToyCautiousWeights:
then there are files with V and N_out, and with the sums over groups of channels. In half of the draws without BonsaiSnrmapWeights,
ChimeDedisperser has unweighted_dd_variance=False. Then there are no files nmsq_tree<i>.npy, and otherwise a weight that is NaN must
stop the run. The by-hand filler is BonsaiMaskFillingKernel launched directly (not the chain's
BonsaiMaskFiller), built from the filler's own var_weight and w_clamp, so that the two sides
share every number. By hand, the prelude and the data are ONE sequence of files, chunk g and its
postpadding being the files fpch*g ... fpch*g + fpch + p - 1 of it, so that with postpadding, that of the
last prelude chunk is the data's first files, and the last data chunk, which has no
postpadding, is not processed (N-1 of the N data chunks are):

  - Every chunk goes through a second copy of the chain WITHOUT its filler (with one context), a
    BonsaiMaskFillingKernel (with one state), a second ChimeDedisperser (in a chain of its own, with a toy
    transform that creates the weights), and a
    ReferenceBonsaiSnrmapWeights, updated after every chunk from the record entry and unweighted_dd_variance, whose
    weights are those of the next chunk.
  - In the prelude: the files are in reverse order, each decoded on the CPU (the intensity, and the
    RFI mask from the CPU's weights) and reversed in time with numpy (not
    MsgpackFile.time_reversed()). Only the masks are compared, with the saved masks reversed by numpy (the
    manifest's counts).
  - In the data, forwards, what is compared is: coarse_snr, argmax_token, nmsq (normalized_mean_square()), the
    weights in force, the trigger mask, Omega, m and vhat, the record and filler.npy, the mask
    counts, and the chain's mask of every file (rfimask.npy; in a fifth of the draws the run
    does not save it, and in a fifth the chain has no extractor: the reader then gives None, and without an
    extractor the counts are None too). The trigger mask is equal in every chunk and tree in which
    m is positive everywhere; otherwise more rows can be masked by hand, but not fewer (see
    test_bonsai_snrmap_weights.py). The files have stationary statistics, and
    there are enough chunks, that the estimator's weights become nonzero within the run.
  - ChimeRunReader.live() is compared with the by-hand mask and weights in force; and the accessors
    that ChimeRunReader shares with BonsaiRunReader (tree_geometry(), trial_live(), weights_at(),
    live_triggers(), winner()) with the by-hand arrays and decode().

Also the counters of failed fits, in up to two toy transforms (ToyFitCounters).

Also the length rules: with the prelude, the number of prelude chunks is min(T, 2 tau) in whole
chunks, but at least one (T the selected data, all N chunks, whatever the postpadding; tau the chain's
prelude_timescale, which is the filler's reweighting timescale), and data shorter than tau raise before anything is written; without the
prelude, data shorter than tau run.
The refusals of a chain with BonsaiSnrmapWeights but without
a filler, and of one without a dedisperser, which leave no run directory; and of globals with a wrong shape or dtype
(_test_check_globals()). And v_nout.npy, if the global V starts before the chunk (_test_noise_variances()). The
chain is freed at the end of the run. With postpadding, the run directory covers the N-1 processed chunks (files.txt, rfimask.npy, the
manifest's nchunks), and the manifest records nt_postpadding and the last chunk's files, which
ChimeRunReader reads back (and its label() names the postpadding). The metadata of snrmap.asdf
(SnrMapFile, md5s verified) against the files and the config. And ChimeRunReader reads the directory back, the trigger mask applied to
coarse_snr and global_max() by default, and refuses it when snrmap.asdf or another file that
every run has is missing, or once a weights file has the wrong shape.

MEASURED, by mutating the code: the iterations out of 20 (seed 137, this test alone) that fail. Of the 20 draws, 9
have a prelude, 9 have a BonsaiSnrmapWeights, and 6 of these have nonzero weights in force within the run.

  - The prelude's files in forward order (each still reversed): 9.
  - The dedisperser's input is 0 in the prelude: 9.
  - ChimeRunReader.steady_it0() counts from the first chunk of the data: 9.
  - BonsaiSnrmapWeights uses unweighted_dd_variance_{i} of the chunk before: 9.
  - BonsaiSnrmapWeights gives each chunk the weights of the chunk before: 6.
  - Omega, m and vhat written to the row of the next chunk, or the last chunk not finished: 9.
  - The trigger mask written to the row of the next chunk: 13. The same for nmsq: 10.
  - A weight that is NaN doesn't stop the run: 3 (the draws with a ToyCautiousWeights and nmsq).
"""

import gc
import json
import os
import shutil
import weakref

import numpy as np
import yaml

from ..pipeline import Pipeline
from ..utils import atomic_print
from ..tests.pipeline_testutils import ToyGlobalSource, default_rng as _default_rng, init_context, make_context, make_params, make_plan, run_batch
from ..vibe_coded.testutils import weight_arrays
from .testutils import ToyCautiousWeights, ToySnrmapWeights, ToyFitCounters


def random_search_config(rng):
    """A small random DedispersionConfig for data in files, and the geometry of the files.

    Returns (config, nfreq_coarse, nupfreq, nt_coarse, fpch), with fpch files per chunk. Configs that
    ChimeDedisperser rejects with unweighted_dd_variance=True are redrawn, and so are those that BonsaiSnrmapWeights rejects for every
    number of DM bins (tree 0 too small for nclip0 = 32). For the others, :func:`random_search_nbins`
    draws the number of DM bins."""

    from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
    from ..vibe_coded.ChimeDedisperser import ChimeDedisperser
    from .ChimeOfflineDedisperser import NANOSECONDS_PER_FPGA_COUNT
    from .ChimeTreeAdapter import ChimeTreeAdapter
    from .test_chime_pipeline_runner import random_coarse_geometry
    from .test_chime_transfer_matrix import usable_nbins

    for _ in range(200):
        (nfreq_coarse, nupfreq) = random_coarse_geometry(rng)
        nfreq = nfreq_coarse * nupfreq
        nt_coarse = 64 * int(rng.integers(1, 3))            # nt = 1024 or 2048
        nt = 16 * nt_coarse
        fpch = int(rng.integers(1, 5))

        config = DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=0,
                                                force_float32=True, single_beam=True)
        config.zone_nfreq = [nfreq]
        config.zone_nfreq_coarse = [nfreq_coarse]
        config.zone_freq_edges = [400.0, 800.0]
        config.time_samples_per_chunk = fpch * nt
        # The files' sample time (make_file_sequence()'s 384 FPGA counts per sample), as in
        # configs/chimefrb/: the run's snrmap file requires the config to agree with its timing.
        config.time_sample_ms = 384 * NANOSECONDS_PER_FPGA_COUNT / 1.0e6
        try:
            config.validate()
            plan = DedispersionPlan(config, input_freq_descending=True)
            params = make_params(fpch * nt, 0)
            dedisperser = ChimeDedisperser(params, unweighted_dd_variance=True)
            init_context(Pipeline([ToyGlobalSource(params, weight_arrays(plan)), dedisperser]), plan)
            nclip = ChimeTreeAdapter(config).nclip
        except (RuntimeError, ValueError):
            continue
        if usable_nbins(config, nclip):
            return (config, nfreq_coarse, nupfreq, nt_coarse, fpch)

    raise RuntimeError('test_chime_offline_dedisperser: no usable config in 200 draws')


def random_search_nbins(rng, config):
    """A random number of DM bins, up to 8, for BonsaiSnrmapWeights with a :func:`random_search_config`."""
    from .ChimeTreeAdapter import ChimeTreeAdapter
    from .test_chime_transfer_matrix import random_nbins
    return random_nbins(rng, config, ChimeTreeAdapter(config).nclip)


def _draw_case(rng):
    """A random case: (config, chain, files, nchunks_tot, prescale, seed).

    The config is a :func:`random_search_config`. The chain has no mask filler yet: :func:`with_filler`
    appends one, with the seed and a timescale the caller draws. The files make 'nchunks_tot' chunks, of
    which the last is not processed if the chain has postpadding."""

    from .test_chime_pipeline_runner import make_file_sequence, random_chain, random_postpadding_files

    (config, nfreq_coarse, nupfreq, nt_coarse, fpch) = random_search_config(rng)
    (nfreq, nt) = (nfreq_coarse * nupfreq, 16 * nt_coarse)

    # Enough chunks for some of the estimator's weights to become nonzero: a bin's first
    # prediction comes once its sweeps lie inside the data, and its first weights 4 chunks
    # later.
    nchunks_tot = int(rng.integers(8, 15))
    beam_id = int(rng.integers(0, 1 << 31))
    ifile0 = fpch * int(rng.integers(nchunks_tot, 1000))      # the prelude's timestamps stay >= 0
    files = make_file_sequence(rng, fpch * nchunks_tot, nfreq_coarse, nupfreq, nt_coarse, ifile0, beam_id)
    chain = random_chain(rng, nfreq, nfreq_coarse, fpch * nt, nt * random_postpadding_files(rng, fpch))

    # Stationary statistics, so that the record is stable enough for the estimator: each
    # channel keeps one scale and offset in every file (make_file_sequence() draws them per
    # coarse sample, which makes the variance jump by orders of magnitude).
    scale = rng.uniform(0.5, 2.0, size=(nfreq_coarse, 1)).astype(np.float32)
    offset = rng.uniform(-100.0, 100.0, size=(nfreq_coarse, 1)).astype(np.float32)
    for c in files:
        live = (np.asarray(c.scales) != 0)
        c.scales = np.where(live, scale, 0).astype(np.float32)
        c.offsets = np.where(live, offset, 0).astype(np.float32)

    # Saved masks at the resolution of the chain's extractor, as in CHIME's files, so that the
    # mask counts are always compared. Random bits: a mask compared without its reversal, or
    # reversed twice, gives a different count.
    nr = nfreq_coarse
    for c in files:
        c.nrfifreq = nr
        c.rfi_mask = rng.integers(0, 256, size=(nr, nt // 8), dtype=np.uint8)

    prescale = float(rng.choice([1.0, 1.0e-4, rng.uniform(0.01, 100.0)]))
    seed = int(rng.integers(1, 1 << 62))
    return (config, chain, files, nchunks_tot, prescale, seed)


def with_filler(chain, tau, seed):
    """'chain' followed by a BonsaiMaskFiller.

    The filler is appended by test_chime_pipeline_runner.append_filler(). It has
    bonsai's variance timescale (200 s), reweighting_timescale = tau (seconds), and 'seed'."""
    from . import BonsaiMaskFiller
    from .test_chime_pipeline_runner import append_filler
    return append_filler(chain, BonsaiMaskFiller(make_params(chain.nt_unpadded, chain.nt_postpadding, seed=seed), 200.0, tau))


def search_pipeline(chain, nfreq_bins, nbins, toy=None, dedisperse=True, unweighted_dd_variance=True):
    """The Pipeline of a search.

    Its transforms are those of 'chain' (which ends in its filler, :func:`with_filler`), then
    BonsaiSnrmapWeights (with 'nfreq_bins' and 'nbins') and ChimeDedisperser. With 'toy', a
    testutils.ToySnrmapWeights, that one is used instead of BonsaiSnrmapWeights. With dedisperse=False, there is no
    ChimeDedisperser. Otherwise, it gets 'unweighted_dd_variance', which BonsaiSnrmapWeights needs to be True."""
    from . import BonsaiSnrmapWeights
    from ..vibe_coded import ChimeDedisperser
    transforms = list(chain.clone().transforms)
    if toy is None:
        transforms.append(BonsaiSnrmapWeights(chain.params, nfreq_bins=nfreq_bins, nbins=nbins))
    else:
        transforms.append(type(toy).from_yaml_dict(toy.to_yaml_dict(), chain.params))
    if dedisperse:
        transforms.append(ChimeDedisperser(chain.params, unweighted_dd_variance=unweighted_dd_variance))
    return Pipeline(transforms)


def _mask_diff(new, saved, reverse):
    """The number of mask samples where the chain's masks differ from the saved ones.

    The chain's masks of a chunk are 'new', bit-packed. The files' saved masks are reversed in time
    first if 'reverse'; None if a saved mask is missing or has another shape, or if 'new' is empty
    (a chain without extractor)."""
    if (not new) or any((b is None) or (np.shape(b) != a.shape) for (a, b) in zip(new, saved)):
        return None
    n = 0
    for (a, b) in zip(new, saved):
        bits_b = np.unpackbits(np.asarray(b), axis=1, bitorder='little')
        if reverse:
            bits_b = bits_b[:, ::-1]
        n += int(np.count_nonzero(np.unpackbits(a, axis=1, bitorder='little') != bits_b))
    return n


def _expect_raise(exc, f, *args, match=None, **kwds):
    """Asserts that f(*args, **kwds) raises 'exc'.

    If 'match' is not None, the exception's message must contain the substring 'match'."""
    name = getattr(f, "__name__", f)
    try:
        f(*args, **kwds)
    except exc as e:
        if (match is not None) and (match not in str(e)):
            raise AssertionError(f'expected the {exc.__name__} from {name}() to mention {match!r}, got: {e}')
        return
    raise AssertionError(f'expected {name}() to raise {exc.__name__}')


def _bitwise_equal(a, b, what):
    (a, b) = (np.asarray(a), np.asarray(b))
    assert (a.shape, a.dtype) == (b.shape, b.dtype), f'{what}: {a.shape} {a.dtype} vs {b.shape} {b.dtype}'
    assert a.tobytes() == b.tobytes(), f'{what}: {int(np.count_nonzero(a != b))} of {a.size} elements differ'


def _run_and_check_freed(s, files, rundir):
    """s.run(files, rundir), and a check that the chain is freed at the end.

    It must be freed without the help of python's garbage collector: the next beam needs its GPU
    memory."""
    refs = []
    clone = Pipeline.clone

    def clone_and_watch(pipeline):
        chain = clone(pipeline)
        refs.append(weakref.ref(chain))
        return chain

    Pipeline.clone = clone_and_watch
    gc.disable()
    try:
        m = s.run(files, rundir)
        assert (len(refs) == 1) and (refs[0]() is None), 'ChimeOfflineDedisperser.run() has not freed its chain'
    finally:
        gc.enable()
        Pipeline.clone = clone
    return m


def _by_hand(cp, config, chain, filenames, nchunks_tot, nprelude, fpch, prescale, nfreq_bins, nbins, toy, has_variance):
    """The run done by hand (module docstring).

    It has a prelude of 'nprelude' chunks (0 for none), on data of 'nchunks_tot' chunks, of which all but
    the last are processed if the chain has postpadding. 'chain' ends in its BonsaiMaskFiller
    (with_filler()). The weights are those of a ReferenceBonsaiSnrmapWeights, or of 'toy' (a
    ToySnrmapWeights) if it is not None. 'has_variance' is ChimeDedisperser's argument unweighted_dd_variance.
    Returns a dict of what the run directory should hold (with 'toy': without BonsaiSnrmapWeights' diagnostics)."""

    from . import MsgpackFile, BonsaiMaskFiller, BonsaiMaskFillingKernel, ReferenceBonsaiSnrmapWeights
    from ..vibe_coded.ChimeDedisperser import ChimeDedisperser
    from ..vibe_coded.ChimeDedisperser import normalized_mean_square
    from .ChimeVarianceRingbuf import variance_record
    from .test_chime_pipeline_runner import OracleChain, decode_chunk

    files = [MsgpackFile.read(fn) for fn in filenames]
    ((nfreq,), (nfreq_coarse,), ntime) = (config.zone_nfreq, config.zone_nfreq_coarse, chain.nt_unpadded)
    (nt, fpc, beam_id) = (files[0].nt, files[0].fpga_counts_per_sample, files[0].beam_id)
    n = nprelude * fpch
    t_data = files[0].fpga_begin // fpc                   # the data's first sample
    t_prelude = t_data - n * nt                           # the prelude's

    p = chain.nt_postpadding // nt
    nproc = nchunks_tot - (1 if (p > 0) else 0)
    # One copy of the chain for the whole sequence, prelude and data: its pstate carries over. It
    # is the chain WITHOUT its filler, which runs separately below: with it, the chunk would be
    # filled twice.
    f = chain.transforms[-1]
    assert isinstance(f, BonsaiMaskFiller), f'expected the chain to end in its filler, got {f!r}'
    plan = make_plan(1, nfreq, nfreq_coarse, ntime, config=config)
    oracle = OracleChain(cp, Pipeline(list(chain.transforms[:-1])), plan, fpch, beam_id, t_prelude)
    # The filler's own rates (not from_timescales()): the comparison stays exact.
    f = BonsaiMaskFiller(f.params, f.variance_timescale, f.reweighting_timescale)
    init_context(f, plan)
    filler = BonsaiMaskFillingKernel(nfreq, nfreq_coarse, ntime, f.var_weight, f.w_clamp, f.seed)
    state = filler.make_state()

    # The sequence: the prelude's files (the first n, in reverse order, each reversed in time),
    # then the data's, as (file, reversed) pairs. Chunk g of it starts at sample t_prelude +
    # g * ntime, and is the g-th chunk for the estimators and the dedisperser, too.
    seq = [(c, True) for c in files[:n][::-1]] + [(c, False) for c in files]

    def front_end(g):
        """Chunk g of the sequence, through the chain and the filler.

        The chain sees the postpadding too, and the filler only the chunk. Returns
        (x, masks, state, the chunk's files)."""
        cs = seq[fpch*g : fpch*g + fpch + p]
        (masks, out) = oracle.launch(*decode_chunk([c for (c, _) in cs], prescale, [rev for (_, rev) in cs]), g)
        (gi, gm) = (cp.asarray(out['intensity'][0, :, :ntime]), cp.asarray(out['rfi_mask'][0, :, :ntime//32]))
        x = cp.empty((1, nfreq, ntime), dtype=cp.float32)
        filler.launch(x[0], state, gi, gm, beam_id, t_prelude + g * ntime)
        return (x, masks, cp.asnumpy(state), [c for (c, _) in cs[:fpch]])

    rw = ReferenceBonsaiSnrmapWeights(config, nfreq_bins=nfreq_bins, nbins=nbins) if (toy is None) else None
    G = (1, nfreq, nfreq_coarse, ntime, 0)
    cd = ChimeDedisperser(make_params(*G[3:]), unweighted_dd_variance=has_variance)
    plan = make_plan(*G, config=config, complete=True)
    source = ToyGlobalSource(cd.params, weight_arrays(plan))
    dd_chain = Pipeline([source, cd])
    ctx = make_context(dd_chain, plan)
    rfi_mask = cp.zeros((1, nfreq_coarse, ntime // 32), dtype=cp.uint32)      # not used

    keys = ('coarse_snr', 'argmax_token', 'nmsq', 'weights', 'mask', 'omega', 'm', 'vhat')
    ret = {key: [[] for _ in range(cd.ntrees)] for key in keys}
    ret.update(filler=[], record=[], masks=[], prelude_masks=[], rfimask=[], v_nout=[], group_sums=[])
    for g in range(nprelude + nproc):
        (x, masks, state_h, chunk) = front_end(g)
        weights = rw.weights if (toy is None) else toy.values(g)[0]               # in force for chunk g
        source.values = {f'snrmap_weights_{i}': w for (i, w) in enumerate(weights)}
        with run_batch(ctx, x, rfi_mask, ichunk=g) as b:
            dd_chain.launch(ctx)
            names = ('snrmap_weights', 'coarse_snr', 'argmax_token') + ('unweighted_dd_variance',) * has_variance
            out = {name: [x.copy() for x in ctx.get_tree_arrays(name)] for name in names}
        if toy is None:
            vbar = variance_record(state_h[0], state_h[2], nfreq_bins)
            rw.update(vbar, out['unweighted_dd_variance'])
        if g < nprelude:
            ret['prelude_masks'].append(_mask_diff(masks, [c.rfi_mask for c in chunk], True))
            continue

        # The run directory has the data chunks only.
        for itree in range(cd.ntrees):
            ret['coarse_snr'][itree].append(cp.asnumpy(out['coarse_snr'][itree][0]))
            ret['argmax_token'][itree].append(cp.asnumpy(out['argmax_token'][itree][0]))
            if has_variance:
                nmsq = normalized_mean_square(out['unweighted_dd_variance'][itree], out['snrmap_weights'][itree])
                ret['nmsq'][itree].append(cp.asnumpy(nmsq).astype(np.float32))
        ret['masks'].append(_mask_diff(masks, [c.rfi_mask for c in chunk], False))
        ret['rfimask'] += masks
        if toy is not None:
            for (itree, tree) in enumerate(cd.trees):
                mask = toy.values(g)[1][itree][0] if toy.trigger_mask else np.zeros(int(tree.ndm_out))
                ret['mask'][itree].append(mask.astype(bool))
                ret['weights'][itree].append(weights[itree][0])                     # with a time axis: (ndm_wt, nt_wt, N, P)
            if isinstance(toy, ToyCautiousWeights):
                (N_out, sums) = toy.noise(g)
                ret['v_nout'].append(np.stack([state_h[0], N_out[0, :, ntime // 32 - 1]]))
                ret['group_sums'].append(sums)
            continue

        for itree in range(cd.ntrees):
            ret['weights'][itree].append(np.array(weights[itree][0, :, 0]))
            ret['mask'][itree].append(rw.mask_rows[itree])
            ret['omega'][itree].append(rw.estimators[itree].omega)
            ret['m'][itree].append(rw.m[itree])
            ret['vhat'][itree].append(rw.estimators[itree].vhat)
        ret['filler'].append(np.stack([state_h[2], state_h[0]]))
        ret['record'].append(vbar)
    return ret


def _check_common_accessors(rng, run, want, tag, toy=None):
    """Checks ChimeRunReader's side of the interface it shares with BonsaiRunReader.

    It is checked against the by-hand arrays ('want', from _by_hand()) and the plan. 'toy' is the
    ToySnrmapWeights, if the run has one."""
    assert (run.code, run.deterministic) == ('pirate', True), tag
    edges = list(run.config.zone_freq_edges)
    assert run.freq_range() == (edges[0], edges[-1]), tag
    for itree in range(run.ntrees):
        t = f'{tag}: tree {itree}'
        tree = run.plan.trees[itree]
        g = run.tree_geometry(itree)
        (ndm_out, nt_out) = (int(tree.ndm_out), int(tree.nt_out))
        assert (g.ndm, g.nt_per_chunk, g.nt_cell * nt_out, g.lag) == (ndm_out, nt_out, run.nt_chunk, 0.0), t
        assert (g.dm_min, g.dm_max) == (float(tree.dm_min), float(tree.dm_max)), t
        assert (g.nprofiles, g.nspectral) == (int(tree.nprofiles), int(tree.frequency_subbands.N)), t
        # Every tree searches the full band, as one of its subbands.
        assert sum(1 for b in g.bands if np.allclose(b, run.freq_range())) == 1, (t, g.bands)

        mask = np.stack(want['mask'][itree])                          # (nchunks, ndm_out)
        w = np.stack(want['weights'][itree])                          # (nchunks, ndm_wt, N, P), or (nchunks, ndm_wt, nt_wt, N, P)
        ndm_wt = w.shape[1]
        it0 = np.maximum(run.plan.compute_steady_state_it0(itree) - run.nprelude * nt_out, 0)     # the dedisperser starts with the prelude
        assert np.array_equal(run.steady_it0(itree), it0), t

        # Without files of the weights, but with nmsq: a trial is live in a chunk if its nmsq is positive. (Then its weight is nonzero in some part of
        # the chunk. The converse is not true at the start of a run: the weight can be nonzero only at times when the output is
        # still 0.) Without nmsq, all trials are taken to be live in all chunks with a steady output.
        if toy is not None:
            tl = run.trial_live(itree)
            assert tl.shape == (run.nchunks, ndm_out, g.nspectral, g.nprofiles), t
            for row in range(ndm_out):
                if run.has_nmsq:
                    cell = (row * ndm_wt) // ndm_out
                    on = np.stack(want['nmsq'][itree])[:, cell] > 0                 # (nchunks, N, P)
                    has_weight = (w[:, cell] > 0).any(axis=1)
                    steady = np.arange(run.nchunks) * nt_out >= it0[row]            # the whole chunk has a steady output
                    assert not (on & ~has_weight).any() and np.array_equal(on[steady], has_weight[steady]), f'{t}: nmsq row {row}'
                else:
                    on = np.broadcast_to(((np.arange(run.nchunks) * nt_out + nt_out - 1) >= it0[row])[:, None, None], tl[:, row].shape)
                assert np.array_equal(tl[:, row], ~mask[:, row, None, None] & on), f'{t}: trial_live row {row}'
            assert np.array_equal(run.live(itree), tl.all(axis=(2, 3))), t
            assert (run.weights_in_force(itree) is None) and (run.weights_at(itree, [0.0]) is None), t
            w = None

        # A trial is live in a row: the row is not masked, and the trial's weight in force in
        # the row's weight cell is nonzero.
        tl = run.trial_live(itree)
        for row in range(ndm_out if (toy is None) else 0):
            cell = (row * ndm_wt) // ndm_out
            _bitwise_equal(tl[:, row], ~mask[:, row, None, None] & (w[:, cell] > 0), f'{t}: trial_live row {row}')

        # The weights at random DMs (some outside the tree): those of the cell holding the DM.
        dms = rng.uniform(g.dm_min - 0.1 * (g.dm_max - g.dm_min), g.dm_max + 0.1 * (g.dm_max - g.dm_min), size=5)
        got = run.weights_at(itree, dms)
        for (j, dm) in enumerate(dms if (toy is None) else []):
            cells = [k for k in range(ndm_wt) if g.dm_min + k * (g.dm_max - g.dm_min) / ndm_wt <= dm < g.dm_min + (k + 1) * (g.dm_max - g.dm_min) / ndm_wt]
            assert np.array_equal(got[:, j], w[:, cells[0]] if cells else np.zeros_like(w[:, 0])), (t, dm)
        assert np.allclose(run.weight_dms(itree), g.dm_min + (np.arange(ndm_wt) + 0.5) * (g.dm_max - g.dm_min) / ndm_wt), t

        # The live triggers: coarse_snr with the trigger mask's rows and the unsteady times zeroed.
        ttot = np.arange(run.nchunks)[:, None] * nt_out + np.arange(nt_out)[None, :]
        coarse_snr = np.stack(want['coarse_snr'][itree])
        keep = ~mask[:, :, None] & (ttot[:, None, :] >= it0[None, :, None])
        (v, s) = run.live_triggers(itree)
        assert s is None, t
        _bitwise_equal(v, np.where(keep, coarse_snr, np.float32(0)), f'{t}: live_triggers')

        # The winner of the largest live trigger: its trial's width and band are the
        # TreeGeometry's for the decoded profile and subband.
        if v.max() > 0:
            (c, idm, it) = np.unravel_index(int(np.argmax(v)), v.shape)
            win = run.winner(itree, c, idm, it)
            d = run.decode(itree, c, idm, it)
            ((n, p),) = win['trials']
            assert p == d['profile'] and np.isclose(g.widths[p] * run.dt_sample, d['width']), (t, g.widths, d)
            assert np.allclose(g.bands[n], (d['freq_lo'], d['freq_hi'])) and win['band'] == g.bands[n], (t, g.bands, d)


def _check_diagnostics(rng, run, m, want, tag):
    """Checks the files that only a run with BonsaiSnrmapWeights has.

    These files, and what ChimeRunReader computes from them, are checked against the by-hand arrays
    ('want', from _by_hand(), whose masks are replaced by the run's, see below). 'm' is the
    manifest. Returns the number of nonzero weights."""

    nproc = run.nchunks
    _bitwise_equal(run.filler(), np.stack(want['filler']), f'{tag}: filler')
    _bitwise_equal(run.record(), np.stack(want['record']), f'{tag}: record')
    nonzero = 0
    for itree in range(run.ntrees):
        t = f'{tag}: tree {itree}'
        _bitwise_equal(run.nmsq(itree), np.stack(want['nmsq'][itree]), f'{t}: nmsq')
        _bitwise_equal(run.weights(itree), np.stack(want['weights'][itree]), f'{t}: weights')
        for key in ('omega', 'm', 'vhat'):
            _bitwise_equal(getattr(run, key)(itree), np.stack(want[key][itree]), f'{t}: {key}')
        # The trigger mask (see the module docstring). Where the two differ, the run's is used from here on.
        (mask, by_hand_mask) = (np.array(run.trigger_mask(itree)), np.stack(want['mask'][itree]))
        assert (mask.shape, mask.dtype) == (by_hand_mask.shape, by_hand_mask.dtype), t
        for k in range(nproc):
            if np.all(want['m'][itree][k] > 0):
                assert np.array_equal(mask[k], by_hand_mask[k]), f'{t}: the trigger masks of chunk {k} differ'
            else:
                assert not np.any(mask[k] & ~by_hand_mask[k]), f'{t}: chunk {k}: a row is masked only in the run'
        want['mask'][itree] = list(mask)
        nonzero += int(np.count_nonzero(run.weights(itree)))

    # The live rows, by hand: unmasked, and every weight in force in the row's weight cell
    # nonzero.
    lives = []
    for itree in range(run.ntrees):
        mask = np.stack(want['mask'][itree])
        w = np.stack(want['weights'][itree])                       # (nproc, ndm_wt, N, P)
        (ndm_out, ndm_wt) = (mask.shape[1], w.shape[1])
        live = np.zeros(mask.shape, dtype=bool)
        for row in range(ndm_out):
            cell = (row * ndm_wt) // ndm_out
            live[:, row] = ~mask[:, row] & np.array([bool(np.all(w[c, cell] > 0)) for c in range(nproc)])
        _bitwise_equal(run.live(itree), live, f'{tag}: tree {itree}: live rows')
        lives.append(live)
    _check_common_accessors(rng, run, want, tag)

    # The trigger mask's percentage after the burn-in (in the manifest, and from the reader
    # with a time cut), against a count by hand from the by-hand masks: each row counted
    # from its first live chunk on, and from chunk c_min on.
    def by_hand(c_min):
        (per, mtot, ntot, never) = ([], 0, 0, 0)
        for itree in range(run.ntrees):
            mask = np.stack(want['mask'][itree])
            (mm, nn) = (0, 0)
            for row in range(mask.shape[1]):
                live = np.flatnonzero(lives[itree][:, row])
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
    for c_min in (0, 2, nproc + 1):
        got = run.trigger_mask_percentage(tmin=c_min * t_chunk)
        assert got == by_hand(c_min), (tag, c_min, got, by_hand(c_min))
    return nonzero


def _check_with_toy(rng, run, m, want, toy, has_variance, tag):
    """The same as _check_diagnostics(), for a run with 'toy', a ToySnrmapWeights.

    Here, there are no files of BonsaiSnrmapWeights, and what needs them says so. With a
    ToyCautiousWeights, there are other files. 'has_variance' is ChimeDedisperser's argument unweighted_dd_variance."""
    from .run_helpers import open_run

    cautious = isinstance(toy, ToyCautiousWeights)
    assert (run.has_bonsai_diagnostics, run.has_nmsq, run.has_group_sums) == (False, has_variance, cautious), tag
    assert (m['estimator'] is None) and (m['trigger_mask_percentage'] is None), tag
    files = {'manifest.json', 'files.txt', 'snrmap.asdf'}
    files |= {f'mask_tree{i}.npy' for i in range(run.ntrees) if toy.trigger_mask}
    files |= {f'nmsq_tree{i}.npy' for i in range(run.ntrees) if has_variance} | ({'v_nout.npy', 'group_sums.npy'} if cautious else set())
    assert set(os.listdir(run.rundir)) - {'rfimask.npy'} == files, (tag, os.listdir(run.rundir))

    for itree in range(run.ntrees):
        _bitwise_equal(run.trigger_mask(itree), np.stack(want['mask'][itree]), f'{tag}: tree {itree}: trigger_mask')
        for f in (run.weights, run.omega, run.m, run.vhat):
            _expect_raise(ValueError, f, itree, match='no BonsaiSnrmapWeights')
        if has_variance:
            _bitwise_equal(run.nmsq(itree), np.stack(want['nmsq'][itree]), f'{tag}: tree {itree}: nmsq')
        else:
            _expect_raise(ValueError, run.nmsq, itree, match='unweighted_dd_variance')
    assert (run.filler() is None) and (run.record() is None), tag
    if cautious:
        _bitwise_equal(run.v_nout(), np.stack(want['v_nout']), f'{tag}: v_nout')
        _bitwise_equal(run.group_sums(), np.stack(want['group_sums']), f'{tag}: group_sums')
    else:
        for f in (run.v_nout, run.group_sums):
            _expect_raise(ValueError, f, match='no CautiousSnrmapWeights')

    _check_common_accessors(rng, run, want, tag, toy)
    assert type(open_run(run.rundir)) is type(run), tag


def _test_check_globals(rng, config):
    """ChimeRunWriter.check_globals(): a global that is missing, or has a wrong shape or dtype, is refused."""
    from .ChimeRunWriter import ChimeRunWriter

    G = (1, config.zone_nfreq[0], config.zone_nfreq_coarse[0], int(config.time_samples_per_chunk), 0)
    plan = make_plan(*G, config=config)
    arrays = weight_arrays(plan)
    for (i, tree) in enumerate(plan.trees):
        shape = (int(tree.ndm_out), int(tree.nt_out))             # per beam
        arrays.update({f'coarse_snr_{i}': (shape, 'float32'), f'argmax_token_{i}': (shape, 'uint32'),
                       f'unweighted_dd_variance_{i}': (arrays[f'snrmap_weights_{i}'][0], 'float32'),
                       f'trigger_mask_{i}': (shape[:1], 'uint8')})

    def check(arrays):
        chain = Pipeline([ToyGlobalSource(make_params(*G[3:]), arrays)])
        ChimeRunWriter.check_globals(chain, make_context(chain, plan))

    check(arrays)
    name = str(rng.choice(['coarse_snr', 'argmax_token', 'trigger_mask', 'unweighted_dd_variance', 'snrmap_weights'])) + f'_{rng.integers(len(plan.trees))}'
    (shape, dtype) = arrays[name]
    axis = int(rng.integers(len(shape)))
    for bad in ((shape[:axis] + (shape[axis] + 1,) + shape[axis+1:], dtype), (shape, 'float64')):
        _expect_raise(ValueError, check, {**arrays, name: bad}, match=f"'{name}'")
    del arrays[name]
    if name not in ('trigger_mask_0', 'unweighted_dd_variance_0'):           # without these two, the run directory has less files
        _expect_raise(ValueError, check, arrays, match=f"'{name}'")


def _expected_fits(fits, nprelude, nproc, nfreq):
    """What the manifest should say about the counters of the transforms 'fits', which are ToyFitCounters."""
    ret = []
    for t in fits:
        values = [t.values(k) for k in range(nprelude + nproc)]                  # the prelude's chunks come first
        (failed, flagged) = ([bool(v[i].any()) for v in values] for i in (0, 1))
        chunks = lambda x: [k for k in range(nproc) if x[nprelude + k]]
        ret.append(dict(class_name='ToyFitCounters', nfreq=nfreq, prelude_failed=sum(failed[:nprelude]), prelude_flagged=sum(flagged[:nprelude]),
                        failed_chunks=chunks(failed), flagged_chunks=chunks(flagged),
                        floored_channels=([v[2] for v in values[nprelude:]] if t.floor else None)))
    return ret


class _ToyNoise(ToyGlobalSource):
    """A ToyGlobalSource that looks to ChimeRunWriter like a pipeline with a CautiousSnrmapWeights."""

    def to_yaml_dict(self):
        return {'class_name': '_ToyNoise'}

    def group_sums(self, ctx):
        import cupy as cp
        return cp.zeros((2, 256, self.nt_unpadded // 512), dtype=cp.float32)


def _test_noise_variances(rng, config):
    """ChimeRunWriter: v_nout.npy has V and N_out at the last vbin (32 samples) of the chunk.

    V can start before the chunk, as that of IntensityVarianceEstimator does, and both have values for the postpadding. A V that is too short is refused."""
    import tempfile
    from .ChimeRunWriter import ChimeRunWriter
    from .test_msgpack_file import _SCRATCH_DIR

    (F, C, U) = (config.zone_nfreq[0], config.zone_nfreq_coarse[0], int(config.time_samples_per_chunk))
    (look, post, nu) = (int(rng.integers(0, 17)), int(rng.integers(0, U//32 + 1)), U // 32)          # lengths in vbins
    plan = make_plan(1, F, C, U, config=config)
    arrays = {'V': ((F, look + nu + post), 'float32'), 'N_out': ((F, nu + post), 'float32')}
    for (i, tree) in enumerate(plan.trees):
        shape = (int(tree.ndm_out), int(tree.nt_out))             # per beam
        arrays.update({f'coarse_snr_{i}': (shape, 'float32'), f'argmax_token_{i}': (shape, 'uint32')})
    source = _ToyNoise(make_params(U, 32*post), arrays)
    source.values = {name: np.zeros(1, dtype=dtype) for (name, (_, dtype)) in arrays.items()}
    source.values.update({name: rng.uniform(size=(1, *arrays[name][0])).astype(np.float32) for name in ('V', 'N_out')})
    chain = Pipeline([source])
    ctx = make_context(chain, plan)
    ChimeRunWriter.check_globals(chain, ctx)

    with (tempfile.TemporaryDirectory(dir=_SCRATCH_DIR) as rundir,
          run_batch(ctx, np.zeros((1, F, U + 32*post), dtype=np.float32), np.zeros((1, C, nu + post), dtype=np.uint32), ichunk=0)):
        chain.launch(ctx)
        writer = ChimeRunWriter(rundir, 1, chain, ctx, beam_id=0, ichunk_first=0, ichunk_producer_start=0, seq_per_frb_time_sample=384, dt_ns_per_seq=2560,
                                unix_ns_at_seq_0=0, input_path='/none')
        writer.write_chunk(0, ctx)
        writer.close()
        got = np.load(os.path.join(rundir, 'v_nout.npy'))
    want = np.stack([source.values['V'][0, :, look + nu - 1], source.values['N_out'][0, :, nu - 1]])
    assert np.array_equal(got, want[None]), f'ChimeRunWriter: v_nout is not from the last vbin of the chunk, {(F, U, look, post)=}'

    arrays['V'] = ((F, nu + post - 1), 'float32')
    chain = Pipeline([_ToyNoise(make_params(U, 32*post), arrays)])
    _expect_raise(ValueError, ChimeRunWriter.check_globals, chain, make_context(chain, plan), match="'V'")


def test_chime_offline_dedisperser(iteration=0, rng=None, verbose=False):
    """One random case of the comparison in the module docstring."""

    import cupy as cp
    from .ChimeOfflineDedisperser import ChimeOfflineDedisperser
    from .ChimeRunReader import ChimeRunReader
    from .ChimeRunWriter import ChimeRunWriter
    from ..SnrMapFile import SnrMapFile
    from .test_msgpack_file import _SCRATCH_DIR
    from .test_msgpack_reader import TempMsgpackFiles

    rng = _default_rng(rng)
    prelude = (rng.uniform() < 0.5)
    (config, chain, files, nchunks_tot, prescale, seed) = _draw_case(rng)
    (nt, ntime) = (files[0].nt, chain.nt_unpadded)
    fpch = ntime // nt
    p = chain.nt_postpadding // nt
    nproc = nchunks_tot - (1 if (p > 0) else 0)              # the chunks processed: not the last with postpadding
    # In two thirds of the draws, tau of at most 2 chunks (and sometimes less than half a chunk, where the prelude has one chunk): the filler then settles within the
    # run (or the prelude), the record becomes stable, and the estimator's weights become
    # nonzero. Otherwise up to the data's length, so that the prelude is often capped at 2 tau,
    # or without the prelude up to twice that, so that the data are often shorter than tau: no
    # minimum length then.
    tmax = 2.0 if (rng.uniform() < 2/3) else (nchunks_tot if prelude else 2 * nchunks_tot)
    dt_sample = config.time_sample_ms * 1e-3
    tau = ntime * dt_sample * rng.uniform(0.2, tmax)
    nfreq = config.zone_nfreq[0]
    nfreq_bins = int(rng.integers(1, min(16, nfreq) + 1))
    nbins = random_search_nbins(rng, config)
    save_rfimask = (rng.uniform() < 0.8)
    _test_check_globals(rng, config)
    _test_noise_variances(rng, config)
    # Two thirds of the draws have a ToySnrmapWeights or a ToyCautiousWeights in place of BonsaiSnrmapWeights.
    toy = None
    toy_class = [None, ToySnrmapWeights, ToyCautiousWeights][int(rng.integers(3))]
    if toy_class is not None:
        toy = toy_class(make_params(ntime, chain.nt_postpadding),
                        toy_seed=int(rng.integers(0, 1 << 31)), trigger_mask=(rng.uniform() < 0.5))
        init_context(toy, make_plan(1, nfreq, config.zone_nfreq_coarse[0], ntime, config=config))        # for _by_hand()
    has_variance = (toy is None) or bool(rng.uniform() < 0.5)
    filenames_arg = [None, {}, {'pipeline': 'p.yml', 'dedispersion': '/a/d.yml'}][int(rng.integers(3))]
    new = lambda chain, **kw: ChimeOfflineDedisperser(search_pipeline(chain, nfreq_bins, nbins, toy, unweighted_dd_variance=has_variance, **kw), config,
                                                      filenames=filenames_arg, prelude=prelude, prescale=prescale, save_rfimask=save_rfimask, nthreads=int(rng.integers(1, 4)))

    no_filler = chain.clone()
    chain = with_filler(chain, tau, seed)
    fits = [ToyFitCounters(chain.params, int(rng.integers(1 << 31)), int(rng.integers(1, 3)), bool(rng.uniform() < 0.5)) for _ in range(int(rng.integers(3)))]
    chain = Pipeline(fits + list(chain.transforms))
    s = new(chain)
    _expect_raise(ValueError, ChimeOfflineDedisperser, Pipeline([ToyFitCounters(make_params(ntime, 2*ntime), 0, 1, False)]), config, match='nt_postpadding <=')

    # The length rules, with the prelude. A chain without slow transforms (tau = 0) has none.
    t_chunk = ntime * dt_sample
    nprelude = min(nchunks_tot, max(1, int(np.floor(2 * tau / t_chunk)))) if prelude else 0
    nshort = int(np.ceil(tau / t_chunk)) - 1               # the most chunks shorter than tau
    for (c, want) in ((no_filler.clone(), 0), (chain.clone(), tau)):
        assert c.prelude_timescale == want
    assert s._prelude_chunks(nchunks_tot, 0.0) == 0

    tag = (f'{"prelude" if prelude else "no prelude"}: nfreq={nfreq} nt={nt} fpch={fpch} p={p}'
           f' nchunks_tot={nchunks_tot} nprelude={nprelude} tau={tau / t_chunk:.2f} chunks'
           f' prescale={prescale:g}'
           f'{"" if (toy is None) else f" {type(toy).__name__} (trigger mask: {toy.trigger_mask}, nmsq: {has_variance})"}'
           f' ntrees={config.num_primary_trees}+et subbands={list(config.frequency_subband_counts)}')

    d = _SCRATCH_DIR if (_SCRATCH_DIR is not None) else __import__('tempfile').gettempdir()
    rundir = os.path.join(d, f'pirate_cod_{os.getpid()}_{iteration}')
    shutil.rmtree(rundir, ignore_errors=True)

    try:
        with TempMsgpackFiles(files, rng) as filenames:
            # With the prelude, data shorter than tau raise before anything is written. Without
            # it, there is no minimum length: the main run below is often shorter than tau.
            if prelude and (nshort >= 2):                  # (one chunk is not enough with postpadding)
                _expect_raise(ValueError, s.run, filenames[:nshort * fpch], rundir, match='could not settle')

            # run() refuses a chain with BonsaiSnrmapWeights but without a mask filler (nothing creates the global V),
            # and a chain without a dedisperser.
            if toy is None:
                _expect_raise(RuntimeError, new(no_filler).run, filenames, rundir, match="'V'")
            else:
                _expect_raise(ValueError, new(chain, dedisperse=False).run, filenames, rundir, match="'coarse_snr_0'")
            assert not os.path.exists(rundir), tag
            # A weight that is NaN stops the run, if there is nmsq.
            if isinstance(toy, ToyCautiousWeights) and has_variance:
                k = int(rng.integers(nproc))
                ToyCautiousWeights.nan_chunk = nprelude + k
                try:
                    _expect_raise(RuntimeError, s.run, filenames, rundir, match=f'chunk {k},')
                finally:
                    ToyCautiousWeights.nan_chunk = None
                assert not ({'manifest.json', 'snrmap.asdf'} & set(os.listdir(rundir))), tag
                shutil.rmtree(rundir)
            m = _run_and_check_freed(s, filenames, rundir)
            _expect_raise(ValueError, s.run, filenames, rundir, match='not empty')
            want = _by_hand(cp, config, chain, filenames, nchunks_tot, nprelude, fpch, prescale, nfreq_bins, nbins, toy, has_variance)
            acqdir = os.path.dirname(os.path.abspath(filenames[0]))

        run = ChimeRunReader(rundir)
        assert (run.nchunks, run.nprelude) == (nproc, nprelude), tag
        # The manifest describes the pipeline.
        assert yaml.safe_load(m['inputs']['pipeline_yaml']) == s.pipeline.to_yaml_dict(), tag
        assert (m['inputs']['dd_config_yaml'], m['inputs']['seed']) == (config.to_yaml_string(), seed), tag
        assert m['inputs']['pipeline_filenames'] == (dict(pipeline=os.path.abspath('p.yml'), dedispersion='/a/d.yml') if filenames_arg else
                                                     dict(pipeline=None, dedispersion=None)), tag
        assert ('p.yml, d.yml' in run.label()) == bool(filenames_arg), (tag, run.label())

        # The run covers the processed chunks; the manifest still describes the selected files,
        # and lists the last chunk's when it was not processed.
        paths = [os.path.abspath(fn) for fn in filenames]
        assert run.files() == paths[:nproc * fpch], tag
        assert (m['nt_postpadding'], m['inputs']['nfiles'], m['inputs']['last_file']) == \
            (p * nt, len(paths), os.path.basename(paths[-1])), tag
        assert m['inputs']['files_without_postpadding'] == [os.path.basename(x) for x in paths[nproc * fpch:]], tag
        assert (run.nt_postpadding, run.files_without_postpadding) == (p * nt, m['inputs']['files_without_postpadding']), tag
        assert (f'postpadding {p * nt}' in run.label()) == (p > 0), (tag, run.label())

        # snrmap.asdf's metadata: the run's chunk 0 is absolute chunk fpga_begin / (fpc * ntime), and the
        # dedisperser starts at the prelude's first chunk. (Its arrays are run.coarse_snr() and run.argmax_token(),
        # compared below.)
        f = SnrMapFile(os.path.join(rundir, 'snrmap.asdf'), verify=True)
        fpc = int(files[0].fpga_counts_per_sample)
        ichunk_first = int(files[0].fpga_begin) // (fpc * ntime)
        assert (f.beam_id, f.ichunk_first, f.nchunks, f.ichunk_producer_start) == \
            (int(files[0].beam_id), ichunk_first, nproc, ichunk_first - nprelude), tag
        assert f.timing == {'seq_per_frb_time_sample': fpc, 'dt_ns_per_seq': 2560,
                            'unix_ns_at_seq_0': int(files[0].frame0_nano)}, (tag, f.timing)
        assert f.xengine_metadata_yaml is None, tag
        assert f.config.to_yaml_string() == config.to_yaml_string(), tag
        assert f.pipeline_yaml == m['inputs']['pipeline_yaml'], tag
        assert f.provenance['input_path'] == acqdir, (tag, f.provenance['input_path'], acqdir)
        del f

        want_fits = _expected_fits(fits, nprelude, nproc, nfreq)
        assert m['fits'] == want_fits == run.fits(), f"{tag}: {m['fits']}, expected {want_fits}"

        # The counts are compared, unless the chain has no extractor. Then there are none.
        has_rfimask = (len(want['rfimask']) > 0)
        assert all((n is not None) == has_rfimask for n in want['prelude_masks'] + want['masks']), tag
        if nprelude > 0:
            assert m['prelude']['nchunks'] == nprelude, tag
            assert m['prelude']['mask_mismatch_samples'] == want['prelude_masks'], \
                f"{tag}: prelude mask counts {m['prelude']['mask_mismatch_samples']}, by hand {want['prelude_masks']}"
        else:
            assert m['prelude'] is None, tag
        assert m['data']['mask_mismatch_samples'] == want['masks'], \
            f"{tag}: data mask counts {m['data']['mask_mismatch_samples']}, by hand {want['masks']}"

        if save_rfimask and has_rfimask:
            _bitwise_equal(run.rfimask(), np.stack(want['rfimask']), f'{tag}: rfimask')
        else:
            assert run.rfimask() is None, tag
        for itree in range(run.ntrees):
            t = f'{tag}: tree {itree}'
            _bitwise_equal(run.coarse_snr(itree, masked=False), np.stack(want['coarse_snr'][itree]), f'{t}: coarse_snr')
            _bitwise_equal(run.argmax_token(itree), np.stack(want['argmax_token'][itree]), f'{t}: argmax_token')

        nonzero = 0
        if toy is None:
            nonzero = _check_diagnostics(rng, run, m, want, tag)
        else:
            _check_with_toy(rng, run, m, want, toy, has_variance, tag)

        # By default, coarse_snr() is zero in the rows of the trigger mask.
        for itree in range(run.ntrees):
            masked = np.where(np.stack(want['mask'][itree])[:, :, None], np.float32(0), np.stack(want['coarse_snr'][itree]))
            _bitwise_equal(run.coarse_snr(itree), masked, f'{tag}: tree {itree}: masked coarse_snr')

        # global_max() masks by default, and is None if no trigger is above zero (a fully
        # masked run, which the short draws without the prelude often are).
        for (g, kw) in ((run.global_max(steady=False), {}), (run.global_max(steady=False, masked=False), {'masked': False})):
            top = max(float(np.max(run.coarse_snr(i, **kw))) for i in range(run.ntrees))
            assert (g is None) if (top <= 0) else (g['snr'] == top), (tag, kw, top, g)

        # A fresh ChimeRunReader refuses a manifest whose format_version is wrong or missing,
        # naming format_version. This comes before the weights-file mutations below, which
        # leave a run that the reader refuses for another reason. Each bad manifest is written
        # to a temporary name and then moved into place (as below), and the original restored.
        mpath = os.path.join(rundir, 'manifest.json')
        with open(mpath) as f:
            original = f.read()
        good = json.loads(original)
        v = ChimeRunWriter.FORMAT_VERSION
        assert good['format_version'] == v, tag
        wrong = [v - 1, v + 1, str(v), None][int(rng.integers(4))]
        missing = {k: x for (k, x) in good.items() if k != 'format_version'}
        for bad in (dict(good, format_version=wrong), missing):
            with open(mpath + '.tmp', 'w') as f:
                json.dump(bad, f)
            os.replace(mpath + '.tmp', mpath)
            _expect_raise(ValueError, ChimeRunReader, rundir, match='format_version')
        with open(mpath + '.tmp', 'w') as f:
            f.write(original)
        os.replace(mpath + '.tmp', mpath)
        ChimeRunReader(rundir)

        # A fresh ChimeRunReader refuses a run without snrmap.asdf, and without one random file
        # of the others that every run has (rfimask.npy is optional), naming the file; with the
        # file moved back, it reads the run again. Also before the weights-file mutations.
        always = ['files.txt']
        if toy is None:
            always += ['filler.npy', 'record.npy']
            always += [f'{key}_tree{i}.npy' for i in range(run.ntrees) for key in ('weights', 'mask', 'omega', 'm', 'vhat')]
        if isinstance(toy, ToyCautiousWeights):
            always += ['v_nout.npy', 'group_sums.npy']
        if has_variance:
            always += [f'nmsq_tree{i}.npy' for i in range(run.ntrees)]
        for name in ('snrmap.asdf', always[int(rng.integers(len(always)))]):
            path = os.path.join(rundir, name)
            os.rename(path, path + '.away')
            _expect_raise(ValueError, ChimeRunReader, rundir, match=name)
            os.rename(path + '.away', path)
            ChimeRunReader(rundir)

        # A fresh ChimeRunReader refuses a run whose weights file has the wrong shape: one
        # tree's weights with their last two axes swapped (when that changes the shape, i.e.
        # P != N), then with one chunk too many. Each is written to a temporary name and then
        # moved into place, since np.save() to the same path would truncate a file that the
        # run's memmaps may still map.
        if toy is None:
            itree = int(rng.integers(run.ntrees))
            path = os.path.join(rundir, f'weights_tree{itree}.npy')
            w = np.array(run.weights(itree))
            swapped = np.ascontiguousarray(np.swapaxes(w, -1, -2))
            for bad in ([swapped] if (swapped.shape != w.shape) else []) + [np.concatenate([w, w[:1]])]:
                np.save(path + '.tmp.npy', bad)
                os.replace(path + '.tmp.npy', path)
                _expect_raise(ValueError, ChimeRunReader, rundir)
    finally:
        shutil.rmtree(rundir, ignore_errors=True)

    if verbose:
        short = (nprelude == 0) and (nproc * t_chunk < tau)
        atomic_print(f'    test_chime_offline_dedisperser: {tag}: ok'
                     + f'; {nonzero} nonzero weights' + ('; shorter than tau' if short else ''))
