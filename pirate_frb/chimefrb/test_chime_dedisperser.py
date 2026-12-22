"""Tests of ChimeDedisperser, against the float32 GpuDedisperser and ReferenceDedisperser, and
of ChimeDedisperser.normalized_mean_square().

Dispatched from ``python -m pirate_frb test --cfrb`` (test_chime_dedisperser_random(), and
test_normalized_mean_square(), described at the end), which runs the test body on a small
random config. test_chime_dedisperser_random() also checks that every method refuses to run
with a CUDA device current other than the one the instance was built on (with two or more
GPUs). The same body, test_chime_dedisperser(), is run
by hand on the two CHIME configs, since at that size the CPU reference takes minutes::

    from pirate_frb.chimefrb.test_chime_dedisperser import test_chime_configs
    test_chime_configs('configs/chimefrb', nchunks=8)

The three dedispersers get the same input and the same weights, including weights that change
mid-stream, and share one DedispersionPlan. GpuDedisperser runs the same kernels up to the ring
buffer, then CoalescedDdKernel2 in place of ChimeDedisperser's GpuSbDedispersionKernel ->
GpuPeakFindingKernel, and has no sb_out or acc. ReferenceDedisperser (on the CPU) has an sb_out,
and ReferencePfSquare on it gives the reference acc.

In half the draws, ChimeDedisperser's input is strided: a view of the first nt_in samples of a
longer array, whose other samples are NaN. A second ChimeDedisperser then gets the same data
contiguous, and its outputs must agree bit for bit (the same kernels, on the same data, in the
same order).

MEASURED, by mutating ChimeDedisperser by hand: the iterations out of 20 (default seed) that
fail. (Measured before the strided draw above was added: its extra random draw shifts the draws
after it, so the same mutations would now fail in different iterations, and the counts may
differ a little. Not re-measured.)

  - Skipping the lagged downsampler: 8 (it needs two or more primary trees).
  - ichunk+1, or max(ichunk-1, 0), passed to the stage-1 kernels: 16. (ichunk-1 itself fails a
    C++ assert at chunk 0.)
  - set_weights() applied one chunk late, after chunk 0: 17 (it needs a weight change).
  - The plan built without input_freq_descending: 20 (the assert in _run()).
  - Two profiles swapped in expand_pf_weights(): 20, also with _test_weight_expansion() off.
  - sb_out flattened as (M, Dpf) for GpuPfSquare: 15 (it needs subbands).
  - GpuPfSquare launched with accumulate=True, so that acc becomes a running total: 20 (every
    draw has two or more chunks).

test_normalized_mean_square() checks normalized_mean_square() exactly (to float64 roundoff)
against a plain loop over the rows of ``acc``, with the row -> weight element mapping written
out here (_row_cells()), on a random config (with subbands in some draws), random input with
some zero channels, and weights constant along the weight grid's time axis, some of them zero.
Also its errors (before any chunk, a bad tree index, weights that vary along the time axis), and
that it uses the weights the last chunk was dedispersed with, not any set since. MEASURED, by
mutating normalized_mean_square() (20 iterations, default seed, this test alone): weights set
since the chunk used, or its time-constancy judged on them, the time check or the tree-index
check removed, the rows per cell or nt_ds left out of the mean, or w not squared: 20 each; the
subbands in reverse order: 12. Removing the before-any-chunk check is invisible: the time check
raises then too.
"""

import numpy as np

import ksgpu

from ..pirate_pybind11 import (DedispersionConfig, DedispersionPlan, ReferenceDedisperser,
                               peak_finding_test_tolerance)
from ..core import BumpAllocator, CudaStreamPool
from ..kernels import GpuPeakFindingKernel, ReferencePfSquare
from ..utils import atomic_print
from .ChimeDedisperser import ChimeDedisperser, expand_pf_weights
from .testutils import default_rng as _default_rng


# sb_out tolerance (epsabs and epsrel, in the sense of ksgpu.assert_arrays_equal()): the default
# of 'pirate_frb test --sbdd', 10 * float32 precision. The elements are O(1) (the tree
# normalizes each merge by 1/sqrt(2)), and the two sides are float32 trees summed in different
# orders, whose roundoff is about eps * sqrt(tree depth) ~ 1e-6 at CHIME's size. MEASURED: the
# largest difference is 3.6e-7 of max |out_sb|, over 100 random draws and the two CHIME configs.
SB_EPS = 1.0e-5

# acc tolerance: that of 'pirate_frb test --pfsq' (GpuPfSquare.test_random()). Both sides sum the
# same non-negative squares in float32, in different orders, from sb_out arrays that agree to
# SB_EPS, so the error is float32 roundoff, well below 1e-4 relative. MEASURED: at most 2.4e-7 of
# max |acc|, over the same runs.
ACC_EPS = 1.0e-4

# Cost cap for the wired test, on the number of input samples (nfreq * nt_in * nchunks), a proxy
# for the CPU reference's time. MEASURED over 100 iterations: median 0.2 s, at most 1.6 s.
MAX_INPUT_SAMPLES = 1 << 23


def _random_weights(rng, shape):
    """Random weights in [0,1), of which a random fraction (sometimes all, sometimes none) is
    zero: the probability p of keeping a weight is drawn from [0,1], clipped at both ends, as
    in notes/unit_tests.md item 6."""

    p = np.clip(rng.uniform(-0.1, 2.0), 0.0, 1.0)
    wt = rng.uniform(size=shape) * (rng.uniform(size=shape) < p)
    return wt.astype(np.float32)


class _MaxRel:
    """Running max of ``max|a-b| / max|b|`` over many array pairs, for the report."""

    def __init__(self):
        self.value = 0.0

    def add(self, a, b):
        scale = float(np.max(np.abs(b))) if b.size else 0.0
        diff = float(np.max(np.abs(a.astype(np.float64) - b))) if b.size else 0.0
        if scale > 0:
            self.value = max(self.value, diff / scale)


def test_chime_dedisperser(config, nchunks, *, sophistication=None, rng=None, verbose=True):
    """ChimeDedisperser against the float32 GpuDedisperser and ReferenceDedisperser, chunk by
    chunk, on random input and weights.

    Per chunk:

    - Weights: every tree gets random weights before chunk 0, and before a random subset of
      later chunks, a random subset of trees gets new ones. All three dedispersers get them at
      the same chunk, which checks that a weight change takes effect at exactly the next chunk.
    - ``acc`` holds one chunk's sum, so it is compared with ReferencePfSquare applied with
      ``accumulate=False``. A ChimeDedisperser that accumulated would differ from chunk 1 on.
    - Compares ``coarse_snr`` with both, at ``peak_finding_test_tolerance()``; ``argmax_token``
      through the reference peak-finder's ``eval_tokens()`` (ties make token equality too
      strict); ``sb_out`` with the reference's ``out_sb``; and ``acc`` with ReferencePfSquare on
      ``out_sb``.
    - In half the draws (per run), ChimeDedisperser gets a strided ``x`` (module docstring), and
      its four outputs must equal, bit for bit, those of a second ChimeDedisperser given the
      same data contiguous. At CHIME's size, the second one doubles ChimeDedisperser's memory.

    Everything runs on a new non-blocking cupy stream, so that work left on the legacy default
    stream by mistake would race. GpuDedisperser is driven serially, one chunk in and one out,
    so that its weights are never changed under a chunk in flight.

    Parameters
    ----------
    config : DedispersionConfig
        A config that ChimeDedisperser accepts, whose cdd2 kernels are compiled.
    nchunks : int
        Chunks to process.
    sophistication : int, optional
        ReferenceDedisperser's (0, 1 or 2). Drawn if None.
    rng : numpy.random.Generator, optional
        For replaying one draw; see testutils.default_rng().
    verbose : bool, optional
        Print a summary line.

    Returns
    -------
    dict
        The largest ``max|a-b| / max|b|`` over trees and chunks, for ``coarse_snr``, ``sb_out``
        and ``acc`` against the reference (keys ``'coarse_snr_ref'``, ``'sb_out_ref'``,
        ``'acc_ref'``) and ``coarse_snr`` against GpuDedisperser (``'coarse_snr_gdd'``); and
        whether ``coarse_snr`` and ``argmax_token`` agree with GpuDedisperser's bit for bit
        (``'coarse_snr_gdd_exact'``, ``'argmax_token_gdd_exact'``).
    """

    import cupy as cp

    rng = _default_rng(rng)
    if sophistication is None:
        sophistication = int(rng.integers(0, 3))

    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        return _run(config, nchunks, sophistication, rng, stream, verbose)


def _run(config, nchunks, sophistication, rng, stream, verbose):
    import cupy as cp
    from ..GpuDedisperser import GpuDedisperser

    cd = ChimeDedisperser(config)
    plan = cd.plan

    # The three dedispersers share this plan, so they would agree even if ChimeDedisperser
    # forgot input_freq_descending. Hence the assert, as in GpuDedisperser::test_one().
    assert plan.tree_gridding_kernel_params.input_freq_descending

    cd.allocate()

    # Half the runs give cd a strided x: a view of the first nt_in samples of a longer array,
    # padded with NaN so that reading the padding would show. cd_contig gets the same data
    # contiguous, and must agree with cd bit for bit.
    pad = int(rng.integers(1, 65)) if (rng.uniform() < 0.5) else 0
    cd_contig = None
    if pad > 0:
        cd_contig = ChimeDedisperser(config)
        cd_contig.allocate()

    # nbatches_out = nbatches_wt = 1: one chunk in flight, one weight slot.
    gdd = GpuDedisperser(plan, CudaStreamPool(1), cuda_device_id=cp.cuda.Device().id,
                         num_consumers=1, nbatches_out=1, nbatches_wt=1, initial_chunk=0)
    gdd.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost | af_zero', -1))

    # The standalone peak-finders and the cdd2 kernels come from the same makefile rows, so
    # their Dcores should agree. With the reference given the same Dcores, all three emit the
    # same argmax tokens up to ties.
    cd_dcores = [int(pf.Dcore) for pf in cd.pf_kernels]
    assert list(gdd.Dcores) == cd_dcores, (list(gdd.Dcores), cd_dcores)
    rdd = ReferenceDedisperser(plan, sophistication, Dcores=cd_dcores)

    ntrees, trees = cd.ntrees, cd.trees
    sb_shapes = [tuple(a.shape[1:]) for a in cd.sb_out]      # (Dpf, M, nt_ds)
    ref_pfsq, acc_ref = [], []
    for (itree, tree) in enumerate(trees):
        (Dpf, M, nt_ds) = sb_shapes[itree]
        P = int(tree.nprofiles)
        ref_pfsq.append(ReferencePfSquare(int(tree.primary_tree.max_width), 1, 1, Dpf * M, nt_ds))
        acc_ref.append(np.zeros((1, Dpf * M, P)))

    # Weight changes happen at a rate drawn per run.
    p_change = rng.uniform(0.3, 0.8)
    nchanges = 0

    stats = {k: _MaxRel() for k in ('coarse_snr_ref', 'sb_out_ref', 'acc_ref', 'coarse_snr_gdd')}
    coarse_snr_exact, argmax_token_exact = True, True

    for ichunk in range(nchunks):
        if ichunk == 0:
            change = list(range(ntrees))
        elif rng.uniform() < p_change:
            change = [i for i in range(ntrees) if rng.uniform() < 0.5] or [int(rng.integers(ntrees))]
        else:
            change = []

        for itree in change:
            wt = _random_weights(rng, cd.wt_shapes[itree])
            # set_weights() takes either kind of array, and checks a cupy one on the GPU.
            cd.set_weights(itree, wt if (rng.uniform() < 0.5) else cp.asarray(wt))
            if cd_contig is not None:
                cd_contig.set_weights(itree, wt)
            gdd.fill_all_weights(itree, wt[None])           # (nbatches_wt, 1, ...)
            np.asarray(rdd.wt_arrays[itree])[...] = wt
        nchanges += (len(change) > 0) and (ichunk > 0)

        # Uniform in [-1, 1], as in GpuDedisperser::test_one().
        x = rng.uniform(-1.0, 1.0, size=(1, cd.nfreq, cd.nt_in)).astype(np.float32)
        x_gpu = cp.asarray(x)

        if pad > 0:
            x_padded = cp.full((1, cd.nfreq, cd.nt_in + pad), np.nan, dtype=cp.float32)
            x_padded[:, :, :cd.nt_in] = x_gpu
            cd.process_chunk(x_padded[:, :, :cd.nt_in])
            cd_contig.process_chunk(x_gpu)
        else:
            cd.process_chunk(x_gpu)

        with gdd.get_input(ichunk, stream) as arr:
            arr[...] = x_gpu
        with gdd.get_output(ichunk, stream) as snrmap:
            gdd_coarse_snr = [cp.asnumpy(a) for a in snrmap.coarse_snr]
            gdd_argmax_token = [cp.asnumpy(a) for a in snrmap.argmax_token]

        np.asarray(rdd.input_array)[...] = x
        rdd.dedisperse(ichunk, 0)

        for (itree, tree) in enumerate(trees):
            (Dpf, M, nt_ds) = sb_shapes[itree]
            where = f'chunk {ichunk}, tree {itree}'
            names = ['beam', 'dm', 't']

            cd_coarse_snr = cp.asnumpy(cd.coarse_snr[itree])
            cd_argmax_token = cp.asnumpy(cd.argmax_token[itree])
            cd_sb = cp.asnumpy(cd.sb_out[itree])
            cd_acc = cp.asnumpy(cd.acc[itree])

            ref_coarse_snr = np.asarray(rdd.coarse_snr[itree])
            ref_sb = np.ascontiguousarray(rdd.out_sb[itree])
            wt_ref = np.asarray(rdd.wt_arrays[itree])
            ref_pfsq[itree].apply(acc_ref[itree], ref_sb.reshape(1, Dpf * M, nt_ds), 0,
                                  accumulate=False)

            # coarse_snr: the tolerance of GpuDedisperser::test_one(), whose reasons are stated at
            # peak_finding_test_tolerance() in src_lib/GpuDedisperser.cpp. The comparison with
            # GpuDedisperser uses it too: the two are float32 GPU kernels doing the same sums, so
            # they should agree at least as well as either does with the reference. MEASURED:
            # bit for bit in 100 random draws and at CHIME's size with no subbands; with CHIME's
            # half-bands, 1-10 ulp in a few percent of elements, all of them won by the full
            # band (any profile), so the two kernels round the full band's rows differently.
            n = int(tree.primary_tree_index) + int(tree.tree_rank)
            (epsabs, epsrel) = peak_finding_test_tolerance(np.float32, n,
                                                           float(np.max(np.abs(ref_coarse_snr))))
            _assert_equal(ref_coarse_snr, cd_coarse_snr, f'ref coarse_snr ({where})', 'cd coarse_snr',
                          names, epsabs, epsrel)
            _assert_equal(gdd_coarse_snr[itree], cd_coarse_snr, f'gdd coarse_snr ({where})',
                          'cd coarse_snr', names, epsabs, epsrel)

            tmp = np.zeros_like(ref_coarse_snr)
            rdd.pf_kernels[itree].eval_tokens(tmp, cd_argmax_token, wt_ref)
            _assert_equal(ref_coarse_snr, tmp, f'ref coarse_snr ({where})',
                          'eval_tokens(cd argmax_token)', names, epsabs, epsrel)

            _assert_equal(ref_sb, cd_sb, f'ref out_sb ({where})', 'cd sb_out',
                          ['beam', 'dpf', 'm', 't'], SB_EPS, SB_EPS)
            _assert_equal(acc_ref[itree], cd_acc, f'ReferencePfSquare acc ({where})', 'cd acc',
                          ['beam', 'row', 'p'], ACC_EPS, ACC_EPS)

            if cd_contig is not None:
                for (name, a, b) in [('coarse_snr', cd_coarse_snr, cd_contig.coarse_snr[itree]),
                                     ('argmax_token', cd_argmax_token, cd_contig.argmax_token[itree]),
                                     ('sb_out', cd_sb, cd_contig.sb_out[itree]),
                                     ('acc', cd_acc, cd_contig.acc[itree])]:
                    assert np.array_equal(a, cp.asnumpy(b)), \
                        f'{where}: {name} from the strided x (pad {pad}) differs from the contiguous x'

            stats['coarse_snr_ref'].add(cd_coarse_snr, ref_coarse_snr)
            stats['coarse_snr_gdd'].add(cd_coarse_snr, gdd_coarse_snr[itree])
            stats['sb_out_ref'].add(cd_sb, ref_sb)
            stats['acc_ref'].add(cd_acc, acc_ref[itree])
            coarse_snr_exact = (coarse_snr_exact
                                and np.array_equal(cd_coarse_snr, gdd_coarse_snr[itree]))
            argmax_token_exact = (argmax_token_exact
                                  and np.array_equal(cd_argmax_token, gdd_argmax_token[itree]))

    ret = {k: v.value for (k, v) in stats.items()}
    ret['coarse_snr_gdd_exact'] = bool(coarse_snr_exact)
    ret['argmax_token_gdd_exact'] = bool(argmax_token_exact)

    if verbose:
        K = [int(pf.K) for pf in cd.pf_kernels]
        atomic_print(f'test_chime_dedisperser: r={int(config.toplevel_tree_rank)},'
                     f' npri={cd.npri}, ntrees={ntrees}, K={K},'
                     f' subbands={list(config.frequency_subband_counts)},'
                     f' nfreq={cd.nfreq}, nt_in={cd.nt_in}, nchunks={nchunks},'
                     f' sophistication={sophistication}, weight changes={nchanges},'
                     f' x {"strided (pad " + str(pad) + ")" if pad else "contiguous"}:'
                     f' max rel diff coarse_snr'
                     f' {ret["coarse_snr_ref"]:.2g} (ref), {ret["coarse_snr_gdd"]:.2g} (gdd,'
                     f' {"bit for bit" if coarse_snr_exact else "not bit for bit"}),'
                     f' sb_out {ret["sb_out_ref"]:.2g}, acc {ret["acc_ref"]:.2g}')

    return ret


def _assert_equal(a, b, name_a, name_b, axis_names, epsabs, epsrel):
    ksgpu.assert_arrays_equal(a, b, name_a, name_b, axis_names, epsabs=epsabs, epsrel=epsrel)


####################################   the wired test   ####################################


def _draw_config(rng):
    """A random config for the wired test: small, float32, one beam, ring buffer on the GPU,
    with every kernel compiled (gpu_valid). Returns (config, nchunks).

    Every draw so far has had stage-2 dd_rank >= 3 (the registry's cdd2 kernels all do), but
    the redraw costs nothing, and keeps the test from failing if a smaller kernel is added.

    nchunks is at least the deepest lag in chunks plus 2, so that the deepest-lagged data
    goes all the way through the ring buffer, and at most a few more, under MAX_INPUT_SAMPLES.
    """

    while True:
        config = DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=2,
                                                force_float32=True, no_host_mega_ringbuf=True,
                                                single_beam=True)
        plan = DedispersionPlan(config)
        if min(int(p.dd_rank) for p in plan.stage2_dd_kernel_params) >= 3:
            break

    nt_in = int(config.time_samples_per_chunk)
    deepest_lag = 1 << (int(config.toplevel_tree_rank) + int(config.num_primary_trees) - 1)
    min_nchunks = deepest_lag // nt_in + 2
    max_nchunks = MAX_INPUT_SAMPLES // (int(config.get_total_nfreq()) * nt_in)
    max_nchunks = max(min_nchunks, min(max_nchunks, 2 * min_nchunks + 4))
    return config, int(rng.integers(min_nchunks, max_nchunks + 1))


def _test_weight_expansion(rng):
    """expand_pf_weights() against GpuPfWeightLayout.to_gpu(), exactly, on one random tree of a
    random config.

    The config may be float16, whose layouts have Tinner and Pinner > 1 (and so padded
    profiles), which no float32 layout has. ChimeDedisperser only uses float32, but the
    padding path of expand_pf_weights() would otherwise never run. (test_gpu_pf_kernel_bindings()
    draws its layouts the same way.)
    """

    import cupy as cp

    config = DedispersionConfig.make_random()
    plan = DedispersionPlan(config)
    itree = int(rng.integers(plan.ntrees))
    pfp = plan.stage2_pf_params[itree]
    layout = GpuPeakFindingKernel(pfp).pf_weight_layout

    B = int(pfp.beams_per_batch)
    wt = _random_weights(rng, (B, int(pfp.ndm_wt), int(pfp.nt_wt), int(layout.N), int(layout.P)))
    want = layout.to_gpu(wt)

    # Once into a new array, and once into an existing one full of NaNs, which checks that
    # every element of the view is written. Both from a cupy array: the numpy path is a
    # cp.asarray() and nothing else.
    got = expand_pf_weights(layout, cp.asarray(wt))
    out = expand_pf_weights(layout, cp.zeros(wt.shape, dtype=np.float32))
    out[...] = np.nan
    got2 = expand_pf_weights(layout, cp.asarray(wt), out=out)
    assert got2 is out

    # The strides are compared too, since the kernel's launch() checks them exactly (and they
    # are padded, so they are not those of a contiguous array).
    for g in (got, got2):
        assert (g.shape, g.strides, g.dtype) == (want.shape, want.strides, want.dtype), \
            ((g.shape, g.strides, g.dtype), (want.shape, want.strides, want.dtype))
        assert bool(cp.array_equal(g, want))

    atomic_print(f'test_chime_dedisperser: expand_pf_weights() = to_gpu() for'
                 f' {np.dtype(layout.dtype)}, P={layout.P}, N={layout.N},'
                 f' (Pouter, Pinner, Tinner)=({layout.Pouter}, {layout.Pinner}, {layout.Tinner}),'
                 f' shape {want.shape}')


def _test_constructor_rejects(good_config, rng):
    """The constructor rejects a config, listing every problem, for a random set of problems:
    float16, two beams, host ring-buffer segments, and stage-2 dd_rank < 3.

    The first three are mutations of a good config. dd_rank < 3 needs a config with small
    trees, drawn with gpu_valid=False (whose kernels need not be compiled: the check comes
    before any kernel is built), and half the time the mutations are applied to that instead.
    """

    base, expected = good_config, []
    if rng.uniform() < 0.5:
        for _ in range(100):
            c = DedispersionConfig.make_random(max_toplevel_rank=6, max_early_triggers=2,
                                               force_float32=True, no_host_mega_ringbuf=True,
                                               single_beam=True, gpu_valid=False)
            if min(int(p.dd_rank) for p in DedispersionPlan(c).stage2_dd_kernel_params) < 3:
                (base, expected) = (c, ['dd_rank'])
                break

    def _dtype(c):
        c.dtype = np.float16
    def _beams(c):
        c.beams_per_gpu = 2
    def _clag(c):
        c.max_gpu_clag = 0

    mutations = {'dtype': _dtype, 'beams_per_gpu': _beams, 'host segments': _clag}
    config = base.clone()
    for (key, f) in mutations.items():
        if rng.uniform() < 0.5:
            continue
        c = config.clone()
        f(c)
        try:
            c.validate()
        except RuntimeError:
            continue
        # max_gpu_clag = 0 puts every lagged segment on the host, but a config with no lag
        # longer than a chunk has none.
        if (key == 'host segments') and (int(DedispersionPlan(c).mega_ringbuf.host_global_nseg) == 0):
            continue
        (config, expected) = (c, expected + [key])

    if not expected:
        return

    try:
        ChimeDedisperser(config)
    except RuntimeError as e:
        msg = str(e)
        missing = [k for k in expected if k not in msg]
        assert not missing, f'expected the message to mention {missing}:\n{msg}'
    else:
        raise AssertionError(f'ChimeDedisperser accepted a config with problems {expected}')


def _test_device(config):
    """ChimeDedisperser records the CUDA device current at construction, and every method raises
    RuntimeError, naming the device, if another device is current. Each method is called with
    its other preconditions met, so the device is the only thing wrong. With one GPU, only the
    recording is checked."""

    import cupy as cp

    here = int(cp.cuda.Device().id)
    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev < 2:
        assert ChimeDedisperser(config).cuda_device_id == here
        return

    other = (here + 1) % ndev
    with cp.cuda.Device(other):
        cd = ChimeDedisperser(config)
    assert cd.cuda_device_id == other, (cd.cuda_device_id, other)

    def expect_device_error(f, *args):
        try:
            f(*args)
        except RuntimeError as e:
            assert 'CUDA device' in str(e), str(e)
            return
        raise AssertionError(f'expected a device error from {f.__name__}() on device {here}')

    expect_device_error(cd.allocate)

    with cp.cuda.Device(other):
        cd.allocate()
        for (itree, shape) in enumerate(cd.wt_shapes):
            cd.set_weights(itree, np.ones(shape, dtype=np.float32))
        cd.process_chunk(cp.zeros((1, cd.nfreq, cd.nt_in), dtype=cp.float32))
        cd.normalized_mean_square(0)
        cp.cuda.get_current_stream().synchronize()

    # With 'here' current, and the input there too.
    expect_device_error(cd.set_weights, 0, np.ones(cd.wt_shapes[0], dtype=np.float32))
    expect_device_error(cd.process_chunk, cp.zeros((1, cd.nfreq, cd.nt_in), dtype=cp.float32))
    expect_device_error(cd.normalized_mean_square, 0)
    assert cd.nchunks == 1


def test_chime_dedisperser_random(iteration=0, rng=None):
    """The wired test: test_chime_dedisperser() on a random small config, plus the weight
    expansion against to_gpu(), the constructor's rejections, and the device check."""

    rng = _default_rng(rng)
    _test_weight_expansion(rng)

    (config, nchunks) = _draw_config(rng)
    _test_constructor_rejects(config, rng)
    _test_device(config)
    test_chime_dedisperser(config, nchunks, rng=rng)


#############################   normalized_mean_square()   #####################################


def _row_cells(tree):
    """The row -> weight element mapping, written out: a row (c, mult) of sb_out, row c*M + mult
    of acc, is in weight DM cell c >> (log2(wt_dm_downsampling) - R) and subband m_to_n[mult].
    Returns (Dpf, M, ndm_wt, cells), with cells[c, mult] = (d, n)."""

    fs = tree.frequency_subbands
    (r, R, M) = (int(tree.tree_rank), int(fs.pf_rank), int(fs.M))
    Dpf = 1 << (r - R)
    shift = int(np.log2(int(tree.primary_tree.wt_dm_downsampling))) - R
    m_to_n = np.asarray(fs.m_to_n)
    cells = [[(c >> shift, int(m_to_n[m])) for m in range(M)] for c in range(Dpf)]
    return (Dpf, M, Dpf >> shift, cells)


def _nmsq_reference(cd, itree, wt):
    """normalized_mean_square() of the last chunk, by a plain loop over the rows of acc.
    'wt' is the tree's weights in force for that chunk, as given to set_weights()."""

    import cupy as cp
    (Dpf, M, ndm_wt, cells) = _row_cells(cd.trees[itree])
    acc = cp.asnumpy(cd.acc[itree])[0]                                   # (Dpf*M, P)
    (N, P) = cd.wt_shapes[itree][3:]
    sums = np.zeros((ndm_wt, N, P))
    count = np.zeros((ndm_wt, N, P))
    for c in range(Dpf):
        for m in range(M):
            (d, n) = cells[c][m]
            sums[d, n, :] += acc[c*M + m]
            count[d, n, :] += 1
    w = wt[0, :, 0, :, :].astype(np.float64)
    return sums / (count * int(cd.trees[itree].nt_ds)) * w * w


def _expect_raise(exc, f, *args):
    try:
        f(*args)
    except exc:
        return
    raise AssertionError(f'expected {exc.__name__} from {f.__name__}{args}')


def test_normalized_mean_square(iteration=0, rng=None):
    """One random case of the normalized_mean_square() test (module docstring)."""

    import cupy as cp

    rng = _default_rng(rng)
    (config, _) = _draw_config(rng)
    nfreq = int(config.get_total_nfreq())

    def constant_weights(shape):
        """Random weights, some zero, the same at every time of the weight grid."""
        w = _random_weights(rng, shape[:2] + (1,) + shape[3:])
        return np.ascontiguousarray(np.broadcast_to(w, shape))

    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        cd = ChimeDedisperser(config)
        cd.allocate()
        _expect_raise(RuntimeError, cd.normalized_mean_square, 0)          # no chunk yet

        # Input: noise with a random rms per channel, some channels zero.
        rms = rng.uniform(0.5, 2.0, size=nfreq) * (rng.uniform(size=nfreq) < rng.uniform(0.5, 1.0))
        rms = cp.asarray(rms, dtype=cp.float32)[None, :, None]
        crng = cp.random.RandomState(int(rng.integers(1 << 31)))
        chunk = lambda: crng.standard_normal((1, nfreq, cd.nt_in), dtype=cp.float32) * rms

        # A few chunks, each with new constant weights; after each, every tree against the loop.
        for _ in range(int(rng.integers(1, 4))):
            weights = [constant_weights(shape) for shape in cd.wt_shapes]
            for (itree, wt) in enumerate(weights):
                cd.set_weights(itree, wt)
            cd.process_chunk(chunk())
            for itree in range(cd.ntrees):
                got = cp.asnumpy(cd.normalized_mean_square(itree))
                assert got.shape == tuple(cd.wt_shapes[itree][1:2]) + tuple(cd.wt_shapes[itree][3:]), (itree, got.shape)
                assert np.allclose(got, _nmsq_reference(cd, itree, weights[itree]), rtol=1e-12, atol=0), \
                    f'tree {itree}: normalized_mean_square() is not the mean over the rows of acc'

        for bad in (-1, cd.ntrees):
            _expect_raise(ValueError, cd.normalized_mean_square, bad)

        # Weights set after the chunk play no role: other constant weights, and (where the
        # weight grid has several times) weights that vary in time, which could not be used.
        itree = int(rng.integers(cd.ntrees))
        shape = cd.wt_shapes[itree]
        later = constant_weights(shape)
        if shape[2] > 1:
            later[:, :, 1:] += 1.0
        cd.set_weights(itree, later)
        got = cp.asnumpy(cd.normalized_mean_square(itree))
        assert np.allclose(got, _nmsq_reference(cd, itree, weights[itree]), rtol=1e-12, atol=0), \
            f'tree {itree}: normalized_mean_square() did not use the weights the last chunk was dedispersed with'

        # A chunk dedispersed with weights that vary in time: acc cannot give the normalized
        # mean square, and constant weights set after it do not change that. (Added to, not
        # scaled: all of a tree's weights can be 0.)
        if shape[2] > 1:
            cd.process_chunk(chunk())
            _expect_raise(RuntimeError, cd.normalized_mean_square, itree)
            cd.set_weights(itree, weights[itree])
            _expect_raise(RuntimeError, cd.normalized_mean_square, itree)


####################################   by hand, CHIME size   ####################################


def test_chime_configs(config_dir, nchunks=8, sophistication=None):
    """test_chime_dedisperser() on the two committed CHIME configs, by hand.

    'config_dir' is the directory holding dedisperser_nosb.yml and dedisperser_sb.yml
    (configs/chimefrb/ in the source tree, which is not packaged). First asserts that each file
    loads to the same config as the in-code copy in test_chime_dedisperser_kernels.py, so that
    the two cannot drift apart.

    Each config takes 6 or 7 GB of GPU memory for ChimeDedisperser (twice that in a draw with a
    strided input), and 5.6 GB for the GpuDedisperser beside it. Returns {filename:
    test_chime_dedisperser()'s dict, plus 'seconds'}.
    """

    import os
    import time
    import cupy as cp
    from .test_chime_dedisperser_kernels import CHIME_CONFIG_YAML

    ret = {}
    for (name, subband_counts) in [('dedisperser_nosb.yml', [0,0,0,0,1]),
                                   ('dedisperser_sb.yml', [0,0,0,3,1])]:
        config = DedispersionConfig.from_yaml(os.path.join(config_dir, name))
        ref = DedispersionConfig.from_yaml_string(CHIME_CONFIG_YAML.format(subband_counts=subband_counts))
        assert config.to_yaml_string() == ref.to_yaml_string(), \
            f'{name} differs from the in-code copy in test_chime_dedisperser_kernels.py'

        t0 = time.time()
        ret[name] = test_chime_dedisperser(config, nchunks, sophistication=sophistication)
        ret[name]['seconds'] = time.time() - t0
        atomic_print(f'test_chime_configs: {name} passed, {ret[name]["seconds"]:.1f} s')

        # Free this config's GPU arrays before the next one is allocated.
        cp.get_default_memory_pool().free_all_blocks()

    return ret
