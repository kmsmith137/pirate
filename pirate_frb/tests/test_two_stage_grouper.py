"""Tests of TwoStageGrouper (pirate_frb/two_stage_grouper/), run by 'test --tsg'.

The package holds lightly edited copies of Matteo Trudu's grouper modules, and a new adapter
(TwoStageGrouper.py). These tests check the adapter and the edits (and his kernel), against
references built from his own pieces where the plan says so:

  - test_streaming() (T-B1): random maps with planted peaks, streamed through process_batch()
    and flush(), against a reference: one-shot peak finding over the whole stream (his
    invariant: streamed equals one-shot), each peak's emitting call, the window bookkeeping,
    his decoder, and his serial clustering oracle. The FrbEventLists must be identical, call by
    call. About one iteration in four also replays one beam through 'run offline_grouper's
    run_segment(), from snrmap files.
  - test_clustering_kernel() (T-B2): his GPU clustering kernel against his serial oracle, on
    random decoded tables with exact ties and tolerance boundaries.
  - test_decoder() (T-B3): his CuPy argmax decoder (updated for pirate's token layout and
    decoder formulas) against the C++ batch decoder, on random valid tokens, and the statuses
    of invalid tokens.
  - test_timeout() (T-B4): the clustering timeout policies, forced deterministically with his
    kernel's test counters.
  - test_validate_config() (T-B5): random valid 'two_stage' blocks pass, and single mutations
    raise, naming the field.

His code rejects some random plans that pirate accepts (for example, a primary_tree_index
larger than toplevel_tree_rank, possible only for tiny toplevel_tree_rank): those plans are
redrawn.
"""

import os
import shutil
import tempfile

import numpy as np

from ..utils import atomic_print
from .. import DedispersionConfig, DedispersionPlan, FrbEventList, GrouperConfig
from ..core import XEngineMetadata


# The keys of a 'two_stage' block, besides type and snr_threshold.
_KEYS = ('dm_reach', 'waist_bins', 'halo_size', 'dm_tolerance', 'time_tolerance', 'timeout_ms', 'timeout_policy')


def test_two_stage_grouper(iteration):
    """Runs every test once (test_timeout() every other iteration)."""
    test_validate_config()
    test_decoder()
    test_clustering_kernel()
    if iteration % 2 == 0:
        test_timeout()
    test_streaming(iteration)


####################################################################################################
#
# Helpers


def _random_block(rng, timeout_ms=0):
    """A random valid 'two_stage' block (timeout off by default)."""
    return GrouperConfig('two_stage', float(rng.choice([3.0, 5.0, 8.0, rng.uniform(2.0, 12.0)])), dict(
        dm_reach=int(rng.integers(0, 11)),
        waist_bins=int(rng.integers(0, 4)),
        halo_size=int(rng.integers(2, 5)),
        dm_tolerance=float(rng.choice([0.0, 0.5, 1.0, 1.5, rng.uniform(0, 3)])),
        time_tolerance=float(rng.choice([0.0, 0.5, 1.0, 1.5, rng.uniform(0, 3)])),
        timeout_ms=int(timeout_ms),
        timeout_policy=str(rng.choice(['discard', 'emit_partial']))))


def _random_plan(rng, max_toplevel_rank=9, beams=False):
    """A random config and its minimal plan, which his decoder and peak-finder geometry accept
    (others are redrawn). If 'beams' is True, 1-3 beams per batch and 1-3 batches. The config's
    time_sample_ms is an integer number of FPGA counts (for XEngineMetadata). Returns
    (config, plan, seq_per_frb_time_sample, dt_ns_per_seq)."""

    from ..two_stage_grouper.GpuArgmaxDecoder import GpuArgmaxDecoder
    from ..two_stage_grouper.BowtiePeakfinding import PeakFinderGeometry
    from ..two_stage_grouper.Clustering import ClusteringGeometry

    while True:
        config = DedispersionConfig.make_random(max_toplevel_rank=max_toplevel_rank, gpu_valid=False)
        if beams:
            config.beams_per_batch = int(rng.integers(1, 4))
            config.beams_per_gpu = config.beams_per_batch * int(rng.integers(1, 4))
        else:
            config.beams_per_batch = config.beams_per_gpu = 1
        config.num_active_batches = 1
        seq = int(rng.integers(1, 513))
        dt_ns = int(rng.integers(1000, 10001))
        config.time_sample_ms = dt_ns * seq / 1.0e6
        config.validate()
        plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
        try:
            GpuArgmaxDecoder(plan)
            ClusteringGeometry.from_plan(plan)
            for itree in range(plan.ntrees):
                PeakFinderGeometry.from_plan(plan, itree, dm_reach=0, waist_bins=0)
        except ValueError:
            continue
        return (config, plan, seq, dt_ns)


def _token(t, p, dcore, m, mu):
    """An argmax token (see PeakFindingKernel.hpp): Dcore field c = log2(dcore) + 1."""
    return int(t) | (int(p) << 8) | (int(dcore).bit_length() << 13) | (int(m) << 16) | (int(mu) << 24)


def _random_valid_tokens(rng, plan, itree, shape):
    """Random valid argmax tokens for tree 'itree' (uint32 numpy array of the given shape), each
    with a random Dcore dividing the tree's output downsampling."""
    t = plan.trees[itree]
    fs = t.frequency_subbands
    dout = t.nt_ds // t.nt_out
    K = int(t.dm_downsampling).bit_length() - 1 - fs.pf_rank
    dcore = 2 ** rng.integers(0, min(dout, 64).bit_length(), size=shape)
    p = rng.integers(0, t.nprofiles, size=shape)
    lpf = np.where(p > 0, (p - 1) // 3, 0)
    dt = np.minimum(dcore, 2 ** lpf)
    tt = rng.integers(0, dout // dt) * dt
    m = rng.integers(0, fs.M, size=shape)
    mu = rng.integers(0, 1 << K, size=shape)
    c = np.log2(dcore).astype(np.int64) + 1
    return (tt | (p << 8) | (c << 13) | (m << 16) | (mu << 24)).astype(np.uint32)


def _raises(f, words, what):
    """Checks that f() raises ValueError or TypeError, and that its text contains each of 'words'."""
    try:
        f()
    except (ValueError, TypeError) as e:
        assert all(w in str(e) for w in words), f'{what}: expected {words} in the message, got: {e}'
        return
    raise AssertionError(f'{what}: should have raised')


####################################################################################################
#
# T-B5: validate_config()


def test_validate_config():
    """A random valid block passes TwoStageGrouper.validate_config() and GrouperConfig.validate();
    a random single mutation raises, naming the field."""

    from ..two_stage_grouper.TwoStageGrouper import TwoStageGrouper

    rng = np.random.default_rng(np.random.randint(1 << 31))
    gc = _random_block(rng, timeout_ms=int(rng.choice([0, 400, 1000])))
    TwoStageGrouper.validate_config(gc)
    gc.validate()

    p = gc.params
    int_keys = ('dm_reach', 'waist_bins', 'halo_size', 'timeout_ms')
    float_keys = ('dm_tolerance', 'time_tolerance')
    mutation = rng.choice(['missing', 'unknown', 'bool', 'float_for_int', 'negative', 'halo_1', 'policy'])

    if mutation == 'missing':
        k = str(rng.choice(_KEYS))
        del p[k]
        words = [k]
    elif mutation == 'unknown':
        k = 'dm_range'
        p[k] = 3
        words = [k]
    elif mutation == 'bool':
        k = str(rng.choice(int_keys + float_keys))
        p[k] = bool(rng.integers(2))
        words = [k]
    elif mutation == 'float_for_int':
        k = str(rng.choice(int_keys))
        p[k] = float(p[k]) + 0.5
        words = [k]
    elif mutation == 'negative':
        k = str(rng.choice(('dm_reach', 'waist_bins', 'timeout_ms') + float_keys))
        p[k] = -1 if (k in int_keys) else -0.5
        words = [k]
    elif mutation == 'halo_1':
        p['halo_size'] = 1
        words = ['halo_size']
    else:
        p['timeout_policy'] = str(rng.choice(['drop', 'partial', 'Discard', '']))
        words = ['timeout_policy']

    bad = GrouperConfig('two_stage', gc.snr_threshold, p)
    _raises(lambda: TwoStageGrouper.validate_config(bad), words, f'validate_config(), mutation {mutation}')
    _raises(lambda: bad.validate(), words, f'GrouperConfig.validate(), mutation {mutation}')
    _raises(lambda: TwoStageGrouper.validate_config(GrouperConfig('toy', 9.0)), ['two_stage'], 'wrong type')


####################################################################################################
#
# T-B3: the decoder


def test_decoder(ntokens=300):
    """His CuPy decoder (updated) against the C++ batch decoder (plan.decode_argmax_batch(),
    decode_argmax2_batch()), on random valid tokens of a random plan: equal integer fields, and
    DM, arrival time and width within his tolerance (his separate multiply and add, where the
    C++ uses an FMA). Then the status of invalid tokens: a zero Dcore field, a Dcore that
    doesn't divide Dout, and the 0xffffffff sentinel."""

    import cupy as cp
    from ..two_stage_grouper.GpuArgmaxDecoder import GpuArgmaxDecoder, GpuArgmaxDecodeError, ArgmaxDecodeStatus

    rng = np.random.default_rng(np.random.randint(1 << 31))
    (config, plan, _, _) = _random_plan(rng, max_toplevel_rank=10)
    dec = GpuArgmaxDecoder(plan)

    itree = rng.integers(0, plan.ntrees, size=ntokens)
    tok = np.zeros(ntokens, dtype=np.uint32)
    idm = np.zeros(ntokens, dtype=np.int64)
    itime = np.zeros(ntokens, dtype=np.int64)
    for i in range(ntokens):
        t = plan.trees[itree[i]]
        tok[i] = _random_valid_tokens(rng, plan, itree[i], (1,))[0]
        idm[i] = rng.choice([0, t.ndm_out - 1, rng.integers(t.ndm_out)])
        itime[i] = rng.choice([0, t.nt_out - 1, rng.integers(t.nt_out)])
    chunk = np.where(rng.uniform(size=ntokens) < 0.5, 0, rng.integers(0, 10**6, size=ntokens))

    d = dec.decode(_raw(itree, idm, itime, tok, chunk))
    (fmin, fmax, tlo, thi, p) = plan.decode_argmax_batch(tok, itree.astype(np.int64), idm, itime)
    (flo, fhi, dm, ts, w) = plan.decode_argmax2_batch(itree.astype(np.int64), fmin, fmax, tlo, thi, p)

    for (name, x, y) in (('fmin', d.fmin, fmin), ('fmax', d.fmax, fmax), ('tlo', d.tlo, tlo), ('thi', d.thi, thi),
                         ('profile', d.profile, p)):
        assert np.array_equal(cp.asnumpy(x), y), f'test_decoder: {name} differs from the C++ decoder'

    # Relative arrival time, and its tolerance: his 1e-9 samples, plus the rounding of the
    # absolute coordinate (up to 10^6 chunks of nt_in samples).
    toa = cp.asnumpy(d.toa_sample_abs) - chunk.astype(np.float64) * plan.nt_in
    tol_toa = 1.0e-9 + 4.0e-16 * float(chunk.max() + 1) * plan.nt_in
    errs = dict(dm=np.max(np.abs(cp.asnumpy(d.dm) - dm) / np.maximum(1.0, np.abs(dm))),
                toa=np.max(np.abs(toa - ts)),
                width=np.max(np.abs(cp.asnumpy(d.width_samp) - w)),
                freq_lo=np.max(np.abs(cp.asnumpy(d.freq_lo_MHz) - flo)),
                freq_hi=np.max(np.abs(cp.asnumpy(d.freq_hi_MHz) - fhi)))
    tols = dict(dm=1.0e-12, toa=tol_toa, width=0, freq_lo=0, freq_hi=0)
    for k in errs:
        assert errs[k] <= tols[k], f'test_decoder: {k} differs from the C++ decoder by {errs[k]} (tolerance {tols[k]})'

    # Invalid tokens: one row at a time, with the status that decode() reports.
    for i in range(plan.ntrees):
        t = plan.trees[i]
        dout = t.nt_ds // t.nt_out
        cases = [(0, ArgmaxDecodeStatus.INVALID_DCORE), (0xffffffff, ArgmaxDecodeStatus.INVALID_SENTINEL)]
        cases += [(c << 13, ArgmaxDecodeStatus.INVALID_DCORE) for c in range(1, 8) if dout % (1 << (c - 1))]
        for (bad, status) in cases:
            try:
                dec.decode(_raw([i], [0], [0], [bad], [0]))
            except GpuArgmaxDecodeError as e:
                assert e.status == status, (hex(bad), e.status, status)
            else:
                raise AssertionError(f'test_decoder: token 0x{bad:08x} should be invalid')


def _raw(itree, idm, itime, tok, chunk, snr=None, beam=None):
    """His raw-candidate table (GpuRawCandidates) from host columns."""
    import cupy as cp
    from ..two_stage_grouper.BowtiePeakfinding import GpuRawCandidates
    n = len(itree)
    return GpuRawCandidates(
        beam_id=cp.asarray(np.zeros(n) if (beam is None) else beam, dtype=cp.int32),
        source_chunk_index=cp.asarray(chunk, dtype=cp.int64), tree=cp.asarray(itree, dtype=cp.int32),
        idm=cp.asarray(idm, dtype=cp.int32), itime=cp.asarray(itime, dtype=cp.int32),
        snr=cp.asarray(np.ones(n) if (snr is None) else snr, dtype=cp.float32),
        argmax_token=cp.asarray(tok, dtype=cp.uint32), edge_flags=cp.zeros(n, dtype=cp.uint8))


####################################################################################################
#
# T-B2: the clustering kernel against the serial oracle


def _random_decoded_table(rng, plan, geometry, nbeams, ncand_per_beam):
    """A random table of decoded candidates (his GpuDecodedCandidates), for the clustering tests.
    DM and arrival time are on lattices of half the trees' steps, around a few centres per beam,
    and S/N on a few discrete levels, so that exact tolerance boundaries and S/N ties are
    common."""

    import cupy as cp
    from ..two_stage_grouper.Clustering import GpuDecodedCandidates

    dm_step = cp.asnumpy(geometry.dm_step_by_tree)
    t_step = cp.asnumpy(geometry.time_step_samples_by_tree)
    family = cp.asnumpy(geometry.primary_tree_index_by_tree)
    edges = [float(x) for x in plan.config.zone_freq_edges]

    cols = {k: [] for k in ('beam_id', 'tree', 'dm', 'toa', 'snr')}
    for (ibeam, n) in enumerate(ncand_per_beam):
        ncentres = int(rng.integers(1, 6))
        dm0 = rng.uniform(0, 4 * dm_step.max(), size=ncentres)
        toa0 = rng.uniform(0, 1000, size=ncentres)
        c = rng.integers(0, ncentres, size=n)
        tree = rng.integers(0, plan.ntrees, size=n)
        cols['beam_id'].append(np.full(n, ibeam))
        cols['tree'].append(tree)
        cols['dm'].append(np.maximum(dm0[c] + rng.integers(-8, 9, size=n) * dm_step[tree] / 2, 0))
        cols['toa'].append(toa0[c] + rng.integers(-12, 13, size=n) * t_step[tree] / 2)
        cols['snr'].append(rng.choice([8.0, 8.0, 9.0, 10.0, 12.5, rng.uniform(8, 30)], size=n))

    h = {k: np.concatenate(v) for (k, v) in cols.items()}
    n = h['tree'].size
    g = lambda x, dtype: cp.asarray(x, dtype=dtype)
    return GpuDecodedCandidates(
        beam_id=g(h['beam_id'], cp.int32), source_chunk_index=g(rng.integers(5, 7, size=n), cp.int64),
        tree=g(h['tree'], cp.int32), idm=g(rng.integers(0, 64, size=n), cp.int32),
        itime=g(rng.integers(0, 64, size=n), cp.int32), snr=g(h['snr'], cp.float64),
        argmax_token=g(rng.integers(0, 1 << 32, size=n), cp.uint32), edge_flags=g(np.zeros(n), cp.uint8),
        dm=g(h['dm'], cp.float64), toa_sample_abs=g(h['toa'], cp.float64), width_samp=g(np.ones(n), cp.float64),
        width_ms=g(np.full(n, plan.config.time_sample_ms), cp.float64),
        freq_lo_MHz=g(np.full(n, edges[0]), cp.float64), freq_hi_MHz=g(np.full(n, edges[-1]), cp.float64),
        primary_tree_index=g(family[h['tree']], cp.int32), dm_step=g(dm_step[h['tree']], cp.float64),
        time_step_samples=g(t_step[h['tree']], cp.float64))


def test_clustering_kernel():
    """His GPU clustering kernel (cluster_candidates()) against his serial oracle
    (_cluster_candidates_serial_oracle()), on a random decoded table with several beams and up
    to about 1000 candidates per beam: identical event assignments and representatives."""

    import cupy as cp
    from ..two_stage_grouper.Clustering import (ClusteringGeometry, ClusteringTolerances, cluster_candidates,
                                                _cluster_candidates_serial_oracle)

    rng = np.random.default_rng(np.random.randint(1 << 31))
    (config, plan, _, _) = _random_plan(rng)
    geometry = ClusteringGeometry.from_plan(plan)
    tol = ClusteringTolerances(dm_tolerance_bins=float(rng.choice([0.0, 0.5, 1.0, 1.5, 2.0])),
                               time_padding_bins=float(rng.choice([0.0, 0.5, 1.0, 1.5, 2.0])))

    nbeams = int(rng.integers(1, 5))
    nmax = int(rng.choice([10, 100, 1000]))
    table = _random_decoded_table(rng, plan, geometry, nbeams, rng.integers(0, nmax + 1, size=nbeams))

    a = cluster_candidates(table, geometry, config=tol)
    b = _cluster_candidates_serial_oracle(table, geometry, config=tol)

    assert not a.timed_out
    for (name, x, y) in (('candidate_event_id', a.candidate_event_id, b.candidate_event_id),
                         ('representative_candidate_index', a.events.representative_candidate_index,
                          b.events.representative_candidate_index),
                         ('member_count', a.events.member_count, b.events.member_count),
                         ('members.candidate_index', a.members.candidate_index, b.members.candidate_index)):
        assert np.array_equal(cp.asnumpy(x), cp.asnumpy(y)), \
            f'test_clustering_kernel: {name} differs between his kernel and his serial oracle ({len(table)} candidates)'


####################################################################################################
#
# Streams of maps, and running the grouper on them (T-B1, T-B4)


class _Stream:
    """A random grouper setup and a few chunks of maps: plan, block, xmd, initial_chunk, and per
    tree the whole stream of coarse_snr (in the plan's dtype) and argmax_token, with shape
    (beams_per_gpu, ndm_out, nchunks * nt_out). The maps are noise below the threshold, plus
    planted peaks: blobs (often several close together, and sometimes plateaus, for exact ties),
    bursts in several trees at once, peaks on the top and bottom rows (DM seams) and near chunk
    edges, and sometimes non-finite cells and unwritten (zero) tokens."""

    def __init__(self, rng, beams=True, block=None, nchunks=None):
        while True:
            (self.config, self.plan, seq, dt_ns) = _random_plan(rng, max_toplevel_rank=8, beams=beams)
            if sum(t.ndm_out * t.nt_out for t in self.plan.trees) * self.plan.beams_per_gpu <= 60000:
                break

        plan = self.plan
        self.block = block if (block is not None) else _random_block(rng)
        self.config.grouper = self.block
        self.plan = plan = DedispersionPlan(self.config, mega_ringbuf=False, gpu_kernels=False)
        self.beam_ids = sorted(int(b) for b in rng.choice(1 << 16, size=plan.beams_per_gpu, replace=False))
        self.xmd = XEngineMetadata.make_fiducial(list(self.config.zone_nfreq), list(self.config.zone_freq_edges),
                                                 self.beam_ids, 1.0)
        self.xmd.seq_per_frb_time_sample = seq
        self.xmd.dt_ns_per_seq = dt_ns
        self.initial_chunk = int(rng.choice([0, rng.integers(1, 10**6)]))
        self.nchunks = nchunks if (nchunks is not None) else int(rng.integers(1, 6))
        self.dtype = np.dtype(self.config.dtype)
        self.snr = []
        self.tok = []

        tau = float(self.block.snr_threshold)
        nb = plan.beams_per_gpu
        p_special = float(rng.choice([0, 0, 0.002, 0.02]))
        p_unwritten = float(rng.choice([0, 0, 0.01, 0.2]))
        for (itree, t) in enumerate(plan.trees):
            (ndm, ncols) = (t.ndm_out, self.nchunks * t.nt_out)
            x = rng.uniform(-0.3 * tau, 0.8 * tau, size=(nb, ndm, ncols))
            special = rng.uniform(size=x.shape) < p_special
            x[special] = rng.choice([np.nan, np.inf, -np.inf], size=special.sum())
            self.snr.append(x)
            tok = _random_valid_tokens(rng, plan, itree, x.shape)
            tok[rng.uniform(size=x.shape) < p_unwritten] = 0
            self.tok.append(tok)

        for ib in range(nb):
            for _ in range(int(rng.integers(0, 10))):
                kind = rng.choice(['blob', 'blob', 'burst', 'seam', 'edge', 'plateau'])
                trees = list(rng.choice(plan.ntrees, size=min(plan.ntrees, int(rng.integers(2, 4))), replace=False)) \
                    if (kind == 'burst') else [int(rng.integers(plan.ntrees))]
                (fy, fx) = (rng.uniform(), rng.uniform())
                amp = rng.uniform(1.05 * tau, 4 * tau)
                for itree in trees:
                    t = plan.trees[itree]
                    (ndm, ncols) = (t.ndm_out, self.nchunks * t.nt_out)
                    r0 = int(fy * ndm)
                    c0 = int(fx * ncols)
                    if kind == 'seam':
                        r0 = int(rng.choice([0, 1, ndm - 1, ndm - 2])) % ndm
                    if kind == 'edge':
                        c0 = int(np.clip(int(rng.integers(0, self.nchunks + 1)) * t.nt_out + int(rng.integers(-3, 4)), 0, ncols - 1))
                    (hr, hc) = (int(rng.integers(0, 4)), int(rng.integers(0, 4)))
                    (r, c) = np.meshgrid(np.arange(max(r0 - hr, 0), min(r0 + hr + 1, ndm)),
                                         np.arange(max(c0 - hc, 0), min(c0 + hc + 1, ncols)), indexing='ij')
                    b = amp * np.exp(-0.5 * (((r - r0) / max(hr, 1)) ** 2 + ((c - c0) / max(hc, 1)) ** 2))
                    if kind == 'plateau':
                        b[b > 0.6 * amp] = amp
                    self.snr[itree][ib, r, c] = np.maximum(self.snr[itree][ib, r, c], b)

        self.snr = [x.astype(self.dtype) for x in self.snr]

    def batch_arrays(self, k, ibatch):
        """The cupy arrays (coarse_snr, argmax_token) of chunk k, batch ibatch."""
        import cupy as cp
        bpb = self.plan.beams_per_batch
        b = slice(ibatch * bpb, (ibatch + 1) * bpb)
        cols = lambda t: slice(k * t.nt_out, (k + 1) * t.nt_out)
        snr = [cp.asarray(np.ascontiguousarray(x[b, :, cols(t)])) for (x, t) in zip(self.snr, self.plan.trees)]
        tok = [cp.asarray(np.ascontiguousarray(x[b, :, cols(t)])) for (x, t) in zip(self.tok, self.plan.trees)]
        return (snr, tok)


def _run_grouper(stream, grouper=None, before_call=None):
    """Streams 'stream' through a TwoStageGrouper (built here, unless given), then flushes it.
    Returns the FrbEventLists, one per call, in call order (chunk by chunk, batch by batch).
    'before_call(grouper, ichunk, ibatch)', if given, runs before each process_batch() call."""

    import cupy as cp
    from ..core import BumpAllocator, FrbSnrMap
    from ..two_stage_grouper.TwoStageGrouper import TwoStageGrouper

    plan = stream.plan
    if grouper is None:
        grouper = TwoStageGrouper(plan, cp.cuda.runtime.getDevice(), stream.initial_chunk, stream.xmd)
    grouper.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost', -1))
    zeroed_scratch = cp.zeros(max(grouper.zeroed_scratch_nelts, 1), dtype=cp.uint64)
    bpb = plan.beams_per_batch

    lists = []
    for k in range(stream.nchunks):
        for ib in range(grouper.nbatches):
            if before_call is not None:
                before_call(grouper, k, ib)
            (snr, tok) = stream.batch_arrays(k, ib)
            grouper.process_batch(FrbSnrMap.from_arrays(snr, tok, k, stream.initial_chunk + k, ib * bpb), zeroed_scratch)
            lists.append(grouper.get_events())

    shapes = [(bpb, t.ndm_out, t.nt_out) for t in plan.trees]
    scratch = FrbSnrMap.from_arrays([cp.empty(s, dtype=stream.dtype) for s in shapes],
                                    [cp.empty(s, dtype=cp.uint32) for s in shapes], 0, stream.initial_chunk, 0)
    if before_call is not None:
        for ib in range(grouper.nbatches):
            before_call(grouper, stream.nchunks, ib)
    grouper.flush(scratch, zeroed_scratch)
    while (ev := grouper.get_events()) is not None:
        lists.append(ev)
    cp.cuda.get_current_stream().synchronize()
    return lists


def _compare_lists(got, want, what):
    """FrbEventLists, call by call: the events with ==, the coverage, and coarse_snr_max
    NaN-aware (his per-beam maximum propagates a NaN)."""
    assert len(got) == len(want), f'{what}: {len(got)} lists, expected {len(want)}'
    for (i, (a, b)) in enumerate(zip(got, want)):
        same = ((a.without_coverage() == b.without_coverage())
                and ((a.ichunk, a.ibeam_start, a.ibeam_end) == (b.ichunk, b.ibeam_start, b.ibeam_end))
                and np.array_equal(a.coarse_snr_max, b.coarse_snr_max, equal_nan=True))
        if not same:
            raise AssertionError(f'{what}: call {i} differs\n  got:\n{a}\n  expected:\n{b}')


####################################################################################################
#
# T-B1: streamed, against the reference


def _max_filter(x, footprint):
    """Maximum over a footprint (axes DM, time, centred), with -inf outside the array: the numpy
    counterpart of his maximum_filter(mode='constant', cval=-inf), for the beam axis kept
    separate. x has shape (nbeams, ndm, ncols)."""
    (fy, fx) = footprint.shape
    (ry, rx) = (fy // 2, fx // 2)
    pad = np.pad(x, ((0, 0), (ry, ry), (rx, rx)), constant_values=-np.inf)
    out = np.full(x.shape, -np.inf, dtype=x.dtype)
    (ndm, ncols) = x.shape[1:]
    for (dy, dx) in zip(*np.nonzero(footprint)):
        out = np.maximum(out, pad[:, dy:dy + ndm, dx:dx + ncols])
    return out


def _reference(stream, ibatch, setup):
    """The reference's FrbEventLists of one batch, one per call (nchunks data calls and one flush
    call), from his pieces: stage 1 as one-shot peak finding over the whole stream (his
    footprint and token validity), each peak's emitting call, the window bookkeeping of the
    plan (pending, halo and retained peaks), his decoder, and his serial clustering oracle."""

    import cupy as cp
    from ..two_stage_grouper.BowtiePeakfinding import _token_validity, concatenate_raw_candidates
    from ..two_stage_grouper.Clustering import _cluster_candidates_serial_oracle
    from ..two_stage_grouper.TwoStageGrouper import representative_events

    plan = stream.plan
    bpb = plan.beams_per_batch
    b = slice(ibatch * bpb, (ibatch + 1) * bpb)
    beam_ids = np.array(stream.beam_ids[b], dtype=np.int64)
    tau = float(stream.block.snr_threshold)
    ncalls = stream.nchunks + 1

    # Stage 1, per tree: every peak of the stream, with its emitting call. The flush chunk of
    # zeros is appended: zero tokens are invalid, so it competes as -inf.
    peaks = []    # (call, beam_id, chunk, tree, idm, itime, snr, token)
    for (itree, (t, g)) in enumerate(zip(plan.trees, setup.geometries)):
        nt = t.nt_out
        zeros = np.zeros((bpb, t.ndm_out, nt))
        s = np.concatenate([stream.snr[itree][b], zeros.astype(stream.dtype)], axis=2).astype(np.float32)
        tok = np.concatenate([stream.tok[itree][b], zeros.astype(np.uint32)], axis=2)
        valid = np.isfinite(s) & cp.asnumpy(_token_validity(cp.asarray(tok), g))
        comp = np.where(valid, s, -np.inf).astype(np.float32)
        lmax = _max_filter(comp, cp.asnumpy(g.full_band_bowtie))
        cand = valid & (s >= tau) & (s == lmax)
        h = g.time_radius
        for (ib, idm, col) in zip(*np.nonzero(cand)):
            assert col < stream.nchunks * nt
            peaks.append(((col + h) // nt, beam_ids[ib], col // nt, itree, idm, col % nt, s[ib, idm, col], tok[ib, idm, col]))

    def raw(rows):
        cols = list(zip(*rows)) if rows else [[] for _ in range(8)]
        return _raw(np.asarray(cols[3], dtype=np.int64), cols[4], cols[5], cols[7],
                    np.asarray(cols[2], dtype=np.int64) + stream.initial_chunk, snr=cols[6], beam=cols[1])

    halo_columns = setup.halo_columns
    lists = []
    pending = []
    for m in range(ncalls):
        emitted = [p for p in peaks if p[0] == m]
        if m == 0:
            pending = emitted
            ev = FrbEventList()
            ev.set_coverage(stream.initial_chunk, ibatch * bpb, (ibatch + 1) * bpb, None)
            lists.append(ev)
            continue

        owner = pending + [p for p in emitted if p[2] == m - 1]
        current = [p for p in emitted if p[2] == m]
        halo = [p for p in current if p[5] < halo_columns[p[3]]]
        outside = [p for p in current if p[5] >= halo_columns[p[3]]]

        # The window: his sorted raw table, decoded, then clustered by his serial oracle.
        window = concatenate_raw_candidates([raw(owner), raw(halo)])
        result = _cluster_candidates_serial_oracle(setup.decoder.decode(window), setup.grouping_geometry,
                                                   config=setup.grouping_config)
        chunk = cp.asnumpy(result.candidates.source_chunk_index) - stream.initial_chunk
        event_of = cp.asnumpy(result.candidate_event_id)
        nevents = len(result.events)

        # Events with a member from the owner chunk m-1 are reported now, in the oracle's order.
        owned = np.zeros(nevents, dtype=bool)
        owned[event_of[chunk == m - 1]] = True
        e = result.events
        columns = {name: cp.asnumpy(getattr(e, name))[owned] for name in
                   ('beam_id', 'toa_sample_abs', 'dm', 'snr', 'width_ms', 'freq_lo_MHz', 'freq_hi_MHz', 'tree')}
        ev = representative_events(columns, owner_source_chunk=stream.initial_chunk + m - 1, nt_in=plan.nt_in,
                                   seq_per_sample=stream.xmd.seq_per_frb_time_sample)

        # His per-beam maxima of chunk m-1, over trees.
        maxima = np.zeros(bpb)
        for (x, t) in zip(stream.snr, plan.trees):
            maxima = np.maximum(maxima, x[b, :, (m - 1) * t.nt_out:m * t.nt_out].max(axis=(1, 2)))
        ev.set_coverage(stream.initial_chunk + m, ibatch * bpb, (ibatch + 1) * bpb, maxima)
        lists.append(ev)

        # Halo peaks of events with no owner-chunk member wait for the next window, with the
        # rest of chunk m.
        key = lambda bm, tr, idm, it: (int(bm), int(tr), int(idm), int(it))
        rows = zip(cp.asnumpy(result.candidates.beam_id), cp.asnumpy(result.candidates.tree),
                   cp.asnumpy(result.candidates.idm), cp.asnumpy(result.candidates.itime), chunk, event_of)
        retained = set(key(bm, tr, i, it) for (bm, tr, i, it, c, e_) in rows if (c == m) and not owned[e_])
        pending = outside + [p for p in halo if key(p[1], p[3], p[4], p[5]) in retained]

    return lists


def test_streaming(iteration=0):
    """T-B1: a random stream (several beams per batch, several batches) through process_batch()
    and flush(), against _reference(), with the timeout off. About one iteration in four, one
    beam also goes through 'run offline_grouper's run_segment(), from snrmap files."""

    import cupy as cp
    from ..two_stage_grouper.GrouperPipeline import GrouperSetup
    from ..two_stage_grouper.TwoStageGrouper import TwoStageGrouper

    rng = np.random.default_rng(np.random.randint(1 << 31))
    stream = _Stream(rng)
    plan = stream.plan
    setup = GrouperSetup(plan, TwoStageGrouper.validate_config(stream.block), cuda_device_id=cp.cuda.runtime.getDevice())

    got = _run_grouper(stream)
    nb = plan.beams_per_gpu // plan.beams_per_batch
    ref = [_reference(stream, ib, setup) for ib in range(nb)]
    want = [ref[ib][m] for m in range(stream.nchunks + 1) for ib in range(nb)]
    _compare_lists(got, want, 'test_streaming')

    driver = 'no'
    if rng.uniform() < 0.25:
        _check_driver(rng, stream)
        driver = 'yes'

    nevents = sum(ev.size for ev in got)
    atomic_print(f'test_two_stage_grouper({iteration}): dtype={stream.dtype.name}, ntrees={plan.ntrees},'
                 f' beams={plan.beams_per_gpu} ({plan.beams_per_batch} per batch), chunks={stream.nchunks},'
                 f' {stream.block.params}, threshold={stream.block.snr_threshold:.3g}, events={nevents},'
                 f' run_segment={driver}')


def _check_driver(rng, stream):
    """One beam of 'stream', written to snrmap files (one or two abutting files), through
    run_offline_grouper's open_inputs() and run_segment(), against _reference() on a one-beam
    stream."""

    import cupy as cp
    from ..SnrMapFile import SnrMapWriter
    from ..run_offline_grouper import open_inputs, run_segment
    from ..two_stage_grouper.GrouperPipeline import GrouperSetup
    from ..two_stage_grouper.TwoStageGrouper import TwoStageGrouper

    plan = stream.plan
    ib = int(rng.integers(plan.beams_per_gpu))
    one = _OneBeam(stream, ib)

    tmpdir = tempfile.mkdtemp(prefix='pirate_test_two_stage_grouper_')
    try:
        timing = {'seq_per_frb_time_sample': one.xmd.seq_per_frb_time_sample, 'dt_ns_per_seq': one.xmd.dt_ns_per_seq,
                  'unix_ns_at_seq_0': int(rng.integers(1, 10**18))}
        one.xmd.unix_ns_at_seq_0 = timing['unix_ns_at_seq_0']
        cut = int(rng.integers(1, one.nchunks + 1))
        for (k0, k1) in ((0, cut), (cut, one.nchunks)):
            if k0 == k1:
                continue
            fn = os.path.join(tmpdir, f'snrmap_{k0}.asdf')
            with SnrMapWriter(fn, one.config, k1 - k0, beam_id=one.beam_ids[0], ichunk_first=one.initial_chunk + k0,
                              ichunk_producer_start=one.initial_chunk, xengine_metadata_yaml=one.xmd.to_yaml_string(),
                              **timing) as w:
                for k in range(k0, k1):
                    cols = lambda t: slice(k * t.nt_out, (k + 1) * t.nt_out)
                    w.write_chunk([x[0, :, cols(t)] for (x, t) in zip(one.snr, plan.trees)],
                                  [x[0, :, cols(t)] for (x, t) in zip(one.tok, plan.trees)],
                                  ichunk=one.initial_chunk + k)

        (segments, seg_plan, _) = open_inputs([tmpdir])
        assert len(segments) == 1
        got = run_segment(segments[0], seg_plan).lists
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    setup = GrouperSetup(one.plan, TwoStageGrouper.validate_config(one.block), cuda_device_id=cp.cuda.runtime.getDevice())
    _compare_lists(got, _reference(one, 0, setup), 'test_streaming (run_segment)')


class _OneBeam:
    """Beam 'ib' of a _Stream, as a one-beam stream (the layout run_offline_grouper uses)."""

    def __init__(self, stream, ib):
        self.block = stream.block
        self.config = stream.config.clone()
        self.config.beams_per_gpu = self.config.beams_per_batch = self.config.num_active_batches = 1
        self.plan = DedispersionPlan(self.config, mega_ringbuf=False, gpu_kernels=False)
        self.beam_ids = [stream.beam_ids[ib]]
        self.xmd = XEngineMetadata.make_fiducial(list(self.config.zone_nfreq), list(self.config.zone_freq_edges),
                                                 self.beam_ids, 1.0)
        self.xmd.seq_per_frb_time_sample = stream.xmd.seq_per_frb_time_sample
        self.xmd.dt_ns_per_seq = stream.xmd.dt_ns_per_seq
        self.initial_chunk = stream.initial_chunk
        self.nchunks = stream.nchunks
        self.dtype = stream.dtype
        self.snr = [x[ib:ib+1] for x in stream.snr]
        self.tok = [x[ib:ib+1] for x in stream.tok]


####################################################################################################
#
# T-B4: timeout policies


def test_timeout():
    """A clustering timeout, forced in one chosen window with his kernel's private test counter
    (_test_timeout_after_committed_events), with beams_per_batch = 1 (his counters are
    documented for one partition, and a partition is one beam). His StreamingGrouper takes a
    'group_function', which GrouperSetup.processor() doesn't forward, so the test sets it on the
    adapter's processors. Then, against the same stream without a timeout: with 'discard', the
    window's call returns no events; with 'emit_partial', every event it returns is identical to
    one of the untimed call's. Earlier calls are identical; later calls may legitimately differ
    (the timed-out window drops its uncommitted halo peaks)."""

    from ..two_stage_grouper.Clustering import cluster_candidates
    from ..two_stage_grouper.TwoStageGrouper import TwoStageGrouper

    rng = np.random.default_rng(np.random.randint(1 << 31))
    policy = str(rng.choice(['discard', 'emit_partial']))
    for _ in range(20):
        block = _random_block(rng)
        p = block.params
        p['timeout_policy'] = policy
        block.params = p
        stream = _Stream(rng, beams=False, block=block, nchunks=int(rng.integers(2, 6)))

        # The untimed run, counting each window's events (window w is made by call w+1).
        counts = []

        def counting(decoded, geometry, *, config, timeout_ms):
            result = cluster_candidates(decoded, geometry, config=config, timeout_ms=timeout_ms)
            counts.append(len(result.events))
            return result

        untimed = _run_grouper(stream, before_call=_set_group_function(counting))
        choices = [w for (w, n) in enumerate(counts) if n >= 2]
        if choices:
            break
    else:
        atomic_print('test_timeout: no window with 2 or more events in 20 draws; skipped')
        return

    # The timed run: window w times out after 'ncommit' committed events.
    w = int(rng.choice(choices))
    ncommit = int(rng.integers(1, counts[w]))
    calls = []
    status = []

    def forcing(decoded, geometry, *, config, timeout_ms):
        i = len(calls)
        calls.append(i)
        result = cluster_candidates(decoded, geometry, config=config, timeout_ms=timeout_ms,
                                    _test_timeout_after_committed_events=(ncommit if (i == w) else None))
        status.append(result.timed_out)
        return result

    timed = _run_grouper(stream, before_call=_set_group_function(forcing))
    assert status[w] and not any(status[:w]), (w, status)

    # Window w is reported by call w+1 (one batch, so one list per call).
    _compare_lists(timed[:w + 1], untimed[:w + 1], 'test_timeout (before the timed-out window)')
    (a, b) = (timed[w + 1], untimed[w + 1])
    if policy == 'discard':
        assert a.size == 0, f'test_timeout: discard: the timed-out window returned {a.size} events'
    else:
        # (Possibly none: the committed events may all be halo-only events, which the window
        # doesn't report.)
        assert a.size <= b.size, (a.size, b.size)
        rows = lambda ev: set(zip(ev.beam_ids, ev.fpga_timestamps, ev.dms, ev.snrs, ev.widths_ms,
                                  ev.subband_freqs_lo_MHz, ev.subband_freqs_hi_MHz, ev.tree_indices))
        assert rows(a) <= rows(b), 'test_timeout: emit_partial returned an event that the untimed run does not have'


def _set_group_function(f):
    """A before_call hook for _run_grouper(): sets 'f' as the clustering function of each of the
    adapter's StreamingGroupers (created by their batch's first call), before every call."""
    def hook(grouper, ichunk, ibatch):
        for processor in grouper._processors:
            if processor is not None:
                processor.group_function = f
    return hook
