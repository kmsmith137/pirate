"""Randomized test of GpuBowtieGrouper against ReferenceBowtieGrouper, run by 'test --gbg'.

Each iteration draws a config, a bowtie grouper, and a stream of a few chunks (_RandomStream). The
GPU grouper processes the stream chunk by chunk with its low-level call (_process_batch_raw()), then
flush_nchunks chunks of zeros. Every call's packed outputs (the events, their number before
truncation, and coarse_snr_max) must be exactly the reference's.

The conversion to FrbEventLists, the event thread and flush() are tested elsewhere: test --dd and
test --snrmap.
"""

import random

import numpy as np

from .. import DedispersionConfig, DedispersionPlan
from ..core import BumpAllocator, FrbSnrMap
from ..kernels import GpuBowtieGrouper, ReferenceBowtieGrouper
from ..utils import atomic_print


# Bound on _RandomStream.cost(). It is pessimistic, since most candidates are beaten by an early
# neighbour: a test takes 0.1 seconds on average, and a second or two at worst.
_COST_BUDGET = 1.5e9


def random_bowtie_test_config():
    """A random DedispersionConfig, without a grouper. ('dev coverage --config' reports on it.)

    Usually 2 or more primary trees, so that DM seams appear. (Factor-1 seams need an odd
    toplevel_tree_rank, which max_toplevel_rank=9 makes common.)"""

    return DedispersionConfig.make_random(max_toplevel_rank=9, min_primary_trees=(2 if (random.random() < 0.8) else 1))


class _RandomStream:
    """A random plan with a bowtie grouper, and its input data.

    Members: 'plan' (a minimal plan), 'ref' (its ReferenceBowtieGrouper), 'nchunks', 'mode' (which
    kind of data), and per tree 'snr' (in the plan's dtype) and 'tok' (uint32), of shape (beams_per_gpu,
    ndm_out, nchunks * nt_out)."""

    def __init__(self, rng):
        while True:
            config = random_bowtie_test_config()

            # 1-4 beams in total, 1-2 beams per batch.
            config.beams_per_batch = int(rng.integers(1, 3))
            config.beams_per_gpu = config.beams_per_batch * int(rng.integers(1, 4 // config.beams_per_batch + 1))
            config.num_active_batches = 1

            # Grouper params, drawn last, since their limits depend on the tree geometry.
            config.grouper = GpuBowtieGrouper.make_random_config(DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False))
            config.validate()

            self.plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
            self.ref = ReferenceBowtieGrouper(self.plan)

            # The GPU keeps a history of up to 4L columns (2L in a tree without a factor-2 seam above
            # it). The stream is longer than that, so that every part of the history ring wraps around.
            nhist = max(-(-4 * self.ref.L // t.nt) for t in self.ref.trees)
            self.nchunks = nhist + int(rng.integers(1, 5))

            if self.cost() <= _COST_BUDGET:
                break

        self._draw_data(rng)

    def cost(self):
        """Upper bound on the reference's work: the number of (cell, neighbour) pairs."""
        ncells = sum(t.ndm * t.nt for t in self.ref.trees)
        return float(ncells) * self.nchunks * self.plan.beams_per_gpu * len(self.ref.bowtie)

    def _draw_data(self, rng):
        """Draws 'snr' and 'tok'.

        A mixture of the cases that matter for the grouper: exact ties (discrete S/N levels,
        plateaus, all-equal maps), blobs placed on seam rows and chunk edges, isolated pairs on the
        edges of each other's footprint, and non-finite or negative S/N. The argmax tokens are
        random (the grouper doesn't look at them)."""

        (ref, dtype, nbeams) = (self.ref, self.plan.dtype, self.plan.beams_per_gpu)
        tau = float(ref.snr_threshold)
        self.mode = str(rng.choice(['mixed', 'allequal', 'twolevel', 'storm'], p=[0.7, 0.1, 0.1, 0.1]))

        # Discrete levels, for exact ties. They are sorted: levels[0] = levels[1] is tau rounded to
        # the dtype (exactly at the threshold when tau is representable), and levels[2:] are all
        # >= tau (since 1/128 is more than float16's rounding error).
        levels = (tau * np.array([1, 1, 1 + 1/128, 1.0625, 1.25, 1.5, 2, 3])).astype(dtype)

        # Background density of above-threshold cells: sometimes 0, sometimes 1, usually small.
        density = float(np.clip(rng.uniform(-0.15, 1.15), 0, 1)) ** 3
        p_special = float(rng.choice([0, 0.003, 0.03]))
        (level0, level1) = rng.choice(levels, size=2)

        (self.snr, self.tok) = ([], [])

        for t in ref.trees:
            shape = (nbeams, t.ndm, self.nchunks * t.nt)

            if self.mode == 'allequal':
                x = np.full(shape, level0, dtype=np.float32)
            elif self.mode == 'twolevel':
                x = rng.choice([level0, level1], size=shape)
            elif self.mode == 'storm':
                x = rng.uniform(tau, 3*tau, size=shape)
            else:
                x = rng.uniform(-0.3*tau, tau, size=shape)
                above = np.where(rng.uniform(size=shape) < 0.5, rng.choice(levels, size=shape), rng.uniform(tau, 4*tau, size=shape))
                x = np.where(rng.uniform(size=shape) < density, above, x)
                for _ in range(nbeams * int(rng.integers(0, 6))):
                    self._add_blob(rng, t, x[int(rng.integers(nbeams))])

            special = np.array([np.nan, np.inf, -np.inf, -20*tau])
            x = np.where(rng.uniform(size=shape) < p_special, rng.choice(special, size=shape), x)
            self.snr.append(x.astype(dtype))
            self.tok.append(rng.integers(0, 1 << 32, size=shape, dtype=np.uint32))

        if self.mode == 'mixed':
            for _ in range(nbeams * int(rng.integers(0, 61))):
                self._add_pair(rng, levels)

    def _add_blob(self, rng, t, x):
        """Adds a blob to 'x', one beam of tree 't' (ReferenceBowtieGrouper.trees), often on the rows
        next to a DM seam, and on chunk edges."""

        (ref, tau) = (self.ref, float(self.ref.snr_threshold))
        (ndm, ncols) = x.shape

        r0 = int(rng.integers(ndm))
        if (t.coarser is not None) and (rng.uniform() < 0.5):
            nseam = ref.R * ref.trees[t.coarser].side // t.side    # rows with neighbours in the coarser tree
            r0 = max(ndm - 1 - int(rng.integers(nseam + 4)), 0)
        elif (t.finer is not None) and (rng.uniform() < 0.5):
            r0 = min(int(rng.integers(ref.R + 4)), ndm - 1)

        c0 = int(rng.integers(ncols))
        if rng.uniform() < 0.5:
            c0 = int(np.clip(int(rng.integers(self.nchunks + 1)) * t.nt + int(rng.integers(-4, 5)), 0, ncols - 1))

        (hr, hc) = (int(rng.integers(1, 2*ref.R + 3)), int(rng.integers(1, ref.L + 3)))
        rows = slice(max(r0 - hr, 0), r0 + hr + 1)
        cols = slice(max(c0 - hc, 0), c0 + hc + 1)
        dr = (np.arange(ndm)[rows] - r0) / max(hr/2, 1)
        dc = (np.arange(ncols)[cols] - c0) / max(hc/2, 1)

        amp = rng.uniform(1.1*tau, 6*tau)
        blob = amp * np.exp(-0.5 * (dr[:,None]**2 + dc**2))
        blob += rng.uniform(-0.05*tau, 0.05*tau, size=blob.shape)
        if rng.uniform() < 0.3:
            blob[blob > 0.7*amp] = amp    # a plateau
        x[rows,cols] = np.maximum(x[rows,cols], blob)

    def _add_pair(self, rng, levels):
        """Places an isolated pair of candidates (A,B), where B is at an extreme offset in A's footprint:
        on the edge of the bowtie or just outside it, sometimes across a DM seam.

        A is often in the first column that some call decides, so that B is as deep in the history
        as any read goes. B's S/N is A's, or one discrete level above or below, so whether A and B
        suppress each other depends only on whether they are neighbours (and on the order). Random
        blobs rarely isolate a single footprint edge like this, so these pairs are what test the exact
        edges of the footprint and of the history ring."""

        (ref, R, W) = (self.ref, self.ref.R, self.ref.W)
        ibeam = int(rng.integers(self.plan.beams_per_gpu))
        ta = int(rng.integers(len(ref.trees)))
        A = ref.trees[ta]

        # Which tree B is in.
        kind = rng.choice(['same', 'finer', 'coarser'])
        if ((kind == 'finer') and ((A.finer is None) or (R == 0))) or ((kind == 'coarser') and (A.coarser is None)):
            kind = 'same'

        # A's row, near the seam if B is on its other side.
        ja = int(rng.integers(A.ndm))
        if kind == 'finer':
            fac = A.side // ref.trees[A.finer].side
            ja = 0 if (rng.uniform() < 0.5) else int(rng.integers(min(R, A.ndm)))
        elif kind == 'coarser':
            fac = ref.trees[A.coarser].side // A.side
            ja = A.ndm - 1 - int(rng.integers(max(fac * R, 1)))

        # A's column: anywhere, or the first one that some call decides.
        ita = int(rng.integers(self.nchunks * A.nt))
        if rng.uniform() < 0.5:
            ita = int(rng.integers(1, self.nchunks + 1)) * A.nt - int(A.lag[ja])

        # The bowtie offset (dy,dt), from A to B, except that a finer cell is replaced by its cell in
        # the coarser tree's grid. It is on an edge of the bowtie, and sometimes one step outside.
        dy = int(rng.choice([-R, R, int(rng.integers(-R, R+1))]))
        if (kind == 'same') and (abs(dy) == R) and (rng.uniform() < 0.1):
            dy += -1 if (dy < 0) else 1
        elif kind == 'finer':
            dy = -R if (rng.uniform() < 0.5) else (-1 - ja - int(rng.integers(R - ja)))    # row ja+dy is in [-R,-1]
        elif kind == 'coarser':
            dy = max(dy, -((ja - A.ndm) // fac))    # B's row is >= 0

        (lo, hi) = (min(0, dy) - W, max(0, dy) + W)
        dt = lo if (rng.uniform() < 0.5) else hi
        if rng.uniform() < 0.25:
            dt += -1 if (dt == lo) else 1

        if kind == 'same':
            (tb, jb, itb) = (ta, ja + dy, ita + dt)
        elif kind == 'finer':
            tb = A.finer
            jb = ref.trees[tb].ndm + fac * (ja + dy) + int(rng.integers(fac))
            itb = fac * (ita + dt) + (0 if (rng.uniform() < 0.5) else int(rng.integers(fac)))
        else:
            tb = A.coarser
            jb = (ja - A.ndm) // fac + dy
            itb = ita // fac + dt

        (snr_a, snr_b) = (self.snr[ta], self.snr[tb])
        if (0 <= ita < snr_a.shape[2]) and (0 <= jb < snr_b.shape[1]) and (0 <= itb < snr_b.shape[2]):
            ia = int(rng.integers(2, len(levels)))
            snr_a[ibeam, ja, ita] = levels[ia]
            snr_b[ibeam, jb, itb] = levels[int(np.clip(ia + rng.integers(-1, 2), 2, len(levels) - 1))]

    def print(self):
        (config, ref) = (self.plan.config, self.ref)
        atomic_print(f'test_bowtie_grouper(): dtype={self.plan.dtype}, dm_reach={ref.R}, waist_bins={ref.W},'
                     f' max_events_per_beam={ref.max_events_per_beam}, snr_threshold={ref.snr_threshold},'
                     f' total_beams={config.beams_per_gpu}, beams_per_batch={config.beams_per_batch},'
                     f' nchunks={self.nchunks}, flush_nchunks={ref.flush_nchunks}, data={self.mode}')
        for (itree, t) in enumerate(ref.trees):
            s = '' if (t.coarser is None) else f', coarser tree {t.coarser} (factor {ref.trees[t.coarser].side // t.side})'
            atomic_print(f'    tree {itree}: (p,e)={t.key}, ndm={t.ndm}, nt={t.nt}, side={t.side}{s}')


def _expected_outputs(stream, ref_events, ref_coarse_snr_max, ichunk, ibatch):
    """The packed outputs of one call (see "OUTPUT" in GpuBowtieGrouper.hpp), from the reference's.

    Returns numpy arrays (out_events, out_nevents, out_coarse_snr_max)."""

    (bpb, K) = (stream.plan.beams_per_batch, stream.ref.max_events_per_beam)
    nt = np.array([t.nt for t in stream.ref.trees])
    out_events = np.zeros((bpb, K, 4), dtype=np.uint32)
    out_nevents = np.zeros(bpb, dtype=np.uint32)

    for b in range(bpb):
        ev = ref_events[(ref_events['ichunk'] == ichunk) & (ref_events['ibeam'] == ibatch * bpb + b)]
        out_nevents[b] = len(ev)
        ev = ev[:K]
        out_events[b,:len(ev),0] = ev['snr'].view(np.uint32)
        out_events[b,:len(ev),1] = ev['argmax_token']
        out_events[b,:len(ev),2] = (ev['itree'] << 24) | ev['idm']
        out_events[b,:len(ev),3] = (ev['it'] - ichunk * nt[ev['itree']]).astype(np.int32).view(np.uint32)

    return (out_events, out_nevents, ref_coarse_snr_max[ichunk, (ibatch * bpb):((ibatch + 1) * bpb)])


def _events_str(words):
    """The packed events of one beam, shape (K,4), as a multi-line string."""
    snr = np.ascontiguousarray(words[:,0]).view(np.float32)
    dit = np.ascontiguousarray(words[:,3]).view(np.int32)
    return ''.join(f'        [{i}] snr={snr[i]}, argmax_token={words[i,1]}, itree={words[i,2] >> 24}, idm={words[i,2] & 0xffffff},'
                   f' it - ichunk*nt={dit[i]}\n' for i in range(len(words)) if words[i,0])


def test_bowtie_grouper():
    """One random stream (see the module docstring)."""

    import cupy as cp

    rng = np.random.default_rng(np.random.randint(1 << 31))
    stream = _RandomStream(rng)
    stream.print()

    (plan, ref, nchunks) = (stream.plan, stream.ref, stream.nchunks)
    bpb = plan.beams_per_batch
    (ref_events, ref_coarse_snr_max) = ref.process_stream(stream.snr, stream.tok)

    # No metadata: the low-level calls don't convert events to physical units.
    gpu = GpuBowtieGrouper(plan, cp.cuda.runtime.getDevice())
    gpu.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost', -1))
    assert gpu.flush_nchunks == ref.flush_nchunks
    ring_checked = gpu._check_ring_depths()

    # The whole stream on the GPU, with one chunk of one batch as a slice. The axes are (chunk, beam,
    # DM, time) or (beam, chunk, DM, time), so the stride between beams varies.
    def to_gpu(x, t, chunk_major):
        x = x.reshape((x.shape[0], t.ndm, nchunks, t.nt)).transpose((2,0,1,3) if chunk_major else (0,2,1,3))
        return cp.asarray(np.ascontiguousarray(x))

    def gpu_slice(x, ichunk, ibatch, chunk_major):
        b = slice(ibatch * bpb, (ibatch + 1) * bpb)
        return x[ichunk, b] if chunk_major else x[b, ichunk]

    (snr_cm, tok_cm) = (bool(rng.integers(2)), bool(rng.integers(2)))
    snr = [to_gpu(x, t, snr_cm) for (x, t) in zip(stream.snr, ref.trees)]
    tok = [to_gpu(x, t, tok_cm) for (x, t) in zip(stream.tok, ref.trees)]
    zero_snr = [cp.zeros((bpb, t.ndm, t.nt), dtype=plan.dtype) for t in ref.trees]
    zero_tok = [cp.zeros((bpb, t.ndm, t.nt), dtype=cp.uint32) for t in ref.trees]

    # Batch 'ibatch' runs on CUDA stream (ibatch % nstreams), each with its own zeroed scratch, and there
    # is no synchronization between calls. The outputs are on the GPU, or in pinned host memory, which
    # the kernels write directly.
    nstreams = int(rng.integers(1, 3))
    host_outputs = bool(rng.integers(2))
    cuda_streams = [cp.cuda.Stream() for _ in range(nstreams)]
    scratch = [cp.zeros(gpu.zeroed_scratch_nelts, dtype=cp.uint64) for _ in range(nstreams)]
    cp.cuda.get_current_stream().synchronize()    # for the cupy arrays above

    outputs = {}
    for ichunk in range(nchunks + ref.flush_nchunks):
        for ibatch in range(gpu.nbatches):
            if ichunk < nchunks:
                batch_snr = [gpu_slice(x, ichunk, ibatch, snr_cm) for x in snr]
                batch_tok = [gpu_slice(x, ichunk, ibatch, tok_cm) for x in tok]
            else:
                (batch_snr, batch_tok) = (zero_snr, zero_tok)
            batch = FrbSnrMap.from_arrays(batch_snr, batch_tok, ichunk, ichunk, ibatch * bpb)
            istream = ibatch % nstreams
            outputs[ichunk,ibatch] = gpu._process_batch_raw(batch, scratch[istream], host_outputs, cuda_streams[istream].ptr)

    for s in cuda_streams:
        s.synchronize()

    for ((ichunk, ibatch), out) in outputs.items():
        got = [cp.asnumpy(x) for x in out]
        want = _expected_outputs(stream, ref_events, ref_coarse_snr_max, ichunk, ibatch)
        for b in range(bpb):
            if not all(np.array_equal(x[b], y[b]) for (x, y) in zip(got, want)):
                raise AssertionError(f'test_bowtie_grouper(): GPU and reference disagree in call (ichunk,ibatch)=({ichunk},{ibatch}),'
                                     f' beam {ibatch*bpb + b}\n'
                                     f'    GPU: {got[1][b]} events, coarse_snr_max={got[2][b]}\n{_events_str(got[0][b])}'
                                     f'    reference: {want[1][b]} events, coarse_snr_max={want[2][b]}\n{_events_str(want[0][b])}')

    # Each call leaves the zeroed scratch's first words at zero: 4 per beam (bg_nbeam_words in
    # GpuBowtieGrouper.cu). The other words don't have to be zero.
    for x in scratch:
        assert not x[:4*bpb].any(), 'test_bowtie_grouper(): the counters in the zeroed scratch are not zero after the calls'

    atomic_print(f"    outputs in {'pinned host memory' if host_outputs else 'GPU memory'}, {nstreams} CUDA stream(s):"
                 f" {len(ref_events)} events, GPU == reference{', ring depths == closed form' if ring_checked else ''}")
