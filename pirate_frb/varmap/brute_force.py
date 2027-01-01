"""Brute-force computation of the variance map A, for every DedispersionTree of a config.

The variance map A of a DedispersionTree is defined by ``u_alpha = sum_F A[alpha,F] v_F``,
where ``v_F`` is the input variance of frequency channel F and ``u_alpha`` is the variance of
peak-finding output element alpha. Writing the dedisperser's linear operator as
``L[alpha t, F t']``, notes/tex_sections/variance_map_brute_force.tex shows that

    A[alpha,F] = sum_{t'} L[alpha t, F t']^2 = sum_c sum_t (L e^{(F,t_c)})_alpha[t]^2

i.e. a COLUMN of A is obtained by applying L to a "one-hot" input array, squaring, and summing
over output time. The sum over c runs over the 2^gamma polyphase components of a
time-downsampled tree, and collapses to a single pass because everything upstream of the
downsampler is instantaneous in time (checked by test_sweep_phase_collapse).

This treats L as a black box -- it runs the shipped dedisperser, on the GPU or through the
CPU reference implementations -- so unlike the analytic route of detrender_free.py it needs
no per-stage analysis, and it shares no code with it. That makes it the ground truth for the
analytic map. It is also slow: one full dedispersion pass per input channel. It has two
consumers:

  - the unit tests (varmap/tests.py), through sweep_all_trees_dense(), at test scale;
  - 'pirate_frb varmap bf', which compares the analytic map with the sweep column by column
    as the columns arrive (_CpuSweep.columns() / _GpuSweep.columns()), so it never holds a
    matrix and runs at any scale.
"""

import time

import numpy as np

from ..utils import atomic_print


def sweep_all_trees_dense(config, *, device='cpu', guard_chunk=True, progress=False):
    """Sweep every input channel, and return every tree's dense matrix.

    The return value is a length-ntrees list of ``(nalpha, nfreq)`` float64 arrays, indexed
    by itree, with rows in the FINE index order of the VarianceMap module docstring. TEST
    SCALE only: at CHORD the base tree's matrix is 1.2 TiB.

    A CUDA device must already be selected (``ksgpu.set_cuda_device()``), even for
    ``device='cpu'``: DedispersionPlan allocates through cudaHostAlloc.

    Parameters
    ----------
    config : DedispersionConfig
        Must satisfy ``beams_per_gpu == beams_per_batch``; see _SweepGeometry. On the GPU the
        beam axis carries ``beams_per_batch`` passes at once. The GPU sweep also needs a
        float32 config, a pure-GPU ring buffer, and stage-2 dd_rank >= 3 in every tree; see
        _GpuPipeline. The CPU sweep needs ``beams_per_batch == 1``.
    device : {'gpu', 'cpu'}
    guard_chunk : bool
        Run one extra all-zero chunk per pass and require its peak-finding output to be
        identically zero. This is the only check that the impulse response was fully emitted;
        an undersized sweep silently UNDERESTIMATES A. It also establishes that one pass does
        not leak into the next, since passes run as one continuous stream.
    """

    geom = _SweepGeometry(config)
    if device == 'cpu':
        sweep = _CpuSweep(geom)
    elif device == 'gpu':
        sweep = _GpuSweep(geom)
    else:
        raise RuntimeError(f"sweep_all_trees_dense: device={device!r}, expected 'cpu' or 'gpu'")

    out = [np.zeros((geom.tree_nalpha[i], geom.nfreq)) for i in range(geom.ntrees)]
    for (ifreq, cols) in sweep.columns(guard_chunk=guard_chunk, progress=progress):
        for itree in range(geom.ntrees):
            out[itree][:, ifreq] = cols[itree]
    return out


####################################   sweep geometry   ####################################


class _SweepGeometry:
    """The part of a sweep that does not depend on the device.

    Covers what the config must satisfy, the per-tree geometry, and how long one pass has to
    be.

    Held by both _CpuSweep and _GpuSweep. Split out because the two sweeps disagree about
    almost everything else, and because the config rejections all belong in one place.
    """

    def __init__(self, config):
        """Builds the DedispersionPlan, checks it, and computes the sweep geometry."""

        from ..pirate_pybind11 import DedispersionPlan

        self.config = config
        self.plan = plan = DedispersionPlan(config)
        self.nfreq = int(plan.nfreq)
        self.nt_in = int(plan.nt_in)
        self.ntrees = int(plan.ntrees)

        # The beam axis is a pure spectator, and a GPU sweep uses it to run several passes at
        # once, so B > 1 is allowed. What is not allowed is more than one BATCH, since that
        # would interleave passes across launches.
        self.nbeams = int(plan.beams_per_batch)
        if int(plan.beams_per_gpu) != self.nbeams:
            raise RuntimeError(f'_SweepGeometry: the config is not usable by this tool:'
                               f' beams_per_gpu = {int(plan.beams_per_gpu)} !='
                               f' beams_per_batch = {self.nbeams}; set both in the'
                               ' DedispersionConfig before building the plan')

        # Per-tree geometry. 'gamma' is the input time-downsampling exponent of the tree, and
        # 'ddspread' is Delta_dd from notes/tex_sections/variance_map_brute_force.tex: the largest full-band delay
        # searched by the tree, in downsampled samples. (Per-subband lags do not add to this
        # -- the output time index is the arrival time extrapolated to the bottom of the
        # tree's own band, i.e. to its lowest radio frequency, which is its highest tree-freq
        # index.)
        self.tree_gamma = []
        self.tree_r = []
        self.tree_R = []
        self.tree_M = []
        self.tree_N = []
        self.tree_P = []
        self.tree_D = []        # 2^(r-R), the number of coarse DM rows of the subband array
        self.tree_nalpha = []
        self.tree_nt_ds = []    # peak-finding input samples per chunk (= nt_in / 2^gamma)
        self.tree_ntime = []    # input samples needed per pass, for this tree alone
        self.tree_nlo = []      # first input channel this tree can reach (see _SweepBase)

        gamma_max = max(int(t.primary_tree_index) for t in plan.trees)

        for itree in range(self.ntrees):
            t = plan.trees[itree]
            fs = t.frequency_subbands
            r, R = int(t.tree_rank), int(fs.pf_rank)
            gamma = int(t.primary_tree_index)

            # Note there is deliberately NO constraint on the peak-finder's Dcore. Both
            # sweeps end in a PfSquare, which evaluates h_p at every time sample by
            # construction, so nothing downstream of the dedisperser sees the peak-finder's
            # Dcore sublattice at all -- and a sweep never builds a peak-finding kernel, so
            # it never chooses a Dcore in the first place.
            #
            # Nor on the peak-finder's K (its extra-DM bits, dm_downsampling / 2^R). The
            # subband array has 2^(r-R) coarse DM rows whatever K is; K only says how many of
            # them the PEAK-FINDER max-reduces into one output row, and neither sweep runs a
            # peak-finder.

            wmax = int(t.primary_tree.max_width)
            ddspread = 1 << (int(config.toplevel_tree_rank) - int(t.early_trigger_level))

            self.tree_gamma.append(gamma)
            self.tree_r.append(r)
            self.tree_R.append(R)
            self.tree_M.append(int(fs.M))
            self.tree_N.append(int(fs.N))
            self.tree_P.append(int(t.nprofiles))
            self.tree_D.append(1 << (r - R))
            self.tree_nalpha.append(self.tree_D[-1] * int(fs.M) * int(t.nprofiles))
            self.tree_nt_ds.append(int(t.nt_ds))
            # Eq. (bf_ntime) of notes/tex_sections/variance_map_brute_force.tex, generalized to a stream shared by all
            # trees: the one-hot sits at t0 = c with 0 <= c < 2^gamma_max (the polyphase
            # offset that _CpuSweep.run_pass() accepts), and this tree spreads the response
            # over (Delta_dd + 2*Wmax) downsampled samples, i.e. 2^gamma times as many input
            # samples.
            self.tree_ntime.append((1 << gamma_max) + (1 << gamma) * (ddspread + 2*wmax))

            # Channels entirely below the tree's lowest searched frequency, whose columns must
            # vanish identically.
            self.tree_nlo.append(int(np.floor(config.frequency_to_index(
                float(t.trigger_frequency)))))

        self.gamma_max = gamma_max

        # Weight applied to a single pass, per tree. A tree downsampled by 2^gamma sums 2^gamma
        # polyphase components, which all give the same answer (test_sweep_phase_collapse),
        # so one pass stands for all of them.
        self.tree_phase_weight = [float(1 << g) for g in self.tree_gamma]

        # One pass occupies 'ntime' input samples, rounded up to 'ndata_chunks' whole chunks.
        # A guard chunk is appended to that.
        self.ntime = max(self.tree_ntime)
        self.ndata_chunks = (self.ntime + self.nt_in - 1) // self.nt_in

    def resolve_channels(self, channels):
        """The input channels to sweep, validated, as a list."""

        if channels is None:
            return list(range(self.nfreq))

        ch = [int(c) for c in channels]
        if len(ch) == 0:
            raise RuntimeError('_SweepGeometry: an empty channel selection')
        if (min(ch) < 0) or (max(ch) >= self.nfreq):
            raise RuntimeError(f'_SweepGeometry: channel selection out of range [0,'
                               f' {self.nfreq})')
        if len(set(ch)) != len(ch):
            raise RuntimeError('_SweepGeometry: duplicate channels in the selection')
        return ch

    def write_one_hot(self, input_array, ifreq, t_abs, jchunk):
        """Write a unit one-hot at (channel ifreq, absolute input time t_abs) into chunk jchunk.

        Writes nothing if t_abs is not in chunk 'jchunk'. 'input_array' must already be
        zeroed.
        """

        t = t_abs - jchunk * self.nt_in
        if 0 <= t < self.nt_in:
            input_array[0, ifreq, t] = 1.0


####################################   the two sweeps   ####################################


class _SweepBase:
    """What _CpuSweep and _GpuSweep share: the progress reporting, timing and column checks.

    Both expose one generator, columns(), which yields ``(ifreq, cols)`` once per input
    channel, with ``cols[itree]`` the length-nalpha column of A for that tree. That is the
    whole interface sweep_all_trees_dense() and 'varmap bf' see.
    """

    def __init__(self, geom):
        self.geom = geom
        self.seconds = 0.0     # time spent producing columns; the caller's time is not
        self.npasses = 0

    def _progress(self, ipass, total, t0):
        el = time.time() - t0
        eta = el * (total - ipass) / max(ipass, 1)
        atomic_print(f'  {type(self).__name__}: pass {ipass}/{total}  {el:.0f} s'
                     f' (eta {eta:.0f} s)')

    def _check_columns(self, ifreq, cols):
        """The structural checks on one channel's columns, which every consumer relies on.

        A >= 0 and finite is a theorem (A is a sum of squares), and the columns of channels
        a tree cannot reach must vanish identically.
        """

        g = self.geom
        for (itree, col) in enumerate(cols):
            cmin, cmax = float(col.min()), float(col.max())

            # NaN fails both comparisons, so this catches non-finite entries too.
            if not (cmin >= 0.0) or not np.isfinite(cmax):
                raise RuntimeError(
                    f'{type(self).__name__}: tree {itree}, input channel {ifreq}: the column'
                    f' of A has min {cmin:.4g} and max {cmax:.4g}. A is a sum of squares, so'
                    ' it must be finite and nonnegative; this should be impossible.')
            if (ifreq < g.tree_nlo[itree]) and (cmax != 0.0):
                raise RuntimeError(
                    f'{type(self).__name__}: tree {itree} does not search down to input'
                    f' channel {ifreq} (its lowest is {g.tree_nlo[itree]}), but that column'
                    f' is not identically zero (max {cmax:.4g})')


class _CpuChain:
    """A ReferenceDedisperser plus its per-tree ReferencePfSquare kernels: the CPU sweep's tail.

    The kernels read the dedisperser's subband arrays, which makes this the CPU counterpart of
    _GpuSweep's

        GpuSbDedispersionKernel -> sb_out -> GpuPfSquare

    tail. Both objects carry persistent state that has to line up with the same chunk stream,
    so they are constructed and driven together, through dedisperse().

    Peak-finding weights are set to 1. That does not affect anything here -- the subband
    arrays are upstream of the weights -- but it keeps coarse_snr meaningful for a caller that
    also wants to look at it.
    """

    def __init__(self, geom):
        from ..pirate_pybind11 import ReferenceDedisperser
        from ..kernels import ReferencePfSquare

        self.geom = g = geom
        self.rdd = ReferenceDedisperser(g.plan, 1)
        assert int(self.rdd.nbatches) == 1, int(self.rdd.nbatches)

        for w in self.rdd.wt_arrays:
            w[...] = 1.0

        # Every axis except time is a spectator to a PfSquare, so the subband array's
        # (Dpf, M) pair is simply flattened into its 'ndm' row count -- exactly as _GpuSweep
        # does with sb_out.
        self.pf_squares = [
            ReferencePfSquare(int(g.plan.trees[i].primary_tree.max_width), 1, 1,
                              g.tree_D[i] * g.tree_M[i], g.tree_nt_ds[i], nt_out=1)
            for i in range(g.ntrees)]

    @property
    def input_array(self):
        """The dedisperser's input buffer. Fill it before each dedisperse()."""
        return self.rdd.input_array

    def dedisperse(self, ichunk):
        """Run one chunk, and return that chunk's ``sum_t y^2`` per tree.

        The return value is a list of ``(2^(r-R), M, P)`` float64 arrays.

        Chunks must be supplied in order: both the dedisperser and the PfSquare kernels carry
        state across chunk boundaries.
        """

        g = self.geom
        self.rdd.dedisperse(ichunk, 0)
        out = []

        for itree in range(g.ntrees):
            D, M, P = g.tree_D[itree], g.tree_M[itree], g.tree_P[itree]
            acc = np.zeros((1, D*M, 1, P))
            sb = np.asarray(self.rdd.out_sb[itree])
            self.pf_squares[itree].apply(acc, sb.reshape(1, D*M, g.tree_nt_ds[itree]), 0)
            out.append(acc[0].reshape(D, M, P))

        return out


class _CpuSweep(_SweepBase):
    """The sweep on the CPU, through a _CpuChain. The pipeline is

        one-hots -> ReferenceDedisperser -> out_sb -> ReferencePfSquare
                 -> float64 accumulator, one per tree

    i.e. the same shape as _GpuSweep's, which is what makes test_sweep_gpu_vs_cpu a test of
    the GPU driver rather than of a convention that reconciles two different quantities.

    Needs ``beams_per_batch == 1``: the beam axis buys nothing here, and the reference
    dedisperser is slow enough that it is a correctness reference rather than a production
    path.
    """

    def __init__(self, geom):
        super().__init__(geom)
        if geom.nbeams != 1:
            raise RuntimeError(f'_CpuSweep: needs beams_per_batch == 1 (got {geom.nbeams});'
                               ' the beam axis buys nothing on the CPU')

    def make_chain(self):
        """A _CpuChain on this sweep's geometry."""
        return _CpuChain(self.geom)

    def run_pass(self, chain, ifreq, iphase, ipass, guard_chunk=True):
        """Apply L to the one-hot e^(F,t_c) at t_c = iphase, and return ``[sum_t y^2]`` per tree.

        The return value is a list of ``(2^(r-R), M, P)`` float64 arrays, with no phase
        weighting. 'iphase' is in [0, 2^gamma_max): columns() always uses phase 0, and
        test_sweep_phase_collapse() checks that every phase gives the same answer.

        Passes are laid end to end in one continuous stream (pass 'ipass' occupies chunks
        ``[ipass*nchunks, (ipass+1)*nchunks)`` of 'chain'), so no persistent state is ever
        reset: the guard chunk is what proves that one pass's response has died out before the
        next one's one-hot arrives.
        """

        g = self.geom
        assert 0 <= iphase < (1 << g.gamma_max), (iphase, g.gamma_max)
        nchunks = g.ndata_chunks + (1 if guard_chunk else 0)
        acc = [np.zeros((g.tree_D[i], g.tree_M[i], g.tree_P[i])) for i in range(g.ntrees)]

        for j in range(nchunks):
            chain.input_array[...] = 0.0
            g.write_one_hot(chain.input_array, ifreq, iphase, j)
            sumsq = chain.dedisperse(ipass * nchunks + j)

            for itree in range(g.ntrees):
                ov = sumsq[itree]
                if j < g.ndata_chunks:
                    acc[itree] += ov
                elif np.any(ov != 0.0):
                    raise RuntimeError(
                        f'_CpuSweep: guard chunk of pass (ifreq={ifreq}, iphase={iphase}) is'
                        f' nonzero for tree {itree} (max {float(np.abs(ov).max()):.4g}): the'
                        f' impulse response was truncated, i.e. ntime={g.ntime} is too small')

        return acc

    def columns(self, *, channels=None, guard_chunk=True, progress=False):
        g = self.geom
        chans = g.resolve_channels(channels)
        self.npasses = len(chans)
        chain = self.make_chain()
        report_every = max(1, self.npasses // 20)

        if progress:
            atomic_print(f'_CpuSweep: {self.npasses} passes x'
                         f' {g.ndata_chunks + (1 if guard_chunk else 0)} chunks'
                         f' (nchan={len(chans)}, ntime={g.ntime}, nt_in={g.nt_in})')

        t_wall = time.time()
        for (ipass, ifreq) in enumerate(chans):
            t0 = time.time()
            acc = self.run_pass(chain, ifreq, 0, ipass, guard_chunk=guard_chunk)
            cols = [g.tree_phase_weight[i] * acc[i].reshape(-1) for i in range(g.ntrees)]
            self._check_columns(ifreq, cols)
            self.seconds += time.time() - t0
            yield ifreq, cols

            if progress and ((ipass + 1) % report_every == 0):
                self._progress(ipass + 1, self.npasses, t_wall)


class _GpuPipeline:
    """The GPU dedispersion + PfSquare pipeline.

    Shared by the brute-force sweep (_GpuSweep), the Monte-Carlo check (varmap/mc.py), and
    the test of CHIME's transfer matrix (chimefrb/test_chime_transfer_matrix.py). The pipeline is

        stream_in -> GpuTreeGriddingKernel -> stage1_buf
                  -> [GpuLaggedDownsamplingKernel -> stage1_buf.bufs[1:]]
                  -> GpuDedispersionKernel (stage 1, one per primary tree) -> MegaRingbuf
                  -> GpuSbDedispersionKernel (stage 2 + subbands)
                  -> sb_out -> GpuPfSquare -> float64 accumulator, one per tree

    one cupy stream, kernels launched synchronously from python, no GpuDedisperser, no worker
    thread, no CudaEventRingbuf. The lagged-downsampling step runs only when
    num_primary_trees > 1; at 1 there is nothing to downsample and 'lds_kernel' is None.

    THIS CLASS KNOWS NOTHING ABOUT ITS CALLER. It owns the kernels and the buffers; the caller
    fills stream_in, calls run_chunk() once per chunk IN ORDER, and reads or zeroes 'acc'
    itself. What distinguishes the callers is exactly that: the sweep puts one-hots in and
    accumulates over an interval, the MC puts Gaussian noise in and zeroes 'acc' every chunk.

    Three requirements beyond _SweepGeometry's: a float32 config (GpuSbDedispersionKernel is
    float32-only), a pure-GPU ring buffer, and a compiled sbdd kernel for every tree's
    (dd_rank, subband_counts) pair. The constructor builds all of them, so a missing one
    throws here rather than mid-run.
    """

    def __init__(self, geom):
        from ..kernels import (GpuDedispersionKernel, GpuLaggedDownsamplingKernel, GpuPfSquare,
                               GpuSbDedispersionKernel, GpuTreeGriddingKernel)

        self.geom = geom
        plan = geom.plan
        errs = []

        if np.dtype(plan.dtype) != np.float32:
            errs.append(f'config dtype is {np.dtype(plan.dtype)}, expected float32'
                        ' (GpuSbDedispersionKernel is float32-only)')

        rb = plan.mega_ringbuf
        if int(rb.host_global_nseg) != 0:
            errs.append(f'the MegaRingbuf has {int(rb.host_global_nseg)} host segments, so the'
                        " sweep would need host<->gpu ring-buffer copies. Raise 'max_gpu_clag'"
                        ' in the config (the default, 10000, keeps the ring buffer pure-GPU).')

        for itree in range(geom.ntrees):
            dd_rank = int(plan.stage2_dd_kernel_params[itree].dd_rank)
            if dd_rank < 3:
                errs.append(f'tree {itree} has stage-2 dd_rank = {dd_rank}, and'
                            ' GpuSbDedispersionKernel needs >= 3. A tree\'s dd_rank is'
                            ' ceil((toplevel_tree_rank - early_trigger_level)/2), so either'
                            ' raise toplevel_tree_rank or use fewer early triggers.')

        if errs:
            raise RuntimeError('_GpuPipeline: the config is not usable by this tool:\n  - '
                               + '\n  - '.join(errs))

        self.npri = int(plan.num_primary_trees)
        self.tg_kernel = GpuTreeGriddingKernel(plan.tree_gridding_kernel_params)

        # One stage-1 dedispersion per primary tree, all writing into the same MegaRingbuf,
        # plus the kernel that produces the downsampled trees' inputs. Note plan.lds_params is
        # valid (and filled) even at npri == 1 -- but its output sequence has length npri-1,
        # so there is nothing for it to do there.
        self.dd1_kernels = [GpuDedispersionKernel(plan.stage1_dd_kernel_params[ipri])
                            for ipri in range(self.npri)]
        self.lds_kernel = (GpuLaggedDownsamplingKernel(plan.lds_params)
                           if (self.npri > 1) else None)

        # nelts_per_segment is a property of the plan's ring buffer, shared by every stage-1
        # kernel; reading it from primary tree 0 alone would bake in the single-tree case.
        self.rb_nelts = int(rb.gpu_global_nseg) * int(plan.nelts_per_segment)

        # Tree channels, which is NOT the input channel count: gridding rebins nfreq input
        # channels into nchan = 2^toplevel_tree_rank tree channels.
        self.nchan = int(plan.tree_gridding_kernel_params.nchan)

        self.sb_kernels, self.pf_kernels = [], []
        for itree in range(geom.ntrees):
            p2 = plan.stage2_dd_kernel_params[itree]
            self.sb_kernels.append(
                GpuSbDedispersionKernel(p2, plan.trees[itree].frequency_subbands))
            # Every axis except time is a spectator to GpuPfSquare, so sb_out's (Dpf, M) pair
            # is simply flattened into its 'ndm' row count.
            self.pf_kernels.append(GpuPfSquare(int(plan.trees[itree].primary_tree.max_width),
                                               geom.nbeams, geom.nbeams,
                                               geom.tree_D[itree] * geom.tree_M[itree],
                                               geom.tree_nt_ds[itree], nt_out=1))

        self.is_allocated = False


    def allocate(self, allocator=None):
        """Allocate the kernels' persistent state and this class's GPU buffers.

        'allocator' is a BumpAllocator with af_gpu set, or None to make a dummy-mode one (each
        allocation independent), which is what a standalone sweep wants.
        """

        import cupy as cp
        from ..core import BumpAllocator
        from ..kernels import DedispersionBuffer

        if allocator is None:
            allocator = BumpAllocator('af_gpu | af_zero', -1)

        kernels = [self.tg_kernel] + self.dd1_kernels + self.sb_kernels + self.pf_kernels
        if self.lds_kernel is not None:
            kernels.append(self.lds_kernel)
        for k in kernels:
            k.allocate(allocator)

        g, B, nt_in = self.geom, self.geom.nbeams, self.geom.nt_in
        self.stream_in = cp.zeros((B, g.nfreq, nt_in), dtype=np.float32)

        # The stage-1 inputs live in ONE DedispersionBuffer rather than in per-tree cupy
        # arrays: GpuLaggedDownsamplingKernel reads bufs[0] and writes bufs[1:] with a single
        # beam stride, so they must be sub-arrays of one allocation. bufs[0] is also the
        # gridding kernel's output, so nothing else needs a 'tree_in'.
        self.stage1_buf = DedispersionBuffer(g.plan.stage1_dd_buf_params)
        self.stage1_buf.allocate(allocator)

        # Per primary tree, the (B, 2^amb_rank, 2^dd_rank, ntime) view of bufs[ipri] that the
        # stage-1 kernel wants. Reshaping the INNER TWO axes only -- the beam axis is
        # non-contiguous and must not be touched.
        self.tree_in = []
        for ipri in range(self.npri):
            p1 = g.plan.stage1_dd_kernel_params[ipri]
            b = cp.asarray(self.stage1_buf.bufs[ipri])
            assert (1 << int(p1.amb_rank + p1.dd_rank)) == b.shape[1], (ipri, b.shape)
            assert int(p1.ntime) == b.shape[2], (ipri, b.shape, int(p1.ntime))
            self.tree_in.append(b.reshape(B, 1 << int(p1.amb_rank), 1 << int(p1.dd_rank),
                                          b.shape[2]))

        assert self.tree_in[0].shape[1] * self.tree_in[0].shape[2] == self.nchan
        self.ringbuf = cp.zeros(self.rb_nelts, dtype=np.float32)

        self.sb_out, self.acc = [], []
        for itree in range(g.ntrees):
            self.sb_out.append(cp.zeros((B, g.tree_D[itree], g.tree_M[itree],
                                         g.tree_nt_ds[itree]), dtype=np.float32))
            self.acc.append(cp.zeros((B, g.tree_D[itree]*g.tree_M[itree], g.tree_P[itree]),
                                     dtype=np.float64))

        self.allocator = allocator
        self.is_allocated = True


    def run_chunk(self, ichunk):
        """Walk the pipeline for one chunk, from the gridding kernel to the per-tree accumulators.

        The CALLER has already filled self.stream_in.

        'ichunk' is the index in one continuous stream. Every kernel with inter-chunk state
        (the lagged downsampler, the stage-1 kernels via the MegaRingbuf, and GpuPfSquare via
        its persistent_state) is keyed on it, so chunks must be run in order and none may be
        skipped.
        """

        import cupy as cp

        g, B = self.geom, self.geom.nbeams
        sptr = cp.cuda.get_current_stream().ptr

        # The gridding kernel's output is (B, nchan, ntime), which reshapes to the
        # (B, 2^amb_rank, 2^dd_rank, ntime) that stage-1 dedispersion wants. Note nchan is the
        # TREE channel count, which need not equal the input channel count nfreq.
        self.tg_kernel.launch(self.tree_in[0].reshape(B, self.nchan, g.nt_in), self.stream_in,
                              sptr)

        # Fill the downsampled trees' inputs from primary tree 0's, in place.
        if self.lds_kernel is not None:
            self.lds_kernel.launch(self.stage1_buf, ichunk, 0, sptr)

        for ipri in range(self.npri):
            self.dd1_kernels[ipri].launch(self.tree_in[ipri], self.ringbuf, ichunk, 0, sptr)

        for itree in range(g.ntrees):
            self.sb_kernels[itree].launch(self.sb_out[itree], self.ringbuf, ichunk, 0, sptr)
            nrows = g.tree_D[itree] * g.tree_M[itree]
            self.pf_kernels[itree].launch(
                self.acc[itree].reshape(B, nrows, 1, g.tree_P[itree]),       # nt_out=1
                self.sb_out[itree].reshape(B, nrows, g.tree_nt_ds[itree]),
                0, sptr)


class _GpuSweep(_SweepBase):
    """The brute-force sweep on the GPU, built on a _GpuPipeline.

    Pushes one-hots through the pipeline one launch group at a time, and reads the per-tree
    accumulators once per interval.

    Everything about the pipeline itself -- the kernels, the buffers, the config checks, the
    per-chunk launches -- lives in _GpuPipeline, which the Monte-Carlo check
    (varmap/mc.py) shares. What is here is sweep-specific: the one-hot input, the
    pass/launch-group bookkeeping, and the interval accumulation.
    """

    def __init__(self, geom):
        super().__init__(geom)
        self.pipe = _GpuPipeline(geom)

    def allocate(self, allocator=None):
        """Allocate the pipeline's kernels and buffers; see _GpuPipeline.allocate()."""
        self.pipe.allocate(allocator)

    def columns(self, *, channels=None, guard_chunk=True, progress=False):
        """Yield ``(ifreq, cols)`` once per channel (see _SweepBase), nbeams channels per launch.

        Passes are laid end to end in a single continuous stream: pass k occupies input
        samples ``[k*nchunks*nt_in, (k+1)*nchunks*nt_in)``, which is long enough that pass k's
        response has died out before pass k+1's one-hot arrives. No kernel's persistent state,
        and no part of the ring buffer, is ever reset -- only the small GpuPfSquare
        accumulator, at each interval boundary.
        """

        import cupy as cp

        if not self.pipe.is_allocated:
            self.pipe.allocate()

        g = self.geom
        chans = g.resolve_channels(channels)
        nchunks = g.ndata_chunks + (1 if guard_chunk else 0)

        # Channels in launch-sized groups of nbeams. The last group may be short; its unused
        # beams are simply left with zero input, which costs a little work and produces zeros
        # rather than needing any special case.
        groups = [chans[i : i+g.nbeams] for i in range(0, len(chans), g.nbeams)]
        self.npasses = len(chans)

        if progress:
            atomic_print(f'_GpuSweep: {len(chans)} passes in {len(groups)} launches x'
                         f' {nchunks} chunks (nchan={len(chans)}, nbeams={g.nbeams},'
                         f' ntime={g.ntime}, nt_in={g.nt_in})')

        report_every = max(1, len(groups) // 20)
        stream = cp.cuda.get_current_stream()
        t_wall = time.time()

        for (igroup, group) in enumerate(groups):
            t0 = time.time()
            for itree in range(g.ntrees):
                self.pipe.acc[itree].fill(0.0)

            for j in range(nchunks):
                # Only chunk 0 of an interval carries anything: L is linear, so the all-zero
                # chunks that follow are the rest of the response.
                self.pipe.stream_in.fill(0.0)
                if j == 0:
                    for (b, ifreq) in enumerate(group):
                        self.pipe.stream_in[b, ifreq, 0] = 1.0
                self.pipe.run_chunk(igroup*nchunks + j)

            stream.synchronize()

            # (B, Dpf*M, P) -> (B, Dpf, M, P); beam b carried channel group[b].
            a = [cp.asnumpy(self.pipe.acc[i]).reshape(g.nbeams, g.tree_D[i], g.tree_M[i],
                                                      g.tree_P[i])
                 for i in range(g.ntrees)]
            self.seconds += time.time() - t0

            for (b, ifreq) in enumerate(group):
                cols = [g.tree_phase_weight[i] * a[i][b].reshape(-1) for i in range(g.ntrees)]
                self._check_columns(ifreq, cols)
                yield ifreq, cols

            if progress and ((igroup+1) % report_every == 0):
                self._progress((igroup+1) * g.nbeams, len(chans), t_wall)
