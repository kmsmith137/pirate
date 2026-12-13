"""ChimeDedisperser: one beam of CHIME data through pirate's dedispersion kernels, with the
peak-finding weights set by the caller and the sum of squares that bonsai's running variance
estimator needs. Also expand_pf_weights(), which puts peak-finding weights into the GPU layout,
and static_weights(), which computes weights from each channel's noise variance.

The tests are test_chime_dedisperser.py, which compares the class with the float32
GpuDedisperser and with ReferenceDedisperser, and test_chime_static_weights.py, which runs
noise through it with static_weights() and checks normalized_mean_square().
"""

import numpy as np


def expand_pf_weights(layout, wt, out=None):
    """Expand logical peak-finding weights into the GPU layout that a peak-finding kernel reads.

    This is what ``GpuPfWeightLayout.to_gpu()`` does, but done by cupy on the current stream,
    with no host loop and no synchronization: the copy is queued behind whatever the stream is
    already doing. That is what makes it safe to change the weights of a dedisperser while
    earlier chunks are still running on the same stream.

    Parameters
    ----------
    layout : GpuPfWeightLayout
        From ``GpuPeakFindingKernel.pf_weight_layout``.
    wt : cupy.ndarray or numpy.ndarray
        float32, logical shape ``(nbeams, ndm_wt, nt_wt, P, N)``, with ``(P, N)`` the
        layout's. A numpy array is copied to the GPU first, on the current stream.
    out : cupy.ndarray, optional
        Where to write: shape ``layout.get_shape(nbeams, ndm_wt, nt_wt)``, the layout's dtype,
        and the strides of ``layout.get_strides()`` (which are padded, so 'out' is not
        contiguous). The array returned by a previous call is one. Every element is
        overwritten. If None, a new zero-padded array is allocated.

    Returns
    -------
    cupy.ndarray
        'out', or the new array. Profiles past P-1, if the layout has any, repeat profile
        P-1, and float32 is rounded to the layout's dtype, as in ``to_gpu()``.
    """

    import cupy as cp

    wt = cp.asarray(wt)
    if wt.dtype != np.float32:
        raise ValueError(f'expand_pf_weights: expected float32 weights, got {wt.dtype}')
    if (wt.ndim != 5) or (wt.shape[3:] != (layout.P, layout.N)):
        raise ValueError(f'expand_pf_weights: expected weights of shape (nbeams, ndm_wt, nt_wt,'
                         f' P={layout.P}, N={layout.N}), got {wt.shape}')

    (B, D, T, P, N) = wt.shape
    shape = tuple(layout.get_shape(B, D, T))        # raises unless Tinner divides nt_wt
    (Touter, Pouter, Tinner, Pinner) = (shape[2], shape[3], shape[5], shape[6])
    dtype = np.dtype(layout.dtype)
    strides = tuple(s * dtype.itemsize for s in layout.get_strides(B, D, T))

    if out is None:
        # strides[0] is one beam's footprint, padding included.
        nbytes = B * strides[0]
        mem = cp.zeros(nbytes // dtype.itemsize, dtype=dtype)
        out = cp.ndarray(shape, dtype=dtype, memptr=mem.data, strides=strides)
    elif (out.shape != shape) or (out.dtype != dtype) or (out.strides != strides):
        raise ValueError(f'expand_pf_weights: expected out.shape={shape}, out.dtype={dtype},'
                         f' out.strides={strides} (bytes), got {out.shape}, {out.dtype},'
                         f' {out.strides}')

    # out[b, d, to, po, n, ti, pi] = wt[b, d, to*Tinner + ti, min(po*Pinner + pi, P-1), n].
    # The profile axis is padded first, then both axes are split and moved into place. The
    # assignment converts to the layout's dtype.
    pidx = cp.minimum(cp.arange(Pouter * Pinner), P-1)
    w = wt[:, :, :, pidx, :]                                    # (B, D, T, Pouter*Pinner, N)
    w = w.reshape(B, D, Touter, Tinner, Pouter, Pinner, N)
    out[...] = w.transpose(0, 1, 2, 4, 6, 3, 5)                 # (B, D, Touter, Pouter, N, Tinner, Pinner)
    return out


def static_weights(config, sigma2):
    """Peak-finding weights for :class:`ChimeDedisperser`, from each channel's noise variance,
    so that the peak-finder's output is a signal-to-noise ratio.

    For each weight element (a cell of ``wt_dm_downsampling`` consecutive DMs, 64 at CHIME's
    size, with one profile and one subband), the weight is ``1/sqrt(var)``, where ``var`` is the
    largest variance of the peak-finder output over the cell's DMs when the input is
    independent noise with variance ``sigma2[f]`` in channel f; and 0 where ``var`` is 0. The
    variances are exact for a dedisperser with no detrender in front
    (:func:`compute_detrender_free_varcoarse`). This is the rule of
    ``GpuDedisperser.fill_analytic_weights()``, in ChimeDedisperser's layout. Taking the largest
    variance in a cell makes the variance of every SNR at most 1, never more.

    ``sigma2`` is in ChimeDedisperser's input order, HIGHEST frequency first, as in CHIME's data
    and the mask filler's output, whereas pirate's variance code takes the lowest first. The
    reversal is done here.

    Parameters
    ----------
    config : DedispersionConfig
        The config of the ChimeDedisperser. Only its geometry is used.
    sigma2 : array_like
        Shape ``(nfreq,)``: the noise variance of each input channel, highest frequency first.
        Finite and >= 0.

    Returns
    -------
    list of numpy.ndarray
        One per tree, float32, shape ``(1, ndm_wt, nt_wt, P, N)`` (``ChimeDedisperser.wt_shapes``),
        the same at every ``nt_wt``: the argument of :meth:`ChimeDedisperser.set_weights`.
    """

    from ..fast_varmap import compute_detrender_free_varcoarse
    from ..varmap.VarianceMap import make_plan

    plan = make_plan(config)     # the minimal plan: no ring buffer, no kernels, no GPU
    nfreq = int(config.get_total_nfreq())
    v = np.asarray(sigma2, dtype=np.float64)
    if v.shape != (nfreq,):
        raise ValueError(f'static_weights(): expected sigma2 of shape ({nfreq},), got {v.shape}')
    if not np.all(np.isfinite(v) & (v >= 0)):
        raise ValueError('static_weights(): sigma2 has values that are negative, inf or nan')

    var = compute_detrender_free_varcoarse(plan, np.ascontiguousarray(v[::-1]))

    ret = []
    for (itree, tree) in enumerate(plan.trees):
        vc = np.asarray(var[itree], dtype=np.float64)                  # (ndm_wt, N, P)
        w = np.zeros(vc.shape)
        np.divide(1.0, np.sqrt(vc), out=w, where=(vc > 0))
        w = w.transpose(0, 2, 1)                                        # (ndm_wt, P, N)
        (ndm_wt, P, N) = w.shape
        shape = (1, ndm_wt, int(tree.nt_wt), P, N)
        ret.append(np.ascontiguousarray(np.broadcast_to(w[None, :, None, :, :], shape), dtype=np.float32))
    return ret


class ChimeDedisperser:
    """One beam of CHIME data through pirate's dedispersion kernels, with peak-finding weights
    set by the caller.

    This is the dedisperser of the chimefrb port, which emulates the old CHIME pipeline with
    pirate's kernels. Per tree, it produces the peak-finder's output (``out_max``,
    ``out_argmax``), and the sum of squares that bonsai's running variance estimator needs
    (``acc``, the input of :meth:`ChimeTransferMatrix.binned_mean_square`). Usage::

        cd = ChimeDedisperser(config)       # e.g. configs/chimefrb/dedisperser_nosb.yml
        cd.allocate()
        for itree in range(cd.ntrees):
            cd.set_weights(itree, wt)       # wt: float32, shape cd.wt_shapes[itree]
        for x in chunks:                    # x: (1, nfreq, nt_in) float32 cupy, highest frequency first
            cd.process_chunk(x)
            ... read cd.out_max[itree], cd.out_argmax[itree], cd.acc[itree], cd.sb_out[itree]

    The chain is varmap's ``_GpuPipeline`` (``pirate_frb/varmap/brute_force.py``) with
    peak-finding added::

        x -> GpuTreeGriddingKernel -> stage-1 GpuDedispersionKernel, per primary tree
             [+ GpuLaggedDownsamplingKernel] -> ring buffer
          -> GpuSbDedispersionKernel, per tree -> sb_out -> GpuPeakFindingKernel -> out_max, out_argmax
                                                        -> GpuPfSquare -> acc

    The production dedisperser, ``GpuDedisperser``, does the second half in one kernel,
    ``CoalescedDdKernel2``, which never writes ``sb_out``. This chain is slower, but its
    ``sb_out`` is what ``acc`` is computed from. ``GpuDedisperser`` on the same config computes
    the same ``out_max``, up to float32 rounding, which is one way this class is tested.

    The config must be float32 (``GpuSbDedispersionKernel`` is float32-only), have one beam
    (``beams_per_gpu = 1``), keep the ring buffer entirely on the GPU (a large
    ``max_gpu_clag``), and give every tree a stage-2 ``dd_rank >= 3``. The constructor lists
    every problem before raising. At CHIME's size, one instance uses 6.1 GB of GPU memory (no
    subbands) or 7.3 GB (half-bands), mostly the 4.2 GB ring buffer, so several beams means
    several instances.

    **Streams.** Everything is queued on the current cupy stream, and nothing synchronizes,
    except :meth:`set_weights` with a cupy array (see there). After :meth:`process_chunk`, the
    outputs are valid on that stream, and for the host once the stream has caught up. The
    next :meth:`process_chunk` overwrites them. Use one stream for everything: work on another
    stream is not ordered with respect to the chunks.

    **Arrays.** All are cupy, and keep the kernels' leading beam axis, of length 1. The input
    ``x`` has frequency channel 0 at the HIGHEST frequency, as CHIME's data and
    ``GpuMaskFillingKernel``'s output do (the plan is built with
    ``input_freq_descending=True``). ``acc`` is the last chunk's sum of squares, not a running
    total: pass ``nsamples = nt_ds`` with it to :meth:`ChimeTransferMatrix.binned_mean_square`.
    :meth:`normalized_mean_square` turns it into the variance of the SNR per weight element.

    Attributes (read-only). The per-tree ones are lists of length ``ntrees``, and
    ``Dpf = 2^(r-R)`` is a tree's number of coarse DMs in ``sb_out``:

    - ``config`` -- the DedispersionConfig.
    - ``plan`` -- its DedispersionPlan, built with ``input_freq_descending=True``.
    - ``nfreq``, ``nt_in`` (int) -- input channels, and time samples per chunk.
    - ``ntrees`` (int), ``trees`` (list of DedispersionTree) -- as in ``plan``.
    - ``Dcores`` (list of int) -- each peak-finder's internal time downsampling. Pass
      ``Dcores[itree]`` to ``plan.decode_argmax()`` to decode ``out_argmax[itree]``.
    - ``wt_shapes`` (list of tuple) -- the logical weight shape ``(1, ndm_wt, nt_wt, P, N)``
      that :meth:`set_weights` takes, where P is the number of peak-finding profiles and N
      of frequency subbands.
    - ``sb_out`` -- ``(1, Dpf, M, nt_ds)`` float32, the dedispersed subband array. M is the
      number of (subband, DM) pairs, and ``nt_ds = nt_in / 2^primary_tree_index``.
    - ``out_max`` -- ``(1, ndm_out, nt_out)`` float32, the weighted peak-finder output.
    - ``out_argmax`` -- ``(1, ndm_out, nt_out)`` uint32, tokens; see ``plan.decode_argmax()``.
    - ``acc`` -- ``(1, Dpf*M, P)`` float64, the sum over the last chunk's ``nt_ds`` samples of
      ``(h_p * y)^2``, for each row ``y`` of ``sb_out`` (row ``c*M + m`` is ``sb_out[0, c,
      m]``) and each profile ``h_p``.
    - ``nchunks`` (int) -- chunks processed so far.
    - ``is_allocated`` (bool)
    - ``npri`` (int) -- the number of primary trees.
    - ``tg_kernel``, ``dd1_kernels``, ``lds_kernel``, ``sb_kernels``, ``pf_kernels``,
      ``pfsq_kernels`` -- the kernels of the chain above, for inspection (e.g.
      ``pf_kernels[itree].K``). ``dd1_kernels`` is per primary tree, ``lds_kernel`` is None
      with one primary tree, and the others after ``tg_kernel`` are per tree.

    The arrays exist after :meth:`allocate`.
    """

    def __init__(self, config):
        """Build the plan and every kernel, and check that the config is usable.

        Raises RuntimeError listing every problem with the config, or the kernel registry's
        message if a kernel is not compiled.
        """

        from ..pirate_pybind11 import DedispersionPlan
        from ..kernels import (GpuDedispersionKernel, GpuLaggedDownsamplingKernel,
                               GpuPeakFindingKernel, GpuPfSquare, GpuSbDedispersionKernel,
                               GpuTreeGriddingKernel)

        self.config = config
        self.plan = plan = DedispersionPlan(config, input_freq_descending=True)
        self.nfreq = int(plan.nfreq)
        self.nt_in = int(plan.nt_in)
        self.ntrees = int(plan.ntrees)
        self.trees = plan.trees     # plan.trees builds a new list on each access

        # Collected rather than raised one at a time, as in _GpuPipeline: a user adapting a
        # config would otherwise discover the requirements one run at a time.
        errs = []

        if np.dtype(plan.dtype) != np.float32:
            errs.append(f'config dtype is {np.dtype(plan.dtype)}, expected float32'
                        ' (GpuSbDedispersionKernel is float32-only)')

        if int(plan.beams_per_gpu) != 1:
            errs.append(f'beams_per_gpu = {int(plan.beams_per_gpu)}, expected 1 (one beam'
                        ' per ChimeDedisperser)')

        nseg = int(plan.mega_ringbuf.host_global_nseg)
        if nseg != 0:
            errs.append(f'the ring buffer has {nseg} host segments, and ChimeDedisperser'
                        " keeps it entirely on the GPU: raise 'max_gpu_clag' in the config"
                        ' (e.g. to 10000)')

        for itree in range(self.ntrees):
            dd_rank = int(plan.stage2_dd_kernel_params[itree].dd_rank)
            if dd_rank < 3:
                errs.append(f'tree {itree} has stage-2 dd_rank = {dd_rank}, and'
                            ' GpuSbDedispersionKernel needs >= 3: raise toplevel_tree_rank,'
                            ' or use fewer early triggers')

        if errs:
            raise RuntimeError('ChimeDedisperser: the config is not usable:\n  - '
                               + '\n  - '.join(errs))

        self.npri = int(plan.num_primary_trees)
        self._nchan = int(plan.tree_gridding_kernel_params.nchan)   # tree channels, not nfreq
        self.tg_kernel = GpuTreeGriddingKernel(plan.tree_gridding_kernel_params)
        self.dd1_kernels = [GpuDedispersionKernel(plan.stage1_dd_kernel_params[ipri])
                            for ipri in range(self.npri)]

        # With one primary tree there is nothing to downsample (plan.lds_params is still
        # filled, but its output sequence is empty).
        self.lds_kernel = GpuLaggedDownsamplingKernel(plan.lds_params) if (self.npri > 1) else None

        self.sb_kernels, self.pf_kernels, self.pfsq_kernels = [], [], []
        self.Dcores, self.wt_shapes = [], []
        self._sb_shapes = []         # (Dpf, M, nt_ds) per tree
        self._nmsq_geometry = []     # (rows per weight DM cell, subband multiplet edges) per tree

        for (itree, tree) in enumerate(self.trees):
            fs = tree.frequency_subbands
            pfp = plan.stage2_pf_params[itree]
            sb = GpuSbDedispersionKernel(plan.stage2_dd_kernel_params[itree], fs)
            pf = GpuPeakFindingKernel(pfp)
            (Dpf, M, nt_ds) = (int(sb.Dpf), int(fs.M), int(tree.nt_ds))

            # The peak-finder reads sb_out as it stands. These hold by construction of the
            # plan, and are checked because the launch sequence depends on them.
            assert Dpf == (int(pfp.ndm_out) << int(pf.K)), (itree, Dpf, int(pfp.ndm_out), int(pf.K))
            assert nt_ds == int(pfp.nt_out) * int(pfp.time_downsampling), (itree, nt_ds)
            assert int(pf.nprofiles) == int(tree.nprofiles), (itree, int(pf.nprofiles))

            # GpuPfSquare treats every axis but time as a spectator, so it sees sb_out with
            # its (Dpf, M) pair flattened into one row axis.
            self.pfsq_kernels.append(GpuPfSquare(int(tree.primary_tree.max_width), 1, 1,
                                                 Dpf * M, nt_ds))
            self.sb_kernels.append(sb)
            self.pf_kernels.append(pf)
            self.Dcores.append(int(pf.Dcore))
            self.wt_shapes.append((1, int(pfp.ndm_wt), int(pfp.nt_wt), int(pf.nprofiles),
                                   int(fs.N)))
            self._sb_shapes.append((Dpf, M, nt_ds))

            # For normalized_mean_square(): which weight element each row of sb_out belongs to.
            # A row (c, mult) has fine DMs starting at c * 2^R (whatever its subband's level), so
            # its weight DM cell is c >> (log2(wt_dm_downsampling) - R); its subband is
            # m_to_n[mult]. The multiplets are ordered by subband (subband n is a contiguous
            # range of them), which is what makes the reduction one slice per subband.
            R = int(fs.pf_rank)
            shift = int(np.log2(int(tree.primary_tree.wt_dm_downsampling))) - R
            m_to_n = np.asarray(fs.m_to_n, dtype=np.int64)
            assert (shift >= 0) and ((Dpf >> shift) == int(pfp.ndm_wt)), (itree, shift, Dpf, int(pfp.ndm_wt))
            assert np.all(np.diff(m_to_n) >= 0) and (m_to_n[-1] == int(fs.N) - 1), (itree, m_to_n)
            mbase = np.searchsorted(m_to_n, np.arange(int(fs.N) + 1))
            self._nmsq_geometry.append((1 << shift, mbase))

        self.nchunks = 0
        self.is_allocated = False

    def allocate(self):
        """Allocate GPU memory: the kernels' persistent state, the ring buffer, the outputs and
        the weights. Everything starts at zero.

        Each tree's weights must still be set with :meth:`set_weights` before the first chunk.
        """

        import cupy as cp
        from ..core import BumpAllocator
        from ..kernels import DedispersionBuffer

        if self.is_allocated:
            raise RuntimeError('ChimeDedisperser.allocate(): called twice')

        # Dummy mode (capacity -1): each allocation is independent.
        allocator = BumpAllocator('af_gpu | af_zero', -1)
        kernels = ([self.tg_kernel] + self.dd1_kernels + self.sb_kernels + self.pf_kernels
                   + self.pfsq_kernels)
        if self.lds_kernel is not None:
            kernels.append(self.lds_kernel)
        for k in kernels:
            k.allocate(allocator)

        # The stage-1 inputs are one DedispersionBuffer rather than per-tree cupy arrays:
        # GpuLaggedDownsamplingKernel reads bufs[0] and writes bufs[1:] with a single beam
        # stride, so they must be sub-arrays of one allocation. bufs[0] is also the gridding
        # kernel's output.
        self._stage1_buf = DedispersionBuffer(self.plan.stage1_dd_buf_params)
        self._stage1_buf.allocate(allocator)

        # Per primary tree, the (1, 2^amb_rank, 2^dd_rank, ntime) view of bufs[ipri] that the
        # stage-1 kernel wants. Only the inner two axes are reshaped: the beam axis is not
        # contiguous.
        self._tree_in = []
        for ipri in range(self.npri):
            p1 = self.plan.stage1_dd_kernel_params[ipri]
            b = cp.asarray(self._stage1_buf.bufs[ipri])
            self._tree_in.append(b.reshape(1, 1 << int(p1.amb_rank), 1 << int(p1.dd_rank),
                                           b.shape[2]))

        rb_nelts = int(self.plan.mega_ringbuf.gpu_global_nseg) * int(self.plan.nelts_per_segment)
        self._ringbuf = cp.zeros(rb_nelts, dtype=np.float32)

        self.sb_out, self.out_max, self.out_argmax, self.acc, self._wt = [], [], [], [], []
        for (itree, tree) in enumerate(self.trees):
            (Dpf, M, nt_ds) = self._sb_shapes[itree]
            P = self.wt_shapes[itree][3]
            out_shape = (1, int(tree.ndm_out), int(tree.nt_out))
            self.sb_out.append(cp.zeros((1, Dpf, M, nt_ds), dtype=np.float32))
            self.out_max.append(cp.zeros(out_shape, dtype=np.float32))
            self.out_argmax.append(cp.zeros(out_shape, dtype=np.uint32))
            self.acc.append(cp.zeros((1, Dpf * M, P), dtype=np.float64))
            self._wt.append(expand_pf_weights(self.pf_kernels[itree].pf_weight_layout,
                                              cp.zeros(self.wt_shapes[itree], dtype=np.float32)))

        # Zero weights would give out_max = 0 silently, so process_chunk() refuses to run
        # until every tree has had weights set.
        self._wt_is_set = [False] * self.ntrees

        # The logical weights given to set_weights() (a cupy copy), and whether they are the same
        # at every time of the weight grid; and both again as the last chunk used them, for
        # normalized_mean_square().
        self._wt_logical = [None] * self.ntrees
        self._wt_time_constant = [False] * self.ntrees
        self._wt_last_chunk = [None] * self.ntrees
        self._wt_last_chunk_time_constant = [False] * self.ntrees
        self.is_allocated = True

    def set_weights(self, itree, wt):
        """Set the peak-finding weights of one tree, from the next :meth:`process_chunk` on.

        The weights are copied into the kernel's layout on the current stream (see
        :func:`expand_pf_weights`), so the chunks already queued keep the weights they were
        queued with. 'wt' may be reused as soon as this returns (a cupy array, by work on the
        same stream).

        The weights are checked: every one must be finite and >= 0. For a cupy array, the
        check synchronizes the current stream.

        Parameters
        ----------
        itree : int
            Tree index, ``0 <= itree < ntrees``.
        wt : numpy.ndarray or cupy.ndarray
            float32, shape ``wt_shapes[itree]``, i.e. ``(1, ndm_wt, nt_wt, P, N)``. Element
            ``[0, d, t, p, n]`` multiplies DM ``d`` and time ``t`` of the tree's weight grid,
            profile ``p`` and subband ``n``.
        """

        import cupy as cp

        if not self.is_allocated:
            raise RuntimeError('ChimeDedisperser.set_weights(): allocate() must be called first')
        if not (0 <= itree < self.ntrees):
            raise ValueError(f'ChimeDedisperser.set_weights(): expected 0 <= itree < {self.ntrees},'
                             f' got {itree}')

        if not isinstance(wt, (np.ndarray, cp.ndarray)):
            raise TypeError(f'ChimeDedisperser.set_weights(): expected a numpy or cupy array,'
                            f' got {type(wt)}')

        xp = cp.get_array_module(wt)
        if (wt.dtype != np.float32) or (tuple(wt.shape) != self.wt_shapes[itree]):
            raise ValueError(f'ChimeDedisperser.set_weights(): tree {itree} expects float32 weights'
                             f' of shape {self.wt_shapes[itree]}, got {wt.dtype} {tuple(wt.shape)}')
        if not bool(xp.all(xp.isfinite(wt) & (wt >= 0))):
            raise ValueError(f'ChimeDedisperser.set_weights(): tree {itree} has weights that'
                             ' are negative, inf or nan')

        expand_pf_weights(self.pf_kernels[itree].pf_weight_layout, wt, out=self._wt[itree])
        self._wt_is_set[itree] = True
        self._wt_logical[itree] = cp.array(wt, copy=True)       # a new array: see process_chunk()
        self._wt_time_constant[itree] = bool(xp.all(wt == wt[:, :, :1]))

    def process_chunk(self, x):
        """Dedisperse the next chunk, on the current cupy stream. Does not synchronize.

        Fills ``sb_out``, ``out_max``, ``out_argmax`` and ``acc``. Chunks must be passed in
        order, with none skipped: every kernel carries state from one chunk to the next.

        Parameters
        ----------
        x : cupy.ndarray
            float32, shape ``(1, nfreq, nt_in)``, highest frequency first. The kernels read
            it later, on the stream, so it must not change until the stream has caught up
            (writes queued on the same stream are fine).
        """

        import cupy as cp

        if not self.is_allocated:
            raise RuntimeError('ChimeDedisperser.process_chunk(): allocate() must be called first')
        if not all(self._wt_is_set):
            missing = [i for i in range(self.ntrees) if not self._wt_is_set[i]]
            raise RuntimeError(f'ChimeDedisperser.process_chunk(): no weights were set for'
                               f' trees {missing} (see set_weights())')
        if not isinstance(x, cp.ndarray):
            raise TypeError(f'ChimeDedisperser.process_chunk(): expected a cupy array, got {type(x)}')
        if (x.dtype != np.float32) or (x.shape != (1, self.nfreq, self.nt_in)):
            raise ValueError(f'ChimeDedisperser.process_chunk(): expected float32 input of shape'
                             f' (1, {self.nfreq}, {self.nt_in}), got {x.dtype} {x.shape}')

        ichunk = self.nchunks
        sptr = cp.cuda.get_current_stream().ptr

        # The gridding kernel's output, (1, nchan, nt_in), is primary tree 0's stage-1 input.
        self.tg_kernel.launch(self._tree_in[0].reshape(1, self._nchan, self.nt_in), x, sptr)

        # The downsampled primary trees' inputs, from primary tree 0's.
        if self.lds_kernel is not None:
            self.lds_kernel.launch(self._stage1_buf, ichunk, 0, sptr)

        for ipri in range(self.npri):
            self.dd1_kernels[ipri].launch(self._tree_in[ipri], self._ringbuf, ichunk, 0, sptr)

        for itree in range(self.ntrees):
            (Dpf, M, nt_ds) = self._sb_shapes[itree]
            sb_out = self.sb_out[itree]
            self.sb_kernels[itree].launch(sb_out, self._ringbuf, ichunk, 0, sptr)
            self.pf_kernels[itree].launch(self.out_max[itree], self.out_argmax[itree], sb_out,
                                          self._wt[itree], 0, sptr)
            self.pfsq_kernels[itree].launch(self.acc[itree], sb_out.reshape(1, Dpf * M, nt_ds),
                                            0, sptr, accumulate=False)

        # set_weights() makes a new array every time, so these references keep this chunk's.
        self._wt_last_chunk = list(self._wt_logical)
        self._wt_last_chunk_time_constant = list(self._wt_time_constant)
        self.nchunks += 1

    def normalized_mean_square(self, itree):
        """The variance of the signal-to-noise ratio in the last chunk, per weight element:
        the mean square of the peak-finder's WEIGHTED output, before the maximum is taken.

        For pure noise and weights that normalize it exactly, every element is 1. Element
        ``[d, p, n]`` is the mean, over the rows of ``sb_out`` in weight DM cell ``d`` and
        subband ``n``, and over the chunk's ``nt_ds`` samples, of ``(w * (h_p * y))^2``, where
        ``w`` is the element's weight in the last chunk. It is computed from ``acc``, which
        sums over the chunk, so the last chunk's weights must be the same at every time of the
        weight grid (as from :func:`static_weights`); otherwise this raises. Weights set since
        that chunk play no role.

        Queued on the current stream; does not synchronize.

        Parameters
        ----------
        itree : int
            Tree index, ``0 <= itree < ntrees``.

        Returns
        -------
        cupy.ndarray
            Shape ``(ndm_wt, P, N)`` (the weights' layout without the beam and time axes),
            float64.
        """

        import cupy as cp

        if self.nchunks == 0:
            raise RuntimeError('ChimeDedisperser.normalized_mean_square(): no chunk processed yet')
        if not (0 <= itree < self.ntrees):
            raise ValueError(f'ChimeDedisperser.normalized_mean_square(): expected 0 <= itree <'
                             f' {self.ntrees}, got {itree}')
        if not self._wt_last_chunk_time_constant[itree]:
            raise RuntimeError(f'ChimeDedisperser.normalized_mean_square(): the last chunk\'s weights'
                               f' in tree {itree} vary along the time axis of the weight grid, and acc'
                               ' sums over the chunk')

        (Dpf, M, nt_ds) = self._sb_shapes[itree]
        (ncell_rows, mbase) = self._nmsq_geometry[itree]
        (_, ndm_wt, _, P, N) = self.wt_shapes[itree]

        # Sums over the rows of each (weight DM cell, subband): first over the cell's coarse
        # DMs, then over the subband's contiguous multiplets. Plain reductions, so that the
        # result is deterministic (atomic adds in some order would not be).
        a = self.acc[itree].reshape(ndm_wt, ncell_rows, M, P).sum(axis=1)       # (ndm_wt, M, P)
        sums = cp.stack([a[:, mbase[n]:mbase[n+1], :].sum(axis=1) for n in range(N)], axis=2)
        nrows = ncell_rows * np.diff(mbase)                                    # (N,)
        m = sums / cp.asarray(nrows * nt_ds, dtype=cp.float64)                 # (ndm_wt, P, N)

        w = self._wt_last_chunk[itree][0, :, 0, :, :].astype(cp.float64)       # (ndm_wt, P, N)
        return m * w * w
