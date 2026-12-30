"""ChimeDedisperser: a chimefrb transform that dedisperses one beam of CHIME data.

It uses pirate's dedispersion kernels. Also strided_pf_weights() and expand_pf_weights(), which put
peak-finding weights into the kernels' GPU layout, and normalized_mean_square(), the variance of the
signal-to-noise ratio, for weights that don't change within a block.

The test is test_chime_dedisperser.py, which compares the class with the float32 GpuDedisperser
and with ReferenceDedisperser, its global normalized_mean_square_{i} with plain numpy, and
normalized_mean_square() with a loop over rows.
"""

import numpy as np

from .GpuPythonTransform import GpuPythonTransform


# The global normalized_mean_square_{i} assumes that the weights are constant in pieces of this many input samples.
PIECE_NT = 512


def strided_pf_weights(layout, mem, nbeams, ndm_wt, nt_wt):
    """An array in the GPU layout that a peak-finding kernel reads its weights from.

    It is a view of a block of memory.

    Parameters
    ----------
    layout : GpuPfWeightLayout
        From ``GpuPeakFindingKernel.pf_weight_layout``.
    mem : cupy.ndarray
        One-dimensional and contiguous, of the layout's dtype, with ``nbeams *
        layout.get_strides(nbeams, ndm_wt, nt_wt)[0]`` elements.
    nbeams, ndm_wt, nt_wt : int
        The first three axes of the weights.

    Returns
    -------
    cupy.ndarray
        Shape ``layout.get_shape(nbeams, ndm_wt, nt_wt)``. The strides are ``layout.get_strides()``,
        which are padded, so the array is not contiguous.

    """

    import cupy as cp

    dtype = np.dtype(layout.dtype)
    shape = tuple(layout.get_shape(nbeams, ndm_wt, nt_wt))      # raises unless Tinner divides nt_wt
    strides = tuple(int(s) for s in layout.get_strides(nbeams, ndm_wt, nt_wt))      # in elements
    if (mem.dtype != dtype) or (mem.shape != (nbeams * strides[0],)):
        raise ValueError(f'strided_pf_weights: expected a {dtype} array of shape ({nbeams * strides[0]},),'
                         f' got {mem.dtype} {mem.shape}')
    return cp.ndarray(shape, dtype=dtype, memptr=mem.data, strides=tuple(s * dtype.itemsize for s in strides))


def expand_pf_weights(layout, wt, out):
    """Expand logical peak-finding weights into the GPU layout that a peak-finding kernel reads.

    This is what ``GpuPfWeightLayout.to_gpu()`` does, but done by cupy on the current stream,
    with no host loop and no synchronization: the copy is queued behind whatever the stream is
    already doing.

    Parameters
    ----------
    layout : GpuPfWeightLayout
        From ``GpuPeakFindingKernel.pf_weight_layout``.
    wt : cupy.ndarray
        float32, logical shape ``(nbeams, ndm_wt, nt_wt, N, P)``, with ``(N, P)`` the
        layout's.
    out : cupy.ndarray
        Where to write: an array made by :func:`strided_pf_weights`. Every element is
        overwritten. Profiles past P-1, if the layout has any, repeat profile P-1, and float32 is
        rounded to the layout's dtype, as in ``to_gpu()``.
    """

    import cupy as cp

    if wt.dtype != np.float32:
        raise ValueError(f'expand_pf_weights: expected float32 weights, got {wt.dtype}')
    if (wt.ndim != 5) or (wt.shape[3:] != (layout.N, layout.P)):
        raise ValueError(f'expand_pf_weights: expected weights of shape (nbeams, ndm_wt, nt_wt,'
                         f' N={layout.N}, P={layout.P}), got {wt.shape}')

    (B, D, T, N, P) = wt.shape
    shape = tuple(layout.get_shape(B, D, T))        # raises unless Tinner divides nt_wt
    (Touter, Pouter, Tinner, Pinner) = (shape[2], shape[3], shape[5], shape[6])
    if (out.shape != shape) or (out.dtype != np.dtype(layout.dtype)):
        raise ValueError(f'expand_pf_weights: expected out.shape={shape}, out.dtype={np.dtype(layout.dtype)},'
                         f' got {out.shape}, {out.dtype}')

    # out[b, d, to, po, n, ti, pi] = wt[b, d, to*Tinner + ti, n, min(po*Pinner + pi, P-1)].
    # The profile axis is padded first, then both axes are split and moved into place. The
    # assignment converts to the layout's dtype.
    pidx = cp.minimum(cp.arange(Pouter * Pinner), P-1)
    w = wt[..., pidx]                                           # (B, D, T, N, Pouter*Pinner)
    w = w.reshape(B, D, Touter, Tinner, N, Pouter, Pinner)
    out[...] = w.transpose(0, 1, 2, 5, 4, 3, 6)                 # (B, D, Touter, Pouter, N, Tinner, Pinner)


def _average_rows(tree, x):
    """The average of 'x' over the rows that share a peak-finding weight.

    'x' is a cupy array of shape (..., nrows, P), whose rows are rows of the dedispersed array. The rows
    are those of ChimeDedisperser's 'sb_out', and 'tree' is a DedispersionTree. Returns shape (...,
    ndm_wt, N, P)."""

    import cupy as cp

    fs = tree.frequency_subbands
    (M, N, R, P) = (int(fs.M), int(fs.N), int(fs.pf_rank), int(tree.nprofiles))
    ndm_wt = int(tree.ndm_wt)
    Dpf = 1 << (int(tree.tree_rank) - R)                        # coarse DMs of the dedispersed array

    # Which weight element each row belongs to. Row c*M + mult, of coarse DM c, has fine DMs starting
    # at c * 2^R (whatever its subband's level), so its weight DM cell is c // (wt_dm_downsampling / 2^R),
    # and its subband is m_to_n[mult]. The multiplets are ordered by subband (subband n is the range
    # mbase[n] to mbase[n+1]), which is what makes the reduction one slice per subband.
    m_to_n = np.asarray(fs.m_to_n, dtype=np.int64)
    assert (Dpf % ndm_wt == 0) and np.all(np.diff(m_to_n) >= 0) and (m_to_n[-1] == N-1), (Dpf, ndm_wt, m_to_n)
    ncell_rows = Dpf // ndm_wt
    mbase = np.searchsorted(m_to_n, np.arange(N + 1))

    # The sum over the rows of each (weight DM cell, subband): first over the cell's coarse
    # DMs, then over the subband's multiplets. Plain reductions, so that the result is
    # deterministic (atomic adds in some order would not be).
    a = x.reshape(x.shape[:-2] + (ndm_wt, ncell_rows, M, P)).sum(axis=-3)       # (..., ndm_wt, M, P)
    sums = cp.stack([a[..., mbase[n]:mbase[n+1], :].sum(axis=-2) for n in range(N)], axis=-2)
    nrows = ncell_rows * np.diff(mbase)                                        # (N,)
    return sums / cp.asarray(nrows[:, None], dtype=cp.float64)                 # (..., ndm_wt, N, P)


def normalized_mean_square(tree, output_variance, weights):
    """The variance of the signal-to-noise ratio in one block, per weight element.

    This is the mean square of the peak finder's WEIGHTED output, before the maximum is taken.

    For pure noise and weights that normalize it exactly, every element is 1. Element
    ``[d, n, p]`` is ``w^2``, where ``w`` is the element's weight, times the mean of
    ``output_variance`` over the rows of the dedispersed array that are in weight DM cell ``d`` and
    subband ``n``. Since ``output_variance`` is an average over the block, the weights must be the
    same at every time of the weight grid (as :class:`BonsaiSnrmapWeights`' are); otherwise this
    raises an exception. That check waits for the current CUDA stream. For weights that change within the block,
    use :class:`ChimeDedisperser`'s global ``normalized_mean_square_{i}``.

    Parameters
    ----------
    tree : DedispersionTree
        From ``DedispersionPlan.trees``.
    output_variance : cupy.ndarray
        The tree's global ``output_variance_{i}`` (:class:`ChimeDedisperser`), of one beam: shape
        (1, nrows, P), float64.
    weights : cupy.ndarray
        The tree's global ``snrmap_weights_{i}``, with which the block was dedispersed: shape
        (1, ndm_wt, nt_wt, N, P), float32.

    Returns
    -------
    cupy.ndarray
        Shape ``(ndm_wt, N, P)`` (the weights' layout without the beam and time axes),
        float64.

    """

    import cupy as cp

    fs = tree.frequency_subbands
    (M, N, R, P) = (int(fs.M), int(fs.N), int(fs.pf_rank), int(tree.nprofiles))
    (ndm_wt, nt_wt) = (int(tree.ndm_wt), int(tree.nt_wt))
    Dpf = 1 << (int(tree.tree_rank) - R)                        # coarse DMs of the dedispersed array

    if output_variance.shape != (1, Dpf*M, P):
        raise ValueError(f'normalized_mean_square: expected output_variance of shape {(1, Dpf*M, P)}, got {output_variance.shape}')
    if weights.shape != (1, ndm_wt, nt_wt, N, P):
        raise ValueError(f'normalized_mean_square: expected weights of shape {(1, ndm_wt, nt_wt, N, P)}, got {weights.shape}')
    if not bool(cp.all(weights == weights[:, :, :1])):
        raise ValueError('normalized_mean_square: the weights vary along the time axis of the weight grid, and'
                         ' output_variance is an average over the block')

    m = _average_rows(tree, output_variance[0])                            # (ndm_wt, N, P)
    w = weights[0, :, 0, :, :].astype(cp.float64)                          # (ndm_wt, N, P)
    return m * w * w


class ChimeDedisperser(GpuPythonTransform):
    """Dedisperses one beam of CHIME data, with peak-finding weights from an earlier transform.

    It is the last transform of a chain, and uses pirate's dedispersion kernels. It reads the unpadded
    part of the intensity, and changes neither the intensity nor the RFI mask. It doesn't look at the
    mask: an earlier transform must have replaced the masked samples, by noise (a mask filler such as
    :class:`MaskFillingJointDetrender`) or by 0 (:class:`WeightedJointDetrender`). The intensity has
    frequency channel 0 at the HIGHEST frequency, as CHIME's data do.

    **Globals** (see :class:`PipelineContext`), where ``i`` is the tree. The shapes are attributes of
    the tree, ``plan.trees[i]``, with ``N`` frequency subbands and ``P`` peak-finding profiles:

    - Reads ``snrmap_weights_{i}``, shape (1, ndm_wt, nt_wt, N, P), float32: the block's
      peak-finding weights. They must be finite and nonnegative, which is not checked.
    - Creates ``coarse_snr_{i}``, shape (1, ndm_out, nt_out), float32: the SNR map, i.e. the weighted
      peak-finder output, maximized over each coarse cell's trials.
    - Creates ``argmax_token_{i}``, shape (1, ndm_out, nt_out), uint32: which trial that was; see
      ``plan.decode_argmax()``.
    - Creates ``output_variance_{i}``, shape (1, nrows, P), float64, unless the constructor's
      ``output_variance`` is False: the mean square, over the block, of the peak-finder output
      BEFORE weights are applied. The rows are those of the dedispersed array ``sb_out`` below: ``nrows
      = Dpf * M``, and row ``c*M + m`` is ``sb_out[0, c, m]``. :class:`BonsaiSnrmapWeights` reads it in
      the next launch, and :func:`normalized_mean_square` turns it into the variance of the SNR. It
      is exactly the sum of squares over the block divided by the number of samples, if that is a
      power of 2, as in CHIME's configs. Otherwise it is rounded.
    - Creates ``normalized_mean_square_{i}``, shape (1, ndm_wt, N, P), float32, if the constructor's
      ``normalized_mean_square`` is True: tells whether the weights are right (1 = yes). See below.

    **normalized_mean_square_{i}** is the mean over the block of (weight times output)^2, where the output is that of
    the peak finder before the maximum is taken. The mean is over all rows of ``sb_out`` that share the weight, and over all
    time samples at which the weight is not 0. So it is the measured variance divided by the predicted one, for a weight
    that is meant to be 1/sqrt(variance).

    - 0 means that the weight is 0 in the whole block.
    - NaN means that the weight changes within one of the pieces of 512 input samples into which the block is
      divided. The weights may change from piece to piece, but not faster. (Their time grid can be finer, if neighbours are
      equal, or coarser.) This is the only sign: no exception is raised, since that would mean waiting for the GPU.
    - A weight that is inf or NaN, which is not allowed, gives inf or NaN.

    For weights that are constant within a block, it is equal to :func:`normalized_mean_square` of the global
    ``output_variance_{i}``, up to rounding.

    In a prelude block (``ctx.is_prelude``), the transform does nothing. After that, ``ctx.iblock``
    must count the blocks 0, 1, 2, ..., since the kernels carry state from block to block.

    The launch sequence is varmap's ``_GpuPipeline`` (``pirate_frb/varmap/brute_force.py``) with
    peak-finding added::

        intensity -> GpuTreeGriddingKernel -> stage-1 GpuDedispersionKernel, per primary tree
                     [+ GpuLaggedDownsamplingKernel] -> ring buffer
                  -> GpuSbDedispersionKernel, per tree -> sb_out -> GpuPeakFindingKernel -> coarse_snr, argmax_token
                                                                 -> GpuPfSquare -> output_variance
                                                                 -> GpuPfSquare, piece by piece -> normalized_mean_square

    The production dedisperser, ``GpuDedisperser``, does the second half in one kernel,
    ``CoalescedDdKernel2``, which never writes ``sb_out``. This class is slower, but its
    ``sb_out`` is what ``output_variance`` is computed from. ``GpuDedisperser`` on the same config computes
    the same ``coarse_snr``, up to float32 rounding, which is one way this class is tested.

    The config must be float32 (``GpuSbDedispersionKernel`` is float32-only), have one beam
    (``beams_per_gpu = 1``), keep the ring buffer entirely on the GPU (a large
    ``max_gpu_clag``), and give every tree a stage-2 ``dd_rank >= 3``. The constructor lists
    every problem before raising. For ``normalized_mean_square``, the block must be a multiple of 512 input samples, and
    a tree's data can be downsampled in time by at most 16.

    **Memory.** At CHIME's size, 6.1 GB (no subbands), 7.3 GB (half-bands), or 9.8 GB (16 subbands and early
    triggers). The ring buffer (4.2 GB) is a pstate array of the context, and ``sb_out`` (0.8, 1.9 or 4.3 GB) is
    scratch. The kernels have memory of their own (about 1 GB), which is not in the context: it is allocated by
    ``declare_arrays()``, i.e. when the context is constructed. The constructor allocates nothing.
    ``normalized_mean_square`` adds 0.1 to 0.3 GB, and 5 ms (half-bands) or 11 ms (16 subbands) per block.

    In a yaml file::

        {class_name: ChimeDedisperser, output_variance: true, normalized_mean_square: false}

    Attributes (read-only). Those per tree are lists of length ``ntrees``:

    - ``config`` -- the DedispersionConfig.
    - ``output_variance``, ``normalized_mean_square`` (bool) -- the constructor's arguments.
    - ``plan`` -- the config's DedispersionPlan, built with ``input_freq_descending=True``.
    - ``ntrees`` (int), ``trees`` (list of DedispersionTree) -- as in ``plan``.
    - ``wt_shapes`` (list of tuple) -- the shapes of the globals ``snrmap_weights_{i}``.
    - ``nblocks`` (int) -- blocks dedispersed so far.
    - ``pa_sb_out`` (list of :class:`PipelineArray`) -- the dedispersed subband array, ``(1, Dpf, M, nt_ds)``,
      float32, where ``Dpf`` is the number of coarse DMs, ``M`` the number of (subband, fine DM) pairs, and
      ``nt_ds = nt_unpadded / 2^primary_tree_index``. It is scratch: ``ctx[cd.pa_sb_out[i]]`` is only
      valid between this transform's launch and the next launch of any transform (for tests).
    - ``npri`` (int) -- the number of primary trees.
    - ``tg_kernel``, ``dd1_kernels``, ``lds_kernel``, ``sb_kernels``, ``pf_kernels``,
      ``pfsq_kernels``, ``piece_kernels`` -- the kernels of the launch sequence above, for inspection (e.g.
      ``pf_kernels[itree].K``). ``dd1_kernels`` is per primary tree, ``lds_kernel`` is None
      with one primary tree, and the others after ``tg_kernel`` are per tree. ``pfsq_kernels`` is empty if
      ``output_variance`` is False, and ``piece_kernels`` if ``normalized_mean_square`` is False.


    """

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dedispersion_config, output_variance=True,
                 normalized_mean_square=False):
        """Build the plan and every kernel, and check that the config is usable.

        Takes one or two seconds at CHIME's size.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry (see :class:`GpuTransform`), with ``nbeams = 1``. ``nfreq`` and ``nt_unpadded`` must be the
            channels and the ``time_samples_per_chunk`` of ``dedispersion_config``.
        dedispersion_config : DedispersionConfig
            E.g. ``configs/chimefrb/dedisperser_nosb.yml``. See the class docstring for the requirements.
        output_variance : bool, optional
            Whether to compute and create the globals ``output_variance_{i}``.
        normalized_mean_square : bool, optional
            Whether to compute and create the globals ``normalized_mean_square_{i}``.

        Raises
        ------
        ValueError
            If the geometry is not that of the config.
        RuntimeError
            If the config is not usable (the message lists every problem), or if a kernel is not compiled (the
            kernel registry's message).

        """

        from ..pirate_pybind11 import DedispersionPlan
        from ..kernels import (GpuDedispersionKernel, GpuLaggedDownsamplingKernel,
                               GpuPeakFindingKernel, GpuPfSquare, GpuSbDedispersionKernel,
                               GpuTreeGriddingKernel)

        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)

        want = (1, int(dedispersion_config.get_total_nfreq()), int(dedispersion_config.time_samples_per_chunk))
        if (nbeams, nfreq, nt_unpadded) != want:
            raise ValueError(f'ChimeDedisperser: expected (nbeams, nfreq, nt_unpadded) = {want}, from the dedispersion'
                             f' config (one beam only), got ({nbeams}, {nfreq}, {nt_unpadded})')

        self.config = dedispersion_config
        self.output_variance = bool(output_variance)
        self.normalized_mean_square = bool(normalized_mean_square)
        self.plan = plan = DedispersionPlan(dedispersion_config, input_freq_descending=True)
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

        if self.normalized_mean_square:
            # GpuPfSquare works on multiples of 32 samples. The grid of the weights needs no check: one cell is a
            # power of 2, so it is a multiple of a piece, or a fraction 1/2, 1/4, ... of it.
            if nt_unpadded % PIECE_NT:
                errs.append(f'time_samples_per_chunk = {nt_unpadded}, expected a multiple of {PIECE_NT} (for normalized_mean_square)')
            ds = 1 << (int(plan.num_primary_trees) - 1)
            if PIECE_NT % (32 * ds):
                errs.append(f'there is a primary tree that is downsampled in time by {ds}, expected at most {PIECE_NT // 32}'
                            f' (for normalized_mean_square)')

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

        self.sb_kernels, self.pf_kernels, self.pfsq_kernels, self.piece_kernels = [], [], [], []
        self.wt_shapes = []
        self._sb_shapes = []         # (Dpf, M, nt_ds) per tree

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
            if self.output_variance:
                self.pfsq_kernels.append(GpuPfSquare(int(tree.primary_tree.max_width), 1, 1,
                                                     Dpf * M, nt_ds))
            if self.normalized_mean_square:
                self.piece_kernels.append(GpuPfSquare(int(tree.primary_tree.max_width), 1, 1, Dpf * M,
                                                      PIECE_NT >> int(tree.primary_tree_index)))
            self.sb_kernels.append(sb)
            self.pf_kernels.append(pf)
            self.wt_shapes.append((1, int(pfp.ndm_wt), int(pfp.nt_wt), int(fs.N),
                                   int(pf.nprofiles)))
            self._sb_shapes.append((Dpf, M, nt_ds))

        self.nblocks = 0

    yaml_context_keys = ('dedispersion_config',)

    def to_yaml_dict(self):
        return {'class_name': 'ChimeDedisperser', 'output_variance': self.output_variance,
                'normalized_mean_square': self.normalized_mean_square}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, *, dedispersion_config=None):
        """From the yaml form in the class docstring. The reader supplies ``dedispersion_config``."""
        flags = ['output_variance', 'normalized_mean_square']
        cls.check_yaml_keys(d, flags)
        for k in flags:
            if not isinstance(d[k], bool):
                raise ValueError(f'ChimeDedisperser.from_yaml_dict: {k} must be true or false, got {d[k]!r}')
        if dedispersion_config is None:
            raise ValueError('ChimeDedisperser.from_yaml_dict: needs the dedispersion config (the dedispersion_config= argument of'
                             ' the reader)')
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dedispersion_config,
                   **{k: d[k] for k in flags})

    def declare_arrays(self, ctx):
        import cupy as cp

        # The constructor of a PipelineContext does not check this, and _allocate_kernels() below puts
        # memory on the current device.
        dev = int(cp.cuda.Device().id)
        if dev != self.cuda_device_id:
            raise RuntimeError(f'ChimeDedisperser.declare_arrays(): the current CUDA device is {dev}, but the transform'
                               f' was constructed on device {self.cuda_device_id}. Construct the PipelineContext inside'
                               f" 'with cupy.cuda.Device({self.cuda_device_id}):'")

        rb_nelts = int(self.plan.mega_ringbuf.gpu_global_nseg) * int(self.plan.nelts_per_segment)
        self.pa_ringbuf = self.add_pstate(ctx, 'ringbuf', (rb_nelts,), 'float32')

        (self.pa_sb_out, self.pa_kernel_weights, self.pa_weights) = ([], [], [])
        (self.pa_coarse_snr, self.pa_argmax_token, self.pa_output_variance) = ([], [], [])
        self.pa_normalized_mean_square = []

        for (i, tree) in enumerate(self.trees):
            (Dpf, M, nt_ds) = self._sb_shapes[i]
            out_shape = (1, int(tree.ndm_out), int(tree.nt_out))
            self.pa_sb_out.append(self.add_scratch(ctx, f'sb_out_{i}', (1, Dpf, M, nt_ds), 'float32'))

            # The weights in the peak finder's layout, for strided_pf_weights().
            nelts = int(self.pf_kernels[i].pf_weight_layout.get_strides(*self.wt_shapes[i][:3])[0])     # one beam
            self.pa_kernel_weights.append(self.add_scratch(ctx, f'kernel_weights_{i}', (nelts,), 'float32'))

            self.pa_weights.append(self.attach_global(ctx, f'snrmap_weights_{i}', self.wt_shapes[i], 'float32'))
            self.pa_coarse_snr.append(self.create_global(ctx, f'coarse_snr_{i}', out_shape, 'float32'))
            self.pa_argmax_token.append(self.create_global(ctx, f'argmax_token_{i}', out_shape, 'uint32'))
            if self.output_variance:
                self.pa_output_variance.append(self.create_global(ctx, f'output_variance_{i}',
                                                                  (1, Dpf*M, int(tree.nprofiles)), 'float64'))
            if self.normalized_mean_square:
                (_, ndm_wt, _, N, P) = self.wt_shapes[i]
                self.pa_normalized_mean_square.append(self.create_global(ctx, f'normalized_mean_square_{i}', (1, ndm_wt, N, P), 'float32'))

        if self.normalized_mean_square:
            # The sums of squares, for all pieces of one tree. The trees use the same memory.
            nelts = max(Dpf * M * int(tree.nprofiles) for ((Dpf, M, _), tree) in zip(self._sb_shapes, self.trees))
            self.pa_piece_sums = self.add_scratch(ctx, 'piece_sums', (self.nt_unpadded // PIECE_NT * nelts,), 'float64')

        self._allocate_kernels()

    def _allocate_kernels(self):
        """Allocates the memory that is not in the PipelineContext.

        This is the kernels' own state, and the buffer between the gridding kernel and the stage-1
        dedispersion kernels. All of it is zeroed."""

        import cupy as cp
        from ..core import BumpAllocator
        from ..kernels import DedispersionBuffer

        # Dummy mode (capacity -1): each allocation is independent.
        allocator = BumpAllocator('af_gpu | af_zero', -1)
        kernels = ([self.tg_kernel] + self.dd1_kernels + self.sb_kernels + self.pf_kernels
                   + self.pfsq_kernels + self.piece_kernels)
        if self.lds_kernel is not None:
            kernels.append(self.lds_kernel)
        for k in kernels:
            k.allocate(allocator)

        # The stage-1 inputs are one DedispersionBuffer rather than arrays of the context:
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

        # The memory is zeroed on the legacy default stream (BumpAllocator's af_zero), but the first
        # launch may be on a non-blocking stream, which is not ordered with it.
        cp.cuda.Device(self.cuda_device_id).synchronize()

    def launch_checked(self, intensity, rfi_mask, ctx):
        import cupy as cp

        if ctx.is_prelude:
            return
        if ctx.iblock != self.nblocks:
            raise RuntimeError(f'ChimeDedisperser: expected ctx.iblock={self.nblocks}, got {ctx.iblock}: either the code that'
                               f' launches the chain does not set ctx.iblock, or it has skipped a block')

        iblock = self.nblocks
        sptr = cp.cuda.get_current_stream().ptr
        ringbuf = ctx[self.pa_ringbuf]

        # The gridding kernel's output, (1, nchan, nt_unpadded), is primary tree 0's stage-1 input. Its
        # input can have strided rows.
        self.tg_kernel.launch(self._tree_in[0].reshape(1, self._nchan, self.nt_unpadded),
                              intensity[:, :, :self.nt_unpadded], sptr)

        # The downsampled primary trees' inputs, from primary tree 0's.
        if self.lds_kernel is not None:
            self.lds_kernel.launch(self._stage1_buf, iblock, 0, sptr)

        for ipri in range(self.npri):
            self.dd1_kernels[ipri].launch(self._tree_in[ipri], ringbuf, iblock, 0, sptr)

        for i in range(self.ntrees):
            (Dpf, M, nt_ds) = self._sb_shapes[i]
            sb_out = ctx[self.pa_sb_out[i]]
            self.sb_kernels[i].launch(sb_out, ringbuf, iblock, 0, sptr)

            layout = self.pf_kernels[i].pf_weight_layout
            wt = strided_pf_weights(layout, ctx[self.pa_kernel_weights[i]], *self.wt_shapes[i][:3])
            expand_pf_weights(layout, ctx[self.pa_weights[i]], out=wt)
            self.pf_kernels[i].launch(ctx[self.pa_coarse_snr[i]], ctx[self.pa_argmax_token[i]], sb_out, wt, 0, sptr)

            if self.output_variance:
                # The kernel writes the sum of squares over the block.
                var = ctx[self.pa_output_variance[i]]
                self.pfsq_kernels[i].launch(var, sb_out.reshape(1, Dpf*M, nt_ds), 0, sptr, accumulate=False)
                cp.divide(var, nt_ds, out=var)
            if self.normalized_mean_square:
                self._launch_normalized_mean_square(i, sb_out, ctx, sptr)

        self.nblocks += 1

    def _launch_normalized_mean_square(self, i, sb_out, ctx, sptr):
        """Computes the global normalized_mean_square_{i} (see the class docstring) of tree i. Doesn't wait for the GPU."""
        import cupy as cp

        (Dpf, M, nt_ds) = self._sb_shapes[i]
        (_, ndm_wt, nt_wt, N, P) = self.wt_shapes[i]
        npieces = self.nt_unpadded // PIECE_NT
        nt = nt_ds // npieces                       # samples of the tree per piece

        # The sums of squares over each piece. The kernel remembers the end of the last piece it has seen, and at the
        # start of a block, this is the last piece of the previous block. So the pieces must come in order.
        x = sb_out.reshape(1, Dpf*M, nt_ds)
        sums = ctx[self.pa_piece_sums][:(npieces * Dpf*M * P)].reshape(npieces, Dpf*M, P)
        for k in range(npieces):
            self.piece_kernels[i].launch(sums[k:k+1], x[:, :, k*nt:(k+1)*nt], 0, sptr, accumulate=False)
        var = _average_rows(self.trees[i], sums) / nt                       # (npieces, ndm_wt, N, P), float64

        # The weights in each piece, shape (ndm_wt, npieces, N, P).
        w = ctx[self.pa_weights[i]][0]
        changes = None
        if nt_wt > npieces:
            w = w.reshape(ndm_wt, npieces, nt_wt // npieces, N, P)
            changes = (w != w[:, :, :1]).any(axis=(1, 2))                   # (ndm_wt, N, P)
            w = w[:, :, 0]
        elif nt_wt < npieces:
            w = cp.repeat(w, npieces // nt_wt, axis=1)
        w = w.transpose(1, 0, 2, 3).astype(cp.float64)                      # (npieces, ndm_wt, N, P)

        nonzero = (w != 0)
        total = cp.where(nonzero, var * w * w, 0.0).sum(axis=0)
        ret = total / cp.maximum(nonzero.sum(axis=0), 1)
        if changes is not None:
            ret = cp.where(changes, np.nan, ret)
        ctx[self.pa_normalized_mean_square[i]][0] = ret                     # rounded to float32
