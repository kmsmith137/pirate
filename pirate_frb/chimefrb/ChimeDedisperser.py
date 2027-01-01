"""ChimeDedisperser: a chimefrb transform that dedisperses one beam of CHIME data.

It uses pirate's dedispersion kernels. Also strided_pf_weights() and expand_pf_weights(), which put
peak-finding weights into the kernels' GPU layout.

The test is test_chime_dedisperser.py, which compares the class with the float32 GpuDedisperser
and with ReferenceDedisperser, and its global unweighted_dd_variance_{i} with plain numpy.
"""

import math

import numpy as np

from .PythonTransform import PythonTransform
from .utils import average_rows, get_search_config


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


class ChimeDedisperser(PythonTransform):
    """Dedisperses one beam of CHIME data, with peak-finding weights from an earlier transform.

    It is the last transform of a chain, and uses pirate's dedispersion kernels. It reads the chunk, but not
    its postpadding, and changes neither the intensity nor the RFI mask. It doesn't look at the
    mask: an earlier transform must have replaced the masked samples, by noise (a mask filler such as
    :class:`MaskFillingJointDetrender`) or by 0 (:class:`JointDetrender`). The intensity has
    frequency channel 0 at the HIGHEST frequency, as CHIME's data do.

    **Globals** (see :class:`PipelineContext`), where ``i`` is the tree. The shapes are attributes of
    the tree, ``plan.trees[i]``, with ``N`` frequency subbands and ``P`` peak-finding profiles:

    - Reads ``snrmap_weights_{i}``, shape (1, ndm_wt, nt_wt, N, P), float32: the chunk's
      peak-finding weights. They must be finite and nonnegative, which is not checked.
    - Creates ``coarse_snr_{i}``, shape (1, ndm_out, nt_out), float32: the SNR map, i.e. the weighted
      peak-finder output, maximized over each coarse cell's trials.
    - Creates ``argmax_token_{i}``, shape (1, ndm_out, nt_out), uint32: which trial that was; see
      ``plan.decode_argmax()``.
    - Creates ``unweighted_dd_variance_{i}``, shape (1, ndm_wt, nt_wt, N, P), float32, persistent, if the constructor's
      ``unweighted_dd_variance`` is True: the measured variance of the peak finder's output BEFORE weights are
      applied, with one element for each weight. See below.

    **unweighted_dd_variance_{i}.** The peak finder convolves the dedispersed data with each profile, multiplies the
    result x by a weight, and takes the maximum. Each element of this global is the mean of x^2 over everything that
    is multiplied by the same weight: some rows (time series) of the array ``sb_out`` below, in one time cell of the
    weights. (:func:`~pirate_frb.chimefrb.utils.average_rows` says which rows.) :class:`BonsaiSnrmapWeights` reads it in
    the next launch, and computes the next weights from it. :class:`ChimeRunWriter` uses it to check the weights: for
    noise, weight^2 times variance should be 1.

    - The mean is over ALL time samples, but the peak finder evaluates a wide profile only at every 2nd, 4th or 8th
      sample. For noise, the expected value is the same.
    - One time cell of the weights must have a multiple of 32 time samples of the tree. That is, all
      ``wt_time_downsampling`` in the dedispersion config must be at least 32. Otherwise the initialization raises an
      exception.
    - It costs up to 1 GB of GPU memory, and 3 to 10 ms per chunk, at CHIME's size.

    ``ctx.ichunk`` must count the chunks 0, 1, 2, ..., from the start of the stream, since the kernels carry state from
    chunk to chunk.

    The launch sequence is varmap's ``_GpuPipeline`` (``pirate_frb/varmap/brute_force.py``) with
    peak-finding added::

        intensity -> GpuTreeGriddingKernel -> stage-1 GpuDedispersionKernel, per primary tree
                     [+ GpuLaggedDownsamplingKernel] -> ring buffer
                  -> GpuSbDedispersionKernel, per tree -> sb_out -> GpuPeakFindingKernel -> coarse_snr, argmax_token
                                                                 -> GpuPfSquare -> unweighted_dd_variance

    The production dedisperser, ``GpuDedisperser``, does the second half in one kernel,
    ``CoalescedDdKernel2``, which never writes ``sb_out``. This class is slower, but its
    ``sb_out`` is what ``unweighted_dd_variance`` is computed from. ``GpuDedisperser`` on the same config computes
    the same ``coarse_snr``, up to float32 rounding, which is one way this class is tested.

    The config must be float32 (``GpuSbDedispersionKernel`` is float32-only), have one beam
    (``beams_per_gpu = 1``), keep the ring buffer entirely on the GPU (a large
    ``max_gpu_clag``), and give every tree a stage-2 ``dd_rank >= 3``. The initialization lists
    every problem before raising.

    **Memory.** 6 to 10 GB at CHIME's size, depending on the subbands and early triggers. (A table of the memory and time for our
    dedispersion files is in notes/chimefrb.md.) The ring buffer (4.2 GB) is a pstate array of the context, and ``sb_out`` (0.8, 1.9 or 4.3 GB) is
    scratch. The kernels have memory of their own (about 1 GB), which is not in the context: it is allocated by
    the initialization, i.e. when the context is constructed.

    In a yaml file::

        {class_name: ChimeDedisperser, unweighted_dd_variance: true}

    Attributes (read-only). Those per tree are lists of length ``ntrees``:

    - ``unweighted_dd_variance`` (bool) -- the constructor's argument.
    - ``nchunks`` (int) -- chunks dedispersed so far.

    The rest is only defined after the initialization:

    - ``config`` -- the DedispersionConfig.
    - ``plan`` -- the DedispersionPlan.
    - ``ntrees`` (int), ``trees`` (list of DedispersionTree) -- as in ``plan``.
    - ``wt_shapes`` (list of tuple) -- the shapes of the globals ``snrmap_weights_{i}``.
    - ``pa_sb_out`` (list of :class:`PipelineArray`) -- the dedispersed subband array, ``(1, Dpf, M, nt_ds)``,
      float32, where ``Dpf`` is the number of coarse DMs, ``M`` the number of (subband, fine DM) pairs, and
      ``nt_ds = nt_unpadded / 2^primary_tree_index``. It is scratch: ``ctx[cd.pa_sb_out[i]]`` is only
      valid between this transform's launch and the next launch of any transform (for tests).
    - ``npri`` (int) -- the number of primary trees.
    - ``tg_kernel``, ``dd1_kernels``, ``lds_kernel``, ``sb_kernels``, ``pf_kernels``,
      ``pfsq_kernels`` -- the kernels of the launch sequence above, for inspection (e.g.
      ``pf_kernels[itree].K``). ``dd1_kernels`` is per primary tree, ``lds_kernel`` is None
      with one primary tree, and the others after ``tg_kernel`` are per tree. ``pfsq_kernels`` is empty if
      ``unweighted_dd_variance`` is False.

    """

    def __init__(self, params, *, unweighted_dd_variance):
        """Checks the arguments. The initialization builds every kernel, and checks that the dedispersion config is usable.

        Parameters
        ----------
        params : PipelineTransformParams
            The dedispersion plan must have the kernels, for data with the highest frequency
            first: ``DedispersionPlan(config, input_freq_descending=True)``. See the class docstring for the requirements on the dedispersion config
            (e.g. ``configs/chimefrb/dedisperser_nosb.yml``).
        unweighted_dd_variance : bool
            Whether to compute and create the globals ``unweighted_dd_variance_{i}``.

        Raises
        ------
        ValueError
            If ``unweighted_dd_variance`` is not a bool. By the initialization: if there is more than one beam.
        RuntimeError
            By the initialization: if the plan has no kernels, if the config is not usable (the message lists every problem),
            or if a kernel is not compiled (the kernel registry's message).

        """
        super().__init__(params)
        self.uses_dedispersion_weights = self.uses_dedispersion_kernels = True

        if not isinstance(unweighted_dd_variance, (bool, np.bool_)):
            raise ValueError(f'ChimeDedisperser: unweighted_dd_variance must be true or false, got {unweighted_dd_variance!r}')

        self.unweighted_dd_variance = bool(unweighted_dd_variance)
        self.nchunks = 0

    def initialize_checked(self, ctx):
        from ..kernels import (GpuDedispersionKernel, GpuLaggedDownsamplingKernel,
                               GpuPeakFindingKernel, GpuPfSquare, GpuSbDedispersionKernel,
                               GpuTreeGriddingKernel)

        self.config = get_search_config(self)
        self.plan = plan = self.dedispersion_plan
        self.ntrees = int(plan.ntrees)
        self.trees = plan.trees     # plan.trees builds a new list on each access

        # Collected rather than raised one at a time, as in _GpuPipeline: a user adapting a
        # config would otherwise discover the requirements one run at a time.
        errs = []

        if np.dtype(plan.dtype) != np.float32:
            errs.append(f'config dtype is {np.dtype(plan.dtype)}, expected float32'
                        ' (GpuSbDedispersionKernel is float32-only)')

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

        if self.unweighted_dd_variance:
            for (itree, tree) in enumerate(self.trees):
                nt = int(tree.nt_ds) // int(tree.nt_wt)
                if nt % 32:
                    errs.append(f'tree {itree} has one peak-finding weight per {nt} time samples, and unweighted_dd_variance'
                                f" needs a multiple of 32: raise 'wt_time_downsampling' of primary tree {int(tree.primary_tree_index)}"
                                ' in the config to at least 32, or set unweighted_dd_variance to false')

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
            if self.unweighted_dd_variance:
                self.pfsq_kernels.append(GpuPfSquare(int(tree.primary_tree.max_width), 1, 1,
                                                     Dpf * M, nt_ds, nt_out=int(pfp.nt_wt)))
            self.sb_kernels.append(sb)
            self.pf_kernels.append(pf)
            self.wt_shapes.append((1, int(pfp.ndm_wt), int(pfp.nt_wt), int(fs.N),
                                   int(pf.nprofiles)))
            self._sb_shapes.append((Dpf, M, nt_ds))

        self._declare_arrays(ctx)
        self._allocate_kernels()

    def to_yaml_dict(self):
        return {'class_name': 'ChimeDedisperser', 'unweighted_dd_variance': self.unweighted_dd_variance}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """From the yaml form in the class docstring."""
        cls.check_yaml_keys(d, ['unweighted_dd_variance'])
        return cls(params, unweighted_dd_variance=d['unweighted_dd_variance'])

    def _declare_arrays(self, ctx):
        rb_nelts = int(self.plan.mega_ringbuf.gpu_global_nseg) * int(self.plan.nelts_per_segment)
        self.pa_ringbuf = self.create_array(ctx, 'ringbuf', (rb_nelts,), 'float32', is_global=False, persistent=True)

        (self.pa_sb_out, self.pa_kernel_weights, self.pa_weights) = ([], [], [])
        (self.pa_coarse_snr, self.pa_argmax_token, self.pa_unweighted_dd_variance) = ([], [], [])

        for (i, tree) in enumerate(self.trees):
            (Dpf, M, nt_ds) = self._sb_shapes[i]
            (wt_shape, out_shape) = (self.wt_shapes[i][1:], (int(tree.ndm_out), int(tree.nt_out)))     # per beam, like all shapes below
            self.pa_sb_out.append(self.create_array(ctx, f'sb_out_{i}', (Dpf, M, nt_ds), 'float32', is_global=False, persistent=False))

            # The weights in the peak finder's layout, for strided_pf_weights().
            nelts = int(self.pf_kernels[i].pf_weight_layout.get_strides(*self.wt_shapes[i][:3])[0])     # one beam
            self.pa_kernel_weights.append(self.create_array(ctx, f'kernel_weights_{i}', (nelts,), 'float32', is_global=False, persistent=False))

            self.pa_weights.append(self.attach_global(ctx, f'snrmap_weights_{i}', wt_shape, 'float32'))
            self.pa_coarse_snr.append(self.create_array(ctx, f'coarse_snr_{i}', out_shape, 'float32', is_global=True, persistent=False))
            self.pa_argmax_token.append(self.create_array(ctx, f'argmax_token_{i}', out_shape, 'uint32', is_global=True, persistent=False))
            if self.unweighted_dd_variance:
                # Persistent, since BonsaiSnrmapWeights, an earlier transform, reads it in the next launch.
                self.pa_unweighted_dd_variance.append(self.create_array(ctx, f'unweighted_dd_variance_{i}', wt_shape, 'float32',
                                                                        is_global=True, persistent=True))

        if self.unweighted_dd_variance:
            # GpuPfSquare's output for one tree, (1, Dpf*M, nt_wt, P). The trees use the same memory, one after the other.
            self._sums_shapes = [(1, Dpf*M, nt_wt, P) for ((Dpf, M, _), (_, _, nt_wt, _, P)) in zip(self._sb_shapes, self.wt_shapes)]
            nsums = max(math.prod(s) for s in self._sums_shapes)
            self.pa_sums = self.create_array(ctx, 'sums', (nsums,), 'float64', is_global=False, persistent=False)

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
                   + self.pfsq_kernels)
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

        if ctx.ichunk != self.nchunks:
            raise RuntimeError(f'ChimeDedisperser: expected ctx.ichunk={self.nchunks}, got {ctx.ichunk}: either the code that'
                               f' launches the chain does not set ctx.ichunk, or it has skipped a chunk')

        ichunk = self.nchunks
        sptr = cp.cuda.get_current_stream().ptr
        ringbuf = ctx[self.pa_ringbuf][0]

        # The gridding kernel's output, (1, nchan, nt_unpadded), is primary tree 0's stage-1 input. Its
        # input can have strided rows.
        self.tg_kernel.launch(self._tree_in[0].reshape(1, self._nchan, self.nt_unpadded),
                              intensity[:, :, :self.nt_unpadded], sptr)

        # The downsampled primary trees' inputs, from primary tree 0's.
        if self.lds_kernel is not None:
            self.lds_kernel.launch(self._stage1_buf, ichunk, 0, sptr)

        for ipri in range(self.npri):
            self.dd1_kernels[ipri].launch(self._tree_in[ipri], ringbuf, ichunk, 0, sptr)

        for i in range(self.ntrees):
            (Dpf, M, nt_ds) = self._sb_shapes[i]
            sb_out = ctx[self.pa_sb_out[i]]
            self.sb_kernels[i].launch(sb_out, ringbuf, ichunk, 0, sptr)

            layout = self.pf_kernels[i].pf_weight_layout
            wt = strided_pf_weights(layout, ctx[self.pa_kernel_weights[i]][0], *self.wt_shapes[i][:3])
            expand_pf_weights(layout, ctx[self.pa_weights[i]], out=wt)
            self.pf_kernels[i].launch(ctx[self.pa_coarse_snr[i]], ctx[self.pa_argmax_token[i]], sb_out, wt, 0, sptr)

            if self.unweighted_dd_variance:
                # For every row of sb_out: the sum of x^2 over each time cell of the weights, where x is the
                # row convolved with a profile.
                shape = self._sums_shapes[i]
                sums = ctx[self.pa_sums][0, :math.prod(shape)].reshape(shape)
                self.pfsq_kernels[i].launch(sums, sb_out.reshape(1, Dpf*M, nt_ds), 0, sptr, accumulate=False)
                var = average_rows(self.trees[i], sums[0]) / (nt_ds // shape[2])        # (ndm_wt, nt_wt, N, P)
                ctx[self.pa_unweighted_dd_variance[i]][0] = var                         # rounded to float32

        self.nchunks += 1
