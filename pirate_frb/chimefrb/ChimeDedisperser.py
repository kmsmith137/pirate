"""ChimeDedisperser: a chimefrb transform that dedisperses one beam of CHIME data, by means of pirate's GpuDedisperser.

Also strided_pf_weights() and expand_pf_weights(), which put peak-finding weights into the GPU layout of the
dedispersion kernels. The test is test_chime_dedisperser.py.
"""

import numpy as np

from ..GpuDedisperser import GpuDedisperser
from ..core import BumpAllocator
from .PythonTransform import PythonTransform
from .utils import get_search_config


def strided_pf_weights(layout, mem, nbeams, ndm_wt, nt_wt):
    """An array in the GPU layout that the peak finder reads its weights from.

    It is a view of a block of memory.

    Parameters
    ----------
    layout : GpuPfWeightLayout
        An element of ``GpuDedisperser.pf_weight_layouts``.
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
    """Expand logical peak-finding weights into the GPU layout that the peak finder reads.

    This is what ``GpuPfWeightLayout.to_gpu()`` does, but done by cupy on the current stream,
    with no host loop and no synchronization: the copy is queued behind whatever the stream is
    already doing.

    Parameters
    ----------
    layout : GpuPfWeightLayout
        An element of ``GpuDedisperser.pf_weight_layouts``.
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

    It is the last transform of a chain, and a thin wrapper around :class:`~pirate_frb.GpuDedisperser`, which does all
    the computation. It reads the chunk, but not its postpadding, and changes neither the intensity nor the RFI mask. It doesn't look at the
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
    is multiplied by the same weight. :class:`BonsaiSnrmapWeights` reads it in the next launch, and computes the next weights from
    it. :class:`ChimeRunWriter` uses it to check the weights: for noise, weight^2 times variance should be 1.

    - The mean is over ALL time samples, but the peak finder evaluates a wide profile only at every 2nd, 4th or 8th
      sample. For noise, the expected value is the same.
    - One time cell of the weights must have a multiple of 32 time samples of the tree. That is, all
      ``wt_time_downsampling`` in the dedispersion config must be at least 32. Otherwise the initialization raises an
      exception.
    - At CHIME's size, it makes the dedisperser 2 to 3 times slower, and costs 1 to 3 GB of GPU memory. (A table with the numbers for our
      dedispersion files is in notes/chimefrb.md.)

    **Launches.** ``ctx.ichunk`` must count the chunks 0, 1, 2, ..., from the start of the stream, since the dedisperser carries
    state from chunk to chunk. All launches must be on the same CUDA stream.

    **The dedispersion config** must be float32, the dtype of the intensity, and have one beam.

    **Memory.** 5 to 8 GB on the GPU at CHIME's size, nearly all of it in the ``GpuDedisperser``. This memory is not a part of the context: it is
    allocated by the initialization, i.e. when the context is constructed, and freed with this transform. If ``max_gpu_clag`` in the
    config is small, then a part of the ring buffer is in host memory.

    In a yaml file::

        {class_name: ChimeDedisperser, unweighted_dd_variance: true}

    Attributes (read-only):

    - ``unweighted_dd_variance`` (bool) -- the constructor's argument.
    - ``nchunks`` (int) -- chunks dedispersed so far.

    The rest is only defined after the initialization:

    - ``dd`` -- the GpuDedisperser.
    - ``ntrees`` (int), ``trees`` (list of DedispersionTree) -- as in the dedispersion plan.
    - ``wt_shapes`` (list of tuple, one per tree) -- the shapes of the globals ``snrmap_weights_{i}``.
    """

    def __init__(self, params, *, unweighted_dd_variance):
        """Checks the arguments. The initialization makes the GpuDedisperser, and checks that the dedispersion config is usable.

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
            If ``unweighted_dd_variance`` is not a bool. By the initialization: if there is more than one beam, or the config is not float32.
        RuntimeError
            By the initialization: if the plan has no kernels, if the weights have too few time samples per cell for
            ``unweighted_dd_variance``, or if a kernel is not compiled (the kernel registry's message).

        """
        super().__init__(params)
        self.uses_dedispersion_weights = self.uses_dedispersion_kernels = True

        if not isinstance(unweighted_dd_variance, (bool, np.bool_)):
            raise ValueError(f'ChimeDedisperser: unweighted_dd_variance must be true or false, got {unweighted_dd_variance!r}')

        self.unweighted_dd_variance = bool(unweighted_dd_variance)
        self.nchunks = 0

    def initialize_checked(self, ctx):
        self.require_single_batch()
        config = get_search_config(self)        # raises an exception if there is more than one beam
        if np.dtype(config.dtype) != np.float32:
            raise ValueError(f'ChimeDedisperser: expected a dedispersion config with dtype float32, which is the dtype of the intensity,'
                             f' got {np.dtype(config.dtype)}')

        self.trees = self.dedispersion_plan.trees     # builds a new list on each access
        self.ntrees = len(self.trees)
        self.wt_shapes = [(1, int(t.ndm_wt), int(t.nt_wt), int(t.frequency_subbands.N), int(t.nprofiles)) for t in self.trees]
        self.dd = GpuDedisperser(self.dedispersion_plan, self.cuda_device_id, unweighted_dd_variance=self.unweighted_dd_variance)

        (self.pa_weights, self.pa_kernel_weights) = ([], [])
        (self.pa_coarse_snr, self.pa_argmax_token, self.pa_unweighted_dd_variance) = ([], [], [])

        for (i, (tree, layout)) in enumerate(zip(self.trees, self.dd.pf_weight_layouts)):
            (wt_shape, out_shape) = (self.wt_shapes[i][1:], (int(tree.ndm_out), int(tree.nt_out)))      # per beam
            self.pa_weights.append(self.attach_global(ctx, f'snrmap_weights_{i}', wt_shape, 'float32'))
            self.pa_coarse_snr.append(self.create_array(ctx, f'coarse_snr_{i}', out_shape, 'float32', is_global=True, persistent=False))
            self.pa_argmax_token.append(self.create_array(ctx, f'argmax_token_{i}', out_shape, 'uint32', is_global=True, persistent=False))

            # The weights in the GPU layout, for strided_pf_weights().
            nelts = int(layout.get_strides(*self.wt_shapes[i][:3])[0])      # one beam
            self.pa_kernel_weights.append(self.create_array(ctx, f'kernel_weights_{i}', (nelts,), 'float32', is_global=False, persistent=False))

            if self.unweighted_dd_variance:
                # Persistent, since BonsaiSnrmapWeights, an earlier transform, reads it in the next launch.
                self.pa_unweighted_dd_variance.append(self.create_array(ctx, f'unweighted_dd_variance_{i}', wt_shape, 'float32',
                                                                        is_global=True, persistent=True))

        # Capacity -1: the memory is not taken from a larger block that was allocated before.
        self.dd.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost | af_zero', -1))

    def to_yaml_dict(self):
        return {'class_name': 'ChimeDedisperser', 'unweighted_dd_variance': self.unweighted_dd_variance}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """From the yaml form in the class docstring."""
        cls.check_yaml_keys(d, ['unweighted_dd_variance'])
        return cls(params, unweighted_dd_variance=d['unweighted_dd_variance'])

    def launch_checked(self, intensity, rfi_mask, ctx):
        # GpuDedisperser.launch() checks this too. But after an exception there, the dedisperser can't be used any more.
        if ctx.ichunk != self.nchunks:
            raise RuntimeError(f'ChimeDedisperser: expected ctx.ichunk={self.nchunks}, got {ctx.ichunk}: either the code that'
                               f' launches the chain does not set ctx.ichunk, or it has skipped a chunk')

        weights = []
        for (i, layout) in enumerate(self.dd.pf_weight_layouts):
            weights.append(strided_pf_weights(layout, ctx[self.pa_kernel_weights[i]][0], *self.wt_shapes[i][:3]))
            expand_pf_weights(layout, ctx[self.pa_weights[i]], out=weights[i])

        arrays = lambda pas: [ctx[pa] for pa in pas]
        self.dd.launch(intensity[:, :, :self.nt_unpadded], weights, arrays(self.pa_coarse_snr), arrays(self.pa_argmax_token),
                       ctx.ichunk, 0, unweighted_dd_variance=arrays(self.pa_unweighted_dd_variance))     # an empty list if it isn't wanted

        self.nchunks += 1
