"""ChimeDedisperser: a transform that dedisperses CHIME data, by means of pirate's GpuDedisperser.

Also strided_pf_weights() and expand_pf_weights(), which put peak-finding weights into the GPU layout of the
dedispersion kernels, and normalized_mean_square(), which checks the weights. The test is test_chime_dedisperser.py.
"""

import numpy as np

from ..GpuDedisperser import GpuDedisperser
from ..core import BumpAllocator
from .PythonTransform import PythonTransform
from .utils import register_transform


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


def normalized_mean_square(variance, weights):
    """The variance of the signal-to-noise ratio in one chunk of one tree, per peak-finding weight.

    This is the measured variance divided by the predicted one, for weights that are meant to be 1/sqrt(variance).
    So for noise, it is 1 if the weights are right. It is ``weights^2 * variance``, averaged over the time cells of the chunk
    in which the weight is not 0. If the weight is 0 in the whole chunk, then it is 0. A value that is inf or NaN gives
    inf or NaN, if the weight is not 0.

    Parameters
    ----------
    variance : cupy.ndarray
        The tree's global ``unweighted_dd_variance_{i}`` (:class:`ChimeDedisperser`), shape (1, ndm_wt, nt_wt, N, P).
    weights : cupy.ndarray
        The tree's global ``snrmap_weights_{i}``, with which the chunk was dedispersed. The same shape.

    Returns
    -------
    cupy.ndarray
        Shape (ndm_wt, N, P), float64.
    """
    import cupy as cp

    if (weights.ndim != 5) or (weights.shape[0] != 1) or (variance.shape != weights.shape):
        raise ValueError(f'normalized_mean_square: expected two arrays of the same shape (1, ndm_wt, nt_wt, N, P), got {variance.shape}'
                         f' and {weights.shape}')

    w = weights[0].astype(cp.float64)
    nonzero = (w != 0)
    total = cp.where(nonzero, w * w * variance[0], 0.0).sum(axis=1)
    return total / cp.maximum(nonzero.sum(axis=1), 1)


@register_transform
class ChimeDedisperser(PythonTransform):
    """Dedisperses CHIME data, with peak-finding weights from an earlier transform.

    It is the last transform of a chain, and a thin wrapper around :class:`~pirate_frb.GpuDedisperser`, which does all
    the computation. It reads the chunk, but not its postpadding, and changes neither the intensity nor the RFI mask. It doesn't look at the
    mask: an earlier transform must have replaced the masked samples, by noise (a mask filler such as
    :class:`~pirate_frb.chimefrb.MaskFillingJointDetrender`) or by 0 (:class:`JointDetrender`). The intensity has
    frequency channel 0 at the HIGHEST frequency, as CHIME's data do.

    **Globals** (see :class:`PipelineContext`), where ``i`` is the tree. The shapes are attributes of
    the tree, ``plan.trees[i]``, with ``N`` frequency subbands and ``P`` peak-finding profiles:

    - Reads ``snrmap_weights_{i}``, shape (nbeams, ndm_wt, nt_wt, N, P), float32: the chunk's
      peak-finding weights. They must be finite and nonnegative, which is not checked.
    - Creates ``coarse_snr_{i}``, shape (nbeams, ndm_out, nt_out), float32: the SNR map, i.e. the weighted
      peak-finder output, maximized over each coarse cell's trials.
    - Creates ``argmax_token_{i}``, shape (nbeams, ndm_out, nt_out), uint32: which trial that was; see
      ``plan.decode_argmax()``.
    - Creates ``unweighted_dd_variance_{i}``, shape (nbeams, ndm_wt, nt_wt, N, P), float32, persistent, if the constructor's
      ``unweighted_dd_variance`` is True: the measured variance of the peak finder's output BEFORE weights are
      applied, with one element for each weight. See below.

    **unweighted_dd_variance_{i}.** The peak finder convolves the dedispersed data with each profile, multiplies the
    result x by a weight, and takes the maximum. Each element of this global is the mean of x^2 over everything that
    is multiplied by the same weight. :class:`~pirate_frb.chimefrb.BonsaiSnrmapWeights` reads it in the next chunk, and computes the next
    weights from it. :class:`~pirate_frb.chimefrb.ChimeRunWriter` uses it to check the weights: for noise, weight^2 times variance should be 1.

    - The mean is over ALL time samples, but the peak finder evaluates a wide profile only at every 2nd, 4th or 8th
      sample. For noise, the expected value is the same.
    - One time cell of the weights must have a multiple of 32 time samples of the tree. That is, all
      ``wt_time_downsampling`` in the dedispersion config must be at least 32. Otherwise the initialization raises an
      exception.
    - At CHIME's size, it makes the dedisperser 2 to 3 times slower, and costs 1 to 3 GB of GPU memory. (A table with the numbers for our
      dedispersion files is in notes/vibe_coded.md.)
    - It is persistent, so there is one copy for each batch of beams. With many beams, this is a lot of memory (up to 36 MB per beam at CHIME's
      size). Then it's best to leave it out, if no transform reads it.

    **The dedispersion config** must be float32, the dtype of the intensity.

    **Memory.** 5 to 8 GB on the GPU for one beam at CHIME's size, nearly all of it in the ``GpuDedisperser``. This memory is not a part of the context: it is
    allocated by the initialization, i.e. when the context is constructed, and freed with this transform. If ``max_gpu_clag`` in the
    config is small, then a part of the ring buffer is in host memory.

    **Batches of beams.** The ``GpuDedisperser`` keeps the batches apart, and orders all accesses to its own memory. Its rules for the order and the streams
    of the launches are those of :class:`PipelineContext`.

    In a yaml file::

        {class_name: ChimeDedisperser, unweighted_dd_variance: true}

    Attributes (read-only):

    - ``unweighted_dd_variance`` (bool) -- the constructor's argument.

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
            If ``unweighted_dd_variance`` is not a bool. By the initialization: if the config is not float32.
        RuntimeError
            By the initialization: if the plan has no kernels, if the weights have too few time samples per cell for
            ``unweighted_dd_variance``, or if a kernel is not compiled (the kernel registry's message).

        """
        super().__init__(params)
        self.uses_dedispersion_weights = self.uses_dedispersion_kernels = True

        if not isinstance(unweighted_dd_variance, (bool, np.bool_)):
            raise ValueError(f'ChimeDedisperser: unweighted_dd_variance must be true or false, got {unweighted_dd_variance!r}')

        self.unweighted_dd_variance = bool(unweighted_dd_variance)

    def initialize_checked(self, ctx):
        dtype = np.dtype(self.dedispersion_plan.dtype)
        if dtype != np.float32:
            raise ValueError(f'ChimeDedisperser: expected a dedispersion config with dtype float32, which is the dtype of the intensity, got {dtype}')

        self.trees = self.dedispersion_plan.trees     # builds a new list on each access
        self.ntrees = len(self.trees)
        self.wt_shapes = [(self.nbeams, int(t.ndm_wt), int(t.nt_wt), int(t.frequency_subbands.N), int(t.nprofiles)) for t in self.trees]
        self.dd = GpuDedisperser(self.dedispersion_plan, self.cuda_device_id, unweighted_dd_variance=self.unweighted_dd_variance)

        (self.pa_weights, self.pa_kernel_weights) = ([], [])
        (self.pa_coarse_snr, self.pa_argmax_token, self.pa_unweighted_dd_variance) = ([], [], [])

        for (i, (tree, layout)) in enumerate(zip(self.trees, self.dd.pf_weight_layouts)):
            (wt_shape, out_shape) = (self.wt_shapes[i][1:], (int(tree.ndm_out), int(tree.nt_out)))      # per beam
            self.pa_weights.append(self.attach_global(ctx, f'snrmap_weights_{i}', wt_shape, 'float32'))
            self.pa_coarse_snr.append(self.create_array(ctx, f'coarse_snr_{i}', out_shape, 'float32', is_global=True, persistent=False))
            self.pa_argmax_token.append(self.create_array(ctx, f'argmax_token_{i}', out_shape, 'uint32', is_global=True, persistent=False))

            # The weights in the GPU layout, for strided_pf_weights(). The first stride is the number of elements for one beam.
            nelts = int(layout.get_strides(*self.wt_shapes[i][:3])[0])
            self.pa_kernel_weights.append(self.create_array(ctx, f'kernel_weights_{i}', (nelts,), 'float32', is_global=False, persistent=False))

            if self.unweighted_dd_variance:
                # Persistent, since BonsaiSnrmapWeights, an earlier transform, reads it in the next chunk.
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
        weights = []
        for (i, layout) in enumerate(self.dd.pf_weight_layouts):
            weights.append(strided_pf_weights(layout, ctx[self.pa_kernel_weights[i]].reshape(-1), *self.wt_shapes[i][:3]))
            expand_pf_weights(layout, ctx[self.pa_weights[i]], out=weights[i])

        arrays = lambda pas: [ctx[pa] for pa in pas]
        self.dd.launch(intensity[:, :, :self.nt_unpadded], weights, arrays(self.pa_coarse_snr), arrays(self.pa_argmax_token),
                       ctx.ichunk, ctx.ibatch, unweighted_dd_variance=arrays(self.pa_unweighted_dd_variance))     # an empty list if it isn't wanted
