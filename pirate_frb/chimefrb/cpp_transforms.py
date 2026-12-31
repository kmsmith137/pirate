"""The python side of the pybind11-bound classes in pirate_frb.chimefrb, in one file.

The classes themselves are C++ (include/pirate/chimefrb/*.hpp), bound with pybind11 in
src_pybind11/pirate_pybind11_chimefrb.cpp. This module adds the python-side methods each one
needs, with ksgpu.inject_methods, and re-exports them. That is a default for the CUDA stream (the current
cupy stream), the yaml methods of the transforms, the legacy-json methods of the five ported RFI transforms,
and conversions of constructor arguments. What all transforms share is in the first section (PipelineTransform).

The numpy reference for each class -- which is the interesting code, and much longer -- is in its own
Reference<ClassName>.py.

pirate_frb/chimefrb/__init__.py imports this module before anything else in the subpackage, so
the injections are in place whichever submodule a caller imports first (importing any submodule
runs __init__.py first). Import these classes from pirate_frb.chimefrb, or from here -- never
from pirate_frb.pirate_pybind11, which hands back the same class objects but does not guarantee
that the injections have run.

Not every bound class in the subpackage is here. AssembledChunk and GpuClipperBase have no
injections at all, and __init__.py imports them straight from pirate_frb.pirate_pybind11.
AssembledChunkReader, ChimeDequantizationKernel and BonsaiMaskFillingKernel are not transforms, and have files of their
own.
"""

import ksgpu

from ..pirate_pybind11 import (AspirationalVarianceEstimator, BonsaiMaskFiller, CautiousDetrender, CautiousVarianceEstimator, GpuBadChannelMask,
                               GpuIntensityClipper, GpuNestedBoxClipper, GpuPolynomialDetrender, GpuSplineDetrender, GpuStdDevClipper,
                               PipelineTransform, PipelineTransformParams, GpuWiDownsamplingKernel, GpuWrmsKernel, JointDetrender,
                               JointFitTransform, MaskFillingJointDetrender, PipelineArray, PipelineContext)

from .utils import axis_from_json, check_json_keys


# -------------------------------------------------------------------------------------------------
#
# PipelineTransformParams (C++: PipelineTransform::Params): what the transforms of a chain have in common.


@ksgpu.inject_methods(PipelineTransformParams)
class PipelineTransformParamsInjections:
    # No class docstring here: PipelineTransformParams' docstring lives in the pybind11 binding (option 1 in
    # notes/docstrings.md).

    # All parameters: the names of the constructor's arguments, and of the attributes.
    names = ('nt_unpadded', 'nt_postpadding', 'detrender_nt_node', 'detrender_nfreq_intervals', 'seed')

    def replace(self, **kwargs):
        """A copy with other values for the given parameters, e.g. ``params.replace(seed=5)``."""
        return PipelineTransformParams(**{**{k: getattr(self, k) for k in self.names}, **kwargs})

    def __repr__(self):
        given = [f'{k}={getattr(self, k)}' for k in self.names if (k == 'nt_postpadding') or getattr(self, k)]
        return f'PipelineTransformParams({", ".join(given)})'


# -------------------------------------------------------------------------------------------------
#
# PipelineTransform: the base class of every chimefrb transform, C++ or python. Everything it
# gains here is inherited by every class further down.


@ksgpu.inject_methods(PipelineTransform)
class PipelineTransformInjections:
    """Base class of every chimefrb transform, which is anything that a pipeline can run.

    The pipelines are :class:`Pipeline` and :class:`RfiMaskPipeline`.

    A transform processes one (nbeams, nfreq, nt_padded) block of intensity and its RFI mask,
    in place, on the GPU, through :meth:`launch`, which checks its arguments and then runs the
    transform's computation. Which of the two arrays a transform modifies is stated in its
    class docstring.

    **A transform is initialized in two stages.** The reason is that a real-time server reads its yaml files when it starts, but learns the
    shape of the data much later.

    1. The **constructor** knows what is in the yaml file: the transform's own parameters, and ``params``. It checks everything that can be
       checked with these, so that a bad file is refused immediately. It doesn't use the GPU.
    2. :meth:`initialize` also knows the data and the search (a :class:`~pirate_frb.DedispersionPlan`): the number of beams, the
       frequency channels, the length of a time sample. It is called by the constructor of :class:`PipelineContext`.

    **The dedispersion plan** is the plan for a dedispersion config, which defines the data that the transform receives, and the search.

    - If there is no search, use the config from
      :meth:`DedispersionConfig.make_placeholder_for_rfi() <pirate_frb.DedispersionConfig.make_placeholder_for_rfi>`.
    - Most transforms only need a "minimal" plan, ``DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)``.
      One that runs dedispersion kernels (:class:`ChimeDedisperser`) needs ``DedispersionPlan(config,
      input_freq_descending=True)``, which takes a second to construct. The attribute ``uses_dedispersion_kernels`` says which.

    Rules for the dedispersion config:

    - ``beams_per_gpu == beams_per_batch``. A chain keeps state from block to block, for the beams of one block. If there
      are several batches, then every batch needs its own chain, and a config with the beam counts of one batch.
    - There is one frequency zone.
    - ``time_samples_per_chunk == nt_unpadded``.

    The transforms inside an :class:`RfiMaskPipeline` get another plan than the others, whose config has
    ``zone_nfreq = zone_nfreq_coarse``.

    The time axis of a block has two parts: ``nt_unpadded`` samples, the block proper, then
    ``nt_postpadding`` samples of the data that follow it, which the chain sees as context, so
    ``nt_padded = nt_unpadded + nt_postpadding``. A driver that runs a chain on a stream of
    blocks keeps the chain's output on the unpadded part only. Most transforms treat all
    ``nt_padded`` samples alike. With ``nt_postpadding = 0`` the two lengths are the same.

    All other arrays belong to a :class:`PipelineContext`, ``ctx``: workspace (scratch), state that is
    kept from one block to the next (pstate), and named arrays that one transform passes to later ones
    (globals). A transform declares the arrays that it needs in :meth:`initialize_checked`, with the methods
    :meth:`add_scratch`, :meth:`add_pstate`, :meth:`create_global` and :meth:`attach_global`. So a
    transform belongs to the one context that is constructed from its chain.

    The context also says which block it is: ``ctx.beam_ids``, and ``ctx.t0``, the absolute index
    (counted from FPGA count 0) of the time sample ``intensity[..., 0]``, the first of the unpadded
    part. (Postpadding sample j is then ``t0 + nt_unpadded + j``, the index the next block gives it.)
    Either may be unknown; a transform that needs them raises an exception then.

    The RFI mask has one bit per (beam, mask channel, time sample), and a set bit means good
    data (:func:`~pirate_frb.chimefrb.utils.pack_rfi_mask` has the format). It has ``nfreq_coarse``
    channels, a divisor of ``nfreq``, and each mask channel covers ``nfreq/nfreq_coarse``
    consecutive channels of the intensity. The intensity at a masked sample can be anything,
    NaN included.

    The class is C++ (``include/pirate/chimefrb/PipelineTransform.hpp``), and so are most transforms. To write one in python,
    subclass :class:`PythonTransform`, not this class; its docstring is the how-to.

    Attributes (read-only):

    - ``params`` (:class:`PipelineTransformParams`) -- the first argument of every transform's constructor. It has the
      parameters that the transforms of a chain have in common.
    - ``nt_unpadded``, ``nt_postpadding`` -- the time samples of a block, from ``params``: a positive multiple of 32, and a
      multiple of 32 (0 allowed).
    - ``nt_padded`` -- ``nt_unpadded + nt_postpadding``, the arrays' time length.
    - ``is_initialized`` (bool) -- whether the second stage is done.

    These are only known after the initialization, and raise RuntimeError before:

    - ``dedispersion_plan`` -- the :class:`~pirate_frb.DedispersionPlan`. The next five attributes are from its config.
    - ``nbeams``, ``nfreq``, ``nfreq_coarse`` -- the other two dimensions of a block. ``nfreq`` is a multiple of ``nfreq_coarse``.
    - ``dt_sample`` (float) -- the length of a time sample, in seconds.
    - ``freq_range`` (tuple) -- the (lowest, highest) frequency of the band, in MHz. Channel 0 has the HIGHEST frequency.
    - ``cuda_device_id`` -- the CUDA device that was current at the initialization. The transform's
      GPU memory is there, so ``launch()`` must run with that device current (the current
      device is per thread, and a new thread starts on device 0).
    - ``prelude_timescale``, see below.

    Three attributes are set by the transform itself, the first two in its constructor:

    - ``uses_dedispersion_weights`` (bool) -- True if the transform computes or uses the weights of the search. So the dedispersion config
      must be the one of the search, and not a placeholder. False by default; a container has the logical "or" of its elements.
    - ``uses_dedispersion_kernels`` (bool) -- True if the transform runs dedispersion kernels. So the dedispersion plan must have
      a ring buffer and the parameters of the kernels, for data with the highest frequency first. Then ``uses_dedispersion_weights`` must be True too. False by
      default; a container has the logical "or" of its elements.
    - ``prelude_timescale`` (float, seconds) -- how long the transform needs to settle if it starts with all pstate arrays zero,
      e.g. the time constant of its slowest running average. 0 (the default) if it settles within a block. A
      container has the maximum of its elements'. :class:`ChimeOfflineDedisperser` runs the chain for twice this time before it uses
      the output (the "prelude"). A real-time driver ignores it.

    """

    # Save reference to C++ method
    _cpp_launch = PipelineTransform.launch

    def launch(self, intensity, rfi_mask, ctx, stream=None):
        """Run the transform on one block (async; does not sync the stream).

        Checks the arguments, then runs the transform's ``launch_checked()`` on ``stream``. Which
        of the two arrays a transform modifies is stated in its class docstring.

        Parameters
        ----------
        intensity : cupy.ndarray
            Shape (nbeams, nfreq, nt_padded), float32, C-contiguous. Can be anything, including
            NaN, where masked.
        rfi_mask : cupy.ndarray
            Shape (nbeams, nfreq_coarse, nt_padded//32), uint32, C-contiguous
            (:func:`~pirate_frb.chimefrb.utils.pack_rfi_mask` has the format).
        ctx : PipelineContext
            The context that was constructed from this transform, or from the chain that contains it,
            and allocated. Its ``beam_ids``, ``t0``, ``is_prelude`` and ``iblock`` describe the block, and
            are set by the caller.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.

        Raises
        ------
        RuntimeError
            If the transform has not been initialized; if the current CUDA device is not ``cuda_device_id``; if an array has the wrong shape, is
            not C-contiguous, is not on the GPU, or overlaps the other one; if ``ctx`` is not
            allocated, or if its ``beam_ids``, ``t0`` or ``iblock`` are invalid; or if this transform's arrays were
            declared in another context.
        TypeError
            If an argument is not a cupy array, or has the wrong dtype.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        self._cpp_launch(intensity, rfi_mask, ctx, stream.ptr)

    @classmethod
    def check_yaml_keys(cls, d, keys):
        """Check the class name and the keys of a yaml dict, as every ``from_yaml_dict`` does first.

        The check: ``d`` is a dict whose ``class_name`` is this class's name, and whose other keys
        are exactly ``keys`` -- a missing key and an unexpected key are both errors, with a message
        naming them."""
        name = cls.__name__

        if not isinstance(d, dict):
            raise ValueError(f"{name}.from_yaml_dict: expected a dict, got {type(d).__name__}")
        if d.get('class_name') != name:
            raise ValueError(f"{name}.from_yaml_dict: expected class_name {name!r},"
                             f" got {d.get('class_name')!r}")

        got = set(d) - {'class_name'}
        want = set(keys)
        if got != want:
            parts = []
            if want - got:
                parts.append(f"missing key(s) {sorted(want - got)}")
            if got - want:
                parts.append(f"unexpected key(s) {sorted(got - want)}")
            # The root keys of a pipeline file, met where they do not belong: say where they do.
            root = (got - want) & {'nt_unpadded', 'nt_postpadding', 'detrender_nt_node', 'detrender_nfreq_intervals', 'seed'}
            if root:
                parts.append(f"({sorted(root)} belong at the root of a pipeline file, see ChimePipelineConfig)")
            if (got - want) & {'nt_node', 'nfreq_intervals', 'nt_lookback'}:
                parts.append("(the splines of the detrender are given once, by the keys 'detrender_nt_node' and"
                             " 'detrender_nfreq_intervals' at the root of a pipeline file, see ChimePipelineConfig)")
            if 'prelude_timescale' in (got - want):
                parts.append("(delete the line with 'prelude_timescale': every transform computes it from its other parameters)")
            raise ValueError(f"{name}.from_yaml_dict: " + ", ".join(parts))

    def __repr__(self):
        return f'{type(self).__name__}({self._repr_geometry()})'

    def _repr_geometry(self):
        s = f'nt_unpadded={self.nt_unpadded}, nt_postpadding={self.nt_postpadding}'
        if not self.is_initialized:
            return s + ', not initialized'
        return f'nbeams={self.nbeams}, nfreq={self.nfreq}, nfreq_coarse={self.nfreq_coarse}, ' + s


# -------------------------------------------------------------------------------------------------
#
# PipelineContext: owns the arrays that a chain of transforms declares. (PipelineArray has no injections.)


@ksgpu.inject_methods(PipelineContext)
class PipelineContextInjections:
    # No class docstring here: PipelineContext's docstring lives in the pybind11 binding (option 1 in
    # notes/docstrings.md).

    # Save reference to C++ method
    _cpp_poison_for_test = PipelineContext.poison_for_test

    def poison_for_test(self, stream=None):
        """For tests: fills scratch and globals with bytes 0xff, i.e. NaN for floating-point arrays.

        This is to detect a transform that reads what it hasn't written. The pstate arrays are not touched.
        Asynchronous on ``stream`` (default: the current cupy stream)."""
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        self._cpp_poison_for_test(stream.ptr)


# -------------------------------------------------------------------------------------------------
#
# The two compute kernels. Unlike everything else in this file these are NOT transforms:
# they do not subclass PipelineTransform and a Pipeline cannot run them. They are the pieces the
# clippers are built from, exposed to python because the unit tests rebuild a clipper out of
# them and compare. Each injection gives launch() and launch_masked() a stream=None default
# meaning "the current cupy stream", since the C++ signature takes a raw stream pointer, and
# lets the caller pass None for an array that it does not need (out_w, scratch).


@ksgpu.inject_methods(GpuWiDownsamplingKernel)
class GpuWiDownsamplingKernelInjections:
    # No class docstring here: GpuWiDownsamplingKernel's docstring lives in the pybind11
    # binding (option 1 in notes/docstrings.md); this injector adds a stream
    # argument for launch() and launch_masked().

    # Save references to C++ methods
    _cpp_launch = GpuWiDownsamplingKernel.launch
    _cpp_launch_masked = GpuWiDownsamplingKernel.launch_masked

    def launch(self, out_i, out_w, in_i, in_w, stream=None):
        """GPU kernel launch (async, does not sync stream).

        Parameters
        ----------
        out_i, out_w : cupy.ndarray
            Shape (B, F//Df, T//Dt), or (B, T//Dt, F//Df) if ``transpose``.
            Float32, fully contiguous, on GPU. Fully overwritten.
        in_i, in_w : cupy.ndarray
            Shape (B, F, T), float32, fully contiguous, on GPU. Read only, and
            must not alias the output arrays. ``in_w`` must be >= 0.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()

        self._cpp_launch(out_i, out_w, in_i, in_w, stream.ptr)

    def launch_masked(self, out_i, out_w, in_i, rfi_mask, stream=None):
        """:meth:`launch`, with a bit-packed RFI mask in place of the weights.

        Async, does not sync stream. Equal to :meth:`launch` with weight 1 at good samples and 0 at
        masked ones, bit for bit, except that the intensity at a masked sample can be anything,
        including NaN. Not implemented for ``transpose=True``.

        Parameters
        ----------
        out_i : cupy.ndarray
            Shape (B, F//Df, T//Dt), float32, fully contiguous, on GPU. Fully overwritten.
        out_w : cupy.ndarray or None
            Same shape and type as ``out_i``: the number of good samples in each cell. Pass
            None (or an empty array) if it is not wanted.
        in_i : cupy.ndarray
            Shape (B, F, T), float32, fully contiguous, on GPU. Read only.
        rfi_mask : cupy.ndarray
            Shape (B, nfreq_coarse, T//32), uint32, fully contiguous, on GPU, where ``nfreq_coarse``
            divides F (:func:`~pirate_frb.chimefrb.utils.pack_rfi_mask` has the format). Read
            only.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        if out_w is None:
            # Must BE an array: the ksgpu type caster has no conversion for None.
            out_w = cp.empty((0, 0, 0), dtype=cp.float32)

        self._cpp_launch_masked(out_i, out_w, in_i, rfi_mask, stream.ptr)


@ksgpu.inject_methods(GpuWrmsKernel)
class GpuWrmsKernelInjections:
    # No class docstring here: GpuWrmsKernel's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md); this injector adds a stream argument for
    # launch() and launch_masked(), and lets the caller omit the scratch array.

    # Save references to C++ methods
    _cpp_launch = GpuWrmsKernel.launch
    _cpp_launch_masked = GpuWrmsKernel.launch_masked

    def launch(self, mean, var, in_i, in_w, scratch=None, stream=None):
        """GPU kernel launch (async, does not sync stream).

        Parameters
        ----------
        mean, var : cupy.ndarray
            Shape (R,), float32, contiguous, on GPU. Fully overwritten.
        in_i, in_w : cupy.ndarray
            Shape (R, L), float32, fully contiguous, on GPU. Read only, and must not
            alias the outputs. ``in_w`` must be >= 0.
        scratch : cupy.ndarray or None, optional
            Shape ``(self.scratch_nelts(R),)``, float32, on GPU. If None, one is
            allocated here -- convenient for tests, wasteful in a loop, since the
            whole point of the argument is to reuse one allocation across chunks.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        if scratch is None:
            scratch = cp.empty(self.scratch_nelts(in_i.shape[0]), dtype=cp.float32)

        self._cpp_launch(mean, var, in_i, in_w, scratch, stream.ptr)

    def launch_masked(self, mean, var, in_i, rfi_mask, scratch=None, stream=None):
        """:meth:`launch`, with a bit-packed RFI mask in place of the weights.

        Async, does not sync stream. Equal to :meth:`launch` with weight 1 at good samples and 0 at
        masked ones, bit for bit, except that the intensity at a masked sample can be anything,
        including NaN. L must be a multiple of 32.

        Parameters
        ----------
        mean, var : cupy.ndarray
            Shape (R,), float32, contiguous, on GPU. Fully overwritten.
        in_i : cupy.ndarray
            Shape (R, L), float32, fully contiguous, on GPU. Read only.
        rfi_mask : cupy.ndarray
            Shape (R, L//32), uint32, fully contiguous, on GPU
            (:func:`~pirate_frb.chimefrb.utils.pack_rfi_mask` has the format). Read only.
        scratch : cupy.ndarray or None, optional
            As in :meth:`launch`.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        if scratch is None:
            scratch = cp.empty(self.scratch_nelts(in_i.shape[0]), dtype=cp.float32)

        self._cpp_launch_masked(mean, var, in_i, rfi_mask, scratch, stream.ptr)


# -------------------------------------------------------------------------------------------------
#
# The five ported RFI transforms. launch() is inherited from PipelineTransform; what each injection
# adds is the yaml pair every transform has (to_yaml_dict / from_yaml_dict) plus, since all
# five have a legacy rf_pipelines form, from_json_dict(). utils.py states the interface those
# methods follow. GpuBadChannelMask also wraps its constructor, to normalize the MHz ranges.


def _refuse_clipper_nt_chunk(cls, d):
    """Raise ValueError if a clipper's yaml dict has the key 'nt_chunk'.

    A clipper's yaml form has no 'nt_chunk': its chunk is the whole block it is given. A
    file that carries the key gets a message saying what to do, where check_yaml_keys() would
    only say "unexpected key"."""
    if isinstance(d, dict) and ('nt_chunk' in d):
        raise ValueError(f"{cls.__name__}.from_yaml_dict: got the key 'nt_chunk', which a clipper does"
                         f" not take: its statistics cover the whole block it is given (nt_padded"
                         f" samples), and the block length is the file's root key 'nt_unpadded'. Delete"
                         f" the key from every clipper, and put 'nt_unpadded: <the clippers' nt_chunk>'"
                         f" at the root of the file if it is not there")


def _clipper_nt_chunk_from_json(cls, d, nt_unpadded):
    """Check that the legacy json 'nt_chunk' of a clipper is the block.

    It must be 0 (the whole block) or the block length, nt_unpadded: a clipper's statistics
    cover one block (with its postpadding, if any)."""
    if d['nt_chunk'] not in (0, nt_unpadded):
        raise ValueError(f"{cls.__name__}.from_json_dict: the legacy clipper has nt_chunk={d['nt_chunk']},"
                         f" but the chain is being built at nt_unpadded={nt_unpadded}; a clipper's"
                         f" chunk is the block (nt_chunk 0, or equal to nt_unpadded)")


# The yaml keys of GpuBadChannelMask, which are also its constructor's argument names after
# 'params'.
BADCHANNEL_MASK_YAML_KEYS = ('mask_ranges',)


def _as_range_list(mask_ranges):
    """A list of (float, float) pairs, from any sequence of pairs.

    A numpy (n, 2) array is fine too. Anything else gets a clear error."""
    ranges = []
    for r in mask_ranges:
        r = tuple(r)
        if len(r) != 2:
            raise ValueError(f'GpuBadChannelMask: expected each mask range to be a (lo, hi) pair, got {r!r}')
        ranges.append((float(r[0]), float(r[1])))
    return ranges


@ksgpu.inject_methods(GpuBadChannelMask)
class GpuBadChannelMaskInjections:
    # No class docstring here: GpuBadChannelMask's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform; this
    # injector normalizes the constructor's range arguments, and adds the yaml and
    # legacy-json methods (utils.py).

    # Save references to C++ methods
    _cpp_init = GpuBadChannelMask.__init__

    def __init__(self, params, mask_ranges, warps_per_block=4):
        """Create a GpuBadChannelMask.

        Parameters
        ----------
        params : PipelineTransformParams
            The channels that are masked are those of the RFI mask, over all ``nt_padded`` samples.
        mask_ranges : sequence of (lo, hi) pairs
            Frequency ranges to mask, in MHz, each with lo < hi, in any order. Parts outside the
            band of the dedispersion config are ignored. A numpy array of shape (n, 2) is fine.
        warps_per_block : int, optional
            Performance knob, 4, 8, 16 or 32, which must not change the result. See
            :meth:`time_selected`.
        """
        self._cpp_init(params, _as_range_list(mask_ranges), int(warps_per_block))

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``).

        It has the class name and ``mask_ranges``, in MHz as given to the constructor."""
        return {'class_name': 'GpuBadChannelMask',
                'mask_ranges': [[float(lo), float(hi)] for (lo, hi) in self.mask_ranges]}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`)."""
        cls.check_yaml_keys(d, BADCHANNEL_MASK_YAML_KEYS)
        return cls(params, d['mask_ranges'])

    @classmethod
    def from_json_dict(cls, d, params):
        """From the legacy rf_pipelines json element (``class_name: badchannel_mask``).

        A nonempty ``mask_path`` (a file of extra ranges) is not supported. (The legacy json doesn't
        have the band. See :func:`~pirate_frb.chimefrb.utils.legacy_chain_from_json`.)
        """
        check_json_keys(d, 'badchannel_mask', ['mask_ranges', 'mask_path'])
        if d['mask_path']:
            raise NotImplementedError(f"GpuBadChannelMask.from_json_dict: mask_path={d['mask_path']!r}"
                                      f" (a file of extra ranges) is not supported; only 'mask_ranges' is")
        return cls(params, d['mask_ranges'])


# The yaml keys of GpuIntensityClipper, which are also its constructor's argument names after
# 'params'.
INTENSITY_CLIPPER_YAML_KEYS = ('axis', 'sigma', 'niter', 'iter_sigma', 'Df', 'Dt', 'two_pass')


@ksgpu.inject_methods(GpuIntensityClipper)
class GpuIntensityClipperInjections:
    # No class docstring here: GpuIntensityClipper's docstring lives in the pybind11
    # binding (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform;
    # this injector adds the yaml and legacy-json methods (utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``): the class name and the semantic parameters.

        The parameters are ``axis`` as 'freq'/'time'/'none', ``sigma``, ``niter``,
        ``iter_sigma``, ``Df``, ``Dt`` and ``two_pass``."""
        return {'class_name': 'GpuIntensityClipper',
                'axis': self.axis, 'sigma': float(self.sigma),
                'niter': int(self.niter), 'iter_sigma': float(self.iter_sigma),
                'Df': int(self.Df), 'Dt': int(self.Dt), 'two_pass': bool(self.two_pass)}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`).

        Raises an exception on an ``nt_chunk`` key, with a message."""
        _refuse_clipper_nt_chunk(cls, d)
        cls.check_yaml_keys(d, INTENSITY_CLIPPER_YAML_KEYS)
        return cls(params, d['axis'], d['sigma'],
                   d['Df'], d['Dt'], d['niter'], d['iter_sigma'], d['two_pass'])

    @classmethod
    def from_json_dict(cls, d, params):
        """From the legacy rf_pipelines json element (``class_name: intensity_clipper``).

        Applies the legacy convention that ``iter_sigma == 0`` means ``sigma``. The element's
        ``nt_chunk`` must be 0 (the whole block) or ``nt_unpadded``, and is then dropped: the
        clipper's chunk is the block."""
        check_json_keys(d, 'intensity_clipper',
                        ['axis', 'sigma', 'niter', 'iter_sigma', 'Df', 'Dt', 'two_pass', 'nt_chunk'])
        _clipper_nt_chunk_from_json(cls, d, params.nt_unpadded)
        iter_sigma = d['iter_sigma'] if d['iter_sigma'] else d['sigma']
        return cls(params, axis_from_json(d['axis']), d['sigma'],
                   d['Df'], d['Dt'], d['niter'], iter_sigma, d['two_pass'])


# The yaml keys of GpuStdDevClipper, which are also its constructor's argument names after
# 'params'.
STD_DEV_CLIPPER_YAML_KEYS = ('axis', 'sigma', 'Df', 'Dt', 'two_pass')


@ksgpu.inject_methods(GpuStdDevClipper)
class GpuStdDevClipperInjections:
    # No class docstring here: GpuStdDevClipper's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform; this
    # injector adds the yaml and legacy-json methods (utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``): the class name and the semantic parameters.

        The parameters are ``axis`` as 'freq'/'time', ``sigma``, ``Df``, ``Dt`` and
        ``two_pass``."""
        return {'class_name': 'GpuStdDevClipper',
                'axis': self.axis, 'sigma': float(self.sigma),
                'Df': int(self.Df), 'Dt': int(self.Dt), 'two_pass': bool(self.two_pass)}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`).

        Raises an exception on an ``nt_chunk`` key, with a message."""
        _refuse_clipper_nt_chunk(cls, d)
        cls.check_yaml_keys(d, STD_DEV_CLIPPER_YAML_KEYS)
        return cls(params, d['axis'], d['sigma'],
                   d['Df'], d['Dt'], d['two_pass'])

    @classmethod
    def from_json_dict(cls, d, params):
        """From the legacy rf_pipelines json element (``class_name: std_dev_clipper``).

        The element's ``nt_chunk`` must be 0 (the whole block) or ``nt_unpadded``, and is then
        dropped: the clipper's chunk is the block."""
        check_json_keys(d, 'std_dev_clipper', ['axis', 'sigma', 'Df', 'Dt', 'two_pass', 'nt_chunk'])
        _clipper_nt_chunk_from_json(cls, d, params.nt_unpadded)
        return cls(params, axis_from_json(d['axis']), d['sigma'],
                   d['Df'], d['Dt'], d['two_pass'])


# The yaml keys of GpuPolynomialDetrender: its constructor's argument names after
# 'params', plus 'axis', which the old json carries and which must be 'time' (the only axis
# this class implements; ReferencePolynomialDetrender also does 'freq').
POLYNOMIAL_DETRENDER_YAML_KEYS = ('polydeg', 'epsilon', 'nt_chunk', 'axis')


@ksgpu.inject_methods(GpuPolynomialDetrender)
class GpuPolynomialDetrenderInjections:
    # No class docstring here: GpuPolynomialDetrender's docstring lives in the pybind11
    # binding (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform;
    # this injector adds the yaml and legacy-json methods (utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``).

        It has the class name, ``polydeg``, ``epsilon``, ``nt_chunk``, and ``axis: time``."""
        return {'class_name': 'GpuPolynomialDetrender', 'polydeg': int(self.polydeg),
                'epsilon': float(self.epsilon), 'nt_chunk': int(self.nt_chunk), 'axis': 'time'}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`)."""
        cls.check_yaml_keys(d, POLYNOMIAL_DETRENDER_YAML_KEYS)
        if d['axis'] != 'time':
            raise ValueError(f"GpuPolynomialDetrender.from_yaml_dict: axis={d['axis']!r}, but this class"
                             f" implements axis 'time' only (ReferencePolynomialDetrender also does 'freq')")
        return cls(params, d['polydeg'], d['epsilon'], d['nt_chunk'])

    @classmethod
    def from_json_dict(cls, d, params):
        """From the legacy rf_pipelines json element (``class_name: polynomial_detrender``).

        In the element, ``polydeg`` is written as a double, and ``nt_chunk == 0`` means the whole
        block (here ``nt_padded``, the block the detrender sees)."""
        check_json_keys(d, 'polynomial_detrender', ['axis', 'polydeg', 'epsilon', 'nt_chunk'])
        if axis_from_json(d['axis']) != 'time':
            raise ValueError(f"GpuPolynomialDetrender.from_json_dict: axis={d['axis']!r}, but this class"
                             f" implements axis 'time' only (ReferencePolynomialDetrender also does 'freq')")
        polydeg = d['polydeg']
        if int(polydeg) != polydeg:
            raise ValueError(f"GpuPolynomialDetrender.from_json_dict: polydeg={polydeg!r} is not an integer")
        nt_chunk = d['nt_chunk'] if d['nt_chunk'] else (params.nt_unpadded + params.nt_postpadding)
        return cls(params, int(polydeg), d['epsilon'], nt_chunk)


# The yaml keys of GpuSplineDetrender: its constructor's argument names after 'params',
# plus 'axis', which the old json carries and which must be 'freq' (the only axis this class
# implements).
SPLINE_DETRENDER_YAML_KEYS = ('nbins', 'epsilon', 'axis')


@ksgpu.inject_methods(GpuSplineDetrender)
class GpuSplineDetrenderInjections:
    # No class docstring here: GpuSplineDetrender's docstring lives in the pybind11
    # binding (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform;
    # this injector adds the yaml and legacy-json methods (utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``).

        It has the class name, ``nbins``, ``epsilon``, and ``axis: freq``."""
        return {'class_name': 'GpuSplineDetrender', 'nbins': int(self.nbins),
                'epsilon': float(self.epsilon), 'axis': 'freq'}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`)."""
        cls.check_yaml_keys(d, SPLINE_DETRENDER_YAML_KEYS)
        if d['axis'] != 'freq':
            raise ValueError(f"GpuSplineDetrender.from_yaml_dict: axis={d['axis']!r}, but this class"
                             f" implements axis 'freq' only (as did the old code)")
        return cls(params, d['nbins'], d['epsilon'])

    @classmethod
    def from_json_dict(cls, d, params):
        """From the legacy rf_pipelines json element (``class_name: spline_detrender``).

        The element's ``nt_chunk`` is a processing granularity with no effect on the result (the
        fit is per time sample), and is ignored."""
        check_json_keys(d, 'spline_detrender', ['axis', 'nbins', 'epsilon', 'nt_chunk'])
        if axis_from_json(d['axis']) != 'freq':
            raise ValueError(f"GpuSplineDetrender.from_json_dict: axis={d['axis']!r}, but this class"
                             f" implements axis 'freq' only (as did the old code)")
        if d['nt_chunk'] < 0:
            raise ValueError(f"GpuSplineDetrender.from_json_dict: nt_chunk={d['nt_chunk']} < 0")
        return cls(params, d['nbins'], d['epsilon'])


# -------------------------------------------------------------------------------------------------
#
# GpuNestedBoxClipper: not a port, so it has no legacy json form. The injection adds the yaml pair.


# The yaml keys of GpuNestedBoxClipper, which are also its constructor's argument names after
# 'params'.
NESTED_BOX_CLIPPER_YAML_KEYS = ('outer', 'inner', 'sigma', 'lags', 'memory')


@ksgpu.inject_methods(GpuNestedBoxClipper)
class GpuNestedBoxClipperInjections:
    # No class docstring here: GpuNestedBoxClipper's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform.

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``).

        It has the class name, ``outer``, ``inner``, ``sigma``, ``lags`` and ``memory``."""
        return {'class_name': 'GpuNestedBoxClipper',
                'outer': [int(n) for n in self.outer], 'inner': [int(n) for n in self.inner],
                'sigma': float(self.sigma),
                'lags': None if (self.lags is None) else [int(l) for l in self.lags],
                'memory': None if (self.memory is None) else [float(x) for x in self.memory]}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`).

        All keys are required."""
        cls.check_yaml_keys(d, NESTED_BOX_CLIPPER_YAML_KEYS)
        return cls(params, *(d[k] for k in NESTED_BOX_CLIPPER_YAML_KEYS))


# -------------------------------------------------------------------------------------------------
#
# JointFitTransform: the base class of the transforms with a joint spline fit. A subclass only adds the names of its yaml keys.
# Its constructor is C++, and so are all checks of the arguments.


@ksgpu.inject_methods(JointFitTransform)
class JointFitTransformInjections:
    # No class docstring here: JointFitTransform's docstring lives in the pybind11 binding (option 1 in notes/docstrings.md).

    # Save references to C++ methods
    _cpp_launch_for_test = JointFitTransform.launch_for_test
    _cpp_launch_timed = JointFitTransform.launch_timed

    # The parameters of a subclass in its yaml form. These are also the names of its constructor's arguments after 'params', and of its
    # attributes.
    yaml_keys = ()

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``): the class name and the parameters.

        It is without what is in ``params``, and without ``settings``."""
        return {'class_name': type(self).__name__, **{k: getattr(self, k) for k in self.yaml_keys}}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`).

        Every key is required."""
        name = cls.__name__
        if 'mask_if_unconverged' in d:
            raise ValueError(f"{name}: the parameter 'mask_if_unconverged' no longer exists: please delete this line from the yaml"
                             " file. A block whose fit fails is now always treated as fully masked, as with 'true'.")
        cls.check_yaml_keys(d, cls.yaml_keys)
        for k in cls.yaml_keys:
            if isinstance(d[k], bool):          # C++ would take True as 1
                raise TypeError(f'{name}.from_yaml_dict: {k} is not a boolean parameter, got {d[k]}')
        return cls(params, **{k: d[k] for k in cls.yaml_keys})

    def launch_for_test(self, intensity, rfi_mask, ctx, *, force_fail=None, stream=None):
        """FOR TESTS: :meth:`launch`, which also returns intermediate results.

        They are a dict of new cupy arrays. The C++ header of the class lists them, at ``launch_fits()``.

        ``force_fail``, an integer array with the shape of the counters, treats a fit as failed where it is nonzero. The counters
        do not count it."""
        import cupy as cp
        if stream is None:
            stream = cp.cuda.get_current_stream()
        force_fail = cp.zeros((0,), dtype=cp.int32) if (force_fail is None) else cp.asarray(force_fail, dtype=cp.int32)
        return self._cpp_launch_for_test(intensity, rfi_mask, ctx, stream.ptr, force_fail)

    def launch_timed(self, intensity, rfi_mask, ctx, stream=None):
        """FOR TIMING: :meth:`launch`, then waits for the GPU. Returns a dict, {name of the stage: milliseconds}."""
        import cupy as cp
        if stream is None:
            stream = cp.cuda.get_current_stream()
        return dict(self._cpp_launch_timed(intensity, rfi_mask, ctx, stream.ptr))


@ksgpu.inject_methods(JointDetrender)
class JointDetrenderInjections:
    yaml_keys = ('weights',)


@ksgpu.inject_methods(MaskFillingJointDetrender)
class MaskFillingJointDetrenderInjections:
    yaml_keys = ('variance_timescale', 'reweighting_timescale', 'mask_fill_variance_floor')


@ksgpu.inject_methods(CautiousVarianceEstimator)
class CautiousVarianceEstimatorInjections:
    yaml_keys = ('variance_timescale', 'variance_correction')


@ksgpu.inject_methods(CautiousDetrender)
class CautiousDetrenderInjections:
    yaml_keys = ('n_out_timescale', 'mask_fill_variance_floor', 'spectral_index')


# -------------------------------------------------------------------------------------------------
#
# BonsaiMaskFiller: fills the mask with noise.


# The yaml keys of BonsaiMaskFiller, which are also its constructor's argument names after 'params'.
BONSAI_MASK_FILLER_YAML_KEYS = ('variance_timescale', 'reweighting_timescale')


@ksgpu.inject_methods(BonsaiMaskFiller)
class BonsaiMaskFillerInjections:
    # No class docstring here: BonsaiMaskFiller's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform; this injector
    # adds the yaml methods (utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``): the class name and the two timescales."""
        return {'class_name': 'BonsaiMaskFiller', 'variance_timescale': float(self.variance_timescale),
                'reweighting_timescale': float(self.reweighting_timescale)}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`).

        Both keys are required."""
        cls.check_yaml_keys(d, BONSAI_MASK_FILLER_YAML_KEYS)
        return cls(params, *(d[k] for k in BONSAI_MASK_FILLER_YAML_KEYS))


# -------------------------------------------------------------------------------------------------
#
# AspirationalVarianceEstimator: the variance of every channel at every moment, and the weights of the search.


# The yaml keys of AspirationalVarianceEstimator, which are also its constructor's argument names after 'params'.
ASPIRATIONAL_VARIANCE_ESTIMATOR_YAML_KEYS = ('max_drift', 'max_sigma', 'min_V_local', 'min_V_band', 'alpha')


@ksgpu.inject_methods(AspirationalVarianceEstimator)
class AspirationalVarianceEstimatorInjections:
    # No class docstring here: AspirationalVarianceEstimator's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform; this injector adds
    # the yaml methods (utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``chimefrb.utils``): the class name and the parameters."""
        return {'class_name': 'AspirationalVarianceEstimator',
                **{k: float(getattr(self, k)) for k in ASPIRATIONAL_VARIANCE_ESTIMATOR_YAML_KEYS}}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`).

        Every key is required."""
        cls.check_yaml_keys(d, ASPIRATIONAL_VARIANCE_ESTIMATOR_YAML_KEYS)
        return cls(params, *(d[k] for k in ASPIRATIONAL_VARIANCE_ESTIMATOR_YAML_KEYS))
