"""The python side of the pybind11-bound classes in pirate_frb.vibe_coded, in one file.

The classes themselves are C++ (include/pirate/vibe_coded/*.hpp), bound with pybind11 in
src_pybind11/pirate_pybind11_vibe_coded.cpp. This module adds the python-side methods each one
needs, with ksgpu.inject_methods, and re-exports them: a default for the CUDA stream (the current
cupy stream), the yaml methods of the transforms,
and conversions of constructor arguments. It also registers the transforms that a yaml file can name (@register_transform).
What all transforms share is in the first section (PipelineTransform).

The numpy reference for each class -- which is the interesting code, and much longer -- is in its own
Reference<ClassName>.py.

pirate_frb/vibe_coded/__init__.py imports this module before anything else in the subpackage, so
the injections are in place whichever submodule a caller imports first (importing any submodule
runs __init__.py first). Import these classes from pirate_frb.vibe_coded, or from here -- never
from pirate_frb.pirate_pybind11, which hands back the same class objects but does not guarantee
that the injections have run. (The class Pipeline has its injections in Pipeline.py, since they are longer.)
"""

import contextlib

import ksgpu

from ..pirate_pybind11 import (CautiousDetrender, GpuNestedBoxClipper, GpuWiDownsamplingKernel, GpuWrmsKernel, IntensityVarianceEstimator,
                               JointDetrender, JointFitTransform, PipelineArray, PipelineContext, PipelineTransform, PipelineTransformParams,
                               RfiMaskPipeline)
from .utils import register_transform, transforms_from_yaml_list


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
# PipelineTransform: the base class of every transform, C++ or python. Everything it
# gains here is inherited by every class further down.


@ksgpu.inject_methods(PipelineTransform)
class PipelineTransformInjections:
    """Base class of every transform, which is anything that a pipeline can run.

    The pipelines are :class:`Pipeline` and :class:`RfiMaskPipeline`.

    A transform processes one chunk of data after another: an intensity array of shape
    (nbeams, nfreq, nt_padded) and its RFI mask, in place, on the GPU, through :meth:`launch`,
    which makes some checks and then runs the transform's computation. Which of the
    two arrays a transform modifies is stated in its class docstring.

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

    - There is one frequency zone.
    - ``time_samples_per_chunk == nt_unpadded``.

    The transforms inside an :class:`RfiMaskPipeline` get another plan than the others, whose config has
    ``zone_nfreq = zone_nfreq_coarse``.

    **A chunk** is the pipeline's unit of time, as in the rest of pirate: ``nt_unpadded`` new samples, which is
    ``time_samples_per_chunk`` of the dedispersion config (4096 samples, about 4 seconds, in our CHIME pipelines).

    The arrays are longer. Their time axis has two parts: the chunk, then ``nt_postpadding`` samples of the data that
    follow it (the "postpadding", which is not a part of the chunk), so ``nt_padded = nt_unpadded + nt_postpadding``.
    The chain sees the postpadding as context. A driver that runs a chain on a stream of chunks keeps the chain's output
    for the chunk only, and the postpadding comes again at the start of the next chunk. Most transforms treat all
    ``nt_padded`` samples alike. With ``nt_postpadding = 0`` the two lengths are the same.

    The two arrays belong to a :class:`PipelineContext`, ``ctx``, like all others: workspace (scratch), state that is
    kept from one chunk to the next (pstate), and named arrays that one transform passes to later ones
    (globals). A transform declares the arrays that it needs in :meth:`initialize_inner`, with the methods
    :meth:`create_array` and :meth:`attach_global`. So a transform belongs to the one context that is constructed from its chain.

    The context also says which chunk and which beams it is: ``ctx.beam_ids``, and ``ctx.t0``, the absolute index
    (counted from FPGA count 0) of the time sample ``intensity[..., 0]``, the first of the chunk.
    (Postpadding sample j is then ``t0 + nt_unpadded + j``, the index the next chunk gives it.)
    And ``ctx.ichunk`` counts the chunks 0, 1, 2, ..., from the start of the stream, and ``ctx.ibatch`` the batches of a chunk.

    **Batches.** One transform processes all beams of a GPU, in batches: each launch is for one chunk and one batch, and the chunk is
    repeated for every batch. A batch can start on another CUDA stream, before the GPU has finished the batch before. The context
    keeps the batches apart, and orders them where necessary (see :class:`PipelineContext`). So most transforms can ignore
    that there are batches, if they follow three rules:

    1. All state is in the context. What a transform remembers from one chunk to the next is in persistent arrays, and its
       attributes are constants after the initialization.
    2. Shapes are per beam, when an array is declared.
    3. ``launch_inner()`` doesn't wait for the GPU. (The result would be right, but all batches would have to wait.)

    A transform that can't follow them must refuse ``nbatches > 1`` in its ``initialize_inner()``. For example, the algorithm of
    :class:`~pirate_frb.chimefrb.BonsaiSnrmapWeights` runs on the CPU, and its state is there. :class:`ChimeDedisperser` has state outside
    of the context, too, but this is in a :class:`~pirate_frb.GpuDedisperser`, which keeps the batches apart itself.

    The RFI mask has one bit per (beam, mask channel, time sample), and a set bit means good
    data (:func:`~pirate_frb.vibe_coded.utils.pack_rfi_mask` has the format). It has ``nfreq_coarse``
    channels, a divisor of ``nfreq``, and each mask channel covers ``nfreq/nfreq_coarse``
    consecutive channels of the intensity. The intensity at a masked sample can be anything,
    NaN included.

    The class is C++ (``include/pirate/vibe_coded/PipelineTransform.hpp``), and so are most transforms. To write one in python,
    subclass :class:`PythonTransform`, not this class; its docstring is the how-to.

    Attributes (read-only):

    - ``params`` (:class:`PipelineTransformParams`) -- the first argument of every transform's constructor. It has the
      parameters that the transforms of a chain have in common.
    - ``nt_unpadded``, ``nt_postpadding`` -- the time samples of a chunk, and those after it, from ``params``: a positive
      multiple of 32, and a multiple of 32 (0 allowed).
    - ``nt_padded`` -- ``nt_unpadded + nt_postpadding``, the arrays' time length.
    - ``is_initialized`` (bool) -- whether the second stage is done.

    These are only known after the initialization, and raise RuntimeError before:

    - ``dedispersion_plan`` -- the :class:`~pirate_frb.DedispersionPlan`. The next seven attributes are from its config.
    - ``nbeams``, ``nfreq``, ``nfreq_coarse`` -- the other dimensions of the two arrays. ``nbeams`` is the number of beams in one launch
      (``beams_per_batch``), and ``nfreq`` is a multiple of ``nfreq_coarse``.
    - ``nbatches`` -- launches per chunk (``beams_per_gpu / beams_per_batch``).
    - ``num_active_batches`` -- how many batches can be in progress on the GPU at the same time.
    - ``dt_sample`` (float) -- the length of a time sample, in seconds.
    - ``freq_range`` (tuple) -- the (lowest, highest) frequency of the band, in MHz. Channel 0 has the HIGHEST frequency.
    - ``cuda_device_id`` -- the CUDA device that was current at the initialization. The transform's
      GPU memory is there, so ``launch()`` must run with that device current (the current
      device is per thread, and a new thread starts on device 0).

    Three attributes are set by the transform itself, in its constructor:

    - ``uses_dedispersion_weights`` (bool) -- True if the transform computes or uses the weights of the search. So the dedispersion config
      must be the one of the search, and not a placeholder. False by default; a container has the logical "or" of its elements.
    - ``uses_dedispersion_kernels`` (bool) -- True if the transform runs dedispersion kernels. So the dedispersion plan must have
      a ring buffer and the parameters of the kernels, for data with the highest frequency first. Then ``uses_dedispersion_weights`` must be True too. False by
      default; a container has the logical "or" of its elements.
    - ``prelude_timescale`` (float, seconds) -- how long the transform needs to settle if it starts with all persistent arrays zero,
      e.g. the time constant of its slowest running average. 0 (the default) if it settles within a chunk. A
      container has the maximum of its elements'. :class:`~pirate_frb.chimefrb.ChimeOfflineDedisperser` runs the chain for twice this time
      before it uses the output (the "prelude"). A real-time driver ignores it.

    And one is set in its :meth:`initialize_inner`:

    - ``resource_tracker`` (ResourceTracker) -- the memory that :meth:`allocate_inner` will allocate. Empty for most transforms. It doesn't count
      the arrays that the transform declares in the context, the tables that it uploads in :meth:`initialize_inner`, or, in a container, the memory of the elements.

    """

    # Save reference to C++ method
    _cpp_launch = PipelineTransform.launch

    def launch(self, ctx):
        """Runs the transform on the current batch of ``ctx``, on the current cupy stream (async; does not sync the stream).

        The driver calls this for the chain, and a container for its elements. Makes some checks, then runs the transform's
        ``launch_inner()``, which works in place on two arrays of the context. It can modify both, or one, or none: its class docstring says which.

        - ``ctx.intensity`` has shape (nbeams, nfreq, nt_padded), float32, C-contiguous, and starts at a multiple of 128 bytes. It can be anything,
          including NaN, where masked.
        - ``ctx.rfi_mask`` has shape (nbeams, nfreq_coarse, nt_padded//32), uint32, C-contiguous
          (:func:`~pirate_frb.vibe_coded.utils.pack_rfi_mask` has the format).

        Parameters
        ----------
        ctx : PipelineContext
            The context that was constructed from this transform, or from the chain that contains it. Launch inside ``with ctx.batch(...):``,
            which makes the right stream current.

        Raises
        ------
        RuntimeError
            If the transform has not been initialized, or with another context; if the current CUDA device is not ``cuda_device_id``; if no batch is
            in progress, or the current stream is not the one of the batch; or if ``ctx.intensity`` is not the array that the
            transform was initialized for (see :meth:`PipelineContext.push_scope`).
        """
        import cupy as cp

        self._cpp_launch(ctx, cp.cuda.get_current_stream().ptr)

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
                parts.append(f"({sorted(root)} belong at the root of a pipeline file, see vibe_coded.Pipeline)")
            if (got - want) & {'nt_node', 'nfreq_intervals', 'nt_lookback'}:
                parts.append("(the splines of the detrender are given once, by the keys 'detrender_nt_node' and"
                             " 'detrender_nfreq_intervals' at the root of a pipeline file, see vibe_coded.Pipeline)")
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

    @contextlib.contextmanager
    def batch(self, ichunk, ibatch, stream=None):
        """Everything that is done with the arrays of a batch is inside ``with ctx.batch(ichunk, ibatch, stream):``

        Makes ``stream`` current, and makes it wait for the last batch with the same beams, which has used the same persistent arrays. The class docstring
        has an example, and the rules for the order and the streams of the batches.

        Parameters
        ----------
        ichunk, ibatch : int
            The next batch: ``divmod(n, nbatches)`` for batch number n = 0, 1, 2, ...
        stream : cupy.cuda.Stream or None, optional
            None means the current stream.

        Raises
        ------
        RuntimeError
            If a rule is broken, and then nothing has happened. Or if there was an exception inside an earlier batch: then the context can't be used
            any more.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        with stream:
            self._begin_batch(ichunk, ibatch, stream.ptr)
            yield
            self._end_batch()       # not reached after an exception


# -------------------------------------------------------------------------------------------------
#
# RfiMaskPipeline: runs other transforms at the resolution of the RFI mask.


@register_transform
@ksgpu.inject_methods(RfiMaskPipeline)
class RfiMaskPipelineInjections:
    # No class docstring here: RfiMaskPipeline's docstring lives in the pybind11 binding (option 1 in notes/docstrings.md).

    def to_yaml_dict(self):
        """``{'class_name': 'RfiMaskPipeline', 'transforms': [...]}``."""
        return {'class_name': 'RfiMaskPipeline', 'transforms': [t.to_yaml_dict() for t in self.transforms]}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`).

        Raises ValueError on a dict with the keys ``Df``, ``Dt`` or ``w_cutoff``, which an
        RfiMaskPipeline does not take, with a message that says what to do."""

        extra = [k for k in ('Df', 'Dt', 'w_cutoff') if (isinstance(d, dict) and (k in d))]
        if extra:
            raise ValueError(f'RfiMaskPipeline.from_yaml_dict: got the key(s) {extra}, which an RfiMaskPipeline'
                             f' does not take: it always downsamples from nfreq to nfreq_coarse channels, and'
                             f' not in time, and its transforms modify the same RFI mask as those outside. Delete'
                             f' these lines from the file. The chain is then the one the file described if'
                             f' Df = nfreq/nfreq_coarse, Dt = 1 and w_cutoff = 0; otherwise it cannot be expressed')

        cls.check_yaml_keys(d, ['transforms'])
        return cls(transforms_from_yaml_list('RfiMaskPipeline', d['transforms'], params))

    def __repr__(self):
        return f'RfiMaskPipeline({self._repr_geometry()}, {len(self.transforms)} transform(s))'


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
            The arrays must be ready on this stream: the launch doesn't wait for other streams.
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
            divides F (:func:`~pirate_frb.vibe_coded.utils.pack_rfi_mask` has the format). Read
            only.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
            The arrays must be ready on this stream: the launch doesn't wait for other streams.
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
            The arrays must be ready on this stream: the launch doesn't wait for other streams.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        if scratch is None:
            with stream:    # so that cupy reuses the memory in the order of this stream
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
            (:func:`~pirate_frb.vibe_coded.utils.pack_rfi_mask` has the format). Read only.
        scratch : cupy.ndarray or None, optional
            As in :meth:`launch`.
        stream : cupy.cuda.Stream or None, optional
            CUDA stream to use. If None, uses current cupy stream.
            The arrays must be ready on this stream: the launch doesn't wait for other streams.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        if scratch is None:
            with stream:    # so that cupy reuses the memory in the order of this stream
                scratch = cp.empty(self.scratch_nelts(in_i.shape[0]), dtype=cp.float32)

        self._cpp_launch_masked(mean, var, in_i, rfi_mask, scratch, stream.ptr)


# -------------------------------------------------------------------------------------------------
#
# GpuNestedBoxClipper, a clipper for the RFI removal. The injection adds the yaml pair that every transform has (to_yaml_dict / from_yaml_dict).
# utils.py states the interface those methods follow.


# The yaml keys of GpuNestedBoxClipper, which are also its constructor's argument names after
# 'params'.
NESTED_BOX_CLIPPER_YAML_KEYS = ('outer', 'inner', 'sigma', 'lags', 'memory')


@register_transform
@ksgpu.inject_methods(GpuNestedBoxClipper)
class GpuNestedBoxClipperInjections:
    # No class docstring here: GpuNestedBoxClipper's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform.

    def to_yaml_dict(self):
        """The yaml form (see ``vibe_coded.utils``).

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
        """The yaml form (see ``vibe_coded.utils``): the class name and the parameters.

        It is without what is in ``params``, and without ``settings``."""
        return {'class_name': type(self).__name__, **{k: getattr(self, k) for k in self.yaml_keys}}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`).

        Every key is required."""
        name = cls.__name__
        if 'mask_if_unconverged' in d:
            raise ValueError(f"{name}: the parameter 'mask_if_unconverged' no longer exists: please delete this line from the yaml"
                             " file. If a fit fails, the chunk and its postpadding are now always treated as fully masked, as with 'true'.")
        cls.check_yaml_keys(d, cls.yaml_keys)
        for k in cls.yaml_keys:
            if isinstance(d[k], bool):          # C++ would take True as 1
                raise TypeError(f'{name}.from_yaml_dict: {k} is not a boolean parameter, got {d[k]}')
        return cls(params, **{k: d[k] for k in cls.yaml_keys})

    def launch_for_test(self, ctx, *, force_fail=None):
        """FOR TESTS: :meth:`launch`, which also returns intermediate results.

        They are a dict of new cupy arrays. The C++ header of the class lists them, at ``launch_fits()``.

        ``force_fail``, an integer array with the shape of the counters, treats a fit as failed where it is nonzero. The counters
        do not count it."""
        import cupy as cp
        force_fail = cp.zeros((0,), dtype=cp.int32) if (force_fail is None) else cp.asarray(force_fail, dtype=cp.int32)
        return self._cpp_launch_for_test(ctx, cp.cuda.get_current_stream().ptr, force_fail)

    def launch_timed(self, ctx):
        """FOR TIMING: :meth:`launch`, then waits for the GPU. Returns a dict, {name of the stage: milliseconds}."""
        import cupy as cp
        return dict(self._cpp_launch_timed(ctx, cp.cuda.get_current_stream().ptr))


@register_transform
@ksgpu.inject_methods(JointDetrender)
class JointDetrenderInjections:
    yaml_keys = ('weights',)


@register_transform
@ksgpu.inject_methods(CautiousDetrender)
class CautiousDetrenderInjections:
    yaml_keys = ('n_out_timescale', 'mask_fill_variance_floor', 'spectral_index')


# -------------------------------------------------------------------------------------------------
#
# IntensityVarianceEstimator: the noise variance of every channel at every moment.


# The yaml keys of IntensityVarianceEstimator, which are also its constructor's argument names after 'params'.
INTENSITY_VARIANCE_ESTIMATOR_YAML_KEYS = ('max_drift', 'max_sigma', 'min_V_local', 'min_V_band')


@register_transform
@ksgpu.inject_methods(IntensityVarianceEstimator)
class IntensityVarianceEstimatorInjections:
    # No class docstring here: IntensityVarianceEstimator's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform; this injector adds
    # the yaml methods (utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``vibe_coded.utils``): the class name and the parameters."""
        return {'class_name': 'IntensityVarianceEstimator',
                **{k: float(getattr(self, k)) for k in INTENSITY_VARIANCE_ESTIMATOR_YAML_KEYS}}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`).

        Every key is required."""
        cls.check_yaml_keys(d, INTENSITY_VARIANCE_ESTIMATOR_YAML_KEYS)
        return cls(params, *(d[k] for k in INTENSITY_VARIANCE_ESTIMATOR_YAML_KEYS))
