"""The python side of the pybind11-bound classes in pirate_frb.vibe_coded, in one file.

The classes themselves are C++ (include/pirate/vibe_coded/*.hpp), bound with pybind11 in
src_pybind11/pirate_pybind11_vibe_coded.cpp. This module adds the python-side methods each one
needs, with ksgpu.inject_methods, and re-exports them: a default for the CUDA stream (the current
cupy stream), the yaml methods of the transforms,
and conversions of constructor arguments. It also registers the transforms that a yaml file can name (@register_transform).
What all transforms share is in pirate_frb/pipeline/PipelineTransform.py.

The numpy reference for each class -- which is the interesting code, and much longer -- is in its own
Reference<ClassName>.py.

pirate_frb/vibe_coded/__init__.py imports this module before anything else in the subpackage, so
the injections are in place whichever submodule a caller imports first (importing any submodule
runs __init__.py first). Import these classes from pirate_frb.vibe_coded, or from here -- never
from pirate_frb.pirate_pybind11, which hands back the same class objects but does not guarantee
that the injections have run.
"""

import ksgpu

from ..pirate_pybind11 import CautiousDetrender, GpuNestedBoxClipper, GpuWrmsKernel, IntensityVarianceEstimator, JointDetrender, JointFitTransform
from ..pipeline.utils import register_transform


# -------------------------------------------------------------------------------------------------
#
# GpuWrmsKernel. Unlike everything else in this file, this is NOT a transform: it does not subclass PipelineTransform, and a
# Pipeline cannot run it. It is a piece of the clippers, exposed to python because the unit tests rebuild a clipper
# out of such pieces, and compare. The injection gives launch() and launch_masked() a stream=None default
# meaning "the current cupy stream", since the C++ signature takes a raw stream pointer, and
# lets the caller omit the scratch array.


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
            (:func:`~pirate_frb.pipeline.utils.pack_rfi_mask` has the format). Read only.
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
        """The yaml form (see ``pipeline.utils``).

        It has the class name, ``outer``, ``inner``, ``sigma``, ``lags`` and ``memory``."""
        return {'class_name': 'GpuNestedBoxClipper',
                'outer': [int(n) for n in self.outer], 'inner': [int(n) for n in self.inner],
                'sigma': float(self.sigma),
                'lags': None if (self.lags is None) else [int(l) for l in self.lags],
                'memory': None if (self.memory is None) else [float(x) for x in self.memory]}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`~pirate_frb.pipeline.PipelineTransformParams`).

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
        """The yaml form (see ``pipeline.utils``): the class name and the parameters.

        It is without what is in ``params``, and without ``settings``."""
        return {'class_name': type(self).__name__, **{k: getattr(self, k) for k in self.yaml_keys}}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`~pirate_frb.pipeline.PipelineTransformParams`).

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
        """The yaml form (see ``pipeline.utils``): the class name and the parameters."""
        return {'class_name': 'IntensityVarianceEstimator',
                **{k: float(getattr(self, k)) for k in INTENSITY_VARIANCE_ESTIMATOR_YAML_KEYS}}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`~pirate_frb.pipeline.PipelineTransformParams`).

        Every key is required."""
        cls.check_yaml_keys(d, INTENSITY_VARIANCE_ESTIMATOR_YAML_KEYS)
        return cls(params, *(d[k] for k in INTENSITY_VARIANCE_ESTIMATOR_YAML_KEYS))
