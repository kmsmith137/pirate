"""The python side of the transforms in pirate_frb.chimefrb that are C++ classes, in one file.

The classes themselves are C++ (include/pirate/chimefrb/*.hpp), bound with pybind11 in
src_pybind11/pirate_pybind11_chimefrb.cpp. This module adds the yaml methods, with ksgpu.inject_methods, registers the transforms, so that
a yaml file can name them (@register_transform), and re-exports them. What all transforms share, such as launch(), is in
pirate_frb/vibe_coded/cpp_transforms.py.

The numpy reference for each class -- which is the interesting code, and much longer -- is in its own
Reference<ClassName>.py.

pirate_frb/chimefrb/__init__.py imports this module before anything else in the subpackage, so
the injections are in place whichever submodule a caller imports first. Import these classes from pirate_frb.chimefrb, or from here -- never
from pirate_frb.pirate_pybind11, which hands back the same class objects but does not guarantee
that the injections have run.

Not every bound class in the subpackage is here. MsgpackFile and GpuClipperBase have no
injections at all, and __init__.py imports them straight from pirate_frb.pirate_pybind11.
MsgpackReader, ChimeDequantizationKernel and BonsaiMaskFillingKernel are not transforms, and have files of their
own.
"""

import ksgpu

from ..pirate_pybind11 import (BonsaiMaskFiller, CautiousVarianceEstimator, GpuBadChannelMask, GpuIntensityClipper, GpuPolynomialDetrender,
                               GpuSplineDetrender, GpuStdDevClipper, MaskFillingJointDetrender)
from ..vibe_coded import cpp_transforms      # adds the python methods of the base classes, PipelineTransform and JointFitTransform
from ..vibe_coded.utils import register_transform


# -------------------------------------------------------------------------------------------------
#
# The five ported RFI transforms. launch() is inherited from PipelineTransform; what each injection
# adds is the yaml pair every transform has (to_yaml_dict / from_yaml_dict). pirate_frb/vibe_coded/utils.py states the
# interface those methods follow. GpuBadChannelMask also wraps its constructor, to normalize the MHz ranges.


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


@register_transform
@ksgpu.inject_methods(GpuBadChannelMask)
class GpuBadChannelMaskInjections:
    # No class docstring here: GpuBadChannelMask's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform; this
    # injector normalizes the constructor's range arguments, and adds the yaml
    # methods (vibe_coded/utils.py).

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
        """The yaml form (see ``vibe_coded.utils``).

        It has the class name and ``mask_ranges``, in MHz as given to the constructor."""
        return {'class_name': 'GpuBadChannelMask',
                'mask_ranges': [[float(lo), float(hi)] for (lo, hi) in self.mask_ranges]}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`~pirate_frb.vibe_coded.PipelineTransformParams`)."""
        cls.check_yaml_keys(d, BADCHANNEL_MASK_YAML_KEYS)
        return cls(params, d['mask_ranges'])



# The yaml keys of GpuIntensityClipper, which are also its constructor's argument names after
# 'params'.
INTENSITY_CLIPPER_YAML_KEYS = ('axis', 'sigma', 'niter', 'iter_sigma', 'Df', 'Dt', 'two_pass')


@register_transform
@ksgpu.inject_methods(GpuIntensityClipper)
class GpuIntensityClipperInjections:
    # No class docstring here: GpuIntensityClipper's docstring lives in the pybind11
    # binding (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform;
    # this injector adds the yaml methods (vibe_coded/utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``vibe_coded.utils``): the class name and the semantic parameters.

        The parameters are ``axis`` as 'freq'/'time'/'none', ``sigma``, ``niter``,
        ``iter_sigma``, ``Df``, ``Dt`` and ``two_pass``."""
        return {'class_name': 'GpuIntensityClipper',
                'axis': self.axis, 'sigma': float(self.sigma),
                'niter': int(self.niter), 'iter_sigma': float(self.iter_sigma),
                'Df': int(self.Df), 'Dt': int(self.Dt), 'two_pass': bool(self.two_pass)}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`~pirate_frb.vibe_coded.PipelineTransformParams`)."""
        cls.check_yaml_keys(d, INTENSITY_CLIPPER_YAML_KEYS)
        return cls(params, d['axis'], d['sigma'],
                   d['Df'], d['Dt'], d['niter'], d['iter_sigma'], d['two_pass'])



# The yaml keys of GpuStdDevClipper, which are also its constructor's argument names after
# 'params'.
STD_DEV_CLIPPER_YAML_KEYS = ('axis', 'sigma', 'Df', 'Dt', 'two_pass')


@register_transform
@ksgpu.inject_methods(GpuStdDevClipper)
class GpuStdDevClipperInjections:
    # No class docstring here: GpuStdDevClipper's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform; this
    # injector adds the yaml methods (vibe_coded/utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``vibe_coded.utils``): the class name and the semantic parameters.

        The parameters are ``axis`` as 'freq'/'time', ``sigma``, ``Df``, ``Dt`` and
        ``two_pass``."""
        return {'class_name': 'GpuStdDevClipper',
                'axis': self.axis, 'sigma': float(self.sigma),
                'Df': int(self.Df), 'Dt': int(self.Dt), 'two_pass': bool(self.two_pass)}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`~pirate_frb.vibe_coded.PipelineTransformParams`)."""
        cls.check_yaml_keys(d, STD_DEV_CLIPPER_YAML_KEYS)
        return cls(params, d['axis'], d['sigma'],
                   d['Df'], d['Dt'], d['two_pass'])



# The yaml keys of GpuPolynomialDetrender: its constructor's argument names after
# 'params', plus 'axis', which must be 'time' (the only axis
# this class implements; ReferencePolynomialDetrender also does 'freq').
POLYNOMIAL_DETRENDER_YAML_KEYS = ('polydeg', 'epsilon', 'nt_window', 'axis')


@register_transform
@ksgpu.inject_methods(GpuPolynomialDetrender)
class GpuPolynomialDetrenderInjections:
    # No class docstring here: GpuPolynomialDetrender's docstring lives in the pybind11
    # binding (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform;
    # this injector adds the yaml methods (vibe_coded/utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``vibe_coded.utils``).

        It has the class name, ``polydeg``, ``epsilon``, ``nt_window``, and ``axis: time``."""
        return {'class_name': 'GpuPolynomialDetrender', 'polydeg': int(self.polydeg),
                'epsilon': float(self.epsilon), 'nt_window': int(self.nt_window), 'axis': 'time'}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`~pirate_frb.vibe_coded.PipelineTransformParams`)."""
        cls.check_yaml_keys(d, POLYNOMIAL_DETRENDER_YAML_KEYS)
        if d['axis'] != 'time':
            raise ValueError(f"GpuPolynomialDetrender.from_yaml_dict: axis={d['axis']!r}, but this class"
                             f" implements axis 'time' only (ReferencePolynomialDetrender also does 'freq')")
        return cls(params, d['polydeg'], d['epsilon'], d['nt_window'])



# The yaml keys of GpuSplineDetrender: its constructor's argument names after 'params',
# plus 'axis', which must be 'freq' (the only axis this class
# implements).
SPLINE_DETRENDER_YAML_KEYS = ('nbins', 'epsilon', 'axis')


@register_transform
@ksgpu.inject_methods(GpuSplineDetrender)
class GpuSplineDetrenderInjections:
    # No class docstring here: GpuSplineDetrender's docstring lives in the pybind11
    # binding (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform;
    # this injector adds the yaml methods (vibe_coded/utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``vibe_coded.utils``).

        It has the class name, ``nbins``, ``epsilon``, and ``axis: freq``."""
        return {'class_name': 'GpuSplineDetrender', 'nbins': int(self.nbins),
                'epsilon': float(self.epsilon), 'axis': 'freq'}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`~pirate_frb.vibe_coded.PipelineTransformParams`)."""
        cls.check_yaml_keys(d, SPLINE_DETRENDER_YAML_KEYS)
        if d['axis'] != 'freq':
            raise ValueError(f"GpuSplineDetrender.from_yaml_dict: axis={d['axis']!r}, but this class"
                             f" implements axis 'freq' only (as did the old code)")
        return cls(params, d['nbins'], d['epsilon'])



# -------------------------------------------------------------------------------------------------
#
# BonsaiMaskFiller: fills the mask with noise.


# The yaml keys of BonsaiMaskFiller, which are also its constructor's argument names after 'params'.
BONSAI_MASK_FILLER_YAML_KEYS = ('variance_timescale', 'reweighting_timescale')


@register_transform
@ksgpu.inject_methods(BonsaiMaskFiller)
class BonsaiMaskFillerInjections:
    # No class docstring here: BonsaiMaskFiller's docstring lives in the pybind11 binding
    # (option 1 in notes/docstrings.md). launch() is inherited from PipelineTransform; this injector
    # adds the yaml methods (vibe_coded/utils.py).

    def to_yaml_dict(self):
        """The yaml form (see ``vibe_coded.utils``): the class name and the two timescales."""
        return {'class_name': 'BonsaiMaskFiller', 'variance_timescale': float(self.variance_timescale),
                'reweighting_timescale': float(self.reweighting_timescale)}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`~pirate_frb.vibe_coded.PipelineTransformParams`).

        Both keys are required."""
        cls.check_yaml_keys(d, BONSAI_MASK_FILLER_YAML_KEYS)
        return cls(params, *(d[k] for k in BONSAI_MASK_FILLER_YAML_KEYS))


# -------------------------------------------------------------------------------------------------
#
# Two transforms with a joint spline fit, which also run bonsai's variance estimator. Their base class has the yaml methods, and
# needs the names of the yaml keys.


@register_transform
@ksgpu.inject_methods(MaskFillingJointDetrender)
class MaskFillingJointDetrenderInjections:
    yaml_keys = ('variance_timescale', 'reweighting_timescale', 'mask_fill_variance_floor')


@register_transform
@ksgpu.inject_methods(CautiousVarianceEstimator)
class CautiousVarianceEstimatorInjections:
    yaml_keys = ('variance_timescale', 'variance_correction')
