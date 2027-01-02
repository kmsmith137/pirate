"""The python side of PipelineDedisperser, the dedisperser as a transform: the yaml methods.

The class is C++ (include/pirate/PipelineDedisperser.hpp), bound in src_pybind11/pirate_pybind11_pipeline.cpp, where its docstring is.
"""

import ksgpu

from ..pirate_pybind11 import PipelineDedisperser
from .utils import register_transform


@register_transform
@ksgpu.inject_methods(PipelineDedisperser)
class PipelineDedisperserInjections:
    # No class docstring here: PipelineDedisperser's docstring lives in the pybind11 binding (option 1 in notes/docstrings.md).

    def to_yaml_dict(self):
        """``{'class_name': 'PipelineDedisperser', 'unweighted_dd_variance': True}`` (or False)."""
        return {'class_name': 'PipelineDedisperser', 'unweighted_dd_variance': self.unweighted_dd_variance}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given ``params`` (a :class:`PipelineTransformParams`)."""
        cls.check_yaml_keys(d, ['unweighted_dd_variance'])
        flag = d['unweighted_dd_variance']
        if not isinstance(flag, bool):
            raise ValueError(f'PipelineDedisperser.from_yaml_dict: unweighted_dd_variance must be true or false, got {flag!r}')
        return cls(params, unweighted_dd_variance=flag)
