"""The python side of RfiMaskPipeline, which runs other transforms at the resolution of the RFI mask: the yaml methods.

The class is C++ (include/pirate/RfiMaskPipeline.hpp), bound in src_pybind11/pirate_pybind11_pipeline.cpp, where its docstring is.
"""

import ksgpu

from ..pirate_pybind11 import RfiMaskPipeline
from .utils import register_transform, transforms_from_yaml_list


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
