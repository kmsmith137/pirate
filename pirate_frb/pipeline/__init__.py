"""Pipelines: chains of transforms, launched on one chunk of GPU data after another.

A pipeline can be anything from RFI removal to a whole FRB search. Each transform gets an intensity array and its RFI mask, for a batch of beams,
and modifies them in place, or computes something from them. Transforms can also pass other arrays to each other.

- ``Pipeline`` has a list of transforms, and is usually read from a yaml file.
- ``RfiMaskPipeline``, an element of a ``Pipeline``, runs transforms at the coarser frequency resolution of the RFI mask, which makes RFI
  removal much cheaper.
- ``PipelineContext`` owns the GPU arrays, and keeps the batches of beams apart. Its docstring shows how to run a pipeline.
- ``PipelineTransform`` is the base class of every transform. One written in python subclasses ``PythonTransform``, and the worked
  example ``ExamplePythonTransform`` shows how.
- ``PipelineDedisperser`` is a transform that runs pirate's ``GpuDedisperser``, at the end of a search.
- ``RfiMaskExtractor`` is a transform that marks where in a pipeline the RFI mask is taken.

Nearly all transforms are in two other subpackages: ``pirate_frb.vibe_coded`` and ``pirate_frb.chimefrb``. They are built on this one.

Most classes are C++ (``include/pirate/Pipeline*.hpp``, ``RfiMaskPipeline.hpp``), and their python methods are added in a file with the name of the class.
Nothing from ``utils.py`` is re-exported (``register_transform``, ``pack_rfi_mask``, ...): import from ``pirate_frb.pipeline.utils``.
See ``notes/pipeline.md``.
"""

from .PipelineTransform import PipelineTransform, PipelineTransformParams
from .PipelineContext import PipelineContext
from .Pipeline import Pipeline
from .RfiMaskPipeline import RfiMaskPipeline
from .PipelineDedisperser import PipelineDedisperser
from .PythonTransform import PythonTransform
from .ExamplePythonTransform import ExamplePythonTransform
from .RfiMaskExtractor import RfiMaskExtractor

# No python methods are added to this class.
from ..pirate_pybind11 import PipelineArray
