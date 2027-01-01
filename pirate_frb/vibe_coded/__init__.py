"""Exploratory code for searching data with pipelines: the pipelines themselves, and new transforms.

Most of it was written with an LLM, and not reviewed line by line. ``pirate_frb.chimefrb``, which has the ports of the old CHIME
FRB search and the programs that search CHIME's saved data, is built on this subpackage. This subpackage doesn't use ``pirate_frb.chimefrb``, and
the rest of pirate uses neither.

A pipeline is a chain of transforms, launched on one chunk of data after another:

- *RFI removal*, inside an ``RfiMaskPipeline``.
- *Detrending*. Some pipelines also fill the RFI mask with noise.
- *The peak finder's weights*, which normalize the dedisperser's output, predicted from the noise of the channels.
- *Dedispersion and peak finding*: ``ChimeDedisperser``.

A yaml file describes a pipeline (``Pipeline``), and a second one, a ``DedispersionConfig``, says which search it is for. Our pipelines are in
``configs/chimefrb/``. They also use transforms from ``pirate_frb.chimefrb``.

A few classes are ports of old CHIME code: ``RfiMaskPipeline``, ``RfiMaskExtractor``, ``GpuWiDownsamplingKernel`` and ``GpuWrmsKernel``.
They are here since pipelines or new transforms need them.

Every transform is a subclass of ``PipelineTransform`` (the interface is stated in
``utils.py``); one written in python subclasses ``PythonTransform``, and the
worked example ``ExamplePythonTransform`` shows how. One that RUNS other transforms
subclasses ``PipelineContainerBase``. Its GPU arrays belong to a ``PipelineContext``.

Where things live: the C++ classes are bound with pybind11, and
their python side (the method injections) is in ``cpp_transforms.py``; each has a numpy reference in its own
``Reference<ClassName>.py``; ``utils.py`` holds the decorator that makes a transform known to the yaml reader, and the yaml file functions.
"""

# cpp_transforms.py holds the python side of the pybind11 classes in this subpackage.
# It applies the injections as an import side effect and re-exports the classes, so it is
# imported first: from here on, these names are the injected classes.
from .cpp_transforms import (PipelineTransform, PipelineTransformParams, GpuNestedBoxClipper, GpuWiDownsamplingKernel, GpuWrmsKernel,
                             JointFitTransform, JointDetrender, CautiousDetrender, IntensityVarianceEstimator,
                             PipelineArray, PipelineContext)

# The fit that the subclasses of JointFitTransform make, as a function of one array.
from .JointSplineFit import JointSplineFitSettings, joint_spline_fit

# PythonTransform, the base class of a transform written in python, is plain python on
# top of PipelineTransform.
from .PythonTransform import PythonTransform
from .ExamplePythonTransform import ExamplePythonTransform

# The pipeline classes, which run transforms. A Pipeline is constructed from a yaml file.
from .PipelineContainerBase import PipelineContainerBase
from .Pipeline import Pipeline
from .RfiMaskPipeline import RfiMaskPipeline

# The transform that marks where a chain's RFI mask is taken, and copies it out.
from .RfiMaskExtractor import RfiMaskExtractor

# The dedisperser, as a transform: runs pirate's GpuDedisperser, with peak-finding weights from an
# earlier transform. It also measures the variance of its output. The function in its
# file, normalized_mean_square(), is not re-exported: import it from pirate_frb.vibe_coded.ChimeDedisperser.
from .ChimeDedisperser import ChimeDedisperser

# The weights of the data in the search, from the noise variance of every channel.
from .AspirationalDataWeights import AspirationalDataWeights

# Two ways to normalize the dedisperser's output: transforms that predict the output's variance from the noise level of every
# channel of the input, which an earlier transform has chosen. The second one is for a detrender whose fit has a different weight in every
# channel. It needs two data files, in the directory data/.
from .CautiousSnrmapWeights import CautiousSnrmapWeights
from .AspirationalSnrmapWeights import AspirationalSnrmapWeights

# The variance of the dedisperser's output, with a detrender in front of the dedisperser: what the two transforms above are built on. The
# variance map without a detrender is in pirate_frb.varmap.
from .DetrendedVarianceMap import DetrendedVarianceMap
from .DetrenderLossTable import DetrenderLossTable

# The numpy references. What those with a joint spline fit share (the splines, the exact
# fits, and one chunk of a transform) is in ReferenceJointSplineFit.py. It is not re-exported, and neither are the
# standalone functions in these files.
from .ReferenceWiDownsamplingKernel import ReferenceWiDownsamplingKernel
from .ReferenceWrmsKernel import ReferenceWrmsKernel
from .ReferenceNestedBoxClipper import ReferenceNestedBoxClipper
from .ReferenceJointDetrender import ReferenceJointDetrender
from .ReferenceCautiousDetrender import ReferenceCautiousDetrender
from .ReferenceIntensityVarianceEstimator import ReferenceIntensityVarianceEstimator
from .ReferenceAspirationalSnrmapWeights import ReferenceAspirationalSnrmapWeights

# Nothing from utils.py is re-exported (register_transform, pack_rfi_mask, ...): import from pirate_frb.vibe_coded.utils.
