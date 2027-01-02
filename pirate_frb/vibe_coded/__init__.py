"""Exploratory code for searching data with pipelines: new transforms. (``pirate_frb.pipeline`` says what a pipeline is.)

Most of it was written with an LLM, and not reviewed line by line. It is built on ``pirate_frb.pipeline``. ``pirate_frb.chimefrb``, which has the
ports of the old CHIME FRB search and the programs that search CHIME's saved data, is built on this subpackage. This subpackage doesn't use
``pirate_frb.chimefrb``, and the rest of pirate uses neither.

The transforms, by the steps of a search:

- *RFI removal*: ``GpuNestedBoxClipper``.
- *The noise of the channels*, and the weights of the data that follow from it: ``IntensityVarianceEstimator``, ``AspirationalDataWeights``.
- *Detrending*: ``JointDetrender``, and ``CautiousDetrender``, which also fills the RFI mask with noise.
- *The peak finder's weights*, which normalize the dedisperser's output, predicted from the noise of the channels: ``CautiousSnrmapWeights``,
  ``AspirationalSnrmapWeights``.
- *Dedispersion and peak finding*: ``ChimeDedisperser``.

A yaml file describes a pipeline, and a second one, a ``DedispersionConfig``, says which search it is for. Our pipelines are in
``configs/chimefrb/``. They also use transforms from ``pirate_frb.chimefrb``.

One class is a port of old CHIME code: ``GpuWrmsKernel``. It is here since ``GpuNestedBoxClipper`` needs it.

Where things live: the C++ classes are bound with pybind11, and
their python side (the method injections) is in ``cpp_transforms.py``; each has a numpy reference in its own
``Reference<ClassName>.py``.
"""

# cpp_transforms.py holds the python side of the pybind11 classes in this subpackage.
# It applies the injections as an import side effect and re-exports the classes, so it is
# imported first: from here on, these names are the injected classes.
from .cpp_transforms import GpuNestedBoxClipper, GpuWrmsKernel, JointFitTransform, JointDetrender, CautiousDetrender, IntensityVarianceEstimator

# The fit that the subclasses of JointFitTransform make, as a function of one array.
from .JointSplineFit import JointSplineFitSettings, joint_spline_fit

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
from .ReferenceWrmsKernel import ReferenceWrmsKernel
from .ReferenceNestedBoxClipper import ReferenceNestedBoxClipper
from .ReferenceJointDetrender import ReferenceJointDetrender
from .ReferenceCautiousDetrender import ReferenceCautiousDetrender
from .ReferenceIntensityVarianceEstimator import ReferenceIntensityVarianceEstimator
from .ReferenceAspirationalSnrmapWeights import ReferenceAspirationalSnrmapWeights
