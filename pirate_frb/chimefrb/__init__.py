"""Pieces of the old CHIME FRB search, ported to pirate, and new ones.

They are combined into pipelines that search CHIME's saved data.

A pipeline is a chain of transforms, launched on one block of data after another:

- *RFI removal*: GPU ports of the transforms of the old search (each with a numpy reference), and new ones
  (``GpuNestedBoxClipper``, ``GpuJointDetrender``), inside an ``RfiMaskPipeline``.
- *Mask filling*: bonsai's mask filler (``BonsaiMaskFiller``, which runs the kernel
  ``BonsaiMaskFillingKernel``), or a detrender that also fills the mask (``MaskFillingJointDetrender``, not part of the
  old code). They also estimate the noise variance of every channel.
- *Variance estimation* and *detrending*: the cautious and the aspirational pipeline have these two transforms in place of a mask
  filler. They are ``CautiousVarianceEstimator`` and ``CautiousDetrender``, or ``AspirationalVarianceEstimator`` and
  ``WeightedJointDetrender``.
- *The peak finder's weights*: bonsai's running variance estimator (``BonsaiSnrmapWeights``), which normalizes the
  dedisperser's output. Its parts are ``ChimeVarianceRingbuf``, ``ChimeVarianceEstimator``, ``ChimeTransferMatrix`` and
  ``ChimeTreeAdapter``. Or ``CautiousSnrmapWeights`` and ``AspirationalSnrmapWeights``, which compute the weights from the known noise level of
  every channel, for two different detrenders.
- *Dedispersion and peak finding*: ``ChimeDedisperser``.

Three yaml files describe a pipeline (``ChimePipelineConfig``). Those of our pipelines are in ``configs/chimefrb/``, with a
README.

Around the pipelines: a reader for CHIME's msgpack data files (``AssembledChunk`` for one,
``AssembledChunkReader`` for a list); ``ChimePipeline``, which runs a chain on a stream of these; and
``ChimeOfflineDedisperser`` (``pirate_frb cfrb run_acq``), which searches saved data and writes a run directory per
beam (``ChimeRunWriter``, ``ChimeRunReader``). ``BonsaiRunReader`` reads the old pipeline's run
directories, with the accessors ``ChimeRunReader`` has too. ``show_run.py`` reports on a run of
either code (``pirate_frb cfrb show_run``) and ``compare_runs.py`` compares two
(``pirate_frb cfrb compare_runs``), both built on ``run_helpers.py``.

Every transform is a subclass of ``GpuTransform`` (the interface is stated in
``utils.py``); one written in python subclasses ``GpuPythonTransform``, and the
worked example ``ExamplePythonTransform`` shows how. One that RUNS other transforms
subclasses ``GpuContainerBase``, as ``Pipeline`` and ``RfiMaskPipeline`` do.

Where things live: the ported transforms and kernels are C++, bound with pybind11, and
their python side (the method injections) is in ``cpp_transforms.py``, except for the three
classes imported below from files of their own; each has a numpy reference in its own
``Reference<ClassName>.py``; and ``utils.py`` holds the class-name lookup, the legacy-json
tables, and the yaml/json file functions.

See ``notes/chimefrb.md`` for the porting rules this subpackage follows.
"""

# The two pybind11 classes with no method injections. Every other one comes from
# cpp_transforms below.
from ..pirate_pybind11 import AssembledChunk, GpuClipperBase

# cpp_transforms.py holds the python side of every OTHER pybind11 class in this subpackage.
# It applies the injections as an import side effect and re-exports the classes, so it is
# imported first: from here on, these names are the injected classes.
from .cpp_transforms import (GpuTransform, GpuBadChannelMask, GpuIntensityClipper,
                             GpuNestedBoxClipper, GpuPolynomialDetrender, GpuSplineDetrender, GpuStdDevClipper,
                             GpuWiDownsamplingKernel, GpuWrmsKernel, JointFitTransform, GpuJointDetrender,
                             BonsaiMaskFiller, MaskFillingJointDetrender, CautiousVarianceEstimator, CautiousDetrender,
                             AspirationalVarianceEstimator, WeightedJointDetrender,
                             PipelineArray, PipelineContext)

# Three more classes with injections in files of their own, none of them a transform. The reader
# (iteration, the context manager) and the kernel that turns a chunk into the (intensity,
# rfi_mask) pair a chain runs on are steps before a chain; the kernel that fills the masked
# samples with noise is what the transform BonsaiMaskFiller (above) runs.
from .AssembledChunkReader import AssembledChunkReader
from .ChimeDequantizationKernel import ChimeDequantizationKernel
from .BonsaiMaskFillingKernel import BonsaiMaskFillingKernel

# The fit that the subclasses of JointFitTransform make, as a function of one array.
from .JointSplineFit import JointSplineFitSettings, joint_spline_fit

# GpuPythonTransform, the base class of a transform written in python, is plain python on
# top of GpuTransform.
from .GpuPythonTransform import GpuPythonTransform

# The numpy reference for each class above. The standalone functions in those files
# (badchannel_keep, clip_1d, wrms_iterate, ...) are NOT re-exported: import them from the
# module that defines them, e.g. 'from pirate_frb.chimefrb.ReferenceStdDevClipper import
# clip_1d'. They are pieces of the ports, each validated on its own by a spot check, rather
# than part of the transform interface.
from .ReferenceWiDownsamplingKernel import ReferenceWiDownsamplingKernel
from .ReferenceWrmsKernel import ReferenceWrmsKernel
from .ReferenceIntensityClipper import ReferenceIntensityClipper
from .ReferenceStdDevClipper import ReferenceStdDevClipper
from .ReferenceBadChannelMask import ReferenceBadChannelMask
from .ReferenceSplineDetrender import ReferenceSplineDetrender
from .ReferencePolynomialDetrender import ReferencePolynomialDetrender
from .ReferenceBonsaiMaskFillingKernel import ReferenceBonsaiMaskFillingKernel
from .ReferenceNestedBoxClipper import ReferenceNestedBoxClipper

# The numpy reference of the joint time + frequency detrender, GpuJointDetrender: the oracle its
# implementations are tested against. Its basis functions (basis_matrix() and friends) are not
# re-exported either.
from .ReferenceJointDetrender import ReferenceJointDetrender

# The numpy reference of the detrender that also fills the mask: the joint detrender's fits, bonsai's
# variance estimator and simulated noise, combined so that the output does not depend on the mask.
from .ReferenceMaskFillingJointDetrender import ReferenceMaskFillingJointDetrender

# The numpy reference of the running variance per channel: the joint detrender's fit, and bonsai's variance estimator.
from .ReferenceCautiousVarianceEstimator import ReferenceCautiousVarianceEstimator

# The numpy reference of the detrender that uses these variances: a mask fill, every channel scaled to a slowly varying
# variance, and a second detrender with equal weights.
from .ReferenceCautiousDetrender import ReferenceCautiousDetrender

# The numpy reference of the other variance estimator, which follows fast changes of the noise, and computes weights.
from .ReferenceAspirationalVarianceEstimator import ReferenceAspirationalVarianceEstimator

# The numpy reference of the detrender that uses these weights, both in the fit and in its output.
from .ReferenceWeightedJointDetrender import ReferenceWeightedJointDetrender

# The transform that marks where a chain's RFI mask is taken, and copies it out (python, on
# GpuPythonTransform).
from .RfiMaskExtractor import RfiMaskExtractor

# The two pipeline classes that run transforms. Nothing from utils.py is re-exported either
# (read_yaml, transform_from_yaml_dict, YAML_WIDTH, ...): import from pirate_frb.chimefrb.utils.
from .ExamplePythonTransform import ExamplePythonTransform
from .GpuContainerBase import GpuContainerBase
from .Pipeline import Pipeline
from .RfiMaskPipeline import RfiMaskPipeline

# The driver: runs a chain on a stream of AssembledChunks. The results are the chain's globals, and
# one RFI mask per chunk. Not a transform.
from .ChimePipeline import ChimePipeline

# The description of a pipeline (three yaml files), and the chain that it describes.
from .ChimePipelineConfig import ChimePipelineConfig

# Bonsai's running variance estimator, which normalizes the dedisperser's output (python, host
# only): the beam's variance record, and one estimator per tree. The record's entries are
# computed from the mask filler's V and W by variance_record(), which is not re-exported: import
# it from pirate_frb.chimefrb.ChimeVarianceRingbuf.
from .ChimeVarianceRingbuf import ChimeVarianceRingbuf
from .ChimeVarianceEstimator import ChimeVarianceEstimator

# The estimator's transfer matrix T for pirate's trees, and the binned mean square of a tree's
# output that T predicts (the estimator's other input).
from .ChimeTransferMatrix import ChimeTransferMatrix

# The conventions that connect the estimator to pirate's trees: its arguments per tree, and its
# weights and trigger mask in the dedisperser's layout.
from .ChimeTreeAdapter import ChimeTreeAdapter

# The dedisperser, as a transform: one beam through pirate's kernels, with peak-finding weights from an
# earlier transform. It also computes the output variance that the estimator reads. The functions in its
# file (normalized_mean_square(), expand_pf_weights(), ...) are not re-exported: import them from
# pirate_frb.chimefrb.ChimeDedisperser.
from .ChimeDedisperser import ChimeDedisperser

# The running estimator as a transform, before the dedisperser: it computes a block's weights and trigger mask
# before the block is dedispersed, and reads the variance that the dedisperser measured in the
# previous block. The reference does the same outside of a chain, for tests.
from .BonsaiSnrmapWeights import BonsaiSnrmapWeights
from .ReferenceBonsaiSnrmapWeights import ReferenceBonsaiSnrmapWeights

# The other way to normalize the dedisperser's output: a transform that predicts the output's variance from the noise level of every
# channel of the input, which an earlier transform has chosen.
from .CautiousSnrmapWeights import CautiousSnrmapWeights

# The same for a detrender whose fit has a different weight in every channel. It needs two data files, in the directory data/.
from .AspirationalSnrmapWeights import AspirationalSnrmapWeights
from .ReferenceAspirationalSnrmapWeights import ReferenceAspirationalSnrmapWeights

# The driver that searches CHIME's saved data with a pipeline, one beam after another, into a run directory
# per beam; the writer of its per-chunk arrays; and the readers of run
# directories, pirate's and the old pipeline's (misc/chimefrb/02-run-oldpipe.py), with the
# accessors they share (TreeGeometry describes one tree in those shared terms). The readers
# need no GPU, and BonsaiRunReader not even the old pipeline built.
from .ChimeOfflineDedisperser import ChimeOfflineDedisperser
from .ChimeRunWriter import ChimeRunWriter
from .ChimeRunReader import ChimeRunReader
from .BonsaiRunReader import BonsaiRunReader
from .TreeGeometry import TreeGeometry

# WARNING: the CLASSES above are load-bearing, and not merely a convenience. utils.
# resolve_class() turns a yaml 'class_name' into a class by getattr() on this package, so
# dropping one from this file makes every yaml file that names it unreadable -- reported as
# "unknown transform class_name ...", which reads like a bad file rather than a missing
# export. Functions are not resolved this way, which is why they can go.
