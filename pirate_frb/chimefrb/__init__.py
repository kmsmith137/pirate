"""Pieces of the old CHIME FRB search, ported to pirate: a reader for its msgpack data files (one
at a time with ``AssembledChunk``, or a whole list, several at once, with
``AssembledChunkReader``), GPU ports of the transforms in its production RFI chain (each with a
numpy reference), bonsai's mask filler as the chain's last transform (``BonsaiMaskFiller``,
which runs the kernel ``BonsaiMaskFillingKernel``), the detrender that also fills the mask, which
can take its place (``MaskFillingJointDetrender``, not part of the old code), and the two containers that chain them --
Pipeline and RfiMaskPipeline -- which read the old json configs and read/write a yaml format of
their own. Also bonsai's running variance estimator (``ChimeVarianceRingbuf``,
``ChimeVarianceEstimator``), which normalizes the dedisperser's output, its transfer matrix for
pirate's trees (``ChimeTransferMatrix``), the conventions that connect it to pirate's trees
(``ChimeTreeAdapter``), the estimator as a transform (``BonsaiSnrmapWeights``) or outside of a
chain (``ChimeRunningWeights``), the dedisperser, the last transform of a chain
(``ChimeDedisperser``), and the driver that searches one beam of saved
data with all of these (``ChimeOfflineDedisperser``, whose run directory ``ChimeRunReader``
reads, and ``ChimeRunWriter`` writes). ``BonsaiRunReader`` reads the old pipeline's run
directories, with the accessors ``ChimeRunReader`` has too; ``show_run.py`` reports on a run of
either code (``pirate_frb cfrb show_run``) and ``compare_runs.py`` compares two
(``pirate_frb cfrb compare_runs``), both built on ``run_helpers.py``.

Every transform is a subclass of ``GpuTransform`` (the interface is stated in
``utils.py``); one written in python subclasses ``GpuPythonTransform``, and the
worked example ``ExamplePythonTransform`` shows how. One that RUNS other transforms
subclasses ``GpuContainerBase``, as the two containers do.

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
                             GpuWiDownsamplingKernel, GpuWrmsKernel, GpuJointDetrender,
                             BonsaiMaskFiller, MaskFillingJointDetrender,
                             PipelineArray, PipelineContext)

# Three more classes with injections in files of their own, none of them a transform. The reader
# (iteration, the context manager) and the kernel that turns a chunk into the (intensity,
# rfi_mask) pair a chain runs on are steps before a chain; the kernel that fills the masked
# samples with noise is what the transform BonsaiMaskFiller (above), a chain's last link, runs.
from .AssembledChunkReader import AssembledChunkReader
from .ChimeDequantizationKernel import ChimeDequantizationKernel
from .BonsaiMaskFillingKernel import BonsaiMaskFillingKernel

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

# The transform that marks where a chain's RFI mask is taken, and copies it out (python, on
# GpuPythonTransform); a chain reproducing the old real-time mask has exactly one.
from .RfiMaskExtractor import RfiMaskExtractor

# The two pipeline classes that run transforms. Nothing from utils.py is re-exported either
# (read_yaml, transform_from_yaml_dict, YAML_WIDTH, ...): import from pirate_frb.chimefrb.utils.
from .ExamplePythonTransform import ExamplePythonTransform
from .GpuContainerBase import GpuContainerBase
from .Pipeline import Pipeline
from .RfiMaskPipeline import RfiMaskPipeline

# The driver: a stream of AssembledChunks in, one RFI mask per chunk out, with the chain and the
# GPU in between; with a chain that ends in the mask filler, the chain's output is the
# dedisperser's input. Not a transform.
from .ChimePreDedisperser import ChimePreDedisperser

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

# The running estimator for one beam of the dedisperser, updated once per chunk: the record, the
# transfer matrix, one estimator per tree, and the adapter, with the weights for the next chunk
# and the trigger mask of this one as its outputs.
from .ChimeRunningWeights import ChimeRunningWeights

# The same as a transform, before the dedisperser: it computes a block's weights and trigger mask
# before the block is dedispersed, and reads the variance that the dedisperser measured in the
# previous block.
from .BonsaiSnrmapWeights import BonsaiSnrmapWeights

# One beam of CHIME's saved data through all of the above (front end, dedisperser, running
# weights), into a run directory; the writer of its per-chunk arrays; and the readers of run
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
