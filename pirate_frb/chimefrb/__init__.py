"""Pieces of the old CHIME FRB search, ported to pirate, and the programs that search CHIME's saved data.

They are built on ``pirate_frb.pipeline``, whose docstring says what a pipeline is, and on ``pirate_frb.vibe_coded``, which has the
transforms that are not ports. The transforms of both subpackages can be used in one
pipeline, and the pipelines in ``configs/chimefrb/`` do; the README there says which transforms each one has, and when to use
it. ``docs/source/chimefrb.md`` has a list of all classes, of the three subpackages.

The ported transforms are those of the RFI removal (clippers and detrenders), bonsai's mask filler (``BonsaiMaskFiller``), and bonsai's
normalization of the dedisperser's output by its measured variance (``BonsaiSnrmapWeights``).

Around the pipelines: a reader for CHIME's msgpack data files (``MsgpackFile`` for one,
``MsgpackReader`` for a list); ``ChimePipelineRunner``, which runs a chain on a stream of these; and
``ChimeOfflineDedisperser`` (``pirate_frb cfrb run_acq``), which searches saved data and writes a run directory per
beam (``ChimeRunWriter``, ``ChimeRunReader``). ``BonsaiRunReader`` reads the old pipeline's run
directories, with the accessors ``ChimeRunReader`` has too. ``show_run.py`` reports on a run of
either code (``pirate_frb cfrb show_run``) and ``compare_runs.py`` compares two
(``pirate_frb cfrb compare_runs``), both built on ``run_helpers.py``.

Where things live: the ported transforms and kernels are C++, bound with pybind11, and
their python side (the method injections) is in ``cpp_transforms.py``, except for the four
classes imported below from files of their own; each has a numpy reference in its own
``Reference<ClassName>.py``; and
``pipeline_yaml_from_legacy_json.py`` converts an RFI chain of the old search.

See ``notes/chimefrb.md`` for the porting rules this subpackage follows, and for how the parts work together.
"""

# The two pybind11 classes with no method injections. Every other one comes from
# cpp_transforms below.
from ..pirate_pybind11 import MsgpackFile, GpuClipperBase

# The python side of the transforms in C++. It applies the injections as an import side effect and re-exports the classes, so it is
# imported first: from here on, these names are the injected classes.
from .cpp_transforms import (GpuBadChannelMask, GpuIntensityClipper, GpuPolynomialDetrender, GpuSplineDetrender, GpuStdDevClipper,
                             BonsaiMaskFiller, MaskFillingJointDetrender)

# Four more classes with injections in files of their own, none of them a transform. The reader
# (iteration, the context manager) and the kernel that turns a file into the (intensity,
# rfi_mask) pair a chain runs on are steps before a chain; the kernel that fills the masked
# samples with noise is what the transform BonsaiMaskFiller (above) runs. The last one is a part of the clippers.
from .MsgpackReader import MsgpackReader
from .ChimeDequantizationKernel import ChimeDequantizationKernel
from .BonsaiMaskFillingKernel import BonsaiMaskFillingKernel
from .GpuWiDownsamplingKernel import GpuWiDownsamplingKernel

# The numpy references for the classes above. The standalone functions in those files
# (badchannel_keep, clip_1d, ...) are NOT re-exported: import them from the
# module that defines them, e.g. 'from pirate_frb.chimefrb.ReferenceStdDevClipper import
# clip_1d'. They are pieces of the ports, each validated on its own by a spot check, rather
# than part of the transform interface.
from .ReferenceWiDownsamplingKernel import ReferenceWiDownsamplingKernel
from .ReferenceIntensityClipper import ReferenceIntensityClipper
from .ReferenceStdDevClipper import ReferenceStdDevClipper
from .ReferenceBadChannelMask import ReferenceBadChannelMask
from .ReferenceSplineDetrender import ReferenceSplineDetrender
from .ReferencePolynomialDetrender import ReferencePolynomialDetrender
from .ReferenceBonsaiMaskFillingKernel import ReferenceBonsaiMaskFillingKernel

# And the reference for the transform that is not a port, but runs bonsai's variance estimator after a joint spline fit.
from .ReferenceMaskFillingJointDetrender import ReferenceMaskFillingJointDetrender

# The driver: runs a chain on a stream of MsgpackFiles. The results are the chain's globals, and
# one RFI mask per file. Not a transform.
from .ChimePipelineRunner import ChimePipelineRunner, get_file_masks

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

# The running estimator as a transform, before the dedisperser: it computes a chunk's weights and trigger mask
# before the chunk is dedispersed, and reads the variance that the dedisperser measured in the
# previous chunk. The reference does the same outside of a chain, for tests.
from .BonsaiSnrmapWeights import BonsaiSnrmapWeights
from .ReferenceBonsaiSnrmapWeights import ReferenceBonsaiSnrmapWeights

# The driver that searches CHIME's saved data with a pipeline, one beam after another, into a run directory
# per beam; the writer of its per-chunk arrays; and the readers of run
# directories, pirate's and the old pipeline's (misc/chimefrb/02-run-oldpipe.py), with the
# accessors they share (TreeGeometry describes one tree in those shared terms). The readers
# need no GPU, and BonsaiRunReader not even the old pipeline built.
# (normalized_mean_square(), with which the writer checks the weights, is not re-exported: import it from
# pirate_frb.chimefrb.normalized_mean_square.)
from .ChimeOfflineDedisperser import ChimeOfflineDedisperser
from .ChimeRunWriter import ChimeRunWriter
from .ChimeRunReader import ChimeRunReader
from .BonsaiRunReader import BonsaiRunReader
from .TreeGeometry import TreeGeometry
