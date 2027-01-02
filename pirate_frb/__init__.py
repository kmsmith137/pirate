import os
import sys

# The command 'pirate_frb test' runs with 4 BLAS threads. Some unit tests do many small linear-algebra
# calls, where many threads spend more time synchronizing than computing: on a 64-core host, one pass
# over the --pipe, --vibe and --cfrb test functions takes 25 s with 4 threads and 60 s with 64. All other commands get all
# threads (for example, VarianceMap.factorize() needs them), and so does 'OMP_NUM_THREADS=64 pirate_frb test'.
#
# This must come before the first import of numpy, which reads these variables once. So it can't be in
# __main__.py, which python imports after this file. (With 'python -m pirate_frb', sys.argv[0] is '-m' here.)
if (sys.argv[1:2] == ['test']) and (os.path.basename(sys.argv[0]) in ('-m', 'pirate_frb')):
    for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(_var, '4')

# Note: 'import ksgpu' must precede 'import pirate_pybind11'.
# (This is because 'import ksgpu' pulls in the libraries ksgpu.so and ksgpu_pybind11...so,
# using the "ctypes trick" to make their symbols globally visible.)
import ksgpu

# Fail loudly if 'ksgpu' was shadowed by a same-named directory on sys.path
# instead of the installed package. This happens when Python runs from a
# directory that contains a 'ksgpu/' subdir (e.g. the workspace root, where the
# ksgpu repo is checked out): 'import ksgpu' then picks up that directory as an
# empty PEP 420 namespace package, so ksgpu's __init__.py -- and its ctypes
# RTLD_GLOBAL trick that publishes ksgpu's C++ symbols -- never runs, and the
# 'pirate_pybind11' import below would otherwise fail with a cryptic
# "undefined symbol: ksgpu::...".
if getattr(ksgpu, "__file__", None) is None or not hasattr(ksgpu, "inject_methods"):
    raise ImportError(
        "'ksgpu' was imported as an empty namespace package "
        f"(ksgpu.__file__ = {getattr(ksgpu, '__file__', None)!r}), not the "
        "installed package. Python most likely picked up a 'ksgpu/' directory "
        "from the current working directory (sys.path[0]) -- this happens when "
        "you run from the workspace root. Run from a different directory, or "
        "set PYTHONSAFEPATH=1 in the environment."
    )

from . import pirate_pybind11
from . import cuda_generator
from . import casm
from . import kernels
from . import loose_ends
from . import core
from . import varmap
from . import rpc  # noqa: F401  (RPC client/server classes; also applies FrbGrouperServer injections)
from . import pipeline
from . import vibe_coded   # built on pipeline
from . import chimefrb     # built on both

# Method injections for pybind11 classes live in per-class modules (e.g.
# core/BumpAllocator.py, casm/CasmBeamformer.py, kernels/GpuDequantizationKernel.py,
# rpc/FrbGrouperServer.py, and GpuDedisperser below); importing each such module applies
# its injections. The subpackage imports above cover most of them; see
# notes/pybind11.md.

from .HwtestSender import HwtestSender
from .Hwtest import Hwtest
from .Hardware import Hardware
from .run_server import run_server
from .run_grouper import run_grouper
from .Acquisition import Acquisition
from .OfflineDedisperser import OfflineDedisperser
from .SnrMapFile import SnrMapFile, SnrMapWriter
from .ChordIncoherentFile import ChordIncoherentFile
from .run_offline_dedisperser import run_offline_dedisperser
from .run_offline_grouper import run_offline_grouper
from .ToyGrouper import ToyGrouper
from .two_stage_grouper import TwoStageGrouper
from .make_grouper import make_grouper, register_grouper_class

# GpuDedisperser carries method injections, so it is imported from its per-class
# module (which applies the injections and re-exports the class); the rest are
# plain re-exports of the pybind11 classes.
from .GpuDedisperser import GpuDedisperser
from .GrouperConfig import GrouperConfig
from .core import FrbSnrMap
from .rpc import FrbEventList, FrbGrouperClient, FrbSifterClient
from .pirate_pybind11 import (
    DedispersionConfig,
    DedispersionPlan,
    FrbServer,
    constants,
)
