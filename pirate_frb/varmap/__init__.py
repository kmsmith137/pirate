# The variance map of a DedispersionConfig's trees (notes/variance_map.tex): for input-channel
# noise variances v, the variance of every peak-finding output is A v, for a nonnegative
# matrix A per tree. Production computes A v with the C++ port in src_lib/varmap.cpp (see
# pirate_frb.fast_varmap); this package is the python reference for it and the tools around it.
#
#   VarianceMap.py      class VarianceMap: A of every tree, with no detrender, stored exactly;
#                       apply(), column(), dense() and a rank-minimized factorize(). Also the
#                       index conventions, coarse_grain_vector(), and the row maps between trees.
#   detrender_free.py   the analytic algorithm VarianceMap is built on (class SdPlan).
#   SparseTile.py,      the primitives detrender_free.py is built on: the compressed impulse
#   PfVarianceConvolver.py  response of one input channel, and the table that turns a time
#                       series into peak-finding output variances. See notes/variance_map.tex,
#                       section "Variance map part 1: detrender-free case".
#   DetrendedResponse.py  for a dedisperser with a detrender in front of it (equal weights in all
#                       channels): the arrays that determine the variance of every output.
#   DetrendedVarianceMap.py  class DetrendedVarianceMap: with this detrender, the variances of all
#                       outputs at the granularity of the weights array, approximately. The noise
#                       can change with time. Builds in a few seconds, and is evaluated with cupy.
#   DetrenderLossTable.py  class DetrenderLossTable: the share of the output noise that survives
#                       the detrender, for any weights of the detrender's fit. Builds in a few seconds
#                       on a GPU, and is evaluated with numpy or cupy.
#   ExactDetrendedRows.py  single rows of the variance map with this detrender, exactly. For tests.
#   brute_force.py      the brute-force sweep through the real dedisperser: the ground truth.
#   mc.py               the Monte-Carlo check behind 'pirate_frb varmap mc'.
#   tests.py            'pirate_frb test --varmap'. (DetrenderLossTable has its own file,
#                       test_detrender_loss_table.py.)
from .SparseTile import SparseTile, SparseTileTriple
from .PfVarianceConvolver import PfVarianceConvolver
from .VarianceMap import VarianceMap, coarse_grain_vector, restrict_fine_vector, expand_fine_vectors
from .DetrendedVarianceMap import DetrendedVarianceMap
from .DetrenderLossTable import DetrenderLossTable
from .detrender_free import SdPlan
