# Matteo Trudu's two-stage grouper: lightly edited copies of his modules in
# pirate_frb/python_grouper/, and the adapter TwoStageGrouper (see its docstring). His modules
# import CuPy when imported; the adapter imports them only when a grouper is constructed, so
# that 'import pirate_frb' stays light.

from .TwoStageGrouper import TwoStageGrouper
