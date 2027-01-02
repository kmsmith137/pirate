"""The python side of PipelineContext, which owns the arrays that a chain of transforms declares: the context manager for a batch.

The class is C++ (include/pirate/PipelineContext.hpp), bound in src_pybind11/pirate_pybind11_pipeline.cpp, where its docstring is.
"""

import contextlib

import ksgpu

from ..pirate_pybind11 import PipelineContext


@ksgpu.inject_methods(PipelineContext)
class PipelineContextInjections:
    # No class docstring here: PipelineContext's docstring lives in the pybind11 binding (option 1 in
    # notes/docstrings.md).

    @contextlib.contextmanager
    def batch(self, ichunk, ibatch, stream=None):
        """Everything that is done with the arrays of a batch is inside ``with ctx.batch(ichunk, ibatch, stream):``

        Makes ``stream`` current, and makes it wait for the last batch with the same beams, which has used the same persistent arrays. The class docstring
        has an example, and the rules for the order and the streams of the batches.

        Parameters
        ----------
        ichunk, ibatch : int
            The next batch: ``divmod(n, nbatches)`` for batch number n = 0, 1, 2, ...
        stream : cupy.cuda.Stream or None, optional
            None means the current stream.

        Raises
        ------
        RuntimeError
            If a rule is broken, and then nothing has happened. Or if there was an exception inside an earlier batch: then the context can't be used
            any more.
        """
        import cupy as cp

        if stream is None:
            stream = cp.cuda.get_current_stream()
        with stream:
            self._begin_batch(ichunk, ibatch, stream.ptr)
            yield
            self._end_batch()       # not reached after an exception
