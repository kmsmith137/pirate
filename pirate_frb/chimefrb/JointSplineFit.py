"""The joint spline fit as a python function, for data of any origin.

The transforms ``GpuJointDetrender``, ``WeightedJointDetrender``, ``MaskFillingJointDetrender``,
``CautiousVarianceEstimator`` and ``CautiousDetrender`` make the same fit on a stream of blocks.
:func:`joint_spline_fit` makes it once, on one array, and says how well it went.
"""

import numpy as np

from ..pirate_pybind11 import JointSplineFitSettings
from ..pirate_pybind11 import joint_spline_fit as _cpp_joint_spline_fit


def joint_spline_fit(d, rfi_mask, nt_node=512, nfreq_intervals=6, weights=None, sequential=False, settings=None):
    """Fits splines in time and in frequency to the data, and subtracts them.

    Every beam is fitted separately. The splines are cubic, with a continuous first derivative: in time,
    one spline for every channel, with a node every ``nt_node`` samples; in frequency, one spline for every
    time sample, with ``nfreq_intervals`` equal intervals over the band. The joint fit minimizes the sum of
    ``weights * (d - splines)^2`` over the good samples. This is the fit of the detrenders in this
    package (for example :class:`GpuJointDetrender`), and it runs the same kernels.

    If a fit has failed, its result is returned all the same. So look at ``info['failed']``.

    The function waits for the GPU, and allocates its work arrays in every call. It is meant for tests and
    studies. The result is not reproducible bit for bit, since the kernels add floats in random order.

    Parameters
    ----------
    d : cupy.ndarray
        The data, float32, shape (nbeams, nfreq, nt), where nt is 3 to 15 times ``nt_node``. They are not
        changed. Values at bad samples are not used, and can be anything.
    rfi_mask : cupy.ndarray
        The good samples, uint32, shape (nbeams, nfreq_rfi, nt/32), where ``nfreq_rfi`` is nfreq or nfreq/16. See
        :func:`~pirate_frb.chimefrb.utils.pack_rfi_mask`.
    nt_node : int
        The number of samples between two nodes of the time splines: 32, 64 or a multiple of 128.
    nfreq_intervals : int
        The number of intervals of the frequency splines, 1 to 7, and at most nfreq/16.
    weights : cupy.ndarray or None
        float32, shape (nbeams, nfreq, nt/32), finite and >= 0: one weight for every channel and 32 samples.
        Samples with weight 0 are bad samples. None: all weights are 1.
    sequential : bool
        If True, there is no joint fit. The time splines are fitted alone, and then the frequency splines to
        what is left. This needs no iterations, and cannot fail.
    settings : JointSplineFitSettings or None
        The numbers that control the solver. None: the defaults. The default limit is 64 iterations.

    Returns
    -------
    (residual, info) : (cupy.ndarray, dict)
        ``residual`` is the data minus the splines at good samples, and 0 at bad samples. It has the shape of
        ``d``, and is not multiplied by the weights. ``info`` has one entry per beam in each of these:

        - ``iterations`` (int array) -- the number of iterations;
        - ``reason`` (list of str) -- why the solver stopped: ``'converged'``; ``'nothing_to_solve'`` (the time splines
          alone explain the data, or there are no good samples); ``'guard'`` (it would have diverged);
          ``'limit'`` (too many iterations); ``'nan'`` (a NaN or an overflow); ``'sequential'`` (there was no solver);
        - ``relative_residual`` (float array) -- how far CG has converged (see :class:`JointSplineFitSettings`). NaN if
          it made no attempt (``'nothing_to_solve'``, ``'sequential'``);
        - ``failed`` (bool array) -- whether the transforms would treat this fit as failed.

    Raises
    ------
    RuntimeError
        If a shape, ``nt_node``, ``nfreq_intervals`` or a number in the settings is not allowed.
    """
    import cupy as cp

    residual = cp.empty(d.shape, dtype=cp.float32)
    weights = cp.zeros((0,), dtype=cp.float32) if (weights is None) else weights
    settings = JointSplineFitSettings() if (settings is None) else settings
    info = _cpp_joint_spline_fit(residual, d, rfi_mask, nt_node, nfreq_intervals, weights, sequential, settings,
                                 stream_ptr=cp.cuda.get_current_stream().ptr)

    for (k, dtype) in (('iterations', np.int64), ('relative_residual', np.float64), ('failed', np.bool_)):
        info[k] = np.array(info[k], dtype=dtype)
    return (residual, info)
