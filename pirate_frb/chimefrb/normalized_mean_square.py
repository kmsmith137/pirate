"""normalized_mean_square(): a check of the peak-finding weights. The test is test_normalized_mean_square.py."""

import numpy as np


def normalized_mean_square(variance, weights):
    """The variance of the signal-to-noise ratio in one chunk of one tree, per peak-finding weight.

    This is the measured variance divided by the predicted one, for weights that are meant to be 1/sqrt(variance).
    So for noise, it is 1 if the weights are right. It is ``weights^2 * variance``, averaged over the time cells of the chunk
    in which the weight is not 0. If the weight is 0 in the whole chunk, then it is 0. A value that is inf or NaN gives
    inf or NaN, if the weight is not 0.

    Parameters
    ----------
    variance : cupy.ndarray
        The tree's global ``unweighted_dd_variance_{i}`` (:class:`~pirate_frb.pipeline.PipelineDedisperser`), shape (1, ndm_wt, nt_wt, N, P).
    weights : cupy.ndarray
        The tree's global ``snrmap_weights_{i}``, with which the chunk was dedispersed. The same shape.

    Returns
    -------
    cupy.ndarray
        Shape (ndm_wt, N, P), float64.
    """
    import cupy as cp

    if (weights.ndim != 5) or (weights.shape[0] != 1) or (variance.shape != weights.shape):
        raise ValueError(f'normalized_mean_square: expected two arrays of the same shape (1, ndm_wt, nt_wt, N, P), got {variance.shape}'
                         f' and {weights.shape}')

    w = weights[0].astype(cp.float64)
    nonzero = (w != 0)
    total = cp.where(nonzero, w * w * variance[0], 0.0).sum(axis=1)
    return total / cp.maximum(nonzero.sum(axis=1), 1)
