"""BonsaiSnrmapWeights: bonsai's running variance estimator as a transform.

It computes the peak-finding weights of each chunk, and the trigger mask, before the chunk is
dedispersed.

The test is test_bonsai_snrmap_weights.py.
"""

import numpy as np

from .ChimeTransferMatrix import ChimeTransferMatrix
from .ChimeTreeAdapter import ChimeTreeAdapter
from .ChimeVarianceEstimator import ChimeVarianceEstimator
from .ChimeVarianceRingbuf import ChimeVarianceRingbuf, variance_record
from ..vibe_coded.PythonTransform import PythonTransform
from ..vibe_coded.utils import get_search_config, register_transform


@register_transform
class BonsaiSnrmapWeights(PythonTransform):
    """Bonsai's running normalization of the dedisperser's output, as a transform.

    (See notes/chimefrb.tex, sections 8 and 9.) In a chain, it comes after a mask filler, and before the
    dedisperser. It is usually an element of a pipeline file, and constructed by
    :class:`~pirate_frb.vibe_coded.Pipeline`.

    For each tree, it predicts the variance of the peak finder's unweighted output from the variance of the
    dedisperser's input, and compares the predictions with the variances that were measured in the last chunks.
    The median ratio gives the weights, which bring the output to units of its standard deviation. The
    intensity and the RFI mask are not used.

    **Globals** (see :class:`~pirate_frb.vibe_coded.PipelineContext`), where ``i`` is the tree, with ``N`` subbands and ``P`` profiles:

    - Reads ``V`` and ``W``, the mask filler's variance and weight per channel, at the end of the chunk.
    - Reads ``unweighted_dd_variance_{i}``, shape (1, ndm_wt, nt_wt, N, P), float32, of the PREVIOUS chunk: the
      measured variance of the peak finder's unweighted output. It is a persistent global, which a later transform
      creates: a :class:`~pirate_frb.vibe_coded.ChimeDedisperser` with ``unweighted_dd_variance: true``.
    - Creates ``snrmap_weights_{i}``, shape (1, ndm_wt, nt_wt, N, P), float32: the chunk's peak-finding weights, which
      :class:`~pirate_frb.vibe_coded.ChimeDedisperser` reads. They are finite and nonnegative.
    - Creates ``trigger_mask_{i}``, shape (1, ndm_out), uint8: 1 where the weights of the chunk are not
      reliable, so that the row of ``coarse_snr`` should be ignored.

    **Timing.** The launch for chunk k first finishes chunk k-1 (:meth:`finish_chunk`): the measured variance of its
    output gives the weights for chunk k. Then it predicts the variance of chunk k's output, which gives
    the trigger mask of chunk k. A row is masked where the predictions have not been stable for at least 5 chunks.
    So a stream has a startup, in which the weights are zero and everything is masked: a DM bin gets its first
    prediction in the chunk in which its outputs become steady (up to 36 s in tree 0, 262 s in tree 3 at CHIME's
    size). The first launch has no chunk before it, and its weights are 0.

    **It waits for the GPU**, unlike other transforms: most of the work is done on the CPU, which takes a few
    milliseconds per chunk. And its history of earlier chunks is not in the :class:`~pirate_frb.vibe_coded.PipelineContext`, but in numpy
    arrays, in the attributes below. So it can only be used with one batch of beams, and the batch must have one beam.

    It is built from a :class:`ChimeTreeAdapter`, a :class:`ChimeTransferMatrix`, the variance record (a
    :class:`ChimeVarianceRingbuf`), and one :class:`ChimeVarianceEstimator` per tree, with bonsai's production
    parameters.

    In a yaml file::

        {class_name: BonsaiSnrmapWeights, nfreq_bins: 16, nbins: 8}

    Attributes (read-only). Those per tree are lists of length ``ntrees``:

    - ``nfreq_bins``, ``nbins`` (int) -- frequency bins of the variance record, DM bins per tree.

    The rest is only defined after the initialization:

    - ``config`` -- the DedispersionConfig.
    - ``ntrees`` (int) -- the number of trees.
    - ``adapter``, ``transfer_matrix``, ``vrb``, ``estimators`` (list) -- the pieces listed above.
    - ``record`` -- shape (nfreq_bins,), float64: the last chunk's entry of the variance record
      (:func:`variance_record`). None before the first chunk.
    - ``m`` -- per tree, shape (nbins, N, P), float64: the measured variance of the last FINISHED chunk, averaged
      over DM bins and time (:meth:`ChimeTransferMatrix.binned_mean_square`). Zero before that. Its prediction and
      the resulting bin weights are ``estimators[i].vhat`` and ``estimators[i].omega``.

    """

    def __init__(self, params, *, nfreq_bins=16, nbins=8, nclip0=32):
        """Checks the arguments. The initialization computes the transfer matrix, which takes one or two seconds at CHIME's size.

        Parameters
        ----------
        params : PipelineTransformParams
            The dedispersion config must have one batch with one beam, and no early triggers (:class:`ChimeTreeAdapter`).
        nfreq_bins, nbins, nclip0 : int, optional
            Frequency bins of the variance record, DM bins per tree, and the DM index at which the DM bins start, in
            the tree that starts at DM 0. The defaults are bonsai's production values. (``nclip0`` is for tests: a
            yaml file can't set it.) Every DM bin must hold at least one weight cell, in every tree
            (:class:`ChimeTransferMatrix`): otherwise, the initialization raises an exception.
        """
        super().__init__(params)
        self.uses_dedispersion_weights = True

        if (nfreq_bins < 1) or (nbins < 1):
            raise ValueError(f'BonsaiSnrmapWeights: expected nfreq_bins and nbins to be positive, got {nfreq_bins} and {nbins}')

        (self.nfreq_bins, self.nbins, self._nclip0) = (int(nfreq_bins), int(nbins), nclip0)

    def initialize_inner(self, ctx):
        if self.nbatches > 1:
            raise ValueError('BonsaiSnrmapWeights: this transform has state outside of the PipelineContext, so it can only be used with one batch of beams.'
                             f' Expected a dedispersion config with beams_per_gpu == beams_per_batch, got nbatches={self.nbatches}')
        config = get_search_config(self)
        ad = ChimeTreeAdapter(config, nclip0=self._nclip0)
        ctm = ChimeTransferMatrix(config, nfreq_bins=self.nfreq_bins, nbins=self.nbins, nclip=ad.nclip)
        vrb = ChimeVarianceRingbuf(ad.freq_lo, ad.freq_hi, ctm.nfreq_bins, nt_chunk=ad.nt_chunk, max_delay=ad.max_delay)

        self.config = config
        self.ntrees = ad.ntrees
        self.adapter = ad
        self.transfer_matrix = ctm
        self.vrb = vrb
        self.estimators = [ChimeVarianceEstimator(ctm.T[i], vrb, **ad.estimator_kwargs(i)) for i in range(ad.ntrees)]
        self.record = None
        self.m = [np.zeros(est.omega.shape) for est in self.estimators]
        self._unfinished = False        # the last chunk's launch was not followed by finish_chunk() yet

        (self.pa_unweighted_dd_variance, self.pa_weights, self.pa_trigger_mask) = ([], [], [])

        # This class is for one beam. The shapes of arrays are per beam.
        shape = (self.nfreq, self.nt_padded // 32)
        self.pa_V = self.attach_global(ctx, 'V', shape, 'float32')
        self.pa_W = self.attach_global(ctx, 'W', shape, 'float32')

        for i in range(self.ntrees):
            wt_shape = self.adapter.wt_shapes[i][1:]    # (ndm_wt, nt_wt, N, P)
            self.pa_unweighted_dd_variance.append(self.attach_global(ctx, f'unweighted_dd_variance_{i}', wt_shape, 'float32',
                                                                     persistent=True))
            self.pa_weights.append(self.create_array(ctx, f'snrmap_weights_{i}', wt_shape, 'float32', is_global=True, persistent=False))
            self.pa_trigger_mask.append(self.create_array(ctx, f'trigger_mask_{i}', (self.adapter.ndm_out[i],), 'uint8', is_global=True, persistent=False))

    def to_yaml_dict(self):
        return {'class_name': 'BonsaiSnrmapWeights', 'nfreq_bins': self.nfreq_bins, 'nbins': self.nbins}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """From the yaml form in the class docstring."""
        cls.check_yaml_keys(d, ['nfreq_bins', 'nbins'])
        return cls(params, nfreq_bins=d['nfreq_bins'], nbins=d['nbins'])

    def launch_inner(self, ctx):
        import cupy as cp

        # Chunk k-1.
        if ctx.ichunk > 0:
            self.finish_chunk(ctx)

        # Chunk k. V and W are copied to the CPU, and averaged there.
        s = self.nt_unpadded // 32 - 1
        (V, W) = cp.stack([ctx[self.pa_V][0, :, s], ctx[self.pa_W][0, :, s]]).get()
        self.record = variance_record(V, W, self.nfreq_bins)
        self.vrb.push(self.record)

        for (i, est) in enumerate(self.estimators):
            stable = est.predict()
            ctx[self.pa_trigger_mask[i]][0] = cp.asarray(self.adapter.mask_rows(i, est, stable))
            # The weights are the same in all time cells of the chunk. One is sent, and the GPU repeats it.
            w = self.adapter.weights(i, est)[:, :, :1]
            if not np.all(np.isfinite(w) & (w >= 0)):
                raise RuntimeError(f'BonsaiSnrmapWeights: the weights of tree {i} have values that are negative, inf or nan')
            ctx[self.pa_weights[i]][...] = cp.asarray(w)

        self._unfinished = True

    def finish_chunk(self, ctx):
        """Compares the measured output variance of the last launched chunk with its prediction.

        This gives the chunk's ``m``, ``omega`` and ``vhat``, and the weights for the next chunk.

        Every launch calls this for the chunk before. After the last launch of a stream, a driver that stores
        these numbers calls it once itself, after the chunk's ``unweighted_dd_variance_{i}`` was written. It must be called
        with the CUDA stream current on which that was done, and waits for this stream."""
        if not self._unfinished:
            raise RuntimeError('BonsaiSnrmapWeights.finish_chunk(): there is no launched chunk that is not finished yet')

        m = [self.transfer_matrix.binned_mean_square(i, ctx[pa]) for (i, pa) in enumerate(self.pa_unweighted_dd_variance)]
        for (i, x) in enumerate(m):
            if not np.all(np.isfinite(x) & (x >= 0)):
                raise ValueError(f"BonsaiSnrmapWeights: 'unweighted_dd_variance_{i}' has values that are negative, inf or nan")

        for (est, x) in zip(self.estimators, m):
            est.finish(x)
        self.m = m
        self._unfinished = False
