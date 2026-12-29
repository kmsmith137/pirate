"""BonsaiSnrmapWeights: bonsai's running variance estimator as a chimefrb transform.

It computes the peak-finding weights of each block, and the trigger mask, before the block is
dedispersed.

The test is test_bonsai_snrmap_weights.py.
"""

import numpy as np

from .ChimeTransferMatrix import ChimeTransferMatrix
from .ChimeTreeAdapter import ChimeTreeAdapter
from .ChimeVarianceEstimator import ChimeVarianceEstimator
from .ChimeVarianceRingbuf import ChimeVarianceRingbuf, variance_record
from .GpuPythonTransform import GpuPythonTransform


class BonsaiSnrmapWeights(GpuPythonTransform):
    """Bonsai's running normalization of the dedisperser's output, as a transform.

    (See notes/chimefrb.tex, sections 8 and 9.) In a chain, it comes after a mask filler, and before the
    dedisperser. It is usually an element of a pipeline file, and constructed by
    :class:`ChimePipelineConfig`.

    For each tree, it predicts the variance of the peak finder's unweighted output from the variance of the
    dedisperser's input, and compares the predictions with the variances that were measured in the last blocks.
    The median ratio gives the weights, which bring the output to units of its standard deviation. The
    intensity and the RFI mask are not used.

    **Globals** (see :class:`PipelineContext`), where ``i`` is the tree, with ``N`` subbands and ``P`` profiles:

    - Reads ``V`` and ``W``, the mask filler's variance and weight per channel, at the end of the block's
      unpadded part.
    - Reads ``output_variance_{i}``, shape (1, nrows, P), float64, of the PREVIOUS launch: the mean square of the
      peak finder's unweighted output over the block. It is created by a later transform
      (:class:`ChimeDedisperser`), or by the code that launches the chain.
    - Creates ``snrmap_weights_{i}``, shape (1, ndm_wt, nt_wt, N, P), float32: the block's peak-finding weights, which
      :class:`ChimeDedisperser` reads. They are finite and nonnegative.
    - Creates ``trigger_mask_{i}``, shape (1, ndm_out), uint8: 1 where the weights of the block are not
      reliable, so that the row of ``coarse_snr`` should be ignored.

    **Timing.** The launch for block k first finishes block k-1 (:meth:`finish_block`): the measured variance of its
    output gives the weights for block k. Then it predicts the variance of block k's output, which gives
    the trigger mask of block k. A row is masked where the predictions have not been stable for at least 5 blocks.
    So a run has a startup, in which the weights are zero and everything is masked: a DM bin gets its first
    prediction in the block in which its outputs become steady (up to 36 s in tree 0, 262 s in tree 3 at CHIME's
    size). The first launch has no block before it, and its weights are 0.

    In a prelude block (``ctx.is_prelude``), the transform does nothing. After that, ``ctx.iblock`` must count the
    blocks 0, 1, 2, ..., since the estimators assume that the dedisperser starts at block 0.

    **It waits for the GPU**, unlike other transforms: most of the work is done on the CPU, which takes a few
    milliseconds per block. One beam only.

    It is built from a :class:`ChimeTreeAdapter`, a :class:`ChimeTransferMatrix`, the variance record (a
    :class:`ChimeVarianceRingbuf`), and one :class:`ChimeVarianceEstimator` per tree, with bonsai's production
    parameters.

    In a yaml file::

        {class_name: BonsaiSnrmapWeights, nfreq_bins: 16, nbins: 8}

    Attributes (read-only). Those per tree are lists of length ``ntrees``:

    - ``config`` -- the DedispersionConfig.
    - ``ntrees``, ``nfreq_bins``, ``nbins`` (int) -- trees, frequency bins of the variance record, DM bins per tree.
    - ``adapter``, ``transfer_matrix``, ``vrb``, ``estimators`` (list) -- the pieces listed above.
    - ``nblocks`` (int) -- blocks so far, the prelude not included.
    - ``record`` -- shape (nfreq_bins,), float64: the last block's entry of the variance record
      (:func:`variance_record`). None before the first block.
    - ``m`` -- per tree, shape (nbins, N, P), float64: the measured variance of the last FINISHED block, averaged
      over DM bins (:meth:`ChimeTransferMatrix.binned_mean_square`). Zero before that. Its prediction and
      the resulting bin weights are ``estimators[i].vhat`` and ``estimators[i].omega``.

    """

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dedispersion_config, *, nfreq_bins=16,
                 nbins=8, nclip0=32):
        """Computing the transfer matrix takes one or two seconds at CHIME's size.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry (see :class:`GpuTransform`), with ``nbeams = 1``. ``nfreq`` and ``nt_unpadded`` must be the
            channels and the ``time_samples_per_chunk`` of ``dedispersion_config``.
        dedispersion_config : DedispersionConfig
            The dedisperser's: one frequency zone, and no early triggers (:class:`ChimeTreeAdapter`).
        nfreq_bins, nbins, nclip0 : int, optional
            Frequency bins of the variance record, DM bins per tree, and the DM indices left out at the bottom of
            the tree that starts at DM 0. The defaults are bonsai's production values. (``nclip0`` is for tests: a
            yaml file can't set it.)
        """
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)

        want = (1, int(dedispersion_config.get_total_nfreq()), int(dedispersion_config.time_samples_per_chunk))
        if (nbeams, nfreq, nt_unpadded) != want:
            raise ValueError(f'BonsaiSnrmapWeights: expected (nbeams, nfreq, nt_unpadded) = {want}, from the dedispersion'
                             f' config (one beam only), got ({nbeams}, {nfreq}, {nt_unpadded})')

        ad = ChimeTreeAdapter(dedispersion_config, nclip0=nclip0)
        ctm = ChimeTransferMatrix(dedispersion_config, nfreq_bins=nfreq_bins, nbins=nbins, nclip=ad.nclip)
        vrb = ChimeVarianceRingbuf(ad.freq_lo, ad.freq_hi, ctm.nfreq_bins, nt_chunk=ad.nt_chunk, max_delay=ad.max_delay)

        self.config = dedispersion_config
        self.ntrees = ad.ntrees
        self.nfreq_bins = ctm.nfreq_bins
        self.nbins = ctm.nbins
        self.adapter = ad
        self.transfer_matrix = ctm
        self.vrb = vrb
        self.estimators = [ChimeVarianceEstimator(ctm.T[i], vrb, **ad.estimator_kwargs(i)) for i in range(ad.ntrees)]
        self.nblocks = 0
        self.record = None
        self.m = [np.zeros(est.omega.shape) for est in self.estimators]
        self._unfinished = False        # the last block's launch was not followed by finish_block() yet

    yaml_context_keys = ('dedispersion_config',)

    def to_yaml_dict(self):
        return {'class_name': 'BonsaiSnrmapWeights', 'nfreq_bins': self.nfreq_bins, 'nbins': self.nbins}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, *, dedispersion_config=None):
        """From the yaml form in the class docstring. The reader supplies ``dedispersion_config``."""
        cls.check_yaml_keys(d, ['nfreq_bins', 'nbins'])
        if dedispersion_config is None:
            raise ValueError('BonsaiSnrmapWeights.from_yaml_dict: needs the dedispersion config (the dedispersion_config= argument of'
                             ' the reader)')
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dedispersion_config, nfreq_bins=d['nfreq_bins'],
                   nbins=d['nbins'])

    def declare_arrays(self, ctx):
        (self.pa_output_variance, self.pa_weights, self.pa_trigger_mask) = ([], [], [])

        shape = (1, self.nfreq, self.nt_padded // 32)
        self.pa_V = self.attach_global(ctx, 'V', shape, 'float32')
        self.pa_W = self.attach_global(ctx, 'W', shape, 'float32')

        for i in range(self.ntrees):
            wt_shape = self.adapter.wt_shapes[i]        # (1, ndm_wt, nt_wt, N, P)
            var_shape = (1, self.transfer_matrix.nrows[i], wt_shape[4])
            self.pa_output_variance.append(self.attach_global(ctx, f'output_variance_{i}', var_shape, 'float64',
                                                              previous_launch=True))
            self.pa_weights.append(self.create_global(ctx, f'snrmap_weights_{i}', wt_shape, 'float32'))
            self.pa_trigger_mask.append(self.create_global(ctx, f'trigger_mask_{i}', (1, self.adapter.ndm_out[i]), 'uint8'))

    def launch_checked(self, intensity, rfi_mask, ctx):
        import cupy as cp

        if ctx.is_prelude:
            return
        if ctx.iblock != self.nblocks:
            raise RuntimeError(f'BonsaiSnrmapWeights: expected ctx.iblock={self.nblocks}, got {ctx.iblock}: either the code'
                               f' that launches the chain does not set ctx.iblock, or it has skipped a block')

        # Block k-1.
        if self.nblocks > 0:
            self.finish_block(ctx)

        # Block k. V and W are copied to the CPU, and averaged there.
        s = self.nt_unpadded // 32 - 1
        (V, W) = cp.stack([ctx[self.pa_V][0, :, s], ctx[self.pa_W][0, :, s]]).get()
        self.record = variance_record(V, W, self.nfreq_bins)
        self.vrb.push(self.record)

        for (i, est) in enumerate(self.estimators):
            stable = est.predict()
            ctx[self.pa_trigger_mask[i]][0] = cp.asarray(self.adapter.mask_rows(i, est, stable))
            # The weights are the same in all time cells of the block. One is sent, and the GPU repeats it.
            w = self.adapter.weights(i, est)[:, :, :1]
            if not np.all(np.isfinite(w) & (w >= 0)):
                raise RuntimeError(f'BonsaiSnrmapWeights: the weights of tree {i} have values that are negative, inf or nan')
            ctx[self.pa_weights[i]][...] = cp.asarray(w)

        self.nblocks += 1
        self._unfinished = True

    def finish_block(self, ctx):
        """Compares the measured output variance of the last launched block with its prediction.

        This gives the block's ``m``, ``omega`` and ``vhat``, and the weights for the next block.

        Every launch calls this for the block before. After the last launch of a stream, a driver that stores
        these numbers calls it once itself, after the block's ``output_variance_{i}`` was written. It must be called
        with the CUDA stream current on which that was done, and waits for this stream."""
        if not self._unfinished:
            raise RuntimeError('BonsaiSnrmapWeights.finish_block(): there is no launched block that is not finished yet')

        m = [self.transfer_matrix.binned_mean_square(i, ctx[pa], 1) for (i, pa) in enumerate(self.pa_output_variance)]
        for (i, x) in enumerate(m):
            if not np.all(np.isfinite(x) & (x >= 0)):
                raise ValueError(f"BonsaiSnrmapWeights: 'output_variance_{i}' has values that are negative, inf or nan")

        for (est, x) in zip(self.estimators, m):
            est.finish(x)
        self.m = m
        self._unfinished = False
