"""AspirationalDataWeights: the weights of the data in the search, from their noise variance. See the class docstring."""

import math

from ..pipeline import PythonTransform
from ..pipeline.utils import register_transform
from .utils import channel_frequencies


@register_transform
class AspirationalDataWeights(PythonTransform):
    """Decides how much weight every channel gets in the search, at every moment::

        W = (f/f_mid)^spectral_index / V        where V > 0
        W = 0                                   where V = 0

    Here V is the noise variance, from an earlier transform (:class:`IntensityVarianceEstimator`). V = 0 means that the data should
    not be used. The frequency of the channel is f, and ``f_mid`` is the geometric mean of the band's edges. These are the
    best weights for a burst with intensity proportional to ``f^spectral_index``.

    The transform is usually an element of a pipeline file, and constructed by :class:`~pirate_frb.pipeline.Pipeline`. It ignores the intensity and the
    RFI mask. So a masked sample can have W > 0.

    **Globals** (see :class:`~pirate_frb.pipeline.PipelineContext`), float32, with shape (nbeams, nfreq, (nt_lookback + nt_padded)//32):

    - Reads ``V``. Element [b,f,i] is for the samples ``32*i - nt_lookback`` to ``32*i - nt_lookback + 31`` of the intensity,
      where ``nt_lookback`` is ``params.detrender_nt_node``, or 0 if the chain has no joint detrender.
    - Creates ``W``, for the same samples. It is finite and nonnegative, as :class:`JointDetrender` requires.

    In a yaml file, the key is required::

        class_name: AspirationalDataWeights
        spectral_index: -1.0

    Attributes (read-only): those of :class:`~pirate_frb.pipeline.PythonTransform`, and ``spectral_index`` (float), the constructor argument.
    """

    def __init__(self, params, spectral_index):
        """Create an AspirationalDataWeights.

        Parameters
        ----------
        params : PipelineTransformParams
            It must have the splines if the chain has a joint detrender, since ``V`` and ``W`` then start before the chunk.
        spectral_index : float
            The spectrum of the bursts to look for: intensity proportional to ``f^spectral_index``.
        """
        super().__init__(params)
        if not math.isfinite(spectral_index):
            raise ValueError(f'AspirationalDataWeights: expected spectral_index to be a finite number, got {spectral_index!r}')
        self.spectral_index = float(spectral_index)

    def initialize_inner(self, ctx):
        import cupy as cp

        (lo, hi) = self.freq_range
        f = channel_frequencies(self.dedispersion_plan.config)
        self._spectral_factor = cp.asarray((f / math.sqrt(lo * hi))**self.spectral_index, dtype=cp.float32)[:, None]     # shape (nfreq, 1)

        shape = (self.nfreq, (self.params.detrender_nt_node + self.nt_padded) // 32)
        self.pa_V = self.attach_global(ctx, 'V', shape, 'float32')
        self.pa_W = self.create_array(ctx, 'W', shape, 'float32', is_global=True, persistent=False)

    def launch_inner(self, ctx):
        import cupy as cp

        (V, W) = (ctx[self.pa_V], ctx[self.pa_W])
        cp.divide(self._spectral_factor, V, out=W)
        cp.nan_to_num(W, copy=False, posinf=0.0)        # W is infinite where V = 0, or if V is so small that the division overflows

    def to_yaml_dict(self):
        """The yaml form in the class docstring."""
        return {'class_name': 'AspirationalDataWeights', 'spectral_index': self.spectral_index}

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`."""
        cls.check_yaml_keys(d, ['spectral_index'])
        return cls(params, spectral_index=d['spectral_index'])
