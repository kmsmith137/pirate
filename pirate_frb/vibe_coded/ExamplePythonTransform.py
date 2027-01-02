"""ExamplePythonTransform: a worked example of a transform written in cupy.

It is built on top of PythonTransform, and exists to show the shape of a transform -- the
constructor, the second stage of the initialization, the computation, the two yaml methods -- and is not meant for use:
GpuIntensityClipper is the real thing (see the class docstring). It declares no arrays, since cupy allocates the
few temporaries that it needs from its memory pool. Nothing here needs C++: PythonTransform.py is
the whole base class a python transform sees.
"""

from .PythonTransform import PythonTransform
from .utils import pack_rfi_mask, register_transform, unpack_rfi_mask


@register_transform
class ExamplePythonTransform(PythonTransform):
    """Masks every sample more than ``sigma`` standard deviations from its row's mean.

    Per (beam, channel) row, over time (all ``nt_padded`` samples): the mean and variance of the
    intensity at the good samples, then every sample with ``|intensity - mean| > sigma * sqrt(variance)`` is masked.
    The intensity is not modified. A row with no good samples, or with zero variance, has
    nothing masked. The mask must have one channel per channel of the intensity
    (``nfreq_coarse == nfreq``), as for the clippers.

    This is :class:`~pirate_frb.chimefrb.GpuIntensityClipper` with ``axis='time'``, ``Df = Dt = 1``, ``niter = 1``
    and ``two_pass = True``, except for two details of the real thing: the clipper also
    rejects a variance below the ``wrms_eps_2`` cutoff, masking the whole row, and it uses
    ``>=`` where this uses ``>``. It is here as the example to copy when writing a transform
    in cupy, not as something to run.

    Attributes (read-only): those of :class:`PipelineTransform`, and ``sigma``.
    """

    def __init__(self, params, sigma=3.0):
        super().__init__(params)
        if not (sigma > 0):
            raise ValueError(f'ExamplePythonTransform: expected sigma > 0, got {sigma!r}')
        self.sigma = float(sigma)

    def initialize_inner(self, ctx):
        if self.nfreq != self.nfreq_coarse:
            raise ValueError(f'ExamplePythonTransform: nfreq={self.nfreq} != nfreq_coarse={self.nfreq_coarse}. This transform must be inside an RfiMaskPipeline')

    def launch_inner(self, ctx):
        import cupy as cp

        (intensity, rfi_mask) = (ctx.intensity, ctx.rfi_mask)
        good = unpack_rfi_mask(rfi_mask)                                   # bool, like 'intensity'
        n = good.sum(axis=2, keepdims=True)                                # (nbeams, nfreq, 1)
        den = cp.where(n > 0, n, 1)                                        # no divide by zero
        x = cp.where(good, intensity, 0.0)                                 # a NaN under the mask stays out
        mean = x.sum(axis=2, keepdims=True) / den
        d = intensity - mean
        var = cp.where(good, d * d, 0.0).sum(axis=2, keepdims=True) / den
        rfi_mask &= pack_rfi_mask(~(cp.abs(d) > self.sigma * cp.sqrt(var)))   # var == 0 masks nothing

    def to_yaml_dict(self):
        return {'class_name': 'ExamplePythonTransform', 'sigma': self.sigma}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['sigma'])
        return cls(params, sigma=d['sigma'])
