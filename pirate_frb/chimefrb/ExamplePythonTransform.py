"""ExamplePythonTransform: a worked example of a chimefrb transform written in cupy, on top of
GpuPythonTransform. It exists to show the shape of a transform -- the constructor, the
computation, the two yaml methods -- and is not meant for use: GpuIntensityClipper is the
real thing (see the class docstring). Nothing here needs C++: GpuPythonTransform.py is
the whole base class a python transform sees.
"""

from .GpuPythonTransform import GpuPythonTransform
from .utils import pack_rfi_mask, unpack_rfi_mask


class ExamplePythonTransform(GpuPythonTransform):
    """Masks every sample more than ``sigma`` standard deviations from its row's mean.

    Per (beam, channel) row, over time (all ``nt_padded`` samples): the mean and variance of the
    intensity at the good samples, then every sample with ``|intensity - mean| > sigma * sqrt(variance)`` is masked.
    The intensity is not modified. A row with no good samples, or with zero variance, has
    nothing masked. The mask must have one channel per channel of the intensity
    (``nfreq_rfi == nfreq``), as for the clippers.

    This is :class:`GpuIntensityClipper` with ``axis='time'``, ``Df = Dt = 1``, ``niter = 1``
    and ``two_pass = True``, except for two details of the real thing: the clipper also
    rejects a variance below the ``wrms_eps_2`` cutoff, masking the whole row, and it uses
    ``>=`` where this uses ``>``. It is here as the example to copy when writing a transform
    in cupy, not as something to run.

    Attributes (read-only): ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``,
    ``nt_postpadding``, ``nt_padded``, ``scratch_nelts`` and ``pstate_nelts`` (always 0), and
    ``sigma``.
    """

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, sigma=3.0):
        # scratch_nelts stays 0: cupy allocates the few temporaries below from its pool.
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)

        if nfreq_rfi != nfreq:
            raise ValueError(f'ExamplePythonTransform: expected nfreq_rfi == nfreq, got nfreq={nfreq},'
                             f' nfreq_rfi={nfreq_rfi}')
        if not (sigma > 0):
            raise ValueError(f'ExamplePythonTransform: expected sigma > 0, got {sigma!r}')
        self.sigma = float(sigma)

    def launch_checked(self, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0):
        import cupy as cp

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
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        cls.check_yaml_keys(d, ['sigma'])
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, sigma=d['sigma'])
