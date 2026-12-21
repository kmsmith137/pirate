"""GpuJointDetrender: the joint time + frequency spline detrender, as a chimefrb transform.

The operator is defined by its numpy reference, ReferenceJointDetrender. For now the
computation is done by FastPythonJointDetrender (float64 cupy, about a second per beam at 16384
channels, synchronizing); CUDA kernels will replace it behind the same class, constructor and
yaml.
"""

from .FastPythonJointDetrender import FastPythonJointDetrender, KERNEL_MAX_ITERATIONS
from .GpuPythonTransform import GpuPythonTransform
from .utils import unpack_rfi_mask


class GpuJointDetrender(GpuPythonTransform):
    """Fits and subtracts smooth splines in time and in frequency JOINTLY, per beam: a weighted
    least-squares projection, with persistent state carrying a lookback from block to block.

    Per beam, the fit covers a window of ``nt_node + nt_padded`` samples: the ``nt_node``
    samples before the block (the "lookback", kept in ``pstate`` from the previous launch),
    then the whole block, postpadding included. The splines are cubic and C^1: in time, per
    channel, with a node every ``nt_node`` samples; in frequency, per time sample, with
    ``nfreq_intervals`` equal intervals over the band. Both families are fitted together to
    the good samples (weight 1 each), and the intensity is replaced by the data minus the fit
    on all ``nt_padded`` samples, and 0 at masked samples. Splines that the good samples do not
    constrain (dead channels, masked stretches) are dropped from the fit.
    :class:`~pirate_frb.chimefrb.ReferenceJointDetrender` states the operator exactly, and is
    what this class is tested against.

    The mask is not modified, unless ``mask_if_unconverged`` is true: the fit is solved
    iteratively, and a beam whose solve does not converge (relative residual above 3e-5) then
    has its mask cleared for the whole block. Either way, the beam's flag is counted in
    ``flag_counts``.

    **Persistent state.** ``pstate`` holds the lookback: the transform's INPUT intensity and
    mask at the last ``nt_node`` samples of the block's UNPADDED part, which are the samples
    just before the next block. So the launches of one ``pstate`` must be consecutive blocks
    of one stream (a transform cannot check that: unrelated blocks give a meaningless but
    harmless lookback), and an all-zero ``pstate`` is a fully masked lookback, the right start
    of a stream. If the mask is cleared, the lookback is saved with the cleared mask.

    **Geometry.** ``nt_node`` is a positive multiple of 32; ``nt_unpadded`` is a multiple of
    ``nt_node``; and ``nt_postpadding`` is a multiple of ``nt_node``, at least ``nt_node``, so
    that the fit has data past the end of the block proper.

    **Speed.** The present implementation is float64 python and synchronizes the stream: about
    one second per beam and launch at 16384 channels. It runs its small eigendecompositions in
    numpy on the CPU, so set OMP_NUM_THREADS / OPENBLAS_NUM_THREADS on a shared machine.

    ``configs/chimefrb/rfi_21_03_07b.yml`` is the old CHIME chain with its two detrender pairs
    (GpuPolynomialDetrender, GpuSplineDetrender) replaced by this class (``pirate_frb cfrb
    joint_chain``). The yaml form has the three parameters, all required::

        class_name: GpuJointDetrender
        nt_node: 512
        nfreq_intervals: 6
        mask_if_unconverged: false

    Attributes (read-only):

    - ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded``,
      ``scratch_nelts`` (0), ``pstate_nelts`` -- see :class:`GpuTransform`.
    - ``nt_node``, ``nfreq_intervals``, ``mask_if_unconverged`` -- the constructor arguments.
    - ``flag_counts`` -- cupy int64 array (nbeams,): per beam, the launches whose solve did not
      converge, cumulative over the object's life (the caller reads and differences it; a
      chain shared by several streams adds them up).
    - ``iteration_counts`` -- the same shape: the solver's iterations, summed over launches.
    - ``tol_iteration_counts`` -- the iterations needed to reach a relative residual of 3e-5,
      summed over launches.
    - ``slow_counts`` -- the launches that needed more than 16 iterations to reach 3e-5. (The
      CUDA kernels stop after 16, so these are the launches they would flag.)
    """

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals,
                 mask_if_unconverged, *, maxiter=None):
        """
        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry (see :class:`GpuPythonTransform`), with the rules of the class docstring.
        nt_node : int
            The time node spacing, a positive multiple of 32.
        nfreq_intervals : int
            The number of equal frequency intervals, >= 1.
        mask_if_unconverged : bool
            If True, a beam whose solve does not converge has its mask cleared for the block.
        maxiter : int or None, optional, keyword-only
            FOR TESTS: the most solver iterations per beam and launch (None: the implementation's
            own); ``maxiter=1`` forces a flag on a mask that needs iterations. Not in the yaml.
        """
        import cupy as cp

        def is_int(x):
            return isinstance(x, int) and not isinstance(x, bool)

        if not (is_int(nt_node) and (nt_node >= 32) and (nt_node % 32 == 0)):
            raise ValueError(f'GpuJointDetrender: expected nt_node to be a positive multiple of 32, got {nt_node!r}')

        # The lookback: intensity (nbeams, nfreq, nt_node) as float32, then the mask's words
        # (nbeams, nfreq_rfi, nt_node/32) as uint32 bits in float32 slots. All zeros = all masked.
        pstate_split = nbeams * nfreq * nt_node
        pstate_nelts = pstate_split + nbeams * nfreq_rfi * (nt_node // 32)
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, pstate_nelts=pstate_nelts)
        self._pstate_split = pstate_split

        if (self.nt_unpadded % nt_node) or (self.nt_postpadding < nt_node) or (self.nt_postpadding % nt_node):
            raise ValueError(f'GpuJointDetrender: expected nt_unpadded and nt_postpadding to be multiples of'
                             f' nt_node={nt_node}, with nt_postpadding >= nt_node, got nt_unpadded={self.nt_unpadded},'
                             f' nt_postpadding={self.nt_postpadding}')
        if not (is_int(nfreq_intervals) and (nfreq_intervals >= 1)):
            raise ValueError(f'GpuJointDetrender: expected nfreq_intervals to be an integer >= 1, got {nfreq_intervals!r}')
        if not isinstance(mask_if_unconverged, bool):
            raise ValueError(f'GpuJointDetrender: expected mask_if_unconverged to be a bool, got {mask_if_unconverged!r}')

        self.nt_node = nt_node
        self.nfreq_intervals = nfreq_intervals
        self.mask_if_unconverged = mask_if_unconverged
        self.solver = FastPythonJointDetrender(self.nfreq, nt_node + self.nt_padded, nt_node, nfreq_intervals, maxiter=maxiter)

        self.flag_counts = cp.zeros(self.nbeams, dtype=cp.int64)
        self.iteration_counts = cp.zeros(self.nbeams, dtype=cp.int64)
        self.tol_iteration_counts = cp.zeros(self.nbeams, dtype=cp.int64)
        self.slow_counts = cp.zeros(self.nbeams, dtype=cp.int64)

    def launch_checked(self, intensity, rfi_mask, scratch, pstate):
        import cupy as cp

        (B, F, C, U, h) = (self.nbeams, self.nfreq, self.nfreq_rfi, self.nt_unpadded, self.nt_node)
        look_intensity = pstate[:self._pstate_split].reshape(B, F, h)
        look_mask = pstate[self._pstate_split:].view(cp.uint32).reshape(B, C, h // 32)

        for b in range(B):
            # The window: the lookback, then the block.
            d = cp.concatenate([look_intensity[b], intensity[b]], axis=1)
            good = unpack_rfi_mask(cp.concatenate([look_mask[b], rfi_mask[b]], axis=1))

            # The next block's lookback, from this block's INPUT: copied before the output
            # overwrites the intensity.
            next_intensity = intensity[b, :, U-h:U].copy()
            next_mask = rfi_mask[b, :, (U-h)//32:U//32].copy()

            (out, info) = self.solver.detrend(d, good)
            intensity[b] = out[:, h:]

            if info['flagged'] and self.mask_if_unconverged:
                rfi_mask[b] = 0
                next_mask[...] = 0

            look_intensity[b] = next_intensity
            look_mask[b] = next_mask

            self.flag_counts[b] += int(info['flagged'])
            self.iteration_counts[b] += info['niter']
            self.tol_iteration_counts[b] += info['niter_tol']
            self.slow_counts[b] += int(info['niter_tol'] > KERNEL_MAX_ITERATIONS)

    def to_yaml_dict(self):
        return {'class_name': 'GpuJointDetrender', 'nt_node': self.nt_node, 'nfreq_intervals': self.nfreq_intervals,
                'mask_if_unconverged': self.mask_if_unconverged}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        cls.check_yaml_keys(d, ['nt_node', 'nfreq_intervals', 'mask_if_unconverged'])
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, d['nt_node'], d['nfreq_intervals'],
                   d['mask_if_unconverged'])
