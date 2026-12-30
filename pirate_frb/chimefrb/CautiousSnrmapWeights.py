"""CautiousSnrmapWeights: the peak-finding weights from known noise levels, as a transform.

The weights are computed from the known noise level of every channel.

The test is test_cautious_snrmap_weights.py.
"""

import numpy as np

from ..varmap import DetrendedVarianceMap
from .GpuPythonTransform import GpuPythonTransform


# The noise level is averaged over steps of this many samples, and each step gets one set of weights.
NT_STEP = 512

# The peak-finding kernels are between 1 and 64 input samples long. On average, a kernel looks at the noise this
# many samples before the time that its output belongs to.
KERNEL_DELAY = 16


# The map of the last CautiousSnrmapWeights, as (parameters, map). See _get_map().
_last_map = None


def _get_map(config, **kwargs):
    """DetrendedVarianceMap(config, **kwargs), or the last one if it had the same parameters.

    A chain is built again for every beam of a run, and the map takes 3 seconds. The arrays of the map are in host
    memory, so that the next chain can be on another GPU."""

    global _last_map
    key = (config.to_yaml_string(), kwargs)
    if (_last_map is None) or (_last_map[0] != key):
        _last_map = (key, DetrendedVarianceMap(config, **kwargs))
    return _last_map[1]


class CautiousSnrmapWeights(GpuPythonTransform):
    """Peak-finding weights, computed from the noise level of the dedisperser's input.

    The weights bring the peak finder's output to units of its standard deviation, if the noise level of
    the dedisperser's input is known. The transform is usually an element of a pipeline file, and
    constructed by :class:`ChimePipelineConfig`.

    It comes after a detrender that scales every channel to a noise variance of its own choice, ``N_out``, and then
    subtracts smooth splines with equal weights in all channels. The dedisperser comes next. In such a chain, the
    variance of every output is a fixed function of ``N_out``, which is
    :class:`~pirate_frb.varmap.DetrendedVarianceMap`. So the weights are a prediction, and need no feedback from the
    dedisperser's output. The intensity and the RFI mask are not used.

    **Globals** (see :class:`PipelineContext`), where ``i`` is the tree, with ``N`` subbands and ``P`` profiles:

    - Reads ``N_out``, shape (1, nfreq, nt_padded/32), float32: the noise variance per sample of every channel, for
      every 32 samples. Channel 0 has the HIGHEST frequency, as in the dedisperser's input
      (:class:`ChimeDedisperser`).
    - Creates ``snrmap_weights_{i}``, shape (1, ndm_wt, nt_wt, N, P), float32: the block's peak-finding weights. They
      are finite and nonnegative.

    **Noise that changes with time.** At high DM, a pulse takes up to 4 minutes to cross the band. So every channel
    must contribute the ``N_out`` of the time when the pulse was there. For this, the transform keeps the noise levels
    of the last minutes, in the form of sums over 256 groups of neighboring channels, one set per step of 512 samples
    (``NT_STEP``). The weights are computed for the middle of each step, from sums that are interpolated linearly
    between the middles of the steps.

    A time step of the weights array that is shorter than 512 samples gets the weight of the step that it is in. If it
    is longer, it gets the smallest of its steps' weights.

    **The weight is 0**

    - as long as the dedispersion sweep reaches back before block 0, by the rule of
      ``DedispersionPlan.compute_steady_state_it0()``. (Up to 33 seconds in the first tree and 258 seconds in the last
      one, at CHIME's size.)
    - where the subband has too little noise of its own to trust the prediction, or where ``N_out`` is not finite: see
      :meth:`DetrendedVarianceMap.flag() <pirate_frb.varmap.DetrendedVarianceMap.flag>`.
    - in DM cells whose middle is below ``dm_min``.

    In a prelude block (``ctx.is_prelude``), the transform does nothing. After that, ``ctx.iblock`` must count the
    blocks 0, 1, 2, ..., since the dedisperser starts at block 0 too. One beam only. It doesn't wait for the GPU.

    In a yaml file (the numbers are those of CHIME)::

        class_name: CautiousSnrmapWeights
        nt_node: 512
        nfreq_intervals: 6
        guard: true
        dm_min: 13.0
        channel_correlation: [0.187, 0.115, 0.048, 0.015, 0.003, 0.001, 0, 0, 0, 0, 0.001, 0.003, 0.012, 0.042, 0.105, 0.181]

    ``nt_node`` and ``nfreq_intervals`` must be those of the detrender. Otherwise the weights are wrong. This class can't notice
    it, but :class:`ChimePipelineConfig` refuses such a pipeline file.

    Attributes (read-only). Those per tree are lists of length ``ntrees``:

    - ``config`` -- the DedispersionConfig.
    - ``nt_node``, ``nfreq_intervals`` (int), ``dm_min`` (float) -- the constructor's arguments.
    - ``map`` -- the :class:`~pirate_frb.varmap.DetrendedVarianceMap`, with its arrays in host memory. It has the two
      other arguments.
    - ``ntrees`` (int), ``wt_shapes`` (list of tuple) -- number of trees, shapes of the globals
      ``snrmap_weights_{i}``.
    - ``nsteps`` (int) -- steps of 512 samples per block.
    - ``nblocks`` (int) -- blocks so far, the prelude not included.
    - ``first_step`` (list) -- shape (ndm_wt,): the first step whose weights can be nonzero, counted from the start of
      block 0.
    - ``ring_length`` (int) -- how many steps are kept.

    """

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dedispersion_config, *, nt_node,
                 nfreq_intervals, guard, dm_min, channel_correlation):
        """Compute the variance map.

        This takes about 3 seconds at CHIME's size, except if the last CautiousSnrmapWeights had the same
        parameters.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry (see :class:`GpuTransform`), with ``nbeams = 1``, and ``nt_unpadded`` a multiple of 512.
            ``nfreq`` and ``nt_unpadded`` must be the channels and the ``time_samples_per_chunk`` of
            ``dedispersion_config``.
        dedispersion_config : DedispersionConfig
            The dedisperser's. Early triggers and any set of subbands are allowed. See
            :class:`~pirate_frb.varmap.DetrendedVarianceMap` for the requirements.
        nt_node, nfreq_intervals : int
            Parameters of the detrender before the dedisperser: distance between two nodes of its time splines, in
            samples, and number of intervals of its frequency splines.
        guard : bool
            Whether to raise the predicted variance by an amount that matters if few channels have most of the noise.
        dm_min : float
            DM cells of the weights array whose middle is below this value (in pc/cm^3) get weight 0. The variance
            changes a lot within the lowest cells, and most of what is found there is RFI.
        channel_correlation : list of float, or None
            Correlation coefficients of the noise in the channels F and F+16, for F mod 16 = 0, ..., 15, where F=0 is
            the highest frequency. CHIME's channelizer causes such correlations. None means independent channels.

        """

        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)

        want = (1, int(dedispersion_config.get_total_nfreq()), int(dedispersion_config.time_samples_per_chunk))
        if (nbeams, nfreq, nt_unpadded) != want:
            raise ValueError(f'CautiousSnrmapWeights: expected (nbeams, nfreq, nt_unpadded) = {want}, from the dedispersion'
                             f' config (one beam only), got ({nbeams}, {nfreq}, {nt_unpadded})')
        if nt_unpadded % NT_STEP:
            raise ValueError(f'CautiousSnrmapWeights: expected nt_unpadded to be a multiple of {NT_STEP}, got {nt_unpadded}')
        if not isinstance(guard, bool):
            raise ValueError(f'CautiousSnrmapWeights: expected guard to be True or False, got {guard!r}')
        if not (0 <= dm_min < np.inf):
            raise ValueError(f'CautiousSnrmapWeights: expected dm_min >= 0, got {dm_min!r}')
        if channel_correlation is not None:
            channel_correlation = [float(x) for x in channel_correlation]

        self.config = dedispersion_config
        self.nt_node = int(nt_node)
        self.nfreq_intervals = int(nfreq_intervals)
        self.dm_min = float(dm_min)
        self.nsteps = nt_unpadded // NT_STEP
        self.nblocks = 0

        # input_freq_descending: channel 0 has the highest frequency, a convention that this class shares with
        # ChimeDedisperser.
        self.map = _get_map(dedispersion_config, nt_node=self.nt_node, nfreq_intervals=self.nfreq_intervals,
                            nt_unpadded=nt_unpadded, nt_postpadding=nt_postpadding, guard=guard,
                            input_freq_descending=True, channel_correlation=channel_correlation)

        self._plan = self.map.response.plan
        self._trees = self._plan.trees             # plan.trees builds a new list on each access
        self.ntrees = len(self._trees)
        self.wt_shapes = [(1, int(t.ndm_wt), int(t.nt_wt), int(t.frequency_subbands.N), int(t.nprofiles))
                          for t in self._trees]
        self.first_step = [self._find_first_step(i) for i in range(self.ntrees)]

        # How long before the middle of a step do its outputs see each group of channels, and each subband? In steps. (The
        # weights of a step are for the output time in its middle.)
        self._delays = [tuple((tau + KERNEL_DELAY) / NT_STEP for tau in self.map.lags(i)) for i in range(self.ntrees)]

        # The last step of a block looks back over the longest delay, and the present block is stored too.
        longest = int(np.ceil(max(delay.max() for delays in self._delays for delay in delays)))
        self.ring_length = self.nsteps * int(np.ceil((longest + self.nsteps) / self.nsteps))


    def _find_first_step(self, itree):
        """For each DM cell of the weights array, the first step whose outputs are all steady (see the class docstring)."""

        # it0 is in units of the tree's coarse time samples. An element of the weights array covers several DM indices
        # of coarse_snr, and the last one has the longest sweep.
        tree = self._trees[itree]
        it0 = np.asarray(self._plan.compute_steady_state_it0(itree)).reshape(int(tree.ndm_wt), -1)[:, -1]
        return -(-it0 * (self.nt_unpadded // int(tree.nt_out)) // NT_STEP)


    yaml_context_keys = ('dedispersion_config',)

    def to_yaml_dict(self):
        rho = self.map.channel_correlation
        rho = None if (rho is None) else rho.tolist()
        return {'class_name': 'CautiousSnrmapWeights', 'nt_node': self.nt_node, 'nfreq_intervals': self.nfreq_intervals,
                'guard': self.map.guard, 'dm_min': self.dm_min, 'channel_correlation': rho}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, *, dedispersion_config=None):
        """From the yaml form in the class docstring. The reader supplies ``dedispersion_config``."""
        keys = ['nt_node', 'nfreq_intervals', 'guard', 'dm_min', 'channel_correlation']
        cls.check_yaml_keys(d, keys)
        if dedispersion_config is None:
            raise ValueError('CautiousSnrmapWeights.from_yaml_dict: needs the dedispersion config (the'
                             ' dedispersion_config= argument of the reader)')
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dedispersion_config, **{k: d[k] for k in keys})


    def declare_arrays(self, ctx):
        import cupy as cp

        self.pa_N_out = self.attach_global(ctx, 'N_out', (1, self.nfreq, self.nt_padded // 32), 'float32')
        self.pa_weights = [self.create_global(ctx, f'snrmap_weights_{i}', shape, 'float32')
                           for (i, shape) in enumerate(self.wt_shapes)]

        # A ring buffer of noise states, see DetrendedVarianceMap.noise_state(). The last axis is the step, modulo
        # ring_length.
        nq = 2 if (self.map.channel_correlation is None) else 3
        self.pa_group_sums = self.add_pstate(ctx, 'group_sums', (1, nq, 256, self.ring_length), 'float32')

        self._gpu_map = self.map.to_cupy()
        self._gpu_delays = [tuple(self._split_delay(delay) for delay in delays) for delays in self._delays]
        self._gpu_allowed = []
        for tree in self._trees:
            # The DM in the middle of each cell.
            dm = tree.dm_min + (np.arange(tree.ndm_wt) + 0.5) * (tree.dm_max - tree.dm_min) / tree.ndm_wt
            self._gpu_allowed.append(cp.asarray(dm >= self.dm_min))
        self._gpu_first_step = [cp.asarray(x) for x in self.first_step]


    def launch_checked(self, intensity, rfi_mask, ctx):
        import cupy as cp

        if ctx.is_prelude:
            return
        if ctx.iblock != self.nblocks:
            raise RuntimeError(f'CautiousSnrmapWeights: expected ctx.iblock={self.nblocks}, got {ctx.iblock}: either the'
                               f' code that launches the chain does not set ctx.iblock, or it has skipped a block')

        # The noise states of the block's steps.
        N_out = ctx[self.pa_N_out][0, :, :self.nt_unpadded // 32]
        N_out = N_out.reshape(self.nfreq, self.nsteps, -1).mean(axis=2)
        ring = ctx[self.pa_group_sums][0]
        ring[:, :, self._ring_slice(self.nblocks)] = self._gpu_map.noise_state(N_out)

        steps = self.nblocks * self.nsteps + cp.arange(self.nsteps)

        for i in range(self.ntrees):
            # The noise of the subband itself, and the noise that the detrender's frequency fit carries into it from
            # the rest of the band. The latter enters while the pulse is in the subband, so all groups of channels are
            # read at one time.
            (delay, delay_mid) = self._gpu_delays[i]
            state = self._look_up(ring, steps, delay)
            V_outside = self._look_up(ring[0], steps, tuple(x[:, :, None] for x in delay_mid))

            variance = self._gpu_map.variances(i, state, V_outside)                      # (ndm_wt, N, P, nsteps)
            good = ~self._gpu_map.flag(i, state, V_outside)                              # (ndm_wt, N, nsteps)
            good &= self._gpu_allowed[i][:, None, None] & (steps >= self._gpu_first_step[i][:, None, None])
            good = good[:, :, None] & (variance > 0)
            weights = cp.where(good, 1 / cp.sqrt(cp.where(good, variance, 1)), 0)
            ctx[self.pa_weights[i]][0] = self._to_time_cells(weights, self.wt_shapes[i][2]).transpose(0, 3, 1, 2)

        self.nblocks += 1


    def group_sums(self, ctx):
        """The noise states of the last launched block, for diagnostics.

        Returns a view of shape (nq, 256, nsteps). See :meth:`DetrendedVarianceMap.noise_state()
        <pirate_frb.varmap.DetrendedVarianceMap.noise_state>`."""
        if self.nblocks == 0:
            raise RuntimeError('CautiousSnrmapWeights.group_sums(): no block has been launched yet')
        return ctx[self.pa_group_sums][0][:, :, self._ring_slice(self.nblocks - 1)]


    def _ring_slice(self, iblock):
        i = (iblock * self.nsteps) % self.ring_length
        return slice(i, i + self.nsteps)


    @staticmethod
    def _split_delay(delay):
        """Prepares a delay for _look_up().

        A step at time m, minus the delay, is between the steps m-n and m-n+1. Returns n, and the weight of
        the later step."""
        import cupy as cp

        # The later step is not in the future, also for the last step of a block: a pulse crosses every channel before
        # the time of the output, so all delays are positive (at least KERNEL_DELAY).
        n = np.ceil(delay)
        assert np.all(n >= 1)
        return (cp.asarray(n, dtype=cp.int64), cp.asarray(n - delay, dtype=cp.float32))


    def _look_up(self, sums, steps, delay):
        """Reads sums[..., j, m] at the times 'steps' minus 'delay', with linear interpolation in m.

        'delay' is from _split_delay(), and its last axis is the group j, or has length 1 if the delay is the same for
        all groups. The result has the axes of 'sums' before j, then the other axes of 'delay', then j, then 'steps'.
        """
        import cupy as cp

        (n, weight) = (x[..., None] for x in delay)
        ngroups = n.shape[-2] if (n.shape[-2] > 1) else sums.shape[-2]
        j = cp.arange(ngroups)[:, None]
        m = (steps - n) % self.ring_length
        before = sums[..., j, m]
        after = sums[..., j, (m+1) % self.ring_length]
        return before + weight * (after - before)


    def _to_time_cells(self, weights, nt_wt):
        """From one weight per step (the last axis) to 'nt_wt' weights per block."""
        import cupy as cp
        if nt_wt >= self.nsteps:
            return cp.repeat(weights, nt_wt // self.nsteps, axis=-1)
        return weights.reshape(weights.shape[:-1] + (nt_wt, -1)).min(axis=-1)
