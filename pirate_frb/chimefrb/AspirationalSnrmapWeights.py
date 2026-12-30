"""AspirationalSnrmapWeights: peak-finding weights from the measured noise variance, for a weighted detrender.

THE FORMULAS. An output of the dedisperser is denoted beta: a trial DM, an output time, a frequency subband n, and a profile p (one of
the peak-finding kernels). F is a channel, with F=0 the highest frequency. D is the dispersion delay from the top to the bottom of a
tree's band, in samples.

A. The noise variance of x, the dedisperser's input, in every channel and 32 samples. V is the variance of the raw data, W the weight by which
   the detrender multiplies, and n_good the number of samples that are not masked:

       v_F  =  (n_good / 32) W_F^2 V_F

   This is without the noise that the detrender removes, which comes in step E.

B. Sums over channels. The channels are divided into 256 groups j with equal steps of dispersion delay. For m = 1, 2 and a = 0, 1, 2:

       C[m,a,j](t)  =  sum_F  g_jF rho_a(F) v_F(t)^m

   g_jF is the share of channel F in group j. The functions rho_a take into account that a pulse with a high DM needs some time to cross a
   channel. C is kept in ring buffers, in steps of 32 samples for DMs in the first tree, and 128 samples for the higher DMs.

C. The sum along the dispersion sweep, over the groups of subband n. J is the number of groups in the tree's band:

       T[m,a,n](D,t)  =  sum_j  C[m,a,j](t - lag_j),     lag_j = D (1 - (j + 1/2)/J) + (mean delay of the kernels)

       Y[m]_beta  =  sum_a  U_beta,a max(T[m,a,n])

   The maximum is over a DM cell and a time cell of the weights array. Y[1] is the variance of the output, if the detrender removes no noise.

D. The weight is

       w_beta  =  1 / sqrt(c_beta q_beta Y[1]_beta)

   c_beta (1.00 to 1.08) is due to noise that is correlated between channels. The weight is 0 if the noise comes from too few channels:

       n_eff / (number of channels)  =  Y[1]^2 / (Y[2] Y_flat)  <=  min_neff      where Y_flat is Y[1] for v=1

E. q_beta is the share of the noise that survives the detrender. It is small at low DM, for long kernels. It depends on the weights
   of the detrender's fit, so in the trees that start at DM 0, it is computed in every block, from the averages of (n_good/32) W_F and v_F over the block
   (class DetrenderLossTable). In the other trees, it is q_typ, which is q for the noise of an ordinary beam. A lower limit is q_typ/2.

The arrays that only depend on the config (g, rho, U, Y_flat, c, q_typ) are computed in SweepWeightTables.py. Steps C and D are CUDA kernels, in
SweepWeightKernels.cu. ReferenceAspirationalSnrmapWeights.py has all steps in numpy, for one element of the weights at a time.

The test is test_aspirational_snrmap_weights.py.
"""

from types import SimpleNamespace

import numpy as np

from ..pirate_pybind11 import launch_sweep_sums, launch_sweep_weights
from .GpuPythonTransform import GpuPythonTransform
from .SweepWeightTables import (CORRELATED_DISTANCE, NGROUPS, NT_CELL, Q_MAX, SweepWeightTables, read_loss_correction,
                                read_typical_noise)


# For each ring buffer: the length of its time steps, and the distance of the output times where the variance is computed. In samples.
NT_STEP = {'fine': 32, 'coarse': 128}
NT_GRID = {'fine': 32, 'coarse': 64}

# The variance v is limited to this value, so that its square is finite. It also replaces NaN. (Such a channel then has all the noise
# of an output, which gets weight 0 because of 'min_neff'.)
V_MAX = 1.0e15


# The tables of the last AspirationalSnrmapWeights, as (parameters, tables). See _get_tables().
_last_tables = None


def _get_tables(config, typical_noise, loss_correction, channel_correlation, **detrender):
    """SweepWeightTables(...), or the last one if it had the same parameters.

    A chain is built again for every beam of a run, and the tables take 10 seconds. They are in host memory, so that the
    next chain can be on another GPU."""

    global _last_tables
    arrays = [channel_correlation, *typical_noise]
    for t in (loss_correction or []):
        arrays += [t.subband, t.delay, t.correction]
    key = (config.to_yaml_string(), detrender, [(x.shape, x.tobytes()) for x in arrays])
    if (_last_tables is None) or (_last_tables[0] != key):
        _last_tables = None                                          # they have 0.6 GB: don't keep both
        _last_tables = (key, SweepWeightTables(config, typical_noise=typical_noise, loss_correction=loss_correction,
                                               channel_correlation=channel_correlation, **detrender))
    return _last_tables[1]


class AspirationalSnrmapWeights(GpuPythonTransform):
    """Peak-finding weights, predicted from the noise variance of every channel at every moment.

    The peak finder looks for outputs of the dedisperser that are much larger than their noise. This transform computes how much
    noise each output has, and gives it the weight 1/(standard deviation). It is usually an element of a pipeline file, and
    constructed by :class:`ChimePipelineConfig`.

    The noise of the input is known: an earlier transform (:class:`AspirationalVarianceEstimator`) has measured the
    variance of every channel, every 32 samples. An output is a sum over channels, each at the time when a pulse with this DM
    crosses it. So its variance is a sum too. In addition, a detrender before the dedisperser removes some of the noise,
    mostly at low DM. The weights are a prediction: they follow changes of the noise and of the RFI mask immediately, and need no
    feedback from the dedisperser's output. The intensity is not used.

    The detrender must be one that fits smooth splines in time and in frequency, where every good sample has the weight ``W``,
    subtracts them, and multiplies by ``W``. Masked samples must be 0 in its output.

    **Globals** (see :class:`PipelineContext`), where ``i`` is the tree, with ``N`` subbands and ``P`` profiles:

    - Reads ``V`` and ``W``, shape (1, nfreq, (nt_node + nt_padded)/32), float32: the noise variance of the intensity before the
      detrender, and the detrender's weights, for every 32 samples. They start ``nt_node`` samples BEFORE the block. ``W = 0``
      means that the data are not used. Both must be finite, and in units such that ``W^2 V`` is between 1e-18 and 1e15 where
      it isn't 0 (float32 must be able to hold its square).
    - Creates ``snrmap_weights_{i}``, shape (1, ndm_wt, nt_wt, N, P), float32: the block's peak-finding weights. They are finite
      and nonnegative.

    The RFI mask is read, but not changed. It must be the one that the detrender has used, or cleared after a failed fit.

    **The weight is 0** (and the output is not searched)

    - as long as the dispersion sweep reaches back to before block 0. At CHIME's size, this takes up to 33 seconds in the first
      tree, and 259 seconds in the last one.
    - if the noise comes from too few channels: if the effective number of channels, (sum v)^2 / (sum v^2), is less than ``min_neff``
      times the number of channels of the subband. Then the output is a few channels with RFI or a gain problem, or most of the band is
      masked.

    **What the weights don't know:** RFI that is neither masked nor in ``V``. Then the weights are too large.

    **If the detrender's fit has failed,** then the block is 0, and the detrender has cleared the RFI mask. So the weights are right: this
    block adds no noise to the sums that contain it.

    **The dedispersion config** must have weights with a time resolution of 512 input samples in every tree. At low DM, the noise that the
    detrender removes changes quickly with DM, so ``wt_dm_downsampling = 16`` is recommended.

    In a prelude block (``ctx.is_prelude``), the transform does nothing. After that, ``ctx.iblock`` must count the blocks 0, 1, 2,
    ..., since the dedisperser starts at block 0 too. One beam only. It doesn't wait for the GPU.

    **Start-up time.** Constructing the :class:`PipelineContext` takes about 10 seconds at CHIME's size, since the transform computes tables
    that depend on the dedispersion config and the detrender. They are kept for the next AspirationalSnrmapWeights, if it has the
    same parameters. The tables need 0.6 GB of GPU memory.

    In a yaml file (the numbers are those of CHIME)::

        class_name: AspirationalSnrmapWeights
        nt_node: 512
        nfreq_intervals: 6
        min_neff: 0.1
        channel_correlation: [0.187, 0.115, 0.048, 0.015, 0.003, 0.001, 0, 0, 0, 0, 0.001, 0.003, 0.012, 0.042, 0.105, 0.181]
        typical_noise: chime_typical_noise.npz
        loss_correction: chime_sb2_et_loss_correction.npz

    The last two are data files. A name without a directory is a file in ``pirate_frb/chimefrb/data/``. The array ``description`` in each file
    says where the numbers come from.

    - ``typical_noise`` is the noise of an ordinary beam. It decides how much noise the detrender removes in the trees that don't start at
      DM 0, where this depends little on the noise. In the first tree, it only gives a lower limit.
    - ``loss_correction`` has small corrections for the noise that the detrender removes. It changes single weights by up to 8%, and 0.6%
      rms. It is only valid for one set of trees and one detrender. ``null`` means that there are no corrections.

    ``nt_node`` and ``nfreq_intervals`` must be those of the detrender. Otherwise the weights are wrong. This class doesn't notice a wrong
    ``nfreq_intervals`` (except if ``loss_correction`` is for another value), but :class:`ChimePipelineConfig` refuses such a pipeline file.

    Attributes (read-only). Those per tree are lists of length ``ntrees``:

    - ``config`` -- the DedispersionConfig.
    - ``nt_node``, ``nfreq_intervals`` (int), ``min_neff`` (float), ``channel_correlation`` (array), ``typical_noise``,
      ``loss_correction`` (str) -- the constructor's arguments.
    - ``tables`` -- the ``SweepWeightTables``, with its arrays in host memory. None before the context is constructed.
    - ``ntrees`` (int), ``wt_shapes`` (list of tuple) -- number of trees, shapes of the globals ``snrmap_weights_{i}``.
    - ``nblocks`` (int) -- blocks so far, the prelude not included.
    - ``q`` (list) -- the share of the noise that survives the detrender, in the last block: a cupy array of shape (ncells, N, P), where
      ``ncells`` is a divisor of ``ndm_wt``. None before the first block.
    """

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dedispersion_config, *, nt_node, nfreq_intervals,
                 min_neff, channel_correlation, typical_noise, loss_correction):
        """Reads the two data files. The tables are computed later, see the class docstring.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry (see :class:`GpuTransform`), with ``nbeams = 1``. ``nfreq`` and ``nt_unpadded`` must be the channels and the
            ``time_samples_per_chunk`` of ``dedispersion_config``.
        dedispersion_config : DedispersionConfig
            The dedisperser's. See the class docstring for the requirements. Early triggers and any set of subbands are allowed.
        nt_node, nfreq_intervals : int
            Parameters of the detrender before the dedisperser: distance between two nodes of its time splines, in samples, and
            number of intervals of its frequency splines.
        min_neff : float
            In [0,1): smallest effective number of channels, as a fraction of the channels of the subband.
        channel_correlation : list of float, or None
            Correlation coefficients of the noise in the channels F and F+16, for F mod 16 = 0, ..., 15, where F=0 is the highest
            frequency. CHIME's channelizer causes such correlations. None means independent channels.
        typical_noise : str
            An .npz file with the noise of an ordinary beam, see the class docstring. It is also used for the effect of
            ``channel_correlation``.
        loss_correction : str or None
            An .npz file with correction factors, see the class docstring.

        Raises
        ------
        ValueError
            On an argument that is not allowed, or if a file is for another dedispersion config or another detrender.
        """

        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
        name = type(self).__name__

        want = (1, int(dedispersion_config.get_total_nfreq()), int(dedispersion_config.time_samples_per_chunk))
        if (nbeams, nfreq, nt_unpadded) != want:
            raise ValueError(f'{name}: expected (nbeams, nfreq, nt_unpadded) = {want}, from the dedispersion config (one beam only),'
                             f' got ({nbeams}, {nfreq}, {nt_unpadded})')
        if nt_unpadded % NT_CELL:
            raise ValueError(f'{name}: expected nt_unpadded to be a multiple of {NT_CELL}, got {nt_unpadded}')
        for (i, t) in enumerate(dedispersion_config.primary_trees):
            if (int(t.wt_time_downsampling) << i) != NT_CELL:
                raise ValueError(f'{name}: expected weights with a time resolution of {NT_CELL} input samples in all trees, but'
                                 f' primary tree {i} has wt_time_downsampling={t.wt_time_downsampling}, i.e. {t.wt_time_downsampling << i} input samples')
            if int(t.wt_dm_downsampling) % 4:
                raise ValueError(f'{name}: expected wt_dm_downsampling to be a multiple of 4, got {t.wt_dm_downsampling}')
        if int(dedispersion_config.toplevel_tree_rank) < 8:
            raise ValueError(f'{name}: expected toplevel_tree_rank >= 8, got {dedispersion_config.toplevel_tree_rank}')

        (nt_node, nfreq_intervals) = (int(nt_node), int(nfreq_intervals))
        if (nt_node < 32) or (nt_node % 32):
            raise ValueError(f'{name}: expected nt_node to be a positive multiple of 32, got {nt_node}')
        if (nt_unpadded % nt_node) or (nt_postpadding % nt_node):
            raise ValueError(f'{name}: nt_unpadded={nt_unpadded} and nt_postpadding={nt_postpadding} must be multiples of {nt_node=}')
        if nfreq_intervals < 1:
            raise ValueError(f'{name}: expected nfreq_intervals >= 1, got {nfreq_intervals}')
        if not (0 <= min_neff < 1):
            raise ValueError(f'{name}: expected min_neff to be in [0,1), got {min_neff!r}')

        self.channel_correlation = np.array(np.zeros(CORRELATED_DISTANCE) if (channel_correlation is None) else channel_correlation, dtype=float)
        if (self.channel_correlation.shape != (CORRELATED_DISTANCE,)) or not np.all(np.abs(self.channel_correlation) < 1):
            raise ValueError(f'{name}: expected channel_correlation to be {CORRELATED_DISTANCE} numbers between -1 and 1, or None, got {channel_correlation}')

        self.config = dedispersion_config
        self.nt_node = nt_node
        self.nfreq_intervals = nfreq_intervals
        self.min_neff = float(min_neff)
        self.typical_noise = str(typical_noise)
        self.loss_correction = None if (loss_correction is None) else str(loss_correction)

        self._detrender = dict(nt_node=nt_node, nfreq_intervals=nfreq_intervals, nt_unpadded=int(nt_unpadded), nt_postpadding=int(nt_postpadding))
        self._typical_noise = read_typical_noise(self.typical_noise, self.config)
        self._loss_correction = None
        if self.loss_correction is not None:
            self._loss_correction = read_loss_correction(self.loss_correction, self.config, **self._detrender)

        from ..pirate_pybind11 import DedispersionPlan
        trees = DedispersionPlan(self.config, mega_ringbuf=False, gpu_kernels=False).trees
        self.ntrees = len(trees)
        self.wt_shapes = [(1, int(t.ndm_wt), int(t.nt_wt), int(t.frequency_subbands.N), int(t.nprofiles)) for t in trees]
        self.tables = None
        self.nblocks = 0
        self.q = [None] * self.ntrees


    yaml_context_keys = ('dedispersion_config',)

    _yaml_keys = ('nt_node', 'nfreq_intervals', 'min_neff', 'channel_correlation', 'typical_noise', 'loss_correction')

    def to_yaml_dict(self):
        d = {k: getattr(self, k) for k in self._yaml_keys}
        d['channel_correlation'] = self.channel_correlation.tolist() if np.any(self.channel_correlation) else None
        return {'class_name': type(self).__name__, **d}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, *, dedispersion_config=None):
        """From the yaml form in the class docstring. The reader supplies ``dedispersion_config``."""
        cls.check_yaml_keys(d, cls._yaml_keys)
        if dedispersion_config is None:
            raise ValueError(f'{cls.__name__}.from_yaml_dict: needs the dedispersion config (the dedispersion_config= argument of the reader)')
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, dedispersion_config, **{k: d[k] for k in cls._yaml_keys})


    def declare_arrays(self, ctx):
        import cupy as cp
        import cupyx.scipy.sparse

        self.tables = _get_tables(self.config, self._typical_noise, self._loss_correction, self.channel_correlation, **self._detrender)
        trees = self.tables.trees
        self._output_times = [self._find_output_times(t) for t in trees]

        shape = (1, self.nfreq, (self.nt_node + self.nt_padded) // 32)
        self.pa_V = self.attach_global(ctx, 'V', shape, 'float32')
        self.pa_W = self.attach_global(ctx, 'W', shape, 'float32')
        self.pa_weights = [self.create_global(ctx, f'snrmap_weights_{i}', shape, 'float32') for (i, shape) in enumerate(self.wt_shapes)]

        # The ring buffers must reach back to the earliest time that launch_sweep_sums() reads. The present block is stored too.
        self.pa_rings = {}
        for ring in sorted(set(x.ring for x in self._output_times)):
            lookback = max(t.delay0 + t.ncells * t.ddelay - x.first for (t, x) in zip(trees, self._output_times) if x.ring == ring)
            nt = (-(-lookback // self.nt_unpadded) + 1) * self.nt_unpadded
            self.pa_rings[ring] = self.add_pstate(ctx, f'ring_{ring}', (1, 2, 3, NGROUPS, nt // NT_STEP[ring]), 'float32')

        # The sums along the sweeps, for one tree after another.
        self._sums_shapes = [(2, 3, t.ncells + 1, x.number, t.N) for (t, x) in zip(trees, self._output_times)]
        self.pa_sums = self.add_scratch(ctx, 'sums', (max(int(np.prod(shape)) for shape in self._sums_shapes),), 'float32')

        self._gpu_group_matrix = cupyx.scipy.sparse.csr_matrix(self.tables.group_matrix)
        self._gpu_loss = self.tables.loss.to_cupy([0])
        self._gpu_trees = []
        for t in trees:
            g = SimpleNamespace(**{k: cp.asarray(getattr(t, k)) for k in ['U', 'Y_flat', 'c', 'q_typ', 'first_cell']})
            g.correction = None if (t.correction is None) else cp.asarray(t.correction)
            self._gpu_trees.append(g)


    def _find_output_times(self, t):
        """The times, relative to the start of the block, at which the variance of a tree's outputs is computed. 't' is an element of
        SweepWeightTables.trees. Returns a namespace:

          ring      which ring buffer is used, a key of NT_STEP
          number, first, grid    how many times, the first one, and the distance between them
          per_cell  how many of them in a time cell of the weights array

        The time cells overlap: the times of a cell begin before its first sample and end after its last one. An output at
        time t can contain noise from all times between t - (length of the kernel) and t. And since C is an average over time steps, a
        short burst of noise is only completely in the sum at a time that is up to one step earlier or later."""

        ring = 'fine' if (t.gamma == 0) else 'coarse'
        (step, grid) = (NT_STEP[ring], NT_GRID[ring])
        before = -(-(t.kernel_length + step) // grid) * grid
        return SimpleNamespace(ring=ring, number=(before + self.nt_unpadded + step) // grid + 1, first=-before - t.kernel_delay,
                               grid=grid, per_cell=NT_CELL // grid)


    def launch_checked(self, intensity, rfi_mask, ctx):
        import cupy as cp

        if ctx.is_prelude:
            return
        if ctx.iblock != self.nblocks:
            raise RuntimeError(f'AspirationalSnrmapWeights: expected ctx.iblock={self.nblocks}, got {ctx.iblock}: either the code that'
                               f' launches the chain does not set ctx.iblock, or it has skipped a block')

        # Step A. 'w' is the average of (mask * W) over the 32 samples.
        nvbins = self.nt_unpadded // 32
        block = slice(self.nt_node // 32, self.nt_node // 32 + nvbins)
        (V, W) = (ctx[pa][0, :, block] for pa in (self.pa_V, self.pa_W))
        good = cp.bitwise_count(rfi_mask[0, :, None, :nvbins]).astype(cp.float32) / 32
        w = (W.reshape(self.nfreq_rfi, -1, nvbins) * good).reshape(self.nfreq, nvbins)
        v = w * W * V
        v = cp.where(v < V_MAX, v, V_MAX)

        # Step B.
        C = self._gpu_group_matrix @ cp.concatenate([v, v**2], axis=1)
        C = C.reshape(3, NGROUPS, 2, nvbins).transpose(2, 0, 1, 3)
        ring_pos = {}
        for (ring, pa) in self.pa_rings.items():
            n = self.nt_unpadded // NT_STEP[ring]
            ring_pos[ring] = (self.nblocks * n) % pa.shape[-1]
            ctx[pa][0, :, :, :, ring_pos[ring]:ring_pos[ring]+n] = C.reshape(C.shape[:3] + (n, -1)).mean(axis=4)

        # Step E, the part that is the same for all trees.
        state = self._gpu_loss.noise_state(cp.nan_to_num(w.mean(axis=1), posinf=0)[:, None], v.mean(axis=1)[:, None])

        stream_ptr = cp.cuda.get_current_stream().ptr

        for (i, (t, g, x)) in enumerate(zip(self.tables.trees, self._gpu_trees, self._output_times)):
            q = g.q_typ
            if t.gamma == 0:
                q = self._gpu_loss.surviving_share(0, state, g.correction)
                q = self._gpu_loss.max_over_cells(i, q, t.ndm_cell)[:, :, :, 0]
                q = cp.clip(cp.nan_to_num(q, nan=Q_MAX, posinf=Q_MAX), 0.5 * g.q_typ, Q_MAX).astype(cp.float32)
            self.q[i] = q

            # Steps C and D.
            sums = ctx[self.pa_sums][:int(np.prod(self._sums_shapes[i]))].reshape(self._sums_shapes[i])
            launch_sweep_sums(sums, ctx[self.pa_rings[x.ring]][0], nt_step=NT_STEP[x.ring], ring_pos=ring_pos[x.ring],
                              nring_new=self.nt_unpadded // NT_STEP[x.ring], tout0=x.first, dtout=x.grid, delay0=t.delay0, ddelay=t.ddelay,
                              ngroups=t.ngroups, nsegments=t.nsegments, n_to_flo=t.n_to_flo, n_to_fhi=t.n_to_fhi, stream_ptr=stream_ptr)
            launch_sweep_weights(ctx[self.pa_weights[i]][0], sums, g.U, g.Y_flat, cp.ascontiguousarray(g.c * q), g.first_cell,
                                 icell=self.nblocks * (self.nt_unpadded // NT_CELL), ntout_step=x.per_cell, min_neff=self.min_neff,
                                 stream_ptr=stream_ptr)

        self.nblocks += 1
