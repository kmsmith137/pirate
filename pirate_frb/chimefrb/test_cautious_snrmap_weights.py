"""Tests of CautiousSnrmapWeights.

Dispatched from ``python -m pirate_frb test --cfrb``. Needs a GPU. The accuracy of the variance map itself is tested
in pirate_frb.varmap. Here, the question is whether the weights are what the class docstring says, in particular
whether the noise level is read at the right time: a mistake there hardly changes the average variance over a long
run, so it would be easy to miss.

  1. Against plain loops (_test_against_loops), in every iteration. A small random config, and a random N_out that
     changes with time, with masked parts, chunks without any noise, and sometimes inf or nan. For a few random
     elements of the weights, the formula is written out with loops. Also: a prelude, the zeros at the start of the
     stream, and N_out in the postpadding, which must not be used.

  2. Exact variances (_test_exact), in every iteration. For one random output of a small config, the variance is
     computed without the map, as a sum over all input samples (_exact_response()). N_out drops and recovers, with a
     time constant of 8 seconds, around the time when the pulse crosses the band. The error of the map is larger than
     the effect of a small mistake in time. So the comparison is between two ratios, each of them the variance with
     this N_out, divided by the variance with constant N_out.

  3. Against the real dedisperser (_test_dedisperser_times), in two iterations: at CHIME's size, with and without
     early triggers. The input is a burst of noise in 1/32 of the band, half a second long. In every tree, DM cell and
     subband, the noise comes out of ChimeDedisperser at the time when the weights expect it.

  4. The yaml form, the refusals, and the map that is kept from one instance to the next (_test_yaml, _test_refusals).

MEASURED, with planted mistakes in CautiousSnrmapWeights, in 10 iterations of tests 1 and 2, and one of test 3. Noise
levels read one step (512 samples) too early: 7, 6 and 1 of them fail. Half a step: 7, 2 and 1. No interpolation
between the steps: 7, 2 and 1. The noise from outside the subband read at the time of the output: 5, 2 and 0. The
channels in the wrong order: 0, 1 and 1. A ring buffer that is one chunk too short: 5, 0 and 0.
"""

import numpy as np
import yaml

from . import ChimeDedisperser, Pipeline, PipelineContext
from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan, PrimaryTree
from ..utils import atomic_print
from ..varmap.tests import _map_config, _random_map_config, _random_noise, _variance_by_loops
from .CautiousSnrmapWeights import CautiousSnrmapWeights
from .test_chime_dedisperser_kernels import CHIME_CONFIG_YAML
from .test_pipeline import _expect_raise
from .testutils import ToyGlobalSource, default_rng as _default_rng, make_context, make_params, make_plan, make_transform
from .utils import transform_from_yaml_dict


def _random_config(rng):
    """A small config that CautiousSnrmapWeights accepts.

    The time cells of the weights array are shorter or longer than 512 samples."""

    config = _random_map_config(rng)
    nt = 512 * int(rng.choice([2, 4, 8]))
    # In samples of the tree. The largest value is often a whole chunk in the last tree.
    wt = (nt // 8) if (rng.random() < 0.5) else int(2 ** rng.integers(4, np.log2(nt // 8) + 1))
    trees = []
    for t in config.primary_trees:
        trees.append(PrimaryTree(t.num_early_triggers, t.max_width, 64, wt))
        wt = max(wt >> int(rng.integers(2)), 16)

    (config.time_samples_per_chunk, config.primary_trees) = (nt, trees)
    config.validate()
    return config


def _random_args(rng, config):
    """Random (geometry, kwargs) for make_transform(CautiousSnrmapWeights, geometry, config=config, **kwargs)."""

    nt_node = int(rng.choice([128, 256, 512]))
    dm_max = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False).trees[0].dm_max
    geometry = (1, int(config.get_total_nfreq()), 1, int(config.time_samples_per_chunk), nt_node * int(rng.integers(0, 3)))
    kwargs = dict(nt_node = nt_node,
                  nfreq_intervals = int(rng.integers(1, 7)),
                  guard = bool(rng.random() < 0.8),
                  dm_min = float(rng.choice([0, rng.uniform(0, 0.1) * dm_max])),
                  channel_correlation = rng.uniform(0, 0.2, size=16).tolist() if (rng.random() < 0.7) else None)
    return (geometry, kwargs)


class _Stream:
    """A chain with a CautiousSnrmapWeights, and a transform before it that creates 'N_out'."""

    def __init__(self, geometry, config, **kwargs):
        import cupy as cp

        (_, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding) = geometry
        nt_padded = nt_unpadded + nt_postpadding
        self.source = ToyGlobalSource(make_params(*geometry[3:]), {'N_out': ((1, nfreq, nt_padded // 32), 'float32')})
        (self.weights, plan) = make_transform(CautiousSnrmapWeights, geometry, config=config, **kwargs)
        self.chain = Pipeline([self.source, self.weights])
        self.ctx = make_context(self.chain, plan)
        self.arrays = (cp.zeros((1, nfreq, nt_padded), dtype=cp.float32),
                       cp.zeros((1, nfreq_coarse, nt_padded // 32), dtype=cp.uint32))
        self.nvbin = nt_unpadded // 32

    def launch(self, N_out, ichunk, is_prelude=False):
        """One chunk, where N_out has shape (nfreq, nvbin), without the postpadding. There, the transform gets nan."""
        import cupy as cp

        padding = cp.full((N_out.shape[0], self.arrays[1].shape[2] - self.nvbin), cp.nan, dtype=cp.float32)
        self.source.values['N_out'] = cp.concatenate([cp.asarray(N_out, dtype=cp.float32), padding], axis=1)
        (self.ctx.ichunk, self.ctx.is_prelude) = (ichunk, is_prelude)
        self.ctx.poison_for_test()
        self.chain.launch(*self.arrays, self.ctx)
        return [self.ctx.get_global(f'snrmap_weights_{i}')[0].get() for i in range(self.weights.ntrees)]


####################################   1. against plain loops   ####################################


def _cell_dms(tree):
    """The DM in the middle of each DM cell of the weights array."""
    return tree.dm_min + (np.arange(tree.ndm_wt) + 0.5) / tree.ndm_wt * (tree.dm_max - tree.dm_min)


def _weight_by_loops(t, itree, dc, n, p, step, history):
    """One weight, for one step of 512 samples counted from the start of chunk 0.

    'history' has the noise states of all steps, shape (nq, 256, number of steps). Returns (weight,
    variance, scale), where rounding errors of the variance are relative to 'scale'."""

    tree = t.map.response.plan.trees[itree]
    (gamma, e, ntree) = (int(tree.primary_tree_index), int(tree.early_trigger_level), t.map.response.ntree)
    (ncells, ngroups) = (int(tree.ndm_wt) << e, 256 >> e)
    j_mid = (tree.n_to_toplevel_flo(n) + tree.n_to_toplevel_fhi(n)) / 2 / (ntree // 256)       # middle of the subband
    first_cell = (ntree // 128) if (gamma > 0) else 0
    times = 512 * (np.arange(history.shape[2]) + 0.5)                      # middle of each step
    t_out = 512 * (step + 0.5) - 16

    state = np.zeros((len(history), ncells, ngroups))
    V_outside = np.zeros((ncells, 256))
    for c in range(dc << e, (dc + 1) << e):
        delta = 64 * (first_cell + c + 0.5)
        for q in range(len(history)):
            for j in range(ngroups):
                tau = 2**gamma * delta * (2.0**-e - (j + 0.5) / 256)
                state[q, c, j] = np.interp(t_out - tau, times, history[q, j])
        for j in range(256):
            tau = 2**gamma * delta * (2.0**-e - j_mid / 256)
            V_outside[c, j] = np.interp(t_out - tau, times, history[0, j])
    (variance, flag, scale) = _variance_by_loops(t.map, itree, dc, n, p, state, V_outside)

    # The longest sweep that ends at the first sample of the step must be after the start of chunk 0. A sweep is as
    # long as the largest delay in the cell, plus twice the longest kernel, rounded up to a time cell of coarse_snr.
    longest = (first_cell * 64 >> e) + 64 * (dc + 1) - 1 + 4 * int(tree.primary_tree.max_width)
    steady = (512 * step >= -(-longest // int(tree.time_downsampling)) * int(tree.time_downsampling) * 2**gamma)

    good = steady and (_cell_dms(tree)[dc] >= t.dm_min) and (not flag) and (variance > 0)
    return (variance**-0.5 if good else 0.0, variance, scale)


def _test_against_loops(rng):
    """Test 1 (module docstring), one random run. Returns a summary string."""

    config = _random_config(rng)
    (geometry, kwargs) = _random_args(rng, config)
    stream = _Stream(geometry, config, **kwargs)
    t = stream.weights
    (nfreq, nsteps, trees) = (t.nfreq, t.nsteps, t.map.response.plan.trees)

    # The noise jumps between 6 spectra. In addition, it changes from one vbin (32 samples) to the next. Or it is
    # constant.
    longest = max(int(x.max()) for x in t.first_step)
    nchunks = -(-longest // nsteps) + int(rng.integers(1, 5))                # in the last chunk, all sweeps are filled
    spectra = np.concatenate([_random_noise(rng, nfreq, 5), np.zeros((nfreq, 1))], axis=1)     # the last one: no noise
    which = np.repeat(rng.choice(6, p=[0.19]*5 + [0.05], size=nchunks), nsteps * 16)
    constant = (rng.random() < 0.2)
    if constant:
        which[:] = 0
    N_out = (spectra[:, which] * (1 if constant else rng.uniform(0.5, 1.5, size=(nfreq, len(which))))).astype(np.float32)
    if (not constant) and (rng.random() < 0.3):
        N_out[rng.integers(nfreq), rng.integers(N_out.shape[1])] = rng.choice([np.nan, np.inf])

    # Prelude chunks do nothing.
    for _ in range(rng.integers(3)):
        assert all(np.all(np.isnan(w)) for w in stream.launch(spectra[:, which[:16*nsteps]], -1, is_prelude=True))
        assert (t.nchunks == 0) and not stream.ctx[t.pa_group_sums].any()

    with np.errstate(invalid='ignore'):                                    # inf * 0
        history = t.map.noise_state(N_out.reshape(nfreq, nchunks * nsteps, 16).mean(axis=2, dtype=np.float64))

    (worst, nzero, nchecked) = (0.0, 0, 0)
    for k in range(nchunks):
        weights = stream.launch(N_out[:, 16*nsteps*k : 16*nsteps*(k+1)], k)
        got = t.group_sums(stream.ctx).get()
        assert np.allclose(got, history[:, :, nsteps*k : nsteps*(k+1)], rtol=1.0e-5, equal_nan=True)
        for (w, shape) in zip(weights, t.wt_shapes):
            assert (w.shape == shape[1:]) and np.all(np.isfinite(w)) and np.all(w >= 0)

        for _ in range(3 if (rng.random() < 0.5) else 0):
            itree = int(rng.integers(len(trees)))
            w = weights[itree]
            (dc, kw, n, p) = (int(rng.integers(x)) for x in w.shape)
            nt_cell = t.nt_unpadded // w.shape[1]                          # length of the time cell in input samples
            (step0, step1) = (kw * nt_cell // 512, -(-(kw+1) * nt_cell // 512))
            past = history[:, :, :nsteps*(k+1)]
            want = [_weight_by_loops(t, itree, dc, n, p, k*nsteps + step, past) for step in range(step0, step1)]
            (want, variance, scale) = min(want)
            (nchecked, nzero) = (nchecked + 1, nzero + int(want == 0))
            if want == 0:
                assert w[dc, kw, n, p] == 0, (k, itree, dc, kw, n, p)
            elif variance > 1.0e-3 * scale:
                # (If the detrender removes nearly everything, then rounding errors matter.)
                assert w[dc, kw, n, p] > 0, (k, itree, dc, kw, n, p)
                worst = max(worst, abs(w[dc, kw, n, p]**-2.0 - variance) / scale)
    assert worst < 1.0e-5, worst

    # After a long time of constant noise, all weights are those for a constant noise state.
    if constant:
        for (itree, w) in enumerate(weights):
            variance = t.map.variances(itree, history[:, :, :1])[:, :, :, 0]                              # [dc, n, p]
            good = (variance > 0) & ~t.map.flag(itree, history[:, :, :1])[:, :, :]
            good[_cell_dms(trees[itree]) < t.dm_min] = False
            large = (np.abs(variance) > 1.0e-3 * variance.max(axis=0))     # rounding errors, see above
            got = (w**2 * variance[:, None]).transpose(0, 2, 3, 1)[large]
            assert np.allclose(got, good[large][:, None], rtol=0, atol=1.0e-4)

    return (f'{nfreq=}, {len(trees)} trees, {nchunks} chunks of {nsteps} steps{", constant noise" if constant else ""}:'
            f' {nchecked} weights to {worst:.2g}, {nzero} of them 0')


####################################   2. exact variances   ####################################


def _exact_response(t, itree, dc, n, p, t_out, nvbin):
    """The squared response of one output to its input noise, per channel and vbin.

    The squared response is summed over vbins of 32 samples: a cupy array R[F, s] with 0 <= s < nvbin.

    If the input is independent noise with variance v[F,s], then the variance of the output is sum(R * v). The output
    is that of kernel p in the middle of DM cell dc, at the time 't_out', in samples from the start of chunk 0 (a
    multiple of the tree's downsampling factor). The input goes through the detrender, which fits splines in time and
    in frequency to one window after another, and through the dedisperser. No early triggers.

    """

    import cupy as cp
    from ..varmap.DetrendedResponse import lag_function
    from ..varmap.PfVarianceConvolver import PfVarianceConvolver
    from .ReferenceJointSplineFit import basis_matrix

    r = t.map.response
    tree = r.plan.trees[itree]
    fs = tree.frequency_subbands
    ds = 2 ** int(tree.primary_tree_index)
    (Nh, Nu, Nw) = (r.nt_node, r.nt_unpadded, r.nt_window)

    # The delay across the subband, for a delay across the full band in the middle of the cell. The time of the output
    # is that at the lowest frequency of the band, so there is an additional lag, for the part of the band below the
    # subband.
    delta_full = 64 * dc + 32 + (r.ntree // 2 if (ds > 1) else 0)
    delta = delta_full >> (r.rank - int(r.c[n]))
    lag = lag_function(int(r.c[n]), np.arange(1 << r.c[n]), delta)
    lag += (delta >> int(fs.n_to_level[n])) * ((1 << int(fs.pf_rank)) - int(fs.n_to_fhi[n]))

    # The response to the dedisperser's input, L[F,T], where T is a sample of the tree.
    h = PfVarianceConvolver.peak_finding_kernels(int(tree.primary_tree.max_width))[p]
    w = r.w[r.flo[n]:r.fhi[n]].tocoo()
    L = np.zeros((r.nfreq, nvbin * 32 // ds))
    for (i, x) in enumerate(h):
        np.add.at(L, (w.col, t_out // ds - lag[w.row] - i), x * w.data * 2.0**(-r.c[n]/2))
    L = cp.asarray(L)

    # The detrender's output in each chunk is a symmetric projection of its window.
    psi = cp.asarray(np.linalg.qr(basis_matrix(Nw, Nw // Nh))[0])
    phi = cp.asarray(r.phi_hat)
    R = cp.zeros((r.nfreq, nvbin * 32 + 2*Nw))                             # starts Nw samples before chunk 0
    for b in range(nvbin * 32 // Nu):
        chunk = L[:, b*Nu//ds : (b+1)*Nu//ds]
        if chunk.any():
            x = cp.zeros((r.nfreq, Nw))
            x[:, Nh:Nh+Nu] = cp.repeat(chunk, ds, axis=1) / ds**0.5
            x -= (x @ psi) @ psi.T
            x -= phi @ (phi.T @ x)
            R[:, Nw + b*Nu - Nh : 2*Nw + b*Nu - Nh] += x
    return cp.sum(R[:, Nw : Nw + nvbin*32].reshape(r.nfreq, nvbin, 32)**2, axis=2)


def _test_exact(rng):
    """Test 2 (module docstring), for one random output. Returns a summary string."""

    import cupy as cp

    # Three primary trees without early triggers, wide subbands, and one weight per 512 input samples.
    config = _map_config(12, rng.integers(1500, 2049), [0, 0, 3, 1], [32, 16, 8], [0, 0, 0])
    config.primary_trees = [PrimaryTree(0, t.max_width, 64, 512 >> i) for (i, t) in enumerate(config.primary_trees)]
    nfreq = int(config.get_total_nfreq())
    stream = _Stream((1, nfreq, 1, 4096, 1024), config, nt_node=512, nfreq_intervals=6, guard=True, dm_min=0.0,
                     channel_correlation=None)
    t = stream.weights

    # The output: a random element of the weights array, in one of the last two chunks. A special case is the noise
    # from outside the subband. In a weak subband at the top of the band, it is a large part of the variance, if the
    # kernel is long. Then the time when the pulse crosses the subband matters, and not the time of the output, which
    # is much later.
    (flo, fhi) = (t.map.response.flo, t.map.response.fhi)
    outside = (rng.random() < 0.3)
    itree = 0 if outside else int(rng.integers(3))
    (ncells, _, N, P) = t.wt_shapes[itree][1:]
    if outside:
        (dc, n, p) = (int(rng.integers(10, 40)), int(np.argmin(fhi)), P-1)
    else:
        (dc, n, p) = (int(rng.integers(4 if (itree == 0) else 0, ncells)), int(rng.integers(N)), int(rng.integers(P)))
    nchunks = -(-int(t.first_step[itree][dc]) // 8) + 2
    step = int(rng.integers(8 * (nchunks - 2), 8 * nchunks))

    # When does the pulse cross the subband, and how long does it take? In samples.
    (tau, tau_mid) = t.map.lags(itree)
    t_cross = 512 * step + 256 - tau_mid[dc, n]
    band = slice(t.map._jlo[n], t.map._jhi[n])
    t_sweep = tau[dc, band].max() - tau[dc, band].min()

    # N_out: constant until an event near the crossing, in which all channels, or half of them, are masked for 1 to 4
    # seconds. N_out is the product of two running averages, with a time constant of 8 seconds.
    dt = 0.98304e-3
    nvbin = nchunks * 128
    t_vbin = 32 * np.arange(nvbin)
    t_event = t_cross + rng.uniform(-0.5, 0.5) * t_sweep + rng.uniform(-6.0, 1.0) / dt
    if outside:
        t_event = t_cross + 0.5 * t_sweep + rng.uniform(0, 0.5) / dt       # just after the crossing
    masked = (t_vbin >= t_event) & (t_vbin < t_event + rng.uniform(1.0, 4.0) / dt)
    average = np.ones(nvbin)
    for s in range(1, nvbin):
        average[s] = average[s-1] + (1 - np.exp(-32 * dt / 8.0)) * ((not masked[s]) - average[s-1])
    v0 = _random_noise(rng, nfreq, 1)[:, 0]
    if outside:
        v0[t.map.response.w[flo[n]:fhi[n]].nonzero()[1]] *= 0.05
    affected = np.repeat(rng.random(nfreq // 32 + 1) < (1 if outside else rng.choice([0.5, 1])), 32)[:nfreq]
    N_out = np.where(affected[:, None], average**2, 1) * v0[:, None]

    for k in range(nchunks):
        weights = stream.launch(N_out[:, 128*k : 128*(k+1)], k)
        if k == step // 8:
            weight = weights[itree][dc, step % 8, n, p]
    constant = t.map.noise_state(v0[:, None])
    if t.map.flag(itree, constant)[dc, n, 0]:
        return 'exact variance: not checked, since the subband has too few channels'
    predicted = weight**-2.0 / t.map.variances(itree, constant)[dc, n, p, 0]

    # The same ratio of exact variances, averaged over 4 times in the step.
    R = sum(_exact_response(t, itree, dc, n, p, 512*step + i, nvbin) for i in (64, 192, 320, 448))
    exact = float(cp.sum(R * cp.asarray(N_out)) / cp.sum(R @ cp.ones(nvbin) * cp.asarray(v0)))
    err = exact / predicted - 1
    ret = (f'exact variance: tree {itree}, DM cell {dc}, {"weak " if outside else ""}subband {n}, kernel {p}, sweep'
           f' {t_sweep*dt:.1f} s, N_out drops to {average.min()**2:.2f}: the variance drops to {exact:.3f}, error {100*err:.2f}%')
    assert abs(err) < 0.015, ret
    return ret


####################################   3. the real dedisperser   ####################################


def _test_dedisperser_times(rng, config_name):
    """Test 3 (module docstring), with a dedispersion file of configs/chimefrb/. Returns a summary string.

    The noise burst comes out of the dedisperser in a certain subband at the time

        (time of the burst) + (delay between the channels of the burst and the lowest frequency of the tree's band).

    Two such times are compared. The first is the mean time of the power in ChimeDedisperser's dedispersed array,
    before the peak-finding kernels. The second is the mean time of the excess of 1/weight^2, if N_out has a peak
    where the burst is. The weights include the average delay of 16 samples of the kernels, which is subtracted.

    Measured in 28 runs: the averages over the DM cells of a (tree, subband) are between -117 and 155 samples. If the
    weights were one step late, they would be 512 samples.
    """

    import cupy as cp

    config = DedispersionConfig.from_yaml_string(CHIME_CONFIG_YAML[config_name])
    (nfreq, nt) = (16384, 4096)
    geometry = (1, nfreq, 1024, nt, 1024)
    source = ToyGlobalSource(make_params(*geometry[3:]), {'N_out': ((1, nfreq, 160), 'float32')})
    # The guard is not linear in N_out, and would move the mean time a little.
    t = CautiousSnrmapWeights(make_params(*geometry[3:], nt_node=512, nfreq_intervals=6), guard=False, dm_min=0.0,
                              channel_correlation=None)
    dd = ChimeDedisperser(make_params(*geometry[3:]), unweighted_dd_variance=False)
    chain = Pipeline([source, t, dd])
    ctx = make_context(chain, make_plan(*geometry, config=config, complete=True))
    trees = t.map.response.plan.trees

    # The burst: 1/32 of the band, and one step of 512 samples. It comes late enough that all sweeps through it start
    # after chunk 0. Position in the band, from 0 (highest frequency) to 1. Early triggers only use the upper part of
    # the band.
    x0 = rng.uniform(0, 2.0**-max(tree.early_trigger_level for tree in trees) - 1/32)
    (f0, f1) = (int(x0 * 32768), int((x0 + 1/32) * 32768))
    (F0, F1) = np.round(t.map.response.channel_map[[f0, f1]]).astype(int)
    burst_step = int(512 * (x0 + 1/32)) + 4 + int(rng.integers(8))
    nchunks = (burst_step + int(512 * (1 - x0)) + 4) // 8 + 1

    # In each tree: 24 DM cells, and the subbands that contain the burst.
    ncells = 24
    cells = [np.sort(rng.choice(tree.ndm_wt, size=ncells, replace=False)) for tree in trees]
    subbands = [[n for n in range(tree.frequency_subbands.N)
                 if (tree.n_to_toplevel_flo(n) <= f0) and (tree.n_to_toplevel_fhi(n) >= f1)] for tree in trees]
    baseline = [t.map.variances(i, t.map.noise_state(np.ones((nfreq, 1))))[:, :, 0, 0] for i in range(len(trees))]

    # Sums of (power) and (time * power): of the output, per (cell, multiplet), and of the excess of 1/weight^2, per
    # (cell, subband).
    power = [cp.zeros((2, ncells, tree.frequency_subbands.M)) for tree in trees]
    excess = [np.zeros((2, ncells, tree.frequency_subbands.N)) for tree in trees]
    (intensity, rfi_mask) = (cp.zeros((1, nfreq, 5120), dtype=cp.float32), cp.zeros((1, 1024, 160), dtype=cp.uint32))

    for k in range(nchunks):
        N_out = np.ones((nfreq, 160), dtype=np.float32)
        intensity[...] = 0
        if k == burst_step // 8:
            i = burst_step % 8
            N_out[F0:F1, 16*i:16*(i+1)] += 30
            intensity[0, F0:F1, 512*i:512*(i+1)] = cp.asarray(rng.normal(size=(F1-F0, 512)))
        source.values['N_out'] = N_out
        (ctx.ichunk, ctx.is_prelude) = (k, False)
        chain.launch(intensity, rfi_mask, ctx)

        for (i, tree) in enumerate(trees):
            x = ctx[dd.pa_sb_out[i]][0]                                    # [coarse DM, multiplet, time]
            rows = x.shape[0] // tree.ndm_wt                               # coarse DMs per DM cell of the weights
            x = x[(cells[i][:, None] * rows + np.arange(rows)).reshape(-1)]**2
            times = nt * k + (cp.arange(x.shape[2]) + 0.5) * nt / x.shape[2]
            for (q, y) in enumerate([cp.sum(x, axis=2), x @ times.astype(cp.float32)]):
                power[i][q] += cp.sum(y.reshape(ncells, rows, -1), axis=1)

            # [cell, step, subband], for the first kernel
            w = ctx.get_global(f'snrmap_weights_{i}')[0, cells[i], ::max(tree.nt_wt // 8, 1), :, 0].get()
            y = np.where(w > 0, np.where(w > 0, w, 1)**-2.0 / baseline[i][cells[i]][:, None] - 1, 0)
            excess[i] += [np.sum(y, axis=1), np.sum(y * (nt*k + 512 * (np.arange(8) + 0.5) - 16)[:, None], axis=1)]

    # The mean times, averaged over the DM cells of each (tree, subband). The errors of single cells are statistical:
    # up to 450 samples in the trees with the longest sweeps, since the noise of the burst comes out over a time of
    # many seconds.
    (mean_err, max_err) = ([], [])
    for (i, tree) in enumerate(trees):
        for n in subbands[i]:
            m = np.flatnonzero(np.asarray(tree.frequency_subbands.m_to_n) == n)
            (a, b) = (power[i].get()[:, :, m].sum(axis=2), excess[i][:, :, n])
            err = b[1]/b[0] - a[1]/a[0]
            mean_err.append(err.mean())
            max_err.append(np.abs(err).max())
    ret = (f'{config_name}: burst in the channels {F0} to {F1}, time expected by the weights minus time of the output, for'
           f' {len(mean_err)} (tree, subband): {np.min(mean_err):.0f} to {np.max(mean_err):.0f} samples (single DM cells:'
           f' at most {np.max(max_err):.0f})')
    assert (np.max(np.abs(mean_err)) < 250) and (np.max(max_err) < 1000), ret
    return ret


####################################   4. the yaml form, the refusals   ####################################


def _test_yaml(rng):
    """The yaml form, and the map that is kept from one instance to the next."""

    config = _random_config(rng)
    (geometry, kwargs) = _random_args(rng, config)
    t = _Stream(geometry, config, **kwargs).weights

    d = yaml.safe_load(yaml.safe_dump(t.to_yaml_dict()))
    params = make_params(*geometry[3:], **{k: kwargs.pop(k) for k in ('nt_node', 'nfreq_intervals')})
    assert d == {'class_name': 'CautiousSnrmapWeights', **kwargs}

    def initialized(d):
        t = transform_from_yaml_dict(d, params)
        assert (t.to_yaml_dict() == d) and not hasattr(t, 'map')           # it is not computed by the constructor
        source = ToyGlobalSource(params, {'N_out': ((1, geometry[1], t.nt_padded // 32), 'float32')})
        PipelineContext(Pipeline([source, t]), make_plan(*geometry, config=config))
        assert t.to_yaml_dict() == d
        return t

    t2 = initialized(d)
    assert t2.map is t.map                                                 # equal parameters: not computed again
    t3 = initialized({**d, 'guard': not d['guard']})
    assert (t3.map is not t.map) and (t3.map.guard != t.map.guard)

    del d['dm_min']
    _expect_raise(ValueError, transform_from_yaml_dict, d, params, match='dm_min')


def _test_refusals():
    """Deterministic, so once per run."""

    config = _map_config(12, 2048, [0, 0, 0, 1], [32], [0])
    geometry = (1, 2048, 1, 4096, 1024)
    kwargs = dict(guard=True, dm_min=0.0, channel_correlation=None)
    d = {'class_name': 'CautiousSnrmapWeights', **kwargs}
    kwargs.update(nt_node=512, nfreq_intervals=6)

    def refused(error, match, geometry=geometry, **kw):
        _expect_raise(error, make_transform, CautiousSnrmapWeights, geometry, config=config, **{**kwargs, **kw}, match=match)

    def refused_later(error, match, geometry=geometry, **kw):
        """By the second stage of the initialization, since the constructor doesn't know the dedispersion config."""
        (t, plan) = make_transform(CautiousSnrmapWeights, geometry, config=config, **{**kwargs, **kw})
        _expect_raise(error, make_context, t, plan, match=match)

    refused_later(ValueError, 'one beam', geometry=(2, 2048, 1, 4096, 1024))
    refused_later(RuntimeError, 'dedispersion config', geometry=(1, 2048, 1, 2048, 1024))
    refused(ValueError, 'guard', guard=1)
    refused(ValueError, 'dm_min', dm_min=-1.0)
    refused(ValueError, 'dm_min', dm_min=float('nan'))
    refused_later(RuntimeError, 'nt_node', nt_node=768)                          # not a divisor of the chunk
    refused_later(RuntimeError, 'nt_postpadding', nt_node=2048)                  # nor of the postpadding
    refused(RuntimeError, 'nfreq_intervals', nfreq_intervals=0)
    refused(ValueError, 'correlation', channel_correlation=[0.1] * 8)
    _expect_raise(RuntimeError, transform_from_yaml_dict, d, make_params(*geometry[3:]), match='detrender_nt_node')

    # No transform before it that creates N_out. A chunk that is left out.
    refused_later(RuntimeError, 'N_out')
    stream = _Stream(geometry, config, **kwargs)
    _expect_raise(RuntimeError, stream.weights.group_sums, stream.ctx, match='no chunk')
    stream.launch(np.ones((2048, 128)), 0)
    _expect_raise(RuntimeError, stream.launch, np.ones((2048, 128)), 2, match='expected ctx.ichunk=1, got 2')


####################################   entry point   ####################################


def test_cautious_snrmap_weights(iteration=0, rng=None):
    """All tests of the module docstring.

    The first two run in every iteration. Test 3 is slow (up to 10 seconds), so it only runs in the
    first two iterations. The yaml test computes three maps, which takes a few seconds."""

    rng = _default_rng(rng)
    messages = [_test_against_loops(rng), _test_exact(rng)]
    if iteration % 10 == 0:
        _test_yaml(rng)
    if iteration == 0:
        _test_refusals()
    if iteration < 2:
        messages.append(_test_dedisperser_times(rng, ['dedisperser_sb2_et_wt64.yml', 'dedisperser_sb.yml'][iteration]))
    for x in messages:
        atomic_print(f'    test_cautious_snrmap_weights: {x}')
