"""Tests of AspirationalSnrmapWeights, and of its tables (SweepWeightTables).

Dispatched from ``python -m pirate_frb test --cfrb``. Needs a GPU. The factor q, the share of the noise that survives the detrender, has
a test of its own ('test --varmap', test_detrender_loss_table.py).

  1. Against plain loops (_test_against_loops), in every iteration. A small random config, and random V, W and RFI mask that change with
     time: gaps, dead channels, blocks without data, and sometimes nan or inf. A few random elements of the weights are compared with
     ReferenceAspirationalSnrmapWeights. Also: a prelude, and V, W outside of the block, which must not be used.

  2. The tables (_test_tables), in every iteration. For noise that is constant in time, the variance without the detrender, from the factors U and
     rho, against the exact variance. And the factor c against the exact effect of correlated channels.

  3. The right time (_test_burst), in every iteration. A burst of noise in a part of the band. The exact variance of an output, at every
     moment, is a sum over all input samples. The variance that the weights assume must not be smaller, and not much larger than the
     largest exact variance in the time cell and just outside of it.

  4. CHIME's size (_test_chime), in the first iteration: the two data files belong to the config of our pipeline, and with constant noise
     similar to that of the file, all weights settle at the values that the file implies.

  5. The yaml form, the refusals, and the tables that are kept from one instance to the next (_test_yaml, _test_refusals).

  6. A failed fit of the detrender (_test_failed_fits), in every iteration. The three transforms of the aspirational pipeline, on noise. If the
     fit of the detrender fails, then the weights are those for a block that is completely masked.
"""

import os
import tempfile

import numpy as np
import yaml

from . import AspirationalVarianceEstimator, JointDetrender, Pipeline
from ..fast_varmap import compute_detrender_free_varcoarse
from ..pirate_pybind11 import DedispersionConfig, PrimaryTree
from ..utils import atomic_print
from ..varmap.DetrendedResponse import lag_function
from ..varmap.PfVarianceConvolver import PfVarianceConvolver
from ..varmap.tests import _map_config, _random_map_config, _random_noise
from .AspirationalSnrmapWeights import AspirationalSnrmapWeights
from .ReferenceAspirationalSnrmapWeights import ReferenceAspirationalSnrmapWeights
from .test_chime_dedisperser_kernels import CHIME_CONFIG_YAML
from .test_pipeline import _expect_raise
from .testutils import ToyGlobalSource, default_rng as _default_rng, make_context, make_params, make_plan, make_transform
from .utils import pack_rfi_mask, transform_from_yaml_dict


CHIME_CORRELATION = [0.187, 0.115, 0.048, 0.015, 0.003, 0.001, 0, 0, 0, 0, 0.001, 0.003, 0.012, 0.042, 0.105, 0.181]


def _set_weights_grid(config, wt_dm, nt):
    """Changes the resolution of the weights array to 'wt_dm' trial DMs and 512 input samples, and the block to 'nt' samples."""

    config.primary_trees = [PrimaryTree(t.num_early_triggers, t.max_width, wt_dm, 512 >> i) for (i, t) in enumerate(config.primary_trees)]
    config.time_samples_per_chunk = nt
    config.validate()
    return config


def _random_small_config(rng, nfreq=None):
    """A random config that AspirationalSnrmapWeights accepts, with so few channels that plain loops are not too slow.

    The number of channels is 'nfreq', or random (64 to 512)."""

    nfreq = 16 * rng.integers(4, 33) if (nfreq is None) else nfreq
    big = _random_map_config(rng)                                    # tree rank 12: only its trees and subbands are used
    config = _map_config(12, nfreq, big.frequency_subband_counts, [t.max_width for t in big.primary_trees],
                         [t.num_early_triggers for t in big.primary_trees])
    config.toplevel_tree_rank = int(rng.integers(10 if (len(big.frequency_subband_counts) > 3) else 9, 12))
    return _set_weights_grid(config, int(rng.choice([8, 16, 32])), 512 * int(rng.choice([1, 2, 4])))


def _band(config):
    return dict(zone_nfreq=np.array(config.zone_nfreq), zone_freq_edges=np.array(config.zone_freq_edges), description=np.array('random numbers'))


class _Files:
    """Two temporary data files for a config: a random typical noise, and (after write_correction()) random correction factors."""

    def __init__(self, rng, config):
        self.dir = tempfile.TemporaryDirectory(prefix='pirate_test_')
        (self.noise, self.correction) = (os.path.join(self.dir.name, x) for x in ('noise.npz', 'correction.npz'))
        self.V = _random_noise(rng, int(config.get_total_nfreq()), 1)[:, 0] * 10**rng.uniform(-3, 3)
        self.V[int(rng.integers(len(self.V)))] = 1                   # at least one channel
        self.W = rng.uniform(0.5, 1, size=len(self.V)) * (self.V > 0)
        np.savez(self.noise, W=self.W.astype(np.float32), V=self.V.astype(np.float32), **_band(config))

    def write_correction(self, rng, config, detrender, tables):
        """'tables' are those of a transform without the file. They say what the delay nodes are."""

        r = tables.loss.response
        d = {}
        for (i, t) in enumerate(tables.trees):
            subbands = r.plan.n_index_mapping(r.plan.dedispersion_tree_index(t.gamma, 0), i)
            nodes = [np.flatnonzero(tables.loss.node_subband[t.gamma] == n) for n in subbands]
            d[f'subband_{i}'] = np.repeat(np.arange(t.N), [len(x) for x in nodes])
            d[f'delay_{i}'] = tables.loss.node_delay[t.gamma][np.concatenate(nodes)]
            d[f'correction_{i}'] = rng.uniform(0.7, 1.3, size=(len(d[f'delay_{i}']), t.P)).astype(np.float32)
        np.savez(self.correction, **d, **_band(config), **detrender, toplevel_tree_rank=config.toplevel_tree_rank)


class _Stream:
    """A chain with an AspirationalSnrmapWeights, and a transform before it that creates 'V' and 'W'."""

    def __init__(self, geometry, config, **kwargs):
        import cupy as cp

        (_, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding) = geometry
        self.shape = (nfreq, (kwargs['nt_node'] + nt_unpadded + nt_postpadding) // 32)
        self.source = ToyGlobalSource(make_params(*geometry[3:]), {k: ((1,) + self.shape, 'float32') for k in 'VW'})
        (self.weights, plan) = make_transform(AspirationalSnrmapWeights, geometry, config=config, **kwargs)
        self.chain = Pipeline([self.source, self.weights])
        self.ctx = make_context(self.chain, plan)
        self.intensity = cp.full((1, nfreq, nt_unpadded + nt_postpadding), cp.nan, dtype=cp.float32)

    def launch(self, good, V, W, iblock, is_prelude=False):
        """One block. 'good' is a bool array of shape (nfreq_coarse, nt_unpadded). V and W have shape (nfreq, nt_unpadded/32), and the
        transform gets nan for the times before and after the block. Returns the weights as numpy arrays [dc, tc, n, p]."""
        import cupy as cp

        lo = self.weights.nt_node // 32
        for (k, x) in zip('VW', (V, W)):
            y = np.full(self.shape, np.nan, dtype=np.float32)
            y[:, lo:lo+x.shape[1]] = x
            self.source.values[k] = y
        mask = np.zeros((1, len(good), self.intensity.shape[2]), dtype=bool)
        mask[0, :, :good.shape[1]] = good
        mask[0, :, good.shape[1]:] = np.random.randint(2)            # the postpadding must not matter
        mask = cp.asarray(pack_rfi_mask(mask))
        saved = mask.copy()

        (self.ctx.iblock, self.ctx.is_prelude) = (iblock, is_prelude)
        self.ctx.poison_for_test()
        self.chain.launch(self.intensity, mask, self.ctx)
        assert bool(cp.all(mask == saved))
        out = [self.ctx.get_global(f'snrmap_weights_{i}')[0].get() for i in range(self.weights.ntrees)]
        if not is_prelude:
            for (w, shape) in zip(out, self.weights.wt_shapes):
                assert (w.shape == shape[1:]) and np.all(np.isfinite(w)) and np.all(w >= 0)
        return out


def _random_stream(rng, config):
    """A _Stream with random parameters, and the two data files."""

    nt = int(config.time_samples_per_chunk)
    nt_node = int(rng.choice([x for x in (64, 128, 256, 512) if x <= nt]))
    nfreq = int(config.get_total_nfreq())
    geometry = (1, nfreq, nfreq // int(rng.choice([1, 2, 16])), nt, nt_node * int(rng.integers(0, 3)))
    kwargs = dict(nt_node = nt_node,
                  nfreq_intervals = int(rng.integers(1, 7)),
                  min_neff = float(rng.choice([0, 0.1, rng.uniform(0, 0.5)])),
                  channel_correlation = rng.uniform(-0.05, 0.2, size=16).tolist() if (rng.random() < 0.7) else None)

    files = _Files(rng, config)
    kwargs.update(typical_noise=files.noise, loss_correction=None)
    stream = _Stream(geometry, config, **kwargs)
    if rng.random() < 0.5:
        detrender = dict(nt_node=nt_node, nfreq_intervals=kwargs['nfreq_intervals'], nt_unpadded=nt, nt_postpadding=geometry[4])
        files.write_correction(rng, config, detrender, stream.weights.tables)
        kwargs['loss_correction'] = files.correction
        stream = _Stream(geometry, config, **kwargs)
    return stream, files, geometry, kwargs


####################################   1. against plain loops   ####################################


def _random_blocks(rng, geometry, nblocks):
    """Random (good, V, W) for a whole stream, see _Stream.launch()."""

    (_, nfreq, nfreq_coarse, nt, _) = geometry
    nvbins = nblocks * nt // 32

    # The noise jumps between a few spectra, and fluctuates in every vbin. The last spectrum has no noise.
    spectra = _random_noise(rng, nfreq, 4) * 10**rng.uniform(-2, 2, size=4) * 10**rng.uniform(-10, 10)       # any units
    spectra = np.concatenate([spectra, np.zeros((nfreq, 1))], axis=1)
    length = int(rng.integers(1, nvbins + 1))
    which = np.repeat(rng.choice(5, p=[0.23]*4 + [0.08], size=nvbins // length + 1), length)[:nvbins]
    V = spectra[:, which] * rng.uniform(0.5, 1.5, size=(nfreq, nvbins))
    W = np.where(V > 0, rng.uniform(0.5, 1, size=(nfreq, 1)) / np.where(V > 0, V, 1), 0)
    W[rng.random(W.shape) < rng.choice([0, 0.3])] = 0                # W can be 0 where V is not

    # Isolated bad samples, and gaps.
    good = rng.random((nfreq_coarse, nvbins * 32)) < rng.uniform(0.5, 1.5)
    for _ in range(rng.integers(6)):
        (t0, f0) = (int(rng.integers(nvbins * 32)), int(rng.integers(nfreq_coarse)))
        good[f0:f0+int(rng.integers(1, nfreq_coarse + 1)), t0:t0+int(rng.integers(1, 2*nt))] = False
    if rng.random() < 0.2:
        (V if (rng.random() < 0.5) else W)[rng.integers(nfreq), rng.integers(nvbins)] = rng.choice([np.nan, np.inf])
    return good, V.astype(np.float32), W.astype(np.float32)


def _test_against_loops(rng):
    """Test 1 (module docstring), one random run. Returns a summary string."""

    config = _random_small_config(rng)
    (stream, files, geometry, kwargs) = _random_stream(rng, config)
    t = stream.weights
    (nfreq, nt) = (geometry[1], geometry[3])
    longest = max(int(x.first_cell.max()) for x in t.tables.trees) * 512
    nblocks = min(-(-longest // nt), 24) + int(rng.integers(1, 4))   # often long enough for the last tree
    (good, V, W) = _random_blocks(rng, geometry, nblocks)

    for _ in range(rng.integers(3)):
        assert all(np.all(np.isnan(w)) for w in stream.launch(good[:, :nt], V[:, :nt//32], W[:, :nt//32], -1, is_prelude=True))
        assert (t.nblocks == 0) and not any(stream.ctx[pa].any() for pa in t.pa_rings.values())

    ref = ReferenceAspirationalSnrmapWeights(t.tables, nt, t.min_neff)
    (worst, worst_q, nzero, nchecked) = (0.0, 0.0, 0, 0)
    for k in range(nblocks):
        block = [good[:, k*nt:(k+1)*nt]] + [x[:, k*nt//32:(k+1)*nt//32] for x in (V, W)]
        weights = stream.launch(*block, k)
        ref.apply(np.repeat(block[0].reshape(geometry[2], -1, 32).sum(axis=2), nfreq // geometry[2], axis=0), *block[1:])

        # The factor q is compared separately, for all outputs. With few channels, it is a sum with large cancellations, and less accurate. And if
        # V or W is not finite, then one channel seems to have all the noise, and q is meaningless in the others.
        for (i, x) in enumerate(t.tables.trees):
            q = t.q[i].get().astype(np.float64)
            if all(np.all(np.isfinite(x)) for x in block[1:]):
                worst_q = max(worst_q, np.max(np.abs(q - ref.q[i])))
            ref.q[i] = q

        for _ in range(4 if ((rng.random() < 0.2) or (k == nblocks-1)) else 0):
            i = int(rng.integers(t.ntrees))
            (dc, tc, n, p) = (int(rng.integers(x)) for x in weights[i].shape)
            dc = int(weights[i].shape[0] * rng.random()**2)          # more often at low DM, where c and q are different from 1
            got = float(weights[i][dc, tc, n, p])
            (want, neff) = ref.weight(i, dc, tc, n, p)
            if abs(neff - t.min_neff) < 1.0e-4 * t.min_neff:
                continue
            (nchecked, nzero) = (nchecked + 1, nzero + int(want == 0))
            assert (got > 0) == (want > 0), (k, i, dc, tc, n, p, got, want, neff)
            if want > 0:
                worst = max(worst, abs(got / want - 1))
    assert (worst < 1.0e-5) and (worst_q < 1.0e-3), (worst, worst_q)
    return (f'{nfreq=}, {t.ntrees} trees, {nblocks} blocks of {nt} samples{", with corrections" if t.loss_correction else ""}:'
            f' {nchecked} weights to {worst:.2g}, {nzero} of them 0; q to {worst_q:.2g}')


####################################   2. the tables   ####################################


def _medium_size_stream(rng):
    """A random config with 1000 to 4096 channels, for the tests 2 and 3, which use the same tables. Returns (stream, files)."""

    config = _set_weights_grid(_random_map_config(rng), 16, 4096)
    files = _Files(rng, config)
    stream = _Stream((1, int(config.get_total_nfreq()), 1, 4096, 0), config, nt_node=512, nfreq_intervals=int(rng.integers(1, 7)), min_neff=0.0,
                     channel_correlation=CHIME_CORRELATION, typical_noise=files.noise, loss_correction=None)
    return stream, files


def _test_tables(rng, stream, files):
    """Test 2 (module docstring), one random config. Returns a summary string."""

    tables = stream.weights.tables
    r = tables.loss.response
    nfreq = r.nfreq

    # The variance for constant noise, without the detrender: sum_a U_a (sums over the groups of the subband). Exactly:
    # compute_detrender_free_varcoarse(), whose channels are in the opposite order.
    v = _random_noise(rng, nfreq, 1)[:, 0]
    C = (tables.group_matrix @ v).reshape(3, 256)
    exact = compute_detrender_free_varcoarse(r.plan, v[::-1].copy())
    err = []
    for (t, dtree, y) in zip(tables.trees, r.plan.trees, exact):
        w = t.ngroups // t.nsegments
        T = np.array([C[:, lo*w:hi*w].sum(axis=1) for (lo, hi) in zip(t.n_to_flo, t.n_to_fhi)])
        want = np.asarray(y)[::t.ndm_cell // int(dtree.primary_tree.wt_dm_downsampling)]
        ok = want > 0.05 * t.Y_flat * v.mean()                       # leave out subbands with few good channels
        err.append(((np.einsum('dnpa,na->dnp', t.U, T) - want) / np.where(ok, want, 1))[ok])
    err = np.concatenate(err) if any(len(x) for x in err) else np.zeros(1)

    # The factor c, for random outputs: exact variances for the typical noise, with and without the correlation of the channels.
    vv = files.W**2 * files.V
    err_c = 0.0
    for _ in range(6):
        i = int(rng.integers(len(tables.trees)))
        t = tables.trees[i]
        (d, n, p) = (int(rng.integers(x)) for x in t.c.shape)
        rows = [_correlated_variance(tables, i, d + x, n, p, vv, CHIME_CORRELATION) for x in (1/6, 1/2, 5/6)]
        if rows[1][0] > 0:
            err_c = max(err_c, abs(np.mean([b/a for (a, b) in rows]) - t.c[d, n, p]))

    # A tree with early triggers has the same outputs as the tree without them, but only at some of the DMs. So its factors are the same.
    for (i, t) in enumerate(tables.trees):
        parent = r.plan.dedispersion_tree_index(t.gamma, 0)
        rows = np.arange(t.ncells) * tables.trees[parent].ncells // t.ncells
        for k in ['U', 'Y_flat']:
            want = getattr(tables.trees[parent], k)[rows][:, r.plan.n_index_mapping(parent, i)]
            assert np.allclose(getattr(t, k), want, rtol=1.0e-5, atol=1.0e-9), (i, k)

    # The first time cell with weights, against the plan's rule for the first steady output. The latter is for the full band of the tree.
    for (i, (t, dtree)) in enumerate(zip(tables.trees, r.plan.trees)):
        it0 = np.asarray(r.plan.compute_steady_state_it0(i)).reshape(t.ncells, -1)[:, -1] * (4096 // int(dtree.nt_out))
        diff = 512 * t.first_cell[:, t.n_to_flo == 0] - it0[:, None]
        assert np.all((diff >= 0) & (diff <= 1200 + 4 * t.kernel_length)), (i, diff.min(), diff.max())

    ret = (f'tables: {nfreq=}, {len(tables.trees)} trees: variances from {100*err.min():.2g}% to {100*err.max():.2g}%, {100*err.std():.2g}% rms;'
           f' correlation factor c to {err_c:.2g}')
    assert (np.max(np.abs(err)) < 0.25) and (err.std() < 0.025) and (err_c < 0.01), ret
    return ret


def _subband_lags(tables, itree, d, n):
    """The channels of subband n, and how the dedisperser adds them up, for a DM in the DM cell 'd' (a fraction) of a tree.

    Returns (lo, hi, lag): the output is a sum over the tree-freq channels lo to hi-1, and channel lo+i is read 'lag[i]' samples of the tree before
    the output."""

    r = tables.loss.response
    tree = r.plan.trees[itree]
    (lo, hi) = (int(tree.n_to_toplevel_flo(n)), int(tree.n_to_toplevel_fhi(n)))
    band = r.ntree >> int(tree.early_trigger_level)
    ndm = 1 << int(tree.tree_rank)
    full = d * tables.trees[itree].ndm_cell + (ndm if (int(tree.primary_tree_index) > 0) else 0)       # delay over the tree's band
    lag = lag_function(int(np.log2(hi - lo)), np.arange(hi - lo), int(full * (hi - lo) / band))
    return lo, hi, lag + int(round(full * (band - hi) / band))       # the last term: from the bottom of the subband to that of the band


def _correlated_variance(tables, itree, d, n, p, v, rho):
    """The variance of an output without a detrender, for the noise v[F]: (with independent channels, with correlations rho[F % 16] of the
    channels F and F+16). 'd' is the DM in units of the DM cells of SweepWeightTables.trees[itree]."""

    r = tables.loss.response
    (lo, hi, lag) = _subband_lags(tables, itree, d, n)
    w = r.w[lo:hi].tocoo()

    # L[F,i]: response of the output to a sample of channel F. The correlated part is a sum over products of L[F] and L[F+16].
    lag = lag - lag.min()
    L = np.zeros((r.nfreq, lag.max() + 1))
    np.add.at(L, (w.col, lag[w.row]), w.data)
    h = PfVarianceConvolver.peak_finding_kernels(32)[p]
    L = np.array([np.convolve(x, h) for x in L * np.sqrt(v)[:, None]])
    y = np.sum(L**2)
    return y, y + 2 * np.sum(np.resize(rho, r.nfreq - 16)[:, None] * L[16:] * L[:-16])


####################################   3. the right time   ####################################


def _test_burst(rng, stream):
    """Test 3 (module docstring), for one random output of a random config. Returns a summary string."""

    tables = stream.weights.tables
    r = tables.loss.response
    nfreq = r.nfreq

    # The output: any tree, DM and subband.
    i = int(rng.integers(len(tables.trees)))
    t = tables.trees[i]
    (d, n, p) = (int(rng.integers(x)) for x in t.c.shape)
    repeat = stream.weights.wt_shapes[i][1] // t.ncells
    (lo, hi, _) = _subband_lags(tables, i, d, n)
    channels = np.unique(r.w[lo:hi].indices)

    # The burst: a part of the subband's channels, and 1 to 40 vbins, with 30 times the noise. It comes when all sweeps are filled.
    F0 = int(rng.choice(channels))
    F1 = min(F0 + int(rng.integers(1, len(channels) + 1)), nfreq)
    start = int(t.first_cell[d, n]) * 16 + int(rng.integers(0, 128))
    nblocks = (start * 32 + t.delay0 + (d+1) * t.ddelay) // 4096 + 2
    v = np.ones((nfreq, nblocks * 128), dtype=np.float32)
    v[F0:F1, start:start+int(rng.integers(1, 41))] = 30

    ones = np.ones((1, 4096), dtype=bool)
    Y = []
    for k in range(nblocks):
        block = v[:, 128*k:128*(k+1)]
        w = stream.launch(ones, 1/block, block, k)[i][d * repeat, :, n, p].astype(np.float64)      # so that W^2 V = v
        cq = float(t.c[d, n, p]) * float(stream.weights.q[i][d, n, p])
        Y.append(np.where(w > 0, 1 / (np.where(w > 0, w, 1)**2 * cq), 0))
    Y = np.concatenate(Y)                                            # one variance per time cell, without the factors c and q

    # The exact variance at every 16th sample, for three delays in the DM cell. Its largest value in each time cell, and in a wider range.
    h = PfVarianceConvolver.peak_finding_kernels(32)[p]
    times = np.arange(0, 4096 * nblocks, 16)
    y = np.zeros(len(times))
    for x in (0.02, 0.5, 0.98):
        (burst, others) = _squared_response(tables, i, d + x, n, h, F0, F1)
        vbins = (times[:, None] - (np.arange(len(burst)) << t.gamma)) // 32
        y = np.maximum(y, others + np.where(vbins >= 0, v[F0, np.maximum(vbins, 0)], 1) @ burst)
    y = np.pad(y, 64, mode='edge')                                   # 1024 samples on each side
    step = 32 if (t.gamma == 0) else 128
    margin = (2*step + t.kernel_length + 2*t.ddelay) // 16 + 1       # the lag is a straight line only up to the width of a DM cell
    cells = [y[64 + 32*c : 64 + 32*(c+1)].max() for c in range(len(Y))]
    wide = [y[max(64 + 32*c - margin, 0) : 64 + 32*(c+1) + margin].max() for c in range(len(Y))]

    (Y, cells, wide) = (x[Y > 0] for x in (Y, np.array(cells), np.array(wide)))
    (low, high) = (np.min(Y / cells), np.max(Y / wide))
    ret = (f'burst: tree {i}, DM cell {d}, subband {n}, kernel {p}: the variance rises by a factor {cells.max()/cells.min():.3g}; predicted / exact:'
           f' at least {low:.3f}, at most {high:.3f}')
    assert (len(Y) > 8) and (low > 0.85) and (high < 1.25), ret
    return ret


def _squared_response(tables, itree, d, n, h, F0, F1):
    """How an output depends on its input at earlier times, without a detrender.

    The output is in the DM cell 'd' (a fraction) and the subband n of a tree, and 'h' is the peak-finding kernel. Returns an array and a
    number: the squared response to the samples of the channels F0 to F1-1, as a function of the time before the output in samples of the tree, and
    the total for all other channels. So the variance of the output is a sum over the noise variance of the input, multiplied by the
    squared response."""

    (lo, hi, lag) = _subband_lags(tables, itree, d, n)
    w = tables.loss.response.w[lo:hi].tocoo()
    (burst, others) = (np.zeros(lag.max() + len(h)), 0.0)
    for F in np.unique(w.col):
        inside = (w.col == F)
        x = np.convolve(np.bincount(lag[w.row[inside]] - lag.min(), w.data[inside]), h)**2 / (hi - lo)
        if F0 <= F < F1:
            burst[lag.min() : lag.min()+len(x)] += x
        else:
            others += np.sum(x)
    return burst, others


####################################   4. CHIME's size   ####################################


def _test_chime(rng):
    """Test 4 (module docstring). Returns a summary string."""

    config = DedispersionConfig.from_yaml_string(CHIME_CONFIG_YAML['dedisperser_sb2_et_wt16.yml'])
    d = {'class_name': 'AspirationalSnrmapWeights', 'min_neff': 0.1, 'channel_correlation': CHIME_CORRELATION,
         'typical_noise': 'chime_typical_noise.npz', 'loss_correction': 'chime_sb2_et_loss_correction.npz'}
    stream = _Stream((1, 16384, 1024, 4096, 1024), config, nt_node=512, nfreq_intervals=6,
                     **{k: x for (k, x) in d.items() if k != 'class_name'})
    t = stream.weights
    assert t.to_yaml_dict() == d

    # The noise of the file, constant in time, for as long as it takes to fill the last sweep.
    (W, V) = (t._typical_noise[k] for k in ('W', 'V'))
    nblocks = -(-max(int(x.first_cell.max()) for x in t.tables.trees) // 8) + 1
    noise = [np.repeat(x[:, None], 128, axis=1).astype(np.float32) for x in (V, W)]
    good = np.ones((1024, 4096), dtype=bool)
    for k in range(nblocks):
        weights = stream.launch(good, *noise, k)

    # Then q is q_typ, and the variance of each output is that for constant noise.
    v = W**2 * V
    C = (t.tables.group_matrix @ np.stack([v, v**2], axis=1)).reshape(3, 256, 2)
    (worst, searched) = (0, [])
    for (w, x) in zip(weights, t.tables.trees):
        n = x.ngroups // x.nsegments
        T = np.array([C[:, lo*n:hi*n].sum(axis=1) for (lo, hi) in zip(x.n_to_flo, x.n_to_fhi)])
        (Y, Y2) = np.einsum('dnpa,nam->mdnp', x.U, T)
        neff = Y**2 / (Y2 * x.Y_flat)
        want = np.where(neff > t.min_neff, (x.c * x.q_typ * Y)**-0.5, 0)
        want = np.repeat(want, len(w) // len(want), axis=0)[:, None]
        assert np.min(np.abs(neff / t.min_neff - 1)) > 1.0e-4        # otherwise the next line is not a fair test
        assert np.all((w > 0) == (want > 0))
        worst = max(worst, np.max(np.abs(w / np.where(want > 0, want, 1) - 1) * (want > 0)))
        searched.append(np.mean(w > 0))
    ret = (f'CHIME: weights after {nblocks} blocks of constant noise, against those that follow from the tables: largest difference {worst:.2g}.'
           f' At least {100*min(searched):.0f}% of the outputs of a tree are searched')
    assert worst < 1.0e-4, ret
    return ret


####################################   5. the yaml form, the refusals   ####################################


def _test_yaml(rng):
    """The yaml form, and the tables that are kept from one instance to the next."""

    config = _random_small_config(rng)
    (stream, _, geometry, kwargs) = _random_stream(rng, config)
    d = yaml.safe_load(yaml.safe_dump(stream.weights.to_yaml_dict()))
    splines = {k: kwargs.pop(k) for k in ('nt_node', 'nfreq_intervals')}
    assert d == {'class_name': 'AspirationalSnrmapWeights', **kwargs}

    def tables(d, **kw):
        t = transform_from_yaml_dict(d, make_params(*geometry[3:], **{**splines, **kw}))
        assert (t.to_yaml_dict() == d) and not hasattr(t, 'tables')  # they are not computed by the constructor
        source = ToyGlobalSource(make_params(*geometry[3:]), {k: ((1,) + stream.shape, 'float32') for k in 'VW'})
        make_context(Pipeline([source, t]), make_plan(*geometry, config=config))
        assert t.to_yaml_dict() == d
        return t.tables

    assert tables(d) is stream.weights.tables                        # equal parameters: not computed again
    assert tables({**d, 'min_neff': 0.7}) is stream.weights.tables   # not a parameter of the tables
    assert tables(d, nfreq_intervals=7) is not stream.weights.tables if (d['loss_correction'] is None) else True

    del d['min_neff']
    _expect_raise(ValueError, transform_from_yaml_dict, d, make_params(*geometry[3:], **splines), match='min_neff')


def _test_refusals(rng):
    """Wrong arguments, wrong files, and wrong use. In the first iteration only."""

    config = _set_weights_grid(_map_config(9, 512, [0, 1, 1], [32, 16], [0, 1]), 16, 1024)
    geometry = (1, 512, 32, 1024, 256)
    files = _Files(rng, config)
    kwargs = dict(nt_node=256, nfreq_intervals=2, min_neff=0.1, channel_correlation=None, typical_noise=files.noise, loss_correction=None)
    detrender = dict(nt_node=256, nfreq_intervals=2, nt_unpadded=1024, nt_postpadding=256)
    stream = _Stream(geometry, config, **kwargs)
    files.write_correction(rng, config, detrender, stream.weights.tables)

    def refused(match, geometry=geometry, config=config, **kw):
        _expect_raise((ValueError, RuntimeError), make_transform, AspirationalSnrmapWeights, geometry, config=config, **{**kwargs, **kw}, match=match)

    def refused_later(match, geometry=geometry, config=config, **kw):
        """By the second stage of the initialization, since the constructor doesn't know the dedispersion config."""
        (t, plan) = make_transform(AspirationalSnrmapWeights, geometry, config=config, **{**kwargs, **kw})
        _expect_raise((ValueError, RuntimeError), make_context, t, plan, match=match)

    refused_later('one beam', geometry=(2, 512, 32, 1024, 256))
    refused_later('dedispersion config', geometry=(1, 512, 32, 2048, 256))
    refused('nt_node', nt_node=48)
    refused('nt_node', nt_node=512)                                  # does not divide the postpadding
    refused('nfreq_intervals', nfreq_intervals=0)
    refused('min_neff', min_neff=1.0)
    refused('min_neff', min_neff=float('nan'))
    refused('channel_correlation', channel_correlation=[0.1] * 8)
    refused('no such file', typical_noise='does_not_exist.npz')
    refused('no array', typical_noise=files.correction)

    # A time resolution of 256 samples.
    other = _map_config(9, 512, [0, 1, 1], [32, 16], [0, 1])
    other.time_samples_per_chunk = 1024
    other.primary_trees = [PrimaryTree(0, 32, 16, 256), PrimaryTree(1, 16, 16, 128)]
    other.validate()
    refused_later('time resolution of 512', config=other)

    # Files for another band, or another number of channels.
    refused_later('another band', typical_noise='chime_typical_noise.npz')
    other = _set_weights_grid(_map_config(9, 512, [0, 1, 1], [32, 16], [0, 1]), 16, 1024)
    other.zone_freq_edges = [400.0, 700.0]
    refused_later('another band', config=other)

    # Correction factors for another detrender, another tree rank, another number of trees, and other subbands. The last two are only noticed
    # when the tables are computed.
    correction = dict(loss_correction=files.correction)
    refused('is for nt_node=256', nt_node=128, **correction)
    refused('is for nfreq_intervals=2', nfreq_intervals=3, **correction)
    refused('is for nt_postpadding=256', geometry=(1, 512, 32, 1024, 512), **correction)
    other = _set_weights_grid(_map_config(10, 512, [0, 1, 1], [32, 16], [0, 1]), 16, 1024)
    refused_later('is for toplevel_tree_rank=9', config=other, **correction)
    for (args, match) in [(([0, 0, 1], [32], [0]), 'for 3 trees'), (([0, 2, 1], [32, 16], [0, 1]), 'delays, subbands or profiles')]:
        other = _set_weights_grid(_map_config(9, 512, *args), 16, 1024)
        _expect_raise(ValueError, _Stream, geometry, other, **{**kwargs, **correction}, match=match)

    # V and W that start at another time. No transform that creates them. A block that is left out.
    source = ToyGlobalSource(make_params(*geometry[3:]), {k: ((1, 512, 44), 'float32') for k in 'VW'})       # 128 samples before the block
    (t, plan) = make_transform(AspirationalSnrmapWeights, geometry, config=config, **kwargs)
    d = t.to_yaml_dict()
    _expect_raise(RuntimeError, make_context, Pipeline([source, t]), plan, match='V')
    refused_later('V')
    _expect_raise(RuntimeError, transform_from_yaml_dict, d, make_params(*geometry[3:]), match='detrender_nt_node')
    block = (np.ones((32, 1024), dtype=bool), np.ones((512, 32)), np.ones((512, 32)))
    stream = _Stream(geometry, config, **kwargs)
    stream.launch(*block, 0)
    _expect_raise(RuntimeError, stream.launch, *block, 2, match='expected ctx.iblock=1, got 2')


####################################   6. a failed fit of the detrender   ####################################


def _test_failed_fits(rng):
    """Test 6 (module docstring), one random run. Returns a summary string.

    The fits of random blocks are treated as failed. A second pipeline gets the same data, but instead, the test clears the RFI mask of these
    blocks before the detrender."""
    import cupy as cp

    nfreq = 64 * int(rng.integers(2, 9))
    config = _random_small_config(rng, nfreq)
    nt = int(config.time_samples_per_chunk)
    nt_node = nt // int(rng.choice([4, 8]))
    geometry = (1, nfreq, nfreq // int(rng.choice([1, 16])), nt, nt_node * int(rng.integers(1, 3)))
    params = make_params(*geometry[3:], nt_node=nt_node, nfreq_intervals=int(rng.integers(1, 7)))
    files = _Files(rng, config)

    def make():
        estimator = AspirationalVarianceEstimator(params, max_drift=2.0, max_sigma=0.3, min_V_local=0.1, min_V_band=0.0003, alpha=-1.0)
        ts = (estimator, JointDetrender(params, weights='W'),
              AspirationalSnrmapWeights(params, min_neff=0.1, channel_correlation=None, typical_noise=files.noise, loss_correction=None))
        return (ts, make_context(Pipeline(list(ts)), make_plan(*geometry, config=config)))

    runs = [make(), make()]
    longest = max(int(x.first_cell.max()) for x in runs[0][0][2].tables.trees) * 512
    nblocks = min(-(-longest // nt), 24) + int(rng.integers(1, 4))
    fail = rng.random(nblocks) < 0.3
    rms = 10**rng.uniform(-1, 1, size=(1, nfreq, 1)) * (rng.random((1, nfreq, 1)) > 0.1)       # some channels are dead
    npositive = 0
    for k in range(nblocks):
        intensity = cp.asarray(rms * rng.normal(size=(1, nfreq, nt + geometry[4])), dtype=cp.float32)
        good = cp.asarray(pack_rfi_mask(rng.random((1, geometry[2], nt + geometry[4])) < 0.8))
        weights = []
        for (((estimator, detrender, snrmap_weights), ctx), forced) in zip(runs, (True, False)):
            (x, m) = (intensity.copy(), good.copy())
            (ctx.iblock, ctx.is_prelude) = (k, False)
            estimator.launch(x, m, ctx)
            if fail[k] and not forced:
                m[:] = 0
            detrender.launch_for_test(x, m, ctx, force_fail=[[int(fail[k] and forced)]])
            assert bool((x == 0).all()) == bool(fail[k]), f'{geometry}: the output of block {k}, {fail=}'
            snrmap_weights.launch(x, m, ctx)
            weights.append([ctx.get_global(f'snrmap_weights_{i}').get() for i in range(snrmap_weights.ntrees)])
        for (a, b) in zip(*weights):
            assert np.all(np.isfinite(a)) and np.all(a >= 0), f'{geometry}: weights after a failed fit, block {k}, {fail=}'
            assert np.allclose(a, b, rtol=1.0e-5, atol=0), f'{geometry}: a failed fit is not the same as a masked block, block {k}, {fail=}'
            npositive += np.sum(a > 0)
    return f'{nfreq=}, {nblocks} blocks of {nt} samples, {fail.sum()} failed fits: {npositive} positive weights'


####################################   entry point   ####################################


def test_aspirational_snrmap_weights(iteration=0, rng=None):
    """All tests of the module docstring."""

    rng = _default_rng(rng)
    messages = [_test_against_loops(rng)]
    (stream, files) = _medium_size_stream(rng)
    messages += [_test_tables(rng, stream, files), _test_burst(rng, stream), _test_failed_fits(rng)]
    if iteration % 10 == 0:
        _test_yaml(rng)
    if iteration == 0:
        _test_refusals(rng)
        messages.append(_test_chime(rng))
    for x in messages:
        atomic_print(f'    test_aspirational_snrmap_weights: {x}')
