"""Randomized unit tests for WeightedJointDetrender.

Dispatched from ``python -m pirate_frb test --cfrb``.

``test_weighted_joint_detrender()`` runs a random stream of blocks through the CUDA kernels, and compares every block with
ReferenceWeightedJointDetrender: see the comment above check_weighted_stream(). On one iteration in LARGE_EVERY, also a stream
with a window of thousands of samples. It also checks a NaN in the good data, and that the solver can do more than 16 iterations.

``test_weighted_joint_detrender_noise()`` checks the variance of the output for noise and weights 1/variance (Monte Carlo).

``test_weighted_joint_detrender_yaml()`` checks the yaml form, the refusals, and that the other transforms with
a joint fit keep their own limit on the number of iterations.

The kernels are those of GpuJointDetrender, and test_joint_detrender.py has more tests of them (hard masks,
and how their output can be written).
"""

import numpy as np
import yaml

from ..pirate_pybind11 import DedispersionConfig
from ..utils import atomic_print
from . import (AspirationalVarianceEstimator, CautiousDetrender, CautiousVarianceEstimator, GpuJointDetrender, MaskFillingJointDetrender,
               Pipeline, PipelineContext, ReferenceWeightedJointDetrender, WeightedJointDetrender)
from .ReferenceJointDetrender import RCOND, basis_matrix, gram_matrices, gram_pinv
from .test_joint_detrender import (KERNEL_MASK_KINDS, KERNEL_NBLOCKS, KERNEL_NOTHING_REL, LARGE_EVERY, WELL_SPECTRUM_MIN, KernelWindow,
                                   LargeKernelWindow, _kernel_mask, _unit_diagonal, _variance_bound, kernel_mask_probs,
                                   kernel_must_converge, kernel_tolerance, random_fit_weights, random_kernel_shape, random_large_shape)
from .test_pipeline import _expect_raise
from .testutils import ToyGlobalSource, default_rng as _default_rng, fill_masked_samples, make_context
from .utils import CHIME_DT_SAMPLE, CHIME_FREQ_RANGE, pack_rfi_mask, transform_from_yaml_dict, yaml_string


# ------------------------------------------------------------------------------------------------
#
# The random stream


def random_weights(rng, nbeams, nfreq, nseg):
    """Random weights W, one per channel and 32 samples: float32, shape (nbeams, nfreq, nseg).

    They are those of random_fit_weights() (different levels per channel, a slow change in time, zeros), with jumps of up to a
    factor of 30 in some channels, and an arbitrary unit."""
    w = random_fit_weights(rng, nbeams, nfreq, nseg).astype(np.float64)
    jump = np.exp(rng.uniform(-1, 1, size=(nbeams, nfreq, 1)) * np.log(30)) * (rng.uniform(size=(nbeams, nfreq, 1)) < rng.choice([0.0, 0.3]))
    late = np.arange(nseg) >= rng.integers(0, nseg, size=(nbeams, nfreq, 1))
    return (w * np.where(late & (jump > 0), jump, 1.0) * 10.0**rng.uniform(-6, 6)).astype(np.float32)


def random_weighted_problem(rng, shape=None):
    """A random stream of KERNEL_NBLOCKS blocks for check_weighted_stream(), as a dict.

    - ``geometry``: (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals), from random_kernel_shape(), or
      the given shape (as in KERNEL_SHAPES).
    - ``kinds``: each beam's mask family, from KERNEL_MASK_KINDS.
    - ``intensity``: float64, shape (nbeams, nfreq, nblocks*nt_unpadded + nt_postpadding), the whole stream: noise, an offset per
      channel, and often a random baseline that consists of splines.
    - ``masks``: one array (nbeams, nfreq_rfi, nt_padded) per block, bool (True = good). Where two blocks overlap (the
      postpadding of the first), their masks are different, as in a real chain.
    - ``weights``: one array (nbeams, nfreq, nt_window/32) per block. Where two blocks overlap, W is different, but 0 at the same
      places. Before the start of the stream, W is not 0.
    - ``force_fail``: int, shape (nblocks, nbeams), nonzero for the fits that are treated as failed. All zero in most streams."""
    (rf, h, U, P, F, nf, B) = random_kernel_shape(rng) if (shape is None) else shape
    (C, nblocks) = (F // rf, KERNEL_NBLOCKS)
    T = nblocks * U + P
    kinds = [str(rng.choice(KERNEL_MASK_KINDS, p=kernel_mask_probs(shape))) for _ in range(B)]

    offset = 10.0 ** rng.uniform(0, 2)
    intensity = rng.normal(size=(B, F, T)) + rng.uniform(-offset, offset, size=(B, F, 1))
    if rng.uniform() < 0.75:
        # Splines on the nodes of the whole stream, which are those of every block. (T is a multiple of h.)
        (At, Af, amp) = (basis_matrix(T, T // h), basis_matrix(F, nf), rng.uniform(0, 3))
        intensity += amp * (rng.normal(size=(B, F, At.shape[1])) @ At.T)
        intensity += amp * np.einsum('fk,bkt->bft', Af, rng.normal(size=(B, Af.shape[1], T)))
    intensity *= 10.0**rng.uniform(-3, 3)

    masks = [np.stack([_kernel_mask(rng, k, C, U + P) for k in kinds]) for _ in range(nblocks)]
    long_weights = random_weights(rng, B, F, (h + T) // 32)
    weights = []
    for k in range(nblocks):
        w = long_weights[:, :, (k*U // 32):((h + (k+1)*U + P) // 32)].copy()
        weights.append(w * np.where(rng.uniform(size=w.shape) < 0.1, rng.uniform(0.5, 2.0), 1.0).astype(np.float32))

    force_fail = (rng.uniform(size=(nblocks, B)) < rng.choice([0.0, 0.3], p=[0.7, 0.3])).astype(np.int32)
    return dict(geometry=(B, F, C, U, P, h, nf), kinds=kinds, intensity=intensity, masks=masks, weights=weights, force_fail=force_fail)


# ------------------------------------------------------------------------------------------------
#
# check_weighted_stream(): the kernels on a stream of blocks, against the reference on one long array.
#
# The window of block k is taken from the arrays of the whole stream. Its first nt_node samples, the lookback, have the mask that
# they had in block k-1, and the weights of block k. So a transform that keeps the wrong state fails. For every block and beam:
#
#   - The output is finite, and 0 where the sample is masked or W = 0. The input has junk at these samples (NaN, infinity).
#   - The RFI mask is unchanged.
#   - If the fit has failed, really or because the test wants it, the output is 0. The next blocks are not affected.
#   - On a well-constrained window (KernelWindow) where the solver must converge (kernel_must_converge()), it does. So a fit that
#     fails without a reason is noticed.
#   - If the fit has not failed, on any well-constrained window, the output agrees with the reference, within the
#     tolerance of test_joint_detrender.py (kernel_tolerance()).
#   - Otherwise, on any window, if the solver has converged: the output is orthogonal to the frequency splines (check_orthogonality()).


# The largest output of check_orthogonality() for a fit that has converged. The solver stops at 3e-5, or, if the
# time fit alone leaves less than KERNEL_NOTHING_REL, at once. The rest is rounding. MEASURED (1200 windows): at most 3.6e-4.
TOL_ORTHOGONAL = 10 * KERNEL_NOTHING_REL


def check_orthogonality(x, dw, xw, nt_node, nfreq_intervals):
    """How well the output x of one beam is orthogonal to the frequency splines at every sample.

    dw, xw: the data and weights on the window. The return value is the norm of the part of the output that the frequency
    fit would still remove, relative to the norm of the data, both weighted. Only over samples where the good channels
    constrain all frequency splines: at others, the kernels leave out some of the splines."""
    A = basis_matrix(x.shape[0], nfreq_intervals)
    G = gram_matrices(xw[:, nt_node:].T, A)
    use = (np.linalg.eigvalsh(_unit_diagonal(G))[:, 0] >= WELL_SPECTRUM_MIN) & (xw[:, nt_node:] > 0).any(axis=0)
    r = (x.T @ A)[use]
    left = np.einsum('ti,tij,tj->', r, gram_pinv(G[use]), r) if use.any() else 0.0
    return float(np.sqrt(max(left, 0.0) / max((xw * np.where(xw > 0, dw, 0.0)**2).sum(), 1.0e-300)))


def check_weighted_stream(prob, window=KernelWindow, measure=None):
    """Run one random_weighted_problem() through WeightedJointDetrender, and check every block and beam.

    See the section comment. ``window``: KernelWindow, or LargeKernelWindow for a large shape. With ``measure`` (a list),
    append a record per (block, beam) instead of asserting the tolerances."""
    import cupy as cp

    (B, F, C, U, P, h, nf) = g = prob['geometry']
    (rf, nblocks) = (F // C, len(prob['masks']))
    t = WeightedJointDetrender(*g)
    source = ToyGlobalSource(B, F, C, U, P, {'W': ((B, F, (h + U + P) // 32), 'float32')})
    chain = Pipeline([source, t])
    ctx = make_context(chain)
    ref = ReferenceWeightedJointDetrender(F, U, P, h, nf)
    pstate = ref.initial_pstate()                       # of beam 0

    # The stream, with nt_node samples in front of it (masked). The mask of the unpadded blocks is final.
    d = np.concatenate([np.zeros((B, F, h)), prob['intensity']], axis=2)
    final = np.concatenate([np.zeros((B, C, h), dtype=bool)] + [m[:, :, :U] for m in prob['masks']], axis=2)

    for k in range(nblocks):
        (good, W, force) = (prob['masks'][k], prob['weights'][k], prob['force_fail'][k])
        # The window: samples k*U to k*U + h + U + P of these arrays.
        dw = d[:, :, (k*U):(k*U + h + U + P)].astype(np.float32).astype(np.float64)
        mw = np.concatenate([final[:, :, (k*U):(k*U + h)], good], axis=2)
        xw = np.repeat(mw, rf, axis=1) * np.repeat(W.astype(np.float64), 32, axis=2)

        intensity = fill_masked_samples(_default_rng(), dw[:, :, h:].astype(np.float32), xw[:, :, h:] > 0)
        (x, m) = (cp.asarray(intensity), cp.asarray(pack_rfi_mask(good)))
        m0 = m.copy()
        counts = lambda: [cp.asnumpy(c) for c in (t.flag_counts, t.iteration_counts, t.failed_counts, t.slow_counts)]
        before = counts()
        source.values['W'] = W
        if force.any():
            source.launch(x, m, ctx)
            t.launch_for_test(x, m, ctx, force)
        else:
            chain.launch(x, m, ctx)
        (flags, iters, failed, slow) = [b - a for (a, b) in zip(before, counts())]
        ctx.poison_for_test()
        out = cp.asnumpy(x).astype(np.float64)
        assert (m == m0).all(), f'weighted detrender: the RFI mask has changed, block {k}, {g}'
        assert ((failed <= flags) & (slow <= flags) & (iters <= t.maxiter)).all(), f'weighted detrender: counters {flags}, {iters}, {failed}, {slow}, {g}'

        for b in range(B):
            where = f'block {k}, beam {b} ({prob["kinds"][b]}), geometry={g}'
            assert np.isfinite(out[b]).all(), f'weighted detrender: output not finite, {where}'
            assert (out[b][xw[b, :, h:] == 0] == 0).all(), f'weighted detrender: output where the weight is 0, {where}'
            if failed[b] or force[b]:
                assert (out[b] == 0).all(), f'weighted detrender: output after a failed fit, {where}'

            win = window(np.where(xw[b] > 0, dw[b], 0.0), xw[b], h, nf)
            rec = dict(k=k, beam=b, kind=prob['kinds'][b], rf=rf, well=win.well, flag=int(flags[b]), failed=int(failed[b]), forced=int(force[b]),
                       iterations=int(iters[b]), slow=int(slow[b]))

            # The reference, block by block, sees the same window.
            if b == 0:
                (d1, m1, x1) = ref.window(intensity[b], good[b], W[b], pstate)
                assert np.array_equal(x1, xw[b]) and np.array_equal(d1[x1 > 0], dw[b][x1 > 0]), f'weighted detrender: the reference has the wrong window, {where}'
                if (k == nblocks - 1) and win.well and (window is KernelWindow):         # (this is slow, and too slow for a large window)
                    (x1, _) = ref.apply(intensity[b], good[b], W[b], pstate)
                    assert np.array_equal(x1, (xw[b] * win.out)[:, h:]), f'weighted detrender: the reference disagrees with itself, {where}'
                pstate = ref.next_pstate(d1, m1)

            if win.well:
                rec.update(must_converge=bool(kernel_must_converge(win)))
                if measure is None:
                    assert not (flags[b] and rec['must_converge']), f'weighted detrender: the solver should have converged ({iters[b]} iterations), {where}'

            if not (failed[b] or force[b]):
                if win.well:
                    # The norm of the error of (data - fit), weighted: X (error)^2 = (error of x)^2 / X.
                    valid = xw[b, :, h:] > 0
                    err = float(np.sqrt(((out[b] - xw[b, :, h:] * win.out[:, h:])[valid]**2 / xw[b, :, h:][valid]).sum()))
                    tol = kernel_tolerance(win, bool(flags[b]), int(iters[b]))
                    rec.update(err=err, tol=tol)
                    if measure is None:
                        assert err <= tol, f'weighted detrender: error {err:.3g} > tolerance {tol:.3g} (flag {flags[b]}, {iters[b]} iterations), {where}'
                if not flags[b]:
                    left = check_orthogonality(out[b], dw[b], xw[b], h, nf)
                    rec.update(left=left)
                    if measure is None:
                        assert left <= TOL_ORTHOGONAL, f'weighted detrender: the output is not orthogonal to the frequency splines: {left:.3g}, {where}'
            if measure is not None:
                measure.append(rec)


def _check_nan_in_good_data(rng):
    """A NaN in the good data, at a sample with W > 0: this fit fails in this beam, and the output is 0.

    The other beam, and the RFI mask, are as if nothing had happened. So is the next block, if the NaN is not in its lookback."""
    import cupy as cp

    (B, F, C, U, P, h, nf) = g = (2, 64, int(rng.choice([4, 64])), 128, 64, 32, 2)
    (intensity, good) = (rng.normal(size=(2, B, F, U + P)).astype(np.float32), rng.uniform(size=(2, B, C, U + P)) < 0.9)
    bad = int(rng.integers(0, B))
    out = []
    for with_nan in (False, True):
        source = ToyGlobalSource(*g[:5], {'W': ((B, F, (h + U + P) // 32), 'float32')})
        source.values['W'] = np.float32(1.0)
        t = WeightedJointDetrender(*g)
        chain = Pipeline([source, t])
        ctx = make_context(chain)
        for k in range(2):
            (x, m) = (intensity[k].copy(), good[k].copy())
            if with_nan and (k == 0):
                (f, s) = (int(rng.integers(0, F)), int(rng.integers(0, U - h)))
                m[bad, f // (F//C), s] = True
                x[bad, f, s] = rng.choice([np.nan, np.inf])
            (x, m) = (cp.asarray(x), cp.asarray(pack_rfi_mask(m)))
            m0 = m.copy()
            chain.launch(x, m, ctx)
            assert (m == m0).all()
            out.append(cp.asnumpy(x))
    assert [int(n) for n in t.failed_counts] == [int(b == bad) for b in range(B)], f'weighted detrender: NaN in the good data: {t.failed_counts}'
    assert (out[2][bad] == 0).all()
    for (a, b) in ((out[0][1-bad], out[2][1-bad]), (out[1], out[3])):
        assert np.abs(a - b).max() < 1.0e-3, f'weighted detrender: a NaN has changed another beam or the next block by {np.abs(a - b).max():.3g}'


def _check_iteration_limit(rng):
    """With few good samples in some mask channels, many fits need more than 16 iterations. This transform goes on, and many converge.

    The other transforms with a joint fit stop at 16. Many beams with different masks, with maxiter = 16 and with the default."""
    import cupy as cp

    (B, h, nf) = (256, int(rng.choice([32, 64])), int(rng.integers(1, 5)))
    (F, U, P) = (16 * int(rng.integers(4, 9)), h * int(rng.integers(2, 6)), h * int(rng.integers(1, 3)))
    g = (B, F, F // 16, U, P)
    good = cp.asarray(pack_rfi_mask(np.stack([_kernel_mask(rng, 'few', F // 16, U + P) for _ in range(B)])))
    x = cp.asarray(rng.normal(size=(B, F, U + P)), dtype=cp.float32)
    W = random_weights(rng, B, F, (h + U + P) // 32)
    ts = []
    for maxiter in (16, None):
        source = ToyGlobalSource(*g, {'W': ((B, F, (h + U + P) // 32), 'float32')})
        source.values['W'] = W
        ts.append(WeightedJointDetrender(*g, h, nf, maxiter=maxiter))
        chain = Pipeline([source, ts[-1]])
        chain.launch(x.copy(), good.copy(), make_context(chain))
    (slow, iters) = (cp.asnumpy(a) for a in (ts[0].slow_counts, ts[1].iteration_counts))
    assert int(ts[0].iteration_counts.max()) <= 16
    if (slow > 0).sum() >= 8:                   # (150 draws: 6 to 256 beams, on average 58, and at least one of them goes on to iteration 18)
        assert (iters[slow > 0] > 16).any(), f'weighted detrender: at most {iters.max()} iterations, {g}, {h}, {nf}'


def test_weighted_joint_detrender(iteration=0, rng=None):
    """One random stream of blocks through the kernels, against the reference (see the module docstring)."""
    rng = _default_rng(rng)
    check_weighted_stream(random_weighted_problem(rng))
    _check_nan_in_good_data(rng)
    _check_iteration_limit(rng)
    if iteration % LARGE_EVERY == 0:
        check_weighted_stream(random_weighted_problem(rng, random_large_shape(rng)), window=LargeKernelWindow)


# ------------------------------------------------------------------------------------------------
#
# The variance of the output, for noise.


NOISE_NBEAMS = 192        # beams with the same V, W and mask, and different noise


def test_weighted_joint_detrender_noise(iteration=0, rng=None, measure=None):
    """The variance of the output, if the input is noise of variance V, and W = 1/V.

    At a good sample, it is (W^2 V) (1 - P), where P, the leverage, is the part of the noise in this sample that the fit removes.
    It is between 0 and 1, and its sum over all good samples is the number of free parameters of the fit. So

      - the sum of x^2 / (W^2 V) over the good samples of one beam has the chi^2 distribution, with (number of good samples) -
        (number of free parameters) degrees of freedom;
      - the variance of x is at most W^2 V, at every sample.

    The number of free parameters is from the spectrum of the reference. One block at the start of a stream, so that the window is
    just the block."""
    import cupy as cp

    rng = _default_rng(rng)
    (rf, h, U, P, F, nf, _) = random_kernel_shape(rng)
    (B, C, T) = (NOISE_NBEAMS, F // rf, U + P)
    g = (B, F, C, U, P, h, nf)
    good = rng.uniform(size=(C, T)) < rng.uniform(0.7, 1.0)
    W = random_weights(rng, 1, F, (h + T) // 32)[0]
    X = np.repeat(good, rf, axis=0) * np.repeat(W[:, h//32:], 32, axis=1).astype(np.float64)
    win = KernelWindow(np.zeros((F, T)), X, h, nf)
    if not win.well:
        return
    valid = X > 0
    sigma = np.where(valid, 1 / np.sqrt(np.where(valid, X, 1.0)), 0.0)        # sqrt(V)

    source = ToyGlobalSource(*g[:5], {'W': ((B, F, (h + T) // 32), 'float32')})
    source.values['W'] = W
    t = WeightedJointDetrender(*g)
    chain = Pipeline([source, t])
    x = cp.asarray(sigma * rng.normal(size=(B, F, T)), dtype=cp.float32)
    chain.launch(x, cp.asarray(pack_rfi_mask(np.broadcast_to(good, (B, C, T)))), make_context(chain))
    use = cp.asnumpy(t.flag_counts) == 0
    n = int(use.sum())
    if n < 64:
        return
    ratio = (cp.asnumpy(x)[use].astype(np.float64)[:, valid] * sigma[valid])**2           # x^2 / (W^2 V), since W = 1/V

    nparams = int((win.lam > RCOND).sum())
    (mean, want) = (float(ratio.sum(axis=1).mean()), int(valid.sum()) - nparams)
    z = (mean - want) / np.sqrt(2 * max(want, 1) / n)
    (largest, bound) = (float(ratio.mean(axis=0).max()), _variance_bound(n, int(valid.sum())))
    if measure is not None:
        measure.append(dict(z=float(z), want=want, nparams=nparams, largest=largest, bound=bound))
        return
    assert abs(z) < 6.5, f'weighted detrender: noise: {mean:.1f} instead of {want} degrees of freedom ({z:.1f} sigma, {nparams} parameters), {g}'
    assert largest < bound, f'weighted detrender: noise: variance {largest:.3g} times W^2 V at a sample, bound {bound:.3g}, {g}'


# ------------------------------------------------------------------------------------------------
#
# The yaml form, and the refusals.


def _check_yaml(rng):
    """The yaml form: a round trip through text, a missing key; and a chain with the transform that makes the weights.

    The chain is refused if that transform is missing, or if its weights start at another time than the detrender's window."""
    import cupy as cp

    h = int(rng.choice([128, 256]))
    F = 64 * int(rng.integers(2, 5))
    g = (int(rng.integers(1, 3)), F, F // int(rng.choice([1, 16])), 1280, 256)
    d = {'class_name': 'WeightedJointDetrender', 'nt_node': h, 'nfreq_intervals': int(rng.integers(1, 7))}
    assert yaml.safe_load(yaml_string(d)) == d
    make = lambda: transform_from_yaml_dict(d, *g)
    t = make()
    assert isinstance(t, WeightedJointDetrender) and (t.to_yaml_dict() == d) and (t.seed is None) and (t.maxiter == 64)
    k = str(rng.choice(['nt_node', 'nfreq_intervals']))
    _expect_raise(ValueError, transform_from_yaml_dict, {q: v for (q, v) in d.items() if q != k}, *g, match=k)
    _expect_raise(ValueError, transform_from_yaml_dict, dict(d, maxiter=64), *g, match='maxiter')

    config = DedispersionConfig()
    (config.zone_nfreq, config.zone_freq_edges) = ([F], list(CHIME_FREQ_RANGE))
    def estimator(nt_lookback):
        q = {'class_name': 'AspirationalVarianceEstimator', 'nt_lookback': nt_lookback, 'max_drift': 1.0, 'max_sigma': 0.2, 'min_V_local': 0.1,
             'min_V_band': 0.0003, 'alpha': -1.0, 'prelude_timescale': 0.0}
        return transform_from_yaml_dict(q, *g, dt_sample=CHIME_DT_SAMPLE, dedispersion_config=config)

    _expect_raise(RuntimeError, PipelineContext, make(), match="global 'W'")
    _expect_raise(RuntimeError, PipelineContext, Pipeline([estimator(h + 32), make()]), match="global 'W'")
    _expect_raise(RuntimeError, PipelineContext, Pipeline([estimator(0), make()]), match="global 'W'")

    # Two blocks of noise, with a different rms and offset in every channel, dead channels, and a NaN. (W = 0 at the last two.)
    chain = Pipeline([estimator(h), t])
    ctx = make_context(chain)
    (rms, offset) = (10.0**rng.uniform(-1, 1, size=(g[0], F, 1)), rng.uniform(-20, 20, size=(g[0], F, 1)))
    rms[rng.uniform(size=rms.shape) < 0.1] = 0.0
    for k in range(2):
        x = (rms * rng.normal(size=(g[0], F, g[3] + g[4])) + offset).astype(np.float32)
        x[0, int(rng.integers(0, F)), int(rng.integers(0, g[3]))] = np.nan
        good = rng.uniform(size=(g[0], g[2], g[3] + g[4])) < 0.8
        x = cp.asarray(x)
        chain.launch(x, cp.asarray(pack_rfi_mask(good)), ctx)
        (x, V, W) = (cp.asnumpy(a).astype(np.float64) for a in (x, ctx.get_global('V'), ctx.get_global('W')))
        (V, W) = (np.repeat(a[:, :, h//32:], 32, axis=2) for a in (V, W))
        X = W * np.repeat(good, F // g[2], axis=1)
        assert (x[X == 0] == 0).all() and (np.mean(x[X > 0] != 0) > 0.999)          # (a residual can be exactly 0 by chance)
        assert (cp.asnumpy(t.failed_counts) == 0).all(), f'weighted detrender: a fit has failed, {g}, {d}'
        n = np.sqrt((X**2 * V).sum(axis=1))                  # the noise of the sum over channels, if there were no fit
        assert (np.abs(x.sum(axis=1)) <= 1.0e-2 * n).all(), f'weighted detrender: sum over channels {np.abs(x.sum(axis=1) / n).max():.3g} sigma, {g}, {d}'
        r = (x**2).sum() / (X**2 * V).sum()                  # less than 1: with few channels, the fit removes a good part of the noise
        assert 0.1 < r < 1.1, f'weighted detrender: the variance of the output is {r:.3g} times W^2 V, {g}, {d}'


def _check_refusals():
    """The constructor's refusals, on fixed small cases; and the largest number of iterations of every transform with a joint fit."""
    g = (2, 64, 64, 128, 64)
    make = lambda g=g, nt_node=64, nfreq_intervals=2, **kw: (lambda: WeightedJointDetrender(*g, nt_node, nfreq_intervals, **kw))
    assert (make()().maxiter, make(maxiter=1)().maxiter, make(maxiter=64)().maxiter) == (64, 1, 64)
    for (k, bad) in (('nt_node', 48), ('nt_node', 128), ('nfreq_intervals', 0), ('maxiter', 0), ('maxiter', 2.5)):
        _expect_raise(ValueError, make(**{k: bad}), match=k)
    _expect_raise(RuntimeError, make(maxiter=65), match='1 <= maxiter <= 64')
    _expect_raise(RuntimeError, make(nfreq_intervals=5), match='nfreq_intervals')
    _expect_raise(RuntimeError, make((2, 64, 32, 128, 64)), match='16 or 1')
    _expect_raise(ValueError, make((2, 64, 64, 128, 0)), match='nt_postpadding')

    others = [lambda **kw: GpuJointDetrender(*g, 64, 2, True, **kw),
              lambda **kw: MaskFillingJointDetrender(*g, CHIME_DT_SAMPLE, 64, 2, 200.0, 400.0, 1.0, 0.02, True, 0, **kw),
              lambda **kw: CautiousVarianceEstimator(*g, CHIME_DT_SAMPLE, 64, 2, 200.0, 1.0, 0.0, **kw),
              lambda **kw: CautiousDetrender(*g, CHIME_DT_SAMPLE, 64, 2, 8.0, 0.02, 0.0, CHIME_FREQ_RANGE, 0, **kw)]
    for f in others:
        assert f().maxiter == 16
        _expect_raise(RuntimeError, lambda: f(maxiter=17), match='1 <= maxiter <= 16')


def test_weighted_joint_detrender_yaml(iteration=0, rng=None):
    """The yaml form, and a chain with the transform that makes the weights. On iteration 0 also the refusals."""
    _check_yaml(_default_rng(rng))
    if iteration == 0:
        _check_refusals()


# ------------------------------------------------------------------------------------------------


def time_selected():
    """The time of WeightedJointDetrender per stage, for CHIME's geometry.

    Called via 'python -m pirate_frb time --cfrb'. The input is noise, with random weights, and two kinds of mask. In both, 10% of the
    mask channels are dead. In the first one, 90% of the rest is good. In the second one, every mask channel has long gaps at random
    times, and the solver needs more iterations."""
    import cupy as cp

    (F, C, U, P, h, nf, niter, nwarmup) = (16384, 1024, 4096, 1024, 512, 6, 20, 4)
    rng = np.random.default_rng(137)
    d = cp.asarray(rng.normal(size=(1, F, U + P)), dtype=cp.float32)
    alive = rng.uniform(size=(1, C, 1)) > 0.1
    scattered = np.repeat(rng.uniform(size=(1, C, (U + P) // 16)) < 0.9, 16, axis=2)
    gaps = np.repeat(rng.uniform(size=(1, C, (U + P) // 1024)) < 0.3, 1024, axis=2)
    stream = cp.cuda.get_current_stream()
    lines = [f'\nWeightedJointDetrender: (nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals)'
             f' = ({F}, {C}, {U}, {P}, {h}, {nf}), 1 beam']
    for (what, good) in (('90% good', scattered), ('long gaps', gaps)):
        good = cp.asarray(pack_rfi_mask(good & alive))
        source = ToyGlobalSource(1, F, C, U, P, {'W': ((1, F, (h + U + P) // 32), 'float32')})
        source.values['W'] = cp.asarray(rng.uniform(0.5, 2.0, size=(1, F, 1)) * rng.uniform(0.9, 1.1, size=(1, F, (h + U + P) // 32)), dtype=cp.float32)
        t = WeightedJointDetrender(1, F, C, U, P, h, nf)
        ctx = PipelineContext(Pipeline([source, t]))
        ctx.allocate()
        times = []
        for _ in range(niter):
            (x, m) = (d.copy(), good.copy())
            source.launch(x, m, ctx)
            times.append(t.launch_timed(x, m, ctx, stream.ptr))
        ms = np.median(times[nwarmup:], axis=0)
        lines.append(f'    mask: {what}. {ms.sum():.2f} ms per launch, {int(t.iteration_counts[0]) / niter:.1f} iterations. Stages: '
                     + ', '.join(f'{name} {x:.2f}' for (name, x) in zip(t.stage_names(), ms)))
    atomic_print('\n'.join(lines))
