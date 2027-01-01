"""Randomized unit tests for MaskFillingJointDetrender and its numpy reference.

Dispatched from ``python -m pirate_frb test --cfrb``.

- check_covariance(): the numpy reference against the theory (notes/tex_sections/detrending_projection.tex). For a random mask, variances V and
  weights W, the test computes the exact covariance matrix of the filled data z and of the output x, by applying the reference to every
  unit vector, and compares it with what the theorems say. This checks every sign, weight and noise variance, to
  float64 precision and without a simulation.
- check_same_as_cautious(): CautiousVarianceEstimator and CautiousDetrender together do the same mask fill.
- check_kernels(): the CUDA kernels against the reference, step by step, on a random stream (check_stream() in vibe_coded/joint_fit_testutils.py).
- check_invisibility(): a Monte Carlo on the GPU, which shows that the mask is invisible in the output's variance.

The yaml form and the arguments are tested in test_bonsai_joint_fit_transforms.py.
"""

import numpy as np

from . import MaskFillingJointDetrender
from ..vibe_coded import JointSplineFitSettings
from ..vibe_coded.joint_fit_testutils import (DOCUMENTED_RCOND, EPS32, LARGE_EVERY, NUM_STREAMS, WELL_SPECTRUM_MIN, DenseProjection,
                                              check_stream, exact_tolerance, geometry_params, geometry_plan, random_mask, random_stream,
                                              read_counters, unit_diagonal)
from ..vibe_coded.ReferenceJointSplineFit import basis_matrix, gram_matrices, joint_detrend, per_sample
from .ReferenceCautiousVarianceEstimator import ReferenceCautiousVarianceEstimator
from .ReferenceMaskFillingJointDetrender import ReferenceMaskFillingJointDetrender
from .test_bonsai_mask_filling_kernel import TOL_VD, TOL_W, random_state
from ..vibe_coded.test_cautious_detrender import COVARIANCE_MAX_SAMPLES, keep_into, random_reference, random_variances
from ..vibe_coded.testutils import default_rng, make_context, random_good_samples, run_batch
from ..vibe_coded.utils import pack_rfi_mask


# ------------------------------------------------------------------------------------------------
#
# The numpy reference: exact covariances


def random_recipe(rng):
    """A random (reference, m, V, W) for check_covariance().

    m is the mask (nfreq, nt_window), bool; V and W are the variances and weights per vbin (32 samples),
    shape (nfreq, nt_window/32). There are at most 1024 samples, since the check works with matrices over them.

    V: a level per channel, log-uniform over a factor of 10 to 1e4 (so that a floor drawn in [0.01, 1]
    binds in most draws), times a variation in time of up to a factor of 2; 0 in one channel, one time
    in four (no estimate). W: random in [0, 1] and unrelated from vbin to vbin, so that the order
    of the two parts of the last fit matters; a dead channel (0 everywhere) half of the time."""
    nf = int(rng.integers(1, 3))
    F = 4 * int(rng.integers(nf + 1, 4)) if (nf == 1) else 12
    P = 32 * int(rng.integers(0, 2)) if (F <= 8) else 0
    floor = float(np.exp(rng.uniform(np.log(0.01), 0)))
    ref = ReferenceMaskFillingJointDetrender(F, 32, P, 32, nf, var_weight=0.1, w_clamp=0.1, variance_floor=floor)
    (T, nvbin) = (ref.nt_window, ref.nvbin_window)

    m = random_good_samples(rng, 1, F, T)[0] if (rng.uniform() < 0.3) else (rng.uniform(size=(F, T)) > rng.uniform(0, 0.4))
    V = np.exp(rng.uniform(0, rng.uniform(np.log(10), np.log(1.0e4)), size=(F, 1))) * np.exp(rng.uniform(0, np.log(2), size=(F, nvbin)))
    if rng.uniform() < 0.25:
        V[int(rng.integers(0, F))] = 0.0
    W = rng.uniform(0.02, 1, size=(F, nvbin))
    if rng.uniform() < 0.5:
        W[int(rng.integers(0, F))] = 0.0
    return (ref, m, V, W)


def _row_projections(x, A):
    """The matrices (nrows, n, n) that fit each row by the columns of A with weights x (nrows, n).

    They come from an SVD per row (independent of ReferenceJointSplineFit.row_fits())."""
    out = np.zeros(x.shape + (x.shape[1],))
    for (r, w) in enumerate(np.sqrt(x)):
        B = w[:, None] * A
        norms = np.sqrt((B * B).sum(axis=0))
        ok = (norms > 0)
        if not ok.any():
            continue
        (U, s, Vt) = np.linalg.svd(B[:, ok] / norms[ok], full_matrices=False)
        k = s**2 > DOCUMENTED_RCOND * s[0]**2
        out[r] = (A[:, ok] / norms[ok]) @ (Vt[k].T / s[k]) @ (U[:, k].T * w)
    return out


def _last_fit_matrix(w, h, nf):
    """The operator W D_W^(f) D_W^(t), as a dense matrix over the samples (f, t), f major.

    This is the time fit, then the frequency fit of what it leaves, for weights w (nfreq, nt)."""
    (F, T) = w.shape
    Bt = _row_projections(w, basis_matrix(T, T // h))         # B_W^(t), per channel: (F, T, T)
    Bf = _row_projections(w.T, basis_matrix(F, nf))           # B_W^(f), per sample: (T, F, F)
    (i, j) = (np.arange(F), np.arange(T))
    Dt = np.zeros((F, T, F, T))
    Dt[i, :, i, :] = np.eye(T) - Bt
    Df = np.zeros((F, T, F, T))
    Df[:, j, :, j] = np.eye(F) - Bf
    n = F * T
    left = (w > 0).reshape(n, 1) * Dt.reshape(n, n)           # what the time fit leaves; 0 where w is 0
    return w.reshape(n, 1) * (Df.reshape(n, n) @ left)


def check_covariance(rng, measure=None):
    """The exact covariances of z and x, for data d = (spline baseline) + noise of variance V.

      - Proposition R(b): Cov(z) = N + M Delta P^T + P Delta M, with N = diag(V), Delta = Nhat - N, and P
        the masked fit with weights M/Nhat. Where no floor binds, this is N (Theorem E): the mask is
        invisible. After a failed fit, it is N exactly;
      - Cov(x) = O Cov(z) O^T, for O = W D_W^(f) D_W^(t), a fixed linear map;
      - Theorem E: a spline baseline in d does not reach z;
      - A_f^T x = 0 at every sample, which holds because the frequency fit of O comes last.

    With ``measure`` (a dict), record each check's (error, tolerance) under its name instead of asserting it."""
    (ref, m, V, W) = random_recipe(rng)
    (F, T, h, nf) = (ref.nfreq, ref.nt_window, ref.nt_node, ref.nfreq_intervals)
    n = F * T
    fail = [(False, False), (True, False), (False, True)][int(rng.choice(3, p=[0.9, 0.05, 0.05]))]
    failed = any(fail)

    # The reference's apply(), with the made-up V and W in place of its estimates.
    ref.estimate = lambda w, pstate: (V, W, np.stack([V[:, -1], np.ones(F), W[:, -1]]))
    def run(d, u):
        """z on the window, and x on the chunk and its postpadding, for data d and random numbers u, each of shape (nfreq, nt_window), or many of them."""
        kept = {}
        out = ref.apply(d[..., h:], m[:, h:], dict(ref.initial_pstate(), d=d[..., :h], m=m[:, :h]), u, fail,
                        keep=lambda w, name, x: kept.setdefault(name, x))
        return (kept['z'], out['x'])

    # z = Zd d + Zu u, and the same for x: row i of these arrays is the response to unit vector i. The variance of u is 1/3.
    (e, zero) = (np.eye(n).reshape(n, F, T), np.zeros((n, F, T)))
    ((zd, xd), (zu, xu)) = (run(e, zero), run(zero, e))
    N = per_sample(V).ravel()
    cov = lambda a, b: (a.reshape(n, -1).T * N) @ a.reshape(n, -1) + (b.reshape(n, -1).T @ b.reshape(n, -1)) / 3
    (cov_z, cov_x) = (cov(zd, zu), cov(xd, xu))

    # What they should be. Channels with V = 0 get Nhat = Vbar, the lower median over the others.
    end = np.sort(V[V[:, -1] > 0, -1])
    vbar = end[(len(end) - 1) // 2]
    nhat = per_sample(np.where(V > 0, np.maximum(V, ref.variance_floor * vbar), vbar)).ravel()
    want_z = np.diag(N)
    x2 = np.where(m, (vbar / nhat).reshape(F, T), 0.0)
    if not failed:
        cross = DenseProjection(x2, h, nf).matrix() * ((nhat - N) * m.ravel())[None, :]
        want_z = want_z + cross + cross.T
    in_chunk = np.tile(np.arange(T) >= h, F)                   # the chunk and its postpadding
    O = _last_fit_matrix(per_sample(W), h, nf)[in_chunk]
    want_x = O @ want_z @ O.T

    tol = exact_tolerance(*[joint_detrend(np.zeros((F, T)), x, h, nf)[1] for x in (m.astype(float), x2, per_sample(W))])
    if tol is None:
        return

    def check(name, err, tol):
        if measure is not None:
            measure.setdefault(name, []).append((err, tol))
        else:
            assert err <= tol, (f'ReferenceMaskFillingJointDetrender: {name}: error {err:.3g} > {tol:.3g} (nfreq={F}, nt_window={T},'
                                f' nfreq_intervals={nf}, variance_floor={ref.variance_floor:.3g}, fail={fail})')

    # Errors relative to the standard deviations, for z those of the noise model; for x, the largest
    # variance, since its frequency fit mixes the channels.
    check('Cov(z)', float((np.abs(cov_z - want_z) / np.sqrt(nhat[:, None] * nhat[None, :])).max()), tol)
    check('Cov(x)', float(np.abs(cov_x - want_x).max() / nhat.max()), tol)

    (At, Af) = (basis_matrix(T, T // h), basis_matrix(F, nf))
    if not failed:
        base = rng.normal(size=(F, At.shape[1])) @ At.T + Af @ rng.normal(size=(Af.shape[1], T))
        base = base - joint_detrend(base, m.astype(float), h, nf)[0]            # without the part that the good samples don't constrain
        check('a baseline in z', float(np.abs(run(base, zero[0])[0]).max() / np.abs(base).max()), 1.0e-9)
    scale = np.sqrt(np.abs(want_x.diagonal()).max())
    for (x, sigma) in ((xd, np.sqrt(N)), (xu, np.sqrt(1/3))):
        a = np.einsum('nft,fk->ntk', x, Af) * np.reshape(sigma, (-1, 1, 1))
        check('A_f^T x', float(np.abs(a).max() / max(scale, 1.0e-300)), 1.0e-9)


def check_same_as_cautious(rng, measure=None):
    """The two cautious references together, against ReferenceMaskFillingJointDetrender on the same chain of chunks.

    V is the same, and the scaled data are the factor a = sqrt(N_out/Nhat) times the mask filler's data z. The mask filler makes the same fit, but
    to the residual of an earlier fit. That makes no difference if all fits have the same splines ("Detrending twice" in
    notes/tex_sections/detrending_projection.tex).

    At least 70% of the samples are good. (With few channels and many masked samples, the first fit explains nearly all data, so V is tiny. Then
    the rounding of two fits in a row is much larger than exact_tolerance(). MEASURED: up to 8 times, in 2 of 3400 chunks with 50% good samples; at most
    0.01 times in 4500 chunks with 70%.)"""
    ref = random_reference(rng, COVARIANCE_MAX_SAMPLES)
    (F, h, U, P, nf) = g = (ref.nfreq, ref.nt_node, ref.nt_unpadded, ref.nt_padded - ref.nt_unpadded, ref.nfreq_intervals)
    var_weight = float(rng.uniform(0.01, 0.19))
    filler = ReferenceMaskFillingJointDetrender(F, U, P, h, nf, var_weight, 0.1, ref.variance_floor)
    estimator = ReferenceCautiousVarianceEstimator(F, U, P, h, nf, var_weight, 1.0)
    (p_filler, p_estimator, p_ref) = (r.initial_pstate() for r in (filler, estimator, ref))
    level = np.sqrt(random_variances(rng, F, 1))
    for k in range(3):
        d = level * (rng.normal(size=(F, U + P)) + rng.uniform(-10, 10, size=(F, 1)))
        good = rng.uniform(size=(F, U + P)) < rng.uniform(0.7, 1.0)
        fail = [bool(rng.uniform() < 0.1)] * 2
        u = rng.uniform(-1, 1, size=(F, h + U + P))
        (k1, k2) = ({}, {})
        r1 = filler.apply(d, good, p_filler, u, fail, keep=keep_into(k1))
        r2 = estimator.apply(d, good, p_estimator, fail=fail)
        r3 = ref.apply(d, good, p_ref, u, fail, keep=keep_into(k2), V=r2['V'])
        m = np.concatenate([p_ref['m'], good], axis=1)
        (p_filler, p_estimator, p_ref) = (r1['pstate'], r2['pstate'], r3['pstate'])

        x2 = np.where(m, per_sample(k2['w2']), 0.0)
        tol = exact_tolerance(*[joint_detrend(np.zeros(m.shape), x, h, nf)[1] for x in (m.astype(float), x2)])
        if tol is None:
            return                                       # the fits may have different splines, and from here on so may V
        err_V = float((np.abs(r2['V'] - r1['V']) / np.maximum(r1['V'], 1.0e-300)).max())
        (a, w2) = (per_sample(k2['scale']), per_sample(k2['w2']))
        sigma = np.sqrt(np.where(w2 > 0, k2['vbar'] / np.where(w2 > 0, w2, 1.0), 1.0))                  # the standard deviation, for a noise of variance Nhat
        err_z = float((np.abs(k2['scaled'] - a * k1['z']) / np.where(a > 0, a * sigma, 1.0)).max() / (1 + np.abs(d / sigma[:, h:]).max()))
        if measure is not None:
            measure.append((err_V, err_z, tol))
            continue
        where = f'chunk {k}, (nfreq, nt_node, nt_unpadded, nt_postpadding, nfreq_intervals) = {g}, {fail=}'
        assert err_V <= tol, f'the cautious references: V differs from that of the mask filler by a relative {err_V:.3g}, {where}'
        assert err_z <= tol, f'the cautious references: the filled data differ from those of the mask filler by {err_z:.3g}, {where}'


# ------------------------------------------------------------------------------------------------
#
# The kernels


def random_rates(rng):
    """Random rates (var_weight, w_clamp) of the estimator.

    Half of the time large, so that V and W change a lot from vbin to vbin (var_weight in
    [0.05, 0.19], w_clamp in [0.05, 1]); otherwise small, like production's (0.009 and 8e-5). At
    production's rates W is almost constant in time, and then the order of the two parts of the last fit, for
    example, makes no visible difference."""
    if rng.uniform() < 0.5:
        return (float(rng.uniform(0.05, 0.19)), float(np.exp(rng.uniform(np.log(0.05), 0))))
    return (float(np.exp(rng.uniform(np.log(5.0e-3), np.log(0.05)))), float(np.exp(rng.uniform(np.log(5.0e-5), np.log(0.01)))))


def filler_from_rates(geometry, var_weight, w_clamp, floor, seed, max_iterations=0):
    """(transform, plan): a MaskFillingJointDetrender with the given rates per vbin. It is built from the timescales that give these rates.

    assert_rates() checks this, after the transform was initialized with the plan."""
    dt = 1.0e-3
    t = MaskFillingJointDetrender(geometry_params(geometry, seed=seed), dt * (32.0 / var_weight)**1.5, 32 * dt / w_clamp, floor,
                                  settings=JointSplineFitSettings(max_iterations=max_iterations))
    return (t, geometry_plan(geometry, dt_sample=dt))


def assert_rates(t, var_weight, w_clamp):
    assert np.allclose([t.var_weight, t.w_clamp], [var_weight, w_clamp], rtol=1.0e-12)


# The largest difference of the output from that of a reference that runs on its own, relative to its 2-norm. MEASURED (3000 streams): at most 6e-4.
OWN_TOL = 3.0e-3


def check_kernels(rng, large=False, measure=None):
    """A random stream, with variances that span a factor of 1e3 to 1e5 within a beam, so that the floor binds in most draws.

    Special cases: a channel of zeros; one that is masked until the postpadding of the first chunk, so that it has good samples but no
    variance estimate; a beam of zeros, where nothing is to fit; and in beams without a mask, a sudden increase of the noise in every channel. (There, the
    weights of fit 2 are not a product of a function of time and one of the channel. So with a limit of one iteration, fit 2 fails, but not fit 1.)"""
    s = random_stream(rng, nfits=2, noise=True, large=large, sigma_range=10.0**rng.uniform(3, 5), max_offset=10.0)
    (B, F, C, U, P, h, nf) = s.geometry
    (var_weight, w_clamp) = random_rates(rng)
    floor = float(np.exp(rng.uniform(np.log(0.01), 0)))
    state = np.stack([random_state(rng, x) for x in s.sigma])
    state[:, 2] = np.minimum(state[:, 2], 1.0)
    if rng.uniform() < 0.25:
        s.data[:, int(rng.integers(0, F))] = 0.0
    if rng.uniform() < 0.25:
        c = int(rng.integers(0, C))
        (s.masks[0][:, c, :U], s.masks[0][:, c, U:]) = (False, True)
        state[:, :, c * (F//C):(c+1) * (F//C)] = 0.0
    for b in range(B):
        if rng.uniform() < 0.07:
            s.data[b] = 0.0
        if s.kinds[b] == 'all good':
            nt = s.data.shape[2]
            s.data[b] *= np.where(np.arange(nt) < rng.integers(0, nt, size=(F, 1)), 1.0, 30.0)

    # V, D and W are averages of numbers >= 0, and W <= 1. Every vbin adds a few roundings (test_bonsai_mask_filling_kernel.py).
    roundings = EPS32 * (1 + U // 32)
    relative = lambda got, want: float((np.abs(got - want) / np.maximum(want, 1.0e-300)).max())

    def compare(c, name, got, want):
        if name == 'V':
            c.require('V', relative(got, want), TOL_VD * roundings)
        elif name == 'W':
            c.require('W', float(np.abs(got - want).max()), TOL_W * roundings)
        elif name == 'state':
            c.require('state (V, D)', relative(got[:2], want[:2]), TOL_VD * roundings)
            c.require('state (W)', float(np.abs(got[2] - want[2]).max()), TOL_W * roundings)
        elif name == 'vbar':
            assert got == want, f'the median of V is {got!r}, not {want!r}, {c.where}'
        else:
            assert name == 'w2', name
            c.roundings('the weights of fit 2', got, want)

    (t, plan) = filler_from_rates(s.geometry, var_weight, w_clamp, floor, s.seed, s.max_iterations)
    make_reference = lambda joint_fit: ReferenceMaskFillingJointDetrender(F, U, P, h, nf, t.var_weight, t.w_clamp, floor, joint_fit)
    check_stream(rng, s, t, make_reference, compare, state=('pa_state', 'state', state), own_tolerance=OWN_TOL, measure=measure, plan=plan)
    assert_rates(t, var_weight, w_clamp)


# ------------------------------------------------------------------------------------------------
#
# The point of the class: the mask is invisible


def _sample_spectrum_min(x, Af):
    """The smallest eigenvalue of each sample's frequency Gram matrix with weights x (nfreq, nt).

    The matrix is scaled to unit diagonal. The result is 0 where a spline has no weight at all (it is
    dropped, and then its neighbors are not what they are without a mask)."""
    G = gram_matrices(x.T, Af)
    lam = np.linalg.eigvalsh(unit_diagonal(G))[:, 0]
    return np.where((np.einsum('tii->ti', G) > 0).all(axis=1), lam, 0.0)


# check_invisibility(): beams (realizations of the noise), how many of them are in one launch (64 is the limit), and
# the largest deviation, in standard deviations, of the statistics that should be 0. MEASURED (800 draws): their rms
# is 1.0, the largest 4.1, and 5.8 for the largest single boxcar of a draw.
INVISIBILITY_NBEAMS = 1024
INVISIBILITY_BATCH = 64
INVISIBILITY_NSIGMA = 6.0


def check_invisibility(rng, measure=None):
    """THE POINT OF THE CLASS: the variance of the output's boxcar averages is independent of the mask.

    A Monte Carlo on the GPU: the same random mask in every beam, against no mask, with independent noise
    of the same variances, and with V, W fixed (very long timescales). The second of two chunks is
    compared, so the mask of the lookback matters too.

    For boxcars of a few widths in time, tiling the chunk, at every channel: the mean over boxcars of the
    ratio (variance with the mask) / (variance without) is 1, within its error from splitting the beams
    into groups; the mean over the boxcars that contain a masked sample, too; and no single ratio is
    off by more than the error of a ratio of two estimates of a variance.

    LEFT OUT: samples whose frequency fit is close to dropping a mode. Fit 2 works on the residual of fit
    1, which is equivalent to fitting the data as long as fit 2 keeps every mode that fit 1 has
    removed. The two have different weights, so at a sample where a mode is near the cutoff of the
    factorization (here, one with a single valid mask channel out of four), fit 1 may keep it and fit 2 drop it. The
    variance at that sample is then wrong by up to a factor of 2."""
    import cupy as cp

    (B, B1) = (INVISIBILITY_NBEAMS, INVISIBILITY_BATCH)
    (rf, h) = (int(rng.choice([1, 16])), int(rng.choice([32, 64])))
    F = 64 if (rf == 16) else 16
    (C, U, T) = (F // rf, 128, 128 + h)
    geometry = (B1, F, C, U, h, h, 1)
    kind = str(rng.choice(('scattered', 'gap', 'runs')))
    seed = int(rng.integers(1, 2**63))
    var = np.exp(rng.uniform(0, np.log(30), size=F))               # above the floor: the mask is then exactly invisible
    state = np.stack([var, np.ones(F), rng.uniform(0.3, 1, size=F)]).astype(np.float32)

    def mask():
        if kind == 'runs':                                         # masked runs of 8 to 40 samples in each mask channel
            good = np.ones((C, T), dtype=bool)
            for c in range(C):
                for _ in range(int(rng.integers(1, 4))):
                    s = int(rng.integers(0, T))
                    good[c, s:s + int(rng.integers(8, 41))] = False
            return good
        return random_mask(rng, kind, C, T) if (kind == 'gap') else (rng.uniform(size=(C, T)) > 0.3)

    # The arrays of consecutive chunks share samples, so their masks must agree there.
    masks = [mask() for _ in range(2)]
    masks[1][:, :T-U] = masks[0][:, U:]
    if not all(m.any() for m in masks):
        return
    gen = cp.random.RandomState(int(rng.integers(0, 2**32)))

    def run_beams(goods, beam_ids, t0):
        """For B1 beams: the output of the second chunk; and per beam, whether a fit failed."""
        (t, plan) = filler_from_rates(geometry, 1.0e-9, 1.0e-9, 0.01, seed)
        ctx = make_context(t, plan, beam_ids, t0)
        assert_rates(t, 1.0e-9, 1.0e-9)
        tail = None
        for (k, good) in enumerate(goods):
            d = gen.standard_normal((B1, F, T), dtype=cp.float32) * cp.asarray(np.sqrt(var), dtype=cp.float32)[None, :, None]
            if tail is not None:
                d[:, :, :T-U] = tail                               # the previous chunk's postpadding
            tail = d[:, :, U:]
            with run_batch(ctx, d, pack_rfi_mask(np.broadcast_to(good, (B1, C, T))), ichunk=k) as b:
                if k == 0:
                    ctx[t.pa_state][...] = cp.asarray(state)
                t.launch(b.intensity, b.rfi_mask, ctx)
                failed = read_counters(t, ctx)['failed_counts'].any(axis=1)
        return (b.intensity[:, :, :U].astype(cp.float64), failed)

    def run(goods):
        """The same for all B beams."""
        t0 = 128 * int(rng.integers(1, 2**30))
        (d, failed) = zip(*[run_beams(goods, list(range(b, b + B1)), t0) for b in range(0, B, B1)])
        return (cp.concatenate(d), np.concatenate(failed))

    (x, failed_x) = run(masks)
    (y, failed_y) = run([np.ones((C, T), dtype=bool)] * 2)
    # (A failed fit is no exception to the claim: that beam is treated as fully masked.)

    fine = np.repeat(masks[1], rf, axis=0)[:, :U]
    Af = basis_matrix(F, 1)
    safe = np.minimum(_sample_spectrum_min(fine.astype(np.float64), Af), _sample_spectrum_min(fine / var[:, None], Af)) >= WELL_SPECTRUM_MIN
    ngroups = 128
    for width in (1, 8, 32):
        ok = np.broadcast_to(safe.reshape(U // width, width).all(axis=1), (F, U // width))
        touched = ok & ~fine.reshape(F, U // width, width).all(axis=2)
        if not ok.any():
            continue
        (vx, vy) = [cp.asnumpy((a.reshape(ngroups, B // ngroups, F, U // width, width).mean(axis=4)**2).mean(axis=1)) for a in (x, y)]
        # Per boxcar: ratio of variances over all beams; per group of beams: its mean over boxcars.
        ratio = vx.mean(axis=0) / vy.mean(axis=0) - 1
        z1 = float(np.abs(ratio[ok]).max() / np.sqrt(4 / B))
        rec = dict(kind=kind, width=width, max_single=z1, failed=float((failed_x | failed_y).mean()), safe=float(ok.mean()))
        for (name, sel) in (('all', ok), ('masked', touched)):
            if sel.sum() == 0:
                continue
            g = (vx[:, sel] / vx.mean(axis=0)[sel] - vy[:, sel] / vy.mean(axis=0)[sel]).mean(axis=1)     # its scatter gives the error
            err = float(np.sqrt(g.var(ddof=1) / ngroups))
            # Bias of a ratio of estimates: E[1/vy] = 1 + 2/B.
            rec[name] = float((ratio[sel].mean() - 2 / B) / err)
            assert (measure is not None) or (abs(rec[name]) <= INVISIBILITY_NSIGMA), \
                (f'MaskFillingJointDetrender: the mask is visible: boxcars of {width} samples ({name}): the variance ratio is off by {rec[name]:.1f} standard'
                 f' deviations ({err:.2g}), geometry={geometry}, mask {kind}')
        assert (measure is not None) or (z1 <= INVISIBILITY_NSIGMA + 1), \
            f'MaskFillingJointDetrender: the mask is visible: a boxcar of {width} samples has a variance ratio off by {z1:.1f} standard deviations, geometry={geometry}, mask {kind}'
        if measure is not None:
            measure.append(rec)


def test_mask_filling_joint_detrender(iteration=0, rng=None):
    """One random draw of every check (see the module docstring)."""
    rng = default_rng(rng)
    check_covariance(rng)
    check_same_as_cautious(rng)
    for _ in range(NUM_STREAMS):
        check_kernels(rng)
    if iteration % LARGE_EVERY == 0:
        check_kernels(rng, large=True)
        check_invisibility(rng)
