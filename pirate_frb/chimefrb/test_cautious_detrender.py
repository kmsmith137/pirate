"""Randomized unit tests for the cautious pipeline's detrender.

Dispatched from ``python -m pirate_frb test --cfrb``.

``test_reference_cautious_detrender()`` checks the numpy reference, ReferenceCautiousDetrender, against the theory:

  - check_covariance(): the exact covariance matrix of the scaled data, for a random mask;
  - check_chain(): a chain of blocks against a second computation, which has the whole history of the stream
    at hand instead of a state that is passed from block to block;
  - check_linearity(): what is linear in the data, and what depends on the unit of the data;
  - check_output_variance(): N_out in cases with a simple answer: a constant mask, and the spectral index.

``test_cautious_detrender_kernels()`` checks CautiousDetrender's CUDA kernels against the reference, stage by stage, on random
chains of blocks: see the comment above check_cautious_chain().

``test_cautious_detrender_properties()`` checks CautiousVarianceEstimator and CautiousDetrender together against
MaskFillingJointDetrender, the spectral index at CHIME's band, the yaml form, and the refusals.
"""

import numpy as np
import yaml

from ..pirate_pybind11 import DedispersionConfig
from ..utils import atomic_print
from . import CautiousDetrender, CautiousVarianceEstimator, Pipeline, PipelineContext
from .ReferenceCautiousDetrender import ReferenceCautiousDetrender
from .ReferenceJointDetrender import RCOND, basis_matrix, joint_detrend
from .ReferenceMaskFillingJointDetrender import per_sample
from .testutils import (ToyGlobalSource, default_rng as _default_rng, draw_within_budget, fill_masked_samples, make_context,
                        random_good_samples)
from .test_cautious_variance_estimator import estimator_from_rate
from .test_joint_detrender import (EPS, EPS32, LARGE_EVERY, WELL_SPECTRUM_MIN, DenseProjection, KernelWindow, LargeKernelWindow, float32_tolerance,
                                   kernel_tolerance, random_large_shape)
from .test_mask_filling_joint_detrender import (F32_ROUNDINGS, FILLING_NBLOCKS, filler_from_rates, random_filling_problem,
                                                random_filling_shape, random_rates, _sample_spectrum_min)
from .test_pipeline import _expect_raise
from .utils import CHIME_DT_SAMPLE, CHIME_FREQ_RANGE, pack_rfi_mask, transform_from_yaml_dict, unpack_rfi_mask, yaml_string


# ------------------------------------------------------------------------------------------------
#
# The numpy reference.


def _reference_shapes():
    """Every geometry of the reference's tests.

    A geometry is (nfreq, nt_node, nt_unpadded, nt_postpadding, nfreq_intervals). They are small, since
    they work with dense matrices over the samples of the window, but with one or two segments of 32
    samples in the lookback, and 0 to 2 node intervals of postpadding. There are more channels than
    frequency splines, 2*(nfreq_intervals+1): otherwise the final detrend would leave nothing."""
    return [(F, h, ku*h, kp*h, nf) for F in (6, 8, 12, 16) for h in (32, 64) for ku in (1, 2, 3) for kp in (0, 1, 2)
            for nf in (1, 2) if F >= 6*nf]


REFERENCE_SHAPES = _reference_shapes()
# The largest nfreq * nt_window in check_covariance(), and in the other checks. MEASURED: the test takes 1 to 1.5 s per iteration
# (8 BLAS threads, cf00).
COVARIANCE_MAX_SAMPLES = 1024
CHAIN_MAX_SAMPLES = 1920


def random_reference(rng, max_samples):
    """A ReferenceCautiousDetrender with random parameters.

    It has at most ``max_samples`` samples in its window. Its running averages move by 2 to 50% per
    segment, so that N_out changes a lot within a block. (In production it is 0.4%.)"""
    (F, h, U, P, nf) = draw_within_budget(rng, REFERENCE_SHAPES, lambda s: s[0] * (s[1] + s[2] + s[3]), max_samples)
    kappa = np.exp(rng.uniform(np.log(0.02), np.log(0.5)))
    dt = rng.uniform(0.5e-3, 2.0e-3)
    lo = rng.uniform(300, 600)
    return ReferenceCautiousDetrender(F, U, P, dt, h, nf, -32 * dt / np.log(1 - kappa), np.exp(rng.uniform(np.log(0.01), 0)),
                                      rng.uniform(-2, 2) if (rng.uniform() < 0.5) else 0.0, (lo, lo * rng.uniform(1.1, 3)))


def random_variances(rng, nfreq, nseg):
    """Random V (nfreq, nseg), one value per channel and segment.

    It is a level per channel, over a factor of 10 to 1e4 (so that some channels are below the floor in
    most draws), times a variation in time of up to a factor of 2."""
    level = np.exp(rng.uniform(0, rng.uniform(np.log(10), np.log(1.0e4)), size=(nfreq, 1)))
    return level * np.exp(rng.uniform(0, np.log(2), size=(nfreq, nseg)))


def _tolerance(lam, tol=1.0e-9):
    """The tolerance for a comparison of two float64 fits.

    It is computed from the spectrum ``lam`` of joint_detrend(): the pseudo-inverses amplify rounding by
    the inverse of the smallest eigenvalue that they keep. None if there is an eigenvalue so close
    to the cutoff that it is arbitrary whether a fit keeps it. MEASURED (1000 draws): the errors are
    at most 0.3 of this."""
    if ((lam > 1.0e-14) & (lam < 1.0e-9)).any():
        return None
    return max(tol, 10 * EPS / min(lam[lam > RCOND], default=1.0))


def fixed_detrender(y, nt_node, nfreq_intervals):
    """The final detrend on a window y (..., nfreq, nt), independently of the reference.

    Subtracts the orthogonal projection onto the time splines, in ALL channels, then the one onto the
    frequency splines, at all samples."""
    (F, T) = y.shape[-2:]
    (Qt, Qf) = (np.linalg.svd(basis_matrix(T, T // nt_node), full_matrices=False)[0],
                np.linalg.svd(basis_matrix(F, nfreq_intervals), full_matrices=False)[0])
    y = y - (y @ Qt) @ Qt.T
    return y - Qf @ (Qf.T @ y)


def check_covariance(rng, measure=None):
    """Checks the point of the class: the exact covariance matrix of the scaled data.

    The data are noise of variance V, with a random mask and a random state. The matrix is computed by
    applying the reference's steps to every unit vector.

      - Among samples of the block whose V is above the floor, it is diag(N_out), whatever the mask is.
      - In general it is A (N + M Delta P^T + P Delta M) A, with N = diag(V), A = diag(a) the factors, M the mask, Delta =
        diag(Nhat - V), and P the matrix of the masked fit (notes/detrending.tex, "A regularized noise model", Proposition R).
        So the variance is N_out (V/Nhat + 2 P_ii (1 - V/Nhat)) at an unmasked sample of the block, N_out V/Nhat at a masked one,
        and at most 2 N_out.
      - If the fit has failed, it is diag(a^2 V).
      - The covariance of the output is D C D^T, with C that of the scaled data, and D the matrix of fixed_detrender(), which
        does not depend on the mask, V or N_out."""
    ref = random_reference(rng, COVARIANCE_MAX_SAMPLES)
    (F, T, h, nf) = (ref.nfreq, ref.nt_window, ref.nt_node, ref.nfreq_intervals)
    n = F * T
    m = random_good_samples(rng, 1, F, T)[0] if (rng.uniform() < 0.4) else (rng.uniform(size=(F, T)) > rng.uniform(0, 0.5))
    V = random_variances(rng, F, T // 32)
    failed = (rng.uniform() < 0.1)
    (hs, r) = (h // 32, rng.uniform(0.2, 1, size=(3, F)))
    pstate = dict(scale=r[0, :, None] / V[:, :hs], fbar=r[1], hbar=r[2] / V[:, hs])      # of the size that they have in a chain

    (vbar, w, var2) = ref.noise_model(V)
    (N_out, scale, _, _) = ref.output_variance(m, V, vbar, w, pstate, failed)
    nhat = np.maximum(V, ref.filler.variance_floor * vbar)
    x = np.where(m, per_sample(1 / nhat), 0.0)
    tol = _tolerance(joint_detrend(np.zeros((F, T)), x, h, nf)[1])
    if tol is None:
        return

    # The response of the scaled data to each sample of the data, and to each random number (whose variance is 1/3).
    (e, zero) = (np.eye(n).reshape(n, F, T), np.zeros((F, T)))
    rd = per_sample(scale) * ref.fill(e, m, V, w, var2, zero, failed)
    ru = per_sample(scale) * ref.fill(zero, m, V, w, var2, e, failed)
    (v, a, nh) = (per_sample(x).ravel() for x in (V, scale, nhat))
    cov = lambda a, b: (a.reshape(n, -1).T * v) @ a.reshape(n, -1) + b.reshape(n, -1).T @ b.reshape(n, -1) / 3
    got = cov(rd, ru)

    proj = DenseProjection(x, h, nf)
    P = np.zeros((n, n))
    if not failed:
        P[np.ix_(proj.valid, proj.valid)] = (proj.Uk @ proj.Uk.T) * proj.sw[None, :] / proj.sw[:, None]
    cross = a[:, None] * P * (a * (nh - v) * m.ravel())[None, :]
    want = np.diag(a**2 * v) + cross + cross.T
    sigma = a * np.sqrt(nh)                        # the standard deviations, if the variance of the data were Nhat
    err = lambda got, want: float((np.abs(got - want) / (sigma[:, None] * sigma[None, :])).max())

    # In the block, relative to N_out: the variance of every sample, and the covariance of those above the floor.
    block = per_sample(np.arange(T // 32) >= hs)
    inblock = np.tile(block, F)
    nout = per_sample(N_out).ravel()
    (var, ratio) = (got.diagonal()[inblock] / nout, (v / nh)[inblock])
    want_var = ratio + 2 * np.diag(P)[inblock] * (1 - ratio)
    assert (var <= 2 * (1 + tol)).all(), f'cautious detrender: a variance above 2 N_out (nfreq={F}, nt_window={T}, {failed=})'
    above = (ratio == 1)
    corr = got[np.ix_(inblock, inblock)][np.ix_(above, above)] / np.sqrt(nout[above][:, None] * nout[above][None, :])
    fixed = lambda b: fixed_detrender(b.reshape(-1, F, T), h, nf)[:, :, block].reshape(len(b), -1)      # acts on the second axis
    cov_x = cov(ref.final_detrend(rd), ref.final_detrend(ru))
    checks = [('covariance', err(got, want)),
              ('covariance above the floor, against diag(N_out)', float(np.abs(corr - np.eye(len(corr))).max(initial=0.0))),
              ('variance', float(np.abs(var - want_var).max())),
              ('covariance of the output', float(np.abs(cov_x - fixed(fixed(want).T)).max() / want.diagonal().max()))]
    for (name, e) in checks:
        if measure is not None:
            measure.setdefault(name, []).append((e, tol))
        else:
            assert e <= tol, f'cautious detrender: {name}: error {e:.3g} > {tol:.3g} (nfreq={F}, nt_window={T}, {failed=})'


def random_reference_chain(rng, ref, nblocks):
    """A random stream for check_chain(), as a list of blocks.

    Each block is a dict: ``intensity``, ``good`` (per mask channel), ``V`` and ``failed``. The blocks
    are independent draws, so that a wrong lookback shows.

    Special channels: dead ones, always masked, in half of the draws; and one with V = 0, until some segment of the stream (in
    40% of the draws) or from then on (20%). In a quarter of the draws, no channel has an estimate in the first block. A block
    whose fit is to be treated as failed (15%) has a NaN or an infinity at an unmasked sample, if there is one."""
    (F, T, Us, Ts) = (ref.nfreq, ref.nt_padded, ref.nt_unpadded // 32, ref.nt_padded // 32)
    C = F // int(rng.choice([r for r in (1, 2, 4) if F % r == 0]))
    dead = (rng.uniform(size=C) < 0.2) & (rng.uniform() < 0.5)
    (special, change, kind) = (int(rng.integers(0, F)), int(rng.integers(0, nblocks * Us)), str(rng.choice(['late', 'lost', 'none'], p=[0.4, 0.2, 0.4])))
    first_all = Us if (rng.uniform() < 0.25) else 0
    level = random_variances(rng, F, 1)

    blocks = []
    for k in range(nblocks):
        s = k*Us + np.minimum(np.arange(Ts), Us - 1)           # the segment of the stream whose V is used
        V = level * np.exp(rng.uniform(0, np.log(2), size=(F, Ts)))
        if kind != 'none':
            V[special, (s < change) if (kind == 'late') else (s >= change)] = 0.0
        V[:, s < first_all] = 0.0
        V[:, Us:] = V[:, Us-1:Us]                              # held in the postpadding
        good = random_good_samples(rng, 1, C, T)[0] if (rng.uniform() < 0.4) else (rng.uniform(size=(C, T)) > rng.uniform(0, 0.5))
        good = good & ~dead[:, None]
        fine = np.repeat(good, F // C, axis=0)
        d = np.sqrt(level) * (rng.normal(size=(F, T)) + rng.uniform(-10, 10, size=(F, 1)))
        failed = bool(rng.uniform() < 0.15)
        if failed and fine.any():
            d[tuple(rng.choice(np.argwhere(fine)))] = rng.choice([np.nan, np.inf, -np.inf])
        blocks.append(dict(intensity=np.where(fine, d, fill_masked_samples(rng, d.astype(np.float32), fine)), good=good, V=V, failed=failed))
    return blocks


def check_chain(rng, measure=None):
    """Checks ReferenceCautiousDetrender.apply() on a random chain of blocks.

    It is checked against a second computation. The test keeps V, the factor a and the mask of the whole
    stream, indexed by absolute time, and builds every window from them. Checked in each block:

      - N_out is a product of two weighted sums over the history of the stream, with weights kappa (1-kappa)^age;
      - the scaled data are 0 where V = 0, and a = sqrt(N_out/Nhat) times the noise at masked samples. At unmasked samples,
        they are a times the data minus a fit, computed with an SVD of all splines. In the lookback, a is made with the Nhat
        of the block before;
      - in the overlap of two windows, samples that are masked in both are the same;
      - the output is fixed_detrender() of the scaled data: dead channels are part of the fit;
      - a failed block: only noise, a cleared mask, and no lookback for the next block."""
    ref = random_reference(rng, CHAIN_MAX_SAMPLES)
    (F, h, U, P, T, nf) = (ref.nfreq, ref.nt_node, ref.nt_unpadded, ref.nt_padded - ref.nt_unpadded, ref.nt_window, ref.nfreq_intervals)
    (hs, Us, floor) = (h // 32, U // 32, ref.filler.variance_floor)
    nblocks = 3
    blocks = random_reference_chain(rng, ref, nblocks)
    (seed, beam_id, t0) = (int(rng.integers(0, 2**63)), int(rng.integers(0, 2**32)), 128 * int(rng.integers(1, 2**30)))

    # The stream, from h samples before the first block: data d, mask m, V, the factor a, g and g/Nhat (gn). And the weights K of
    # the two averages: row = segment of N_out, column = segment of the history. (A block overwrites the postpadding of the one before.)
    (ntot, nseg) = (h + nblocks*U + P, hs + nblocks*Us + P // 32)
    (Vs, As, g, gn) = (np.zeros((F, nseg)) for _ in range(4))
    (ds, ms) = (np.zeros((F, ntot)), np.zeros((F, ntot), dtype=bool))
    age = np.arange(nseg)[:, None] - np.arange(nseg)[None, :]
    K = np.where(age >= 0, ref.kappa * (1 - ref.kappa)**np.maximum(age, 0), 0.0)

    pstate = ref.initial_pstate()
    prev = None
    for (k, b) in enumerate(blocks):
        (failed, tag) = (b['failed'], f'block {k} (nfreq={F}, nt_node={h}, nt_unpadded={U}, nt_postpadding={P}, nfreq_intervals={nf})')
        u = ref.uniform(seed, beam_id, t0 + k*U)
        out = ref.apply(b['intensity'], b['good'], b['V'], pstate, u, failed)
        pstate = out['pstate']

        def check(name, err, tol):
            if measure is not None:
                measure.setdefault(name, []).append((float(err), tol))
            else:
                assert err <= tol, f'cautious detrender: {name}: error {err:.3g} > {tol:.3g}, {tag}'

        # The new part of the stream, and N_out for all of it. The postpadding's g must not count.
        fine = np.repeat(b['good'], F // b['good'].shape[0], axis=0)
        ds[:, h + k*U:h + k*U + U + P] = np.where(fine, b['intensity'], 0.0)
        ms[:, h + k*U:h + k*U + U + P] = fine
        Vs[:, hs + k*Us:hs + k*Us + Us + P//32] = b['V']
        new = slice(hs + k*Us, hs + k*Us + Us)
        end = np.sort(b['V'][:, Us-1][b['V'][:, Us-1] > 0])
        vbar = end[(len(end) - 1) // 2] if len(end) else 0.0
        nhat_of = lambda V: np.where(V > 0, np.maximum(V, floor * vbar), vbar)
        g[:, new] = fine[:, :U].reshape(F, Us, 32).mean(axis=2) * (Vs[:, new] > 0) * (not failed)
        gn[:, new] = g[:, new] / np.where(g[:, new] > 0, nhat_of(Vs[:, new]), 1.0)
        Ns = (g @ K.T) * (gn @ K.T) * ref.spectral_factor[:, None]
        Ns[:, new.stop:] = Ns[:, new.stop-1:new.stop]

        padded = slice(hs + k*Us, hs + k*Us + Us + P//32)
        As[:, padded] = np.sqrt(Ns[:, padded] / np.maximum(nhat_of(Vs[:, padded]), 1.0e-300)) * (Vs[:, padded] > 0)
        diff = np.abs(out['N_out'] - Ns[:, padded])
        check('N_out', (diff / np.maximum(Ns.max(axis=1), 1.0e-300)[:, None]).max(), 1.0e-12)

        # The scaled data.
        win = slice(k*U, k*U + T)
        (V, a) = (per_sample(x[:, k*Us:k*Us + T//32]) for x in (Vs, As))
        (d, m) = (ds[:, win], ms[:, win] & (not failed) & (vbar > 0))
        (y, nh) = (out['scaled'], nhat_of(V))
        assert np.isfinite(y).all() and (y[V == 0] == 0).all(), f'cautious detrender: the scaled data where V = 0, {tag}'
        noise = a * np.sqrt(3 * V) * u
        ymax = max(np.abs(noise).max(), np.abs(y).max(), 1.0e-300)
        check('noise at masked samples', np.abs(y - noise)[~m].max(initial=0.0) / ymax, 1.0e-12)
        x = np.where(m, 1 / np.where(m, nh, 1.0), 0.0)
        tol = _tolerance(joint_detrend(np.zeros((F, T)), x, h, nf)[1])
        if m.any() and (tol is not None):
            n2 = np.sqrt(3 * (2*nh - V)) * u
            z = DenseProjection(x, h, nf).apply(d + n2) - n2
            sel = m & (a > 0)
            err = np.abs(y - a*z)[sel] / (a * np.sqrt(nh))[sel]            # in standard deviations, if the variance of the data were Nhat
            check('data minus the fit', err.max(initial=0.0) / (1 + np.abs(d[m] * np.sqrt(x[m])).max()), tol)
        if prev is not None:
            both = ~ms[:, k*U:k*U + h]
            assert np.allclose(y[:, :h][both], prev[:, U:U+h][both], rtol=1.0e-12, atol=0), \
                f'cautious detrender: a lookback sample is not what it was in the block before, {tag}'
        prev = y

        check('the final detrend', np.abs(out['x'] - fixed_detrender(y, h, nf)[:, h:]).max() / ymax, 1.0e-11)
        assert V.any() or (out['x'] == 0).all(), f'cautious detrender: the output is not 0 before the first estimates, {tag}'
        assert np.array_equal(out['good'], b['good'] & (not failed)), f'cautious detrender: the mask, {tag}'
        if failed:
            ms[:, h + k*U:h + k*U + U + P] = False


def check_linearity(rng):
    """Checks that the scaled data and the output are linear in the input.

    For a given mask and V, the scaled data and the output are linear in (intensity, random numbers),
    over a chain of two blocks, and N_out does not depend on them. If the intensity is given in
    another unit, N_out has the unit 1/intensity^2."""
    ref = random_reference(rng, CHAIN_MAX_SAMPLES)
    blocks = random_reference_chain(rng, ref, 2)
    shape = (2, ref.nfreq, ref.nt_padded)
    (d1, d2) = (np.sqrt(random_variances(rng, ref.nfreq, 1)) * rng.normal(size=shape) for _ in range(2))
    (u1, u2) = (rng.uniform(-1, 1, size=(2, ref.nfreq, ref.nt_window)) for _ in range(2))
    c = rng.uniform(-2, 2)
    unit = 2.0**int(rng.integers(-10, 11))         # a power of 2, so that the weights of the fit are the same bit for bit

    def run(d, u, unit=1.0):
        (pstate, ret) = (ref.initial_pstate(), [])
        for (k, b) in enumerate(blocks):
            ret.append(ref.apply(unit * d[k], b['good'], unit**2 * b['V'], pstate, u[k], b['failed']))
            pstate = ret[-1]['pstate']
        return ret

    for (r1, r2, r3, r4) in zip(run(d1, u1), run(d2, u2), run(d1 + c*d2, u1 + c*u2), run(d1, u1, unit)):
        assert np.array_equal(r1['N_out'], r2['N_out']), 'cautious detrender: N_out depends on the intensity'
        assert np.allclose(r4['N_out'] * unit**2, r1['N_out'], rtol=1.0e-9, atol=0), 'cautious detrender: the unit of N_out'
        for key in ('scaled', 'x'):
            atol = 1.0e-7 * max(np.abs(r[key]).max() for r in (r1, r2, r3))
            assert np.allclose(r1[key] + c * r2[key], r3[key], rtol=0, atol=atol), f'cautious detrender: {key} is not linear'
            assert np.allclose(r4[key] * unit, r1[key], rtol=0, atol=atol), f'cautious detrender: the unit of {key}'


def check_output_variance(rng):
    """N_out in cases with a simple answer, for CHIME's channels and time constant:

      - a constant fraction f is unmasked, and V is constant: N_out rises from 0 as f^2/V (1 - exp(-t/tau))^2, where tau =
        n_out_timescale. (f^2/Nhat for a channel below the floor.)
      - then everything is masked: N_out falls as exp(-2t/tau);
      - with a spectral index, N_out is multiplied by (nu/nu_mid)^(2 spectral_index), where nu is 799.99 MHz in channel 0 and
        400.01 MHz in channel 16383. In CHIME's data, the first channel has the HIGHEST frequency."""
    (F, tau) = (16384, rng.uniform(2.0, 20.0))
    nseg = int(rng.integers(3, 50))
    (alpha, floor) = (rng.uniform(-2, 2), 0.02)
    make = lambda alpha: ReferenceCautiousDetrender(F, 32*nseg, 0, CHIME_DT_SAMPLE, 32, 6, tau, floor, alpha, CHIME_FREQ_RANGE)
    ref = make(0.0)

    nbad = rng.integers(0, 33, size=F)                     # masked samples per segment, at random places
    m = np.argsort(np.argsort(rng.uniform(size=(F, 1, 32)), axis=2), axis=2) >= nbad[:, None, None]
    m = np.broadcast_to(m, (F, nseg + 1, 32)).reshape(F, -1)
    V = np.broadcast_to(random_variances(rng, F, 1), (F, nseg + 1))
    (vbar, w, _) = ref.noise_model(V)
    pstate = ref.initial_pstate()

    def check(name, got, want, rtol):
        assert np.allclose(got, want, rtol=rtol, atol=0), f'cautious detrender: {name} ({nseg=}, {tau=:.3g}, {alpha=:.3g})'

    t = 32 * CHIME_DT_SAMPLE * np.arange(1, nseg + 1)
    steady = (1 - nbad / 32.0)**2 / np.maximum(V[:, 0], floor * np.sort(V[:, 0])[(F-1) // 2])
    (N_out, a, fbar, hbar) = ref.output_variance(m, V, vbar, w, pstate)
    check('N_out for a constant mask', N_out, steady[:, None] * (1 - np.exp(-t / tau))**2, 1.0e-10)
    check('the factor', a[:, 1:]**2 * np.maximum(V[:, 1:], floor * vbar), N_out, 1.0e-10)

    (N_off, _, _, _) = ref.output_variance(np.zeros_like(m), V, vbar, w, dict(scale=a[:, -1:], fbar=fbar, hbar=hbar))
    check('N_out after everything is masked', N_off, N_out[:, -1:] * np.exp(-2 * t / tau), 1.0e-10)

    (N_alpha, _, _, _) = make(alpha).output_variance(m, V, vbar, w, pstate)
    F1 = int(rng.integers(0, F))
    for (f, nu) in ((0, 799.99), (16383, 400.01), (F1, 799.99 - F1 * 400 / 16384)):
        if nbad[f] < 32:
            check(f'the spectral index in channel {f}', N_alpha[f] / N_out[f], (nu / 565.685)**(2 * alpha), 1.0e-4)


def test_reference_cautious_detrender(iteration=0, rng=None):
    """One random draw of each check of ReferenceCautiousDetrender (see the docstring of this file)."""
    rng = _default_rng(rng)
    check_covariance(rng)
    check_chain(rng)
    check_linearity(rng)
    check_output_variance(rng)


# ------------------------------------------------------------------------------------------------
#
# The CUDA kernels against the reference.
#
# check_cautious_chain() runs a random_cautious_problem() through CautiousDetrender, with launch_for_test(), which returns
# what the stages hand to each other. Each stage of the reference gets the kernels' output of the stage before, so errors do
# not pile up. Checked in every beam of every block:
#
#   - the median of V: exactly. The weights of the first fit: to float32 rounding;
#   - N_out and the factor a = sqrt(N_out/Nhat), against a reference that has run since the first block. On the lookback, a is
#     exactly that of the launch before;
#   - the scaled data at good samples: a times (data - fit), within kernel_tolerance() of test_joint_detrender.py, in the norm
#     of the fit's weights. Only for well-constrained windows (KernelWindow);
#   - the scaled data at masked samples, or everywhere if the fit has failed: a times the simulated noise, to rounding. In the
#     overlap of two windows, samples that are masked in both are the same, bit for bit;
#   - the output: the final detrend of the scaled data by fixed_detrender(), in which dead channels are part of the fit. Within
#     float32_tolerance(), since this fit does not iterate;
#   - the RFI mask: cleared if the fit has failed, otherwise unchanged. V is unchanged. The counters.
#
# A fit fails because the test says so (force_fail), because a good sample is NaN or infinite, or because the solver does not
# converge (in some chains it may do one iteration only). The lookback that the reference works with is the test's own copy of
# the block before, never the kernels' pstate.


def cautious_from_kappa(geom, kappa, floor, spectral_index, freq_range, seed, maxiter=None):
    """A CautiousDetrender with a given averaging rate, and its reference.

    The running averages of the CautiousDetrender have the given rate per segment, and the
    ReferenceCautiousDetrender has the same parameters. geom = (nbeams, nfreq, nfreq_rfi,
    nt_unpadded, nt_postpadding, nt_node, nfreq_intervals)."""
    (B, F, C, U, P, h, nf) = geom
    (dt, tau) = (1.0e-3, -0.032 / np.log1p(-kappa))
    t = CautiousDetrender(B, F, C, U, P, dt, h, nf, tau, floor, spectral_index, freq_range, seed, maxiter=maxiter)
    assert np.isclose(t.kappa, kappa, rtol=1.0e-12)
    return (t, lambda joint_fit: ReferenceCautiousDetrender(F, U, P, dt, h, nf, tau, floor, spectral_index, freq_range, joint_fit))


def random_cautious_problem(rng, shape=None):
    """A random chain of blocks for check_cautious_chain().

    It is a random_filling_problem() of test_mask_filling_joint_detrender.py, which has NaN, infinity
    and 1e30 under the mask, with these additions:

    - ``V``, one array (nbeams, nfreq, nt_padded/32) per block: the true variances, times a random factor up to 2 per segment. In
      40% of the beams, one channel has V = 0 until some segment of the stream, and in 20% from then on. In a quarter of the
      draws, all V are 0 in the first block;
    - dead mask channels, in 40% of the draws;
    - ``kappa``, the rate of the running averages: 2 to 50% per segment in half of the draws, else 0.2 to 2% (production: 0.4%).
      ``averages``, their initial values, zero or random, shape (nbeams, 2, nfreq);
    - ``spectral_index`` (0 in half of the draws), ``freq_range``, and ``maxiter``, 1 in some draws;
    - ``force_fail``, bool (nblocks, nbeams), the fits to treat as failed; and ``bad``, the same shape, the beams that got a
      NaN or infinity at a good sample."""
    prob = random_filling_problem(rng, shape)
    (B, F, C, U, P, h, nf) = prob['geom']
    (rf, Us, Ts, n) = (F // C, U // 32, (U + P) // 32, len(prob['blocks']))

    level = prob['sigma']**2
    seg = np.minimum(np.arange(Ts), Us - 1) + Us * np.arange(n)[:, None]           # (nblocks, Ts): the segment of the stream
    V = level[:, None, :, None] * np.exp(rng.uniform(-0.35, 0.35, size=(B, n, F, Ts)))
    for b in range(B):
        (f, change, kind) = (int(rng.integers(0, F)), int(rng.integers(0, n * Us)), rng.uniform())
        V[b, :, f][(seg < change) if (kind < 0.4) else ((seg >= change) & (kind < 0.6))] = 0.0
    if rng.uniform() < 0.25:
        V[:, 0] = 0.0
    V[..., Us:] = V[..., Us-1:Us]
    prob['V'] = [V[:, k].astype(np.float32) for k in range(n)]

    dead = (rng.uniform(size=(B, C)) < 0.2) & (rng.uniform() < 0.4)
    bad = (rng.uniform(size=(n, B)) < 0.1)
    for (k, (intensity, good)) in enumerate(prob['blocks']):
        good[dead] = False
        for b in range(B):
            bad[k, b] = bad[k, b] and good[b].any()
            if bad[k, b]:
                (c, t) = np.argwhere(good[b])[int(rng.integers(0, good[b].sum()))]
                intensity[b, c*rf + int(rng.integers(0, rf)), t] = rng.choice([np.nan, np.inf, -np.inf])
    prob.update(bad=bad, force_fail=prob['fail'][:, :, 0], maxiter=1 if (rng.uniform() < 0.15) else None)

    prob['kappa'] = float(np.exp(rng.uniform(np.log(0.02), np.log(0.5)) if (rng.uniform() < 0.5) else rng.uniform(np.log(0.002), np.log(0.02))))
    prob['spectral_index'] = float(rng.uniform(-2, 2)) if (rng.uniform() < 0.5) else 0.0
    lo = float(rng.uniform(300, 600))
    prob['freq_range'] = (lo, lo * float(rng.uniform(1.1, 3)))
    prob['averages'] = (rng.uniform(size=(B, 2, F)) / np.stack([np.ones((B, F)), level], axis=1) * (rng.uniform() < 0.5)).astype(np.float32)
    return prob


# Relative error of N_out in float32 roundings, per segment since the start of the chain. MEASURED (680 draws): at most 0.6.
N_OUT_ROUNDINGS = 4.0


def check_cautious_chain(prob, window=KernelWindow, measure=None):
    """Run one random_cautious_problem() through CautiousDetrender, and check every stage.

    Every stage of every beam and block is checked against the reference (see the section comment).
    ``window``: KernelWindow, or LargeKernelWindow for a problem of one of LARGE_SHAPES. With
    ``measure`` (a list), append a record per (block, beam) instead of asserting the tolerances."""
    import cupy as cp

    (B, F, C, U, P, h, nf) = geom = prob['geom']
    (rf, Us, H, floor) = (F // C, U // 32, h // 32, prob['floor'])
    (t, make_ref) = cautious_from_kappa(geom, prob['kappa'], floor, prob['spectral_index'], prob['freq_range'], prob['seed'], prob['maxiter'])
    ref = make_ref(window.joint_fit)

    source = ToyGlobalSource(*geom[:5], {'V': ((B, F, (U + P) // 32), 'float32')})
    ctx = make_context(Pipeline([source, t]))
    ctx[t.pa_averages][...] = cp.asarray(prob['averages'])
    ctx.beam_ids = [prob['beam_id'] + b for b in range(B)]
    look = [dict(ref.initial_pstate(), fbar=a[0].astype(np.float64), hbar=a[1].astype(np.float64)) for a in prob['averages']]
    prev = [None] * B
    counts = lambda: [cp.asnumpy(c) for c in (t.flag_counts, t.iteration_counts, t.failed_counts, t.floored_counts)]
    ones = np.ones((F, h + U + P))

    for (k, (intensity, good)) in enumerate(prob['blocks']):
        (gx, gm, c0, force) = (cp.asarray(intensity), cp.asarray(pack_rfi_mask(good)), counts(), prob['force_fail'][k])
        source.values['V'] = prob['V'][k]
        ctx.t0 = prob['t0'] + k*U
        source.launch(gx, gm, ctx)
        out = t.launch_for_test(gx, gm, ctx, force_fail=(force if force.any() else None))
        (flags, iters, failed, floored) = [c1 - c for (c1, c) in zip(counts(), c0)]
        out = {key: cp.asnumpy(v).astype(np.float64) for (key, v) in out.items()}
        (x, mask, N_out) = (cp.asnumpy(gx).astype(np.float64), unpack_rfi_mask(cp.asnumpy(gm)), cp.asnumpy(ctx.get_global('N_out')))
        assert np.array_equal(cp.asnumpy(ctx.get_global('V')), prob['V'][k]), f'cautious detrender: V has changed, {geom}'
        assert (N_out[:, :, Us:] == N_out[:, :, Us-1:Us]).all(), f'cautious detrender: N_out in the postpadding, {geom}'

        for b in range(B):
            (bad, y, a, w2) = (prob['bad'][k, b], out['scaled'][b], out['scale'][b], out['w2'][b])
            fail = bool(force[b] or failed[b])
            where = (f"block {k}, beam {b} ({prob['kinds'][b]}, mask {prob['masks'][b]}), geom={geom}, kappa={prob['kappa']:.3g}, floor={floor:.3g},"
                     f" maxiter={prob['maxiter']}, force_fail={force[b]}, NaN or infinity: {bad}, failed={failed[b]}")
            rec = dict(k=k, beam=b, bad=bad, forced=force[b], failed=failed[b], fail=fail, flagged=flags[b])

            def compare(name, err, tol):
                rec[name] = err / tol
                if measure is None:
                    assert err <= tol, f'cautious detrender: {name}: error {err:.3g} > tolerance {tol:.3g}, {where}'

            # The noise model.
            (d, m, V) = ref.window(intensity[b], good[b], prob['V'][k][b], look[b])
            (vbar, w2r, var2) = ref.noise_model(V)
            assert out['vbar'][b] == vbar, f"cautious detrender: Vbar {out['vbar'][b]!r}, not the median {vbar!r}, {where}"
            assert np.allclose(w2, w2r, rtol=F32_ROUNDINGS*EPS32, atol=0), f'cautious detrender: the weights of the fit, {where}'
            end = V[:, H + Us - 1]
            nfloor = int(((end > 0) & (end < np.float32(floor) * np.float32(vbar))).sum())
            assert abs(int(floored[b]) - nfloor) <= 1, f'cautious detrender: floored_counts {floored[b]}, not {nfloor}, {where}'

            # NaN or infinity in the fit's data. (Before the first estimate of V, the fit has no data.)
            nonfinite = (vbar > 0) and not np.isfinite(d).all()
            assert (failed[b] <= flags[b]) and (failed[b] or not nonfinite), f'cautious detrender: the counters, {where}'

            # N_out and the factor. (Values of 1e-12 or less are compared only roughly, since squares of them underflow.)
            (Nr, ar, fbar, hbar) = ref.output_variance(m, V, vbar, w2r, look[b], fail)
            tol = N_OUT_ROUNDINGS * EPS32 * (1 + (k+1) * Us)
            compare('N_out', float((np.abs(N_out[b] - Nr) / np.maximum(Nr, 1.0e-30)).max()), tol)
            compare('the factor', float((np.abs(a - ar) / np.maximum(ar, 1.0e-12)).max()), tol)
            assert np.array_equal(a[:, :H], look[b]['scale']), f'cautious detrender: the factor on the lookback, {where}'

            # The scaled data.
            u = ref.uniform(prob['seed'], prob['beam_id'] + b, prob['t0'] + k*U)
            v = m & (not fail) & (vbar > 0)
            noise = per_sample(a * np.sqrt(3 * V)) * u
            assert np.isfinite(y).all() and (y[per_sample(V) == 0] == 0).all(), f'cautious detrender: the scaled data where V = 0, {where}'
            assert np.allclose(y[~v], noise[~v], rtol=F32_ROUNDINGS*EPS32, atol=0), f'cautious detrender: the simulated noise, {where}'
            if k > 0:
                both = ~m[:, :h]
                assert np.array_equal(y[:, :h][both], prev[b][:, U:U+h][both]), \
                    f'cautious detrender: a lookback sample is not what it was in the block before, {where}'
            rec['well'] = False
            if v.any() and not nonfinite:
                x2 = np.where(v, per_sample(w2), 0.0)
                win = window(d + np.where(v, np.sqrt(3 * per_sample(var2)) * u, 0.0), x2, h, nf)
                rec['well'] = win.well
                if win.well:
                    zr = ref.fill(d, m, V, w2, var2, u)
                    sel = v & (per_sample(a) > 0)
                    err = (y / np.where(sel, per_sample(a), 1.0) - zr)[sel]
                    compare('the fit', float(np.sqrt((x2[sel] * err**2).sum())), kernel_tolerance(win, bool(flags[b]), int(iters[b])))

            # The final detrend.
            rec['dead'] = not m.any(axis=1).all()
            if np.abs(y).max() == 0:
                assert (x[b] == 0).all(), f'cautious detrender: nonzero output from zeros, {where}'
            else:
                xr = fixed_detrender(y, h, nf)[:, h:]
                compare('the final detrend', float(np.sqrt(((x[b] - xr)**2).sum())), float32_tolerance(KernelWindow(y, ones, h, nf, joint=False)))

            assert np.array_equal(mask[b], good[b] & (not fail)), f'cautious detrender: the RFI mask, {where}'
            seg = slice(Us, Us + H)
            rec['floor on the lookback'] = bool(((a[:, seg] > 0) & (V[:, seg] < floor * vbar)).any())
            look[b] = dict(d=np.where(m, d, 0.0)[:, U:U+h], m=m[:, U:U+h] & (not fail), V=V[:, seg], scale=a[:, seg], fbar=fbar, hbar=hbar)
            prev[b] = y
            if measure is not None:
                measure.append(rec)


def test_cautious_detrender_kernels(iteration=0, rng=None):
    """One random chain of blocks through the kernels, against the reference.

    On one iteration in LARGE_EVERY, also one of LARGE_SHAPES."""
    rng = _default_rng(rng)
    check_cautious_chain(random_cautious_problem(rng))
    if (iteration % LARGE_EVERY) == 0:
        check_cautious_chain(random_cautious_problem(rng, random_large_shape(rng)), window=LargeKernelWindow)


# ------------------------------------------------------------------------------------------------
#
# Properties, the yaml form, and the time.


# The largest difference of the data after the fit in check_against_mask_filling(), in standard deviations (for a noise of variance
# Nhat), times the smallest eigenvalue of the sample's frequency Gram matrix (unit diagonal). MEASURED (4000 draws): at most 1.2e-4.
MASK_FILLING_TOL = 1.0e-3


def check_against_mask_filling(rng, measure=None):
    """Checks the two cautious transforms against MaskFillingJointDetrender.

    The two are CautiousVarianceEstimator and CautiousDetrender, on the same chain of blocks: V is the
    same, and the scaled data are the factor a = sqrt(N_out/Nhat) times MaskFillingJointDetrender's
    filled data z.

    Both make the same fit, but MaskFillingJointDetrender starts from the residual of an earlier fit. That makes no difference if
    the fits are exact, and all fit the same splines (notes/detrending.tex, "Mask filling", "Detrending twice"). So the
    comparison leaves out a beam after a fit that is flagged as not converged. It also leaves out a block with a time sample whose
    good channels barely constrain the frequency splines, where the solver may drop one."""
    import cupy as cp

    (rf, h, U, P, F, nf, B) = random_filling_shape(rng)
    (C, T) = (F // rf, U + P)
    geom = (B, F, C, U, P, h, nf)
    (var_weight, w_clamp) = random_rates(rng)
    (floor, seed) = (float(np.exp(rng.uniform(np.log(0.01), 0))), int(rng.integers(0, 2**63)))
    filler = filler_from_rates(geom, var_weight, w_clamp, floor, True, seed)
    estimator = estimator_from_rate(geom, var_weight, 1.0)
    (detrender, _) = cautious_from_kappa(geom, 0.1, floor, 0.0, CHIME_FREQ_RANGE, seed)
    (ctx1, ctx2) = (make_context(filler), make_context(Pipeline([estimator, detrender])))
    sigma = np.sqrt(random_variances(rng, B * F, 1)).reshape(B, F, 1)
    offset = rng.uniform(-10, 10, size=(B, F, 1))
    ok = np.ones(B, dtype=bool)
    look = np.zeros((B, F, h), dtype=bool)
    Af = basis_matrix(F, nf)

    for k in range(FILLING_NBLOCKS):
        good = rng.uniform(size=(B, C, T)) < rng.uniform(0.7, 1.0, size=(B, 1, 1))
        d = cp.asarray(sigma * (rng.normal(size=(B, F, T)) + offset), dtype=cp.float32)
        m = cp.asarray(pack_rfi_mask(good))
        for ctx in (ctx1, ctx2):
            (ctx.beam_ids, ctx.t0) = ([5 + b for b in range(B)], 128 * 1000 + k*U)
        r1 = filler.launch_for_test(d.copy(), m.copy(), ctx1)
        (x2, m2) = (d.copy(), m.copy())
        estimator.launch(x2, m2, ctx2)
        r2 = detrender.launch_for_test(x2, m2, ctx2)

        flags = [cp.asnumpy(c).reshape(B, -1).any(axis=1) for c in (filler.flag_counts, estimator.flag_counts, detrender.flag_counts)]
        ok &= ~np.any(flags, axis=0)
        window = np.concatenate([look, np.repeat(good, rf, axis=1)], axis=2)
        look = window[:, :, U:U+h]
        weights = per_sample(cp.asnumpy(r2['w2']).astype(np.float64))
        spectrum = lambda x: np.stack([_sample_spectrum_min(xb, Af) for xb in x])          # (nbeams, nt_window)
        lam = np.minimum(spectrum(window.astype(np.float64)), spectrum(window * weights))   # the masks' weights, and the fit's
        use = ok & (lam.min(axis=1) >= WELL_SPECTRUM_MIN)
        (V1, V2) = (cp.asnumpy(ctx.get_global('V')).astype(np.float64)[use] for ctx in (ctx1, ctx2))
        (z, y, a, w2) = (cp.asnumpy(q).astype(np.float64)[use] for q in (r1['z'], r2['scaled'], r2['scale'], r2['w2']))
        if not use.any():
            continue
        vbar = cp.asnumpy(r2['vbar']).astype(np.float64)[use]
        a = per_sample(a)
        err_V = float(np.abs(V2 / V1 - 1).max())
        err_z = np.abs(y / np.where(a > 0, a, 1.0) - np.where(a > 0, z, 0.0)) * np.sqrt(per_sample(w2) / vbar[:, None, None])
        err_z = float((err_z * lam[use][:, None, :]).max())
        assert np.array_equal(cp.asnumpy(m2)[use], pack_rfi_mask(good)[use]) and (a[:, :, h:] > 0).all()
        if measure is not None:
            measure.append((err_V, err_z, geom))
        else:
            assert err_V <= 1.0e-4, f'cautious transforms: V differs from MaskFillingJointDetrender by a relative {err_V:.3g}, {geom}'
            assert err_z <= MASK_FILLING_TOL, f'cautious transforms: the filled data differ from MaskFillingJointDetrender by {err_z:.3g} sigma, {geom}'


def _config(nfreq, edges=(400.0, 800.0)):
    """A dedispersion config with nothing but the band: one or more zones of equal numbers of channels."""
    config = DedispersionConfig()
    nzones = len(edges) - 1
    (config.zone_nfreq, config.zone_freq_edges) = ([nfreq // nzones] * nzones, list(edges))
    return config


def _check_spectral_index(rng):
    """Checks the spectral index of N_out at CHIME's band, from yaml.

    N_out with a spectral index, divided by N_out without one, is (nu/nu_mid)^(2 spectral_index), with
    nu = 799.99 MHz in channel 0 and 400.01 MHz in channel 16383. In CHIME's data, the first channel
    has the HIGHEST frequency."""
    import cupy as cp

    g = (1, 16384, 1024, 128, 32)
    alpha = float(rng.uniform(-2, 2))
    good = cp.asarray(pack_rfi_mask(rng.uniform(size=(1, 1024, 160)) < 0.8))
    d = cp.asarray(rng.normal(size=(1, 16384, 160)), dtype=cp.float32)
    N_out = []
    for spectral_index in (alpha, 0.0):
        t = transform_from_yaml_dict({'class_name': 'CautiousDetrender', 'nt_node': 32, 'nfreq_intervals': 6, 'n_out_timescale': 8.0,
                                      'mask_fill_variance_floor': 0.02, 'spectral_index': spectral_index},
                                     *g, dt_sample=CHIME_DT_SAMPLE, seed=0, dedispersion_config=_config(16384))
        source = ToyGlobalSource(*g, {'V': ((1, 16384, 5), 'float32')})
        source.values['V'] = np.float32(1.0)
        ctx = make_context(Pipeline([source, t]))
        (ctx.beam_ids, ctx.t0) = ([0], 0)
        for s in (source, t):
            s.launch(d.copy(), good.copy(), ctx)
        N_out.append(cp.asnumpy(ctx.get_global('N_out'))[0].astype(np.float64))
    ratio = N_out[0] / N_out[1]
    for (f, nu) in ((0, 799.99), (16383, 400.01)):
        assert np.allclose(ratio[f], (nu / 565.685)**(2 * alpha), rtol=1.0e-4, atol=0), f'cautious detrender: spectral index {alpha:.3g} in channel {f}'


def _check_yaml(rng):
    """The yaml form: a round trip through text, and what the reader refuses.

    The reader supplies dt_sample, the seed and the band. The reader refuses the dict without one of the
    three, with a missing key, and with a config that has several frequency zones or another number
    of channels. A chain without a transform that creates V is refused."""
    g = (int(rng.integers(1, 3)), 64, int(rng.choice([4, 64])), 128, 32)
    (lo, seed) = (float(rng.uniform(300, 600)), int(rng.integers(0, 1 << 62)))
    d = {'class_name': 'CautiousDetrender', 'nt_node': 32, 'nfreq_intervals': int(rng.integers(1, 4)),
         'n_out_timescale': float(rng.uniform(1.0, 20.0)), 'mask_fill_variance_floor': float(rng.uniform(0.001, 1.0)),
         'spectral_index': float(rng.uniform(-2.0, 2.0))}
    assert yaml.safe_load(yaml_string(d)) == d

    context = dict(dt_sample=float(rng.uniform(0.5e-3, 1.5e-3)), seed=seed, dedispersion_config=_config(64, (lo, 2 * lo)))
    t = transform_from_yaml_dict(d, *g, **context)
    assert isinstance(t, CautiousDetrender) and (t.to_yaml_dict() == d)
    assert (t.dt_sample, t.seed, t.freq_range, t.prelude_timescale) == (context['dt_sample'], seed, (lo, 2 * lo), 0.0)

    for (key, match) in (('dt_sample', 'dt_sample='), ('seed', "root key 'seed'"), ('dedispersion_config', 'dedispersion_config=')):
        _expect_raise(ValueError, transform_from_yaml_dict, d, *g, **{q: v for (q, v) in context.items() if q != key}, match=match)
    for config in (_config(64, (lo, 1.5 * lo, 2 * lo)), _config(128)):
        _expect_raise(ValueError, transform_from_yaml_dict, d, *g, **dict(context, dedispersion_config=config), match='single frequency zone')
    k = str(rng.choice([k for k in d if k != 'class_name']))
    _expect_raise(ValueError, transform_from_yaml_dict, {q: v for (q, v) in d.items() if q != k}, *g, **context, match=k)

    _expect_raise(RuntimeError, PipelineContext, t, match="global 'V'")
    estimator = estimator_from_rate(g + (32, 1), 0.1, 1.0)
    chain = Pipeline([estimator, transform_from_yaml_dict(d, *g, **context)])
    assert (chain.seed == seed) and PipelineContext(chain).has_global('N_out')


def _check_refusals():
    """The constructor's and launch()'s refusals, on fixed small cases."""
    import cupy as cp

    g = (2, 64, 64, 128, 32)
    ok = dict(dt_sample=CHIME_DT_SAMPLE, nt_node=32, nfreq_intervals=1, n_out_timescale=8.0, mask_fill_variance_floor=0.02,
              spectral_index=0.0, freq_range=CHIME_FREQ_RANGE, seed=0)
    make = lambda g=g, **kw: (lambda: CautiousDetrender(*g, **{**ok, **kw}))
    make(mask_fill_variance_floor=1.0)()
    nan = float('nan')
    for (k, bad) in (('dt_sample', 0.0), ('dt_sample', nan), ('n_out_timescale', 0.0), ('n_out_timescale', float('inf')), ('mask_fill_variance_floor', 0.0),
                     ('mask_fill_variance_floor', 1.01), ('mask_fill_variance_floor', nan), ('spectral_index', nan), ('freq_range', (800.0, 400.0)),
                     ('freq_range', (0.0, 400.0))):
        _expect_raise(RuntimeError, make(**{k: bad}), match=k)
    _expect_raise(RuntimeError, make((2, 64, 64, 96, 32)), match='multiple of 128')
    _expect_raise(RuntimeError, make((2, 64, 32, 128, 32)), match='16 or 1')
    for (k, bad) in (('nt_node', 48), ('nt_node', 64), ('nfreq_intervals', 0), ('freq_range', (400.0,)), ('seed', -1), ('maxiter', 0)):
        _expect_raise(ValueError, make(**{k: bad}), match=k)

    t = make()()
    source = ToyGlobalSource(*g, {'V': ((2, 64, 5), 'float32')})
    source.values['V'] = np.float32(1.0)
    chain = Pipeline([source, t])
    ctx = make_context(chain)
    (x, m) = (cp.zeros((2, 64, 160), dtype=cp.float32), cp.zeros((2, 64, 5), dtype=cp.uint32))

    def launch(beam_ids, t0):
        def f():
            (ctx.beam_ids, ctx.t0) = (beam_ids, t0)
            chain.launch(x, m, ctx)
        return f

    launch([0, 1], 0)()
    _expect_raise(RuntimeError, launch([], 0), match='expected known')
    _expect_raise(RuntimeError, launch([0, 1], -1), match='expected known')
    _expect_raise(RuntimeError, launch([0, 1], 64), match='multiple of 128')
    _expect_raise(RuntimeError, launch([0, 2], 0), match='consecutive')


def test_cautious_detrender_properties(iteration=0, rng=None):
    """Properties of the two transforms of the cautious pipeline.

    The tests: the two transforms against MaskFillingJointDetrender, the spectral index at CHIME's band,
    and the yaml form. On iteration 0 also the refusals."""
    rng = _default_rng(rng)
    check_against_mask_filling(rng)
    _check_spectral_index(rng)
    _check_yaml(rng)
    if iteration == 0:
        _check_refusals()


def time_selected():
    """The time of CautiousVarianceEstimator and CautiousDetrender per stage, for CHIME's geometry.

    Called via 'python -m pirate_frb time
    --cfrb'. The input is like that of MaskFillingJointDetrender.time_selected(), which the sum is to be compared with: noise,
    10% of the mask channels dead, and 90% of the rest valid."""
    import cupy as cp

    (F, C, U, P, niter, nwarmup) = (16384, 1024, 4096, 1024, 20, 4)
    g = (1, F, C, U, P)
    ts = [CautiousVarianceEstimator(*g, CHIME_DT_SAMPLE, 512, 6, 200.0, 1.0044, 60.0),
          CautiousDetrender(*g, CHIME_DT_SAMPLE, 512, 6, 8.0, 0.02, 0.0, CHIME_FREQ_RANGE, 137)]
    ctx = PipelineContext(Pipeline(ts))
    ctx.allocate()
    ctx.beam_ids = [0]
    rng = np.random.default_rng(137)
    d = cp.asarray(rng.normal(size=(1, F, U + P)) * 10**(0.5 * rng.uniform(size=(1, F, 1))), dtype=cp.float32)
    good = np.repeat(rng.uniform(size=(1, C, (U + P) // 16)) < 0.9, 16, axis=2) & (rng.uniform(size=(1, C, 1)) > 0.1)
    good = cp.asarray(pack_rfi_mask(good))
    stream = cp.cuda.get_current_stream()

    times = [[], []]
    for i in range(niter):
        (x, m) = (d.copy(), good.copy())
        ctx.t0 = i * U
        for (t, dt) in zip(ts, times):
            dt.append(t.launch_timed(x, m, ctx, stream.ptr))
    lines = [f'\nCautiousVarianceEstimator and CautiousDetrender: (nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals)'
             f' = ({F}, {C}, {U}, {P}, 512, 6), 1 beam']
    total = 0.0
    for (t, dt) in zip(ts, times):
        ms = np.median(dt[nwarmup:], axis=0)
        total += ms.sum()
        lines.append(f'    {type(t).__name__}: {ms.sum():.2f} ms per launch, {int(t.iteration_counts[0]) / niter:.1f} iterations. Stages: '
                     + ', '.join(f'{name} {x:.2f}' for (name, x) in zip(t.stage_names(), ms)))
    atomic_print('\n'.join(lines + [f'    sum: {total:.2f} ms']))
