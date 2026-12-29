"""Randomized unit tests for the cautious pipeline's detrender.

Dispatched from ``python -m pirate_frb test --cfrb``.

``test_reference_cautious_detrender()`` checks the numpy reference, ReferenceCautiousDetrender, against the theory:

  - check_covariance(): the exact covariance matrix of the scaled data, for a random mask;
  - check_chain(): a chain of blocks against a second computation, which has the whole history of the stream
    at hand instead of a state that is passed from block to block;
  - check_linearity(): what is linear in the data, and what depends on the unit of the data;
  - check_output_variance(): N_out in cases with a simple answer: a constant mask, and the spectral index.
"""

import numpy as np

from .ReferenceCautiousDetrender import ReferenceCautiousDetrender
from .ReferenceJointDetrender import RCOND, basis_matrix, joint_detrend
from .ReferenceMaskFillingJointDetrender import per_sample
from .testutils import default_rng as _default_rng, draw_within_budget, fill_masked_samples, random_good_samples
from .test_joint_detrender import EPS, DenseProjection
from .utils import CHIME_DT_SAMPLE, CHIME_FREQ_RANGE


# ------------------------------------------------------------------------------------------------
#
# The numpy reference.


def _reference_shapes():
    """Every (nfreq, nt_node, nt_unpadded, nt_postpadding, nfreq_intervals) of the reference's tests: small, since they
    work with dense matrices over the samples of the window, but with one or two segments of 32 samples in the lookback,
    and 0 to 2 node intervals of postpadding. There are more channels than frequency splines, 2*(nfreq_intervals+1):
    otherwise the final detrend would leave nothing."""
    return [(F, h, ku*h, kp*h, nf) for F in (6, 8, 12, 16) for h in (32, 64) for ku in (1, 2, 3) for kp in (0, 1, 2)
            for nf in (1, 2) if F >= 6*nf]


REFERENCE_SHAPES = _reference_shapes()
# The largest nfreq * nt_window in check_covariance(), and in the other checks. MEASURED: the test takes 1 to 1.5 s per iteration
# (8 BLAS threads, cf00).
COVARIANCE_MAX_SAMPLES = 1024
CHAIN_MAX_SAMPLES = 1920


def random_reference(rng, max_samples):
    """A ReferenceCautiousDetrender with random parameters, and at most ``max_samples`` samples in its window. Its running
    averages move by 2 to 50% per segment, so that N_out changes a lot within a block. (In production it is 0.4%.)"""
    (F, h, U, P, nf) = draw_within_budget(rng, REFERENCE_SHAPES, lambda s: s[0] * (s[1] + s[2] + s[3]), max_samples)
    kappa = np.exp(rng.uniform(np.log(0.02), np.log(0.5)))
    dt = rng.uniform(0.5e-3, 2.0e-3)
    lo = rng.uniform(300, 600)
    return ReferenceCautiousDetrender(F, U, P, dt, h, nf, -32 * dt / np.log(1 - kappa), np.exp(rng.uniform(np.log(0.01), 0)),
                                      rng.uniform(-2, 2) if (rng.uniform() < 0.5) else 0.0, (lo, lo * rng.uniform(1.1, 3)))


def random_variances(rng, nfreq, nseg):
    """Random V (nfreq, nseg), one value per channel and segment: a level per channel, over a factor of 10 to 1e4 (so that
    some channels are below the floor in most draws), times a variation in time of up to a factor of 2."""
    level = np.exp(rng.uniform(0, rng.uniform(np.log(10), np.log(1.0e4)), size=(nfreq, 1)))
    return level * np.exp(rng.uniform(0, np.log(2), size=(nfreq, nseg)))


def _tolerance(lam, tol=1.0e-9):
    """The tolerance for a comparison of two float64 fits, from the spectrum ``lam`` of joint_detrend(): the pseudo-inverses
    amplify rounding by the inverse of the smallest eigenvalue that they keep. None if there is an eigenvalue so close to
    the cutoff that it is arbitrary whether a fit keeps it. MEASURED (1000 draws): the errors are at most 0.3 of this."""
    if ((lam > 1.0e-14) & (lam < 1.0e-9)).any():
        return None
    return max(tol, 10 * EPS / min(lam[lam > RCOND], default=1.0))


def fixed_detrender(y, nt_node, nfreq_intervals):
    """The final detrend on a window y (..., nfreq, nt), computed independently of the reference: subtracts the orthogonal
    projection onto the time splines, in ALL channels, then the one onto the frequency splines, at all samples."""
    (F, T) = y.shape[-2:]
    (Qt, Qf) = (np.linalg.svd(basis_matrix(T, T // nt_node), full_matrices=False)[0],
                np.linalg.svd(basis_matrix(F, nfreq_intervals), full_matrices=False)[0])
    y = y - (y @ Qt) @ Qt.T
    return y - Qf @ (Qf.T @ y)


def check_covariance(rng, measure=None):
    """The point of the class: the exact covariance matrix of the scaled data, for data = noise of variance V, a random mask
    and a random state. It is computed by applying the reference's steps to every unit vector.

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
    """A random stream for check_chain(), a list with a dict per block: ``intensity``, ``good`` (per mask channel), ``V``
    and ``failed``. The blocks are independent draws, so that a wrong lookback shows.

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
    """A random chain of blocks through ReferenceCautiousDetrender.apply(), against a second computation. The test keeps V,
    the factor a and the mask of the whole stream, indexed by absolute time, and builds every window from them. Checked in each block:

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
    """For a given mask and V, the scaled data and the output are linear in (intensity, random numbers), over a chain of
    two blocks, and N_out does not depend on them. If the intensity is given in another unit, N_out has the unit
    1/intensity^2."""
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
