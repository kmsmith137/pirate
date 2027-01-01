"""Randomized unit tests for CautiousDetrender and its numpy reference.

Dispatched from ``python -m pirate_frb test --cfrb``.

The numpy reference, ReferenceCautiousDetrender, is checked against the theory, in float64:

  - check_covariance(): the exact covariance matrix of the scaled data and of the output, for a random mask;
  - check_chain(): a chain of chunks against a second computation, which has the whole history of the stream
    at hand instead of a state that is passed from chunk to chunk;
  - check_linearity(): what is linear in the data, and what depends on the unit of the data;
  - check_output_variance(): N_out in cases with a simple answer: a constant mask, and the spectral index;
  - check_same_as_mask_filler(): CautiousVarianceEstimator and CautiousDetrender together do the same mask fill as
    MaskFillingJointDetrender.

check_kernels() compares the CUDA kernels with the reference, step by step, on a random stream (check_stream() in joint_fit_testutils.py).

The yaml form and the arguments are tested in test_joint_fit_transform.py.
"""

import numpy as np

from . import CautiousDetrender, JointSplineFitSettings
from .joint_fit_testutils import (EPS32, LARGE_EVERY, NUM_STREAMS, STREAM_NCHUNKS, DenseProjection, check_stream, exact_tolerance, geometry_params, geometry_plan,
                                  random_stream)
from .ReferenceCautiousDetrender import ReferenceCautiousDetrender, noise_model
from ..chimefrb.ReferenceCautiousVarianceEstimator import ReferenceCautiousVarianceEstimator
from .ReferenceJointSplineFit import basis_matrix, joint_detrend, per_sample
from ..chimefrb.ReferenceMaskFillingJointDetrender import ReferenceMaskFillingJointDetrender
from .testutils import default_rng, draw_within_budget, fill_masked_samples, random_good_samples
from .utils import CHIME_DT_SAMPLE, CHIME_FREQ_RANGE


# ------------------------------------------------------------------------------------------------
#
# The numpy reference


# Every geometry of the reference's tests: (nfreq, nt_node, nt_unpadded, nt_postpadding, nfreq_intervals). They are small, since
# the tests work with dense matrices over the samples of the window, but with one or two vbins (32 samples each) in the lookback, and
# 0 to 2 node intervals of postpadding. There are more channels than frequency splines, 2*(nfreq_intervals+1): otherwise the
# final detrend would leave nothing.
REFERENCE_SHAPES = [(F, h, ku*h, kp*h, nf) for F in (6, 8, 12, 16) for h in (32, 64) for ku in (1, 2, 3) for kp in (0, 1, 2)
                    for nf in (1, 2) if F >= 6*nf]

# The largest nfreq * nt_window in check_covariance(), and in the other tests.
COVARIANCE_MAX_SAMPLES = 1024
CHAIN_MAX_SAMPLES = 1920


def random_reference(rng, max_samples):
    """A ReferenceCautiousDetrender with random parameters.

    It has at most ``max_samples`` samples in its window. Its running averages move by 2 to 50% per
    vbin, so that N_out changes a lot within a chunk. (In production it is 0.4%.)"""
    (F, h, U, P, nf) = draw_within_budget(rng, REFERENCE_SHAPES, lambda s: s[0] * (s[1] + s[2] + s[3]), max_samples)
    kappa = np.exp(rng.uniform(np.log(0.02), np.log(0.5)))
    dt = rng.uniform(0.5e-3, 2.0e-3)
    lo = rng.uniform(300, 600)
    return ReferenceCautiousDetrender(F, U, P, dt, h, nf, -32 * dt / np.log(1 - kappa), np.exp(rng.uniform(np.log(0.01), 0)),
                                      rng.uniform(-2, 2) if (rng.uniform() < 0.5) else 0.0, (lo, lo * rng.uniform(1.1, 3)))


def random_variances(rng, nfreq, nvbin):
    """Random V (nfreq, nvbin), one value per channel and vbin.

    It is a level per channel, over a factor of 10 to 1e4 (so that some channels are below the floor in
    most draws), times a variation in time of up to a factor of 2."""
    level = np.exp(rng.uniform(0, rng.uniform(np.log(10), np.log(1.0e4)), size=(nfreq, 1)))
    return level * np.exp(rng.uniform(0, np.log(2), size=(nfreq, nvbin)))


def fixed_detrender(y, nt_node, nfreq_intervals):
    """The final detrend on a window y (..., nfreq, nt), independently of the reference.

    Subtracts the orthogonal projection onto the time splines, in ALL channels, then the one onto the
    frequency splines, at all samples."""
    (F, T) = y.shape[-2:]
    (Qt, Qf) = (np.linalg.svd(basis_matrix(T, T // nt_node), full_matrices=False)[0],
                np.linalg.svd(basis_matrix(F, nfreq_intervals), full_matrices=False)[0])
    y = y - (y @ Qt) @ Qt.T
    return y - Qf @ (Qf.T @ y)


def _keep_into(kept):
    """A function ``keep`` for the reference, which puts its intermediate results into the dict ``kept``."""
    return lambda w, name, x: kept.setdefault(name, x)


def check_covariance(rng, measure=None):
    """The point of the class: the exact covariance matrix of the scaled data.

    The data are noise of variance V, with a random mask and a random state. The matrix is computed by
    applying the reference to every unit vector.

      - Among samples of the chunk and its postpadding whose V is above the floor, it is diag(N_out), whatever the mask is.
      - In general it is A (N + M Delta P^T + P Delta M) A, with N = diag(V), A = diag(a) the factors, M the mask, Delta =
        diag(Nhat - V), and P the matrix of the masked fit (notes/tex_sections/detrending_projection.tex, Proposition R).
        So the variance is N_out (V/Nhat + 2 P_ii (1 - V/Nhat)) at an unmasked sample of the chunk or its postpadding,
        N_out V/Nhat at a masked one, and at most 2 N_out.
      - If the fit has failed, it is diag(a^2 V).
      - The covariance of the output is D C D^T, with C that of the scaled data, and D the matrix of fixed_detrender(), which
        does not depend on the mask, V or N_out."""
    ref = random_reference(rng, COVARIANCE_MAX_SAMPLES)
    (F, T, h, nf, hs) = (ref.nfreq, ref.nt_window, ref.nt_node, ref.nfreq_intervals, ref.nvbin_look)
    n = F * T
    m = random_good_samples(rng, 1, F, T)[0] if (rng.uniform() < 0.4) else (rng.uniform(size=(F, T)) > rng.uniform(0, 0.5))
    V = random_variances(rng, F, T // 32)
    failed = (rng.uniform() < 0.1)
    r = rng.uniform(0.2, 1, size=(3, F))                                                    # a state of the size that it has in a chain
    state = dict(m=m[:, :h], V=V[:, :hs], scale=r[0, :, None] / V[:, :hs], averages=np.stack([r[1], r[2] / V[:, hs]]))

    V_end = np.sort(V[:, hs + ref.nvbin_unpadded - 1])
    vbar = V_end[(F - 1) // 2]
    nhat = np.maximum(V, ref.variance_floor * vbar)
    x = np.where(m, per_sample(1 / nhat), 0.0)
    tol = exact_tolerance(joint_detrend(np.zeros((F, T)), x, h, nf)[1])
    if tol is None:
        return

    # The response of the scaled data and of the output to each sample of the data, and to each random number (whose variance is 1/3).
    def run(d, u):
        kept = {}
        out = ref.apply(d[:, :, h:], m[:, h:], dict(state, d=d[:, :, :h]), u, [failed], keep=_keep_into(kept), V=V[:, hs:])
        return (kept['scaled'], out['x'], per_sample(kept['scale']).ravel(), per_sample(out['N_out']).ravel())
    (e, zero) = (np.eye(n).reshape(n, F, T), np.zeros((n, F, T)))
    ((yd, xd, a, nout), (yu, xu, _, _)) = (run(e, zero), run(zero, e))
    (v, nh) = (per_sample(V).ravel(), per_sample(nhat).ravel())
    cov = lambda a, b: (a.reshape(n, -1).T * v) @ a.reshape(n, -1) + b.reshape(n, -1).T @ b.reshape(n, -1) / 3
    got = cov(yd, yu)

    P = np.zeros((n, n)) if failed else DenseProjection(x, h, nf).matrix()
    cross = a[:, None] * P * (a * (nh - v) * m.ravel())[None, :]
    want = np.diag(a**2 * v) + cross + cross.T
    sigma = a * np.sqrt(nh)                        # the standard deviations, if the variance of the data were Nhat
    err = lambda got, want: float((np.abs(got - want) / (sigma[:, None] * sigma[None, :])).max())

    # In the chunk and its postpadding, relative to N_out: the variance of every sample, and the covariance of those above the floor.
    chunk = np.arange(T) >= h
    in_chunk = np.tile(chunk, F)
    (var, ratio) = (got.diagonal()[in_chunk] / nout, (v / nh)[in_chunk])
    want_var = ratio + 2 * np.diag(P)[in_chunk] * (1 - ratio)
    where = f'(nfreq={F}, nt_window={T}, {failed=})'
    assert (var <= 2 * (1 + tol)).all(), f'ReferenceCautiousDetrender: a variance above 2 N_out {where}'
    above = (ratio == 1)
    corr = got[np.ix_(in_chunk, in_chunk)][np.ix_(above, above)] / np.sqrt(nout[above][:, None] * nout[above][None, :])
    fixed = lambda b: fixed_detrender(b.reshape(-1, F, T), h, nf)[:, :, chunk].reshape(len(b), -1)      # acts on the second axis
    checks = [('covariance', err(got, want)),
              ('covariance above the floor, against diag(N_out)', float(np.abs(corr - np.eye(len(corr))).max(initial=0.0))),
              ('variance', float(np.abs(var - want_var).max())),
              ('covariance of the output', float(np.abs(cov(xd, xu) - fixed(fixed(want).T)).max() / want.diagonal().max()))]
    for (name, e) in checks:
        if measure is not None:
            measure.setdefault(name, []).append((e, tol))
        else:
            assert e <= tol, f'ReferenceCautiousDetrender: {name}: error {e:.3g} > {tol:.3g} {where}'


def random_reference_chain(rng, ref, nchunks):
    """A random stream for check_chain(), as a list of chunks.

    Each chunk is a dict: ``intensity``, ``good`` (per mask channel), ``V`` and ``failed``. The arrays include the
    postpadding. The chunks are independent draws, so that a wrong lookback shows.

    Special channels: dead ones, always masked, in half of the draws; and one with V = 0, until some vbin of the stream (in
    40% of the draws) or from then on (20%). In a quarter of the draws, no channel has an estimate in the first chunk. A chunk
    whose fit is to be treated as failed (15%) has a NaN or an infinity at an unmasked sample, if there is one."""
    (F, T, Us, Ts) = (ref.nfreq, ref.nt_padded, ref.nvbin_unpadded, ref.nvbin_padded)
    C = F // int(rng.choice([r for r in (1, 2, 4) if F % r == 0]))
    dead = (rng.uniform(size=C) < 0.2) & (rng.uniform() < 0.5)
    (special, change, kind) = (int(rng.integers(0, F)), int(rng.integers(0, nchunks * Us)), str(rng.choice(['late', 'lost', 'none'], p=[0.4, 0.2, 0.4])))
    first_all = Us if (rng.uniform() < 0.25) else 0
    level = random_variances(rng, F, 1)

    chunks = []
    for k in range(nchunks):
        s = k*Us + np.minimum(np.arange(Ts), Us - 1)           # the vbin of the stream whose V is used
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
        chunks.append(dict(intensity=np.where(fine, d, fill_masked_samples(rng, d.astype(np.float32), fine)), good=good, V=V, failed=failed))
    return chunks


def check_chain(rng, measure=None):
    """ReferenceCautiousDetrender on a random chain of chunks, against a second computation.

    The test keeps V, the factor a and the mask of the whole stream, indexed by absolute time, and builds every window from them.
    Checked in each chunk:

      - N_out is a product of two weighted sums over the history of the stream, with weights kappa (1-kappa)^age;
      - the scaled data are 0 where V = 0, and a = sqrt(N_out/Nhat) times the noise at masked samples. At unmasked samples,
        they are a times the data minus a fit, computed with an SVD of all splines. In the lookback, a is made with the Nhat
        of the chunk before;
      - in the overlap of two windows, samples that are masked in both are the same;
      - the output is fixed_detrender() of the scaled data: dead channels are part of the fit;
      - a failed chunk: only noise, a cleared mask, and no lookback for the next chunk."""
    ref = random_reference(rng, CHAIN_MAX_SAMPLES)
    (F, h, U, P, T, nf) = (ref.nfreq, ref.nt_node, ref.nt_unpadded, ref.nt_padded - ref.nt_unpadded, ref.nt_window, ref.nfreq_intervals)
    (hs, Us, floor) = (h // 32, U // 32, ref.variance_floor)
    nchunks = 3
    chunks = random_reference_chain(rng, ref, nchunks)
    (seed, beam_id, t0) = (int(rng.integers(0, 2**63)), int(rng.integers(0, 2**32)), 128 * int(rng.integers(1, 2**30)))

    # The stream, from h samples before the first chunk: data d, mask m, V, the factor a, g and g/Nhat (gn). And the weights K of
    # the two averages: row = vbin of N_out, column = vbin of the history. (A chunk overwrites the postpadding of the one before.)
    (ntot, nvbin) = (h + nchunks*U + P, hs + nchunks*Us + P // 32)
    (Vs, As, g, gn) = (np.zeros((F, nvbin)) for _ in range(4))
    (ds, ms) = (np.zeros((F, ntot)), np.zeros((F, ntot), dtype=bool))
    age = np.arange(nvbin)[:, None] - np.arange(nvbin)[None, :]
    K = np.where(age >= 0, ref.kappa * (1 - ref.kappa)**np.maximum(age, 0), 0.0)

    pstate = ref.initial_pstate()
    prev = None
    for (k, b) in enumerate(chunks):
        (failed, tag) = (b['failed'], f'chunk {k} (nfreq={F}, nt_node={h}, nt_unpadded={U}, nt_postpadding={P}, nfreq_intervals={nf})')
        u = ref.uniform(seed, beam_id, t0 + k*U)
        kept = {}
        out = ref.apply(b['intensity'], b['good'], pstate, u, [failed], keep=_keep_into(kept), V=b['V'])
        pstate = out['pstate']

        def check(name, err, tol):
            if measure is not None:
                measure.setdefault(name, []).append((float(err), tol))
            else:
                assert err <= tol, f'ReferenceCautiousDetrender: {name}: error {err:.3g} > {tol:.3g}, {tag}'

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
        (y, nh) = (kept['scaled'], nhat_of(V))
        assert np.isfinite(y).all() and (y[V == 0] == 0).all(), f'ReferenceCautiousDetrender: the scaled data where V = 0, {tag}'
        noise = a * np.sqrt(3 * V) * u
        ymax = max(np.abs(noise).max(), np.abs(y).max(), 1.0e-300)
        check('noise at masked samples', np.abs(y - noise)[~m].max(initial=0.0) / ymax, 1.0e-12)
        x = np.where(m, 1 / np.where(m, nh, 1.0), 0.0)
        tol = exact_tolerance(joint_detrend(np.zeros((F, T)), x, h, nf)[1])
        if m.any() and (tol is not None):
            n2 = np.sqrt(3 * (2*nh - V)) * u
            z = DenseProjection(x, h, nf).residual(d + n2) - n2
            sel = m & (a > 0)
            err = np.abs(y - a*z)[sel] / (a * np.sqrt(nh))[sel]            # in standard deviations, if the variance of the data were Nhat
            check('data minus the fit', err.max(initial=0.0) / (1 + np.abs(d[m] * np.sqrt(x[m])).max()), tol)
        if prev is not None:
            both = ~ms[:, k*U:k*U + h]
            assert np.allclose(y[:, :h][both], prev[:, U:U+h][both], rtol=1.0e-12, atol=0), \
                f'ReferenceCautiousDetrender: a lookback sample is not what it was in the chunk before, {tag}'
        prev = y

        check('the final detrend', np.abs(out['x'] - fixed_detrender(y, h, nf)[:, h:]).max() / ymax, 1.0e-11)
        assert V.any() or (out['x'] == 0).all(), f'ReferenceCautiousDetrender: the output is not 0 before the first estimates, {tag}'
        assert np.array_equal(out['good'], b['good'] & (not failed)), f'ReferenceCautiousDetrender: the mask, {tag}'
        if failed:
            ms[:, h + k*U:h + k*U + U + P] = False


def check_linearity(rng):
    """The scaled data and the output are linear in the input.

    For a given mask and V, the scaled data and the output are linear in (intensity, random numbers),
    over a chain of two chunks, and N_out does not depend on them. If the intensity is given in
    another unit, N_out has the unit 1/intensity^2."""
    ref = random_reference(rng, COVARIANCE_MAX_SAMPLES)
    chunks = random_reference_chain(rng, ref, 2)
    shape = (2, ref.nfreq, ref.nt_padded)
    (d1, d2) = (np.sqrt(random_variances(rng, ref.nfreq, 1)) * rng.normal(size=shape) for _ in range(2))
    (u1, u2) = (rng.uniform(-1, 1, size=(2, ref.nfreq, ref.nt_window)) for _ in range(2))
    c = rng.uniform(-2, 2)
    unit = 2.0**int(rng.integers(-10, 11))         # a power of 2, so that the weights of the fit are the same bit for bit

    def run(d, u, unit=1.0):
        (pstate, ret) = (ref.initial_pstate(), [])
        for (k, b) in enumerate(chunks):
            kept = {}
            out = ref.apply(unit * d[k], b['good'], pstate, u[k], [b['failed']], keep=_keep_into(kept), V=unit**2 * b['V'])
            pstate = out['pstate']
            ret.append(dict(N_out=out['N_out'], scaled=kept['scaled'], x=out['x']))
        return ret

    for (r1, r2, r3, r4) in zip(run(d1, u1), run(d2, u2), run(d1 + c*d2, u1 + c*u2), run(d1, u1, unit)):
        assert np.array_equal(r1['N_out'], r2['N_out']), 'ReferenceCautiousDetrender: N_out depends on the intensity'
        assert np.allclose(r4['N_out'] * unit**2, r1['N_out'], rtol=1.0e-9, atol=0), 'ReferenceCautiousDetrender: the unit of N_out'
        for key in ('scaled', 'x'):
            atol = 1.0e-7 * max(np.abs(r[key]).max() for r in (r1, r2, r3))
            assert np.allclose(r1[key] + c * r2[key], r3[key], rtol=0, atol=atol), f'ReferenceCautiousDetrender: {key} is not linear'
            assert np.allclose(r4[key] * unit, r1[key], rtol=0, atol=atol), f'ReferenceCautiousDetrender: the unit of {key}'


def check_output_variance(rng):
    """N_out in cases with a simple answer, for CHIME's channels and time constant:

      - a constant fraction f is unmasked, and V is constant: N_out rises from 0 as f^2/V (1 - exp(-t/tau))^2, where tau =
        n_out_timescale. (f^2/Nhat for a channel below the floor.)
      - then everything is masked: N_out falls as exp(-2t/tau);
      - with a spectral index, N_out is multiplied by (nu/nu_mid)^(2 spectral_index), where nu is 799.99 MHz in channel 0 and
        400.01 MHz in channel 16383. In CHIME's data, the first channel has the HIGHEST frequency."""
    (F, tau) = (16384, rng.uniform(2.0, 20.0))
    nvbin = int(rng.integers(3, 50))
    (alpha, floor) = (rng.uniform(-2, 2), 0.02)
    make = lambda alpha: ReferenceCautiousDetrender(F, 32*nvbin, 0, CHIME_DT_SAMPLE, 32, 6, tau, floor, alpha, CHIME_FREQ_RANGE)
    ref = make(0.0)

    nbad = rng.integers(0, 33, size=F)                     # masked samples per vbin, at random places
    m = np.argsort(np.argsort(rng.uniform(size=(F, 1, 32)), axis=2), axis=2) >= nbad[:, None, None]
    m = np.broadcast_to(m, (F, nvbin + 1, 32)).reshape(F, -1)
    V = np.broadcast_to(random_variances(rng, F, 1), (F, nvbin + 1))
    (vbar, w2, _) = noise_model(V, V[:, 0], floor)
    pstate = ref.initial_pstate()

    def check(name, got, want, rtol):
        assert np.allclose(got, want, rtol=rtol, atol=0), f'ReferenceCautiousDetrender: {name} ({nvbin=}, {tau=:.3g}, {alpha=:.3g})'

    t = 32 * CHIME_DT_SAMPLE * np.arange(1, nvbin + 1)
    steady = (1 - nbad / 32.0)**2 / np.maximum(V[:, 0], floor * np.sort(V[:, 0])[(F-1) // 2])
    (N_out, a, averages) = ref.output_variance(m, V, vbar, w2, pstate)
    check('N_out for a constant mask', N_out, steady[:, None] * (1 - np.exp(-t / tau))**2, 1.0e-10)
    check('the factor', a[:, 1:]**2 * np.maximum(V[:, 1:], floor * vbar), N_out, 1.0e-10)

    (N_off, _, _) = ref.output_variance(np.zeros_like(m), V, vbar, w2, dict(scale=a[:, -1:], averages=averages))
    check('N_out after everything is masked', N_off, N_out[:, -1:] * np.exp(-2 * t / tau), 1.0e-10)

    (N_alpha, _, _) = make(alpha).output_variance(m, V, vbar, w2, pstate)
    F1 = int(rng.integers(0, F))
    for (f, nu) in ((0, 799.99), (16383, 400.01), (F1, 799.99 - F1 * 400 / 16384)):
        if nbad[f] < 32:
            check(f'the spectral index in channel {f}', N_alpha[f] / N_out[f], (nu / 565.685)**(2 * alpha), 1.0e-4)


def check_same_as_mask_filler(rng, measure=None):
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
        r1 = filler.apply(d, good, p_filler, u, fail, keep=_keep_into(k1))
        r2 = estimator.apply(d, good, p_estimator, fail=fail)
        r3 = ref.apply(d, good, p_ref, u, fail, keep=_keep_into(k2), V=r2['V'])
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


# Relative error of N_out in float32 roundings, per vbin since the start of the stream. MEASURED (3000 streams): at most 0.8.
N_OUT_ROUNDINGS = 4.0

# The largest difference of the output from that of a reference that runs on its own, relative to its 2-norm. MEASURED (5000 streams): at most 1.9e-3.
OWN_TOL = 1.0e-2


def check_kernels(rng, large=False, measure=None):
    """A random stream, and made-up noise variances V: the true ones, times a random factor up to 2 per vbin.

    In most beams, one channel has V = 0 until some vbin of the stream, or from then on. In a quarter of the draws, all V are 0 in the first chunk. In
    40% of the draws, there are dead channels. The rate of the running averages is 2 to 50% per vbin in half of the draws, else 0.2 to 2%
    (in production, it is 0.4%). They start from zero, or from random values."""
    s = random_stream(rng, noise=True, large=large, sigma_range=10.0**rng.uniform(3, 5), max_offset=10.0)
    (B, F, C, U, P, h, nf) = s.geometry
    (Us, Ts, n) = (U // 32, (U + P) // 32, STREAM_NCHUNKS)

    V = s.sigma[:, None, :, None]**2 * np.exp(rng.uniform(-0.35, 0.35, size=(B, n, F, Ts)))
    vbin = np.minimum(np.arange(Ts), Us - 1) + Us * np.arange(n)[:, None]          # (nchunks, Ts): the vbin of the stream
    for b in range(B):
        (f, change, kind) = (int(rng.integers(0, F)), int(rng.integers(0, n * Us)), rng.uniform())
        V[b, :, f][(vbin < change) if (kind < 0.4) else ((vbin >= change) & (kind < 0.6))] = 0.0
    if rng.uniform() < 0.25:
        V[:, 0] = 0.0
    V[..., Us:] = V[..., Us-1:Us]                                                  # held in the postpadding
    dead = (rng.uniform(size=(B, C)) < 0.2) & (rng.uniform() < 0.4)
    for good in s.masks:
        good[dead] = False

    kappa = float(np.exp(rng.uniform(np.log(0.02), np.log(0.5)) if (rng.uniform() < 0.5) else rng.uniform(np.log(0.002), np.log(0.02))))
    averages = (rng.uniform(size=(B, 2, F)) / np.stack([np.ones((B, F)), s.sigma**2], axis=1) * (rng.uniform() < 0.5)).astype(np.float32)
    (dt, floor, lo) = (1.0e-3, float(np.exp(rng.uniform(np.log(0.01), 0))), float(rng.uniform(300, 600)))
    own_args = (-0.032 / np.log1p(-kappa), floor, float(rng.uniform(-2, 2)) if (rng.uniform() < 0.5) else 0.0)     # n_out_timescale, floor, spectral_index
    freq_range = (lo, lo * float(rng.uniform(1.1, 3)))
    t = CautiousDetrender(geometry_params(s.geometry, seed=s.seed), *own_args,
                          settings=JointSplineFitSettings(max_iterations=s.max_iterations))

    def compare(c, name, got, want):
        if name == 'vbar':
            assert got == want, f'the median of V is {got!r}, not {want!r}, {c.where}'
        elif name == 'w2':
            c.roundings('the weights of the fit', got, want)
        else:
            # N_out, the factor, and the two averages. (Tiny values are compared only roughly, since squares of them underflow.)
            smallest = {'N_out': 1.0e-30, 'scale': 1.0e-12, 'averages': 1.0e-30}[name]
            tol = N_OUT_ROUNDINGS * EPS32 * (1 + (c.k + 1) * Us)
            c.require(name, float((np.abs(got - want) / np.maximum(want, smallest)).max()), tol)
            if name == 'scale':
                assert np.array_equal(got[:, :h//32], want[:, :h//32]), f'the factor on the lookback is not that of the launch before, {c.where}'

    check_stream(rng, s, t, lambda joint_fit: ReferenceCautiousDetrender(F, U, P, dt, h, nf, *own_args, freq_range, joint_fit), compare,
                 arrays={'V': [V[:, k].astype(np.float32) for k in range(n)]}, state=('pa_averages', 'averages', averages), own_tolerance=OWN_TOL, measure=measure,
                 plan=geometry_plan(s.geometry, dt_sample=dt, freq_range=freq_range))
    assert np.isclose(t.kappa, kappa, rtol=1.0e-12)


def test_cautious_detrender(iteration=0, rng=None):
    """One random draw of every check (see the module docstring)."""
    rng = default_rng(rng)
    check_covariance(rng)
    check_chain(rng)
    check_linearity(rng)
    check_output_variance(rng)
    check_same_as_mask_filler(rng)
    for _ in range(NUM_STREAMS):
        check_kernels(rng)
    if iteration % LARGE_EVERY == 0:
        check_kernels(rng, large=True)
