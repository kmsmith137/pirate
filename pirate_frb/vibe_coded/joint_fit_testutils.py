"""Shared code of the tests of the joint spline fit, and of the transforms that use it (the subclasses of JointFitTransform).

It has four parts:

  1. Random input: random_geometry(), random_mask(), random_weights(), and random_stream(), which draws a stream of chunks.
  2. ExactFit: one fit in float64, and how far the kernels' result may be from it.
  3. check_stream(): a transform against its numpy reference, chunk after chunk, and step by step.
  4. DenseProjection, exact_tolerance(): for the tests of the numpy code itself, in float64.

"Geometry" always means the tuple (nbeams, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding, nt_node, nfreq_intervals). In the code, its members are
called B, F, C, U, P, h, nf. geometry_params() makes the PipelineTransformParams of a transform from it, and geometry_plan() the DedispersionPlan.

The numbers marked MEASURED are from the records that the check functions make if they get a list ``measure``. (Then they don't assert
their tolerances.) ``pirate_frb dev coverage --vibe`` uses the same records.
"""

import types

import numpy as np
import scipy.linalg

from ..pipeline import Pipeline
from . import JointSplineFitSettings
from .ReferenceJointSplineFit import RCOND, basis_matrix, gram_matrices, joint_detrend_cg, per_sample
from ..tests.pipeline_testutils import fill_masked_samples, make_context, make_params, make_plan, random_good_samples, run_batch, ToyGlobalSource
from .testutils import random_seed_beam_time
from ..pipeline.utils import pack_rfi_mask, unpack_rfi_mask


EPS32 = float(np.finfo(np.float32).eps)
EPS64 = float(np.finfo(np.float64).eps)


def geometry_params(geometry, **kwargs):
    """The PipelineTransformParams for a geometry (see the module docstring). The keyword arguments are those of make_params()."""
    (B, F, C, U, P, h, nf) = geometry
    return make_params(U, P, nt_node=h, nfreq_intervals=nf, **kwargs)


def geometry_plan(geometry, **kwargs):
    """The DedispersionPlan for a geometry. The keyword arguments are those of make_plan()."""
    return make_plan(*geometry[:4], **kwargs)


# ------------------------------------------------------------------------------------------------
#
# 1. Random input


# Every iteration of a transform's test compares the kernels with the reference on this many random streams, and one iteration in
# LARGE_EVERY also on one with large windows, which are slow.
NUM_STREAMS = 3
LARGE_EVERY = 5


def random_geometry(rng, noise=False, large=False):
    """A random geometry, within the rules of JointFitTransform.

    Small windows (the default) have 3 to 9 node intervals of 32, 64 or 128 samples, and up to 128 channels. nt_node = 128 is the
    kernels' path for the node spacings in production, which are multiples of 128. ``noise``: for a transform that makes
    simulated noise, nt_unpadded is a multiple of 128.

    Large windows reach the parts of the kernels that small ones don't: the kernels split their work into thread blocks of 512 samples or
    256 channels, and have loops over 32 mask words. So these windows have 1536 to 2560 samples, 272 to 1040 channels (the last
    thread block is never full), and nt_node >= 256."""
    if large:
        (rf, F) = [(16, 272), (16, 528), (16, 1040), (1, 272), (1, 528)][rng.integers(5)]
        (h, U, P) = [(256, 1024, 256), (256, 1280, 512), (384, 1152, 384), (384, 1536, 384), (512, 1536, 512)][rng.integers(5)]
        return (int(rng.integers(1, 3)), F, F // rf, U, P, h, int(rng.choice([2, 3, 4, 6])))

    h = int(rng.choice([32, 64, 128], p=[0.5, 0.35, 0.15]))
    U = (max(h, 128) if noise else h) * int(rng.integers(1, 3 if (noise or h == 128) else 4))
    P = h * int(rng.integers(1, 3))
    nf = int(rng.choice(7, p=[0.2, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1])) + 1
    F = 16 * int(rng.integers(nf, 9))
    return (int(rng.choice([1, 2, 3], p=[0.5, 0.25, 0.25])), F, F // int(rng.choice([1, 16])), U, P, h, nf)


# The kinds of masks, and how often a beam gets each. For most 'well' masks, the good samples constrain the splines well. 'random' is
# random_good_samples(), which has dead channels, runs, and beams with everything masked. In large windows, 'random' and 'stair' masks
# never constrain all splines, so they are rare there.
MASK_KINDS = ('well', 'random', 'dead', 'gap', 'stair', 'few', 'all good')
MASK_PROBS = (0.45, 0.2, 0.075, 0.075, 0.075, 0.075, 0.05)
LARGE_MASK_PROBS = (0.55, 0.05, 0.1, 0.1, 0.05, 0.1, 0.05)


def random_mask(rng, kind, nfreq_coarse, nt):
    """A random mask, bool (nfreq_coarse, nt), True = good, of one of the MASK_KINDS."""
    if kind == 'all good':
        return np.ones((nfreq_coarse, nt), dtype=bool)
    if kind == 'well':
        return rng.uniform(size=(nfreq_coarse, nt)) < rng.uniform(0.8, 1.0)
    if kind == 'random':
        return random_good_samples(rng, 1, nfreq_coarse, nt)[0]

    good = rng.uniform(size=(nfreq_coarse, nt)) < 0.9
    if kind == 'dead':
        good[rng.uniform(size=nfreq_coarse) < 0.3] = False
    elif kind == 'gap':
        t0 = int(rng.integers(0, nt))
        good[:, t0:t0 + int(rng.integers(nt // 4, nt // 2))] = False
    elif kind == 'stair':
        # A diagonal band is masked, a third of the array wide. The solver converges slowly.
        for c in range(nfreq_coarse):
            t = int(nt * (c + 0.5) / nfreq_coarse)
            good[c, max(0, t - nt // 6):t + nt // 6] = False
    elif kind == 'few':
        rows = rng.uniform(size=nfreq_coarse) < 0.3
        good[rows] = rng.uniform(size=(int(rows.sum()), nt)) < 0.03
    return good


def random_weights(rng, nbeams, nfreq, nvbin):
    """Random weights, one per channel and vbin (32 samples), different in every beam: float32, shape (nbeams, nfreq, nvbin).

    A level per channel, over a factor of up to 100; times a random walk in time with steps of up to 30%; in half of the draws, a jump by a
    factor of up to 30 in some channels; 0 in some channels, and in runs of vbins of others; and an arbitrary unit."""
    level = np.exp(rng.uniform(0, rng.uniform(0, np.log(100)), size=(nbeams, nfreq, 1)))
    step = rng.uniform(0, 0.3)
    w = level * np.exp(np.cumsum(rng.uniform(-step, step, size=(nbeams, nfreq, nvbin)), axis=2))
    if rng.uniform() < 0.5:
        jump = np.where(rng.uniform(size=(nbeams, nfreq, 1)) < 0.3, 30.0**rng.uniform(-1, 1, size=(nbeams, nfreq, 1)), 1.0)
        w *= np.where(np.arange(nvbin) < rng.integers(0, nvbin, size=(nbeams, nfreq, 1)), 1.0, jump)
    w[rng.uniform(size=(nbeams, nfreq)) < 0.05] = 0.0
    for (b, f) in np.argwhere(rng.uniform(size=(nbeams, nfreq)) < 0.1):
        s = int(rng.integers(0, nvbin))
        w[b, f, s:s + int(rng.integers(1, nvbin + 1))] = 0.0
    return (w * 10.0**rng.uniform(-6, 6)).astype(np.float32)


STREAM_NCHUNKS = 3


def random_baseline(rng, nbeams, nfreq, nt, nt_node, nfreq_intervals):
    """Data that consist of the fit's splines, with random coefficients of rms 1. Shape (nbeams, nfreq, nt).

    Returns the splines in time, and those in frequency."""
    (At, Af) = (basis_matrix(nt, nt // nt_node), basis_matrix(nfreq, nfreq_intervals))
    return (rng.normal(size=(nbeams, nfreq, At.shape[1])) @ At.T, Af @ rng.normal(size=(nbeams, Af.shape[1], nt)))


def random_stream(rng, nfits=1, noise=False, large=False, sigma_range=1.0, max_offset=100.0):
    """A random stream of STREAM_NCHUNKS chunks for check_stream(), as an object. A test can change its members before it is used.

    - ``geometry``: a random_geometry().
    - ``data``: float64, shape (nbeams, nfreq, nchunks*nt_unpadded + nt_postpadding), the whole stream. White noise, an offset per
      channel, and often splines. All are multiplied by ``sigma``.
    - ``sigma``: the rms of the noise, shape (nbeams, nfreq). Its square is log-uniform over a factor ``sigma_range``.
    - ``masks``: for every chunk, bool, shape (nbeams, nfreq_coarse, nt_padded), True = good. Where the arrays of two chunks overlap (the
      postpadding of the first), their masks are different, as in a real chain. ``kinds``: the MASK_KINDS of the beams.
    - ``fail``: bool, shape (nchunks, nbeams, nfits), the joint fits that are treated as failed. All False in most streams.
    - ``max_iterations``: the solver's limit, 1 or 2 in some streams (so that fits really fail), else 0 (the default).
    - ``seed``, ``beam_ids``, ``t0``: for simulated noise. ``t0`` is that of the first chunk. If it is 0, then the first lookback is before the time origin.

    In half of the streams, some beams have a NaN or an infinity at a good sample. It can be in the postpadding of one chunk, and so also
    in the next chunk, and in the lookback of the next one."""
    g = (B, F, C, U, P, h, nf) = random_geometry(rng, noise, large)
    T = STREAM_NCHUNKS * U + P
    sigma = np.sqrt(np.exp(rng.uniform(0, np.log(sigma_range), size=(B, F))))

    data = rng.normal(size=(B, F, T)) + rng.uniform(-1, 1, size=(B, F, 1)) * max_offset**rng.uniform()
    if rng.uniform() < 0.75:
        # The nodes of the whole stream are those of every chunk.
        data += rng.uniform(0, 3) * sum(random_baseline(rng, B, F, T, h, nf))
    data *= sigma[:, :, None]

    kinds = [str(x) for x in rng.choice(MASK_KINDS, size=B, p=(LARGE_MASK_PROBS if large else MASK_PROBS))]
    masks = [np.stack([random_mask(rng, kind, C, U + P) for kind in kinds]) for _ in range(STREAM_NCHUNKS)]

    if rng.uniform() < 0.5:
        for b in np.flatnonzero(rng.uniform(size=B) < 0.4):
            k = int(rng.integers(STREAM_NCHUNKS))
            good = np.argwhere(masks[k][b])
            if len(good) > 0:
                (c, t) = rng.choice(good)
                data[b, c * (F//C) + int(rng.integers(F//C)), k*U + t] = rng.choice([np.nan, np.inf, -np.inf])

    fail = (rng.uniform(size=(STREAM_NCHUNKS, B, nfits)) < 0.2) & (rng.uniform() < 0.3)
    max_iterations = int(rng.integers(1, 3)) if (rng.uniform() < 0.2) else 0
    (seed, _, t0) = random_seed_beam_time(rng)
    t0 = 0 if (rng.uniform() < 0.15) else t0
    beam_ids = []
    while len(beam_ids) < B:
        beam_id = random_seed_beam_time(rng)[1]
        beam_ids += [beam_id] * (beam_id not in beam_ids)          # they must be different
    seed = max(seed, 1)                      # 0 would mean "no seed"
    return types.SimpleNamespace(geometry=g, large=large, data=data, sigma=sigma, masks=masks, kinds=kinds, fail=fail, max_iterations=max_iterations,
                                 seed=seed, beam_ids=beam_ids, t0=t0)


def variance_bound(n, nsamples, pfail=1.0e-9):
    """For noise tests: a bound for the variance of nsamples samples, each estimated from n beams.

    For a sample whose true variance is at most 1, the estimate (a mean of n squares) exceeds the bound with
    probability below pfail/nsamples (Chernoff: P(chi2_n/n > 1+x) <= exp(-n (x - log(1+x)) / 2))."""
    target = np.log(nsamples / pfail) * 2.0 / n
    (lo, hi) = (0.0, 100.0)
    for _ in range(100):
        x = 0.5 * (lo + hi)
        (lo, hi) = (lo, x) if (x - np.log1p(x) >= target) else (x, hi)
    return 1.0 + hi


# ------------------------------------------------------------------------------------------------
#
# 2. One fit: the exact result, and the tolerance of the kernels
#
# The kernels are compared with joint_detrend_cg(), the same algorithm in float64, run until it has converged. (test_joint_spline_fit.py checks
# that it agrees with the exact projection from a dense matrix.) This is only possible if the good samples constrain the splines well.
# Otherwise, the kernels leave out other splines than the float64 fit does.


# The solver's settings that the tolerances below derive from. (test_joint_spline_fit.py checks their values.)
SETTINGS = JointSplineFitSettings()

# A window is WELL CONSTRAINED (ExactFit.well) if
#   - every channel's time Gram matrix and every sample's frequency Gram matrix, scaled to unit diagonal and restricted to the splines
#     with a valid sample, has smallest eigenvalue >= WELL_SPECTRUM_MIN. The kernels leave out a spline only below 1e-6 (time) and
#     3e-6 (frequency), so here they leave out none;
#   - and joint_detrend_cg() reaches the relative residual EXACT_RELRES.
WELL_SPECTRUM_MIN = 1.0e-5
EXACT_RELRES = 1.0e-8

# Constants of ExactFit.tolerance(). K_CG is a margin on a bound that holds in exact arithmetic. C_32 scales the rounding term, which is a
# model. MEASURED (24000 joint fits in small windows and 1000 in large ones): the largest error is 0.37 of the tolerance, and 0.11 for 20000
# sequential fits.
K_CG = 2.0
C_32 = 1.0

# ExactFit.must_converge(): the largest rounding term, relative to the term from the stopping rule, at which the solver can still
# reach its tolerance. MEASURED: above 460, windows get flagged although CG in float64 converges fast.
MUST_CONVERGE_F32 = 10.0


def unit_diagonal(G):
    """The matrices G (n, p, p), scaled to unit diagonal.

    Rows and columns with a zero diagonal (a spline with no valid sample, which every solver drops
    exactly) are replaced by those of the identity."""
    p = G.shape[-1]
    g = np.einsum('nii->ni', G)
    s = np.where(g > 0, 1.0 / np.sqrt(np.where(g > 0, g, 1.0)), 0.0)
    Gs = G * s[:, :, None] * s[:, None, :]
    Gs[:, np.arange(p), np.arange(p)] += (g <= 0)
    return Gs


class ExactFit:
    """One fit in float64, and what is needed to judge the kernels' result of the same fit.

    The fit is that of ``d`` with the weights ``x`` (0 at bad samples), both of shape (nfreq, nt_window).

    - ``finite``: whether d is finite at all good samples. ``nothing``: there are no good samples, or d is 0 there.
    - ``well``: whether the window is well constrained (see WELL_SPECTRUM_MIN).
    - ``residual``: d minus the joint fit at good samples, 0 at the others. If the window isn't well constrained, NaN at the good samples: there
      is nothing to compare with.
    - ``history``: the relative residual of joint_detrend_cg() after every iteration. ``mu``: the smallest eigenvalue of its (preconditioned)
      linear system that the iterations have seen. It is between 0 and 1, and sets how slowly CG converges.

    With ``joint=False``, there is no joint fit, and only float32_tolerance() can be used. It is the tolerance of a sequential fit."""

    def __init__(self, d, x, nt_node, nfreq_intervals, joint=True):
        good = (x > 0)
        d = np.where(good, d, 0.0)
        self.finite = bool(np.isfinite(d).all())
        self.nothing = not d.any()
        self.nvalid = int(good.sum())
        gram = (gram_matrices(x, basis_matrix(x.shape[1], x.shape[1] // nt_node)), gram_matrices(x.T, basis_matrix(x.shape[0], nfreq_intervals)))
        self.spectrum_min = min(float(np.linalg.eigvalsh(unit_diagonal(G))[:, 0].min()) for G in gram)
        self.dmax = float((np.sqrt(x) * np.abs(d)).max())
        self.well = self.finite and (self.nvalid > 0) and (self.spectrum_min >= WELL_SPECTRUM_MIN)

        if joint and self.well:
            (self.residual, info) = joint_detrend_cg(d, x, nt_node, nfreq_intervals)
            (self.rz0, self.vv, self.mu, self.history) = (info['rz0'], info['vv'], info['mu'], info['history'])
            self.well = (info['relres'] <= EXACT_RELRES)
        if not self.well:
            self.residual = np.where(good, np.nan, 0.0)

    def tolerance(self, flagged, niter):
        """The largest 2-norm of the kernels' residual minus the exact one, weighted with x, for a joint fit.

        The kernels' flag and iteration count are given. Two terms:

        - THE STOPPING ERROR of CG, a bound that holds in exact arithmetic. The time coefficients are eliminated exactly, so the error is a
          baseline whose 2-norm squared is r.S^- r, for the matrix S of the linear system and the final residual r. And
          r.S^- r <= r.G^- r / mu, with the preconditioner G, and mu the smallest nonzero eigenvalue of S relative to G. If the fit isn't
          flagged, then sqrt(r.G^- r) <= tolerance * sqrt(rz0), so the error is at most tolerance * sqrt(rz0/mu); if CG was
          skipped ("nothing to solve"), at most sqrt(rz0/mu), the whole frequency fit. If it is flagged, after niter iterations, CG's bound is
          2 rho^niter sqrt(rz0/mu), with rho = (1 - sqrt(mu)) / (1 + sqrt(mu)).
        - FLOAT32 ROUNDING, see float32_tolerance()."""
        if flagged:
            cg = 2.0 * self._rho()**niter
        elif self.rz0 <= 4 * SETTINGS.nothing_to_solve**2 * self.vv:      # near or below the threshold: CG may be skipped
            cg = 1.0
        else:
            cg = SETTINGS.tolerance
        return K_CG * cg * np.sqrt(self.rz0 / self.mu) + self.float32_tolerance()

    def float32_tolerance(self):
        """The rounding term of tolerance(), and the tolerance of a sequential fit, which has no iterations.

        The kernels store the factors of the Gram matrices in float32, with a relative error of EPS32 times their condition number (at most
        7/spectrum_min: unit diagonal, 7 entries of at most 1 per row), and the coefficients they act on are of the size of the data."""
        return C_32 * EPS32 * self.dmax * np.sqrt(self.nvalid) / self.spectrum_min

    def must_converge(self, max_iterations):
        """Whether the kernels must converge within this number of iterations: by CG's bound for the relative residual, 2 rho^k / sqrt(mu), with a
        margin of 10, and if float32 rounding is no obstacle."""
        return self.well and (2.0 * self._rho()**max_iterations / np.sqrt(self.mu) <= 0.1 * SETTINGS.tolerance) and self._rounding_is_small()

    def must_not_fail(self, max_iterations):
        """Whether the kernels must reach a relative residual that does not count as failed, even if float32 rounding keeps them from converging.

        By CG's bound, as in must_converge(). And CG must not be stopped by the guard, which happens if the curvature of its search direction
        is below SETTINGS.guard. The curvature is at least mu; here with a margin of 3. MEASURED (28000
        well-constrained fits): this holds for 91% of them; 46 have failed, and all of these had mu < 0.02."""
        return self.well and (self.mu >= 3 * SETTINGS.guard) and (2.0 * self._rho()**max_iterations / np.sqrt(self.mu) <= 0.1 * SETTINGS.failed_residual)

    def outcome(self, max_iterations):
        """What a small iteration limit (1 or 2) leads to, by the same iterations in float64: (flagged, failed), each True, False, or None if
        it is too close to call."""
        n = max_iterations
        if not (self.well and self._rounding_is_small() and (len(self.history) >= n) and (self.rz0 > 4 * SETTINGS.nothing_to_solve**2 * self.vv)):
            return (None, None)
        def above(x, threshold, margin):
            return None if (threshold / margin < x < threshold * margin) else (x > threshold)
        flagged = above(min(self.history[:n]), SETTINGS.tolerance, 1.5)
        return (flagged, above(self.history[n-1], SETTINGS.failed_residual, 1.02) if flagged else flagged)

    def _rho(self):
        return (1.0 - np.sqrt(self.mu)) / (1.0 + np.sqrt(self.mu))

    def _rounding_is_small(self):
        return self.float32_tolerance() / C_32 <= MUST_CONVERGE_F32 * SETTINGS.tolerance * np.sqrt(self.rz0 / self.mu)


class ExactFits:
    """The argument ``joint_fit`` of a numpy reference: it makes the fits with ExactFit, and keeps these objects in the list ``fits``."""

    def __init__(self):
        self.fits = []

    def __call__(self, d, x, nt_node, nfreq_intervals):
        self.fits.append(ExactFit(d, x, nt_node, nfreq_intervals))
        return (self.fits[-1].residual, None)


# ------------------------------------------------------------------------------------------------
#
# 3. A transform against its numpy reference
#
# check_stream() runs a random_stream() through the transform with launch_for_test(), which returns the intermediate results that the C++ code
# names with FitWindow::keep(). Then the reference processes the same chunks. It has the same names: at each of them, it hands its own
# result to the test. The test compares it with the kernels' result, and THE REFERENCE GOES ON WITH THE KERNELS' RESULT. So errors do
# not pile up, and every step has a tolerance of its own. The lookback is always the reference's own, never the kernels'.
#
# In the same run, a second reference processes the stream on its own, without seeing any of the kernels' intermediate results. Its final
# output is compared with a loose tolerance. This would notice a mistake that the exchange of results hides. (Only for small windows, and as
# long as all windows since the start of the stream are well constrained.)


# Relative error, in units of EPS32, of quantities that are a few float32 operations on inputs that the reference shares.
ROUNDINGS = 8.0


class ChunkCheck:
    """The comparison of one chunk and beam. check_stream() makes these objects, and calls them for every intermediate result.

    A test's function compare(c, name, got, want) can use

    - ``where``: a text for error messages;  ``k``, ``b``: chunk and beam;
    - ``got``: {name: the kernels' result}, float64, without the beam axis;
    - ``fits``: the ExactFit objects of the joint fits so far;  ``flags``, ``iterations``: the kernels' counters, per joint fit;
    - require() and roundings()."""

    def __init__(self, where, k, b, got, fits, flags, iterations, compare, record):
        (self.where, self.k, self.b, self.got, self.fits, self.flags, self.iterations) = (where, k, b, got, fits, flags, iterations)
        (self._compare, self.record) = (compare, record)
        self.names = set()                  # compared so far

    def require(self, name, err, tol):
        """Asserts err <= tol. With a record, only err/tol is written down."""
        if self.record is not None:
            self.record[name] = err / tol if (err > 0) else 0.0
        else:
            assert err <= tol, f'{name}: error {err:.3g} > tolerance {tol:.3g}, {self.where}'

    def roundings(self, name, got, want):
        """Asserts that two arrays agree to some float32 roundings, relative to each element."""
        assert np.allclose(got, want, rtol=ROUNDINGS * EPS32, atol=0), f'{name}: differs by more than rounding, {self.where}'

    def __call__(self, w, name, want):
        """The function ``keep`` of the reference, see ReferenceFitWindow.keep()."""
        got = self.got[name]
        self.names.add(name)
        if (name == 'x') or (want is w.data):
            self.check_output(w, name, got)
        else:
            self._compare(self, name, got, want)
        return got

    def check_output(self, w, name, got):
        """The data after ReferenceFitWindow.write(), on the whole window or on the chunk and its postpadding.

        All transforms write their data with the same formula: scale * (data - fit) at good samples, scale * noise (or 0) at the others."""
        n = got.shape[1]
        (want, x) = (w.data[:, -n:], w.x[:, -n:])
        scale = np.ones(want.shape) if (w.scale is None) else per_sample(w.scale)[:, -n:]
        good = (x > 0) & (scale > 0)
        assert np.isfinite(got).all(), f'{name}: not finite, {self.where}'
        self.roundings(f'{name} at bad samples', got[x == 0], want[x == 0])
        assert (got[scale == 0] == 0).all(), f'{name}: not 0 where the scale is 0, {self.where}'

        if w.failed and not w.sequential:
            return
        fit = ExactFit(w.fit_input, w.x, w.nt_node, w.nfreq_intervals, joint=False) if w.sequential else self.fits[-1]
        if self.record is not None:
            self.record[f'{name}: well'] = fit.well
        if fit.well:
            err = np.sqrt((x[good] * ((got - want)[good] / scale[good])**2).sum())
            i = len(self.fits) - 1
            self.require(name, float(err), fit.float32_tolerance() if w.sequential else fit.tolerance(self.flags[i], self.iterations[i]))


def read_counters(t, ctx):
    """The counters of a transform with a joint spline fit, as a dict of numpy arrays: ``flag_counts`` etc. To be called inside a run_batch()."""
    import cupy as cp

    names = ['flag_counts', 'iteration_counts', 'failed_counts', 'limit_counts'] + ['floored_counts'] * hasattr(t, 'pa_floored_counts')
    return {name: cp.asnumpy(ctx[getattr(t, f'pa_{name}')]) for name in names}


# The names of all globals that the transforms with a joint spline fit read or create.
GLOBAL_NAMES = ('V', 'W', 'N_out')


def _launch_chunk(rng, s, k, t, source, ctx, arrays, state):
    """Chunk k of the stream s through the transform t. ``arrays`` and ``state`` are those of check_stream(). Returns the input and the results, as
    numpy arrays:

    ``intensity``, the input, with junk at bad samples; ``x`` and ``mask``, what the transform has made of the intensity and the RFI mask;
    ``kept``, a dict with the intermediate results; ``globals``, a dict with all globals; ``state``, the persistent state after the chunk, or None;
    and ``counts``, a dict with the increase of every counter."""
    import cupy as cp

    (B, F, C, U, P, h, nf) = s.geometry
    used = np.repeat(s.masks[k], F // C, axis=1)
    for name in {'V', 'W'} & set(arrays):
        used = used & (per_sample(arrays[name][k])[:, :, h:] > 0)         # a sample with weight W = 0, or noise variance V = 0, is a bad sample
    intensity = fill_masked_samples(rng, s.data[:, :, k*U:(k+1)*U + P].astype(np.float32), used)
    source.values.update({name: a[k] for (name, a) in arrays.items()})
    pa_state = None if (state is None) else getattr(t, state[0])

    with run_batch(ctx, intensity, pack_rfi_mask(s.masks[k]), ichunk=k) as b:
        if (state is not None) and (k == 0):
            ctx[pa_state][...] = cp.asarray(state[2], dtype=cp.float32)
        before = read_counters(t, ctx)
        source.launch(ctx)
        kept = t.launch_for_test(ctx, force_fail=(s.fail[k] if s.fail[k].any() else None))
        counts = {name: n - before[name] for (name, n) in read_counters(t, ctx).items()}
        all_globals = {name: cp.asnumpy(ctx.get_global(name)) for name in GLOBAL_NAMES if ctx.has_global(name)}
        state_after = None if (state is None) else cp.asnumpy(ctx[pa_state])

    for (name, a) in arrays.items():
        assert np.array_equal(all_globals[name], a[k]), f'{type(t).__name__}: the global {name} has changed, {s.geometry}'
    return types.SimpleNamespace(intensity=intensity, x=cp.asnumpy(b.intensity), mask=unpack_rfi_mask(cp.asnumpy(b.rfi_mask)),
                                 kept={name: cp.asnumpy(a) for (name, a) in kept.items()}, globals=all_globals, state=state_after, counts=counts)


def check_stream(rng, s, t, make_reference, compare=None, arrays={}, state=None, own_tolerance=None, measure=None, plan=None):
    """Runs a random_stream() through the transform t, and compares every chunk and beam with the numpy reference.

    See the comment above. Besides the results, it checks the counters, the RFI mask, and that nothing else is changed.

    Parameters
    ----------
    s
        From random_stream(). Its ``max_iterations`` and ``seed`` must be those of ``t``.
    make_reference : callable
        make_reference(joint_fit) returns the reference, for one beam. It is called after ``t`` was initialized.
    compare : callable
        compare(c, name, got, want) checks the results that are not the output of a fit. c is a ChunkCheck.
    arrays : dict
        The globals that ``t`` reads, {name: one array (nbeams, nfreq, number of vbins) per chunk}.
    state : tuple or None
        (attribute, name, array): the persistent state of the transform besides its lookback, i.e. the transform's attribute for it (a
        PipelineArray), its name in the reference's ``pstate``, and random values to start with, shape (nbeams, ..).
    own_tolerance : float or None
        The tolerance for the second reference, relative to the largest 2-norm of the beam's output in a chunk so far. (Not to that of the same
        chunk: if the mask filler's weights W fall to 0, then in float32 they are 0 up to rounding.) None if the reference has no intermediate results.
    measure : list or None
        If given, a record per chunk and beam is appended, and no tolerance is asserted.
    plan : DedispersionPlan or None
        Initializes ``t``. None means CHIME's sample length and band."""
    (B, F, C, U, P, h, nf) = g = s.geometry
    limit = t.settings.max_iterations
    source = ToyGlobalSource(t.params, {name: (a[0].shape[1:], 'float32') for (name, a) in arrays.items()})
    ctx = make_context(Pipeline([source, t]), geometry_plan(g) if (plan is None) else plan, s.beam_ids, s.t0)

    (exact, own_exact) = (ExactFits(), ExactFits())
    (ref, own_ref) = (make_reference(exact), make_reference(own_exact))
    pstate = [ref.initial_pstate() for _ in range(B)]
    if state is not None:
        pstate = [dict(q, **{state[1]: x.astype(np.float64)}) for (q, x) in zip(pstate, state[2])]
    (own_pstate, own_size) = (list(pstate), np.zeros(B))
    own_ok = np.full(B, (own_tolerance is not None) and not s.large)       # whether every window so far was well constrained

    for (k, good) in enumerate(s.masks):
        r = _launch_chunk(rng, s, k, t, source, ctx, arrays, state)

        for b in range(B):
            (flags, iterations, failed, limits) = (r.counts[f'{name}_counts'][b] for name in ('flag', 'iteration', 'failed', 'limit'))
            fail = (failed > 0) | s.fail[k, b]
            where = (f'{type(t).__name__}: chunk {k}, beam {b} (mask {s.kinds[b]}), geometry={g}, limit={limit}, flags={flags}, iterations={iterations},'
                     f' failed={failed}, made to fail={s.fail[k, b]}')
            record = None if (measure is None) else dict(k=k, kind=s.kinds[b], flags=flags, iterations=iterations, failed=failed, fail=fail, forced=s.fail[k, b])

            # All results of the kernels: intermediate results, output, state, and the globals that the transform has created.
            got = dict(r.kept, x=r.x)
            if state is not None:
                got[state[1]] = r.state
            got = {name: a[b].astype(np.float64) for (name, a) in got.items()}
            created = lambda name: r.globals[name][b].astype(np.float64)

            # The reference. It calls c for every intermediate result, and for the output.
            exact.fits.clear()
            c = ChunkCheck(where, k, b, got, exact.fits, flags, iterations, compare, record)
            args = dict(u=(None if (t.seed is None) else ref.uniform(s.seed, s.beam_ids[b], s.t0 + k*U)), fail=fail,
                        **{name: a[k][b].astype(np.float64) for (name, a) in arrays.items()})
            had_lookback = bool(pstate[b]['m'].any())
            out = ref.apply(r.intensity[b], good[b], pstate[b], keep=c, **args)
            (pstate[b], good_after) = (out.pop('pstate'), out.pop('good'))

            assert np.array_equal(r.mask[b], good_after), f'RFI mask, {where}'
            if 'x' not in out:
                assert np.array_equal(r.x[b], r.intensity[b], equal_nan=True), f'the intensity has changed, {where}'
            out.pop('x', None)
            _check_counters(exact.fits, limit, flags, iterations, failed, limits, where)
            if 'floored' in out:
                assert abs(out.pop('floored') - r.counts['floored_counts'][b]) <= 1, f"floored_counts {r.counts['floored_counts'][b]}, {where}"

            # What is left are the globals that the transform creates. If c has seen one already, then it is now the kernels' own array.
            for (name, want) in out.items():
                if name in c.names:
                    assert np.array_equal(created(name), want), f'the global {name} is not what the transform has used, {where}'
                else:
                    compare(c, name, created(name), want)
            if (state is not None) and (state[1] not in c.names):
                compare(c, state[1], got[state[1]], pstate[b][state[1]])

            # The second reference.
            if own_ok[b]:
                own_exact.fits.clear()
                own = own_ref.apply(r.intensity[b], good[b], own_pstate[b], **args)
                own_pstate[b] = own['pstate']
                # (A beam of zeros is left out: what the mask filler makes of it is a small difference of large numbers, the noise n'' minus a fit to it.)
                own_ok[b] = all((fit.nvalid == 0) or (fit.well and not fit.nothing) for fit in own_exact.fits) and not flags.any()
                (x, want) = (got['x'], own['x'])
                own_size[b] = max(own_size[b], np.linalg.norm(want))
                if own_ok[b] and (own_size[b] > 0):
                    c.require('on its own', float(np.linalg.norm(x - want) / own_size[b]), own_tolerance)

            if measure is not None:
                record.update(well=[fit.well for fit in exact.fits], finite=all(fit.finite for fit in exact.fits), lookback=had_lookback,
                              must_converge=[fit.must_converge(limit) for fit in exact.fits], floored=int(r.counts.get('floored_counts', [0]*B)[b]),
                              v_zero=float(np.mean(arrays['V'][k][b][:, h//32:h//32 + U//32] == 0)) if ('V' in arrays) else None)
                measure.append(record)


def _check_counters(fits, limit, flags, iterations, failed, limits, where):
    """The counters of one chunk and beam (one value per joint fit), against the fits in float64."""
    assert len(fits) == len(flags), f'{len(fits)} joint fits, {where}'
    assert (failed <= flags).all() and (limits <= flags).all() and (iterations <= limit).all() and (iterations[limits > 0] == limit).all(), \
        f'counters: limit_counts={limits}, {where}'
    for (i, fit) in enumerate(fits):
        assert failed[i] or fit.finite, f'joint fit {i+1}: a NaN or infinity at a good sample, but the fit has not failed, {where}'
        assert not (flags[i] and fit.nothing), f'joint fit {i+1}: flagged, but there is nothing to fit, {where}'
        if fit.well:
            assert not (flags[i] and fit.must_converge(limit)), f'joint fit {i+1}: flagged, but it should converge, {where}'
            assert not (failed[i] and fit.must_not_fail(limit)), f'joint fit {i+1}: failed without a reason, {where}'
            if limit <= 2:
                for (what, n, expected) in zip(('flagged', 'failed'), (flags[i], failed[i]), fit.outcome(limit)):
                    assert (expected is None) or (n == expected), \
                        f'joint fit {i+1}: {what} should be {expected}: relative residuals in float64 {fit.history[:limit]}, {where}'


# ------------------------------------------------------------------------------------------------
#
# 4. For the tests of the numpy code


# The cutoff of the pseudo-inverse that ReferenceJointSplineFit.py documents (its RCOND), restated here, so that DenseProjection checks the
# documented operation, rather than whatever RCOND is.
DOCUMENTED_RCOND = 1.0e-12


class DenseProjection:
    """The projection that the joint fit computes, on one window with the weights x, independently of ReferenceJointSplineFit.py.

    It is an SVD of the explicit design matrix, weighted by sqrt(x) and restricted to the valid samples, with each column scaled to
    unit norm, and the singular directions with s^2 <= DOCUMENTED_RCOND * max(s^2) dropped. Only basis_matrix() is shared.

    ``Uk`` is an orthonormal basis of the span that is kept, sqrt(x) times the splines at the valid samples (``valid``, flat)."""

    def __init__(self, x, nt_node, nfreq_intervals):
        (F, T) = x.shape
        At = basis_matrix(T, T // nt_node)
        Af = basis_matrix(F, nfreq_intervals)

        # Rows are samples (f, t), f major; columns the time splines of every channel, then the frequency splines of every sample.
        A = np.concatenate([np.kron(np.eye(F), At), np.kron(Af, np.eye(T))], axis=1)
        self.valid = (x.ravel() > 0)
        self.sw = np.sqrt(x.ravel()[self.valid])
        A = self.sw[:, None] * A[self.valid]
        norms = np.sqrt((A * A).sum(axis=0))
        A = A[:, norms > 0] / norms[norms > 0]

        self.Uk = np.zeros((A.shape[0], 0))
        if A.shape[1] > 0:
            try:
                (U, s, _) = np.linalg.svd(A, full_matrices=False)
            except np.linalg.LinAlgError:
                # numpy's driver (gesdd) fails for a rare matrix ("SVD did not converge"). This one is slower, and does not.
                (U, s, _) = scipy.linalg.svd(A, full_matrices=False, lapack_driver='gesvd')
            self.Uk = U[:, s**2 > DOCUMENTED_RCOND * s[0]**2]

    def residual(self, d):
        """d (nfreq, nt) minus its fit at valid samples, 0 at the others."""
        y = self.sw * d.ravel()[self.valid]
        out = np.zeros(self.valid.size)
        out[self.valid] = (y - self.Uk @ (self.Uk.T @ y)) / self.sw
        return out.reshape(d.shape)

    def matrix(self):
        """The matrix of the fit, over all samples (f major): 0 in the rows and columns of the others."""
        n = self.valid.size
        P = np.zeros((n, n))
        P[np.ix_(self.valid, self.valid)] = (self.Uk @ self.Uk.T) * self.sw[None, :] / self.sw[:, None]
        return P


def exact_tolerance(*spectra):
    """The tolerance for comparing two float64 computations that contain joint fits, relative to the size of the data.

    ``spectra``: the eigenvalues of the fits, from joint_detrend(). The pseudo-inverse amplifies rounding by the inverse of the smallest
    eigenvalue that it keeps. Returns None if there is an eigenvalue so close to the cutoff that it is arbitrary whether a fit keeps it: then
    nothing can be compared. MEASURED (1000 draws of the tests that use this): the errors are at most 0.3 of it."""
    lam = np.concatenate(spectra)
    if ((lam > 1.0e-14) & (lam < 1.0e-9)).any():
        return None
    return max(1.0e-9, 10 * EPS64 / min(lam[lam > RCOND], default=1.0))
