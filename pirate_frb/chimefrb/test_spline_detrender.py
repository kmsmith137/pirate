"""Randomized unit tests for GpuSplineDetrender.

Dispatched from ``python -m pirate_frb test --cfrb``.

The GPU port is checked against ReferenceSplineDetrender, a numpy transcription of the
old code's own reference, on the mask patterns the real pipeline produces -- and NOT
on adversarially constructed masks. The goal is to reproduce the old estimator, not to
characterize it (see the class comment in include/pirate/chimefrb/SplineDetrender.hpp),
and the patterns below are the ones a CHIME RFI chain emits: clipper flagging, bad-channel
runs, and the degenerate columns those produce. The port takes an RFI mask with nfreq_coarse
channels, each covering r = nfreq/nfreq_coarse channels of the intensity (r is drawn from 1, 2,
3 and 16), and the reference takes float32 weights: it gets weight 1 at a good sample and 0 at
a masked one, repeated over the r channels.

Beyond the float comparison, six properties hold BITWISE and are asserted as such: the
result is reproducible run to run; the beam axis is a spectator; permuting the time
columns permutes the output (no time sample influences another); the intensity at a masked
sample (NaN, infinities, large numbers) leaves every good channel's output unchanged; a time
sample that is masked in every channel is left untouched; and the r channels that share a
mask channel are fit exactly as if each had a mask channel of its own (the same transform at
r = 1 with the mask repeated). The mask is never modified.

WHAT THIS FILE CANNOT ESTABLISH: a misreading of the old kernel would pass every check
here, since the reference and the port were written from the same reading. The spot
check misc/chimefrb/spot_checks/rfi_spline_detrender/ runs the old code itself.
"""

import numpy as np

from . import GpuSplineDetrender, ReferenceSplineDetrender
from .ReferenceSplineDetrender import bin_edges, hermite_basis
from ..utils import atomic_print, random_nfreq
from ..vibe_coded.testutils import (default_rng as _default_rng, draw_within_budget, fill_masked_samples, make_context, random_good_samples,
                                    make_params, make_plan)
from .testutils import random_weight_base
from ..vibe_coded.utils import pack_rfi_mask


# The two shapes the old search's production RFI chain runs the detrender at, as
# (nfreq, nbins, epsilon, weight kind): the 16x-downsampled sub-pipelines, where the old code
# saw count-valued weights (the spot check draws those), and the full band. The port sees a
# mask with 1024 channels in both. Drawn often, so a run spends its iterations where the port
# will.
PRODUCTION_CONFIGS = [(1024, 6, 3.0e-4, 'counts'), (16384, 6, 3.0e-4, 'binary')]

# Per-column weight patterns; see random_weights(). The GPU port is tested on the BINARY_KINDS
# only, the patterns that an RFI mask can express.
WEIGHT_KINDS = ['ones', 'binary', 'counts', 'continuous', 'dead_run', 'single', 'zero']
BINARY_KINDS = ['ones', 'binary', 'dead_run', 'single', 'zero']

# Tolerances for the float comparison, per (beam, time) sample, with 'scale' the larger
# of max |intensity| and max |baseline| and the conditioning statistics from
# ReferenceSplineDetrender.conditioning():
#
#     at weighted channels:    |gpu - reference|  <=  TOL_WEIGHTED * eps_mach * scale / r_min
#     at every channel:        |gpu - reference|  <=  TOL_ALL      * eps_mach * scale / l_min
#
# Two bounds because the kernel's float32 error has two regimes. At a weighted channel
# it is the accumulation over a freq-range (~10 eps_mach, see SplineDetrender.cu) plus
# an equilibrated solve whose error is of order eps_mach / r_min. At a channel WITHOUT
# weight the fitted value is set by the penalty alone, in the near-null directions of the
# normal equations that the pivots do not see, and there the error is of order
# eps_mach / l_min -- which at epsilon ~ 1e-6 can be a hundred times worse. These
# values are unused downstream (their weight is zero) and the old code's own float32
# solve is inaccurate there too, but they are the same estimator and are checked as such.
#
# MEASURED over 21000 random draws, production shapes included, in these units:
#
#     weighted (/ r_min):   median 2.0   p90 4.2   max 21
#     all      (/ l_min):   median 2.9   p90 8.0   max 152
#
# with the weighted tail at one or two bins over thousands of channels, and the all-channels
# tail at epsilon below 3e-5 -- the poorly conditioned corner the 1/l_min factor exists for:
# 43 draws above 64, 3 above 128, none above 256. At the production shapes the maxima were
# 9 and 16. The tolerances sit 3x and 3.4x above the observed maxima; an indexing, basis or
# regulator error shows up at 1e3 and beyond, so the margin costs no detection power.
TOL_WEIGHTED = 64.0
TOL_ALL = 512.0


def random_config(rng):
    """Draw (nfreq, nbins, epsilon, weight kind).

    Production values about a third of the time; otherwise nbins in 1..8, nfreq
    log-uniform from a few channels per bin to the full CHIME band, and epsilon
    log-uniform over four decades. A weight kind of None means "mix the patterns per
    column" (random_weights()); the production draws pin their own.
    """
    if rng.uniform() < 0.35:
        return PRODUCTION_CONFIGS[rng.integers(len(PRODUCTION_CONFIGS))]

    nbins = int(rng.integers(1, 9))
    nfreq = random_nfreq(rng, 16384, lo=max(nbins, 8))
    epsilon = float(10.0 ** rng.uniform(-6.0, -2.0))
    return (nfreq, nbins, epsilon, None)


def random_config_r(rng):
    """Draw (nfreq, nfreq_coarse, nbins, epsilon, weight kind) for the GPU port.

    The mask can express the weights: nfreq_coarse = 1024 at a production draw (random_config()), so that
    r = nfreq/nfreq_coarse is 1 or 16, and otherwise r is 1, 2, 3 or 16. The kind is 'binary' at a production
    draw, and otherwise None (a mix of BINARY_KINDS, see random_weights())."""
    (nfreq, nbins, epsilon, kind) = random_config(rng)
    if kind is not None:
        return (nfreq, 1024, nbins, epsilon, 'binary')

    r = int(rng.choice([1, 2, 3, 16]))
    nfreq = r * random_nfreq(rng, 16384 // r, lo=(max(nbins, 8) + r - 1) // r)
    return (nfreq, nfreq // r, nbins, epsilon, None)


# A cap on nfreq*M*T, which is what one draw of this test costs: the reference evaluates
# the basis over nfreq channels and solves an (M*T)-batch of dense systems, and the measured
# runtime tracks that product at a correlation of 0.98. The cap is needed because nfreq is
# drawn by random_config() while (M, T) are drawn here, so an independent draw let the
# full-band corner run away with the suite: MEASURED without it, 3 draws in 60 -- all at
# nfreq = 16384 -- took 42% of this test's runtime, and this test alone was half of
# 'test --cfrb'. 1.2e6 leaves three shapes reachable at 16384 channels, one of them with
# M > 1 so the beam-spectator check still runs there, and leaves all nine reachable at the
# production 1024.
COST_BUDGET = 1.2e6

# The shapes to choose among. T is a multiple of 32, which the GPU kernel requires.
GEOMETRIES = [(M, T) for M in (1, 2, 3) for T in (32, 64, 128)]


def random_geometry(rng, nfreq):
    """Draw (M, T) with nfreq*M*T <= COST_BUDGET.

    Uniform over GEOMETRIES where they all fit, and restricted to those that do as nfreq
    grows. The cheapest shape (1, 32) fits at every nfreq, so a single beam and the
    shortest chunk stay reachable even at full band.
    """
    return draw_within_budget(rng, GEOMETRIES, lambda mt: nfreq * mt[0] * mt[1], COST_BUDGET)


def _weight_column(rng, nfreq, nbins, edges, kind, binary=False):
    """One (nfreq,) float64 weight column of the given kind.

    With 'binary', the weight of 'single' is 1, so that every weight is 0 or 1."""
    if kind == 'zero':
        return np.zeros(nfreq)
    if kind == 'single':
        c = np.zeros(nfreq)
        c[rng.integers(nfreq)] = 1.0 if binary else rng.uniform(0.5, 16.0)
        return c

    # 'dead_run' is a run cut into otherwise unit weights; the rest name their own family.
    c = random_weight_base(rng, nfreq, 'ones' if (kind == 'dead_run') else kind)

    # A contiguous dead run -- what a bad-channel mask looks like -- always for
    # 'dead_run', half the time for the clipper-like kinds. Half of the runs are aligned
    # to whole bins, so that a bin with no data at all is common: its coefficients are
    # then set by the regulator alone.
    if (kind == 'dead_run') or (kind in ('binary', 'counts') and rng.uniform() < 0.5):
        if rng.uniform() < 0.5:
            b0 = int(rng.integers(0, nbins))
            b1 = int(rng.integers(b0 + 1, nbins + 1))
            (lo, hi) = (int(edges[b0]), int(edges[b1]))
        else:
            L = int(rng.integers(1, max(2, nfreq // 2 + 1)))
            lo = int(rng.integers(0, nfreq - L + 1))
            hi = lo + L
        c[lo:hi] = 0.0
    return c


def random_weights(rng, M, nfreq, nbins, T, kind=None, binary=False):
    """(M, nfreq, T) float32 weights, one pattern per (beam, time) column.

    kind=None mixes the families the pipeline produces; a fixed kind uses that family
    only (the production draws). With 'binary', every weight is 0 or 1, and the mix leaves out
    'counts' and 'continuous'. The families:

      ones         every weight 1
      binary       Bernoulli {0,1} at a per-column rate (a clipper's output mask)
      counts       integers 0..16, Binomial(16, p) (16x-downsampled clipper output)
      continuous   uniform in [0, 2] (nothing in the pipeline makes these; the reference
                   accepts them, and they are what pins the weighted fit)
      dead_run     ones with one contiguous zero run, often covering whole bins
      single       one nonzero channel: the fit passes through it exactly
      zero         no weight: the sample must be left untouched

    'binary' and 'counts' also get a dead run half the time.
    """
    edges = bin_edges(nfreq, nbins)
    probs = {'ones': 0.15, 'binary': 0.25, 'counts': 0.20, 'continuous': 0.10,
             'dead_run': 0.20, 'single': 0.05, 'zero': 0.05}
    if binary:
        probs = {k: p for (k, p) in probs.items() if (k in BINARY_KINDS)}
    kinds = list(probs.keys())
    pk = np.array(list(probs.values()))
    pk = pk / pk.sum()

    w = np.empty((M, nfreq, T), dtype=np.float32)
    for m in range(M):
        for t in range(T):
            k = kind if (kind is not None) else kinds[rng.choice(len(kinds), p=pk)]
            w[m, :, t] = _weight_column(rng, nfreq, nbins, edges, k, binary)
    return w


def random_intensity(rng, M, nfreq, nbins, T):
    """(M, nfreq, T) float32: a baseline in the spline's span plus unit Gaussian noise.

    The baseline has a random value (of order 100, spread 30) and slope (of order 30 per
    bin) at every bin edge, so with no noise both codes would fit it exactly up to
    shrinkage. There is deliberately no large DC offset: neither code subtracts one, and
    both would lose float32 precision to it.
    """
    (_, H) = hermite_basis(nfreq, nbins)
    edges = bin_edges(nfreq, nbins)
    coeffs = np.zeros((M, T, 2*(nbins+1)))
    coeffs[:, :, 0::2] = 100.0 + 30.0*rng.standard_normal((M, T, nbins+1))
    coeffs[:, :, 1::2] = 30.0*rng.standard_normal((M, T, nbins+1))

    base = np.empty((M, nfreq, T))
    for b in range(nbins):
        sl = slice(edges[b], edges[b+1])
        base[:, sl, :] = np.einsum('fa,mta->mft', H[sl], coeffs[:, :, 2*b:2*b+4])
    return (base + rng.standard_normal(base.shape)).astype(np.float32)


def _run_gpu(cp, det, ctx, intensity, good):
    """Run one GpuSplineDetrender on numpy inputs; returns the detrended intensity (numpy).

    'good' is a bool mask with det.nfreq_coarse channels. Also checks that the mask is unchanged."""
    gi = cp.asarray(intensity)          # a copy: the kernel works in place
    mask = pack_rfi_mask(good)
    gm = cp.asarray(mask)
    det.launch(gi, gm, ctx)
    ctx.ichunk += 1
    cp.cuda.get_current_stream().synchronize()
    assert np.array_equal(cp.asnumpy(gm), mask), 'GpuSplineDetrender modified the mask'
    return cp.asnumpy(gi)


def test_spline_detrender(iteration=0, rng=None, verbose=False):
    """One randomized comparison of GpuSplineDetrender against ReferenceSplineDetrender."""

    try:
        import cupy as cp
    except ImportError:
        if verbose:
            atomic_print('    test_spline_detrender: cupy not available, skipped')
        return

    rng = _default_rng(rng)

    (nfreq, nfreq_coarse, nbins, epsilon, kind) = random_config_r(rng)
    r = nfreq // nfreq_coarse
    (M, T) = random_geometry(rng, nfreq)

    # The mask, from the reference's patterns at the mask's resolution. In a quarter of the draws,
    # it is also ANDed with testutils.random_good_samples(): the first draw picks half of the
    # draws, and in half of those the '| True' makes the AND a no-op.
    good = random_weights(rng, M, nfreq_coarse, min(nbins, nfreq_coarse), T, kind, binary=True) > 0
    if rng.uniform() < 0.5:
        good &= random_good_samples(rng, M, nfreq_coarse, T) | (rng.uniform() < 0.5)
    fine = np.repeat(good, r, axis=1)
    weights = fine.astype(np.float32)
    intensity = random_intensity(rng, M, nfreq, nbins, T)
    tag = f'(nfreq={nfreq}, nfreq_coarse={nfreq_coarse}, nbins={nbins}, epsilon={epsilon:.3g}, kind={kind}, M={M}, T={T})'

    det = GpuSplineDetrender(make_params(T, 0), nbins, epsilon)
    ctx = make_context(det, make_plan(M, nfreq, nfreq_coarse, T))
    ref = ReferenceSplineDetrender(nfreq, nbins, epsilon)
    assert list(det.bin_edges()) == list(ref.edges), f'bin edges differ {tag}'

    gpu = _run_gpu(cp, det, ctx, intensity, good)
    assert np.isfinite(gpu).all(), f'non-finite output {tag}'

    # ---- Against the reference. Both subtract the baseline at every channel, so the
    # comparison covers every channel, with two bounds (see TOL_WEIGHTED / TOL_ALL above).
    # A sample with no good channel has r_min = l_min = 0 and is checked bitwise further down.
    model = ref.fit(intensity, weights)
    resid = intensity.astype(np.float64) - model
    scale = max(float(np.abs(intensity).max()), float(np.abs(model).max()))
    (rmin, lmin) = ref.conditioning(weights)                                 # (M, T) each
    eps32 = np.finfo(np.float32).eps
    diff = np.abs(gpu.astype(np.float64) - resid)

    live = np.broadcast_to((rmin > 0)[:, None, :], diff.shape)
    err_w = diff / (eps32 * scale / np.where(rmin > 0, rmin, 1.0))[:, None, :]
    err_a = diff / (eps32 * scale / np.where(lmin > 0, lmin, 1.0))[:, None, :]
    err_valid = float(err_w[fine & live].max()) if (fine & live).any() else 0.0
    err_all = float(err_a[live].max()) if live.any() else 0.0
    assert err_valid <= TOL_WEIGHTED, f'good channels: {err_valid:.3g} x eps_mach*scale/r_min {tag}'
    assert err_all <= TOL_ALL, f'all channels: {err_all:.3g} x eps_mach*scale/l_min {tag}'

    # ---- Run-to-run bit identity.
    assert np.array_equal(_run_gpu(cp, det, ctx, intensity, good), gpu), f'not reproducible {tag}'

    # ---- The r channels that share a mask channel are fit exactly as if each had a mask channel
    # of its own.
    if r > 1:
        det1 = GpuSplineDetrender(make_params(T, 0), nbins, epsilon)
        ctx1 = make_context(det1, make_plan(M, nfreq, nfreq, T))
        assert np.array_equal(_run_gpu(cp, det1, ctx1, intensity, fine), gpu), \
            f'the output at r={r} differs from r=1 with the mask repeated {tag}'

    # ---- The beam axis is a spectator (the old code ran one beam per pipeline, so this
    # axis is ours and nothing else checks it).
    if M > 1:
        det_b = GpuSplineDetrender(make_params(T, 0), nbins, epsilon)
        ctx_b = make_context(det_b, make_plan(1, nfreq, nfreq_coarse, T))
        for m in range(M):
            one = _run_gpu(cp, det_b, ctx_b, intensity[m:m+1], good[m:m+1])
            assert np.array_equal(one[0], gpu[m]), f'beam {m} is not a spectator {tag}'

    # ---- Permuting the time columns permutes the output: no sample sees another, and
    # the freq-range partition (part of the summation order) depends on T alone. The mask is
    # permuted with the intensity, which is a test of its time axis.
    perm = rng.permutation(T)
    pg = _run_gpu(cp, det, ctx, np.ascontiguousarray(intensity[:, :, perm]),
                  np.ascontiguousarray(good[:, :, perm]))
    assert np.array_equal(pg, gpu[:, :, perm]), f'time columns are not independent {tag}'

    # ---- NaN, infinities or large numbers at the masked samples change nothing at the good
    # channels. This is the deliberate departure from the old code, which would propagate a NaN.
    if (~fine).any():
        junk = fill_masked_samples(rng, intensity, fine)
        pn = _run_gpu(cp, det, ctx, junk, good)
        assert np.array_equal(pn[fine], gpu[fine]), f'the intensity at a masked sample leaked {tag}'

    # ---- A time sample that is masked in every channel is left untouched.
    dead = ~good.any(axis=1)                                     # (M, T)
    if dead.any():
        for (m, t) in zip(*np.nonzero(dead)):
            assert np.array_equal(gpu[m, :, t], intensity[m, :, t]), \
                f'a time sample masked in every channel was modified {tag}'

    if verbose:
        atomic_print(f'    test_spline_detrender{tag}: err {err_valid:.3g} (good, /r_min) / '
                     f'{err_all:.3g} (all, /l_min) x eps_mach*scale; min r_min '
                     f'{float(rmin[rmin > 0].min()) if (rmin > 0).any() else 0:.3g}, min l_min '
                     f'{float(lmin[lmin > 0].min()) if (lmin > 0).any() else 0:.3g}; '
                     f'{int(dead.sum())} dead samples')
    return (err_valid, err_all)
