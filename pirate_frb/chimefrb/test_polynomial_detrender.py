"""Randomized unit tests for GpuPolynomialDetrender.

The data generators are shared with misc/chimefrb/spot_checks/rfi_polynomial_detrender/.

Dispatched from ``python -m pirate_frb test --cfrb``.

The GPU port is checked against ReferencePolynomialDetrender, a numpy transcription of
the old kernel, on the mask patterns the real pipeline produces. The port takes an RFI mask
with nfreq_coarse channels, each covering r = nfreq/nfreq_coarse channels of the intensity (r is
drawn from 1, 2, 3 and 16), and the reference takes float32 weights: it gets weight 1 at a
good sample and 0 at a masked one, repeated over the r channels.

The transform's main behaviour is its conditioning GATE (see the reference's class
docstring): at the production setting it masks any row whose good samples form a contiguous
run shorter than about half the window, and leaves that row's intensity alone. The gate depends
on the mask alone, so it is decided once per row of the mask. So the masks drawn here are
dominated by contiguous good runs of 30-90% of the window, which straddle the gate for every
degree, and the gate decision is checked first, as a sandwich: a row the float64 reference
puts clearly on one side must land there on the GPU, and only rows within a roundoff band of
the threshold may go either way (GATE_BAND). In half of the draws, epsilon is the smallest
pivot of one of the rows, so that such rows occur. The fitted polynomial is then compared on
rows both sides let through.

Beyond the float comparison, several properties hold BITWISE and are asserted as such:
run-to-run reproducibility; ``warps_per_block`` is a pure occupancy knob; the r channels that
share a mask channel are fit exactly as if each had a mask channel of its own (the same
transform at r = 1 with the mask repeated), which pins down the rows near the threshold too;
rows are independent of each other and of which window they sit in; and the intensity at a
masked sample (NaN, infinities, large numbers) changes nothing at a good sample.

WHAT THIS FILE CANNOT ESTABLISH: a misreading of the old kernel would pass every check
here, since the reference and the port were written from the same reading -- and the
gate has no reference implementation in the old code at all. The spot check
misc/chimefrb/spot_checks/rfi_polynomial_detrender/ runs the old code itself.
"""

import numpy as np

from . import GpuPolynomialDetrender
from .ReferencePolynomialDetrender import (ReferencePolynomialDetrender, legendre, z_grid)
from ..utils import atomic_print
from ..vibe_coded.testutils import (BASE_KINDS, default_rng as _default_rng, fill_masked_samples, make_context, random_good_samples,
                                    random_weight_base, make_params, make_plan)
from ..vibe_coded.utils import pack_rfi_mask, unpack_rfi_mask


# The production chain's three instances are one configuration, (polydeg, epsilon,
# nt_window). The port sees it with a {0,1} mask. The old code saw it with count-valued weights
# in the 16x-downsampled sub-pipelines, and the spot check draws those too. Drawn often, so a
# run spends its iterations where the port will.
PRODUCTION_CONFIGS = [(4, 0.01, 1024, 'counts'), (4, 0.01, 1024, 'binary')]

# Per-row weight patterns; see weight_row(). The GPU port is tested on the BINARY_KINDS only,
# the patterns that an RFI mask can express.
WEIGHT_KINDS = ['ones', 'binary', 'counts', 'continuous', 'live_run', 'gap', 'sparse', 'zero']
BINARY_KINDS = ['ones', 'binary', 'live_run', 'gap', 'sparse', 'zero']

WARP_COUNTS = [4, 8, 16]

# The gate's roundoff band. The old gate fails a row at the first pivot j whose ratio
# pivot_j is not > epsilon (ReferencePolynomialDetrender.gate_pivots). A float32
# implementation is held to that decision only where the float64 reference puts the pivot
# clearly on one side: with, per pivot,
#
#     band_j = GATE_BAND * epsilon  +  GATE_BAND_MACH * eps_mach / lambda_min(A_j),
#
# A_j the leading j x j block of the equilibrated normal matrix
# (ReferencePolynomialDetrender.gate_error_scales), a row with SOME pivot_j < epsilon - band_j
# must be masked by the kernel, a row with EVERY pivot_j > epsilon + band_j must not be, and
# any other row may go either way. Two terms because float32 error in a pivot has two
# sources. The pivot is the difference 1 - sum_k L_jk^2, which near the threshold is a small
# fraction of its terms, so the roundoff in the accumulated normal matrix (about
# sqrt(n)*eps_mach relative) is amplified by the cancellation -- to a few 1e-4 relative at
# n = 1024 and epsilon = 0.01, an order of magnitude under the first term. And pivot j is
# the Schur complement of A_j, whose sensitivity to roundoff in the matrix is 1/lambda_min(A_j)
# (see gate_error_scales): after a run of small pivots it can be thousands of eps_mach,
# however small epsilon is, so no relative band can cover it. MEASURED against the kernel's
# own gate, at the exact float32 epsilon where each row flips, on 7200 rows of the masks drawn
# here (300 at each of degrees 1-8 and 64, 256 and 1024 samples, with the smallest pivot in
# the range of epsilon drawn here): the error in the deciding pivot, in units of
# eps_mach / lambda_min, has median 0.13, p99 1.9 and maximum 2.8, and no row violates the
# bracket at a second-term constant of 2.8 with no first term, or of 0.14 with GATE_BAND as
# set. (The form sum_{k<j} 1/pivot_k in place of 1/lambda_min(A_j) would need 41.)
# GATE_BAND_MACH = 16 is 5.7x above the first of these; the spot check holds the old code,
# float32 and unequilibrated, to the same bracket. At the production configuration, for the
# deciding pivot of a live run near the crossing, the second term is 1e-4 to a few 1e-3
# against a first term of 2e-4: a live run lands in the band when its length is within a few
# samples of the crossing (a few tens for a run at an end of the window). At small epsilon and
# high degree, where float32 cannot decide, half of a draw's rows can. The coverage report
# tracks the band fraction. Same construction as stage2_bracket() in test_std_dev_clipper.py:
# a bracket, because the old code is float32 too.
GATE_BAND = 0.02
GATE_BAND_MACH = 16.0


def gate_bracket(ref, weights):
    """Booleans (surely_masked, surely_passed, in_band) per row of the reference's axis.

    See GATE_BAND. A row with NaN weights counts as surely masked, which is what both
    codes do with it.
    """
    piv = ref.gate_pivots(weights)                                  # (..., N)
    scale = ref.gate_error_scales(weights)                          # (..., N)
    with np.errstate(invalid='ignore', over='ignore'):
        band = GATE_BAND * ref.epsilon + GATE_BAND_MACH * np.finfo(np.float32).eps * scale
        surely_masked = np.any(~(piv >= ref.epsilon - band), axis=-1)
        surely_passed = np.all(piv > ref.epsilon + band, axis=-1)
    return (surely_masked, surely_passed, ~surely_masked & ~surely_passed)


# Tolerances for the float comparison of the fitted polynomial, per row, with 'scale' the
# max |intensity| over the row's weighted samples and (rmin, lmin) from
# ReferencePolynomialDetrender.conditioning():
#
#     at weighted samples:  |gpu - reference|  <=  TOL_WEIGHTED * eps_mach * scale / rmin
#     at every sample:      |gpu - reference|  <=  TOL_ALL      * eps_mach * scale / lmin
#
# The same two-regime form as test_spline_detrender.py: at a weighted sample the float32
# error is the accumulation plus an equilibrated solve whose error is of order
# eps_mach / rmin -- and here the gate GUARANTEES rmin > epsilon on every row compared, so
# the first bound is at worst eps_mach * scale / epsilon. At a sample without weight the
# polynomial is extrapolated across a gap or beyond a live run, in the directions the
# pivots see least, where the coefficient error is of order eps_mach / lmin.
#
# MEASURED over 4000 random draws (3929 with a row to compare), production configuration
# included, in these units:
#
#     weighted (/ rmin):   median 4.6   p90 9.3   max 35
#     all      (/ lmin):   median 3.5   p90 6.0   max 22
#
# with the ten largest weighted-sample cases at degree 7 or 8, where the coefficient error
# compounds through the small pivots exactly as the gate statistic does (see GATE_BAND) and
# so outruns the single 1/rmin factor, and the seven largest all-samples cases at degree 1;
# at the production configuration the worst draw was 10 on the all-samples bound and 15 on
# the weighted one (11 and 17 with epsilon moved to a pivot). The tolerances sit 3.7x and
# 2.9x above the observed maxima; a basis, grid or gate error shows up at 1e3 and beyond, so
# the margin costs no detection power.
TOL_WEIGHTED = 128.0
TOL_ALL = 64.0


def random_config(rng, binary=False):
    """Draw (polydeg, epsilon, nt_window, weight kind, warps_per_block).

    Production values 40% of the time; otherwise polydeg 0..8, epsilon log-uniform over
    1e-4..0.3, nt_window a multiple of 64 from 64 to 1024 (log-uniform, so short windows --
    where a warp's lanes hold two or four samples each -- are common). A weight kind of
    None means "mix the patterns per row" (random_weights()); the production draws pin
    their own, which is 'binary' if 'binary' is True (the weights an RFI mask can express).
    """
    W = int(rng.choice(WARP_COUNTS))
    if rng.uniform() < 0.4:
        (polydeg, epsilon, nt_window, kind) = PRODUCTION_CONFIGS[rng.integers(len(PRODUCTION_CONFIGS))]
        return (polydeg, epsilon, nt_window, ('binary' if binary else kind), W)

    polydeg = int(rng.integers(0, 9))
    epsilon = float(10.0 ** rng.uniform(-4.0, np.log10(0.3)))
    nt_window = 64 * int(np.exp(rng.uniform(0.0, np.log(16.0))) + 0.5)
    nt_window = int(np.clip(nt_window, 64, 1024))
    return (polydeg, epsilon, nt_window, None, W)


def random_geometry(rng):
    """Draw (M, nfreq, nwindow): rows are independent, so nfreq stays small."""
    M = int(rng.integers(1, 4))
    nfreq = int(rng.integers(1, 49))
    nwindow = int(rng.integers(1, 4))
    return (M, nfreq, nwindow)


def weight_row(rng, n, N, kind, base=None, binary=False):
    """One row of n weights, float64, of the given kind. N = polydeg + 1.

      ones         every weight 1
      binary       Bernoulli {0,1} at a per-row rate in [0.3, 1] (a clipper's mask)
      counts       integers 0..16, Binomial(16, p) (16x-downsampled clipper output)
      continuous   uniform in [0, 2] (nothing in the pipeline makes these; they pin the
                   weighted fit)
      live_run     one of the above with all weight OUTSIDE a contiguous run of length
                   0.3-0.9 n set to zero, so the weighted samples ARE that run: the
                   production mask geometry, and the pattern that straddles the gate (a
                   run of about half the window at degree 4)
      gap          ones or binary with an interior zero gap of 0.3-0.8 n and data on both
                   sides: usually passes the gate, and makes the fit extrapolate
      sparse       k isolated weighted samples, k in 1..N+3: exactly singular for k <= N-1
      zero         no weight: pivot 0 fails, the row is left untouched

    'base' names the pattern under a live run or gap ('ones', 'binary', 'counts' or
    'continuous'); by default one is drawn at random, from the first two if 'binary' is True.
    With 'binary', the weights of 'sparse' are 1, so that every weight is 0 or 1.
    """
    if kind == 'zero':
        return np.zeros(n)
    if kind == 'sparse':
        k = int(rng.integers(1, min(N + 3, n) + 1))
        c = np.zeros(n)
        c[rng.choice(n, k, replace=False)] = 1.0 if binary else rng.uniform(0.5, 16.0, size=k)
        return c

    if kind in ('ones', 'binary', 'counts', 'continuous'):
        base = kind
    elif base is None:
        bases = ['ones', 'binary'] if binary else ['ones', 'binary', 'counts', 'continuous']
        base = bases[int(rng.integers(len(bases)))]
    c = random_weight_base(rng, n, base)

    if kind == 'live_run':
        L = max(1, int(round(rng.uniform(0.3, 0.9) * n)))
        lo = int(rng.integers(0, n - L + 1))
        c[:lo] = 0.0
        c[lo+L:] = 0.0
    elif kind == 'gap':
        g = int(round(rng.uniform(0.3, 0.8) * n))
        g = int(np.clip(g, 1, max(1, n - 2)))
        lo = int(rng.integers(1, max(2, n - g)))
        c[lo:lo+g] = 0.0
    return c


def random_weights(rng, ref, shape, kind=None, binary=False):
    """(M, F, T) float32 weights, one pattern per row of the reference's axis.

    kind=None mixes the families with the probabilities below. A fixed kind (the
    production draws) uses that family, with one row in three reduced to a live run: the
    chain's clippers flag in runs, and without them the production configuration would
    never reach the gate (a Bernoulli or Binomial mask alone does not trip it). With
    'binary', every weight is 0 or 1 (see weight_row()), and the mix leaves out 'counts' and
    'continuous'.
    """
    probs = {'ones': 0.10, 'binary': 0.15, 'counts': 0.15, 'continuous': 0.10,
             'live_run': 0.25, 'gap': 0.10, 'sparse': 0.10, 'zero': 0.05}
    if binary:
        probs = {k: p for (k, p) in probs.items() if (k in BINARY_KINDS)}
    kinds = list(probs.keys())
    pk = np.array(list(probs.values()))
    pk = pk / pk.sum()

    rows = ref._rows(np.zeros(shape))
    (K, n) = rows.shape
    w = np.empty((K, n))
    for k in range(K):
        if kind is None:
            w[k] = weight_row(rng, n, ref.N, kinds[rng.choice(len(kinds), p=pk)], binary=binary)
        elif rng.uniform() < 1.0 / 3.0:
            # 'kind' can serve as the base under the run only if it names a family; when a
            # caller asks for a structural kind outright, let weight_row() draw the base.
            w[k] = weight_row(rng, n, ref.N, 'live_run',
                              base=(kind if (kind in BASE_KINDS) else None), binary=binary)
        else:
            w[k] = weight_row(rng, n, ref.N, kind, binary=binary)
    return ref._unrows(w, shape).astype(np.float32)


def random_noise_level(rng):
    """The noise level for random_intensity(): zero one draw in ten, unity otherwise.

    Its own function, rather than a line in the test, so that 'dev coverage' can sample the
    rate without allocating an intensity array (notes/unit_tests.md item 8). A zero level
    turns the reference comparison into a nulling test: the fit recovers the planted
    polynomial exactly, so any residual is the port's own error rather than noise.
    """
    return 0.0 if (rng.uniform() < 0.1) else 1.0


def random_intensity(rng, ref, shape, noise=1.0):
    """(M, F, T) float32: per row, a polynomial in the fit's span plus Gaussian noise.

    Legendre coefficients of order 100 (constant term) and 30 (the rest), so the fitted
    values are O(100) and a relative comparison means something. With noise = 0 the
    reference comparison becomes a nulling test.
    """
    rows = ref._rows(np.zeros(shape))
    (K, n) = rows.shape
    coeffs = 30.0 * rng.standard_normal((K, ref.N))
    coeffs[:, 0] += 100.0
    base = coeffs @ legendre(ref.N, z_grid(n))
    base += noise * rng.standard_normal(base.shape)
    return ref._unrows(base, shape).astype(np.float32)


def inject_nans(rng, ref, intensity, good):
    """A copy of 'intensity', with junk planted at the masked samples, and rarely a NaN at a good one.

    The junk is values that must not reach a good sample. The NaN at a good sample is in one row.

    'good' is a bool array of the shape of the intensity: the mask, at the intensity's
    resolution. Returns ``(intensity, junk, rows_nan)``: ``junk`` is a boolean array over
    samples, the masked samples given NaN, an infinity or a large number
    (testutils.fill_masked_samples(); the case the port handles differently from the old code,
    which is why it is planted often); ``rows_nan`` is a per-row boolean (reference
    _row_shape) marking the row given a NaN intensity at a GOOD sample.
    """
    rshape = ref._row_shape(intensity.shape)
    rows_nan = np.zeros(rshape, dtype=bool)
    junk = np.zeros(intensity.shape, dtype=bool)

    if rng.uniform() < 0.5:
        intensity = fill_masked_samples(rng, intensity, good)
        junk = ~good
    else:
        intensity = intensity.copy()

    if rng.uniform() < 0.1:
        r = tuple(int(rng.integers(s)) for s in rshape)
        rows_i = ref._rows(intensity).reshape(rshape + (-1,))
        rows_g = ref._rows(good).reshape(rshape + (-1,))
        cand = np.nonzero(rows_g[r])[0]
        if cand.size:
            rows_i[r + (int(rng.choice(cand)),)] = np.nan
            rows_nan[r] = True
            intensity = ref._unrows(rows_i.reshape(-1, rows_i.shape[-1]), intensity.shape).astype(np.float32)

    return (intensity, junk, rows_nan)


def _same(a, b):
    """Elementwise bitwise-style equality, with NaN equal to NaN."""
    return (a == b) | (np.isnan(a) & np.isnan(b))


def _run_gpu(cp, det, ctx, intensity, good):
    """Run one GpuPolynomialDetrender on numpy inputs, and return (intensity, good) after the launch.

    'good' is a bool mask with det.nfreq_coarse channels."""
    gi = cp.asarray(intensity)          # copies: the kernel works in place on both
    gm = cp.asarray(pack_rfi_mask(good))
    det.launch(gi, gm, ctx)
    ctx.ichunk += 1
    cp.cuda.get_current_stream().synchronize()
    return (cp.asnumpy(gi), unpack_rfi_mask(cp.asnumpy(gm)))


def random_geometry_r(rng):
    """Draw (M, nfreq, nfreq_coarse, nwindow), with r = nfreq/nfreq_coarse in {1, 2, 3, 16}."""
    (M, nfreq_coarse, nwindow) = random_geometry(rng)
    r = int(rng.choice([1, 2, 3, 16]))
    return (M, r * nfreq_coarse, nfreq_coarse, nwindow)


def epsilon_at_threshold(rng, ref, good):
    """The smallest gate pivot of a random row of 'good' (computed in float64).

    Returns None if no row has one in (1e-4, 0.9). With this epsilon, the row is decided by float32
    roundoff."""
    pivots = ref.gate_pivots(good.astype(np.float32)).min(axis=-1)
    pivots = pivots[(pivots > 1.0e-4) & (pivots < 0.9)]
    return float(rng.choice(pivots)) if (len(pivots) > 0) else None


def test_polynomial_detrender(iteration=0, rng=None, verbose=False):
    """One randomized comparison of GpuPolynomialDetrender against ReferencePolynomialDetrender."""

    try:
        import cupy as cp
    except ImportError:
        if verbose:
            atomic_print('    test_polynomial_detrender: cupy not available, skipped')
        return

    rng = _default_rng(rng)

    (polydeg, epsilon, nt_window, kind, W) = random_config(rng, binary=True)
    (M, nfreq, nfreq_coarse, nwindow) = random_geometry_r(rng)
    r = nfreq // nfreq_coarse
    T = nwindow * nt_window
    ref = ReferencePolynomialDetrender(polydeg, epsilon, nt_window)

    # A mask from the reference's patterns. In a quarter of the draws, it is also ANDed with
    # testutils.random_good_samples(): the first draw picks half of the draws, and in half of
    # those the '| True' makes the AND a no-op.
    good = random_weights(rng, ref, (M, nfreq_coarse, T), kind, binary=True) > 0
    if rng.uniform() < 0.5:
        good &= random_good_samples(rng, M, nfreq_coarse, T) | (rng.uniform() < 0.5)

    at_threshold = (rng.uniform() < 0.5)
    if at_threshold:
        e = epsilon_at_threshold(rng, ref, good)
        (epsilon, at_threshold) = (epsilon, False) if (e is None) else (e, True)
        ref = ReferencePolynomialDetrender(polydeg, epsilon, nt_window)

    fine = np.repeat(good, r, axis=1)                       # the mask at the intensity's resolution
    noise = random_noise_level(rng)
    clean = random_intensity(rng, ref, (M, nfreq, T), noise)
    (intensity, junk, rows_nan) = inject_nans(rng, ref, clean, fine)
    tag = (f'(polydeg={polydeg}, epsilon={epsilon:.6g}, nt_window={nt_window}, kind={kind}, W={W},'
           f' M={M}, nfreq={nfreq}, nfreq_coarse={nfreq_coarse}, nwindow={nwindow}, at_threshold={at_threshold})')

    det = GpuPolynomialDetrender(make_params(T, 0), polydeg, epsilon, nt_window, W)
    ctx = make_context(det, make_plan(M, nfreq, nfreq_coarse, T))
    assert ctx.scratch_nbytes > 0
    (gi, good_out) = _run_gpu(cp, det, ctx, intensity, good)

    def rows(a):
        return a.reshape(a.shape[0], a.shape[1], nwindow, nt_window)

    # ---- The gate, as a sandwich (see GATE_BAND), per row of the mask.
    (surely_masked, surely_passed, in_band) = gate_bracket(ref, good.astype(np.float32))

    gpu_masked = ~rows(good_out).any(axis=3)                            # (M, nfreq_coarse, nwindow)
    gpu_same = (rows(good_out) == rows(good)).all(axis=3)
    i_same = _same(rows(gi), rows(intensity)).all(axis=3)              # (M, nfreq, nwindow)
    i_same_all = i_same.reshape(M, nfreq_coarse, r, nwindow).all(axis=2)

    assert not (good_out & ~good).any(), f'a masked sample became good {tag}'
    assert (gpu_masked | gpu_same).all(), f'a row of the mask is neither cleanly masked nor unchanged {tag}'
    assert i_same_all[gpu_masked & good.reshape(M, nfreq_coarse, nwindow, nt_window).any(axis=3)].all(), \
        f'the intensity of a row that the gate masked was modified {tag}'
    assert gpu_masked[surely_masked].all(), f'a row the gate must fail was not masked {tag}'
    assert gpu_same[surely_passed].all(), f'a row the gate must pass was masked {tag}'

    # ---- The fit, on rows both sides let through, excluding the row with a NaN at a good
    # sample. The reference gets the mask as weights, at the intensity's resolution.
    weights = fine.astype(np.float32)
    passed = np.repeat(surely_passed, r, axis=1) & ~rows_nan            # (M, nfreq, nwindow)
    (rmin, lmin) = (np.repeat(x, r, axis=1) for x in ref.conditioning(good.astype(np.float32)))
    # (The reference multiplies an infinity at a masked sample by zero before it selects, and a
    # junk sample of a fitted row is junk minus the fit: harmless warnings, silenced here.)
    with np.errstate(invalid='ignore', over='ignore'):
        model = ref.fit(intensity, weights)
        resid = intensity.astype(np.float64) - model
        diff = np.abs(rows(gi).astype(np.float64) - rows(resid))       # (M, nfreq, nwindow, n)
    eps32 = np.finfo(np.float32).eps
    err_w = err_a = 0.0
    if passed.any():
        valid = rows(fine)
        absi = np.where(valid, np.abs(rows(intensity)), 0.0)
        scale = absi.max(axis=3)
        scale = np.where(scale > 0, scale, 1.0)
        bw = (eps32 * scale / np.where(rmin > 0, rmin, 1.0))[..., None]
        ba = (eps32 * scale / np.where(lmin > 0, lmin, 1.0))[..., None]
        sel = passed[..., None] & ~rows(junk)
        ew = np.where(sel & valid, diff / bw, 0.0)
        ea = np.where(sel, diff / ba, 0.0)
        err_w = float(np.nanmax(ew))
        err_a = float(np.nanmax(ea))
        assert np.isfinite(rows(gi)[sel]).all(), f'non-finite output on a clean row {tag}'
        assert err_w <= TOL_WEIGHTED, f'good samples: {err_w:.3g} x eps_mach*scale/rmin {tag}'
        assert err_a <= TOL_ALL, f'all samples: {err_a:.3g} x eps_mach*scale/lmin {tag}'

    # ---- NaN at a good sample: if the row passes the gate (which never sees the intensity),
    # the whole row comes out NaN with its mask unchanged, as in the old code.
    sel = rows_nan & np.repeat(gpu_same & surely_passed, r, axis=1)
    if sel.any():
        assert np.isnan(rows(gi)[sel]).all(), f'NaN at a good sample did not give an all-NaN row {tag}'

    # ---- Run-to-run bit identity, and warps_per_block as a pure occupancy knob.
    (gi2, good2) = _run_gpu(cp, det, ctx, intensity, good)
    assert _same(gi2, gi).all() and np.array_equal(good2, good_out), f'not reproducible {tag}'
    W2 = WARP_COUNTS[(WARP_COUNTS.index(W) + 1 + int(rng.integers(3))) % len(WARP_COUNTS)]
    det2 = GpuPolynomialDetrender(make_params(T, 0), polydeg, epsilon, nt_window, W2)
    ctx2 = make_context(det2, make_plan(M, nfreq, nfreq_coarse, T))
    (gi2, good2) = _run_gpu(cp, det2, ctx2, intensity, good)
    assert _same(gi2, gi).all() and np.array_equal(good2, good_out), f'warps_per_block {W} vs {W2} differ {tag}'

    # ---- The r channels that share a mask channel are fit exactly as if each had a mask channel
    # of its own. This holds bit for bit, near the threshold of the gate too.
    if r > 1:
        det1 = GpuPolynomialDetrender(make_params(T, 0), polydeg, epsilon, nt_window, W)
        ctx1 = make_context(det1, make_plan(M, nfreq, nfreq, T))
        (gi2, good2) = _run_gpu(cp, det1, ctx1, intensity, fine)
        assert _same(gi2, gi).all(), f'the intensity at r={r} differs from r=1 with the mask repeated {tag}'
        assert np.array_equal(good2, np.repeat(good_out, r, axis=1)), \
            f'the mask at r={r} differs from r=1 with the mask repeated {tag}'

    # ---- Rows are spectators of one another: permute the (beam, mask channel) rows, with their r
    # channels of intensity, and the beam axis is just more rows.
    perm = rng.permutation(M * nfreq_coarse)
    fperm = (r * perm[:, None] + np.arange(r)).reshape(-1)
    flat_i = np.ascontiguousarray(intensity.reshape(M * nfreq, T)[fperm][None])
    flat_g = np.ascontiguousarray(good.reshape(M * nfreq_coarse, T)[perm][None])
    det_flat = GpuPolynomialDetrender(make_params(T, 0), polydeg, epsilon, nt_window, W)
    ctx_flat = make_context(det_flat, make_plan(1, M * nfreq, M * nfreq_coarse, T))
    (gi2, good2) = _run_gpu(cp, det_flat, ctx_flat, flat_i, flat_g)
    assert _same(gi2[0], gi.reshape(M * nfreq, T)[fperm]).all() and \
        np.array_equal(good2[0], good_out.reshape(M * nfreq_coarse, T)[perm]), f'rows are not independent {tag}'

    # ---- Windows are independent: the first window alone gives the same answer.
    if nwindow > 1:
        det_w0 = GpuPolynomialDetrender(make_params(nt_window, 0), polydeg, epsilon, nt_window, W)
        ctx_w0 = make_context(det_w0, make_plan(M, nfreq, nfreq_coarse, nt_window))
        (gi2, good2) = _run_gpu(cp, det_w0, ctx_w0, np.ascontiguousarray(intensity[:, :, :nt_window]),
                                np.ascontiguousarray(good[:, :, :nt_window]))
        assert _same(gi2, gi[:, :, :nt_window]).all() and np.array_equal(good2, good_out[:, :, :nt_window]), \
            f'window 0 alone differs from window 0 of the full launch {tag}'

    # ---- The intensity at a masked sample changes nothing at a good sample (the deliberate
    # departure from the old code): put zeros there instead, and compare at the good samples.
    if junk.any():
        zeroed = np.where(junk, np.float32(0), intensity)
        (gi2, good2) = _run_gpu(cp, det, ctx, zeroed, good)
        assert _same(gi2, gi)[fine].all() and np.array_equal(good2, good_out), \
            f'the intensity at a masked sample leaked {tag}'

    if verbose:
        atomic_print(f'    test_polynomial_detrender{tag}: {int(surely_masked.sum())} rows masked,'
                     f' {int(in_band.sum())} in band, {int(surely_passed.sum())} passed; err'
                     f' {err_w:.3g} (good samples, /rmin) / {err_a:.3g} (all, /lmin) x eps_mach*scale')
    return (err_w, err_a, int(in_band.sum()))
