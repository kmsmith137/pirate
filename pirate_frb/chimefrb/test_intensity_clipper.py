"""Randomized unit tests for GpuIntensityClipper.

Dispatched from ``python -m pirate_frb test --cfrb``.

THE STATISTIC COMES FROM THE GPU, THE CLIP COMES FROM NUMPY. That is the central move
here, and it is borrowed from the old code's own unit test
(rf_kernels/test-intensity-clipper.cpp) rather than invented. That test does NOT compare
against an independent end-to-end reference: it runs the production weighted_mean_rms
kernel -- the same one the clipper uses internally -- and references only the final clip,
twice, with sigma perturbed either way.

The reason is that the production clipper runs nine rounds of refinement. After nine
rounds, a single sample that lands on the other side of a threshold in float32 than in
float64 has moved everything downstream: comparing two full refinement chains is a coin
flip, not a test (vibe_coded/test_wrms_kernel.py's docstring has the measured numbers). Feeding both sides
the same (mean, var) removes the amplification entirely, and the statistic is not left
untested -- vibe_coded/test_wrms_kernel.py tests it, with its own induction.

Rebuilding the clipper's internal pipeline from public pieces is also a real test in its
own right: it asserts that the class wires GpuWiDownsamplingKernel ->
GpuWiDownsamplingKernel(transpose) -> GpuWrmsKernel together the way its header says it
does, which is where an axis or transpose bug would live. At (Df, Dt) = (1, 1) the clipper
transposes the intensity and the bits of the RFI mask with a kernel of its own; the rebuild
transposes them in numpy instead, so that the kernel is checked independently.

The clipper takes an RFI mask (a set bit is a good sample), and the numpy reference takes
float32 weights: the comparisons give it weight 1 at a good sample and 0 at a masked one, and
read the clipper's output mask as weights in the same way.

The end-to-end comparison against the float64 ReferenceIntensityClipper is confined to
niter=1, where there are no refinements and nothing can amplify. That is what checks the
downsample, the statistic and the axis reshaping as a unit rather than only as a claim.

WHAT THIS FILE CANNOT ESTABLISH: the numpy reference and the CUDA kernel were written
from one reading of the old code, so a shared misreading would pass everything here. That
is what misc/chimefrb/spot_checks/rfi_intensity_clipper/ is for.
"""

import numpy as np

from . import GpuIntensityClipper, ReferenceIntensityClipper
from ..vibe_coded import GpuWiDownsamplingKernel, GpuWrmsKernel
from .ReferenceIntensityClipper import intensity_clip
from ..vibe_coded.test_wrms_kernel import EPS32, MARGIN
from ..utils import atomic_print
from ..vibe_coded.testutils import (default_rng as _default_rng, assert_same_bits, fill_masked_samples, make_context, plant_degenerate_rows,
                                    random_wi_pair, make_params, make_plan)
from .testutils import random_good
from ..vibe_coded.utils import pack_rfi_mask, unpack_rfi_mask


WARP_COUNTS = [4, 8, 16, 32]

# The four distinct intensity_clippers in the production RFI config. Note that iter_sigma
# is 3, not 5, for the (2,16) pair: the two thresholds are different numbers, and a test
# that always drew them equal could not see a kernel that confused them.
PRODUCTION_CONFIGS = [
    ('freq', 1, 1),
    ('time', 1, 1),
    ('none', 2, 16),
    ('freq', 2, 16),
]

# The bracket on the final clip, in relative units of sigma: how much roundoff we accept
# in |I_ds - mean| vs sigma*rms before calling a disagreement real. This is the number the
# old code's unit test chose for the same comparison, and it is the right one when both
# sides are handed the SAME (mean, var), which is check 1 below. The end-to-end comparison
# needs a wider and data-dependent bracket -- see _sigma_bracket().
SIGMA_BRACKET = 1.0e-4

# The bracket on the variance-validity cutoffs. A row whose variance is rejected loses ALL
# of its weights, so the decision has a large blast radius and cannot be left to a
# tolerance. 1.5 rejects more variances (clips more), 0.5 fewer.
EPS_HI, EPS_LO = 1.5, 0.5

# GpuWrmsKernel switches from its shared-memory kernel to its global-memory one when a row stops
# fitting in shared memory. Asked for rather than recomputed, so that the test cannot drift
# from the kernel's own idea of where the boundary is.
L_SHARED_MAX = GpuWrmsKernel.max_shared_L()


def random_config(rng):
    """Draw (axis, Df, Dt, niter, sigma, iter_sigma, two_pass, warps_per_block)."""

    if rng.uniform() < 0.5:
        (axis, Df, Dt) = PRODUCTION_CONFIGS[int(rng.integers(len(PRODUCTION_CONFIGS)))]
    else:
        axis = ['freq', 'time', 'none'][int(rng.integers(3))]
        # Nothing requires Df or Dt to be a power of two, so draw some that are not. Dt = 3 and 5
        # are drawn more often, since a cell can then cross a word boundary of a bit-packed RFI
        # mask (32 samples per word).
        Df = int(rng.choice([1, 1, 2, 3, 4]))
        Dt = int(rng.choice([1, 1, 2, 3, 3, 5, 5, 8, 16]))

    # niter=1 is the base case, where the end-to-end comparison runs; 9 is production. The
    # small values in between keep the (Df,Dt) and axis plumbing honest at more than one
    # refinement count without costing much.
    niter = int(rng.choice([1, 1, 2, 3, 9]))

    # Drawn independently, so that sigma < iter_sigma and sigma > iter_sigma both occur.
    sigma = float(rng.uniform(2.0, 6.0))
    iter_sigma = float(rng.uniform(2.0, 6.0))

    two_pass = bool(rng.integers(2))
    warps = int(rng.choice(WARP_COUNTS))

    return (axis, Df, Dt, niter, sigma, iter_sigma, two_pass, warps)


def random_geometry(rng, axis, Df, Dt):
    """Draw (B, F, nt_window) satisfying F % (32*Df) == 0 and nt_window % (32*Dt) == 0.

    Writing F_ds = 32*a and T_ds = 32*b, the statistic's row length L is 32*b for
    'time', 32*a for 'freq', and 1024*a*b for 'none'. Only the last can reach
    GpuWrmsKernel's global-memory kernel at any geometry small enough to test, so 'none'
    draws sometimes put a*b either side of the threshold on purpose: a shared-memory
    budget that forgets an allocation fails to launch only in a narrow band, which a
    uniform draw hides for a long time.
    """

    B = int(rng.integers(1, 4))

    if (axis == 'none') and (rng.uniform() < 0.25):
        ab0 = max(1, L_SHARED_MAX // 1024)      # largest a*b that still fits on-chip
        ab = int(rng.integers(max(1, ab0 - 1), ab0 + 3))
        (a, b) = (1, ab) if rng.integers(2) else (ab, 1)
    else:
        a = int(rng.integers(1, 5))
        b = int(rng.integers(1, 9))

    return (B, 32*a*Df, 32*b*Dt)


def random_arrays(rng, B, F, T):
    """Random (intensity, good), shaped (B, F, T).

    These are the float32 intensity and a bool mask (True = good data).

    Designed around the code paths rather than around realism:

      - a large per-beam offset and a Bernoulli mask, from testutils.random_wi_pair(), which
        says why the offset matters here, then mixed with testutils.random_good_samples() by
        testutils.random_good();
      - whole bad channels and whole bad time samples, which are the two RFI shapes
        'time' and 'freq' respectively exist to catch, plus isolated spikes for
        'none'. Without them a 2-6 sigma clip on clean Gaussian data masks nothing and
        the whole test is a comparison of two untouched masks;
      - a few percent of channels fully masked, constant, or near-constant at a large
        mean, which are the three ways to land on a variance-validity cutoff
        (testutils.plant_degenerate_rows()).

    Deliberately NOT included: samples placed AT a threshold. Sampling the ambiguous
    region on purpose would make the brackets straddle at a controlled rate rather than a
    negligible one, which is worse, not better.
    """

    x = random_wi_pair(rng, (B, F, T))

    for b in range(B):
        # The bad rows are kept to about 1.5% and the spikes are made much larger than
        # them, for a reason specific to 'none': its statistic is the whole plane, so
        # bad rows inflate the very rms the clip is measured against. A fraction f of
        # samples at A sigma raises the plane's rms by sqrt(1 + f*A^2), and at f = 3% and
        # A = 20 that factor is 3.5 -- enough that a 20-sigma sample is no longer an
        # outlier by the plane's own standard, and the clip fires on nothing.
        for f in rng.choice(F, size=max(1, F // 64), replace=False):
            x.intensity[b, f, :] = x.offset + 20.0 * x.scale
        for t in rng.choice(T, size=max(1, T // 64), replace=False):
            x.intensity[b, :, t] = x.offset + 20.0 * x.scale
        for _ in range(max(1, (F*T) // 500)):
            x.intensity[b, rng.integers(F), rng.integers(T)] = \
                x.offset + 40.0 * x.scale * rng.choice([-1.0, 1.0])

        plant_degenerate_rows(rng, x, F, lambda f: (b, f, slice(None)))

    return (x.intensity.astype(np.float32), random_good(rng, x.weights > 0))


def _run_gpu(cp, ic, ctx, in_i, good):
    """Run one GpuIntensityClipper on numpy inputs; returns the output mask.

    'good' is a bool mask. The output mask is returned as weights: float32, 1 at a good sample and 0 at a masked one."""

    g_i = cp.asarray(in_i)
    g_m = cp.asarray(pack_rfi_mask(good))

    ic.launch(g_i, g_m, ctx)
    ctx.ichunk += 1
    cp.cuda.get_current_stream().synchronize()

    assert_same_bits(cp.asnumpy(g_i), in_i, 'GpuIntensityClipper modified the intensity')
    return unpack_rfi_mask(cp.asnumpy(g_m)).astype(np.float32)


def _run_pipeline(cp, ic, in_i, good):
    """Rebuild the clipper's internal pipeline from public pieces.

    Returns (i_ds, mean, var) as numpy float32: the downsampled intensity the final clip
    compares against, and the statistic it thresholds with. These are bit-identical to
    what the clipper computed internally, because they are the same kernels with the same
    parameters on the same input -- which is what makes the comparison in test_intensity_clipper()
    free of the refinement amplification described in this file's docstring.
    """

    g_i = cp.asarray(in_i)
    g_m = cp.asarray(pack_rfi_mask(good))
    mean = cp.empty(ic.wrms_R, dtype=cp.float32)
    var = cp.empty(ic.wrms_R, dtype=cp.float32)
    wrms = GpuWrmsKernel(ic.wrms_L, ic.niter, ic.iter_sigma, ic.two_pass)
    (R, L) = (ic.wrms_R, ic.wrms_L)

    if (ic.Df, ic.Dt) != (1, 1):
        # The downsampler turns the mask into float32 weights: the good samples in each cell.
        ds_i = cp.empty((ic.nbeams, ic.F_ds, ic.T_ds), dtype=cp.float32)
        ds_w = cp.empty((ic.nbeams, ic.F_ds, ic.T_ds), dtype=cp.float32)
        GpuWiDownsamplingKernel(ic.Df, ic.Dt, False).launch_masked(ds_i, ds_w, g_i, g_m)
        (st_i, st_w) = (ds_i, ds_w)
        if ic.axis == 'freq':
            st_i = cp.empty((ic.nbeams, ic.T_ds, ic.F_ds), dtype=cp.float32)
            st_w = cp.empty((ic.nbeams, ic.T_ds, ic.F_ds), dtype=cp.float32)
            GpuWiDownsamplingKernel(1, 1, True).launch(st_i, st_w, ds_i, ds_w)
        wrms.launch(mean, var, st_i.reshape(R, L), st_w.reshape(R, L))
    else:
        # The intensity and the mask, transposed in numpy if axis == 'freq'.
        ds_i = g_i
        (st_i, st_m) = (g_i, g_m)
        if ic.axis == 'freq':
            st_i = cp.asarray(np.ascontiguousarray(np.swapaxes(in_i, 1, 2)))
            st_m = cp.asarray(pack_rfi_mask(np.ascontiguousarray(np.swapaxes(good, 1, 2))))
        wrms.launch_masked(mean, var, st_i.reshape(R, L), st_m.reshape(R, L // 32))

    cp.cuda.get_current_stream().synchronize()
    return (cp.asnumpy(ds_i), cp.asnumpy(mean), cp.asnumpy(var))


def _sandwich(label, got, lo, hi):
    """Require lo <= got <= hi elementwise, and say how far outside anything fell."""

    bad = (got < lo) | (got > hi)
    if bad.any():
        excursion = float(np.max(np.maximum(lo - got, got - hi)))
        raise AssertionError(f'{label}: {int(bad.sum())} of {got.size} weights outside the '
                             f'bracket, worst excursion {excursion:.3g}')


def _sigma_bracket(L, two_pass, sigma, mean, var):
    """How far apart the float32 and float64 clip thresholds can legitimately be.

    Returned as a relative perturbation of sigma, for the end-to-end comparison. A fixed
    1e-4 is NOT good enough there, and the reason is the single-pass variance.

    The mask is |I - mean| < sigma*sqrt(var), and the two sides compute (mean, var) in
    different precisions. With two_pass the disagreement is plain float32 roundoff. Without
    it, var = <I^2> - mean^2 cancels log10(mean^2/var) of float32's seven digits, and the
    error grows as sqrt(L) with the accumulated sum -- so a row with a mean 60x its rms
    has a threshold good to about three digits, not seven, and a 1e-4 bracket is an order
    of magnitude too tight. (Measured: it fails on roughly one draw in 250, always on the
    single-pass path, always with |mean|/rms in the tens.)

    The budget is test_wrms_kernel's, imported rather than restated so that the port has one
    error model rather than two. Converting it to a sigma perturbation: the threshold moves
    by sigma*eps_r, and the mean moves the compared quantity by eps_m, so the relative
    perturbation that covers both is eps_r/rms + eps_m/(sigma*rms). The max over rows is
    taken, which is bounded in practice because the variance-validity cutoff itself keeps
    |mean|/rms below about 1/sqrt(eps_3) = 92.
    """

    ok = (var > 0)
    if not ok.any():
        return SIGMA_BRACKET

    rms = np.sqrt(var[ok])
    mn = np.abs(mean[ok])

    eps_r = MARGIN * EPS32 * rms
    if not two_pass:
        eps_r = eps_r + MARGIN * EPS32 * np.sqrt(L) * mn
    eps_m = MARGIN * EPS32 * (mn + rms)

    rel = eps_r / rms + eps_m / (sigma * rms)
    return max(SIGMA_BRACKET, float(rel.max()))


def _reference_bracket(axis, sigma, Df, Dt, niter, iter_sigma, two_pass, I, W,
                       sigma_bracket, nt_window=None):
    """The float64 reference, clipping as hard as possible and as softly as possible.

    Both sharp decisions move in the same direction: a smaller sigma clips more, and a
    larger eps_multiplier rejects more variances (and a rejected variance zeroes a whole
    row). So the strict bound takes both, and the loose bound neither.
    """

    def run(s, eps):
        return ReferenceIntensityClipper(axis, s, Df, Dt, niter, iter_sigma, two_pass,
                                         nt_window=nt_window, eps_multiplier=eps).apply(I, W)

    return (run(sigma * (1.0 - sigma_bracket), EPS_HI),
            run(sigma * (1.0 + sigma_bracket), EPS_LO))


def _check_axis_argument():
    """The axis is one of three strings, in and out, and anything else is refused.

    The message says what to write. The three spellings are the whole vocabulary: the same strings
    appear in a yaml file, in C++ (axis_to_string() in ClipperAxis.hpp) and in the 'time --cfrb'
    printout, so a caller never has to convert."""

    T = 64
    for axis in ('freq', 'time', 'none'):
        ic = GpuIntensityClipper(make_params(T, 0), axis, 5.0, 1, 1, 1, 3.0, True)
        assert ic.axis == axis, f'axis={axis!r} read back as {ic.axis!r}'
        assert ic.to_yaml_dict()['axis'] == axis

    # A typo, the old uppercase spelling, and a non-string. The message names the three
    # accepted values in every case: 'FREQ' is refused on purpose (one spelling, no case
    # folding), and an integer is not an axis.
    for bad in ('freqq', 'FREQ', 'AXIS_FREQ', '', 1, None):
        try:
            GpuIntensityClipper(make_params(T, 0), bad, 5.0, 1, 1, 1, 3.0, True)
        except RuntimeError as e:
            assert "'freq', 'time' or 'none'" in str(e), f'axis={bad!r}: unhelpful message {e}'
        else:
            raise AssertionError(f'axis={bad!r} was accepted')


def test_intensity_clipper(iteration=0, rng=None, verbose=False):
    """One randomized comparison of GpuIntensityClipper against its numpy reference."""

    try:
        import cupy as cp
    except ImportError:
        if verbose:
            atomic_print('    test_intensity_clipper: cupy not available, skipped')
        return

    rng = _default_rng(rng)

    if iteration == 0:
        _check_axis_argument()

    (axis, Df, Dt, niter, sigma, iter_sigma, two_pass, warps) = random_config(rng)
    (B, F, T) = random_geometry(rng, axis, Df, Dt)
    (in_i, good) = random_arrays(rng, B, F, T)
    in_w = good.astype(np.float32)

    I64 = in_i.astype(np.float64)
    W64 = in_w.astype(np.float64)

    ic = GpuIntensityClipper(make_params(T, 0), axis, sigma, Df, Dt, niter, iter_sigma, two_pass, warps)
    ctx = make_context(ic, make_plan(B, F, F, T))
    assert (ic.nfreq_coarse == F) and (ctx.scratch_nbytes > 0)
    w_gpu = _run_gpu(cp, ic, ctx, in_i, good)

    # Check 1 (the main one): the statistic comes from the GPU, the clip from numpy.
    # Both sides start from a bit-identical (mean, var), so this works at every niter --
    # see this file's docstring for why that matters.
    (i_ds, mean, var) = _run_pipeline(cp, ic, in_i, good)

    lo = intensity_clip(i_ds, in_w, mean, var, sigma * (1.0 - SIGMA_BRACKET), axis, Df, Dt)
    hi = intensity_clip(i_ds, in_w, mean, var, sigma * (1.0 + SIGMA_BRACKET), axis, Df, Dt)
    _sandwich(f'final clip (niter={niter})', w_gpu, lo, hi)

    # Check 2: the whole transform against the float64 reference, at niter=1 only. This is
    # what validates the downsample, the statistic and the axis reshaping as a unit; it is
    # confined to niter=1 because bracketing does not propagate through refinements.
    if niter == 1:
        (ic1, ctx1, w1, m1, v1) = (ic, ctx, w_gpu, mean, var)
    else:
        ic1 = GpuIntensityClipper(make_params(T, 0), axis, sigma, Df, Dt, 1, iter_sigma, two_pass, warps)
        ctx1 = make_context(ic1, make_plan(B, F, F, T))
        w1 = _run_gpu(cp, ic1, ctx1, in_i, good)
        (_, m1, v1) = _run_pipeline(cp, ic1, in_i, good)

    sb = _sigma_bracket(ic1.wrms_L, two_pass, sigma, m1, v1)
    (r_lo, r_hi) = _reference_bracket(axis, sigma, Df, Dt, 1, iter_sigma, two_pass,
                                      I64, W64, sb)
    _sandwich('end-to-end (niter=1)', w1, r_lo, r_hi)

    # Structural check 1: 'freq' equals 'time' on the transposed input, BITWISE.
    # The FREQ path transposes and then reduces rows, which is the same kernel on the same
    # values in the same order as the TIME path on pre-transposed input, so there is no
    # roundoff to allow for -- provided the clipper's own transpose (clipper_transpose_kernel)
    # copies the intensity and the mask bits through exactly, which it does. This is the cheapest strong check on the
    # transpose plumbing, and it needs no reference at all.
    if (Df == 1) and (Dt == 1) and (axis == 'freq'):
        ic_t = GpuIntensityClipper(make_params(F, 0), 'time', sigma, 1, 1, niter, iter_sigma, two_pass, warps)
        ctx_t = make_context(ic_t, make_plan(B, T, T, F))
        w_t = _run_gpu(cp, ic_t, ctx_t, np.ascontiguousarray(np.swapaxes(in_i, 1, 2)),
                       np.ascontiguousarray(np.swapaxes(good, 1, 2)))
        assert np.array_equal(np.swapaxes(w_t, 1, 2), w_gpu), \
            "axis 'freq' disagrees with 'time' on the transposed input"

    # Structural check 2: the mask is constant within a (Df, Dt) cell. Either all of a
    # cell's samples are masked, or none of them changed. This is the direct test of the
    # kernel's Df/Dt write loop -- an off-by-one in it, or a cell that crosses a word of the
    # mask and is cleared in one word only, fails here immediately.
    wg = w_gpu.reshape(B, F//Df, Df, T//Dt, Dt)
    wi = in_w.reshape(B, F//Df, Df, T//Dt, Dt)
    cell_zero = (wg == 0).all(axis=(2, 4))
    cell_same = (wg == wi).all(axis=(2, 4))
    assert (cell_zero | cell_same).all(), \
        'a (Df,Dt) cell was partially masked; the clip must zero a cell as a unit'

    # Structural check 3: warps_per_block is a performance knob, and must not change the
    # answer. Bitwise, and safe at any niter -- unlike GpuWrmsKernel's threads_per_block, this
    # knob changes nothing inside the statistic.
    for w2 in WARP_COUNTS:
        if w2 == warps:
            continue
        ic2 = GpuIntensityClipper(make_params(T, 0), axis, sigma, Df, Dt, niter, iter_sigma, two_pass, w2)
        ctx2 = make_context(ic2, make_plan(B, F, F, T))
        assert np.array_equal(_run_gpu(cp, ic2, ctx2, in_i, good), w_gpu), \
            f'warps_per_block {warps} vs {w2}: different result'

    # Structural check 4: determinism. Catches races and uninitialized scratch.
    assert np.array_equal(_run_gpu(cp, ic, ctx, in_i, good), w_gpu), \
        'GpuIntensityClipper is not deterministic'

    # Structural check 5: a bit of the mask is only ever cleared, never set.
    assert np.all(w_gpu <= in_w), 'a masked sample became good'

    # Structural check 6: the intensity at a masked sample is unused, whatever it holds: NaN,
    # infinities and large numbers (testutils.fill_masked_samples()).
    junk = fill_masked_samples(rng, in_i, good)
    assert np.array_equal(_run_gpu(cp, ic, ctx, junk, good), w_gpu), \
        'the intensity at a masked sample changed the result'

    # Structural check 7: B is a spectator. The only axis we added ourselves, and the
    # check is nearly free.
    if B > 1:
        ic1b = GpuIntensityClipper(make_params(T, 0), axis, sigma, Df, Dt, niter, iter_sigma, two_pass, warps)
        ctx1b = make_context(ic1b, make_plan(1, F, F, T))
        for b in range(B):
            w_b = _run_gpu(cp, ic1b, ctx1b, in_i[b:b+1], good[b:b+1])
            assert np.array_equal(w_b[0], w_gpu[b]), f'beam {b} depends on the other beams'

    # Structural check 8: the reference's T = N*nt_window really is N independent calls.
    # This is what pins down the semantics of the generalization GpuIntensityClipper has
    # not implemented (see "THE WINDOW" in IntensityClipper.hpp), so that extending
    # the GPU side later means matching a tested reference rather than re-deriving the
    # answer. Run on a fraction of draws: it costs two more float64 reference runs on
    # twice the data.
    if rng.uniform() < 0.25:
        (j_i, j_good) = random_arrays(rng, B, F, T)
        big_i = np.concatenate([in_i, j_i], axis=2)
        big_w = np.concatenate([in_w, j_good.astype(np.float32)], axis=2)

        w2 = _run_gpu(cp, ic1, ctx1, j_i, j_good)
        (_, m2, v2) = _run_pipeline(cp, ic1, j_i, j_good)
        sb2 = max(sb, _sigma_bracket(ic1.wrms_L, two_pass, sigma, m2, v2))

        (c_lo, c_hi) = _reference_bracket(axis, sigma, Df, Dt, 1, iter_sigma, two_pass,
                                          big_i.astype(np.float64), big_w.astype(np.float64),
                                          sb2, nt_window=T)
        _sandwich('reference with 2 windows vs 2 GPU calls', np.concatenate([w1, w2], axis=2),
                  c_lo, c_hi)

    if verbose:
        nmask = int(np.sum((w_gpu == 0) & (in_w != 0)))
        path = 'shared' if (ic.wrms_L <= L_SHARED_MAX) else 'global'
        atomic_print(f'    test_intensity_clipper(axis={ic.axis}, (Df,Dt)=({Df},{Dt}),'
                     f' (B,F,T)=({B},{F},{T}), niter={niter}, two_pass={two_pass},'
                     f' warps={warps}, {path}): {nmask} of {int(good.sum())} good samples clipped')
