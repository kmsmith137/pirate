#!/usr/bin/env python3
"""Spot test: the mask filler, pirate vs rf_kernels.

Compares pirate_frb.chimefrb.ReferenceBonsaiMaskFillingKernel -- and BonsaiMaskFillingKernel, when cupy
is available, on weights 0 and 1, which its RFI mask can express -- against the AVX2 kernel of
rf_kernels::online_mask_filler, the code that bonsai runs between the RFI chain and the
dedispersion transform.

The old code runs in the form mask_fill_in_place(), which returns the filled intensity I' and
the running weight W separately. bonsai uses the product W*I', which is pirate's output. The
two old entry points are one template.

WHAT IS COMPARED, starting from a zero state, at the production parameters and at random ones:

  - the state (V, D, W) after every vbin of 32 samples (or every fourth vbin, on the GPU),
    to roundoff. The old code and the GPU are float32 and the reference is float64, so the
    tolerances are those of the unit test (pirate_frb/chimefrb/test_bonsai_mask_filling_kernel.py).
    For weights 0 and 1, the average of the weights over a vbin has no rounding. Then the old code
    and the GPU do the same float32 operations on W, and W is compared exactly. If w_clamp is
    also a power of two, then W has no rounding anywhere, and the old code is compared with
    the reference exactly.
  - the unmasked samples: I' is bit-identical to the input, and pirate's output is W*I.
  - the filled samples. The two codes have different random numbers by design, so they can
    only be compared statistically: fill / sqrt(3V) is uniform on (-1, 1) and uncorrelated,
    in both.

NOT COVERED, because the two codes differ by design: a NaN intensity under the mask (the old
V becomes NaN, and stays NaN), and a NaN or negative weight. Also not covered: the old scalar
function scalar_mask_fill_in_place(), which divides 0 by 0 in a channel that has never been
unmasked.

Needs a built oldpipe (misc/chimefrb/build_oldpipe.sh). Run me directly, or through
misc/chimefrb/spot_checks/run_spot_tests.py.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import harness

from pirate_frb.chimefrb import ReferenceBonsaiMaskFillingKernel
from pirate_frb.chimefrb.test_bonsai_mask_filling_kernel import (EPS, random_config, random_intensity,
                                                                 random_weights, reference_history, state_tolerance,
                                                                 uniform_sigmas)
from pirate_frb.vibe_coded.utils import pack_rfi_mask

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 137
(F, T) = (64, 4096)
NVBIN = T // 32

# The old config: dt = 0.98304 ms, variance_timescale = 200 s, reweighting_timescale = 400 s.
DT = 0.00098304
VAR_WEIGHT = 32 * DT / (200.0**(2/3) * DT**(1/3))
W_CLAMP = 32 * DT / 400.0

# (label, var_weight, w_clamp, w_cutoff, weights are 0 or 1). None is a random draw. The
# second row is the production one, with w_clamp rounded to a power of two.
CONFIGS = ([('production', VAR_WEIGHT, W_CLAMP, 0.5, True),
            ('production, dyadic w_clamp', VAR_WEIGHT, 2.0**-13, 0.5, True),
            ('dyadic w_clamp', None, 2.0**-5, 0.5, True)]
           + [('random', None, None, None, False) for _ in range(5)])


def run_gpu(cp, Gpu, intensity, weights, params, seed, beam_id):
    """Runs BonsaiMaskFillingKernel 128 samples at a time, from a zero state, with the RFI mask that
    has a good sample where the weight is 1 (the weights must be 0 or 1). 'params' is
    (var_weight, w_clamp). Returns (out, hist), where 'hist' is the state after every fourth
    vbin, (3, F, NVBIN/4)."""
    assert np.all((weights == 0) | (weights == 1))
    k = Gpu(F, F, 128, *params, seed)
    state = k.make_state()
    (gi, gm) = (cp.asarray(intensity), cp.asarray(pack_rfi_mask(weights > 0)))
    out = cp.empty((F, T), dtype=cp.float32)
    hist = np.empty((3, F, NVBIN//4))
    for b in range(NVBIN//4):
        s = slice(128*b, 128*(b+1))
        k.launch(out[:, s], state, gi[:, s], gm[:, 4*b:4*(b+1)], beam_id, 128*b)
        hist[:, :, b] = cp.asnumpy(state)
    return (cp.asnumpy(out), hist)


def check_state(t, label, got, want, weights, w_clamp, nfloat32, exact_w):
    """Compare two state histories, (3, F, n), in which the k-th entry is the state after
    (k+1)*NVBIN/n vbins, starting from zero. 'nfloat32' is the number of them that were computed
    in float32: 1 or 2."""

    n = got.shape[2]
    tol = np.empty((3, F, n))
    for k in range(n):
        nt = 32 * (k+1) * (NVBIN // n)
        tol[:, :, k] = state_tolerance(weights[:, :nt], np.zeros((3, F)), want[:, :, k], w_clamp)

    # In a channel that has never been unmasked, the tolerance is zero: both codes must give
    # exactly zero, and the tiny number makes anything else fail.
    tol = np.maximum(tol, 1.0e-30)

    for (k, name) in enumerate('VDW'):
        t.check_allclose(f'{name}, {label}', got[k] / tol[k], want[k] / tol[k], rtol=0.0, atol=float(nfloat32),
                         why='in units of state_tolerance() in the unit test, which explains it')

    if exact_w:
        t.check_allclose(f'W exactly, {label}', got[2], want[2], rtol=0.0,
                         why='weights 0 and 1, so that the two codes either round in the same way, or'
                             ' (if w_clamp is a power of two) do not round at all')


# Samples with W below this fraction of the channel's largest W are left out of check_fill().
W_FLOOR = 0.05


def check_fill(t, label, u, filled):
    """The statistics of u = fill / sqrt(3V), over the samples where 'filled' is True."""
    n = int(filled.sum())
    umax = float(np.abs(u[filled]).max())
    t.check_allclose(f'max |u| <= 1, {label}', [max(umax, 1.0)], [1.0], rtol=0.0,
                     atol=(1 + NVBIN) * EPS / W_FLOOR,
                     why='|u| <= 1 up to roundoff: eps per vbin, relative to the largest W;'
                         ' %d samples, max |u| = %.6f' % (n, umax))
    s = uniform_sigmas(np.where(filled, u, 0.0), filled)
    t.check_allclose(f'uniform u, {label}', list(s.values()), [0.0] * len(s), rtol=0.0, atol=6.0,
                     why='in standard deviations: ' + ', '.join('%s %.2f' % kv for kv in s.items()))


def main():
    t = harness.Test("rfi_mask_fill")

    manifest = harness.build_manifest()
    if manifest:
        for line in manifest.splitlines():
            if line.startswith("date:") or line.startswith("arch:"):
                t.note(line.strip())

    gpu = None
    try:
        import cupy as cp
        from pirate_frb.chimefrb import BonsaiMaskFillingKernel
        gpu = (cp, BonsaiMaskFillingKernel)
    except ImportError:
        t.note("cupy not available: comparing the numpy reference only")

    rng = np.random.default_rng(SEED)

    for (label, var_weight, w_clamp, w_cutoff, binary) in CONFIGS:
        (_, _, lam, c, cut) = random_config(rng)
        lam = var_weight or lam
        c = w_clamp or c
        cut = cut if (w_cutoff is None) else w_cutoff
        (seed, beam_id) = (int(rng.integers(1 << 32)), int(rng.integers(1000)))

        (intensity, _) = random_intensity(rng, F, T)
        weights = random_weights(rng, F, T, cut, binary)
        x = np.stack([intensity, weights])
        t.note('%s: var_weight=%.5g w_clamp=%.5g w_cutoff=%.5g, (F, T) = (%d, %d), seed %d'
               % (label, lam, c, cut, F, T, SEED))

        (old, old_hist) = harness.run_driver(HERE, x, dtype=np.float32, noutputs=2,
                                             params={'var_weight': repr(lam), 'w_clamp': repr(c),
                                                     'w_cutoff': repr(cut)})

        # ---- The state history.
        state0 = np.zeros((3, F))
        ref1 = ReferenceBonsaiMaskFillingKernel(F, 32, lam, c, cut, seed)
        (out, hist) = reference_history(ref1, state0, intensity, weights, beam_id, 0)
        dyadic = binary and (np.log2(c) % 1 == 0)
        check_state(t, 'old vs reference', old_hist, hist, weights, c, 1, dyadic)

        # The GPU takes an RFI mask, which can express weights 0 and 1 only.
        on_gpu = (gpu is not None) and binary
        if on_gpu:
            (gout, ghist) = run_gpu(*gpu, intensity, weights, (lam, c), seed, beam_id)
            check_state(t, 'GPU vs old', ghist, old_hist[:, :, 3::4], weights, c, 2, binary)

        # ---- Unmasked samples.
        (V, _, W) = np.repeat(hist, 32, axis=2)
        filled = ~(weights > np.float32(cut))
        t.check_allclose('old I\' at unmasked samples', old[0][~filled], intensity[~filled], rtol=0.0,
                         why='copied, not computed')
        t.check_allclose('old output weight is W', old[1], np.repeat(old_hist[2], 32, axis=1),
                         rtol=(0.0 if binary else 5*EPS),
                         why='the 8 lanes of an AVX2 register sum the weights in different orders (5'
                             ' roundings each), and the state is that of lane 0; weights 0 and 1'
                             ' have no rounding')

        t.check_allclose('reference: W*I', out[~filled], (W * intensity)[~filled], rtol=1.0e-12,
                         why='float64, and the same operations in both')

        if on_gpu:
            # The old code's output, computed from what the old code returned.
            want = old[0] * old[1]
            tol = np.abs(intensity) * state_tolerance(weights, state0, hist[:, :, -1], c)[2][:, None]
            tol = np.maximum(2*tol + 2*EPS*np.abs(want), 1.0e-30)
            t.check_allclose('GPU vs old: W*I', (gout / tol)[~filled], (want / tol)[~filled], rtol=0.0, atol=1.0,
                             why='in units of |I| times the tolerance in W, twice, plus two roundings')
            if binary:
                t.check_allclose('GPU vs old: W*I exactly', gout[~filled], want[~filled], rtol=0.0,
                                 why='weights 0 and 1: both codes have the same W')

        # ---- Filled samples, where there is something to divide by.
        live = filled & (V > 0) & (W > W_FLOOR * W.max(axis=1, keepdims=True))
        check_fill(t, 'old', old[0] / np.sqrt(3 * np.where(live, V, 1.0)), live)
        scale = np.where(live, W, 1.0) * np.sqrt(3 * np.where(live, V, 1.0))
        check_fill(t, 'reference', out / scale, live)
        if on_gpu:
            check_fill(t, 'GPU', gout / scale, live)

    return t.done()


if __name__ == "__main__":
    sys.exit(main())
