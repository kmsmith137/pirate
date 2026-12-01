#!/usr/bin/env python3
"""Spot test: the mask filler, pirate vs rf_kernels.

Compares pirate_frb.chimefrb.ReferenceMaskFillingKernel against the AVX2 kernel of
rf_kernels::online_mask_filler, the code that bonsai runs between the RFI chain and the
dedispersion transform.

The old code runs in the form mask_fill_in_place(), which returns the filled intensity I' and
the running weight W separately. bonsai uses the product W*I', which is pirate's output. The
two old entry points are one template.

WHAT IS COMPARED, starting from a zero state, at the production parameters and at random ones:

  - the state (V, D, W) after every block of 32 samples, to roundoff. The old code is float32
    and the reference is float64, so the tolerances are those of the unit test
    (pirate_frb/chimefrb/test_mask_filling_kernel.py). For weights 0 and 1, the block average
    of the weights has no rounding. So when w_clamp is a power of two, W has no rounding
    anywhere, and is compared exactly.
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

from pirate_frb.chimefrb import ReferenceMaskFillingKernel
from pirate_frb.chimefrb.test_mask_filling_kernel import (EPS, random_config,
    random_intensity, random_weights, state_tolerance, uniform_sigmas)

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 137
(F, T) = (64, 4096)
NB = T // 32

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


def state_history(ref1, state, x, beam_id):
    """The reference state after every block: (3, F, NB). 'ref1' has nt = 32."""
    hist = np.empty((3, F, NB))
    for b in range(NB):
        s = slice(32*b, 32*(b+1))
        (_, state) = ref1.apply(state, x[0, :, s], x[1, :, s], beam_id, 32*b)
        hist[:, :, b] = state
    return hist


def check_state(t, label, got, want, weights, w_clamp, exact_w):
    """Compare two state histories, (3, F, n), in which the k-th entry is the state after
    block (k+1)*NB/n, starting from zero."""

    n = got.shape[2]
    tol = np.empty((3, F, n))
    for k in range(n):
        nt = 32 * (k+1) * (NB // n)
        tol[:, :, k] = state_tolerance(weights[:, :nt], np.zeros((3, F)), want[:, :, k], w_clamp)

    # In a channel that has never been unmasked, the tolerance is zero: both codes must give
    # exactly zero, and the tiny number makes anything else fail.
    tol = np.maximum(tol, 1.0e-30)

    for (k, name) in enumerate('VDW'):
        t.check_allclose(f'{name}, {label}', got[k] / tol[k], want[k] / tol[k], rtol=0.0, atol=1.0,
                         why='in units of state_tolerance() in the unit test, which explains it')

    if exact_w:
        t.check_allclose(f'W exactly, {label}', got[2], want[2], rtol=0.0,
                         why='weights 0 and 1, and w_clamp a power of two: no rounding in either code')


# Samples with W below this fraction of the channel's largest W are left out of check_fill().
W_FLOOR = 0.05


def check_fill(t, label, u, filled):
    """The statistics of u = fill / sqrt(3V), over the samples where 'filled' is True."""
    n = int(filled.sum())
    umax = float(np.abs(u[filled]).max())
    t.check_allclose(f'max |u| <= 1, {label}', [max(umax, 1.0)], [1.0], rtol=0.0,
                     atol=(1 + NB) * EPS / W_FLOOR,
                     why='|u| <= 1 up to roundoff: eps per block, relative to the largest W;'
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
        ref1 = ReferenceMaskFillingKernel(F, 32, lam, c, cut, seed)
        hist = state_history(ref1, state0, x, beam_id)
        dyadic = binary and (np.log2(c) % 1 == 0)
        check_state(t, 'old vs reference', old_hist, hist, weights, c, dyadic)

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

        (out, _) = ReferenceMaskFillingKernel(F, T, lam, c, cut, seed).apply(state0, intensity, weights, beam_id, 0)
        t.check_allclose('reference: W*I', out[~filled], (W * intensity)[~filled], rtol=1.0e-12,
                         why='float64, and the same operations in both')

        # ---- Filled samples, where there is something to divide by.
        live = filled & (V > 0) & (W > W_FLOOR * W.max(axis=1, keepdims=True))
        check_fill(t, 'old', old[0] / np.sqrt(3 * np.where(live, V, 1.0)), live)
        check_fill(t, 'reference', out / (np.where(live, W, 1.0) * np.sqrt(3 * np.where(live, V, 1.0))), live)

    return t.done()


if __name__ == "__main__":
    sys.exit(main())
