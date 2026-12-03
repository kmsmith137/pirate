#!/usr/bin/env python3
"""Spot test: the running variance estimator as a whole loop, pirate vs bonsai.

Runs bonsai's fine_grained_trigger_state::process_variance() and pirate's
ChimeVarianceRingbuf.push() + ChimeVarianceEstimator.update() over the same synthetic run of
about 120 iterations, for two trees: one with CHIME's tuning (dsfac 1, 256 samples per
iteration), and one without (dsfac 4, 128 samples per iteration). At every iteration it compares
Omega, the per-DM weights, and which coarse triggers survive the mask (notes/chimefrb.tex,
sections 8 and 9).

The synthetic record has a startup ramp (like the mask filler's W, scaled down), slow drifts of
a few percent per run, a step up by 60% and a step down by 45% in every frequency bin, and three
frequency bins dropping to zero for a while. The measured m is the record's prediction at the
iteration, times a slowly varying factor, with one-iteration spikes (pulses) in a few
iterations, and zero for a stretch ("no data").

The masked triggers are compared with bonsai's flags reproduced (its stride bug), as in the
trigger_mask test, and the report says how often the intended mask would differ.

DISCRETE DECISIONS. The stability test compares a ratio with 1 + threshold, so a ratio within
the two codes' roundoff of it could go either way. With a ramp and steps, the ratios sweep
through the threshold, and keeping them all 5% away from it is not possible (unlike in
estimator_steps). Instead, every decision's margin is measured: a mismatch is excused only
where the margin is within the roundoff bound on the ratio, and counted. The report gives the
smallest margin seen, and how many decisions were within 5%.

Needs a built oldpipe (misc/chimefrb/build_oldpipe.sh). Run me directly, or through
misc/chimefrb/spot_checks/run_spot_tests.py.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import harness

from pirate_frb.chimefrb import ChimeVarianceRingbuf, ChimeVarianceEstimator

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 137
U = 2.0**-24     # float32 unit roundoff
NITER = 120

NPF = {'ab4': 4, 'boxcar2': 2, 'raw': 1}

CONFIGS = [
    ('CHIME tuning, dsfac 1',
     dict(nfreq=256, nt_chunk=1024, tree_size=1024, nds=1, nups=1, nbeta=2, peak_finder='ab4', nt_tree=256,
          nt_ftree_pad=16, dm_cg=16, t_cg=16, nclip=32, nbins=8, nt_min=5, nt_max=11, threshold=0.2,
          nfreq_bins=16)),
    ('other tuning, dsfac 4',
     dict(nfreq=192, nt_chunk=1024, tree_size=512, nds=4, nups=1, nbeta=1, peak_finder='boxcar2', nt_tree=128,
          nt_ftree_pad=16, dm_cg=8, t_cg=8, nclip=10, nbins=5, nt_min=3, nt_max=7, threshold=0.25,
          nfreq_bins=12)),
]


def bonsai_buggy_flags(omega):
    """BONSAI'S BUG, REPRODUCED ON PURPOSE (as in trigger_mask/test.py): the flags of
    _rv_mask_triggers(), which index Omega as [i*n1 + j] instead of [i*n2 + j]."""
    (nbins, n1, n2) = omega.shape
    flat = omega.reshape(-1)
    assert n1 <= n2
    return np.array([np.all(flat[i*n1 : i*n1 + n2] > 0) for i in range(nbins * n1)]).reshape(nbins, n1)


def round12(x):
    """Round to 12-bit mantissas, so that bonsai's float32 sum of m over a bin's DM indices
    (at most 2^12 of them) is exact."""
    (f, e) = np.frexp(np.asarray(x, dtype=np.float64))
    return np.ldexp(np.round(f * 2**12) / 2**12, e).astype(np.float32)


def synthetic_record(rng, nchunks, nfb):
    k = np.arange(nchunks).reshape(-1, 1)
    K = nchunks
    base = rng.uniform(0.5, 2.0, size=nfb)
    ramp = np.minimum(1.0, (k + 1) / (0.2 * K))**2
    drift = 1 + 0.03 * np.sin(2 * np.pi * k / (0.4 * K) + rng.uniform(0, 2 * np.pi, size=nfb))
    step = np.where(k >= 0.35 * K, 1.6, 1.0) * np.where(k >= 0.85 * K, 0.55, 1.0)
    drop = np.zeros((nchunks, nfb), dtype=bool)
    drop[int(0.5 * K):int(0.6 * K), rng.choice(nfb, size=min(3, nfb - 1), replace=False)] = True
    return np.where(drop, 0.0, base * ramp * drift * step).astype(np.float32)


def synthetic_m(rng, est, record, niter):
    """The record's prediction at each iteration's middle output sample, times a factor within
    5% of 1, with spikes in a few iterations and zeros in a stretch of them."""
    C = est.vrb.nt_chunk
    knots = np.arange(len(record) + 1) * C
    rec = np.concatenate([np.zeros((1, record.shape[1])), record.astype(np.float64)])
    t = est.dsfac * ((np.arange(niter) + 0.5) * est.nt_iter - est.t_pad)
    r = np.stack([np.interp(t, knots, rec[:, f]) for f in range(rec.shape[1])], axis=1)   # (niter, nfb)

    m = np.einsum('fbsp,lf->lbsp', est.T, r)
    m *= 1 + 0.05 * np.sin(2 * np.pi * np.arange(niter) / 37.0).reshape(-1, 1, 1, 1)
    for l in rng.choice(niter, size=4, replace=False):
        m[l] *= np.where(rng.uniform(size=m.shape[1:]) < 0.5, rng.uniform(3, 10), 1.0)
    m[int(0.7 * niter):int(0.75 * niter)] = 0.0
    return round12(m)


def make_estimator(cfg, T):
    (nspec, nprof) = (cfg['nbeta'], NPF[cfg['peak_finder']] * cfg['nups'])
    dsfac = cfg['nds'] / cfg['nups']
    vrb = ChimeVarianceRingbuf(400.0, 800.0, cfg['nfreq_bins'], cfg['nt_chunk'],
                               max_delay=(cfg['nt_ftree_pad'] + cfg['tree_size']) * dsfac)
    return ChimeVarianceEstimator(T.astype(np.float64).reshape(T.shape[:2] + (nspec, nprof)), vrb, cfg['tree_size'],
                                  nt_iter=cfg['nt_tree'], t_pad=cfg['nt_ftree_pad'], dsfac=dsfac, nclip=cfg['nclip'],
                                  nt_min=cfg['nt_min'], nt_max=cfg['nt_max'], stability_threshold=cfg['threshold'])


def vbuf_rel_bound(est, S):
    """Relative roundoff bound on bonsai's vhat^-, vhat^+ in the row just written, per element
    (the larger of the two): see check_vbuf() in estimator_steps/test.py, where it is derived
    and tested. 0 where the row is 0, which both codes give exactly."""
    v = est._vbuf[(est.niter - 1) % est.nt_max]
    ns_d = est.dsfac * est.bin_edges[1:].reshape(-1, 1, 1, 1)
    Tsum = est.T.sum(axis=0)[..., None]
    nfb = est.vrb.nfreq_bins
    bound = 2 * U * ((2 * nfb + 1) * v + ns_d * S / est.vrb.nt_chunk * Tsum)
    return np.max(np.where(v > 0, bound / np.where(v > 0, v, 1.0), 0.0), axis=-1)


def decision_margins(est):
    """For each element, how far the stability test's deciding ratio was from the threshold:
    the smallest |R / (1 + threshold) - 1| over the cumulative ratios R in the ring buffer."""
    nt = min(est.niter, est.nt_max)
    rows = ((est.niter - 1) % est.nt_max - np.arange(nt)) % est.nt_max
    v = est._vbuf[rows]
    vmin = np.minimum.accumulate(v[..., 0], axis=0)
    vmax = np.maximum.accumulate(v[..., 1], axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        R = vmax / vmin
    R = np.where(np.isfinite(R), R, np.inf)
    return np.abs(R / (1 + est.stability_threshold) - 1).min(axis=0)


def run_tree(t, rng, name, cfg):
    nfb = cfg['nfreq_bins']
    (nspec, nprof) = (cfg['nbeta'], NPF[cfg['peak_finder']] * cfg['nups'])
    (nbins, ndm, naux) = (cfg['nbins'], cfg['tree_size'], nspec * nprof)
    tpc = cfg['nt_chunk'] * cfg['nups'] // (cfg['nds'] * cfg['nt_tree'])     # iterations per chunk
    nchunks = NITER // tpc
    niter = nchunks * tpc

    T = rng.uniform(0.1, 1.0, size=(nfb, nbins, naux)).astype(np.float32)
    record = synthetic_record(rng, nchunks, nfb)
    est = make_estimator(cfg, T)
    m = synthetic_m(rng, est, record, niter)

    t.note('%s: %d chunks, %d iterations per chunk, tree_size=%d, nt_tree=%d, dsfac=%g, nbins=%d, nclip=%d,'
           ' nt_min=%d, nt_max=%d, threshold=%g, nfreq_bins=%d, (nspec, nprof) = (%d, %d), seed %d'
           % (name, nchunks, tpc, ndm, est.nt_iter, est.dsfac, nbins, est.nclip, est.nt_min, est.nt_max,
              est.stability_threshold, nfb, nspec, nprof, SEED))

    (wm_b, wt_b, trig_b, geom) = harness.run_driver(HERE, [T, record, m.reshape(niter, nbins, naux)],
                                                    params=cfg, noutputs=4)
    assert (geom[0] == est.vrb.capacity) and (geom[1] == tpc), (list(geom), est.vrb.capacity, tpc)
    (ndm_coarse, ntc, ntc_iter) = (int(geom[2]), int(geom[3]), int(geom[4]))

    # The largest step between record entries, for the vbuf bound.
    S = float(np.abs(np.diff(np.concatenate([np.zeros((1, nfb)), record.astype(np.float64)]), axis=0)).max())

    # Per iteration: pirate's Omega, its bound, and the excused elements; then the per-DM
    # weights; then, per chunk, the surviving triggers.
    om_p = np.zeros((niter, nbins, naux))
    om_bound = np.zeros_like(om_p)
    excused = np.zeros(om_p.shape, dtype=bool)
    wt_p = np.zeros((niter, ndm, naux))
    wt_bound = np.zeros_like(wt_p)
    trig_p = np.ones(trig_b.shape)
    trig_excused = np.zeros(trig_b.shape, dtype=bool)
    eps_ring = np.zeros((est.nt_max, nbins, nspec, nprof))
    margins = []
    (nflip, ncenter_flip, nbuggy_diff, nmasked) = (0, 0, 0, 0)

    dm = np.arange(ndm)
    x = est._bin_coordinate(dm.astype(np.float64))
    center = (x == np.floor(x)) & (x >= 1) & (x <= nbins - 1)
    b0 = np.clip(np.floor(x), 0, nbins - 1).astype(int)
    (bm, b1) = (np.maximum(b0 - 1, 0), np.minimum(b0 + 1, nbins - 1))

    for c in range(nchunks):
        est.vrb.push(record[c])

        for k in range(tpc):
            l = c * tpc + k
            om = est.update(m[l]).reshape(nbins, naux)
            om_p[l] = om

            # Omega = median(r) / sqrt(vhat): half the relative error of the two vhats involved,
            # plus the roundings of estimator_steps' r (4) and Omega (5.5, with rsqrtss).
            eps_ring[(est.niter - 1) % est.nt_max] = vbuf_rel_bound(est, S)
            eps = eps_ring.max(axis=0).reshape(nbins, naux)
            om_bound[l] = (eps + 10 * U) * np.abs(om)

            # A stability decision can flip only if its ratio is within 2 * eps of the
            # threshold (each of the two vhats in the ratio is off by at most eps).
            mg = decision_margins(est).reshape(nbins, naux)
            margins.append(mg)
            excused[l] = (mg < 2 * eps)
            nflip += int(np.sum(excused[l] & ((om > 0) != (wm_b[l] > 0))))

            # Per-DM weights: Omega's error, at most doubled by the interpolation's weights
            # (which lie in [-0.5, 1.5]), plus the float32 interpolation (estimator_steps).
            got = est.interpolate(dm).reshape(ndm, naux)
            other = est.interpolate(np.maximum(dm - 1.0e-7, 0)).reshape(ndm, naux)
            (wm_, w0, w1) = (om[bm], om[b0], om[b1])
            wmax = np.maximum(np.abs(w0), np.abs(w1))
            bound = (2 * (eps[b0] + 10 * U) * wmax
                     + 2 * U * (3 * nbins * np.maximum(np.abs(w1 - w0), np.abs(w0 - wm_)) + 3 * wmax))

            # At a DM index exactly at a bin center, bonsai may interpolate from the bins below
            # (see check_wt() in estimator_steps/test.py). And a DM index that depends on an
            # excused element of Omega is excused too.
            alt = center[:, None] & (np.abs(got - wt_b[l]) > bound) & (np.abs(other - wt_b[l]) <= bound)
            ncenter_flip += int(alt.sum())
            dep = excused[l][bm] | excused[l][b0] | excused[l][b1]
            wt_p[l] = np.where(alt, other, np.where(dep, wt_b[l], got))
            wt_bound[l] = bound

            # The mask, from bonsai's flags reproduced. Cells whose flags depend on an excused
            # element are excused.
            omb = om.reshape(nbins, nspec, nprof)
            flags = bonsai_buggy_flags(omb)
            mask = est.trigger_mask(ndm_coarse, flags)
            loose = est.trigger_mask(ndm_coarse, bonsai_buggy_flags(np.where(excused[l].reshape(omb.shape), 0.0, omb)))
            s = slice(k * ntc_iter, (k + 1) * ntc_iter)
            trig_p[c][:, :, s][mask] = 0.0
            trig_excused[c][:, :, s][mask != loose] = True

            intended = est.trigger_mask(ndm_coarse)
            nbuggy_diff += int(np.sum(intended != mask))
            nmasked += int(np.sum(intended))

    # Decision mismatches outside the excused elements are failures, with a diagnostic.
    bad = ((om_p > 0) != (wm_b > 0)) & ~excused
    margins = np.array(margins)
    if bad.any():
        for (l, b, j) in list(zip(*np.nonzero(bad)))[:5]:
            t.note('    MISMATCH iteration %d, bin %d, aux %d: pirate Omega %.6g, bonsai %.6g, margin %.3g'
                   % (l, b, j, om_p[l, b, j], wm_b[l, b, j], margins[l, b, j]))

    t.check_allclose('Omega != 0 decisions', (om_p > 0) | excused, (wm_b > 0) | excused, rtol=0.0,
                     why='the stability test, outside the excused elements (margin < 2 * vhat bound)')
    t.check_bound('Omega', np.where(excused, wm_b, om_p), wm_b, om_bound,
                  why='half the vhat bound, twice, plus 10 float32 roundings (see run_tree())')
    t.check_bound('per-DM weights', wt_p, wt_b, wt_bound,
                  why='Omega\'s bound, doubled by the interpolation, plus the float32 interpolation')
    t.check_allclose('surviving triggers', np.where(trig_excused, trig_b, trig_p), trig_b, rtol=0.0,
                     why='0 or 1, with bonsai\'s flags reproduced')

    finite = margins[np.isfinite(margins)]
    first = [int(np.argmax(om_p[:, b].max(axis=1) > 0)) for b in range(nbins)]
    t.note('    Omega > 0 in %.0f%% of (iteration, element) pairs; first nonzero iteration per DM bin: %s'
           % (100 * np.mean(om_p > 0), first))
    t.note('    stability decisions: smallest margin %.3g; %d of %d within 5%% of the threshold; %d excused'
           ' (margin < roundoff bound), of which %d flipped'
           % (finite.min(), int(np.sum(finite < 0.05)), finite.size, int(excused.sum()), nflip))
    t.note('    per-DM weights: %d (index, aux, iteration) triples at a bin center where bonsai interpolated'
           ' from the bins below' % ncenter_flip)
    t.note('    trigger mask: the intended rule and bonsai\'s differ in %d of %d (cell, spectator, iteration)'
           ' triples (%.1f%%); the intended rule masks %.1f%%'
           % (nbuggy_diff, niter * ndm_coarse * nspec, 100 * nbuggy_diff / (niter * ndm_coarse * nspec),
              100 * nmasked / (niter * ndm_coarse * nspec)))


def main():
    t = harness.Test("running_estimator")

    manifest = harness.build_manifest()
    if manifest:
        for line in manifest.splitlines():
            if line.startswith("date:") or line.startswith("arch:"):
                t.note(line.strip())

    rng = np.random.default_rng(SEED)
    for (name, cfg) in CONFIGS:
        run_tree(t, rng, name, cfg)

    return t.done()


if __name__ == "__main__":
    sys.exit(main())
