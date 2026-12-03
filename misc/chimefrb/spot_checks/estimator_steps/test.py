#!/usr/bin/env python3
"""Spot test: the steps of the running variance estimator, pirate vs bonsai.

Compares the private steps of pirate_frb.chimefrb.ChimeVarianceEstimator with the helpers of
bonsai::fine_grained_trigger_state that they port, each on the same internal state
(notes/chimefrb.tex, section 8.2). The driver reaches bonsai's protected helpers through a
subclass, and this file sets pirate's private ring buffers directly: a spot check may.

  vbuf     _rv_update_vbuf() + _rv_update_wbuf()  vs  _update_vbuf() + _update_wbuf()
           The predictions (vhat^-, vhat^+) from the record and T, and r = sqrt(vhat/m). At
           iterations where the DM bins have no prediction yet, some, and all; with m = 0 in
           some elements.
  wmedian  _rv_update_wmedian()  vs  _median_weights()
           The stability run and the median, on ring buffers built so that each element's run
           has a chosen length: 0, below nt_min, even (rounded down), and the whole buffer;
           early iterations with fewer than nt_max rows, and later ones that wrap.
  wt       _rv_update_wt()  vs  interpolate() at every DM index
           With zero weights at the first, a middle and the last bin.

Three trees: one with CHIME's tuning (8 DM bins, 32 clipped DMs, 5 and 11 iterations,
threshold 0.2, 16 frequency bins), and two without (other bin counts, nclip, run lengths and
thresholds, upsampled and downsampled, 1 to 4 spectator and profile indices).

Bonsai computes in float32 and pirate in float64. Every tolerance is a float32 roundoff bound,
derived where it is used. The one discrete decision, the stability test, is kept 5% away from
its threshold by construction, so a mismatch there is a real disagreement. The interpolation
has a decision of its own at a DM index exactly at a bin center (see check_wt()).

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

NPF = {'ab4': 4, 'boxcar2': 2, 'raw': 1}

# Omega = (the median r) / sqrt(vhat), from the same float32 inputs. Bonsai rounds vhat (half of
# that error survives the sqrt) and the final product, but the quotient is not one rounding:
# bonsai is compiled with -ffast-math, under which GCC computes w / sqrt(v) as w * rsqrtss(v),
# refined by one Newton step (objdump shows vrsqrtss in _rv_update_wmedian()). GCC documents
# that sequence as good to 2 ulp, i.e. 4 * 2^-24. Total 5.5 * 2^-24; 6 * 2^-24 is the bound.
RTOL_OMEGA = 6 * U

CONFIGS = [
    # CHIME's tuning, on a smaller tree: two spectral indices and four profiles.
    dict(nfreq=256, nt_chunk=1024, tree_size=1024, nds=1, nups=1, nbeta=2, peak_finder='ab4',
         nt_tree=256, nt_ftree_pad=16, nclip=32, nbins=8, nt_min=5, nt_max=11, threshold=0.2,
         nfreq_bins=16),
    # Upsampled (dsfac 1/2): four spectral indices, and two profiles times two phases.
    dict(nfreq=300, nt_chunk=512, tree_size=2048, nds=1, nups=2, nbeta=4, peak_finder='boxcar2',
         nt_tree=256, nt_ftree_pad=16, nclip=20, nbins=6, nt_min=3, nt_max=7, threshold=0.3,
         nfreq_bins=10),
    # Downsampled (dsfac 4), one spectator and one profile, no clipped DMs, no padding.
    dict(nfreq=128, nt_chunk=1024, tree_size=512, nds=4, nups=1, nbeta=1, peak_finder='raw', t_cg=8,
         nt_tree=128, nt_ftree_pad=0, nclip=0, nbins=3, nt_min=1, nt_max=3, threshold=0.1,
         nfreq_bins=5),
]


def shapes(cfg):
    """(nspec, nprof): bonsai's naux = nsm * nbeta * npf * nups, split into the axes that the
    trigger mask keeps (nsm * nbeta) and reduces over (npf * nups). nsm = 1 here."""
    return (cfg['nbeta'], NPF[cfg['peak_finder']] * cfg['nups'])


def make_estimator(cfg, T, capacity=None):
    """The pirate estimator for a config, with T of shape (nfreq_bins, nbins, naux)."""
    dsfac = cfg['nds'] / cfg['nups']
    max_delay = (cfg['nt_ftree_pad'] + cfg['tree_size']) * dsfac
    vrb = ChimeVarianceRingbuf(400.0, 800.0, cfg['nfreq_bins'], cfg['nt_chunk'],
                               max_delay=(None if capacity else max_delay), capacity=capacity)
    T = np.asarray(T, dtype=np.float64).reshape(T.shape[:2] + shapes(cfg))
    return ChimeVarianceEstimator(T, vrb, cfg['tree_size'], nt_iter=cfg['nt_tree'], t_pad=cfg['nt_ftree_pad'],
                                  dsfac=dsfac, nclip=cfg['nclip'], nt_min=cfg['nt_min'], nt_max=cfg['nt_max'],
                                  stability_threshold=cfg['threshold'])


def check_geom(t, est, geom, label):
    """The driver reports bonsai's finalized geometry: it must be what pirate was given."""
    want = [est.ndm, est.nt_iter, est.t_pad, None, None, est.nspec, est.nprof, est.nclip, est.nbins,
            est.nt_min, est.nt_max] + [None] + list(est.bin_edges)
    bad = [i for (i, w) in enumerate(want) if (w is not None) and (geom[i] != w)]
    if bad:
        t.failures.append('%s: bonsai geometry %s differs from pirate\'s at %s' % (label, list(geom), bad))
        t.note('FAIL %s: geometry %s vs %s' % (label, list(geom), want))


def dyadic12(rng, shape):
    """Positive float32 values with 12-bit mantissas, in [0.5, 4). Bonsai sums m over the DM
    indices of a bin (up to 2^12 of them here) in float32; with these values every partial sum
    is exact, so the comparison sees only the steps under test."""
    return (rng.integers(2048, 4096, size=shape) * 2.0 ** (rng.integers(-1, 2, size=shape) - 11)).astype(np.float32)


#####################################   mode=vbuf   ######################################


def check_vbuf(t, rng, cfg):
    (nfb, nbins) = (cfg['nfreq_bins'], cfg['nbins'])
    naux = int(np.prod(shapes(cfg)))
    dsfac = cfg['nds'] / cfg['nups']
    (N, P, C) = (cfg['nt_tree'], cfg['nt_ftree_pad'], cfg['nt_chunk'])

    # Iterations at which no bin, some bins, and all bins have a prediction (ndm_valid crosses
    # the bins in the first few), and some later ones, where the ring buffer has wrapped.
    nall = int(np.ceil((cfg['tree_size'] + P - 1) / N))
    niters = sorted(set(range(0, nall + 2)) | set(int(x) for x in rng.integers(nall, 8 * nall + 40, size=3)))
    nvalid = []

    for niter in niters:
        # Bonsai's cadence: the chunk that contains the iteration has been pushed.
        nchunks = int(np.floor(niter * N * dsfac / C)) + 1
        hist = rng.uniform(0.25, 2.0, size=(nchunks, nfb)).astype(np.float32)
        hist[rng.uniform(size=hist.shape) < 0.05] = 0.0
        T = rng.uniform(0.1, 1.0, size=(nfb, nbins, naux)).astype(np.float32)
        m = dyadic12(rng, (nbins, naux))
        m[rng.uniform(size=m.shape) < 0.1] = 0.0

        (vb, wb, geom) = harness.run_driver(HERE, [T, hist, m], params=dict(cfg, mode='vbuf', niter=niter),
                                            noutputs=3)
        est = make_estimator(cfg, T)
        check_geom(t, est, geom, 'vbuf')
        assert est.vrb.capacity == geom[11], (est.vrb.capacity, geom[11])

        for h in hist:
            est.vrb.push(h)
        est.niter = niter
        est._update_vbuf()
        est._update_wbuf(m.astype(np.float64).reshape(est.omega.shape))
        slot = niter % est.nt_max
        v = est._vbuf[slot].reshape(nbins, naux, 2)
        w = est._wbuf[slot].reshape(nbins, naux)
        nvalid.append(int(np.sum(est.bin_edges[1:] <= niter * N - P + 1)))

        # Bound on vhat^-, vhat^+. Each record value (one per frequency bin) is off by at most
        # 2^-24 * (|V| + ns_d * S / nt_chunk), as in the variance_record check (float32
        # frac_delay and result), where ns_d <= dsfac * bin_edges[b+1] and S is the largest step
        # between entries. Bonsai then sums nfreq_bins positive float32 products T * V: at most
        # 2 * nfreq_bins roundings. Twice the sum, for second-order terms.
        S = np.abs(np.diff(np.concatenate([np.zeros((1, nfb)), hist.astype(np.float64)]), axis=0)).max()
        ns_d = dsfac * est.bin_edges[1:].reshape(-1, 1, 1)
        Tsum = T.astype(np.float64).sum(axis=0)[:, :, None]
        vbound = 2 * U * ((2 * nfb + 1) * v + ns_d * S / C * Tsum) * (v > 0)

        # Bound on r = sqrt(ndm * vhat / wtmp): half the relative error in vhat, plus four
        # roundings (the mean, the product, the quotient, the sqrt). The sum wtmp is exact.
        vh = v.sum(axis=2)
        wbound = 2 * w * (0.5 * vbound.sum(axis=2) / np.where(vh > 0, vh, 1.0) + 4 * U)

        t.check_bound('vbuf, iteration %d' % niter, v, vb, vbound,
                      why='float32 sweep times and T sum (see the comment in check_vbuf())')
        t.check_bound('wbuf, iteration %d' % niter, w, wb, wbound,
                      why='half of vbuf\'s relative error, plus 4 roundings')

    t.note('vbuf: bins with a prediction, per iteration: %s' % dict(zip(niters, nvalid)))


####################################   mode=wmedian   #####################################


def random_rings(rng, cfg, niter):
    """Ring buffers (vbuf, wbuf) in bonsai's layout, (nbins, nt_max, naux, 2) and
    (nbins, nt_max, naux), in which element (b, j) has a stable run of a chosen length.

    Going back from the current row, the first L rows lie within a factor r_in = 1 + 0.4 *
    threshold of each other, which is below (1 + threshold) / 1.05. Row L, if there is one,
    breaks the run by a factor of at least 1.1 * (1 + threshold): it is (0, 0), or far below
    the run, or far above it. Rows further back are random. So every ratio the stability test
    sees is at least 5% from the threshold. Returns (vbuf, wbuf, L).
    """
    (nbins, nt_max, thr) = (cfg['nbins'], cfg['nt_max'], cfg['threshold'])
    naux = int(np.prod(shapes(cfg)))
    nt = min(niter + 1, nt_max)
    rows = (niter % nt_max - np.arange(nt)) % nt_max      # most recent first
    (r_in, r_out) = (1 + 0.4 * thr, 1.1 * (1 + thr))

    vbuf = np.zeros((nbins, nt_max, naux, 2))
    wbuf = np.zeros((nbins, nt_max, naux))
    L = np.zeros((nbins, naux), dtype=int)

    for b in range(nbins):
        for j in range(naux):
            # The run length: every value from 0 to nt, with the whole buffer twice as likely.
            n = int(rng.integers(0, nt + 2))
            n = min(n, nt)
            L[b, j] = n
            c = 10.0 ** rng.uniform(-1, 1)

            for k in range(nt):
                if k < n:
                    lo = c * rng.uniform(1.0, np.sqrt(r_in))
                    v = (lo, rng.uniform(lo, c * r_in))
                elif k == n:
                    kind = int(rng.integers(3))
                    if kind == 0:
                        v = (0.0, 0.0)
                    elif kind == 1:
                        lo = c / (r_out * r_in) * rng.uniform(0.5, 1.0)
                        v = (lo, lo * rng.uniform(1.0, 1.05))
                    else:
                        v = (c, c * r_in * r_out * rng.uniform(1.0, 2.0))
                    # A current row that breaks its own run (n = 0) must be unstable alone.
                    if (n == 0) and (kind != 0):
                        v = (c, c * r_out * rng.uniform(1.0, 2.0))
                else:
                    lo = c * 10.0 ** rng.uniform(-1, 1)
                    v = (lo, lo * rng.uniform(1.0, 2.0))
                vbuf[b, rows[k], j] = v

            # r: distinct values, at least 0.05 apart.
            wbuf[b, rows, j] = 0.5 + 0.05 * rng.permutation(nt) + rng.uniform(0, 0.01, size=nt)

    return (vbuf.astype(np.float32), wbuf.astype(np.float32), L)


def stability_margins(vbuf, cfg, niter):
    """For each element, the smallest |R / (1 + threshold) - 1| over the cumulative ratios R
    the stability test computes (going back from the current row), skipping R = 0/0."""
    (nt_max, thr) = (cfg['nt_max'], cfg['threshold'])
    nt = min(niter + 1, nt_max)
    rows = (niter % nt_max - np.arange(nt)) % nt_max
    v = vbuf[:, rows].astype(np.float64)                     # (nbins, nt, naux, 2)
    vmin = np.minimum.accumulate(v[..., 0], axis=1)
    vmax = np.maximum.accumulate(v[..., 1], axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        R = vmax / vmin
    R = np.where(np.isfinite(R), R, np.inf)
    return np.abs(R / (1 + thr) - 1).min(axis=1)


def check_wmedian(t, rng, cfg):
    nt_max = cfg['nt_max']
    naux = int(np.prod(shapes(cfg)))

    # Early iterations, with fewer than nt_max rows, and later ones, where the buffer wraps.
    niters = sorted(set([0, 1, max(nt_max - 2, 0), nt_max - 1]) | set(int(x) for x in rng.integers(nt_max, 100, size=4)))
    runs = []
    margin = np.inf

    for niter in niters:
        (vbuf, wbuf, L) = random_rings(rng, cfg, niter)
        margin = min(margin, float(stability_margins(vbuf, cfg, niter).min()))
        (wmedian, geom) = harness.run_driver(HERE, [vbuf, wbuf], params=dict(cfg, mode='wmedian', niter=niter),
                                             noutputs=2)

        est = make_estimator(cfg, np.ones((cfg['nfreq_bins'], cfg['nbins'], naux), dtype=np.float32))
        check_geom(t, est, geom, 'wmedian')
        sh = est.omega.shape
        est._vbuf[:] = vbuf.astype(np.float64).transpose(1, 0, 2, 3).reshape((nt_max,) + sh + (2,))
        est._wbuf[:] = wbuf.astype(np.float64).transpose(1, 0, 2).reshape((nt_max,) + sh)
        est.niter = niter
        omega = est._median_weights().reshape(wmedian.shape)

        t.check_allclose('Omega, iteration %d' % niter, omega, wmedian, rtol=RTOL_OMEGA,
                         why='the same median, divided by sqrt(vhat) in float32 with rsqrtss (see RTOL_OMEGA)')
        runs += list(L.flat)

    runs = np.array(runs)
    odd = runs - ((runs > 0) & (runs % 2 == 0))
    t.note('wmedian: %d elements; runs of 0: %d, even (rounded down): %d, odd: %d, reaching every row: %d,'
           ' kept (>= nt_min): %d; smallest stability margin %.3f'
           % (len(runs), np.sum(runs == 0), np.sum((runs > 0) & (runs % 2 == 0)), np.sum(runs % 2 == 1),
              np.sum(runs == nt_max), np.sum(odd >= cfg['nt_min']), margin))
    if margin < 0.05:
        t.failures.append('wmedian: an input ratio is within 5%% of the threshold (%.3g)' % margin)


#######################################   mode=wt   #######################################


def check_wt(t, rng, cfg):
    (nbins, ndm) = (cfg['nbins'], cfg['tree_size'])
    naux = int(np.prod(shapes(cfg)))
    est = make_estimator(cfg, np.ones((cfg['nfreq_bins'], nbins, naux), dtype=np.float32))
    dm = np.arange(ndm)

    # The bin coordinate x, on which bin b's center is at b. Where it is an integer in
    # [1, nbins-1], the DM index is exactly at a bin center, and the two codes can interpolate
    # from different pairs of bins: pirate (float64, exact here) from (k, k+1), with weight 1 on
    # bin k, and bonsai (float32) from (k-1, k) with weight 1 on bin k, if its x rounds down.
    # The value is the same, except under the zero rule: it is 0 if bin k+1, or bin k-1,
    # respectively, has weight 0. That is a roundoff decision, so there both answers are
    # accepted, and the cases where bonsai took the other one are counted.
    x = est._bin_coordinate(dm.astype(np.float64))
    center = (x == np.floor(x)) & (x >= 1) & (x <= nbins - 1)
    nflip = 0

    zero_cases = ['none', 'first', 'middle', 'last', 'random']
    for case in zero_cases:
        w = rng.uniform(0.5, 2.0, size=(nbins, naux))
        if case == 'random':
            w[rng.uniform(size=w.shape) < 0.25] = 0.0
        elif case != 'none':
            b = {'first': 0, 'middle': nbins // 2, 'last': nbins - 1}[case]
            w[b, rng.uniform(size=naux) < 0.5] = 0.0
            w[b, 0] = 0.0
        w = w.astype(np.float32)

        (wt, geom) = harness.run_driver(HERE, w, params=dict(cfg, mode='wt'), noutputs=2)
        check_geom(t, est, geom, 'wt')

        est.omega = w.astype(np.float64).reshape(est.omega.shape)
        got = est.interpolate(dm).reshape(ndm, naux)
        other = est.interpolate(np.maximum(dm - 1.0e-7, 0)).reshape(ndm, naux)

        # Bound: bonsai's x has error at most 3 * 2^-24 * nbins (two float32 roundings in the
        # slope and product, one when stored), which moves the value by that times the
        # difference between the two bins (either pair, at a bin center); and the value itself
        # has three roundings. Twice that.
        w64 = w.astype(np.float64)
        b0 = np.clip(np.floor(x), 0, nbins - 1).astype(int)
        (wm, w0, w1) = (w64[np.maximum(b0 - 1, 0)], w64[b0], w64[np.minimum(b0 + 1, nbins - 1)])
        bound = 2 * U * (3 * nbins * np.maximum(np.abs(w1 - w0), np.abs(w0 - wm)) + 3 * np.maximum(w0, w1))

        flip = center[:, None] & (np.abs(got - wt) > bound) & (np.abs(other - wt) <= bound + 4 * U * np.abs(other))
        nflip += int(flip.sum())
        t.check_bound('wt, zeros: %s' % case, np.where(flip, other, got), wt, bound,
                      why='float32 bin coordinate and interpolation (see the comment in check_wt())')

    t.note('wt: %d DM indices exactly at a bin center; at %d (index, aux) pairs over %d draws, bonsai'
           ' interpolated from the bins below (a roundoff decision under the zero rule)'
           % (int(center.sum()), nflip, len(zero_cases)))


def main():
    t = harness.Test("estimator_steps")

    manifest = harness.build_manifest()
    if manifest:
        for line in manifest.splitlines():
            if line.startswith("date:") or line.startswith("arch:"):
                t.note(line.strip())

    rng = np.random.default_rng(SEED)

    for cfg in CONFIGS:
        t.note('tree_size=%(tree_size)d, nds=%(nds)d, nups=%(nups)d, nbeta=%(nbeta)d, %(peak_finder)s,'
               ' nt_tree=%(nt_tree)d, pad=%(nt_ftree_pad)d, nclip=%(nclip)d, nbins=%(nbins)d,'
               ' nt_min=%(nt_min)d, nt_max=%(nt_max)d, threshold=%(threshold)g,'
               ' nfreq_bins=%(nfreq_bins)d' % cfg + ', seed %d' % SEED)
        check_vbuf(t, rng, cfg)
        check_wmedian(t, rng, cfg)
        check_wt(t, rng, cfg)

    return t.done()


if __name__ == "__main__":
    sys.exit(main())
