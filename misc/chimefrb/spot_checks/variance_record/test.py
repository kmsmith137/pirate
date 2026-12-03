#!/usr/bin/env python3
"""Spot test: the variance record, pirate vs bonsai::online_mask_filler.

Compares pirate_frb.chimefrb.ChimeVarianceRingbuf (and variance_record_from_state()) with the
record part of bonsai::online_mask_filler: the ring buffer of W^2 V, averaged over frequency
bins once per chunk, and its evaluation along a dispersion sweep (notes/chimefrb.tex, section
5.3).

(a) RECORD. The driver runs bonsai's process_chunk() over a few chunks of random intensity and
    weights, and returns the mask filler's state and the record entry after each chunk.
    variance_record_from_state() on that state must give the entry.

(b) SWEEP. The driver writes a random history into bonsai's ring buffer, and calls
    eval_sweep_variance() at random (ns_d, ns_f), in groups of four chained with update=true,
    as the estimator calls it. ChimeVarianceRingbuf.eval_sweep() must agree. The histories are
    short in some cases (so that sweeps reach back past time 0, where the record is 0) and
    longer than the capacity in others (so that the ring buffer wraps). Also compared: the
    capacity, which pirate computes from the longest sweep by bonsai's rule, and frac_delay.

Bonsai computes in float32 and pirate in float64, so the tolerances are float32 roundoff,
derived where they are used. There are no discrete decisions.

Needs a built oldpipe (misc/chimefrb/build_oldpipe.sh). Run me directly, or through
misc/chimefrb/spot_checks/run_spot_tests.py.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import harness

from pirate_frb.chimefrb import ChimeVarianceRingbuf
from pirate_frb.chimefrb.ChimeVarianceRingbuf import make_delim, variance_record_from_state

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 137
U = 2.0**-24     # float32 unit roundoff

# One-tree bonsai configs. The tree only sets the ring buffer's capacity. The first is CHIME's
# record geometry (16 bins, 4096-sample chunks) with a smaller tree and fewer channels; the
# others have bin counts that do not divide nfreq, a downsampled or upsampled tree, and a band
# that is not CHIME's.
CONFIGS = [
    dict(nfreq=256, freq_lo=400.0, freq_hi=800.0, nt_chunk=4096, tree_size=4096, nds=1, nups=1,
         nt_ftree_pad=16, nfreq_bins=16),
    dict(nfreq=200, freq_lo=400.0, freq_hi=800.0, nt_chunk=1024, tree_size=1024, nds=4, nups=1,
         nt_ftree_pad=32, nfreq_bins=7),
    dict(nfreq=96, freq_lo=1200.0, freq_hi=1500.0, nt_chunk=512, tree_size=2048, nds=1, nups=2,
         nt_ftree_pad=16, nfreq_bins=1),
    dict(nfreq=300, freq_lo=300.0, freq_hi=1500.0, nt_chunk=256, tree_size=512, nds=2, nups=1,
         nt_ftree_pad=48, nfreq_bins=13),
]

# Timescales (s) for part (a), at dt_sample = 1 ms: the variance timescale is CHIME's, and the
# reweighting timescale is short, so that W moves by up to 0.064 per 32-sample block and the
# record changes visibly from chunk to chunk.
TIMESCALES = dict(dt_sample=1.0e-3, variance_timescale=200.0, reweighting_timescale=0.5)


def random_wi(rng, nfreq, nt):
    """(2, nfreq, nt) float32: Gaussian intensity with a scale per channel, and 0/1 weights
    with a masked fraction per channel that ranges from 0 to 1, plus some masked stretches."""
    intensity = rng.normal(size=(nfreq, nt)) * 10.0 ** rng.uniform(-1, 1, size=(nfreq, 1))
    p = rng.uniform(0, 1, size=(nfreq, 1)) * (rng.uniform(size=(nfreq, 1)) < 0.7)
    p[rng.uniform(size=nfreq) < 0.05] = 1.0
    weights = (rng.uniform(size=(nfreq, nt)) >= p).astype(np.float64)
    for f in np.nonzero(rng.uniform(size=nfreq) < 0.1)[0]:
        t0 = int(rng.integers(nt))
        weights[f, t0:t0 + int(rng.integers(nt // 4))] = 0.0
    return np.stack([intensity, weights]).astype(np.float32)


def check_record(t, rng, cfg):
    nchunks = 4
    x = random_wi(rng, cfg['nfreq'], nchunks * cfg['nt_chunk'])
    (state, record) = harness.run_driver(HERE, x, params=dict(cfg, mode='record', **TIMESCALES), noutputs=2)

    got = np.stack([variance_record_from_state(s, cfg['nfreq_bins']) for s in state])
    n = int(np.diff(make_delim(0, cfg['nfreq'], cfg['nfreq_bins'])).max())
    t.check_allclose('record, %d chunks' % nchunks, got, record, rtol=(n + 2) * U,
                     why='bonsai sums %d positive float32 products W^2 V per bin, and divides:'
                         ' (n + 2) roundings, each at most 2^-24 relative' % n)


def random_history(rng, nchunks, nfb):
    """Entries in [0.25, 2], with zeros, rounded to float32 so that both codes see the same."""
    h = rng.uniform(0.25, 2.0, size=(nchunks, nfb))
    h[rng.uniform(size=h.shape) < 0.1] = 0.0
    return h.astype(np.float32)


def random_queries(rng, nq, nchunks, capacity, C):
    """(nq, 4, 2) float64: (ns_d, ns_f) per call, every time on the sweep strictly inside the
    range that bonsai asserts, (nchunks - capacity + 2.001, nchunks + 0.001) chunks."""
    (lo, hi) = (nchunks - capacity + 2.001, nchunks + 0.001)
    width = (hi - lo) * C
    margin = 1.0e-6 * width
    ns_d = width * np.exp(rng.uniform(np.log(1.0e-3), np.log(0.99), size=(nq, 4)))
    ns_f = rng.uniform(lo * C + ns_d + margin, hi * C - margin)
    return np.stack([ns_d, ns_f], axis=-1)


def check_sweep(t, rng, cfg):
    (nfb, C) = (cfg['nfreq_bins'], cfg['nt_chunk'])

    # Bonsai's capacity rule, from the longest sweep in data samples.
    max_delay = (cfg['nt_ftree_pad'] + cfg['tree_size']) * cfg['nds'] / cfg['nups']
    vrb0 = ChimeVarianceRingbuf(cfg['freq_lo'], cfg['freq_hi'], nfb, C, max_delay=max_delay)
    cap = vrb0.capacity

    for nchunks in (1, max(cap - 3, 1), cap + 2, 3 * cap + 1):
        hist = random_history(rng, nchunks, nfb)
        q = random_queries(rng, 40, nchunks, cap, C)
        (vtmp, frac_delay, geom) = harness.run_driver(HERE, [hist, q], params=dict(cfg, mode='sweep'), noutputs=3)

        if nchunks == 1:
            t.check_allclose('capacity', [cap], [geom[0]], rtol=0.0, why='an integer')
            t.check_allclose('frac_delay', vrb0.frac_delay, frac_delay, rtol=U,
                             why='bonsai rounds it to float32; the ends are exact in both')

        vrb = ChimeVarianceRingbuf(cfg['freq_lo'], cfg['freq_hi'], nfb, C, capacity=cap)
        for h in hist:
            vrb.push(h)
        assert vrb.nchunks == geom[1]

        got = np.empty(vtmp.shape)
        for iq in range(len(q)):
            out = vrb.eval_sweep(q[iq, 0, 0], q[iq, 0, 1])
            got[iq, 0] = out
            for j in range(1, 4):
                got[iq, j] = vrb.eval_sweep(q[iq, j, 0], q[iq, j, 1], out=out, update=True)

        # Bound. Bonsai's frac_delay is float32, which moves each time on the sweep by at most
        # ns_d * 2^-24. Between entries the record is linear, with slope at most S per chunk, where
        # S is the largest step between consecutive entries (counting the 0 before entry 0). So a
        # value moves by at most ns_d * 2^-24 * S / nt_chunk, and bonsai's float32 result adds
        # 2^-24 relative. The min/max and the update=true chaining add nothing. Twice that, for
        # the second-order terms.
        S = np.abs(np.diff(np.concatenate([np.zeros((1, nfb)), hist]), axis=0)).max()
        ns_d_max = np.maximum.accumulate(q[:, :, 0], axis=1)[:, :, None, None]
        bound = 2 * U * (np.abs(got) + ns_d_max * S / C)

        t.check_bound('sweeps, %d entries' % nchunks, got, vtmp, bound,
                      why='float32 frac_delay and result (see the comment in check_sweep())')


def main():
    t = harness.Test("variance_record")

    manifest = harness.build_manifest()
    if manifest:
        for line in manifest.splitlines():
            if line.startswith("date:") or line.startswith("arch:"):
                t.note(line.strip())

    rng = np.random.default_rng(SEED)

    for cfg in CONFIGS:
        t.note('nfreq=%(nfreq)d, nfreq_bins=%(nfreq_bins)d, nt_chunk=%(nt_chunk)d, tree_size=%(tree_size)d,'
               ' nds=%(nds)d, nups=%(nups)d, band %(freq_lo)g-%(freq_hi)g, seed ' % cfg + str(SEED))
        check_record(t, rng, cfg)
        check_sweep(t, rng, cfg)

    return t.done()


if __name__ == "__main__":
    sys.exit(main())
