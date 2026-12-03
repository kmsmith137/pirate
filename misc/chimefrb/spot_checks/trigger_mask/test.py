#!/usr/bin/env python3
"""Spot test: the trigger mask, pirate vs bonsai.

Compares ChimeVarianceEstimator.trigger_mask() with bonsai's
fine_grained_trigger_state::_rv_mask_triggers() (notes/chimefrb.tex, section 9), on random bin
weights Omega with zeros and random coarse triggers.

The mask has two parts:

  - The flags: which DM bins (per spectator index) are reliable. The intended rule is that a
    bin is reliable if Omega > 0 for every profile, which is ChimeVarianceEstimator.bin_flags().
    Bonsai reads Omega with the wrong stride (its line 477, rv_wmedian[i*n1 + j] where i*n2 + j
    was meant), so its flags are different. pirate does not reproduce the bug; this file does,
    in bonsai_buggy_flags() below, so that the second part can be compared exactly.
  - The range mapping: each coarse DM cell is masked if a flag is false anywhere in the range
    of bins its DM indices interpolate from. trigger_mask() takes the flags as an argument.

So the checks are: bonsai's flags against bonsai_buggy_flags() (exact), and bonsai's masked
triggers against trigger_mask() applied to those flags (exact). Exact, because the range
mapping is integer arithmetic once the bin coordinate is rounded down, and every geometry here
keeps the coordinate of each cell's first and last DM index away from an integer, where
bonsai's float32 could round the other way. (CHIME's production geometries have no such cells.)

It then reports how often the intended mask and bonsai's differ, on these inputs.

The geometries: CHIME's trees 0 and 4 (32768 and 16384 DM indices, two spectral indices, four
profiles), and three others. Bonsai reads out of bounds when nsm*nbeta > npf*nups, so none has
more spectator than profile indices. With equal numbers (the third), the bug has no effect.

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

NPF = {'ab4': 4, 'boxcar2': 2, 'raw': 1}

CONFIGS = [
    ('CHIME tree 0', dict(tree_size=32768, nds=1, nups=1, nbeta=2, peak_finder='ab4', nt_chunk=4096, nt_tree=1024,
                          nt_ftree_pad=16, dm_cg=16, t_cg=16, nclip=32, nbins=8)),
    ('CHIME tree 4', dict(tree_size=16384, nds=16, nups=1, nbeta=2, peak_finder='ab4', nt_chunk=4096, nt_tree=256,
                          nt_ftree_pad=16, dm_cg=8, t_cg=8, nclip=32, nbins=8)),
    ('nspec = nprof', dict(tree_size=2048, nds=1, nups=2, nbeta=4, peak_finder='boxcar2', nt_chunk=512, nt_tree=256,
                           nt_ftree_pad=16, dm_cg=8, t_cg=16, nclip=21, nbins=6)),
    ('one spectator', dict(tree_size=1024, nds=1, nups=1, nbeta=1, peak_finder='ab4', nt_chunk=1024, nt_tree=256,
                           nt_ftree_pad=16, dm_cg=32, t_cg=16, nclip=3, nbins=5)),
    ('two phases', dict(tree_size=4096, nds=1, nups=2, nbeta=2, peak_finder='ab4', nt_chunk=1024, nt_tree=512,
                        nt_ftree_pad=16, dm_cg=64, t_cg=16, nclip=50, nbins=12)),
]

# Patterns of zeros in Omega: elementwise at two rates, one bin unstable in every element, one
# (bin, spectator) pair, the high-DM bins during startup, and none.
PATTERNS = ['5% of elements', '30% of elements', 'one bin', 'one (bin, spectator)', 'startup', 'none']


def bonsai_buggy_flags(omega):
    """BONSAI'S BUG, REPRODUCED ON PURPOSE, so that the range mapping can be compared exactly.

    Bonsai reduces Omega, shape (nbins, n1, n2), to flags of shape (nbins, n1), but indexes the
    flattened array as [i*n1 + j] instead of [i*n2 + j] (notes/chimefrb.tex, section 9). Needs
    n1 <= n2, or it reads past the end, as bonsai does.
    """
    (nbins, n1, n2) = omega.shape
    flat = omega.reshape(-1)
    assert n1 <= n2
    return np.array([np.all(flat[i*n1 : i*n1 + n2] > 0) for i in range(nbins * n1)]).reshape(nbins, n1)


def estimator(cfg):
    """A ChimeVarianceEstimator with this tree's DM binning; the rest does not matter here."""
    (nspec, nprof) = (cfg['nbeta'], NPF[cfg['peak_finder']] * cfg['nups'])
    vrb = ChimeVarianceRingbuf(400.0, 800.0, 1, capacity=3)
    return ChimeVarianceEstimator(np.ones((1, cfg['nbins'], nspec, nprof)), vrb, cfg['tree_size'],
                                  nt_iter=cfg['nt_tree'], t_pad=cfg['nt_ftree_pad'], dsfac=cfg['nds'] / cfg['nups'],
                                  nclip=cfg['nclip'])


def random_omega(rng, shape, pattern):
    (nbins, n1, n2) = shape
    w = rng.uniform(0.5, 2.0, size=shape)
    if pattern.endswith('% of elements'):
        w[rng.uniform(size=shape) < float(pattern.split('%')[0]) / 100] = 0.0
    elif pattern == 'one bin':
        w[rng.integers(nbins)] = 0.0
    elif pattern == 'one (bin, spectator)':
        w[rng.integers(nbins), rng.integers(n1)] = 0.0
    elif pattern == 'startup':
        w[rng.integers(1, nbins + 1):] = 0.0
    return w.astype(np.float32)


def check_geometry(t, est, ndm_coarse):
    """Every cell's first and last DM index must have a bin coordinate at least 1e-4 from an
    integer, so that bonsai's float32 rounds it down to the same bin (see the docstring)."""
    k = est.ndm // ndm_coarse
    d = np.concatenate([np.arange(ndm_coarse) * k, np.arange(ndm_coarse) * k + k - 1]).astype(np.float64)
    x = est._bin_coordinate(d)
    x = x[x >= 0]
    gap = float(np.abs(x - np.round(x)).min()) if x.size else 1.0
    if gap < 1.0e-4:
        t.failures.append('geometry: a cell edge has a bin coordinate %.3g from an integer; pick another' % gap)
        t.note('FAIL geometry: a cell edge is %.3g from an integer bin coordinate' % gap)


def main():
    t = harness.Test("trigger_mask")

    manifest = harness.build_manifest()
    if manifest:
        for line in manifest.splitlines():
            if line.startswith("date:") or line.startswith("arch:"):
                t.note(line.strip())

    rng = np.random.default_rng(SEED)

    for (name, cfg) in CONFIGS:
        est = estimator(cfg)
        (n1, n2) = (est.nspec, est.nprof)
        ndm_coarse = cfg['tree_size'] // cfg['dm_cg']
        nt_coarse = cfg['nt_chunk'] * cfg['nups'] // (cfg['nds'] * cfg['t_cg'])
        per_iter = cfg['nt_tree'] // cfg['t_cg']
        t.note('%s: tree_size=%d, %d coarse DM cells, nbins=%d, nclip=%d, (nspec, nprof) = (%d, %d), seed %d'
               % (name, est.ndm, ndm_coarse, est.nbins, est.nclip, n1, n2, SEED))
        check_geometry(t, est, ndm_coarse)

        for pattern in PATTERNS:
            omega = random_omega(rng, (est.nbins, n1, n2), pattern)
            triggers = rng.uniform(1.0, 10.0, size=(ndm_coarse, n1, nt_coarse)).astype(np.float32)
            it0 = per_iter * int(rng.integers(nt_coarse // per_iter))
            (it0, it1) = (it0, it0 + per_iter)

            (out, flags, geom) = harness.run_driver(HERE, [omega, triggers], noutputs=3,
                                                    params=dict(cfg, it0=it0, it1=it1))
            assert list(geom) == [est.ndm, cfg['dm_cg'], est.nclip, est.nbins, n1 * n2], list(geom)

            est.omega = omega.astype(np.float64)
            buggy = bonsai_buggy_flags(est.omega)
            t.check_allclose('%s: flags' % pattern, buggy, flags, rtol=0.0,
                             why='bonsai\'s mtmp against its bug, reproduced here: booleans')

            masked = est.trigger_mask(ndm_coarse, buggy)
            want = triggers.copy()
            want[:, :, it0:it1][masked] = 0.0
            t.check_allclose('%s: triggers' % pattern, want, out, rtol=0.0,
                             why='the range mapping is integer arithmetic here, so exact')

            intended = est.trigger_mask(ndm_coarse)
            t.note('    %-22s masked cells: intended %5.1f%%, bonsai %5.1f%%; differ in %5.1f%% (bonsai only'
                   ' %.1f%%, intended only %.1f%%)'
                   % (pattern + ':', 100 * intended.mean(), 100 * masked.mean(), 100 * (intended != masked).mean(),
                      100 * (masked & ~intended).mean(), 100 * (intended & ~masked).mean()))

    return t.done()


if __name__ == "__main__":
    sys.exit(main())
