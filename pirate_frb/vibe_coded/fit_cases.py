"""Named cases in which the joint spline fit has numerical problems (``pirate_frb cfrb fit_cases``).

The solver behind :func:`~pirate_frb.vibe_coded.joint_spline_fit` and the joint detrenders runs conjugate gradients
(CG) in float32. For ordinary RFI masks, it converges in 2 or 3 iterations. This module has masks for which something goes
wrong, at the size of CHIME's pipelines, and measures how large the errors are. A change of the solver can be tried on them,
with the ``settings`` of :func:`run_case`.

The data are simulated: Gaussian noise plus an offset in every channel, as in real data. The errors are measured with a second
input, a baseline that is made of the fit's own splines, without noise: an exact fit would remove it completely. The masks are synthetic, except for the cases ``few_good_samples_1`` to ``_6``. These are final
RFI masks of real chunks, with the noise variance of every channel (``data/fit_cases_masks.npz``).
"""

import os
import zlib

import numpy as np

from .JointSplineFit import joint_spline_fit
from .ReferenceJointSplineFit import basis_matrix, joint_detrend_cg
from ..pipeline.utils import pack_rfi_mask, unpack_rfi_mask


# The fit of CHIME's pipelines. The synthetic masks have the length of a chunk and its postpadding. (The stored ones are 512
# samples longer: they start with the samples before the chunk, as the window of the detrenders does.)
NFREQ, NFREQ_COARSE, NT = 16384, 1024, 5120
NT_NODE, NFREQ_INTERVALS = 512, 6

# Relative to the noise rms of a channel: its offset, and in the input without noise the rms of the splines' coefficients.
OFFSET, SPLINE_RMS = 7.0, 3.0

# joint_detrend_cg(): a fit in float64 above this relative residual is not an exact fit.
EXACT_RELRES = 1.0e-8


# -------------------------------------------------------------------------------------------------
#
# The masks. Every function returns a bool array (C, NT), True = good, for any number C of mask channels. The numbers of
# channels in the comments are for C = 1024.


def _sample_number():
    return np.arange(NT)[None, :]


def _diagonal(C):
    """The sample where a straight line from the first channel and sample to the last ones is, in every channel."""
    return (NT / C) * np.arange(C)[:, None]


def _easy(C, rng):
    # A third of the channels have no data, and some runs of 32 samples are masked in the others.
    good = np.repeat(rng.uniform(size=(C, NT // 32)) < 0.97, 32, axis=1)
    good[rng.uniform(size=C) < 0.35] = False
    return good


def _staircase(C, rng):
    return _sample_number() > _diagonal(C)


def _coarse_staircase(C, rng):
    return (_sample_number() // 500) > (np.arange(C)[:, None] // (C // 10))


def _diagonal_band(C, rng):
    return np.abs(_sample_number() - _diagonal(C)) < 200


def _linked_blocks(C, rng):
    # Half of the channels are good in the first half of the array, the others in the second half. Two mask channels have 20
    # good samples in the other half, which are the only connection.
    good = np.zeros((C, NT), dtype=bool)
    good[:C//2, :NT//2] = True
    good[C//2:, NT//2:] = True
    good[C*150//1024, NT//2:NT//2 + 20] = True
    good[C*750//1024, NT//2 - 20:NT//2] = True
    return good


def _sparse_channels(C, rng):
    # 200 channels have 8 good samples each.
    good = rng.uniform(size=(C, NT)) < 0.9
    for c in rng.choice(C, 200*C//1024, replace=False):
        good[c] = False
        good[c, rng.choice(NT, 8, replace=False)] = True
    return good


def _interval_edges(C, rng):
    # Nearly all channels are masked in the frequency interval below every node. Only the 3 channels next to the node have a
    # few good samples.
    good = rng.uniform(size=(C, NT)) < 0.9
    for i in range(1, NFREQ_INTERVALS):
        node = C*i // NFREQ_INTERVALS
        n = max(1, 3*C//1024)
        good[node - 160*C//1024:node] = False
        good[node - n:node] = rng.uniform(size=(n, NT)) < 0.003
    return good


# name -> (function, seed, offset). The masks don't depend on anything else, so they are always the same.
# In a quarter of the channels with few good samples in 'sparse_channels', the rule for dropping splines goes through the matrix more than 3
# times (up to 8). If it stopped after 3, there would be a leak of 4 in one of them. (About one seed in six gives such a channel.)
_SYNTHETIC = {
    'easy': (_easy, 0, OFFSET),
    'staircase': (_staircase, 0, OFFSET),
    'coarse_staircase': (_coarse_staircase, 0, OFFSET),
    'diagonal_band': (_diagonal_band, 0, OFFSET),
    'linked_blocks': (_linked_blocks, 0, OFFSET),
    'sparse_channels': (_sparse_channels, 5, OFFSET),
    'interval_edges': (_interval_edges, 0, OFFSET),
    'large_offsets': (_easy, 0, 100.0),
}

NSTORED = 6
CASE_NAMES = tuple(_SYNTHETIC)[:-1] + tuple(f'few_good_samples_{i}' for i in range(1, NSTORED + 1)) + ('large_offsets',)


class FitCase:
    """A mask, with everything else that is needed to simulate data for it. (Or real data.)

    Attributes: ``name``; ``rfi_mask``, uint32 (nfreq_coarse, nt/32); ``variance`` (nfreq,), the noise variance of every
    channel, 0 = the channel is not used; ``weights`` (nfreq, nt/32), the default is 1/variance; ``offset``, the size of the offsets
    of the channels, relative to the noise rms; ``d`` (nfreq, nt), real data, or None. All arrays are numpy arrays."""

    def __init__(self, name, rfi_mask, variance, weights=None, offset=OFFSET, d=None):
        self.name = str(name)
        self.rfi_mask = np.ascontiguousarray(rfi_mask, dtype=np.uint32)
        self.variance = np.array(variance, dtype=np.float64)
        self.offset = float(offset)
        (nfreq, nvbin) = (len(self.variance), self.rfi_mask.shape[1])
        if weights is None:
            used = (self.variance > 0)
            weights = np.repeat(np.where(used, 1.0 / np.where(used, self.variance, 1.0), 0.0)[:, None], nvbin, axis=1)
        self.weights = np.ascontiguousarray(weights, dtype=np.float32)
        self.d = None if (d is None) else np.ascontiguousarray(d, dtype=np.float32)
        if (self.weights.shape != (nfreq, nvbin)) or ((self.d is not None) and (self.d.shape != (nfreq, 32*nvbin))):
            raise ValueError(f'{self.name}: the shapes of the arrays do not agree')


def make_case(name, nfreq=NFREQ, nfreq_coarse=NFREQ_COARSE):
    """The :class:`FitCase` of this name, one of ``CASE_NAMES``.

    For tests, there can be fewer channels. The cases ``few_good_samples_*`` always have nfreq_coarse = 1024."""
    if name in _SYNTHETIC:
        (f, seed, offset) = _SYNTHETIC[name]
        good = f(nfreq_coarse, np.random.default_rng(seed))
        return FitCase(name, pack_rfi_mask(good), np.ones(nfreq), offset=offset)
    if name not in CASE_NAMES:
        raise ValueError(f'no case {name!r}. The cases are: {", ".join(CASE_NAMES)}')

    i = name.split('_')[-1]
    with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'fit_cases_masks.npz')) as f:
        (rfi_mask, variance) = (f[f'mask_{i}'], f[f'variance_{i}'].astype(np.float64))
    if (nfreq_coarse != len(rfi_mask)) or (len(variance) % nfreq):
        raise ValueError(f'{name} cannot have nfreq={nfreq}, nfreq_coarse={nfreq_coarse}')
    r = len(variance) // nfreq
    return FitCase(name, rfi_mask, variance[r//2::r])


def read_window(filename):
    """A :class:`FitCase` from an .npz file.

    The file has the arrays ``rfi_mask`` and ``variance``, and optionally ``weights`` and ``d``, with the shapes in the docstring of
    FitCase."""
    with np.load(filename, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    if missing := {'rfi_mask', 'variance'} - set(arrays):
        raise ValueError(f'{filename} has no array {" and no array ".join(sorted(missing))}')
    return FitCase(os.path.splitext(os.path.basename(filename))[0], **{k: arrays[k] for k in ('rfi_mask', 'variance', 'weights', 'd') if k in arrays})


# -------------------------------------------------------------------------------------------------
#
# Fits and errors


def _simulate(case, sigma, rng):
    """Two inputs for a fit, float32 (2, nfreq, nt) on the GPU, with the same offsets of the channels.

    The first one is noise and the offsets, or the case's real data. (Splines would make it too easy: the solver's tolerance is
    relative to what the frequency splines have to explain.) The second one has no noise, but a random sum of the fit's splines.
    ``sigma``: the noise rms of every channel."""
    import cupy as cp
    (nfreq, nt) = (len(sigma), 32 * case.rfi_mask.shape[1])
    At = cp.asarray(basis_matrix(nt, nt // NT_NODE))
    Af = cp.asarray(basis_matrix(nfreq, NFREQ_INTERVALS))
    offsets = case.offset * sigma

    d = cp.empty((2, nfreq, nt), dtype=cp.float32)
    if case.d is None:
        d[0] = offsets[:, None] + sigma[:, None] * rng.standard_normal((nfreq, nt), dtype=cp.float32)
    else:
        d[0] = cp.asarray(case.d)
    in_time = SPLINE_RMS * sigma[:, None] * (rng.standard_normal((nfreq, At.shape[1])) @ At.T)
    in_freq = SPLINE_RMS * cp.median(sigma[sigma > 0]) * (Af @ rng.standard_normal((Af.shape[1], nt)))
    d[1] = offsets[:, None] + in_time + in_freq
    return d


def _sum_channels(x, nsub):
    """Sums over the channels of each of nsub equal parts of the band: (nfreq, nt) -> (nsub, nt)."""
    return x.reshape(nsub, -1, x.shape[1]).sum(axis=1)


def run_case(case, nrep=8, exact=False, settings=None, seed=0):
    """Fits ``nrep`` simulations of a :class:`FitCase`, and measures the errors. Returns a dict.

    Lists with one entry per simulation, from data with noise: ``iterations``, ``reason``, ``relative_residual`` and ``failed``
    (see :func:`~pirate_frb.vibe_coded.joint_spline_fit`). If the case has real data, these are used, and the simulations differ only
    in the rounding.

    Lists from a second fit, of the baseline without noise, whose result should be 0:

    - ``leak``: the largest sample of the residual, relative to the noise rms of its channel;
    - ``leak_sum``: the weighted sum of the residual over all channels, relative to the noise of this sum (rms over the
      samples);
    - ``leak_reason``, ``leak_iterations``: as above, for this fit.

    With ``exact``, the first fit with noise is compared with a fit in float64 (:func:`joint_detrend_cg`), and there are also

    - ``subband_error``: the difference between the two, summed over an eighth of the band with the weights, relative to the noise of
      this sum (rms over the samples), for the worst of the 8 parts;
    - ``exact_iterations``, ``exact_relres``: of the fit in float64. If ``exact_relres`` is above ``EXACT_RELRES``, it did not converge
      either, and ``subband_error`` says little.

    Also ``good``, the fraction of good samples, and ``name``. ``settings``: a JointSplineFitSettings, or None. ``seed``: of the random numbers."""
    import cupy as cp

    (nfreq, nfreq_coarse) = (len(case.variance), len(case.rfi_mask))
    good = cp.repeat(cp.asarray(unpack_rfi_mask(case.rfi_mask)), nfreq // nfreq_coarse, axis=0)
    w = cp.repeat(cp.asarray(case.weights), 32, axis=1)
    x = cp.where(good, w, 0)                                     # what every sample counts in the fit
    sigma = cp.sqrt(cp.asarray(case.variance))
    noise_var = x**2 * sigma[:, None].astype(cp.float32)**2      # of a sample in the weighted sums
    scale = cp.where(x > 0, 1 / cp.where(sigma > 0, sigma, 1)[:, None], 0).astype(cp.float32)

    def relative_sum(r, nsub):
        """The rms over the samples of the weighted sums of r, relative to that of their noise, for the worst part of the band."""
        e2 = (_sum_channels(x * r, nsub).astype(cp.float64)**2).mean(axis=1)
        n2 = _sum_channels(noise_var, nsub).astype(cp.float64).mean(axis=1)
        return float(cp.sqrt(cp.where(n2 > 0, e2 / cp.where(n2 > 0, n2, 1), 0).max()))

    # Two "beams" per simulation: with and without noise.
    (rfi_mask, weights) = (cp.stack([cp.asarray(a)] * 2) for a in (case.rfi_mask, case.weights))
    res = dict(name=case.name, good=float((x > 0).mean()), iterations=[], reason=[], relative_residual=[], failed=[],
               leak=[], leak_sum=[], leak_iterations=[], leak_reason=[])

    for i in range(nrep):
        rng = cp.random.default_rng(zlib.crc32(f'{case.name} {seed} {i}'.encode()))
        d = _simulate(case, sigma, rng)
        (r, info) = joint_spline_fit(d, rfi_mask, NT_NODE, NFREQ_INTERVALS, weights=weights, settings=settings)

        for k in ('iterations', 'reason', 'relative_residual', 'failed'):
            res[k].append(info[k][0])
        res['leak_iterations'].append(info['iterations'][1])
        res['leak_reason'].append(info['reason'][1])
        res['leak'].append(float(cp.abs(r[1] * scale).max()))
        res['leak_sum'].append(relative_sum(r[1], 1))

        if exact and (i == 0):
            d64 = cp.where(x > 0, d[0], 0).astype(cp.float64)
            (r64, info64) = joint_detrend_cg(d64, x.astype(cp.float64), NT_NODE, NFREQ_INTERVALS)
            res['subband_error'] = relative_sum(r[0] - r64, 8)
            res['exact_iterations'] = len(info64['history'])
            res['exact_relres'] = info64['relres']
            del d64, r64
    return res


# -------------------------------------------------------------------------------------------------
#
# The table


_SHORT_REASON = {'converged': 'conv', 'nothing_to_solve': 'none'}

_LEGEND = """good: good samples. it: iterations. stop: why the solver
stopped: conv(erged), guard (it would have diverged),
limit (of the iterations), none (nothing to solve), nan. A
star: not the same in all simulations. resid: relative
residual (median). These are from data with noise.
leak: a baseline without noise is fitted, and this is
the largest sample that is left (noise rms of a sample
= 1). sum: the same for the sum over all channels (noise
rms of the sum = 1). Both: the worst simulation."""

_LEGEND_EXACT = """subb: error of the sum over 1/8 of the band, against a fit
in float64 (noise rms of the sum = 1, the worst part of
the band, first simulation). it64: iterations of that fit.
A star: it did not converge either."""


def _table_header(exact):
    return f'{"case":18s} good    it  stop     resid   leak    sum' + ('   subb  it64' if exact else '')


def _number(x):
    return '    --' if np.isnan(x) else f'{x:.1e}'.replace('e-0', 'e-').replace('e+0', 'e+').rjust(6)


def _table_row(r):
    (lo, hi) = (min(r['iterations']), max(r['iterations']))
    reasons = sorted(set(r['reason']), key=r['reason'].count)
    stop = _SHORT_REASON.get(reasons[-1], reasons[-1]) + ('*' if (len(reasons) > 1) else '')
    row = (f"{r['name']:18s} {100*r['good']:3.0f}% {(str(lo) if (lo == hi) else f'{lo}-{hi}'):>5s}  {stop:6s} "
           f" {_number(np.median(r['relative_residual']))} {_number(max(r['leak']))} {_number(max(r['leak_sum']))}")
    if 'subband_error' in r:
        row += f" {_number(r['subband_error'])}  {r['exact_iterations']:3d}" + ('*' if (r['exact_relres'] > EXACT_RELRES) else '')
    return row


def fit_cases(names=None, window=None, exact=False, nrep=8, out=print):
    """Runs the cases, and prints a table with one line per case. Returns the dicts of :func:`run_case`.

    ``names``: a list of names, or None for all cases. ``window``: the name of a file for :func:`read_window`. If it is given, it is the only
    case, unless there are ``names``."""
    if names is None:
        names = CASE_NAMES if (window is None) else ()
    cases = [make_case(name) for name in names] + ([read_window(window)] if (window is not None) else [])

    out(_table_header(exact))
    res = []
    for case in cases:
        res.append(run_case(case, nrep=nrep, exact=exact))
        out(_table_row(res[-1]))
    for r in res:
        if any(r['failed']):
            out(f"{r['name']}: {sum(r['failed'])} of {nrep} fits have failed")
    out('\n' + _LEGEND + (('\n' + _LEGEND_EXACT) if exact else ''))
    return res
