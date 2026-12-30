"""Unit test of the numerical pitfalls of the joint spline fit (fit_cases.py), at 1024 channels.

Dispatched from ``python -m pirate_frb test --cfrb``. (``pirate_frb cfrb fit_cases`` has the same cases with 16384 channels.)
It checks that the errors are not larger than usual. It is NOT a test that a bad fit is flagged: some of them are not.
"""

import os
import tempfile

import numpy as np

from .fit_cases import CASE_NAMES, EXACT_RELRES, _table_row, make_case, read_window, run_case
from .ReferenceJointDetrender import joint_detrend_cg
from .test_joint_detrender import _kernel_mask, random_fit_weights
from .test_pipeline import _expect_raise
from .testutils import default_rng
from .utils import unpack_rfi_mask


# The largest leak that is allowed, run_case()['leak'], for a fit that converged and for one that was stopped. About 3 times the
# largest one that was MEASURED (600 simulations of every case, with 64 and with 1024 mask channels).
LEAK_LIMITS = {
    'easy': (0.018, 0.018),
    'staircase': (0.4, 0.5),
    'coarse_staircase': (0.8, 1.0),
    'diagonal_band': (0.5, 0.5),
    'linked_blocks': (0.15, 0.4),
    'sparse_channels': (11.0, 11.0),
    'interval_edges': (0.6, 1.8),
    'few_good_samples_1': (0.3, 0.6),
    'few_good_samples_2': (0.12, 0.4),
    'few_good_samples_3': (0.5, 0.5),
    'few_good_samples_4': (0.3, 0.3),
    'few_good_samples_5': (0.12, 0.12),
    'few_good_samples_6': (2.1, 6.6),
    'large_offsets': (0.018, 0.018),
}

# Cases where the fit in float64 converges fast, and the largest 'subband_error' that is allowed there: about 3 times the largest
# one that was MEASURED (130 simulations).
EXACT_LIMITS = {'easy': 1.5e-4, 'linked_blocks': 8.0e-4, 'sparse_channels': 5.0e-3, 'few_good_samples_5': 1.2e-2}


def random_case(rng, names):
    """A random case of 1024 channels, with 64 or 1024 mask channels, which use different kernels."""
    name = str(rng.choice(names))
    nfreq_rfi = 1024 if name.startswith('few_good_samples') else int(rng.choice([64, 1024]))
    return make_case(name, 1024, nfreq_rfi)


def check_case(rng, measure=None):
    """One random case. With ``measure`` (a list), append the result of run_case() instead of asserting the limits."""
    case = random_case(rng, CASE_NAMES)
    r = run_case(case, nrep=4, seed=int(rng.integers(1 << 30)))
    if measure is not None:
        measure.append(r)
        return
    where = f'fit_cases, {case.name}, {len(case.rfi_mask)} mask channels: {r}'
    for (leak, reason) in zip(r['leak'], r['leak_reason']):
        assert leak <= LEAK_LIMITS[case.name][reason not in ('converged', 'nothing_to_solve')], where
    assert not any(r['failed']), where
    if case.name.startswith('few_good_samples'):
        assert 'guard' in r['reason'] or max(r['iterations']) >= 6, where     # the mask is still a hard one
    assert _table_row(r).startswith(case.name)


def check_exact(rng, measure=None):
    """The fit in float64 on the GPU as part of run_case(), and a case that comes from a file."""
    case = random_case(rng, list(EXACT_LIMITS))
    seed = int(rng.integers(1 << 30))
    if rng.uniform() < 0.5:
        (nfreq, nt) = (len(case.variance), 32 * case.rfi_mask.shape[1])
        d = (np.sqrt(case.variance)[:, None] * (rng.normal(size=(nfreq, nt)) + 7.0)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            filename = os.path.join(tmp, case.name + '.npz')
            np.savez(filename, rfi_mask=case.rfi_mask, variance=case.variance, weights=case.weights, d=d)
            case = read_window(filename)
        assert np.array_equal(case.d, d)
    r = run_case(case, nrep=1, exact=True, seed=seed)
    if measure is not None:
        measure.append(r)
        return
    where = f'fit_cases, {case.name}, {len(case.rfi_mask)} mask channels: {r}'
    assert r['exact_relres'] <= EXACT_RELRES, where
    assert r['subband_error'] <= EXACT_LIMITS[case.name], where


def check_cg_on_gpu(rng, measure=None):
    """joint_detrend_cg() of cupy arrays against the same of numpy arrays, on a small random window."""
    import cupy as cp
    (nfreq, nt, nt_node, nfreq_intervals) = (16 * int(rng.integers(2, 6)), 32 * int(rng.integers(3, 9)), 32, 2)
    good = np.repeat(_kernel_mask(rng, 'well', nfreq // 16, nt), 16, axis=0)
    x = good * np.repeat(random_fit_weights(rng, 1, nfreq, nt // 32)[0].astype(np.float64), 32, axis=1)
    d = rng.normal(size=(nfreq, nt)) + rng.uniform(-10, 10, size=(nfreq, 1))
    (want, info) = joint_detrend_cg(d, x, nt_node, nfreq_intervals)
    (out, info_gpu) = joint_detrend_cg(cp.asarray(d), cp.asarray(x), nt_node, nfreq_intervals)
    err = float(np.abs(cp.asnumpy(out) - want).max())
    if (info['relres'] <= EXACT_RELRES) and (info_gpu['relres'] <= EXACT_RELRES):
        if measure is not None:
            measure.append(err)
            return
        assert err <= 1.0e-8, f'joint_detrend_cg(): cupy and numpy differ by {err:.3g}, (nfreq, nt) = {(nfreq, nt)}, {info}, {info_gpu}'


def _check_refusals():
    _expect_raise(ValueError, make_case, 'no_such_case', match='staircase')
    _expect_raise(ValueError, make_case, 'few_good_samples_1', 1024, 64)
    with tempfile.TemporaryDirectory() as tmp:
        filename = os.path.join(tmp, 'x.npz')
        case = make_case('easy', 1024, 64)
        np.savez(filename, rfi_mask=case.rfi_mask)
        _expect_raise(ValueError, read_window, filename, match='variance')
        np.savez(filename, rfi_mask=case.rfi_mask, variance=case.variance, weights=case.weights[:, 1:])
        _expect_raise(ValueError, read_window, filename, match='shapes')
    for name in CASE_NAMES:          # the masks do not change from one call to the next
        (a, b) = (make_case(name, 1024), make_case(name, 1024))
        assert np.array_equal(a.rfi_mask, b.rfi_mask) and (0.05 < unpack_rfi_mask(a.rfi_mask).mean() < 0.95)


def test_fit_cases(iteration=0, rng=None):
    """Three random cases, one of them against a fit in float64."""
    rng = default_rng(rng)
    if iteration == 0:
        _check_refusals()
    for _ in range(2):
        check_case(rng)
    check_exact(rng)
    check_cg_on_gpu(rng)
