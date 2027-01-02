"""Randomized unit tests for bonsai's running variance estimator.

The classes tested are ChimeVarianceRingbuf and ChimeVarianceEstimator.

Dispatched from ``python -m pirate_frb test --cfrb``.

These test properties that follow from the definitions (notes/chimefrb.tex, sections 5.3, 8 and
9), rather than a second copy of the algorithm. Whether the port IS bonsai's algorithm is the job
of the spot checks in misc/chimefrb/spot_checks/ (variance_record/, estimator_steps/,
trigger_mask/, running_estimator/), which need the old pipeline and are not part of this suite.

Most estimator tests drive a constant record and a constant measurement, for which the answer is
known: once a bin's sweeps lie entirely in the constant part of the record, and the whole ring
buffer of nt_max iterations has seen it, Omega = m^(-1/2). Before that, the median may include
iterations from the record's startup ramp, so only bounds hold.
"""

import numpy as np

from .ChimeVarianceRingbuf import ChimeVarianceRingbuf, make_delim, variance_record
from .ChimeVarianceEstimator import ChimeVarianceEstimator
from ..tests.pipeline_testutils import default_rng as _default_rng


# Float64 throughout, and nothing is summed over many terms: these tolerances are roundoff.
RTOL = 1.0e-12


def _expect_raise(exc, f, *args, **kwds):
    try:
        f(*args, **kwds)
    except exc:
        return
    raise AssertionError(f'expected {getattr(f, "__name__", f)}() to raise {exc.__name__}')


def _assert_close(got, want, what, scale=None):
    """Asserts that elementwise |got - want| <= RTOL * max(|want|, scale).

    Here, 'scale' is the size of the numbers the values were computed from (default: the largest
    |want|)."""
    (got, want) = (np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64))
    if scale is None:
        scale = np.abs(want).max(initial=0.0)
    err = np.abs(got - want)
    tol = RTOL * np.maximum(np.abs(want), scale)
    if not np.all(err <= tol):
        i = np.unravel_index(np.argmax(err - tol), err.shape)
        raise AssertionError(f'{what}: got {got[i]!r}, want {want[i]!r} at index {i}')


def _odd_round(n):
    """The estimator's run length, rounded down to an odd number (0 stays 0)."""
    return n - ((n > 0) & (n % 2 == 0))


####################################   ChimeVarianceRingbuf   ####################################


def _random_ringbuf(rng):
    nfreq_bins = int(rng.integers(1, 21))
    nt_chunk = int(rng.choice([1, 7, 64, 1000, 4096]))
    freq_lo = rng.uniform(100.0, 1000.0)
    freq_hi = freq_lo * rng.uniform(1.05, 4.0)
    capacity = int(rng.integers(3, 13))
    return ChimeVarianceRingbuf(freq_lo, freq_hi, nfreq_bins, nt_chunk, capacity=capacity)


def _random_entries(rng, n, nfreq_bins):
    """'n' record entries, with zeros in a random fraction of them (sometimes none)."""
    v = rng.uniform(0.1, 2.0, size=(n, nfreq_bins))
    p = np.clip(rng.uniform(-0.2, 0.5), 0.0, 1.0)
    v[rng.uniform(size=v.shape) < p] = 0.0
    return v


def _reference_eval(hist, nt_chunk, f, ns):
    """The variance record, evaluated by its definition.

    It is zero at times <= 0, linear between the knots (0, 0) and ((k+1) * nt_chunk, hist[k]), and
    extrapolated linearly past the last knot."""

    ns = np.asarray(ns, dtype=np.float64)
    t = np.arange(len(hist) + 1) * float(nt_chunk)
    y = np.concatenate([[0.0], hist[:, f]])
    ret = np.interp(ns, t, y)
    past = (ns > t[-1])
    ret[past] = y[-1] + (ns[past] - t[-1]) * (y[-1] - y[-2]) / nt_chunk
    ret[ns <= 0] = 0.0
    return ret


def _check_ringbuf_eval(rng):
    """Checks the ring buffer's eval() against the record's definition.

    The times are random in the valid range, and the range check is tested outside it. The records
    are pushed past the capacity in some draws, so that the ring buffer wraps."""

    vrb = _random_ringbuf(rng)
    (C, cap, nfb) = (vrb.nt_chunk, vrb.capacity, vrb.nfreq_bins)
    nchunks = int(rng.integers(0, 3 * cap + 1))
    hist = _random_entries(rng, nchunks, nfb)
    for v in hist:
        vrb.push(v)
    assert vrb.nchunks == nchunks

    # The valid range, in chunks, is (lo, hi). Draw times uniformly in it, plus the knots in it,
    # plus time 0 and the sliver past the last knot (if they are in it).
    (lo, hi) = (nchunks - cap + 2.001, nchunks + 0.001)
    nc = list(rng.uniform(lo, hi, size=20))
    nc += [k for k in range(int(np.ceil(lo)), int(np.floor(hi)) + 1) if lo < k < hi]
    nc += [x for x in (0.0, nchunks + 0.0005) if lo < x < hi]

    for x in nc:
        f = int(rng.integers(nfb))
        ns = x * C
        want = _reference_eval(hist, C, f, [ns])[0] if (nchunks > 0) else 0.0
        _assert_close(vrb.eval(f, ns), want, f'ChimeVarianceRingbuf.eval({f}, {ns})', scale=2.0)

    for x in (lo - rng.uniform(1.0e-6, 3.0), hi + rng.uniform(1.0e-6, 3.0)):
        _expect_raise(ValueError, vrb.eval, int(rng.integers(nfb)), x * C)

    _expect_raise(ValueError, vrb.eval, nfb, 0.0)
    _expect_raise(ValueError, vrb.push, np.ones(nfb + 1))
    _expect_raise(ValueError, vrb.push, -np.ones(nfb))
    _expect_raise(ValueError, vrb.push, np.full(nfb, np.nan))


def _check_ringbuf_sweep(rng):
    """Checks that eval_sweep() is the min and max of eval() at the edges of each bin.

    These are eval()'s values at the two times where the sweep crosses each bin's edges, so it
    brackets eval() along the bin's part of the sweep whenever no knot of the record lies inside
    that part. (When one does, the record can go outside the bracket between the two times: bonsai's
    estimator does not see such an excursion.) Also the update=True chaining, broadcasting, and
    frac_delay."""

    vrb = _random_ringbuf(rng)
    (C, cap, nfb) = (vrb.nt_chunk, vrb.capacity, vrb.nfreq_bins)
    nchunks = int(rng.integers(1, 3 * cap + 1))
    hist = _random_entries(rng, nchunks, nfb)
    for v in hist:
        vrb.push(v)

    fd = vrb.frac_delay
    assert (fd[0] == 1.0) and (fd[-1] == 0.0) and np.all(np.diff(fd) < 0)

    # Sweeps whose times all lie in the valid range: ns_d < (hi - lo) chunks, log-uniform so
    # that some sweeps are much shorter than a chunk (and most of their bins contain no knot).
    (lo, hi) = (nchunks - cap + 2.001, nchunks + 0.001)
    nsweeps = 6
    width = (hi - lo) * C
    margin = 1.0e-6 * width
    ns_d = width * np.exp(rng.uniform(np.log(1.0e-3), np.log(0.99), size=nsweeps))
    ns_f = rng.uniform(lo * C + ns_d + margin, hi * C - margin)

    out = vrb.eval_sweep(ns_d, ns_f)
    assert out.shape == (nsweeps, nfb, 2)

    nbracketed = 0
    for s in range(nsweeps):
        _assert_close(vrb.eval_sweep(ns_d[s], ns_f[s]), out[s], 'eval_sweep(), scalar vs broadcast')

        t = ns_f[s] - ns_d[s] * fd     # times at the bin edges, increasing
        for i in range(nfb):
            ends = _reference_eval(hist, C, i, [t[i], t[i+1]])
            _assert_close(out[s, i], [ends.min(), ends.max()], f'eval_sweep() in bin {i}', scale=2.0)

            # Knots are at integer chunks, including time 0 (where the record starts).
            (a, b) = (t[i] / C, t[i+1] / C)
            if np.ceil(a) >= b:
                x = rng.uniform(t[i], t[i+1], size=4)
                v = np.array([vrb.eval(i, xx) for xx in x])
                tol = RTOL * max(1.0, np.abs(out[s, i]).max())
                assert np.all((v >= out[s, i, 0] - tol) & (v <= out[s, i, 1] + tol)), \
                    f'eval_sweep() does not bracket eval() in bin {i}, which contains no knot'
                nbracketed += 1

    # update=True: the union of two brackets.
    acc = vrb.eval_sweep(ns_d[0], ns_f[0], out=np.zeros((nfb, 2)))
    for s in range(1, nsweeps):
        vrb.eval_sweep(ns_d[s], ns_f[s], out=acc, update=True)
    _assert_close(acc[:, 0], out[:, :, 0].min(axis=0), 'eval_sweep(update=True), min')
    _assert_close(acc[:, 1], out[:, :, 1].max(axis=0), 'eval_sweep(update=True), max')

    _expect_raise(ValueError, vrb.eval_sweep, -1.0, ns_f[0])
    _expect_raise(ValueError, vrb.eval_sweep, ns_d[0], ns_f[0], None, True)


def _check_variance_record(rng):
    """Checks variance_record(), for numpy and cupy input.

    It is the mean of W^2 V over each bin's channels. Bins hold equal channel counts, up to one."""
    import cupy as cp

    nfreq = int(rng.integers(1, 3000))
    nfb = int(rng.integers(1, min(nfreq, 20) + 1))

    edges = make_delim(0, nfreq, nfb)
    sizes = np.diff(edges)
    assert (edges[0] == 0) and (edges[-1] == nfreq) and (sizes.max() - sizes.min() <= 1) and (sizes.min() >= 1)

    (V, W) = rng.uniform(0.0, 2.0, size=(2, nfreq)).astype(np.float32)
    for a in (V, W):
        a[rng.uniform(size=nfreq) < 0.2] = 0.0

    # A matrix that averages over each bin, rather than a loop over bins.
    M = np.zeros((nfb, nfreq))
    for b in range(nfb):
        M[b, edges[b]:edges[b+1]] = 1.0 / sizes[b]
    want = M @ (W.astype(np.float64)**2 * V)

    got = variance_record(V, W, nfb)
    assert isinstance(got, np.ndarray) and (got.dtype == np.float64)
    _assert_close(got, want, 'variance_record(numpy)')

    got = variance_record(cp.asarray(V), cp.asarray(W), nfb)
    assert isinstance(got, np.ndarray) and (got.dtype == np.float64)
    _assert_close(got, want, 'variance_record(cupy)')

    _expect_raise(ValueError, variance_record, V, np.append(W, W[:1]), nfb)
    _expect_raise(ValueError, variance_record, V[None], W[None], nfb)
    _expect_raise(ValueError, variance_record, V, W, nfreq + 1)


###################################   ChimeVarianceEstimator   ###################################


def _random_estimator(rng, max_sweep_iters=20):
    """A ChimeVarianceEstimator with random parameters, and its own ChimeVarianceRingbuf.

    The geometry is drawn so that runs stay short: a bin's sweep covers at most
    'max_sweep_iters' iterations, and a chunk at most 4. The chunks and iterations are aligned
    in one of three ways: several iterations per chunk (bonsai's cadence), several chunks per
    iteration, or not at all.
    """
    nbins = int(rng.integers(1, 10))
    (nspec, nprof) = (int(rng.integers(1, 4)), int(rng.integers(1, 5)))
    nt_max = int(rng.integers(1, 14))
    nt_min = int(rng.integers(1, nt_max + 1))
    if (nt_min == nt_max) and (nt_max % 2 == 0):
        nt_min -= 1     # an even nt_min == nt_max is an error

    nclip = 0 if (rng.uniform() < 0.3) else int(rng.integers(1, 41))
    ndm = nclip + nbins + (0 if (rng.uniform() < 0.1) else int(rng.integers(0, 600)))
    t_pad = 0 if (rng.uniform() < 0.3) else int(rng.integers(1, 65))
    dsfac = float(rng.choice([0.25, 0.5, 1.0, 1.0, 2.0, 4.0, 8.0]))
    thr = float(rng.uniform(0.05, 0.5))

    # nt_iter is a multiple of 4, so that an iteration is a whole number of data samples.
    sweep_iters = int(rng.integers(1, max_sweep_iters + 1))
    nt_iter = 4 * int(np.ceil((ndm + t_pad) / (4 * sweep_iters)))
    L = int(nt_iter * dsfac)     # data samples per iteration

    k = int(rng.integers(1, 5))
    kind = int(rng.integers(3))
    if (kind == 1) and (L % k == 0):
        nt_chunk = L // k                                 # an iteration spans k chunks
    elif kind == 2:
        nt_chunk = int(rng.integers(1, 4 * L + 1))        # unaligned
    else:
        nt_chunk = k * L                                  # a chunk holds k iterations

    # Bonsai's capacity rule (see the ChimeVarianceRingbuf constructor) has a margin of only
    # 0.001 chunk. Here the iteration may span chunks, so it is added to the sweep, and so is
    # 0.01 chunk of slack. Sometimes the capacity is larger.
    nfb = int(rng.integers(1, 17))
    capacity = int(np.floor(dsfac * (ndm + nt_iter) / nt_chunk + 0.01)) + 4 + int(rng.integers(0, 3))
    freq_lo = rng.uniform(100.0, 1000.0)
    vrb = ChimeVarianceRingbuf(freq_lo, freq_lo * rng.uniform(1.05, 4.0), nfb, nt_chunk, capacity=capacity)

    # T is positive, with zeros in some elements: a DM bin still has a nonzero prediction from
    # the frequency bins that are left.
    T = rng.uniform(0.1, 1.0, size=(nfb, nbins, nspec, nprof))
    T[rng.uniform(size=T.shape) < 0.1] = 0.0
    T[0] = np.maximum(T[0], 0.05)

    return ChimeVarianceEstimator(T, vrb, ndm, nt_iter=nt_iter, t_pad=t_pad, dsfac=dsfac, nclip=nclip,
                                  nt_min=nt_min, nt_max=nt_max, stability_threshold=thr)


def _clone(est):
    """An estimator with the same parameters and a fresh ChimeVarianceRingbuf."""
    v = est.vrb
    vrb = ChimeVarianceRingbuf(v.freq_lo, v.freq_hi, v.nfreq_bins, v.nt_chunk, capacity=v.capacity)
    return ChimeVarianceEstimator(est.T, vrb, est.ndm, nt_iter=est.nt_iter, t_pad=est.t_pad, dsfac=est.dsfac,
                                  nclip=est.nclip, dm_offset=est.dm_offset, nt_min=est.nt_min, nt_max=est.nt_max,
                                  stability_threshold=est.stability_threshold)


# The geometry of iteration l, from notes/chimefrb.tex, section 8.2, in data samples. A bin's
# sweeps reach back to 'earliest' (its upper DM edge, from the iteration's first output sample)
# and forward to 'latest' (the iteration's last output sample, at the bottom of the band).

def _earliest(est, l):
    return est.dsfac * (l * est.nt_iter - est.t_pad - est.bin_edges[1:])

def _latest(est, l):
    return est.dsfac * ((l + 1) * est.nt_iter - est.t_pad)

def _valid(est, l):
    """The bins with a prediction.

    These are the bins where no DM's sweep (from the iteration's first sample) starts before time
    0."""
    return est.bin_edges[1:] <= (l * est.nt_iter - est.t_pad + 1)

def _first_good(est):
    """Per bin, the first iteration whose sweeps lie entirely after the end of chunk 0.

    That is where the record becomes the value of entry 0 (and constant, for a constant record)."""
    l = np.ceil((est.vrb.nt_chunk / est.dsfac + est.t_pad + est.bin_edges[1:]) / est.nt_iter).astype(int)
    return np.maximum(l, 0)


def _update(est, entry, m):
    """Push the record entries the next iteration needs, entry(k) for chunk k, then update()."""
    latest = _latest(est, est.niter)
    while est.vrb.nchunks * est.vrb.nt_chunk < latest:
        est.vrb.push(entry(est.vrb.nchunks))
    return est.update(m)


def _constant_input(rng, est):
    c = rng.uniform(0.5, 2.0, size=est.vrb.nfreq_bins)
    m = rng.uniform(0.5, 2.0, size=est.omega.shape)
    return (c, m)


def _check_constant(rng):
    """Checks Omega and the prediction for a constant record and constant m.

    No weight before a bin has a prediction; Omega = m^(-1/2) once the ring buffer holds only
    iterations whose sweeps see the constant record; and in between, any nonzero weight is within
    the stability threshold of it. Also the prediction ``vhat``: zero without a prediction, both
    brackets T c once the sweeps see only the constant record, and a new array at every update."""

    est = _random_estimator(rng)
    (c, m) = _constant_input(rng, est)
    target = m**-0.5
    warm = _first_good(est) + est.nt_max - 1          # per bin
    good = _first_good(est)
    bound = np.sqrt(1.0 + est.stability_threshold) * (1.0 + RTOL)
    vpred = np.einsum('fbsp,f->bsp', est.T, c)        # the prediction, once the sweeps see only c
    assert np.all(est.vhat == 0.0) and (est.vhat.shape == est.omega.shape + (2,))

    for l in range(int(warm.max()) + 3):
        vhat_prev = est.vhat.copy()
        vhat_ref = est.vhat
        omega = _update(est, lambda k: c, m)
        assert est.niter == l + 1
        assert np.array_equal(vhat_ref, vhat_prev), f'update() changed the previous vhat array in place, iteration {l}'

        valid = _valid(est, l)
        assert np.all(omega[~valid] == 0.0), f'nonzero weight in a bin without a prediction, iteration {l}'

        # vhat: zero without a prediction, and both brackets equal to T c once the sweeps lie
        # after chunk 0 (where the record ramps up from zero).
        assert np.all(est.vhat[~valid] == 0.0), f'nonzero vhat in a bin without a prediction, iteration {l}'
        g = (l >= good)
        _assert_close(est.vhat[g, ..., 0], vpred[g], f'vhat^- for constant input, iteration {l}')
        _assert_close(est.vhat[g, ..., 1], vpred[g], f'vhat^+ for constant input, iteration {l}')

        w = (l >= warm)
        _assert_close(omega[w], target[w], f'Omega for constant input, iteration {l}')

        r = (omega * m**0.5)[omega > 0]
        assert np.all((r < bound) & (r > 1.0 / bound)), f'Omega outside the stability bound, iteration {l}'


def _check_predict_finish(rng):
    """predict() and finish() against update(), on a random record and random m.

    The record and m both have zeros. The results are equal. predict() returns where the weight will be
    nonzero, except where m is 0. Calls in the wrong order, bad arguments, and a record that is too
    short raise, and change nothing."""

    est = _random_estimator(rng)
    twin = _clone(est)
    nfb = est.vrb.nfreq_bins
    niter = int(_first_good(est).max()) + est.nt_max + int(rng.integers(1, 10))
    sigma = rng.uniform(0.0, 0.1)
    c = rng.uniform(0.5, 2.0, size=nfb)
    (ok, nzero) = (np.zeros(est.omega.shape, dtype=bool), 0)

    for l in range(niter):
        m = rng.uniform(0.5, 2.0, size=est.omega.shape) * (rng.uniform(size=est.omega.shape) > 0.03)

        _expect_raise(RuntimeError, est.finish, m)
        if np.any(_valid(est, l)) and (est.vrb.nchunks * est.vrb.nt_chunk < _latest(est, l) - 0.01 * est.vrb.nt_chunk):
            _expect_raise(ValueError, est.predict)       # the record doesn't cover this iteration yet

        while est.vrb.nchunks * est.vrb.nt_chunk < _latest(est, l):
            c = np.where(rng.uniform(size=nfb) < 0.02, 0.0, c * np.exp(rng.normal(0.0, sigma, size=nfb)))
            for e in (est, twin):
                e.vrb.push(c)
            c = np.where(c == 0, rng.uniform(0.5, 2.0, size=nfb), c)

        stable = est.predict()
        assert (stable.dtype, stable.shape, est.niter) == (bool, est.omega.shape, l)
        if rng.uniform() < 0.2:
            _expect_raise(RuntimeError, est.predict)
            _expect_raise(RuntimeError, est.update, m)
            _expect_raise(ValueError, est.finish, -1.0 - m)
        got = est.finish(m)
        want = twin.update(m)

        assert np.array_equal(got, want) and np.array_equal(est.vhat, twin.vhat) and (est.niter == twin.niter == l + 1), \
            f'predict() and finish() disagree with update(), iteration {l}'
        assert np.array_equal(want > 0, stable & (m > 0)), f'the flags from predict() are wrong, iteration {l}'
        ok |= stable
        nzero += int(np.count_nonzero(stable & (m == 0)))
    return (int(ok.sum()), nzero)        # elements that were ever stable, and those where only m = 0 made the weight 0


def _check_step(rng):
    """Constant input, then a step in the record by a factor s, in every frequency bin.

    A step by more than the stability threshold (with 5% to spare) breaks the run at iteration
    l1, the first whose sweeps all lie after the step. The run can only reach back to iteration
    l0 + 1, where l0 is the last whose sweeps all lie before it, so Omega = 0 at l1 whenever
    that is too short for nt_min. A step by less than the threshold never zeroes Omega. Either
    way, Omega is back to m^(-1/2) once the ring buffer holds only iterations after l1.
    """

    # Short sweeps, so that the run from l0 to l1 is often shorter than nt_min.
    est = _random_estimator(rng, max_sweep_iters=int(rng.choice([2, 20])))
    (c, m) = _constant_input(rng, est)
    target = m**-0.5
    (C, thr) = (est.vrb.nt_chunk, est.stability_threshold)

    big = (rng.uniform() < 0.5)
    s = rng.uniform(1.05 * (1 + thr), 3.0) if big else rng.uniform(1.0, (1 + thr) / 1.05)
    s = s if (rng.uniform() < 0.5) else 1.0 / s

    # The step is in entry k_s, after every bin has warmed up (as in _check_constant()).
    warm = _first_good(est) + est.nt_max - 1
    k_s = int(np.ceil(_latest(est, warm.max() + 1) / C)) + int(rng.integers(0, 3))

    l0 = int(np.floor((k_s * C / est.dsfac + est.t_pad) / est.nt_iter)) - 1
    l1 = np.ceil(((k_s + 1) * C / est.dsfac + est.t_pad + est.bin_edges[1:]) / est.nt_iter).astype(int)
    assert np.all(_latest(est, l0) <= k_s * C) and (_latest(est, l0 + 1) > k_s * C)
    assert np.all(l0 >= warm)

    for l in range(int(l1.max()) + est.nt_max + 1):
        omega = _update(est, lambda k: c * (s if (k >= k_s) else 1.0), m)

        w = (l >= warm) & ((l <= l0) | (l >= l1 + est.nt_max - 1))
        _assert_close(omega[w], target[w], f'Omega around a step by {s}, iteration {l}')

        if not big:
            assert np.all(omega[l >= warm] > 0), f'a step by {s} < 1 + threshold zeroed Omega, iteration {l}'
        else:
            z = (l == l1) & (_odd_round(l1 - l0) < est.nt_min)
            assert np.all(omega[z] == 0), f'a step by {s} did not zero Omega at iteration {l}'


def _check_pulse(rng):
    """Checks that a one-iteration spike in m leaves Omega unchanged.

    The spike is up or down, the input is otherwise constant, and the median must be over at least 3
    iterations."""

    est = _random_estimator(rng)
    (c, m) = _constant_input(rng, est)
    target = m**-0.5
    warm = _first_good(est) + est.nt_max - 1

    lp = int(warm.max()) + int(rng.integers(0, 5))
    spike = np.where(rng.uniform(size=m.shape) < rng.uniform(0.1, 1.0), 10.0 ** rng.uniform(1, 3), 1.0)
    spike = spike if (rng.uniform() < 0.5) else 1.0 / spike

    for l in range(lp + est.nt_max + 2):
        omega = _update(est, lambda k: c, m * (spike if (l == lp) else 1.0))
        if (_odd_round(est.nt_max) >= 3) and (l >= warm.max()):
            _assert_close(omega, target, f'Omega with a spike in m at iteration {lp}, iteration {l}')


def _check_scaling(rng):
    """Checks how Omega scales with m and the record.

    m -> c*m gives Omega -> Omega/sqrt(c). Scaling the record and m together by c gives the
    same. Random input with drifts, steps and zeros, so that both stable and unstable stretches
    occur. The record is scaled by a power of two, which is exact, so that no stability decision
    can change."""

    est1 = _random_estimator(rng)
    (est2, est3) = (_clone(est1), _clone(est1))
    (nfb, shape) = (est1.vrb.nfreq_bins, est1.omega.shape)

    # Random walks, with occasional big steps and zeros.
    niter = int(_first_good(est1).max()) + 3 * est1.nt_max
    nchunks = int(np.ceil(_latest(est1, niter) / est1.vrb.nt_chunk)) + 1
    sigma = rng.uniform(0.0, 0.1)
    rec = np.exp(np.cumsum(rng.normal(0.0, sigma, size=(nchunks, nfb)), axis=0))
    rec *= np.where(rng.uniform(size=(nchunks, 1)) < 0.05, 3.0, 1.0)
    rec[rng.uniform(size=rec.shape) < 0.02] = 0.0
    m = rng.uniform(0.5, 2.0, size=(niter,) + shape)
    m[rng.uniform(size=m.shape) < 0.02] = 0.0

    c = 10.0 ** rng.uniform(-3, 3)
    p = 2.0 ** int(rng.integers(-10, 11))

    for l in range(niter):
        om1 = _update(est1, lambda k: rec[k], m[l])
        om2 = _update(est2, lambda k: rec[k], c * m[l])
        om3 = _update(est3, lambda k: p * rec[k], p * m[l])
        assert np.array_equal(om1 > 0, om2 > 0) and np.array_equal(om1 > 0, om3 > 0)
        _assert_close(om2, om1 / np.sqrt(c), f'Omega with m scaled by {c}, iteration {l}')
        _assert_close(om3, om1 / np.sqrt(p), f'Omega with the record and m scaled by {p}, iteration {l}')


def _bin_coordinate(est, dm):
    """Position on the axis where bin b's center is at b, and nclip below it.

    The bins have equal width over [nclip, ndm), as in notes/chimefrb.tex, section 8.2. The
    expression is the class's, so that the two round alike at a bin center."""
    return np.maximum(np.asarray(dm, dtype=np.float64) - est.nclip, 0) * est.nbins / (est.ndm - est.nclip) - 0.5


def _check_interpolate(rng):
    """Checks interpolate() from bin weights to DM indices.

    It is exact on bin weights that are linear in the bin index, extrapolated below the first bin
    center (down to nclip) and constant above the last; and 0 wherever one of the two bins a
    position interpolates from has weight 0."""

    est = _random_estimator(rng)
    (nbins, ndm, nclip) = (est.nbins, est.ndm, est.nclip)

    # Positions: random, every integer, nclip and below, the bin centers, and ndm.
    centers = nclip + (np.arange(nbins) + 0.5) * (ndm - nclip) / nbins
    dm = np.concatenate([rng.uniform(0, ndm, size=50), np.arange(ndm + 1), [nclip, ndm], centers])

    # Linear weights, positive at every bin center, with zeros in a random fraction of bins.
    # (With one bin, the "line through the first two bins" is a constant.)
    alpha = rng.uniform(1.0, 2.0, size=(est.nspec, est.nprof))
    beta = rng.uniform(-1.0, 1.0, size=alpha.shape) * alpha / nbins * (nbins > 1)
    lin = alpha + beta * np.arange(nbins).reshape(-1, 1, 1)
    p = np.clip(rng.uniform(-0.5, 0.5), 0.0, 1.0)
    est.omega = lin * (rng.uniform(size=lin.shape) >= p)

    x = _bin_coordinate(est, dm)
    want = alpha + beta * np.clip(x, -0.5, nbins - 1).reshape(-1, 1, 1)

    # The two bins each position interpolates from: the line through bins 0 and 1 below bin 0's
    # center, bin nbins-1 alone above its center.
    b0 = np.clip(np.floor(x), 0, nbins - 1).astype(int)
    b1 = np.where(x < nbins - 1, np.minimum(b0 + 1, nbins - 1), nbins - 1)
    live = (est.omega[b0] > 0) & (est.omega[b1] > 0)

    got = est.interpolate(dm)
    assert got.shape == (len(dm), est.nspec, est.nprof)
    assert np.all(got[~live] == 0), 'interpolate(): nonzero next to a zero bin'
    _assert_close(got[live], want[live], 'interpolate() on linear weights')

    _expect_raise(ValueError, est.interpolate, [-0.1])
    _expect_raise(ValueError, est.interpolate, [ndm + 0.1])
    _expect_raise(ValueError, est.interpolate, [np.nan])


def _check_trigger_mask(rng):
    """Checks trigger_mask() against a brute-force evaluation.

    The brute force finds the bins each cell interpolates from: set one bin's weight to zero, and
    see which DM indices interpolate() zeroes."""

    est = _random_estimator(rng)
    (nbins, ndm) = (est.nbins, est.ndm)

    use = np.zeros((ndm, nbins), dtype=bool)     # use[d, b]: DM index d interpolates from bin b
    for b in range(nbins):
        est.omega = np.ones(est.omega.shape)
        est.omega[b] = 0.0
        use[:, b] = (est.interpolate(np.arange(ndm))[:, 0, 0] == 0)

    # Random weights with zeros, in single elements and in whole bins.
    est.omega = rng.uniform(0.5, 2.0, size=est.omega.shape)
    est.omega[rng.uniform(size=est.omega.shape) < np.clip(rng.uniform(-0.1, 0.3), 0, 1)] = 0.0
    est.omega[rng.uniform(size=nbins) < 0.2] = 0.0

    divisors = [k for k in range(1, ndm + 1) if ndm % k == 0]
    ndm_coarse = int(rng.choice(divisors))
    cells = use.reshape(ndm_coarse, ndm // ndm_coarse, nbins).any(axis=1)     # (ndm_coarse, nbins)

    for flags in (est.bin_flags(), rng.uniform(size=(nbins, int(rng.integers(1, 4)))) < 0.7):
        want = (cells.astype(int) @ (~flags).astype(int)) > 0
        got = est.trigger_mask(ndm_coarse, flags)
        assert np.array_equal(got, want), f'trigger_mask({ndm_coarse}) disagrees with brute force'

    assert np.array_equal(est.trigger_mask(ndm_coarse), est.trigger_mask(ndm_coarse, est.bin_flags()))
    assert np.array_equal(est.bin_flags(), np.all(est.omega > 0, axis=2))

    if ndm > 1:
        _expect_raise(ValueError, est.trigger_mask, [k for k in range(2, ndm + 2) if ndm % k][0])
    _expect_raise(ValueError, est.trigger_mask, ndm_coarse, np.ones((nbins + 1, 1), dtype=bool))


def _check_bad_arguments(rng):
    est = _random_estimator(rng)
    (T, vrb, ndm) = (est.T, est.vrb, est.ndm)
    kw = dict(nt_iter=est.nt_iter, t_pad=est.t_pad, dsfac=est.dsfac, nclip=est.nclip)

    k = 2 * int(rng.integers(1, 7))
    _expect_raise(ValueError, ChimeVarianceEstimator, T, vrb, ndm, **kw, nt_min=k, nt_max=k)
    ChimeVarianceEstimator(T, vrb, ndm, **kw, nt_min=k-1, nt_max=k)        # fine
    ChimeVarianceEstimator(T, vrb, ndm, **kw, nt_min=k+1, nt_max=k+1)      # fine
    _expect_raise(ValueError, ChimeVarianceEstimator, T, vrb, ndm, **kw, nt_min=3, nt_max=2)
    _expect_raise(ValueError, ChimeVarianceEstimator, T, vrb, est.nclip + est.nbins - 1, **kw)
    _expect_raise(ValueError, ChimeVarianceEstimator, T[0], vrb, ndm, **kw)
    _expect_raise(ValueError, ChimeVarianceEstimator, np.concatenate([T, T]), vrb, ndm, **kw)
    _expect_raise(ValueError, ChimeVarianceEstimator, -T, vrb, ndm, **kw)
    _expect_raise(TypeError, ChimeVarianceEstimator, T, None, ndm, **kw)
    _expect_raise(ValueError, ChimeVarianceEstimator, T, vrb, ndm, **dict(kw, dsfac=0.0))

    m = np.ones(est.omega.shape)
    _expect_raise(ValueError, est.update, m[None])
    _expect_raise(ValueError, est.update, -m)
    _expect_raise(ValueError, est.update, m * np.nan)
    assert est.niter == 0

    # An update() whose sweeps the record does not reach yet raises, and changes nothing. (Only
    # when some bin has a prediction: otherwise nothing is evaluated.)
    while not np.any(_valid(est, est.niter)):
        _update(est, lambda k: np.ones(vrb.nfreq_bins), m)
    n = est.niter
    if vrb.nchunks * vrb.nt_chunk < _latest(est, n) - 0.01 * vrb.nt_chunk:
        _expect_raise(ValueError, est.update, m)
        assert est.niter == n


def test_chime_variance_estimator(iteration=0, rng=None):
    rng = _default_rng(rng)

    _check_ringbuf_eval(rng)
    _check_ringbuf_sweep(rng)
    _check_variance_record(rng)

    _check_constant(rng)
    _check_predict_finish(rng)
    _check_step(rng)
    _check_pulse(rng)
    _check_scaling(rng)
    _check_interpolate(rng)
    _check_trigger_mask(rng)
    _check_bad_arguments(rng)
