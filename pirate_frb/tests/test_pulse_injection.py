"""Tests for SinglePulse injection / semantics (dispatched from 'pirate_frb test --sim').

test_pulse_injection(): builds frames of calibrated Gaussian noise with an injected pulse,
dequantizes, and checks:
  - the -8 sentinel is never produced;
  - the pulse is present at the right (freq, time) with roughly the right amplitude (a matched
    filter against the expected pulse); a reversed frequency mapping or wrong dt_sp would give ~0;
  - the off-pulse residual variance matches the per-zone noise variance;
  - the consistency + precondition checks throw on misuse.
  The pulse is injected at three (randomized) arrival times per call -- straddling t < 0
  (a negative arrival time, early samples clipped), fully inside the frame, and straddling
  t = ntime -- so inject_pulses()'s [0, ntime) clipping is exercised on both ends.
  A final block injects 0-3 pulses into one frame at a random dt_sp, often overlapping (an
  exact copy, or a distinct pulse a few samples away), and fits one amplitude per pulse, to
  check that overlapping pulses are summed.

test_pulse_invariants(): checks SinglePulse's sparse-representation invariants, using a pulse
whose arrival extends to t < 0 (mixed-sign freq_it0) to stress the negative-time regime: the
it_start/it_end bracketing invariant, integer-shift equivalence, shift_samples(), and the
add_to_timestream(out, out_it0) span contract.
"""

import numpy as np

from ..core import AssembledFrameAllocator, BumpAllocator, SlabAllocator, XEngineMetadata
from ..simpulse import SinglePulse
from ..utils import atomic_print


def _unpack_int4(frame):
    """(nfreq, ntime) signed int4 values of 'frame', sign-extended to int16."""
    b = np.asarray(frame.data).view(np.uint8).ravel()
    lo = (b & 0xF).astype(np.int16)
    hi = ((b >> 4) & 0xF).astype(np.int16)
    lo[lo >= 8] -= 16
    hi[hi >= 8] -= 16
    v = np.empty(2 * b.size, np.int16)
    v[0::2] = lo   # low nibble = even index
    v[1::2] = hi
    return v.reshape(frame.nfreq, frame.ntime)


def _dequantize(frame):
    """out[f,t] = scale[f, t//256] * v[f,t] + offset[f, t//256]."""
    v = _unpack_int4(frame).astype(np.float64)
    so = np.asarray(frame.scales_offsets).astype(np.float64)   # (nfreq, mpc, 2) = {scale, offset}
    scale = np.repeat(so[:, :, 0], 256, axis=1)                # (nfreq, ntime)
    offset = np.repeat(so[:, :, 1], 256, axis=1)
    return scale * v + offset


def _expected_pulse(sp, nfreq, ntime, dt_sp):
    """Dense (nfreq, ntime) expected pulse (post-scaled units) from sp's sparse arrays.

    Direct mapping (pulse channel f -> frame row f); frame time it maps to pulse time it + dt_sp.
    """
    it0 = np.asarray(sp.freq_it0)
    nt = np.asarray(sp.freq_nt)
    off = np.asarray(sp.freq_sd_off)
    sd = np.asarray(sp.sparse_data)
    out = np.zeros((nfreq, ntime), np.float64)
    for f in range(nfreq):
        for k in range(int(nt[f])):
            t = int(it0[f]) + k - dt_sp
            if 0 <= t < ntime:
                out[f, t] = sd[int(off[f]) + k]
    return out


def _make_frame(xmd, nbeams, nfreq, ntime):
    """Return one AssembledFrame from a fresh allocator.

    Returns (frame, allocator); keep the allocator alive (it owns the frame's
    slab)."""
    per_frame = nfreq * (ntime // 256) * 4 + nfreq * (ntime // 2)
    bump = BumpAllocator("af_rhost", 2 * nbeams * per_frame)
    slab = SlabAllocator(bump)
    alloc = AssembledFrameAllocator(slab, num_consumers=1, time_samples_per_chunk=ntime, throw_exception_if_empty=False)
    alloc.initialize_metadata(xmd)
    alloc.initialize_initial_chunk(0)
    fset = alloc.get_frame_set(0)
    return fset.frames[0], alloc


def _single_pulse(edges, variances, time_sample_ms, dm=10.0, snr=40.0, uat_sec=0.1):
    return SinglePulse(dm=dm, sm=0.0, intrinsic_width=2.0e-3, spectral_index=0.0,
                       undispersed_arrival_time_sec=uat_sec, time_sample_ms=time_sample_ms, snr=snr,
                       freq_edges_MHz=edges, freq_variances=variances)


def test_pulse_injection():
    atomic_print("  test_pulse_injection()...")

    nfreq = 64
    flo, fhi = 400.0, 800.0
    beam_ids = [0, 1]
    ntime = 2048
    dt_sp = 0

    # make_fiducial defaults noise_variance to 1.0 per zone; use that for V.
    xmd = XEngineMetadata.make_fiducial([nfreq], [nfreq], [flo, fhi], beam_ids, 0.983)
    V = float(list(xmd.noise_variance)[0])
    xmd.validate()

    # The pulse must use the frame's ACTUAL dt (make_fiducial rounds seq_per_frb_time_sample).
    frame_dt_ms = xmd.dt_ns_per_seq * xmd.seq_per_frb_time_sample / 1.0e6
    edges = np.linspace(flo, fhi, nfreq + 1)
    variances = np.full(nfreq, V)

    def _inject_and_check(sp, label):
        """Inject 'sp' into a fresh frame, dequantize, and run the checks.

        The checks are pulse-content + noise. 'expected' is clipped to [0, ntime)
        exactly like inject_pulses(), so this
        works whether or not the pulse straddles a frame edge."""
        frame, _alloc = _make_frame(xmd, len(beam_ids), nfreq, ntime)
        frame.randomize(normalize=True, gaussian=True, pulses=[sp], dt_sp=dt_sp)

        v = _unpack_int4(frame)
        assert not (v == -8).any(), f"[{label}] gaussian+pulse produced a -8 sentinel"

        deq = _dequantize(frame)
        expected = _expected_pulse(sp, nfreq, ntime, dt_sp)
        assert expected.any(), f"[{label}] expected pulse is all-zero (bad test setup)"

        # Matched-filter amplitude ~1 iff the (in-frame part of the) pulse landed at the right
        # (freq, time) with the right scale. Reversed frequency mapping or a wrong dt_sp -> ~0.
        # Loose bounds: int4 quantization and any saturation of bright samples pull it somewhat
        # below 1. Each placement keeps >= ceil(L/2) samples in-frame, so the estimate is robust.
        amp = float(np.sum(deq * expected) / np.sum(expected * expected))
        assert 0.3 < amp < 2.0, f"[{label}] matched-filter amplitude {amp:.3f} out of range (mapping/scale bug?)"

        # Off-pulse residual (= dequantized noise) variance should match the per-zone noise variance V.
        resid = deq - expected
        rvar = float(resid[expected == 0.0].var())
        assert abs(rvar / V - 1.0) < 0.15, f"[{label}] off-pulse residual variance {rvar:.4f} != V={V}"

        atomic_print(f"    {label}: it=[{sp.it_start},{sp.it_end}) vs frame [0,{ntime}), "
                     f"matched-filter amp={amp:.3f}, off-pulse var={rvar:.4f} (V={V:.3f}) -- ok")

    # Learn the pulse's grid span L (with dt_sp=0, frame-time == pulse-time) from a uat=0
    # reference. Since uat += K*dt shifts every freq_it0 -- hence it_start -- by exactly K
    # integer samples, we can then place it_start at any target by choosing uat = K*dt.
    sp0 = _single_pulse(edges, variances, frame_dt_ms, uat_sec=0.0)
    it_start0, L = int(sp0.it_start), int(sp0.it_end) - int(sp0.it_start)
    assert 2 <= L <= ntime, f"pulse span L={L} does not fit ntime={ntime}; adjust dm"

    # Three placements exercising inject_pulses()'s [0, ntime) clipping: straddling t < 0
    # (negative arrival -> early samples clipped), fully inside, and straddling t = ntime. Each
    # keeps >= ceil(L/2) samples in-frame (matched filter stays robust). SinglePulse's own
    # negative-time invariants are covered separately by test_pulse_invariants().
    lo, hi = L // 2, L - L // 2   # hi == ceil(L/2)
    targets = {
        "straddle t<0":     np.random.randint(-lo, 0),                        # it_start in [-lo, -1]
        "inside":           np.random.randint(0, ntime - L + 1),              # it_start in [0, ntime-L]
        "straddle t=ntime": np.random.randint(ntime - L + 1, ntime - hi + 1),  # it_end in (ntime, ntime+lo]
    }
    for label, s in targets.items():
        s = int(s)
        sp = _single_pulse(edges, variances, frame_dt_ms, uat_sec=(s - it_start0) * frame_dt_ms * 1.0e-3)
        assert int(sp.it_start) == s, f"[{label}] placement failed: it_start={sp.it_start} != {s}"
        _inject_and_check(sp, label)

    # ---- consistency / precondition checks must throw ----
    # Use a plain (fully-in-frame) pulse + a fresh frame; the checks throw before touching buffers.
    sp = _single_pulse(edges, variances, frame_dt_ms)
    frame, _alloc = _make_frame(xmd, len(beam_ids), nfreq, ntime)

    def _expect_throw(desc, fn):
        try:
            fn()
        except RuntimeError:
            return
        raise AssertionError(f"expected RuntimeError: {desc}")

    _expect_throw("gaussian=False with a pulse",  lambda: frame.randomize(True, False, pulses=[sp], dt_sp=0))
    _expect_throw("normalize=False with a pulse", lambda: frame.randomize(False, True, pulses=[sp], dt_sp=0))

    sp_bad_nf = _single_pulse(np.linspace(flo, fhi, nfreq // 2 + 1), np.full(nfreq // 2, V), frame_dt_ms)
    _expect_throw("nfreq mismatch", lambda: frame.randomize(True, True, pulses=[sp_bad_nf], dt_sp=0))

    sp_bad_dt = _single_pulse(edges, variances, frame_dt_ms * 1.5)
    _expect_throw("time_sample_ms mismatch", lambda: frame.randomize(True, True, pulses=[sp_bad_dt], dt_sp=0))

    # A bad pulse anywhere in the list throws before either buffer is modified.
    data0, so0 = np.asarray(frame.data).copy(), np.asarray(frame.scales_offsets).copy()
    _expect_throw("bad pulse in list", lambda: frame.randomize(True, True, pulses=[sp, sp_bad_dt], dt_sp=0))
    _expect_throw("None in list", lambda: frame.randomize(True, True, pulses=[sp, None], dt_sp=0))
    assert np.array_equal(np.asarray(frame.data), data0) and np.array_equal(np.asarray(frame.scales_offsets), so0)

    sp_bad_var = _single_pulse(edges, np.full(nfreq, V * 2.0), frame_dt_ms)
    _expect_throw("freq_variances mismatch", lambda: frame.randomize(True, True, pulses=[sp_bad_var], dt_sp=0))

    atomic_print("    consistency/precondition checks all threw -- ok")

    # ---- several pulses in one frame ----
    # Draw 0-3 pulses, each fully inside the frame (edge clipping is covered above), in a chunk
    # at a random offset dt_sp, and fit one amplitude per pulse. Overlapping pulses must be
    # SUMMED: if a later pulse's samples REPLACED an earlier one's, an amplitude would read well
    # below 1. Two kinds of overlap are drawn often:
    #   - With probability 1/3 the second pulse is an exact copy of the first. A replaced copy
    #     fits with amplitude ~0.5 each instead of ~1.
    #   - With probability 1/2, each later distinct pulse starts 8-11 samples from one already
    #     placed, on either side; otherwise its start is uniform. In each channel a pulse's
    #     window is ~20 samples wide, with its energy in a few samples near the middle. So at
    #     this separation 35-90% of each pulse's energy lies on samples the other pulse also
    #     covers, and replacing instead of adding would erase most of one of them. Closer than
    #     8 samples the two templates are nearly collinear and the joint fit is ill-conditioned,
    #     so distinct pulses never start closer; beyond ~12 they overlap only in faint tails.
    # The SNR range sets the band's margin: the fitted amplitude has rms error ~1/SNR
    # (~1/(2*SNR) for a copy), so SNR >= 12 puts both edges of the band (0.6, 1.4) about
    # 5 sigma from 1. SNR <= 20 keeps the int4 clamp at +/-7 from biasing a copied pair low by
    # more than ~7%.
    npulses = np.random.randint(0, 4)
    dt_m = ntime * np.random.randint(0, 3)
    pulses, starts = [], []
    for i in range(npulses):
        if (i == 1) and (np.random.uniform() < 1/3):
            pulses.append(pulses[0])
            continue
        # it_start, in frame coordinates: uniform over the starts that keep the pulse inside
        # the frame and >= 8 samples from every distinct pulse so far, and half the time also
        # within 11 samples of one of them (see above).
        cand = np.arange(ntime - L + 1)
        sep = np.abs(cand[:, None] - np.array(starts, dtype=int)[None, :])   # (ncand, nstarts)
        ok = np.all(sep >= 8, axis=1)
        if starts and (np.random.uniform() < 1/2):
            ok &= np.any(sep <= 11, axis=1)
        s = int(np.random.choice(cand[ok]))
        starts.append(s)
        uat = (s + dt_m - it_start0) * frame_dt_ms * 1.0e-3
        p = _single_pulse(edges, variances, frame_dt_ms, snr=np.random.uniform(12, 20), uat_sec=uat)
        assert int(p.it_start) == s + dt_m, f"multi-pulse: placement failed, it_start={p.it_start}"
        pulses.append(p)

    frame, _alloc = _make_frame(xmd, len(beam_ids), nfreq, ntime)
    frame.randomize(normalize=True, gaussian=True, pulses=pulses, dt_sp=dt_m)
    assert not (_unpack_int4(frame) == -8).any(), "multi-pulse: produced a -8 sentinel"
    deq = _dequantize(frame)

    templates = np.zeros((npulses, nfreq * ntime))   # one row per pulse (npulses may be 0)
    for i, p in enumerate(pulses):
        templates[i] = _expected_pulse(p, nfreq, ntime, dt_m).ravel()
    covered = templates.any(axis=0).reshape(nfreq, ntime)

    # One amplitude per pulse, fit jointly so that overlapping pulses don't bias each other.
    # For an exact copy, lstsq's minimum-norm solution splits the total equally, so both
    # copies read ~1 iff the two were summed.
    amps = np.linalg.lstsq(templates.T, deq.ravel(), rcond=None)[0] if npulses else np.zeros(0)
    assert np.all((amps > 0.6) & (amps < 1.4)), f"multi-pulse: fitted amplitudes {amps}"

    # Samples outside every pulse are plain noise.
    rvar = float(deq[~covered].var())
    assert abs(rvar / V - 1.0) < 0.15, f"multi-pulse: off-pulse variance {rvar:.4f} != V={V}"
    atomic_print(f"    multi-pulse: {npulses} pulses, dt_sp={dt_m}, amplitudes={np.round(amps, 2)} -- ok")


def test_pulse_invariants():
    """SinglePulse's sparse-representation invariants, stressed in the negative-time regime.

    Uses a pulse whose arrival extends to t < 0 (mixed-sign freq_it0) to check: the
    it_start/it_end bracketing invariant; that a pulse and its integer-sample-shifted copy are
    identical up to the shift (nothing is discarded at t < 0); shift_samples(); and
    add_to_timestream()'s (out, out_it0) span contract.
    """
    atomic_print("  test_pulse_invariants()...")

    nfreq = 64
    dt_ms = 1.0
    edges = np.linspace(400.0, 800.0, nfreq + 1)
    variances = np.full(nfreq, 1.0)

    # dm=1, uat=0: with intrinsic_width=2 ms, the pulse starts at t ~ (dispersion delay - 8 ms),
    # negative in the top (high-freq) channels and positive (by many samples) in the bottom
    # channels -- exercising both signs of freq_it0.
    common = dict(dm=1.0, sm=0.0, intrinsic_width=2.0e-3, spectral_index=0.0,
                  time_sample_ms=dt_ms, snr=20.0, freq_edges_MHz=edges, freq_variances=variances)

    sp_a = SinglePulse(undispersed_arrival_time_sec=0.0, **common)
    it0_a = np.asarray(sp_a.freq_it0)
    nt_a = np.asarray(sp_a.freq_nt)
    assert (nt_a > 0).all()   # no subband restriction -> every channel active
    assert (it0_a < 0).any() and (it0_a >= 0).any(), \
        f"test setup: expected mixed-sign freq_it0, got range [{it0_a.min()}, {it0_a.max()}]"

    # it_start/it_end bracket every channel: it_start <= freq_it0 <= freq_it0+freq_nt <= it_end.
    assert sp_a.it_start == int(it0_a.min())
    assert sp_a.it_end == int((it0_a + nt_a).max())
    assert (sp_a.it_start <= it0_a).all() and ((it0_a + nt_a) <= sp_a.it_end).all()

    # Pulse B: identical params but arrival shifted later by an integer K samples. Nothing is
    # discarded at t < 0, so B is exactly A shifted: same freq_nt/sparse_data, and freq_it0
    # (hence it_start/it_end) offset by exactly K.
    K = 100
    sp_b = SinglePulse(undispersed_arrival_time_sec=K * dt_ms * 1.0e-3, **common)
    assert np.array_equal(np.asarray(sp_b.freq_it0), it0_a + K), "freq_it0 not shifted by K"
    assert np.array_equal(np.asarray(sp_b.freq_nt), nt_a)
    assert sp_b.it_start == sp_a.it_start + K and sp_b.it_end == sp_a.it_end + K
    sd_a, sd_b = np.asarray(sp_a.sparse_data), np.asarray(sp_b.sparse_data)
    assert np.allclose(sd_a, sd_b, rtol=1.0e-5, atol=1.0e-6 * np.abs(sd_b).max()), \
        "sparse_data mismatch between shifted copies of the same pulse"

    # shift_samples(K) shifts an existing pulse in place: it must reproduce sp_a shifted by K
    # (freq_it0/it_start/it_end += K, uat += K*dt), with counts and sample VALUES untouched.
    sp_c = SinglePulse(undispersed_arrival_time_sec=0.0, **common)
    sp_c.shift_samples(K)
    assert np.array_equal(np.asarray(sp_c.freq_it0), it0_a + K), "shift_samples didn't shift freq_it0 by K"
    assert sp_c.it_start == sp_a.it_start + K and sp_c.it_end == sp_a.it_end + K
    assert np.array_equal(np.asarray(sp_c.freq_nt), nt_a)                             # counts unchanged
    assert np.array_equal(np.asarray(sp_c.sparse_data), np.asarray(sp_a.sparse_data))  # values unchanged
    assert abs(sp_c.undispersed_arrival_time_sec - K * dt_ms * 1.0e-3) < 1.0e-12

    # add_to_timestream(out, out_it0): render A over an 'out' spanning [it_start, it_end), and B
    # over the same-size window shifted by K. The two dense renders must be identical (same pulse).
    nt = sp_a.it_end - sp_a.it_start
    dense_a = np.zeros((nfreq, nt), np.float32); sp_a.add_to_timestream(dense_a, sp_a.it_start)
    dense_b = np.zeros((nfreq, nt), np.float32); sp_b.add_to_timestream(dense_b, sp_b.it_start)
    assert (dense_a != 0).any()
    assert np.allclose(dense_a, dense_b, rtol=1.0e-5, atol=1.0e-6 * np.abs(dense_a).max())

    # A wider 'out' with a different out_it0 (still covering the range) places the pulse at
    # column (freq_it0 - out_it0) and scales by 'weight'; the uncovered columns stay zero.
    wide = np.zeros((nfreq, nt + 30), np.float32)
    sp_a.add_to_timestream(wide, sp_a.it_start - 10, weight=2.0)
    tol = 1.0e-6 * np.abs(dense_a).max() * 2
    assert np.allclose(wide[:, 10:10+nt], 2.0 * dense_a, rtol=1.0e-5, atol=tol)
    assert np.allclose(wide[:, :10], 0.0) and np.allclose(wide[:, 10+nt:], 0.0)

    # add_to_timestream() raises unless 'out' covers the full pulse range [it_start, it_end).
    def _expect_throw(desc, fn):
        try:
            fn()
        except RuntimeError:
            return
        raise AssertionError(f"expected RuntimeError: {desc}")
    _expect_throw("out starts too late",
                  lambda: sp_a.add_to_timestream(np.zeros((nfreq, nt), np.float32), sp_a.it_start + 1))
    _expect_throw("out ends too early",
                  lambda: sp_a.add_to_timestream(np.zeros((nfreq, nt - 1), np.float32), sp_a.it_start))

    atomic_print(f"    it=[{sp_a.it_start},{sp_a.it_end}): shift-equivalence + "
                 f"add_to_timestream span contract -- ok")
