"""Randomized test of PythonGrouper, run by 'test --pyg'.

The class is in pirate_frb/kernels/PythonGrouper.py and include/pirate/PythonGrouper.hpp.

Each iteration draws a small random plan (a few beams, in one or more batches), X-engine metadata
with the plan's sample time, an initial chunk, and a recording PythonGrouper subclass with
flush_nchunks in 0..2 (assigned in its constructor, sometimes twice). It feeds a few chunks of random data with process_batch(), then flush(),
on a random stream (an explicit one, a current one, or the default one), and reads each call's
list with get_events() right away. It checks:

  - the hook's calls: in seq_id order, each batch's metadata and arrays equal to the input, and
    the current cupy stream and device inside the hook equal to the caller's;
  - one list per call (flush calls included), with the call's coverage and coarse_snr_max, and
    events equal to FrbEventList.from_dedisperser_output() on the cells that the hook picked (so
    create_events() is checked too, with its inputs as cupy arrays, numpy arrays or a mix); then
    None at the end of the stream;
  - that flush_nchunks can't be assigned a negative value, or after the first call;
  - that process_batch() raises after flush();
  - the chunk lines that GpuGrouperBase prints with print_chunks (set before or after allocate(),
    in about two thirds of the fault-free iterations), against grouper_utils.py's
    expected_chunk_line(), with or without the event lines of print_events (against
    expected_event_lines()), and that nothing is printed without print_chunks; and that neither can
    be set after the first call;
  - steady_state_mask() and full_steady_ichunk, against the plan's compute_steady_state_it0().

In about half of the iterations (and always in the first), a fault at a random call: the hook
returns a bad value (no tuple, no FrbEventList, a list with coverage, a coarse_snr_max of the
wrong length), raises a test exception or KeyboardInterrupt, delivers a list for the wrong call
(bypassing the hook's checks, which GpuGrouperBase::_put_events() then catches), or returns a
coarse_snr_max for some of a chunk's batches but not for others (which _put_events() catches too). The error
comes out of that process_batch() or flush() with its own type, and the grouper is stopped: every
later call raises RuntimeError with the error's text.

In about a third of the iterations (with or without a fault), the grouper sends its lists to an
FrbSifterClient, connected to a recording sifter (tests/utils.SifterServer), instead of to
get_events(). Then the sifter must receive one message per chunk whose lists were all handed off
(so every chunk, without a fault), merged from the expected lists; and the client's close() must
print nothing but the warning about an abandoned partial chunk. In particular, a fault in the
grouper doesn't stop the client: close() delivers what was queued, and doesn't report the fault
again as a sifter-client error.
"""


import numpy as np
import cupy as cp

from ..utils import atomic_print
from .. import DedispersionConfig, DedispersionPlan, FrbEventList, FrbSnrMap
from ..core import BumpAllocator
from ..kernels import PythonGrouper
from ..rpc import FrbSifterClient
from .grouper_utils import expected_chunk_line, expected_event_lines, make_xmd, random_timing, random_token_arrays
from .utils import CaptureFd, SifterServer, check_message_events, expect_raises


# Fault kinds, and the exception (type, message fragment) that each must raise.
_FAULTS = {
    'not_tuple':     (TypeError, 'must return a tuple'),
    'ret_none':      (TypeError, 'must return a tuple'),
    'not_list':      (TypeError, 'must be an FrbEventList'),
    'coverage':      (ValueError, 'must have no coverage'),
    'snr_len':       (ValueError, 'coarse_snr_max must be'),
    'raise':         (None, 'planted test error'),          # None: _PlantedError
    'kbint':         (KeyboardInterrupt, 'planted test error'),
    'order':         (RuntimeError, 'exactly one list per call'),
    'mixed_csm':     (RuntimeError, "for all of a chunk's lists, or for none"),
}


class _PlantedError(Exception):
    pass


def test_python_grouper(iteration):
    rng = np.random.default_rng(np.random.randint(1 << 31))
    t = _Case(rng, force_order_fault=(iteration == 0))
    t.run()

    atomic_print(f'test_python_grouper({iteration}): dtype={np.dtype(t.plan.config.dtype).name}, ntrees={t.plan.ntrees},'
                 f' beams={t.plan.beams_per_gpu} ({t.plan.beams_per_batch} per batch), chunks={t.nchunks},'
                 f' flush_nchunks={t.flush_nchunks} ({t.flush_mode}), calls={t.ncalls}, stream={t.stream_mode},'
                 f' print_chunks={t.print_mode}, print_events={t.print_events},'
                 f' csm={t.csm_mode}, create_events from {t.events_mode},'
                 f' events={t.nevents}, sifter={t.sifter_desc}, fault={t.fault or "none"}')


class _RecordingGrouper(PythonGrouper):
    """A PythonGrouper that records each hook call, and makes one event per beam.

    It picks one cell per beam (see _pick_cells()), and returns its events, with a coarse_snr_max in
    the form 'csm_mode' says. At call 'fault_call', it misbehaves as 'fault' says. 'flush_mode' says
    whether flush_nchunks is assigned once, or first another value and then it, and 'events_mode'
    whether create_events() gets cupy arrays, numpy arrays, or a mix."""

    def __init__(self, plan, cuda_device_id, initial_chunk, xmd, sifter_client, flush_nchunks, flush_mode, csm_mode,
                 events_mode, fault, fault_call):
        super().__init__(plan, cuda_device_id, initial_chunk, xmd, sifter_client)
        assert self.flush_nchunks == 0
        if flush_mode == 'reassign':
            self.flush_nchunks = flush_nchunks + 1
        self.flush_nchunks = flush_nchunks
        self.csm_mode = csm_mode
        self.events_mode = events_mode
        self.fault = fault
        self.fault_call = fault_call
        self.calls = []

    def _run_hook(self, batch, stream_ptr):
        ret = PythonGrouper._run_hook(self, batch, stream_ptr)
        if (self.fault == 'order') and (len(self.calls) - 1 == self.fault_call):
            # A list for the next chunk: GpuGrouperBase::_put_events() must refuse it.
            ret.set_coverage(ret.ichunk + 1, ret.ibeam_start, ret.ibeam_end, None)
        return ret

    def _process_batch(self, batch):
        k = len(self.calls)
        self.calls.append(dict(ichunk_zero_based=batch.ichunk_zero_based, ichunk_fpga_based=batch.ichunk_fpga_based,
                               ibeam=batch.ibeam, stream=cp.cuda.get_current_stream().ptr,
                               device=cp.cuda.runtime.getDevice(),
                               coarse_snr=[cp.asnumpy(a) for a in batch.coarse_snr],
                               argmax_token=[cp.asnumpy(a) for a in batch.argmax_token]))

        fault = self.fault if (k == self.fault_call) else None
        if fault in ('raise', 'kbint'):
            exc = _PlantedError if (fault == 'raise') else KeyboardInterrupt
            raise exc(f'planted test error at call {k}')

        cells = _pick_cells(batch.coarse_snr, batch.argmax_token, batch.ichunk_zero_based, batch.ibeam, self.ntrees, cp)
        if self.events_mode != 'cupy':
            # 'mixed': every other array on the host.
            cells = tuple((cp.asnumpy(c) if ((self.events_mode == 'numpy') or (i % 2)) else c) for (i, c) in enumerate(cells))
        events = self.create_events(batch.ichunk_zero_based, *cells)

        bpb = self.beams_per_batch
        m = cp.stack([a.reshape(bpb, -1).max(axis=1).astype(cp.float32) for a in batch.coarse_snr]).max(axis=0)
        csm = {'none': None, 'numpy': cp.asnumpy(m), 'cupy32': m, 'cupy64': m.astype(cp.float64)}[self.csm_mode]

        if fault == 'not_tuple':
            return events
        if fault == 'ret_none':
            return None
        if fault == 'not_list':
            return (None, csm)
        if fault == 'coverage':
            events.set_coverage(batch.ichunk_fpga_based, batch.ibeam, batch.ibeam + bpb, None)
        if fault == 'snr_len':
            csm = np.zeros(bpb + 1, dtype=np.float32)
        if fault == 'mixed_csm':
            # Not the chunk's first batch (see _Case): the opposite of the chunk's other batches.
            csm = np.zeros(bpb, dtype=np.float32) if (csm is None) else None
        return (events, csm)


def _expect_assignment_refused(g, value, words, attr='flush_nchunks'):
    try:
        setattr(g, attr, value)
    except RuntimeError as e:
        assert words in str(e), (words, str(e))
    else:
        raise AssertionError(f'assigning {attr}={value} should have raised')


def _pick_cells(coarse_snr, argmax_token, ichunk, ibeam0, ntrees, xp):
    """The cells that _RecordingGrouper makes events of, with numpy or cupy ('xp').

    For each beam ib of the batch, in tree (ichunk + ib) % ntrees, the cell with the largest S/N
    (first in C order) among those with a nonzero argmax token, if there is one. Returns 1-d arrays
    (itree, ibeam, idm, itime, snr, argmax_token), as PythonGrouper.create_events() takes them."""

    cols = ([], [], [], [], [], [])
    for b in range(coarse_snr[0].shape[0]):
        itree = (ichunk + ibeam0 + b) % ntrees
        (ndm, nt) = coarse_snr[itree].shape[1:]
        tok = argmax_token[itree][b].reshape(-1)
        x = xp.where(tok != 0, coarse_snr[itree][b].reshape(-1).astype(xp.float32), -xp.inf)
        i = int(x.argmax())
        if not np.isfinite(float(x[i])):
            continue
        for (c, v) in zip(cols, (itree, ibeam0 + b, i // nt, i % nt, x[i], tok[i])):
            c.append(v)

    dtypes = (xp.int64, xp.int64, xp.int64, xp.int64, xp.float32, xp.uint32)
    return tuple(xp.asarray([(float(v) if (dt == xp.float32) else int(v)) for v in c], dtype=dt) for (c, dt) in zip(cols, dtypes))


class _Case:
    def __init__(self, rng, force_order_fault):
        self.rng = rng

        # A small plan: a few beams, a bounded data size.
        while True:
            config = DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=2, max_beams_per_gpu=6)
            plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
            if sum(t.ndm_out * t.nt_out for t in plan.trees) * config.beams_per_batch <= 30000:
                break

        # X-engine metadata, and the config's sample time to match it.
        timing = random_timing(rng, config)
        self.plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
        beam_ids = sorted(int(b) for b in rng.choice(1 << 16, size=config.beams_per_gpu, replace=False))
        self.xmd = make_xmd(config, beam_ids)
        self.xmd.beamset = int(rng.integers(0, 1000))     # in the chunk lines of a multi-beam grouper
        for (k, v) in timing.items():
            setattr(self.xmd, k, v)

        self.initial_chunk = int(rng.integers(0, 4)) if (rng.uniform() < 0.3) else int(rng.integers(0, 10**6))
        self.nchunks = int(rng.integers(1, 5))
        self.flush_nchunks = int(rng.integers(0, 3))
        self.nbatches = self.plan.beams_per_gpu // self.plan.beams_per_batch
        self.ncalls = (self.nchunks + self.flush_nchunks) * self.nbatches
        self.stream_mode = str(rng.choice(['explicit', 'current', 'default']))
        self.csm_mode = str(rng.choice(['none', 'numpy', 'cupy32', 'cupy64']))
        self.flush_mode = str(rng.choice(['assign', 'reassign']))
        self.events_mode = str(rng.choice(['cupy', 'numpy', 'mixed']))
        self.nevents = 0

        self.fault = None
        self.fault_call = -1
        if force_order_fault or (rng.uniform() < 0.5):
            self.fault = 'order' if force_order_fault else str(rng.choice(list(_FAULTS)))
            self.fault_call = int(rng.integers(0, self.ncalls))
            if self.fault == 'mixed_csm':
                # Needs a batch after a chunk's first one: with one batch per chunk, a planted
                # exception instead.
                if self.nbatches == 1:
                    self.fault = 'raise'
                elif self.fault_call % self.nbatches == 0:
                    self.fault_call += int(rng.integers(1, self.nbatches))

        # Chunk lines: print_chunks set before or after allocate(), or not at all. (Not with a
        # fault, which ends the stream mid-chunk.)
        self.print_mode = 'off' if (self.fault is not None) else str(rng.choice(['off', 'before_allocate', 'after_allocate']))
        self.print_events = bool(rng.integers(2))      # no effect if print_chunks is off
        self.got = []     # the lists that get_events() returned (or, with a sifter, the expected ones), in call order

        # The lists go to a sifter client instead of get_events().
        self.sifter_mode = bool(rng.uniform() < 0.3)
        self.sifter_desc = 'none'

    def run(self):
        if not self.sifter_mode:
            self._run(None)
            return

        with SifterServer() as server:
            client = FrbSifterClient(server.addr)
            client.send_configuration(self.xmd, self.plan.config.time_samples_per_chunk)
            nhanded = self._run(client)

            # A fault in the grouper doesn't stop the client: wait_until_sent() (which rethrows
            # the client's error, if it has stopped) returns once every complete chunk is sent.
            client.wait_until_sent()

            # close() delivers the queued messages. It prints nothing, except (after a fault
            # mid-chunk) a warning that the partial chunk is abandoned: not the fault itself, which
            # isn't the client's error.
            with CaptureFd(2) as cap:
                client.close()
            del client
            for line in cap.text.splitlines():
                assert 'abandoning chunk' in line, f'FrbSifterClient.close() printed: {cap.text!r}'

            # One message per chunk whose lists were all handed off, merged from the expected lists.
            nb = self.nbatches
            msgs = server.servicer.get_messages()
            assert len(msgs) == nhanded // nb, (len(msgs), nhanded, nb)
            fpc = self.plan.config.time_samples_per_chunk * self.xmd.seq_per_frb_time_sample
            for (c, msg) in enumerate(msgs):
                lists = self.got[c*nb:(c+1)*nb]
                assert msg.chunk_fpga_start == (c + self.initial_chunk) * fpc, (c, msg.chunk_fpga_start)
                check_message_events(msg, FrbEventList.concatenate([ev.without_coverage() for ev in lists]))
                if self.csm_mode == 'none':
                    assert len(msg.coarsegrain_snr) == 0
                else:
                    assert np.array_equal(np.array(msg.coarsegrain_snr), np.concatenate([ev.coarse_snr_max for ev in lists]))
            self.sifter_desc = f'{len(msgs)} messages'

    def _run(self, client):
        """Runs the case, and returns the number of lists that were handed off.

        The lists go to get_events(), or to the sifter client 'client' if not None."""

        plan = self.plan
        dev = cp.cuda.runtime.getDevice()
        g = _RecordingGrouper(plan, dev, self.initial_chunk, self.xmd, client, self.flush_nchunks, self.flush_mode,
                              self.csm_mode, self.events_mode, self.fault, self.fault_call)
        if self.rng.uniform() < 0.2:
            _expect_assignment_refused(g, -1, 'flush_nchunks')

        assert (g.flush_nchunks, g.zeroed_scratch_nelts, g.nbatches) == (self.flush_nchunks, 0, self.nbatches)
        assert g.print_chunks is False
        assert g.print_events is False
        g.print_events = self.print_events
        if self.print_mode == 'before_allocate':
            g.print_chunks = True
        if self.rng.uniform() < 0.5:
            g.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost', -1))   # optional, allocates nothing
        if self.print_mode == 'after_allocate':
            g.print_chunks = True

        stream = cp.cuda.Stream(non_blocking=True) if (self.stream_mode != 'default') else cp.cuda.Stream.null
        zeroed_scratch = cp.zeros(0, dtype=cp.uint64)
        bpb = plan.beams_per_batch
        dtype = np.dtype(plan.config.dtype)

        # The calls: (is_flush, ichunk, ibatch, host coarse_snr, host argmax_token).
        calls = []
        for ichunk in range(self.nchunks):
            for ibatch in range(self.nbatches):
                snr = [self.rng.normal(0, 3, size=(bpb, t.ndm_out, t.nt_out)).astype(dtype) for t in plan.trees]
                tok = random_token_arrays(self.rng, plan, bpb)
                calls.append((False, ichunk, ibatch, snr, tok))
        for ichunk in range(self.nchunks, self.nchunks + self.flush_nchunks):
            for ibatch in range(self.nbatches):
                snr = [np.zeros((bpb, t.ndm_out, t.nt_out), dtype=dtype) for t in plan.trees]
                tok = [np.zeros((bpb, t.ndm_out, t.nt_out), dtype=np.uint32) for t in plan.trees]
                calls.append((True, ichunk, ibatch, snr, tok))

        # Runs one call on the chosen stream. With 'current', the stream is made current and
        # stream=None is passed.
        def call(f, *args):
            if self.stream_mode == 'current':
                with stream:
                    return f(*args)
            return f(*args, (stream if (self.stream_mode == 'explicit') else None))

        # Everything that the stream prints (the chunk lines, if print_chunks) is captured.
        with CaptureFd(1) as cap:
            error = None
            k = 0
            try:
                for (is_flush, ichunk, ibatch, snr, tok) in calls:
                    if is_flush:
                        break
                    batch = FrbSnrMap.from_arrays([cp.asarray(a) for a in snr], [cp.asarray(a) for a in tok],
                                                  ichunk, ichunk + self.initial_chunk, ibatch * bpb)
                    # cp.asarray() only queues its copies, on cupy's default stream, and 'stream'
                    # doesn't wait for that stream.
                    cp.cuda.get_current_stream().synchronize()
                    call(g.process_batch, batch, zeroed_scratch)
                    if client is None:
                        self._check_list(g.get_events(), k, calls[k])
                    k += 1

                # flush() ends the stream, even with flush_nchunks == 0 (no calls). It zeroes the
                # scratch batch first, so the scratch batch starts with garbage.
                shapes = [(bpb, t.ndm_out, t.nt_out) for t in plan.trees]
                scratch = FrbSnrMap.from_arrays([cp.full(s, 7, dtype=dtype) for s in shapes],
                                                [cp.full(s, 7, dtype=cp.uint32) for s in shapes], 0, self.initial_chunk, 0)
                cp.cuda.get_current_stream().synchronize()     # as above
                call(g.flush, scratch, zeroed_scratch)
                if client is None:
                    for k in range(k, len(calls)):
                        self._check_list(g.get_events(), k, calls[k])
                    assert g.get_events() is None, 'get_events() should return None at the end of the stream'
                k = len(calls)
            except BaseException as e:
                if self.fault is None:
                    raise
                error = e

        # The lists handed off: every call's, or those of the calls before the fault (the faulty
        # call delivers none). With a sifter, they are the expected ones (checked by run()).
        nhanded = len(calls) if (self.fault is None) else self.fault_call
        if client is not None:
            self.got = [self._expected_list(k, calls[k]) for k in range(nhanded)]
            self.nevents = sum(ev.size for ev in self.got)

        self._check_hook_calls(g, calls, stream, dev)
        self._check_steady_state(g)
        self._check_chunk_lines(cap.text)

        # A batch of zeros, for calls that must raise.
        def zero_batch(ichunk):
            shapes = [(bpb, t.ndm_out, t.nt_out) for t in plan.trees]
            return FrbSnrMap.from_arrays([cp.zeros(s, dtype=dtype) for s in shapes], [cp.zeros(s, dtype=cp.uint32) for s in shapes],
                                         ichunk, ichunk + self.initial_chunk, 0)

        if self.fault is None:
            assert error is None
            # After the first call (here, after the whole stream), flush_nchunks and print_chunks are fixed.
            _expect_assignment_refused(g, self.flush_nchunks, 'before the first')
            _expect_assignment_refused(g, self.print_mode == 'off', 'before the first', attr='print_chunks')
            _expect_assignment_refused(g, not self.print_events, 'before the first', attr='print_events')
            # After flush(), process_batch() raises, even for the next chunk. This must come last, since it stops the grouper.
            expect_raises(RuntimeError, call, g.process_batch, zero_batch(self.nchunks + self.flush_nchunks), zeroed_scratch,
                          words='process_batch() called after flush()')
            return nhanded

        # The fault: the right exception, from the faulty call.
        (etype, msg) = _FAULTS[self.fault]
        etype = etype or _PlantedError
        assert error is not None, f'fault {self.fault!r} at call {self.fault_call} raised nothing'
        if (type(error) is not etype) or (msg not in str(error)):
            raise AssertionError(f'fault {self.fault!r} at call {self.fault_call}: expected {etype.__name__}'
                                 f' ({msg!r}), got {type(error).__name__}: {error}') from error
        # A fault in a flush call comes out of flush(), which makes all of the flush calls.
        nreal = self.nchunks * self.nbatches
        assert k == min(self.fault_call, nreal), (k, self.fault_call, nreal)

        # The grouper is stopped: every later call raises RuntimeError with the error's text.
        # (With a sifter client, get_events() is refused for that reason instead.)
        first = str(error).splitlines()[0]
        later = [lambda: g.get_events()] if (client is None) else []
        later += [lambda: call(g.process_batch, zero_batch(0), zeroed_scratch)]
        for f in later:
            try:
                f()
            except RuntimeError as e:
                assert first in str(e), (first, str(e))
            else:
                raise AssertionError(f'fault {self.fault!r}: a later call should have raised')
        return nhanded

    def _check_list(self, ev, k, c):
        assert ev is not None, f'call {k}: get_events() returned None'
        want = self._expected_list(k, c)
        if ev != want:
            (is_flush, ichunk, ibatch) = c[:3]
            raise AssertionError(f'test_python_grouper: call {k} (chunk {ichunk}, batch {ibatch}{", flush" if is_flush else ""}):'
                                 f' the list differs from the expected one\n  got:\n{ev}\n  expected:\n{want}')
        self.nevents += ev.size
        self.got.append(ev)

    def _expected_list(self, k, c):
        """The list that call k (with inputs 'c') must deliver."""
        (is_flush, ichunk, ibatch, snr, tok) = c
        bpb = self.plan.beams_per_batch
        cells = _pick_cells(snr, tok, ichunk, ibatch * bpb, self.plan.ntrees, np)
        (itree, ibeam, idm, itime, s, token) = cells
        it = ichunk * np.array([t.nt_out for t in self.plan.trees], dtype=np.int64)[itree] + itime
        want = FrbEventList.from_dedisperser_output(self.plan, self.xmd, self.initial_chunk, itree, ibeam, idm, it,
                                                    token, s.astype(np.float64))
        csm = None
        if self.csm_mode != 'none':
            csm = np.stack([a.reshape(bpb, -1).max(axis=1).astype(np.float32) for a in snr]).max(axis=0).astype(np.float64)
        want.set_coverage(ichunk + self.initial_chunk, ibatch * bpb, (ibatch + 1) * bpb, csm)
        return want

    def _check_chunk_lines(self, text):
        # With print_chunks, one line per chunk (data and flush), from the chunk's lists, each
        # followed by its events' lines with print_events; without print_chunks, no output at all.
        lines = text.splitlines()
        if self.print_mode == 'off':
            assert lines == [], lines
            return

        nb = self.nbatches
        multi = (self.plan.beams_per_gpu > 1)
        label = f'beamset {self.xmd.beamset}' if multi else f'beam {self.xmd.beam_ids[0]}'
        want = []
        for c in range(self.nchunks + self.flush_nchunks):
            lists = self.got[c*nb:(c+1)*nb]
            want.append(expected_chunk_line(label, c + self.initial_chunk, lists, multi, c >= self.nchunks))
            if self.print_events:
                want += expected_event_lines(lists, self.xmd, multi)
        assert lines == want, f'chunk lines:\n  got:\n' + '\n'.join(lines) + '\n  expected:\n' + '\n'.join(want)

    def _check_hook_calls(self, g, calls, stream, dev):
        # Every call up to the fault (inclusive) reached the hook, in order, with its input.
        nhook = len(calls) if (self.fault is None) else (self.fault_call + 1)
        assert len(g.calls) == nhook, (len(g.calls), nhook)
        bpb = self.plan.beams_per_batch
        for (k, (r, c)) in enumerate(zip(g.calls, calls)):
            (is_flush, ichunk, ibatch, snr, tok) = c
            assert (r['ichunk_zero_based'], r['ichunk_fpga_based'], r['ibeam']) == (ichunk, ichunk + self.initial_chunk, ibatch * bpb), (k, r)
            assert r['stream'] == stream.ptr, (k, r['stream'], stream.ptr)
            assert r['device'] == dev, (k, r['device'], dev)
            for (a, b) in zip(r['coarse_snr'], snr):
                assert np.array_equal(a, b), f'call {k}: coarse_snr differs from the input'
            for (a, b) in zip(r['argmax_token'], tok):
                assert np.array_equal(a, b), f'call {k}: argmax_token differs from the input'

    def _check_steady_state(self, g):
        it0 = [np.asarray(self.plan.compute_steady_state_it0(i)) for i in range(self.plan.ntrees)]
        nt_out = [t.nt_out for t in self.plan.trees]
        full = g.full_steady_ichunk

        # From chunk full_steady_ichunk on, every element is steady; in the chunk before, not all are.
        for ichunk in (full - 1, full, full + int(self.rng.integers(0, 3))):
            if ichunk < 0:
                continue
            allsteady = True
            for itree in range(self.plan.ntrees):
                mask = g.steady_state_mask(itree, ichunk).get()
                want = (ichunk * nt_out[itree] + np.arange(nt_out[itree])[None, :]) >= it0[itree][:, None]
                assert np.array_equal(mask, want), (itree, ichunk)
                allsteady = allsteady and bool(mask.all())
            assert allsteady == (ichunk >= full), (ichunk, full, allsteady)
