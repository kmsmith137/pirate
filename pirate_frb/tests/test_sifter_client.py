"""
Tests of FrbEventList and FrbSifterClient (run via 'test --sifter').

Each FrbSifterClient test runs an in-process python gRPC server (tests/utils.py: SifterServer,
whose RecordingSifter is a stand-in for the sifter) on a free loopback port, and checks the
messages it receives. Each case uses a
fresh client. This relies on FrbSifterClient's blocking methods releasing the GIL: the server's
handlers need it to reply while the test thread waits.
"""

import os
import random
import socket
import tempfile
import time

import numpy as np

from ..pirate_pybind11 import FrbEventList, XEngineMetadata
from ..rpc import FrbSifterClient
from ..rpc.grpc import frb_sifter_pb2
from ..utils import atomic_print
from .utils import SIFTER_EVENT_FIELDS, CaptureFd, SifterServer, check_message_events, expect_raises, random_events


def _random_xmd(nbeams):
    """Random X-engine metadata: distinct beam ids, beam set id, and FPGA counts per sample."""
    beam_ids = random.sample(range(10**6), nbeams)
    xmd = XEngineMetadata.make_fiducial([16], [4], [400.0, 800.0], beam_ids, 1.0)
    xmd.beamset = random.randint(0, 1000)
    xmd.seq_per_frb_time_sample = random.randint(1, 400)
    return xmd


def _copy(ev):
    """A deep copy of an FrbEventList (without its coverage)."""
    return FrbEventList.concatenate([ev.without_coverage()])


def _deep_copy(ev):
    """A deep copy of an FrbEventList, including its coverage."""
    ret = _copy(ev)
    if ev.has_coverage():
        ret.set_coverage(ev.ichunk, ev.ibeam_start, ev.ibeam_end, ev.coarse_snr_max.copy())
    return ret


def _with_coverage(ev, ichunk, ibeam_start, ibeam_end, coarse_snr_max=None):
    """A shallow copy of 'ev', with the given coverage."""
    ret = ev.without_coverage()
    ret.set_coverage(ichunk, ibeam_start, ibeam_end, coarse_snr_max)
    return ret





def _random_partition(nbeams):
    """A random partition of [0, nbeams) into ranges [start, end), in random order."""
    ncuts = random.randint(0, nbeams - 1)
    cuts = sorted(random.sample(range(1, nbeams), ncuts))
    edges = [0] + cuts + [nbeams]
    ranges = list(zip(edges[:-1], edges[1:]))
    random.shuffle(ranges)
    return ranges


####################################################################################################


def _test_event_list_basics():
    """FrbEventList: fill in place, check(), append(), concatenate(), and empty lists."""

    sizes = [random.choice([0, random.randint(1, 10)]) for _ in range(random.randint(1, 4))]
    lists = [random_events([7, 8, 9], n) for n in sizes]
    for ev, n in zip(lists, sizes):
        assert ev.size == len(ev) == n

    cat = FrbEventList.concatenate(lists)
    cat.check()
    assert cat.size == sum(sizes)
    for attr, _ in SIFTER_EVENT_FIELDS:
        expected = np.concatenate([getattr(ev, attr) for ev in lists])
        assert np.array_equal(getattr(cat, attr), expected), attr

    # append() gives the same result, and (the documented footgun) a view taken before append()
    # still shows the old events.
    acc = FrbEventList()
    for ev in lists:
        view = acc.snrs
        acc.append(ev)
        assert view.size == acc.size - ev.size
    assert acc == cat

    empty = FrbEventList.concatenate([])
    empty.check()
    assert empty.size == 0

    # check() fails after a member is replaced with the wrong length.
    ev = random_events([7], random.randint(0, 5))
    attr = random.choice(SIFTER_EVENT_FIELDS)[0]
    dtype = getattr(ev, attr).dtype
    wrong_size = (ev.size + random.choice([-1, 1])) if (ev.size > 0) else 1
    setattr(ev, attr, np.zeros(wrong_size, dtype=dtype))
    expect_raises(Exception, ev.check, words="assertion")


def _draw_coverage():
    """Random values of the four coverage members, about half of them valid.

    Returned as (ichunk, ibeam_start, ibeam_end, coarse_snr_max or None, valid), where 'valid' says
    whether FrbEventList.check() accepts them. The invalid ones are partial coverage (some of the
    three integers -1), ibeam_start < 0, ibeam_start >= ibeam_end, a coarse_snr_max of the wrong
    length, and a coarse_snr_max without coverage."""

    ichunk = random.randint(0, 10**9)
    b0 = random.randint(0, 10)
    b1 = b0 + random.randint(1, 10)
    # None and a zero-length array both mean "no coarse_snr_max".
    cg = random.choice([None, np.zeros(0), np.random.uniform(0, 50, size=b1-b0)])

    kind = random.choice(['valid', 'valid', 'valid', 'none', 'partial', 'negative_start',
                          'start_ge_end', 'cg_length', 'cg_without_coverage'])

    if kind == 'none':
        ichunk = b0 = b1 = -1
        cg = random.choice([None, np.zeros(0)])
    elif kind == 'partial':
        unset = random.sample([0, 1, 2], random.randint(1, 2))   # some but not all of the three
        vals = [ichunk, b0, b1]
        for i in unset:
            vals[i] = -1
        ichunk, b0, b1 = vals
        cg = None
    elif kind == 'negative_start':
        b0 = -random.randint(1, 3)
        cg = None
    elif kind == 'start_ge_end':
        b1 = b0 - random.randint(0, b0)
        cg = None
    elif kind == 'cg_length':
        n = b1 - b0
        cg = np.zeros(n + (random.choice([-1, 1]) if (n > 1) else 1))
    elif kind == 'cg_without_coverage':
        ichunk = b0 = b1 = -1
        cg = np.zeros(random.randint(1, 5))

    return ichunk, b0, b1, cg, kind in ('valid', 'none')


def _test_coverage():
    """Tests the coverage of an FrbEventList.

    Covers set_coverage() and attribute assignment, check(), merging lists with coverage, and
    without_coverage()."""

    ev = random_events([7, 8, 9], random.randint(0, 5))
    assert not ev.has_coverage()
    assert (ev.ichunk, ev.ibeam_start, ev.ibeam_end, ev.coarse_snr_max.size) == (-1, -1, -1, 0)

    for _ in range(random.randint(5, 15)):
        ichunk, b0, b1, cg, valid = _draw_coverage()
        cg_size = 0 if (cg is None) else cg.size

        # Through set_coverage(), which also requires ichunk >= 0. A throw leaves the list unchanged.
        ev = random_events([7], random.randint(0, 3))
        if valid and (ichunk >= 0):
            ev.set_coverage(ichunk, b0, b1, cg)
            ev.check()
            assert ev.has_coverage()
            assert (ev.ichunk, ev.ibeam_start, ev.ibeam_end) == (ichunk, b0, b1)
            assert np.array_equal(ev.coarse_snr_max, cg if (cg_size > 0) else np.zeros(0))
            repr(ev)
        else:
            expect_raises(Exception, lambda: ev.set_coverage(ichunk, b0, b1, cg), words="set_coverage" if (ichunk < 0) else "invalid coverage")
            assert (ev.ichunk, ev.ibeam_start, ev.ibeam_end, ev.coarse_snr_max.size) == (-1, -1, -1, 0)
            ev.check()

        # By assigning the members one at a time, in random order, which bypasses
        # set_coverage(), so that only check() can catch invalid coverage.
        ev = random_events([7], random.randint(0, 3))
        assignments = [('ichunk', ichunk), ('ibeam_start', b0), ('ibeam_end', b1)]
        if cg is not None:
            assignments.append(('coarse_snr_max', cg))
        random.shuffle(assignments)
        for name, value in assignments:
            setattr(ev, name, value)
        if valid:
            ev.check()
            assert ev.has_coverage() == (ichunk >= 0)
        else:
            expect_raises(Exception, ev.check, words="invalid coverage")

    # append() and concatenate() raise when any input has coverage.
    lists = [random_events([7, 8], random.randint(0, 3)) for _ in range(random.randint(1, 4))]
    lists[random.randrange(len(lists))].set_coverage(random.randint(0, 100), 0, 2)
    expect_raises(Exception, lambda: FrbEventList.concatenate(lists), words="has coverage")

    # With drop_coverage=True, concatenate() ignores the coverage, and leaves the inputs unchanged.
    inputs = [_deep_copy(ev) for ev in lists]
    cat = FrbEventList.concatenate(lists, drop_coverage=True)
    assert cat == FrbEventList.concatenate([ev.without_coverage() for ev in lists])
    assert all(a == b for (a, b) in zip(lists, inputs))

    x = random_events([7], random.randint(0, 3))
    y = random_events([7], random.randint(0, 3))
    random.choice([x, y]).set_coverage(random.randint(0, 100), 0, 1)
    expect_raises(Exception, lambda: x.append(y), words="has coverage")

    # without_coverage(): a list with no coverage, which shares its arrays with the original.
    n = random.randint(1, 4)
    ev = random_events([7, 8], n)
    ev.set_coverage(random.randint(0, 100), 0, 2, np.random.uniform(0, 50, size=2))
    w = ev.without_coverage()
    w.check()
    assert not w.has_coverage()
    assert (w.ichunk, w.ibeam_start, w.ibeam_end, w.coarse_snr_max.size) == (-1, -1, -1, 0)
    assert ev.has_coverage()
    i = random.randrange(n)
    w.snrs[i] = 1234.5
    assert ev.snrs[i] == 1234.5
    ev.dms[i] = 678.5
    assert w.dms[i] == 678.5
    assert FrbEventList.concatenate([w]).size == n


def _test_equality():
    """Tests FrbEventList == and !=.

    A deep copy is equal, and changing one element of a member, or one coverage member, makes it
    unequal. Also a list with coverage against the same list without it, lists of different sizes,
    and a non-FrbEventList."""

    n = random.randint(0, 5)
    ev = random_events([7, 8, 9], n)

    # With coverage (and a coarse_snr_max) at random.
    if random.random() < 0.7:
        b0 = random.randint(0, 5)
        b1 = b0 + random.randint(1, 5)
        cg = np.random.uniform(0, 50, size=b1-b0) if (random.random() < 0.5) else None
        ev.set_coverage(random.randint(0, 10**6), b0, b1, cg)

    c = _deep_copy(ev)
    assert (ev == c) and not (ev != c)
    assert str(ev) == str(c)

    # One element of one member.
    if n > 0:
        c = _deep_copy(ev)
        attr = random.choice(SIFTER_EVENT_FIELDS)[0]
        getattr(c, attr)[random.randrange(n)] += 1
        assert (ev != c) and not (ev == c), attr

    # One coverage member: each change keeps the coverage valid (== calls check()).
    if ev.has_coverage():
        c = _deep_copy(ev)
        cg_size = c.coarse_snr_max.size
        kind = random.choice(['ichunk', 'beams', 'cg'] + (['ibeam_end'] if (cg_size == 0) else []))
        if kind == 'ichunk':
            c.ichunk += 1
        elif kind == 'beams':
            c.ibeam_start, c.ibeam_end = c.ibeam_start + 1, c.ibeam_end + 1
        elif kind == 'ibeam_end':
            c.ibeam_end += 1
        elif cg_size > 0:
            c.coarse_snr_max[random.randrange(cg_size)] += 1
        else:
            c.coarse_snr_max = np.zeros(c.ibeam_end - c.ibeam_start)
        assert (ev != c) and not (ev == c), kind
        assert ev.without_coverage() != ev

    assert random_events([7], n + random.randint(1, 3)) != ev
    assert not (ev == None) and (ev != None)
    assert not (ev == n) and (ev != n)


def _test_asdf():
    """Tests FrbEventList.write_asdf() and from_asdf().

    A random list (of 0 to 10 events, with or without coverage) reads back equal, and python's asdf
    package reads the same arrays. Files that aren't valid event lists are refused, with an error
    that names the file."""

    # In both conda env files, so a missing asdf is an error, not a skip.
    import asdf

    n = random.choice([0, random.randint(1, 10)])
    ev = random_events([7, 8, 9], n)
    if random.random() < 0.5:
        b0 = random.randint(0, 5)
        b1 = b0 + random.randint(1, 5)
        ev.set_coverage(random.randint(0, 10**9), b0, b1, random.choice([None, np.random.uniform(0, 50, size=b1-b0)]))

    # Every per-event member of the class. (Comparing them one by one, since == can't see a member
    # that is missing in the tables in FrbEventList.cpp, which write_asdf() uses too.)
    x = FrbEventList(3)
    members = {k for k in dir(x) if isinstance(getattr(x, k), np.ndarray) and (getattr(x, k).shape == (3,))}
    assert members == {attr for (attr, _) in SIFTER_EVENT_FIELDS}, members

    with tempfile.TemporaryDirectory(prefix='pirate_test_event_list_') as tmpdir:
        path = os.path.join(tmpdir, 'events.asdf')
        if random.random() < 0.3:
            random_events([7], 5).write_asdf(path)     # an existing file is replaced
        ev.write_asdf(path)
        assert os.listdir(tmpdir) == ['events.asdf'], os.listdir(tmpdir)

        ev2 = FrbEventList.from_asdf(path)
        assert ev2 == ev, (str(ev), str(ev2))
        assert all(np.array_equal(getattr(ev, k), getattr(ev2, k)) for k in members)

        with asdf.open(path) as f:
            d = f['pirate_event_list']
            assert set(d) == members | {'format_version', 'ichunk', 'ibeam_start', 'ibeam_end', 'coarse_snr_max'}
            for k in sorted(members) + ['coarse_snr_max']:
                (a, b) = (np.asarray(d[k]), getattr(ev, k))
                assert (a.dtype == b.dtype) and np.array_equal(a, b), k
            assert (d['ichunk'], d['ibeam_start'], d['ibeam_end']) == (ev.ichunk, ev.ibeam_start, ev.ibeam_end)

        # Bad files, made by editing the good one (without changing its length, so that its binary
        # blocks stay where the header says).
        with open(path, 'rb') as f:
            good = f.read()
        k = random.choice(sorted(members) + ['ichunk', 'coarse_snr_max'])
        edits = [
            (b'pirate_event_list:', b'pirate_event_lisp:', 'not an event list file'),
            (b'format_version: 1', b'format_version: 2', 'format_version is 2'),
            (f' {k}:'.encode(), f' {k[:-1]}_:'.encode(), f"'{k}' is missing")]
        (old, new, words) = random.choice(edits)
        assert good.count(old) == 1, (old, good.count(old))

        bad = os.path.join(tmpdir, 'bad.asdf')
        with open(bad, 'wb') as f:
            f.write(good.replace(old, new))
        expect_raises(Exception, FrbEventList.from_asdf, bad, words=[bad, words])

        # A truncated file (short enough to lose at least one array), and a missing one.
        with open(bad, 'wb') as f:
            f.write(good[:random.randint(0, len(good) // 2)])
        expect_raises(Exception, FrbEventList.from_asdf, bad, words=bad)
        missing = os.path.join(tmpdir, 'missing.asdf')
        expect_raises(Exception, FrbEventList.from_asdf, missing, words=missing)

        # Nothing is left behind if the file can't be written, or if the list is invalid.
        expect_raises(Exception, ev.write_asdf, os.path.join(tmpdir, 'nosuchdir', 'events.asdf'), words='nosuchdir')
        ev.snrs = np.zeros(n + 1)
        expect_raises(Exception, ev.write_asdf, os.path.join(tmpdir, 'invalid.asdf'))
        assert sorted(os.listdir(tmpdir)) == ['bad.asdf', 'events.asdf'], os.listdir(tmpdir)


def _test_merging():
    """The main random test: chunks handed off in pieces, and merged into one message per chunk.

    The pieces are random partitions of the beams, in random order."""

    nbeams = random.randint(1, 12)
    nchunks = random.randint(1, 5)
    tspc = 256 * random.randint(1, 8)
    xmd = _random_xmd(nbeams)
    fpc = tspc * xmd.seq_per_frb_time_sample
    from_simulator = random.random() < 0.5
    beam_ids = list(xmd.beam_ids)

    ichunks = list(np.cumsum(np.random.randint(1, 4, size=nchunks)) + random.randint(0, 10**6))
    expected = []   # per chunk: (ichunk, FrbEventList, coarse_snr_max or None)

    with SifterServer() as server:
        with FrbSifterClient(server.addr, from_simulator=from_simulator) as client:
            client.send_configuration(xmd, tspc, pirate_yaml='a: 1\n', grouper_yaml='g: 2',
                                      search_ip_addr='1.2.3.4:5')

            for ichunk in ichunks:
                has_cg = random.random() < 0.5
                chunk_events = []
                cg_all = np.random.uniform(0, 50, size=nbeams) if has_cg else None

                for (b0, b1) in _random_partition(nbeams):
                    ev = random_events(beam_ids[b0:b1], random.randint(0, 3))
                    chunk_events.append(_copy(ev))
                    cg = cg_all[b0:b1].copy() if has_cg else None
                    ev.set_coverage(int(ichunk), b0, b1, cg)
                    client.send_events(ev)

                    # send_events() copies its argument: scribbling over it now must not
                    # change the message.
                    ev.snrs[:] = -1.0
                    ev.beam_ids[:] = -1
                    if cg is not None:
                        cg[:] = -1.0

                expected.append((ichunk, FrbEventList.concatenate(chunk_events), cg_all))

            client.wait_until_sent()
            assert client.get_num_dropped() == 0

        del client
        configs = server.servicer.configs
        assert len(configs) == 1
        c = configs[0]
        assert c.protocol_version == frb_sifter_pb2.PROTOCOL_VERSION_CURRENT
        assert c.xengine_yaml == xmd.to_yaml_string()
        assert c.pirate_yaml == 'a: 1\n'
        assert (c.dedispersion_plan_yaml, c.grouper_yaml, c.search_ip_addr) == ('', 'g: 2', '1.2.3.4:5')

        msgs = server.servicer.get_messages()
        assert len(msgs) == nchunks, (len(msgs), nchunks)

        for msg, (ichunk, events, cg_all) in zip(msgs, expected):
            assert msg.chunk_fpga_start == ichunk * fpc
            assert msg.chunk_fpga_end == (ichunk + 1) * fpc
            assert msg.beam_set_id == xmd.beamset
            assert msg.from_simulator == from_simulator
            check_message_events(msg, events)
            if cg_all is None:
                assert len(msg.coarsegrain_snr) == 0
            else:
                assert np.array_equal(np.array(msg.coarsegrain_snr), cg_all)

    atomic_print(f'test_sifter_client: merging: nbeams={nbeams}, nchunks={nchunks}, '
                 f'events={sum(e[1].size for e in expected)}')


def _test_merge_errors():
    """Each violation of the merging rules raises, and stops the client."""

    nbeams = random.randint(2, 8)
    xmd = _random_xmd(nbeams)
    beam_ids = list(xmd.beam_ids)
    empty = FrbEventList()
    ichunk = random.randint(1, 1000)
    b = random.randint(1, nbeams - 1)   # a beam index splitting the beams into two ranges

    def send(c, ichunk, b0, b1, ev=empty, cg=None):
        c.send_events(_with_coverage(ev, ichunk, b0, b1, cg))

    def overlap(c):
        send(c, ichunk, 0, b)
        send(c, ichunk, b - 1, nbeams)

    def incomplete(c):
        send(c, ichunk, 0, b)
        send(c, ichunk + 1, b, nbeams)

    def non_increasing(c):
        send(c, ichunk, 0, nbeams)
        send(c, ichunk - random.randint(0, 1), 0, nbeams)

    def mixed_cg(c):
        cg_first = random.random() < 0.5
        send(c, ichunk, 0, b, cg=(np.zeros(b) if cg_first else None))
        send(c, ichunk, b, nbeams, cg=(None if cg_first else np.zeros(nbeams - b)))

    def bad_beam_id(c):
        # An event whose beam id belongs to the other range, or to no beam at all.
        ev = random_events([random.choice(beam_ids[b:] + [10**7])], 1)
        send(c, ichunk, 0, b, ev)

    def bad_range(c):
        # A range past the last beam. FrbEventList.check() can't catch this (it doesn't know
        # nbeams), so set_coverage() accepts it, and only the client rejects it.
        send(c, ichunk, 0, nbeams + 1)

    def no_coverage(c):
        c.send_events(FrbEventList())

    def invalid_coverage(c):
        # Coverage that set_coverage() would reject, set by attribute assignment instead.
        # FrbSifterClient.send_events() calls FrbEventList.check(), which rejects it.
        ev = FrbEventList()
        ev.ichunk = ichunk
        if random.random() < 0.5:
            ev.ibeam_start, ev.ibeam_end = random.choice([(-1, b), (b, b)])
        else:
            ev.ibeam_start, ev.ibeam_end = 0, b
            ev.coarse_snr_max = np.zeros((b + random.choice([-1, 1])) if (b > 1) else 2)
        c.send_events(ev)

    cases = [
        (overlap, "overlaps"),
        (incomplete, "is incomplete"),
        (non_increasing, "chunks must increase"),
        (mixed_cg, "for all of a chunk's beam ranges, or for none"),
        (bad_beam_id, "is not one of the beam ids"),
        (bad_range, "invalid beam range"),
        (no_coverage, "has no coverage"),
        (invalid_coverage, "invalid coverage"),
    ]

    with SifterServer() as server:
        for f, what in cases:
            with FrbSifterClient(server.addr) as c:
                c.send_configuration(xmd, 256)
                expect_raises(Exception, lambda: f(c), words=what)
                # The client is now stopped: the next entry point raises the same error.
                expect_raises(Exception, c.wait_until_sent, words=what)
            del c

        # send_events() before send_configuration().
        with FrbSifterClient(server.addr) as c:
            expect_raises(Exception, lambda: send(c, ichunk, 0, nbeams), words="before send_configuration")
        del c


def _free_port():
    """A loopback port with nothing listening (as of this call)."""
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _test_configuration():
    """A rejected configuration raises, and so does an unreachable sifter (without waiting)."""

    xmd = _random_xmd(random.randint(1, 4))

    with SifterServer() as server:
        server.servicer.reject_config = True
        with FrbSifterClient(server.addr) as c:
            expect_raises(Exception, lambda: c.send_configuration(xmd, 256), words="rejected the configuration")
        del c

    with FrbSifterClient(f'127.0.0.1:{_free_port()}') as c:
        t0 = time.monotonic()
        expect_raises(Exception, lambda: c.send_configuration(xmd, 256), words="CheckConfiguration RPC")
        assert time.monotonic() - t0 < 10.0


def _test_ping():
    """ping() succeeds against a running sifter, and raises promptly if nothing is listening."""

    with SifterServer() as server:
        with FrbSifterClient(server.addr) as c:
            c.ping()
        del c

    with FrbSifterClient(f'127.0.0.1:{_free_port()}') as c:
        t0 = time.monotonic()
        expect_raises(Exception, lambda: c.ping(timeout_ms=200), words="isn't reachable")
        assert time.monotonic() - t0 < 1.5
        # ping() is an entry point: its failure stops the client.
        expect_raises(Exception, c.wait_until_sent, words="isn't reachable")


def _test_failures():
    """An expired FrbEvents RPC, with and without drop_on_failure, and an ok=false reply."""

    nbeams = random.randint(1, 4)
    xmd = _random_xmd(nbeams)
    tspc = 256
    fpc = tspc * xmd.seq_per_frb_time_sample
    nchunks = random.randint(2, 4)
    ibad = random.randrange(nchunks)   # the chunk whose RPC stalls, or is rejected

    # The deadline is far longer than a loopback RPC, so that only the stalled one expires.
    rpc_timeout_ms = 250
    stall_sec = 3 * rpc_timeout_ms / 1000

    def send_all(c):
        c.send_configuration(xmd, tspc)
        for ichunk in range(nchunks):
            c.send_events(_with_coverage(FrbEventList(), ichunk, 0, nbeams))

    # A stall longer than the deadline, with drop_on_failure=False: wait_until_sent() raises.
    with SifterServer() as server:
        server.servicer.stall[ibad * fpc] = stall_sec
        with FrbSifterClient(server.addr, rpc_timeout_ms=rpc_timeout_ms) as c:
            send_all(c)
            expect_raises(Exception, c.wait_until_sent, words="was not delivered")
        del c

    # A sender that goes idle after the stalled message gets the error from check(). It is the
    # caller's from then on, so close() doesn't print it.
    with SifterServer() as server:
        server.servicer.stall[ibad * fpc] = stall_sec
        with CaptureFd(2) as cap:
            with FrbSifterClient(server.addr, rpc_timeout_ms=rpc_timeout_ms) as c:
                c.check()
                send_all(c)
                c.check()    # the stalled RPC hasn't expired yet
                time.sleep((rpc_timeout_ms + stall_sec * 1000) / 2000)
                expect_raises(Exception, c.check, words="was not delivered")
                expect_raises(Exception, c.check, words="was not delivered")
            del c
        assert cap.text == '', cap.text

    # With drop_on_failure=True, the message is dropped and counted, and later messages arrive.
    with SifterServer() as server:
        server.servicer.stall[ibad * fpc] = stall_sec
        with FrbSifterClient(server.addr, rpc_timeout_ms=rpc_timeout_ms, drop_on_failure=True) as c:
            with CaptureFd(1) as cap:
                send_all(c)
                c.wait_until_sent()
            assert c.get_num_dropped() == 1
        del c
        assert 'Message dropped' in cap.text, cap.text
        # (The stalled message reaches the servicer late, if at all, so order isn't checked.)
        starts = {m.chunk_fpga_start for m in server.servicer.get_messages()}
        assert {i * fpc for i in range(nchunks) if i != ibad} <= starts, starts

    # An ok=False reply is logged (to stderr), and doesn't stop the client.
    with SifterServer() as server:
        server.servicer.reject.add(ibad * fpc)
        with FrbSifterClient(server.addr) as c:
            with CaptureFd(2) as cap:
                send_all(c)
                c.wait_until_sent()
            assert c.get_num_dropped() == 0
        del c
        assert 'rejected the message' in cap.text, cap.text
        assert len(server.servicer.get_messages()) == nchunks


def _test_shutdown():
    """close() delivers queued messages before stopping, and warns about an incomplete chunk."""

    nbeams = random.randint(2, 4)
    xmd = _random_xmd(nbeams)
    tspc = 256
    fpc = tspc * xmd.seq_per_frb_time_sample
    nchunks = random.randint(1, 4)

    with SifterServer() as server:
        # Stalling the first message makes the others queue up behind it.
        server.servicer.stall[0] = 0.2
        c = FrbSifterClient(server.addr)
        c.send_configuration(xmd, tspc)
        for ichunk in range(nchunks):
            c.send_events(_with_coverage(random_events(list(xmd.beam_ids), 1), ichunk, 0, nbeams))
        c.send_events(_with_coverage(FrbEventList(), nchunks, 0, 1))   # a partial chunk

        with CaptureFd(2) as cap:
            c.close(drain_timeout_sec=10.0)
        assert 'abandoning chunk' in cap.text, cap.text
        assert [m.chunk_fpga_start for m in server.servicer.get_messages()] == [i * fpc for i in range(nchunks)]

        # After close(), entry points raise, and close() is idempotent.
        expect_raises(Exception, c.wait_until_sent, words="called on stopped instance")
        c.close()
        del c


def test_sifter_client(iteration):
    """One iteration of the FrbEventList and FrbSifterClient tests (see module docstring).

    The ping, failure and shutdown tests wait for timeouts (about 1 s together), so they run
    every 5th iteration, and the cheap ones every iteration."""

    _test_event_list_basics()
    _test_coverage()
    _test_equality()
    _test_asdf()
    _test_merging()
    _test_merge_errors()
    _test_configuration()
    if (iteration % 5) == 0:
        _test_ping()
        _test_failures()
        _test_shutdown()
