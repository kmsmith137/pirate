"""
Tests of event files, pirate_frb.event_file (run via 'test --snrmap', with the other tests of the
offline tools' files).

One call of test_event_file() is one random case: a random sequence of FrbEventLists (0-5 lists,
of random sizes including 0, with and without coverage), random metadata, and each of the
optional standard entries (config_yaml, xengine_metadata_yaml, ichunk_producer_start) or not,
written with write_event_lists() and read back with read_event_lists(), which must return equal
lists, the metadata plus the standard entries, and a provenance dict. The coverage_beam_ids and
timing entries are given directly, or come from the X-engine metadata (or both, agreeing). It also
checks that event_file._EVENT_MEMBERS lists every per-event member of FrbEventList; that the
writer refuses bad standard entries (a metadata key that is a standard one, a config or X-engine
metadata that doesn't parse, beams that don't cover the lists, lists with coverage but no beams,
an event outside its list's beams, coverage_beam_ids or timing that disagree with the X-engine
metadata, a bad timing dict, repeated beam ids, a bad ichunk_producer_start); that an interrupted
write leaves no '.tmp' behind; that a version 2 file (no coverage_beam_ids or timing arrays) still
reads, with the two entries from its X-engine metadata; and that a damaged file (a wrong
format_version, inconsistent lengths, a missing array) raises ValueError. The file name is
sometimes a pathlib.Path.
"""

import os
import pathlib
import random
import tempfile

import numpy as np

from ..pirate_pybind11 import DedispersionConfig, FrbEventList, XEngineMetadata
from .. import event_file
from ..event_file import write_event_lists, read_event_lists
from .test_sifter_client import _random_events


def _random_list(beam_ids):
    """A random FrbEventList (NaN-free, since == treats NaN as unequal), with coverage about
    half the time. A list with coverage covers a random range of 'beam_ids', and its events are
    in that range; it has no coarse_snr_max, an empty one, or one value per beam. A list without
    coverage has events of any of 'beam_ids'."""

    n = random.choice([0, random.randint(1, 10)])
    if random.random() < 0.5:
        return _random_events(beam_ids, n)

    b0 = random.randint(0, len(beam_ids) - 1)
    b1 = random.randint(b0 + 1, len(beam_ids))
    ev = _random_events(beam_ids[b0:b1], n)
    csm = random.choice([None, np.zeros(0), np.random.uniform(0, 50, size=b1-b0)])
    ev.set_coverage(random.randint(0, 10**9), b0, b1, csm)
    return ev


def _random_value(depth=0):
    """A random plain value: a scalar, or (not too deeply nested) a list or dict."""

    kind = random.choice(['int', 'float', 'str', 'bool', 'none'] + (['list', 'dict'] if (depth < 2) else []))
    if kind == 'int':
        return random.randint(-10**12, 10**12)
    if kind == 'float':
        return float(np.random.normal() * 10.0**random.randint(-5, 5))
    if kind == 'str':
        return random.choice(['', 'abc', 'type: bowtie', '16', 'a\nb', 'x' * random.randint(1, 30)])
    if kind == 'bool':
        return random.random() < 0.5
    if kind == 'none':
        return None
    if kind == 'list':
        return [_random_value(depth + 1) for _ in range(random.randint(0, 4))]
    return {f'k{i}': _random_value(depth + 1) for i in range(random.randint(0, 4))}


def _random_xmd(beam_ids):
    """X-engine metadata with the given beam ids (and a random config's frequency zones)."""
    config = DedispersionConfig.make_random(max_toplevel_rank=6)
    return XEngineMetadata.make_fiducial(list(config.zone_nfreq), list(config.zone_freq_edges), list(beam_ids), 1.0)


def _check_write_refused(path, lists, exc_type, what, **kwargs):
    """Checks that write_event_lists() raises 'exc_type' containing 'what', and writes nothing."""
    try:
        write_event_lists(path, lists, **kwargs)
    except exc_type as e:
        assert what in str(e), (what, str(e))
        assert not os.path.exists(path), path
        return
    raise AssertionError(f'write_event_lists() did not raise (expected {what!r})')


def _check_raises(path, arrays, what):
    """Writes 'arrays' as an npz file at 'path', and checks that read_event_lists() raises a
    ValueError naming the file and containing 'what'."""

    with open(path, 'wb') as f:
        np.savez(f, **arrays)
    try:
        read_event_lists(path)
    except ValueError as e:
        assert (path in str(e)) and (what in str(e)), (what, str(e))
        return
    raise AssertionError(f'read_event_lists() did not raise (expected {what!r})')


def test_event_file():
    """One random case of the event file tests (see the module docstring)."""

    # The member list is complete: every attribute of FrbEventList that is a per-event array.
    n = random.randint(1, 5)
    ev = FrbEventList(n)
    members = {k for k in dir(ev) if (not k.startswith('_')) and isinstance(getattr(ev, k), np.ndarray)
               and (getattr(ev, k).shape == (n,))}
    assert members == set(event_file._EVENT_MEMBERS), (members, event_file._EVENT_MEMBERS)

    # The beam ids include 7, 8 and 9 (which some refusals below use).
    beam_ids = [7, 8, 9] + random.sample(range(100, 200), random.randint(7, 10))
    random.shuffle(beam_ids)
    lists = [_random_list(beam_ids) for _ in range(random.randint(0, 5))]
    metadata = random.choice([None, {}, {f'key{i}': _random_value() for i in range(random.randint(1, 6))}])

    # The optional standard entries, each present or not. The beams and the timing come from the
    # X-engine metadata, or are given directly, or both (agreeing). The beams are required if a
    # list has coverage.
    std = {}
    if random.random() < 0.5:
        std['config_yaml'] = DedispersionConfig.make_random(max_toplevel_rank=6).to_yaml_string()
    timing = {'seq_per_frb_time_sample': random.randint(1, 512), 'dt_ns_per_seq': random.randint(1000, 10000),
              'unix_ns_at_seq_0': random.choice([1, random.randint(1, 2 * 10**18)])}
    xmd = None
    if random.random() < 0.5:
        xmd = _random_xmd(beam_ids)
        for (k, v) in timing.items():
            setattr(xmd, k, v)
        std['xengine_metadata_yaml'] = xmd.to_yaml_string()
    any_coverage = any(ev.has_coverage() for ev in lists)
    if (random.random() < 0.5) or (any_coverage and (xmd is None)):
        std['coverage_beam_ids'] = random.choice([list(beam_ids), np.array(beam_ids, dtype=random.choice([np.int64, np.int32]))])
    if random.random() < 0.5:
        std['timing'] = dict(timing)
    if random.random() < 0.5:
        std['ichunk_producer_start'] = random.choice([0, random.randint(1, 10**9)])

    with tempfile.TemporaryDirectory(prefix='pirate_test_event_file_') as tmpdir:
        path = os.path.join(tmpdir, random.choice(['events.npz', 'events']))
        as_path = random.random() < 0.3      # the file name as a pathlib.Path

        # An interrupted write (np.savez raising partway) leaves nothing behind, so the same name
        # can be written next.
        if random.random() < 0.3:
            savez = np.savez
            def interrupted(*args, **kwargs):
                raise KeyboardInterrupt('planted test interrupt')
            np.savez = interrupted
            try:
                write_event_lists(path, lists, metadata, **std)
                raise AssertionError('the planted interrupt was not raised')
            except KeyboardInterrupt:
                pass
            finally:
                np.savez = savez
            assert os.listdir(tmpdir) == [], os.listdir(tmpdir)

        write_event_lists(pathlib.Path(path) if as_path else path, lists, metadata, **std)
        assert os.listdir(tmpdir) == [os.path.basename(path)], os.listdir(tmpdir)

        (lists2, metadata2) = read_event_lists(pathlib.Path(path) if as_path else path)
        assert len(lists2) == len(lists), (len(lists2), len(lists))
        for (x, y) in zip(lists, lists2):
            assert x == y, (str(x), str(y))

        # The metadata: the caller's dict, the standard entries (None if absent), and provenance.
        prov = metadata2.pop('provenance')
        assert set(prov) == {'pirate_version', 'pirate_git_commit', 'pirate_git_dirty', 'host', 'created_utc', 'command'}, prov
        want = dict(metadata if (metadata is not None) else {})
        want.update({k: std.get(k) for k in ('config_yaml', 'xengine_metadata_yaml', 'ichunk_producer_start')})
        have_beams = ('xengine_metadata_yaml' in std) or ('coverage_beam_ids' in std)
        have_timing = ('xengine_metadata_yaml' in std) or ('timing' in std)
        want['coverage_beam_ids'] = list(beam_ids) if have_beams else None
        want['timing'] = timing if have_timing else None
        assert metadata2 == want, (want, metadata2)
        assert all(type(b) is int for b in (metadata2['coverage_beam_ids'] or [])), metadata2['coverage_beam_ids']

        # Refusals by the writer.
        refused = os.path.join(tmpdir, 'refused.npz')
        # (With the beams, which the lists with coverage need.)
        k = random.choice(event_file._STANDARD_KEYS)
        beams = dict(coverage_beam_ids=beam_ids)
        _check_write_refused(refused, lists, ValueError, k, metadata={k: 1}, **beams)
        _check_write_refused(refused, lists, ValueError, 'config_yaml', config_yaml='not: a config', **beams)
        _check_write_refused(refused, lists, ValueError, 'xengine_metadata_yaml', xengine_metadata_yaml='not: metadata', **beams)
        _check_write_refused(refused, lists, ValueError, 'ichunk_producer_start', ichunk_producer_start=-1, **beams)
        _check_write_refused(refused, lists, TypeError, 'ichunk_producer_start', ichunk_producer_start=True, **beams)

        # X-engine metadata that doesn't cover the lists: a coverage beyond its beams, or an
        # event beam id that it lacks.
        ev = FrbEventList(0)
        ev.set_coverage(0, 0, 4, None)
        xmd3 = _random_xmd([7, 8, 9]).to_yaml_string()
        _check_write_refused(refused, [ev], ValueError, '3 beams', xengine_metadata_yaml=xmd3)
        ev = _random_events([7, 8, 9], random.randint(1, 5))
        xmd_other = _random_xmd([100, 101]).to_yaml_string()
        _check_write_refused(refused, [ev], ValueError, 'beam id', xengine_metadata_yaml=xmd_other)
        _check_write_refused(refused, [ev], ValueError, 'beam id', coverage_beam_ids=[100, 101])
        ev = FrbEventList(0)
        ev.set_coverage(0, 0, 4, None)
        _check_write_refused(refused, [ev], ValueError, '3 beams', coverage_beam_ids=[7, 8, 9])

        # Coverage with no beams to refer to; and an event that is among the beams, but not in its
        # list's range.
        ev = FrbEventList(0)
        ev.set_coverage(0, 0, random.randint(1, 3), None)
        _check_write_refused(refused, [ev], ValueError, 'needs the beam ids', timing=dict(timing))
        ev = _random_events([8, 9], random.randint(1, 5))
        ev.set_coverage(0, 0, 1, None)
        _check_write_refused(refused, [ev], ValueError, "not one of its coverage's beams",
                             **random.choice([dict(coverage_beam_ids=[7, 8, 9]), dict(xengine_metadata_yaml=xmd3)]))

        # Beams and timing that disagree with the X-engine metadata, or are bad on their own.
        xmd9 = _random_xmd([7, 8, 9])
        _check_write_refused(refused, [], ValueError, 'coverage_beam_ids', xengine_metadata_yaml=xmd9.to_yaml_string(),
                             coverage_beam_ids=random.choice([[7, 9, 8], [7, 8], [7, 8, 9, 10]]))
        t = {k: int(getattr(xmd9, k)) for k in event_file._TIMING_KEYS}
        t[random.choice(event_file._TIMING_KEYS)] += 1
        _check_write_refused(refused, [], ValueError, 'timing', xengine_metadata_yaml=xmd9.to_yaml_string(), timing=t)
        _check_write_refused(refused, [], ValueError, 'repeated', coverage_beam_ids=[7, 8, 7])
        _check_write_refused(refused, [], TypeError, 'coverage_beam_ids', coverage_beam_ids=random.choice([[], [7.0, 8.0], 7]))
        bad_timing = random.choice([
            {k: v for (k, v) in timing.items() if (k != 'dt_ns_per_seq')},          # a missing key
            dict(timing, extra=1),                                                  # an extra key
            dict(timing, seq_per_frb_time_sample=0),                                # a value out of range
            dict(timing, unix_ns_at_seq_0=random.choice([0, -1]))])
        _check_write_refused(refused, [], ValueError, 'timing', timing=bad_timing)
        _check_write_refused(refused, [], TypeError, 'timing', timing=dict(timing, dt_ns_per_seq=random.choice([1.0e3, True, '1000'])))

        # Damaged files. Each starts from the arrays of the good file.
        with np.load(path, allow_pickle=False) as d:
            good = {k: d[k] for k in d.files}
        bad_path = os.path.join(tmpdir, 'bad.npz')

        # A version 2 file: no coverage_beam_ids or timing arrays. The reader takes both from the
        # X-engine metadata, if any.
        a = dict(good)
        a['format_version'] = np.int64(2)
        del a['coverage_beam_ids'], a['timing_yaml']
        v2_path = os.path.join(tmpdir, 'v2.npz')
        with open(v2_path, 'wb') as f:
            np.savez(f, **a)
        (lists3, metadata3) = read_event_lists(v2_path)
        assert all((x == y) for (x, y) in zip(lists, lists3)) and (len(lists3) == len(lists))
        metadata3.pop('provenance')
        want3 = dict(want, coverage_beam_ids=(list(beam_ids) if (xmd is not None) else None), timing=(timing if (xmd is not None) else None))
        assert metadata3 == want3, (want3, metadata3)

        a = dict(good)
        a['format_version'] = np.int64(random.choice([0, 1, 4, 99]))
        _check_raises(bad_path, a, 'format_version')

        a = dict(good)
        k = random.choice(event_file._EVENT_MEMBERS + ('coarse_snr_max',))
        a[k] = np.concatenate([a[k], a[k][:1] if (a[k].size > 0) else np.zeros(1, dtype=a[k].dtype)])
        _check_raises(bad_path, a, k)

        a = dict(good)
        k = random.choice(event_file._LIST_ARRAYS)
        a[k] = np.concatenate([a[k], [0]]).astype(np.int64)
        _check_raises(bad_path, a, 'list')

        a = dict(good)
        k = random.choice(sorted(a))
        del a[k]
        _check_raises(bad_path, a, k)
