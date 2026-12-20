"""
Tests of event files, pirate_frb.event_file (run via 'test --sifter', with the other FrbEventList
tests).

One call of test_event_file() is one random case: a random sequence of FrbEventLists (0-5 lists,
of random sizes including 0, with and without coverage), random metadata, and each of the
optional standard entries (config_yaml, xengine_metadata_yaml, ichunk_producer_start) or not,
written with write_event_lists() and read back with read_event_lists(), which must return equal
lists, the metadata plus the standard entries, and a provenance dict. It also checks that
event_file._EVENT_MEMBERS lists every per-event member of FrbEventList; that the writer refuses
bad standard entries (a metadata key that is a standard one, a config or X-engine metadata that
doesn't parse, X-engine metadata that doesn't cover the lists' beams, a bad
ichunk_producer_start); and that a damaged file (a wrong format_version, inconsistent lengths, a
missing array) raises ValueError.
"""

import os
import random
import tempfile

import numpy as np

from ..pirate_pybind11 import DedispersionConfig, FrbEventList, XEngineMetadata
from .. import event_file
from ..event_file import write_event_lists, read_event_lists
from .test_sifter_client import _random_events


def _random_list():
    """A random FrbEventList (NaN-free, since == treats NaN as unequal), with coverage about
    half the time. A list with coverage has no coarse_snr_max, an empty one, or one value per
    beam."""

    ev = _random_events([7, 8, 9], random.choice([0, random.randint(1, 10)]))

    if random.random() < 0.5:
        b0 = random.randint(0, 5)
        b1 = b0 + random.randint(1, 5)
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

    lists = [_random_list() for _ in range(random.randint(0, 5))]
    metadata = random.choice([None, {}, {f'key{i}': _random_value() for i in range(random.randint(1, 6))}])

    # The optional standard entries, each present or not. The X-engine metadata has the beam ids of
    # _random_list() (7, 8, 9), and enough beams for its coverage (ibeam_end <= 10).
    std = {}
    if random.random() < 0.5:
        std['config_yaml'] = DedispersionConfig.make_random(max_toplevel_rank=6).to_yaml_string()
    if random.random() < 0.5:
        others = random.sample(range(100, 200), random.randint(7, 10))
        std['xengine_metadata_yaml'] = _random_xmd(sorted([7, 8, 9] + others)).to_yaml_string()
    if random.random() < 0.5:
        std['ichunk_producer_start'] = random.choice([0, random.randint(1, 10**9)])

    with tempfile.TemporaryDirectory(prefix='pirate_test_event_file_') as tmpdir:
        path = os.path.join(tmpdir, random.choice(['events.npz', 'events']))
        write_event_lists(path, lists, metadata, **std)
        assert os.listdir(tmpdir) == [os.path.basename(path)], os.listdir(tmpdir)

        (lists2, metadata2) = read_event_lists(path)
        assert len(lists2) == len(lists), (len(lists2), len(lists))
        for (x, y) in zip(lists, lists2):
            assert x == y, (str(x), str(y))

        # The metadata: the caller's dict, the standard entries (None if absent), and provenance.
        prov = metadata2.pop('provenance')
        assert set(prov) == {'pirate_version', 'pirate_git_commit', 'pirate_git_dirty', 'host', 'created_utc', 'command'}, prov
        want = dict(metadata if (metadata is not None) else {})
        want.update({k: std.get(k) for k in ('config_yaml', 'xengine_metadata_yaml', 'ichunk_producer_start')})
        assert metadata2 == want, (want, metadata2)

        # Refusals by the writer.
        refused = os.path.join(tmpdir, 'refused.npz')
        k = random.choice(event_file._STANDARD_KEYS)
        _check_write_refused(refused, lists, ValueError, k, metadata={k: 1})
        _check_write_refused(refused, lists, ValueError, 'config_yaml', config_yaml='not: a config')
        _check_write_refused(refused, lists, ValueError, 'xengine_metadata_yaml', xengine_metadata_yaml='not: metadata')
        _check_write_refused(refused, lists, ValueError, 'ichunk_producer_start', ichunk_producer_start=-1)
        _check_write_refused(refused, lists, TypeError, 'ichunk_producer_start', ichunk_producer_start=True)

        # X-engine metadata that doesn't cover the lists: a coverage beyond its beams, or an
        # event beam id that it lacks.
        ev = FrbEventList(0)
        ev.set_coverage(0, 0, 4, None)
        xmd3 = _random_xmd([7, 8, 9]).to_yaml_string()
        _check_write_refused(refused, [ev], ValueError, '3 beams', xengine_metadata_yaml=xmd3)
        ev = _random_events([7, 8, 9], random.randint(1, 5))
        xmd_other = _random_xmd([100, 101]).to_yaml_string()
        _check_write_refused(refused, [ev], ValueError, 'beam id', xengine_metadata_yaml=xmd_other)

        # Damaged files. Each starts from the arrays of the good file.
        with np.load(path, allow_pickle=False) as d:
            good = {k: d[k] for k in d.files}
        bad_path = os.path.join(tmpdir, 'bad.npz')

        a = dict(good)
        a['format_version'] = np.int64(random.choice([0, 1, 99]))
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
