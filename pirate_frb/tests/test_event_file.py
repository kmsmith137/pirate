"""
Tests of event files, pirate_frb.event_file (run via 'test --sifter', with the other FrbEventList
tests).

One call of test_event_file() is one random case: a random sequence of FrbEventLists (0-5 lists,
of random sizes including 0, with and without coverage) and random metadata, written with
write_event_lists() and read back with read_event_lists(), which must return equal lists and
metadata. It also checks that event_file._EVENT_MEMBERS lists every per-event member of
FrbEventList, and that a damaged file (a wrong format_version, inconsistent lengths, a missing
array) raises ValueError.
"""

import os
import random
import tempfile

import numpy as np

from ..pirate_pybind11 import FrbEventList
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

    with tempfile.TemporaryDirectory(prefix='pirate_test_event_file_') as tmpdir:
        path = os.path.join(tmpdir, random.choice(['events.npz', 'events']))
        write_event_lists(path, lists, metadata)
        assert os.listdir(tmpdir) == [os.path.basename(path)], os.listdir(tmpdir)

        (lists2, metadata2) = read_event_lists(path)
        assert len(lists2) == len(lists), (len(lists2), len(lists))
        for (x, y) in zip(lists, lists2):
            assert x == y, (str(x), str(y))
        assert metadata2 == (metadata if (metadata is not None) else {}), (metadata, metadata2)

        # Damaged files. Each starts from the arrays of the good file.
        with np.load(path, allow_pickle=False) as d:
            good = {k: d[k] for k in d.files}
        bad_path = os.path.join(tmpdir, 'bad.npz')

        a = dict(good)
        a['format_version'] = np.int64(random.choice([0, 2, 99]))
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
