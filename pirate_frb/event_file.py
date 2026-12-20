"""Event files: a sequence of FrbEventLists, saved and restored exactly.

``write_event_lists()`` writes one file, and ``read_event_lists()`` reads it back. The restored
lists compare ``==`` to the originals, coverage included. A typical use is an offline grouper
run: a grouper returns one FrbEventList per call, and the file keeps the whole sequence, in call
order, plus some metadata (e.g. the grouper's config).

Lists with and without coverage are both allowed (e.g. a grouper's lists, or the injected FRBs
of ``SimulatedFrameFactory.pop_events()``). Each list keeps its own coverage: the file holds a
sequence of lists, not one merged list. To analyze the events as one flat set, concatenate the
member arrays with numpy (adding each list's ``ichunk`` as a column if needed).

The format: one ``.npz`` file (numpy's zip of arrays), readable with
``numpy.load(filename, allow_pickle=False)``. Its arrays are:

- ``format_version`` -- an int64 scalar, currently 1.
- The per-event members of FrbEventList (``beam_ids``, ``fpga_timestamps``, ``dms``, ``snrs``,
  ``rfi_probs``, ``widths_ms``, ``subband_freqs_lo_MHz``, ``subband_freqs_hi_MHz`` and
  ``tree_indices``), each concatenated over the lists, in list order, with FrbEventList's
  dtypes (int64 or float64).
- ``list_size`` (int64) -- each list's number of events.
- ``list_ichunk``, ``list_ibeam_start``, ``list_ibeam_end`` (int64) -- each list's coverage, or
  -1 for a list without coverage.
- ``list_ncsm`` (int64) -- the length of each list's ``coarse_snr_max`` (0 if empty).
- ``coarse_snr_max`` (float64) -- the lists' ``coarse_snr_max`` arrays, concatenated.
- ``metadata_yaml`` -- a string: the yaml of a dict of plain values (``{}`` if none).

So list ``i`` holds the events ``list_size[:i].sum()`` to ``list_size[:i+1].sum()`` of each
member array.
"""

import os

import numpy as np
import yaml

from .pirate_pybind11 import FrbEventList


_FORMAT_VERSION = 1

# The per-event array members of FrbEventList, which the file saves. If FrbEventList gets a new
# per-event member (include/pirate/FrbEventList.hpp), it must be added here too: the round-trip
# test (tests/test_event_file.py) checks that this list is complete.
_EVENT_MEMBERS = ('beam_ids', 'fpga_timestamps', 'dms', 'snrs', 'rfi_probs', 'widths_ms',
                  'subband_freqs_lo_MHz', 'subband_freqs_hi_MHz', 'tree_indices')

_LIST_ARRAYS = ('list_size', 'list_ichunk', 'list_ibeam_start', 'list_ibeam_end', 'list_ncsm')


def write_event_lists(filename, lists, metadata=None):
    """Write a sequence of FrbEventLists to an event file (see the module docstring).

    The file is written under a temporary name (``filename + '.tmp'``), then renamed, so a crash
    never leaves a half-written file under ``filename``. The name is used as given (numpy's
    ``.npz`` suffix is not added).

    Parameters
    ----------
    filename : str
        The file to write (overwritten if it exists).
    lists : sequence of FrbEventList
        The lists, in order. Each must pass ``check()``. Lists without coverage are allowed.
    metadata : dict or None
        Plain values (str, int, float, bool, None, and lists and dicts of them), saved as yaml
        and returned by ``read_event_lists()``. None means ``{}``.
    """

    lists = list(lists)
    for (i, ev) in enumerate(lists):
        if not isinstance(ev, FrbEventList):
            raise TypeError(f'write_event_lists({filename!r}): lists[{i}] is a {type(ev).__name__},'
                            f' expected an FrbEventList')
        ev.check()

    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise TypeError(f'write_event_lists({filename!r}): metadata must be a dict or None,'
                        f' got {type(metadata).__name__}')

    # safe_dump() raises on anything but plain values (e.g. a numpy scalar).
    metadata_yaml = yaml.safe_dump(metadata)

    # An empty list leads each concatenation, so that the dtypes are right even with no lists.
    empty = FrbEventList(0)
    arrays = {'format_version': np.int64(_FORMAT_VERSION)}

    for name in _EVENT_MEMBERS:
        arrays[name] = np.concatenate([getattr(empty, name)] + [getattr(ev, name) for ev in lists])

    arrays['list_size'] = np.array([ev.size for ev in lists], dtype=np.int64)
    arrays['list_ichunk'] = np.array([ev.ichunk for ev in lists], dtype=np.int64)
    arrays['list_ibeam_start'] = np.array([ev.ibeam_start for ev in lists], dtype=np.int64)
    arrays['list_ibeam_end'] = np.array([ev.ibeam_end for ev in lists], dtype=np.int64)
    arrays['list_ncsm'] = np.array([ev.coarse_snr_max.size for ev in lists], dtype=np.int64)
    arrays['coarse_snr_max'] = np.concatenate([np.zeros(0)] + [ev.coarse_snr_max for ev in lists])
    arrays['metadata_yaml'] = np.array(metadata_yaml)

    # np.savez() appends '.npz' to a filename that lacks it, but not when given a file object.
    tmp = filename + '.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, filename)


def read_event_lists(filename):
    """Read an event file written by ``write_event_lists()``.

    Returns ``(lists, metadata)``: a list of FrbEventLists, equal (``==``) to the ones written,
    and the metadata dict. Raises ValueError, naming the file, if the file is inconsistent (a
    missing array, an unknown ``format_version``, array lengths that don't add up, a wrong
    dtype, or invalid coverage).
    """

    def bad(msg):
        return ValueError(f'read_event_lists({filename!r}): {msg}')

    with np.load(filename, allow_pickle=False) as d:
        required = ('format_version', 'coarse_snr_max', 'metadata_yaml') + _EVENT_MEMBERS + _LIST_ARRAYS
        missing = [k for k in required if k not in d.files]
        if missing:
            raise bad(f"missing array(s) {', '.join(missing)}")
        a = {k: d[k] for k in required}

    v = a['format_version']
    if (v.shape != ()) or (v.dtype != np.int64) or (int(v) != _FORMAT_VERSION):
        raise bad(f'expected format_version {_FORMAT_VERSION} (an int64 scalar), got {v!r}')

    for k in _LIST_ARRAYS:
        if (a[k].ndim != 1) or (a[k].dtype != np.int64):
            raise bad(f"'{k}' must be a 1-d int64 array, got dtype {a[k].dtype} and shape {a[k].shape}")

    nlists = a['list_size'].size
    if any(a[k].size != nlists for k in _LIST_ARRAYS):
        raise bad('the list_* arrays have different lengths: '
                  + ', '.join(f'{k} {a[k].size}' for k in _LIST_ARRAYS))
    if np.any(a['list_size'] < 0) or np.any(a['list_ncsm'] < 0):
        raise bad('list_size and list_ncsm must be >= 0')

    nevents = int(a['list_size'].sum())
    empty = FrbEventList(0)
    for name in _EVENT_MEMBERS:
        x = a[name]
        dtype = getattr(empty, name).dtype
        if (x.shape != (nevents,)) or (x.dtype != dtype):
            raise bad(f"'{name}' must be a 1-d {dtype} array of length {nevents} (the sum of list_size),"
                      f' got dtype {x.dtype} and shape {x.shape}')

    ncsm = int(a['list_ncsm'].sum())
    if (a['coarse_snr_max'].shape != (ncsm,)) or (a['coarse_snr_max'].dtype != np.float64):
        raise bad(f"'coarse_snr_max' must be a 1-d float64 array of length {ncsm} (the sum of list_ncsm),"
                  f" got dtype {a['coarse_snr_max'].dtype} and shape {a['coarse_snr_max'].shape}")

    try:
        metadata = yaml.safe_load(str(a['metadata_yaml']))
    except yaml.YAMLError as e:
        raise bad(f"'metadata_yaml' is not valid yaml ({e})") from e
    if not isinstance(metadata, dict):
        raise bad(f"'metadata_yaml' must hold a dict, got {type(metadata).__name__}")

    ev_start = np.concatenate([[0], np.cumsum(a['list_size'])])
    csm_start = np.concatenate([[0], np.cumsum(a['list_ncsm'])])
    lists = []

    for i in range(nlists):
        ev = FrbEventList(int(a['list_size'][i]))
        for name in _EVENT_MEMBERS:
            getattr(ev, name)[:] = a[name][ev_start[i]:ev_start[i+1]]

        ichunk = int(a['list_ichunk'][i])
        b0 = int(a['list_ibeam_start'][i])
        b1 = int(a['list_ibeam_end'][i])
        csm = a['coarse_snr_max'][csm_start[i]:csm_start[i+1]].copy()

        if ichunk >= 0:
            try:
                ev.set_coverage(ichunk, b0, b1, csm if (csm.size > 0) else None)
            except Exception as e:
                raise bad(f'list {i}: invalid coverage (ichunk {ichunk}, ibeam_start {b0}, ibeam_end {b1},'
                          f' {csm.size} coarse_snr_max values): {e}') from e
        elif (ichunk, b0, b1, csm.size) != (-1, -1, -1, 0):
            raise bad(f'list {i}: a list without coverage must have ichunk = ibeam_start = ibeam_end = -1 and'
                      f' no coarse_snr_max, got ({ichunk}, {b0}, {b1}) and {csm.size} coarse_snr_max values')

        ev.check()
        lists.append(ev)

    return (lists, metadata)
