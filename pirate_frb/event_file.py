"""Event files: a sequence of FrbEventLists, saved and restored exactly.

``write_event_lists()`` writes one file, and ``read_event_lists()`` reads it back. The restored
lists compare ``==`` to the originals, coverage included. A typical use is an offline grouper
run: a grouper returns one FrbEventList per call, and the file keeps the whole sequence, in call
order, plus metadata.

The metadata has four standard entries, besides the caller's own dict:

- ``config_yaml`` (optional) -- the DedispersionConfig that produced the events
  (``to_yaml_string()``), whose ``grouper:`` block names the grouper that made them. It says
  what each ``tree_indices`` value means.
- ``xengine_metadata_yaml`` (optional) -- the XEngineMetadata (``to_yaml_string()``). It maps a
  list's coverage, which holds beam *indices* (positions in its ``beam_ids``), to beam ids, and
  has the timing that converts ``fpga_timestamps`` to times.
- ``ichunk_producer_start`` (optional) -- the absolute chunk at which the dedisperser started
  (its warm-up), if the same for every list. With the config, it says which events may come from
  the warm-up (see ``DedispersionPlan.compute_steady_state_it0()``).
- ``provenance`` (always) -- which code wrote the file, where, when and how
  (``pirate_frb.provenance.file_provenance()``), added by the writer.

Lists with and without coverage are both allowed (e.g. a grouper's lists, or the injected FRBs
of ``SimulatedFrameFactory.pop_events()``). Each list keeps its own coverage: the file holds a
sequence of lists, not one merged list. To analyze the events as one flat set, concatenate the
member arrays with numpy (adding each list's ``ichunk`` as a column if needed).

The format: one ``.npz`` file (numpy's zip of arrays), readable with
``numpy.load(filename, allow_pickle=False)``. Its arrays are:

- ``format_version`` -- an int64 scalar, currently 2.
- The per-event members of FrbEventList (``beam_ids``, ``fpga_timestamps``, ``dms``, ``snrs``,
  ``rfi_probs``, ``widths_ms``, ``subband_freqs_lo_MHz``, ``subband_freqs_hi_MHz`` and
  ``tree_indices``), each concatenated over the lists, in list order, with FrbEventList's
  dtypes (int64 or float64).
- ``list_size`` (int64) -- each list's number of events.
- ``list_ichunk``, ``list_ibeam_start``, ``list_ibeam_end`` (int64) -- each list's coverage, or
  -1 for a list without coverage.
- ``list_ncsm`` (int64) -- the length of each list's ``coarse_snr_max`` (0 if empty).
- ``coarse_snr_max`` (float64) -- the lists' ``coarse_snr_max`` arrays, concatenated.
- ``metadata_yaml`` -- a string: the yaml of the caller's dict of plain values (``{}`` if none).
- ``config_yaml``, ``xengine_metadata_yaml`` -- strings (empty if absent).
- ``ichunk_producer_start`` -- an int64 scalar (-1 if absent).
- ``provenance_yaml`` -- a string: the yaml of the provenance dict.

So list ``i`` holds the events ``list_size[:i].sum()`` to ``list_size[:i+1].sum()`` of each
member array.
"""

import operator
import os

import numpy as np
import yaml

from .pirate_pybind11 import FrbEventList
from .provenance import file_provenance


_FORMAT_VERSION = 2

# The standard metadata entries (see the module docstring), which read_event_lists() adds to the
# caller's dict, and which the caller's dict therefore can't use.
_STANDARD_KEYS = ('config_yaml', 'xengine_metadata_yaml', 'ichunk_producer_start', 'provenance')

# The per-event array members of FrbEventList, which the file saves. If FrbEventList gets a new
# per-event member (include/pirate/FrbEventList.hpp), it must be added here too: the round-trip
# test (tests/test_event_file.py) checks that this list is complete.
_EVENT_MEMBERS = ('beam_ids', 'fpga_timestamps', 'dms', 'snrs', 'rfi_probs', 'widths_ms',
                  'subband_freqs_lo_MHz', 'subband_freqs_hi_MHz', 'tree_indices')

_LIST_ARRAYS = ('list_size', 'list_ichunk', 'list_ibeam_start', 'list_ibeam_end', 'list_ncsm')


def write_event_lists(filename, lists, metadata=None, *, config_yaml=None, xengine_metadata_yaml=None,
                      ichunk_producer_start=None):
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
        and returned by ``read_event_lists()``. None means ``{}``. Its keys can't be those of
        the standard entries (the next three arguments, and ``provenance``).
    config_yaml : str or None
        The DedispersionConfig that produced the events, as ``config.to_yaml_string()``. Checked
        by parsing it.
    xengine_metadata_yaml : str or None
        The XEngineMetadata, as ``xmd.to_yaml_string()``. Checked by parsing it, and against the
        lists: each coverage's beam range must lie within its ``beam_ids``, and each event's beam
        id must be one of them.
    ichunk_producer_start : int or None
        The absolute chunk at which the dedisperser started (>= 0).

    The writer adds the ``provenance`` entry itself.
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
    taken = [k for k in _STANDARD_KEYS if k in metadata]
    if taken:
        raise ValueError(f"write_event_lists({filename!r}): metadata can't use the standard key(s)"
                         f" {', '.join(taken)} (pass config_yaml, xengine_metadata_yaml and"
                         f" ichunk_producer_start as arguments; provenance is added by the writer)")

    _check_config_yaml(filename, config_yaml)
    _check_xengine_metadata_yaml(filename, xengine_metadata_yaml, lists)

    if ichunk_producer_start is not None:
        if isinstance(ichunk_producer_start, (bool, np.bool_)):
            raise TypeError(f'write_event_lists({filename!r}): ichunk_producer_start must be an int, got a bool')
        ichunk_producer_start = operator.index(ichunk_producer_start)
        if ichunk_producer_start < 0:
            raise ValueError(f'write_event_lists({filename!r}): ichunk_producer_start must be >= 0,'
                             f' got {ichunk_producer_start}')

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
    arrays['config_yaml'] = np.array(config_yaml or '')
    arrays['xengine_metadata_yaml'] = np.array(xengine_metadata_yaml or '')
    arrays['ichunk_producer_start'] = np.int64(-1 if (ichunk_producer_start is None) else ichunk_producer_start)
    arrays['provenance_yaml'] = np.array(yaml.safe_dump(file_provenance()))

    # np.savez() appends '.npz' to a filename that lacks it, but not when given a file object.
    tmp = filename + '.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, filename)


def read_event_lists(filename):
    """Read an event file written by ``write_event_lists()``.

    Returns ``(lists, metadata)``: a list of FrbEventLists, equal (``==``) to the ones written,
    and the metadata: the caller's dict, plus the four standard entries (see the module
    docstring). ``config_yaml``, ``xengine_metadata_yaml`` and ``ichunk_producer_start`` are None
    if they were not given; ``provenance`` is a dict.

    Raises ValueError, naming the file, if the file is inconsistent (a missing array, an
    unknown ``format_version``, array lengths that don't add up, a wrong dtype, or invalid
    coverage).
    """

    def bad(msg):
        return ValueError(f'read_event_lists({filename!r}): {msg}')

    with np.load(filename, allow_pickle=False) as d:
        required = (('format_version', 'coarse_snr_max', 'metadata_yaml', 'config_yaml', 'xengine_metadata_yaml',
                     'ichunk_producer_start', 'provenance_yaml') + _EVENT_MEMBERS + _LIST_ARRAYS)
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

    def load_dict(k):
        x = a[k]
        if (x.shape != ()) or (x.dtype.kind != 'U'):
            raise bad(f"'{k}' must be a string, got dtype {x.dtype} and shape {x.shape}")
        try:
            d = yaml.safe_load(str(x))
        except yaml.YAMLError as e:
            raise bad(f"'{k}' is not valid yaml ({e})") from e
        if not isinstance(d, dict):
            raise bad(f"'{k}' must hold a dict, got {type(d).__name__}")
        return d

    metadata = load_dict('metadata_yaml')
    if any(k in metadata for k in _STANDARD_KEYS):
        raise bad(f"'metadata_yaml' uses a standard key ({', '.join(k for k in _STANDARD_KEYS if k in metadata)})")

    for k in ('config_yaml', 'xengine_metadata_yaml'):
        if (a[k].shape != ()) or (a[k].dtype.kind != 'U'):
            raise bad(f"'{k}' must be a string, got dtype {a[k].dtype} and shape {a[k].shape}")
        metadata[k] = str(a[k]) or None

    x = a['ichunk_producer_start']
    if (x.shape != ()) or (x.dtype != np.int64) or (int(x) < -1):
        raise bad(f"'ichunk_producer_start' must be an int64 scalar >= -1, got {x!r}")
    metadata['ichunk_producer_start'] = int(x) if (int(x) >= 0) else None

    metadata['provenance'] = load_dict('provenance_yaml')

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


def _check_config_yaml(filename, config_yaml):
    # The writer's check of its config_yaml argument: a string that parses as a DedispersionConfig.
    if config_yaml is None:
        return
    if not isinstance(config_yaml, str):
        raise TypeError(f'write_event_lists({filename!r}): config_yaml must be a str, got {type(config_yaml).__name__}')

    from .pirate_pybind11 import DedispersionConfig
    try:
        DedispersionConfig.from_yaml_string(config_yaml)
    except Exception as e:
        raise ValueError(f'write_event_lists({filename!r}): config_yaml is not a DedispersionConfig ({e})') from e


def _check_xengine_metadata_yaml(filename, xengine_metadata_yaml, lists):
    # The writer's check of its xengine_metadata_yaml argument: a string that parses as an
    # XEngineMetadata, whose beam_ids cover every list's coverage and every event's beam id.
    if xengine_metadata_yaml is None:
        return
    if not isinstance(xengine_metadata_yaml, str):
        raise TypeError(f'write_event_lists({filename!r}): xengine_metadata_yaml must be a str,'
                        f' got {type(xengine_metadata_yaml).__name__}')

    from .pirate_pybind11 import XEngineMetadata
    try:
        xmd = XEngineMetadata.from_yaml_string(xengine_metadata_yaml)
    except Exception as e:
        raise ValueError(f'write_event_lists({filename!r}): xengine_metadata_yaml is not an XEngineMetadata ({e})') from e

    beam_ids = np.asarray(list(xmd.beam_ids), dtype=np.int64)
    for (i, ev) in enumerate(lists):
        if ev.has_coverage() and (ev.ibeam_end > beam_ids.size):
            raise ValueError(f'write_event_lists({filename!r}): lists[{i}] covers beams [{ev.ibeam_start},'
                             f' {ev.ibeam_end}), but xengine_metadata_yaml has {beam_ids.size} beams')
        bad = ~np.isin(ev.beam_ids, beam_ids)
        if np.any(bad):
            raise ValueError(f'write_event_lists({filename!r}): lists[{i}] has beam id {int(ev.beam_ids[bad][0])},'
                             f' which is not in xengine_metadata_yaml\'s beam_ids')
