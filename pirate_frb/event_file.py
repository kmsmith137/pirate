"""Event files: a sequence of FrbEventLists, saved and restored exactly.

``write_event_lists()`` writes one file, and ``read_event_lists()`` reads it back. The restored
lists compare ``==`` to the originals, coverage included. A typical use is an offline grouper
run: a grouper returns one FrbEventList per call, and the file keeps the whole sequence, in call
order, plus metadata.

The metadata has six standard entries, besides the caller's own dict:

- ``config_yaml`` (optional) -- the DedispersionConfig that produced the events
  (``to_yaml_string()``), whose ``grouper:`` block names the grouper that made them. It says
  what each ``tree_indices`` value means.
- ``xengine_metadata_yaml`` (optional) -- the XEngineMetadata (``to_yaml_string()``), if there
  is one (CHIME data has none).
- ``coverage_beam_ids`` (optional, but present if any list has coverage) -- the beams that a
  list's coverage refers to: coverage holds beam *indices*, and index ``k`` is beam id
  ``coverage_beam_ids[k]``. Every event's beam id is one of its list's covered beams (or, in a
  list without coverage, one of these). With X-engine metadata, it is the metadata's
  ``beam_ids``.
- ``timing`` (optional) -- a dict with the ints ``seq_per_frb_time_sample``, ``dt_ns_per_seq`` and
  ``unix_ns_at_seq_0``, which convert ``fpga_timestamps`` to times (as in snrmap files). With
  X-engine metadata, it is the metadata's.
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

- ``format_version`` -- an int64 scalar, currently 3.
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
- ``coverage_beam_ids`` -- int64, 1-d (empty if absent).
- ``timing_yaml`` -- a string: the yaml of the timing dict (empty if absent).
- ``ichunk_producer_start`` -- an int64 scalar (-1 if absent).
- ``provenance_yaml`` -- a string: the yaml of the provenance dict.

So list ``i`` holds the events ``list_size[:i].sum()`` to ``list_size[:i+1].sum()`` of each
member array. Version 2 files (without ``coverage_beam_ids`` and ``timing_yaml``) are still
read: the two entries come from their X-engine metadata, if any.
"""

import contextlib
import operator
import os

import numpy as np
import yaml

from .pirate_pybind11 import FrbEventList
from .provenance import file_provenance


_FORMAT_VERSION = 3
_READABLE_VERSIONS = (2, 3)

# The standard metadata entries (see the module docstring), which read_event_lists() adds to the
# caller's dict, and which the caller's dict therefore can't use.
_STANDARD_KEYS = ('config_yaml', 'xengine_metadata_yaml', 'coverage_beam_ids', 'timing', 'ichunk_producer_start',
                  'provenance')

# The keys of the 'timing' entry: the XEngineMetadata fields that convert FPGA counts to times.
_TIMING_KEYS = ('seq_per_frb_time_sample', 'dt_ns_per_seq', 'unix_ns_at_seq_0')

# The per-event array members of FrbEventList, which the file saves. If FrbEventList gets a new
# per-event member (include/pirate/FrbEventList.hpp), it must be added here too: the round-trip
# test (tests/test_event_file.py) checks that this list is complete.
_EVENT_MEMBERS = ('beam_ids', 'fpga_timestamps', 'dms', 'snrs', 'rfi_probs', 'widths_ms',
                  'subband_freqs_lo_MHz', 'subband_freqs_hi_MHz', 'tree_indices')

_LIST_ARRAYS = ('list_size', 'list_ichunk', 'list_ibeam_start', 'list_ibeam_end', 'list_ncsm')


def write_event_lists(filename, lists, metadata=None, *, config_yaml=None, xengine_metadata_yaml=None,
                      coverage_beam_ids=None, timing=None, ichunk_producer_start=None):
    """Write a sequence of FrbEventLists to an event file (see the module docstring).

    The file is written under a temporary name (``filename + '.tmp'``), then renamed, so a crash
    never leaves a half-written file under ``filename``. The name is used as given (numpy's
    ``.npz`` suffix is not added).

    Parameters
    ----------
    filename : str or path-like
        The file to write (overwritten if it exists).
    lists : sequence of FrbEventList
        The lists, in order. Each must pass ``check()``. Lists without coverage are allowed.
    metadata : dict or None
        Plain values (str, int, float, bool, None, and lists and dicts of them), saved as yaml
        and returned by ``read_event_lists()``. None means ``{}``. Its keys can't be those of
        the standard entries (the keyword arguments, and ``provenance``).
    config_yaml : str or None
        The DedispersionConfig that produced the events, as ``config.to_yaml_string()``. Checked
        by parsing it.
    xengine_metadata_yaml : str or None
        The XEngineMetadata, as ``xmd.to_yaml_string()``. Checked by parsing it. If given, it
        supplies ``coverage_beam_ids`` and ``timing`` (which, if also given, must agree with it).
    coverage_beam_ids : sequence of int, or None
        The beam ids that coverage indices refer to (distinct). Each list's coverage must lie
        within it, and each event's beam id must be in it (for a list with coverage, in the
        list's own range). Required (or ``xengine_metadata_yaml``, which supplies it) if any list
        has coverage.
    timing : dict or None
        ``seq_per_frb_time_sample``, ``dt_ns_per_seq`` and ``unix_ns_at_seq_0`` (ints > 0, as in
        XEngineMetadata).
    ichunk_producer_start : int or None
        The absolute chunk at which the dedisperser started (>= 0).

    The writer adds the ``provenance`` entry itself. If the write fails (or is interrupted),
    ``filename + '.tmp'`` is deleted.
    """

    filename = os.fspath(filename)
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
                         f" {', '.join(taken)} (pass the standard entries as keyword arguments;"
                         f" provenance is added by the writer)")

    who = f'write_event_lists({filename!r})'
    _check_config_yaml(filename, config_yaml)
    if coverage_beam_ids is not None:
        coverage_beam_ids = _check_coverage_beam_ids(who, coverage_beam_ids)
    if timing is not None:
        timing = _check_timing(who, timing)

    xmd = _parse_xengine_metadata_yaml(filename, xengine_metadata_yaml)
    if xmd is not None:
        (xmd_beam_ids, xmd_timing) = _from_xengine_metadata(xmd)
        if (coverage_beam_ids is not None) and not np.array_equal(coverage_beam_ids, xmd_beam_ids):
            raise ValueError(f'write_event_lists({filename!r}): coverage_beam_ids {list(coverage_beam_ids)} differs from'
                             f' the beam_ids of xengine_metadata_yaml, {list(xmd_beam_ids)}')
        if (timing is not None) and (timing != xmd_timing):
            raise ValueError(f'write_event_lists({filename!r}): timing {timing} differs from the timing of'
                             f' xengine_metadata_yaml, {xmd_timing}')
        (coverage_beam_ids, timing) = (xmd_beam_ids, xmd_timing)

    if coverage_beam_ids is not None:
        _check_lists_against_beams(lists, coverage_beam_ids, lambda msg: ValueError(f'{who}: {msg}'))
    elif any(ev.has_coverage() for ev in lists):
        # Coverage holds beam indices, which mean nothing without the beam ids.
        raise ValueError(f'{who}: some lists have coverage, which needs the beam ids that it refers to'
                         f' (coverage_beam_ids or xengine_metadata_yaml)')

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
    arrays['coverage_beam_ids'] = np.zeros(0, dtype=np.int64) if (coverage_beam_ids is None) else coverage_beam_ids
    arrays['timing_yaml'] = np.array('' if (timing is None) else yaml.safe_dump(timing))
    arrays['ichunk_producer_start'] = np.int64(-1 if (ichunk_producer_start is None) else ichunk_producer_start)
    arrays['provenance_yaml'] = np.array(yaml.safe_dump(file_provenance()))

    # np.savez() appends '.npz' to a filename that lacks it, but not when given a file object.
    # A leftover '.tmp' would make the offline tools refuse the same name next time (see
    # run_offline_grouper.check_event_file_path()), so it is deleted on any failure.
    tmp = filename + '.tmp'
    try:
        with open(tmp, 'wb') as f:
            np.savez(f, **arrays)
        os.replace(tmp, filename)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def read_event_lists(filename):
    """Read an event file written by ``write_event_lists()``.

    Returns ``(lists, metadata)``: a list of FrbEventLists, equal (``==``) to the ones written,
    and the metadata: the caller's dict, plus the six standard entries (see the module
    docstring). ``config_yaml``, ``xengine_metadata_yaml``, ``coverage_beam_ids`` (a list of
    ints), ``timing`` (a dict) and ``ichunk_producer_start`` are None if absent; ``provenance``
    is a dict. Reads format versions 2 and 3.

    Raises ValueError, naming the file, if the file is inconsistent (a missing array, an
    unknown ``format_version``, array lengths that don't add up, a wrong dtype, or invalid
    coverage).
    """

    filename = os.fspath(filename)

    def bad(msg):
        return ValueError(f'read_event_lists({filename!r}): {msg}')

    with np.load(filename, allow_pickle=False) as d:
        if 'format_version' not in d.files:
            raise bad('missing array(s) format_version')
        v = d['format_version']
        if (v.shape != ()) or (v.dtype != np.int64) or (int(v) not in _READABLE_VERSIONS):
            raise bad(f'expected format_version {" or ".join(map(str, _READABLE_VERSIONS))} (an int64 scalar), got {v!r}')
        version = int(v)

        required = (('coarse_snr_max', 'metadata_yaml', 'config_yaml', 'xengine_metadata_yaml',
                     'ichunk_producer_start', 'provenance_yaml') + _EVENT_MEMBERS + _LIST_ARRAYS)
        if version >= 3:
            required += ('coverage_beam_ids', 'timing_yaml')
        missing = [k for k in required if k not in d.files]
        if missing:
            raise bad(f"missing array(s) {', '.join(missing)}")
        a = {k: d[k] for k in required}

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

    def load_string(k):
        if (a[k].shape != ()) or (a[k].dtype.kind != 'U'):
            raise bad(f"'{k}' must be a string, got dtype {a[k].dtype} and shape {a[k].shape}")
        return str(a[k])

    def load_dict(k):
        try:
            d = yaml.safe_load(load_string(k))
        except yaml.YAMLError as e:
            raise bad(f"'{k}' is not valid yaml ({e})") from e
        if not isinstance(d, dict):
            raise bad(f"'{k}' must hold a dict, got {type(d).__name__}")
        return d

    metadata = load_dict('metadata_yaml')
    if any(k in metadata for k in _STANDARD_KEYS):
        raise bad(f"'metadata_yaml' uses a standard key ({', '.join(k for k in _STANDARD_KEYS if k in metadata)})")

    for k in ('config_yaml', 'xengine_metadata_yaml'):
        metadata[k] = load_string(k) or None

    if version >= 3:
        x = a['coverage_beam_ids']
        if (x.ndim != 1) or (x.dtype != np.int64):
            raise bad(f"'coverage_beam_ids' must be a 1-d int64 array, got dtype {x.dtype} and shape {x.shape}")
        metadata['coverage_beam_ids'] = [int(b) for b in x] if (x.size > 0) else None
        metadata['timing'] = load_dict('timing_yaml') if load_string('timing_yaml') else None
        who = f'read_event_lists({filename!r})'
        try:
            if metadata['coverage_beam_ids'] is not None:
                _check_coverage_beam_ids(who, metadata['coverage_beam_ids'])
            if metadata['timing'] is not None:
                _check_timing(who, metadata['timing'])
        except TypeError as e:
            raise ValueError(str(e)) from e
    else:
        # Version 2: the two entries come from the X-engine metadata, if any.
        (metadata['coverage_beam_ids'], metadata['timing']) = (None, None)
        if metadata['xengine_metadata_yaml'] is not None:
            from .pirate_pybind11 import XEngineMetadata
            try:
                xmd = XEngineMetadata.from_yaml_string(metadata['xengine_metadata_yaml'])
            except Exception as e:
                raise bad(f"'xengine_metadata_yaml' is not an XEngineMetadata ({e})") from e
            (ids, metadata['timing']) = _from_xengine_metadata(xmd)
            metadata['coverage_beam_ids'] = [int(b) for b in ids]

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

    if metadata['coverage_beam_ids'] is not None:
        _check_lists_against_beams(lists, np.asarray(metadata['coverage_beam_ids'], dtype=np.int64), bad)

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


def _parse_xengine_metadata_yaml(filename, xengine_metadata_yaml):
    # The writer's check of its xengine_metadata_yaml argument: None, or a string that parses as
    # an XEngineMetadata, which is returned.
    if xengine_metadata_yaml is None:
        return None
    if not isinstance(xengine_metadata_yaml, str):
        raise TypeError(f'write_event_lists({filename!r}): xengine_metadata_yaml must be a str,'
                        f' got {type(xengine_metadata_yaml).__name__}')

    from .pirate_pybind11 import XEngineMetadata
    try:
        return XEngineMetadata.from_yaml_string(xengine_metadata_yaml)
    except Exception as e:
        raise ValueError(f'write_event_lists({filename!r}): xengine_metadata_yaml is not an XEngineMetadata ({e})') from e


def _from_xengine_metadata(xmd):
    # The coverage_beam_ids (int64 array) and timing (dict) of an XEngineMetadata.
    return (np.asarray(list(xmd.beam_ids), dtype=np.int64), {k: int(getattr(xmd, k)) for k in _TIMING_KEYS})


def _check_coverage_beam_ids(who, coverage_beam_ids):
    # Returns the beam ids as a 1-d int64 array, after checking that they are distinct ints (and at
    # least one). 'who' starts the error messages, e.g. "write_event_lists('x.npz')".
    x = np.asarray(coverage_beam_ids)
    if (x.ndim != 1) or (x.size == 0) or (x.dtype.kind not in 'iu'):
        raise TypeError(f'{who}: coverage_beam_ids must be a non-empty 1-d sequence of ints, got {coverage_beam_ids!r}')
    x = x.astype(np.int64)
    if np.unique(x).size != x.size:
        raise ValueError(f'{who}: coverage_beam_ids has repeated beam ids: {list(x)}')
    return x


def _check_timing(who, timing):
    # Returns the timing as a dict of python ints, after checking its keys and values. 'who' starts
    # the error messages.
    if (not isinstance(timing, dict)) or (set(timing) != set(_TIMING_KEYS)):
        raise ValueError(f"{who}: timing must be a dict with the keys {', '.join(_TIMING_KEYS)}, got {timing!r}")
    ret = {}
    for k in _TIMING_KEYS:
        v = timing[k]
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise TypeError(f'{who}: timing[{k!r}] must be an int, got {v!r}')
        ret[k] = int(v)
    if any(v <= 0 for v in ret.values()):
        raise ValueError(f'{who}: timing values must be > 0, got {timing}')
    return ret


def _check_lists_against_beams(lists, beam_ids, error):
    # Checks that every list's coverage lies within 'beam_ids' (an int64 array), and that every
    # event's beam id is one of the beam ids of its list's coverage (as FrbSifterClient requires),
    # or, for a list without coverage, one of 'beam_ids'. 'error(msg)' makes the exception to raise.
    for (i, ev) in enumerate(lists):
        if ev.has_coverage() and (ev.ibeam_end > beam_ids.size):
            raise error(f'lists[{i}] covers beams [{ev.ibeam_start}, {ev.ibeam_end}), but there are'
                        f' {beam_ids.size} beams (coverage_beam_ids)')
        allowed = beam_ids[ev.ibeam_start:ev.ibeam_end] if ev.has_coverage() else beam_ids
        bad = ~np.isin(ev.beam_ids, allowed)
        if np.any(bad):
            where = (f"its coverage's beams [{ev.ibeam_start}, {ev.ibeam_end})" if ev.has_coverage()
                     else 'the coverage_beam_ids')
            raise error(f'lists[{i}] has beam id {int(ev.beam_ids[bad][0])}, which is not one of {where}')
