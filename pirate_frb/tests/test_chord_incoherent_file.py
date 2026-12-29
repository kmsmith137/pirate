"""
Tests of ChordIncoherentFile, the reader for CHORD incoherent-beam power files.

The class is pirate_frb.ChordIncoherentFile, and the tests are run via 'test --chord'.

One call of test_chord_incoherent_file() runs three random cases, on small files that
write_test_file() writes in the real format (the attributes and their HDF5 types, the chunking
and the compression of kotekan's files), in a temporary directory:

  - a round trip: a random shape, channel ids, times and data (with a random fraction of zeros),
    then every attribute, and read() over random ranges;
  - validation: valid files, each with one random corruption from a list that covers every
    header check, which must raise a ValueError naming the file and the attribute; plus bad
    read() ranges and mask versions (in the round trip);
  - find_segments(): random files in random segments (with gaps and F-engine restarts), spread
    over subdirectories with shuffled names, which must come back as exactly those segments;
    sometimes with an overlap planted, which must raise.

h5py and hdf5plugin are optional packages of pirate_frb: without them, these tests are skipped
with one message.
"""

import os
import shutil
import tempfile

import numpy as np

from ..ChordIncoherentFile import ChordIncoherentFile, _h5py
from ..utils import atomic_print


_NS_PER_SAMPLE = 256 * 5120


def test_chord_incoherent_file(iteration=0):
    """One random case of each of the three tests (see the module docstring)."""

    try:
        _h5py()
    except ImportError:
        if iteration == 0:
            atomic_print('skipping the --chord tests: h5py/hdf5plugin not installed')
        return

    # Seeded from numpy's global RandomState (pinned by 'pirate_frb test --seed').
    rng = np.random.default_rng(np.random.randint(0, 2**31))
    tmpdir = tempfile.mkdtemp(prefix='pirate_test_chord_')
    try:
        rt = _test_round_trip(os.path.join(tmpdir, 'rt.h5'), rng)
        bad = _test_validation(tmpdir, rng)
        seg = _test_find_segments(os.path.join(tmpdir, 'seg'), rng)
        atomic_print(f'test_chord_incoherent_file({iteration}): round trip {rt}; corruptions: {bad};'
                     f' find_segments: {seg}')
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


####################################################################################################
#
# The file writer. Also used by the real-data check, which compares its output with a real file.


def default_spec(rng, *, nfreq, ntime, cf0=1536, fpga_seq_num=None, time_nsec=None, gps=True, data=None):
    """A dict describing a valid file, for write_test_file().

    It holds the dataset's name, dtype, shape and data (None leaves it unwritten, i.e. all zeros),
    and its attributes, with the HDF5 types of kotekan's files. Tests corrupt a file by editing the
    dict before writing it."""

    h5py = _h5py()
    if fpga_seq_num is None:
        fpga_seq_num = int(rng.integers(0, 2**47))
    if time_nsec is None:
        time_nsec = int(rng.integers(16 * 10**17, 20 * 10**17))
    attrs = {
        'chord_metadata_version': np.array([2, 0], dtype=np.int32),
        'coarse_freq': np.arange(cf0, cf0 + nfreq, dtype=np.int32),
        'dim_names': np.array(['Trfi', 'F'], dtype=h5py.string_dtype()),
        'dim_scalings': np.array([256, 1], dtype=np.int64),
        'dish_grid_indices': np.zeros((64, 2), dtype=np.int64),
        'feed_positions_m': np.zeros((64, 3)),
        'feed_separation_x_m': np.float64(6.3),
        'feed_separation_y_m': np.float64(8.5),
        'fpga_seq_num': np.int64(fpga_seq_num),
        'fpga_seq_time_nsec': np.int64(time_nsec),
        'gps_time_enabled': np.bool_(gps),          # h5py writes it as HDF5's enum {FALSE, TRUE}, as kotekan does
        'grid_orientation': np.eye(3),
        'grid_size_x': np.uint64(8),
        'grid_size_y': np.uint64(12),
        'itrs_lat_deg': np.float64(49.3208),
        'itrs_lon_deg': np.float64(-119.621),
        'name': 'incoherent_beam_power',            # a python str is written as a variable-length UTF-8 string
        'num_dishes': np.uint64(64),
        'num_polarizations': np.uint64(2),
        'seq_length_nsec': np.uint64(5120),
        'telescope_name': 'CHORDTelescope',
        'time_downsampling_fpga': np.int64(256),
        'type': 'uint16',
    }
    return {'dset_name': 'power', 'group_instead': False, 'dtype': '<u2', 'shape': (ntime, nfreq),
            'data': data, 'attrs': attrs}


def write_test_file(path, spec):
    """Writes the file described by 'spec' (see default_spec()), compressed as kotekan does.

    The compression is chunks of 256 rows by all channels, bitshuffle with zstd level 9."""

    h5py = _h5py()
    import hdf5plugin
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, 'w') as f:
        if spec['group_instead']:
            f.create_group('power')
        shape = spec['shape']
        if len(shape) == 2:
            kw = {'maxshape': (None, shape[1]), 'chunks': (256, shape[1])}
        else:
            kw = {'chunks': True}
        d = f.create_dataset(spec['dset_name'], shape=shape, dtype=spec['dtype'],
                             **kw, **hdf5plugin.Bitshuffle(cname='zstd', clevel=9))
        if spec['data'] is not None:
            d[...] = spec['data']
        for (k, v) in spec['attrs'].items():
            d.attrs[k] = v


####################################################################################################
#
# The round trip


def _test_round_trip(path, rng):
    nfreq = int(rng.integers(1, 601))
    # Sometimes whole 256-row chunks, as in a full file; usually not.
    ntime = 256 * int(rng.integers(1, 12)) if (rng.uniform() < 0.3) else int(rng.integers(1, 3001))
    cf0 = int(rng.integers(0, 10001))
    gps = bool(rng.integers(2))

    # Uniform values, zeroed (0 = missing) with a random probability that is sometimes 0 and
    # sometimes 1.
    data = rng.integers(0, 65536, size=(ntime, nfreq), dtype=np.uint16)
    p_keep = np.clip(rng.uniform(-0.1, 1.2), 0, 1)
    data *= (rng.uniform(size=data.shape) < p_keep)

    spec = default_spec(rng, nfreq=nfreq, ntime=ntime, cf0=cf0, gps=gps, data=data)
    write_test_file(path, spec)
    (seq, tns) = (int(spec['attrs']['fpga_seq_num']), int(spec['attrs']['fpga_seq_time_nsec']))

    f = ChordIncoherentFile(path)
    assert f.filename == os.path.abspath(path)
    assert (type(f.ntime), type(f.nfreq)) == (int, int)
    assert (f.ntime, f.nfreq) == (ntime, nfreq)
    assert f.coarse_freq.dtype == np.int64
    assert np.array_equal(f.coarse_freq, np.arange(cf0, cf0 + nfreq))
    assert f.freq_mhz.dtype == np.float64
    assert np.array_equal(f.freq_mhz, np.arange(cf0, cf0 + nfreq) * (3200 / 16384))
    assert (type(f.fpga_seq_num), type(f.fpga_seq_end), type(f.time_nsec)) == (int, int, int)
    assert f.fpga_seq_num == seq
    assert f.fpga_seq_end == seq + 256 * ntime
    assert f.time_nsec == tns
    assert type(f.unix_time) is float
    assert abs(f.unix_time - tns * 1e-9) < 1e-6
    assert f.gps_time_enabled is gps
    assert f.attrs['num_dishes'] == 64

    # The class constants, against each other and kotekan's CHORDTelescope (3200 MHz, FFT 16384).
    C = ChordIncoherentFile
    assert (C.fpga_ticks_per_sample, C.fpga_tick_nsec) == (256, 5120)
    assert C.sample_time_ms == C.fpga_ticks_per_sample * C.fpga_tick_nsec / 1e6
    assert C.channel_width_mhz == 3200 / 16384

    m = f.kotekan_channel_mask(1)
    assert (m.dtype, m.shape) == (np.dtype(bool), (nfreq,))

    # read(): the defaults, and random ranges, including empty ones.
    ranges = [(), (int(rng.integers(0, ntime + 1)),)]
    for _ in range(4):
        (a, b) = sorted(int(x) for x in rng.integers(0, ntime + 1, size=2))
        ranges.append((a, a) if (rng.uniform() < 0.2) else (a, b))
    for r in ranges:
        x = f.read(*r)
        (it0, it1) = r + (0, ntime)[len(r):]     # with read()'s defaults filled in
        want = data[it0:it1]
        assert (type(x), x.dtype, x.shape) == (np.ndarray, np.dtype('<u2'), want.shape), (r, x.shape)
        assert np.array_equal(x, want), r

    # Bad ranges.
    for (it0, it1) in [(-1, None), (0, ntime + 1), (ntime + 1, None), (int(rng.integers(1, ntime + 1)), 0)]:
        _expect(ValueError, f.read, it0, it1)

    # Any mask version other than 1.
    for v in (0, 2, -1, True, None, '1', 1.5):
        _expect(ValueError, f.kotekan_channel_mask, v)

    # close(), directly or by a 'with' block; twice is harmless.
    if rng.integers(2):
        f.close()
    else:
        with f:
            pass
    f.close()
    _expect(Exception, f.read)
    assert f.ntime == ntime     # the plain attributes survive

    return f'(ntime={ntime}, nfreq={nfreq}, zero fraction {np.mean(data == 0):.2f})'


####################################################################################################
#
# Validation: one random corruption per call


def _corruptions(spec, rng):
    """The list of (attribute named in the error message, function that corrupts 'spec')."""

    attrs = spec['attrs']
    (ntime, nfreq) = spec['shape']
    str_dtype = _h5py().string_dtype()

    def setter(key, *bad_values):
        # Deletes the attribute, or sets one of the bad values.
        def f():
            k = int(rng.integers(len(bad_values) + 1))
            if k == len(bad_values):
                del attrs[key]
            else:
                attrs[key] = bad_values[k]
        return f

    def no_dataset():
        if rng.integers(2):
            spec['dset_name'] = 'powr'
        else:
            (spec['dset_name'], spec['group_instead']) = ('powr', True)

    def bad_dtype():
        spec['dtype'] = ['<i2', '>u2', '<u4', '<f4', 'u1'][int(rng.integers(5))]

    def bad_shape():
        spec['shape'] = [(ntime * nfreq,), (ntime, nfreq, 1), (0, nfreq)][int(rng.integers(3))]

    def bad_nfreq():
        attrs['coarse_freq'] = np.arange(nfreq + 1 + int(rng.integers(3)), dtype=np.int32) + 1536
        if (nfreq > 1) and rng.integers(2):
            attrs['coarse_freq'] = attrs['coarse_freq'][:nfreq - 1]

    def bad_coarse_freq_order():
        # Not contiguous, or descending (or, with one channel, not an integer).
        cf = attrs['coarse_freq']
        if nfreq == 1:
            attrs['coarse_freq'] = cf.astype(np.float64)
        elif rng.integers(2):
            attrs['coarse_freq'] = cf[::-1].copy()
        else:
            gap = cf.copy()
            gap[int(rng.integers(1, nfreq)):] += 1 + int(rng.integers(3))
            attrs['coarse_freq'] = gap

    bad_coarse_freq_type = setter('coarse_freq', attrs['coarse_freq'].astype(np.float64),
                                  attrs['coarse_freq'].reshape((nfreq, 1)))

    return [
        ('power', no_dataset),
        ('power', bad_dtype),
        ('power', bad_shape),
        ('coarse_freq', bad_nfreq),
        ('coarse_freq', bad_coarse_freq_order),
        ('coarse_freq', bad_coarse_freq_type),
        ('chord_metadata_version', setter('chord_metadata_version', np.array([2, 1], np.int32),
                                          np.array([3, 0], np.int32), np.array([2], np.int32))),
        ('name', setter('name', 'incoherent_beam_powr', 'power')),
        ('type', setter('type', 'uint32', 'int16')),
        ('dim_names', setter('dim_names', np.array(['F', 'Trfi'], dtype=str_dtype),
                                    np.array(['T', 'F'], dtype=str_dtype), 'Trfi')),
        ('dim_scalings', setter('dim_scalings', np.array([1, 256]), np.array([128, 1]), np.array([256]))),
        ('time_downsampling_fpga', setter('time_downsampling_fpga', np.int64(128), np.int64(512))),
        ('seq_length_nsec', setter('seq_length_nsec', np.uint64(2560), np.uint64(5121))),
        ('telescope_name', setter('telescope_name', 'CHIMETelescope')),
        ('fpga_seq_num', setter('fpga_seq_num', np.float64(1.0e9), np.array([1, 2]), 'x')),
        ('fpga_seq_time_nsec', setter('fpga_seq_time_nsec', np.float64(1.8e18), np.array([1, 2]), 'x')),
        ('gps_time_enabled', setter('gps_time_enabled', 'TRUE', np.array([True, False]))),
    ]


def _test_validation(dirname, rng):
    # Three files, each with one corruption: the files are tiny, and three per call make even
    # a rare corruption (e.g. a descending coarse_freq) near-certain in a 100-iteration run.
    keys = []
    for j in range(3):
        path = os.path.join(dirname, f'val{j}.h5')
        nfreq = int(rng.integers(1, 65))
        ntime = int(rng.integers(1, 301))
        spec = default_spec(rng, nfreq=nfreq, ntime=ntime)
        corruptions = _corruptions(spec, rng)
        (key, corrupt) = corruptions[int(rng.integers(len(corruptions)))]
        corrupt()
        write_test_file(path, spec)

        e = _expect(ValueError, ChordIncoherentFile, path)
        assert os.path.abspath(path) in str(e), str(e)
        assert f"'{key}'" in str(e), (key, str(e))
        keys.append(key)
    return ', '.join(keys)


####################################################################################################
#
# find_segments()


def _test_find_segments(dirname, rng):
    # The time line: a list of (fpga_seq_num, time_nsec, ntime, starts_a_segment), one per file,
    # in time order. Within one F-engine run, time_nsec = 5120 * fpga_seq_num + offset.
    nfiles = int(rng.integers(0, 9))
    nfreq = int(rng.integers(1, 17))
    files = []
    (seq, offset) = (int(rng.integers(0, 2**40)), int(rng.integers(16 * 10**17, 18 * 10**17)))
    kinds = []
    for j in range(nfiles):
        ntime = 256 * int(rng.integers(1, 4)) if (rng.uniform() < 0.3) else int(rng.integers(1, 601))
        if j == 0:
            new = True
        else:
            (pseq, ptime, pnt, _) = files[-1]
            (end_seq, end_time) = (pseq + 256 * pnt, ptime + _NS_PER_SAMPLE * pnt)
            u = rng.uniform()
            if u < 0.35:
                # Abuts in both clocks.
                (new, kind) = (False, 'abut')
                seq = end_seq
            elif u < 0.45:
                # The documented rule: either clock abutting continues the segment. Here the
                # counter abuts, and the UNIX time jumps forward.
                (new, kind) = (False, 'abut_seq')
                seq = end_seq
                offset += int(rng.integers(1, 10**10))
            elif u < 0.55:
                # Here the UNIX time abuts, and the counter restarts.
                (new, kind) = (False, 'abut_time')
                seq = _restarted_counter(rng, end_seq)
                offset = end_time - 5120 * seq
            elif u < 0.8:
                # A gap, in the same F-engine run.
                (new, kind) = (True, 'gap')
                seq = end_seq + int(rng.integers(1, 10**8))
            else:
                # A gap, and an F-engine restart: the counter restarts from a small value, so a
                # later file can have a smaller fpga_seq_num.
                (new, kind) = (True, 'restart')
                gap_ns = int(rng.integers(1, 10**11))
                seq = _restarted_counter(rng, end_seq)
                offset = end_time + gap_ns - 5120 * seq
            kinds.append(kind)
        files.append((seq, 5120 * seq + offset, ntime, new))

    # Sometimes, an extra file that starts inside a random file (in the same F-engine run).
    overlap = (nfiles > 0) and (rng.uniform() < 0.2)
    if overlap:
        (s, t, nt, _) = files[int(rng.integers(nfiles))]
        d = int(rng.integers(0, 256 * nt))
        files.append((s + d, t + 5120 * d, int(rng.integers(1, 601)), None))

    # Random names (so that alphabetical order is not time order), in random subdirectories.
    names = rng.choice(10**8, size=len(files), replace=False)
    subdirs = ['', 'a', 'b', os.path.join('a', 'c')]
    paths = []
    for (j, (s, t, nt, _)) in enumerate(files):
        p = os.path.join(dirname, subdirs[int(rng.integers(len(subdirs)))], f'power.{names[j]:08d}.h5')
        write_test_file(p, default_spec(rng, nfreq=nfreq, ntime=nt, fpga_seq_num=s, time_nsec=t))
        paths.append(p)

    # Files that find_segments() must ignore, when it is given the directory (invalid files, so
    # that reading one fails).
    os.makedirs(dirname, exist_ok=True)
    for name in ('cutout.00000000.h5', 'power.00000000.txt', 'notes.txt'):
        if rng.integers(2):
            with open(os.path.join(dirname, name), 'w') as f:
                f.write('not an hdf5 file\n')

    if rng.integers(2):
        arg = dirname
    else:
        arg = [paths[j] for j in rng.permutation(len(paths))]

    if overlap:
        _expect(ValueError, ChordIncoherentFile.find_segments, arg)
        return f'{nfiles} files + an overlap (ValueError)'

    expected = []
    for (p, (s, t, nt, new)) in zip(paths, files):
        if new:
            expected.append([])
        expected[-1].append(os.path.abspath(p))
    got = ChordIncoherentFile.find_segments(arg)
    assert got == expected, (got, expected, kinds)

    # A str must be a directory.
    if paths and (rng.uniform() < 0.1):
        _expect(ValueError, ChordIncoherentFile.find_segments, paths[0])

    return f'{nfiles} files in {len(expected)} segments ({", ".join(kinds) or "-"})'


def _restarted_counter(rng, avoid):
    """A counter value after an F-engine restart: small, and not equal to 'avoid'."""
    while True:
        s = int(rng.integers(0, 10**9))
        if s != avoid:
            return s


def _expect(exc_type, f, *args, **kwargs):
    """Calls f(*args, **kwargs), which must raise exc_type. Returns the exception."""
    try:
        f(*args, **kwargs)
    except exc_type as e:
        return e
    raise AssertionError(f'{getattr(f, "__name__", f)}() did not raise {exc_type.__name__}')
