"""
Tests of the snrmap file format, pirate_frb.SnrMapFile (run via 'test --snrmap').

One call of test_snrmap_file() is one random case: a random DedispersionConfig and random array
bytes (every bit pattern, NaNs included) written with SnrMapWriter, then:

  - read back with SnrMapFile: metadata, bitwise arrays, page alignment, decode(), the timing
    helpers and xengine_metadata();
  - read with python asdf (memmap, checksums, default schema validation, warnings as errors);
  - a partial read: after evicting the file from the page cache, reading a window of chunks
    must bring exactly the window's pages into memory (checked with mincore());
  - a flipped data byte, caught by SnrMapFile.verify() and by python asdf's checksums;
  - patched headers (format_version, argmax_token_encoding, the stored plan, a missing key) and
    truncation, each refused with a ValueError naming the file;
  - an interrupted write (exception, KeyboardInterrupt, a bad chunk, or too few chunks), which
    must leave no file;
  - the writer's refusals (an existing file, a concurrent writer, a chunk out of order, a file
    that appears before close(), a config whose sample time disagrees with the timing, X-engine
    metadata of another beam or with other timing), and a chunk refused for a bad array, then
    written again, which must give a file that verifies and reads back exactly.

The timing is drawn first, and the config's time_sample_ms set to match it (as the writer
requires); the X-engine metadata, when there is any, has the same timing.

The GPU is optional: it is used only to pass cupy arrays to SnrMapWriter.write_chunk().
"""

import ctypes
import functools
import gc
import mmap
import os
import re
import shutil
import socket
import sys
import tempfile
import warnings

import numpy as np

from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
from ..SnrMapFile import SnrMapFile, SnrMapWriter
from ..utils import atomic_print
from .grouper_utils import encode_token, make_xmd
from .utils import expect_raises


_PAGE = 4096


def test_snrmap_file(iteration=0):
    """One random case of the snrmap file format tests (see the module docstring)."""

    # python asdf is in both conda env files, so a missing asdf is an error, not a skip.
    import asdf

    # Seeded from numpy's global RandomState (pinned by 'pirate_frb test --seed'), never from
    # numpy's zero-argument default_rng(), which would make a failing draw unreplayable.
    rng = np.random.default_rng(np.random.randint(0, 2**31))
    tmpdir = tempfile.mkdtemp(prefix='pirate_test_snrmap_')

    try:
        case = _Case(rng)
        path = os.path.join(tmpdir, f"snrmap_beam{case.kw['beam_id']}_chunk{case.kw['ichunk_first']}.asdf")
        _write(path, case, rng)

        _check_read_back(path, case, rng)
        _check_python_asdf(asdf, path, case, rng)
        partial = _check_partial_read(path, case, rng)
        _check_corruption(asdf, tmpdir, path, case, rng)
        _check_refused_headers(tmpdir, path, case, rng)
        mode = _check_interrupted_write(tmpdir, case, rng)
        _check_writer_refusals(tmpdir, path, case, rng)

        atomic_print(f'test_snrmap_file({iteration}): ntrees={case.plan.ntrees},'
                     f' dtype={np.dtype(case.config.dtype).name}, nchunks={case.nchunks},'
                     f' {os.path.getsize(path)} bytes; partial read: {partial};'
                     f' interrupted write: {mode}')
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


class _Case:
    """A random config, writer arguments and array data.

    Attributes: config, plan, nchunks, kw (the SnrMapWriter keyword arguments), snr and tok (per
    tree, (nchunks, ndm_out, nt_out)), cells (per tree, the cell holding a valid token)."""

    def __init__(self, rng):
        # 1-9 trees, float16 and float32. Summed over trees, a median of about 1.5k cells and
        # at most about 250k per chunk, so a file is at most a few MB.
        self.config = DedispersionConfig.make_random(max_toplevel_rank=int(rng.integers(6, 11)),
                                                     gpu_valid=bool(rng.integers(2)))
        timing = {'seq_per_frb_time_sample': int(rng.integers(1, 513)), 'dt_ns_per_seq': int(rng.integers(1000, 10**4 + 1)),
                  'unix_ns_at_seq_0': int(rng.integers(0, 2 * 10**18 + 1))}
        self.config.time_sample_ms = timing['dt_ns_per_seq'] * timing['seq_per_frb_time_sample'] / 1.0e6
        self.plan = DedispersionPlan(self.config, mega_ringbuf=False, gpu_kernels=False)
        self.nchunks = int(rng.integers(1, 9))

        # ichunk_first is sometimes small, so that ichunk_producer_start = 0 (the clamp) occurs.
        ichunk_first = int(rng.integers(0, 4)) if (rng.uniform() < 0.25) else int(rng.integers(0, 10**6 + 1))
        beam_id = int(rng.integers(0, 1 << 16))
        self.kw = {
            'beam_id': beam_id,
            'ichunk_first': ichunk_first,
            'ichunk_producer_start': max(0, ichunk_first - int(rng.integers(0, 4))),
            **timing,
            'xengine_metadata_yaml': None,
            'input_path': None,
        }
        if rng.integers(2):       # else not given
            self.kw['pipeline_yaml'] = "# a comment: 1\nclass_name: ChimePipeline\n\n  - {class_name: RfiMaskPipeline}   # another\t'comment' \u00e9\n"
            self.kw['rfi_yaml'] = None if rng.integers(2) else 'class_name: RfiMaskPipeline\ntransforms: []'
        if rng.integers(2):
            self.kw['unix_ns_at_seq_0'] = max(self.kw['unix_ns_at_seq_0'], 1)
            self.kw['xengine_metadata_yaml'] = make_xmd(self.config, [beam_id], timing | {'unix_ns_at_seq_0': self.kw['unix_ns_at_seq_0']}).to_yaml_string()
        if rng.integers(2):
            self.kw['input_path'] = f'/data/acq_{int(rng.integers(1000))}'

        # Random bytes viewed as the dtype: every bit pattern, NaNs and infinities included. Per
        # tree, one valid token at a random cell, for the decode() check: Dcore 1 and profile p,
        # everything else 0, which decodes in any tree.
        snr_dt = np.dtype(self.config.dtype)
        (self.snr, self.tok, self.cells) = ([], [], [])
        for t in self.plan.trees:
            shape = (self.nchunks, int(t.ndm_out), int(t.nt_out))
            n = int(np.prod(shape))
            self.snr.append(np.frombuffer(rng.bytes(n * snr_dt.itemsize), dtype=snr_dt).reshape(shape))
            tok = np.frombuffer(rng.bytes(n * 4), dtype=np.uint32).reshape(shape).copy()
            cell = tuple(int(rng.integers(m)) for m in shape)
            tok[cell] = encode_token(dcore=1, p=int(rng.integers(int(t.nprofiles))))
            self.tok.append(tok)
            self.cells.append(cell)

    def chunk_arrays(self, c, rng):
        """Chunk c's arrays, as write_chunk() takes them.

        Each is randomly (1, ndm, nt) or (ndm, nt), and numpy or (half the time, if there is a GPU)
        cupy."""
        return ([_as_input(a[c], rng) for a in self.snr], [_as_input(a[c], rng) for a in self.tok])


@functools.lru_cache(maxsize=None)
def _have_gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _as_input(a, rng):
    if rng.integers(2):
        a = a[None]
    if _have_gpu() and rng.integers(2):
        import cupy
        a = cupy.asarray(a)
    return a


def _write(path, case, rng):
    with SnrMapWriter(path, case.config, case.nchunks, **case.kw) as w:
        for c in range(case.nchunks):
            w.write_chunk(*case.chunk_arrays(c, rng), ichunk=case.kw['ichunk_first'] + c)


def _bitwise_equal(a, b):
    (a, b) = (np.asarray(a), np.asarray(b))
    return (a.shape == b.shape) and (a.dtype == b.dtype) and np.array_equal(a.view(np.uint8), b.view(np.uint8))


def _check_read_back(path, case, rng):
    (kw, plan) = (case.kw, case.plan)
    assert not os.path.exists(path + '.tmp')
    r = SnrMapFile(path, verify=bool(rng.integers(2)))

    assert r.filename == os.path.abspath(path)
    assert (r.beam_id, r.ichunk_first, r.nchunks, r.ichunk_producer_start) == \
        (kw['beam_id'], kw['ichunk_first'], case.nchunks, kw['ichunk_producer_start'])
    assert r.timing == {k: kw[k] for k in ('seq_per_frb_time_sample', 'dt_ns_per_seq', 'unix_ns_at_seq_0')}
    assert r.xengine_metadata_yaml == kw['xengine_metadata_yaml']
    assert (r.pipeline_yaml, r.rfi_yaml) == (kw.get('pipeline_yaml'), kw.get('rfi_yaml'))

    # xengine_metadata(): the stored one, or one made up from the beam id and timing.
    xmd = r.xengine_metadata()
    assert list(xmd.beam_ids) == [kw['beam_id']], list(xmd.beam_ids)
    assert {k: int(getattr(xmd, k)) for k in r.timing} == r.timing
    if kw['xengine_metadata_yaml'] is not None:
        assert xmd.to_yaml_string() == kw['xengine_metadata_yaml']
    assert r.header['format_version'] == SnrMapFile.FORMAT_VERSION == 1
    assert r.header['argmax_token_encoding'] == DedispersionPlan.argmax_token_encoding
    assert r.config.to_yaml_string() == case.config.to_yaml_string()
    assert r.plan.to_yaml_string() == plan.to_yaml_string()
    assert r.ntrees == plan.ntrees

    p = r.provenance
    assert p['input_path'] == kw['input_path']
    assert p['command'] == [str(x) for x in sys.argv]
    assert p['host'] == socket.gethostname()
    assert re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ', p['created_utc']), p['created_utc']
    assert (p['pirate_git_commit'] is None) or re.fullmatch(r'[0-9a-f]{40}', p['pirate_git_commit'])
    assert p['pirate_git_dirty'] in (None, True, False)

    for itree in range(plan.ntrees):
        for (a, want) in ((r.coarse_snr(itree), case.snr[itree]), (r.argmax_token(itree), case.tok[itree])):
            assert isinstance(a, np.memmap) and not a.flags.writeable
            assert a.offset % _PAGE == 0, a.offset
            assert _bitwise_equal(a, want)

        # decode(): the plan's two decoders plus the seq / unix time arithmetic.
        (c, idm, it) = case.cells[itree]
        (fmin, fmax, tlo, thi, prof) = plan.decode_argmax(int(case.tok[itree][c, idm, it]), itree, idm, it)
        (flo, fhi, dm, tsamp, wsamp) = plan.decode_argmax2(itree, fmin, fmax, tlo, thi, prof)
        S = kw['seq_per_frb_time_sample']
        seq = (kw['ichunk_first'] + c) * case.config.time_samples_per_chunk * S + tsamp * S
        want = {'dm': dm, 'freq_lo_MHz': flo, 'freq_hi_MHz': fhi, 'profile': prof, 'width_samp': wsamp,
                'timestamp_samp': tsamp, 'arrival_seq': seq,
                'arrival_unix_s': (kw['unix_ns_at_seq_0'] + seq * kw['dt_ns_per_seq']) * 1.0e-9}
        assert r.decode(itree, c, idm, it) == want, (r.decode(itree, c, idm, it), want)
        expect_raises(IndexError, r.decode, itree, int(rng.choice([-1, case.nchunks])), idm, it, words='ichunk')

        nt_out = int(plan.trees[itree].nt_out)
        lag = kw['ichunk_first'] - kw['ichunk_producer_start']
        assert np.array_equal(r.steady_it0(itree), np.asarray(plan.compute_steady_state_it0(itree)) - lag * nt_out)

    for c in range(case.nchunks):
        seq = (kw['ichunk_first'] + c) * case.config.time_samples_per_chunk * kw['seq_per_frb_time_sample']
        assert r.chunk_seq(c) == seq
        assert r.chunk_time_unix_ns(c) == kw['unix_ns_at_seq_0'] + seq * kw['dt_ns_per_seq']

    expect_raises(IndexError, r.coarse_snr, plan.ntrees)
    expect_raises(IndexError, r.argmax_token, -1)


def _check_python_asdf(asdf, path, case, rng):
    # lazy_load=True finds the blocks through the block index; lazy_load=False walks them
    # serially, over the padding after the tree.
    lazy = bool(rng.integers(2))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with asdf.open(path, memmap=True, validate_checksums=True, lazy_load=lazy) as af:
            s = af['pirate_snrmap']
            assert (s['format_version'], s['nchunks'], s['beam_id']) == (1, case.nchunks, case.kw['beam_id'])
            for itree in range(case.plan.ntrees):
                for (q, want) in (('coarse_snr', case.snr[itree]), ('argmax_token', case.tok[itree])):
                    a = np.asarray(s['trees'][itree][q])
                    assert _bitwise_equal(a, want) and a.flags.aligned, (itree, q)


@functools.lru_cache(maxsize=None)
def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    return libc


def _resident_pages(path):
    """The set of the file's pages (file offset // 4096) that are in the page cache.

    It comes from mincore() on a fresh read-only mapping (which itself faults nothing in)."""
    libc = _libc()
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), 'mmap() failed')
        try:
            npages = (size + _PAGE - 1) // _PAGE
            vec = (ctypes.c_ubyte * npages)()
            if libc.mincore(ctypes.c_void_p(addr), size, vec) != 0:
                raise OSError(ctypes.get_errno(), 'mincore() failed')
        finally:
            libc.munmap(ctypes.c_void_p(addr), size)
    finally:
        os.close(fd)
    return {p for p in range(npages) if vec[p] & 1}


def _evict(path):
    """Drops the file from the page cache (pages mapped by a live np.memmap stay)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def _check_partial_read(path, case, rng):
    """Checks that a partial read touches only the pages that it needs.

    Reads a window of chunks of one array from a cold page cache, and checks that exactly the
    window's pages were read. Returns a short description of the outcome, for the log."""

    gc.collect()      # the earlier checks' mappings must be gone, or their pages stay cached
    _evict(path)
    if _resident_pages(path):
        return 'SKIPPED (pages still resident after eviction, e.g. tmpfs or NFS)'

    r = SnrMapFile(path)
    itree = int(rng.integers(case.plan.ntrees))
    (a, want) = (r.coarse_snr(itree), case.snr[itree]) if rng.integers(2) else (r.argmax_token(itree), case.tok[itree])
    if getattr(a, '_mmap', None) is None:
        return 'SKIPPED (np.memmap has no _mmap)'

    _evict(path)      # the constructor read the header, block headers and block index
    # np.memmap._mmap is numpy's private handle on the mapping. Without MADV_RANDOM, the kernel's
    # read-around would bring in pages around each faulting page.
    a._mmap.madvise(mmap.MADV_RANDOM)
    c0 = int(rng.integers(case.nchunks))
    c1 = int(rng.integers(c0 + 1, case.nchunks + 1))
    assert _bitwise_equal(np.array(a[c0:c1]), want[c0:c1])

    chunk_nbytes = a[0].nbytes
    (lo, hi) = (a.offset + c0 * chunk_nbytes, a.offset + c1 * chunk_nbytes)
    (p0, p1) = (lo // _PAGE, (hi + _PAGE - 1) // _PAGE)
    window = set(range(p0, p1))
    got = _resident_pages(path)
    missing = window - got
    extra = got - window
    assert not missing, f'partial read: {len(missing)} of the window\'s {len(window)} pages not resident'

    if extra:
        # Large page-cache folios (XFS, and ext4 on newer kernels) can bring in more than one
        # page per fault, but not beyond 2 MiB (512 pages) from the window.
        far = [p for p in extra if (p < p0 - 512) or (p >= p1 + 512)]
        assert not far, f'partial read: {len(far)} resident pages far from the window, e.g. page {far[0]}'
        return f'ok, {len(window)} pages plus {len(extra)} nearby (large page-cache folios?)'
    return f'exact, {len(window)} pages'


def _check_corruption(asdf, tmpdir, path, case, rng):
    """One flipped data byte: SnrMapFile still opens, and both md5 checks catch it."""
    bad = os.path.join(tmpdir, 'corrupted.asdf')
    shutil.copy(path, bad)
    r = SnrMapFile(bad)
    itree = int(rng.integers(case.plan.ntrees))
    a = r.coarse_snr(itree) if rng.integers(2) else r.argmax_token(itree)
    offset = a.offset + int(rng.integers(a.nbytes))
    del a, r
    with open(bad, 'r+b') as f:
        f.seek(offset)
        x = f.read(1)[0]
        f.seek(offset)
        f.write(bytes([x ^ 0xff]))

    r = SnrMapFile(bad)
    expect_raises(ValueError, r.verify)
    del r

    def read_with_python_asdf():
        with asdf.open(bad, memmap=True, validate_checksums=True) as af:
            for t in af['pirate_snrmap']['trees']:
                np.asarray(t['coarse_snr']).view(np.uint8).sum()
                np.asarray(t['argmax_token']).view(np.uint8).sum()
    expect_raises(ValueError, read_with_python_asdf)
    gc.collect()
    os.unlink(bad)


def _check_refused_headers(tmpdir, path, case, rng):
    """Checks that files with a bad header, or truncated, are refused.

    The cases are patched versions, a stored plan that disagrees with the config, a missing key, and
    truncation: each a ValueError naming the file."""
    raw = open(path, 'rb').read()
    bad = os.path.join(tmpdir, 'refused.asdf')

    def expect_refused(data, what=''):
        with open(bad, 'wb') as f:
            f.write(data)
        e = expect_raises(ValueError, SnrMapFile, bad)
        assert (bad in str(e)) and (what in str(e)), (what, str(e))
        os.unlink(bad)

    def patch(old, new):
        assert raw.count(old) == 1, (old, raw.count(old))
        return raw.replace(old, new)

    v = int(rng.choice([0, 2, 3, 4, 5, 6, 7, 8, 9]))
    expect_refused(patch(b'\n    format_version: 1\n', b'\n    format_version: %d\n' % v), 'format_version')

    enc = int(DedispersionPlan.argmax_token_encoding)
    v = int(rng.choice([d for d in range(10) if d != enc]))
    expect_refused(patch(b'\n    argmax_token_encoding: %d\n' % enc, b'\n    argmax_token_encoding: %d\n' % v),
                   'argmax_token_encoding')

    # Geometry drift: the stored plan says one more tree than the config gives, as a build that
    # derives other trees from the config would see it. DedispersionPlan.from_yaml_string()
    # raises RuntimeError inside; the reader must raise ValueError. (8 spaces: the plan's
    # top-level keys, inside the YAML literal block.)
    ntrees = case.plan.ntrees
    if ntrees < 9:
        expect_refused(patch(b'\n        ntrees: %d\n' % ntrees, b'\n        ntrees: %d\n' % (ntrees + 1)), 'ntrees')

    # A missing key (KeyError inside).
    expect_refused(patch(b'\n    beam_id: ', b'\n    beam_ix: '), 'beam_id')

    # Truncation, by up to the block index plus 64 bytes (so sometimes into the last block).
    nindex = len(raw) - raw.rfind(b'#ASDF BLOCK INDEX\n')
    expect_refused(raw[:len(raw) - int(rng.integers(1, nindex + 65))])


def _check_interrupted_write(tmpdir, case, rng):
    """Checks one random way of not finishing a file.

    The exception propagates, and neither NAME nor NAME.tmp exists afterwards. Returns the mode, for
    the log."""
    path = os.path.join(tmpdir, 'interrupted.asdf')
    i0 = case.kw['ichunk_first']
    mode = str(rng.choice(['exception', 'KeyboardInterrupt', 'bad chunk', 'short count']))
    want = {'exception': OSError, 'KeyboardInterrupt': KeyboardInterrupt, 'bad chunk': ValueError,
            'short count': RuntimeError}[mode]
    # The chunks written first: any number for an exception, fewer than nchunks otherwise.
    k = int(rng.integers(0, case.nchunks + (1 if mode in ('exception', 'KeyboardInterrupt') else 0)))

    try:
        with SnrMapWriter(path, case.config, case.nchunks, **case.kw) as w:
            for c in range(k):
                w.write_chunk(*case.chunk_arrays(c, rng), ichunk=i0 + c)
            if mode == 'exception':
                raise OSError('test_snrmap_file: a simulated I/O error')
            if mode == 'KeyboardInterrupt':
                raise KeyboardInterrupt
            if mode == 'bad chunk':
                (snr, tok) = _bad_chunk(case, k, rng)
                w.write_chunk(snr, tok, ichunk=i0 + k)
        raise AssertionError(f'interrupted write ({mode}): no exception')
    except (OSError, KeyboardInterrupt, ValueError, RuntimeError) as e:
        assert type(e) is want, (mode, e)

    assert not os.path.exists(path) and not os.path.exists(path + '.tmp'), mode
    return mode


def _bad_chunk(case, c, rng):
    """Chunk c's arrays, with one array of one tree given a wrong dtype or a wrong shape.

    The wrong dtypes include the right dtype, byte-swapped."""
    (snr, tok) = ([a[c] for a in case.snr], [a[c] for a in case.tok])
    itree = int(rng.integers(case.plan.ntrees))
    arrays = snr if rng.integers(2) else tok
    good = arrays[itree]
    kind = int(rng.integers(3))
    if kind == 0:
        # A wrong dtype (zeros, so that no cast is involved). Half the time the right dtype,
        # big-endian: the subtle case, which a check of the dtype's kind and size would miss.
        if rng.integers(2):
            dt = good.dtype.newbyteorder('>')
        else:
            choices = [d for d in map(np.dtype, ['float16', 'float32', 'float64', 'int32', 'uint16', 'uint32', 'uint64'])
                       if d != good.dtype]
            dt = choices[int(rng.integers(len(choices)))]
        arrays[itree] = np.zeros(good.shape, dtype=dt)
    elif kind == 1:
        (ndm, nt) = good.shape
        shape = [(ndm + 1, nt), (ndm, nt + 1), (2, ndm, nt)][int(rng.integers(3))]
        arrays[itree] = np.zeros(shape, dtype=good.dtype)
    else:
        arrays[itree] = good.reshape(-1)
    return (snr, tok)


def _check_writer_refusals(tmpdir, path, case, rng):
    raw = open(path, 'rb').read()
    i0 = case.kw['ichunk_first']
    make = lambda p, nchunks=case.nchunks: SnrMapWriter(p, case.config, nchunks, **case.kw)

    # A second writer of an existing file.
    expect_raises(FileExistsError, make, path)

    # A second writer while the first one's NAME.tmp exists.
    p = os.path.join(tmpdir, 'concurrent.asdf')
    w = make(p)
    expect_raises(FileExistsError, make, p)
    w.abort()
    w.abort()      # idempotent
    assert not os.path.exists(p + '.tmp')

    # A chunk out of sequence.
    w = make(p)
    k = int(rng.integers(case.nchunks))
    for c in range(k):
        w.write_chunk(*case.chunk_arrays(c, rng), ichunk=i0 + c)
    d = int(rng.choice([d for d in (-2, -1, 1, 2) if i0 + k + d >= 0]))
    expect_raises(ValueError, w.write_chunk, *case.chunk_arrays(k, rng), ichunk=i0 + k + d)
    w.abort()
    assert not os.path.exists(p) and not os.path.exists(p + '.tmp')

    # No clobber at close(): a writer created before NAME existed, whose NAME then appears,
    # fails at close(), deletes its NAME.tmp, and leaves that NAME as it was.
    p = os.path.join(tmpdir, 'clobber.asdf')
    w = make(p, nchunks=1)
    w.write_chunk(*case.chunk_arrays(0, rng), ichunk=i0)
    shutil.copy(path, p)
    expect_raises(FileExistsError, w.close)
    assert not os.path.exists(p + '.tmp')
    assert open(p, 'rb').read() == raw
    os.unlink(p)

    # A config whose sample time disagrees with the timing (by more than 1e-9, relative).
    config = case.config.clone()
    config.time_sample_ms *= 1 + float(rng.choice([-1, 1])) * 10.0**rng.uniform(-8, -2)
    e = expect_raises(ValueError, SnrMapWriter, os.path.join(tmpdir, 'tsamp.asdf'), config, case.nchunks, **case.kw)
    assert 'time_sample_ms' in str(e), str(e)

    # X-engine metadata of another beam, or with other timing.
    timing = {k: case.kw[k] for k in ('seq_per_frb_time_sample', 'dt_ns_per_seq', 'unix_ns_at_seq_0')}
    timing['unix_ns_at_seq_0'] = max(timing['unix_ns_at_seq_0'], 1)
    if rng.integers(2):
        (beam_id, what) = (case.kw['beam_id'] + int(rng.integers(1, 100)), 'beam_ids')
    else:
        (beam_id, what) = (case.kw['beam_id'], str(rng.choice(list(timing))))
        timing[what] += int(rng.integers(1, 1000))
    kw = dict(case.kw, unix_ns_at_seq_0=max(case.kw['unix_ns_at_seq_0'], 1),
              xengine_metadata_yaml=make_xmd(case.config, [beam_id], timing).to_yaml_string())
    e = expect_raises(ValueError, SnrMapWriter, os.path.join(tmpdir, 'xmd.asdf'), case.config, case.nchunks, **kw)
    assert ('X-engine metadata' in str(e)) and (what in str(e)), (what, str(e))
    assert not any(n.startswith(('tsamp', 'xmd')) for n in os.listdir(tmpdir)), os.listdir(tmpdir)

    # A chunk refused for a bad array changes nothing: written again with good arrays, the file
    # is complete and exact.
    p = os.path.join(tmpdir, 'retried.asdf')
    with SnrMapWriter(p, case.config, case.nchunks, **case.kw) as w:
        k = int(rng.integers(case.nchunks))
        for c in range(case.nchunks):
            if c == k:
                expect_raises(ValueError, w.write_chunk, *_bad_chunk(case, c, rng), ichunk=i0 + c)
            w.write_chunk(*case.chunk_arrays(c, rng), ichunk=i0 + c)
    r = SnrMapFile(p, verify=True)
    for itree in range(case.plan.ntrees):
        assert _bitwise_equal(r.coarse_snr(itree), case.snr[itree]) and _bitwise_equal(r.argmax_token(itree), case.tok[itree])
    del r
    os.unlink(p)
