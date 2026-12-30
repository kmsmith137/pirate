"""Pirate's file format for SNR maps: SnrMapWriter writes a file, SnrMapFile reads one.

One file holds the SNR maps (``coarse_snr`` and ``argmax_token`` per tree, as in FrbSnrMap) of
one beam over a contiguous range of chunks, plus what is needed to interpret them. It is a
standard ASDF file, written by this module rather than by python asdf (which cannot write a
large file incrementally, and does not align its blocks). The byte layout and the versioning
rules are in notes/snrmap_format.md, which must be kept in sync with this module.
"""

import hashlib
import os
import struct

import numpy as np
import yaml

from .pirate_pybind11 import DedispersionConfig, DedispersionPlan, XEngineMetadata
from .provenance import file_provenance
from .utils import TIMING_KEYS


_ASDF_HEADER = b'#ASDF 1.0.0\n#ASDF_STANDARD 1.6.0\n'
_TAG_PREFIX = 'tag:stsci.edu:asdf/'
_ROOT_TAG = 'core/asdf-1.1.0'
_SOFTWARE_TAG = 'core/software-1.0.0'
_NDARRAY_TAG = 'core/ndarray-1.1.0'

# ASDF block header, as it appears in the file: the 4-byte magic, the 2-byte header_size (48),
# then the 48-byte header proper. All integers big-endian.
_BLOCK_MAGIC = b'\xd3BLK'
_BLOCK_HEADER = struct.Struct('>4sHI4sQQQ16s')     # 54 bytes
_HEADER_SIZE = 48
_CHECKSUM_OFFSET = 38                               # md5 field, from the start of the magic
_ALIGN = 4096
_INDEX_HEADER = b'#ASDF BLOCK INDEX\n'
_YAML_END = b'\n...\n'
_MAX_TREE_BYTES = 16 << 20                          # the reader refuses a longer YAML tree


class _BadFile(ValueError):
    """The reader's own refusals: a ValueError whose message already names the file."""


def _roundup(n, m):
    return ((n + m - 1) // m) * m


def _layout(tree_nbytes, block_nbytes):
    """Where the blocks go in the file, given the tree's size and each block's data size.

    'tree_nbytes' is the byte count of everything before the first block (the two header lines
    and the YAML tree). Every block's DATA starts on a 4096-byte boundary: the space after the
    tree is padding, and each block but the last is allocated enough extra bytes that the next
    block's 54-byte header ends on a boundary.

    Returns (header_offsets, data_offsets, allocated_sizes, index_offset)."""
    nh = _BLOCK_HEADER.size
    (hdr, dat, alloc) = ([], [], [])
    d = _roundup(tree_nbytes + nh, _ALIGN)
    for (i, n) in enumerate(block_nbytes):
        hdr.append(d - nh)
        dat.append(d)
        if i + 1 < len(block_nbytes):
            d_next = _roundup(d + n + nh, _ALIGN)
            alloc.append(d_next - nh - d)
            d = d_next
        else:
            alloc.append(n)
    return (hdr, dat, alloc, dat[-1] + alloc[-1])


def _index_bytes(header_offsets):
    """The ASDF block index (offsets of the block magics), in the form python asdf writes."""
    return _INDEX_HEADER + b'%YAML 1.1\n---\n' + b''.join(b'- %d\n' % h for h in header_offsets) + b'...\n'


class _Tagged(dict):
    """A YAML mapping with an ASDF tag ('tag' is the part after 'tag:stsci.edu:asdf/')."""
    def __init__(self, tag, items, flow=False):
        super().__init__(items)
        self.tag = tag
        self.flow = flow


class _Dumper(yaml.SafeDumper):
    # Never emit anchors/aliases (&id001 / *id001), even if one object appears twice.
    def ignore_aliases(self, data):
        return True


_Dumper.add_representer(_Tagged, lambda d, x: d.represent_mapping(_TAG_PREFIX + x.tag, dict(x), flow_style=x.flow))
# Multi-line strings (the embedded yamls) as literal blocks. PyYAML falls back to a quoted
# style by itself when a string cannot be a literal block; SnrMapWriter checks the round trip.
_Dumper.add_representer(str, lambda d, s: d.represent_scalar('tag:yaml.org,2002:str', s, style=('|' if '\n' in s else None)))


class _Loader(getattr(yaml, 'CSafeLoader', yaml.SafeLoader)):
    pass


def _construct_tagged(loader, suffix, node):
    if not isinstance(node, yaml.MappingNode):
        raise yaml.constructor.ConstructorError(None, None, f'unexpected ASDF tag !{suffix} on a non-mapping', node.start_mark)
    return _Tagged(suffix, loader.construct_mapping(node, deep=True))


_Loader.add_multi_constructor(_TAG_PREFIX, _construct_tagged)


def _pwrite_all(fd, buf, offset):
    buf = memoryview(buf).cast('B')
    while len(buf):
        n = os.pwrite(fd, buf, offset)
        (buf, offset) = (buf[n:], offset + n)


def _check_xengine_metadata(who, xmd, beam_id, timing):
    """Checks that X-engine metadata stored in (or for) a snrmap file is its beam's.

    That is, its beam_ids is [beam_id], and its timing is 'timing' (a dict). Raises ValueError."""
    if list(xmd.beam_ids) != [beam_id]:
        raise ValueError(f"{who}: the X-engine metadata has beam_ids {list(xmd.beam_ids)}, expected [{beam_id}]"
                         f" (the file's beam_id)")
    for k in TIMING_KEYS:
        if int(getattr(xmd, k)) != timing[k]:
            raise ValueError(f"{who}: the X-engine metadata has {k}={getattr(xmd, k)}, but the file's timing has"
                             f" {k}={timing[k]}")


def _to_host(a):
    """A numpy view or copy of 'a', a numpy or GPU array.

    A GPU array (such as cupy's) is copied synchronously on the current stream."""
    if isinstance(a, np.ndarray):
        return a
    if hasattr(a, '__cuda_array_interface__'):
        import cupy
        return cupy.asnumpy(a)
    return np.asarray(a)


class SnrMapWriter:
    """Writes one snrmap file: the SNR maps of one beam, over ``nchunks`` consecutive chunks.

    A snrmap file holds, for every tree, the ``coarse_snr`` and ``argmax_token`` arrays of every
    chunk (as in FrbSnrMap), and what a reader needs to interpret them: the DedispersionConfig
    that ran, the timing, the chunk indices and the beam id. Read it with :class:`SnrMapFile`.
    The byte layout is in notes/snrmap_format.md.

    Usage (``od`` is an OfflineDedisperser)::

        with SnrMapWriter(filename, config, nchunks, beam_id=beam_id, ichunk_first=ichunk_first,
                          ichunk_producer_start=ichunk_first, seq_per_frb_time_sample=...,
                          dt_ns_per_seq=..., unix_ns_at_seq_0=...) as writer:
            for frame in frames:                          # nchunks consecutive chunks
                with od.dedisperse(frame) as snrmap:      # FrbSnrMap
                    writer.write_chunk(snrmap.coarse_snr, snrmap.argmax_token,
                                       ichunk=snrmap.ichunk_fpga_based)

    The file is all-or-nothing. It is written as ``filename + '.tmp'`` and gets its final name
    only when :meth:`close` is called after all ``nchunks`` chunks. Otherwise (an exception or
    KeyboardInterrupt inside the ``with`` block, :meth:`abort`, or :meth:`close` after fewer
    chunks) the ``.tmp`` file is deleted, so a partial file never appears under ``filename``.
    Without a ``with`` block, the caller must call :meth:`close` or :meth:`abort`.

    The writer never overwrites a file: the constructor raises FileExistsError if ``filename``
    or ``filename + '.tmp'`` exists, and :meth:`close` raises it if ``filename`` was created by
    someone else in the meantime. A hard kill (e.g. SIGKILL) leaves ``filename + '.tmp'``
    behind, which must be deleted by hand before ``filename`` can be written.

    The file records ``DedispersionPlan.argmax_token_encoding`` (the version number of the
    token encoding of this pirate_frb build), so that a later build with another encoding
    refuses the file instead of decoding its tokens wrongly.

    Attributes (read-only):

    - ``filename`` (str) -- the absolute path of the finished file.
    - ``tmp_filename`` (str) -- ``filename + '.tmp'``, the file's name until :meth:`close`.
    - ``nchunks`` (int) -- chunks the file will hold.
    - ``nwritten`` (int) -- chunks written so far.
    - ``ichunk_first`` (int) -- absolute index of the first chunk.
    - ``ntrees`` (int) -- trees in the config, i.e. arrays per chunk in each of ``coarse_snr``
      and ``argmax_token``.

    Parameters
    ----------
    filename : str
        The file to write. By convention ``snrmap_beam<beam_id>_chunk<ichunk_first>.asdf``.
    config : DedispersionConfig
        The config that ran, after the producer's changes (e.g. OfflineDedisperser.config,
        whose ``zone_nfreq``, ``zone_nfreq_coarse``, ``zone_freq_edges`` and ``time_sample_ms`` come
        from the data).
        It sets the arrays' shapes and the ``coarse_snr`` dtype, and is what a reader decodes
        tokens with. Its ``time_sample_ms`` must agree with the timing below (to a relative
        1e-9), as every grouper requires, so that the file can be replayed through one.
    nchunks : int
        The number of chunks that will be written (> 0).
    beam_id : int
        The beam's X-engine beam id (not an index).
    ichunk_first : int
        Absolute index of the first chunk (e.g. FrbSnrMap.ichunk_fpga_based). Absolute chunk
        ``i`` covers FPGA seq ``[i*N*S, (i+1)*N*S)``, with ``N = config.time_samples_per_chunk``
        and ``S = seq_per_frb_time_sample``.
    ichunk_producer_start : int
        Absolute index of the first chunk the dedisperser processed for this beam, i.e. where
        its warm-up started (``0 <= ichunk_producer_start <= ichunk_first``). Usually
        ``ichunk_first``.
    seq_per_frb_time_sample : int
        FPGA seq per time sample (> 0). This and the next two are the timing, named as in
        XEngineMetadata.
    dt_ns_per_seq : int
        Nanoseconds per FPGA seq (> 0).
    unix_ns_at_seq_0 : int
        The unix time of FPGA seq 0, in nanoseconds.
    xengine_metadata_yaml : str or None
        ``XEngineMetadata.to_yaml_string()`` of the beam's metadata, if there is any. Stored
        as is. Its ``beam_ids`` must be ``[beam_id]``, and its timing the timing above.
    input_path : str or None
        Where the data came from. Informational (stored in the file's provenance, along with
        the pirate_frb version and git commit, the host, the time and ``sys.argv``).
    pipeline_yaml, rfi_yaml : str or None
        For CHIME runs: the texts of the pipeline file and the rfi file (``ChimePipelineConfig``).
        Informational.

    Raises
    ------
    ValueError
        If ``nchunks <= 0``, ``ichunk_producer_start`` is not in ``[0, ichunk_first]``,
        ``seq_per_frb_time_sample`` or ``dt_ns_per_seq`` is not positive, the config's
        ``time_sample_ms`` disagrees with the timing, or the X-engine metadata is not the
        beam's (another beam id, or other timing).
    TypeError
        If ``xengine_metadata_yaml``, ``pipeline_yaml`` or ``rfi_yaml`` is not a str or None.
    FileExistsError
        If ``filename`` or ``filename + '.tmp'`` exists.
    """

    def __init__(self, filename, config, nchunks, *, beam_id, ichunk_first, ichunk_producer_start,
                 seq_per_frb_time_sample, dt_ns_per_seq, unix_ns_at_seq_0, xengine_metadata_yaml=None,
                 input_path=None, pipeline_yaml=None, rfi_yaml=None):

        self.filename = os.path.abspath(filename)
        self.tmp_filename = self.filename + '.tmp'
        self.nchunks = int(nchunks)
        self.ichunk_first = int(ichunk_first)
        self.nwritten = 0
        self._fd = None
        who = 'SnrMapWriter'

        if self.nchunks <= 0:
            raise ValueError(f'{who}: nchunks={nchunks}, expected > 0')
        if not (0 <= int(ichunk_producer_start) <= self.ichunk_first):
            raise ValueError(f'{who}: expected 0 <= ichunk_producer_start ({ichunk_producer_start}) <= ichunk_first ({ichunk_first})')
        for (k, v) in (('seq_per_frb_time_sample', seq_per_frb_time_sample), ('dt_ns_per_seq', dt_ns_per_seq)):
            if int(v) <= 0:
                raise ValueError(f'{who}: {k}={v}, expected > 0')
        for (k, v) in (('xengine_metadata_yaml', xengine_metadata_yaml), ('pipeline_yaml', pipeline_yaml), ('rfi_yaml', rfi_yaml)):
            if (v is not None) and not isinstance(v, str):
                raise TypeError(f'{who}: {k} must be a str or None')

        # The config's sample time (which decodes the tokens) and the timing's (which gives
        # absolute times) agree, as every grouper requires (FrbEventList::check_metadata()).
        timing = {'seq_per_frb_time_sample': int(seq_per_frb_time_sample), 'dt_ns_per_seq': int(dt_ns_per_seq),
                  'unix_ns_at_seq_0': int(unix_ns_at_seq_0)}
        dt_ms = timing['dt_ns_per_seq'] * timing['seq_per_frb_time_sample'] / 1.0e6
        if not (abs(config.time_sample_ms - dt_ms) <= 1.0e-9 * dt_ms):
            raise ValueError(f"{who}: the config's time_sample_ms ({config.time_sample_ms}) disagrees with the timing"
                             f" (dt_ns_per_seq * seq_per_frb_time_sample / 1e6 = {dt_ms})")
        if xengine_metadata_yaml is not None:
            _check_xengine_metadata(who, XEngineMetadata.from_yaml_string(xengine_metadata_yaml), int(beam_id), timing)

        # The minimal plan (no GPU) gives the shapes, and its yaml goes into the file, where
        # SnrMapFile cross-checks it against the plan it rebuilds from the config.
        plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
        self.ntrees = int(plan.ntrees)
        self._shapes = [(int(t.ndm_out), int(t.nt_out)) for t in plan.trees]

        # Blocks: tree-major, (coarse_snr, argmax_token) for each tree, so block j is tree j // 2.
        # Each ndarray node gets its own shape list (no shared objects, hence no YAML aliases).
        snr_dtype = np.dtype(config.dtype).newbyteorder('<')
        (self._dtypes, self._chunk_nbytes, trees) = ([], [], [])
        for (ndm, nt) in self._shapes:
            node = {}
            for (q, dt) in (('coarse_snr', snr_dtype), ('argmax_token', np.dtype('<u4'))):
                node[q] = _Tagged(_NDARRAY_TAG, {'source': len(self._dtypes), 'datatype': dt.name,
                                                 'byteorder': 'little', 'shape': [self.nchunks, ndm, nt]}, flow=True)
                self._dtypes.append(dt)
                self._chunk_nbytes.append(ndm * nt * dt.itemsize)
            trees.append(node)

        prov = file_provenance()
        prov['input_path'] = None if (input_path is None) else str(input_path)

        # The key order is the one notes/snrmap_format.md documents.
        meta = {
            'format_version': SnrMapFile.FORMAT_VERSION,
            'argmax_token_encoding': int(DedispersionPlan.argmax_token_encoding),
            'beam_id': int(beam_id),
            'ichunk_first': self.ichunk_first,
            'nchunks': self.nchunks,
            'ichunk_producer_start': int(ichunk_producer_start),
            'timing': {'seq_per_frb_time_sample': int(seq_per_frb_time_sample),
                       'dt_ns_per_seq': int(dt_ns_per_seq),
                       'unix_ns_at_seq_0': int(unix_ns_at_seq_0)},
            'dedispersion_config': config.to_yaml_string(),
            'dedispersion_plan': plan.to_yaml_string(),
            'pipeline_config': pipeline_yaml,
            'rfi_config': rfi_yaml,
            'xengine_metadata': xengine_metadata_yaml,
            'provenance': prov,
            'trees': trees,
        }
        version = 'unknown' if (prov['pirate_version'] is None) else str(prov['pirate_version'])
        root = _Tagged(_ROOT_TAG, {
            'asdf_library': _Tagged(_SOFTWARE_TAG, {'name': 'pirate_frb', 'version': version,
                                                    'homepage': 'https://github.com/kmsmith137/pirate',
                                                    'author': 'pirate_frb.SnrMapWriter'}, flow=True),
            'pirate_snrmap': meta})
        text = yaml.dump(root, Dumper=_Dumper, sort_keys=False, default_flow_style=False, indent=4, width=100,
                         explicit_start=True, explicit_end=True, version=(1, 1), tags={'!': _TAG_PREFIX},
                         allow_unicode=False)
        tree_bytes = _ASDF_HEADER + text.encode('ascii')

        # The YAML must read back as written (PyYAML's quoting rules are subtle enough to check).
        back = yaml.load(text, Loader=_Loader)['pirate_snrmap']
        if any(back[k] != meta[k] for k in meta if k != 'trees') or not tree_bytes.endswith(_YAML_END):
            raise RuntimeError(f'{who}: internal error: the YAML tree does not read back as written')

        (self._hdr, self._dat, self._alloc, self._index_offset) = \
            _layout(len(tree_bytes), [self.nchunks * n for n in self._chunk_nbytes])
        self._md5 = [hashlib.md5() for _ in self._dtypes]

        if os.path.exists(self.filename):
            raise FileExistsError(f'{who}: {self.filename} exists')
        # O_EXCL: a second writer of the same file, or a NAME.tmp left by a killed run, is an error.
        self._fd = os.open(self.tmp_filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            _pwrite_all(self._fd, tree_bytes, 0)
            # Padding after the tree: spaces, as the ASDF standard recommends.
            _pwrite_all(self._fd, b' ' * (self._hdr[0] - len(tree_bytes)), len(tree_bytes))
            for (j, n) in enumerate(self._chunk_nbytes):
                used = self.nchunks * n
                _pwrite_all(self._fd, _BLOCK_HEADER.pack(_BLOCK_MAGIC, _HEADER_SIZE, 0, b'\0\0\0\0',
                                                         self._alloc[j], used, used, b'\0' * 16), self._hdr[j])
            os.ftruncate(self._fd, self._index_offset)      # pre-sized and sparse: no zeros written
        except BaseException:
            self.abort()
            raise

    def write_chunk(self, coarse_snr, argmax_token, *, ichunk):
        """Writes the next chunk.

        GPU arrays (anything with ``__cuda_array_interface__``, e.g. FrbSnrMap's cupy arrays)
        are copied to the host with ``cupy.asnumpy()``, synchronously on cupy's current stream,
        before write_chunk() returns. So it may be called inside ``with od.dedisperse(frame)``.

        Parameters
        ----------
        coarse_snr : list of arrays
            One array per tree (numpy or GPU), of shape ``(1, ndm_out, nt_out)`` or
            ``(ndm_out, nt_out)``, with exactly the config's dtype (little-endian float16 or
            float32: other dtypes are refused, not converted).
        argmax_token : list of arrays
            The same, with dtype uint32 (little-endian).
        ichunk : int
            The chunk's absolute index, which must be ``ichunk_first + nwritten`` (the chunks
            are written in order).

        Raises
        ------
        ValueError
            On a wrong ``ichunk``, a wrong number of arrays, or a wrong shape or dtype. Nothing
            is written then, so the chunk may be written again.
        RuntimeError
            After :meth:`close` or :meth:`abort`, or once all ``nchunks`` chunks are written.

        Any other error while writing (e.g. a full disk) deletes the unfinished file, as
        :meth:`abort` does.
        """
        who = 'SnrMapWriter.write_chunk()'
        if self._fd is None:
            raise RuntimeError(f'{who}: the writer is closed')
        if self.nwritten >= self.nchunks:
            raise RuntimeError(f'{who}: all {self.nchunks} chunks have been written')
        if int(ichunk) != self.ichunk_first + self.nwritten:
            raise ValueError(f'{who}: ichunk={ichunk}, expected {self.ichunk_first + self.nwritten}')
        if (len(coarse_snr) != self.ntrees) or (len(argmax_token) != self.ntrees):
            raise ValueError(f'{who}: expected {self.ntrees} arrays (one per tree) in coarse_snr and argmax_token')
        # Every array is copied and checked before anything is written, so that a refused chunk
        # changes nothing (a caller may then retry it). Once writing has started, an error (e.g.
        # a full disk) aborts the file: its running checksums would no longer match its bytes.
        k = self.nwritten
        hosts = []
        for itree in range(self.ntrees):
            for (j, a) in ((2 * itree, coarse_snr[itree]), (2 * itree + 1, argmax_token[itree])):
                h = _to_host(a)
                if h.shape == (1,) + self._shapes[itree]:
                    h = h[0]
                if (h.shape != self._shapes[itree]) or (h.dtype != self._dtypes[j]):
                    raise ValueError(f'{who}: tree {itree}: got shape {h.shape} and dtype {h.dtype}, expected'
                                     f' {self._shapes[itree]} (or (1,) + that) and {self._dtypes[j]}')
                hosts.append((j, np.ascontiguousarray(h)))
        try:
            for (j, h) in hosts:
                _pwrite_all(self._fd, h, self._dat[j] + k * self._chunk_nbytes[j])
                self._md5[j].update(memoryview(h).cast('B'))
        except BaseException:
            self.abort()
            raise
        self.nwritten += 1

    def close(self):
        """Finishes the file and gives it its final name, ``filename``.

        Raises RuntimeError (after deleting ``filename + '.tmp'``) unless all ``nchunks``
        chunks were written, and FileExistsError (likewise) if ``filename`` was created since
        the constructor checked. Called by the context manager on a normal exit.
        """
        if self._fd is None:
            raise RuntimeError('SnrMapWriter.close(): the writer is closed')
        if self.nwritten != self.nchunks:
            self.abort()
            raise RuntimeError(f'SnrMapWriter: only {self.nwritten} of {self.nchunks} chunks were written;'
                               f' {self.tmp_filename} deleted')
        try:
            for (j, m) in enumerate(self._md5):
                _pwrite_all(self._fd, m.digest(), self._hdr[j] + _CHECKSUM_OFFSET)
            _pwrite_all(self._fd, _index_bytes(self._hdr), self._index_offset)
            os.fsync(self._fd)
            # link + unlink rather than rename: link() fails if NAME appeared since the
            # constructor checked (another writer of the same name), where rename() would
            # silently replace it. On failure, abort() below deletes NAME.tmp.
            os.link(self.tmp_filename, self.filename)
            os.close(self._fd)
            self._fd = None
            os.unlink(self.tmp_filename)
            dfd = os.open(os.path.dirname(self.filename), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except BaseException:
            self.abort()
            raise

    def abort(self):
        """Deletes ``filename + '.tmp'`` (the unfinished file).

        Safe to call more than once, and after :meth:`close`. Called by the context manager on an
        exception."""
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
            try:
                os.unlink(self.tmp_filename)
            except FileNotFoundError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, etype, evalue, tb):
        if etype is not None:
            self.abort()
        elif self._fd is not None:
            self.close()
        return False


class SnrMapFile:
    """Reads a snrmap file written by :class:`SnrMapWriter`. The arrays are memory-mapped.

    Usage::

        f = SnrMapFile(filename)
        snr = f.coarse_snr(itree)            # np.memmap, shape (nchunks, ndm_out, nt_out)
        (ichunk, idm, itime) = np.unravel_index(np.argmax(snr), snr.shape)
        print(f.decode(itree, ichunk, idm, itime))     # DM, arrival time, ...

    Array chunk ``ichunk`` (``0 <= ichunk < nchunks``) is absolute chunk ``ichunk_first +
    ichunk``. Methods that take an ``ichunk`` take this file-relative index.

    The arrays are read-only ``np.memmap`` views, so reading a window of chunks reads only
    those bytes from disk. The file stays mapped while this object, or any array taken from
    it, is alive; there is no close().

    The constructor checks the header, and raises ValueError (naming the file) for anything
    that is not a well-formed snrmap file this pirate_frb build can interpret: in particular a
    ``format_version`` other than ``SnrMapFile.FORMAT_VERSION``, an ``argmax_token_encoding``
    other than ``DedispersionPlan.argmax_token_encoding`` (this build's token encoding), or a
    stored plan that disagrees with the plan this build derives from the stored config. So a
    token is never decoded under the wrong rules, and after a change to either version number,
    older files are refused as a whole. md5 checksums are checked only by :meth:`verify`
    (or ``verify=True``), which reads the whole file. Byte layout and versioning rules:
    notes/snrmap_format.md.

    Attributes (read-only):

    - ``FORMAT_VERSION`` (int, class attribute) -- the format version this class reads and
      SnrMapWriter writes.
    - ``filename`` (str) -- the absolute path.
    - ``header`` (dict) -- the file's parsed ``pirate_snrmap`` YAML tree (in which ``trees``
      describes the arrays; it does not contain them).
    - ``beam_id``, ``ichunk_first``, ``nchunks``, ``ichunk_producer_start`` (int) -- as in
      SnrMapWriter.
    - ``timing`` (dict) -- ``seq_per_frb_time_sample``, ``dt_ns_per_seq`` and
      ``unix_ns_at_seq_0`` (int), as in SnrMapWriter.
    - ``config`` (DedispersionConfig) -- the config that ran.
    - ``plan`` (DedispersionPlan) -- the minimal plan of ``config`` (no GPU), checked against
      the plan the writer stored.
    - ``ntrees`` (int).
    - ``xengine_metadata_yaml`` (str or None) -- as given to SnrMapWriter (see also
      :meth:`xengine_metadata`).
    - ``pipeline_yaml``, ``rfi_yaml`` (str or None) -- informational: as given to SnrMapWriter. None for a file
      without them.
    - ``provenance`` (dict) -- informational: ``pirate_version``, ``pirate_git_commit``,
      ``pirate_git_dirty`` (None where unknown), ``host``, ``created_utc``, ``command`` (the
      writer's ``sys.argv``), ``input_path``.

    Parameters
    ----------
    filename : str
        The file to read.
    verify : bool
        If True, also call :meth:`verify` (reads the whole file).
    """

    FORMAT_VERSION = 1

    def __init__(self, filename, verify=False):
        self.filename = os.path.abspath(filename)
        who = f'SnrMapFile: {self.filename}'

        with open(self.filename, 'rb') as f:
            head = f.read(1 << 16)
            if not head.startswith(_ASDF_HEADER + b'%YAML 1.1\n'):
                raise _BadFile(f'{who}: not a snrmap file (expected an ASDF 1.0.0 file, standard 1.6.0,'
                               f' written by SnrMapWriter)')
            while (head.find(_YAML_END) < 0) and (len(head) <= _MAX_TREE_BYTES):
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                head += chunk
            end = head.find(_YAML_END)
            if (end < 0) or (end > _MAX_TREE_BYTES):
                raise _BadFile(f'{who}: no end of the YAML tree in the first {_MAX_TREE_BYTES} bytes')
            tree_end = end + len(_YAML_END)

            # Every way a header can be malformed or incompatible ends as a ValueError naming the
            # file, which is what callers catch (e.g. run_helpers.open_run()). In particular,
            # DedispersionPlan.from_yaml_string() raises RuntimeError when this pirate_frb build
            # derives other tree geometry from the config, and a missing key raises KeyError.
            try:
                self._parse_tree(head[len(_ASDF_HEADER):tree_end].decode('ascii'), who)
            except _BadFile:
                raise
            except (yaml.YAMLError, UnicodeDecodeError, RuntimeError, KeyError, TypeError, AttributeError,
                    IndexError, ValueError) as e:
                raise _BadFile(f'{who}: malformed or incompatible header ({type(e).__name__}: {e})') from e

            # The blocks: walk the headers from the end of the tree (as asdf-cxx does), check each
            # against the tree, then require the block index the writer puts after the last one.
            f.seek(tree_end)
            k = f.read(_ALIGN + _BLOCK_HEADER.size).find(_BLOCK_MAGIC)
            if k < 0:
                raise _BadFile(f'{who}: no block after the tree')
            pos = tree_end + k
            (self._header_offsets, self._data_offsets, self._checksums) = ([], [], [])
            for (j, (shape, dt)) in enumerate(self._want):
                f.seek(pos)
                buf = f.read(_BLOCK_HEADER.size)
                if len(buf) != _BLOCK_HEADER.size:
                    raise _BadFile(f'{who}: block {j}: truncated header at offset {pos}')
                (magic, hsize, flags, comp, alloc, used, dsize, md5) = _BLOCK_HEADER.unpack(buf)
                n = int(np.prod(shape)) * dt.itemsize
                if ((magic, hsize, flags, comp, used, dsize) != (_BLOCK_MAGIC, _HEADER_SIZE, 0, b'\0\0\0\0', n, n)) or (alloc < used):
                    raise _BadFile(f'{who}: block {j}: bad header at offset {pos}')
                # Alignment is part of the format (page-aligned arrays), so a writer that broke
                # it is refused rather than silently accepted.
                if (pos + _BLOCK_HEADER.size) % _ALIGN:
                    raise _BadFile(f'{who}: block {j}: data at offset {pos + _BLOCK_HEADER.size}, not a'
                                   f' multiple of {_ALIGN}')
                self._header_offsets.append(pos)
                self._data_offsets.append(pos + _BLOCK_HEADER.size)
                self._checksums.append(md5)
                pos += _BLOCK_HEADER.size + alloc
            f.seek(pos)
            if f.read() != _index_bytes(self._header_offsets):
                raise _BadFile(f'{who}: no valid block index after the last block (a truncated file?)')

        self._arrays = [None] * len(self._want)
        if verify:
            self.verify()

    def _parse_tree(self, text, who):
        """Parses and checks the YAML tree; sets the metadata attributes and self._want.

        Raises _BadFile for its own checks; the caller wraps anything else."""
        root = yaml.load(text, Loader=_Loader)
        if not isinstance(root, _Tagged) or (root.tag != _ROOT_TAG) or not isinstance(root.get('pirate_snrmap'), dict):
            raise _BadFile(f'{who}: not a snrmap file (no pirate_snrmap tree)')
        s = root['pirate_snrmap']

        # The versions come first, so that a file from another version fails on the version.
        v = s.get('format_version')
        if (type(v) is not int) or (v != self.FORMAT_VERSION):
            raise _BadFile(f'{who}: format_version={v!r}, this pirate_frb reads {self.FORMAT_VERSION}')
        enc = int(DedispersionPlan.argmax_token_encoding)
        e = s.get('argmax_token_encoding')
        if (type(e) is not int) or (e != enc):
            raise _BadFile(f'{who}: argmax_token_encoding={e!r}, this pirate_frb decodes {enc}')

        self.header = s
        self.config = DedispersionConfig.from_yaml_string(s['dedispersion_config'])
        # Rebuilt from the config, and cross-checked against the writer's plan yaml (never adopted).
        self.plan = DedispersionPlan.from_yaml_string(self.config, s['dedispersion_plan'])
        self.ntrees = int(self.plan.ntrees)
        (self.beam_id, self.ichunk_first, self.nchunks, self.ichunk_producer_start) = \
            (int(s['beam_id']), int(s['ichunk_first']), int(s['nchunks']), int(s['ichunk_producer_start']))
        self.timing = {k: int(s['timing'][k]) for k in TIMING_KEYS}
        self.xengine_metadata_yaml = s['xengine_metadata']
        (self.pipeline_yaml, self.rfi_yaml) = (s.get('pipeline_config'), s.get('rfi_config'))
        self.provenance = s['provenance']
        if (self.nchunks <= 0) or not (0 <= self.ichunk_producer_start <= self.ichunk_first):
            raise _BadFile(f'{who}: bad nchunks / ichunk_first / ichunk_producer_start')

        # Every array's node against the plan.
        trees = s['trees']
        if (not isinstance(trees, list)) or (len(trees) != self.ntrees):
            raise _BadFile(f'{who}: trees is not a list of {self.ntrees} entries (one per tree of the config)')
        snr_dtype = np.dtype(self.config.dtype).newbyteorder('<')
        self._want = []      # (shape, dtype) per block
        for (itree, t) in enumerate(self.plan.trees):
            for (q, dt) in (('coarse_snr', snr_dtype), ('argmax_token', np.dtype('<u4'))):
                node = trees[itree].get(q)
                shape = (self.nchunks, int(t.ndm_out), int(t.nt_out))
                ok = (isinstance(node, _Tagged) and (node.tag == _NDARRAY_TAG)
                      and (set(node) == {'source', 'datatype', 'byteorder', 'shape'})
                      and (node['source'] == len(self._want)) and (node['datatype'] == dt.name)
                      and (node['byteorder'] == 'little') and (tuple(node['shape']) == shape))
                if not ok:
                    raise _BadFile(f'{who}: trees[{itree}].{q} is {node!r}, expected source={len(self._want)},'
                                   f' {dt.name}, shape {list(shape)}')
                self._want.append((shape, dt))

    def verify(self):
        """Checks every array's md5 checksum (reads the whole file, one chunk at a time).

        Raises ValueError on a mismatch."""
        for j in range(len(self._want)):
            h = hashlib.md5()
            a = self._array(j)
            for c in range(a.shape[0]):
                h.update(memoryview(np.ascontiguousarray(a[c])).cast('B'))
            if h.digest() != self._checksums[j]:
                raise ValueError(f'SnrMapFile: {self.filename}: block {j} (tree {j // 2}): md5 mismatch')

    def _array(self, j):
        if self._arrays[j] is None:
            (shape, dt) = self._want[j]
            self._arrays[j] = np.memmap(self.filename, dtype=dt, mode='r', offset=self._data_offsets[j], shape=shape)
        return self._arrays[j]

    def coarse_snr(self, itree):
        """Tree ``itree``'s coarse SNR array, memory-mapped.

        A read-only ``np.memmap``, shape ``(nchunks, ndm_out, nt_out)``, the config's dtype
        (float16 or float32). Raises IndexError for a bad ``itree``."""
        return self._array(2 * self._check_itree(itree))

    def argmax_token(self, itree):
        """Tree ``itree``'s argmax tokens, memory-mapped.

        A read-only ``np.memmap``, shape ``(nchunks, ndm_out, nt_out)``, uint32. Decode one with
        :meth:`decode`. Raises IndexError for a bad ``itree``."""
        return self._array(2 * self._check_itree(itree) + 1)

    def _check_itree(self, itree):
        if not (0 <= int(itree) < self.ntrees):
            raise IndexError(f'SnrMapFile: itree={itree}, expected 0 <= itree < {self.ntrees}')
        return int(itree)

    def chunk_seq(self, ichunk):
        """The FPGA seq (int) at the start of array chunk ``ichunk``.

        This is ``(ichunk_first + ichunk) * time_samples_per_chunk * seq_per_frb_time_sample``."""
        return (self.ichunk_first + int(ichunk)) * int(self.config.time_samples_per_chunk) * self.timing['seq_per_frb_time_sample']

    def chunk_time_unix_ns(self, ichunk):
        """The unix time (int, ns) at the start of array chunk ``ichunk``.

        This is ``unix_ns_at_seq_0 + chunk_seq(ichunk) * dt_ns_per_seq``."""
        return self.timing['unix_ns_at_seq_0'] + self.chunk_seq(ichunk) * self.timing['dt_ns_per_seq']

    def xengine_metadata(self):
        """The X-engine metadata that a grouper converts this file's events with.

        Returns an XEngineMetadata: the stored metadata (``xengine_metadata_yaml``), checked against
        the file's beam id and timing; or, if there is none (CHIME runs), a minimal one made up
        from the beam id, the timing and the config's frequency zones. The made-up one has no
        beam positions, telescope geometry or noise variances, so it would fail
        ``XEngineMetadata.validate()``: it is only for converting events, and is never written
        anywhere. Raises ValueError (naming the file) if the stored metadata isn't the beam's."""

        if self.xengine_metadata_yaml is not None:
            xmd = XEngineMetadata.from_yaml_string(self.xengine_metadata_yaml)
            _check_xengine_metadata(f'SnrMapFile: {self.filename}', xmd, self.beam_id, self.timing)
            return xmd

        xmd = XEngineMetadata()
        xmd.version = XEngineMetadata.CURRENT_VERSION
        xmd.zone_nfreq = list(self.config.zone_nfreq)
        xmd.zone_nfreq_coarse = list(self.config.zone_nfreq_coarse)
        xmd.zone_freq_edges = list(self.config.zone_freq_edges)
        xmd.beam_ids = [self.beam_id]
        for k in TIMING_KEYS:
            setattr(xmd, k, self.timing[k])
        return xmd

    def steady_it0(self, itree):
        """Where tree ``itree``'s arrays are past the dedisperser's warm-up.

        Returns an int64 array ``result`` of shape ``(ndm_out,)``: element ``[ichunk, idm,
        itime]`` of the tree's arrays is steady-state (unaffected by the zero-padding before
        the chunk where the dedisperser started, ``ichunk_producer_start``) iff ``ichunk *
        nt_out + itime >= result[idm]``. This is DedispersionPlan.compute_steady_state_it0(),
        shifted to count from array chunk 0 instead of from ``ichunk_producer_start``.
        """
        nt_out = int(self.plan.trees[self._check_itree(itree)].nt_out)
        return np.asarray(self.plan.compute_steady_state_it0(itree)) - (self.ichunk_first - self.ichunk_producer_start) * nt_out

    def decode(self, itree, ichunk, idm, itime):
        """The trial that won element ``[ichunk, idm, itime]`` of tree ``itree``.

        Decodes the stored token with DedispersionPlan.decode_argmax() and decode_argmax2(), and
        adds the arrival time. Raises IndexError for an index out of range (no negative indices).

        Returns
        -------
        dict
            ``dm``, ``freq_lo_MHz``, ``freq_hi_MHz``, ``profile``, ``width_samp`` and
            ``timestamp_samp`` (the arrival time at the bottom of the band, in time samples
            from the start of the chunk), as decode_argmax2() gives them; ``arrival_seq``
            (float, ``chunk_seq(ichunk) + timestamp_samp * seq_per_frb_time_sample``) and
            ``arrival_unix_s`` (float, the same time as a unix time in seconds).
        """
        # Checked here, since numpy would read a negative ichunk from the end of the array, while
        # chunk_seq(ichunk) below would not. (decode_argmax() checks idm and itime.)
        if not (0 <= int(ichunk) < self.nchunks):
            raise IndexError(f'SnrMapFile.decode(): ichunk={ichunk}, expected 0 <= ichunk < {self.nchunks}')
        token = int(self.argmax_token(itree)[ichunk, idm, itime])
        (fmin, fmax, tlo, thi, p) = self.plan.decode_argmax(token, int(itree), int(idm), int(itime))
        (flo, fhi, dm, tsamp, wsamp) = self.plan.decode_argmax2(int(itree), fmin, fmax, tlo, thi, p)
        seq = self.chunk_seq(ichunk) + tsamp * self.timing['seq_per_frb_time_sample']
        return {'dm': dm, 'freq_lo_MHz': flo, 'freq_hi_MHz': fhi, 'profile': int(p), 'width_samp': wsamp,
                'timestamp_samp': tsamp, 'arrival_seq': seq,
                'arrival_unix_s': (self.timing['unix_ns_at_seq_0'] + seq * self.timing['dt_ns_per_seq']) * 1.0e-9}
