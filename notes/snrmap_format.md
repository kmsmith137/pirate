# Snrmap file format (format_version 1)

A snrmap file holds the SNR maps of one beam over a contiguous range of time chunks: for each
dedispersion tree, the coarse SNR array and the argmax token array of every chunk (as in
`FrbSnrMap`), plus everything needed to interpret them. It is meant for offline analysis, e.g.
running a grouper over an acquisition after the fact.

A snrmap file is a standard ASDF file (ASDF 1.0.0, ASDF standard 1.6.0): a YAML tree followed by
one uncompressed binary block per array. It can be read by python asdf, `asdftool` and asdf-cxx,
but it is written by pirate's own writer (python asdf cannot write a large file incrementally
without writing it twice, and does not align its blocks), and is normally read with pirate's
reader, which memory-maps the arrays and checks the file against the running build. In python:

- `pirate_frb.SnrMapWriter` writes a file (see "Writing" below);
- `pirate_frb.SnrMapFile` reads one (see "Reading" below).

This page is the specification. The python module `pirate_frb/SnrMapFile.py` implements it and
must be kept in sync with it.

## What a file holds

For each chunk, and each tree `t` of the DedispersionConfig that ran:

- `coarse_snr[t]`, shape `(ndm_out[t], nt_out[t])`, float16 or float32 (the config's `dtype`);
- `argmax_token[t]`, the same shape, uint32: which trial (frequency subband, peak-finding
  profile, fine DM and arrival time) won each element of `coarse_snr[t]`.

The trees are ragged: a config has 1 to 10 trees, each with its own shape. In the file, each
array has a leading chunk axis: `coarse_snr[t]` is stored as one array of shape
`(nchunks, ndm_out[t], nt_out[t])`. So one chunk is a contiguous range of bytes in each array (a
contiguous write when writing, a contiguous read for a time window), while a DM row across all
chunks is strided.

To interpret the arrays, the file also holds:

- **the postfilled DedispersionConfig that actually ran** (pirate's producers override
  `zone_nfreq`, `zone_nfreq_coarse`, `zone_freq_edges` and `time_sample_ms` from the data, so the
  config file on disk is not enough). The tree geometry and the decoding of tokens come from this config alone;
- **the timing**: FPGA seq per time sample, ns per seq, and the unix time of seq 0;
- **chunk indices**: the absolute index of the file's first chunk, and of the chunk where the
  dedisperser started (which tells which early chunks are still warming up);
- **the beam id** (the X-engine beam id, not an index);
- provenance: who wrote the file, when, from what.

One file covers one beam and one contiguous range of chunks; a file never spans a gap
(`run offline_dedisperser` refuses an acquisition whose chunks aren't contiguous). Sizes: the SNR maps of pirate's configs are about 2 to 6 MB
per chunk per beam (4 to 10 GB per beam-hour); for float16 configs the tokens are two thirds of
the bytes. There is no compression (it would cost partial reads through mmap).

File names are `<dir>/snrmap_beam<beam_id>_chunk<ichunk_first>.asdf`, decimal, no zero padding
(e.g. `snrmap_beam10_chunk970.asdf`). The name is for humans and globbing: readers trust the
YAML tree, not the name.

## 1. Layout

    offset 0      "#ASDF 1.0.0\n#ASDF_STANDARD 1.6.0\n"          (the ASDF header lines)
                  YAML tree: "%YAML 1.1\n" ... "...\n"           (section 2)
                  padding: space characters (0x20), 0 to 4095 bytes
    H[0]          block 0 header, 54 bytes                       (section 3)
    D[0]          block 0 data: used_size[0] bytes
                  then allocated_size[0] - used_size[0] unused bytes (zeros)
    H[1]          block 1 header
    D[1]          block 1 data ...
    ...
    D[n-1]        block n-1 data: used_size[n-1] bytes (no unused bytes)
    I             block index, to the end of the file              (section 5)

There are n = 2 * ntrees blocks, tree-major: block `j = 2*itree` is `trees[itree].coarse_snr`
and block `j = 2*itree + 1` is `trees[itree].argmax_token`. There are no other bytes: no comment
lines after the header lines, nothing after the block index.

**Alignment rule.** Every block's data starts on a 4096-byte boundary. With `T` the byte count
of the header lines plus the YAML tree (through the final `"...\n"`), and `roundup(x)` the
smallest multiple of 4096 that is `>= x`:

    D[0]   = roundup(T + 54)
    D[j+1] = roundup(D[j] + used_size[j] + 54)
    H[j]   = D[j] - 54
    allocated_size[j] = D[j+1] - 54 - D[j]      (j < n-1)
    allocated_size[n-1] = used_size[n-1]
    I      = D[n-1] + used_size[n-1]

Why this is legal ASDF (from the ASDF standard's "Low-level file layout" page): "the tree may be
followed by some unused space", which "may be filled with any content (as long as it doesn't
contain the block_magic_token)"; spaces are recommended. Within a block, the data is "followed by
allocated_space - used_space bytes of unused data", whose content "is not enforced". The block
index "must appear immediately after the allocated space for the last block". So the padding goes
after the tree and inside `allocated_size`, never between blocks.

**Array data.** Block j holds one C-order array of shape `(nchunks, ndm_out, nt_out)`,
little-endian: float16 or float32 for `coarse_snr` (the config's `dtype`), uint32 for
`argmax_token`. Chunk c (`0 <= c < nchunks`) occupies bytes `[D[j] + c*S, D[j] + (c+1)*S)`, with
`S = ndm_out * nt_out * itemsize`, and `used_size[j] = nchunks * S`.

## 2. The YAML tree

The writer emits it with PyYAML (`yaml.dump` with a `yaml.SafeDumper` subclass;
`sort_keys=False, default_flow_style=False, indent=4, width=100, explicit_start=True,
explicit_end=True, version=(1, 1), tags={'!': 'tag:stsci.edu:asdf/'}, allow_unicode=False`; the
`!core/ndarray-1.1.0` and `!core/software-1.0.0` mappings in flow style; multi-line strings in
literal block style, `|` or `|-`; no YAML anchors or aliases). The writer parses its own YAML
back and raises if any value differs from what it meant to write. Readers parse the YAML; they
must not depend on its formatting. The tags are exactly those python asdf 5.3.1 writes for ASDF
standard 1.6.0: `core/asdf-1.1.0`, `core/software-1.0.0`, `core/ndarray-1.1.0`.

An example tree, as written by `SnrMapWriter` for the 3185 chunks of one beam of a toy
acquisition (config [`configs/dedispersion/toy.yml`](../configs/dedispersion/toy.yml),
postfilled; the two embedded yamls and the command line abbreviated here with `[...]`):

    %YAML 1.1
    %TAG ! tag:stsci.edu:asdf/
    --- !core/asdf-1.1.0
    asdf_library: !core/software-1.0.0 {name: pirate_frb, version: 1.5.0, homepage: 'https://github.com/kmsmith137/pirate',
        author: pirate_frb.SnrMapWriter}
    pirate_snrmap:
        format_version: 1
        argmax_token_encoding: 1
        beam_id: 10
        ichunk_first: 970
        nchunks: 3185
        ichunk_producer_start: 970
        timing:
            seq_per_frb_time_sample: 195
            dt_ns_per_seq: 5120
            unix_ns_at_seq_0: 1793208816500498944
        dedispersion_config: |-
            zone_nfreq: [640]
            zone_nfreq_coarse: [160]
            zone_freq_edges: [400, 800]
            time_sample_ms: 0.99839999999999995
            [...]
        dedispersion_plan: |-
            dtype: float32
            nfreq: 640
            [...]
        pipeline_config: null
        xengine_metadata: |-
            version: 3
            zone_nfreq: [640]
            zone_nfreq_coarse: [160]
            [...]
        provenance:
            pirate_version: 1.5.0
            pirate_git_commit: b4b1b76a96d93203349afb5e80c67a63f26c6bb3
            pirate_git_dirty: false
            host: cf05.site.chord-observatory.ca
            created_utc: '2026-12-17T23:43:22Z'
            command:
            - [...]
            input_path: /home/kmsmith/pirate_toy/toy_stream_26_10_28_173351
        trees:
        -   coarse_snr: !core/ndarray-1.1.0 {source: 0, datatype: float32, byteorder: little, shape: [3185,
                    512, 32]}
            argmax_token: !core/ndarray-1.1.0 {source: 1, datatype: uint32, byteorder: little, shape: [3185,
                    512, 32]}
        -   coarse_snr: !core/ndarray-1.1.0 {source: 2, datatype: float32, byteorder: little, shape: [3185,
                    128, 16]}
            argmax_token: !core/ndarray-1.1.0 {source: 3, datatype: uint32, byteorder: little, shape: [3185,
                    128, 16]}
        -   [...]
    ...

(The toy acquisition's timing is 195 seq of 5120 ns per sample, i.e. 0.9984 ms, which is why the
postfilled `time_sample_ms` differs from toy.yml's 1.0.)

The root mapping has exactly two keys, `asdf_library` and `pirate_snrmap`.

- **`asdf_library`** (`!core/software-1.0.0`): `name: pirate_frb`, `version:` the installed
  pirate_frb version (`'unknown'` if unavailable), `homepage`, `author: pirate_frb.SnrMapWriter`.
  Informational.

**`pirate_snrmap`**, in this order:

| key | type | meaning |
|---|---|---|
| `format_version` | int | 1 (`SnrMapFile.FORMAT_VERSION`). |
| `argmax_token_encoding` | int | `DedispersionPlan.argmax_token_encoding` of the pirate_frb build that wrote the file. |
| `beam_id` | int | the beam's X-engine beam id (CHIME: the L1 beam id, e.g. 2121). |
| `ichunk_first` | int >= 0 | absolute chunk index of array chunk 0. Absolute chunk i covers FPGA seq `[i*N*S, (i+1)*N*S)`, `N` = the config's `time_samples_per_chunk`, `S` = `seq_per_frb_time_sample`. |
| `nchunks` | int > 0 | the number of chunks in the arrays; the file covers absolute chunks `ichunk_first` to `ichunk_first + nchunks - 1`. |
| `ichunk_producer_start` | int, `0 <= . <= ichunk_first` | absolute index of the first chunk the dedisperser processed for this beam (its warm-up starts there). `run offline_dedisperser` writes `ichunk_first`. In a CHIME run, it is the first chunk of the prelude (below). |
| `timing.seq_per_frb_time_sample` | int > 0 | FPGA seq per time sample (CHIME: 384). Name as in XEngineMetadata. |
| `timing.dt_ns_per_seq` | int > 0 | ns per seq (CHIME: 2560). |
| `timing.unix_ns_at_seq_0` | int | unix time of seq 0, in ns (CHIME: `frame0_nano`). |
| `dedispersion_config` | str | `DedispersionConfig.to_yaml_string()` of the config that ran (postfilled). The only source of geometry and decoding rules. |
| `dedispersion_plan` | str | `to_yaml_string()` of the minimal plan built from that config. Never adopted; readers cross-check it (`DedispersionPlan.from_yaml_string()`). |
| `pipeline_config` | str or null | CHIME runs: the pipeline that was run, as yaml (`pirate_frb.vibe_coded.Pipeline`); null if there is none. Informational. Some files don't have this key, and some have another one, `rfi_config`, with a part of the pipeline. |
| `xengine_metadata` | str or null | `XEngineMetadata.to_yaml_string()`, frequency-scrubbed and projected to this beam (as an external grouper receives it at handshake, for one beam); null when there is none (CHIME). Its `beam_ids` is `[beam_id]`, and its timing is the file's `timing` (the writer checks both). |
| `provenance` | mapping | `pirate_version` (str or null), `pirate_git_commit` (str or null), `pirate_git_dirty` (bool or null), `host` (str), `created_utc` (str, `YYYY-MM-DDTHH:MM:SSZ`), `command` (list of str: the writer's `sys.argv`), `input_path` (str or null). Informational; ignored when comparing files. |
| `trees` | list of `ntrees` mappings | each exactly `{coarse_snr: ndarray, argmax_token: ndarray}`. |

Each ndarray node is `!core/ndarray-1.1.0` with exactly the keys `source` (the block number j of
section 1), `datatype` (`float16`, `float32` or `uint32`), `byteorder` (`little`) and `shape`
(`[nchunks, ndm_out, nt_out]`). No `offset` or `strides`.

Not stored, on purpose: per-tree Dcore values (the tokens carry Dcore), argmax encoding strings,
`time_sample_ms` (it is in the config), per-tree geometry such as DM ranges (it is in the plan,
which the config determines).

Note: decoding uses the config's `time_sample_ms` (which converts delays to DM), while absolute
times use the `timing` integers. The writer requires the two to agree to a relative 1e-9
(`dt_ns_per_seq * seq_per_frb_time_sample / 1e6` against `time_sample_ms`), as every grouper does,
so that any file can be replayed through a grouper.

## 3. Block headers

54 bytes at `H[j]`, all integers big-endian (python `struct` format `'>4sHI4sQQQ16s'`):

| offset in header | size | field | value |
|---|---|---|---|
| 0 | 4 | block magic | `d3 42 4c 4b` |
| 4 | 2 | header_size | 48 (the bytes that follow, not counting magic and this field) |
| 6 | 4 | flags | 0 (not streamed) |
| 10 | 4 | compression | `00 00 00 00` (none) |
| 14 | 8 | allocated_size | section 1 |
| 22 | 8 | used_size | `nchunks * S` |
| 30 | 8 | data_size | `= used_size` (the ASDF standard requires it when uncompressed) |
| 38 | 16 | checksum | md5 of the block's used data |

The checksum is zero while the file is unfinished (`NAME.tmp`, section 8; zero means "no
checksum" in ASDF), and is always set in a finished file.

## 4. Alignment, byte order

- Data offsets are multiples of 4096, so every memory-mapped array is page-aligned (any dtype is
  aligned, for numpy and for typed C++ access). Header offsets are 54 bytes before.
- Array bytes are little-endian, declared per array (`byteorder: little`). The writer requires
  little-endian input dtypes (`<f2`, `<f4`, `<u4`, numpy's native dtypes on x86) and refuses
  others rather than converting. Block-header integers are big-endian, per the ASDF standard.

## 5. Block index

From offset `I` to the end of the file, exactly the bytes python asdf writes:

    #ASDF BLOCK INDEX
    %YAML 1.1
    ---
    - H[0]
    - H[1]
    ...
    ...

i.e. `b'#ASDF BLOCK INDEX\n%YAML 1.1\n---\n'`, then one line `b'- %d\n' % H[j]` per block (the
offsets of the block magics, in decimal), then `b'...\n'`.

## 6. Finding the blocks

- **With the index** (python asdf, `lazy_load=True`): search backwards from the end of the file
  for `#ASDF BLOCK INDEX`, and parse the offsets.
- **Without it** (asdf-cxx always; python asdf with `lazy_load=False`): after the tree's
  `"...\n"`, skip bytes until the block magic (at most 4095 bytes of padding), then repeatedly
  read the 54-byte header and skip `allocated_size` bytes to the next header.
- **`SnrMapFile`** checks the two header lines and `%YAML 1.1` in its first 64 KiB read (so a
  non-ASDF file is refused at once), reads on until the tree's `"\n...\n"` but refuses a tree
  longer than 16 MiB, walks the blocks without the index, and checks every block header (magic,
  header_size 48, flags 0, no compression, used_size = data_size = the size the plan gives,
  allocated_size >= used_size, data offset a multiple of 4096). It then requires the bytes from
  the end of the last block to the end of the file to equal the block index it would have
  written, so that a truncated or extended file is refused. The alignment check means that a
  future writer (e.g. in C++) that broke the alignment rule would be caught, not silently
  accepted.

## 7. Versioning

Two integers, both checked strictly by `SnrMapFile`, before anything else is read:

- **`format_version`** (`SnrMapFile.FORMAT_VERSION`, currently 1). Bump it for any change a
  reader must understand. The reader accepts exactly the version it knows. (It ignores YAML keys
  it does not know, so a purely informational new key needs no bump.)
- **`argmax_token_encoding`**: the version number of the encoding of the argmax tokens, i.e. the
  token's bit layout (documented in `include/pirate/PeakFindingKernel.hpp`) together with what
  `DedispersionPlan.decode_argmax()` makes of its fields. It is the C++ constant
  `DedispersionPlan::argmax_token_encoding` (`include/pirate/DedispersionPlan.hpp`), exposed to
  python as `DedispersionPlan.argmax_token_encoding`. Bump it whenever either changes. A reader
  refuses a file with another value, so a stored token is never decoded under the wrong rules.
  The consequence: after a bump, older files are refused as a whole, until someone writes a
  converter.

Either mismatch is a ValueError naming the field and both values. In the same way, the reader
rebuilds the plan from the stored config and refuses the file if the stored plan disagrees with
it (e.g. after a change in how trees are derived from a config).

## 8. Writing protocol

The writer takes `nchunks` up front, and fills a pre-sized file chunk by chunk. A finished file
appears under its name only when it is complete:

1. Create `NAME.tmp` with `O_CREAT|O_EXCL` (this refuses an existing `NAME.tmp`; `NAME` must
   not exist either).
2. Write the header lines, the YAML tree (with the final shapes), the padding, and every block
   header (final sizes, checksums zero). `ftruncate()` the file to `I`, the end of the last
   block: the file is sparse, no zeros are written.
3. Per chunk: one `pwrite()` per block, at `D[j] + c*S`, and an update of that block's running
   md5. Chunks are written strictly in order (the md5s are running). Nothing is ever appended,
   and nothing earlier in the file changes.
4. When all `nchunks` chunks are written: patch the 16-byte checksums at `H[j] + 38`, write the
   block index at `I`, `fsync()`, `link(NAME.tmp, NAME)`, `unlink(NAME.tmp)`, `fsync()` the
   directory.
5. Otherwise (an exception, KeyboardInterrupt, or fewer chunks than promised): delete
   `NAME.tmp`. No partial file ever appears under `NAME`.

`link()` rather than `rename()`: `rename()` would silently replace a `NAME` that another writer
of the same name finished after this writer checked; `link()` fails with FileExistsError
instead (atomic on ext4 and NFS), and the writer then deletes its `NAME.tmp`. A crash between
the two calls leaves a finished `NAME` plus a `NAME.tmp`, which only makes the next writer of
`NAME` refuse. A hard kill (e.g. SIGKILL) during writing leaves `NAME.tmp`, which readers never
open, and which must be deleted by hand before `NAME` can be written.

Not supported (now): finishing a truncated file, files of unknown length (a real-time dump
would need it: pre-size for a maximum and record the count at the end), an interleaved layout.

## Reading

**With pirate.** `SnrMapFile(path)` checks the file (sections 6 and 7) and memory-maps the
arrays, so reading a window of chunks reads only those bytes from disk:

    from pirate_frb import SnrMapFile

    f = SnrMapFile(path)                 # verify=True also checks the md5s (reads everything)
    snr = f.coarse_snr(itree)            # read-only np.memmap, (nchunks, ndm_out, nt_out)
    tok = f.argmax_token(itree)          # uint32, the same shape
    f.decode(itree, ichunk, idm, itime)  # DM, frequency range, width, arrival time, ...

Decoding a token needs a pirate_frb build with the file's `argmax_token_encoding`: the
DedispersionPlan built from the stored config does it (`DedispersionPlan.decode_argmax()`,
which `SnrMapFile.decode()` calls). `SnrMapFile.steady_it0()` says where each DM row is past the
dedisperser's warm-up, and `SnrMapFile.chunk_time_unix_ns()` gives absolute times. Anything
malformed or incompatible is a ValueError naming the file.

**Through the grouper.** `pirate_frb run offline_grouper PATH ...` replays snrmap files (or
directories of them) through a grouper, as the live server would have run it (see "Example
code" in [`notes/grouper_interface.md`](grouper_interface.md)). By default it runs the grouper that the stored config
names (its `grouper:` block); CHIME runs store no grouper, so they need `-c YAML`.

**With python asdf.** `asdf.open(path, memmap=True)` gives the arrays as memory maps, under
`af['pirate_snrmap']['trees'][itree]['coarse_snr']` (and `'argmax_token'`). Without
`memmap=True`, python asdf (5.x) reads a whole block (all chunks of one array) on the first
access to it. `validate_checksums=True` checks the md5s as blocks are read. Python asdf does not
check the versions, and cannot decode tokens.

**Other tools.** `asdftool info path` prints the tree. The YAML tree is plain text at the start
of the file: `sed '/^[.][.][.]$/q' path` prints it.
In C++, asdf-cxx (compiled into libpirate) reads the files, reading whole blocks.

## Writing

**`SnrMapWriter`** (python) writes one file: it takes the config that ran, `nchunks` and the
metadata of section 2 in its constructor, then one chunk at a time (numpy or GPU arrays, e.g.
an `FrbSnrMap`'s `coarse_snr` and `argmax_token` lists), and is used as a context manager, which
finishes the file on a normal exit and deletes it on an exception:

    from pirate_frb import SnrMapWriter

    with SnrMapWriter(path, config, nchunks, beam_id=..., ichunk_first=...,
                      ichunk_producer_start=..., seq_per_frb_time_sample=...,
                      dt_ns_per_seq=..., unix_ns_at_seq_0=...) as w:
        for each chunk:
            w.write_chunk(coarse_snr_list, argmax_token_list, ichunk=...)

The two producers in pirate:

- `pirate_frb run offline_dedisperser ACQDIR CONFIG --snrmap-dir DIR` writes one file per beam,
  `DIR/snrmap_beam<beam_id>_chunk<ichunk_first>.asdf`, from the `FrbSnrMap` of each chunk
  (`ichunk_first` is the first frame's `time_chunk_index`), with the first frame's X-engine
  metadata. With `--max-chunks N`, each file holds the first N chunks of its beam.
- The CHIME port (`pirate_frb cfrb run_acq`) writes `snrmap.asdf` into each beam's run
  directory, one chunk per data block, with no X-engine metadata. Its chunks are on the absolute
  chunk grid: `ichunk_first` = the first data block's FPGA count / (384 *
  time_samples_per_chunk), and `run_acq` refuses data that do not start on that grid. Before the
  data, the dedisperser has processed a "prelude" (the beginning of the data, played backwards), which is not
  in the file: `ichunk_producer_start` is `ichunk_first` minus the chunks of the prelude. The
  timing is CHIME's: 384 FPGA counts per sample, 2560 ns per count, and the data files'
  `frame0_nano`.
