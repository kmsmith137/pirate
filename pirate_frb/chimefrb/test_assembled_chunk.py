"""Randomized unit tests for pirate_frb.chimefrb.AssembledChunk.

Dispatched from ``python -m pirate_frb test --cfrb``.

This file also holds a pure-python writer and reader for the msgpack format. The writer
exists only to generate test inputs -- nothing outside this file should write these files
-- and the reader is the oracle the C++ parser and decode kernels are checked against.

WHAT THIS FILE CANNOT ESTABLISH: the python reader here is a second implementation written
from the same reading of ch_frb_io as the C++ one, so a shared misreading of the format
would pass every test below. That is what the spot checks in ``misc/chimefrb/spot_checks/`` are for --
they link the real ch_frb_io reader, writer and decode. See notes/chimefrb.md.
"""

import copy
import os
import struct

import numpy as np

from . import AssembledChunk
from ..core import SlabAllocator
from ..utils import atomic_print
from .testutils import default_rng as _default_rng


# The format's fixed header string, and the only version we generate or accept.
FORMAT_MAGIC = b'assembled_chunk in msgpack format'
FORMAT_VERSION = 2

# Where test files go. tmpfs, so a full-size chunk costs a few ms; falls back to $TMPDIR.
_SCRATCH_DIR = '/dev/shm' if os.path.isdir('/dev/shm') else None


####################################################################################################
#
# Pure-python msgpack writer.
#
# msgpack scalars are BIG-endian; the 'bin' bodies are raw little-endian x86 memory. The
# width of an integer or bin header is a free choice for the writer, so pack_uint() and
# pack_bin() take a 'width' argument: randomizing it is how we check that the C++ reader
# handles every legal encoding rather than just the one ch_frb_io happens to emit.


def pack_uint(value, width=None):
    """Encode a nonnegative int. 'width' in {1,2,4,8} forces an encoding; None picks the smallest."""

    assert value >= 0
    if width is None:
        width = 1 if value < 0x80 else (1 if value <= 0xff else (2 if value <= 0xffff else (4 if value <= 0xffffffff else 8)))
        if value < 0x80:
            return struct.pack('>B', value)          # positive fixint
    if width == 1:
        assert value <= 0xff
        return b'\xcc' + struct.pack('>B', value)
    if width == 2:
        assert value <= 0xffff
        return b'\xcd' + struct.pack('>H', value)
    if width == 4:
        assert value <= 0xffffffff
        return b'\xce' + struct.pack('>I', value)
    assert width == 8
    return b'\xcf' + struct.pack('>Q', value)


def pack_bin(payload, width=None):
    """Encode a bytes payload as a msgpack 'bin'. 'width' in {1,2,4} forces the header width."""

    n = len(payload)
    if width is None:
        width = 1 if n <= 0xff else (2 if n <= 0xffff else 4)
    if width == 1:
        assert n <= 0xff
        return b'\xc4' + struct.pack('>B', n) + payload
    if width == 2:
        assert n <= 0xffff
        return b'\xc5' + struct.pack('>H', n) + payload
    assert width == 4
    return b'\xc6' + struct.pack('>I', n) + payload


def pack_str(s):
    assert len(s) <= 0xff
    return b'\xd9' + struct.pack('>B', len(s)) + s


def pack_array_header(nitems):
    return b'\xdc' + struct.pack('>H', nitems)


class Chunk:
    """One chunk's contents, in the form the writer and reader both use.

    Attribute names match ``AssembledChunk``, so a test can compare the two field by field.
    """

    def __init__(self, beam_id, nupfreq, nt_per_packet, fpga_counts_per_sample, binning,
                 nfreq_coarse, nt_coarse, fpga_begin, frame0_nano, nrfifreq, has_rfi_mask,
                 scales, offsets, data, rfi_mask):
        self.version = FORMAT_VERSION
        self.compression = 0
        self.beam_id = beam_id
        self.nupfreq = nupfreq
        self.nt_per_packet = nt_per_packet
        self.fpga_counts_per_sample = fpga_counts_per_sample
        self.binning = binning
        self.nfreq_coarse = nfreq_coarse
        self.nt_coarse = nt_coarse
        self.nt_per_chunk = nt_coarse * nt_per_packet
        self.nscales = nfreq_coarse * nt_coarse
        self.ndata = nfreq_coarse * nupfreq * self.nt_per_chunk
        self.fpga_begin = fpga_begin
        self.fpga_end = fpga_begin + self.nt_per_chunk * fpga_counts_per_sample * binning
        self.frame0_nano = frame0_nano
        self.nrfifreq = nrfifreq
        self.has_rfi_mask = has_rfi_mask
        self.scales = scales        # float32 (nfreq_coarse, nt_coarse)
        self.offsets = offsets      # float32 (nfreq_coarse, nt_coarse)
        self.data = data            # uint8   (nfreq, nt)
        self.rfi_mask = rfi_mask    # uint8   (nrfifreq, nt/8), or None

    @property
    def nfreq(self):
        return self.nfreq_coarse * self.nupfreq

    @property
    def nt(self):
        return self.nt_per_chunk

    def to_msgpack(self, rng=None, version=FORMAT_VERSION, compression=0):
        """Serialize to msgpack.

        'version' and 'compression' are overridable so tests can build files the reader is supposed
        to REJECT."""

        # Randomize the encoding widths where the writer has a free choice, so that the
        # reader is exercised on more than the one encoding ch_frb_io emits.
        def w_int(v, lo=1):
            if rng is None:
                return None
            choices = [x for x in (1, 2, 4, 8) if x >= lo and v <= (1 << (8*x)) - 1]
            return choices[rng.integers(len(choices))] if choices else None

        def w_bin(payload):
            if rng is None:
                return None
            n = len(payload)
            choices = [x for x in (1, 2, 4) if n <= (1 << (8*x)) - 1]
            return choices[rng.integers(len(choices))] if choices else None

        sc = np.ascontiguousarray(self.scales, dtype=np.float32).tobytes()
        of = np.ascontiguousarray(self.offsets, dtype=np.float32).tobytes()
        da = np.ascontiguousarray(self.data, dtype=np.uint8).tobytes()
        rm = (np.ascontiguousarray(self.rfi_mask, dtype=np.uint8).tobytes()
              if (self.has_rfi_mask and self.rfi_mask is not None) else b'')

        nitems = 21 if version == 2 else 17
        out = [pack_array_header(nitems),
               pack_str(FORMAT_MAGIC),
               pack_uint(version, 1),
               pack_uint(compression, 1),
               pack_uint(len(da), w_int(len(da))),
               pack_uint(self.beam_id, w_int(self.beam_id)),
               pack_uint(self.nupfreq, w_int(self.nupfreq)),
               pack_uint(self.nt_per_packet, w_int(self.nt_per_packet)),
               pack_uint(self.fpga_counts_per_sample, w_int(self.fpga_counts_per_sample)),
               pack_uint(self.nt_coarse, w_int(self.nt_coarse)),
               pack_uint(self.nscales, w_int(self.nscales)),
               pack_uint(self.ndata, w_int(self.ndata)),
               pack_uint(self.fpga_begin, w_int(self.fpga_begin)),
               pack_uint(self.fpga_end - self.fpga_begin, w_int(self.fpga_end - self.fpga_begin)),
               pack_uint(self.binning, w_int(self.binning)),
               pack_bin(sc, w_bin(sc)),
               pack_bin(of, w_bin(of)),
               pack_bin(da, w_bin(da))]

        if version == 2:
            out += [pack_uint(self.frame0_nano, w_int(self.frame0_nano)),
                    pack_uint(self.nrfifreq, w_int(self.nrfifreq)),
                    b'\xc3' if self.has_rfi_mask else b'\xc2',
                    pack_bin(rm, w_bin(rm))]

        return b''.join(out)


####################################################################################################
#
# Pure-python msgpack reader (the oracle), and the reference decode.


class _Cursor:
    def __init__(self, buf):
        self.buf = buf
        self.p = 0

    def u8(self):
        v = self.buf[self.p]
        self.p += 1
        return v

    def get_uint(self):
        tag = self.u8()
        if tag < 0x80:
            return tag
        if tag == 0xcc:
            v = self.buf[self.p]; self.p += 1; return v
        if tag == 0xcd:
            v = struct.unpack_from('>H', self.buf, self.p)[0]; self.p += 2; return v
        if tag == 0xce:
            v = struct.unpack_from('>I', self.buf, self.p)[0]; self.p += 4; return v
        if tag == 0xcf:
            v = struct.unpack_from('>Q', self.buf, self.p)[0]; self.p += 8; return v
        raise RuntimeError(f'unexpected msgpack integer tag 0x{tag:02x}')

    def get_bool(self):
        tag = self.u8()
        if tag == 0xc2:
            return False
        if tag == 0xc3:
            return True
        raise RuntimeError(f'unexpected msgpack bool tag 0x{tag:02x}')

    def get_str(self):
        tag = self.u8()
        n = (tag & 0x1f) if (tag & 0xe0) == 0xa0 else self.u8()
        s = bytes(self.buf[self.p : self.p+n]); self.p += n
        return s

    def get_bin(self):
        tag = self.u8()
        if tag == 0xc4:
            n = self.buf[self.p]; self.p += 1
        elif tag == 0xc5:
            n = struct.unpack_from('>H', self.buf, self.p)[0]; self.p += 2
        elif tag == 0xc6:
            n = struct.unpack_from('>I', self.buf, self.p)[0]; self.p += 4
        else:
            raise RuntimeError(f'unexpected msgpack bin tag 0x{tag:02x}')
        b = bytes(self.buf[self.p : self.p+n]); self.p += n
        return b

    def get_array_header(self):
        tag = self.u8()
        if (tag & 0xf0) == 0x90:
            return tag & 0x0f
        if tag == 0xdc:
            n = struct.unpack_from('>H', self.buf, self.p)[0]; self.p += 2; return n
        if tag == 0xdd:
            n = struct.unpack_from('>I', self.buf, self.p)[0]; self.p += 4; return n
        raise RuntimeError(f'unexpected msgpack array tag 0x{tag:02x}')


def read_msgpack(filename):
    """Pure-python reader. Returns a Chunk.

    This is the unit tests' oracle -- it is deliberately a straight-line transcription of the
    format, with no attempt to be fast."""

    with open(filename, 'rb') as f:
        buf = f.read()

    cur = _Cursor(buf)
    nitems = cur.get_array_header()
    magic = cur.get_str()
    assert magic == FORMAT_MAGIC, f'bad header string {magic!r}'
    version = cur.get_uint()
    assert nitems == (21 if version == 2 else 17), f'{nitems} items for version {version}'

    compression = cur.get_uint()
    data_size = cur.get_uint()
    beam_id = cur.get_uint()
    nupfreq = cur.get_uint()
    nt_per_packet = cur.get_uint()
    fpga_counts_per_sample = cur.get_uint()
    nt_coarse = cur.get_uint()
    nscales = cur.get_uint()
    ndata = cur.get_uint()
    fpga_begin = cur.get_uint()
    cur.get_uint()   # fpga_end - fpga_begin; recomputed by the Chunk constructor
    binning = cur.get_uint()

    nfreq_coarse = nscales // nt_coarse
    nt_per_chunk = nt_coarse * nt_per_packet

    scales = np.frombuffer(cur.get_bin(), dtype=np.float32).reshape(nfreq_coarse, nt_coarse)
    offsets = np.frombuffer(cur.get_bin(), dtype=np.float32).reshape(nfreq_coarse, nt_coarse)
    data = np.frombuffer(cur.get_bin(), dtype=np.uint8).reshape(nfreq_coarse*nupfreq, nt_per_chunk)

    frame0_nano, nrfifreq, has_rfi_mask, rfi_mask = 0, 0, False, None
    if version == 2:
        frame0_nano = cur.get_uint()
        nrfifreq = cur.get_uint()
        has_rfi_mask = cur.get_bool()
        mask_bytes = cur.get_bin()
        if has_rfi_mask:
            rfi_mask = np.frombuffer(mask_bytes, dtype=np.uint8).reshape(nrfifreq, nt_per_chunk // 8)
        else:
            nrfifreq = 0

    assert cur.p == len(buf), f'{len(buf) - cur.p} trailing bytes'
    assert compression == 0, f'compression={compression}'
    assert data_size == ndata

    return Chunk(beam_id, nupfreq, nt_per_packet, fpga_counts_per_sample, binning,
                 nfreq_coarse, nt_coarse, fpga_begin, frame0_nano, nrfifreq, has_rfi_mask,
                 scales, offsets, data, rfi_mask)


def _broadcast_rfimask(chunk):
    """Unpack the bit-packed mask to a (nfreq, nt) float32 array of 0.0/1.0.

    LSB-first within each byte, and the frequency axis is nrfifreq (coarser than nfreq), so
    each mask row covers nfreq/nrfifreq fine channels.
    """

    bits = np.unpackbits(chunk.rfi_mask, axis=1, bitorder='little').astype(np.float32)
    fdiv = chunk.nfreq // chunk.nrfifreq
    return np.repeat(bits, fdiv, axis=0)


def decode_intensity_reference(chunk, apply_rfimask, scale=1.0):
    """Reference decode, in plain float32 (see the tolerance note in test_decode()).

    'scale' multiplies the scales and offsets first, each product rounded to float32, as
    AssembledChunk.decode_intensity() does; the reference then rounds the multiply and the
    add separately where the kernel fuses them.
    """

    d = chunk.data.reshape(chunk.nfreq_coarse, chunk.nupfreq, chunk.nt_coarse, chunk.nt_per_packet)
    sc = (chunk.scales.astype(np.float32) * np.float32(scale))[:, None, :, None]
    of = (chunk.offsets.astype(np.float32) * np.float32(scale))[:, None, :, None]
    out = (sc * d.astype(np.float32) + of)
    out = out.reshape(chunk.nfreq, chunk.nt)
    if apply_rfimask:
        out = out * _broadcast_rfimask(chunk)
    return np.ascontiguousarray(out, dtype=np.float32)


def decode_weights_reference(chunk, apply_rfimask):
    w = ((chunk.data != 0) & (chunk.data != 255)).astype(np.float32)
    if apply_rfimask:
        w = w * _broadcast_rfimask(chunk)
    return np.ascontiguousarray(w, dtype=np.float32)


def intensity_tolerance(chunk, scale=1.0):
    """The largest disagreement possible between our kernel's intensity and the reference's.

    Elementwise-derived, then maximized. The disagreement is between our kernel's single fused
    multiply-add and the reference's separate multiply and add, with both starting from the same
    float32 products scales*scale and offsets*scale.

    With u = eps_f32/2 the unit roundoff,
        reference = (s*x*(1+d1) + o)*(1+d2),  kernel = (s*x + o)*(1+d3),  |di| <= u
        |difference| <= u*|s*x| + 2*u*|s*x + o| <= eps_f32 * (2*|s*x| + |o|)

    This is a bound, not a fitted number: it must be an ABSOLUTE tolerance, because
    offset = -128*scale + mean makes the intensity scale*(x-128) + mean, so the two terms
    nearly cancel for x near 128 and a relative tolerance on the result is meaningless.
    """

    d = chunk.data.reshape(chunk.nfreq_coarse, chunk.nupfreq, chunk.nt_coarse, chunk.nt_per_packet)
    sc = (chunk.scales.astype(np.float32) * np.float32(scale)).astype(np.float64)
    of = (chunk.offsets.astype(np.float32) * np.float32(scale)).astype(np.float64)
    sx = np.abs(sc[:, None, :, None] * d)
    return float(np.finfo(np.float32).eps * np.max(2.0*sx + np.abs(of[:, None, :, None])))


####################################################################################################
#
# Randomization.


def random_chunk_data(rng, nfreq_coarse, nupfreq, nt, p_one, p_some, p_all):
    """A random 'data' array for a Chunk: uint8, shape (nfreq_coarse*nupfreq, nt).

    A sample is called missing if its value is 0 or 255. Here the missing samples are correlated
    between the fine channels of a coarse channel, since ChimeDequantizationKernel masks the whole
    coarse channel if one of its fine channels is missing. For each (coarse channel, time sample),
    independently:

      - with probability p_one, one fine channel is missing
      - with probability p_some, several are missing, but not all (needs nupfreq > 2, otherwise
        this is the same as p_one)
      - with probability p_all, all of them are missing, as in almost all real data
      - otherwise none is missing.

    If nupfreq = 1, then the first three are the same. Each probability is a number, or an array of
    shape (nfreq_coarse, 1).
    """

    shape = (nfreq_coarse, nt)
    u = rng.uniform(size=shape)
    n_some = rng.integers(2, nupfreq, size=shape) if (nupfreq > 2) else 1
    nmiss = np.select([u < p_one, u < p_one + p_some, u < p_one + p_some + p_all], [1, n_some, nupfreq], default=0)

    # The missing fine channels are consecutive (cyclically), starting anywhere.
    start = rng.integers(0, nupfreq, size=shape)
    iup = np.arange(nupfreq)[None, :, None]
    missing = (iup - start[:, None, :]) % nupfreq < nmiss[:, None, :]

    # The other samples are in 1..254. The two values next to a missing one are drawn more often.
    shape = missing.shape
    data = rng.integers(1, 255, size=shape, dtype=np.uint8)
    data = np.where(rng.uniform(size=shape) < 0.05, rng.choice(np.array([1, 254], dtype=np.uint8), size=shape), data)
    data = np.where(missing, rng.choice(np.array([0, 255], dtype=np.uint8), size=shape), data)
    return data.reshape(nfreq_coarse * nupfreq, nt)


def make_random_chunk(full_size=False, force_ntpp16=False, has_rfi_mask=None, coarse_missing=False):
    """Draw a random Chunk.

    Chunks are small by default (a few KB): the C++ parser derives nfreq_coarse and
    nt_per_chunk from the file rather than hardwiring ch_frb_io's 1024s, so a test does not
    need a 17 MB file to exercise it. 'full_size=True' asks for the real CHIME geometry,
    which is worth sampling occasionally but costs ~50x more per iteration.

    'force_ntpp16' restricts nt_per_packet to 16, which is what the decode kernels support.

    'coarse_missing' is for tests of an RFI mask at the coarse frequency resolution. The data
    come from random_chunk_data(), so that no, one, some, or all of the fine channels of a coarse
    channel are missing, each an order-one fraction of the time. (Without it, the fine channels are
    independent, and it is rare that none is missing.) Also, nt_per_packet is 16, and the number of
    samples is a multiple of 32.
    """

    if full_size:
        nfreq_coarse, nupfreq, nt_per_packet, nt_coarse = 1024, 16, 16, 64
    else:
        nfreq_coarse = int(np.random.randint(1, 9))
        nupfreq = int(np.random.randint(1, 17))            # odd and even both matter
        nt_per_packet = 16 if force_ntpp16 else int(2 ** np.random.randint(2, 6))   # 4,8,16,32
        nt_coarse = int(np.random.randint(1, 9))

        if coarse_missing:
            nt_per_packet = 16
            nt_coarse = 2 * int(np.random.randint(1, 13))

    nt_per_chunk = nt_coarse * nt_per_packet
    nfreq = nfreq_coarse * nupfreq

    # An RFI mask needs nt_per_chunk divisible by 8, and its frequency axis must divide
    # nfreq (the mask is coarser than the data by an integer factor).
    fdiv_choices = [f for f in range(1, nupfreq+1) if (nupfreq % f) == 0]
    mask_ok = (nt_per_chunk % 8) == 0
    if has_rfi_mask is None:
        has_rfi_mask = mask_ok and (np.random.uniform() < 0.75)
    has_rfi_mask = bool(has_rfi_mask and mask_ok)

    nrfifreq = 0
    rfi_mask = None
    if has_rfi_mask:
        nrfifreq = nfreq // int(fdiv_choices[np.random.randint(len(fdiv_choices))])
        # Runs of set/clear bits, not uniform noise: an off-by-one in the byte or bit index
        # is invisible against noise but obvious against runs.
        nmb = nt_per_chunk // 8
        bits = np.zeros((nrfifreq, nt_per_chunk), dtype=np.uint8)
        for i in range(nrfifreq):
            t = 0
            val = int(np.random.randint(2))
            while t < nt_per_chunk:
                runlen = int(np.random.randint(1, 3*nt_per_packet + 2))
                bits[i, t:t+runlen] = val
                t += runlen
                val ^= 1
        rfi_mask = np.packbits(bits, axis=1, bitorder='little').reshape(nrfifreq, nmb)

    # Scales: zero an order-one fraction of packets, since real files have ~38% zero (those
    # are the packets that never arrived). Offsets take both signs.
    scales = np.random.uniform(0.1, 900.0, size=(nfreq_coarse, nt_coarse)).astype(np.float32)
    p_zero = np.clip(np.random.uniform(-0.1, 0.8), 0.0, 1.0)
    zero_mask = np.random.uniform(size=scales.shape) < p_zero
    scales[zero_mask] = 0.0
    offsets = np.random.uniform(-7300.0, 7300.0, size=(nfreq_coarse, nt_coarse)).astype(np.float32)
    offsets[zero_mask] = 0.0    # matches the encoder: a packet that never arrived is all zeros

    if coarse_missing:
        # The rates vary between coarse channels, and some channels have no missing samples (except
        # in the zeroed packets), so that there are mask words with no masked sample.
        rng = _default_rng()
        p = np.clip(rng.uniform(-0.3, 1.0, size=(nfreq_coarse, 1)), 0.0, 1.0)
        data = random_chunk_data(rng, nfreq_coarse, nupfreq, nt_per_chunk, 0.4*p, 0.4*p, 0.2*p)
    else:
        data = np.random.randint(0, 256, size=(nfreq, nt_per_chunk), dtype=np.uint8)

    data = data.reshape(nfreq_coarse, nupfreq, nt_coarse, nt_per_packet)
    data[zero_mask[:, None, :, None].repeat(nupfreq, 1).repeat(nt_per_packet, 3)] = 0
    data = data.reshape(nfreq, nt_per_chunk)

    # Sentinels (0 and 255) drive the weights, so sample them deliberately: 'p' is
    # sometimes 0 and sometimes 1, giving all-masked and no-masked chunks a few percent of
    # the time each rather than never.
    if not coarse_missing:
        p = np.clip(np.random.uniform(-0.1, 1.1), 0.0, 1.0)
        hit = np.random.uniform(size=data.shape) < (0.2 * p)
        data[hit] = np.where(np.random.uniform(size=int(hit.sum())) < 0.5, 0, 255).astype(np.uint8)

    return Chunk(beam_id=int(np.random.randint(0, 65536)),
                 nupfreq=nupfreq, nt_per_packet=nt_per_packet,
                 fpga_counts_per_sample=int(np.random.randint(1, 3201)),
                 binning=int(2 ** np.random.randint(0, 4)),
                 nfreq_coarse=nfreq_coarse, nt_coarse=nt_coarse,
                 fpga_begin=int(np.random.randint(0, 1 << 40)),
                 frame0_nano=int(np.random.randint(0, 1 << 50)),
                 nrfifreq=nrfifreq, has_rfi_mask=has_rfi_mask,
                 scales=scales, offsets=offsets, data=data, rfi_mask=rfi_mask)


####################################################################################################
#
# Test files. These go in /dev/shm (tmpfs), with a pid-tagged name: other agents run
# 'pirate_frb test' on the same machine, and a fixed name in a shared directory would make
# two runs corrupt each other.


_file_counter = 0


class TempChunkFile:
    """Context manager: writes 'payload' to a uniquely-named scratch file, removes it on exit.

    The file is also removed on an exception, so a failing test does not leak RAM-backed files."""

    def __init__(self, payload):
        global _file_counter
        _file_counter += 1
        d = _SCRATCH_DIR
        if d is None:
            import tempfile
            d = tempfile.gettempdir()
        self.filename = os.path.join(d, f'pirate_cfrb_{os.getpid()}_{_file_counter}.msg')
        self.payload = payload

    def __enter__(self):
        with open(self.filename, 'wb') as f:
            f.write(self.payload)
        return self.filename

    def __exit__(self, *exc):
        try:
            os.unlink(self.filename)
        except FileNotFoundError:
            pass
        return False


####################################################################################################
#
# The tests.


def _expect_raise(what, f):
    """Call f(), asserting that it raises.

    (Every error from the C++ side arrives as a RuntimeError.)"""

    try:
        f()
    except RuntimeError:
        return
    raise AssertionError(f'expected {what} to raise')


def _assert_metadata_equal(got, want, tag):
    for field in ('version', 'compression', 'beam_id', 'binning', 'nupfreq', 'nt_per_packet',
                  'fpga_counts_per_sample', 'nt_coarse', 'nscales', 'ndata', 'nrfifreq',
                  'fpga_begin', 'fpga_end', 'frame0_nano', 'has_rfi_mask',
                  'nfreq_coarse', 'nt_per_chunk', 'nfreq', 'nt'):
        g, w = getattr(got, field), getattr(want, field)
        assert g == w, f'{tag}: {field}: C++ gave {g}, python reference gave {w}'


def test_parse(chunk=None, rng=None):
    """Round-trip: write a chunk, read it with both readers, compare.

    The four raw arrays are compared BIT-EXACT -- they are memcpy paths, so any tolerance
    would be hiding a bug.
    """

    if chunk is None:
        chunk = make_random_chunk()
    if rng is None:
        rng = _default_rng()

    with TempChunkFile(chunk.to_msgpack(rng=rng)) as fn:
        c = AssembledChunk.from_msgpack(fn)
        ref = read_msgpack(fn)

    tag = (f'nfreq_coarse={chunk.nfreq_coarse} nupfreq={chunk.nupfreq} '
           f'nt_per_packet={chunk.nt_per_packet} nt_coarse={chunk.nt_coarse} '
           f'has_rfi_mask={chunk.has_rfi_mask}')

    _assert_metadata_equal(c, ref, tag)
    _assert_metadata_equal(c, chunk, tag)

    assert np.array_equal(np.asarray(c.data), ref.data), f'{tag}: data mismatch'
    assert np.array_equal(np.asarray(c.scales), ref.scales), f'{tag}: scales mismatch'
    assert np.array_equal(np.asarray(c.offsets), ref.offsets), f'{tag}: offsets mismatch'
    if chunk.has_rfi_mask:
        assert np.array_equal(np.asarray(c.rfi_mask), ref.rfi_mask), f'{tag}: rfi_mask mismatch'
    else:
        assert c.rfi_mask is None, f'{tag}: expected rfi_mask to be None'

    return c, ref, tag


def random_scale():
    """A 'scale' for the decode: 1 (no scaling), the production 1e-4, or something else."""
    return float(np.random.choice([1.0, 1.0e-4, np.random.uniform(0.01, 100.0)]))


def test_decode(chunk=None):
    """Decode with both kernels, against the numpy reference.

    This is for both values of apply_rfimask, and a random scale."""

    if chunk is None:
        chunk = make_random_chunk(force_ntpp16=True)
    assert chunk.nt_per_packet == 16

    c, ref, tag = test_parse(chunk)
    scale = random_scale()
    tag = f'{tag} scale={scale:g}'

    mask_choices = [False, True] if chunk.has_rfi_mask else [False]
    for apply_rfimask in mask_choices:
        # Weights are a comparison against 0 and 255 -- no arithmetic, so bit-exact.
        w = np.asarray(c.decode_weights(apply_rfimask=apply_rfimask))
        w_ref = decode_weights_reference(ref, apply_rfimask)
        assert np.array_equal(w, w_ref), \
            f'{tag}: weights mismatch (apply_rfimask={apply_rfimask}), ' \
            f'{int(np.sum(w != w_ref))} of {w.size} samples differ'

        # Intensity: our kernel is one FMA, the reference rounds twice. See
        # intensity_tolerance() for the derivation -- the bound is not fitted.
        i = np.asarray(c.decode_intensity(apply_rfimask=apply_rfimask, scale=scale))
        i_ref = decode_intensity_reference(ref, apply_rfimask, scale)
        atol = intensity_tolerance(ref, scale)
        err = float(np.max(np.abs(i - i_ref))) if i.size else 0.0
        assert err <= atol, \
            f'{tag}: intensity max error {err:.6g} exceeds bound {atol:.6g} ' \
            f'(apply_rfimask={apply_rfimask})'

    # Applying the mask must be exactly a multiply by 0.0 or 1.0, so this is bit-exact.
    if chunk.has_rfi_mask:
        i0 = np.asarray(c.decode_intensity(apply_rfimask=False, scale=scale))
        i1 = np.asarray(c.decode_intensity(apply_rfimask=True, scale=scale))
        assert np.array_equal(i1, i0 * _broadcast_rfimask(ref)), \
            f'{tag}: apply_rfimask is not a clean 0/1 multiply'

    # scale=1 is the default, and must be exactly what no scale gives (the products are exact).
    assert np.array_equal(np.asarray(c.decode_intensity(apply_rfimask=False, scale=1.0)),
                          np.asarray(c.decode_intensity(apply_rfimask=False))), \
        f'{tag}: scale=1.0 differs from the default'

    # 'out=' must write in place and return the same buffer.
    out = np.zeros((c.nfreq, c.nt), dtype=np.float32)
    got = c.decode_intensity(apply_rfimask=False, out=out)
    assert got is out or np.shares_memory(got, out), f'{tag}: out= was not written in place'
    assert np.array_equal(out, np.asarray(c.decode_intensity(apply_rfimask=False))), \
        f'{tag}: out= gave a different answer'


def test_metadata_only(chunk=None, rng=None):
    """from_msgpack(metadata_only=True): every scalar a full read gives, and no arrays.

    The arrays RAISE rather than coming back empty or None. An empty ksgpu Array has no
    numpy representation at all, and a caller who forgot the flag is better told why than
    handed something that misbehaves later (np.asarray(None) is a 0-d object array).
    """

    if chunk is None:
        chunk = make_random_chunk(force_ntpp16=True)
    if rng is None:
        rng = _default_rng()

    with TempChunkFile(chunk.to_msgpack(rng=rng)) as fn:
        full = AssembledChunk.from_msgpack(fn)
        meta = AssembledChunk.from_msgpack(fn, metadata_only=True)

        tag = (f'nfreq_coarse={chunk.nfreq_coarse} nupfreq={chunk.nupfreq} '
               f'nt_coarse={chunk.nt_coarse} has_rfi_mask={chunk.has_rfi_mask}')

        # The scalars, against the full read and against the python writer.
        _assert_metadata_equal(meta, full, tag)
        _assert_metadata_equal(meta, chunk, tag)
        assert meta.metadata_only and not full.metadata_only, tag
        assert meta.filename == fn and full.filename == fn, tag
        assert repr(meta) == f"AssembledChunk('{fn}', metadata_only=True)", repr(meta)
        assert repr(full) == f"AssembledChunk('{fn}', metadata_only=False)", repr(full)

        # The arrays, and the two methods that need them.
        for attr in ('data', 'scales', 'offsets', 'rfi_mask'):
            _expect_raise(f'{tag}: chunk.{attr} on a metadata-only chunk',
                          lambda a=attr: getattr(meta, a))
        for name in ('decode_intensity', 'decode_weights'):
            _expect_raise(f'{tag}: {name}() on a metadata-only chunk',
                          lambda n=name: getattr(meta, n)(apply_rfimask=False))


def check_metadata_only_allocator(chunk, rng=None):
    """A metadata-only read leaves the allocator untouched.

    It takes no slab, so the slab size is still unset afterwards and a chunk of a DIFFERENT size can
    be served next.

    This is what lets a caller use a metadata scan to choose a slab size, so it is worth
    pinning. 'chunk' is the full-size (17 MB) draw and the second file is a small random
    one, because a SlabAllocator compares the SLAB SIZE, not the parameters: two small
    chunks can differ in nupfreq and still want the same number of bytes, while a few KB
    against 17 MB cannot collide. (test_assembled_chunk_reader.check_allocator_size_mismatch
    makes the same argument for the same reason.)
    """

    if rng is None:
        rng = _default_rng()
    small = make_random_chunk()

    with TempChunkFile(chunk.to_msgpack(rng=rng)) as fn_big:
        with TempChunkFile(small.to_msgpack(rng=rng)) as fn_small:
            allocator = SlabAllocator('af_uhost')
            c = AssembledChunk.from_msgpack(fn_big, metadata_only=True, allocator=allocator)
            assert c.metadata_only and (c.nfreq == chunk.nfreq)

            # Had the read above taken a 17 MB slab, this would fail with a size mismatch.
            c2 = AssembledChunk.from_msgpack(fn_small, allocator=allocator)
            assert not c2.metadata_only and (c2.nfreq == small.nfreq)


def test_time_reversed(chunk=None, rng=None):
    """Tests AssembledChunk.time_reversed().

    Checks the arrays reversed in time, the decode reversed bit for bit, the times and the flag as
    specified, a second reversal back to the original, and the two errors.

    Any nt_per_packet: the raw arrays are reversed whatever it is, and the decode is compared
    when it is 16 (the only value the kernels take). make_random_chunk() draws the RFI mask as
    runs of set and clear bits, against which a wrong bit order within a byte is obvious.
    """

    if chunk is None:
        chunk = make_random_chunk()
    if rng is None:
        rng = _default_rng()

    # The second reversal starts at the original fpga_begin, which must then be a whole
    # sample, as it is in every real file (make_random_chunk() draws any value).
    ref = copy.copy(chunk)     # the writer's arrays: what c holds, and must still hold afterwards
    shift = ref.fpga_begin % ref.fpga_counts_per_sample
    (ref.fpga_begin, ref.fpga_end) = (ref.fpga_begin - shift, ref.fpga_end - shift)

    with TempChunkFile(ref.to_msgpack(rng=rng)) as fn:
        c = AssembledChunk.from_msgpack(fn)
        meta = AssembledChunk.from_msgpack(fn, metadata_only=True)

    fpc = c.fpga_counts_per_sample
    fb = fpc * int(rng.integers(0, (1 << 40) // fpc))
    r = c.time_reversed(fb)
    tag = (f'nfreq_coarse={c.nfreq_coarse} nupfreq={c.nupfreq} nt_per_packet={c.nt_per_packet}'
           f' nt_coarse={c.nt_coarse} has_rfi_mask={c.has_rfi_mask} fpga_begin={fb}')

    # Times, the flag, and everything else unchanged.
    assert (r.fpga_begin, r.fpga_end) == (fb, fb + (c.fpga_end - c.fpga_begin)), tag
    assert r.is_time_reversed and not c.is_time_reversed, tag
    assert (r.filename, r.metadata_only) == (c.filename, False), tag
    assert repr(r) == f"AssembledChunk('{fn}', metadata_only=False, time_reversed=True)", repr(r)
    for field in ('version', 'compression', 'beam_id', 'binning', 'nupfreq', 'nt_per_packet',
                  'fpga_counts_per_sample', 'nt_coarse', 'nscales', 'ndata', 'nrfifreq',
                  'frame0_nano', 'has_rfi_mask', 'nfreq_coarse', 'nt_per_chunk', 'nfreq', 'nt'):
        assert getattr(r, field) == getattr(c, field), f'{tag}: {field} changed'

    # The raw arrays, reversed along time. The mask is compared unpacked.
    for field in ('data', 'scales', 'offsets'):
        assert np.array_equal(np.asarray(getattr(r, field)), getattr(ref, field)[:, ::-1]), f'{tag}: {field}'
    if c.has_rfi_mask:
        bits = np.unpackbits(np.asarray(r.rfi_mask), axis=1, bitorder='little')
        want = np.unpackbits(ref.rfi_mask, axis=1, bitorder='little')[:, ::-1]
        assert np.array_equal(bits, want), f'{tag}: rfi_mask'
    else:
        assert r.rfi_mask is None, tag

    # The original is untouched.
    for field in ('data', 'scales', 'offsets'):
        assert np.array_equal(np.asarray(getattr(c, field)), getattr(ref, field)), f'{tag}: original {field} changed'

    # The decode, bit for bit. Both kernels are elementwise in time, given each sample's own
    # (scale, offset) and mask bit, so reversing first or last must agree exactly.
    if c.nt_per_packet == 16:
        scale = random_scale()
        for apply_rfimask in ([False, True] if c.has_rfi_mask else [False]):
            for name in ('decode_intensity', 'decode_weights'):
                kw = {'scale': scale} if (name == 'decode_intensity') else {}
                got = np.asarray(getattr(r, name)(apply_rfimask=apply_rfimask, **kw))
                want = np.asarray(getattr(c, name)(apply_rfimask=apply_rfimask, **kw))[:, ::-1]
                assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), \
                    f'{tag}: {name}(apply_rfimask={apply_rfimask}) is not the reversed decode'

    # Twice, with the original fpga_begin: the original again.
    rr = r.time_reversed(c.fpga_begin)
    assert not rr.is_time_reversed, tag
    _assert_metadata_equal(rr, c, tag)
    for field in ('data', 'scales', 'offsets') + (('rfi_mask',) if c.has_rfi_mask else ()):
        assert np.array_equal(np.asarray(getattr(rr, field)), np.asarray(getattr(c, field))), f'{tag}: twice, {field}'

    # Errors: an fpga_begin that is not a whole sample, and a metadata-only chunk.
    if fpc > 1:
        _expect_raise(f'{tag}: time_reversed({fb + 1})', lambda: c.time_reversed(fb + 1))
    _expect_raise(f'{tag}: time_reversed() on a metadata-only chunk', lambda: meta.time_reversed(fb))


def test_rejections():
    """Every malformed input the reader is supposed to refuse.

    A silent misparse here would be worse than a crash, so each case asserts that an exception is
    raised."""

    chunk = make_random_chunk()
    rng = _default_rng()

    def expect_raise(payload, what):
        # Both modes. A metadata-only read runs the same parse and the same checks, stopping
        # only before the array bodies, so every file here must be rejected either way. The
        # truncation cases are the ones that would regress if the whole-file layout check
        # (parse_tail, which compares the computed layout against the file size) were ever
        # moved into the body-reading step.
        with TempChunkFile(payload) as fn:
            for metadata_only in (False, True):
                _expect_raise(f'from_msgpack(metadata_only={metadata_only}) on {what}',
                              lambda m=metadata_only: AssembledChunk.from_msgpack(
                                  fn, metadata_only=m))

    # Version 1 (a 17-item array), and a bogus version number.
    expect_raise(chunk.to_msgpack(rng=rng, version=1), 'a version-1 file')
    expect_raise(chunk.to_msgpack(rng=rng, version=3), 'a version-3 file')

    # Compressed.
    expect_raise(chunk.to_msgpack(rng=rng, compression=1), 'a bitshuffle-compressed file')

    # Truncation, at a random point. Cutting anywhere must fail, never misparse: the
    # interesting cases are inside the header, inside a body, and inside the tail.
    good = chunk.to_msgpack(rng=rng)
    for _ in range(4):
        n = int(np.random.randint(0, len(good)))
        expect_raise(good[:n], f'a file truncated to {n} of {len(good)} bytes')

    # Trailing garbage: the computed layout would no longer account for the whole file.
    expect_raise(good + b'\x00' * 8, 'a file with trailing bytes')

    # A corrupt header string.
    expect_raise(b'\xdc\x00\x15' + pack_str(b'not an assembled_chunk') + good[38:],
                 'a file with the wrong header string')

    # nt_per_packet != 16 parses fine but must not decode.
    c8 = make_random_chunk(force_ntpp16=False)
    while c8.nt_per_packet == 16:
        c8 = make_random_chunk(force_ntpp16=False)
    with TempChunkFile(c8.to_msgpack(rng=rng)) as fn:
        c = AssembledChunk.from_msgpack(fn)     # parses
        _expect_raise(f'decode with nt_per_packet={c8.nt_per_packet}',
                      lambda: c.decode_intensity(apply_rfimask=False))

    # apply_rfimask=True on a file with no mask must raise, not silently do nothing.
    cm = make_random_chunk(force_ntpp16=True, has_rfi_mask=False)
    with TempChunkFile(cm.to_msgpack(rng=rng)) as fn:
        c = AssembledChunk.from_msgpack(fn)
        for name in ('decode_intensity', 'decode_weights'):
            _expect_raise(f'{name}(apply_rfimask=True) on a maskless file',
                          lambda n=name: getattr(c, n)(apply_rfimask=True))


def test_assembled_chunk(i):
    """One iteration, dispatched from 'python -m pirate_frb test --cfrb'.

    'i' is the iteration index: the expensive full-size draw (a 17 MB file, ~50x the cost of
    a small one) runs only on the first iteration, since its purpose is to cover the real
    CHIME geometry rather than to be sampled repeatedly.
    """

    if i == 0:
        big = make_random_chunk(full_size=True)
        test_decode(big)
        atomic_print('    test_assembled_chunk: full-size (16384 x 1024) draw passed')
        check_metadata_only_allocator(big)   # reuses the expensive draw
        test_time_reversed(big)              # and again, at the geometry the prelude reverses

    test_parse()                       # any nt_per_packet, parse only
    test_decode()                      # nt_per_packet == 16, parse + decode
    test_metadata_only()               # metadata_only=True: scalars yes, arrays no
    test_time_reversed()               # time_reversed(): arrays, decode, times, errors
    test_rejections()
