"""Reader for CHORD's incoherent-beam power files.

These are the HDF5 files in which kotekan records the intensity of CHORD's incoherent beam. See
:class:`ChordIncoherentFile`, whose docstring also describes the data and how to use it in a
search.
"""

import fnmatch
import functools
import operator
import os

import numpy as np


_TICKS_PER_SAMPLE = 256           # FPGA ticks per time sample (row)
_TICK_NSEC = 5120                 # one FPGA tick, in ns
_NSEC_PER_SAMPLE = _TICKS_PER_SAMPLE * _TICK_NSEC

# Attributes of the /power dataset whose values must be exactly these. Everything the class
# docstring says about the data assumes them, so any other value is refused.
_EXPECTED_ATTRS = {
    'chord_metadata_version': [2, 0],
    'name': 'incoherent_beam_power',
    'type': 'uint16',
    'dim_names': ['Trfi', 'F'],
    'dim_scalings': [_TICKS_PER_SAMPLE, 1],
    'time_downsampling_fpga': _TICKS_PER_SAMPLE,
    'seq_length_nsec': _TICK_NSEC,
    'telescope_name': 'CHORDTelescope',
}

# The RFI bands (lo_mhz, hi_mhz) of kotekan's live incoherent search, by version: see
# ChordIncoherentFile.kotekan_channel_mask(). A version never changes once it is here, since
# pipeline code records the version it used. If kotekan's list changes, add a new version.
_KOTEKAN_MASK_BANDS_MHZ = {
    # mask_bands_mhz in kotekan's config/chord/recv.j2, as of 2026-11.
    1: [
        (356, 390),          # mobile services
        (449.41, 450.98),
        (454.88, 456.05),
        (457.62, 459.18),
        (483.01, 485.35),
        (487.70, 494.34),    # UHF TV channel 17
        (517.97, 525),
        (529.10, 536.52),    # UHF TV channel 24
        (564.65, 578),       # UHF TV channels 30 and 31
        (584, 590),          # UHF TV channel 33
        (596, 602),          # UHF TV channel 35
        (617, 652),          # 600 MHz mobile
        (717, 728),          # 700 and 800 MHz cellular
        (729, 745.12),
        (746, 756),
        (758, 768),
        (824, 849),
        (869, 894),
        (1010, 1130),        # aircraft: DME, secondary radar, ADS-B
        (1135, 1315),        # navigation, GNSS, the 23 cm amateur band
        (1559, 1610),        # GNSS L1
    ],
}


@functools.cache
def _h5py():
    """Imports h5py and hdf5plugin, and returns h5py.

    Also registers hdf5plugin's bitshuffle filter, which the files need. The two are optional
    packages of pirate_frb, so they are imported here, on first use, rather than when pirate_frb
    is imported."""
    try:
        import hdf5plugin
        import h5py
    except ImportError as e:
        raise ImportError("ChordIncoherentFile needs the optional packages h5py and hdf5plugin:"
                          " pip install 'pirate_frb[chord]', or mamba install -c conda-forge"
                          " h5py hdf5plugin") from e

    # 'import hdf5plugin' registers its filters only where HDF5 has none of its own. If the
    # environment variable HDF5_PLUGIN_PATH points at another installation's plugins (e.g. a
    # system-wide setting for kotekan's environment), HDF5 uses that installation's bitshuffle
    # filter, which may be built for another HDF5 version. Such a filter was seen to decompress
    # correctly but fail to compress, so hdf5plugin's filter is registered explicitly.
    if not hdf5plugin.register('bshuf', force=True):
        raise ImportError('ChordIncoherentFile: hdf5plugin could not register its bitshuffle filter')
    return h5py


def _plain(v):
    """An HDF5 attribute value as plain python, for comparing with _EXPECTED_ATTRS.

    Numpy arrays become (nested) lists, numpy scalars python scalars, and bytes str."""
    if isinstance(v, np.ndarray):
        return _plain(v[()]) if (v.ndim == 0) else [_plain(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, bytes):
        v = v.decode('utf-8', 'replace')
    return v


def _get_attr(attrs, key, who):
    if key not in attrs:
        raise ValueError(f"{who}: dataset 'power' has no attribute '{key}'")
    return attrs[key]


def _int_attr(attrs, key, who):
    v = np.asarray(_get_attr(attrs, key, who))
    if (v.shape != ()) or (v.dtype.kind not in 'iu'):
        raise ValueError(f"{who}: attribute '{key}' is {v!r}, expected an integer")
    return int(v)


class ChordIncoherentFile:
    """Reads one CHORD incoherent-beam power file.

    This is an HDF5 file in which kotekan records the intensity of CHORD's incoherent beam, in
    6656 frequency channels at 1.31 ms.

    The class is an exploratory reader, for a dataset recorded while CHORD was being commissioned.
    It is not yet known whether it will be used long-term, so the packages it needs (h5py and
    hdf5plugin) are optional dependencies of pirate_frb. Install them with ``pip install
    'pirate_frb[chord]'``, or ``mamba install -c conda-forge h5py hdf5plugin``.

    Usage::

        with ChordIncoherentFile(filename) as f:
            x = f.read(0, 4096)        # np.uint16, shape (4096, f.nfreq): (time, channel)
            print(f.freq_mhz[0], f.unix_time)

        # Every file under a directory, grouped into runs of contiguous files
        segments = ChordIncoherentFile.find_segments(dirname)

    The constructor opens the file and keeps it open until :meth:`close` (or the end of the
    ``with`` block). It checks that the header is exactly the format described below, and
    raises ValueError, naming the file and the attribute, if anything differs. So a change of
    format upstream fails loudly, instead of silently changing what the data means.

    The rest of this docstring describes the data: what a search pipeline needs to know, most
    of which is not stored in the files. Numbers marked "measured" were measured on the data
    recorded in 2026-11: they are observations, not guarantees.

    **The data.** The incoherent beam is the power of all of the array's inputs (both
    polarizations of every dish), summed without phasing them, so it sees the whole primary
    beam. kotekan's stage IncoherentBeamPower computes it, and its stage hdf5FileWrite writes
    it. Each acquisition (one run of kotekan) is a directory ``acq_YYYYMMDD_HHMMSS_NNNNNNNNN``,
    named for the UTC time at which kotekan started, which holds files
    ``power.YYYYMMDDTHHMMSS.NNNNNNNN.h5``. The data recorded so far is in
    /mnt/cs00/data/beams/incoherent_search/power/ on cs00, and misc/chord_incoherent_data.md
    (in the pirate repo) lists what is there.

    **File layout.** One dataset, ``/power``: uint16, shape ``(ntime, nfreq)``, time-major
    (its dimension names are ``Trfi`` and ``F``). ``nfreq`` is 6656. ``ntime`` is 65536 (85.9
    s), except in the last file of an acquisition and in a file that ends at a gap in time,
    which are shorter. The data is compressed with bitshuffle and zstd (HDF5 filter 32008),
    which needs the hdf5plugin package (this class imports it). It is compressed in chunks of
    256 rows by all channels, so any read decompresses whole 256-row chunks, and reading a
    subset of the channels costs as much as reading all of them. kotekan writes the files in
    HDF5's SWMR mode: a file left behind by a writer that crashed may need ``h5clear -s FILE``
    before it opens.

    **Values.** Each value is the mean power of one voltage sample, in units of 1/256:
    ``round(256 * S1/S0)``. Here S0 is the number of voltage samples summed (over the inputs
    that were not flagged, and over the 256 FPGA ticks of the time sample), S1 is the sum of
    their ``|v|^2``, and v is the F-engine's 4-bit complex voltage, after its per-channel
    digital gain. A 4-bit voltage has ``|v|^2 <= 128``, so the largest possible value is 32768,
    and anything larger would saturate at 65535. The values are not flux-calibrated. Measured:
    outside the channels that :meth:`kotekan_channel_mask` masks, 90% of the per-channel
    medians are between about 1440 and 1930, which looks like gain equalization, though a few
    channels reach 17000; the masked channels include many far lower, down to about 300. Over
    five whole files, the values range from 63 to 24639, and none saturates.

    **Noise.** Measured: in the channels outside kotekan's mask, the sample-to-sample std/mean
    is 0.0062 to 0.0064, about ``1/sqrt(256 * 100)``, as if about 100 independent inputs were
    summed. That is consistent with both polarizations of the 64 dishes, less the flagged
    inputs. The std is about 10 counts, so the integer quantization is negligible. Neither the
    per-channel mean nor the variance is stored, nor is S0 (the number of samples behind each
    value), so a search must estimate them itself.

    **Missing data.** A value of 0 marks a missing (time, channel). A real value is never 0 in
    practice (measured: the smallest is 63). kotekan writes a 0 where no packets arrived for
    that channel in that time sample (S0 = 0), where a channel missed the receiver's assembly
    deadline, and over a whole frame from one X-engine half (32 time samples by the half's 416
    channels) when the number of unflagged inputs changes. Partial packet loss does not zero a
    value: it lowers S0, which raises that value's noise a little. Measured, in five whole
    files: 0.006% to 0.1% of the values are zero, and every zero is in such a frame, whose 416
    channels are interleaved across the band: rows ``[32*b, 32*b + 32)`` by the channels c
    with ``c % 16 == r``. No row is all zero, and no channel is zero throughout a file.

    **Time axis.** One time sample (row) is 256 FPGA ticks of 5.12 us, i.e. 1.31072 ms. The
    header gives the FPGA counter (``fpga_seq_num``) and the UNIX time (``fpga_seq_time_nsec``,
    in ns) of row 0. Row k covers FPGA ticks ``[fpga_seq_num + 256*k, fpga_seq_num +
    256*(k+1))``, and starts at ``fpga_seq_time_nsec + 1310720*k`` ns. The FPGA counter
    restarts from small values when the F-engine restarts (which happened between 2026-11-23
    and 2026-11-24), so it is a clock only within one F-engine run; the UNIX time is the global
    clock. (Measured: within one F-engine run, ``fpga_seq_time_nsec - 5120*fpga_seq_num`` is
    the same in every file.) A file is always contiguous in time (hdf5FileWrite starts a new
    file at a gap), and two files are contiguous when the second one starts at the first one's
    ``fpga_seq_end``: :meth:`find_segments` finds the runs of contiguous files. Measured:
    ``ntime`` is always a multiple of 256, and each gap between files is a whole number of
    256-row frames. So a pipeline that reads chunks of ``nt`` rows never has a chunk that
    straddles two full files if ``nt`` divides 65536, or any two files if ``nt`` divides 256.
    The last field of a file name counts the writer's 256-row frames; rely on the attributes
    instead.

    **Frequency axis.** The attribute ``coarse_freq`` gives each channel's frequency id:
    1536..8191, contiguous and ascending in frequency (the opposite of CHIME's order). Channel
    i is centered at ``coarse_freq[i] * 3200/16384`` MHz (kotekan's CHORDTelescope, with a
    sampling rate of 3200 MHz, an FFT length of 16384, and the first Nyquist zone): from 300.0
    to 1599.8046875 MHz, in channels 0.1953125 MHz wide, so the band edges are 299.90234375 and
    1599.90234375 MHz. This mapping is not stored in the files. It was checked on the data:
    the loudest narrow lines fall at the frequencies of known satellite downlinks. Dispersion
    smears a pulse within one channel by ``8.3 us * DM * 0.195 / f_GHz^3``: about 6 ms at DM
    100 at 300 MHz, and 0.75 ms at 600 MHz.

    **RFI.** Strong RFI is present, and no RFI mask is stored. :meth:`kotekan_channel_mask`
    gives the fixed band mask of kotekan's live incoherent search, a reasonable starting point,
    which masks 43% of the channels.

    **Not in the file.** The units and calibration (see "Values"); the channel-to-frequency
    mapping (see "Frequency axis"); S0; any RFI mask; the beam's pointing on the sky; which
    inputs were flagged, and how many.

    **Using it in a search.** A pirate DedispersionConfig needs ``zone_nfreq = [6656]``,
    ``zone_nfreq_coarse = [6656]`` (the data are not upchannelized), ``zone_freq_edges = [299.90234375, 1599.90234375]`` and ``time_sample_ms = 1.31072``, and
    the input in ascending frequency order (``DedispersionPlan(config,
    input_freq_descending=False)``, the default). The main loop could look like this::

        config.zone_nfreq = [6656]
        config.zone_nfreq_coarse = [6656]
        config.zone_freq_edges = [299.90234375, 1599.90234375]
        config.time_sample_ms = ChordIncoherentFile.sample_time_ms
        nt = 4096                                    # any divisor of 65536

        for segment in ChordIncoherentFile.find_segments(dirname):
            # Each segment starts after a gap: restart the search's state here.
            for filename in segment:
                with ChordIncoherentFile(filename) as f:
                    bad = f.kotekan_channel_mask(version=1)
                    for it0 in range(0, f.ntime, nt):
                        x = f.read(it0, min(it0 + nt, f.ntime)).T    # (nfreq, nt)
                        w = (x != 0) & ~bad[:, None]                  # 0 = missing
                        x = x.astype(np.float32)
                        ...       # normalize each channel, clean RFI, dedisperse

    **Provenance.** The layout is read from the files' attributes. What the values, times and
    zeros mean is from kotekan's source as of 2026-11: the stages IncoherentBeamPower (the
    values), hdf5FileWrite (the files) and IncoherentBeamSearch (the meaning of 0), and
    CHORDTelescope (the frequencies and the clock).

    Attributes (read-only):

    - ``filename`` (str) -- the file's absolute path.
    - ``ntime``, ``nfreq`` (int) -- the shape of the data: time samples, channels.
    - ``coarse_freq`` (int64 array, length ``nfreq``) -- each channel's frequency id.
    - ``freq_mhz`` (float64 array, length ``nfreq``) -- each channel's center frequency in MHz,
      ``coarse_freq * channel_width_mhz``.
    - ``fpga_seq_num`` (int) -- the FPGA counter at the start of row 0.
    - ``fpga_seq_end`` (int) -- ``fpga_seq_num + 256*ntime``: where the counter of a
      contiguous next file starts.
    - ``time_nsec`` (int) -- the UNIX time at the start of row 0, in ns (the attribute
      ``fpga_seq_time_nsec``).
    - ``unix_time`` (float) -- the same, in seconds.
    - ``gps_time_enabled`` (bool) -- True if the times are GPS-disciplined. If False, kotekan
      had no GPS time when it started, and took its own start time from the system clock as
      the time of FPGA tick 0: the UNIX times are then off by an unknown constant, but times
      within one acquisition are still right relative to each other.
    - ``attrs`` -- the h5py attribute dict of ``/power``, for the attributes that are not
      listed here (the dish geometry and the site's coordinates). Usable until :meth:`close`.
    - Class constants: ``fpga_ticks_per_sample`` (256), ``fpga_tick_nsec`` (5120),
      ``sample_time_ms`` (1.31072), ``channel_width_mhz`` (0.1953125).

    Parameters
    ----------
    filename : str
        A ``power.*.h5`` file.
    """

    fpga_ticks_per_sample = _TICKS_PER_SAMPLE
    fpga_tick_nsec = _TICK_NSEC
    sample_time_ms = 1.31072
    channel_width_mhz = 0.1953125

    def __init__(self, filename):
        h5py = _h5py()
        self.filename = os.path.abspath(filename)
        self._file = h5py.File(self.filename, 'r')
        try:
            self._read_header(h5py)
        except BaseException:
            self._file.close()
            raise

    def _read_header(self, h5py):
        """Checks the header and sets the attributes.

        See _EXPECTED_ATTRS and the class docstring."""
        who = f'ChordIncoherentFile: {self.filename}'
        d = self._file.get('power')
        if not isinstance(d, h5py.Dataset):
            raise ValueError(f"{who}: no dataset 'power' at the root")

        attrs = d.attrs
        for (key, want) in _EXPECTED_ATTRS.items():
            got = _plain(_get_attr(attrs, key, who))
            if got != want:
                raise ValueError(f"{who}: attribute '{key}' is {got!r}, expected {want!r}")

        if d.dtype != np.dtype('<u2'):
            raise ValueError(f"{who}: dataset 'power' has dtype {d.dtype.str}, expected <u2 (uint16, little-endian)")
        if (d.ndim != 2) or (d.shape[0] < 1):
            raise ValueError(f"{who}: dataset 'power' has shape {d.shape}, expected (ntime, nfreq) with ntime >= 1")

        cf = np.asarray(_get_attr(attrs, 'coarse_freq', who))
        if (cf.ndim != 1) or (cf.dtype.kind not in 'iu') or np.any(np.diff(cf.astype(np.int64)) != 1):
            raise ValueError(f"{who}: attribute 'coarse_freq' is not a 1-d array of contiguous, ascending integers")
        if cf.size != d.shape[1]:
            raise ValueError(f"{who}: attribute 'coarse_freq' has {cf.size} entries, but dataset 'power'"
                             f" has {d.shape[1]} channels")

        gps = np.asarray(_get_attr(attrs, 'gps_time_enabled', who))
        if (gps.shape != ()) or (gps.dtype.kind not in 'biu'):
            raise ValueError(f"{who}: attribute 'gps_time_enabled' is {gps!r}, expected a bool")

        self._dset = d
        self.attrs = attrs
        (self.ntime, self.nfreq) = (int(d.shape[0]), int(d.shape[1]))
        self.coarse_freq = cf.astype(np.int64)
        self.freq_mhz = self.coarse_freq * self.channel_width_mhz
        self.coarse_freq.flags.writeable = False
        self.freq_mhz.flags.writeable = False
        self.fpga_seq_num = _int_attr(attrs, 'fpga_seq_num', who)
        self.fpga_seq_end = self.fpga_seq_num + _TICKS_PER_SAMPLE * self.ntime
        self.time_nsec = _int_attr(attrs, 'fpga_seq_time_nsec', who)
        self.unix_time = self.time_nsec / 1.0e9
        self.gps_time_enabled = bool(gps)

    def read(self, it0=0, it1=None):
        """Reads time samples ``[it0, it1)`` (all channels), as stored.

        Returns raw values: uint16, time-major, and 0 where data is missing (see the class
        docstring). Converting them (e.g. transposing to (channel, time), making weights from
        the zeros, or converting to float) is left to the caller. Each call reads from the
        file, decompressing whole 256-row chunks.

        Parameters
        ----------
        it0 : int
            The first time sample.
        it1 : int or None
            One past the last time sample; None means ``ntime``. Must satisfy ``0 <= it0 <= it1
            <= ntime``, and ``it0 == it1`` gives an empty array.

        Returns
        -------
        numpy.ndarray
            uint16, shape ``(it1 - it0, nfreq)``.

        Raises
        ------
        ValueError
            If not ``0 <= it0 <= it1 <= ntime``.
        """
        it0 = operator.index(it0)
        it1 = self.ntime if (it1 is None) else operator.index(it1)
        if not (0 <= it0 <= it1 <= self.ntime):
            raise ValueError(f'ChordIncoherentFile.read(): expected 0 <= it0 <= it1 <= ntime, got it0={it0},'
                             f' it1={it1}, ntime={self.ntime} ({self.filename})')
        return self._dset[it0:it1, :]

    def kotekan_channel_mask(self, version):
        """The fixed channel mask of kotekan's live incoherent search.

        The mask is a bool array of length ``nfreq``, True where a channel is masked (the polarity
        of ChimeRunReader's masks).

        This is kotekan's choice of RFI bands, applied by kotekan's rule: channel i is masked if
        ``lo <= freq_mhz[i] <= hi`` for one of the bands ``(lo, hi)``. pirate has not checked
        that it removes all of the RFI, or only RFI.

        ``version`` has no default, so that pipeline code says which mask it used. A version
        never changes: if kotekan's list changes, it will be added here as a new version.

        - Version 1: the 21 bands of ``mask_bands_mhz`` in kotekan's config/chord/recv.j2, as of
          2026-11. They are chord_util's ``rfi.BAD_FREQUENCIES["chord"]`` (chord_util commit
          bdfd697), with two changes for a pulse search: all of 1010-1130 MHz (where aircraft
          transmit in pulses) in place of two Mode S lines, and GNSS L1 (1559-1610 MHz) added.
          On the 6656 channels of the 2026-11 data, it masks 2866 (43%); the two bands between
          1010 and 1315 MHz alone are 300 MHz wide.

        Parameters
        ----------
        version : int
            Only 1 exists.

        Returns
        -------
        numpy.ndarray
            bool, shape ``(nfreq,)``, True = masked.

        Raises
        ------
        ValueError
            If ``version`` is not a known version.
        """
        try:
            v = None if isinstance(version, bool) else operator.index(version)
        except TypeError:
            v = None
        if v not in _KOTEKAN_MASK_BANDS_MHZ:
            raise ValueError(f'ChordIncoherentFile.kotekan_channel_mask(): version={version!r}, expected'
                             f' one of {sorted(_KOTEKAN_MASK_BANDS_MHZ)}')
        mask = np.zeros(self.nfreq, dtype=bool)
        for (lo, hi) in _KOTEKAN_MASK_BANDS_MHZ[v]:
            mask |= (self.freq_mhz >= lo) & (self.freq_mhz <= hi)
        return mask

    def close(self):
        """Closes the file. Safe to call more than once.

        After it, :meth:`read` and ``attrs`` fail; the other attributes stay usable."""
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, etype, evalue, tb):
        self.close()
        return False

    @staticmethod
    def find_segments(path):
        """Groups files into segments: runs of files that are contiguous in time.

        A pipeline that streams the data can treat a segment as one continuous time stream,
        and restart its state (e.g. running estimates of each channel's mean and variance) at
        the start of each segment, after a gap.

        Each file's header is read (and checked, as the constructor does), and the file is
        closed again, so this never holds many files open. The files are put in time order (by
        ``time_nsec``, since the FPGA counter restarts when the F-engine restarts). A file
        continues its predecessor's segment if either its FPGA counter or its UNIX time starts
        where the predecessor's ends (``fpga_seq_num == prev.fpga_seq_end``, or ``time_nsec ==
        prev.time_nsec + 1310720*prev.ntime``); within one F-engine run, the two agree.

        Parameters
        ----------
        path : str, or a list of str
            A directory, searched recursively for files named ``power.*.h5``; or a list of
            files.

        Returns
        -------
        list of lists of str
            The segments in time order, each a list of absolute file names in time order.
            Empty if there are no files.

        Raises
        ------
        ValueError
            If two files overlap in time, if ``path`` is a str that is not a directory, or if a
            file is not in the format of the class docstring.
        """
        _h5py()    # fails with the optional-packages message even if there are no files

        if isinstance(path, (str, os.PathLike)):
            if not os.path.isdir(path):
                raise ValueError(f'ChordIncoherentFile.find_segments(): {path!r} is not a directory'
                                 f' (pass a directory, or a list of files)')
            filenames = []
            for (dirpath, dirnames, names) in os.walk(path):
                filenames += [os.path.join(dirpath, n) for n in fnmatch.filter(names, 'power.*.h5')]
        else:
            filenames = list(path)

        # (time_nsec, time_end, fpga_seq_num, fpga_seq_end, filename) per file
        headers = []
        for fn in filenames:
            with ChordIncoherentFile(fn) as f:
                headers.append((f.time_nsec, f.time_nsec + _NSEC_PER_SAMPLE * f.ntime,
                                f.fpga_seq_num, f.fpga_seq_end, f.filename))
        headers.sort(key=lambda h: h[0])

        # A file contiguous in EITHER clock continues the segment. Within one F-engine run the
        # two tests agree, and across an F-engine restart both fail.
        segments = []
        prev = None
        for h in headers:
            (t0, t1, s0, s1, fn) = h
            if (prev is not None) and (t0 < prev[1]):
                raise ValueError(f'ChordIncoherentFile.find_segments(): {prev[4]} and {fn} overlap in time')
            if (prev is None) or not ((s0 == prev[3]) or (t0 == prev[1])):
                segments.append([])
            segments[-1].append(fn)
            prev = h
        return segments
