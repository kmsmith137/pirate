# CHORD incoherent-beam data (as of 2026-12-18)

What CHORD incoherent-beam data exists, where it is, and what it looks like. The file format,
and what the values mean, are in the docstring of `pirate_frb.ChordIncoherentFile`
(pirate_frb/ChordIncoherentFile.py), which reads the files. This file describes one site's
disks on one date, so it will go stale: the table can be regenerated with the code at the end.

## Where

Everything is in `/mnt/cs00/data/beams/incoherent_search/`, on cs00's shared NFS. Only
`power/` is read by ChordIncoherentFile.

- `power/`: the incoherent beam's intensity, uint16, 6656 channels by 1.31072 ms time
  samples, in HDF5 files of up to 65536 time samples (85.9 s). One directory per
  acquisition (one run of kotekan), `acq_YYYYMMDD_HHMMSS_NNNNNNNNN`, named for its UTC start
  time, holding files `power.YYYYMMDDTHHMMSS.NNNNNNNN.h5`. 1828 files, 829 GB.
- `cutouts/`: int8 snapshots, 6656 channels by 256 time samples each, with the same
  attributes as the power files. Nothing in them says how the values were scaled. 127
  directories, about 40600 files (still growing), 27 GB.
- `candidates.jsonl`: the candidates of kotekan's live incoherent search
  (IncoherentBeamSearch), one JSON object per line, whose keys include snr, dm, width,
  fpga_seq, unix_time, reported_unix, num_hits and block_snr. Still being appended; 670 MB.
- `trial_dms.json`: the live search's 5089 trial DMs, from 3 to 1500, as
  `{"dm": [...], "sweep_samples": [...]}`.

## The power data

| acquisition | files | hours | segments | gaps (s) | UTC start | UTC end |
|---|---|---|---|---|---|---|
| acq_20261123_013833_457179881 | 111 | 1.99 | 32 | 0.3 to 50.0 | 2026-11-23 01:38 | 2026-11-23 03:44 |
| acq_20261123_034528_092353671 | 688 | 16.41 | 1 | - | 2026-11-23 03:45 | 2026-11-23 20:10 |
| acq_20261124_012444_860047388 | 13 | 0.30 | 1 | - | 2026-11-24 01:24 | 2026-11-24 01:42 |
| acq_20261124_014555_224241326 | 1009 | 24.07 | 1 | - | 2026-11-24 01:45 | 2026-11-25 01:50 |
| acq_20261125_015556_381232171 | 7 | 0.16 | 1 | - | 2026-11-25 01:55 | 2026-11-25 02:05 |
| total | 1828 | 42.93 | 36 | | | |

- A segment is a run of files that are contiguous in time
  (`ChordIncoherentFile.find_segments()`); "gaps" are the gaps between the segments of one
  acquisition. The first acquisition has 31 gaps; each one follows a file shorter than 65536
  time samples, and is a whole number of 256-sample frames. The other four acquisitions are
  contiguous throughout.
- Every file holds a whole number of 256-sample frames. 1792 files have 65536 time samples;
  the 36 shorter ones each end a segment (e.g. the last file of the 24 h run has 54272).
- All files have the same 6656 channels (coarse_freq 1536..8191, i.e. 300.0 to 1599.8 MHz),
  and gps_time_enabled is true in all of them.
- The F-engine restarted between the second and third acquisitions: its counter
  (fpga_seq_num) went from 1.4e11 to 4.2e8. Within each of the two F-engine runs,
  `fpga_seq_time_nsec - 5120 * fpga_seq_num` is the same in every file.

## Data quality

Measured on five whole files: four of the 24 h run (its first, last, and two in between)
and one from the middle of the 16 h run.

| file | time samples | zeros | largest value |
|---|---|---|---|
| acq_20261124_014555/power.20261124T014557.00000000.h5 | 65536 | 0.098% | 24263 |
| acq_20261124_014555/power.20261124T085401.00076544.h5 | 65536 | 0.018% | 24218 |
| acq_20261124_014555/power.20261124T182641.00178944.h5 | 65536 | 0.006% | 24639 |
| acq_20261124_014555/power.20261125T014904.00258048.h5 | 54272 | 0.029% | 23722 |
| acq_20261123_034528/power.20261123T131653.00102144.h5 | 65536 | 0.012% | 24433 |

- Missing data (value 0): every zero is in a whole frame from one X-engine half, 32 time
  samples by that half's 416 channels, which are every 16th channel (`c % 16 == r`). Such
  frames come mostly in pairs (64 time samples). No time sample is zero in all channels, and
  no channel is zero throughout a file.
- No value saturates (65535). The smallest nonzero value is 63. Values below 118 occur in
  two of the five files, all in channels that kotekan's mask covers (484 to 626 MHz, mostly
  near 620 MHz).
- Levels: outside kotekan's mask, 90% of the per-channel medians (over the first 4096 time
  samples) are between about 1440 and 1930, with a few channels up to 17000. Many masked
  channels are much lower, down to about 300.
- Noise: outside kotekan's mask, the sample-to-sample std/mean is 0.0062 to 0.0064, about
  `1/sqrt(256 * 100)`: about 10 counts.
- RFI: the loudest narrow lines are at 1560-1562 MHz (BeiDou B1I), 1246.3-1246.5 MHz
  (GLONASS L2), 1537-1538 MHz (Inmarsat), 745.9 MHz (LTE), and, in one file, 418.0 and
  1544.1 MHz. Of these, kotekan's mask (`ChordIncoherentFile.kotekan_channel_mask(1)`, 2866
  of 6656 channels) covers the BeiDou and GLONASS lines but not the others. The channels
  whose power varies most in time fall inside the mask's bands.

## Regenerating the table

```python
import collections, datetime, os
from pirate_frb import ChordIncoherentFile as CIF

def span(seg):    # (files, start, end) of a segment; times in UNIX ns
    with CIF(seg[0]) as f0, CIF(seg[-1]) as f1:
        return (len(seg), f0.time_nsec, f1.time_nsec + f1.ntime * CIF.fpga_ticks_per_sample * CIF.fpga_tick_nsec)

def utc(ns):
    return datetime.datetime.fromtimestamp(ns / 1e9, datetime.timezone.utc).strftime('%Y-%m-%d %H:%M')

acqs = collections.defaultdict(list)    # acquisition dir -> segments
for seg in CIF.find_segments('/mnt/cs00/data/beams/incoherent_search/power'):
    acqs[os.path.basename(os.path.dirname(seg[0]))].append(span(seg))

print('| acquisition | files | hours | segments | gaps (s) | UTC start | UTC end |')
print('|---|---|---|---|---|---|---|')
for (acq, s) in sorted(acqs.items()):
    hours = sum(t1 - t0 for (n, t0, t1) in s) / 3.6e12
    gaps = [(b[1] - a[2]) / 1e9 for (a, b) in zip(s, s[1:])]
    g = f'{min(gaps):.1f} to {max(gaps):.1f}' if gaps else '-'
    print(f'| {acq} | {sum(x[0] for x in s)} | {hours:.2f} | {len(s)} | {g} | {utc(s[0][1])} | {utc(s[-1][2])} |')
s = [x for v in acqs.values() for x in v]
print(f'| total | {sum(x[0] for x in s)} | {sum(t1 - t0 for (n, t0, t1) in s) / 3.6e12:.2f} | {len(s)} | | | |')
```

It reads every file's header, which takes a few seconds.

## Who to ask

Jim Mertens: kotekan, the incoherent search, and the data on cs00.
