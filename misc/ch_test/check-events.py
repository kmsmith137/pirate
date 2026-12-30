#!/usr/bin/env python3
"""Check an offline grouper's events, against three independent references.

    check-events.py --event-file D.asdf --snrmap-dir DIR --xengine-log X.log --beam 10
                    [--replay-event-file R.asdf] [--sifter-log S.log]

D.asdf and DIR are the outputs of one 'pirate_frb run offline_dedisperser -e D.asdf
--snrmap-dir DIR' (with a grouper, i.e. without -G), on an acqdir of simulated FRBs.
The events are in D.asdf. Everything else that the checks need (band, chunk length,
clock, and which chunks were searched) is in the beam's snrmap file. The checks:

  replay  (--replay-event-file) R.asdf is the event file of 'pirate_frb run
          offline_grouper -e R.asdf DIR'. Same S/N maps, same grouper: the
          events (of every beam) must be exactly equal, and in the same order.

  truth   Every FRB that the fake X-engine injected into the beam, inside the
          acquired chunk range, must have an event with nearly its DM and arrival
          time. The S/N and DM error of the best one are printed. Events that
          match no injection are listed, and are a warning, not a failure.

  live    (--sifter-log) The events that the live search sent to the sifter for
          this beam must be the offline ones. Use it only if the live search ran
          the same dedispersion config and the same grouper as the offline run:
          true for the toy search in its default mode, but not for the production
          search (whose offline config differs) or for a different grouper (-c).

Tolerances. An event matches an injection if their DMs agree within

    dm_tol = max(--dm-tol, --dm-frac * DM)

and their arrival times within 0.1 s plus the dispersion delay of dm_tol at the
bottom of the band. (An event's DM and arrival-time errors are correlated.) In the
live check, the sifter's printed values have 4 digits, so S/N must agree within 1%
and DM within 0.1%.

Edges. A pulse whose dispersion sweep starts before the acquired data (plus
--warmup chunks) may legitimately be missed offline, or be reported with other
parameters: such an injection, if unmatched, is counted as 'warm', not as a miss,
and the live check ignores such events. The live check also ignores the last
--tail chunks, which the offline grouper decides without the data that follows
them.

Exit status 0 if every check passed, 1 if one failed, and 2 if the inputs could
not be used. A check with nothing to compare is an error, never a pass.
"""

import argparse
import re
import sys

K_DM_MS = 4.148808e6   # pirate::constants::k_dm, in ms MHz^2

# "    injected FRB: beam_id=100, dm=1310, fpga_timestamp=52428800, ..."
RE_INJECT = re.compile(
    r'injected FRB: beam_id=(\d+), dm=([\d.eE+-]+),\s*fpga_timestamp=(\d+)')
RE_SIFTER_HDR = re.compile(r'^toy_sifter (FROM_SIMULATOR )?beamset=')
# "    beam_id=44, dm=2211, fpga_timestamp=472355961, ..., snr=30, tree_index=0"
RE_SIFTER_EV = re.compile(
    r'^\s+beam_id=(\d+), dm=([\d.eE+-]+), fpga_timestamp=(\d+)'
    r'.*?snr=([\d.eE+-]+), tree_index=(\d+)')


def die(msg):
    print(f"check-events: ERROR: {msg}", file=sys.stderr)
    sys.exit(2)


class Events:
    """The contents of one event file, plus the constants that the checks need."""

    def __init__(self, path, snrmap_dir, beam):
        # Imported here so that --help works without the venv.
        from pirate_frb import FrbEventList, SnrMapFile
        from pirate_frb.run_offline_grouper import find_snrmap_files

        # The beam's snrmap file. Only one per beam is supported, which is what
        # 'run offline_dedisperser' writes.
        try:
            files = [f for f in map(SnrMapFile, find_snrmap_files([snrmap_dir])) if f.beam_id == beam]
        except (OSError, ValueError) as e:
            die(str(e))
        if len(files) != 1:
            die(f"{snrmap_dir}: expected one snrmap file of beam {beam}, got {len(files)}")

        config = files[0].config
        timing = files[0].timing
        self.freq_lo, self.freq_hi = config.zone_freq_edges[0], config.zone_freq_edges[-1]
        self.ms_per_seq = timing['dt_ns_per_seq'] * 1e-6
        self.seqs_per_chunk = config.time_samples_per_chunk * timing['seq_per_frb_time_sample']

        # The beam's chunks.
        self.lo = files[0].ichunk_first
        self.hi = self.lo + files[0].nchunks - 1

        # Every beam's events (an FrbEventList).
        self.event_list = x = FrbEventList.from_asdf(path)

        # (fpga, dm, snr, tree_index) per event of the beam
        self.events = sorted(
            (int(t), float(d), float(s), int(i))
            for b, t, d, s, i in zip(x.beam_ids, x.fpga_timestamps, x.dms, x.snrs, x.tree_indices)
            if int(b) == beam)

    def chunk(self, fpga):
        return fpga // self.seqs_per_chunk

    def sweep_chunks(self, dm):
        """Chunks spanned by a pulse's dispersion sweep, across the whole band."""
        ms = K_DM_MS * dm * (self.freq_lo ** -2 - self.freq_hi ** -2)
        return int(ms / (self.seqs_per_chunk * self.ms_per_seq)) + 1

    def is_warm(self, fpga, dm, warmup):
        """True if the pulse's sweep starts before chunk (lo + warmup)."""
        return self.chunk(fpga) - self.sweep_chunks(dm) < self.lo + warmup


def check_replay(ev, path):
    from pirate_frb import FrbEventList
    print("\n=== replay (offline_grouper vs offline_dedisperser) ===")
    a, b = ev.event_list, FrbEventList.from_asdf(path)
    if a.size == 0 and b.size == 0:
        die("the event files hold no events")
    if a.size != b.size:
        print(f"  FAIL  {a.size} events from the dedisperser, {b.size} from the replay")
        return False
    if a != b:
        print(f"  FAIL  both files have {a.size} events, but they are not equal (see 'pirate_frb show events')")
        return False
    print(f"  ok    all {a.size} events exactly equal")
    return True


def check_truth(ev, path, args):
    print("\n=== truth (fake X-engine's injections) ===")
    total, truth = 0, []
    with open(path, errors='replace') as f:
        for ln in f:
            m = RE_INJECT.search(ln)
            if m:
                total += 1
                if int(m.group(1)) == args.beam:
                    truth.append((int(m.group(3)), float(m.group(2))))
    if total == 0:
        die(f"no 'injected FRB:' lines in {path} -- was the fake X-engine run with -f? "
            f"If it was, the log format has changed.")
    inside = sorted(t for t in truth if ev.lo <= ev.chunk(t[0]) <= ev.hi)
    if not inside:
        die(f"none of the {len(truth)} injections on beam {args.beam} fall in chunks "
            f"{ev.lo}..{ev.hi} -- wrong acqdir, beam, or log?")

    used = set()
    matched = warm = miss = solid = 0
    for (fpga, dm) in truth:
        dm_tol = max(args.dm_tol, args.dm_frac * dm)
        ms_tol = 100.0 + K_DM_MS * dm_tol / ev.freq_lo ** 2
        near = [i for i, e in enumerate(ev.events)
                if abs(e[1] - dm) <= dm_tol and abs(e[0] - fpga) * ev.ms_per_seq <= ms_tol]
        used.update(near)     # injections just outside the range can still explain an event
        if (fpga, dm) not in inside:
            continue

        is_warm = ev.is_warm(fpga, dm, args.warmup)
        if near:
            matched += 1
            solid += not is_warm
            e = ev.events[max(near, key=lambda i: ev.events[i][2])]
            print(f"  OK    chunk {ev.chunk(fpga):6d}  dm {dm:9.2f}  {len(near)} event(s), best: snr {e[2]:6.2f}"
                  f"  ddm {e[1] - dm:+7.2f}  dt {(e[0] - fpga) * ev.ms_per_seq:+8.1f} ms")
        else:
            warm += is_warm
            miss += not is_warm
            print(f"  {'warm' if is_warm else 'MISS'}  chunk {ev.chunk(fpga):6d}  dm {dm:9.2f}")

    extra = [e for i, e in enumerate(ev.events) if i not in used]
    for e in extra[:10]:
        print(f"  warn  event matches no injection: chunk {ev.chunk(e[0])}  dm {e[1]:.2f}  snr {e[2]:.2f}  tree {e[3]}")
    print(f"  {matched}/{len(inside)} injections matched, {warm} warm, {miss} missed; "
          f"{len(extra)}/{len(ev.events)} events match no injection")
    if solid == 0:
        print("  FAIL  no injection outside the warm-up was matched")
    return (miss == 0) and (solid > 0)


def check_live(ev, path, args):
    print("\n=== live (the search's own events, from the sifter log) ===")
    live, simulated, nhdr = [], None, 0
    with open(path, errors='replace') as f:
        for ln in f:
            h = RE_SIFTER_HDR.match(ln)
            if h:
                simulated = bool(h.group(1))
                nhdr += not simulated
                continue
            m = RE_SIFTER_EV.match(ln)
            if m and simulated is False and int(m.group(1)) == args.beam:
                live.append((int(m.group(3)), float(m.group(2)), float(m.group(4)), int(m.group(5))))
    if nhdr == 0:
        die(f"no search messages in {path} -- format changed?")

    def keep(e):
        return (not ev.is_warm(e[0], e[1], args.warmup)) and (ev.chunk(e[0]) <= ev.hi - args.tail)

    a, b = [e for e in ev.events if keep(e)], [e for e in live if keep(e)]
    if not a and not b:
        die("no events to compare, away from the acquisition's edges")

    def same(e, f):
        return e[0] == f[0] and e[3] == f[3] and abs(e[1] - f[1]) <= 1e-3 * e[1] + 1e-9 \
            and abs(e[2] - f[2]) <= 1e-2 * e[2]

    left = list(b)
    only_offline = []
    for e in a:
        k = next((k for k, f in enumerate(left) if same(e, f)), None)
        if k is None:
            only_offline.append(e)
        else:
            left.pop(k)

    for (what, xs) in (('offline only', only_offline), ('live only', left)):
        for e in xs[:10]:
            print(f"        {what}: chunk {ev.chunk(e[0])}  dm {e[1]:.4g}  snr {e[2]:.4g}  tree {e[3]}")
    ok = not (only_offline or left)
    print(f"  {'ok  ' if ok else 'FAIL'}  {len(a) - len(only_offline)} events agree, {len(only_offline)} offline only, "
          f"{len(left)} live only")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--event-file', required=True, metavar='ASDF',
                    help="from 'run offline_dedisperser -e'")
    ap.add_argument('--snrmap-dir', required=True, metavar='DIR',
                    help="from 'run offline_dedisperser --snrmap-dir', in the same run")
    ap.add_argument('--xengine-log', required=True)
    ap.add_argument('--beam', type=int, required=True, help='the streamed beam id')
    ap.add_argument('--replay-event-file', metavar='ASDF',
                    help="from 'run offline_grouper -e', on the same run's snrmap files")
    ap.add_argument('--sifter-log', help='also run the live check (see above for when it applies)')
    ap.add_argument('--dm-tol', type=float, default=5.0, help='default 5 pc/cm^3')
    ap.add_argument('--dm-frac', type=float, default=0.02, help='default 0.02')
    ap.add_argument('--warmup', type=int, default=8, metavar='N', help='chunks (default 8)')
    ap.add_argument('--tail', type=int, default=8, metavar='N', help='chunks (default 8)')
    args = ap.parse_args()

    ev = Events(args.event_file, args.snrmap_dir, args.beam)
    print(f"beam {args.beam}: chunks {ev.lo}..{ev.hi}, {len(ev.events)} events, "
          f"band {ev.freq_lo:g}-{ev.freq_hi:g} MHz")

    ok = True
    if args.replay_event_file:
        ok &= check_replay(ev, args.replay_event_file)
    ok &= check_truth(ev, args.xengine_log, args)
    if args.sifter_log:
        ok &= check_live(ev, args.sifter_log, args)

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
