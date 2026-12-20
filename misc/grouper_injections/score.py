"""Scores the groupers' events (from run_groupers.py) against the injected bursts, and writes
DIR/tables.md.

Usage: python score.py DIR [--rows PATTERN]

Reads DIR/cells_STREAM.npz (for the truth) and DIR/events/*.npz, for streams A and B (the
bursts), pairs, noise1 and noise2, at tau = 8 and 10. PATTERN selects rows, as in
run_groupers.py. The scoring definitions are in README.md ("How the tests were run").
"""

import argparse
import collections
import fnmatch
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import run_groupers
from footprint_grouper import FootprintRule, TreeGeometry, max_time_reach


BURST_STREAMS = ('A', 'B')
TAUS = (8.0, 10.0)
MATCH_DT, MATCH_DDM = 2.5, 40.0   # the "near" window: +-2.5 s in t300, +-40 in DM
ELIG_SNR = 10.0                   # a unit is eligible if its injected S/N inside the group's band is >= this
CLASS_ORDER = ('bb_narrow', 'bb_wide', 'nb_narrow', 'nb_wide', 'corner', 'bright', 'seam', 'scattered')

# The two-stage grouper's lag: stage 2 waits for the next chunk's peaks (its halo), plus stage
# 1's time radius, which together are capped at one chunk in the coarsest full-band tree.
TWO_STAGE_LAG_S = common.CHUNK_S


class Geometry:
    """What the scoring needs from the plan of a cells file: the tree constants (TreeGeometry),
    each group's trigger frequency 'nu_e' and DM range 'group_dm', and the FPGA count length."""

    def __init__(self, meta):
        from pirate_frb.core import XEngineMetadata
        xmd = XEngineMetadata.from_yaml_string(meta['xmd_yaml'])
        plan = common.make_plan(meta['config_yaml'], xmd)
        self.tg = TreeGeometry(plan)
        self.nu_e = {t.early_trigger_level: t.trigger_frequency for t in plan.trees}
        e = self.tg.e
        self.group_dm = {g: (self.tg.dm_min[e == g].min(), self.tg.dm_max[e == g].max()) for g in self.tg.groups}
        self.dt_ns_per_seq = xmd.dt_ns_per_seq


def load_events(path, geom):
    """The events of one event file, flattened: a dict of per-event arrays t300 (the arrival time
    at 300 MHz, s from the start of the stream), dm, snr, w (width, ms), flo and fhi (subband,
    MHz), tree and e. Also returns the file's metadata."""
    from pirate_frb import read_event_lists

    (lists, metadata) = read_event_lists(path)
    cat = lambda k: np.concatenate([np.zeros(0)] + [getattr(ev, k) for ev in lists])
    tree = cat('tree_indices').astype(np.int64)
    ev = dict(t300=cat('fpga_timestamps') * geom.dt_ns_per_seq * 1.0e-9, dm=cat('dms'), snr=cat('snrs'),
              w=cat('widths_ms'), flo=cat('subband_freqs_lo_MHz'), fhi=cat('subband_freqs_hi_MHz'),
              tree=tree, e=geom.tg.e[tree])
    return ev, metadata


def burst_classes(tr):
    w_eff = np.sqrt(tr['width_ms']**2 + tr['tau400_ms']**2)
    kind = tr['kind']
    return {
        'bb_narrow': (kind == 'bb') & (w_eff < 5),
        'bb_wide': (kind == 'bb') & (w_eff >= 5),
        'nb_narrow': (kind == 'nb') & (w_eff < 5),
        'nb_wide': (kind == 'nb') & (w_eff >= 5),
        'corner': kind == 'corner',
        'bright': tr['snr'] > 50,
        'seam': (tr['dm'] >= 1461) & (tr['dm'] <= 1501),
        'scattered': tr['sm'] > 0,
    }


def attribute_events(ev, tr, nu_e, cross_tol=0.1):
    """Attributes each event to a burst. Returns (burst, kind): the burst's index (-1 if none),
    and kind 0 ('near'), 1 ('far') or 2 (unattributed).

    The parent is chosen among the bursts whose dispersion track crosses the event's decoded
    track, inside the overlap of the event's subband, the event's group band and the burst's
    band (to within cross_tol s). It is the one with the largest predicted S/N,

        pred = snr_b * sqrt(phi_ov/phi_b) * sqrt(phi_ov/phi_sub) * min(1, W/smear),

    where phi_ov is the overlap's fraction of the band in nu^-2, smear the delay mismatch across
    the overlap, and W the event's width plus the burst's FWHM plus its scattering time at the
    overlap's low edge. The event is 'near' if its parent is within +-MATCH_DT s in t300 and
    +-MATCH_DDM in DM, else 'far'. If no track crosses, the nearest burst in t300 within that
    window is the parent, and the event is 'near'.
    """
    n = len(ev['t300'])
    burst = np.full(n, -1)
    kind = np.full(n, 2)
    if (n == 0) or (len(tr['dm']) == 0):
        return burst, kind

    (te, de) = (ev['t300'], ev['dm'])
    t300 = tr['t300']
    blo = np.maximum(tr['sub_lo'], 300.)
    bhi = np.minimum(tr['sub_hi'], 1500.)
    phi_b = common.s_of_nu(blo) - common.s_of_nu(bhi)
    fwhm_s = 2.355e-3 * tr['width_ms']
    K = common.K_DM

    for k in range(n):
        in_win = (np.abs(te[k] - t300) <= MATCH_DT) & (np.abs(de[k] - tr['dm']) <= MATCH_DDM)
        lo0 = max(ev['flo'][k], nu_e[int(ev['e'][k])])
        hi0 = ev['fhi'][k]
        phi_sub = common.s_of_nu(lo0) - common.s_of_nu(hi0)
        lo = np.maximum(lo0, blo)
        hi = np.minimum(hi0, bhi)
        ok = lo < hi
        Dlo = (te[k] - t300) - K * (de[k] - tr['dm']) * (300.**-2 - lo**-2)
        Dhi = (te[k] - t300) - K * (de[k] - tr['dm']) * (300.**-2 - hi**-2)
        cross = ok & ((np.sign(Dlo) != np.sign(Dhi)) | (np.minimum(np.abs(Dlo), np.abs(Dhi)) < cross_tol))
        if cross.any():
            cb = np.nonzero(cross)[0]
            phi_ov = common.s_of_nu(lo[cb]) - common.s_of_nu(hi[cb])
            smear = np.abs(Dhi[cb] - Dlo[cb])
            tscat = 1e-3 * tr['sm'][cb] * (lo[cb] / 1000.)**-4
            W = 1e-3 * ev['w'][k] + fwhm_s[cb] + tscat
            p = (tr['snr'][cb] * np.sqrt(phi_ov / phi_b[cb]) * np.sqrt(phi_ov / phi_sub)
                 * np.minimum(1.0, W / np.maximum(smear, 1e-9)))
            i = np.argmax(p)
            burst[k] = cb[i]
            kind[k] = 0 if in_win[cb[i]] else 1
        elif in_win.any():
            j = np.nonzero(in_win)[0]
            burst[k] = j[np.argmin(np.abs(te[k] - t300[j]))]
            kind[k] = 0
    return burst, kind


def unit_records(ev, tr, tau, stream, geom):
    """One record per unit: a (burst, group e) pair, for e = 0 and 1, whose group covers the
    burst's DM. Each record counts the near events 'n', the far events 'n_far', and 'n_all'.
    An event attributed to a burst whose DM its group doesn't cover is booked as a far event of
    the burst's e = 0 unit. Returns (records, number unattributed, number booked that way)."""

    (b, kind) = attribute_events(ev, tr, geom.nu_e)
    covers = lambda g, dm: geom.group_dm[g][0] <= dm < geom.group_dm[g][1]
    recs = {}
    for g in (0, 1):
        for i in range(len(tr['dm'])):
            if covers(g, tr['dm'][i]):
                snr_g = tr['snr_e'][i][g]
                recs[(i, g)] = dict(stream=stream, burst=i, group=g, snr_g=snr_g, n=0, n_far=0,
                                    eligible=(snr_g >= ELIG_SNR), missable=(snr_g >= tau + 2))
    n_edge = 0
    for k in range(len(b)):
        if b[k] < 0:
            continue
        key = (int(b[k]), int(ev['e'][k]))
        if key not in recs:
            recs[(int(b[k]), 0)]['n_far'] += 1
            n_edge += 1
        elif kind[k] == 0:
            recs[key]['n'] += 1
        else:
            recs[key]['n_far'] += 1
    out = []
    for (_, rec) in sorted(recs.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        rec['n_all'] = rec['n'] + rec['n_far']
        out.append(rec)
    return out, int(np.sum(b < 0)), n_edge


def stats(units):
    """The headline numbers of a set of unit records."""
    el = [u for u in units if u['eligible']]
    ms = [u for u in units if u['missable']]
    n = np.array([u['n'] for u in el])
    na = np.array([u['n_all'] for u in el])
    wt = np.array([u['snr_g'] ** -1.5 for u in el])   # Euclidean: dN/dS ~ S^-1 becomes S^-2.5
    nmiss = sum(u['n'] == 0 for u in ms)
    return dict(n_units=len(el), near=n.mean(), dup=100 * np.mean(n >= 2), alln=na.mean(), dupall=100 * np.mean(na >= 2),
                eucl=100 * np.sum(wt * (na >= 2)) / wt.sum(), miss=100 * nmiss / len(ms), nmiss=nmiss, nms=len(ms),
                maxall=int(na.max()))


def pair_resolution(ev, tr, geom):
    """For the pairs stream: whether each pair is resolved (each burst gets >= 1 event of group
    e = 0, assigned to the nearer burst in (t300, kappa_0 DM), within the near window), per pair,
    and the pairs' kinds."""
    pid, mem = tr['pair_id'], tr['pair_member']
    npair = int(pid.max()) + 1
    pkind = np.array([tr['kind'][(pid == p) & (mem == 0)][0] for p in range(npair)])
    k0 = geom.tg.kappa[0] * 1e-3      # s per DM unit
    m = (ev['e'] == 0)
    (te, de) = (ev['t300'][m], ev['dm'][m])
    d = np.hypot(te[:, None] - tr['t300'][None, :], k0 * (de[:, None] - tr['dm'][None, :]))
    b = np.argmin(d, axis=1) if len(te) else np.zeros(0, int)
    ok = (np.abs(te - tr['t300'][b]) <= MATCH_DT) & (np.abs(de - tr['dm'][b]) <= MATCH_DDM)
    b = b[ok]
    cnt = np.zeros((npair, 2), int)
    np.add.at(cnt, (pid[b], mem[b]), 1)
    res = (cnt[:, 0] >= 1) & (cnt[:, 1] >= 1)
    return float(res[pkind == 'pair_bb'].mean()), float(res[pkind == 'pair_nb'].mean())


def lag_s(row, geom):
    """The lag column: the largest time reach R + W in the full-band group (e = 0)."""
    if row.type == 'two_stage':
        return TWO_STAGE_LAG_S
    if row.type == 'bowtie':
        rule = FootprintRule('fixed', row.params['dm_reach'], row.params['waist_bins'])
    else:
        rule = FootprintRule(row.params['rule'], row.params['rho'], row.params['omega'], row.params.get('cap_s'))
    return max_time_reach(rule, geom.tg, 0) / 1e3


def main():
    ap = argparse.ArgumentParser(description='Score the events, and write DIR/tables.md (see README.md).')
    ap.add_argument('dir', help='the data directory')
    ap.add_argument('--rows', default='*', help="comma-separated row-name patterns (default '*': every row)")
    args = ap.parse_args()

    pats = args.rows.split(',')
    rows = [r for r in common.ROWS if any(fnmatch.fnmatchcase(r.name, p) for p in pats)]
    epath = lambda r, tau, s: run_groupers.events_path(args.dir, r.name, tau, s)

    TR, CLS = {}, {}
    for s in BURST_STREAMS + ('pairs',) + common.NOISE_STREAMS:
        (_, TR[s], meta) = common.load_cells(common.cells_path(args.dir, s))
        TR[s]['nchunks_run'] = int(meta['nchunks'])
        if s == 'A':
            geom = Geometry(meta)
    for s in BURST_STREAMS:
        CLS[s] = burst_classes(TR[s])

    UNITS, PAIRS, NOISE, MD = {}, {}, {}, {}
    noise_hours = sum((TR[s]['nchunks_run'] - int(TR[s]['analyze_from_chunk'])) * common.CHUNK_S / 3600.
                      for s in common.NOISE_STREAMS)

    for r in rows:
        for tau in TAUS:
            UNITS[(r.name, tau)] = []
            for s in BURST_STREAMS:
                (ev, MD[(r.name, tau, s)]) = load_events(epath(r, tau, s), geom)
                UNITS[(r.name, tau)] += unit_records(ev, TR[s], tau, s, geom)[0]
            (ev, MD[(r.name, tau, 'pairs')]) = load_events(epath(r, tau, 'pairs'), geom)
            PAIRS[(r.name, tau)] = pair_resolution(ev, TR['pairs'], geom)
            # False events: events in the noise streams after the warm-up, by arrival time.
            NOISE[(r.name, tau)] = 0
            for s in common.NOISE_STREAMS:
                (ev, MD[(r.name, tau, s)]) = load_events(epath(r, tau, s), geom)
                NOISE[(r.name, tau)] += int(np.sum(ev['t300'] >= int(TR[s]['analyze_from_chunk']) * common.CHUNK_S))
        print(f'score.py: {r.name} done', flush=True)

    ST = {(r.name, tau): stats(UNITS[(r.name, tau)]) for r in rows for tau in TAUS}
    out = ['# Tables (generated by score.py)', '']
    a = ST[(rows[0].name, 8.0)]
    out += [f'Streams A and B: {sum(len(TR[s]["dm"]) for s in BURST_STREAMS)} bursts, {a["n_units"]} eligible units'
            f' (burst, tree group) at tau = 8. Noise: {noise_hours:.3f} beam-hours. Pairs: '
            f'{int(TR["pairs"]["pair_id"].max()) + 1} pairs.', '']

    def headline(tau):
        ret = [f'## Headline, tau = {tau:g}', '',
               '| rule | near dup | any extra | any extra (Euclidean) | max events, one burst | missed | pairs bb / nb | lag (s) |',
               '|---|---|---|---|---|---|---|---|']
        for r in rows:
            a = ST[(r.name, tau)]
            (bb, nb) = PAIRS[(r.name, tau)]
            ret.append(f'| {r.name} | {a["dup"]:.1f}% | {a["dupall"]:.1f}% | {a["eucl"]:.1f}% | {a["maxall"]} | '
                       f'{a["miss"]:.1f}% | {bb:.2f} / {nb:.2f} | {lag_s(r, geom):.2f} |')
        return ret + ['']

    out += headline(8.0) + headline(10.0)

    # The detailed headline, in the December 2026 study's summary_table.md format.
    out += ['## Detailed headline, tau = 8', '',
            '| rule | ev/burst (near) | % dup (near) | ev/burst (all) | % with extra (all) | % with extra (all, Euclidean) | % missed | % missed, tau=10 | false/beam-hr | max events, one burst | pairs resolved bb / nb | time reach e=0 (s) |',
            '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        (a, b) = (ST[(r.name, 8.0)], ST[(r.name, 10.0)])
        (bb, nb) = PAIRS[(r.name, 8.0)]
        fn = NOISE[(r.name, 8.0)]
        out.append(f'| {r.name} | {a["near"]:.3f} | {a["dup"]:.1f} | {a["alln"]:.2f} | {a["dupall"]:.1f} | {a["eucl"]:.1f} | '
                   f'{a["miss"]:.1f} ({a["nmiss"]}/{a["nms"]}) | {b["miss"]:.1f} ({b["nmiss"]}/{b["nms"]}) | '
                   f'{fn / noise_hours:.1f} ({fn}) | {a["maxall"]} | {bb:.2f} / {nb:.2f} | {lag_s(r, geom):.2f} |')
    out += ['', '## Detailed headline, tau = 10', '',
            '| rule | ev/burst (near) | % dup (near) | ev/burst (all) | % with extra (all) | % with extra (all, Euclidean) | % missed | false/beam-hr | pairs resolved bb / nb |',
            '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        a = ST[(r.name, 10.0)]
        (bb, nb) = PAIRS[(r.name, 10.0)]
        fn = NOISE[(r.name, 10.0)]
        out.append(f'| {r.name} | {a["near"]:.3f} | {a["dup"]:.1f} | {a["alln"]:.2f} | {a["dupall"]:.1f} | {a["eucl"]:.1f} | '
                   f'{a["miss"]:.1f} ({a["nmiss"]}/{a["nms"]}) | {fn / noise_hours:.1f} ({fn}) | {bb:.2f} / {nb:.2f} |')
    out.append('')

    # By burst class.
    out += ['## By burst class, tau = 8, near window: events per unit / % of units with >= 2 events / % missed', '']
    hdr = []
    for k in CLASS_ORDER:
        n = sum(1 for u in UNITS[(rows[0].name, 8.0)] if u['eligible'] and CLS[u['stream']][k][u['burst']])
        hdr.append(f'{k} (n={n})')
    out += ['| rule | ' + ' | '.join(hdr) + ' |', '|---' * (len(CLASS_ORDER) + 1) + '|']
    for r in rows:
        cells = []
        for k in CLASS_ORDER:
            units = [u for u in UNITS[(r.name, 8.0)] if CLS[u['stream']][k][u['burst']]]
            el = np.array([u['n'] for u in units if u['eligible']])
            ms = [u for u in units if u['missable']]
            miss = 100 * np.mean([u['n'] == 0 for u in ms]) if ms else float('nan')
            cells.append(f'{el.mean():.2f} / {100 * np.mean(el >= 2):.0f} / {miss:.1f}')
        out.append(f'| {r.name} | ' + ' | '.join(cells) + ' |')
    out.append('')

    # False events.
    out += [f'## False events in the noise streams ({noise_hours:.3f} beam-hours): per beam-hour (count)', '',
            '| rule | ' + ' | '.join(f'tau = {t:g}' for t in TAUS) + ' |', '|---' * (len(TAUS) + 1) + '|']
    for r in rows:
        out.append(f'| {r.name} | ' + ' | '.join(f'{NOISE[(r.name, t)] / noise_hours:.1f} ({NOISE[(r.name, t)]})' for t in TAUS) + ' |')
    out.append('')

    # The bowtie's event cap.
    streams = BURST_STREAMS + ('pairs',) + common.NOISE_STREAMS
    brows = [r for r in rows if r.type == 'bowtie']
    if brows:
        out += ['## The GPU bowtie\'s event cap: calls in which a beam reached max_events_per_beam (so may have lost events)', '',
                '| rule | ' + ' | '.join(f'{s}, tau = {t:g}' for t in TAUS for s in streams) + ' |',
                '|---' * (len(TAUS) * len(streams) + 1) + '|']
        for r in brows:
            out.append(f'| {r.name} | ' + ' | '.join(str(MD[(r.name, t, s)]['calls_at_cap']) for t in TAUS for s in streams) + ' |')
        out.append('')

    # Run times.
    out += ['## Grouper run times: the data calls of the five scored streams, tau = 8', '',
            '| rule | calls | total (s) | median per call (ms) | max per call (ms) |', '|---|---|---|---|---|']
    for r in rows:
        t = np.concatenate([MD[(r.name, 8.0, s)]['call_times_s'] for s in streams])
        out.append(f'| {r.name} | {len(t)} | {t.sum():.1f} | {1e3 * np.median(t):.1f} | {1e3 * t.max():.1f} |')
    out.append('')

    path = os.path.join(args.dir, 'tables.md')
    with open(path, 'w') as f:
        f.write('\n'.join(out) + '\n')
    print('\n'.join(out))
    print(f'score.py: wrote {path}')


if __name__ == '__main__':
    main()
