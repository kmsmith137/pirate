"""Shared pieces of the grouper injection study: the configs, the six streams' burst schedules
(with their seeds), the cells files, and ROWS, the table of groupers that the study compares.

See README.md in this directory. Every result can be regenerated from the seeds in this file.
"""

import json
import math
import os

import numpy as np


REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CONFIG_FILE = os.path.join(REPO_DIR, 'configs', 'dedispersion', 'chord_sb2_et.yml')
XMD_FILE = os.path.join(REPO_DIR, 'configs', 'xengine_metadata.yml')

# The X-engine metadata is XMD_FILE with 195 FPGA counts per FRB time sample (instead of 256):
# 195 x 5.12 us = 0.9984 ms samples. The streams are single-beam, with beam id BEAM_ID.
SEQ_PER_FRB_TIME_SAMPLE = 195
BEAM_ID = 100
DT_MS = 0.9984
NT_CHUNK = 2048                         # time samples per chunk (the config's time_samples_per_chunk)
CHUNK_S = NT_CHUNK * DT_MS * 1.0e-3     # 2.045 s

K_DM = 4148.808                         # dispersion constant, s MHz^2 per (pc cm^-3)
NU_LO, NU_HI = 300.0, 1500.0            # the band, MHz

STREAMS = ('smoke', 'A', 'B', 'noise1', 'noise2', 'pairs')
NOISE_STREAMS = ('noise1', 'noise2')

# Seeds of the burst schedules (numpy default_rng, as in the December 2026 study, so the
# schedules are the same), and of the noise (ksgpu.seed_default_rng(), see inject.py).
SCHEDULE_SEEDS = {'smoke': 101, 'A': 201, 'B': 202, 'pairs': 301}
NOISE_SEEDS = {'smoke': 1101, 'A': 1201, 'B': 1202, 'noise1': 1401, 'noise2': 1402, 'pairs': 1301}

# The noise-only streams: NOISE_WARMUP_CHUNKS chunks, until every tree is steady-state (tree 9,
# DM up to 11828, needs 524 s), then NOISE_CHUNKS analyzed chunks (one beam-hour).
NOISE_WARMUP_CHUNKS = int(math.ceil(530.0 / CHUNK_S))   # 260
NOISE_CHUNKS = 1761

# Default save thresholds of inject.py: cells with S/N >= TAU_SAVE are kept. The noise streams
# keep more, for the noise histograms.
TAU_SAVE = 7.0
TAU_SAVE_NOISE = 5.5


####################################################################################################
#
# The groupers (rows of the tables). Each row is a 'grouper:' block without its snr_threshold,
# which is the analysis threshold (8 or 10). pirate_frb.make_grouper() builds every row: type
# 'footprint' is FootprintGrouper (footprint_grouper.py, which registers the type when imported),
# and the others are pirate's own groupers.


class Row:
    def __init__(self, name, type, **params):
        self.name = name
        self.type = type
        self.params = params

    def grouper_config(self, tau):
        from pirate_frb import GrouperConfig
        return GrouperConfig(self.type, float(tau), self.params)


def _bowtie(R, W):
    # max_events_per_beam is the GPU bowtie's maximum (constants::bowtie_max_events), so that the
    # per-chunk event cap rarely binds; get_num_events_dropped() reports when it does.
    return Row(f'fixed({R},{W})', 'bowtie', dm_reach=R, waist_bins=W, max_events_per_beam=32)


def _footprint(name, rule, rho, omega, **kw):
    return Row(name, 'footprint', rule=rule, rho=float(rho), omega=float(omega), **kw)


ROWS = [
    _bowtie(8, 1),
    _bowtie(16, 2),
    _bowtie(32, 3),
    _footprint('adaptive(1,2)', 'adaptive', 1, 2),
    _footprint('adaptive(1.5,2)', 'adaptive', 1.5, 2),
    _footprint('adaptive(2,2)', 'adaptive', 2, 2),
    _footprint('adaptive(3,2)', 'adaptive', 3, 2),
    _footprint('adaptive_floor', 'adaptive_floor', 1.5, 2),
    _footprint('uniform', 'uniform', 1.5, 2),
    _footprint('width_only(1,2)', 'width_only', 1, 2),
    _footprint('width_only(1.5,2)', 'width_only', 1.5, 2),
    _footprint('snr_scaled(1.5,2,cap3s)', 'snr_scaled', 1.5, 2, cap_s=3.0),
    # Matteo Trudu's grouper, with configs/grouper/two_stage.yml's values, except timeout_ms 0
    # (no deadline), so that a loaded machine can't change its events.
    Row('two_stage', 'two_stage', dm_reach=8, waist_bins=1, halo_size=2, dm_tolerance=1.5, time_tolerance=1.5,
        timeout_ms=0, timeout_policy='discard'),
]

ROWS_BY_NAME = {r.name: r for r in ROWS}


####################################################################################################
#
# Configs and plans


def load_config():
    """The dedispersion config (CONFIG_FILE), without its grouper block."""
    from pirate_frb import DedispersionConfig, GrouperConfig
    config = DedispersionConfig.from_yaml(CONFIG_FILE)
    config.grouper = GrouperConfig()
    return config


def load_xmd():
    """The X-engine metadata of a stream: XMD_FILE with SEQ_PER_FRB_TIME_SAMPLE, no frequency
    channel list, and one beam (BEAM_ID), as OfflineDedisperser wants."""
    from pirate_frb.core import XEngineMetadata
    xmd = XEngineMetadata.from_yaml_file(XMD_FILE)
    xmd.seq_per_frb_time_sample = SEQ_PER_FRB_TIME_SAMPLE
    xmd.freq_channels = []
    xmd.beam_ids = [BEAM_ID]
    xmd.beam_positions_x = [0.0]
    xmd.beam_positions_y = [0.0]
    xmd.validate()
    return xmd


def make_plan(config_yaml, xmd):
    """The minimal plan of a replay (pirate_frb.run_offline_grouper.make_plan()): the config
    in 'config_yaml', with no grouper, and with the frequency zones and the sample time of the
    X-engine metadata 'xmd', as OfflineDedisperser sets them."""
    from pirate_frb import DedispersionConfig, GrouperConfig
    from pirate_frb.run_offline_grouper import make_plan as _make_plan

    config = DedispersionConfig.from_yaml_string(config_yaml)
    config.grouper = GrouperConfig()
    config.zone_nfreq = list(xmd.zone_nfreq)
    config.zone_nfreq_coarse = list(xmd.zone_nfreq_coarse)
    config.zone_freq_edges = list(xmd.zone_freq_edges)
    config.time_sample_ms = xmd.dt_ns_per_seq * xmd.seq_per_frb_time_sample / 1.0e6
    return _make_plan(config)


####################################################################################################
#
# Cells files (written by inject.py)


def cells_path(dirname, stream):
    return os.path.join(dirname, f'cells_{stream}.npz')


def load_cells(path):
    """Reads a cells file. Returns (cells, truth, meta): the cells (a dict of 1-d arrays 'tree',
    'chunk', 'row', 'col', 'snr', 'token'), the stream's truth (a dict: the schedule's arrays,
    plus 'it_start', 'it_end' and 'snr_e'), and the metadata dict (which holds 'config_yaml',
    'xmd_yaml', 'nchunks' and 'tau_save')."""
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d['meta_json']))
        cells = {k: d[k] for k in ('tree', 'chunk', 'row', 'col', 'snr', 'token')}
        truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
    return cells, truth, meta


####################################################################################################
#
# The burst schedules (truth), one per stream: one entry per burst.
#
#   kind      'bb' (broadband), 'nb' (narrowband), 'corner' (20-30 ms wide, 949-1500 MHz), or
#             'pair_bb' / 'pair_nb' (the pairs stream)
#   dm        pc cm^-3
#   seam      True if the DM was placed near the tree 0 / tree 2 boundary (1461-1501)
#   snr       the injected S/N (SinglePulse's snr, over the whole band)
#   width_ms  SinglePulse.intrinsic_width, in ms: a Gaussian SIGMA (FWHM = 2.355 sigma)
#   sm        SinglePulse.sm: the scattering time in ms at 1 GHz (it scales as nu^-4)
#   tau400_ms the scattering time at 400 MHz
#   sub_lo, sub_hi   the burst's band, MHz (0 and 1e9 for broadband)
#   t300      arrival time at 300 MHz, in s from the start of the stream
#   t_undisp  t300 - K_DM dm / 300^2
#   idx       the burst's index
#
# and per stream 'nchunks'. The pairs stream adds pair_id, pair_ddm, pair_dt and pair_member,
# and the noise streams add analyze_from_chunk.

SEAM_LO, SEAM_HI = 1461.0, 1501.0
CORNER_LO, CORNER_HI = 948.7, 1500.0


def s_of_nu(nu):
    """Normalized nu^-2 coordinate: 0 at 1500 MHz, 1 at 300 MHz."""
    return (NU_HI**-2 - np.asarray(nu, dtype=float)**-2) / (NU_HI**-2 - NU_LO**-2)


def nu_of_s(s):
    return (NU_HI**-2 + np.asarray(s, dtype=float) * (NU_LO**-2 - NU_HI**-2)) ** -0.5


def _sweep_s(dm):
    return K_DM * dm * (300.**-2 - 1500.**-2)


def _draw_bursts(rng, n, dm_max, n_seam, frac_corner=0.10, frac_nb=0.50, frac_scat=0.25):
    kind = np.array(['bb'] * n, dtype=object)
    perm = rng.permutation(n)
    n_corner = int(round(frac_corner * n))
    n_nb = int(round(frac_nb * n))
    kind[perm[:n_corner]] = 'corner'
    kind[perm[n_corner:n_nb]] = 'nb'

    dm = rng.uniform(50., dm_max, size=n)
    seam = np.zeros(n, bool)
    if n_seam > 0:
        iseam = rng.choice(n, size=n_seam, replace=False)
        dm[iseam] = rng.uniform(SEAM_LO, SEAM_HI, size=n_seam)
        seam[iseam] = True

    snr = np.exp(rng.uniform(np.log(10.), np.log(100.), size=n))
    width = np.exp(rng.uniform(np.log(0.5), np.log(30.), size=n))

    # Scattering: tau at 400 MHz log-uniform on [10, 50] ms, i.e. sm = tau_400 * 0.4^4 (ms at 1 GHz).
    scat = rng.random(n) < frac_scat
    tau400 = np.where(scat, np.exp(rng.uniform(np.log(10.), np.log(50.), size=n)), 0.0)
    sm = tau400 * 0.4**4

    sub_lo = np.zeros(n)
    sub_hi = np.full(n, 1.0e9)
    # Narrowband: the fraction of the band in nu^-2 is log-uniform on [1/16, 1/2], at a random position.
    for i in np.nonzero(kind == 'nb')[0]:
        f = np.exp(rng.uniform(np.log(1/16.), np.log(1/2.)))
        s0 = rng.uniform(0., 1. - f)
        sub_hi[i] = nu_of_s(s0)
        sub_lo[i] = nu_of_s(s0 + f)
    ic = kind == 'corner'
    sub_lo[ic] = CORNER_LO
    sub_hi[ic] = CORNER_HI
    width[ic] = rng.uniform(20., 30., size=ic.sum())

    return dict(kind=kind.astype(str), dm=dm, seam=seam, snr=snr, width_ms=width, sm=sm, tau400_ms=tau400,
                sub_lo=sub_lo, sub_hi=sub_hi)


def _finish(d, t300, tail_s=10.0):
    d['t300'] = t300
    d['t_undisp'] = t300 - K_DM * d['dm'] / 300.**2
    d['idx'] = np.arange(len(t300))
    d['nchunks'] = np.int64(int(np.ceil((t300.max() + tail_s) / CHUNK_S)))
    return d


def _make_stream(seed, n, dm_max, n_seam, spacing=5.0, jitter=0.5):
    # n bursts, one every 'spacing' s (+- jitter), after the longest sweep in the band.
    rng = np.random.default_rng(seed)
    d = _draw_bursts(rng, n, dm_max, n_seam)
    t_first = _sweep_s(dm_max) + 10. + jitter + 0.5
    t300 = t_first + spacing * np.arange(n) + rng.uniform(-jitter, jitter, size=n)
    return _finish(d, t300)


def _make_pairs(seed):
    # 80 pairs of S/N-20 bursts in tree 0: every (kind, dDM, dt) combination twice, in random order.
    rng = np.random.default_rng(seed)
    kinds = ['bb', 'nb']
    ddms = [1., 3., 10., 30.]
    dts = [0.05, 0.2, 0.5, 1.0, 2.0]
    combos = [(k, ddm, dt, rep) for k in kinds for ddm in ddms for dt in dts for rep in range(2)]
    order = rng.permutation(len(combos))
    combos = [combos[i] for i in order]
    dm_max = 1300. + 30.
    t_first = _sweep_s(dm_max) + 10. + 1.0
    # nb: 1/8 of the band in nu^-2, centred mid-band (s in [7/16, 9/16]).
    nb_lo, nb_hi = float(nu_of_s(9/16.)), float(nu_of_s(7/16.))
    rows = []
    for ip, (k, ddm, dt, rep) in enumerate(combos):
        T = t_first + 8.0 * ip + rng.uniform(-0.5, 0.5)
        dm0 = rng.uniform(150., 1300.)
        for j in range(2):
            rows.append(dict(kind='pair_' + k, dm=dm0 + j * ddm, seam=False, snr=20.0,
                             width_ms=(1.0 if k == 'bb' else 10.0), sm=0.0, tau400_ms=0.0,
                             sub_lo=(0.0 if k == 'bb' else nb_lo), sub_hi=(1.0e9 if k == 'bb' else nb_hi),
                             t300=T + j * dt, pair_id=ip, pair_ddm=ddm, pair_dt=dt, pair_member=j))
    d = {key: np.array([r[key] for r in rows]) for key in rows[0]}
    t300 = d.pop('t300')
    return _finish(d, t300)


def _make_noise():
    return dict(nchunks=np.int64(NOISE_WARMUP_CHUNKS + NOISE_CHUNKS), analyze_from_chunk=np.int64(NOISE_WARMUP_CHUNKS),
                idx=np.zeros(0, int), dm=np.zeros(0), t300=np.zeros(0), t_undisp=np.zeros(0),
                kind=np.zeros(0, dtype='<U6'), seam=np.zeros(0, bool), snr=np.zeros(0),
                width_ms=np.zeros(0), sm=np.zeros(0), tau400_ms=np.zeros(0),
                sub_lo=np.zeros(0), sub_hi=np.zeros(0))


def make_schedule(stream):
    """The burst schedule (truth) of one stream: a dict of arrays (see above)."""
    if stream == 'smoke':
        return _make_stream(seed=SCHEDULE_SEEDS['smoke'], n=20, dm_max=1400., n_seam=0)
    if stream in ('A', 'B'):
        return _make_stream(seed=SCHEDULE_SEEDS[stream], n=200, dm_max=2900., n_seam=30)
    if stream == 'pairs':
        return _make_pairs(seed=SCHEDULE_SEEDS['pairs'])
    if stream in NOISE_STREAMS:
        return _make_noise()
    raise ValueError(f'unknown stream {stream!r} (expected one of {", ".join(STREAMS)})')
