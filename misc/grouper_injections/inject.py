"""Simulates one stream (Gaussian noise plus its scheduled bursts), dedisperses it on the GPU, and
saves the cells of the S/N maps with S/N >= tau_save, with their argmax tokens.

Usage: python inject.py STREAM DIR [-g GPU] [--tau-save T]

STREAM is one of smoke, A, B, noise1, noise2, pairs (see common.py). Writes DIR/cells_STREAM.npz.
The default tau_save is 7 (5.5 for the noise streams). See README.md.

The cells file (npz) holds:

  - the cells, one entry per cell: 'tree' (int8), 'chunk' (int32), 'row' (DM row, int32),
    'col' (time column within the chunk, int32), 'snr' (float32, the float16 map value) and
    'token' (the argmax token, uint32);
  - the truth: every array of the stream's schedule (common.make_schedule()) as 'truth_KEY',
    plus 'truth_it_start' and 'truth_it_end' (each pulse's sample range), and 'truth_snr_e',
    shape (nbursts, 4): the injected S/N inside the band of each early-trigger group e, i.e.
    above that group's trigger frequency;
  - per tree, a histogram of the S/N map ('hist', with bin edges 'hist_edges') and the
    largest S/N of each chunk ('chunk_max', shape (nchunks, ntrees));
  - timings: 't_frame' and 't_dd' (per chunk), 'n_active' (pulses per chunk), 't_build_each'
    (per pulse);
  - 'meta_json', a json dict with the dedispersion config ('config_yaml'), the X-engine
    metadata ('xmd_yaml'), 'nchunks', 'tau_save', the noise seed, and timings.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common


def build_pulse(i, truth, freq_edges, freq_var, nu_c, nu_e, dt_ms):
    """The SinglePulse of burst i, its injected S/N inside each group's band, and the build time."""
    from pirate_frb.simpulse import SinglePulse

    t0 = time.time()
    sp = SinglePulse(dm=float(truth['dm'][i]), sm=float(truth['sm'][i]),
                     intrinsic_width=1.0e-3 * float(truth['width_ms'][i]),
                     spectral_index=0.0,
                     undispersed_arrival_time_sec=float(truth['t_undisp'][i]),
                     time_sample_ms=dt_ms, snr=float(truth['snr'][i]),
                     freq_edges_MHz=freq_edges, freq_variances=freq_var,
                     subband_freq_lo_MHz=float(truth['sub_lo'][i]),
                     subband_freq_hi_MHz=float(truth['sub_hi'][i]))

    # Matched-filter S/N^2 per channel, summed over the channels in each group's band [nu_e, 1500].
    sd = np.asarray(sp.sparse_data, dtype=np.float64)
    off = np.asarray(sp.freq_sd_off)
    ntc = np.asarray(sp.freq_nt)
    cs = np.concatenate([[0.], np.cumsum(sd**2)])
    chan_ss = (cs[off + ntc] - cs[off]) / freq_var
    snr_e = [np.sqrt(chan_ss[nu_c >= nu_e[e] - 1e-9].sum()) for e in sorted(nu_e)]
    return sp, snr_e, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description='Simulate and dedisperse one stream, and save its cells (see README.md).')
    ap.add_argument('stream', choices=common.STREAMS)
    ap.add_argument('dir', help='output directory')
    ap.add_argument('-g', '--gpu', type=int, default=0, help='GPU (default 0)')
    ap.add_argument('--tau-save', type=float, default=None,
                    help=f'save cells with S/N >= this (default {common.TAU_SAVE:g}, or {common.TAU_SAVE_NOISE:g} for the noise streams)')
    args = ap.parse_args()

    name = args.stream
    tau_save = args.tau_save
    if tau_save is None:
        tau_save = common.TAU_SAVE_NOISE if (name in common.NOISE_STREAMS) else common.TAU_SAVE

    import cupy as cp
    import ksgpu
    from pirate_frb.OfflineDedisperser import OfflineDedisperser
    from pirate_frb.core import AssembledFrame

    cp.cuda.Device(args.gpu).use()
    T_START = time.time()

    truth = common.make_schedule(name)
    nchunks = int(truth['nchunks'])
    nb = len(truth['dm'])
    nthreads = 24

    xmd = common.load_xmd()
    config = common.load_config()
    assert config.time_samples_per_chunk == common.NT_CHUNK
    dt_ms = xmd.dt_ns_per_seq * xmd.seq_per_frb_time_sample / 1.0e6
    assert abs(dt_ms - common.DT_MS) < 1.0e-9
    freq_edges = np.asarray(xmd.get_channel_freq_edges())
    freq_var = np.asarray(xmd.get_channel_variances())
    nu_c = 0.5 * (freq_edges[1:] + freq_edges[:-1])

    # The plan's trees, for each group's trigger frequency (the bottom of its band).
    plan = common.make_plan(config.to_yaml_string(), xmd)
    nu_e = {}
    for t in plan.trees:
        nu_e[t.early_trigger_level] = t.trigger_frequency

    print(f'[{name}] {nb} bursts, {nchunks} chunks, dt={dt_ms} ms, gpu={args.gpu}, tau_save={tau_save:g}', flush=True)

    # Build the pulses (CPU, in threads).
    pulses = [None] * nb
    snr_e = np.zeros((nb, len(nu_e)))
    t_build_each = np.zeros(nb)
    t0 = time.time()
    if nb > 0:
        with ThreadPoolExecutor(nthreads) as ex:
            res = ex.map(lambda i: build_pulse(i, truth, freq_edges, freq_var, nu_c, nu_e, dt_ms), range(nb))
            for i, (sp, se, tb) in enumerate(res):
                pulses[i] = sp
                snr_e[i] = se
                t_build_each[i] = tb
    t_build_wall = time.time() - t0
    it_start = np.array([sp.it_start for sp in pulses], dtype=np.int64)
    it_end = np.array([sp.it_end for sp in pulses], dtype=np.int64)
    nbytes = sum(np.asarray(sp.sparse_data).nbytes for sp in pulses)
    print(f'[{name}] built {nb} pulses in {t_build_wall:.1f} s wall '
          f'(sum of per-pulse {t_build_each.sum():.1f} s, {nthreads} threads), {nbytes/1e9:.2f} GB', flush=True)
    if nb:
        assert np.allclose(snr_e[:, 0], truth['snr'], rtol=1e-4), 'snr_e[0] should equal snr'

    od = OfflineDedisperser(config, cuda_device_id=args.gpu)
    hist_edges = np.arange(-4.0, 20.0001, 0.125)
    hist_edges_gpu = cp.asarray(hist_edges, dtype=cp.float32)
    hist = None
    chunk_max = None

    cells = {k: [] for k in ['tree', 'chunk', 'row', 'col', 'snr', 'token']}
    t_frame = np.zeros(nchunks)
    t_dd = np.zeros(nchunks)
    n_active = np.zeros(nchunks, int)

    # The noise. AssembledFrame.randomize() draws its Gaussian noise, and the noise added to the
    # pulses, from per-thread generators that are seeded from ksgpu's default_rng() of the
    # calling thread, the first time that thread draws. This thread makes every randomize()
    # call, and none before this point, so seeding it here makes the noise reproducible.
    ksgpu.seed_default_rng(common.NOISE_SEEDS[name])

    for tci in range(nchunks):
        ta = time.time()
        lo, hi = tci * common.NT_CHUNK, (tci + 1) * common.NT_CHUNK
        act = np.nonzero((it_start < hi) & (it_end > lo))[0]
        n_active[tci] = len(act)
        frame = AssembledFrame.make_uninitialized(xmd, ntime=common.NT_CHUNK, beam_id=common.BEAM_ID, time_chunk_index=tci)
        frame.randomize(normalize=True, gaussian=True, pulses=[pulses[i] for i in act], dt_sp=lo)
        tb = time.time()

        with od.dedisperse(frame) as snrmap:
            if hist is None:
                hist = np.zeros((od.ntrees, len(hist_edges) - 1), np.int64)
                chunk_max = np.zeros((nchunks, od.ntrees), np.float32)
            for t in range(od.ntrees):
                m = cp.asarray(snrmap.coarse_snr[t])[0]
                a = cp.asarray(snrmap.argmax_token[t])[0]
                r, c = cp.nonzero(m >= tau_save)
                h, _ = cp.histogram(m.astype(cp.float32), bins=hist_edges_gpu)
                hist[t] += h.get()
                chunk_max[tci, t] = float(m.max())
                n = int(r.size)
                if n:
                    cells['tree'].append(np.full(n, t, np.int8))
                    cells['chunk'].append(np.full(n, tci, np.int32))
                    cells['row'].append(r.get().astype(np.int32))
                    cells['col'].append(c.get().astype(np.int32))
                    cells['snr'].append(m[r, c].astype(cp.float32).get())
                    cells['token'].append(a[r, c].get().astype(np.uint32))

        tc = time.time()
        t_frame[tci] = tb - ta
        t_dd[tci] = tc - tb
        if (tci % 50 == 0) or (tci == nchunks - 1):
            ncell = sum(len(x) for x in cells['snr'])
            print(f'[{name}] chunk {tci}/{nchunks}: frame {tb-ta:.3f} s ({len(act)} pulses), '
                  f'dd+copy {tc-tb:.3f} s, cells so far {ncell}', flush=True)

    dtypes = {'tree': np.int8, 'chunk': np.int32, 'row': np.int32, 'col': np.int32, 'snr': np.float32, 'token': np.uint32}
    out = {k: (np.concatenate(v) if v else np.zeros(0, dtype=dtypes[k])) for k, v in cells.items()}
    for k, v in truth.items():
        out['truth_' + k] = v
    out['truth_it_start'] = it_start
    out['truth_it_end'] = it_end
    out['truth_snr_e'] = snr_e
    out['hist'] = hist
    out['hist_edges'] = hist_edges
    out['chunk_max'] = chunk_max
    out['t_frame'] = t_frame
    out['t_dd'] = t_dd
    out['n_active'] = n_active
    out['t_build_each'] = t_build_each
    meta = dict(name=name, gpu=args.gpu, tau_save=tau_save, nchunks=nchunks, dt_ms=dt_ms, noise_seed=common.NOISE_SEEDS[name],
                t_build_wall=t_build_wall, nthreads=nthreads, pulse_gb=nbytes / 1e9, t_total=time.time() - T_START,
                config_yaml=config.to_yaml_string(), xmd_yaml=xmd.to_yaml_string())
    out['meta_json'] = np.array(json.dumps(meta))

    # Written under a temporary name, then renamed, so that a crash never leaves a partial file.
    path = common.cells_path(args.dir, name)
    with open(path + '.tmp', 'wb') as f:
        np.savez(f, **out)
    os.replace(path + '.tmp', path)

    print(f'[{name}] done: {len(out["snr"])} cells, frame {t_frame.sum():.1f} s, dd+copy {t_dd.sum():.1f} s, '
          f'build {t_build_wall:.1f} s, total {time.time()-T_START:.1f} s', flush=True)


if __name__ == '__main__':
    main()
