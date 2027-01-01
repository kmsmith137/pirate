"""Shared helpers for the grouper tests.

They cover argmax tokens, timing and X-engine metadata, the event lists that the bowtie grouper must
return, grouper-only yaml files, and the chunk and event lines that a grouper prints. (Generic test helpers are in utils.py.)"""

import datetime
import random

import numpy as np

from ..pirate_pybind11 import FrbEventList, XEngineMetadata


####################################################################################################
#
# Argmax tokens


def encode_token(*, dcore, t=0, p=0, m=0, mu=0):
    """An argmax token (see the token format in include/pirate/PeakFindingKernel.hpp):

        t | (p << 8) | (c << 13) | (m << 16) | (mu << 24),

    where c = log2(dcore) + 1 is the Dcore field. 'dcore' is the Dcore of the kernel that the
    token is meant for: a power of two, at most 64. (A token with c = 0, i.e. 0 here, marks a cell
    that no peak-finder wrote.) With int arguments, returns an int; if any argument is a numpy
    array, returns a uint32 array."""

    if all(np.isscalar(x) for x in (dcore, t, p, m, mu)):
        dcore = int(dcore)
        assert (0 < dcore <= 64) and (dcore & (dcore - 1)) == 0, dcore
        return int(t) | (int(p) << 8) | (dcore.bit_length() << 13) | (int(m) << 16) | (int(mu) << 24)

    dcore = np.asarray(dcore, dtype=np.int64)
    c = np.log2(np.maximum(dcore, 1)).round().astype(np.int64) + 1
    assert np.all((dcore > 0) & (dcore <= 64) & ((1 << (c - 1)) == dcore)), dcore
    (t, p, m, mu) = (np.asarray(x, dtype=np.int64) for x in (t, p, m, mu))
    return (t | (p << 8) | (c << 13) | (m << 16) | (mu << 24)).astype(np.uint32)


def draw_dcores(plan):
    """Per-tree peak-finder core factors: a random power of two dividing each tree's Dout.

    Drawn with python's 'random', rather than taken from the cdd2 registry, which pins Dcore =
    min(Dout, 8) and so differs from Dout only at dd_rank >= 7. Dcore is a property of the
    peak-finding kernel, and a ReferencePeakFindingKernel accepts any legal value, so drawing it
    exercises the token time-quantization rule dt = min(Dcore, 2^level) at every Dcore a kernel
    could have."""

    return [2 ** random.randrange(int(tree.time_downsampling).bit_length()) for tree in plan.trees]


def random_valid_tokens(rng, plan, itree, shape, dcore=None):
    """Random valid argmax tokens for tree 'itree', as a uint32 numpy array of the given shape.

    The tokens are drawn with the numpy Generator 'rng'. Each token's fields are within the bounds
    that DedispersionPlan.decode_argmax() checks. Its Dcore is 'dcore' (a power of two dividing the
    tree's output downsampling, e.g. from draw_dcores()), or if None, drawn for each token."""

    t = plan.trees[itree]
    fs = t.frequency_subbands
    dout = t.nt_ds // t.nt_out
    K = int(t.dm_downsampling).bit_length() - 1 - fs.pf_rank     # dm_downsampling = 2^(pf_rank + K)

    if dcore is None:
        dcore = 2 ** rng.integers(0, min(dout, 64).bit_length(), size=shape)
    dcore = np.broadcast_to(np.asarray(dcore, dtype=np.int64), shape)

    p = rng.integers(0, t.nprofiles, size=shape)
    lpf = np.where(p > 0, (p - 1) // 3, 0)
    dt = np.minimum(dcore, 2 ** lpf)
    tt = rng.integers(0, dout // dt) * dt
    m = rng.integers(0, fs.M, size=shape)
    mu = rng.integers(0, 1 << K, size=shape)
    return encode_token(dcore=dcore, t=tt, p=p, m=m, mu=mu)


def random_token_arrays(rng, plan, n):
    """Random argmax tokens for every tree, as a dedisperser makes them.

    Returns one uint32 array per tree, of shape (n, ndm_out, nt_out). The tokens are valid
    (random_valid_tokens()), with one Dcore per tree (draw_dcores())."""

    dcores = draw_dcores(plan)
    return [random_valid_tokens(rng, plan, itree, (n, t.ndm_out, t.nt_out), dcore=dcores[itree])
            for (itree, t) in enumerate(plan.trees)]


####################################################################################################
#
# Timing and X-engine metadata


def random_timing(rng, config=None):
    """Random timing, as in XEngineMetadata and snrmap files, drawn with the numpy Generator 'rng'.

    Returns a dict with seq_per_frb_time_sample (1-512), dt_ns_per_seq (1000-10000) and
    unix_ns_at_seq_0 (>= 1). If 'config' (a DedispersionConfig) is given, its time_sample_ms is set
    to match, as pirate's producers do, and every grouper requires."""

    timing = {'seq_per_frb_time_sample': int(rng.integers(1, 513)),
              'dt_ns_per_seq': int(rng.integers(1000, 10001)),
              'unix_ns_at_seq_0': int(rng.integers(1, 2 * 10**18))}
    if config is not None:
        config.time_sample_ms = timing['dt_ns_per_seq'] * timing['seq_per_frb_time_sample'] / 1.0e6
    return timing


def make_xmd(config, beam_ids, timing=None):
    """X-engine metadata with the config's frequency zones and the given beam ids.

    Made with XEngineMetadata.make_fiducial(). If 'timing' (a dict, see random_timing()) is not
    None, the metadata has that timing."""

    xmd = XEngineMetadata.make_fiducial(list(config.zone_nfreq), list(config.zone_nfreq_coarse), list(config.zone_freq_edges),
                                        [int(b) for b in beam_ids], 1.0)
    for (k, v) in (timing or {}).items():
        # XEngineMetadata needs unix_ns_at_seq_0 > 0 (a snrmap file's timing may have 0).
        setattr(xmd, k, max(int(v), 1) if (k == 'unix_ns_at_seq_0') else int(v))
    return xmd


####################################################################################################
#
# Event lists


def expected_event_lists(plan, xmd, initial_chunk, events, coarse_snr_max):
    """The event lists that GpuBowtieGrouper must return for a whole stream, according to the numpy reference.

    'events' and 'coarse_snr_max' are the outputs of ReferenceBowtieGrouper.process_stream(), for
    all beams of the plan. The metadata 'xmd' and 'initial_chunk' are those of the GpuBowtieGrouper.

    Returns (lists, ndropped). There is one FrbEventList for each call to process_batch(), including
    those made by flush(), in call order. As on the GPU, a call only has the first
    max_events_per_beam events of each beam, and 'ndropped' is the total number of other events."""

    K = plan.config.grouper.params['max_events_per_beam']
    bpb = plan.beams_per_batch
    (lists, ndropped) = ([], 0)

    for ichunk in range(coarse_snr_max.shape[0]):
        for b0 in range(0, plan.beams_per_gpu, bpb):
            per_beam = [events[(events['ichunk'] == ichunk) & (events['ibeam'] == b)] for b in range(b0, b0 + bpb)]
            ndropped += sum(max(len(e) - K, 0) for e in per_beam)
            e = np.concatenate([e[:K] for e in per_beam])
            ev = FrbEventList.from_dedisperser_output(plan, xmd, initial_chunk, e['itree'].copy(), e['ibeam'].copy(), e['idm'].copy(),
                                                      e['it'].copy(), e['argmax_token'].copy(), e['snr'].astype(np.float64))
            ev.set_coverage(initial_chunk + ichunk, b0, b0 + bpb, coarse_snr_max[ichunk, b0:(b0+bpb)].astype(np.float64))
            lists.append(ev)

    return (lists, ndropped)


####################################################################################################
#
# Grouper-only yaml files, and chunk lines


def grouper_file_text(gc):
    """The text of a grouper-only yaml file (see GrouperConfig.hpp) holding GrouperConfig 'gc'."""
    return 'grouper:\n' + ''.join(f'    {line}\n' for line in gc.to_yaml_string().splitlines())


def expected_event_lines(lists, xmd, show_beam):
    """The event lines that a grouper prints with print_events after a chunk's line.

    A list of strings, rebuilt in python from the chunk's lists. See "Chunk lines" in
    include/pirate/GpuGrouperBase.hpp. 'show_beam' is as in expected_chunk_line()."""

    ret = []
    for ev in lists:
        for i in range(ev.size):
            ns = xmd.unix_ns_at_seq_0 + int(ev.fpga_timestamps[i]) * xmd.dt_ns_per_seq
            (s, ns) = divmod(ns, 10**9)
            t = datetime.datetime.fromtimestamp(s, tz=datetime.timezone.utc)
            utc = t.strftime('%Y-%m-%dT%H:%M:%S') + f'.{ns // 10**6:03d}'
            line = (f'    snr {ev.snrs[i]:5.2f}  dm {ev.dms[i]:.2f}  width {ev.widths_ms[i]:.2f} ms  tree {ev.tree_indices[i]}'
                    f'  band {ev.subband_freqs_lo_MHz[i]:.1f}-{ev.subband_freqs_hi_MHz[i]:.1f} MHz'
                    f'  fpga {ev.fpga_timestamps[i]}  utc {utc}')
            ret.append(line + (f'  beam {ev.beam_ids[i]}' if show_beam else ''))
    return ret


def expected_chunk_line(label, ichunk, lists, show_beam, flush):
    """The chunk line that a grouper prints with print_chunks, rebuilt in python.

    See "Chunk lines" in include/pirate/GpuGrouperBase.hpp. The line is rebuilt from the chunk's
    lists (in hand-off order). 'label' is e.g. 'beam 100' or 'beamset 0'; 'show_beam' adds the
    strongest event's beam id (a grouper with several beams); 'flush' marks a chunk that flush()
    processed."""

    csm = [float(x) for ev in lists for x in ev.coarse_snr_max]
    line = f'{label}  chunk {ichunk}  coarse_snr_max ' + (f'{max(csm):6.2f}' if csm else '  none')
    line += f'  events {sum(ev.size for ev in lists)}'

    best = None     # (list, index): the largest S/N, the first one if tied
    for ev in lists:
        for i in range(ev.size):
            if (best is None) or (ev.snrs[i] > best[0].snrs[best[1]]):
                best = (ev, i)

    if best is not None:
        (ev, i) = best
        line += (f'  best: snr {ev.snrs[i]:.2f}  dm {ev.dms[i]:.1f}  width {ev.widths_ms[i]:.2f} ms'
                 f'  band {ev.subband_freqs_lo_MHz[i]:.1f}-{ev.subband_freqs_hi_MHz[i]:.1f} MHz')
        if show_beam:
            line += f'  beam {ev.beam_ids[i]}'

    return line + ('  (flush)' if flush else '')
