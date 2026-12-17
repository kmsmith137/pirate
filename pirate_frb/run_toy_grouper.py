"""
Toy FrbGrouper consumer(s): per-chunk peak SNR + argmax, optionally reported to a sifter.

Note that a streamlined version of _run_toy_grouper() is cut-and-pasted into the sphinx
docs (in notes/grouper_interface.md), so changes made here should be reflected there.
Deliberate exception: the mirror captures "essentials" only, so optional bells and
whistles (e.g. the --histogram feature) are NOT mirrored, and changes to them don't
need to be reflected in the sphinx docs.
"""

import contextlib
import itertools
import time

import numpy as np

from .utils import atomic_print


def _run_toy_grouper(grouper, sifter=None, delay=0.0, snr_threshold=10.0, histogram=None):
    """
    Main grouper loop (factored out of run_toy_grouper to reduce nesting).

    The toy grouper does a minimal thresholding: for each time chunk it emits one
    event per beam whose peak SNR (over the tree/dm/time it searched) exceeds
    snr_threshold -- so a chunk produces between 0 and nbeams events. Even when a
    chunk has no beam above threshold, the FrbEventsMessage is still sent (it carries
    each beam's coarse_snr_max, in the proto field coarsegrain_snr). coarse_snr_max is
    unaffected by the threshold: it is always the per-beam max SNR over the whole chunk.

    If 'delay' > 0, sleep that many seconds at the end of each chunk -- an
    artificial slowdown for testing how the producer behaves when the consumer
    lags.

    If 'histogram' is a pirate_frb.utils.GpuGrouperHistogram (not None), the coarse_snr
    values are accumulated into it (the caller writes it out on termination).
    Only "steady-state" values are included: warmup elements -- whose dedispersion
    sums extend past the start of the acquisition -- are masked out via
    grouper.steady_state_mask().
    """
    import cupy as cp

    nbeams_tot = grouper.total_beams
    nbatches = grouper.nbatches
    beams_per_batch = nbeams_tot // nbatches
    fpga_per_chunk = grouper.nt_in * grouper.xengine_metadata.seq_per_frb_time_sample

    if sifter is not None:
        # Send the ConfigMessage to the sifter (this is only done once).
        sifter.send_configuration(
            grouper.xengine_metadata,
            grouper.nt_in,
            pirate_yaml = grouper.dedispersion_config_yaml_string,
            dedispersion_plan_yaml = grouper.dedispersion_plan_yaml_string,
            grouper_yaml = {'toy_grouper': True},  # placeholder for future expansion
            search_ip_addr = grouper.search_ip_addr)

        atomic_print(f'{grouper.grouper_ip_addr}: connected to sifter at {sifter.sifter_ip_addr}, '
                     f'sent ConfigMessage')

    # The grouper receives SNR maps as an outer loop over time chunks, followed by an
    # inner loop over beam batches. For each dedispersion tree, an SNR map holds a coarse
    # SNR array and an argmax token array, both of shape (beams_per_batch, ndm_out, nt_out).

    for ichunk in itertools.count():  # outer loop over time chunks
        # Per-beam accumulators over (tree, dm, time): the peak SNR, its argmax, and the
        # winning argmax token. All GPU-resident, updated entirely on the GPU below.
        per_beam_max   = cp.full((nbeams_tot,), -cp.inf, dtype=cp.float32)  # peak snr
        per_beam_tree  = cp.full((nbeams_tot,), -1, dtype=cp.int64)         # argmax(tree index)
        per_beam_idm   = cp.full((nbeams_tot,), -1, dtype=cp.int64)         # argmax(dm index)
        per_beam_itime = cp.full((nbeams_tot,), -1, dtype=cp.int64)         # argmax(time index)
        per_beam_argmax_token = cp.zeros((nbeams_tot,), dtype=cp.uint32)    # argmax token at the argmax

        for ibatch in range(nbatches):          # inner loop over beam batches
            beam0 = ibatch * beams_per_batch    # global index of this batch's first beam

            # Inside the inner context manager, you can use the 'snrmap' object
            # (of type FrbSnrMap) to get the (coarse_snr, argmax_token) arrays.
            #
            # WARNING: these arrays are only valid inside the context manager!
            # (They are "raw" pointers to GPU memory, which will be reused
            # when the context manager exits, even if you keep references.)

            with grouper.get_output(ichunk, ibatch) as snrmap:
                # Loop over dedispersion trees.
                # 'tree_coarse_snr' has shape (beams_per_batch, ndm_out, nt_out).
                for itree, tree_coarse_snr in enumerate(snrmap.coarse_snr):
                    # Per-beam max SNR + its (dm, time) argmax for this batch's beams.
                    # Done entirely on GPU; no gpu<->host copies in sight!
                    bpb, ndm, nt = tree_coarse_snr.shape
                    flat = tree_coarse_snr.reshape(bpb, ndm * nt)
                    beam_max = flat.max(axis=1)
                    beam_arg = flat.argmax(axis=1)
                    beam_idm, beam_itime = beam_arg // nt, beam_arg % nt

                    # Winning argmax token, gathered at the same argmax position.
                    # (Must happen here, inside the context manager, while argmax_token
                    # is valid -- create_events() decodes the tokens later.)
                    flat_argmax_token = snrmap.argmax_token[itree].reshape(bpb, ndm * nt)
                    beam_argmax_token = flat_argmax_token[cp.arange(bpb), beam_arg]

                    if histogram is not None:
                        # SNR histograms, steady-state values only: warmup elements are
                        # partial sums (artificially low), and would contaminate them.
                        # 'itree' feeds the per-(beam, chunk) max histogram (itree=0
                        # starts a new group -- i.e. this batch's beams, this chunk).
                        # That max is accumulated only for chunks that are ENTIRELY
                        # steady-state (ichunk >= full_steady_ichunk); such chunks need
                        # no mask (all True), so pass mask=None.
                        full_steady = ichunk >= grouper.full_steady_ichunk
                        mask = None if full_steady else grouper.steady_state_mask(itree, ichunk)
                        histogram.add_tree(tree_coarse_snr, itree, full_steady, mask=mask)

                    sl = slice(beam0, beam0 + bpb)
                    upd = beam_max > per_beam_max[sl]
                    per_beam_max[sl]   = cp.where(upd, beam_max,   per_beam_max[sl])
                    per_beam_tree[sl]  = cp.where(upd, itree,      per_beam_tree[sl])
                    per_beam_idm[sl]   = cp.where(upd, beam_idm,   per_beam_idm[sl])
                    per_beam_itime[sl] = cp.where(upd, beam_itime, per_beam_itime[sl])
                    per_beam_argmax_token[sl] = cp.where(upd, beam_argmax_token, per_beam_argmax_token[sl])

        # Now we have one event per beam whose peak SNR exceeds threshold (0 <= nevents <= nbeams).
        # Events are identified by (snr, itree, ibeam, idm, itime, argmax token) on the GPU. We copy
        # this data from the GPU to the CPU, and convert to "physical" quantities (DM, fpga_timestamp,
        # width, frequency subband) by decoding the argmax tokens. The math is explained in
        # notes/dedispersion.tex, and is implemented in a helper method
        # grouper.create_events(), which returns an FrbEventList.

        ibeam = cp.nonzero(per_beam_max > snr_threshold)[0]   # global indices of above-threshold beams
        events = grouper.create_events(ichunk, per_beam_tree[ibeam], ibeam,
                                       per_beam_idm[ibeam], per_beam_itime[ibeam],
                                       per_beam_max[ibeam], per_beam_argmax_token[ibeam])

        # The chunk's FPGA window. (ichunk is zero-based, and initial_chunk is the absolute
        # index of the producer's first chunk.)
        fpga_start = (ichunk + grouper.initial_chunk) * fpga_per_chunk
        fpga_end = fpga_start + fpga_per_chunk

        coarse_snr_max = float(per_beam_max.max())
        atomic_print(f'toy_grouper: beamset={grouper.xengine_metadata.beamset}, ichunk={ichunk}, '
                     f'fpga=[{fpga_start}:{fpga_end}], '
                     f'coarse_snr_max={coarse_snr_max:.4g}, nevents={len(events)}')

        if sifter is not None:
            # Hand off the chunk's events for all beams at once (even if nevents==0), with
            # the absolute chunk index. The client sends the FrbEventsMessage from a worker
            # thread, so this call doesn't block.
            beam_coarse_snr_max = cp.asnumpy(per_beam_max).astype(np.float64)
            events.set_coverage(ichunk + grouper.initial_chunk, 0, nbeams_tot, beam_coarse_snr_max)
            sifter.send_events(events)

        if delay > 0:
            time.sleep(delay)


def run_toy_grouper(grouper_addr, sifter_addr=None, delay=0.0, snr_threshold=10.0, histogram_stem=None):
    """Run a toy FrbGrouper consumer at 'grouper_addr' (e.g. '127.0.0.1:7000').

    Acts as the downstream consumer of an FrbServer producer over CUDA IPC.
    Blocks (in FrbGrouper.open(), via __enter__) until the producer connects, then
    per chunk emits one event per beam whose peak SNR exceeds 'snr_threshold' (and
    reports the per-beam max); if 'sifter_addr' is given, also reports to that
    FrbSifter. Runs until the producer disconnects or Ctrl-C.

    'sifter_addr' is an 'ip:port' string, or None to run without a sifter.
    'delay' (seconds) inserts an artificial per-chunk slowdown into the loop.
    'snr_threshold' (default 10) is the per-beam event threshold; see
    _run_toy_grouper.
    'histogram_stem' is a filename stem (or None): on termination, pickle histograms
    of the steady-state coarse_snr values (all values, plus one-sample-per-(beam,
    chunk) maxes; warmup values are masked out -- see
    pirate_frb.utils.GpuGrouperHistogram) to '<histogram_stem>.pkl', then analyze them
    and write a plot to '<histogram_stem>.pdf'. Must not contain
    a '.' (guards against passing a full filename). (The CLI gives each grouper
    subprocess a distinct stem, so multi-grouper filenames don't collide.)
    """
    # Imported here (not at module top) so 'import pirate_frb' stays light.
    from .rpc import FrbGrouper, FrbSifterClient
    from .utils import GpuGrouperHistogram

    # Construct the histogram up front (before connecting to anything). The stem
    # must not contain a '.' (guards against passing a full filename; the '.pkl'
    # suffix is appended in the finally below, and the CLI prepends a per-grouper
    # index for multiple groupers) -- validate it here so a bad stem fails fast.
    # GpuGrouperHistogram allocates its GPU arrays lazily (first add_tree), so
    # constructing it outside the grouper's device context is fine.
    histogram = None
    if histogram_stem is not None:
        if '.' in histogram_stem:
            raise ValueError(f"run_toy_grouper: histogram_stem {histogram_stem!r} contains a "
                             f"'.' -- expected a filename stem, not a full filename (the "
                             f"'.pkl' suffix is appended automatically)")
        histogram = GpuGrouperHistogram()

    # Construct the sifter client (opens a gRPC channel; the RPCs themselves are
    # issued in _run_toy_grouper, which has the grouper metadata). It's used as a
    # context manager so it's closed on every exit path; with no sifter,
    # nullcontext() yields None (which _run_toy_grouper accepts).
    sifter_cm = FrbSifterClient(sifter_addr) if (sifter_addr is not None) else contextlib.nullcontext()

    # FrbGrouper.__enter__ blocks until the producer connects, then pins this thread
    # to the GPU's vcpus and selects the CUDA device (printing a message); __exit__
    # unpins the thread and closes the grouper. The sifter (if any) is closed when its
    # 'with' exits (after the grouper's).
    #
    # restore_cuda_device=False: this process is a dedicated grouper (it owns its GPU),
    # so there is nothing meaningful to restore the CUDA device to on exit. Restoring
    # would re-select the previously-current GPU, which allocates a CUDA context on it
    # and OOMs when a co-located FrbServer owns that GPU (see FrbGrouper docstring).
    with sifter_cm as sifter, FrbGrouper(grouper_addr, restore_cuda_device=False) as grouper:
        try:
            _run_toy_grouper(grouper, sifter, delay, snr_threshold, histogram)
        except KeyboardInterrupt:
            atomic_print(f'{grouper_addr}: interrupted; shutting down')
        except RuntimeError as e:
            # Most likely the producer disconnected (the grouper stops and
            # _acquire_output rethrows). Report cleanly; re-raise anything that is
            # not a stop (e.g. a genuine usage/assert bug).
            if grouper.is_stopped:
                atomic_print(f'{grouper_addr}: producer disconnected ({e}); exiting')
            else:
                raise
        finally:
            if histogram is not None:
                # finalize() returns the host-side GrouperHistogram. Write the pickle
                # FIRST, so the raw histograms are preserved even if the fit or the
                # plotter below raises; then analyze + plot.
                h = histogram.finalize()
                h.write(histogram_stem + '.pkl')
                h.analyze()
                h.plot(histogram_stem + '.pdf')
        # FrbGrouper.__exit__ restores affinity/device + closes on every path.
