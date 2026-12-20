"""
A grouper process ('pirate_frb run grouper'): receives an FrbServer's S/N maps over CUDA IPC
(FrbGrouper), runs a grouper on them (the bowtie, or the toy), and sends its events to a sifter.
"""

import contextlib

from .utils import atomic_print


def run_grouper(grouper_addr, toy=False, sifter_addr=None, snr_threshold=None, delay=0.0, histogram_stem=None):
    """Run a grouper process at 'grouper_addr' (e.g. '127.0.0.1:7000'), until the producer
    disconnects or Ctrl-C.

    Blocks until the producer (an FrbServer started with 'run server -e') connects, then builds
    the grouper from the handshake (the producer's plan, GPU, initial chunk and X-engine
    metadata), and feeds it the producer's batches (FrbGrouper.run()). The grouper is the
    bowtie (GpuBowtieGrouper), which needs a bowtie grouper in the producer's dedispersion
    config, or with toy=True the toy (ToyGrouper), which prints one line per chunk.

    'sifter_addr' is the sifter's 'ip:port', or None to run without a sifter (the events are
    then discarded).

    The other arguments are toy-only (they raise without toy=True):

    - 'snr_threshold' (float or None): the toy's S/N threshold. If None, the snr_threshold of
      the producer's grouper, or 10 if its config has no grouper.
    - 'delay' (seconds): an artificial per-chunk slowdown (ToyGrouper's 'delay').
    - 'histogram_stem' (str or None): on exit, write histograms of the steady-state coarse_snr
      values to '<histogram_stem>.pkl', and a plot to '<histogram_stem>.pdf' (see
      ToyGrouper.write_histogram()). Must not contain a '.'.
    """

    # Imported here (not at module top) so 'import pirate_frb' stays light.
    from .core import BumpAllocator
    from .GrouperConfig import GrouperConfig
    from .make_grouper import make_grouper
    from .rpc import FrbGrouper, FrbSifterClient

    if not toy:
        given = [name for (name, given) in (('snr_threshold', snr_threshold is not None), ('delay', delay != 0),
                                            ('histogram_stem', histogram_stem is not None)) if given]
        if given:
            raise ValueError(f"run_grouper: {', '.join(given)}: only the toy grouper (toy=True) takes these")

    # Checked before connecting to anything, so that a bad stem fails fast.
    if (histogram_stem is not None) and ('.' in histogram_stem):
        raise ValueError(f"run_grouper: histogram_stem {histogram_stem!r} contains a '.' -- expected a filename"
                         f" stem, not a full filename (the '.pkl' suffix is appended automatically)")

    # The sifter client (if any) is used as a context manager, so that it is closed on every exit
    # path, after FrbGrouper. With no sifter, nullcontext() yields None.
    sifter_cm = FrbSifterClient(sifter_addr) if (sifter_addr is not None) else contextlib.nullcontext()

    try:
        # FrbGrouper.__enter__ blocks until the producer connects, then pins this thread to the
        # GPU's vcpus and selects the CUDA device (printing a message); __exit__ unpins the
        # thread and closes the FrbGrouper.
        #
        # restore_cuda_device=False: this process is a dedicated grouper (it owns its GPU), so
        # there is nothing meaningful to restore the CUDA device to on exit. Restoring would
        # re-select the previously-current GPU, which allocates a CUDA context on it and OOMs
        # when a co-located FrbServer owns that GPU (see the FrbGrouper docstring).
        with sifter_cm as sifter, FrbGrouper(grouper_addr, restore_cuda_device=False) as fg:
            config = fg.dedispersion_config
            args = (fg.dedispersion_plan, fg.cuda_device_id, fg.initial_chunk, fg.xengine_metadata, sifter)

            if toy:
                if snr_threshold is not None:
                    (threshold, source) = (float(snr_threshold), 'from the flag')
                elif config.has_grouper():
                    (threshold, source) = (float(config.grouper.snr_threshold), "from the producer's config")
                else:
                    (threshold, source) = (10.0, 'default')
                gc = GrouperConfig('toy', threshold)
                options = dict(print_chunks=True, delay=delay, histogram=(histogram_stem is not None))
                desc = f'toy grouper, snr_threshold {threshold} ({source})'
            else:
                if config.grouper.type != 'bowtie':
                    raise RuntimeError(f"{grouper_addr}: the producer's dedispersion config has no bowtie grouper,"
                                       f" which the bowtie grouper needs. Use --toy for the toy grouper.")
                (gc, options) = (config.grouper, {})
                gp = config.grouper.params
                desc = (f"bowtie grouper, snr_threshold {config.grouper.snr_threshold}, dm_reach {gp['dm_reach']},"
                        f" waist_bins {gp['waist_bins']}, max_events {gp['max_events_per_beam']}")

            grouper = make_grouper(gc, *args, **options)
            grouper.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost', -1))

            if sifter is not None:
                # Sent once, before any events.
                sifter.send_configuration(fg.xengine_metadata, fg.nt_in,
                                          pirate_yaml=fg.dedispersion_config_yaml_string,
                                          dedispersion_plan_yaml=fg.dedispersion_plan_yaml_string,
                                          grouper_yaml=grouper.grouper_config.to_yaml_string(),
                                          search_ip_addr=fg.search_ip_addr)
                atomic_print(f'{grouper_addr}: connected to sifter at {sifter.sifter_ip_addr}, sent ConfigMessage')

            atomic_print(f'{grouper_addr}: running the {desc}')

            try:
                n = fg.run(grouper)
                atomic_print(f'{grouper_addr}: producer disconnected after {n} batches; exiting')
            except KeyboardInterrupt:
                atomic_print(f'{grouper_addr}: interrupted; shutting down')
            finally:
                if histogram_stem is not None:
                    grouper.write_histogram(histogram_stem)
                # Drop the grouper before the sifter client is closed (when the 'with' exits):
                # the bowtie's event thread may still be handing it lists.
                grouper = None

    except KeyboardInterrupt:
        # Ctrl-C before the producer connected (in FrbGrouper.__enter__).
        atomic_print(f'{grouper_addr}: interrupted; shutting down')
