"""
A grouper process ('pirate_frb run grouper'), fed by an FrbServer.

Receives the FrbServer's S/N maps over CUDA IPC (FrbGrouperServer), runs a grouper on them (any grouper
type, by default the FrbServer's), and sends its events to a sifter.
"""

import contextlib

from .utils import atomic_print


def check_toy_only_options(grouper_config, delay=0.0, histogram_stem=None):
    """Raises ValueError if a toy-only option is given for a grouper that isn't the toy.

    The toy-only options are 'delay' (given if nonzero) and 'histogram_stem' (if not None)."""

    given = [name for (name, given) in (('delay', delay != 0), ('histogram_stem', histogram_stem is not None)) if given]
    if given and (grouper_config.type != 'toy'):
        raise ValueError(f"run_grouper: {', '.join(given)}: only the toy grouper takes these (the grouper is"
                         f" {grouper_config.type!r})")


def select_file_grouper(grouper_file, snr_threshold=None, delay=0.0, histogram_stem=None):
    """The grouper of a -c file (any yaml file with a 'grouper:' block), checked.

    'snr_threshold' (if not None) replaces its threshold. The grouper is checked as run_grouper()
    checks it, before connecting to anything. Raises ValueError (or RuntimeError, if the file has no
    'grouper:' block)."""

    from .GrouperConfig import GrouperConfig
    from .make_grouper import select_grouper

    gc = select_grouper(GrouperConfig.from_yaml_file(grouper_file), grouper_file, None, snr_threshold, who='run_grouper')
    check_toy_only_options(gc, delay, histogram_stem)
    return gc


def run_grouper(grouper_addr, grouper_file=None, sifter_addr=None, snr_threshold=None, delay=0.0, histogram_stem=None):
    """Run a grouper process, until the producer disconnects or Ctrl-C.

    'grouper_addr' is the address it listens on (e.g. '127.0.0.1:7000').

    Blocks until the producer (an FrbServer started with 'run server -x') connects, then builds
    the grouper from the handshake (the producer's plan, GPU, initial chunk and X-engine
    metadata) with make_grouper(), and feeds it the producer's batches (FrbGrouperServer.run()).

    The grouper is the producer's: the 'grouper:' block of the dedispersion config that
    'run server -x' was started with (an error if there is none). Any grouper type runs.
    'grouper_file' (any yaml file with a 'grouper:' block, e.g. configs/grouper/toy.yml)
    overrides it. A 'grouper_file' is read and checked before connecting; without one, the
    producer's grouper is checked after the handshake.

    'sifter_addr' is the sifter's 'ip:port', or None to run without a sifter (the events are
    then discarded).

    - 'snr_threshold' (float or None): replaces the grouper's S/N threshold, for any grouper.

    The other arguments are toy-only (they raise for another grouper):

    - 'delay' (seconds): an artificial per-chunk slowdown (ToyGrouper's 'delay').
    - 'histogram_stem' (str or None): on exit, write histograms of the steady-state coarse_snr
      values to '<histogram_stem>.pkl', and a plot to '<histogram_stem>.pdf' (see
      ToyGrouper.write_histogram()). Must not contain a '.'.

    Every grouper prints its chunk lines (GpuGrouperBase's ``print_chunks``).
    """

    # Imported here (not at module top) so 'import pirate_frb' stays light.
    from .core import BumpAllocator
    from .make_grouper import grouper_description, make_grouper, select_grouper
    from .rpc import FrbGrouperServer, FrbSifterClient

    # Checked before connecting to anything, so that a bad stem or config fails fast.
    if (histogram_stem is not None) and ('.' in histogram_stem):
        raise ValueError(f"run_grouper: histogram_stem {histogram_stem!r} contains a '.' -- expected a filename"
                         f" stem, not a full filename (the '.pkl' suffix is appended automatically)")

    # A -c file is read and checked now; without one, the producer's grouper is checked after
    # the handshake.
    override = None if (grouper_file is None) else select_file_grouper(grouper_file, snr_threshold, delay, histogram_stem)

    # The sifter client (if any) is used as a context manager, so that it is closed on every exit
    # path, after FrbGrouperServer. With no sifter, nullcontext() yields None.
    sifter_cm = FrbSifterClient(sifter_addr) if (sifter_addr is not None) else contextlib.nullcontext()

    try:
        # FrbGrouperServer.__enter__ blocks until the producer connects, then pins this thread to the
        # GPU's vcpus and selects the CUDA device (printing a message); __exit__ unpins the
        # thread and closes the FrbGrouperServer.
        #
        # restore_cuda_device=False: this process is a dedicated grouper (it owns its GPU), so
        # there is nothing meaningful to restore the CUDA device to on exit. Restoring would
        # re-select the previously-current GPU, which allocates a CUDA context on it and OOMs
        # when a co-located FrbServer owns that GPU (see the FrbGrouperServer docstring).
        with sifter_cm as sifter, FrbGrouperServer(grouper_addr, restore_cuda_device=False) as fg:
            gc = select_grouper(fg.dedispersion_config.grouper, "the producer's dedispersion config", override,
                                snr_threshold, who=grouper_addr)
            check_toy_only_options(gc, delay, histogram_stem)
            source = "the producer's config" if (override is None) else grouper_file

            desc = grouper_description(gc, source, snr_threshold is not None)
            options = dict(delay=delay, histogram=(histogram_stem is not None)) if (gc.type == 'toy') else {}
            args = (fg.dedispersion_plan, fg.cuda_device_id, fg.initial_chunk, fg.xengine_metadata, sifter)

            grouper = make_grouper(gc, *args, **options)
            grouper.print_chunks = True    # one line per chunk, whatever the grouper type
            grouper.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost', -1))

            if sifter is not None:
                # Sent once, before any events. The dedispersion config is the producer's, with the
                # grouper that runs here (as in-process and offline, where the config that is
                # sent or saved always names the grouper that ran).
                config = fg.dedispersion_config.clone()
                config.grouper = gc
                sifter.send_configuration(fg.xengine_metadata, fg.nt_in,
                                          pirate_yaml=config.to_yaml_string(),
                                          dedispersion_plan_yaml=fg.dedispersion_plan_yaml_string,
                                          grouper_yaml=grouper.grouper_config.to_yaml_string(),
                                          search_ip_addr=fg.search_ip_addr)
                atomic_print(f'{grouper_addr}: connected to sifter at {sifter.sifter_ip_addr}, sent ConfigMessage')

            atomic_print(f'{grouper_addr}: running the grouper: {desc}')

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
        # Ctrl-C before the producer connected (in FrbGrouperServer.__enter__).
        atomic_print(f'{grouper_addr}: interrupted; shutting down')
