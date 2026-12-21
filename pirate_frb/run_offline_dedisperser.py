"""
Offline dedispersion of an acquisition directory, followed by a grouper.

Reads a directory of acquired AssembledFrame ".asdf" files (one file per (beam, time chunk) --
as written by 'pirate_frb rpc start_stream'). Beams and their time chunks are enumerated with
pirate_frb.Acquisition. Each beam is processed independently: a fresh single-beam
OfflineDedisperser (nbeams == 1) is built from scratch, and for each of that beam's time chunks
the driver:

  1. uploads the quantized (int4) data to the GPU,
  2. dequantizes it to the config's float dtype (float16 or float32),
  3. tree-dedisperses it on the GPU,
  4. runs a grouper on the chunk's S/N maps (a new grouper per beam, flushed after the beam's
     last chunk; see run_offline_grouper.OfflineGrouperDriver).

The grouper is the config's (its 'grouper:' block), or the one in a yaml file given with -c, or
none (-G). The output is that of 'run offline_grouper': a header, then per beam a line, followed
by the grouper's chunk lines (GpuGrouperBase's print_chunks; with -v, each followed by its
events), then a totals line. On the same data and grouper, the two commands print the same chunk
lines. With -e, every list goes to an event file (pirate_frb.event_file).

With -G (no grouper), each chunk's line is the largest coarse_snr over the chunk's own cells
(every tree, DM and time): 'beam B  chunk C  snr_max X'.

With --snrmap-dir DIR, the driver also writes each beam's SNR maps (the coarse_snr and
argmax_token arrays of every chunk) to one snrmap file, DIR/snrmap_beam<BEAM>_chunk<FIRST>.asdf
(pirate_frb.SnrMapWriter; the format is in notes/snrmap_format.md), and prints the file's name
after the beam's last chunk.

Run via: python -m pirate_frb run offline_dedisperser ACQDIR CONFIG [-c YAML | -G] [-t X] [-e NPZ]
         [-v] [--max-chunks N] [--snrmap-dir DIR] [-g GPU]
"""
import contextlib
import os

from .utils import atomic_print


DEFAULT_ACQDIR = "/mnt/cs00/data/kmsmith/2026-07-05/streams/kmsmith_26_07_05_202822"
DEFAULT_CONFIG = "configs/dedispersion/chord_sb2.yml"


def _beam_files(acq, beam_id, max_chunks):
    """The beam's frame files, in time order, limited to the first 'max_chunks' if given."""
    files = acq.per_beam_filenames[beam_id]
    if max_chunks is not None:
        files = files[:max_chunks]
    return files


def _snrmap_filename(snrmap_dir, beam_id, ichunk_first):
    return os.path.join(snrmap_dir, f"snrmap_beam{beam_id}_chunk{ichunk_first}.asdf")


def _prepare_snrmap_dir(snrmap_dir, acqdir, acq, max_chunks):
    """Checks the --snrmap-dir and creates it if needed, before any GPU work.

    Raises ValueError if 'snrmap_dir' is 'acqdir' or inside it, and FileExistsError if a beam's
    snrmap file, or its unfinished '.tmp', already exists (SnrMapWriter never overwrites one).
    """
    # Acquisition() raises on any entry of an acqdir that is not a frame file, so a snrmap file
    # (or a subdirectory) there would break the next read of the acquisition.
    real_snrmap_dir = os.path.realpath(snrmap_dir)
    real_acqdir = os.path.realpath(acqdir)
    if os.path.commonpath([real_snrmap_dir, real_acqdir]) == real_acqdir:
        raise ValueError(f"run_offline_dedisperser: snrmap_dir {snrmap_dir!r} must not be the acqdir "
                         f"{acqdir!r} or inside it")

    os.makedirs(snrmap_dir, exist_ok=True)

    for beam_id in acq.beam_ids:
        if not _beam_files(acq, beam_id, max_chunks):
            continue
        filename = _snrmap_filename(snrmap_dir, beam_id, acq.per_beam_chunk_indices[beam_id][0])
        for f in (filename, filename + ".tmp"):
            if os.path.lexists(f):
                raise FileExistsError(f"run_offline_dedisperser: {f} exists")


def _process_beam(beam_id, files, config, gc=None, snrmap_dir=None, acqdir=None, verbose=False):
    """Dedisperse all of one beam's chunks, and run the grouper 'gc' on them (or, if None, print
    each chunk's largest S/N). Returns (driver, config_yaml): the beam's OfflineGrouperDriver (None
    if 'gc' is None), and its dedisperser's config (CONFIG with the frames' frequency zones and
    timing, and one beam) as a yaml string (None if there are no files).

    Builds a fresh OfflineDedisperser for this beam (which lazily initializes its
    GpuDedisperser + analytic weights from the first frame's metadata), then processes the frames
    in time order. The grouper is built at the first frame, from the dedisperser's plan and the
    frame's metadata, and flushed after the last frame.

    If 'snrmap_dir' is given, also writes the beam's SNR maps to one snrmap file in that
    directory, and prints its name after the last chunk. The file is all-or-nothing: an
    exception (including KeyboardInterrupt) deletes the unfinished file, then propagates.
    'acqdir' is recorded in the file as its input path.
    """
    import cupy as cp
    from .core import AssembledFrame
    from .OfflineDedisperser import OfflineDedisperser
    from .SnrMapFile import SnrMapWriter
    from .run_offline_grouper import OfflineGrouperDriver

    # FIXME: there is currently no way to reset an OfflineDedisperser, so we
    # construct a new one from scratch for every beam.
    od = OfflineDedisperser(config, cuda_device_id=cp.cuda.runtime.getDevice())
    driver = None

    # The ExitStack holds the snrmap writer, if any: on a normal exit it finishes the file
    # (SnrMapWriter.close()), and on an exception it deletes it (SnrMapWriter.abort()).
    # Everything runs on the current cupy stream, which the finally synchronizes, so that the
    # grouper's GPU work is done before it is dropped.
    writer = None
    try:
        with contextlib.ExitStack() as stack:
            for ichunk, path in enumerate(files):
                frame = AssembledFrame.from_asdf(path)
                assert frame.beam_id == beam_id, (frame.beam_id, beam_id)

                # The first dedisperse() lazily builds the pipeline from the frame's
                # metadata; the outputs are valid only inside the 'with' block, so the grouper
                # (and the snrmap writer) read them there. coarse_snr[t] has shape
                # (beams_per_batch=1, ndm, nt).
                with od.dedisperse(frame) as snrmap:
                    if ichunk == 0:
                        # Created here because they need od.config / od.plan, which the first
                        # dedisperse() call fills in from the frame's metadata.
                        atomic_print(f"beam {beam_id}: chunks {frame.time_chunk_index}..{frame.time_chunk_index + len(files) - 1};"
                                     f" nfreq={od.nfreq}, nt_in={od.nt_in}, ntrees={od.ntrees}, dtype={od.dtype},"
                                     f" time_sample_ms={od.time_sample_ms:.4f}")
                        if snrmap_dir is not None:
                            ichunk_first = frame.time_chunk_index
                            writer = stack.enter_context(SnrMapWriter(
                                _snrmap_filename(snrmap_dir, beam_id, ichunk_first), od.config, len(files),
                                beam_id=beam_id,
                                ichunk_first=ichunk_first,
                                ichunk_producer_start=ichunk_first,   # od is fresh: it starts here
                                seq_per_frb_time_sample=od.seq_per_frb_time_sample,
                                dt_ns_per_seq=od.dt_ns_per_seq,
                                unix_ns_at_seq_0=od.unix_ns_at_seq_0,
                                xengine_metadata_yaml=frame.metadata.to_yaml_string(),
                                input_path=(None if acqdir is None else os.path.abspath(acqdir))))
                        if gc is not None:
                            driver = OfflineGrouperDriver(gc, od.plan, frame.time_chunk_index, frame.metadata,
                                                          ichunk_producer_start=frame.time_chunk_index,
                                                          print_chunks=True, verbose=verbose)

                    if writer is not None:
                        # Copies the GPU arrays to the host before returning (they are valid
                        # only inside this block).
                        writer.write_chunk(snrmap.coarse_snr, snrmap.argmax_token, ichunk=snrmap.ichunk_fpga_based)

                    if driver is not None:
                        # Returns once the grouper has finished reading the S/N maps.
                        driver.process_batch(snrmap)
                    else:
                        snr = max(float(cp.asarray(snrmap.coarse_snr[t]).max()) for t in range(od.ntrees))
                        atomic_print(f"beam {beam_id}  chunk {frame.time_chunk_index}  snr_max {snr:6.2f}")

            if driver is not None:
                driver.flush()
    finally:
        cp.cuda.get_current_stream().synchronize()

    if writer is not None:
        atomic_print(f"beam {beam_id}: wrote {writer.filename} ({writer.nchunks} chunks, "
                     f"{os.path.getsize(writer.filename) / 1e6:.1f} MB)")

    return (driver, (None if (od.config is None) else od.config.to_yaml_string()))


def resolve_grouper(config, config_file=None, snr_threshold=None, no_grouper=False):
    """The grouper to run (a GrouperConfig), and where it comes from (a str, for the header), or
    (None, None) with 'no_grouper'. The grouper is the one in 'config_file' (a yaml file with a
    'grouper:' block), or else the config's. 'snr_threshold' (if not None) replaces its threshold.
    Checks it without a plan (GrouperConfig.validate()). Raises ValueError if there is no grouper,
    or if 'no_grouper' is combined with 'config_file' or 'snr_threshold'."""

    from .GrouperConfig import GrouperConfig

    if no_grouper:
        given = [k for (k, v) in (('config_file', config_file), ('snr_threshold', snr_threshold)) if (v is not None)]
        if given:
            raise ValueError(f"run_offline_dedisperser: no_grouper can't be combined with {', '.join(given)}")
        return (None, None)

    if config_file is not None:
        (gc, source) = (GrouperConfig.from_yaml_file(config_file), config_file)
    elif config.has_grouper():
        (gc, source) = (config.grouper.clone(), 'the config')
    else:
        raise ValueError("run_offline_dedisperser: the dedispersion config has no grouper ('grouper:' block). Name one"
                         " with -c YAML (e.g. configs/grouper/bowtie.yml), or run without one with -G")

    if snr_threshold is not None:
        gc.snr_threshold = float(snr_threshold)
    gc.validate()
    return (gc, source)


def run_offline_dedisperser(acqdir=DEFAULT_ACQDIR, config_filename=DEFAULT_CONFIG, max_chunks=None,
                            snrmap_dir=None, *, config_file=None, snr_threshold=None, no_grouper=False,
                            event_file=None, verbose=False):
    """Offline dedispersion of an acqdir, beam by beam, on the current CUDA device, followed by a
    grouper (see the module docstring).

    Parameters
    ----------
    acqdir : str
        Directory of 'frame_b(BEAM)_t(CHUNK).asdf' files (a 'start_stream' acqdir).
    config_filename : str
        Dedispersion config YAML (loaded with DedispersionConfig.from_yaml).
    max_chunks : int or None
        If given, only process the first 'max_chunks' time chunks of each beam.
    snrmap_dir : str or None
        If given, also write each beam's SNR maps to one snrmap file in this directory,
        'snrmap_beam<BEAM>_chunk<FIRST>.asdf' (notes/snrmap_format.md), holding the chunks
        processed. The directory is created if needed. Before any GPU work, raises ValueError
        if it is 'acqdir' or inside it, and FileExistsError if a beam's file (or its '.tmp')
        exists. Each beam's file is independent: an error in one beam leaves the files of the
        beams before it.
    config_file : str or None
        A yaml file with a 'grouper:' block (e.g. configs/grouper/two_stage.yml), whose grouper
        runs instead of the config's.
    snr_threshold : float or None
        If not None, replaces the grouper's threshold.
    no_grouper : bool
        If True, run no grouper: print each chunk's largest S/N instead. Can't be combined with
        'config_file', 'snr_threshold' or 'event_file'.
    event_file : str or None
        If given, write every grouper list to this event file, after the last beam (see
        run_offline_grouper.write_offline_event_file()). Checked before any GPU work: it must not
        exist, nor be inside 'acqdir'.
    verbose : bool
        If True, print one line per event after each chunk line.

    The grouper and the event file are checked before any GPU work. Raises ValueError if the
    config has no grouper (and none is named, and 'no_grouper' is False).
    """
    from . import Acquisition, DedispersionConfig
    from .run_offline_grouper import check_event_file_path, grouper_description, totals_line, write_offline_event_file

    acq = Acquisition(acqdir)
    config = DedispersionConfig.from_yaml(config_filename)

    if no_grouper and (event_file is not None):
        raise ValueError("run_offline_dedisperser: event_file needs a grouper (it can't be combined with no_grouper)")
    (gc, source) = resolve_grouper(config, config_file, snr_threshold, no_grouper)
    if gc is not None:
        # Every output records the grouper that runs: the dedisperser's config (and so each
        # snrmap file, which a bare 'run offline_grouper' replays with its own grouper), and the
        # event file.
        config.grouper = gc
    if event_file is not None:
        check_event_file_path(event_file, forbidden_dir=acqdir)
    if snrmap_dir is not None:
        _prepare_snrmap_dir(snrmap_dir, acqdir, acq, max_chunks)

    beams = [b for b in acq.beam_ids if _beam_files(acq, b, max_chunks)]
    first = [acq.per_beam_chunk_indices[b][0] for b in beams]
    last = [acq.per_beam_chunk_indices[b][len(_beam_files(acq, b, max_chunks)) - 1] for b in beams]
    chunks = f", chunks {min(first)}..{max(last)}" if beams else ""
    grouper = "no grouper (-G)" if (gc is None) else ("grouper: " + grouper_description(gc, source, snr_threshold is not None))
    atomic_print(f"offline_dedisperser: {len(beams)} beam(s) ({' '.join(map(str, beams))}) in {acqdir}{chunks}; {grouper}")

    drivers = []
    event_config = None
    for beam_id in beams:
        files = _beam_files(acq, beam_id, max_chunks)
        (d, config_yaml) = _process_beam(beam_id, files, config, gc=gc, snrmap_dir=snrmap_dir, acqdir=acqdir,
                                         verbose=verbose)
        if d is not None:
            drivers.append(d)
        # Every beam's dedisperser config (CONFIG with the frames' frequency zones and timing) is
        # the same in practice; the event file records the first.
        if (event_config is None) and (config_yaml is not None):
            event_config = DedispersionConfig.from_yaml_string(config_yaml)

    if gc is None:
        return

    atomic_print(totals_line(drivers))
    if event_file is not None:
        c = event_config if (event_config is not None) else config
        n = write_offline_event_file(event_file, drivers, c.to_yaml_string())
        atomic_print(f"wrote {event_file} ({n} lists)")
