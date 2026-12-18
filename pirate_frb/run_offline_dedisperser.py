"""
Toy offline dedispersion driver + rudimentary peak-finding over an acquisition directory.

Reads a directory of acquired AssembledFrame ".asdf" files (one file per
(beam, time chunk) -- as written by 'pirate_frb rpc start_stream'). Beams and their
time chunks are enumerated with pirate_frb.Acquisition. Each beam is
processed independently: a fresh single-beam OfflineDedisperser (nbeams == 1) is
built from scratch, and for each of that beam's time chunks the driver:

  1. uploads the quantized (int4) data to the GPU,
  2. dequantizes it to the config's float dtype (float16 or float32),
  3. tree-dedisperses it on the GPU,
  4. does rudimentary peak finding (per-chunk max SNR over the DM-vs-time plane of
     every dedispersion tree),

and prints the peak SNR of each chunk (one beam+chunk pair per line).

With --snrmap-dir DIR, the driver also writes each beam's SNR maps (the coarse_snr and
argmax_token arrays of every chunk) to one snrmap file, DIR/snrmap_beam<BEAM>_chunk<FIRST>.asdf
(pirate_frb.SnrMapWriter; the format is in notes/snrmap_format.md), and prints the file's name
after the beam's last chunk.

Run via: python -m pirate_frb run offline_dedisperser ACQDIR CONFIG [--max-chunks N] [--snrmap-dir DIR]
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


def _process_beam(beam_id, files, config, snrmap_dir=None, acqdir=None):
    """Dedisperse all of one beam's chunks and print each chunk's peak SNR.

    Builds a fresh OfflineDedisperser for this beam (which lazily initializes its
    GpuDedisperser + analytic weights from the first frame's metadata), then
    processes the frames in time order (one line per beam+chunk). Rudimentary peak
    finding: the printed SNR is the max coarse_snr over the DM-vs-time plane of every
    tree, done on the GPU.

    If 'snrmap_dir' is given, also writes the beam's SNR maps to one snrmap file in that
    directory, and prints its name after the last chunk. The file is all-or-nothing: an
    exception (including KeyboardInterrupt) deletes the unfinished file, then propagates.
    'acqdir' is recorded in the file as its input path.
    """
    import cupy as cp
    from .core import AssembledFrame
    from .OfflineDedisperser import OfflineDedisperser
    from .SnrMapFile import SnrMapWriter

    # FIXME: there is currently no way to reset an OfflineDedisperser, so we
    # construct a new one from scratch for every beam.
    od = OfflineDedisperser(config)
    atomic_print(f"\nBeam {beam_id}: {len(files)} chunks")

    # The ExitStack holds the snrmap writer, if any: on a normal exit it finishes the file
    # (SnrMapWriter.close()), and on an exception it deletes it (SnrMapWriter.abort()).
    writer = None
    with contextlib.ExitStack() as stack:
        for ichunk, path in enumerate(files):
            frame = AssembledFrame.from_asdf(path)
            assert frame.beam_id == beam_id, (frame.beam_id, beam_id)

            # The first dedisperse() lazily builds the pipeline from the frame's
            # metadata; the outputs are valid only inside the 'with' block, so the peak
            # is host-copied there. coarse_snr[t] has shape (beams_per_batch=1, ndm, nt).
            with od.dedisperse(frame) as snrmap:
                snr = max(float(cp.asarray(snrmap.coarse_snr[t]).max()) for t in range(od.ntrees))

                if snrmap_dir is not None:
                    if ichunk == 0:
                        # Created here because it needs od.config, which the first
                        # dedisperse() call fills in from the frame's metadata.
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
                    # Copies the GPU arrays to the host before returning (they are valid
                    # only inside this block).
                    writer.write_chunk(snrmap.coarse_snr, snrmap.argmax_token, ichunk=snrmap.ichunk_fpga_based)

            if ichunk == 0:
                atomic_print(f"  nfreq={od.nfreq}, nt_in={od.nt_in}, ntrees={od.ntrees}, dtype={od.dtype}, "
                             f"time_sample_ms={od.time_sample_ms:.4f}")
            atomic_print(f"  beam {beam_id}  chunk {ichunk:3d} (tci={frame.time_chunk_index:3d}):  "
                         f"snr_max={snr:7.3f}")

    if writer is not None:
        atomic_print(f"  wrote {writer.filename} ({writer.nchunks} chunks, "
                     f"{os.path.getsize(writer.filename) / 1e6:.1f} MB)")


def run_offline_dedisperser(acqdir=DEFAULT_ACQDIR, config_filename=DEFAULT_CONFIG, max_chunks=None,
                            snrmap_dir=None):
    """Offline single-beam dedispersion + peak-SNR print over an acqdir (see module docstring).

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
    """
    from . import Acquisition, DedispersionConfig

    acq = Acquisition(acqdir)
    atomic_print(f"Found {len(acq.beam_ids)} beam(s) in {acqdir}: {acq.beam_ids}")

    config = DedispersionConfig.from_yaml(config_filename)

    if snrmap_dir is not None:
        _prepare_snrmap_dir(snrmap_dir, acqdir, acq, max_chunks)

    for beam_id in acq.beam_ids:
        files = _beam_files(acq, beam_id, max_chunks)
        _process_beam(beam_id, files, config, snrmap_dir=snrmap_dir, acqdir=acqdir)
