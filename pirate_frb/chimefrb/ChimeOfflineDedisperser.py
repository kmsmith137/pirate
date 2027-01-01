"""ChimeOfflineDedisperser: searches saved CHIME data, and writes a run directory per beam.

It runs a Pipeline on one beam after another.

The class docstring describes the run. ChimeRunReader reads the run directory (its docstring
describes it), and ChimeRunWriter writes its per-chunk arrays. The command line is
'pirate_frb cfrb run_acq'. The test is test_chime_offline_dedisperser.py.
"""

import datetime
import json
import os
import socket
import sys
import time

import numpy as np

from ..pirate_pybind11 import DedispersionConfig
from ..utils import atomic_print
from .ChimeRunReader import _live_rows, _trigger_mask_percentage
from .ChimeRunWriter import ChimeRunWriter
from ..vibe_coded.Pipeline import Pipeline
from ..vibe_coded.utils import yaml_string


# The L1 server's 'intensity_prescale' (ch_frb_l1/l1_configs/l1_production_8beam.yaml).
REALTIME_PRESCALE = 1.0e-4

# rf_pipelines::chime_file_stream_base::chime_seconds_per_fpga_count, as in the old pipeline's
# run directories (misc/chimefrb/02-run-oldpipe.py), whose time reference these share.
SECONDS_PER_FPGA_COUNT = 2.56e-6

# The same quantity as an exact integer, for the timing in snrmap.asdf (SnrMapWriter's
# dt_ns_per_seq).
NANOSECONDS_PER_FPGA_COUNT = 2560


def _count_mask_differences(new, saved):
    """The number of mask samples (bits) where the masks of one chunk differ.

    'new' and 'saved' are lists of bit-packed masks, one per file. None if a file has no saved mask,
    or one at a resolution other than the chain's extractor's."""
    saved = [None if (s is None) else np.asarray(s) for s in saved]
    if any((s is None) or (s.shape != n.shape) for (n, s) in zip(new, saved)):
        return None
    return int(sum(int(np.bitwise_count(np.bitwise_xor(n, s)).sum()) for (n, s) in zip(new, saved)))


class _FitCounters:
    """What the counters of a chain's spline fits say about each chunk, for the manifest.

    A transform with a joint spline fit (a subclass of :class:`~pirate_frb.vibe_coded.JointFitTransform`) counts the launches in which the fit
    was flagged, since the solver has not converged, and those in which it has failed, so that the chunk counts as masked.
    Some also count the channels whose variance is below a floor. The counts are cumulative, in pstate arrays of the chain's
    context. This class reads them after every chunk. It waits for the GPU."""

    def __init__(self, chain, ctx):
        self._ctx = ctx
        self._transforms = list(self._find(chain))
        self._last = self._read()
        # The value of the manifest's key 'fits': see ChimeRunReader.
        self.result = [dict(class_name=type(t).__name__, nfreq=int(t.nfreq), prelude_failed=0, prelude_flagged=0, failed_chunks=[], flagged_chunks=[],
                            floored_channels=([] if hasattr(t, 'pa_floored_counts') else None)) for t in self._transforms]

    @classmethod
    def _find(cls, t):
        """The transforms with these counters: 't', or those inside it, at any depth."""
        if hasattr(t, 'pa_failed_counts'):
            yield t
        for x in getattr(t, 'transforms', ()):
            yield from cls._find(x)

    def _read(self):
        """One tuple of ints per transform: (failed, flagged, floored).

        A transform with two fits has two counts of each kind, which are added."""
        return [tuple(int(self._ctx[getattr(t, name)].sum()) if hasattr(t, name) else 0
                      for name in ('pa_failed_counts', 'pa_flag_counts', 'pa_floored_counts')) for t in self._transforms]

    def chunk_done(self, k):
        """To be called after the launch of data chunk 'k', or with k < 0 after the launch of a prelude chunk."""
        now = self._read()
        for (r, new, old) in zip(self.result, now, self._last):
            (failed, flagged, floored) = (n - o for (n, o) in zip(new, old))
            if k < 0:
                r['prelude_failed'] += int(failed > 0)
                r['prelude_flagged'] += int(flagged > 0)
                continue
            r['failed_chunks'] += [k] if failed else []
            r['flagged_chunks'] += [k] if flagged else []
            if r['floored_channels'] is not None:
                r['floored_channels'].append(floored)
        self._last = now


class ChimeOfflineDedisperser:
    """Runs a :class:`~pirate_frb.vibe_coded.Pipeline` on beams of saved data.

    A :class:`ChimePipelineRunner` feeds a beam's files to the pipeline,
    and the results go to a run directory, which :class:`ChimeRunReader` reads. Usage::

        pipeline = Pipeline.read_yaml_file('configs/chimefrb/pipeline_fake_bonsai.yml')
        config = DedispersionConfig.from_yaml('configs/chimefrb/dedisperser_nosb.yml')
        s = ChimeOfflineDedisperser(pipeline, config)      # or prelude=False
        for (acqdir, rundir) in ...:
            files = select_files(acqdir)                   # (pirate_frb.chimefrb.acquisition)
            s.run(files, rundir)

    The command line is ``pirate_frb cfrb run_acq``. The class is pirate's
    counterpart of misc/chimefrb/02-run-oldpipe.py, which runs the old search on the same
    files, and both choose them with :func:`select_files`.

    THE CHAIN of transforms is whatever the pipeline has. It must create the globals ``coarse_snr_{i}`` and ``argmax_token_{i}``
    for every tree of the dedispersion config, as :class:`~pirate_frb.vibe_coded.ChimeDedisperser` does. If the ChimeDedisperser has
    ``unweighted_dd_variance: true``, then the run directory also gets data that show whether the weights are right
    (``nmsq_tree<i>.npy``, see :class:`ChimeRunReader`). :meth:`run` makes a new copy of the pipeline for each beam's data, since the transforms keep state from chunk to chunk.

    POSTPADDING. With a pipeline whose ``nt_postpadding`` is not 0, every chunk is processed with
    the data after it as context (see :class:`ChimePipelineRunner`), so the run's last chunk,
    which has none, is not processed: of N selected chunks, N-1 are searched. The run directory
    covers those: ``files.txt``, ``rfimask.npy`` and the manifest's ``nchunks`` describe the
    processed chunks only, while ``inputs.nfiles``, ``first_file`` and ``last_file`` keep
    describing the selected files. The manifest records ``nt_postpadding``, and the last chunk's
    files as ``inputs.files_without_postpadding`` (distinct from ``inputs.files_dropped``, the
    files that :func:`select_files` left out).

    THE PRELUDE. Some transforms need time to settle, since they start from a zero state. For example, a mask filler's
    weight W_f takes up to the reweighting timescale (400 s), during which the variance of the
    dedisperser's input grows, and the running estimator's stability test fails. (The running averages of
    :class:`CautiousVarianceEstimator` and :class:`~pirate_frb.vibe_coded.CautiousDetrender` settle within a minute.) So before the
    data, :meth:`run` feeds the chain a prelude, sized by the chain's
    ``prelude_timescale`` (the largest of its transforms', see :class:`~pirate_frb.vibe_coded.PipelineTransform`):
    the first files of the data, played backwards (the files in reverse order, each reversed
    by ``MsgpackFile.time_reversed()``), with timestamps that end exactly where the data
    begin. The chain sees one continuous stream, the mirror image of the data's
    beginning and then the data, so the filler reaches its steady state by the time the data
    start. For the transforms, the prelude is data like any other, and its first chunk is chunk 0
    (``ctx.ichunk``). Only this class knows about it: the results of the prelude are not written.

    The prelude is dedispersed, too. So at DMs whose dispersion sweep is shorter than the prelude, the data are
    searched from the first sample on (:meth:`ChimeRunReader.steady`). A sweep that starts in the prelude finds real
    noise and real RFI there, but no bursts, since their mirror images are dispersed the wrong way round. So a burst
    that begins before the data is only found by its later part.

    The filler's rules work the same way in either direction of time, and so does the
    production RFI removal (configs/chimefrb/rfi_21_03_07_original.yml), which has no state between
    chunks, no postpadding, and works on aligned windows (up to a few decisions near a
    clipper's threshold, which roundoff can flip).
    A chain with postpadding or persistent state sees its context on the other side of a chunk
    in the prelude, so its decisions there are not those it makes on the same data played
    forwards. The prelude flows straight into the data, as one stream of files: with postpadding,
    the last prelude chunk's postpadding is the data's first files.

    - Length: the first ``min(T, 2 tau)`` of the data, in whole chunks (at least one), where T is the length of
      the selected data (all N chunks, also with postpadding) and tau the chain's
      ``prelude_timescale`` (no prelude if it is 0). Data shorter than tau raise ValueError,
      since W_f could not settle. W_f doesn't need more than 2 tau: it forgets its start
      within the reweighting timescale, except in a channel that is fully masked in a large
      fraction of its vbins (32 samples each), where it drifts more slowly and can take several
      times that (see notes/chimefrb.tex, "The mask filler").
    - The timestamps must stay >= 0, i.e. the data must start at least the prelude's length
      after FPGA count 0 (true of any real acquisition).

    THE STARTUP. The peak-finding weights are zero as long as the dispersion sweeps reach back to before the first
    chunk of the stream: up to 4.4 minutes, in the last tree at CHIME's size. With a :class:`BonsaiSnrmapWeights`, the
    filler must also have settled, and the prediction must then be stable for 5 chunks. All of this happens in the
    prelude of a pipeline with a mask filler, if the data are long enough. (It takes up to 13 minutes.) In the other
    pipelines, the prelude takes 2 minutes, so that the search of the highest DMs starts later than the data. With
    ``prelude=False``, the whole search starts from zero at the first data chunk, as bonsai did, and there is no
    minimum length.

    THE TRIGGER MASK of a :class:`BonsaiSnrmapWeights` is not applied. The run directory keeps ``coarse_snr`` unmasked,
    and saves the trigger mask beside it (:meth:`ChimeRunReader.trigger_mask`).

    A run takes 7 to 11 GB of GPU memory, mostly for the :class:`~pirate_frb.vibe_coded.ChimeDedisperser`, which is
    freed afterwards. Everything runs on one
    non-blocking stream of the run's own. A 13-minute beam takes about 20 s, and its run
    directory 1.3 GB (3 GB with early triggers), almost all of it triggers, and 100 MB the RFI masks (see
    ``save_rfimask``).

    Attributes (read-only):

    - ``pipeline``, ``dedispersion_config``, ``filenames`` -- the constructor's arguments.
    - ``prelude`` (bool).
    - ``prescale`` (float) -- multiplies the intensity at decode time.
    - ``save_rfimask`` (bool) -- whether the run directory gets the RFI masks.
    - ``nthreads`` (int), ``verbose`` (bool).
    - ``cuda_device_id`` (int) -- the GPU that is used.

    """

    def __init__(self, pipeline, dedispersion_config, *, filenames=None, prelude=True, prescale=REALTIME_PRESCALE, save_rfimask=True, nthreads=4,
                 cuda_device_id=None, verbose=False):
        """Only stores its arguments. The pipeline is initialized in :meth:`run`.

        Parameters
        ----------
        pipeline : Pipeline
            See the class docstring for the requirements. The object itself is not run, only copies of it
            (:meth:`Pipeline.clone <pirate_frb.vibe_coded.Pipeline.clone>`).
        dedispersion_config : DedispersionConfig
            For one beam. Its channels and its sample length must be those of the data.
        filenames : dict or None, optional
            Where the two came from, with the keys ``pipeline`` and ``dedispersion``. Only for the manifest and the labels of plots. A missing key means
            "not known".
        prelude : bool, optional
            Whether the chain is fed the time-reversed prelude before the data. See the
            class docstring.
        prescale : float, optional
            As in :class:`ChimePipelineRunner`. The default is the L1 server's.
        save_rfimask : bool, optional
            Whether to save the RFI mask of every data file (``rfimask.npy``, read by
            :meth:`ChimeRunReader.rfimask`): about 100 MB for a 13-minute beam. A chain without
            :class:`~pirate_frb.vibe_coded.RfiMaskExtractor` has none to save.
        nthreads : int, optional
            File-reading threads.
        cuda_device_id : int or None, optional
            The GPU to use. None means the current one.
        verbose : bool, optional
            Print progress.
        """
        import cupy as cp

        if not isinstance(pipeline, Pipeline):
            raise TypeError(f'ChimeOfflineDedisperser: expected a Pipeline, got {type(pipeline).__name__}')
        if not isinstance(dedispersion_config, DedispersionConfig):
            raise TypeError(f'ChimeOfflineDedisperser: expected a DedispersionConfig, got {type(dedispersion_config).__name__}')
        filenames = dict(filenames or {})
        if not (set(filenames) <= {'pipeline', 'dedispersion'}):
            raise ValueError(f"ChimeOfflineDedisperser: expected filenames to have the keys 'pipeline' and 'dedispersion', got {sorted(filenames)}")

        self.pipeline = pipeline
        self.dedispersion_config = dedispersion_config
        self.filenames = {k: filenames.get(k) for k in ('pipeline', 'dedispersion')}
        self._plan = None            # made by the first run(), and used by all of them
        self.prelude = bool(prelude)
        self.prescale = float(prescale)
        self.save_rfimask = bool(save_rfimask)
        self.nthreads = int(nthreads)
        self.cuda_device_id = int(cp.cuda.Device().id) if (cuda_device_id is None) else int(cuda_device_id)
        self.verbose = bool(verbose)

    def _prelude_chunks(self, nchunks_tot, tau):
        """The number of prelude chunks for data of 'nchunks_tot' chunks.

        This is ``min(T, 2 tau)`` in whole chunks, but at least 1, tau the chain's ``prelude_timescale`` in seconds. 0 if
        tau is 0, or without a prelude. Raises ValueError if the data are shorter than tau."""
        if (tau == 0) or not self.prelude:
            return 0
        t_chunk = self.pipeline.nt_unpadded * (1.0e-3 * self.dedispersion_config.time_sample_ms)
        if nchunks_tot * t_chunk < tau:
            raise ValueError(f'ChimeOfflineDedisperser: the data are {nchunks_tot} chunks ({nchunks_tot * t_chunk:.1f} s),'
                             f' shorter than the chain\'s prelude timescale ({tau:g} s), so its running averages'
                             f' could not settle')
        # The small margin keeps an exact multiple of a chunk from rounding down.
        return min(int(nchunks_tot), max(1, int(np.floor(2 * tau / t_chunk * (1 + 1e-12)))))

    def run(self, files, rundir):
        """Search one beam's files, and write the run directory.

        Runs the prelude (if any), then the search. Can be called any number of times.

        Parameters
        ----------
        files : FileSelection or list of str
            The files, consecutive and in time order, from one beam: a :class:`FileSelection`
            from :func:`select_files` (whose dropped files and report go in the manifest), or
            a list of paths. Chunks start at the first file, so the first file must be aligned
            (``ifile % files_per_chunk == 0``, which ChimePipelineRunner checks, and its
            ``fpga_begin`` a multiple of a chunk's FPGA counts, which this checks), and the
            count must be a whole number of chunks: two at least with postpadding, since the last
            one is not processed then.
        rundir : str
            The run directory to write. It must not exist, or be empty.

        Returns
        -------
        dict
            The run's manifest (also written as ``manifest.json``).

        Raises
        ------
        ValueError, RuntimeError
            If the files break the rules above, if the chain can't be built or its arrays can't be declared (e.g.
            if there is a BonsaiSnrmapWeights but no mask filler: then nothing creates the global ``V``, which it reads),
            or if the chain doesn't create the globals listed in the class docstring. In these cases, the run directory is
            not created.

        """
        import cupy as cp
        from . import MsgpackFile
        from .acquisition import FileSelection

        t_start = time.time()
        selection = files if isinstance(files, FileSelection) else None
        paths = [os.path.abspath(p) for p in (files.paths if (selection is not None) else files)]
        if not paths:
            raise ValueError('ChimeOfflineDedisperser.run(): no files')

        (ntime, nt_postpadding) = (self.pipeline.nt_unpadded, self.pipeline.nt_postpadding)
        first = MsgpackFile.read(paths[0], metadata_only=True)
        if ntime % first.nt:
            raise ValueError(f'ChimeOfflineDedisperser.run(): a chunk of {ntime} samples is not a whole'
                             f' number of files of {first.nt}')
        fpch = ntime // first.nt
        if len(paths) % fpch:
            raise ValueError(f'ChimeOfflineDedisperser.run(): {len(paths)} files are not a whole number of'
                             f' chunks of {fpch} files')
        if nt_postpadding % first.nt:
            raise ValueError(f'ChimeOfflineDedisperser.run(): the pipeline\'s nt_postpadding ({nt_postpadding}) is'
                             f' not a whole number of files of {first.nt}')
        nchunks_tot = len(paths) // fpch
        # The chunks processed (searched): all but the last if there is postpadding, since the
        # last chunk's postpadding would be the data after the last file.
        nproc = nchunks_tot - (1 if (nt_postpadding > 0) else 0)
        if nproc < 1:
            raise ValueError(f'ChimeOfflineDedisperser.run(): {len(paths)} files are {nchunks_tot} chunk(s); with'
                             f' nt_postpadding={nt_postpadding}, the last chunk is not processed, so at'
                             f' least 2 are needed')
        # snrmap.asdf numbers the run's chunks on the absolute grid of chunks since FPGA count 0
        # (its ichunk_first), so the first chunk must start on that grid.
        b0 = int(first.fpga_begin)
        fpc = int(first.fpga_counts_per_sample)
        if b0 % (fpc * ntime):
            raise ValueError(f'ChimeOfflineDedisperser.run(): the data start at fpga_begin={b0}, which is not a'
                             f' multiple of {fpc * ntime} FPGA counts (one chunk): the data do not start'
                             f' on a chunk boundary of the FPGA count grid')

        rundir = os.path.abspath(rundir)
        if os.path.exists(rundir) and os.listdir(rundir):
            raise ValueError(f'ChimeOfflineDedisperser.run(): {rundir} exists and is not empty')

        with cp.cuda.Device(self.cuda_device_id):
            # One stream for everything: ChimePipelineRunner and every copy run on it, since each is
            # made or called inside this block.
            with cp.cuda.Stream(non_blocking=True):
                try:
                    m = self._run(paths, rundir, fpch, nchunks_tot, nproc, first)
                finally:
                    cp.get_default_memory_pool().free_all_blocks()

        tr = m['time_reference']
        m['inputs'] = {
            'acqdir': os.path.dirname(paths[0]),
            'nfiles': len(paths),
            'first_file': os.path.basename(paths[0]),
            'last_file': os.path.basename(paths[-1]),
            'files_dropped': (selection.dropped if (selection is not None) else None),
            'files_without_postpadding': [os.path.basename(p) for p in paths[nproc * fpch:]],
            'check_acq_report': (selection.report if (selection is not None) else None),
            'pipeline_yaml': yaml_string(self.pipeline.to_yaml_dict()),
            'dd_config_yaml': self.dedispersion_config.to_yaml_string(),             # the same text as in snrmap.asdf
            'pipeline_filenames': {k: (None if (v is None) else os.path.abspath(v)) for (k, v) in self.filenames.items()},
            'prescale': self.prescale,
            'seed': self.pipeline.params.seed,
            'host': socket.gethostname(),
            'started': datetime.datetime.fromtimestamp(t_start).isoformat(timespec='seconds'),
            'command': sys.argv,
        }
        m['wall_time'] = time.time() - t_start
        tr['t0'] = tr['fpga0'] * SECONDS_PER_FPGA_COUNT
        m['trigger_mask_percentage'] = None
        if m['estimator'] is not None:
            load = lambda key, i: np.load(os.path.join(rundir, f'{key}_tree{i}.npy'), mmap_mode='r')
            masks = [load('mask', i) for i in range(m['ntrees'])]
            lives = [_live_rows(masks[i], load('weights', i), t['ndm_out']) for (i, t) in enumerate(m['trees'])]
            m['trigger_mask_percentage'] = _trigger_mask_percentage(masks, lives)

        # The processed data files only (see POSTPADDING in the class docstring).
        with open(os.path.join(rundir, 'files.txt'), 'w') as f:
            f.write(''.join(p + '\n' for p in paths[:nproc * fpch]))
        with open(os.path.join(rundir, 'manifest.json'), 'w') as f:
            json.dump(m, f, indent=2)
            f.write('\n')
        return m

    def _run(self, paths, rundir, fpch, nchunks_tot, nproc, first):
        """The GPU part of run(), on the current device and stream. Returns the manifest so far.

        The chain and its context (several GB) are freed when this returns, so that the next run() finds the memory: nothing
        that is stored elsewhere may refer to them, or to an array of the context.

        The chain sees ONE stream of files: the prelude's, then the data's. Each
        put_file() that launches a chunk is followed by that chunk's handling, in the stream's
        order: chunk g < nprelude is a prelude chunk (its masks are compared with the saved
        ones, and its other results are ignored), and chunk g >= nprelude is data chunk
        k = g - nprelude (whose results are written). With postpadding, a chunk is launched by the
        first files of the next one, so the last prelude chunk is handled during the data's first files, and the last data
        chunk is never launched (pipe.finish() drops it): nproc data chunks are handled."""
        import cupy as cp
        from . import MsgpackReader, ChimePipelineRunner

        ntime = self.pipeline.nt_unpadded
        fpc = int(first.fpga_counts_per_sample)
        (free0, total) = cp.cuda.runtime.memGetInfo()

        # The prelude's length is computed from the selected chunks, not the processed ones, so
        # that runs of the same files with and without postpadding have the same prelude.
        nprelude = self._prelude_chunks(nchunks_tot, self.pipeline.prelude_timescale)

        # The prelude's files are the data's first n, played backwards, and its timestamps end
        # at b0, where the data start. n is a whole number of chunks and b0 is aligned, so the
        # prelude's chunks are aligned too.
        n = nprelude * fpch
        b0 = int(first.fpga_begin)
        span = int(first.fpga_end) - b0
        if b0 < n * span:
            raise ValueError(f'ChimeOfflineDedisperser.run(): the data start at fpga_begin={b0}, less than'
                             f' the prelude\'s length ({n} files of {span} FPGA counts) after count 0,'
                             f' so the prelude\'s timestamps would be negative')

        if self._plan is None:
            self._plan = self.pipeline.make_plan(self.dedispersion_config, input_freq_descending=True)
        chain = self.pipeline.clone()
        pipe = ChimePipelineRunner(chain, self._plan, self.prescale, int(first.beam_id), initial_t0=b0//fpc - nprelude*ntime)
        ctx = pipe.ctx
        ChimeRunWriter.check_globals(chain, ctx)

        # Not before the chain is known to be usable: a refused chain leaves no empty directory.
        os.makedirs(rundir, exist_ok=True)
        mask_out = None      # pipe.get_rfimask()'s 'out' arrays, made after the first file

        def take_masks(saved):
            """Takes the chunk's extracted masks (into mask_out), and compares them with the saved ones.

            Returns the number of samples where they differ from the files' masks 'saved'. None if the chain has
            no extractor."""
            nonlocal mask_out
            if not pipe.has_rfimask:
                return None
            if mask_out is None:
                mask_out = [np.empty((pipe.nfreq_coarse, pipe.nt_per_file // 8), dtype=np.uint8) for _ in range(fpch)]
            new = [pipe.get_rfimask(out=mask_out[j]) for j in range(fpch)]
            return _count_mask_differences(new, saved)

        fits = _FitCounters(chain, ctx)
        saved = []               # the saved masks of the files put whose chunk is not handled yet, in order
        nhandled = 0             # chunks handled so far, prelude first
        prelude_mask_diff = []
        data_mask_diff = []
        rfimask = None           # rfimask.npy, made after the first data chunk (the masks' shape is known then)

        def put(file, saved_mask):
            """put_file(), then the handling of the chunk it launched, if any (see above).

            The data chunks need 'writer' and the rest, which exist before the first data file."""
            nonlocal nhandled, rfimask

            saved.append(saved_mask)
            if not pipe.put_file(file):
                return
            (g, chunk_saved) = (nhandled, saved[:fpch])
            del saved[:fpch]
            nhandled += 1
            fits.chunk_done(g - nprelude)

            if g < nprelude:
                prelude_mask_diff.append(take_masks(chunk_saved))
                if self.verbose and ((g + 1) % 50 == 0):
                    atomic_print(f'    prelude: {g+1} / {nprelude} chunks, {time.time() - t_start:.1f} s')
                return

            k = g - nprelude
            if pipe.chunk_t0 != b0 // fpc + k * ntime:
                raise RuntimeError(f'ChimeOfflineDedisperser: chunk {k} has chunk_t0={pipe.chunk_t0},'
                                   f' expected {b0 // fpc + k * ntime}')
            writer.write_chunk(k, ctx)
            if (writer.bonsai is not None) and (k > 0):
                writer.write_estimator(k - 1)               # the launch for chunk k has finished chunk k-1
            data_mask_diff.append(take_masks(chunk_saved))
            if self.save_rfimask and pipe.has_rfimask:
                if rfimask is None:
                    from numpy.lib.format import open_memmap
                    rfimask = open_memmap(os.path.join(rundir, 'rfimask.npy'), mode='w+', dtype=np.uint8,
                                          shape=(nproc * fpch,) + mask_out[0].shape)
                rfimask[k*fpch:(k+1)*fpch] = mask_out       # take_masks() just filled mask_out
            if self.verbose and ((k + 1) % 50 == 0):
                atomic_print(f'    data: {k+1} / {nproc} chunks, {time.time() - t_start:.1f} s')

        # The prelude: files n-1, ..., 0, each reversed, the i-th starting at b0 - (n-i)*span.
        # After each chunk, the masks are compared with the files' saved masks, reversed with
        # them.
        t0 = t_start = time.time()
        if nprelude > 0:
            with MsgpackReader(paths[:n][::-1], self.nthreads) as reader:
                for (i, file) in enumerate(reader):
                    rf = file.time_reversed(b0 - (n - i) * span)
                    del file
                    put(rf, rf.rfi_mask)
        t_prelude = time.time() - t0

        # The data, forwards: the chain and the writer, chunk by chunk.
        t0 = t_start = time.time()
        # The run's chunk 0 is absolute chunk b0 / (fpc * ntime) (run() checks that b0 is a
        # multiple), and the dedisperser has started 'nprelude' chunks earlier.
        ichunk_first = b0 // (fpc * ntime)
        writer = ChimeRunWriter(rundir, nproc, chain, ctx, beam_id=int(first.beam_id), ichunk_first=ichunk_first,
                                ichunk_producer_start=ichunk_first - nprelude, seq_per_frb_time_sample=fpc,
                                dt_ns_per_seq=NANOSECONDS_PER_FPGA_COUNT, unix_ns_at_seq_0=int(first.frame0_nano),
                                input_path=os.path.dirname(paths[0]))
        # On any exception (KeyboardInterrupt included), snrmap.asdf.tmp is deleted, so that no
        # unfinished snrmap file is left in the run directory.
        try:
            with MsgpackReader(paths, self.nthreads) as reader:
                for file in reader:
                    put(file, file.rfi_mask)
                    del file
            pipe.finish()
            if (nhandled, pipe.nfiles_dropped) != (nprelude + nproc, (nchunks_tot - nproc) * fpch):
                raise RuntimeError(f'ChimeOfflineDedisperser: {nhandled} chunks handled and {pipe.nfiles_dropped}'
                                   f' files dropped, expected {nprelude + nproc} and {(nchunks_tot - nproc) * fpch}')
            if writer.bonsai is not None:
                # No launch follows the last chunk, to finish it.
                writer.bonsai.finish_chunk(ctx)
                writer.write_estimator(nproc - 1)
        except BaseException:
            writer.abort()
            raise
        nbytes = writer.close()
        if rfimask is not None:
            rfimask.flush()
            nbytes += os.path.getsize(rfimask.filename)
            del rfimask
        t_data = time.time() - t0
        (free1, _) = cp.cuda.runtime.memGetInfo()

        trees = []
        for tree in writer.trees:
            trees.append({'ndm_out': int(tree.ndm_out), 'nt_out': int(tree.nt_out),
                          'ndm_wt': int(tree.ndm_wt), 'nt_wt': int(tree.nt_wt),
                          'nprofiles': int(tree.nprofiles), 'nsubbands': int(tree.frequency_subbands.N),
                          'nt_ds': int(tree.nt_ds), 'dm_min': float(tree.dm_min), 'dm_max': float(tree.dm_max)})

        estimator = None
        if writer.bonsai is not None:
            (b, e) = (writer.bonsai, writer.bonsai.estimators[0])
            estimator = {'nfreq_bins': b.nfreq_bins, 'nbins': b.nbins, 'nclip': b.adapter.nclip,
                         'nt_min': e.nt_min, 'nt_max': e.nt_max, 'stability_threshold': e.stability_threshold}

        return {
            'kind': 'ChimeOfflineDedisperser',
            'format_version': ChimeRunWriter.FORMAT_VERSION,
            'nchunks': nproc,
            'nt_chunk': ntime,
            'nt_postpadding': chain.nt_postpadding,
            'nfreq': chain.nfreq,
            'files_per_chunk': fpch,
            'dt_sample': chain.dt_sample,
            'ntrees': len(trees),
            'trees': trees,
            # Sample 0 of the run is the first sample of the first data file (t0 is filled in
            # by run()).
            'time_reference': {'beam_id': int(first.beam_id), 'fpga0': b0, 'fpga_counts_per_sample': fpc,
                               'seconds_per_fpga_count': SECONDS_PER_FPGA_COUNT,
                               'frame0_nano': int(first.frame0_nano), 'dt_sample': chain.dt_sample},
            'prelude': ({'nchunks': nprelude, 'nfiles': n, 'fpga_begin': b0 - n * span,
                         'mask_mismatch_samples': prelude_mask_diff,
                         'wall_time': t_prelude, 'seconds_per_chunk': t_prelude / nprelude}
                        if (nprelude > 0) else None),
            'data': {'mask_mismatch_samples': data_mask_diff,
                     'wall_time': t_data, 'seconds_per_chunk': t_data / nproc},
            'estimator': estimator,
            'has_nmsq': writer.has_nmsq,
            'has_group_sums': (writer.cautious is not None),
            'fits': fits.result,
            'gpu_memory_gb': (free0 - free1) / 1.0e9,
            'disk_bytes': nbytes,
        }

