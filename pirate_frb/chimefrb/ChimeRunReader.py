"""ChimeRunReader: reads a run directory of ChimeOfflineDedisperser (pirate_frb cfrb run_acq).

The class docstring describes the run directory, and the accessors it shares with
BonsaiRunReader (the old pipeline's run directories), which is what lets
pirate_frb.chimefrb.show_run and compare_runs (built on run_helpers) work on runs of either
code.
"""

import copy
import json
import os

import numpy as np

from ..SnrMapFile import SnrMapFile
from .TreeGeometry import TreeGeometry
from .ChimeRunWriter import ChimeRunWriter


def _live_rows(mask, weights, ndm_out):
    """The rows of one tree's ``coarse_snr`` that are live in each chunk.

    Returns ``(nchunks, ndm_out)`` bool: see :meth:`ChimeRunReader.live`. 'mask' is the trigger
    mask, ``(nchunks, ndm_out)`` bool with True = zeroed; 'weights' are the weights in force,
    ``(nchunks, ndm_wt, N, P)``."""
    w = np.asarray(weights)
    cell = np.arange(ndm_out) * w.shape[1] // ndm_out
    return (w > 0).all(axis=(2, 3))[:, cell] & ~np.asarray(mask, dtype=bool)


def _trigger_mask_percentage(masks, lives, c_min=0):
    """The percentage of coarse trigger cells that the trigger mask zeroes after the burn-in.

    Computed from each tree's mask and live rows (both ``(nchunks, ndm_out)`` bool; True = zeroed,
    and True = live), for :meth:`ChimeRunReader.trigger_mask_percentage`. Each row is counted from
    its first live chunk on, and from chunk ``c_min`` on. A row's mask covers the whole chunk, so
    counting (chunk, row) pairs counts coarse cells."""
    pct = lambda m, n: (100.0 * m / n) if n else None
    (per_tree, mtot, ntot, never) = ([], 0, 0, 0)
    for (mask, live) in zip(masks, lives):
        (mask, live) = (np.asarray(mask, dtype=bool), np.asarray(live, dtype=bool))
        nchunks = mask.shape[0]
        first = np.where(live.any(axis=0), live.argmax(axis=0), nchunks)      # (ndm_out,)
        start = np.where(first < nchunks, np.maximum(first, c_min), nchunks)
        after = np.arange(nchunks)[:, None] >= start[None, :]
        (m, n) = (int(np.count_nonzero(mask & after)), int(np.count_nonzero(after)))
        per_tree.append(pct(m, n))
        (mtot, ntot, never) = (mtot + m, ntot + n, never + int(np.count_nonzero(first == nchunks)))
    return {'trees': per_tree, 'all': pct(mtot, ntot), 'rows_never_live': never}


def _read_files_txt(rundir):
    """The lines of rundir/files.txt, or None if there is no such file."""
    path = os.path.join(rundir, 'files.txt')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return f.read().split()


def _first_chunks(a, nchunks, nchunks_run, where):
    """The part of 'a' that belongs to the first 'nchunks' of a run's 'nchunks_run' chunks.

    For the readers' first_chunks(). 'a' is a list, or an array along its first axis, with the same
    whole number of entries for each chunk (one, or one per file). Raises ValueError, naming
    'where', if it does not have that."""
    if nchunks == nchunks_run:
        return a
    if len(a) % nchunks_run:
        raise ValueError(f'{where} has {len(a)} entries, not a whole number per chunk ({nchunks_run} chunks)')
    return a[:(len(a) // nchunks_run) * nchunks]


class ChimeRunReader:
    """Reads a run directory written by :meth:`ChimeOfflineDedisperser.run`.

    Constructed from the path of the run directory: ``run = ChimeRunReader(rundir)``.

    The run directory, for a run of ``nchunks`` data blocks (chunks) of ``nt_chunk`` samples:

    - ``manifest.json`` -- ``format_version`` (the version of this layout,
      ``ChimeRunWriter.FORMAT_VERSION``), what was run (the files; under ``inputs``, the texts of the three yaml
      files that describe the pipeline, ``pipeline_yaml``, ``rfi_yaml`` and ``dedispersion_yaml``, see
      :class:`ChimePipelineConfig`; the seed, prescale, the running estimator's parameters (``estimator``), and the
      prelude), the
      time reference, the per-tree geometry, and per block of the prelude and the data, the
      number of mask samples where the RFI chain's mask differs from the one saved in the files
      (in the prelude, both reversed), or None where a file has no saved mask or one at another
      resolution; timings, GPU memory and disk; ``trigger_mask_percentage``
      (:meth:`trigger_mask_percentage` with ``tmin=0``); the RFI chain's ``nt_postpadding``, and
      ``inputs.files_without_postpadding`` (attributes of the same names below); and ``fits``, see :meth:`fits`.
    - ``files.txt`` -- the data files of the processed blocks, in order. With postpadding
      (``nt_postpadding`` > 0), the last selected block is not processed, since it has no data
      after it (:class:`ChimeOfflineDedisperser`): such a run has one chunk fewer than a run of
      the same files without postpadding. ``compare_runs`` compares two such runs over the
      chunks both have.
    - ``snrmap.asdf`` -- per tree, ``coarse_snr`` and ``argmax_token``, ``(nchunks, ndm_out,
      nt_out)`` float32 and uint32: the triggers of each chunk, saved before the trigger mask
      (see :meth:`coarse_snr`), and the argmax tokens that say which trial won. In pirate's
      snrmap file format (:class:`SnrMapFile`, notes/snrmap_format.md).
    - ``rfimask.npy`` -- ``(nfiles, nfreq_coarse, nt_file // 8)`` uint8, where nfreq_coarse is the
      number of coarse channels (1024) and nt_file the samples per data file (1024): the RFI
      chain's mask of each data file, bit-packed as in the file's ``rfi_mask`` (:meth:`rfimask`).
      Not in runs with ``save_rfimask=False`` (``run_acq --no-rfimask``), or if the pipeline has no
      :class:`RfiMaskExtractor`.
    - ``mask_tree<i>.npy`` -- ``(nchunks, ndm_out)`` bool: the trigger mask, True where a row of
      the chunk's ``coarse_snr`` is to be ignored. With a :class:`BonsaiSnrmapWeights`, because the predicted variance
      was not stable for long enough, up to and including this chunk. (It doesn't depend on the measured variance.) Not
      in runs of a pipeline that doesn't create the globals ``trigger_mask_{i}``.

    The rest depends on the pipeline. First, whether the weights are right:

    - ``nmsq_tree<i>.npy`` -- ``(nchunks, ndm_wt, N, P)`` float32: the variance of the SNR in each
      chunk, per weight element, with the weights in force. 1 is a perfect normalization, and 0 means that the weight is
      0 in the whole chunk. With a :class:`BonsaiSnrmapWeights`, it is computed by
      :func:`~pirate_frb.chimefrb.ChimeDedisperser.normalized_mean_square`. Otherwise it is the global
      ``normalized_mean_square_{i}`` of :class:`ChimeDedisperser`, if the pipeline asks for it (``has_nmsq``).

    With a :class:`CautiousSnrmapWeights` (``has_group_sums``), whose weights change within a chunk, and are not saved:

    - ``v_nout.npy`` -- ``(nchunks, 2, nfreq)`` float32: the noise variance V of every channel, and the variance N_out to which
      the channel was scaled (the globals ``V`` and ``N_out``, at the last segment of the block's unpadded part), highest
      frequency first.
    - ``group_sums.npy`` -- ``(nchunks, nq, 256, nsteps)`` float32: what the weights are computed from. These are nq (2 or 3)
      sums over each of 256 groups of channels, for every step of 512 samples:
      :meth:`DetrendedVarianceMap.noise_state() <pirate_frb.varmap.DetrendedVarianceMap.noise_state>`.

    With an :class:`AspirationalSnrmapWeights`, there are no other files. Its weights are not saved.

    With a :class:`BonsaiSnrmapWeights` (``has_bonsai_diagnostics``). Then ``mask_tree<i>.npy`` and ``nmsq_tree<i>.npy`` are
    always there too:

    - ``weights_tree<i>.npy`` -- ``(nchunks, ndm_wt, N, P)`` float32: the weights in force for
      each chunk (the same at every time of the weight grid). Chunk c's come from the Omega of
      chunk c-1.
    - ``filler.npy`` -- ``(nchunks, 2, nfreq)`` float32: the mask filler's W and V after each
      chunk (the chain's globals ``W`` and ``V``, at the last segment of the block's unpadded part),
      highest frequency first, laid out like the old pipeline's ``filler.npy``.
    - ``record.npy`` -- ``(nchunks, nfreq_bins)`` float64: the variance record after each chunk
      (:func:`variance_record`), which the running estimator reads.
    - ``omega_tree<i>.npy``, ``m_tree<i>.npy`` -- ``(nchunks, nbins, N, P)`` float64, where the estimator has
      ``nbins`` DM bins: the bin weights Omega (which give the next chunk's weights), and the measured mean
      square of the unweighted output.
    - ``vhat_tree<i>.npy`` -- ``(nchunks, nbins, N, P, 2)`` float64: the predicted variance,
      ``(vhat^-, vhat^+)``.

    A method that needs a file which the run doesn't have raises ValueError, except in the common interface below, where it
    returns None.

    The constructor raises ValueError if the manifest's ``format_version`` is missing or is not
    ``ChimeRunWriter.FORMAT_VERSION``, if a file is missing that the run should have, if the shape or dtype of a
    per-tree file differs from what the run's config gives (for example, in a run directory written by a version of
    ChimeOfflineDedisperser with another layout), or if ``snrmap.asdf`` is not a snrmap file this
    pirate_frb can read (:class:`SnrMapFile`) or does not match the manifest.

    Times are in seconds after FPGA count 0, as in the old pipeline's run directories
    (``manifest['time_reference']``); add ``frame0_nano / 1e9`` for a unix time. Chunk c is the
    old pipeline's chunk c of the same files. A pulse's time is its arrival at the BOTTOM of the
    band (400 MHz).

    THE COMMON INTERFACE. :class:`BonsaiRunReader` (the old pipeline's run directories) has the
    same accessors, with the same contracts, so that code comparing runs need not know which
    code made them: ``code``, ``deterministic``, :meth:`label`, :meth:`files`, ``nchunks``,
    ``nt_chunk``, ``dt_sample``, ``t0``, ``nfreq``, ``ntrees``, :meth:`freq_range`,
    :meth:`tree_geometry`, :meth:`live_triggers`, :meth:`winner`, :meth:`trial_live`,
    :meth:`live`, :meth:`weight_dms`, :meth:`weights_in_force`, :meth:`weights_at`,
    :meth:`filler`, :meth:`rfimask`, :meth:`record` (the last five can return None), :meth:`trigger_mask_percentage` (whose
    definition differs between the codes) and :meth:`first_chunks`. The rest is pirate's own.
    The shared accessors keep bonsai's word "trigger": bonsai's coarse triggers are pirate's
    coarse SNR arrays, so here a trigger is an element of ``coarse_snr``.

    Attributes (read-only):

    - ``rundir``, ``manifest`` (dict).
    - ``code`` (str) -- ``'pirate'``.
    - ``deterministic`` (bool) -- True: two runs of the same files with the same config, flags
      and seed are identical: every ``.npy`` file byte for byte, and ``snrmap.asdf``'s arrays
      and metadata other than its provenance. The exception is a run with a joint spline fit
      (:meth:`fits`): its results differ slightly every time.
    - ``has_prelude`` (bool).
    - ``has_bonsai_diagnostics``, ``has_group_sums``, ``has_nmsq`` (bool) -- which files there are, see above.
    - ``config`` -- the DedispersionConfig, and ``plan`` -- its minimal DedispersionPlan (built
      with ``input_freq_descending=True``, as ChimeDedisperser's).
    - ``nchunks``, ``nt_chunk``, ``nfreq``, ``ntrees`` (int), ``dt_sample``, ``t0`` (float).
      ``nchunks`` is the run's, or fewer in a reader made by :meth:`first_chunks`.
    - ``nt_postpadding`` (int) -- the samples after each block that the RFI chain saw (0 if the
      manifest does not say, as in runs made before postpadding existed).
    - ``files_without_postpadding`` (list of str) -- the names of the selected files that were
      not processed, since their block had no postpadding ([] if the manifest does not say).

    """

    code = 'pirate'
    deterministic = True

    def __init__(self, rundir):
        from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan

        self.rundir = os.path.abspath(rundir)
        with open(os.path.join(self.rundir, 'manifest.json')) as f:
            self.manifest = m = json.load(f)

        # Checked first, before anything else is read from the manifest. (ValueError is what
        # run_helpers.open_run() reports as "not a readable run directory".)
        version = m.get('format_version')
        if version != ChimeRunWriter.FORMAT_VERSION:
            raise ValueError(f'ChimeRunReader: {self.rundir}: manifest.json has format_version={version!r},'
                             f' expected {ChimeRunWriter.FORMAT_VERSION}. The run directory was written by a'
                             ' different version of ChimeOfflineDedisperser (pirate_frb cfrb run_acq), and must be'
                             ' regenerated.')

        self.has_prelude = (m.get('prelude') is not None)
        self.has_bonsai_diagnostics = (m['estimator'] is not None)
        # A manifest without these two keys was written before there were pipelines with other weights than bonsai's.
        self.has_group_sums = bool(m.get('has_group_sums', False))
        self.has_nmsq = bool(m.get('has_nmsq', self.has_bonsai_diagnostics))
        self.nt_postpadding = int(m.get('nt_postpadding', 0))
        self.files_without_postpadding = list(m['inputs'].get('files_without_postpadding', []))

        self.config = DedispersionConfig.from_yaml_string(m['inputs']['dd_config_yaml'])
        self.plan = DedispersionPlan(self.config, mega_ringbuf=False, gpu_kernels=False, input_freq_descending=True)
        self.nchunks = int(m['nchunks'])
        self.nt_chunk = int(m['nt_chunk'])
        self.nfreq = int(m['nfreq'])
        self.ntrees = int(m['ntrees'])
        self.dt_sample = float(m['dt_sample'])
        self.t0 = float(m['time_reference']['t0'])
        self._nchunks_run = self.nchunks  # first_chunks() can make self.nchunks smaller
        self._trees = self.plan.trees     # plan.trees builds a new list on each access
        self._check_files()
        self._snrmap = self._open_snrmap()
        self._geometry = [self._make_geometry(i) for i in range(self.ntrees)]

    def _load(self, name):
        """An npy file of the run directory, memory-mapped, or None if there is no such file.

        Only its first chunks' rows, if the reader reads only those (:meth:`first_chunks`)."""
        path = os.path.join(self.rundir, name)
        if not os.path.exists(path):
            return None
        return _first_chunks(np.load(path, mmap_mode='r'), self.nchunks, self._nchunks_run, path)

    def _load_or_raise(self, name, exists, what):
        """_load(), for a file that only some runs have: ValueError if not 'exists', since the pipeline has no 'what'."""
        if not exists:
            raise ValueError(f'ChimeRunReader: {self.rundir} has no {name}, since the pipeline has no {what}')
        return self._load(name)

    def _load_bonsai(self, name):
        return self._load_or_raise(name, self.has_bonsai_diagnostics, 'BonsaiSnrmapWeights')

    def _regenerate(self, what):
        """The ValueError for a run directory that this reader cannot read: 'what' is wrong."""
        return ValueError(f'ChimeRunReader: {self.rundir}: {what}. The run directory was written by a different'
                          ' version of ChimeOfflineDedisperser (pirate_frb cfrb run_acq), or is incomplete, and must'
                          ' be regenerated.')

    def _open_snrmap(self):
        """Opens snrmap.asdf, and raises ValueError unless its metadata match the manifest.

        (SnrMapFile also raises ValueError, for a file it cannot read.)"""
        path = os.path.join(self.rundir, 'snrmap.asdf')
        if not os.path.exists(path):
            raise self._regenerate('it has no snrmap.asdf')
        f = SnrMapFile(path)
        tr = self.manifest['time_reference']
        want = {'nchunks': self.nchunks, 'beam_id': int(tr['beam_id']),
                'ichunk_first': int(tr['fpga0']) // (int(tr['fpga_counts_per_sample']) * self.nt_chunk)}
        for (key, val) in want.items():
            if getattr(f, key) != val:
                raise self._regenerate(f'snrmap.asdf has {key}={getattr(f, key)}, but the manifest gives {val}')
        # The two strings as stored (the same process wrote both), not a re-serialization of the
        # parsed config, which would refuse every run if the config's yaml output ever changed.
        if f.header['dedispersion_config'] != self.manifest['inputs']['dd_config_yaml']:
            raise self._regenerate('the config in snrmap.asdf is not the manifest\'s (inputs.dd_config_yaml)')
        return f

    def _check_files(self):
        """Raises ValueError if a file is missing, or a per-tree file has the wrong shape or dtype.

        That is, unless every file exists that ChimeRunWriter and ChimeOfflineDedisperser write for this run
        (rfimask.npy is optional, and snrmap.asdf is checked by _open_snrmap()), and every per-tree
        npy file has the shape and dtype that ChimeRunWriter gives it for this run's config. Reads
        only the npy files' headers.

        Called by the constructor rather than when a file is read, so that run_helpers.open_run()
        refuses such a run cleanly, before compare_runs.identical_runs() (which compares the
        npy files' bytes, never reading them as arrays) or a worker process gets to it."""
        for name in (['files.txt'] + (['filler.npy', 'record.npy'] if self.has_bonsai_diagnostics else [])
                     + (['v_nout.npy', 'group_sums.npy'] if self.has_group_sums else [])):
            if not os.path.exists(os.path.join(self.rundir, name)):
                raise self._regenerate(f'it has no {name}')
        has_mask = self.has_bonsai_diagnostics or os.path.exists(os.path.join(self.rundir, 'mask_tree0.npy'))
        for (itree, tree) in enumerate(self._trees):
            want = {}
            (ndm_wt, N, P) = (int(tree.ndm_wt), int(tree.frequency_subbands.N), int(tree.nprofiles))
            if has_mask:
                want['mask'] = ((int(tree.ndm_out),), np.bool_)
            if self.has_nmsq:
                want['nmsq'] = ((ndm_wt, N, P), np.float32)
            if self.has_bonsai_diagnostics:
                nbins = int(self.manifest['estimator']['nbins'])
                want.update({'weights': ((ndm_wt, N, P), np.float32),
                             'omega': ((nbins, N, P), np.float64),
                             'm': ((nbins, N, P), np.float64),
                             'vhat': ((nbins, N, P, 2), np.float64)})
            for (key, (shape, dtype)) in want.items():
                name = f'{key}_tree{itree}.npy'
                a = self._load(name)
                if a is None:
                    raise self._regenerate(f'it has no {name}')
                (shape, dtype) = ((self.nchunks,) + shape, np.dtype(dtype))
                if (a.shape != shape) or (a.dtype != dtype):
                    raise self._regenerate(f'{name} has shape {a.shape} and dtype {a.dtype}, expected {shape} and {dtype}')

    def _make_geometry(self, itree):
        tree = self._trees[itree]
        (ndm_out, nt_out) = (int(tree.ndm_out), int(tree.nt_out))
        if self.nt_chunk % nt_out:
            raise ValueError(f'ChimeRunReader: {self.rundir}: tree {itree} has {nt_out} time cells per chunk,'
                             f' which do not divide the chunk ({self.nt_chunk} samples)')
        # A profile's width does not depend on where its trigger is, so decode_argmax2() is
        # given a dummy trial. A subband's band is found the same way: decode_argmax2() takes
        # the subband's first and last toplevel channels (inclusive).
        widths = tuple(float(self.plan.decode_argmax2(itree, 0, 1, 0, 1, p)[4]) for p in range(int(tree.nprofiles)))
        bands = []
        for n in range(int(tree.frequency_subbands.N)):
            (flo, fhi) = (int(tree.n_to_toplevel_flo(n)), int(tree.n_to_toplevel_fhi(n)))
            bands.append(tuple(float(x) for x in self.plan.decode_argmax2(itree, flo, fhi - 1, 0, 1, 0)[:2]))
        return TreeGeometry(dm_min=float(tree.dm_min), dm_max=float(tree.dm_max), ndm=ndm_out,
                            nt_cell=self.nt_chunk // nt_out, nt_per_chunk=nt_out, lag=0.0,
                            widths=widths, bands=tuple(bands), spectral_index=(None,) * len(bands))

    # ------------------------------------------------------------------------------------------
    #
    # The common interface (see the class docstring).

    def label(self):
        """One line saying what the run is.

        Gives the code, the pipeline file and the dedispersion file (if they are known), prelude or not,
        subbands or not, the postpadding (if any), and the seed."""
        m = self.manifest
        nsub = max(g.nspectral for g in self._geometry)
        parts = ['pirate'] + self._config_names()
        parts += ['prelude' if self.has_prelude else 'no prelude', 'subbands' if (nsub > 1) else 'no subbands']
        parts += [f'postpadding {self.nt_postpadding}'] if self.nt_postpadding else []
        parts += [f'seed {m["inputs"].get("seed", "?")}']
        return ', '.join(parts)

    def _config_names(self):
        """The names of the pipeline file and the dedispersion file, for :meth:`label`.

        They are without directories. A run directory without ``inputs.pipeline_filenames`` was made by a
        command line with the flag ``--config DEDISPERSION_YML``."""
        inputs = self.manifest['inputs']
        if 'pipeline_filenames' in inputs:
            f = inputs['pipeline_filenames']
            return [os.path.basename(f[role]) for role in ('pipeline', 'dedispersion') if f[role] is not None]
        cmd = [str(x) for x in (inputs.get('command') or [])]
        return [os.path.basename(cmd[i + 1]) for i in range(len(cmd) - 1) if (cmd[i] == '--config')]

    def files(self):
        """The data files, in order (``files.txt``), as a list of str."""
        f = _read_files_txt(self.rundir)
        return None if (f is None) else _first_chunks(f, self.nchunks, self._nchunks_run, f'{self.rundir}/files.txt')

    def freq_range(self):
        """``(freq_lo, freq_hi)``, the band in MHz, from the config."""
        edges = list(self.config.zone_freq_edges)
        return (float(edges[0]), float(edges[-1]))

    def tree_geometry(self, itree):
        """The :class:`TreeGeometry` of tree 'itree'.

        Describes the tree's coarse trigger cells (``coarse_snr``'s rows and time cells; pirate
        reports a cell at its centre, so ``lag`` is 0), its profiles' widths, and its subbands as
        the spectral trials."""
        return self._geometry[itree]

    def live_triggers(self, itree, rows=None):
        """The triggers that the run produces, ``(nchunks, ndm, nt_per_chunk)`` float32.

        They have the trigger mask applied (:meth:`coarse_snr`), and are zero where a trigger is not
        steady (:meth:`steady`). 'rows', a slice of coarse DM rows, reads only those. Returns
        ``(triggers, None)``: the second element, which is bonsai's winning spectral trial in
        :meth:`BonsaiRunReader.live_triggers`, is None, since pirate's argmax tokens
        (:meth:`argmax_token`) say which trial won."""
        rows = slice(None) if (rows is None) else rows
        a = np.asarray(self.coarse_snr(itree, masked=False)[:, rows])
        nt_out = a.shape[2]
        t = np.arange(self.nchunks)[:, None, None] * nt_out + np.arange(nt_out)[None, None, :]
        ok = t >= self.steady_it0(itree)[rows][None, :, None]
        ok &= ~np.asarray(self.trigger_mask(itree)[:, rows], dtype=bool)[:, :, None]
        return (np.where(ok, a, np.float32(0)), None)

    def winner(self, itree, ichunk, idm, it, s=None):
        """What the run knows about the trial that won one coarse trigger.

        ``s`` is ignored (see :meth:`live_triggers`). Returns a dict with

        - ``tree``, and ``dm`` and ``time`` (seconds after FPGA count 0, the pulse's arrival at
          the bottom of the band), here the trial's own (:meth:`decode`);
        - ``trials``, the (spectral trial, profile) it may be, here exactly one;
        - ``band``, ``(freq_lo, freq_hi)`` in MHz.
        """
        d = self.decode(itree, ichunk, idm, it)
        g = self._geometry[itree]
        band = (d['freq_lo'], d['freq_hi'])
        n = [j for (j, b) in enumerate(g.bands) if abs(b[0] - band[0]) < 1e-3 and abs(b[1] - band[1]) < 1e-3]
        if len(n) != 1:
            raise RuntimeError(f'ChimeRunReader.winner(): {self.rundir}: tree {itree}: the decoded band {band}'
                               f' is not one of the tree\'s subbands {g.bands}')
        return {'tree': int(itree), 'dm': float(d['dm']), 'time': float(d['time']),
                'trials': [(n[0], d['profile'])], 'band': g.bands[n[0]]}

    def trial_live(self, itree):
        """Where each trial (subband, profile) produces triggers, per chunk and ``coarse_snr`` row.

        ``(nchunks, ndm_out, N, P)`` bool: True where the trigger mask does not zero the row in the chunk,
        and the trial's weight in force in the row's weight cell is nonzero. :meth:`live` is the
        same for every trial at once.

        A run with ``nmsq``, but without weights: the weight is nonzero in some part of the chunk (nmsq > 0). A run with
        neither: every trial counts as live from the first chunk on in which the row has steady outputs
        (:meth:`steady_it0`), since nothing else is known."""
        g = self._geometry[itree]
        unmasked = ~np.asarray(self.trigger_mask(itree), dtype=bool)          # (nchunks, ndm_out)
        if not (self.has_bonsai_diagnostics or self.has_nmsq):
            started = np.arange(1, self.nchunks + 1)[:, None] * g.nt_per_chunk > self.steady_it0(itree)[None, :]
            return np.repeat((unmasked & started)[:, :, None, None], g.nspectral, axis=2).repeat(g.nprofiles, axis=3)
        a = self.weights(itree) if self.has_bonsai_diagnostics else self.nmsq(itree)
        w = np.asarray(a) > 0                                                 # (nchunks, ndm_wt, N, P)
        cell = np.arange(g.ndm) * w.shape[1] // g.ndm
        return w[:, cell] & unmasked[:, :, None, None]

    def live(self, itree):
        """Where each DM row of ``coarse_snr`` is searching, ``(nchunks, ndm_out)`` bool.

        True where the trigger mask does not zero the row in the chunk, and every weight in force in the
        row's weight cell (all subbands and profiles) is nonzero. (For runs without weights, see
        :meth:`trial_live`.)

        "Unmasked" alone is not enough. With a BonsaiSnrmapWeights, the update after chunk c gives chunk c's trigger mask
        but chunk c+1's weights, so at the end of a row's startup the mask clears one chunk
        before the row's weights in force become nonzero, and in that chunk the row's triggers
        are still zero.

        Steadiness is separate (:meth:`steady`): a live row's triggers in its first chunks can
        still come from sweeps that reach back before the run. (A row becomes live several
        chunks after it becomes steady, since the estimator needs steady output to start.)"""
        if not self.has_bonsai_diagnostics:
            return self.trial_live(itree).all(axis=(2, 3))
        return _live_rows(self.trigger_mask(itree), self.weights(itree), self._geometry[itree].ndm)

    def weight_dms(self, itree):
        """``(ndm_wt,)``: the DM at the centre of each weight cell of the tree."""
        g = self._geometry[itree]
        ndm_wt = int(self._trees[itree].ndm_wt)
        return g.dm_min + (np.arange(ndm_wt) + 0.5) * (g.dm_max - g.dm_min) / ndm_wt

    def weights_in_force(self, itree):
        """The weights in force for each chunk, ``(nchunks, ndm_wt, N, P)`` float32.

        They are at the DMs :meth:`weight_dms`. The same as :meth:`weights`, which already holds them. None
        if the run has no weights."""
        return self.weights(itree) if self.has_bonsai_diagnostics else None

    def weights_at(self, itree, dms):
        """The weights in force at the given DMs, ``(nchunks, len(dms), N, P)`` float64.

        By pirate's rule, they are those of the weight cell that contains the DM. Zero at a DM outside the
        tree's range. None if the run has no weights."""
        if not self.has_bonsai_diagnostics:
            return None
        g = self._geometry[itree]
        w = np.asarray(self.weights(itree), dtype=np.float64)
        dms = np.asarray(dms, dtype=np.float64)
        k = np.floor((dms - g.dm_min) / (g.dm_max - g.dm_min) * w.shape[1]).astype(np.int64)
        inside = (k >= 0) & (k < w.shape[1])
        out = w[:, np.clip(k, 0, w.shape[1] - 1)]
        out[:, ~inside] = 0.0
        return out

    def record(self):
        """The variance record after each chunk (``record.npy``).

        ``(nchunks, nfreq_bins)`` float64, memory-mapped. None if the run has none."""
        return self._load_bonsai('record.npy') if self.has_bonsai_diagnostics else None

    def trigger_mask_percentage(self, tmin=0.0):
        """The percentage of coarse trigger cells that the trigger mask zeroes after the burn-in.

        Each DM row of ``coarse_snr`` is counted from its first live chunk on
        (:meth:`live`; its startup is left out), and only from the first chunk that starts at
        least ``tmin`` seconds into the run. A dict: ``trees``, one percentage per tree;
        ``all``, over every tree's cells; ``rows_never_live``, the rows left out because they
        are never live. A percentage is None where nothing is counted.

        The run saves the value for ``tmin=0`` in ``manifest['trigger_mask_percentage']``.
        :meth:`BonsaiRunReader.trigger_mask_percentage` computes bonsai's, for comparison."""
        c_min = int(np.ceil(float(tmin) / (self.nt_chunk * self.dt_sample) - 1e-9))
        return _trigger_mask_percentage([self.trigger_mask(i) for i in range(self.ntrees)],
                                        [self.live(i) for i in range(self.ntrees)], c_min)

    def first_chunks(self, nchunks):
        """A reader of the same run that reads only its first 'nchunks' chunks and their files.

        It is as if the run had stopped there: ``nchunks``, :meth:`files`, and every accessor of
        per-chunk or per-file arrays, are cut to them. ``manifest`` is not: it still describes
        the whole run. compare_runs uses this to compare a run with a longer one of the same
        files. Raises ValueError unless ``1 <= nchunks <= self.nchunks``."""
        if not (1 <= nchunks <= self.nchunks):
            raise ValueError(f'ChimeRunReader.first_chunks(): nchunks={nchunks}, expected 1 <= nchunks <= {self.nchunks}')
        ret = copy.copy(self)
        ret.nchunks = int(nchunks)
        return ret

    def filler(self):
        """The mask filler's W [:, 0] and V [:, 1] after each chunk, highest frequency first.

        ``(nchunks, 2, nfreq)`` float32, memory-mapped. None if the run has no ``filler.npy``."""
        return self._load_bonsai('filler.npy') if self.has_bonsai_diagnostics else None

    def rfimask(self):
        """The RFI chain's mask of each data file, or None if the run did not save it.

        ``(nfiles, nfreq_coarse, nt_file // 8)`` uint8, memory-mapped. Each row is bit-packed like a
        data file's ``rfi_mask`` (bit i of byte j is sample 8j + i, set where the data are good), so
        a file's saved mask, or the old pipeline's ``rfimask.npy`` of the same files
        (:meth:`BonsaiRunReader.rfimask`), compares with it byte for byte. File i is line i of
        ``files.txt``."""
        return self._load('rfimask.npy')

    # ------------------------------------------------------------------------------------------
    #
    # Pirate's own.

    def coarse_snr(self, itree, masked=True):
        """The triggers, ``(nchunks, ndm_out, nt_out)`` float32.

        With ``masked=True`` (the default), the rows of the trigger mask are zero, as in bonsai, and
        the array is a new one in memory (400 MB for tree 0 of a 13-minute run). Otherwise the
        saved, unmasked triggers, memory-mapped (from ``snrmap.asdf``)."""
        a = _first_chunks(self._snrmap.coarse_snr(itree), self.nchunks, self._nchunks_run, 'snrmap.asdf')
        return np.where(self.trigger_mask(itree)[:, :, None], np.float32(0), a) if masked else a

    def trigger_mask(self, itree):
        """The trigger mask, ``(nchunks, ndm_out)`` bool, memory-mapped.

        True where it zeroes a row of ``coarse_snr``. False everywhere if the run has no trigger mask."""
        mask = self._load(f'mask_tree{itree}.npy')
        return np.zeros((self.nchunks, int(self._trees[itree].ndm_out)), dtype=bool) if (mask is None) else mask

    def omega(self, itree):
        """The running estimator's bin weights after each chunk, which give the next chunk's weights.

        ``(nchunks, nbins, N, P)`` float64, memory-mapped."""
        return self._load_bonsai(f'omega_tree{itree}.npy')

    def m(self, itree):
        """The running estimator's measured mean square of the unweighted output in each chunk.

        ``(nchunks, nbins, N, P)`` float64, memory-mapped."""
        return self._load_bonsai(f'm_tree{itree}.npy')

    def vhat(self, itree):
        """The running estimator's predicted variance ``(vhat^-, vhat^+)`` in each chunk.

        ``(nchunks, nbins, N, P, 2)`` float64, memory-mapped. Zero where it had no prediction."""
        return self._load_bonsai(f'vhat_tree{itree}.npy')

    def argmax_token(self, itree):
        """``(nchunks, ndm_out, nt_out)`` uint32, memory-mapped (from ``snrmap.asdf``)."""
        return _first_chunks(self._snrmap.argmax_token(itree), self.nchunks, self._nchunks_run, 'snrmap.asdf')

    def weights(self, itree):
        """``(nchunks, ndm_wt, N, P)`` float32, memory-mapped: the weights in force for each chunk."""
        return self._load_bonsai(f'weights_tree{itree}.npy')

    def nmsq(self, itree):
        """The variance of the SNR in each chunk, per weight element.

        ``(nchunks, ndm_wt, N, P)`` float32, memory-mapped. It is 1 if the weights are right. Leave out the
        zeros in averages: there, the weight is 0."""
        return self._load_or_raise(f'nmsq_tree{itree}.npy', self.has_nmsq,
                                   'BonsaiSnrmapWeights, and no ChimeDedisperser with normalized_mean_square: true')

    def v_nout(self):
        """The noise variances V [:, 0] and N_out [:, 1] at the end of each chunk.

        ``(nchunks, 2, nfreq)`` float32, memory-mapped, highest frequency first. V = 0 means that there is
        no estimate yet."""
        return self._load_or_raise('v_nout.npy', self.has_group_sums, 'CautiousSnrmapWeights')

    def group_sums(self):
        """The sums over groups of channels that a CautiousSnrmapWeights computes the weights from.

        ``(nchunks, nq, 256, nsteps)`` float32, memory-mapped (see the class docstring)."""
        return self._load_or_raise('group_sums.npy', self.has_group_sums, 'CautiousSnrmapWeights')

    def fits(self):
        """The spline fits of the run's chain (``manifest['fits']``).

        A list with one dict per transform that has such a fit, in the order of the chain. None if the run
        was made before they were recorded. The keys:

        - ``class_name``, and ``nfreq``, the number of channels that it works on. (With 1024 channels, it is the detrender inside the
          RFI removal.) Older runs don't have the key ``nfreq``;
        - ``failed_blocks`` -- the chunks in which a fit has failed, so that the transform has treated the chunk as masked. (In older
          runs, the classes GpuJointDetrender and WeightedJointDetrender did something else: see ``show_run``);
        - ``flagged_blocks`` -- the chunks in which the solver has not converged (not every such fit counts as failed);
        - ``floored_channels`` -- per chunk, the number of channels whose variance is below the lower limit that the fit's
          weights have. None if the transform has no such limit;
        - ``prelude_failed``, ``prelude_flagged`` -- the numbers of such blocks in the prelude."""
        return self.manifest.get('fits')

    def steady_it0(self, itree):
        """The first steady output time of each DM row of ``coarse_snr``.

        Counted from the start of the run in ``coarse_snr`` time samples (``ichunk * nt_out + it``).
        Before it, the row's sweeps reach back before the run, and its triggers are low artifacts.
        ``DedispersionPlan.compute_steady_state_it0()``."""
        return np.asarray(self.plan.compute_steady_state_it0(itree))

    def steady(self, itree):
        """Bool, ``(nchunks, ndm_out, nt_out)``: which triggers are steady (see :meth:`steady_it0`)."""
        tree = self._trees[itree]
        nt_out = int(tree.nt_out)
        t = np.arange(self.nchunks)[:, None, None] * nt_out + np.arange(nt_out)[None, None, :]
        return t >= self.steady_it0(itree)[None, :, None]

    def trigger_time(self, itree, ichunk, it):
        """The arrival time of a pulse at the bottom of the band, from its trigger's indices.

        The trigger is at time index 'it' of chunk 'ichunk' in tree 'itree', and the time is the centre of
        that coarse time cell. Works on arrays. (The profiles are anchored at their trailing edge,
        so a wide pulse's centre is a little earlier; :meth:`decode` gives the fine time.)

        In a tree with an early trigger, it is the arrival at the bottom of the tree's own band, which can be many seconds earlier.
        :meth:`decode` gives the time at the bottom of the full band for these trees too."""
        nt_out = int(self._trees[itree].nt_out)
        dt = self.nt_chunk / nt_out * self.dt_sample
        return self.t0 + (np.asarray(ichunk) * nt_out + np.asarray(it) + 0.5) * dt

    def trigger_dm(self, itree, idm):
        """The DM at the centre of coarse DM cell 'idm' of tree 'itree'. Works on arrays."""
        tree = self._trees[itree]
        return float(tree.dm_min) + (np.asarray(idm) + 0.5) * (float(tree.dm_max) - float(tree.dm_min)) / int(tree.ndm_out)

    def decode(self, itree, ichunk, idm, it):
        """The winning trial of one trigger, from its argmax token.

        A dict with ``dm``, ``time`` (the pulse centre's arrival at the bottom of the band, seconds
        after FPGA count 0), ``width`` (seconds), ``profile`` and the subband's ``freq_lo``,
        ``freq_hi`` (MHz)."""
        token = int(self.argmax_token(itree)[ichunk, idm, it])
        (fmin, fmax, tlo, thi, p) = self.plan.decode_argmax(token, itree, int(idm), int(it))
        (flo, fhi, dm, tsamp, wsamp) = self.plan.decode_argmax2(itree, fmin, fmax, tlo, thi, p)
        return {'dm': dm, 'time': self.t0 + (int(ichunk) * self.nt_chunk + tsamp) * self.dt_sample,
                'width': wsamp * self.dt_sample, 'profile': int(p), 'freq_lo': flo, 'freq_hi': fhi}

    def global_max(self, steady=True, masked=True):
        """The largest trigger of the run, over every tree.

        Only steady triggers are considered by default, and after the trigger mask unless
        ``masked=False``. A dict with ``snr``, ``tree``, ``chunk``, ``idm``, ``it``, and
        :meth:`decode`'s keys.

        None if no trigger is above zero (masked triggers are zero), for example a run without
        the prelude that is shorter than the running estimator's startup."""
        best = None
        for itree in range(self.ntrees):
            a = np.asarray(self.coarse_snr(itree, masked=masked))
            if steady:
                a = np.where(self.steady(itree), a, -np.inf)
            j = int(np.argmax(a))
            if (best is None) or (a.flat[j] > best[0]):
                best = (float(a.flat[j]), itree) + np.unravel_index(j, a.shape)
        (snr, itree, c, idm, it) = best
        if not (snr > 0):
            return None
        ret = {'snr': snr, 'tree': itree, 'chunk': int(c), 'idm': int(idm), 'it': int(it)}
        ret.update(self.decode(itree, c, idm, it))
        return ret
