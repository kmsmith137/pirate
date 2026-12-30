"""PythonGrouper method injections (+ re-export of the pybind11 class)."""

import numpy as np

import ksgpu
from ..pirate_pybind11 import PythonGrouper
from ..pirate_pybind11 import FrbEventList


@ksgpu.inject_methods(PythonGrouper)
class PythonGrouperInjections:
    """A GpuGrouperBase whose work is done in python, by a subclass.

    Subclass it, and implement one hook, ``_process_batch(batch)``, which returns the batch's
    events.

    PythonGrouper does the rest: it checks each batch against the plan, runs the hook on the
    caller's CUDA stream, waits for the GPU work that the hook queued, sets the event list's
    coverage, and hands the list to the sifter client or to ``get_events()``. It is
    synchronous: ``process_batch()`` returns once the list has been handed off. A python
    grouper runs in a grouper process (``pirate_frb run grouper``) or offline (``pirate_frb run
    offline_grouper``), not inside FrbServer.

    Constructor::

        PythonGrouper(plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None,
                      grouper_config=None)

    A subclass must call it from its own ``__init__`` (``super().__init__(...)``). The
    arguments are those of every grouper class (e.g. GpuBowtieGrouper):

    - ``plan`` (DedispersionPlan) -- the beam layout and tree shapes. A minimal plan is enough.
    - ``initial_chunk`` (int) -- the absolute index of chunk 0, i.e. each batch's
      ``ichunk_fpga_based - ichunk_zero_based``.
    - ``xmd`` (XEngineMetadata) -- required: ``create_events()`` converts events with it.
    - ``sifter_client`` (FrbSifterClient or None) -- if given, each list goes to
      ``sifter_client.send_events()``, and ``get_events()`` raises.
    - ``grouper_config`` (GrouperConfig or None) -- the grouper's type and params, available
      as ``self.grouper_config``; None means the plan's (``plan.config.grouper``). If the
      subclass has a ``validate_config()`` classmethod (see below), the constructor checks
      ``self.grouper_config`` with it.

    A grouper that holds events back (e.g. until it has seen the next chunk) sets
    ``self.flush_nchunks`` in its own constructor (see the attributes below).

    A grouper that is selected by its config (see ``make_grouper()``, and "Running a grouper
    process" in notes/grouper_interface.md) also follows the convention of every grouper
    class: its constructor takes ``(plan, cuda_device_id, initial_chunk=0, xmd=None,
    sifter_client=None, grouper_config=None)``, plus keyword-only runtime options if any, and
    it has a classmethod ``validate_config(grouper_config, plan=None)``, which checks a block of
    its type and raises if anything is wrong. Its type goes in ``GROUPER_CLASSES``
    (pirate_frb/make_grouper.py), or, for a class outside pirate_frb, is registered at runtime
    with ``register_grouper_class()``. ToyGrouper is the example.

    The hook, ``_process_batch(self, batch)``:

    - ``batch`` is an FrbSnrMap: one chunk of one batch of beams. ``batch.coarse_snr[itree]``
      and ``batch.argmax_token[itree]`` are cupy arrays of shape ``(beams_per_batch, ndm_out,
      nt_out)``, and ``batch.ichunk_zero_based``, ``batch.ichunk_fpga_based`` and
      ``batch.ibeam`` (the first beam's index) say which chunk and beams they hold. Calls come
      in order: chunk by chunk, and within a chunk, batch by batch.
    - The arrays are valid only during the call: copy anything you keep.
    - Queue GPU work on the current cupy stream, which is the caller's stream during the call.
      Don't switch devices.
    - Return exactly one tuple ``(events, coarse_snr_max)`` per call. ``events`` is an
      FrbEventList without coverage (e.g. from ``self.create_events()``, or
      ``FrbEventList()`` for none). ``coarse_snr_max`` is None, or a float array (numpy or
      cupy) of length ``beams_per_batch``: each beam's largest S/N, which the sifter receives.
      It must be None for all of a chunk's calls, or for none of them (a mix stops the
      grouper, since the sifter needs a value for every beam of a chunk, or for none).
      PythonGrouper sets the coverage: the call's absolute chunk, and the batch's beams.
    - A grouper that reports an event in a later call than its data's (e.g. once it has seen
      the next chunk) sets ``self.flush_nchunks``, so that ``flush()`` reports the rest.
    - An exception stops the grouper. It reaches the caller of ``process_batch()`` unchanged,
      and every later call raises a RuntimeError with its text.

    Example, one event per beam, at the beam's largest S/N in tree 0::

        class MaxGrouper(PythonGrouper):
            def _process_batch(self, batch):
                snr = batch.coarse_snr[0].reshape(self.beams_per_batch, -1)
                tok = batch.argmax_token[0].reshape(self.beams_per_batch, -1)
                nt = batch.coarse_snr[0].shape[2]
                ib = cupy.arange(self.beams_per_batch)
                i = snr.argmax(axis=1)
                events = self.create_events(batch.ichunk_zero_based, 0 * ib, batch.ibeam + ib,
                                            i // nt, i % nt, snr[ib, i], tok[ib, i])
                return events, None

        g = MaxGrouper(plan, cuda_device_id, initial_chunk, xmd)

    ToyGrouper is a fuller example.

    Attributes (read-only): those of GpuGrouperBase, plus

    - ``full_steady_ichunk`` (int) -- the smallest zero-based chunk from which every element
      of every tree is steady-state (see ``steady_state_mask()``).

    One attribute is writable, until the first ``process_batch()`` or ``flush()`` (later
    assignments raise):

    - ``flush_nchunks`` (int, >= 0) -- the number of chunks of zeros that ``flush()``
      processes: 0 (the default) for a grouper that decides each chunk as it arrives, more for
      one that holds events back.
    """
    # This class docstring (above) is the PythonGrouper docstring: the pybind11 binding sets
    # none (option 2 in notes/docstrings.md), since the class's interface is the python hook.

    # The pybind11 constructor, which __init__ below calls (the ksgpu.inject_methods
    # constructor-override pattern).
    _cpp_init = PythonGrouper.__init__

    def __init__(self, plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None, grouper_config=None):
        self._cpp_init(plan, cuda_device_id, initial_chunk, xmd, sifter_client, grouper_config)

        # A grouper that make_grouper() can select has a validate_config() classmethod (see the
        # class docstring); other subclasses (e.g. in tests) needn't.
        validate_config = getattr(type(self), 'validate_config', None)
        if validate_config is not None:
            validate_config(self.grouper_config, plan)

    def _process_batch(self, batch):
        # The hook (see the class docstring). Subclasses override it.
        raise NotImplementedError(f'{type(self).__name__}: a PythonGrouper subclass must implement '
                                  f'_process_batch(batch)')

    def _run_hook(self, batch, stream_ptr):
        # Called from C++ (the binding's trampoline, inside process_batch()), with the GIL.
        # Runs the hook on the caller's stream, checks what it returns, and returns the list
        # with coverage. The C++ side then synchronizes the stream and hands the list off.
        import cupy as cp

        # The caller selects the device (FrbGrouperServer's context manager, or the offline driver),
        # so this checks rather than switches: switching here would change the caller's device.
        dev = cp.cuda.runtime.getDevice()
        if dev != self.cuda_device_id:
            raise RuntimeError(f'{type(self).__name__}.process_batch(): the current CUDA device is {dev}, but the'
                               f' grouper is on device {self.cuda_device_id}. Select it first, e.g. with'
                               f' cupy.cuda.Device({self.cuda_device_id}).use()')

        name = f'{type(self).__name__}._process_batch()'
        bpb = self.beams_per_batch

        # Everything that may touch the GPU runs with the caller's stream current, including the
        # device-to-host copy of a cupy coarse_snr_max.
        with cp.cuda.ExternalStream(stream_ptr, self.cuda_device_id):
            ret = self._process_batch(batch)

            if not (isinstance(ret, tuple) and (len(ret) == 2)):
                raise TypeError(f'{name} must return a tuple (events, coarse_snr_max), got {type(ret).__name__}')

            (events, coarse_snr_max) = ret

            if not isinstance(events, FrbEventList):
                raise TypeError(f'{name}: the events must be an FrbEventList, got {type(events).__name__}')
            if events.has_coverage():
                raise ValueError(f'{name}: the FrbEventList must have no coverage (PythonGrouper sets it)')

            if coarse_snr_max is not None:
                if isinstance(coarse_snr_max, cp.ndarray):
                    coarse_snr_max = coarse_snr_max.get()
                a = np.asarray(coarse_snr_max)
                if (a.shape != (bpb,)) or (a.dtype.kind != 'f'):
                    raise ValueError(f'{name}: coarse_snr_max must be None, or a float array of shape ({bpb},)'
                                     f' (beams_per_batch), got dtype {a.dtype} and shape {a.shape}')
                coarse_snr_max = np.ascontiguousarray(a, dtype=np.float64)

        # A shallow copy, so that the hook's own list is left without coverage.
        events = events.without_coverage()
        events.set_coverage(batch.ichunk_fpga_based, batch.ibeam, batch.ibeam + bpb, coarse_snr_max)
        return events

    def create_events(self, ichunk, itrees, ibeams, idm, itime, snr, argmax_token):
        """Build an FrbEventList from arrays of (tree, beam, dm, time, argmax token) data.

        A grouper finds peaks at index quadruples (itree, ibeam, idm, itime), and needs to
        translate them into physical quantities (DM, time, etc.) before sending events to the
        sifter. create_events() does this by decoding the argmax tokens, with
        ``FrbEventList.from_dedisperser_output()`` (which calls the plan's decoders): the
        per-event dm, arrival time, intrinsic width, and frequency subband are the fine-grained
        "winning" trial parameters, not coarse-pixel centers. This includes subtleties like
        early triggers: arrival times are extrapolated to the lowest frequency of the full
        band, so they can lie outside the chunk's time window -- in the future (early
        triggers), or slightly before the chunk start (finite peak-finder kernel widths shift
        the estimated pulse-center time earlier than the detection sample). For more info,
        see notes/grouper_interface.md, and/or the dedispersion tex notes.

        The per-event arrays (itrees, ibeams, idm, itime, snr, argmax_token) must all be 1-d
        arrays of the same length -- one event per element. Each may be a cupy array (copied to
        the host on the current cupy stream) or a numpy array (e.g. from a grouper that works on
        the CPU). The 'argmax_token' values are the argmax tokens of the selected peaks, which
        the caller gathers from the batch during the hook. Indices and tokens are bounds-checked
        on the host as a side effect of decoding.

        Parameters
        ----------
        ichunk : int
            Zero-based time-chunk index of the events' data (``batch.ichunk_zero_based`` for
            events from the current batch). create_events() adds ``initial_chunk`` when it
            computes the arrival time.
        itrees : numpy.ndarray or cupy.ndarray
            Per-event dedispersion-tree index.
        ibeams : numpy.ndarray or cupy.ndarray
            Per-event global beam index (``batch.ibeam`` + the index within the batch).
        idm : numpy.ndarray or cupy.ndarray
            Per-event index along the selected tree's output DM axis.
        itime : numpy.ndarray or cupy.ndarray
            Per-event index along the selected tree's output time axis.
        snr : numpy.ndarray or cupy.ndarray
            Per-event SNR.
        argmax_token : numpy.ndarray or cupy.ndarray
            Per-event argmax token (uint32), gathered by the caller from
            batch.argmax_token[itree][ibeam - batch.ibeam, idm, itime] during the hook.

        Returns
        -------
        FrbEventList
            The events translated into physical units (beam id, absolute FPGA timestamp, DM,
            SNR, width, frequency subband), with no coverage (the hook returns it as is).
            Per-event timestamps may lie before or after the chunk's FPGA window (see above),
            but negative absolute timestamps (possible in the earliest chunks, where events are
            warmup artifacts anyway) are clamped to zero. rfi_prob is a placeholder (= 0, not
            measured by the grouper).
        """
        import cupy as cp

        cname = f'{type(self).__name__}.create_events'

        if not isinstance(ichunk, (int, np.integer)):
            raise TypeError(f'{cname}: ichunk must be an int, got {type(ichunk).__name__}')
        if ichunk < 0:
            raise ValueError(f'{cname}: ichunk must be >= 0 (got {ichunk})')

        named = dict(itrees=itrees, ibeams=ibeams, idm=idm, itime=itime, snr=snr, argmax_token=argmax_token)
        for name, a in named.items():
            if not isinstance(a, (np.ndarray, cp.ndarray)):
                raise TypeError(f'{cname}: {name!r} must be a numpy or cupy array, got {type(a).__name__}')
            if a.ndim != 1:
                raise ValueError(f'{cname}: {name!r} must be 1-d (one event per element), got shape {a.shape}')
        shapes = {name: a.shape for name, a in named.items()}
        if len(set(shapes.values())) != 1:
            raise ValueError(f'{cname}: itrees/ibeams/idm/itime/snr/argmax_token must all have the same'
                             f' shape, got {shapes}')

        # The conversion runs on the CPU (for these tiny arrays, a GPU kernel launch would cost
        # more than the CPU compute), so the cupy arrays are copied to the host first.
        # cp.asnumpy() passes numpy arrays through.
        itree_h, ibeam_h, idm_h, itime_h, argmax_token_h = \
            (cp.asnumpy(a).astype(np.int64) for a in (itrees, ibeams, idm, itime, argmax_token))
        snr_h = cp.asnumpy(snr).astype(np.float64)

        # Global time column of each event (from_dedisperser_output() splits it back into
        # chunk and column).
        it = int(ichunk) * self._nt_out()[itree_h] + itime_h

        return FrbEventList.from_dedisperser_output(
            self.plan, self.xmd, self.initial_chunk,
            itree_h, ibeam_h, idm_h, it, argmax_token_h.astype(np.uint32), snr_h)

    def steady_state_mask(self, itree, ichunk):
        """Return a mask of the steady-state outputs of one tree, in one chunk.

        The mask is a cupy bool array of shape (ndm_out, nt_out), for tree 'itree' and zero-based
        chunk 'ichunk'. It is True where the output element (ichunk, idm, it) is steady-state, i.e.
        unaffected by the zero-padding before the start of the acquisition: ``ichunk * nt_out +
        it >= plan.compute_steady_state_it0(itree)[idm]``. It doesn't depend on the beam.

        Computed on the GPU, on the current cupy stream, with no host<->GPU copies after the
        first call -- cheap enough to call once per tree per chunk. Intended for masking
        per-chunk statistics, e.g. ``GpuGrouperHistogram.add_tree(..., mask=...)``. For
        ``ichunk >= full_steady_ichunk`` the mask is all True, and a caller may skip it.
        """
        import cupy as cp
        it0 = self._steady_state_tables()[0]
        nt_out = int(self._nt_out()[itree])
        min_it = it0[itree] - ichunk * nt_out
        return cp.arange(nt_out)[None, :] >= min_it[:, None]

    @property
    def full_steady_ichunk(self):
        return self._steady_state_tables()[1]

    def _nt_out(self):
        # Per-tree nt_out, as an int64 numpy array (computed once).
        if getattr(self, '_nt_out_cache', None) is None:
            self._nt_out_cache = np.array([t.nt_out for t in self.plan.trees], dtype=np.int64)
        return self._nt_out_cache

    def _steady_state_tables(self):
        # Returns (steady_state_it0, full_steady_ichunk), computed on first use: per tree, the
        # plan's compute_steady_state_it0() as a cupy array on the grouper's device (it is used
        # on the GPU once per tree per chunk), and the smallest chunk from which every element
        # of every tree is steady-state. For tree i, a whole chunk is steady once
        # ichunk * nt_out[i] >= max(it0[i]), i.e. ichunk >= ceil(max(it0[i]) / nt_out[i]).
        if getattr(self, '_steady_state_cache', None) is None:
            import cupy as cp
            nt_out = self._nt_out()
            it0 = [np.asarray(self.plan.compute_steady_state_it0(i)) for i in range(self.ntrees)]
            with cp.cuda.Device(self.cuda_device_id):
                it0_gpu = [cp.asarray(a) for a in it0]
            full = max(((int(a.max()) + int(nt_out[i]) - 1) // int(nt_out[i]) for i, a in enumerate(it0)), default=0)
            self._steady_state_cache = (it0_gpu, full)
        return self._steady_state_cache
