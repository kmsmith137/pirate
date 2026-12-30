"""FrbGrouperServer method injections, plus re-export of the pybind11 class."""

from contextlib import ExitStack

import ksgpu
from ..pirate_pybind11 import FrbGrouperServer
from ..utils import atomic_print


@ksgpu.inject_methods(FrbGrouperServer)
class FrbGrouperServerInjections:
    """The FrbGrouperServer manages pirate-grouper communication (from the grouper side).

    It receives an FrbServer's S/N maps over CUDA IPC, and feeds them to a grouper. A grouper
    process (``pirate_frb run grouper``) is a few lines around it.

    Constructor::

        g = pirate_frb.rpc.FrbGrouperServer(ip_addr, restore_cuda_device)

    where:

    - ``ip_addr`` (str) is the grouper's own ``ip:port`` listen address (e.g.
      '127.0.0.1:7000'); the producer (an FrbServer running pirate) connects to it and
      hands off the GpuDedisperser's ring buffer of SNR maps over CUDA IPC. Use the
      object as a context manager (see below).

    - ``restore_cuda_device`` (bool): if True, the context manager switches back to the
      caller's cuda device on exit. This is "cleaner" but has a hidden footgun: it can
      allocate GPU memory on the caller's device, which can lead to confusing
      out-of-memory errors on shutdown paths. In contexts such as the grouper, where
      the intent is to use one gpu throughout, False is recommended.

    Usage::

        with pirate_frb.rpc.FrbGrouperServer('127.0.0.1:7000', restore_cuda_device=False) as g:
            grouper = make_grouper(GrouperConfig('toy', 9.0), g.dedispersion_plan, g.cuda_device_id,
                                   g.initial_chunk, g.xengine_metadata, sifter_client)
            n = g.run(grouper)     # returns when the producer disconnects

    The context manager blocks until the producer connects and its handshake is processed,
    then pins the thread to the GPU's CPUs and selects the GPU (``cuda_device_id``) for cupy:
    don't touch the GPU before entering it. ``run()`` then feeds the producer's batches to
    the grouper (any GpuGrouperBase: GpuBowtieGrouper, or a PythonGrouper subclass such as
    ToyGrouper).

    Attributes (all read-only):

    - ``is_stopped`` (bool) -- whether the grouper is in the stopped state.
    - ``cuda_device_id`` (int) -- CUDA device where the IPC-mapped outputs live.
    - ``dtype`` (numpy.dtype) -- data type of the coarse_snr arrays.
    - ``nt_in`` (int) -- input time samples per time chunk.
    - ``total_beams`` (int) -- total beams per chunk (= beams_per_gpu).
    - ``beams_per_batch`` (int) -- beams per output batch.
    - ``nbatches`` (int) -- beam-batches per chunk (= total_beams / beams_per_batch); producer ``seq_id = ichunk*nbatches + ibatch``.
    - ``num_batch_slots`` (int) -- output ring-buffer depth; leading beam axis = ``num_batch_slots*beams_per_batch`` (may exceed total_beams, i.e. span time chunks).
    - ``initial_chunk`` (int) -- chunk index of the producer's first output vs FPGA seq 0 (sets FrbSnrMap.ichunk_fpga_based).
    - ``ntrees`` (int) -- number of dedispersion trees.
    - ``ndm_out`` (list of int) -- per-tree output DM-channel counts (length ntrees).
    - ``nt_out`` (list of int) -- per-tree output time-sample counts (length ntrees).
    - ``dedispersion_config`` (DedispersionConfig) -- producer's dedispersion config (from the handshake).
    - ``dedispersion_plan`` (DedispersionPlan) -- producer's dedispersion plan, rebuilt from
      the two handshake yamls by ``DedispersionPlan.from_yaml_string()``. A
      "minimal" (GPU-less) plan, and the plan to build the grouper with. It decodes the
      producer's argmax tokens on its own (each token records its kernel's Dcore).
    - ``xengine_metadata`` (XEngineMetadata) -- X-engine metadata (from the handshake).
    - ``xengine_metadata_yaml_string`` (str) -- X-engine metadata as a YAML string.
    - ``dedispersion_config_yaml_string`` (str) -- dedispersion config as a YAML string.
    - ``dedispersion_plan_yaml_string`` (str) -- dedispersion plan as a YAML string.
    - ``grouper_ip_addr`` (str) -- the grouper's own listen address (``ip:port``), set at construction.
    - ``search_ip_addr`` (str) -- producer FrbServer's FrbSearch RPC endpoint (``ip:port``), from the handshake.

    The Python context manager also attaches (available inside the ``with`` block):

    - ``xengine_yaml`` (dict) -- parsed X-engine metadata (from xengine_metadata_yaml_string).
    - ``dedispersion_config_yaml`` (dict) -- parsed dedispersion config.
    - ``dedispersion_plan_yaml`` (dict) -- parsed dedispersion plan.
    """
    # This class docstring (above) is the FrbGrouperServer docstring: the pybind11 binding
    # deliberately sets none, and ksgpu.inject_methods copies this one onto the class
    # (option 2 in notes/docstrings.md). It's kept here, next to the context-manager
    # code that is FrbGrouperServer's primary Python interface.

    # Save the pybind11 C++ constructor so the Python __init__ below can call it
    # (the ksgpu.inject_methods constructor-override pattern). Storing the extra
    # attribute in __init__ relies on py::dynamic_attr() on the C++ class.
    _cpp_init = FrbGrouperServer.__init__

    def __init__(self, ip_addr, restore_cuda_device):
        # restore_cuda_device is documented in the class docstring; read in __enter__.
        self._cpp_init(ip_addr)
        self.restore_cuda_device = bool(restore_cuda_device)

    def __enter__(self):
        import cupy as cp
        from ..Hardware import Hardware
        from ..utils import ThreadAffinity

        # If anything below raises, the caller's 'with' will NOT run __exit__, so
        # we undo it here and re-raise. _open() itself is INSIDE the try: if it
        # raises (Ctrl-C while waiting for the producer, port already in use,
        # handshake error), the grouper may already be listening with its send
        # thread running, and without the _close() it would linger until garbage
        # collection whenever the object outlives the with-statement (e.g.
        # 'g = FrbGrouperServer(addr, restore_cuda_device=False)' followed by 'with g:').
        try:
            # Blocks until the client connects and the handshake is processed.
            self._open()

            # The handshake yaml strings are not YAML::Node-wrapped in pybind; parse
            # the wire strings into Python objects and attach them as attributes
            # (py::dynamic_attr() on the C++ class enables setting these). The strings
            # are only populated after the handshake, so this must follow self._open().
            import yaml
            self.xengine_yaml = yaml.safe_load(self.xengine_metadata_yaml_string)
            self.dedispersion_config_yaml = yaml.safe_load(self.dedispersion_config_yaml_string)
            self.dedispersion_plan_yaml = yaml.safe_load(self.dedispersion_plan_yaml_string)

            # The IPC-mapped output arrays live on cuda_device_id (known after the
            # handshake). For the duration of the 'with' block, pin this thread to
            # the vcpus local to that GPU and select the device, so the consumer's
            # cupy work runs on the right device with good CPU locality. The affinity
            # is always entered via the ExitStack and undone in __exit__.
            vcpu_list = Hardware().vcpu_list_from_gpu(self.cuda_device_id)
            atomic_print(f"FrbGrouperServer: pinning thread to vcpu_list={vcpu_list} and selecting "
                         f"cuda_device_id={self.cuda_device_id}")
            self._exit_stack = ExitStack()
            self._exit_stack.enter_context(ThreadAffinity(vcpu_list))

            # Device selection. The two branches differ only in what happens on exit:
            # the cp.cuda.Device context manager restores the previous device, which is
            # a cudaSetDevice() that CREATES that device's cuda context (~430 MiB) if it
            # has none -- this is the restore_cuda_device=True OOM footgun from the
            # class docstring. .use() switches permanently and never touches the
            # previous device.
            if self.restore_cuda_device:
                self._exit_stack.enter_context(cp.cuda.Device(self.cuda_device_id))
            else:
                cp.cuda.Device(self.cuda_device_id).use()
        except BaseException:
            # Mirror __exit__: ensure close() runs even if the ExitStack unwind raises.
            try:
                es = getattr(self, "_exit_stack", None)
                if es is not None:
                    self._exit_stack = None
                    es.close()
            finally:
                self._close()
            raise
        return self

    def __exit__(self, *exc):
        # Undo whatever __enter__ pushed onto the ExitStack (ThreadAffinity, plus the
        # cuda.Device context iff restore_cuda_device=True), then close the grouper.
        # try/finally so close() always runs. If restoring the device raises (see the
        # restore_cuda_device note in the class docstring), that error propagates to
        # the caller -- it is not suppressed here.
        try:
            es = getattr(self, "_exit_stack", None)
            if es is not None:
                self._exit_stack = None
                es.close()
        finally:
            self._close()
        return False
