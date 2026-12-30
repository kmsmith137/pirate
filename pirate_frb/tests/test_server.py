"""
End-to-end server test: FakeXEngine -> FrbServer -> GpuDedisperser -> grouper.

Random AssembledFrames are sent over the loopback network to an FrbServer, which
dequantizes + dedisperses them on the GPU, and feeds its grouper. Each run draws one
of the FrbServer's two grouper modes, with equal odds:

  - 'external': the FrbServer hands its SNR maps to an FrbGrouperServer over CUDA IPC (a
    GpuExternalGrouper). Like 'test --dd', this compares GPU SNR maps against a CPU
    reference, but end-to-end: the same frames are fed through a
    ReferenceDequantizationKernel + ReferenceDedisperser in the test process. The
    per-(chunk, batch, tree) coarse SNR and argmax token arrays (coarse_snr,
    argmax_token) are compared the same way GpuDedisperser::test_one() compares its
    GPU/CPU outputs.

  - 'bowtie': the FrbServer runs a GpuBowtieGrouper in-process, whose events go
    through an FrbSifterClient to a recording sifter in the test process
    (tests/utils.py: SifterServer). These are plumbing checks: the configuration,
    one message per chunk in chunk order, its coverage, the events' beam ids and
    S/N threshold, coarse_snr_max (one value per beam, at least the S/N of the
    beam's events), and shutdown. Events aren't compared against a reference: the
    reference dedisperser matches the GPU only within a tolerance, so events near
    threshold could legitimately differ. 'test --gbg' and 'test --dd' cover the
    bowtie itself. The grouper has a low snr_threshold, so that the noise
    produces events.

Process layout (external mode): CUDA IPC does not allow opening a memory handle in the process
that exported it (cudaIpcOpenMemHandle fails on a same-process handle), so the
grouper consumer runs in a CHILD process (multiprocessing 'spawn' -- fork is
unsafe once the parent has touched CUDA). The child runs a small PythonGrouper
(_ServGrouper) through FrbGrouperServer.run(), as 'pirate_frb run grouper' does; the
grouper host-copies the SNR maps, and ships them to the parent over a
multiprocessing.Queue. The parent does everything else, single-threaded. At the
end, the parent stops the server, and checks that the child's FrbGrouperServer.run()
returned normally, after every batch.

Sequencing subtleties (see also the Receiver's 2-chunk assembly window,
Receiver.hpp): chunk c only becomes fully assembled -- and hence dedispersed --
once data from chunk c+2 arrives at each Receiver. The parent therefore
interleaves "send chunk c" with "compare chunk c-2", and finishes by sending 2
junk chunks to flush the last 2 real chunks. In external mode, peak-finding
weights are randomized ONCE, in the window after the FrbServer publishes its
dedisperser (which happens once chunk 0's data has arrived) but before anything
is assembled (which requires chunk 2's data) -- so the fill cannot race the
dedispersion kernels. In bowtie mode, the analytic weights stay, so that coarse_snr
is an S/N.

Run via: python -m pirate_frb test --serv
"""

import os
import queue as _queue
import random
import secrets
import shutil
import time
import multiprocessing
from collections import Counter

import ksgpu
import numpy as np

from ..core import (
    AssembledFrameAllocator,
    BumpAllocator,
    CudaStreamPool,
    FakeXEngine,
    FileWriter,
    Receiver,
    SimulatedFrameFactory,
    SlabAllocator,
    XEngineMetadata,
)
from ..pirate_pybind11 import (
    DedispersionConfig,
    DedispersionPlan,
    FrbServer,
    GpuDedisperser,
    ReferenceDedisperser,
    ReferenceDequantizationKernel,
    constants,
    peak_finding_test_tolerance,
)
from ..Hardware import Hardware
from ..kernels import PythonGrouper
from ..make_grouper import make_grouper
from ..rpc import FrbEventList, FrbGrouperClient, FrbSifterClient
from ..utils import ThreadAffinity
from .test_decode_argmax import check_batch_decode, check_frb_event_list
from .grouper_utils import encode_token
from .utils import make_random_subscale_config, pick_receiver_worker_counts, SifterServer
from ..utils import atomic_print


def _corner_events(plan):
    """A few well-formed (itree, token, idm, itime) events per tree of 'plan'.

    They are inputs for test_decode_argmax.check_batch_decode() and check_frb_event_list().

    The token m=0/mu=0/p=0/t=0 with Dcore field c = 1 (Dcore = 1, which is legal in any tree;
    see PeakFindingKernel.hpp) is always valid, and the (idm, itime) corners exercise the index
    arithmetic. Any valid input works -- this tests the vectorized wrapper (packing order, index
    bookkeeping), not the decode itself, which '--amax' covers exhaustively.
    """
    trees = plan.trees
    return [(it, encode_token(dcore=1), idm, ito)
            for it in range(plan.ntrees)
            for idm in (0, trees[it].ndm_out - 1)
            for ito in (0, trees[it].nt_out - 1)]


def _gather_peaks(snrmap):
    """The peak of coarse_snr for each tree and each beam of one batch, gathered on the GPU.

    The peak is the (dm, time) argmax of coarse_snr, with the argmax token there.

    Must be called while 'snrmap' is valid (during the grouper's hook). Returns cupy arrays
    (itrees, ibeams, idm, itime, snr, argmax_token) in the form PythonGrouper.create_events()
    takes, one event per (tree, beam), with global beam indices.
    """
    import cupy as cp

    beam0 = snrmap.ibeam
    cols = ([], [], [], [], [], [])

    for itree, (coarse_snr, argmax_token) in enumerate(zip(snrmap.coarse_snr, snrmap.argmax_token)):
        bpb, ndm, nt = coarse_snr.shape
        flat_coarse_snr = coarse_snr.reshape(bpb, ndm * nt)
        iflat = flat_coarse_snr.argmax(axis=1)
        ib = cp.arange(bpb)
        vals = (cp.full(bpb, itree, dtype=cp.int64),
                beam0 + cp.arange(bpb, dtype=cp.int64),
                iflat // nt,
                iflat % nt,
                flat_coarse_snr[ib, iflat].astype(cp.float32),
                argmax_token.reshape(bpb, ndm * nt)[ib, iflat])
        for c, v in zip(cols, vals):
            c.append(v)

    return tuple(cp.concatenate(c) for c in cols)


def _check_create_events(g, ichunk, peaks):
    """Decode real producer argmax tokens through PythonGrouper.create_events().

    This is the production event path of a python grouper. Checks that it returns one event per
    input, with finite values. 'g' is the grouper, and 'peaks' is the output of _gather_peaks()."""

    import numpy as np

    itrees = peaks[0]
    ev = g.create_events(ichunk, *peaks)

    ev.check()
    assert ev.size == itrees.size, (ev.size, itrees.size)
    assert (ev.tree_indices == itrees.get()).all()
    for name in ('dms', 'snrs', 'widths_ms', 'subband_freqs_lo_MHz', 'subband_freqs_hi_MHz'):
        assert np.isfinite(getattr(ev, name)).all(), name
    assert (ev.subband_freqs_lo_MHz < ev.subband_freqs_hi_MHz).all()
    assert (ev.dms >= 0).all() and (ev.widths_ms > 0).all()


class _ServGrouper(PythonGrouper):
    """The grouper of the external-mode child, which ships its input arrays to the parent.

    For each batch, it host-copies the per-tree arrays and sends them to the parent, as ('out',
    ichunk, ibatch, coarse_snr, argmax_token), if ichunk < nchunks (later chunks, if any, are junk).
    One batch also goes through create_events(). It makes no events."""

    def __init__(self, fg, nchunks, out_queue):
        super().__init__(fg.dedispersion_plan, fg.cuda_device_id, fg.initial_chunk, fg.xengine_metadata)
        self.nchunks = nchunks
        self.out_queue = out_queue

    def _process_batch(self, batch):
        import cupy as cp

        ichunk = batch.ichunk_zero_based
        ibatch = batch.ibeam // self.beams_per_batch

        if ichunk < self.nchunks:
            gpu_coarse_snr = [cp.asnumpy(a) for a in batch.coarse_snr]
            gpu_argmax_token = [cp.asnumpy(a) for a in batch.argmax_token]
            if (ichunk == self.nchunks - 1) and (ibatch == 0):
                _check_create_events(self, ichunk, _gather_peaks(batch))
            self.out_queue.put(('out', ichunk, ibatch, gpu_coarse_snr, gpu_argmax_token))

        return FrbEventList(), None


def _grouper_child_main(grouper_addr, nchunks, out_queue):
    """Child-process main: a grouper process.

    Blocks in FrbGrouperServer.__enter__ until the producer (FrbServer) completes the
    handshake, then runs a _ServGrouper through FrbGrouperServer.run(), until the
    parent stops the server. Runs in a separate process because CUDA IPC cannot
    map a same-process handle (see module docstring). All messages are tuples
    whose first element is a tag: ('handshake', ...), ('out', ...),
    ('done', nbatches), or ('error', traceback_str).
    """
    # Ignore SIGINT: on Ctrl-C the whole process group gets it, but the parent
    # must orchestrate this child's shutdown (stop the server first, which ends
    # our FrbGrouperServer.run()). Tearing ourselves down on SIGINT would close the
    # grouper stream while the server is still running, which the server would
    # report as an unexpected disconnect.
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        from pirate_frb.rpc import FrbGrouperServer

        # restore_cuda_device=False: this child process is a dedicated grouper
        # (same situation as 'run grouper'; see FrbGrouperServer docstring).
        with FrbGrouperServer(grouper_addr, restore_cuda_device=False) as fg:
            # The plan the grouper rebuilt from the handshake yamls, which create_events()
            # (the production event path) decodes with. Checked through its batch decoders,
            # and through FrbEventList.from_dedisperser_output() with the handshake metadata.
            # Checked before the first message: a failure here then reaches the parent as
            # ('error', traceback) on its very first queue read, rather than racing the
            # server's "grouper Session stream closed unexpectedly".
            assert fg.dedispersion_plan.ntrees == fg.ntrees
            corner_events = _corner_events(fg.dedispersion_plan)
            check_batch_decode(fg.dedispersion_plan, corner_events)
            check_frb_event_list(fg.dedispersion_plan, fg.xengine_metadata, fg.initial_chunk,
                                 corner_events)
            out_queue.put(('handshake', fg.nbatches, fg.initial_chunk, fg.ntrees))

            # Returns when the parent stops the server (the producer disconnects).
            n = fg.run(_ServGrouper(fg, nchunks, out_queue))
        out_queue.put(('done', n))
    except BaseException:
        import traceback
        out_queue.put(('error', traceback.format_exc()))


class ServerTester:
    """Drives one end-to-end FakeXEngine -> FrbServer -> grouper test (see module docstring).

    Use as a context manager: __init__ picks random params (no side effects),
    __enter__ creates /dev/shm subdirs and builds/starts everything, __exit__
    stops everything and rmtree's. run() executes the send/compare phases.
    """

    # ---- Construction + lifecycle ----

    @staticmethod
    def _random_params():
        """Return one random subscale config (a plain dict).

        Config-first, like
        test --net (see tests/utils.py); no_dedispersion/pacing are never used
        here, and there is always a grouper: 'mode' is 'external' or 'bowtie'
        (see module docstring), with equal odds.

        FrbServer builds its dedisperser with nbatches_out = 2*num_active_batches,
        so the output ring often holds more batches than one chunk has, and spans
        time chunks (always, for a one-beam config). 'dev coverage --config'
        reports how often the draw reaches both cases.
        """
        mode = random.choice(['external', 'bowtie'])
        bowtie = (mode == 'bowtie')
        # In external mode, the config has a bowtie grouper half the time, so that the handshake
        # carries a 'grouper:' block (which the grouper process doesn't use here).
        config = make_random_subscale_config(bowtie=(bowtie or (random.random() < 0.5)), low_threshold=bowtie)
        total_nfreq = sum(config.zone_nfreq)
        num_receivers, nworkers = pick_receiver_worker_counts(total_nfreq)
        nab = config.num_active_batches

        return dict(
            mode                   = mode,
            config                 = config,
            num_receivers          = num_receivers,
            nworkers               = nworkers,
            time_samples_per_chunk = config.time_samples_per_chunk,
            nbeams                 = config.beams_per_gpu,
            total_nfreq            = total_nfreq,
            base_beam_id           = random.randint(0, 10000),
            # Weight-ring depth, randomized as in 'test --dd': uniform in
            # [nstreams, 2*nbatches_out) with nbatches_out = 2*nab (FrbServer-fixed).
            nbatches_wt            = random.randint(nab, 4*nab - 1),
            # Number of real (verified) data chunks. >= 5 guarantees the weight
            # ring wraps (nchunks*nbatches > nbatches_wt, since nbatches >= nab).
            nchunks                = random.randint(6, 12),
            # Initial time-chunk index (chunk-aligned start; workers all begin
            # at minichunk c0*mpc, so FrbServer's initial_chunk == c0).
            c0                     = random.randint(0, 1000),
            # Distinct port ranges from test --net, in case both run in one process.
            # (grouper_port is used in external mode. In bowtie mode, the sifter
            # picks a free port.)
            data_base_port         = 5100,
            rpc_port               = 6100,
            grouper_port           = 7100,
            ringbuf_nchunks        = random.randint(16, 32),
            num_ssd_threads        = random.randint(1, 3),
            num_nfs_threads        = random.randint(1, 3),
        )

    def __init__(self):
        self.p = ServerTester._random_params()
        self.run_id = secrets.token_hex(8)
        self.ssd_dir = f"/dev/shm/pirate_test_server_ssd_{self.run_id}"
        self.nfs_dir = f"/dev/shm/pirate_test_server_nfs_{self.run_id}"

        # Derived geometry (used throughout).
        p = self.p
        self.B        = p['config'].beams_per_batch
        self.nbatches = p['nbeams'] // self.B
        self.mpc      = p['time_samples_per_chunk'] // 256
        self.c0       = p['c0']
        self.nbw      = p['nbatches_wt']
        self.nchunks  = p['nchunks']
        self.mode     = p['mode']

        # Filled by __enter__ / run(); listed so __exit__ can blindly None-check.
        self.receivers   = None
        self.file_writer = None
        self.server      = None
        self.grouper_client = None   # external mode
        self.child       = None      # external mode
        self.queue       = None      # external mode
        self.sifter_server = None    # bowtie mode
        self.sifter_client = None    # bowtie mode
        self.nevents     = 0         # bowtie mode: events received by the sifter
        self.xmd         = None
        self.fxe         = None
        self.factory     = None
        self.framesets   = {}     # absolute chunk index -> AssembledFrameSet
        # Reference-side state (built in _setup_reference).
        self.wt          = None
        self.rdd         = None
        self.rdqk        = None
        self.pf_kernels  = None
        self.pf_tmp      = None
        self.dq_out      = None
        self.eps         = None
        self.ntrees      = None

    def __enter__(self):
        os.makedirs(self.ssd_dir, exist_ok=True)
        os.makedirs(self.nfs_dir, exist_ok=True)
        try:
            if self.mode == 'bowtie':
                # The sifter, and the FrbServer's client (which the test owns, and
                # close()s after stopping the server, as run_server does).
                self.sifter_server = SifterServer().__enter__()
                self.sifter_client = FrbSifterClient(self.sifter_server.addr)
                self.sifter_client.ping()
            self._build_server()
            if self.mode == 'external':
                self._spawn_grouper_child()
                # Ping the grouper before start(): this both fails fast if it's not
                # coming up and (unlike run_server, where the grouper is already
                # running) WAITS for the freshly-spawned child to import cupy + bind.
                # A generous timeout, since the server's later reconnect (from its
                # GpuExternalGrouper, once data has arrived) is only bounded at 2s.
                self.grouper_client.ping(timeout_ms=60000)
            self.server.start()
            # The Receivers start listening asynchronously. FakeXEngine's lazy
            # connect throws on ECONNREFUSED, so wait here until every Receiver
            # is accepting before any minichunk can be sent.
            for r in self.receivers:
                self._wait_until_listening(r)
            self._build_client()
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if self.fxe is not None:
                self.fxe.stop()
            if self.server is not None:
                # Stop the server before the child disconnects: the stop cascades
                # into the server's GpuExternalGrouper, which marks itself stopped
                # before cancelling the grouper Session, so its receive thread exits
                # quietly instead of reporting the child's disconnect as unexpected.
                # The cancelled Session is what ends the child's FrbGrouperServer.run().
                self.server.stop()
            if self.sifter_client is not None:
                # After server.stop(), whose clean stop doesn't reach the client:
                # close() delivers any queued messages, then stops the client.
                self.sifter_client.close()
            if self.child is not None:
                # Clean shutdown returns promptly; the terminate() is a fallback
                # for a child wedged in a C++ wait (e.g. grouper never connected).
                self.child.join(timeout=constants.default_shutdown_timeout_sec)
                if self.child.is_alive():
                    self.child.terminate()
                    self.child.join(timeout=constants.default_shutdown_timeout_sec)
            if self.factory is not None:
                self.factory.stop()
            if self.server is not None:
                # If the server error-stopped during the test, the stop()
                # above was a no-op (first-stop-wins) and this rethrows the
                # server's saved root-cause exception, chaining onto any
                # in-flight test exception. After a clean stop it's a no-op.
                # Deliberately LAST in this try block, so a raise here cannot
                # skip the grouper-child release sequencing above.
                self.server.poll_from_python(timeout_ms=0)
        finally:
            if self.sifter_server is not None:
                # Drop the server and the client first (see the SifterServer docstring).
                self.server = self.sifter_client = None
                self.sifter_server.__exit__(None, None, None)
            shutil.rmtree(self.ssd_dir, ignore_errors=True)
            shutil.rmtree(self.nfs_dir, ignore_errors=True)

    # ---- Private builders ----

    def _compute_gpu_nbytes(self):
        """Exact GPU BumpAllocator capacity for the FrbServer.

        In external mode, the grouper handshake exports the gpu_allocator's base
        over CUDA IPC, so (unlike test --net) the allocator must be real
        (capacity > 0). Since the test builds the DedispersionConfig first and
        derives the XMD from it, config_postfilled == config, and the footprint
        can be computed exactly: a throwaway unallocated GpuDedisperser with the
        same plan and ring depths gives the gmem footprint (the server's
        GpuExternalGrouper and consumer count don't change it; in bowtie mode, a
        throwaway unallocated GpuBowtieGrouper adds the bowtie's footprint), plus
        the processing thread's per-stream scratch (int4_data_gpu +
        scales_offsets_gpu; see FrbServer.cpp) and a little alignment slop
        (BumpAllocator aligns each allocation to 128 bytes).
        """
        p = self.p
        config = p['config']
        nab = config.num_active_batches
        S, B, F, T = nab, self.B, p['total_nfreq'], p['time_samples_per_chunk']

        dev = ksgpu.get_cuda_device()
        plan_tmp = DedispersionPlan(config)
        sp_tmp = CudaStreamPool(nab)
        grouper_tmp = make_grouper(config.grouper, plan_tmp, dev) if (self.mode == 'bowtie') else None
        dd_tmp = GpuDedisperser(plan_tmp, sp_tmp, cuda_device_id=dev, num_consumers=1,
                                nbatches_out=2*nab, nbatches_wt=self.nbw, grouper=grouper_tmp)
        gmem = dd_tmp.resource_tracker.get_gmem_footprint()

        scratch = S * B * F * (T // 2)                  # int4_data_gpu
        scratch += S * B * F * (T // 256) * 2 * 2       # scales_offsets_gpu (fp16)
        return gmem + scratch + (1 << 16)               # alignment slop

    def _build_server(self):
        p = self.p

        # The server runs on the current CUDA device (which 'python -m pirate_frb test -g'
        # selects), not device 0.
        dev = ksgpu.get_cuda_device()

        # Dummy-mode SlabAllocator: FrbServer skips its reaper thread,
        # frames are allocated lazily on demand.
        slab_allocator = SlabAllocator("af_rhost")
        allocator = AssembledFrameAllocator(
            slab_allocator,
            num_consumers          = p['num_receivers'],
            time_samples_per_chunk = p['time_samples_per_chunk'],
            throw_exception_if_empty          = False,   # dummy-mode slab (required), blocking get_frame_set
        )

        self.file_writer = FileWriter(
            ssd_root        = self.ssd_dir,
            nfs_root        = self.nfs_dir,
            num_ssd_threads = p['num_ssd_threads'],
            num_nfs_threads = p['num_nfs_threads'],
        )

        self.receivers = [
            Receiver(
                address     = f"127.0.0.1:{p['data_base_port'] + j}",
                allocator   = allocator,
                misbehaving_reads = True    # stress the parser; doesn't alter data
            )
            for j in range(p['num_receivers'])
        ]

        # Host allocator: dummy mode (as in test --net); in bowtie mode, it also
        # backs the bowtie's pinned host event ring. GPU allocator: real, exactly
        # sized (in external mode, the grouper handshake needs a real IPC-able
        # base, and the dedisperser's snrmap_ringbuf must be its first
        # allocation -- hence a fresh, dedicated allocator).
        host_alloc = BumpAllocator(ksgpu.af_rhost | ksgpu.af_zero, -1)
        gpu_alloc  = BumpAllocator(ksgpu.af_gpu | ksgpu.af_zero,
                                   self._compute_gpu_nbytes(), cuda_device=dev)

        # External mode: the producer-side grouper connection (constructed now,
        # pinged after the grouper child is spawned; see __enter__). FrbServer
        # opens the real connection + Handshake later, from its
        # GpuExternalGrouper. (In bowtie mode, __enter__ has made the sifter
        # client.)
        if self.mode == 'external':
            self.grouper_client = FrbGrouperClient(f"127.0.0.1:{p['grouper_port']}")

        self.server = FrbServer(p['config'], self.receivers, self.file_writer,
                                f"127.0.0.1:{p['rpc_port']}",
                                p['ringbuf_nchunks'],
                                min_data_mtu=1500,
                                host_allocator=host_alloc,
                                gpu_allocator=gpu_alloc,
                                cuda_device_id=dev,
                                grouper_client=self.grouper_client,
                                sifter_client=self.sifter_client,
                                nbatches_wt=p['nbatches_wt'],
                                quiet=True,
                                # Pinned explicitly (not inherited from the
                                # default) so this test's safety argument is
                                # self-contained: the FakeXEngine here runs
                                # UNPACED, which is safe because run()'s
                                # send/check interleave keeps <= ~3 chunks in
                                # flight (the blocking wait inside _check_chunk,
                                # for the child's output or the sifter's
                                # message, is the backpressure), below this
                                # bound.
                                max_unprocessed_chunks=5)

    def _spawn_grouper_child(self):
        # 'spawn' (not fork): the parent has already initialized CUDA, and a
        # forked child would inherit a broken CUDA context.
        ctx = multiprocessing.get_context('spawn')
        self.queue = ctx.Queue()
        # daemon=True: if the parent dies unexpectedly, the child is auto-killed
        # rather than left orphaned (blocked in the grouper).
        self.child = ctx.Process(
            target=_grouper_child_main,
            args=(f"127.0.0.1:{self.p['grouper_port']}", self.nchunks, self.queue),
            daemon=True,
        )
        self.child.start()

    def _build_client(self):
        p = self.p
        beam_ids = list(range(p['base_beam_id'], p['base_beam_id'] + p['nbeams']))

        # make_fiducial defaults noise_variance to 1.0 per zone, so the
        # normalized factory frames have unit variance (keeps the fp16
        # dedispersion in a good dynamic range).
        self.xmd = XEngineMetadata.make_fiducial(
            p['config'].zone_nfreq, p['config'].zone_nfreq_coarse, p['config'].zone_freq_edges, beam_ids, 1.0)

        ip_addrs = [f"127.0.0.1:{p['data_base_port'] + j}"
                    for j in range(p['num_receivers'])]

        self.fxe = FakeXEngine(
            self.xmd, ip_addrs, p['nworkers'],
            time_samples_per_chunk = p['time_samples_per_chunk'],
            debug = True,
            paced = False,
            rpc_address = f"127.0.0.1:{p['rpc_port']}",
        )

        # Client-side frame source: dummy-mode allocator (lazily allocated
        # frames, freed on refcount-zero -- the test only retains a ~3-chunk
        # window) + a SimulatedFrameFactory producing normalized, non-gaussian
        # frames with no injected pulses. The factory must be constructed
        # inside a ThreadAffinity context (its threads inherit the affinity).
        client_slab = SlabAllocator("af_rhost")
        client_alloc = AssembledFrameAllocator(
            client_slab, num_consumers=1,
            time_samples_per_chunk=p['time_samples_per_chunk'],
            throw_exception_if_empty=False)   # dummy-mode slab (required)
        client_alloc.initialize_metadata(self.xmd)
        client_alloc.initialize_initial_chunk(self.c0)

        vcpu_list = Hardware().vcpu_list_from_cpu(0)
        with ThreadAffinity(vcpu_list):
            self.factory = SimulatedFrameFactory(
                client_alloc,
                num_randomizer_threads=2,
                normalized=True,
                gaussian=False,
            )

    # ---- Blocking-wait helpers (poll so the parent stays interruptible) ----

    def _check_child_alive(self):
        """Raise if the grouper child died.

        The parent's waits below all depend
        on the child being alive (the server's Receivers only start once the
        child's grouper connects), so a dead child would otherwise hang us."""
        if self.child is not None and not self.child.is_alive():
            raise RuntimeError(
                f"test_server: grouper child exited unexpectedly "
                f"(exitcode={self.child.exitcode})")

    def _wait_until_listening(self, r, timeout=60.0):
        """Wait for Receiver r to start listening.

        Polls with a finite C++
        timeout so the parent processes signals (Ctrl-C) and can detect a dead
        child instead of blocking forever in the GIL-released C++ call."""
        t0 = time.monotonic()
        while not r.wait_until_listening(timeout_sec=0.5):
            self._check_child_alive()
            if time.monotonic() - t0 > timeout:
                raise RuntimeError("test_server: timed out waiting for a Receiver "
                                   "to start listening")

    # ---- Send helpers ----

    def _send_chunk(self, c):
        """Send one chunk: fetch its frame set, enqueue it, and barrier on the acks.

        Fetches the frame set for absolute chunk c from the factory, enqueues all
        its minichunks on every worker, and barriers on the acks. The per-chunk
        barrier guarantees zero drops: a minichunk can only be DROPPED if its
        worker lags >= 2 chunks behind the receiver's leading edge, which the
        barrier makes impossible. (Acks are per-minichunk and immediate, so this
        does not wait on the 2-chunk assembly flush -- no deadlock.)"""
        fs = self.factory.get_frame_set()
        assert fs is not None, "SimulatedFrameFactory stopped unexpectedly mid-test"
        assert fs.time_chunk_index == c
        self.framesets[c] = fs
        for w in range(self.p['nworkers']):
            for imc in range(c * self.mpc, (c + 1) * self.mpc):
                self.fxe.enqueue_send_minichunk(w, imc, fs)
        for w in range(self.p['nworkers']):
            self.fxe.synchronize(w)

    def _send_junk_chunk(self, c):
        """Send junk minichunks for the whole of chunk c from every worker.

        The first data of chunk c is what advances each Receiver's 2-chunk
        assembly window past chunk c-2; the junk contents are never verified
        (and chunk c itself never assembles, since c+2 is never sent). All
        mpc minichunks are sent because FakeXEngine enforces strict +1
        minichunk-index monotonicity per worker."""
        for w in range(self.p['nworkers']):
            for imc in range(c * self.mpc, (c + 1) * self.mpc):
                self.fxe.enqueue_send_junk(w, imc)
        for w in range(self.p['nworkers']):
            self.fxe.synchronize(w)

    # ---- Reference-side setup ----

    def _wait_for_dedisperser(self, timeout=120.0):
        """Poll until the FrbServer's processing thread publishes its GpuDedisperser.

        This happens once chunk 0's data has arrived."""
        t0 = time.monotonic()
        while True:
            dd = self.server.dedisperser
            if dd is not None:
                return dd
            if self.server.is_stopped:
                raise RuntimeError("test_server: FrbServer stopped while waiting "
                                   "for its dedisperser")
            self._check_child_alive()
            if time.monotonic() - t0 > timeout:
                raise RuntimeError("test_server: timed out waiting for the "
                                   "FrbServer's dedisperser")
            time.sleep(0.1)

    def _setup_reference(self):
        """Fill random peak-finding weights, and build the reference dedisperser.

        The weights are filled once; the reference dequantizer is built alongside
        the dedisperser.

        Called after chunk 0 was sent (so the server's dedisperser exists) but
        before chunk 1 is sent. Nothing can be assembled until chunk 2's data
        arrives (2-chunk Receiver window), so the dedispersion kernels cannot
        yet be running and the weight fill is race-free -- it simply overwrites
        the analytic weights the processing thread installed at startup.

        In bowtie mode, there is no reference: this checks the sifter's
        configuration instead, and keeps the analytic weights.
        """
        p = self.p
        dd = self._wait_for_dedisperser()

        if self.mode == 'bowtie':
            self._check_sifter_configuration()
            return

        plan = self.server.plan
        trees = dd.trees
        self.ntrees = len(trees)

        # Random weights, one fill per tree covering all nbatches_wt slots.
        # Pre-round to fp16-representable values: for fp16 configs the GPU
        # weight layout stores fp16, while the reference uses fp32 -- rounding
        # here makes both sides use bit-identical weight values. (Harmless for
        # fp32 configs: both sides then use the same fp32 values either way.)
        rng = np.random.default_rng(np.random.randint(1 << 31))   # from the master seed, so that a failure replays
        self.wt = []
        for t, tree in enumerate(trees):
            shape = (self.nbw, self.B, tree.ndm_wt, tree.nt_wt,
                     tree.frequency_subbands.N, tree.nprofiles)
            w = rng.random(size=shape, dtype=np.float32)
            w = w.astype(np.float16).astype(np.float32)
            dd.fill_all_weights(t, w)
            self.wt.append(w)

        # Reference chain. Dcores are the GPU cdd2 kernels' own, so the reference
        # peak-finder emits exactly the same argmax tokens.
        self.rdd = ReferenceDedisperser(plan, sophistication=2, Dcores=dd.Dcores)
        self.rdqk = ReferenceDequantizationKernel(self.B, p['total_nfreq'],
                                                  p['time_samples_per_chunk'])
        self.pf_kernels = self.rdd.pf_kernels
        self.pf_tmp = [np.zeros((self.B, tr.ndm_out, tr.nt_out), dtype=np.float32)
                       for tr in trees]
        self.dq_out = np.zeros((self.B, p['total_nfreq'], p['time_samples_per_chunk']),
                               dtype=np.float32)

        # Comparison threshold. The formula lives in C++ (peak_finding_test_tolerance(),
        # declared in include/pirate/Dedisperser.hpp), shared with
        # GpuDedisperser::test_one() so the two cannot drift apart.
        #
        # It depends on max |reference|, which is not known until the arrays exist, so
        # only the per-tree 'n' is cached here; the call is made in _compare_chunk().
        self.tol_dtype = p['config'].dtype
        self.tol_n = [ tr.primary_tree_index + tr.tree_rank for tr in trees ]

        # First child message: the handshake echo (arrives once the producer's
        # handshake completes; the queue orders it before any outputs).
        msg = self._queue_get()
        assert msg[0] == 'handshake', f"expected handshake message, got {msg[0]!r}"
        _, g_nbatches, g_initial_chunk, g_ntrees = msg
        assert g_nbatches == self.nbatches
        assert g_initial_chunk == self.c0
        assert g_ntrees == self.ntrees

    def _check_sifter_configuration(self):
        """Bowtie mode: check the one CheckConfiguration that the server sent the sifter.

        The server sends it before building its dedisperser, so it has arrived by the
        time _wait_for_dedisperser() returns."""
        p = self.p
        configs = self.sifter_server.servicer.get_configs()
        assert len(configs) == 1, len(configs)
        c = configs[0]

        xmd = XEngineMetadata.from_yaml_string(c.xengine_yaml)
        assert xmd.beamset == self.xmd.beamset, (xmd.beamset, self.xmd.beamset)
        assert list(xmd.beam_ids) == list(self.xmd.beam_ids)
        assert c.search_ip_addr == f"127.0.0.1:{p['rpc_port']}", c.search_ip_addr
        assert len(c.dedispersion_plan_yaml) > 0

        # The grouper yaml is the block in use, which is the config's.
        cfg, sent = p['config'], DedispersionConfig.from_yaml_string(c.pirate_yaml)
        assert sent.grouper.to_yaml_string() == cfg.grouper.to_yaml_string(), (sent.grouper, cfg.grouper)
        assert c.grouper_yaml == cfg.grouper.to_yaml_string(), (c.grouper_yaml, cfg.grouper)

    def _wait_for_sifter_message(self, z, timeout=180.0):
        """Bowtie mode: wait for the sifter's message z (zero-based), and return it.

        Polls, so that the parent stays interruptible (Ctrl-C), and raises the server's
        error if it stops meanwhile."""
        t0 = time.monotonic()
        while True:
            msgs = self.sifter_server.servicer.get_messages()
            if len(msgs) > z:
                return msgs[z]
            if self.server.is_stopped:
                self.server.poll_from_python(timeout_ms=0)   # raises the server's error, if any
                raise RuntimeError("test_server: FrbServer stopped while waiting for a sifter message")
            if time.monotonic() - t0 > timeout:
                raise RuntimeError(f"test_server: timed out waiting for the sifter's message for "
                                   f"chunk {z} (pipeline wedged?)")
            time.sleep(0.01)

    def _check_sifter_message(self, z):
        """Bowtie mode: wait for the sifter's message for zero-based chunk z, and check it.

        See the module docstring. Returns its number of events, and its largest coarse_snr_max."""
        self.framesets.pop(self.c0 + z)
        msg = self._wait_for_sifter_message(z)
        cfg = self.p['config']

        # Chunk order: the client sends one message per chunk, in order.
        fpga_per_chunk = self.p['time_samples_per_chunk'] * self.xmd.seq_per_frb_time_sample
        assert msg.chunk_fpga_start == (self.c0 + z) * fpga_per_chunk, (msg.chunk_fpga_start, z)
        assert msg.chunk_fpga_end == (self.c0 + z + 1) * fpga_per_chunk
        assert msg.beam_set_id == self.xmd.beamset
        assert not msg.from_simulator

        # The bowtie compares S/N in float32.
        threshold = float(np.float32(cfg.grouper.snr_threshold))
        per_beam = Counter(e.beam_id for e in msg.events)
        assert set(per_beam) <= set(self.xmd.beam_ids), set(per_beam)
        assert max(per_beam.values(), default=0) <= cfg.grouper.params['max_events_per_beam']
        for e in msg.events:
            assert e.snr >= threshold, (e.snr, threshold)

        # coarse_snr_max, in the proto field coarsegrain_snr: one value per beam, in the order of
        # the metadata's beam ids, finite and >= 0, and at least the S/N of each of the beam's
        # events (see "COARSE SNR MAX" in GpuBowtieGrouper.hpp).
        cg = np.array(msg.coarsegrain_snr)
        assert cg.shape == (self.p['nbeams'],), cg.shape
        assert np.all(np.isfinite(cg)) and np.all(cg >= 0), cg
        ibeam_of = {beam_id: i for i, beam_id in enumerate(self.xmd.beam_ids)}
        for e in msg.events:
            assert e.snr <= cg[ibeam_of[e.beam_id]], (e.beam_id, e.snr, cg)

        return len(msg.events), float(np.max(cg))

    # ---- Compare ----

    def _queue_get(self, timeout=180.0):
        # Poll with a short block so the parent stays interruptible (Ctrl-C) and
        # notices if the child died without sending anything (e.g. SIGKILL).
        t0 = time.monotonic()
        while True:
            try:
                msg = self.queue.get(timeout=1.0)
                break
            except _queue.Empty:
                self._check_child_alive()
                if time.monotonic() - t0 > timeout:
                    raise RuntimeError("test_server: timed out waiting for a "
                                       "grouper-child message (pipeline wedged?)") from None
        if msg[0] == 'error':
            raise RuntimeError(f"test_server: grouper child failed:\n{msg[1]}")
        return msg

    def _compare_chunk(self, z):
        """Compare GPU vs reference outputs for zero-based chunk z.

        Runs the reference (dequantize + dedisperse) for each batch of the
        chunk, pops the child's corresponding output message, and compares
        coarse_snr directly and argmax_token via eval_tokens -- exactly the
        GPU-vs-reference comparison in GpuDedisperser::test_one().
        Returns the max |gpu - ref| coarse_snr deviation over the chunk.
        """
        fs = self.framesets.pop(self.c0 + z)
        maxdiff = 0.0

        for ibatch in range(self.nbatches):
            seq = z * self.nbatches + ibatch

            # Reference input: dequantize the same bytes the server assembled.
            frames = [fs.frames[ibatch * self.B + k] for k in range(self.B)]
            data  = np.stack([np.asarray(fr.data)           for fr in frames])
            scoff = np.stack([np.asarray(fr.scales_offsets) for fr in frames])
            self.rdqk.apply(self.dq_out, scoff, data)
            np.asarray(self.rdd.input_array)[...] = self.dq_out

            # Reference weights: mirror the GPU's slot choice (iwt = seq % nbatches_wt).
            for t in range(self.ntrees):
                np.asarray(self.rdd.wt_arrays[t])[...] = self.wt[t][seq % self.nbw]

            self.rdd.dedisperse(z, ibatch)

            # GPU outputs from the child (strictly ordered).
            msg = self._queue_get()
            assert msg[0] == 'out', f"expected output message, got {msg[0]!r}"
            _, zi, bi, gpu_coarse_snr, gpu_argmax_token = msg
            assert (zi, bi) == (z, ibatch), \
                f"out-of-order grouper output: got {(zi, bi)}, expected {(z, ibatch)}"

            for t in range(self.ntrees):
                wt_ref = np.asarray(self.rdd.wt_arrays[t])
                ref = np.asarray(self.rdd.coarse_snr[t])
                epsabs, epsrel = peak_finding_test_tolerance(
                    self.tol_dtype, self.tol_n[t], float(np.max(np.abs(ref))))
                d = ksgpu.assert_arrays_equal(
                    self.rdd.coarse_snr[t], gpu_coarse_snr[t], "ref_coarse_snr", "gpu_coarse_snr",
                    ["beam", "pfdm", "pft"], epsabs=epsabs, epsrel=epsrel)
                maxdiff = max(maxdiff, d)

                # argmax_token: evaluate the GPU argmax tokens with the reference kernel +
                # weights; must reproduce the reference coarse_snr (within eps).
                self.pf_kernels[t].eval_tokens(self.pf_tmp[t], gpu_argmax_token[t], wt_ref)
                d = ksgpu.assert_arrays_equal(
                    self.rdd.coarse_snr[t], self.pf_tmp[t], "ref_coarse_snr",
                    "eval_tokens(gpu_argmax_token)",
                    ["beam", "pfdm", "pft"], epsabs=epsabs, epsrel=epsrel)
                maxdiff = max(maxdiff, d)

        return maxdiff

    # ---- Top-level driver ----

    def _check_chunk(self, z):
        """Check zero-based chunk z, in either mode.

        Compares it against the reference (external mode), or checks its sifter message (bowtie
        mode)."""
        if self.mode == 'bowtie':
            n, cg_max = self._check_sifter_message(z)
            self.nevents += n
            atomic_print(f"    chunk {z}/{self.nchunks}: OK ({n} events, max coarse_snr_max = {cg_max:.3g})")
        else:
            maxdiff = self._compare_chunk(z)
            atomic_print(f"    chunk {z}/{self.nchunks}: OK (max |gpu-ref| = {maxdiff:.3g})")

    def run(self):
        p = self.p

        # Chunk 0 first: its data triggers metadata -> plan -> dedisperser on
        # the server. Then fill the weights + build the reference in the
        # race-free window before chunk 1 (see _setup_reference).
        self._send_chunk(self.c0)
        self._setup_reference()

        # Steady state: send chunk c, then check chunk c-2 (just flushed by
        # c's data). The blocking wait inside _check_chunk provides the
        # backpressure that keeps only ~3 chunks in flight.
        for c in range(self.c0 + 1, self.c0 + self.nchunks):
            self._send_chunk(c)
            z = c - self.c0 - 2
            if z >= 0:
                self._check_chunk(z)

        # Tail: two junk chunks flush the last two real chunks (and nothing
        # more -- junk chunk N would itself need chunk N+2 to assemble).
        for j in range(2):
            self._send_junk_chunk(self.c0 + self.nchunks + j)
            self._check_chunk(self.nchunks - 2 + j)

        if self.mode == 'bowtie':
            # Every message has been answered, and there is one per chunk (the junk
            # chunks are never assembled, so they produce none).
            self.sifter_client.wait_until_sent()
            nmsgs = len(self.sifter_server.servicer.get_messages())
            assert nmsgs == self.nchunks, (nmsgs, self.nchunks)

        # Belt-and-braces: every real minichunk must have been assembled
        # (a drop would have already shown up as a data mismatch above).
        for w in range(p['nworkers']):
            for imc in range(self.c0 * self.mpc, (self.c0 + self.nchunks) * self.mpc):
                status = self.fxe.get_minichunk_status(w, imc)
                assert status == FakeXEngine.STATUS_ASSEMBLED, \
                    f"worker {w}, minichunk {imc}: status {status} != ASSEMBLED"

        if self.mode == 'external':
            # Stopping the server ends the child's FrbGrouperServer.run() normally (a producer
            # disconnect), after every real batch. (__exit__ stops both again, harmlessly.)
            self.fxe.stop()
            self.server.stop()
            msg = self._queue_get()
            assert msg[0] == 'done', f"expected done message, got {msg[0]!r}"
            assert msg[1] >= self.nchunks * self.nbatches, (msg[1], self.nchunks, self.nbatches)


def test_server():
    """One iteration of the end-to-end FakeXEngine -> FrbServer -> grouper test."""
    atomic_print("  test_server()...")
    with ServerTester() as t:
        params_no_config = {k: v for k, v in t.p.items() if k != 'config'}
        atomic_print(f"    params: {params_no_config}")
        c = t.p['config']
        atomic_print(f"    config: toplevel_tree_rank={c.toplevel_tree_rank}, num_primary_trees={c.num_primary_trees},"
                     f" beams_per_batch={c.beams_per_batch}, num_active_batches={c.num_active_batches},"
                     f" dtype={c.dtype}")
        t.run()
    if t.mode == 'bowtie':
        atomic_print(f"    PASSED (mode=bowtie, {t.nevents} events)")
    else:
        atomic_print("    PASSED (mode=external)")
