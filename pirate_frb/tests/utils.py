"""Shared test helpers, for the loopback tests and for general use.

The loopback tests are test --net, test --serv and test --sifter. The generic helpers are CaptureFd,
expect_raises(), random_events() and check_message_events(). For tests that use several CUDA streams,
there are random_streams(), free_stream_memory() and SlowKernels. Grouper helpers are in
grouper_utils.py."""

import os
import random
import tempfile
import threading
import time
from concurrent import futures

import grpc
import numpy as np

from ..pirate_pybind11 import DedispersionConfig, FrbEventList
from ..rpc.grpc import frb_sifter_pb2, frb_sifter_pb2_grpc


def make_random_subscale_config(bowtie=False, low_threshold=False):
    """Return one random "subscale" DedispersionConfig for the loopback tests.

    "Subscale" is a size cap plus two protocol constraints, and this is the one
    place they are written down; test --net and test --serv both come here.

      - max_toplevel_rank=6.  These are loopback tests, so the config only has to
        be buildable.  The FLOOR is 5, not 1: make_random() needs
        max_stage2_rank = (max_toplevel_rank+1)/2 to reach 3, the smallest dd_rank
        the precompiled cdd2 registry stocks.
      - time_samples_per_chunk a multiple of 256, the network protocol's cadence.
      - beams_per_gpu <= 8, to keep the frame count manageable.

    All three are ARGUMENTS TO THE DRAW, not conditions checked afterwards, and
    that distinction matters more than it looks: they correlate with
    num_primary_trees and dtype, so a caller that drew and retried would silently
    end up testing a narrow slice of configs.  See RandomArgs in
    include/pirate/DedispersionConfig.hpp for the numbers.

    The config is built FIRST and the rest of the test params derived from it, so
    that the five metadata-dependent members (zone_nfreq, zone_nfreq_coarse,
    zone_freq_edges, time_sample_ms, beams_per_gpu) that the FrbServer's processing thread
    overwrites with XMD-derived values land on values matching the random config
    -- so config_postfilled.validate() trivially succeeds.

    If 'bowtie' is True, the config gets a random bowtie grouper
    (GpuBowtieGrouper.make_random_config(), with 'low_threshold'), drawn once the
    trees are known. test --serv sets both in its bowtie mode.
    """
    from ..pirate_pybind11 import DedispersionPlan
    from ..kernels import GpuBowtieGrouper

    config = DedispersionConfig.make_random(max_toplevel_rank = 6,
                                            tspc_multiple     = 256,
                                            max_beams_per_gpu = 8)
    if bowtie:
        plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
        config.grouper = GpuBowtieGrouper.make_random_config(plan, low_threshold)
    return config


def pick_receiver_worker_counts(total_nfreq):
    """Return random (num_receivers, nworkers) for a FakeXEngine test setup.

    FakeXEngine imposes two constraints on nworkers:
      - nworkers <= total_nfreq        (freq channels are assigned round-robin)
      - nworkers % num_receivers == 0  (ip_addrs distributed evenly across workers)
    Pick num_receivers and workers_per_receiver so both hold by construction,
    rather than clamping nworkers after-the-fact (which can break divisibility).
    """
    num_receivers        = random.randint(1, min(5, total_nfreq))
    workers_per_receiver = random.randint(1, min(5, total_nfreq // num_receivers))
    return num_receivers, workers_per_receiver * num_receivers


class RecordingSifter(frb_sifter_pb2_grpc.FrbSifterServicer):
    """A stand-in for the sifter, which records each request. Knobs, set before the client sends:

    - reject_config: CheckConfiguration replies ok=False.
    - reject: set of chunk_fpga_start values whose FrbEvents reply is ok=False.
    - stall: dict chunk_fpga_start -> seconds to sleep before replying.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.configs = []
        self.messages = []
        self.reject_config = False
        self.reject = set()
        self.stall = {}

    def CheckConfiguration(self, request, context):
        with self.lock:
            self.configs.append(request)
        return frb_sifter_pb2.ConfigReply(ok=not self.reject_config)

    def FrbEvents(self, request, context):
        time.sleep(self.stall.get(request.chunk_fpga_start, 0.0))
        with self.lock:
            self.messages.append(request)
        ok = request.chunk_fpga_start not in self.reject
        return frb_sifter_pb2.FrbEventsReply(ok=ok, message=("" if ok else "rejected by the test"))

    def get_configs(self):
        with self.lock:
            return list(self.configs)

    def get_messages(self):
        with self.lock:
            return list(self.messages)


class SifterServer:
    """Context manager: a RecordingSifter ('servicer') on a free loopback port ('addr').

    Callers should delete their FrbSifterClients (and anything holding one, e.g. an FrbServer)
    before the server stops, and the server stops gracefully. Otherwise the client's gRPC
    connection (which can briefly outlive the client) logs a "Got goaway" line when the server
    stops. (The line is only visible if GRPC_VERBOSITY=INFO, see silence_grpc_info().)"""

    def __enter__(self):
        self.servicer = RecordingSifter()
        # so_reuseport=0 and the bind check: see notes/grpc.md.
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=4),
                                  options=[('grpc.so_reuseport', 0)])
        frb_sifter_pb2_grpc.add_FrbSifterServicer_to_server(self.servicer, self.server)
        port = self.server.add_insecure_port('127.0.0.1:0')
        assert port != 0
        self.addr = f'127.0.0.1:{port}'
        self.server.start()
        return self

    def __exit__(self, *args):
        self.server.stop(grace=1.0).wait()


####################################################################################################
#
# Generic helpers


class CaptureFd:
    """Context manager: captures everything written to file descriptor 'fd' (1 or 2).

    This includes output by C++ threads. The captured output is the string 'text' (set on exit)."""

    def __init__(self, fd):
        self.fd = fd

    def __enter__(self):
        self.tmp = tempfile.TemporaryFile()
        self.saved_fd = os.dup(self.fd)
        os.dup2(self.tmp.fileno(), self.fd)
        return self

    def __exit__(self, *args):
        os.dup2(self.saved_fd, self.fd)
        os.close(self.saved_fd)
        self.tmp.seek(0)
        self.text = self.tmp.read().decode(errors='replace')
        self.tmp.close()


def expect_raises(exc, f, *args, words=(), what=None, **kwargs):
    """Calls f(*args, **kwargs), which must raise 'exc', and returns the exception.

    'exc' is an exception type, or a tuple of them. The exception's message must contain every
    string in 'words' (a str counts as one word). An AssertionError from f() propagates, even if
    'exc' would catch it: it is a failed check, not the expected error. 'what', if given, names the
    case in the failure message."""

    who = f'{what}: ' if what else ''
    words = [words] if isinstance(words, str) else list(words)
    try:
        f(*args, **kwargs)
    except AssertionError:
        raise
    except exc as e:
        missing = [w for w in words if w not in str(e)]
        assert not missing, f"{who}expected {missing} in the exception's message, got: {e}"
        return e
    raise AssertionError(f'{who}should have raised' + (f', naming {words}' if words else ''))


# (FrbEventList member, the sifter proto's FrbEvent field)
SIFTER_EVENT_FIELDS = (
    ("beam_ids",             "beam_id"),
    ("fpga_timestamps",      "fpga_timestamp"),
    ("dms",                  "dm"),
    ("snrs",                 "snr"),
    ("rfi_probs",            "rfi_prob"),
    ("widths_ms",            "width_ms"),
    ("subband_freqs_lo_MHz", "subband_freq_lo_MHz"),
    ("subband_freqs_hi_MHz", "subband_freq_hi_MHz"),
    ("tree_indices",         "tree_index"),
)


def random_events(beam_ids, n):
    """An FrbEventList of 'n' random events, with beam ids drawn from 'beam_ids'.

    Each member is filled in place or replaced by a numpy array (at random), so that a consumer
    (e.g. FrbSifterClient) sees both C++-owned and numpy-owned arrays."""
    values = {
        'beam_ids': np.random.choice(np.array(beam_ids, dtype=np.int64), size=n),
        'fpga_timestamps': np.random.randint(0, 2**40, size=n),
        'dms': np.random.uniform(0, 3000, size=n),
        'snrs': np.random.uniform(5, 100, size=n),
        'rfi_probs': np.random.uniform(0, 1, size=n),
        'widths_ms': np.random.uniform(0.1, 100, size=n),
        'subband_freqs_lo_MHz': np.random.uniform(400, 600, size=n),
        'subband_freqs_hi_MHz': np.random.uniform(600, 800, size=n),
        'tree_indices': np.random.randint(0, 20, size=n),
    }
    ev = FrbEventList(n)
    for name, arr in values.items():
        if random.random() < 0.5:
            getattr(ev, name)[:] = arr
        else:
            setattr(ev, name, arr.copy())
    ev.check()
    return ev


def check_message_events(msg, expected):
    """Checks that a sifter message's events equal the FrbEventList 'expected'.

    The message is a proto message, with its events in 'events'. The comparison is member by
    member."""
    assert len(msg.events) == expected.size, (len(msg.events), expected.size)
    for attr, field in SIFTER_EVENT_FIELDS:
        got = np.array([getattr(e, field) for e in msg.events])
        assert np.array_equal(got.reshape(-1), getattr(expected, attr)), attr


####################################################################################################
#
# For tests of the synchronization between CUDA streams


def random_streams(rng, num_active_batches):
    """Random CUDA streams for a driver. Returns (streams, description), where launch n should be on ``streams[n % num_active_batches]``.

    Usually, these are different streams. Sometimes it is one stream for everything, or a random choice for each element of the list.
    Some streams are non-blocking, i.e. they don't wait for the default stream. And sometimes, one is the default stream. This must
    work, but the test is less sensitive then, since the other streams wait for it."""
    import cupy as cp

    non_blocking = [bool(rng.uniform() < 0.3) for _ in range(num_active_batches)]
    streams = [cp.cuda.Stream(non_blocking=x) for x in non_blocking]
    names = [f'{i}' + ('n' if x else '') for (i, x) in enumerate(non_blocking)]
    if rng.uniform() < 0.1:
        i = int(rng.integers(num_active_batches))
        (streams[i], names[i]) = (cp.cuda.Stream(null=True), 'default')

    mode = str(rng.choice(['rotation', 'one stream', 'random'], p=[0.6, 0.15, 0.25]))
    k = {'rotation': np.arange(num_active_batches), 'one stream': np.zeros(num_active_batches, dtype=int),
         'random': rng.integers(0, num_active_batches, size=num_active_batches)}[mode]
    return ([streams[i] for i in k], ' '.join(names[i] for i in k))


def free_stream_memory():
    """To be called at the end of a test that has used :func:`random_streams`.

    cupy's memory pool is separate for each stream, and keeps the memory of a stream that doesn't exist any more. In a long test run,
    this would use up the GPU memory."""
    import cupy as cp
    cp.get_default_memory_pool().free_all_blocks()


class SlowKernels:
    """For tests of the synchronization between streams: kernels that do nothing, but take a few milliseconds.

    :meth:`maybe` queues one on the current stream, with a random probability, so that everything that is queued on this stream
    afterwards is late. Then a kernel on another stream that should have waited for it, but doesn't, gives a wrong result. For
    ``ncalls`` calls, the total time is ``seconds``, on average."""

    def __init__(self, rng, ncalls, seconds):
        import cupy as cp
        self.rng = rng
        self.ms = float(np.exp(rng.uniform(np.log(2.0), np.log(20.0))))
        self.prob = min(0.5, 1.0e3 * seconds / (self.ms * max(ncalls, 1)))
        self.arr = cp.zeros(32, dtype=cp.uint32)

    def maybe(self):
        if self.rng.uniform() < self.prob:
            self.launch(self.ms)

    def launch(self, ms):
        from ksgpu.tests import launch_busy_wait_kernel
        launch_busy_wait_kernel(self.arr, 1.0e-3 * ms)
