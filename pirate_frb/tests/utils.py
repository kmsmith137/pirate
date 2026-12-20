"""Shared helpers for the loopback tests (test --net, test --serv, test --sifter)."""

import random
import threading
import time
from concurrent import futures

import grpc

from ..pirate_pybind11 import DedispersionConfig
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
    that the four metadata-dependent members (zone_nfreq, zone_freq_edges,
    time_sample_ms, beams_per_gpu) that the FrbServer's processing thread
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
    stops."""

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
