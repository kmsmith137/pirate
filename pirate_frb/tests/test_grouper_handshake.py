"""Tests that a grouper process refuses a bad handshake from its producer.

In 'run server -e' mode, the server (GpuExternalGrouper, the producer) opens a gRPC session to the
grouper process (FrbGrouper, the consumer), and sends a Handshake: the protocol version and token
encoding, a CUDA IPC handle for its GPU memory, and a descriptor (byte offset, shape, strides,
dtype) for each array of its S/N-map ring. The consumer must check all of it before it maps
anything: a view that reached outside the shared memory would kill its CUDA context, and a wrong
dtype, shape or token encoding would misread the data.

Each call builds the Handshake that a producer could send for a random config, breaks one thing in
it (chosen at random), and sends it from a fake producer (the generated python gRPC stubs) to an
FrbGrouper in this process. The consumer must refuse it, with a message that names the problem,
in both places: the error that FrbGrouper's context manager raises, and the HandshakeReply
(ready=false) that the producer receives. No CUDA IPC happens, since every refusal comes before
the IPC handle is opened. (A good Handshake, with real CUDA IPC, is covered by 'test --serv' in
external mode.)

Run via: python -m pirate_frb test --serv
"""

import random
import threading

import numpy as np

from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan, XEngineMetadata
from ..utils import atomic_print


def _make_handshake(pb):
    """A Handshake that a producer could send for a random config: its descriptors are in random
    order, at random (aligned) offsets, in a shared region of random size. 'pb' is the generated
    frb_grouper_pb2 module."""

    config = DedispersionConfig.make_random()
    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)
    xmd = XEngineMetadata.make_fiducial(list(config.zone_nfreq), list(config.zone_freq_edges),
                                        list(range(config.beams_per_gpu)), 1.0)

    hs = pb.Handshake()
    hs.protocol_version = pb.PROTOCOL_VERSION_CURRENT
    hs.argmax_token_encoding = DedispersionPlan.argmax_token_encoding
    hs.ipc_mem_handle = bytes(64)   # never opened: every refusal comes first
    hs.cuda_device_id = 0
    hs.num_trees = plan.ntrees
    hs.num_batch_slots = random.randint(1, 4)
    hs.beams_per_batch = config.beams_per_batch
    hs.initial_chunk = random.randint(0, 1000)
    hs.rpc_ip_addr = '127.0.0.1:1'
    hs.xengine_metadata_yaml = xmd.to_yaml_string()
    hs.dedispersion_config_yaml = config.to_yaml_string()
    hs.dedispersion_plan_yaml = plan.to_yaml_string()

    ring_nbeams = hs.num_batch_slots * hs.beams_per_batch
    arrays = []
    for (t, tree) in enumerate(plan.trees):
        shape = (ring_nbeams, int(tree.ndm_out), int(tree.nt_out))
        arrays.append(('coarse_snr', t, np.dtype(config.dtype), shape))
        arrays.append(('argmax_token', t, np.dtype('uint32'), shape))
    random.shuffle(arrays)   # the order is not significant

    # C-order arrays at 256-byte-aligned offsets, with random gaps. The region may end exactly
    # where the last array ends.
    roundup = lambda n: 256 * ((n + 255) // 256)
    pos = 0
    for (name, t, dt, shape) in arrays:
        pos += 256 * random.randint(0, 2)
        hs.arrays.add(name=name, tree_index=t, dtype=dt.name, byte_offset=pos, shape=shape,
                      strides=(shape[1] * shape[2], shape[2], 1))
        pos = roundup(pos + int(np.prod(shape)) * dt.itemsize)
    hs.base_nbytes = pos + 256 * random.randint(0, 2)
    return hs


def _break(hs, pb):
    """Breaks one thing in Handshake 'hs', chosen at random. Returns (what was broken, a substring
    that the refusal's message must contain)."""

    ad = random.choice(hs.arrays)
    itemsize = np.dtype(ad.dtype).itemsize
    case = random.choice(['protocol_version', 'token_encoding', 'past_end', 'negative_offset',
                          'huge_stride', 'misaligned', 'duplicate', 'missing', 'wrong_dtype',
                          'wrong_shape', 'wrong_ndim', 'bad_tree', 'bad_name', 'base_nbytes'])

    if case == 'protocol_version':
        hs.protocol_version = pb.PROTOCOL_VERSION_CURRENT + random.choice([-1, 1])
        return (case, 'protocol version mismatch')

    if case == 'token_encoding':
        # 0 is the proto3 default, i.e. what a producer that doesn't set the field sends.
        hs.argmax_token_encoding = random.choice([0, DedispersionPlan.argmax_token_encoding + 1])
        return (case, 'argmax token encoding mismatch')

    if case == 'past_end':
        # The view's end moves 1-100 items past the end of the region (aligned).
        nbytes = int(np.prod(ad.shape)) * itemsize
        ad.byte_offset = hs.base_nbytes - nbytes + itemsize * random.randint(1, 100)
        return (case, 'reaches outside the shared region')

    if case == 'negative_offset':
        ad.byte_offset = -itemsize * random.randint(1, 100)
        return (case, 'reaches outside the shared region')

    if case == 'huge_stride':
        # Only an axis of length > 1 has a stride that matters. 2**62 elements checks that the
        # extent can't overflow.
        axes = [i for i in range(3) if ad.shape[i] > 1]
        if not axes:
            return _break(hs, pb)
        i = random.choice(axes)
        ad.strides[i] = random.choice([1, -1]) * random.choice([hs.base_nbytes, 2**40, 2**62])
        return (case, 'reaches outside the shared region')

    if case == 'misaligned':
        ad.byte_offset += random.randint(1, itemsize - 1)
        return (case, 'is misaligned')

    if case == 'duplicate':
        # A whole copy of another descriptor, so that the first of the two passes every check.
        other = random.choice([a for a in hs.arrays if a is not ad])
        other.CopyFrom(ad)
        return (case, 'is described twice')

    if case == 'missing':
        del hs.arrays[random.randrange(len(hs.arrays))]
        return (case, 'arrays, expected')

    if case == 'wrong_dtype':
        if ad.name == 'coarse_snr':
            ad.dtype = 'float32' if (ad.dtype == 'float16') else 'float16'
        else:
            ad.dtype = random.choice(['int32', 'float32', 'uint16'])
        return (case, 'has dtype')

    if case == 'wrong_shape':
        ad.shape[random.randrange(3)] += random.choice([-1, 1])
        return (case, 'has shape')

    if case == 'wrong_ndim':
        if random.random() < 0.5:
            ad.shape.append(1)
            ad.strides.append(1)
        else:
            del ad.strides[random.randrange(3)]
        return (case, 'has shape')

    if case == 'bad_tree':
        ad.tree_index = random.choice([-1, hs.num_trees])
        return (case, 'but the plan has')

    if case == 'bad_name':
        ad.name = random.choice(['out_max', 'coarse_snr_max', ''])
        return (case, 'unknown array')

    assert case == 'base_nbytes'
    hs.base_nbytes = random.choice([0, -256])
    return (case, 'base_nbytes is')


def _send_handshake(addr, hs, out):
    """The fake producer: opens a session to the consumer at 'addr', sends Handshake 'hs', and
    stores the consumer's first reply in out['reply'] (or an exception in out['error'])."""

    import grpc
    from ..rpc.grpc import frb_grouper_pb2 as pb, frb_grouper_pb2_grpc as pbg

    try:
        # The consumer may not be listening yet: retry the connection quickly.
        options = [('grpc.initial_reconnect_backoff_ms', 20), ('grpc.min_reconnect_backoff_ms', 20),
                   ('grpc.max_reconnect_backoff_ms', 100)]
        with grpc.insecure_channel(addr, options=options) as channel:
            stub = pbg.FrbGrouperStub(channel)
            replies = stub.Session(iter([pb.ProducerMessage(handshake=hs)]), timeout=60, wait_for_ready=True)
            out['reply'] = next(replies)
    except BaseException as e:
        out['error'] = e


def test_grouper_handshake():
    """One random bad Handshake, which the consumer must refuse (see the module docstring)."""

    from ..rpc import FrbGrouper
    from ..rpc.grpc import frb_grouper_pb2 as pb

    hs = _make_handshake(pb)
    (case, want) = _break(hs, pb)
    atomic_print(f"  test_grouper_handshake(): {case}")

    # A port range of its own (test --serv's external mode uses 7100).
    addr = f"127.0.0.1:{random.randint(7300, 7399)}"
    out = {}
    producer = threading.Thread(target=_send_handshake, args=(addr, hs, out))

    consumer_error = None
    g = FrbGrouper(addr, restore_cuda_device=False)
    producer.start()
    try:
        with g:
            pass
    except RuntimeError as e:
        consumer_error = str(e)
    finally:
        producer.join(timeout=120)

    assert not producer.is_alive(), "test_grouper_handshake: the fake producer didn't finish"
    assert consumer_error is not None, f"test_grouper_handshake: the consumer accepted a handshake with {case}"
    assert want in consumer_error, (case, want, consumer_error)

    assert 'error' not in out, f"test_grouper_handshake: the fake producer failed: {out['error']!r}"
    reply = out['reply']
    assert reply.WhichOneof('body') == 'handshake_reply', reply
    assert not reply.handshake_reply.ready, reply
    assert want in reply.handshake_reply.error_message, (case, want, reply.handshake_reply.error_message)
