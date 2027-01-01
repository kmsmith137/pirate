"""Implementation of 'pirate_frb run server' subcommand."""

import os
import re
import datetime

import cupy as cp
import yaml
import ksgpu

from .Hardware import Hardware
from .utils import ThreadAffinity, extract_ip, check_mtu, resolve_addr
from .core import BumpAllocator, SlabAllocator, AssembledFrameAllocator, FileWriter, Receiver
from .pirate_pybind11 import DedispersionConfig, constants
from .utils import atomic_print


def _parse_memory_string(key, s):
    """Parse a memory-size config value like '256 GiB' into a byte count.

    Units are IEC (MiB/GiB/TiB, powers of 1024). The legacy spellings
    MB/GB/TB are REJECTED with a pointed error: they were historically
    parsed as powers of 1024 anyway, so migrating a config is a pure
    renaming (e.g. '256 GB' -> '256 GiB', same byte count).

    'key' is the config key being parsed, included in exception text.
    """

    m = re.fullmatch(r'\s*([0-9]+(?:\.[0-9]*)?)\s*(TiB|GiB|MiB)\s*', s, re.IGNORECASE)
    if not m:
        if re.fullmatch(r'\s*[0-9.]+\s*(TB|GB|MB)\s*', s, re.IGNORECASE):
            raise RuntimeError(
                f"{key!r}: memory string {s!r} uses a legacy unit; use MiB/GiB/TiB "
                f"(powers of 1024). MB/GB/TB were always parsed as powers of 1024, "
                f"so the conversion is a pure renaming (e.g. '256 GB' -> '256 GiB')."
            )
        raise RuntimeError(f"{key!r}: could not parse memory string {s!r} (expected e.g. '256 GiB')")

    value = float(m.group(1))
    unit = m.group(2).upper()
    multiplier = {'MIB': 1024**2, 'GIB': 1024**3, 'TIB': 1024**4}[unit]
    return int(value * multiplier)


def _resolve_nfs_dir(template):
    """Interpolate {user}, {date}, and {home} in an NFS directory template.

    {home} expands to the current user's home directory (os.path.expanduser),
    which is absolute -- so e.g. '{home}/frb_data/{date}' yields an absolute
    nfs_dir (required by FileWriter)."""

    user = os.environ.get('USER', 'unknown')
    date = datetime.date.today().strftime('%Y-%m-%d')
    home = os.path.expanduser('~')
    return (template
            .replace('{user}', user)
            .replace('{date}', date)
            .replace('{home}', home))


def compute_async_bump_nthreads(vcpu_list, nbytes):
    """nthreads = max(2, min(len(vcpu_list)//2, nbytes // 128MiB)).

    Worker-count formula shared between run_server and time_dedisperser
    when constructing an async BumpAllocator. The 128 MiB lower bound on
    bytes-per-thread keeps tiny allocators from spawning more workers
    than they have work for; the len(vcpu_list)//2 cap leaves vCPUs free
    for the actual server / timing-loop work.
    """
    nthreads = len(vcpu_list) // 2
    nthreads = min(nthreads, nbytes // (128 * 2**20))
    return max(2, nthreads)


def _cuda_device_from_cpu(hw, cpu_id):
    """Return the unique CUDA device on physical CPU `cpu_id`.

    Throws a verbose RuntimeError if zero or two-or-more GPUs are
    associated with the CPU.

    Assumes a one-GPU-per-CPU topology, which is true for the CHORD FRB
    nodes today. If a future deployment has multiple GPUs per CPU (or
    zero GPUs on a server's pinned CPU), the operator will need a
    per-server `cuda_devices` YAML field; until then we auto-derive.
    """
    matches = []
    for gpu in range(hw.num_gpus):
        vcpu_list = hw.vcpu_list_from_gpu(gpu)
        if hw.cpu_from_vcpu_list(vcpu_list) == cpu_id:
            matches.append(gpu)

    if len(matches) == 0:
        gpu_summary = ", ".join(
            f"GPU {g}->CPU {hw.cpu_from_vcpu_list(hw.vcpu_list_from_gpu(g))}"
            for g in range(hw.num_gpus)
        )
        raise RuntimeError(
            f"_cuda_device_from_cpu(cpu_id={cpu_id}): no CUDA devices "
            f"found on CPU {cpu_id}. "
            f"Available: {gpu_summary or '(no GPUs)'}"
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"_cuda_device_from_cpu(cpu_id={cpu_id}): expected exactly "
            f"one CUDA device on CPU {cpu_id}, found {matches} "
            f"(this helper assumes one GPU per CPU)"
        )

    return matches[0]


def _parse_config(filename):
    """Parse and validate a run_server YAML config file. Returns a dict."""

    with open(filename) as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise RuntimeError(f"{filename}: expected YAML mapping at top level, got {type(config).__name__}")

    # --- Required keys and their types ---
    #
    # Note: 'time_samples_per_chunk' used to live here, but now belongs to the
    # DedispersionConfig. run_server() reads it from the dedispersion YAML;
    # run_fake_xengine() queries it from the running server via GetConfig RPC.

    required_keys = [
        'num_servers', 'server_cpus',
        'host_memory_per_server', 'gpu_memory_per_server',
        'use_hugepages', 'data_ip_addrs', 'rpc_ip_addrs',
        'check_mountpoints', 'ssd_dirs', 'ssd_threads_per_server',
        'nfs_dir', 'nfs_threads_per_server',
        'min_data_mtu', 'min_rpc_mtu', 'ringbuf_nchunks',
    ]

    missing = [k for k in required_keys if k not in config]
    if missing:
        raise RuntimeError(f"{filename}: missing required key(s): {', '.join(missing)}")

    n = config['num_servers']

    # --- Validate individual keys ---

    if not isinstance(n, int) or n <= 0:
        raise RuntimeError(f"{filename}: 'num_servers' must be a positive integer, got {n!r}")

    sc = config['server_cpus']
    if not isinstance(sc, list) or len(sc) != n:
        raise RuntimeError(f"{filename}: 'server_cpus' must be a list of length {n}")
    for i, cpu in enumerate(sc):
        if not isinstance(cpu, int) or isinstance(cpu, bool) or cpu < 0:
            raise RuntimeError(f"{filename}: server_cpus[{i}] must be a non-negative integer, got {cpu!r}")

    for key in ('host_memory_per_server', 'gpu_memory_per_server'):
        val = config[key]
        if not isinstance(val, str):
            raise RuntimeError(
                f"{filename}: {key!r} must be a string like '256 GiB', got {val!r}"
            )
        config[f'{key}_bytes'] = _parse_memory_string(key, val)

    if not isinstance(config['use_hugepages'], bool):
        raise RuntimeError(f"{filename}: 'use_hugepages' must be a boolean, got {config['use_hugepages']!r}")

    # data_ip_addrs: list of length num_servers, each element is a string or list of strings.
    dia = config['data_ip_addrs']
    if not isinstance(dia, list) or len(dia) != n:
        raise RuntimeError(f"{filename}: 'data_ip_addrs' must be a list of length {n}, got length {len(dia) if isinstance(dia, list) else type(dia).__name__}")

    # Normalize: bare string -> one-element list.
    for i in range(n):
        if isinstance(dia[i], str):
            dia[i] = [dia[i]]
        elif isinstance(dia[i], list):
            for j, addr in enumerate(dia[i]):
                if not isinstance(addr, str):
                    raise RuntimeError(f"{filename}: data_ip_addrs[{i}][{j}] must be a string, got {type(addr).__name__}")
        else:
            raise RuntimeError(f"{filename}: data_ip_addrs[{i}] must be a string or list of strings, got {type(dia[i]).__name__}")

    rpc = config['rpc_ip_addrs']
    if not isinstance(rpc, list) or len(rpc) != n:
        raise RuntimeError(f"{filename}: 'rpc_ip_addrs' must be a list of length {n}")
    for i, addr in enumerate(rpc):
        if not isinstance(addr, str):
            raise RuntimeError(f"{filename}: rpc_ip_addrs[{i}] must be a string, got {type(addr).__name__}")

    # --- Optional keys, whose presence RunServerHelper checks against the grouper mode ---

    # grouper_ip_addrs (used only by 'run server -x'): same shape as rpc_ip_addrs (one
    # loopback 'ip:port' per server). The FrbServer is the gRPC *client* of the
    # FrbGrouperServer; the grouper (downstream consumer) is the server.
    if 'grouper_ip_addrs' in config:
        gia = config['grouper_ip_addrs']
        if not isinstance(gia, list) or len(gia) != n:
            raise RuntimeError(f"{filename}: 'grouper_ip_addrs' must be a list of length {n}")
        for i, addr in enumerate(gia):
            if not isinstance(addr, str):
                raise RuntimeError(f"{filename}: grouper_ip_addrs[{i}] must be a string, got {type(addr).__name__}")

    # sifter_ip_addr (used by the default mode, the in-process grouper): one 'ip:port' string,
    # shared by all servers.
    if ('sifter_ip_addr' in config) and not isinstance(config['sifter_ip_addr'], str):
        raise RuntimeError(f"{filename}: 'sifter_ip_addr' must be a string, got {type(config['sifter_ip_addr']).__name__}")

    # check_mountpoints: list of directories (any length) that must be actual
    # mountpoints -- validated at runtime by _check_mountpoints(), which catches
    # a filesystem that isn't mounted.
    cm = config['check_mountpoints']
    if not isinstance(cm, list):
        raise RuntimeError(f"{filename}: 'check_mountpoints' must be a list, got {type(cm).__name__}")
    for i, v in enumerate(cm):
        if not isinstance(v, str):
            raise RuntimeError(f"{filename}: check_mountpoints[{i}] must be a string, got {type(v).__name__}")

    sd = config['ssd_dirs']
    if not isinstance(sd, list) or len(sd) != n:
        raise RuntimeError(f"{filename}: 'ssd_dirs' must be a list of length {n}")
    for i, v in enumerate(sd):
        if not isinstance(v, str):
            raise RuntimeError(f"{filename}: ssd_dirs[{i}] must be a string, got {type(v).__name__}")

    for key in ('ssd_threads_per_server', 'nfs_threads_per_server',
                'min_data_mtu', 'min_rpc_mtu', 'ringbuf_nchunks'):
        val = config[key]
        if not isinstance(val, int) or val <= 0:
            raise RuntimeError(f"{filename}: '{key}' must be a positive integer, got {val!r}")

    if not isinstance(config['nfs_dir'], str):
        raise RuntimeError(f"{filename}: 'nfs_dir' must be a string, got {type(config['nfs_dir']).__name__}")

    return config


def _resolve_ip_addrs(config, hw, filename):
    """Resolve 'ip' specs in data_ip_addrs, rpc_ip_addrs and sifter_ip_addr, in place.

    Glob / device-name specs are resolved to this machine's concrete IPv4
    addresses; literal-IPv4 specs pass
    through unchanged. This is what lets a single config file be shared across a
    cluster of machines with different IP addresses -- each machine resolves its
    own local addresses. See resolve_addr() / resolve_ip_spec() in utils.py.

    sifter_ip_addr (if present) is resolved the same way. The sifter is usually on
    another node, given by a literal address, but a glob lets one config file put the
    sifter on whichever node runs the server (e.g. '10.222.3.*:7500').

    grouper_ip_addrs are intentionally NOT resolved: they must stay loopback
    (CUDA IPC requires the grouper on the same node), so a literal '127.0.0.1' is
    the right thing there.
    """
    for i, addrs in enumerate(config['data_ip_addrs']):
        for j in range(len(addrs)):
            addrs[j] = resolve_addr(hw, addrs[j], context=f"{filename}: data_ip_addrs[{i}][{j}]: ")

    rpc = config['rpc_ip_addrs']
    for i in range(len(rpc)):
        rpc[i] = resolve_addr(hw, rpc[i], context=f"{filename}: rpc_ip_addrs[{i}]: ")

    if 'sifter_ip_addr' in config:
        config['sifter_ip_addr'] = resolve_addr(hw, config['sifter_ip_addr'], context=f"{filename}: sifter_ip_addr: ")


def _check_mountpoints(config, config_yml_filename):
    """Raise unless every directory in config['check_mountpoints'] is a mountpoint.

    Intended to catch a misconfiguration where a filesystem isn't mounted -- in
    that case its intended mountpoint is just an ordinary directory on the parent
    filesystem. Called before we create the SSD/NFS subdirectories, so a missing
    mount fails loudly instead of silently scattering data across the root fs.
    (os.path.ismount() also returns False for a nonexistent path, which is the
    behavior we want here.)
    """
    for d in config['check_mountpoints']:
        if not os.path.ismount(d):
            raise RuntimeError(
                f"{d} was specified in 'check_mountpoints', but is not a mountpoint. "
                f"This is treated as a fatal error, intended to catch a misconfiguration "
                f"where filesystems are not mounted. To resolve it, either remove {d} from "
                f"'check_mountpoints' in {config_yml_filename}, or mount a filesystem on {d}."
            )


def _validate_hardware(config, hw):
    """Check that all data_ip_addrs and ssd_dirs are consistent with server_cpus.

    For each server, verifies that the NIC(s) and SSD are on the physical CPU
    specified by server_cpus[i]. Devices with no CPU affinity (loopback NICs,
    tmpfs directories) automatically pass the consistency check.
    """

    n = config['num_servers']
    cpus = config['server_cpus']

    for i in range(n):
        expected_cpu = cpus[i]

        # Fail-fast check that there's exactly one CUDA device on this CPU.
        # The same call happens again in _build_server (cheap; the underlying
        # Hardware accessors are cached) when we actually need the value.
        _cuda_device_from_cpu(hw, expected_cpu)

        # Check data IP addresses.
        for addr in config['data_ip_addrs'][i]:
            ip = extract_ip(addr)
            vcpus = hw.vcpu_list_from_ip_addr(ip)
            cpu = hw.cpu_from_vcpu_list(vcpus)
            # cpu is None for loopback (no PCIe affinity, spans all CPUs).
            if (cpu is not None) and (cpu != expected_cpu):
                raise RuntimeError(
                    f"Server {i}: data IP {addr} is on CPU {cpu}, "
                    f"but server_cpus[{i}] = {expected_cpu}"
                )

        # Check SSD dir CPU affinity.
        ssd_dir = config['ssd_dirs'][i]
        try:
            ssd_vcpus = hw.vcpu_list_from_dirname(ssd_dir)
            ssd_cpu = hw.cpu_from_vcpu_list(ssd_vcpus)
        except RuntimeError:
            # Non-PCIe filesystem (e.g. tmpfs) has no CPU affinity.
            ssd_cpu = None

        if (ssd_cpu is not None) and (ssd_cpu != expected_cpu):
            raise RuntimeError(
                f"Server {i}: SSD dir {ssd_dir!r} is on CPU {ssd_cpu}, "
                f"but server_cpus[{i}] = {expected_cpu}"
            )


def check_grouper_mode(grouper, server_config, dedisp_config, no_dedispersion=False, server_yml='', dd_yml=''):
    """Checks the grouper mode against the flags and the configs, and returns it.

    The mode is 'in_process', 'external' or 'none' (see run_server()). It is checked against the
    flags, the server config's keys (a dict, see _parse_config()), and the dedispersion config's
    grouper. The grouper's block, if any, is checked in any mode (GrouperConfig.validate(), with a
    minimal plan), so a bad block fails at startup. Raises RuntimeError or ValueError; 'server_yml'
    and 'dd_yml' name the files in the messages."""

    from .pirate_pybind11 import DedispersionPlan

    if grouper not in ('in_process', 'external', 'none'):
        raise RuntimeError(f"run_server: grouper must be 'in_process', 'external' or 'none', got {grouper!r}")

    if dedisp_config.has_grouper():
        plan = DedispersionPlan(dedisp_config, mega_ringbuf=False, gpu_kernels=False)
        dedisp_config.grouper.validate(plan)

    # --no-dedispersion implies no grouper (no GPU work => no dedispersion output for a
    # grouper to consume).
    if no_dedispersion:
        if grouper == 'external':
            raise RuntimeError("-D (--no-dedispersion) implies no grouper, and can't be combined with -x")
        return 'none'

    if (grouper == 'external') and ('grouper_ip_addrs' not in server_config):
        raise RuntimeError(f"{server_yml}: -x (--external-grouper) needs 'grouper_ip_addrs'")

    if grouper == 'in_process':
        if 'sifter_ip_addr' not in server_config:
            raise RuntimeError(f"{server_yml}: the in-process grouper (the default) needs 'sifter_ip_addr'."
                               f" Use -x for an external grouper, or -G for no grouper.")
        gc = dedisp_config.grouper
        if gc.empty():
            raise RuntimeError(f"{dd_yml}: the in-process grouper (the default) needs a 'grouper:' block in the"
                               f" dedispersion config. Use -x (an external grouper process, 'run grouper'), or -G"
                               f" (no grouper).")
        if not gc.is_cpp_type():
            raise RuntimeError(f"{dd_yml}: the grouper '{gc.type}' is a python grouper, which runs in a grouper"
                               f" process, not in-process. Use -x (and 'run grouper'), or -G (no grouper).")

    return grouper


class RunServerHelper:
    """Encapsulates state and logic for 'pirate_frb run server'.

    Constructed once per invocation; call .run() to drive the full
    lifecycle (config parsing happens in __init__; hardware checks,
    construction, and the Ctrl-C wait loop happen in run()).
    """

    def __init__(self, server_config_filename, dedispersion_config_filename,
                 processing_delay_sec=0.0, write_delay_sec=0.0, grouper='in_process',
                 no_dedispersion=False, quiet=False):
        self.server_config_filename = server_config_filename
        self.config = _parse_config(server_config_filename)
        self.dedisp_config = DedispersionConfig.from_yaml(dedispersion_config_filename)
        self.n = self.config['num_servers']
        self.no_dedispersion = no_dedispersion
        # The grouper mode: 'in_process', 'external' or 'none' (see run_server()). Checked
        # here, before any slow init, against the flags and the config keys.
        self.grouper = check_grouper_mode(grouper, self.config, self.dedisp_config, no_dedispersion,
                                          server_config_filename, dedispersion_config_filename)
        self.hw = Hardware()
        # Resolve any glob / device-name 'ip' specs in data_ip_addrs / rpc_ip_addrs
        # to this machine's concrete IPv4 addresses, so the same config file works
        # on a cluster of machines with different IP addresses. Done here (before
        # the hardware check and all downstream consumers) so everything sees
        # concrete 'ip:port' strings.
        _resolve_ip_addrs(self.config, self.hw, server_config_filename)
        self.processing_delay_sec = processing_delay_sec
        self.write_delay_sec = write_delay_sec
        # quiet: suppress the per-chunk "FrbServer: beamset=..." line (passed to
        # every FrbServer built below).
        self.quiet = quiet
        # Populated later by run() -> _prepare_directories / _setup_memory.
        self.nfs_dir = None
        self.capacity = None
        self.aflags = None
        self.servers = []
        self._grouper_clients = []   # external mode: one per server, pinged in phase 1.5
        self._sifter_clients = []    # in-process mode: one per server, closed by _stop_all_servers()
        self._print_config_summary(server_config_filename, dedispersion_config_filename)

    def run(self):
        """Top-level lifecycle for the whole set of servers.

        Prepare, build all servers, wait for Ctrl-C, then stop everything
        (including any partially-built state)."""
        self._prepare_directories()
        self._run_hardware_check()
        self._setup_memory()
        try:
            self._build_all_servers()
            self._print_help_lines()
            self._wait_forever()
        except KeyboardInterrupt:
            atomic_print("\nStopping servers...")
        finally:
            self._stop_all_servers()

    def _print_config_summary(self, server_config_filename, dedispersion_config_filename):
        atomic_print(f"Parsed server config: {server_config_filename}")
        atomic_print(f"Parsed dedispersion config: {dedispersion_config_filename}")
        atomic_print(f"  num_servers = {self.n}")
        atomic_print(f"  time_samples_per_chunk = {self.dedisp_config.time_samples_per_chunk}  (from dedispersion config)")
        atomic_print(f"  host_memory_per_server = {self.config['host_memory_per_server']}")
        atomic_print(f"  gpu_memory_per_server  = {self.config['gpu_memory_per_server']}")
        atomic_print(f"  use_hugepages = {self.config['use_hugepages']}")
        if self.processing_delay_sec > 0.0:
            atomic_print(f"  processing_delay_sec = {self.processing_delay_sec}  (artificial per-frame delay)")
        if self.write_delay_sec > 0.0:
            atomic_print(f"  write_delay_sec = {self.write_delay_sec}  (artificial per-file ssd->nfs delay)")
        if self.no_dedispersion:
            atomic_print(f"  no_dedispersion = True  (skip all GPU work; implies no grouper)")
        if self.grouper == 'in_process':
            atomic_print(f"  grouper = {self.dedisp_config.grouper.type} (in-process), sifter_ip_addr = {self.config['sifter_ip_addr']}")
        elif self.grouper == 'external':
            atomic_print(f"  grouper = external (-x)")
        elif self.no_dedispersion:
            atomic_print(f"  grouper = none (implied by -D)")
        else:
            atomic_print(f"  grouper = none (-G)")

    def _prepare_directories(self):
        # Check configured mountpoints are actually mounted BEFORE creating any
        # SSD/NFS subdirectories: if a filesystem isn't mounted, its mountpoint is
        # just a directory on the root fs, and blindly os.makedirs'ing into it
        # would scatter data across '/' instead of failing loudly.
        _check_mountpoints(self.config, self.server_config_filename)

        # Resolve NFS dir and create SSD/NFS dirs if needed.
        # (Must happen before _run_hardware_check, which calls os.stat on ssd_dirs.)
        self.nfs_dir = _resolve_nfs_dir(self.config['nfs_dir'])
        os.makedirs(self.nfs_dir, exist_ok=True)
        for ssd_dir in self.config['ssd_dirs']:
            os.makedirs(ssd_dir, exist_ok=True)
        atomic_print(f"  nfs_dir = {self.nfs_dir}")

    def _run_hardware_check(self):
        _validate_hardware(self.config, self.hw)
        atomic_print(f"Hardware validation passed: server CPUs = {self.config['server_cpus']}")

    def _setup_memory(self):
        # Both BumpAllocators are constructed in async mode so they
        # initialize concurrently (zeroing + cudaHostRegister + cudaMalloc
        # overlap across servers). af_zero on the host pool serves two
        # masters: GpuDedisperser::allocate() requires zeroed memory, and
        # the parallel memset pre-faults every page across the zero workers
        # -- cheaper than the single registrar thread faulting them in
        # during cudaHostRegister -- with the async cost hidden behind
        # concurrent inits.
        self.host_aflags = ksgpu.af_rhost | ksgpu.af_zero
        if self.config['use_hugepages']:
            self.host_aflags |= ksgpu.af_mmap_huge
        # gpu: af_gpu + af_zero, per GpuDedisperser::allocate()'s requirement.
        self.gpu_aflags = ksgpu.af_gpu | ksgpu.af_zero

    def _build_all_servers(self):
        # Phase 1 happens inside _build_server: both async BumpAllocators per
        # server kick off and return immediately. SlabAllocator and
        # AssembledFrameAllocator are also constructed (their ctors don't
        # block because the SlabAllocator carves slabs on demand, starting at
        # the first get_slab(), which won't happen until server.start()).
        for i in range(self.n):
            self._build_server(i)

        # Phase 1.5: ping every grouper (external mode), or the sifter (in-process mode),
        # BEFORE the slow bump-alloc wait, so that a missing one fails fast here rather
        # than after a long init. These are channel-level checks, which send no RPC.
        # The real connections are made later, once X-engine data has arrived: each
        # FrbServer's processing thread wraps its grouper client in a
        # GpuExternalGrouper, whose send thread connects, or sends the sifter its
        # configuration.
        #
        # If the ping fails, we print how to start the missing process, then re-raise.
        # (This is why _print_help_lines omits these lines: once the servers are
        # running, the grouper or sifter is necessarily already up.)
        for i, grouper_client in enumerate(self._grouper_clients):
            atomic_print(f"Pinging grouper at {grouper_client.grouper_ip_addr} (server {i})...")
            try:
                grouper_client.ping()
            except Exception:
                grouper_addrs = ' '.join(self.config['grouper_ip_addrs'])
                sifter = f"-s {self.config['sifter_ip_addr']}" if ('sifter_ip_addr' in self.config) else "(-s SIFTER_ADDR | -S)"
                atomic_print(f"\nTo start grouper process(es):  pirate_frb run grouper {sifter} {grouper_addrs}"
                             f"\n(this runs the dedispersion config's grouper; add e.g. -c configs/grouper/toy.yml"
                             f" for another)\n\n")
                raise

        # One ping suffices, since all servers share the sifter address.
        if self._sifter_clients:
            sifter_ip_addr = self.config['sifter_ip_addr']
            atomic_print(f"Pinging sifter at {sifter_ip_addr}...")
            try:
                self._sifter_clients[0].ping()
            except Exception:
                atomic_print(f"\nTo start a toy sifter:  pirate_frb run toy_sifter {sifter_ip_addr}\n\n")
                raise

        # Phase 2: wait for all 2 * num_servers async BumpAllocators to
        # finish initializing. Any async-init failures surface here with a
        # clean stack trace through run_server rather than from a server
        # worker thread later. (The host bump also backs the SlabAllocator,
        # so no separate wait is needed for the frame pool.)
        for i, server in enumerate(self.servers):
            atomic_print(f"Waiting for server {i}'s async BumpAllocators to initialize, "
                         f"before accepting connections (may take some time).")
            server.host_allocator.wait_until_initialized()
            server.gpu_allocator.wait_until_initialized()
            atomic_print(f"  Server {i} ready.")

        # Phase 3: start all servers.
        for i, server in enumerate(self.servers):
            server.start()
            atomic_print(f"  Server {i} started.")

    def _build_server(self, i):
        cpus = self.config['server_cpus']
        vcpu_list = self.hw.vcpu_list_from_cpu(cpus[i])
        cuda_device_id = _cuda_device_from_cpu(self.hw, cpus[i])

        self._print_server_details(i, vcpu_list, cuda_device_id)
        self._check_mtus_for_server(i)

        # Pin the calling thread to this CPU's vCPUs AND set the current
        # CUDA device. Objects created within the context manager
        # (BumpAllocators, SlabAllocator, AssembledFrameAllocator,
        # FileWriter) will inherit this affinity for any worker threads
        # they spawn; the gpu_alloc's cudaMalloc will land on the correct
        # device. cp.cuda.Device restores the previous device on exit, so
        # subsequent server builds (num_servers > 1) start clean.
        with ThreadAffinity(vcpu_list), cp.cuda.Device(cuda_device_id):
            num_addrs = len(self.config['data_ip_addrs'][i])

            gpu_nbytes = self.config['gpu_memory_per_server_bytes']

            # SINGLE host memory pool (async ctor: returns immediately;
            # workers handle zero + register, in hugepage case). Two carvers
            # share it:
            #   1. The processing thread (via FrbServer's host_allocator),
            #      which carves exactly what the GpuDedisperser and the
            #      in-process grouper need;
            #   2. the SlabAllocator below, whose frame pool carves ONE SLAB
            #      AT A TIME until the pool is exhausted -- by design, the
            #      frame ring buffer's retention expands to absorb all
            #      remaining memory.
            #
            # CARVE-ORDERING INVARIANT: correctness requires that the
            # processing thread's carves land before the frame pool exhausts the
            # bump. Both start after the first X-engine metadata arrives,
            # but the margin is large (~two orders of magnitude): the
            # processing thread's allocations are instant bump-pointer advances,
            # made seconds after metadata (once the plan is built), while
            # the frame pool grows at the real-time data rate and would
            # need MINUTES to encroach on the dedispersion share. If the
            # invariant were ever violated (e.g. a stalled processing
            # thread), its allocations fail loudly with a capacity error
            # rather than corrupting anything.
            host_nbytes = self.config['host_memory_per_server_bytes']
            host_bump = BumpAllocator(
                self.host_aflags, host_nbytes,
                is_async=True,
                nthreads=compute_async_bump_nthreads(vcpu_list, host_nbytes),
                cuda_device=cuda_device_id)
            # Config-guidance text appended to memory-exhaustion errors from
            # this pool (BumpAllocator capacity errors, and the frame
            # allocator's burst / not-ready errors). The C++ layer doesn't
            # know yaml key names; we inject them here.
            host_bump.set_error_context(
                f"This host memory pool is sized by the config key 'host_memory_per_server' "
                f"(= {self.config['host_memory_per_server']!r} in {self.server_config_filename}), "
                f"and is SHARED by the dedispersion host buffers and the frame ring buffer. "
                f"To fix: increase 'host_memory_per_server'. (The server prints the dedispersion "
                f"share before it allocates, once it has received X-engine data: "
                f"'FrbServer: host memory needed: ...'.)")

            # SlabAllocator: async-aware. Returns immediately; carves slabs
            # from host_bump on demand, one per get_slab() call (the first
            # of which happens after server.start(), and blocks on the
            # bump's async init internally).
            slab_allocator = SlabAllocator(host_bump)
            # AssembledFrameAllocator: spawns its own worker thread; that
            # worker calls into slab_allocator and will block on the
            # BumpAllocator's init if it tries to call get_slab() before
            # phase 2 (our wait loop) completes. In practice the AFA worker
            # is waiting for a request to land, so it's fine.
            allocator = AssembledFrameAllocator(
                slab_allocator,
                num_consumers=num_addrs,
                time_samples_per_chunk=self.dedisp_config.time_samples_per_chunk,
            )

            # GPU memory (cudaMalloc + cudaMemset). Async; nthreads ignored
            # for case 3 but we pass it for uniformity.
            gpu_alloc = BumpAllocator(
                self.gpu_aflags, gpu_nbytes,
                is_async=True,
                nthreads=compute_async_bump_nthreads(vcpu_list, gpu_nbytes),
                cuda_device=cuda_device_id)
            gpu_alloc.set_error_context(
                f"This GPU memory pool is sized by the config key 'gpu_memory_per_server' "
                f"(= {self.config['gpu_memory_per_server']!r} in {self.server_config_filename}). "
                f"To fix: increase 'gpu_memory_per_server', or decrease 'max_gpu_clag' in the "
                f"dedispersion config (which keeps fewer dedispersion ring buffers on the GPU, "
                f"trading GPU memory for host memory + PCIe bandwidth). (The server prints how "
                f"much GPU memory it needs before it allocates, once it has received X-engine "
                f"data: 'FrbServer: GPU memory needed: ...'.)")

            # FileWriter: writes frames to SSD and copies to NFS.
            # Spawns ssd_threads + nfs_threads worker threads.
            file_writer = FileWriter(
                self.config['ssd_dirs'][i],
                self.nfs_dir,
                num_ssd_threads=self.config['ssd_threads_per_server'],
                num_nfs_threads=self.config['nfs_threads_per_server'],
                write_delay_sec=self.write_delay_sec,
            )
            # Receivers: one per data IP address (matching the allocator's
            # num_consumers). No threads spawned in ctor.
            receivers = [
                Receiver(address=addr, allocator=allocator)
                for addr in self.config['data_ip_addrs'][i]
            ]
            # FrbServer: ties together receivers, file writer, and RPC.
            # (Imported here to avoid circular import with __init__.py.)
            from . import FrbServer
            from .rpc import FrbGrouperClient, FrbSifterClient
            # The grouper's client, which selects the FrbServer's grouper:
            #
            #   - external mode: an FrbGrouperClient. It owns the grouper connection
            #     C++-side. We only construct it here (no connect yet); it is pinged
            #     in phase 1.5 (before the slow bump-alloc wait), and the FrbServer
            #     opens the real connection + Handshake later, from its
            #     GpuExternalGrouper.
            #
            #   - in-process mode: an FrbSifterClient, for the FrbServer's grouper.
            #     One per server, all for the same sifter. Its defaults include
            #     drop_on_failure=False: losing the sifter error-stops the server. We
            #     own it, and close() it after stopping the server (_stop_all_servers()).
            #     Saved before the FrbServer is built, so that a failed build still
            #     closes it.
            grouper_client = sifter_client = None
            if self.grouper == 'external':
                grouper_client = FrbGrouperClient(self.config['grouper_ip_addrs'][i])
                self._grouper_clients.append(grouper_client)
            elif self.grouper == 'in_process':
                sifter_client = FrbSifterClient(self.config['sifter_ip_addr'])
                self._sifter_clients.append(sifter_client)
            server = FrbServer(self.dedisp_config, receivers, file_writer,
                               self.config['rpc_ip_addrs'][i],
                               self.config['ringbuf_nchunks'],
                               min_data_mtu=self.config['min_data_mtu'],
                               host_allocator=host_bump,
                               gpu_allocator=gpu_alloc,
                               cuda_device_id=cuda_device_id,
                               processing_delay_sec=self.processing_delay_sec,
                               grouper_client=grouper_client,
                               sifter_client=sifter_client,
                               no_dedispersion=self.no_dedispersion,
                               quiet=self.quiet,
                               # The host pool is SHARED with the frame ring buffer's
                               # SlabAllocator (see the single-host-pool comment above),
                               # which carves from it concurrently with
                               # GpuDedisperser.allocate(). This weakens an exact
                               # footprint cross-check there to an inequality (the
                               # exact check fails spuriously under concurrent carving).
                               shared_host_allocator=True)
            # server.start() is NOT called here. We defer all server.start()
            # calls to _build_all_servers's phase 3 so that the async
            # BumpAllocators across all servers can initialize concurrently
            # (rather than getting blocked on the first server's startup).

        self.servers.append(server)
        atomic_print(f"  Server {i} built (async init in progress).")

    def _print_server_details(self, i, vcpu_list, cuda_device_id):
        cpus = self.config['server_cpus']
        atomic_print(f"\nServer {i}: CPU {cpus[i]}, vcpu_list = {vcpu_list}")
        atomic_print(f"  cuda_device_id = {cuda_device_id}")
        atomic_print(f"  data_ip_addrs = {self.config['data_ip_addrs'][i]}")
        atomic_print(f"  rpc_ip_addr = {self.config['rpc_ip_addrs'][i]}")
        if self.grouper == 'external':
            atomic_print(f"  grouper_ip_addr = {self.config['grouper_ip_addrs'][i]}")
        atomic_print(f"  ssd_dir = {self.config['ssd_dirs'][i]}")

    def _check_mtus_for_server(self, i):
        # Enforce minimum MTU on the local data and RPC NICs.
        for j, addr in enumerate(self.config['data_ip_addrs'][i]):
            check_mtu(self.hw, f"FrbServer {i} data[{j}]", extract_ip(addr),
                      self.config['min_data_mtu'], 'min_data_mtu')
        check_mtu(self.hw, f"FrbServer {i} rpc",
                  extract_ip(self.config['rpc_ip_addrs'][i]),
                  self.config['min_rpc_mtu'], 'min_rpc_mtu')

    def _print_help_lines(self):
        rpc_addrs = ' '.join(self.config['rpc_ip_addrs'])
        atomic_print(f"\nTo send fake data to server(s):     pirate_frb run fake_xengine {rpc_addrs}")
        atomic_print(f"To monitor status:                    pirate_frb rpc status {rpc_addrs}")
        atomic_print(f"To write random data:                 pirate_frb rpc rand_write {rpc_addrs}")
        atomic_print(f"To stream data (all beams, 60 sec):   pirate_frb rpc start_stream -B -d 60 {rpc_addrs}")
        atomic_print(f"To show streams:                      pirate_frb rpc show_streams {rpc_addrs}")

        atomic_print(f"\nReminder: the only way to interact with running server(s) is via RPC, see above.")
        atomic_print(f"All {self.n} server(s) started. Press Ctrl-C to stop.")

    def _wait_forever(self):
        # Round-robin over the servers, blocking up to
        # constants.default_poll_cadence_ms per server in
        # FrbServer.poll_from_python() (which releases the GIL while blocked).
        # Control returns to the interpreter between calls, so Ctrl-C
        # (KeyboardInterrupt) is raised within that interval. If a server stopped on
        # an internal error, poll_from_python() re-raises it here with the
        # root-cause text; run()'s 'finally' block then stops the remaining
        # servers, and the resulting traceback is the operator-facing log
        # message. A clean stop (e.g. via RPC) returns True instead.
        while True:
            for i, server in enumerate(self.servers):
                if server.poll_from_python(timeout_ms=constants.default_poll_cadence_ms):
                    atomic_print(f"FrbServer {i} stopped. Exiting.")
                    return

    def _stop_all_servers(self):
        # Every server first, then every sifter client: a clean FrbServer.stop() doesn't
        # reach the client, and close() then delivers the messages still queued (waiting
        # up to 2 seconds) before stopping it.
        for server in self.servers:
            server.stop()
        for sifter_client in self._sifter_clients:
            sifter_client.close()
        atomic_print("All servers stopped.")


def run_server(server_config_filename, dedispersion_config_filename,
               processing_delay_sec=0.0, write_delay_sec=0.0, grouper='in_process',
               no_dedispersion=False, quiet=False):
    """Main entry point for 'pirate_frb run server'.

    processing_delay_sec (default 0): artificial per-frame delay (seconds)
    injected by the FrbServer processing thread. Used to simulate slow
    GPU work for testing the FakeXEngine pacing path.

    write_delay_sec (default 0): artificial delay (seconds) applied by the
    FileWriter to every SSD->NFS copy. Used to simulate a slow NFS mount,
    for testing the file-writing backlog seen by WriteFiles / StartStream.

    grouper (default 'in_process'): the grouper mode, one of

      - 'in_process': each server runs the dedispersion config's grouper
        in-process, and sends its events to the sifter at the server config's
        'sifter_ip_addr'. The grouper must be a C++ grouper (today the bowtie).
      - 'external': each server feeds an external grouper process (e.g.
        'pirate_frb run grouper') at the server config's 'grouper_ip_addrs'.
        It can run any grouper, by default the dedispersion config's.
      - 'none': no grouper.

    no_dedispersion (default False): if True, the processing thread skips ALL
    GPU work (data is not even copied host->device, and no dequantization /
    dedispersion kernels run); the receive/assemble/ringbuf/reaper pipeline
    still runs in full. Infrequently used corner case. Implies grouper='none'
    (and can't be combined with grouper='external').

    quiet (default False): if True, suppress the per-chunk "FrbServer:
    beamset=..." stdout line (one per fully-processed chunk) on every server.
    """
    helper = RunServerHelper(server_config_filename, dedispersion_config_filename,
                             processing_delay_sec=processing_delay_sec,
                             write_delay_sec=write_delay_sec,
                             grouper=grouper,
                             no_dedispersion=no_dedispersion,
                             quiet=quiet)
    helper.run()

