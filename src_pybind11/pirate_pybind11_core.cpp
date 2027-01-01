// Python bindings for core classes (pirate_frb.core subpackage).
// See pirate_pybind11.cu for the main module definition.

#define PY_ARRAY_UNIQUE_SYMBOL PyArray_API_pirate
#define NO_IMPORT_ARRAY  // Secondary file: don't call _import_array()
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <pybind11/stl.h>
#include <ksgpu/pybind11.hpp>

#include "../include/pirate/AssembledFrame.hpp"
#include "../include/pirate/SimulatedFrameFactory.hpp"
#include "../include/pirate/simpulse.hpp"   // SinglePulse (AssembledFrame.randomize arg)
#include "../include/pirate/BumpAllocator.hpp"
#include "../include/pirate/CudaStreamPool.hpp"
#include "../include/pirate/SlabAllocator.hpp"
#include "../include/pirate/DedispersionConfig.hpp"  // for PrimaryTree
#include "../include/pirate/DedispersionPlan.hpp"     // FrbServer.plan property
#include "../include/pirate/Dedisperser.hpp"           // FrbServer.dedisperser property
#include "../include/pirate/GpuGrouperBase.hpp"        // FrbServer.grouper property
#include "../include/pirate/DedispersionTree.hpp"
#include "../include/pirate/FrequencySubbands.hpp"
#include "../include/pirate/ResourceTracker.hpp"
#include "../include/pirate/system_utils.hpp"  // set_thread_affinity, get_thread_affinity
#include "../include/pirate/XEngineMetadata.hpp"
#include "../include/pirate/FakeXEngine.hpp"
#include "../include/pirate/Receiver.hpp"
#include "../include/pirate/FrbServer.hpp"
#include "../include/pirate/FrbGrouperServer.hpp"
#include "../include/pirate/FrbGrouperClient.hpp"
#include "../include/pirate/GpuGrouperBase.hpp"   // FrbGrouperServer::run() argument
#include "../include/pirate/FrbEventList.hpp"
#include "../include/pirate/FrbSnrMap.hpp"
#include "../include/pirate/FrbSifterClient.hpp"
#include "../include/pirate/FileWriter.hpp"
#include "../include/pirate/Hwtest.hpp"

using namespace std;
using namespace ksgpu;
using namespace pirate;
namespace py = pybind11;


namespace pirate {


// -------------------------------------------------------------------------------------------------


void register_core_bindings(pybind11::module &m)
{
    // BumpAllocator: Thread-safe bump allocator for GPU/host memory
    // Wrapped with shared_ptr for proper lifetime management when arrays reference the allocator.
    // Note: Python injections in pirate_frb/core/BumpAllocator.py handle aflags conversion.
    py::class_<BumpAllocator, std::shared_ptr<BumpAllocator>>(m, "BumpAllocator",
        "Thread-safe bump allocator supporting GPU/host memory.\n\n"
        "This is a low-level class. A python caller usually constructs one only as the\n"
        "root of a \"constructor chain\" -- to be handed to something else -- rather than\n"
        "calling its methods directly.\n\n"
        "Example (from run_fake_xengine.py -- sync host memory; the chain ends at a\n"
        "SimulatedFrameFactory, which is the sole consumer of the frames)::\n\n"
        "    bump_allocator = BumpAllocator('af_rhost', capacity)\n"
        "    slab_allocator = SlabAllocator(bump_allocator)\n"
        "    allocator = AssembledFrameAllocator(slab_allocator, num_consumers=1,\n"
        "                                        time_samples_per_chunk=nt_chunk,\n"
        "                                        throw_exception_if_empty=False)\n"
        "    allocator.initialize_metadata(xmd)\n"
        "    allocator.initialize_initial_chunk(0)\n"
        "    factory = SimulatedFrameFactory(allocator,\n"
        "                                    num_randomizer_threads=nthreads)\n"
        "    # A controller thread then pulls frames via factory.get_frame_set().\n\n"
        "Example (from run_server.py -- async, one host pool and one GPU pool per\n"
        "server, both handed to FrbServer)::\n\n"
        "    host_bump = BumpAllocator(host_aflags, host_nbytes, is_async=True,\n"
        "                              nthreads=nthreads, cuda_device=cuda_device_id)\n"
        "    gpu_alloc = BumpAllocator(gpu_aflags, gpu_nbytes, is_async=True,\n"
        "                              nthreads=nthreads, cuda_device=cuda_device_id)\n"
        "    server = FrbServer(..., host_allocator=host_bump, gpu_allocator=gpu_alloc)\n\n"
        "Modes:\n"
        "  - capacity >= 0: Pre-allocates base region, allocations share this memory\n"
        "  - capacity < 0: Dummy mode, each allocation gets independent memory")
        .def(py::init<int, long, bool, int, int>(),
            py::arg("aflags"), py::arg("capacity"),
            py::arg("is_async") = false,
            py::arg("nthreads") = 0,
            py::arg("cuda_device") = -1,
            // Sync-mode construction registers/zeros up to 100s of GB; release the GIL.
            py::call_guard<py::gil_scoped_release>(),
            "Create allocator.\n\n"
            "Args:\n"
            "    aflags: Memory allocation flags (af_gpu, af_rhost, etc.)\n"
            "    capacity: Bytes to pre-allocate (>= 0) or -1 for dummy mode\n"
            "    is_async: If True, constructor returns immediately; zeroing\n"
            "        and (for af_rhost) the chunked register run on worker\n"
            "        threads. Public methods block until init completes.\n"
            "    nthreads: Async worker threads. Required >= 2 for async\n"
            "        af_rhost + af_zero (1 registrar + >= 1 zero worker),\n"
            "        >= 1 for async af_uhost + af_zero; otherwise ignored.\n"
            "    cuda_device: CUDA device id. Required >= 0 whenever af_gpu\n"
            "        is set with capacity > 0 (sync or async), and for\n"
            "        af_rhost in async mode; otherwise ignored.")
        .def_property_readonly("nbytes_allocated",
            [](const BumpAllocator &self) { return self.get_nbytes_allocated(); },
            "Bytes allocated so far (aligned to 128-byte cache lines)")
        .def_readonly("aflags", &BumpAllocator::aflags,
            "Memory allocation flags")
        .def_readonly("capacity", &BumpAllocator::capacity,
            "Total capacity in bytes, or -1 for dummy mode")
        .def("wait_until_initialized", &BumpAllocator::wait_until_initialized,
            py::arg("timeout_ms") = -1,
            py::call_guard<py::gil_scoped_release>(),
            "In async mode: block until init completes (returns True), async\n"
            "init fails (rethrows the captured exception), or timeout_ms\n"
            "elapses (returns False). timeout_ms < 0 waits indefinitely;\n"
            "timeout_ms == 0 is a non-blocking poll. In sync mode: returns\n"
            "True immediately. Releases the GIL while blocking.\n\n"
            "Note: python callers see the injected wrapper (see\n"
            "pirate_frb/core/BumpAllocator.py), which drives this raw binding\n"
            "in constants.default_poll_cadence_ms steps so Ctrl-C stays\n"
            "responsive; the raw binding blocks signal delivery for up to\n"
            "timeout_ms.")
        .def("is_initialized", &BumpAllocator::is_initialized,
            "Non-blocking poll: True iff init has completed and the allocator "
            "has not been stopped.")
        .def("set_error_context", &BumpAllocator::set_error_context,
            py::arg("text"),
            "Set free-form text appended to capacity-exceeded exception\n"
            "messages (and to memory-related errors of downstream allocators\n"
            "drawing from this pool). Intended use: the caller that SIZES the\n"
            "pool names the config knob that controls it -- e.g. run_server\n"
            "names the yaml key and file. Typically set once, right after\n"
            "construction.")
        .def("_allocate_array_raw",
            [](std::shared_ptr<BumpAllocator> self, ksgpu::Dtype dtype, const std::vector<long> &shape) {
                // Entry-point wrapper (see notes/stoppable_class.md): ANY throw
                // (shape errors, dummy-mode allocation failure) stops the
                // allocator, matching the C++ allocate_array() overloads.
                try {
                    return self->_allocate_array_internal(dtype, shape.size(), shape.data(), nullptr);
                } catch (...) {
                    self->stop(std::current_exception());
                    throw;
                }
            },
            py::arg("dtype"), py::arg("shape"),
            // Blocks on async init; in dummy mode does a fresh (possibly zeroed) allocation.
            py::call_guard<py::gil_scoped_release>(),
            "Internal: allocate array with dtype and shape (use allocate_array() instead)")
    ;

    // SlabAllocator: Thread-safe pool allocator for fixed-size slabs
    // Note: Python injections in pirate_frb/core/SlabAllocator.py handle aflags conversion.
    // Note: get_slab() returns shared_ptr<void>, which is not wrapped (per pybind11 guidelines).
    py::class_<SlabAllocator, std::shared_ptr<SlabAllocator>>(m, "SlabAllocator",
        "Thread-safe pool allocator for fixed-size memory slabs.\n\n"
        "Carves fixed-size slabs from a BumpAllocator on demand (one slab per\n"
        "get_slab() call, until the BumpAllocator is exhausted). Slabs are\n"
        "returned to the pool when their reference count drops to zero.\n\n"
        "This is a low-level class, and it is the middle link of a \"constructor chain\":\n"
        "a python caller normally constructs one only to pass it to an\n"
        "AssembledFrameAllocator, and never calls get_slab() directly.\n\n"
        "Example (from run_server.py)::\n\n"
        "    host_bump = BumpAllocator(host_aflags, host_nbytes, is_async=True,\n"
        "                              nthreads=nthreads, cuda_device=cuda_device_id)\n"
        "    gpu_alloc = BumpAllocator(gpu_aflags, gpu_nbytes, is_async=True,\n"
        "                              nthreads=nthreads, cuda_device=cuda_device_id)\n"
        "    slab_allocator = SlabAllocator(host_bump)\n"
        "    allocator = AssembledFrameAllocator(slab_allocator,\n"
        "                                        num_consumers=len(addrs),\n"
        "                                        time_samples_per_chunk=nt_chunk)\n"
        "    receivers = [Receiver(address=a, allocator=allocator) for a in addrs]\n\n"
        "    # Detail: shared_host_allocator=True means that the same BumpAllocator\n"
        "    # is used for the AssembledFrameAllocator and the dedisperser.\n"
        "    server = FrbServer(dedisp_config, receivers, file_writer, rpc_addr,\n"
        "                       ringbuf_nchunks,\n"
        "                       min_data_mtu=min_data_mtu,\n"
        "                       host_allocator=host_bump,\n"
        "                       gpu_allocator=gpu_alloc,\n"
        "                       cuda_device_id=cuda_device_id,\n"
        "                       shared_host_allocator=True)\n\n"
        "Modes:\n"
        "  - SlabAllocator(bump_allocator): slabs are carved on demand from\n"
        "    the BumpAllocator\n"
        "  - SlabAllocator(aflags): dummy mode, each get_slab() allocates fresh\n"
        "    memory")
        .def(py::init(static_cast<std::shared_ptr<SlabAllocator>(*)(const std::shared_ptr<BumpAllocator> &)>(&SlabAllocator::create)),
            py::arg("bump_allocator"),
            "Create allocator that carves slabs from a BumpAllocator on demand.\n\n"
            "Args:\n"
            "    bump_allocator: Source of memory (must not be in dummy mode, and must\n"
            "        be host-accessible -- af_gpu is rejected, since the free list is\n"
            "        threaded through the slabs themselves)\n\n"
            "There is no up-front carve: the SlabAllocator draws from the\n"
            "BumpAllocator one slab at a time until it is exhausted. If the\n"
            "BumpAllocator is async, the constructor still returns immediately;\n"
            "each carve blocks on the async init internally (in practice only\n"
            "the first one waits).")
        .def(py::init(static_cast<std::shared_ptr<SlabAllocator>(*)(int)>(&SlabAllocator::create)),
            py::arg("aflags"),
            "Create allocator in dummy mode (no backing pool).\n\n"
            "Args:\n"
            "    aflags: Memory allocation flags (af_gpu, af_rhost, etc.), used\n"
            "        for the fresh per-slab allocation in each get_slab() call")
        .def("is_initialized", &SlabAllocator::is_initialized,
            "Non-blocking poll: True iff the underlying BumpAllocator is ready\n"
            "to serve allocations (delegates to bump_allocator.is_initialized()).\n"
            "Always True in dummy mode (no underlying BumpAllocator).")
        .def_readonly("is_dummy_mode", &SlabAllocator::is_dummy_mode,
            "True if in dummy mode (constructed from aflags alone).")
        .def_readonly("aflags", &SlabAllocator::aflags,
            "Memory allocation flags")
    ;

    // AssembledFrame: data frame containing beamformed data for one (time_chunk, beam_id) pair.
    // The 'data' member is int4 with shape (nfreq, ntime), but exposed to Python as uint8
    // with shape (nfreq, ntime/2) since numpy doesn't support sub-byte dtypes.
    py::class_<AssembledFrame, std::shared_ptr<AssembledFrame>>(m, "AssembledFrame",
        "Data frame containing beamformed data for one (time_chunk, beam_id) pair.\n\n"
        "The data is stored in its raw binary format (int4, special value -8 indicates\n"
        "masked data, float16 offsets/scales at lower resolution). Most python callers\n"
        "will want to convert to float32 by calling dequantize().\n\n"
        "Obtained from AssembledFrameSet.get_frame(), or offline from\n"
        "AssembledFrame.from_asdf(filename) -- e.g. on the filenames enumerated by an\n"
        "Acquisition (Acquisition.per_beam_filenames).")
        .def_readonly("nfreq", &AssembledFrame::nfreq,
            "Number of frequency channels.")
        .def_readonly("ntime", &AssembledFrame::ntime,
            "Number of time samples in this frame's time chunk.")
        .def_readonly("beam_id", &AssembledFrame::beam_id,
            "Beam id of this frame.")
        .def_readonly("time_chunk_index", &AssembledFrame::time_chunk_index,
            "Index of this frame's time chunk (one \"chunk\" is ntime samples).")
        .def_property_readonly("fpga_seq_start", &AssembledFrame::fpga_seq_start,
            "FPGA sequence number at the start of this frame's time chunk\n"
            "(= time_chunk_index * ntime * metadata.seq_per_frb_time_sample).")
        .def_property_readonly("fpga_seq_end", &AssembledFrame::fpga_seq_end,
            "FPGA sequence number one-past-the-end of this frame's time chunk\n"
            "(= start of the next chunk).")
        .def_property_readonly("metadata",
            [](const AssembledFrame &self) {
                return std::const_pointer_cast<XEngineMetadata>(self.metadata);
            },
            "Shared XEngineMetadata for this frame. Read-only by convention --\n"
            "do not mutate the returned object, since it is shared with all\n"
            "sibling frames from the same allocator.\n\n"
            "Always frequency-scrubbed: metadata.freq_channels is empty.")
        .def_property_readonly("data",
            [](const AssembledFrame &self) {
                // Snapshot the lock-protected member first, to avoid racing the
                // reaper thread (same pattern as write_asdf()).
                Array<void> local_data;
                {
                    std::lock_guard<std::mutex> guard(self.mutex);
                    local_data = self.data;
                }
                if (local_data.size == 0)
                    throw std::runtime_error("AssembledFrame.data: frame has been reaped (arrays released)");

                // Convert int4 array (nfreq, ntime) to uint8 array (nfreq, ntime/2).
                Array<uint8_t> arr;
                arr.data = static_cast<uint8_t *>(local_data.data);
                arr.ndim = 2;
                arr.shape[0] = self.nfreq;
                arr.shape[1] = self.ntime / 2;
                arr.size = self.nfreq * (self.ntime / 2);
                arr.strides[0] = self.ntime / 2;
                arr.strides[1] = 1;
                arr.dtype = Dtype::native<uint8_t>();
                arr.aflags = local_data.aflags;
                arr.base = local_data.base;
                arr.check_invariants("AssembledFrame::data getter");
                return arr;
            },
            "Raw int4 data (pre-scaled) as uint8 array with shape (nfreq, ntime/2).\n\n"
            "Most python callers will want to call dequantize(), rather than working directly\n"
            "with the raw data.")
        .def_property_readonly("scales_offsets",
            [](const AssembledFrame &self) {
                // Snapshot under the lock, to avoid racing the reaper thread (see
                // the 'data' getter above). The Array<void> already carries dtype
                // Dtype(df_float, 16); ksgpu's pybind11 type_caster maps that to
                // numpy np.float16.
                std::lock_guard<std::mutex> guard(self.mutex);
                return self.scales_offsets;
            },
            "Raw scales/offsets as float16 array with shape (nfreq, ntime/256, 2), "
            "where the last axis is {scale, offset}.\n\n"
            "Most python callers will want to call dequantize(), rather than working directly\n"
            "with the scales/offsets.")
        .def("dequantize", &AssembledFrame::dequantize,
            py::call_guard<py::gil_scoped_release>(),   // pinned alloc + full CPU dequantization loop
            "Convert raw data/scales/offsets to a float32 array of shape (nfreq, ntime).\n\n"
            "NOTE: we currently convert masked samples (represented by raw int4 value -8) to\n"
            "zeroes. We don't currently define a separate method to return the boolean mask,\n"
            "but if you need this let me know.")
        .def("write_asdf", &AssembledFrame::write_asdf,
            py::arg("filename"), py::arg("sync") = true, py::arg("verbose") = false,
            py::call_guard<py::gil_scoped_release>(),   // 100s of MB of file I/O + fsync
            "Write this AssembledFrame to an ASDF file.\n\n"
            "If sync=True (default), fsync() the file after writing to avoid\n"
            "runaway page cache usage.\n\n"
            "If verbose=True, emit comments throughout the YAML header. The\n"
            "comments are detailed enough that the header serves as self-\n"
            "contained documentation of the file format. Intended for use\n"
            "with 'pirate_frb show file_format'.")
        .def_static("make_uninitialized", &AssembledFrame::make_uninitialized,
            py::arg("xmd"), py::arg("ntime"), py::arg("beam_id"), py::arg("time_chunk_index"),
            py::call_guard<py::gil_scoped_release>(),   // pinned-host (cudaHostAlloc-scale) allocations
            "Create an AssembledFrame backed by the given XEngineMetadata, with\n"
            "freshly-allocated data / scales_offsets arrays whose CONTENTS ARE\n"
            "UNSPECIFIED -- the caller must fill them (e.g. via randomize()).\n\n"
            "Throws if xmd is None or if beam_id is not in xmd.beam_ids.\n"
            "nfreq is taken from xmd.get_total_nfreq().\n\n"
            "xmd.freq_channels is ignored. Callers should typically pass a\n"
            "frequency-scrubbed xmd so the returned frame matches the\n"
            "'always frequency-scrubbed' invariant on AssembledFrame.metadata.")
        .def_static("from_asdf", &AssembledFrame::from_asdf,
            py::arg("filename"),
            py::call_guard<py::gil_scoped_release>(),   // file I/O + pinned-host allocation
            "Read an AssembledFrame back from an ASDF file.\n\n"
            "Note: XEngineMetadata is \"projected\" through ASDF -- after reading, the\n"
            "metadata's beam_ids / beam_positions_{x,y} are length-1 (just this\n"
            "frame's beam) and freq_channels is empty.")
        .def("randomize", &AssembledFrame::randomize,
            // normalize/gaussian required (be explicit); pulses/dt_sp default to "no pulse".
            py::arg("normalize"), py::arg("gaussian"),
            py::arg("pulses") = std::vector<std::shared_ptr<const simpulse::SinglePulse>>(),
            py::arg("dt_sp") = (long) 0,
            py::call_guard<py::gil_scoped_release>(),
            "Fill the frame with random int4 data (intended for testing), optionally\n"
            "injecting simulated FRB pulses.\n\n"
            "If gaussian=False, data is uniform over [-8, +7]. If gaussian=True, data is\n"
            "simulated Gaussian noise quantized to int4 and clamped to [-7, +7]\n"
            "(the -8 sentinel is never produced).\n\n"
            "If normalize=False, scales are uniform in [0,1] and offsets in [-1,1].\n"
            "If normalize=True, then offsets are zero, and scales are chosen to match\n"
            "metadata.noise_variance.\n\n"
            "pulses (default []): list of SinglePulse objects to add on top of the noise.\n"
            "Requires normalize=True and gaussian=True. Where pulses overlap, their signals\n"
            "are summed before noise is added. dt_sp: frame time sample t corresponds to\n"
            "pulse sample t + dt_sp.")
    ;

    // AssembledFrameSet: container of (nbeams) AssembledFrames for one time chunk.
    py::class_<AssembledFrameSet, std::shared_ptr<AssembledFrameSet>>(m, "AssembledFrameSet",
        "Container of (nbeams) AssembledFrames for one time chunk.\n\n"
        "Helper class which is used by python callers in conjunction with FakeXEngine.\n"
        "For example, the main loop in run_fake_xengine.py gets AssembledFrameSets from\n"
        "a SimulatedFrameFactory, and passes them to a FakeXEngine (for sending to an\n"
        "FrbServer).\n\n"
        "Obtained from Receiver.get_frame_set() (the real-time path),\n"
        "SimulatedFrameFactory.get_frame_set(), or\n"
        "AssembledFrameAllocator.get_frame_set().")
        .def_readonly("nfreq", &AssembledFrameSet::nfreq)
        .def_readonly("ntime", &AssembledFrameSet::ntime)
        .def_readonly("nbeams", &AssembledFrameSet::nbeams)
        .def_readonly("time_chunk_index", &AssembledFrameSet::time_chunk_index)
        .def_property_readonly("metadata",
            [](const AssembledFrameSet &self) {
                return std::const_pointer_cast<XEngineMetadata>(self.metadata);
            },
            "Shared XEngineMetadata for this set. Read-only by convention.\n\n"
            "Always frequency-scrubbed: metadata.freq_channels is empty.")
        .def_readonly("frames", &AssembledFrameSet::frames,
            "Length-nbeams list of AssembledFrame, in metadata.beam_ids order.")
        .def("get_frame", &AssembledFrameSet::get_frame,
            py::arg("ibeam"),
            "Bounds-checked accessor for frames[ibeam].")
        .def("validate", &AssembledFrameSet::validate,
            "Defensive consistency check; throws on inconsistency. Cheap.")
        .def("randomize", &AssembledFrameSet::randomize,
            py::arg("normalize"), py::arg("gaussian"),
            py::call_guard<py::gil_scoped_release>(),
            "Fill every frame in the set with random int4 test data, by calling\n"
            "AssembledFrame.randomize(normalize, gaussian) on each frame in turn\n"
            "(serial, single-threaded). See AssembledFrame.randomize for the meaning\n"
            "of normalize and gaussian. To randomize a stream of sets in parallel,\n"
            "use a SimulatedFrameFactory.")
    ;

    // AssembledFrameAllocator: allocates AssembledFrameSets for multiple consumers.
    // Designed for multi-threaded use, but works fine with a single Python consumer.
    py::class_<AssembledFrameAllocator, std::shared_ptr<AssembledFrameAllocator>>(m, "AssembledFrameAllocator",
        "Allocates AssembledFrameSets for multiple consumers.\n\n"
        "This is a low-level class, and the last link of a \"constructor chain\": a python\n"
        "caller builds one from a SlabAllocator and hands it to whatever consumes the\n"
        "frames. Apart from the two initialize_*() calls below, its methods are normally\n"
        "called by that consumer (a Receiver or a SimulatedFrameFactory) rather than\n"
        "from python.\n\n"
        "Example (from run_server.py -- the full chain, ending at FrbServer). One\n"
        "allocator is shared by all of this server's Receivers, so num_consumers is\n"
        "the number of data IP addresses::\n\n"
        "    host_bump = BumpAllocator(host_aflags, host_nbytes, is_async=True,\n"
        "                              nthreads=nthreads, cuda_device=cuda_device_id)\n"
        "    slab_allocator = SlabAllocator(host_bump)\n"
        "    allocator = AssembledFrameAllocator(slab_allocator,\n"
        "                                        num_consumers=len(addrs),\n"
        "                                        time_samples_per_chunk=nt_chunk)\n"
        "    receivers = [Receiver(address=a, allocator=allocator) for a in addrs]\n"
        "    gpu_alloc = BumpAllocator(gpu_aflags, gpu_nbytes, is_async=True,\n"
        "                              nthreads=nthreads, cuda_device=cuda_device_id)\n"
        "    server = FrbServer(dedisp_config, receivers, file_writer, rpc_addr,\n"
        "                       ringbuf_nchunks,\n"
        "                       min_data_mtu=min_data_mtu,\n"
        "                       host_allocator=host_bump,\n"
        "                       gpu_allocator=gpu_alloc,\n"
        "                       cuda_device_id=cuda_device_id,\n"
        "                       shared_host_allocator=True)\n\n"
        "Example (from run_fake_xengine.py -- a single SimulatedFrameFactory consumer,\n"
        "which is expected to outrun the allocator's worker, so it opts out of\n"
        "serve-or-throw)::\n\n"
        "    allocator = AssembledFrameAllocator(slab_allocator, num_consumers=1,\n"
        "                                        time_samples_per_chunk=nt_chunk,\n"
        "                                        throw_exception_if_empty=False)\n"
        "    allocator.initialize_metadata(xmd)\n"
        "    allocator.initialize_initial_chunk(0)\n"
        "    factory = SimulatedFrameFactory(allocator,\n"
        "                                    num_randomizer_threads=nthreads)\n\n"
        "Each consumer calls initialize_metadata() / initialize_initial_chunk()\n"
        "once (or waits for someone else to), then get_frame_set(time_chunk_index)\n"
        "with consecutive chunk indices starting at initial_time_chunk.")
        .def(py::init([](const std::shared_ptr<SlabAllocator> &slab_allocator,
                         int num_consumers, long time_samples_per_chunk,
                         bool throw_exception_if_empty) {
                // Assemble the C++-side Params struct from the Python kwargs.
                AssembledFrameAllocator::Params params;
                params.slab_allocator = slab_allocator;
                params.num_consumers = num_consumers;
                params.time_samples_per_chunk = time_samples_per_chunk;
                params.throw_exception_if_empty = throw_exception_if_empty;
                return std::make_shared<AssembledFrameAllocator>(params);
            }),
            py::arg("slab_allocator"),
            py::arg("num_consumers"),
            py::arg("time_samples_per_chunk"),
            // Matches the C++-side Params default. throw_exception_if_empty=True: the
            // worker pre-allocates constants::assembled_frame_allocator_initial_size
            // sets at startup (fail-fast pool-size check; requires a
            // non-dummy slab_allocator), and get_frame_set() THROWS if the
            // requested set is not immediately ready. throw_exception_if_empty=False:
            // get_frame_set() blocks for the worker instead (unit-test /
            // fake-x-engine semantics).
            py::arg("throw_exception_if_empty") = true)
        // nfreq / beam_ids are written by initialize_metadata() under the
        // allocator's lock, so (unlike the ctor-constant params fields
        // below) a raw def_readonly would read them unsynchronized -- a
        // torn vector copy in the worst case. Route through the
        // lock-synchronized getters, like the 'metadata' property.
        .def_property_readonly("nfreq", &AssembledFrameAllocator::get_nfreq)
        .def_property_readonly("time_samples_per_chunk",
            [](const AssembledFrameAllocator &self) { return self.params.time_samples_per_chunk; },
            "Frame length in time samples (constructor parameter).")
        .def_property_readonly("num_consumers",
            [](const AssembledFrameAllocator &self) { return self.params.num_consumers; },
            "The num_consumers constructor parameter: the receipt count at which\n"
            "a set is evicted from the allocator's queue (see get_frame_set).")
        .def_property_readonly("beam_ids", &AssembledFrameAllocator::get_beam_ids)
        .def_property_readonly("metadata",
            [](AssembledFrameAllocator &self) {
                // Route through get_metadata(blocking=false) so the read is
                // properly lock-synchronized; pybind11 maps a null shared_ptr
                // to Python None automatically.
                auto m = self.get_metadata(/*blocking=*/false);
                return std::const_pointer_cast<XEngineMetadata>(m);
            },
            "Shared XEngineMetadata, set the first time initialize_metadata() is\n"
            "called. None if no consumer has called initialize_metadata() yet.\n"
            "Read-only by convention. (Note: freq_channels is cleared on the\n"
            "canonical copy.)")
        .def("initialize_metadata", &AssembledFrameAllocator::initialize_metadata,
            py::arg("metadata"),
            "Set the canonical XEngineMetadata on the allocator. The first call\n"
            "stores the metadata (with freq_channels cleared); subsequent calls\n"
            "validate consistency across senders (C++ XEngineMetadata::check_sender_consistency).\n"
            "Typically called by each Receiver's reader thread as it parses a\n"
            "peer's YAML, so many calls per allocator are expected.")
        .def("initialize_initial_chunk", &AssembledFrameAllocator::initialize_initial_chunk,
            py::arg("target_time_chunk"),
            "Establish (on the first call from any caller) the canonical\n"
            "initial_time_chunk for the whole pipeline. get_frame_set() accepts\n"
            "chunk indices starting at initial_time_chunk.\n"
            "Returns the established value (target_time_chunk on the first call,\n"
            "previously-established value on subsequent calls).")
        .def("wait_for_initial_chunk", &AssembledFrameAllocator::wait_for_initial_chunk,
            py::call_guard<py::gil_scoped_release>(),
            "Block until some caller has invoked initialize_initial_chunk(),\n"
            "then return the established initial_time_chunk.\n\n"
            "Releases the GIL: the waker may be another python thread (which\n"
            "could never run if we held the GIL while blocked), or a Receiver\n"
            "reader thread whose arrival time is unbounded.")
        .def("get_frame_set", &AssembledFrameAllocator::get_frame_set,
            py::arg("time_chunk_index"),
            py::call_guard<py::gil_scoped_release>(),
            "Get the AssembledFrameSet (one time chunk, all beams) for the given\n"
            "time_chunk_index. If the set is not in the queue yet: with\n"
            "throw_exception_if_empty=False, blocks until the worker thread has created it;\n"
            "with throw_exception_if_empty=True, raises instead (after waiting for the\n"
            "worker's startup burst to complete).\n\n"
            "Receipt contract: every chunk index >= initial_time_chunk must be\n"
            "requested exactly num_consumers times in total (once per logical\n"
            "consumer, consecutive indices, no skips) -- the set is evicted from\n"
            "the allocator's queue on its last receipt. Requesting an evicted\n"
            "chunk raises; skipping a chunk deadlocks the pipeline.\n\n"
            "Releases the GIL: this may block on the allocator's worker\n"
            "thread (the sole producer of frame sets, in both dummy and\n"
            "non-dummy mode), which must not stall other Python threads\n"
            "(e.g. a sender thread running concurrently with a\n"
            "frame-provider thread).")
        .def("get_metadata",
            [](AssembledFrameAllocator &self, bool blocking) {
                auto m = self.get_metadata(blocking);
                return std::const_pointer_cast<XEngineMetadata>(m);
            },
            py::arg("blocking"),
            py::call_guard<py::gil_scoped_release>(),
            "Get the canonical XEngineMetadata pointer.\n\n"
            "Args:\n"
            "    blocking: If True, wait until any consumer has called\n"
            "        initialize_metadata().\n\n"
            "Returns:\n"
            "    XEngineMetadata object (or None if non-blocking and not yet set).\n"
            "    Note: freq_channels is cleared on the canonical copy.\n\n"
            "Releases the GIL: with blocking=True, the initializer may be another\n"
            "python thread, or a Receiver reader thread whose arrival time is\n"
            "unbounded.")
        .def("is_initialized", &AssembledFrameAllocator::is_initialized,
            "Non-blocking poll: True iff the underlying memory is ready to\n"
            "serve allocations (delegates through SlabAllocator to BumpAllocator).")
        .def("stop", [](AssembledFrameAllocator &self) { self.stop(); },
            py::call_guard<py::gil_scoped_release>(),
            "Stop the allocator. After stop(), entry points throw and any\n"
            "thread blocked in get_frame_set() -- directly on the set queue,\n"
            "or transitively on the worker's slab wait -- wakes and raises.\n"
            "Idempotent and safe to call from any thread.")
        .def_static("slab_nbytes", &AssembledFrameAllocator::slab_nbytes,
            py::arg("nfreq"), py::arg("time_samples_per_chunk"),
            "Total backing bytes for one AssembledFrame's slab (one beam), with\n"
            "scales_offsets and data each cache-line aligned. Matches the\n"
            "worker thread's frames exactly -- use it (times nbeams) to size a slab\n"
            "pool for AssembledFrameSets. Static: callable without an instance.\n"
            "Throws unless nfreq > 0 and time_samples_per_chunk is a positive multiple of 256.")
    ;

    // FrbEventList: a value class (structure of arrays). Each array member is bound with
    // def_readwrite: ksgpu's converter maps it to a numpy view of the C++ memory, and
    // assigning a numpy array replaces the member (FrbEventList::check() verifies lengths).
    // Registered before SimulatedFrameFactory and FrbSifterClient, so that the signatures of
    // the methods that take or return an FrbEventList name the python type.
    py::class_<FrbEventList>(m, "FrbEventList",
        "A list of FRB events in physical units, stored as one 1-d numpy array per member\n"
        "(all of length ``size``).\n\n"
        "Produced by ``FrbEventList.from_dedisperser_output()`` (through\n"
        "``PythonGrouper.create_events()``), by ``GpuGrouperBase.get_events()`` and by\n"
        "``SimulatedFrameFactory.pop_events()``, and passed to\n"
        "``FrbSifterClient.send_events()`` once its coverage is set (see below).\n"
        "``FrbEventList(size)`` makes ``size`` zero-filled events, to be filled in place (e.g.\n"
        "``ev.dms[:] = values``).\n\n"
        "Coverage (optional): a list with coverage is the complete list of events found in one\n"
        "chunk, for a range of beams, so an empty list means \"no events\". Set it with\n"
        "``set_coverage()``. Merging lists that have coverage (``append()``, ``concatenate()``)\n"
        "raises, unless you say that their coverage can be dropped: call ``without_coverage()``\n"
        "first, or ``concatenate()`` with ``drop_coverage=True``.\n\n"
        "Event files: ``write_asdf()`` saves one list in one ASDF file, and ``from_asdf()`` reads it\n"
        "back. ``pirate_frb show events`` prints such a file.\n\n"
        "Attributes (each a numpy view of the C++ memory; assigning a whole member, e.g.\n"
        "``ev.dms = arr``, replaces it, and ``check()`` verifies the lengths):\n\n"
        "- ``size`` (int, read-only) -- number of events.\n"
        "- ``beam_ids`` (int64) -- X-engine beam id.\n"
        "- ``fpga_timestamps`` (int64) -- pulse arrival time at the bottom of the full band,\n"
        "  in FPGA counts. It can lie outside the chunk that reports the event (see\n"
        "  frb_sifter.proto).\n"
        "- ``dms`` (float64) -- dispersion measure, in pc cm^-3.\n"
        "- ``snrs`` (float64) -- signal-to-noise ratio.\n"
        "- ``rfi_probs`` (float64) -- RFI probability. Always 0 for now: nothing measures it.\n"
        "- ``widths_ms`` (float64) -- pulse width, in ms.\n"
        "- ``subband_freqs_lo_MHz``, ``subband_freqs_hi_MHz`` (float64) -- frequency subband\n"
        "  of the detection.\n"
        "- ``tree_indices`` (int64) -- dedispersion tree; 0 for simulated events.\n"
        "- ``ichunk`` (int) -- coverage: absolute (FPGA-based) chunk index, or -1 (no coverage).\n"
        "- ``ibeam_start``, ``ibeam_end`` (int) -- coverage: the beam indices\n"
        "  ``[ibeam_start, ibeam_end)``, i.e. positions in ``XEngineMetadata.beam_ids``, or -1.\n"
        "- ``coarse_snr_max`` (float64) -- coverage: empty, or one value per beam of the range.\n\n"
        "``==`` compares every member exactly, coverage included (a NaN never compares equal),\n"
        "and ``str()`` prints the coverage and one line per event.\n\n"
        "Footgun: ``append()`` reallocates, so a numpy view taken before it\n"
        "(``a = ev.snrs; ev.append(other)``) still shows the old events.")
          .def(py::init<long>(), py::arg("size") = 0)
          .def_readonly("size", &FrbEventList::size)
          .def_readwrite("beam_ids", &FrbEventList::beam_ids)
          .def_readwrite("fpga_timestamps", &FrbEventList::fpga_timestamps)
          .def_readwrite("dms", &FrbEventList::dms)
          .def_readwrite("snrs", &FrbEventList::snrs)
          .def_readwrite("rfi_probs", &FrbEventList::rfi_probs)
          .def_readwrite("widths_ms", &FrbEventList::widths_ms)
          .def_readwrite("subband_freqs_lo_MHz", &FrbEventList::subband_freqs_lo_MHz)
          .def_readwrite("subband_freqs_hi_MHz", &FrbEventList::subband_freqs_hi_MHz)
          .def_readwrite("tree_indices", &FrbEventList::tree_indices)
          .def_readwrite("ichunk", &FrbEventList::ichunk)
          .def_readwrite("ibeam_start", &FrbEventList::ibeam_start)
          .def_readwrite("ibeam_end", &FrbEventList::ibeam_end)
          .def_property("coarse_snr_max",
               [](const FrbEventList &self) {
                   // An empty coarse_snr_max is often a default-constructed (zero-dimensional)
                   // Array, which the ksgpu converter rejects, so it is returned as length 0.
                   return (self.coarse_snr_max.size > 0) ? self.coarse_snr_max : Array<double> ({0}, af_uhost);
               },
               [](FrbEventList &self, const Array<double> &x) { self.coarse_snr_max = x; })
          .def("check", &FrbEventList::check,
               "Raise unless every member is a 1-d contiguous host array of length ``size``, and\n"
               "the coverage members are valid: all unset (-1, and an empty ``coarse_snr_max``),\n"
               "or ``ichunk >= 0``, ``0 <= ibeam_start < ibeam_end``, and ``coarse_snr_max``\n"
               "empty or of length ``ibeam_end - ibeam_start``. (Whether the range lies within\n"
               "the beams isn't checked here: ``FrbSifterClient.send_events()`` checks it.)")
          .def("has_coverage", &FrbEventList::has_coverage,
               "Return True if the coverage is set (``ichunk >= 0``).")
          .def("set_coverage",
               [](FrbEventList &self, long ichunk, long ibeam_start, long ibeam_end, py::object coarse_snr_max) {
                   // None (or an empty array) means no coarse_snr_max.
                   Array<double> cg;
                   if (!coarse_snr_max.is_none())
                       cg = coarse_snr_max.cast<Array<double>> ();
                   self.set_coverage(ichunk, ibeam_start, ibeam_end, cg);
               },
               py::arg("ichunk"), py::arg("ibeam_start"), py::arg("ibeam_end"), py::arg("coarse_snr_max") = py::none(),
               "Set the coverage: the list is the complete list of events of absolute (FPGA-based)\n"
               "chunk ``ichunk``, for the beam indices ``[ibeam_start, ibeam_end)``.\n\n"
               "``coarse_snr_max`` is None, an empty array (both mean none), or a 1-d float64\n"
               "host array of length ``ibeam_end - ibeam_start``, stored as given (not copied or\n"
               "cast: convert a cupy array first, e.g. with ``cp.asnumpy(x).astype(np.float64)``).\n"
               "Raises if the coverage is invalid (see ``check()``), leaving the list unchanged.")
          .def("without_coverage", &FrbEventList::without_coverage,
               "Return a shallow copy (sharing the event arrays) with the coverage unset.")
          .def("append", &FrbEventList::append, py::arg("other"),
               "Append the events of ``other`` (reallocates every member). Raises if either list\n"
               "has coverage.")
          .def_static("concatenate", &FrbEventList::concatenate,
               py::arg("lists"), py::arg("drop_coverage") = false,
               "Return a new FrbEventList holding the events of a list of FrbEventLists, in order,\n"
               "with no coverage.\n\n"
               "If any input has coverage, this raises, since the result is not the complete list for\n"
               "one chunk and beam range. With ``drop_coverage=True``, the coverage of the inputs is\n"
               "ignored.")
          .def("write_asdf", &FrbEventList::write_asdf, py::arg("filename"),
               py::call_guard<py::gil_scoped_release>(),   // file I/O
               "Write the list to an ASDF file, replacing the file if it exists.\n\n"
               "The file has every member of the list, including the coverage, so ``from_asdf()``\n"
               "returns an equal list. It has no other metadata. In particular, it doesn't say how to\n"
               "convert ``fpga_timestamps`` to times, or which DMs a tree index stands for.\n\n"
               "The YAML tree has one key ``pirate_event_list``. Its value is a mapping with\n\n"
               "- ``format_version`` -- 1.\n"
               "- ``beam_ids``, ``fpga_timestamps``, ... -- one 1-d array per event attribute of the\n"
               "  class, with the same name and dtype.\n"
               "- ``ichunk``, ``ibeam_start``, ``ibeam_end`` -- the coverage, or -1 if there is none.\n"
               "- ``coarse_snr_max`` -- float64 array, of length 0 if not set.\n\n"
               "The file is written under a temporary name, and then renamed, so it is never\n"
               "incomplete.")
          .def_static("from_asdf", &FrbEventList::from_asdf, py::arg("filename"),
               py::call_guard<py::gil_scoped_release>(),   // file I/O
               "Read a file written by ``write_asdf()``. The list is equal (``==``) to the one written.\n\n"
               "Raises an exception that names the file if it can't be read, or is not an event list\n"
               "file.")
          .def_static("from_dedisperser_output", &FrbEventList::from_dedisperser_output,
               py::arg("plan"), py::arg("xmd"), py::arg("initial_chunk"),
               py::arg("itree"), py::arg("ibeam"), py::arg("idm"), py::arg("it"),
               py::arg("argmax_token"), py::arg("snr"),
               "Convert elements of the dedisperser output to events in physical units.\n\n"
               "One event per element of the 1-d input arrays (all the same length, possibly\n"
               "0). Each element's argmax token is decoded with the plan's\n"
               "``decode_argmax()`` and ``decode_argmax2()``. Arrival times are extrapolated to\n"
               "the bottom of the full band, and converted to absolute FPGA counts; negative\n"
               "timestamps (warmup artifacts in the first chunks) are clamped to 0. This is the\n"
               "conversion behind ``PythonGrouper.create_events()``.\n\n"
               "The inputs must be host (numpy) arrays of the dtypes below. They are not cast,\n"
               "so convert first if needed, e.g. with ``.astype(np.int64)``.\n\n"
               "Parameters\n"
               "----------\n"
               "plan : DedispersionPlan\n"
               "    The dedisperser's plan. A minimal plan suffices, e.g.\n"
               "    ``FrbGrouperServer.dedispersion_plan``, or a grouper's ``plan``.\n"
               "xmd : XEngineMetadata\n"
               "    Its beam count must equal ``plan.beams_per_gpu``, and its sample time must\n"
               "    agree with ``plan.config.time_sample_ms``.\n"
               "initial_chunk : int\n"
               "    The absolute (FPGA-based) chunk index of the dedisperser's first chunk.\n"
               "itree : numpy.ndarray (int64)\n"
               "    The element's tree.\n"
               "ibeam : numpy.ndarray (int64)\n"
               "    The element's beam index (its position in ``xmd.beam_ids``).\n"
               "idm : numpy.ndarray (int64)\n"
               "    The element's DM row.\n"
               "it : numpy.ndarray (int64)\n"
               "    The element's global time column ``ichunk * nt_out + column``, where\n"
               "    ``ichunk`` is zero-based and ``nt_out = plan.trees[itree].nt_out``. (An event\n"
               "    may come from an earlier chunk than the caller's current one.)\n"
               "argmax_token : numpy.ndarray (uint32)\n"
               "    The element's ``argmax_token`` value.\n"
               "snr : numpy.ndarray (float64)\n"
               "    The element's ``coarse_snr`` value.\n\n"
               "Returns\n"
               "-------\n"
               "FrbEventList")
          .def("__len__", [](const FrbEventList &self) { return self.size; })
          // py::is_operator(): comparing with a non-FrbEventList returns NotImplemented (so
          // '==' is False) instead of raising. Defining __eq__ makes the class unhashable.
          .def("__eq__", &FrbEventList::operator==, py::is_operator())
          .def("__ne__", &FrbEventList::operator!=, py::is_operator())
          .def("__str__", [](const FrbEventList &self) {
                   std::stringstream ss;
                   self.print(ss);
                   std::string ret = ss.str();
                   if (!ret.empty() && (ret.back() == '\n'))
                       ret.pop_back();
                   return ret;
               })
          .def("__repr__", [](const FrbEventList &self) {
                   std::string ret = "FrbEventList(size=" + std::to_string(self.size);
                   if (self.has_coverage()) {
                       ret += ", ichunk=" + std::to_string(self.ichunk)
                           + ", beams=[" + std::to_string(self.ibeam_start) + ", " + std::to_string(self.ibeam_end) + ")";
                       if (self.coarse_snr_max.size > 0)
                           ret += ", coarse_snr_max";
                   }
                   return ret + ")";
               })
    ;

    // SimulatedFrameFactory: hands a consumer a stream of pre-randomized
    // AssembledFrameSets. Bound with a kwargs constructor that fills Params.
    py::class_<SimulatedFrameFactory, std::shared_ptr<SimulatedFrameFactory>>(m, "SimulatedFrameFactory",
        "Helper class for FakeXEngine: produces the simulated data (AssembledFrameSets)\n"
        "that a FakeXEngine sends. Simulations consist of FRBs plus Gaussian noise,\n"
        "with static per-frequency offsets/scales (not dynamic per-minichunk\n"
        "offsets/scales). FRB injection is opt-in (simulate_frbs); with gaussian=False\n"
        "the noise is uniform rather than Gaussian.\n\n"
        "Owns a producer thread plus a randomizer-thread\n"
        "pool. The allocator (num_consumers=1) must already be initialized\n"
        "(initialize_metadata + initialize_initial_chunk), and the factory MUST be\n"
        "constructed inside a ThreadAffinity context manager -- the spawned threads\n"
        "inherit the caller's vcpu affinity. stop() propagates to the allocator.\n\n"
        "Constructor::\n\n"
        "    SimulatedFrameFactory(allocator, num_randomizer_threads,\n"
        "                          normalized=True, gaussian=True,\n"
        "                          frame_set_queue_size=4,\n"
        "                          simulate_frbs=False, frb_dm0=-1.0, frb_max_dm=-1.0,\n"
        "                          frb_max_width_ms=-1.0, frb_snr=-1.0,\n"
        "                          frb_subband_fmin_MHz=[], frb_subband_fmax_MHz=[],\n"
        "                          frb_gap_sec=0.0, num_frb_simulator_threads=0,\n"
        "                          single_pulse_queue_size=0)\n\n"
        "The frb_* args and num_frb_simulator_threads / single_pulse_queue_size only\n"
        "matter when simulate_frbs=True.\n\n"
        "The simulate/send loop, schematically (from run_fake_xengine.py -- the real\n"
        "one also handles send-junk mode and FRB-injection events)::\n\n"
        "    mpc = fxe.minichunks_per_chunk\n"
        "    n = 0                                    # minichunk counter\n"
        "    while True:\n"
        "        if (n % mpc) == 0:                   # chunk boundary: pull a frame\n"
        "            fset = factory.get_frame_set()   # blocks until one is ready\n"
        "            if fset is None:\n"
        "                return                       # factory cleanly stopped\n"
        "        for w in range(fxe.nworkers):        # stay <= 2 minichunks ahead\n"
        "            if not fxe.wait_until_processed(w, n - 2):\n"
        "                return\n"
        "        for w in range(fxe.nworkers):        # send minichunk n\n"
        "            if not fxe.enqueue_send_minichunk(w, n, fset):\n"
        "                return\n"
        "        n += 1\n\n"
        "All workers reference the same 'fset' for a chunk (each gathers its own\n"
        "frequency-channel subset). The loop keeps no reference to a frame beyond the\n"
        "chunk it is sending: the C++ command queue holds it alive until its\n"
        "minichunks are processed, after which the slabs return to the pool.")
        .def(py::init([](std::shared_ptr<AssembledFrameAllocator> allocator,
                         long num_randomizer_threads, bool normalized, bool gaussian,
                         long frame_set_queue_size, bool simulate_frbs,
                         double frb_dm0, double frb_max_dm, double frb_max_width_ms,
                         double frb_snr, std::vector<double> frb_subband_fmin_MHz,
                         std::vector<double> frb_subband_fmax_MHz, double frb_gap_sec,
                         long num_frb_simulator_threads, long single_pulse_queue_size) {
                 SimulatedFrameFactory::Params p;
                 p.allocator = std::move(allocator);
                 p.num_randomizer_threads = num_randomizer_threads;
                 p.normalized = normalized;
                 p.gaussian = gaussian;
                 p.frame_set_queue_size = frame_set_queue_size;
                 p.simulate_frbs = simulate_frbs;
                 p.frb_dm0 = frb_dm0;
                 p.frb_max_dm = frb_max_dm;
                 p.frb_max_width_ms = frb_max_width_ms;
                 p.frb_snr = frb_snr;
                 p.frb_subband_fmin_MHz = std::move(frb_subband_fmin_MHz);
                 p.frb_subband_fmax_MHz = std::move(frb_subband_fmax_MHz);
                 p.frb_gap_sec = frb_gap_sec;
                 p.num_frb_simulator_threads = num_frb_simulator_threads;
                 p.single_pulse_queue_size = single_pulse_queue_size;
                 return std::make_unique<SimulatedFrameFactory>(p);
             }),
             py::arg("allocator"),
             py::arg("num_randomizer_threads"),
             py::arg("normalized") = true,
             py::arg("gaussian") = true,
             py::arg("frame_set_queue_size") = 4,
             py::arg("simulate_frbs") = false,
             py::arg("frb_dm0") = -1.0,
             py::arg("frb_max_dm") = -1.0,
             py::arg("frb_max_width_ms") = -1.0,
             py::arg("frb_snr") = -1.0,
             py::arg("frb_subband_fmin_MHz") = std::vector<double>(),
             py::arg("frb_subband_fmax_MHz") = std::vector<double>(),
             py::arg("frb_gap_sec") = 0.0,
             py::arg("num_frb_simulator_threads") = 0,
             py::arg("single_pulse_queue_size") = 0,
             "num_randomizer_threads (>= 1): size of the randomizer-thread pool that\n"
             "parallelizes per-beam randomize() within a set; the caller sizes it\n"
             "(run_fake_xengine uses min(nbeams, num_vcpus/2)). normalized (default\n"
             "True): calibrate scales/offsets to the metadata's per-zone noise variance\n"
             "(else arbitrary uniform-junk). gaussian (default True): simulated Gaussian\n"
             "int4 data clamped to [-7,+7] (else uniform [-8,+7]). frame_set_queue_size\n"
             "(default 4): output-queue depth (how many randomized sets the producer may\n"
             "stay ahead of the consumer).\n\n"
             "simulate_frbs (default False): inject simulated FRBs -- the producer keeps\n"
             "one 'active' pulse per beam, placed at a random phase within the chunk\n"
             "where it is assigned, and replaced once entirely in the past. Requires\n"
             "normalized=True and gaussian=True, plus the remaining args:\n"
             "frb_dm0/frb_max_dm (DM in [0, frb_max_dm], log(DM + frb_dm0) uniform),\n"
             "frb_max_width_ms (intrinsic width log-uniform over [min(dt/3, wmax), wmax]),\n"
             "frb_snr (matched-filter SNR over the pulse's subband),\n"
             "frb_subband_fmin_MHz/frb_subband_fmax_MHz (equal-length lists; each pulse\n"
             "picks one subband uniformly at random; each subband must overlap the band),\n"
             "frb_gap_sec (>= 0, default 0: extra padding in seconds between consecutive\n"
             "FRBs on a beam, rounded to whole time samples),\n"
             "num_frb_simulator_threads (>= 1) and single_pulse_queue_size (>= 1;\n"
             "~nbeams recommended, since up to nbeams pulses can be popped per chunk).\n"
             "Injected FRBs are recorded as events, retrievable via pop_events().")
        .def_readonly("nbeams", &SimulatedFrameFactory::nbeams)
        .def_property_readonly("num_randomizer_threads",
            [](const SimulatedFrameFactory &f) { return f.params.num_randomizer_threads; })
        .def_property_readonly("normalized",
            [](const SimulatedFrameFactory &f) { return f.params.normalized; })
        .def_property_readonly("gaussian",
            [](const SimulatedFrameFactory &f) { return f.params.gaussian; })
        .def_property_readonly("frame_set_queue_size",
            [](const SimulatedFrameFactory &f) { return f.params.frame_set_queue_size; })
        .def_property_readonly("simulate_frbs",
            [](const SimulatedFrameFactory &f) { return f.params.simulate_frbs; })
        .def_property_readonly("frb_dm0",
            [](const SimulatedFrameFactory &f) { return f.params.frb_dm0; })
        .def_property_readonly("frb_max_dm",
            [](const SimulatedFrameFactory &f) { return f.params.frb_max_dm; })
        .def_property_readonly("frb_max_width_ms",
            [](const SimulatedFrameFactory &f) { return f.params.frb_max_width_ms; })
        .def_property_readonly("frb_snr",
            [](const SimulatedFrameFactory &f) { return f.params.frb_snr; })
        .def_property_readonly("frb_subband_fmin_MHz",
            [](const SimulatedFrameFactory &f) { return f.params.frb_subband_fmin_MHz; })
        .def_property_readonly("frb_subband_fmax_MHz",
            [](const SimulatedFrameFactory &f) { return f.params.frb_subband_fmax_MHz; })
        .def_property_readonly("frb_gap_sec",
            [](const SimulatedFrameFactory &f) { return f.params.frb_gap_sec; })
        .def_property_readonly("num_frb_simulator_threads",
            [](const SimulatedFrameFactory &f) { return f.params.num_frb_simulator_threads; })
        .def_property_readonly("single_pulse_queue_size",
            [](const SimulatedFrameFactory &f) { return f.params.single_pulse_queue_size; })
        .def("get_frame_set", &SimulatedFrameFactory::get_frame_set,
            py::call_guard<py::gil_scoped_release>(),
            "Block until a randomized AssembledFrameSet is available and return it\n"
            "(FIFO / allocator order).\n\n"
            "Returns:\n"
            "    The next AssembledFrameSet, or None if the factory was cleanly\n"
            "    stopped (normal end of production -- the consumer loop's signal\n"
            "    to wind down).\n\n"
            "Raises:\n"
            "    RuntimeError: Re-raises the factory's saved root-cause error if\n"
            "    it was stopped by an error.")
        .def("stop", [](SimulatedFrameFactory &self) { self.stop(); },
            py::call_guard<py::gil_scoped_release>(),
            "Stop the factory (and its allocator); wakes all threads. Idempotent.\n"
            "This is a clean stop (normal termination): a blocked or later\n"
            "get_frame_set() call returns None rather than raising.")

        .def("pop_events", &SimulatedFrameFactory::pop_events,
            py::call_guard<py::gil_scoped_release>(),
            "Return the FRB-injection events recorded since the last call, as an FrbEventList\n"
            "(one event per injected FRB, empty if there were none), and clear the internal list.\n\n"
            "Each event's ``fpga_timestamps`` entry is the arrival time at the lowest frequency of the\n"
            "FULL band (not of the pulse's subband). Its ``tree_indices`` and ``rfi_probs``\n"
            "entries are 0.")
    ;

    // CudaStreamPool: always accessed via shared_ptr.
    // Stream members are exposed to python as CudaStreamWrapper objects.
    // No class docstring here: CudaStreamPool's docstring lives in the Python
    // injector (pirate_frb/core/CudaStreamPool.py), since its Python interface is
    // the injected stream accessors that return ksgpu.CudaStreamWrapper objects
    // (option 2 in notes/docstrings.md).
    py::class_<CudaStreamPool, std::shared_ptr<CudaStreamPool>>(m, "CudaStreamPool")
        .def(py::init([](int num_compute_streams, int compute_stream_priority) {
            return CudaStreamPool::create(num_compute_streams, compute_stream_priority);
        }), 
          py::arg("num_compute_streams"),
          py::arg("compute_stream_priority") = 0
        )
        .def_readonly("pool_id", &CudaStreamPool::pool_id)
        .def_readonly("num_compute_streams", &CudaStreamPool::num_compute_streams)
        .def_property_readonly("g2h_stream",
            [](const CudaStreamPool &self) { return self.g2h_stream; })
        .def_property_readonly("low_priority_h2g_stream",
            [](const CudaStreamPool &self) { return self.low_priority_h2g_stream; })
        .def_property_readonly("high_priority_h2g_stream",
            [](const CudaStreamPool &self) { return self.high_priority_h2g_stream; })
        .def_property_readonly("compute_streams",
            [](const CudaStreamPool &self) { return self.compute_streams; })
    ;

    py::class_<FrequencySubbands>(m, "FrequencySubbands",
        "Low-level helper class, used internally to represent a set of frequency\n"
        "subbands searched by the peak-finding kernel. (Searching subbands, rather\n"
        "than only the full band, improves SNR for bursts that do not span the full\n"
        "frequency range.) A python caller will probably not need to use this class!\n\n"
        "The details of the subband representation are nontrivial to explain -- see the\n"
        "pirate tex notes, section \"Subband search\", whose subsection\n"
        "\"Parameterization of subbands\" explains them with examples and plots.\n\n"
        "The low-level C++ class can be constructed in one of four ways::\n\n"
        "    FrequencySubbands()                            # full-band only\n"
        "    FrequencySubbands(subband_counts)              # e.g. [5,9,7,3,1]\n"
        "    FrequencySubbands(subband_counts, fmin, fmax)  # optional fmin/fmax in MHz\n\n"
        "    # Same subbands as 'pirate_frb dev make_subbands FMIN FMAX THRESH -r PF_RANK'\n"
        "    FrequencySubbands.from_threshold(fmin, fmax, threshold, pf_rank=4)")
          // Constructors
          .def(py::init<>())  // default constructor
          .def(py::init<const std::vector<long> &>(), py::arg("subband_counts"))
          .def(py::init<const std::vector<long> &, double, double>(),
               py::arg("subband_counts"), py::arg("fmin"), py::arg("fmax"))
          // Data members (readonly since they are computed from subband_counts)
          .def_readonly("subband_counts", &FrequencySubbands::subband_counts)
          .def_readonly("pf_rank", &FrequencySubbands::pf_rank)
          .def_readonly("N", &FrequencySubbands::N)
          .def_readonly("M", &FrequencySubbands::M)
          .def_readonly("m_to_n", &FrequencySubbands::m_to_n)
          .def_readonly("m_to_d", &FrequencySubbands::m_to_d)
          .def_readonly("n_to_flo", &FrequencySubbands::n_to_flo)
          .def_readonly("n_to_fhi", &FrequencySubbands::n_to_fhi)
          .def_readonly("n_to_level", &FrequencySubbands::n_to_level)
          .def_readonly("n_to_mbase", &FrequencySubbands::n_to_mbase)
          .def_readonly("f_to_freq", &FrequencySubbands::f_to_freq)
          .def_readonly("fmin", &FrequencySubbands::fmin)
          .def_readonly("fmax", &FrequencySubbands::fmax)
          // Inline methods
          .def("m_to_flo", &FrequencySubbands::m_to_flo, py::arg("m"))
          .def("m_to_fhi", &FrequencySubbands::m_to_fhi, py::arg("m"))
          // Methods with ostream arguments: wrap to return strings
          .def("show", [](const FrequencySubbands &self) {
              std::ostringstream os;
              self.show(os);
              return os.str();
          })
          .def("show_compact", [](const FrequencySubbands &self) {
              std::stringstream ss;
              self.show_compact(ss);
              return ss.str();
          })
          .def("to_string", &FrequencySubbands::to_string)
          // Static methods
          .def_static("from_threshold", &FrequencySubbands::from_threshold,
               py::arg("fmin"), py::arg("fmax"), py::arg("threshold"), py::arg("pf_rank") = 4)
          .def_static("restrict_subband_counts", &FrequencySubbands::restrict_subband_counts,
               py::arg("subband_counts"), py::arg("early_trigger_level"),
               "\"Restrict\" a config's toplevel subband counts to one tree of that config.\n\n"
               "Truncates ``subband_counts`` by ``early_trigger_level`` levels (a no-op if it\n"
               "is zero), then clamps each surviving level to the number of bands that fit in\n"
               "the smaller tree. The result is always a SUBSET of the input band set.\n\n"
               "Throws unless ``can_early_trigger(subband_counts, early_trigger_level)``.\n\n"
               "Args:\n"
               "    subband_counts: the config's toplevel ``frequency_subband_counts``.\n"
               "    early_trigger_level: 0 for the main tree, 1 or more for early triggers.")
          .def_static("can_early_trigger", &FrequencySubbands::can_early_trigger,
               py::arg("subband_counts"), py::arg("early_trigger_level"),
               "True if ``restrict_subband_counts()`` is well-defined for this pair.\n\n"
               "Two conditions: the truncation must be in range\n"
               "(``early_trigger_level <= pf_rank``), and the early-trigger tree's own full\n"
               "band must already be one of the config's bands -- otherwise the early trigger\n"
               "would ADD a subband that the config never asked to search.\n\n"
               "``DedispersionConfig.validate()`` requires this for every early-trigger level\n"
               "the config can produce, so a config which validates never trips it.")
          .def_static("validate_subband_counts", &FrequencySubbands::validate_subband_counts,
               py::arg("subband_counts"))
          .def_static("make_random_subband_counts",
               [](py::object pf_rank) -> std::vector<long> {
                   if (pf_rank.is_none()) {
                       return FrequencySubbands::make_random_subband_counts();
                   } else {
                       return FrequencySubbands::make_random_subband_counts(pf_rank.cast<long>());
                   }
               },
               py::arg("pf_rank") = py::none(),
               "Generate random subband counts.\n\n"
               "Args:\n"
               "    pf_rank: Peak-finding rank, or None to choose randomly\n\n"
               "Returns:\n"
               "    Random subband_counts vector")
          .def_static("make_random", &FrequencySubbands::make_random)
    ;

    // DedispersionConfig::PrimaryTree (nested struct)
    py::class_<DedispersionConfig::PrimaryTree>(m, "PrimaryTree",
        "Helper class for DedispersionConfig (one element of the 'primary_trees' member).\n\n"
        "DedispersionConfig.primary_trees is a list of PrimaryTrees. Each PrimaryTree is a\n"
        "\"dataclass\" with four members as shown below. (See also\n"
        "configs/dedispersion/chord_sb2_et.yml for yaml representation.)\n\n"
        "Constructed either with default (zero) values::\n\n"
        "    pt = PrimaryTree()\n\n"
        "or with all four members::\n\n"
        "    pt = PrimaryTree(num_early_triggers, max_width,\n"
        "                     wt_dm_downsampling, wt_time_downsampling)")
          .def(py::init<>(),
               "Create a PrimaryTree with default (zero) values.")
          .def(py::init([](long num_early_triggers, long max_width,
                          long wt_dm_downsampling, long wt_time_downsampling) {
                   DedispersionConfig::PrimaryTree pt;
                   pt.num_early_triggers = num_early_triggers;
                   pt.max_width = max_width;
                   pt.wt_dm_downsampling = wt_dm_downsampling;
                   pt.wt_time_downsampling = wt_time_downsampling;
                   return pt;
               }),
               py::arg("num_early_triggers"),
               py::arg("max_width"),
               py::arg("wt_dm_downsampling"),
               py::arg("wt_time_downsampling"),
               "Create a PrimaryTree.\n\n"
               "Args:\n"
               "    num_early_triggers: Number of early triggers (early_trigger_level = 1..num_early_triggers)\n"
               "    max_width: Maximum width of peak-finding kernel (in tree time samples)\n"
               "    wt_dm_downsampling: DM downsampling factor for weights\n"
               "    wt_time_downsampling: Time downsampling factor for weights\n\n"
               "Both wt_* factors must be >= the tree's own {dm,time}_downsampling, which are\n"
               "not config fields (see DedispersionTree).")
          .def_readwrite("num_early_triggers", &DedispersionConfig::PrimaryTree::num_early_triggers,
               "Number of early triggers (early_trigger_level = 1..num_early_triggers, can be zero)")
          .def_readwrite("max_width", &DedispersionConfig::PrimaryTree::max_width,
               "Maximum width of peak-finding kernel (in tree time samples)")
          .def_readwrite("wt_dm_downsampling", &DedispersionConfig::PrimaryTree::wt_dm_downsampling,
               "DM downsampling factor of weights array (must be >= the tree's dm_downsampling)")
          .def_readwrite("wt_time_downsampling", &DedispersionConfig::PrimaryTree::wt_time_downsampling,
               "Time downsampling factor of weights array (must be >= the tree's time_downsampling)")
          .def("__repr__", [](const DedispersionConfig::PrimaryTree &self) {
               std::ostringstream os;
               os << "PrimaryTree(num_early_triggers=" << self.num_early_triggers
                  << ", max_width=" << self.max_width
                  << ", wt_dm_downsampling=" << self.wt_dm_downsampling
                  << ", wt_time_downsampling=" << self.wt_time_downsampling << ")";
               return os.str();
          })
    ;

    py::class_<ResourceTracker>(m, "ResourceTracker")
          .def(py::init<>())
          .def("add_kernel", &ResourceTracker::add_kernel,
               py::arg("key"), py::arg("gmem_bw_nbytes"))
          .def("add_memcpy_h2g", &ResourceTracker::add_memcpy_h2g,
               py::arg("key"), py::arg("nbytes"))
          .def("add_memcpy_g2h", &ResourceTracker::add_memcpy_g2h,
               py::arg("key"), py::arg("nbytes"))
          .def("add_gmem_bw", &ResourceTracker::add_gmem_bw,
               py::arg("key"), py::arg("gmem_bw_nbytes"))
          .def("add_hmem_bw", &ResourceTracker::add_hmem_bw,
               py::arg("key"), py::arg("hmem_bw_nbytes"))
          .def("add_gmem_footprint", &ResourceTracker::add_gmem_footprint,
               py::arg("key"), py::arg("gmem_footprint_nbytes"), py::arg("align") = false)
          .def("add_hmem_footprint", &ResourceTracker::add_hmem_footprint,
               py::arg("key"), py::arg("hmem_footprint_nbytes"), py::arg("align") = false)
          .def("get_gmem_bw", &ResourceTracker::get_gmem_bw,
               py::arg("key") = "")
          .def("get_hmem_bw", &ResourceTracker::get_hmem_bw,
               py::arg("key") = "")
          .def("get_h2g_bw", &ResourceTracker::get_h2g_bw,
               py::arg("key") = "")
          .def("get_g2h_bw", &ResourceTracker::get_g2h_bw,
               py::arg("key") = "")
          .def("get_gmem_footprint", &ResourceTracker::get_gmem_footprint,
               py::arg("key") = "")
          .def("get_hmem_footprint", &ResourceTracker::get_hmem_footprint,
               py::arg("key") = "")
          .def("clone", &ResourceTracker::clone)
          .def("__iadd__", &ResourceTracker::operator+=, py::return_value_policy::reference)
          .def("to_yaml_string", &ResourceTracker::to_yaml_string,
               py::arg("multiplier"), py::arg("fine_grained"))
    ;

    // DedispersionTree: data class representing output of dedisperser for one choice of
    // (primary tree, early trigger). Not constructible from python: the DedispersionPlan
    // constructor is the only source of trees, and everything that INTERPRETS a tree
    // (argmax decoding, yaml I/O) is a DedispersionPlan method -- see DedispersionTree.hpp.
    //
    // Most def_readonly members below are documented as a bullet in the class docstring
    // rather than with a per-member docstring: that renders compactly and keeps them out
    // of the sphinx sidebar (see notes/docstrings.md). The handful needing more than a
    // line carry their own docstring instead.
    py::class_<DedispersionTree>(m, "DedispersionTree",
        "Output geometry of the dedisperser, for one (primary tree, early trigger) pair.\n"
        "\n"
        "This is what a downstream consumer needs in order to interpret dedispersion\n"
        "outputs: the output array shapes and the frequency subbands searched. The methods\n"
        "which INTERPRET a tree -- decoding argmax tokens, the subband index\n"
        "mappings -- are DedispersionPlan methods taking an ``itree``.\n"
        "\n"
        "A tree is not constructible on its own: trees come from ``plan.trees``, and the\n"
        "DedispersionPlan constructor is the only implementation of the geometry. Use\n"
        "``DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)`` to get at them\n"
        "with no GPU -- which is what lets archived variance maps be analyzed anywhere.\n"
        "\n"
        "Note ``plan.trees`` builds a new list on every attribute access, but its elements\n"
        "are the plan's own trees, not copies (and each keeps the plan alive).\n"
        "\n"
        "Trees are enumerated by primary tree, then by DECREASING early-trigger level\n"
        "(earliest trigger first, then the main ``early_trigger_level=0`` tree). To go from a\n"
        "``(primary_tree_index, early_trigger_level)`` pair to a tree index, use\n"
        "``DedispersionPlan.dedispersion_tree_index()``; the reverse is just reading those two\n"
        "attributes of ``plan.trees[itree]``.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``primary_tree_index`` (int) -- the primary tree this belongs to. Also selects the\n"
        "  associated stage1 tree, whose input is downsampled in time by\n"
        "  ``2**primary_tree_index``.\n"
        "- ``early_trigger_level`` (int) -- 0 for the main tree, 1 or more for early triggers\n"
        "  (larger means earlier).\n"
        "- ``amb_rank`` (int) -- ambient rank of this tree (the dd_rank of the associated\n"
        "  stage1 tree).\n"
        "- ``dd_rank`` (int) -- active dedispersion rank of this tree.\n"
        "- ``primary_tree_rank`` (int) -- rank of this tree's primary-tree family, from which\n"
        "  its early triggers count down.\n"
        "- ``nt_ds`` (int) -- downsampled time samples per chunk, i.e.\n"
        "  ``config.time_samples_per_chunk`` divided by ``2**primary_tree_index``.\n"
        "- ``frequency_subbands`` (FrequencySubbands) -- the subbands searched in this tree.\n"
        "  In an early-trigger tree, can be a strict subset of the config's subbands.\n"
        "- ``primary_tree`` (PrimaryTree) -- an exact copy of\n"
        "  ``config.primary_trees[primary_tree_index]``\n"
        "  (nothing is resolved into it -- the resolved factors are ``dm_downsampling`` and\n"
        "  ``time_downsampling`` below).\n"
        "- ``nprofiles`` (int) -- number of peak-finder time profiles, equal to\n"
        "  ``1 + 3*log2(primary_tree.max_width)``.\n"
        "- ``ndm_out``, ``nt_out`` (int) -- this tree's ``coarse_snr`` and ``argmax_token`` arrays\n"
        "  have shape ``(beams_per_batch, ndm_out, nt_out)``.\n"
        "- ``ndm_wt``, ``nt_wt`` (int) -- DM and time axes of this tree's weights array, see wt_shape().\n"
        "- ``dm_min``, ``dm_max`` (float) -- DM range searched by this tree, in pc/cm^3.\n"
        "- ``trigger_frequency`` (float) -- trigger frequency in MHz, for early-trigger trees.\n"
        "\n"
        "``dm_min``, ``dm_max`` and ``trigger_frequency`` are display values only: they\n"
        "round-trip lossily through yaml (~6 significant digits), and no decode path reads\n"
        "them.")
          .def_readonly("primary_tree_index", &DedispersionTree::primary_tree_index)
          .def_readonly("early_trigger_level", &DedispersionTree::early_trigger_level)
          .def_readonly("amb_rank", &DedispersionTree::amb_rank)
          .def_readonly("dd_rank", &DedispersionTree::dd_rank)
          .def_readonly("nt_ds", &DedispersionTree::nt_ds)
          .def_readonly("tree_rank", &DedispersionTree::tree_rank,
               "This tree's own rank, ``amb_rank + dd_rank``. Equal to\n"
               "``primary_tree_rank - early_trigger_level``.")
          .def_readonly("toplevel_tree_rank", &DedispersionTree::toplevel_tree_rank,
               "The ``toplevel_tree_rank`` of the config this tree came from.")
          .def_readonly("primary_tree_rank", &DedispersionTree::primary_tree_rank,
               "Rank of this tree's primary-tree family, ``toplevel_tree_rank`` minus one if\n"
               "``primary_tree_index > 0`` (a downsampled primary tree gives up one rank).\n"
               "The family's early triggers then run from this rank down: ``tree_rank =\n"
               "primary_tree_rank - early_trigger_level``.")
          .def("n_to_toplevel_flo", &DedispersionTree::n_to_toplevel_flo, py::arg("n"),
               "Lowest toplevel tree-freq channel of subband ``n`` (INCLUSIVE).\n\n"
               "Channels of the ``2**toplevel_tree_rank`` gridding, so subbands of\n"
               "different trees of one config are directly comparable.")
          .def("n_to_toplevel_fhi", &DedispersionTree::n_to_toplevel_fhi, py::arg("n"),
               "One past the highest toplevel tree-freq channel of subband ``n``\n"
               "(EXCLUSIVE), matching ``FrequencySubbands.n_to_fhi``. Note\n"
               "``DedispersionPlan.decode_argmax()`` reports an inclusive ``fmax``, i.e.\n"
               "``n_to_toplevel_fhi(n) - 1``.")
          .def_readonly("frequency_subbands", &DedispersionTree::frequency_subbands)
          .def_readonly("primary_tree", &DedispersionTree::primary_tree)
          .def_readonly("dm_downsampling", &DedispersionTree::dm_downsampling,
               "DM downsampling factor of the coarse SNR array, relative to this tree:\n"
               "``2**ceil(dd_rank/2)``, one output DM per warp of the GPU kernel's second\n"
               "dedispersion stage (whose rank is ``dd_rank1`` in kernel code).\n\n"
               "NOT a config field: it is fixed by the GPU kernel's warp geometry, and\n"
               "``ceil(dd_rank/2)`` varies within a primary-tree family, so no single\n"
               "per-primary-tree value could be right for all of its trees.\n\n"
               "The peak-finder's extra-DM bit count is ``K = log2(dm_downsampling) -\n"
               "frequency_subbands.pf_rank`` (``ReferencePeakFindingKernel.xdm_rank``): the\n"
               "width of the ``mu`` byte of an argmax token. It can be nonzero in any\n"
               "tree: early triggers raise it, and so does a short\n"
               "``frequency_subband_counts`` in the config.")
          .def_readonly("time_downsampling", &DedispersionTree::time_downsampling,
               "Time downsampling factor of the coarse SNR array, relative to this tree.\n"
               "Equal to ``dm_downsampling``, and likewise not a config field.\n\n"
               "This value is the cdd2 registry key's ``Dout`` (``nt_out = nt_ds /\n"
               "time_downsampling``), so pinning it to ``2**ceil(dd_rank/2)`` is also a statement\n"
               "about which GPU kernels are compiled -- see the Dout invariant in\n"
               "pirate_frb.cuda_generator.cdd2_dout().")
          .def_readonly("nprofiles", &DedispersionTree::nprofiles)
          .def_readonly("ndm_out", &DedispersionTree::ndm_out)
          .def_readonly("ndm_wt", &DedispersionTree::ndm_wt)
          .def_readonly("nt_out", &DedispersionTree::nt_out)
          .def_readonly("nt_wt", &DedispersionTree::nt_wt)
          .def("wt_shape", [](const DedispersionTree &self, long nbeams) { return py::tuple(py::cast(self.wt_shape(nbeams))); },
               py::arg("nbeams"),
               "Shape of this tree's peak-finding weights, for 'nbeams' beams. This is the tuple\n"
               "(nbeams, ndm_wt, nt_wt, frequency_subbands.N, nprofiles).")
          .def("wt_nelts", &DedispersionTree::wt_nelts, py::arg("nbeams"),
               "Number of elements of this tree's peak-finding weights, for 'nbeams' beams (see wt_shape()).")
          .def_readonly("dm_min", &DedispersionTree::dm_min)
          .def_readonly("dm_max", &DedispersionTree::dm_max)
          .def_readonly("trigger_frequency", &DedispersionTree::trigger_frequency)
    ;

    m.def("peak_finding_test_tolerance", &peak_finding_test_tolerance,
          py::arg("dtype"), py::arg("n"), py::arg("ref_max"),
          "Tolerance for comparing a peak-finding 'coarse_snr' array against a reference,\n"
          "as the (epsabs, epsrel) pair that ksgpu.assert_arrays_equal() expects.\n\n"
          "Exposed so that the end-to-end server test (pirate_frb/tests/test_server.py)\n"
          "and GpuDedisperser::test_one() share ONE definition of the tolerance, rather\n"
          "than each carrying its own hand-tuned constant.\n\n"
          "Args:\n"
          "    dtype: dedisperser dtype (float16 or float32).\n"
          "    n: primary_tree_index + tree_rank of the tree being compared.\n"
          "    ref_max: max |value| over the REFERENCE array. The largest values are assumed to be of\n"
          "        order 1 or more, once the tree is full.\n\n"
          "Returns:\n"
          "    (epsabs, epsrel) tuple.");

    // Thread affinity functions
    m.def("set_thread_affinity", &set_thread_affinity,
          py::arg("vcpu_list"),
          "Set the calling thread's CPU affinity to the specified vCPUs.\n\n"
          "Args:\n"
          "    vcpu_list: List of vCPU indices. If empty, this is a no-op.\n\n"
          "Raises:\n"
          "    RuntimeError: If a vCPU index is out of range or the system call fails.");

    m.def("get_thread_affinity", &get_thread_affinity,
          "Get the calling thread's CPU affinity mask.\n\n"
          "Returns:\n"
          "    List of vCPU indices that the thread is allowed to run on.");

    // XEngineMetadata: documents file format for communication between X-engine and FRB nodes.
    // Skipped methods: to_yaml() [YAML::Emitter arg], from_yaml() [YamlFile arg]
    py::class_<XEngineMetadata, std::shared_ptr<XEngineMetadata>>(m, "XEngineMetadata",
        "Metadata sent over the wire by X-engine nodes to FRB nodes at the\n"
        "start of every TCP stream. Also used for bookkeeping in several\n"
        "places (allocator's canonical copy, per-frame ASDF projection, etc).\n\n"
        "See configs/xengine_metadata.yml for an example with per-field documentation.\n\n"
        "Obtained from XEngineMetadata.from_yaml_file(),\n"
        "XEngineMetadata.from_yaml_string(), XEngineMetadata.make_fiducial(),\n"
        "FrbSearchClient.xengine_metadata, or AssembledFrameSet.metadata.")
          .def(py::init<>())
          .def_readonly_static("CURRENT_VERSION", &XEngineMetadata::current_version,
               "The version number that validate() accepts")
          .def_readwrite("version", &XEngineMetadata::version,
               "Version number of the metadata format")
          .def_readwrite("zone_nfreq", &XEngineMetadata::zone_nfreq,
               "Number of frequency channels in each zone")
          .def_readwrite("zone_nfreq_coarse", &XEngineMetadata::zone_nfreq_coarse,
               "Number of coarse channels in each zone: the telescope's channels before\n"
               "upchannelization. Each element must divide the element of zone_nfreq.")
          .def_readwrite("zone_freq_edges", &XEngineMetadata::zone_freq_edges,
               "Frequency band edges in MHz (length nzones+1, monotone increasing)")
          .def_readwrite("freq_channels", &XEngineMetadata::freq_channels,
               "Which frequency channels are present. MEANINGFUL when the\n"
               "metadata is associated with one specific X-engine sender\n"
               "(the wire-protocol case, or a FakeXEngine Worker).\n\nOtherwise\n"
               "(bookkeeping contexts where no specific sender is distinguished,\n"
               "e.g. the allocator's canonical copy, FrbServer, AssembledFrame's\n"
               "metadata) the convention is to set this to an empty list, which\n"
               "we call 'frequency-scrubbed'.")
          .def_readwrite("beamset", &XEngineMetadata::beamset,
               "Integer identifier for this set of beams")
          .def_readwrite("beam_ids", &XEngineMetadata::beam_ids,
               "Beam identifiers (length nbeams)")
          .def_readwrite("beam_positions_x", &XEngineMetadata::beam_positions_x,
               "Direction cosine b.x in grid frame, length nbeams")
          .def_readwrite("beam_positions_y", &XEngineMetadata::beam_positions_y,
               "Direction cosine b.y in grid frame, length nbeams")
          .def_readwrite("unix_ns_at_seq_0", &XEngineMetadata::unix_ns_at_seq_0,
               "UNIX nanoseconds at FPGA seq=0")
          .def_readwrite("dt_ns_per_seq", &XEngineMetadata::dt_ns_per_seq,
               "Nanoseconds per FPGA seq tick")
          .def_readwrite("seq_per_frb_time_sample", &XEngineMetadata::seq_per_frb_time_sample,
               "FPGA seq ticks per FRB time sample")
          .def_readwrite("tel_origin_itrs_lat_deg", &XEngineMetadata::tel_origin_itrs_lat_deg,
               "Telescope ITRS latitude in degrees")
          .def_readwrite("tel_origin_itrs_lon_deg", &XEngineMetadata::tel_origin_itrs_lon_deg,
               "Telescope ITRS longitude in degrees")
          .def_readwrite("tel_grid_x_axis", &XEngineMetadata::tel_grid_x_axis,
               "Grid x-axis unit vector (topocentric, length 3)")
          .def_readwrite("tel_grid_y_axis", &XEngineMetadata::tel_grid_y_axis,
               "Grid y-axis unit vector (topocentric, length 3)")
          .def_readwrite("tel_dish_elev_axis", &XEngineMetadata::tel_dish_elev_axis,
               "Dish elevation-axis unit vector (topocentric, length 3)")
          .def_readwrite("tel_dish_vert_axis", &XEngineMetadata::tel_dish_vert_axis,
               "Dish vertical-axis unit vector (topocentric, length 3)")
          .def_readwrite("tel_dish_coelev_deg", &XEngineMetadata::tel_dish_coelev_deg,
               "Dish coelevation in degrees (angle from vertical, north positive)")
          .def_readwrite("tel_dish_separation_x_m", &XEngineMetadata::tel_dish_separation_x_m,
               "Dish separation along grid x-axis in meters")
          .def_readwrite("tel_dish_separation_y_m", &XEngineMetadata::tel_dish_separation_y_m,
               "Dish separation along grid y-axis in meters")
          .def_readwrite("noise_variance", &XEngineMetadata::noise_variance,
               "Per-zone noise variance, length nzones (=len(zone_nfreq))")
          .def("validate", &XEngineMetadata::validate,
               "Validate that all members have sensible values")
          .def("get_total_nfreq", &XEngineMetadata::get_total_nfreq,
               "Returns sum of zone_nfreq (total frequency channels)")
          .def("get_nbeams", &XEngineMetadata::get_nbeams,
               "Returns the number of beams (= len(beam_ids))")
          .def("get_channel_freq_edges", &XEngineMetadata::get_channel_freq_edges,
               "Per-channel frequency edges (length get_total_nfreq()+1), expanded\n"
               "from the zone structure (equal channel width within each zone)")
          .def("get_channel_variances", &XEngineMetadata::get_channel_variances,
               "Per-channel noise variance (length get_total_nfreq()):\n"
               "noise_variance[z] broadcast across zone z's channels")
          .def("to_yaml_string", &XEngineMetadata::to_yaml_string,
               py::arg("verbose") = false,
               "Serialize to YAML string.\n\n"
               "Args:\n"
               "    verbose: Include explanatory comments")
          .def_static("from_yaml_string", &XEngineMetadata::from_yaml_string,
               py::arg("s"),
               "Parse XEngineMetadata from a YAML string")
          .def_static("from_yaml_file", &XEngineMetadata::from_yaml_file,
               py::arg("filename"),
               "Parse XEngineMetadata from a YAML file")
          .def_static("make_fiducial", &XEngineMetadata::make_fiducial,
               py::arg("zone_nfreq"), py::arg("zone_nfreq_coarse"), py::arg("zone_freq_edges"),
               py::arg("beam_ids"), py::arg("time_sample_ms"),
               "Return a fully-valid XEngineMetadata with placeholder telescope and\n"
               "timekeeping values. noise_variance defaults to {1.0, ...} of length\n"
               "nzones, beamset defaults to 0, and beam_positions_{x,y} are arranged\n"
               "on a deterministic 2D grid spanning [-0.1, +0.1]. The timekeeping\n"
               "fields are chosen so the resulting time sample length matches\n"
               "time_sample_ms (rounded to the closest integer seq tick count).\n"
               "Throws if time_sample_ms < 0.5. Caller may further patch fields\n"
               "before calling validate().")
          .def_static("make_random", &XEngineMetadata::make_random,
               "Return a fully-valid XEngineMetadata with all fields randomized\n"
               "within validity bounds (small scale: 1-4 zones, 1-8 beams, etc.).\n"
               "Used for fuzz-style coverage of code paths that consume metadata.")
    ;

    // FakeXEngine: simulates multiple upstream X-engine nodes sending data to a receiver.
    // Driven externally by a controller thread that submits SEND_JUNK commands
    // via enqueue_send_junk() and synchronizes via wait_until_processed().
    // The Params struct is not bound: the constructor takes its fields as individual
    // kwargs, and selected fields are exposed as read-only properties routed through
    // self.params (so the python-side surface is unchanged by the Params refactor).
    // Skipped members: workers, is_stopped_cache (internal state)
    // Skipped methods: make_worker_metadata, worker_main, _worker_main, _send_all (private)
    py::class_<FakeXEngine, std::shared_ptr<FakeXEngine>>(m, "FakeXEngine",
        "Simulates multiple upstream X-engine nodes sending data to a receiver.\n\n"
        "The command-line utility 'pirate_frb run fake_xengine' is intended to be the\n"
        "main interface to the fake X-engine code, and uses this class under the hood\n"
        "(paired with a SimulatedFrameFactory, which supplies the simulated data).\n"
        "Use the class directly only if you need something the CLI does not expose.\n\n"
        "Creates 'nworkers' worker threads in the constructor; each worker\n"
        "waits on a per-worker command queue. An external controller thread\n"
        "drives the workers by calling enqueue_send_junk(worker_id, minichunk_index)\n"
        "and wait_until_processed(worker_id, minichunk_index).\n\n"
        "Workers are assigned round-robin to IP addresses. nworkers must be a\n"
        "multiple of len(ip_addrs). Worker threads inherit the vcpu affinity\n"
        "of the thread that calls the constructor -- Python callers MUST\n"
        "instantiate FakeXEngine inside a ThreadAffinity context manager.\n\n"
        "Usage (schematic; see run_fake_xengine.py for more details)::\n\n"
        "    xmd = XEngineMetadata.from_yaml_file('...')\n"
        "    with ThreadAffinity(vcpu_list):\n"
        "        fxe = FakeXEngine(xmd, ['10.0.0.2:5000', '10.0.1.2:5000'], 64,\n"
        "                          time_samples_per_chunk=32768,\n"
        "                          rpc_address='10.0.0.2:6000')  # paced=True (default)\n"
        "                                                        # requires an rpc_address\n"
        "        # Spawn a controller thread (under the same affinity) that\n"
        "        # calls fxe.enqueue_send_junk / fxe.wait_until_processed in a loop.\n"
        "    # ... wait ...\n"
        "    fxe.stop()   # signals workers and any in-flight entry points to exit")
          .def(py::init([](const std::shared_ptr<const XEngineMetadata> &xmd,
                           const std::vector<std::string> &ip_addrs,
                           int nworkers, long time_samples_per_chunk,
                           bool debug, bool paced, long pacing_budget_chunks,
                           const std::string &rpc_address) {
               FakeXEngine::Params params;
               params.xmd = xmd;
               params.ip_addrs = ip_addrs;
               params.nworkers = nworkers;
               params.time_samples_per_chunk = time_samples_per_chunk;
               params.debug = debug;
               params.paced = paced;
               params.pacing_budget_chunks = pacing_budget_chunks;
               params.rpc_address = rpc_address;
               return std::make_shared<FakeXEngine>(params);
          }),
               py::arg("xmd"), py::arg("ip_addrs"), py::arg("nworkers"),
               py::arg("time_samples_per_chunk"),
               py::arg("debug") = false,
               py::arg("paced") = true,
               py::arg("pacing_budget_chunks") = long(constants::default_server_max_unprocessed_chunks - 1),
               py::arg("rpc_address") = "",
               "Create a FakeXEngine and spawn 'nworkers' worker threads.\n\n"
               "Workers inherit the vcpu affinity of the calling thread, so the\n"
               "Python caller MUST invoke this constructor inside a ThreadAffinity\n"
               "context manager.\n\n"
               "Args:\n"
               "    xmd: X-engine metadata defining frequency zones and beams.\n"
               "        Passed as a shared_ptr -- the FakeXEngine retains a\n"
               "        non-mutating reference. xmd.freq_channels is ignored --\n"
               "        per-worker freq_channels is built internally by\n"
               "        round-robin assignment of channels to workers.\n"
               "    ip_addrs: List of receiver addresses in 'ip:port' format\n"
               "    nworkers: Number of worker threads (must be a multiple of len(ip_addrs))\n"
               "    time_samples_per_chunk: Receiver-side chunk size (must equal\n"
               "        the FrbServer's AssembledFrameAllocator.time_samples_per_chunk).\n"
               "        Must be positive and a multiple of 256.\n"
               "    debug: Adds real-time debugging checks with nontrivial\n"
               "        cpu/network cost, and unbounded memory usage. Useful for\n"
               "        unit tests, but don't use in production!\n"
               "    paced (default True): Spawn a pacing thread that subscribes\n"
               "        to the FrbServer's MonitorRingbuf push stream and gates\n"
               "        each worker's sends to stay at most pacing_budget_chunks\n"
               "        chunks ahead of server-side rb_processed. Requires\n"
               "        rpc_address.\n"
               "    pacing_budget_chunks (default\n"
               "        constants.default_server_max_unprocessed_chunks - 1 = 4): paced-mode\n"
               "        lookahead, in time chunks. A paced skip-free sender never\n"
               "        trips the server's keep-up bound as long as this is <=\n"
               "        the server's max_unprocessed_chunks - 1. Must be >= 3;\n"
               "        ignored when paced=False. Skips bypass the budget -- see\n"
               "        the rb_processed property.\n"
               "    rpc_address: 'ip:port' of the FrbServer's gRPC endpoint.\n"
               "        Required (non-empty) when paced=True; ignored (silently\n"
               "        accepted) when paced=False.")
          .def("enqueue_send_junk", &FakeXEngine::enqueue_send_junk,
               py::arg("worker_id"), py::arg("minichunk_index"),
               py::call_guard<py::gil_scoped_release>(),
               "Submit a SEND_JUNK(minichunk_index) command to worker_id's queue.\n\n"
               "Non-blocking. minichunk_index must be exactly one greater than\n"
               "the last state-advancing command (SEND_JUNK / SKIP_MINICHUNK /\n"
               "SEND_MINICHUNK) submitted to this worker -- with one exception:\n"
               "the very first state-advancing command on a worker may pick any\n"
               "minichunk_index >= 0 (for NOTE-2 nonzero-initial-chunk tests).\n"
               "DISCONNECT commands do not participate in the chain.\n\n"
               "The sequentiality check fires synchronously at submit time,\n"
               "so a bad index raises RuntimeError to this caller. Per the\n"
               "strict stoppable-class policy, the error also stops the\n"
               "FakeXEngine (see notes/stoppable_class.md).\n\n"
               "Wire effect: the worker sends one minichunk worth of all-zero\n"
               "data. The protocol handshake is sent ahead of the first\n"
               "SEND_JUNK or SEND_MINICHUNK on this worker.\n\n"
               "Returns:\n"
               "    True if the command was enqueued; False (command NOT\n"
               "    enqueued) if the FakeXEngine was cleanly stopped -- the\n"
               "    caller's signal to wind down.\n\n"
               "Raises:\n"
               "    RuntimeError: Re-raises the saved root-cause error if the\n"
               "    FakeXEngine was stopped by an error. Also raised if\n"
               "    arguments are out of range, or minichunk_index is not the\n"
               "    +1 successor of the most recently enqueued state-advancing\n"
               "    command on this worker (with the first-command exemption).")
          .def("enqueue_skip_minichunk", &FakeXEngine::enqueue_skip_minichunk,
               py::arg("worker_id"), py::arg("minichunk_index"),
               py::call_guard<py::gil_scoped_release>(),
               "Submit a SKIP_MINICHUNK(minichunk_index) command to worker_id's queue.\n\n"
               "Non-blocking. Same queue-time sequentiality rules as\n"
               "enqueue_send_junk (strict +1 from the most recently enqueued\n"
               "state-advancing command on this worker, with the first-command\n"
               "exemption).\n\n"
               "Wire effect: NONE. Advances last_processed_minichunk past\n"
               "minichunk_index without putting any bytes on the wire.\n"
               "A worker whose only commands are SKIPs never opens its TCP\n"
               "connection -- useful for 'silent peer' tests.\n\n"
               "Returns:\n"
               "    True if the command was enqueued; False (command NOT\n"
               "    enqueued) if the FakeXEngine was cleanly stopped.\n\n"
               "Raises:\n"
               "    RuntimeError: Re-raises the saved root-cause error if the\n"
               "    FakeXEngine was stopped by an error. Also raised if\n"
               "    arguments are out of range, or minichunk_index violates\n"
               "    the +1 chain.")
          .def("enqueue_send_minichunk", &FakeXEngine::enqueue_send_minichunk,
               py::arg("worker_id"), py::arg("minichunk_index"), py::arg("frame_set"),
               py::call_guard<py::gil_scoped_release>(),
               "Submit a SEND_MINICHUNK(minichunk_index, frame_set) command.\n\n"
               "Non-blocking. Same queue-time sequentiality rules as\n"
               "enqueue_send_junk (strict +1 from the most recently enqueued\n"
               "state-advancing command on this worker, with the first-command\n"
               "exemption).\n\n"
               "Wire effect: gather the per-(beam, freq) int4 data for the\n"
               "minichunk at offset (minichunk_index - frame_set.time_chunk_index\n"
               "* minichunks_per_chunk) within the set, then send one minichunk.\n\n"
               "The caller is responsible for keeping the AssembledFrameSet (and\n"
               "its frames' data buffers) alive throughout the SEND_MINICHUNK\n"
               "processing. The worker holds a shared_ptr while the Command sits\n"
               "in the queue + is being processed, so the typical pattern (hold\n"
               "the same Python reference until wait_until_processed returns for\n"
               "this minichunk_index) is sufficient.\n\n"
               "REAPER RACE WARNING: the worker reads the frames' data buffers\n"
               "WITHOUT taking frame.mutex, so it races the AssembledFrame reaper.\n"
               "The reaper currently lives in FrbServer, not FakeXEngine, and the\n"
               "design assumption is that FakeXEngine and FrbServer are never\n"
               "colocated in the same process -- so the race does not occur in\n"
               "practice. If we ever want to colocate the two, the gather loop\n"
               "needs lock acquisition (one per beam).\n\n"
               "Returns:\n"
               "    True if the command was enqueued; False (command NOT\n"
               "    enqueued) if the FakeXEngine was cleanly stopped.\n\n"
               "Raises:\n"
               "    RuntimeError: Re-raises the saved root-cause error if the\n"
               "    FakeXEngine was stopped by an error. Also raised if\n"
               "    arguments are out of range, frame_set is None, or\n"
               "    minichunk_index violates the +1 chain.")
          .def("enqueue_disconnect", &FakeXEngine::enqueue_disconnect,
               py::arg("worker_id"),
               py::call_guard<py::gil_scoped_release>(),
               "Submit a DISCONNECT command to worker_id's queue.\n\n"
               "Non-blocking (fire-and-forget). The worker closes its TCP socket\n"
               "on receipt. last_processed_minichunk and last_queued_minichunk\n"
               "are NOT touched; the next enqueue_send_junk or\n"
               "enqueue_send_minichunk on this worker transparently reopens the\n"
               "connection and re-sends the protocol handshake.\n\n"
               "SKIP_MINICHUNK commands continue to work normally while\n"
               "disconnected (they advance last_processed_minichunk without\n"
               "touching the socket). If you want the next reconnect to start at\n"
               "a higher minichunk_index, bridge the gap yourself with\n"
               "enqueue_skip_minichunk calls.\n\n"
               "DISCONNECT does NOT participate in the +1 sequentiality chain,\n"
               "so it can be submitted at any time relative to the state-\n"
               "advancing commands.\n\n"
               "DISCONNECT on an already-disconnected (or never-connected)\n"
               "worker is a no-op.\n\n"
               "Returns:\n"
               "    True if the command was enqueued; False (command NOT\n"
               "    enqueued) if the FakeXEngine was cleanly stopped.\n\n"
               "Raises:\n"
               "    RuntimeError: Re-raises the saved root-cause error if the\n"
               "    FakeXEngine was stopped by an error. Also raised if\n"
               "    worker_id is out of range.")
          .def("is_connected", &FakeXEngine::is_connected,
               py::arg("worker_id"),
               "Return True iff this worker has an open TCP connection to its\n"
               "receiver right now.\n\n"
               "The result is a snapshot -- by the time the caller observes it,\n"
               "the worker thread may have already flipped the flag. Does NOT\n"
               "throw on a stopped FakeXEngine (the last-known per-worker state\n"
               "is still meaningful for diagnostics). Throws only on worker_id\n"
               "out of range.\n\n"
               "O(1) atomic load; the GIL is NOT released for this call.")
          .def("wait_until_processed", &FakeXEngine::wait_until_processed,
               py::arg("worker_id"), py::arg("minichunk_index"),
               py::call_guard<py::gil_scoped_release>(),
               "Block until worker_id has finished processing minichunk_index\n"
               "(or a later one). 'Processed' means a state-advancing command\n"
               "(SEND_JUNK / SKIP_MINICHUNK / SEND_MINICHUNK) with the given\n"
               "minichunk_index has been fully handled by the worker -- bytes\n"
               "actually on the wire for SEND_*, or just state-advance for SKIP.\n\n"
               "Returns True immediately if minichunk_index is negative (since\n"
               "per-worker last_processed_minichunk starts at -1, this lets the\n"
               "controller call wait_until_processed(w, n-2) unconditionally for\n"
               "n in {0, 1}).\n\n"
               "Returns:\n"
               "    True once the condition is reached; False if the FakeXEngine\n"
               "    was cleanly stopped first -- the caller's signal to wind\n"
               "    down.\n\n"
               "Raises:\n"
               "    RuntimeError: Re-raises the saved root-cause error if the\n"
               "    FakeXEngine was stopped by an error. Also raised if\n"
               "    worker_id is out of range.")
          .def("enqueue_wait_for_acks", &FakeXEngine::enqueue_wait_for_acks,
               py::arg("worker_id"),
               py::call_guard<py::gil_scoped_release>(),
               "Enqueue a WAIT_FOR_ACKS command on worker_id's queue. Non-\n"
               "blocking (fire-and-forget) at the API level; when the worker\n"
               "eventually pops the command, it drains all outstanding\n"
               "debug-mode acks (blocking, with a 1-second per-call deadline).\n\n"
               "Useful when you want to issue a barrier without waiting for it\n"
               "to complete. To wait for all acks too, call synchronize() or\n"
               "poll get_minichunk_status().\n\n"
               "Returns:\n"
               "    True if the command was enqueued; False (command NOT\n"
               "    enqueued) if the FakeXEngine was cleanly stopped.\n\n"
               "Raises:\n"
               "    RuntimeError: Re-raises the saved root-cause error if the\n"
               "    FakeXEngine was stopped by an error. Also raised if the\n"
               "    FakeXEngine was not constructed with debug=True (no acks\n"
               "    to wait for), or if worker_id is out of range.")
          .def("synchronize", &FakeXEngine::synchronize,
               py::arg("worker_id"),
               py::call_guard<py::gil_scoped_release>(),
               "Block the calling thread until worker_id's command_queue is\n"
               "fully drained. If the FakeXEngine was constructed with\n"
               "debug=True, this additionally enqueues a WAIT_FOR_ACKS\n"
               "before waiting -- so the wait also covers all outstanding acks.\n\n"
               "SEMANTICS: this is a 'drain everything in the queue' barrier,\n"
               "NOT a 'drain everything that was in the queue at the moment I\n"
               "was called' barrier. If another thread is concurrently\n"
               "enqueueing commands on the same worker, synchronize() waits\n"
               "for those commands too (until command_queue stays empty long\n"
               "enough for synchronize() to observe it under the lock).\n\n"
               "Returns:\n"
               "    True once the queue (and, in debug mode, the ack queue) is\n"
               "    fully drained; False if the FakeXEngine was cleanly stopped\n"
               "    first.\n\n"
               "Raises:\n"
               "    RuntimeError: Re-raises the saved root-cause error if the\n"
               "    FakeXEngine was stopped by an error. Also raised if\n"
               "    worker_id is out of range.")
          .def("get_minichunk_status", &FakeXEngine::get_minichunk_status,
               py::arg("worker_id"), py::arg("minichunk_index"),
               "Return the status byte for a previously-enqueued state-\n"
               "advancing command. One of FakeXEngine.STATUS_DROPPED /\n"
               "STATUS_ASSEMBLED / STATUS_SENT / STATUS_QUEUED /\n"
               "STATUS_SKIPPED.\n\n"
               "Snapshot semantic: the value may already be stale by the time\n"
               "the caller observes it (the worker thread or an ack may have\n"
               "advanced the state). Does NOT throw on a stopped FakeXEngine.\n\n"
               "Example::\n\n"
               "    fxe = FakeXEngine(xmd, ip_addrs, 1, time_samples_per_chunk=32768,\n"
               "                      debug=True, paced=False)\n"
               "    fxe.enqueue_send_junk(0, 0)\n"
               "    fxe.synchronize(0)\n"
               "    s = fxe.get_minichunk_status(0, 0)\n"
               "    assert s == FakeXEngine.STATUS_ASSEMBLED\n\n"
               "The FakeXEngine's per-worker status vector grows without bound\n"
               "per state-advancing command (when debug=True), so don't use\n"
               "debug mode in production.\n\n"
               "Raises:\n"
               "    RuntimeError: If debug was not True at construction;\n"
               "    if worker_id is out of range; if no state-advancing\n"
               "    commands have been enqueued yet on this worker; or if\n"
               "    minichunk_index is out of range.")
          .def("get_debug_counters", &FakeXEngine::get_debug_counters,
               "Snapshot the four ack-prediction outcome counters as a\n"
               "length-4 list of ints. Indices::\n\n"
               "    [0] unambiguous, DROPPED   (predicted + got DROPPED)\n"
               "    [1] unambiguous, ASSEMBLED (predicted + got ASSEMBLED)\n"
               "    [2] ambiguous,   DROPPED   (no prediction; got DROPPED)\n"
               "    [3] ambiguous,   ASSEMBLED (no prediction; got ASSEMBLED)\n\n"
               "Each ack byte processed in debug=True mode bumps exactly\n"
               "one entry. With debug=False, all four entries are zero\n"
               "(no acks ever arrive). Cheap relaxed-atomic loads; the\n"
               "snapshot is only 'consistent' if no acks are arriving\n"
               "concurrently -- typically call after synchronize() has\n"
               "drained all in-flight acks. Does NOT throw.")
          // No GIL release (def_property does not support call_guard): the
          // getter only takes each Worker's mutex briefly, and those are
          // held only by pure-C++ threads that never need the GIL.
          .def_property_readonly("rb_processed", &FakeXEngine::get_rb_processed,
               "Lower bound (in frames) on server-side rb_processed, from\n"
               "paced-mode state (bootstrap floor + per-worker pacing views).\n"
               "Monotone: a stale value only understates server progress (0\n"
               "before any data has flowed). -1 when paced=False. Use to bound\n"
               "SKIP jumps, which bypass the pacing gate: a skip that lands more\n"
               "than (max_unprocessed_chunks - 4) chunks past rb_processed //\n"
               "nbeams can trip the server's keep-up bound when the next send\n"
               "fast-forwards assembly of the skipped span (the view is only a\n"
               "LOWER bound, and the receivers' 2-chunk assembly window adds\n"
               "slop). Does NOT throw.")
          .def("get_worker_freq_channels",
               &FakeXEngine::get_worker_freq_channels,
               py::arg("worker_id"),
               "Return the round-robin subset of total frequency channels\n"
               "assigned to workers[worker_id]: channels worker_id,\n"
               "worker_id + nworkers, worker_id + 2*nworkers, ... (intersected\n"
               "with [0, total_nfreq)). Same content as Worker::xmd.freq_channels.\n\n"
               "Raises:\n"
               "    RuntimeError: If worker_id is out of range.")
          .def("stop", [](FakeXEngine &self) { self.stop(); },
               "Signal worker threads to stop. This is a clean stop (normal\n"
               "termination): any in-flight or later enqueue_* /\n"
               "wait_until_processed / synchronize calls return False rather\n"
               "than raising. Safe to call multiple times.")
          .def_property_readonly("is_stopped",
               [](FakeXEngine &self) {
                   // O(1) atomic load -- the property's "true" value just
                   // means stop() has been called; worker threads may
                   // still be exiting. Wait for the destructor (or a
                   // join) if you need to know they're fully done.
                   return self.is_stopped_cache.load(std::memory_order_acquire);
               },
               "True if stop() has been called -- explicitly (clean stop), or\n"
               "internally on an error (e.g. the receiver closed the connection).\n"
               "Note: workers may still be in the process of exiting at the moment\n"
               "this returns true. Rely on the destructor's thread join if you need\n"
               "to know they've fully finished.")
          .def_property_readonly("xmd",
               [](const FakeXEngine &self) { return self.params.xmd; },
               "X-engine metadata")
          .def_property_readonly("ip_addrs",
               [](const FakeXEngine &self) { return self.params.ip_addrs; },
               "Receiver addresses in 'ip:port' format")
          .def_property_readonly("nworkers",
               [](const FakeXEngine &self) { return self.params.nworkers; },
               "Number of worker threads")
          .def_property_readonly("time_samples_per_chunk",
               [](const FakeXEngine &self) { return self.params.time_samples_per_chunk; },
               "Receiver-side chunk size in samples")
          .def_readonly("minichunks_per_chunk", &FakeXEngine::minichunks_per_chunk,
               "= time_samples_per_chunk / 256")
          .def_property_readonly("debug",
               [](const FakeXEngine &self) { return self.params.debug; },
               "True if the FakeXEngine was constructed with debug=True.\n"
               "Read-only after construction.")
          .def_property_readonly_static("protocol_magic",
               [](py::object) { return FakeXEngine::protocol_magic; },
               "Protocol magic number (0xf4bf4b02)")
          .def_property_readonly_static("send_timeout_ms",
               [](py::object) { return FakeXEngine::send_timeout_ms; },
               "Timeout for send operations in milliseconds")
    ;

    // Constants (exposed as plain Python ints, addressable as
    // FakeXEngine.FLAG_ACK / FakeXEngine.STATUS_X).
    {
        py::object cls_obj = m.attr("FakeXEngine");
        cls_obj.attr("FLAG_ACK")          = py::int_(FakeXEngine::FLAG_ACK);
        cls_obj.attr("STATUS_DROPPED")    = py::int_(FakeXEngine::STATUS_DROPPED);
        cls_obj.attr("STATUS_ASSEMBLED")  = py::int_(FakeXEngine::STATUS_ASSEMBLED);
        cls_obj.attr("STATUS_SENT")       = py::int_(FakeXEngine::STATUS_SENT);
        cls_obj.attr("STATUS_QUEUED")     = py::int_(FakeXEngine::STATUS_QUEUED);
        cls_obj.attr("STATUS_SKIPPED")    = py::int_(FakeXEngine::STATUS_SKIPPED);
    }

    // Receiver: listens for TCP connections and reads data.
    // Skipped members: mutex, cv, is_started, is_stopped, error, listener_thread,
    //   reader_thread, assembler_thread, reader_peer_queue, assembler_peer_queue (internal)
    // Skipped methods: _listener_main, _reader_main, listener_main, reader_main (private)
    // Note: Uses shared_ptr holder so Receivers can be passed to FrbServer.
    py::class_<Receiver, std::shared_ptr<Receiver>>(m, "Receiver",
        "Listens for TCP connections and reads data.\n\n"
        "This is a low-level helper class for FrbServer. One Receiver reads X-engine\n"
        "data from a single (IP address, TCP port) pair. One FrbServer may have\n"
        "multiple Receivers, if its data stream is split across multiple NICs. A\n"
        "python caller usually constructs Receivers only as part of a \"constructor\n"
        "chain\" leading to an FrbServer, rather than calling its methods directly.\n"
        "(In particular, the constructor does NOT spawn the worker threads: FrbServer\n"
        "starts them, so start() / stop() are not normally called from python.)\n\n"
        "Example from run_server.py::\n\n"
        "    host_bump = BumpAllocator(host_aflags, host_nbytes, is_async=True,\n"
        "                              nthreads=nthreads, cuda_device=cuda_device_id)\n"
        "    gpu_alloc = BumpAllocator(gpu_aflags, gpu_nbytes, is_async=True,\n"
        "                              nthreads=nthreads, cuda_device=cuda_device_id)\n"
        "    slab_allocator = SlabAllocator(host_bump)\n"
        "    allocator = AssembledFrameAllocator(slab_allocator,\n"
        "                                        num_consumers=len(addrs),\n"
        "                                        time_samples_per_chunk=nt_chunk)\n"
        "    receivers = [Receiver(address=a, allocator=allocator) for a in addrs]\n"
        "    server = FrbServer(dedisp_config, receivers, file_writer, rpc_addr,\n"
        "                       ringbuf_nchunks,\n"
        "                       min_data_mtu=min_data_mtu,\n"
        "                       host_allocator=host_bump,\n"
        "                       gpu_allocator=gpu_alloc,\n"
        "                       cuda_device_id=cuda_device_id,\n"
        "                       shared_host_allocator=True)\n"
        "    host_bump.wait_until_initialized()\n"
        "    gpu_alloc.wait_until_initialized()\n"
        "    server.start()   # this is what starts each Receiver's worker threads")
          .def(py::init([](const std::string &address,
                           std::shared_ptr<AssembledFrameAllocator> allocator,
                           bool misbehaving_reads) {
               Receiver::Params params;
               params.address = address;
               params.allocator = allocator;
               params.misbehaving_reads = misbehaving_reads;
               return std::make_shared<Receiver>(params);
          }),
               py::arg("address"),
               py::arg("allocator"),
               py::arg("misbehaving_reads") = false,
               "Create a Receiver (does not start worker threads).\n\n"
               "Args:\n"
               "    address: Address to bind to (e.g. '127.0.0.1:5000')\n"
               "    allocator: AssembledFrameAllocator for output frames\n"
               "        (time_samples_per_chunk is taken from the allocator).\n"
               "    misbehaving_reads: If True, peer sockets accepted by\n"
               "        this Receiver will have set_misbehaving_reads()\n"
               "        called on them, which truncates each read() to a\n"
               "        log-uniform smaller size with probability 0.5.\n"
               "        Test-only -- do NOT enable in production.")
          .def("start", &Receiver::start,
               "Start the worker threads.\n\n"
               "Raises:\n"
               "    RuntimeError: If called twice or after stop().")
          .def("wait_until_listening", &Receiver::wait_until_listening,
               py::arg("timeout_sec") = -1.0,
               py::call_guard<py::gil_scoped_release>(),
               "Wait until the listener thread has bound the listening socket\n"
               "(i.e. a client's connect() will succeed); returns True once it is.\n"
               "If timeout_sec >= 0, give up after that many seconds and return\n"
               "False; a negative timeout (default) waits forever. The GIL is\n"
               "released for the duration of the call -- pass a finite timeout and\n"
               "poll to stay responsive to signals / detect a dead peer. Useful\n"
               "when the caller must not attempt a connection before the Receiver\n"
               "is accepting (e.g. FakeXEngine, whose lazy connect raises on\n"
               "ECONNREFUSED). Requires start() to have been called.\n\n"
               "Raises:\n"
               "    RuntimeError: If the Receiver is stopped.")
          .def("get_status", [](Receiver &self) {
               long num_conn, num_bytes;
               self.get_status(num_conn, num_bytes);
               return py::make_tuple(num_conn, num_bytes);
          }, "Returns (num_connections, num_bytes) tuple.")
          .def("get_frame_set", &Receiver::get_frame_set,
               py::call_guard<py::gil_scoped_release>(),
               "Retrieve the next assembled frame set (one time chunk, all beams)\n"
               "from the queue, blocking until a set is available. The GIL is\n"
               "released for the duration of the call.\n\n"
               "Raises:\n"
               "    RuntimeError: If the Receiver is stopped.")
          .def("stop", [](Receiver &self) { self.stop(); },
               "Signal worker threads to stop. Safe to call multiple times.")
          .def_property_readonly("address", [](const Receiver &self) { return self.params.address; },
               "Address bound to (e.g. '127.0.0.1:5000')")
    ;

    // FrbGrouperClient: gRPC *client* side of the FrbGrouper service -- the
    // producer (FrbServer) end. Constructed in run_server, ping()'d early to fail
    // fast if the grouper isn't up, then passed into the FrbServer constructor.
    // shared_ptr holder so it can be handed to FrbServer (like Receiver/FileWriter).
    // Registered BEFORE FrbServer so FrbServer's grouper_client=None default arg
    // can resolve this type's holder.
    py::class_<FrbGrouperClient, std::shared_ptr<FrbGrouperClient>>(m, "FrbGrouperClient",
        "Producer-side client for an FrbGrouperServer (frb_grouper.proto).\n\n"
        "This is a low-level class, constructed by a python caller only as part of a\n"
        "\"constructor chain\" leading to an FrbServer. Apart from the early ping(),\n"
        "its methods are not called from python -- the connection is owned C++-side.\n\n"
        "Example from run_server.py::\n\n"
        "    grouper_client = FrbGrouperClient(grouper_ip_addr)\n"
        "    grouper_client.ping()   # fail fast if the grouper isn't running\n"
        "    server = FrbServer(dedisp_config, receivers, file_writer, rpc_addr,\n"
        "                       ringbuf_nchunks,\n"
        "                       min_data_mtu=min_data_mtu,\n"
        "                       host_allocator=host_bump,\n"
        "                       gpu_allocator=gpu_alloc,\n"
        "                       cuda_device_id=cuda_device_id,\n"
        "                       grouper_client=grouper_client,\n"
        "                       shared_host_allocator=True)")
          .def(py::init([](const std::string &grouper_ip_addr) {
                   return std::make_shared<FrbGrouperClient>(grouper_ip_addr);
               }),
               py::arg("grouper_ip_addr"))
          .def("ping", &FrbGrouperClient::ping,
               py::arg("timeout_ms") = constants::grouper_ping_timeout_ms,
               py::call_guard<py::gil_scoped_release>(),   // blocks up to timeout_ms when grouper is down
               "Channel-level connectivity check: bring a throwaway channel to READY, then\n"
               "drop it (no Session RPC, no Handshake). Raises RuntimeError if the grouper is\n"
               "not reachable within timeout_ms.")
          .def_readonly("grouper_ip_addr", &FrbGrouperClient::grouper_ip_addr,
               "The grouper's 'ip:port' (loopback).")
    ;

    // FrbSifterClient: thread-backed client of the sifter (grpc/frb_sifter.proto).
    // The class docstring lives in the Python injector pirate_frb/rpc/FrbSifterClient.py
    // (option 2 in notes/docstrings.md), since much of its python interface is the injections:
    // a context manager, and send_configuration(), which gives its arguments defaults and calls
    // _send_configuration() below. The constructor's defaults are FrbSifterClient::Params's.
    // send_events() is bound directly. The blocking methods release the GIL: 'test --sifter'
    // runs a python sifter in the same process, whose handlers need the GIL to reply while a
    // caller waits.
    py::class_<FrbSifterClient, std::shared_ptr<FrbSifterClient>>(m, "FrbSifterClient")
          .def(py::init([](const std::string &sifter_ip_addr, bool from_simulator, long rpc_timeout_ms,
                           bool drop_on_failure, long max_queued_messages) {
                   FrbSifterClient::Params params;
                   params.sifter_ip_addr = sifter_ip_addr;
                   params.from_simulator = from_simulator;
                   params.rpc_timeout_ms = rpc_timeout_ms;
                   params.drop_on_failure = drop_on_failure;
                   params.max_queued_messages = max_queued_messages;
                   return FrbSifterClient::create(params);
               }),
               py::arg("sifter_ip_addr"),
               py::arg("from_simulator") = FrbSifterClient::Params().from_simulator,
               py::arg("rpc_timeout_ms") = FrbSifterClient::Params().rpc_timeout_ms,
               py::arg("drop_on_failure") = FrbSifterClient::Params().drop_on_failure,
               py::arg("max_queued_messages") = FrbSifterClient::Params().max_queued_messages)
          .def("ping", &FrbSifterClient::ping,
               py::arg("timeout_ms") = constants::sifter_timeout_ms,
               py::call_guard<py::gil_scoped_release>(),   // blocks up to timeout_ms when the sifter is down
               "Wait until the client's channel can reach the sifter (no RPC is sent). Raises\n"
               "RuntimeError (and stops the client) if it can't within ``timeout_ms``. For startup\n"
               "checks, since ``send_configuration()`` runs only once X-engine data has arrived.")
          .def("_send_configuration", &FrbSifterClient::send_configuration,
               py::arg("xengine_metadata"), py::arg("time_samples_per_chunk"), py::arg("pirate_yaml"),
               py::arg("dedispersion_plan_yaml"), py::arg("grouper_yaml"), py::arg("search_ip_addr"),
               py::call_guard<py::gil_scoped_release>(),
               "Wrapped by the send_configuration() injection, which documents it.")
          .def("send_events", &FrbSifterClient::send_events, py::arg("events"),
               "Hand off the events of one time chunk, for a range of beams. Doesn't block.\n\n"
               "``events`` (an FrbEventList) must have coverage (``FrbEventList.set_coverage()``):\n"
               "the events of absolute (FPGA-based) chunk ``events.ichunk``, for the beam indices\n"
               "``[events.ibeam_start, events.ibeam_end)`` (positions in\n"
               "``xengine_metadata.beam_ids``), with that range's ``coarse_snr_max`` if it isn't\n"
               "empty. When a chunk's ranges cover all beams, the chunk's message is queued, and a\n"
               "worker thread sends it (see ``wait_until_sent()``). ``events`` is copied, so the\n"
               "caller may reuse its arrays at once.\n\n"
               "Rules, whose violation raises (and stops the client):\n\n"
               "- ``events`` has coverage, and its beam range lies within the configured beams.\n"
               "- Only one chunk may be partly handed off at a time, and chunks must increase.\n"
               "- Within a chunk, beam ranges may come in any order, but must not overlap.\n"
               "- ``coarse_snr_max`` is given for all of a chunk's ranges, or for none.\n"
               "- Every event's beam id must be one of the range's beam ids.\n\n"
               "A chunk's message carries the events of its ranges in hand-off order, and the\n"
               "``coarse_snr_max`` of all beams, in beam order (in the proto field coarsegrain_snr).")
          .def("check", &FrbSifterClient::check,
               "Raise the saved error if the client has stopped, e.g. because a message couldn't be\n"
               "delivered. Otherwise do nothing. Doesn't block.\n\n"
               "For a caller that may have nothing to send for a while, and so wouldn't get the error\n"
               "from ``send_events()``. Only failed deliveries are noticed, not a sifter that goes\n"
               "away while no message is waiting to be sent.")
          .def("wait_until_sent", &FrbSifterClient::wait_until_sent,
               py::call_guard<py::gil_scoped_release>(),
               "Block until every queued message has been sent and answered (or dropped, with\n"
               "drop_on_failure=True). A partly handed-off chunk isn't waited for. Raises the\n"
               "saved error if the client has stopped.")
          .def("close", &FrbSifterClient::close, py::arg("drain_timeout_sec") = 2.0,
               py::call_guard<py::gil_scoped_release>(),
               "Wait up to ``drain_timeout_sec`` seconds for queued messages to be sent, then stop the\n"
               "client. Never raises the saved error: prints it instead, unless a method has already\n"
               "raised it. If the client wasn't stopped by an error, also prints a warning if a partly\n"
               "handed-off chunk or undelivered messages are abandoned. Idempotent; called by\n"
               "``__exit__``.")
          .def("stop", [](const FrbSifterClient &self) { self.stop(); },
               py::call_guard<py::gil_scoped_release>(),
               "Stop the client at once (abandoning queued messages), and cancel the RPC in flight.\n"
               "Idempotent.")
          .def("get_num_dropped", &FrbSifterClient::get_num_dropped,
               "Number of messages dropped (with drop_on_failure=True) because their RPC failed or\n"
               "expired. Callable on a stopped client.")
          .def_property_readonly("sifter_ip_addr",
               [](const FrbSifterClient &self) { return self.params.sifter_ip_addr; })
    ;

    // FrbServer: gRPC server that queries Receivers and responds to RPCs.
    // Skipped members: params, rpc_service, rpc_server, mutex, is_started, is_stopped (internal)
    // Note: Params struct is not exposed; constructor takes receivers and address directly.
    // Note: FrbServer::create() is used internally, but appears as a constructor to Python.
    py::class_<FrbServer, std::shared_ptr<FrbServer>>(m, "FrbServer",
        "The FrbServer is the top-level class representing an FRB search server.\n"
        "Includes network receive code, dedispersion, an RPC server for monitoring and\n"
        "file-writing callbacks, and a grouper: either the bowtie grouper, which runs in\n"
        "the FrbServer and sends its events to a sifter (sifter_client), or the endpoint\n"
        "for an external grouper process (grouper_client).\n\n"
        "The command-line utility 'pirate_frb run server' is intended to be the main\n"
        "interface to the FRB search server, and uses this class under the hood (it\n"
        "builds the allocator/Receiver constructor chain, then hands the pieces to\n"
        "FrbServer). Use the class directly only if you need something the CLI does\n"
        "not expose.\n\n"
        "Wraps multiple Receivers and exposes their status via gRPC. Also\n"
        "builds a DedispersionPlan (via a dedicated processing thread) once\n"
        "X-engine metadata arrives -- accessible via the 'plan' property.\n\n"
        "Usage (schematic; see run_server.py for more details)::\n\n"
        "    # Memory pools, frame pool, and one Receiver per data IP address.\n"
        "    host_bump = BumpAllocator(host_aflags, host_nbytes, is_async=True,\n"
        "                              nthreads=nthreads, cuda_device=cuda_device_id)\n"
        "    gpu_alloc = BumpAllocator(gpu_aflags, gpu_nbytes, is_async=True,\n"
        "                              nthreads=nthreads, cuda_device=cuda_device_id)\n"
        "    allocator = AssembledFrameAllocator(SlabAllocator(host_bump),\n"
        "                                        num_consumers=len(addrs),\n"
        "                                        time_samples_per_chunk=nt_chunk)\n"
        "    receivers = [Receiver(address=a, allocator=allocator) for a in addrs]\n"
        "    file_writer = FileWriter(ssd_dir, nfs_dir)\n"
        "    sifter_client = FrbSifterClient(sifter_ip_addr)\n"
        "    sifter_client.ping()   # fail fast if the sifter isn't running\n\n"
        "    server = FrbServer(dedisp_config, receivers, file_writer, rpc_addr,\n"
        "                       ringbuf_nchunks,\n"
        "                       min_data_mtu=min_data_mtu,\n"
        "                       host_allocator=host_bump,\n"
        "                       gpu_allocator=gpu_alloc,\n"
        "                       cuda_device_id=cuda_device_id,\n"
        "                       sifter_client=sifter_client,\n"
        "                       shared_host_allocator=True)\n"
        "    host_bump.wait_until_initialized()\n"
        "    gpu_alloc.wait_until_initialized()\n"
        "    server.start()\n"
        "    # ... run ...\n"
        "    server.stop()\n"
        "    sifter_client.close()   # after stop(): delivers the messages still queued")
          .def(py::init([](const DedispersionConfig &config_prefilled,
                           std::vector<std::shared_ptr<Receiver>> receivers,
                           std::shared_ptr<FileWriter> file_writer,
                           const std::string &rpc_server_address,
                           int ringbuf_nchunks,
                           int min_data_mtu,
                           std::shared_ptr<BumpAllocator> host_allocator,
                           std::shared_ptr<BumpAllocator> gpu_allocator,
                           int cuda_device_id,
                           double processing_delay_sec,
                           std::shared_ptr<FrbGrouperClient> grouper_client,
                           std::shared_ptr<FrbSifterClient> sifter_client,
                           bool no_dedispersion,
                           bool quiet,
                           long max_unprocessed_chunks,
                           bool shared_host_allocator) {
               FrbServer::Params params;
               params.config_prefilled = config_prefilled;
               params.receivers = std::move(receivers);
               params.file_writer = std::move(file_writer);
               params.rpc_server_address = rpc_server_address;
               params.ringbuf_nchunks = ringbuf_nchunks;
               params.min_data_mtu = min_data_mtu;
               params.host_allocator = std::move(host_allocator);
               params.gpu_allocator = std::move(gpu_allocator);
               params.cuda_device_id = cuda_device_id;
               params.processing_delay_sec = processing_delay_sec;
               params.grouper_client = std::move(grouper_client);
               params.sifter_client = std::move(sifter_client);
               params.no_dedispersion = no_dedispersion;
               params.quiet = quiet;
               params.max_unprocessed_chunks = max_unprocessed_chunks;
               params.shared_host_allocator = shared_host_allocator;
               return FrbServer::create(params);
          }),
               py::arg("config_prefilled"),
               py::arg("receivers"), py::arg("file_writer"),
               py::arg("rpc_server_address"), py::arg("ringbuf_nchunks"),
               py::arg("min_data_mtu"),
               py::arg("host_allocator"),
               py::arg("gpu_allocator"),
               py::arg("cuda_device_id"),
               py::arg("processing_delay_sec") = 0.0,
               py::arg("grouper_client") = std::shared_ptr<FrbGrouperClient>(),
               py::arg("sifter_client") = std::shared_ptr<FrbSifterClient>(),
               py::arg("no_dedispersion") = false,
               py::arg("quiet") = false,
               py::arg("max_unprocessed_chunks") = long(constants::default_server_max_unprocessed_chunks),
               py::arg("shared_host_allocator") = false,
               "Create an FrbServer.\n\n"
               "Args:\n"
               "    config_prefilled: DedispersionConfig. Five members\n"
               "        (zone_nfreq, zone_nfreq_coarse, zone_freq_edges,\n"
               "        time_sample_ms, beams_per_gpu) will be overwritten by the processing\n"
               "        thread once X-engine metadata arrives; the rest\n"
               "        (including time_samples_per_chunk) are taken as-is.\n"
               "        The 'filled' config is available as server.plan.config\n"
               "        once the plan has been built.\n"
               "    receivers: List of Receiver objects to query\n"
               "    file_writer: FileWriter for saving frames to disk\n"
               "    rpc_server_address: gRPC server address (e.g. '127.0.0.1:6000')\n"
               "    ringbuf_nchunks: Logical ring buffer length in time chunks\n"
               "    min_data_mtu: Minimum data-NIC MTU expected on the sender\n"
               "        side; surfaced via the GetConfig RPC.\n"
               "    host_allocator: BumpAllocator with af_rhost | af_zero, used by\n"
               "        the processing thread for the host buffers of the GpuDedisperser\n"
               "        and the in-process grouper.\n"
               "    gpu_allocator: BumpAllocator with af_gpu | af_zero, used by\n"
               "        the processing thread for all of its GPU arrays. It prints how\n"
               "        much it needs, before it allocates.\n"
               "    cuda_device_id: CUDA device index. The processing thread and\n"
               "        the GpuDedisperser worker thread both call cudaSetDevice\n"
               "        with this value.\n"
               "    processing_delay_sec (default 0): Artificial per-frame\n"
               "        delay (in seconds) injected by the processing thread,\n"
               "        for simulating slow GPU work in pacing tests.\n"
               "    grouper_client (default None): an FrbGrouperClient (already\n"
               "        pinged) for an external FrbGrouperServer process to feed (the\n"
               "        FrbServer is the gRPC client). If set, the server sends it the\n"
               "        output of the GpuDedisperser. Its address must be\n"
               "        loopback (CUDA IPC requires the same node/GPU).\n"
               "    sifter_client (default None): an FrbSifterClient (already\n"
               "        pinged). If set, the server runs the config's grouper\n"
               "        in-process, and sends its events to the sifter. Requires a\n"
               "        ``grouper:`` block in the config, naming a C++ grouper (such as\n"
               "        'bowtie'). The caller owns the client: close() it after\n"
               "        server.stop(), which delivers the messages still queued. (The\n"
               "        server itself stops the client only if it fails before its\n"
               "        dedisperser is built.)\n"
               "        At most one of grouper_client and sifter_client may be set;\n"
               "        with neither, there is no grouper.\n"
               "    no_dedispersion (default False): if True, the processing thread\n"
               "        skips ALL GPU work -- data is not even copied host->device,\n"
               "        and no dequantization/dedispersion kernels run. The\n"
               "        receive/assemble/ringbuf/reaper pipeline still runs in full.\n"
               "        Implies no grouper, so grouper_client and sifter_client must\n"
               "        be None (the constructor asserts this).\n"
               "    quiet (default False): if True, suppress the per-chunk\n"
               "        'FrbServer: beamset=...' stdout line (one per fully-processed\n"
               "        chunk). Everything else is unaffected.\n"
               "    max_unprocessed_chunks (default\n"
               "        constants.default_server_max_unprocessed_chunks = 5): keep-up\n"
               "        bound, in time chunks -- the server error-stops if\n"
               "        rb_assembled - rb_processed exceeds it. A paced sender\n"
               "        with lookahead <= max_unprocessed_chunks - 1 never trips\n"
               "        it; senders that skip ahead must bound the jump against\n"
               "        the pacing view (see FakeXEngine.rb_processed).\n"
               "        Validated: >= 4 and <= ringbuf_nchunks - 2.\n"
               "    shared_host_allocator (default False): set True if the caller\n"
               "        shares host_allocator with other concurrent carvers\n"
               "        (run_server shares it with the frame ring buffer's\n"
               "        SlabAllocator). Weakens an exact footprint cross-check in\n"
               "        GpuDedisperser.allocate() to an inequality, which would\n"
               "        otherwise fail spuriously under concurrent slab carving.\n"
               "        Leave False when host_allocator is dedicated (unit tests).")
          .def("start", &FrbServer::start,
               "Start the server: bind the gRPC RPC server, and spawn the receiver,\n"
               "reaper, processing and frame-finalizing threads.\n\n"
               "The Receivers are started here. With a grouper_client, the server\n"
               "connects to the grouper later, once X-engine data has arrived and the\n"
               "dedisperser has been built. With a sifter_client, the server sends the\n"
               "sifter its configuration once X-engine data has arrived.\n\n"
               "Raises:\n"
               "    RuntimeError: If called twice or after stop().")
          .def("stop", [](FrbServer &self) { self.stop(); },
               py::call_guard<py::gil_scoped_release>(),   // stop() blocks: grpc Shutdown() waits for in-flight
                                                           // handlers, plus downstream stop() cascades. (It does
                                                           // NOT join the backing threads -- the destructor does.)
               "Stop the server and all Receivers. Safe to call multiple times.")
          .def("poll_from_python", &FrbServer::poll_from_python, py::arg("timeout_ms"),
               py::call_guard<py::gil_scoped_release>(),
               "Block until the server is stopped, or until ``timeout_ms`` elapses.\n\n"
               "Releases the GIL while blocked. Call in a loop with a short timeout\n"
               "(e.g. constants.default_poll_cadence_ms) so that Ctrl-C stays\n"
               "responsive: KeyboardInterrupt is raised between calls, never during one.\n\n"
               "Also checks whether the grouper or the sifter client has failed, and if so,\n"
               "stops the server with that error.\n\n"
               "Args:\n"
               "    timeout_ms: Maximum time to block, in milliseconds (must be >= 0).\n\n"
               "Returns:\n"
               "    True if the server is stopped (a clean stop); False if the timeout\n"
               "    expired first.\n\n"
               "Raises:\n"
               "    Exception: If the server stopped due to an internal error, the\n"
               "        saved root-cause exception is re-raised here.")
          .def_property_readonly("plan", [](FrbServer &self) {
               std::lock_guard<std::mutex> lock(self.mutex);
               return self.plan;
          }, "DedispersionPlan built by the processing thread, or None if not yet constructed.")
          .def_property_readonly("dedisperser", [](FrbServer &self) {
               std::lock_guard<std::mutex> lock(self.mutex);
               return self.dedisperser;
          }, "GpuDedisperser built by the processing thread (alongside .plan),\n"
             "or None if not yet constructed.")
          .def_property_readonly("grouper", [](FrbServer &self) {
               std::lock_guard<std::mutex> lock(self.mutex);
               return self.grouper;
          }, "The grouper (a GpuGrouperBase), built together with .dedisperser. None if\n"
             "not yet constructed, or if the server has no grouper.")
          .def_property_readonly("pf_weights", [](FrbServer &self) {
               std::lock_guard<std::mutex> lock(self.mutex);
               return self.pf_weights;
          }, "The peak-finding weights, built together with .dedisperser: a list of cupy\n"
             "arrays, one per tree, which all batches read. Empty if not yet constructed.\n\n"
             "The server fills them with analytic weights. A unit test can overwrite them\n"
             "(``server.pf_weights[itree][...] = w``, then wait for the GPU), but only before\n"
             "the first frame is assembled.")
          .def_property_readonly("is_stopped", [](FrbServer &self) {
               std::lock_guard<std::mutex> lock(self.mutex);
               return self.is_stopped;
          }, "True if the server has been stopped, either by a stop() call or because\n"
             "a receiver/reaper/processing thread threw an exception. To retrieve the\n"
             "error itself, call poll_from_python(), which re-raises the saved\n"
             "exception (nothing is printed to stderr).")
          .def_property_readonly("host_allocator", [](FrbServer &self) {
               return self.params.host_allocator;
          }, "BumpAllocator for host memory (used by the GpuDedisperser and the grouper;\n"
             "in run_server, the same pool also backs the frame ring buffer's\n"
             "SlabAllocator). May be async; call wait_until_initialized()\n"
             "before start() if so.")
          .def_property_readonly("gpu_allocator", [](FrbServer &self) {
               return self.params.gpu_allocator;
          }, "BumpAllocator for GPU memory. May be async; call\n"
             "wait_until_initialized() before start() if so.")
          .def_property_readonly("frame_allocator", [](FrbServer &self) {
               return self.frame_allocator;
          }, "AssembledFrameAllocator (backs the receivers). Underlying memory\n"
             "is from a host BumpAllocator; may be async.")
    ;

    // FrbSnrMap (FrbSnrMap.hpp). Passed to a PythonGrouper's hook (by copy, see the trampoline
    // in pirate_pybind11_kernels.cpp). Python code can make one with from_arrays(), or with
    // make_unallocated(), allocate() and get_batch(). No class docstring here:
    // FrbSnrMap's docstring lives in the Python injector
    // (pirate_frb/core/FrbSnrMap.py, option 2 in notes/docstrings.md). The injector also
    // defines the cached_property accessors coarse_snr/argmax_token, and wraps allocate().
    py::class_<FrbSnrMap>(m, "FrbSnrMap", py::dynamic_attr())
        // Member docstrings omitted on purpose -- documented in the class docstring
        // (which lives in the injector; see notes/docstrings.md).
        .def_readonly("ichunk_zero_based", &FrbSnrMap::ichunk_zero_based)
        .def_readonly("ichunk_fpga_based", &FrbSnrMap::ichunk_fpga_based)
        .def_readonly("ibeam", &FrbSnrMap::ibeam)
        // The members coarse_snr/argmax_token are exposed here under the underscore
        // names _coarse_snr/_argmax_token; the Python injector
        // (pirate_frb/core/FrbSnrMap.py) wraps them in @cached_property accessors
        // named coarse_snr/argmax_token, so the vector<Array> -> list conversion
        // runs once per FrbSnrMap instead of on every attribute read.
        // py::dynamic_attr() (above) gives each instance the __dict__ that
        // cached_property caches into.
        //
        // CACHING CONTRACT: correct only because get_batch() and the static functions below
        // return a fresh FrbSnrMap BY VALUE, and the PythonGrouper trampoline
        // passes a copy, so pybind mints a new Python object (empty __dict__) per batch.
        // Returning a reference to a persistent FrbSnrMap would make the cache serve a prior
        // batch's recycled arrays.
        .def_readonly("_coarse_snr", &FrbSnrMap::coarse_snr)
        .def_readonly("_argmax_token", &FrbSnrMap::argmax_token)
        .def_static("make_unallocated", &FrbSnrMap::make_unallocated,
            py::arg("plan"), py::arg("nbeams"),
            "Make an FrbSnrMap with the shapes of a plan's output, but without arrays.\n\n"
            "To allocate the arrays, call :meth:`allocate`.\n\n"
            "Parameters\n"
            "----------\n"
            "plan : DedispersionPlan\n"
            "    Determines the dtype, and the shape ``(nbeams, ndm_out, nt_out)`` of each tree's\n"
            "    arrays.\n"
            "nbeams : int\n"
            "    Number of beams: ``plan.beams_per_batch`` for one batch, or a multiple of it for a\n"
            "    ring buffer of batches (see :meth:`get_batch`).\n\n"
            "Returns\n"
            "-------\n"
            "FrbSnrMap\n"
            "    Its chunk and beam indices are zero.")
        // The Python injector wraps this method, so its docstring is there.
        .def_property_readonly("nbytes", &FrbSnrMap::nbytes)
        .def("allocate", &FrbSnrMap::allocate,
            py::arg("gpu_allocator"),
            py::call_guard<py::gil_scoped_release>())   // can wait for the allocator's initialization
        .def("get_batch", &FrbSnrMap::get_batch,
            py::arg("n"), py::arg("nbatches"), py::arg("beams_per_batch"), py::arg("initial_chunk"),
            "For a ring buffer of batches: return the slot that batch ``n`` uses.\n\n"
            "The ring buffer is an FrbSnrMap for ``nslots * beams_per_batch`` beams, and batch ``n``\n"
            "uses slot ``n % nslots``. The arrays of the returned FrbSnrMap are views (no copy).\n"
            "Its chunk and beam indices are those of batch ``n``.\n\n"
            "Parameters\n"
            "----------\n"
            "n : int\n"
            "    Counts all batches: ``ichunk * nbatches + ibatch``, where ``ichunk`` is zero-based.\n"
            "nbatches : int\n"
            "    Number of batches per time chunk.\n"
            "beams_per_batch : int\n"
            "    Number of beams per batch.\n"
            "initial_chunk : int\n"
            "    The absolute index of the first chunk (``ichunk_fpga_based - ichunk_zero_based``).\n\n"
            "Returns\n"
            "-------\n"
            "FrbSnrMap\n"
            "    One batch of beams.")
        .def_static("from_arrays", &FrbSnrMap::from_arrays,
            py::arg("coarse_snr"), py::arg("argmax_token"), py::arg("ichunk_zero_based"),
            py::arg("ichunk_fpga_based"), py::arg("ibeam"),
            "Build an FrbSnrMap from your own GPU arrays, e.g. to pass to\n"
            "``GpuBowtieGrouper.process_batch()``.\n\n"
            "The FrbSnrMap references the arrays (no copy), and keeps them alive. This doesn't wait\n"
            "for the GPU, or synchronize cuda streams: see \"Notes\" in\n"
            "``GpuGrouperBase.process_batch()``.\n\n"
            "Parameters\n"
            "----------\n"
            "coarse_snr : list of cupy.ndarray\n"
            "    One array per tree, of shape ``(nbeams, ndm_out, nt_out)``, all float16 or all\n"
            "    float32.\n"
            "argmax_token : list of cupy.ndarray\n"
            "    One uint32 array per tree, with the shape of the tree's ``coarse_snr`` array.\n"
            "ichunk_zero_based : int\n"
            "    The chunk index, counted from the producer's first chunk (>= 0).\n"
            "ichunk_fpga_based : int\n"
            "    The absolute chunk index (``ichunk_zero_based`` + the producer's initial chunk).\n"
            "ibeam : int\n"
            "    The beam index (not beam id) of the first beam.\n\n"
            "Returns\n"
            "-------\n"
            "FrbSnrMap\n"
            "    Its dtype, beam count and tree shapes are taken from the arrays. Raises unless\n"
            "    they are consistent.");

    // FrbGrouperServer: gRPC *server* side of the FrbGrouper service. Downstream
    // consumer of an FrbServer's ring buffer of SNR maps, over CUDA IPC.
    // py::dynamic_attr() lets the Python injection attach derived attributes (the
    // parsed-yaml dicts, etc.).
    // Injections (pirate_frb/rpc/FrbGrouperServer.py) override __init__ -- python
    // callers write FrbGrouperServer(ip_addr, restore_cuda_device), not the one-arg
    // init bound below -- and add __enter__/__exit__.
    // The class docstring (including the read-only-attribute bullet list) lives in
    // the Python injector pirate_frb/rpc/FrbGrouperServer.py, NOT here: FrbGrouperServer's
    // primary interface is the context-manager usage defined there,
    // and ksgpu.inject_methods copies the injector's docstring onto this class
    // (overriding any docstring set here). Per-class policy: notes/docstrings.md.
    //
    // Skipped: acquire_output() and release_output() (run() is the python interface).
    py::class_<FrbGrouperServer, std::shared_ptr<FrbGrouperServer>>(m, "FrbGrouperServer", py::dynamic_attr())
          .def(py::init([](const std::string &ip_addr){ return FrbGrouperServer::create(ip_addr); }),
               py::arg("ip_addr"))
          // open() must stay interruptible by Ctrl-C while it blocks waiting for
          // a client. We can't just release the GIL for the whole call (Python
          // signal handlers wouldn't run); instead we drive the wait in
          // constants::default_poll_cadence_ms steps, releasing the GIL during each
          // wait and reacquiring it between steps to poll for pending Python signals
          // (PyErr_CheckSignals() != 0 => the SIGINT handler raised KeyboardInterrupt,
          // propagated via error_already_set).
          .def("_open", [](FrbGrouperServer &self) {
               self.start_listening();                 // GIL held; quick (bind + spawn)
               for (;;) {
                   bool ready;
                   { py::gil_scoped_release nogil; ready = self.wait_for_handshake(constants::default_poll_cadence_ms); }
                   if (ready)
                       break;
                   if (PyErr_CheckSignals() != 0)       // e.g. Ctrl-C
                       throw py::error_already_set();
               }
          }, "Start listening + block until a client connects and its handshake\n"
             "is processed. Interruptible by Ctrl-C.")
          .def("_close", &FrbGrouperServer::close, py::call_guard<py::gil_scoped_release>(),
               "Stop the session + join the send thread + shut down the gRPC server.")
          .def("_stop", [](FrbGrouperServer &self){ self.stop(); },
               "Put the FrbGrouperServer into the stopped state (idempotent).")
          // run() releases the GIL while it waits for the producer and drives the grouper (a
          // PythonGrouper's hook takes the GIL back). It must stay interruptible by Ctrl-C, so
          // its 'poll' callback takes the GIL between waits (every
          // constants::default_poll_cadence_ms) and checks for pending Python signals
          // (PyErr_CheckSignals() != 0 means the SIGINT handler raised KeyboardInterrupt).
          // Same pattern as _open. The grouper argument (a shared_ptr) is released after the
          // GIL is reacquired.
          .def("run", [](FrbGrouperServer &self, const std::shared_ptr<GpuGrouperBase> &grouper) {
               auto poll = []() {
                   py::gil_scoped_acquire gil;
                   if (PyErr_CheckSignals() != 0)       // e.g. Ctrl-C
                       throw py::error_already_set();
               };
               py::gil_scoped_release nogil;
               return self.run(grouper, poll);
          }, py::arg("grouper"),
               "Run ``grouper`` on the producer's batches until the producer disconnects, and\n"
               "return the number of batches processed.\n\n"
               "``grouper`` is any GpuGrouperBase (GpuBowtieGrouper, or a PythonGrouper subclass\n"
               "such as ToyGrouper) that matches the handshake: built from ``dedispersion_plan``,\n"
               "``cuda_device_id``, ``initial_chunk`` and ``xengine_metadata``. For each batch, in\n"
               "order, run() calls ``grouper.process_batch()`` on a stream that it owns, waits until\n"
               "the grouper has finished reading the batch, and hands the batch back to the\n"
               "producer. Batches are processed one at a time. If the grouper has no sifter client,\n"
               "its event lists are discarded. run() never calls ``grouper.flush()``: the producer\n"
               "sends no end of stream, so a grouper that holds events back (``flush_nchunks > 0``)\n"
               "doesn't report its last ones.\n\n"
               "Call once, inside the context manager. A producer disconnect is the normal end;\n"
               "any other error (from the grouper or the connection) is raised, and closes the\n"
               "session. Ctrl-C interrupts the wait for the producer (KeyboardInterrupt), and a\n"
               "Ctrl-C while a python grouper's hook runs raises inside the hook.")
          // Member docstrings are intentionally omitted here: each member is documented
          // in the bullet list in the class docstring, which lives in the Python injector
          // (pirate_frb/rpc/FrbGrouperServer.py). Kept as a plain list, not a napoleon
          // "Attributes" section, so the rendering is compact and the members are not
          // re-registered as separate sphinx objects / sidebar entries.
          //
          // Synchronization convention for the raw def_readonly members below:
          // they are written by the Session handler thread WITHOUT the mutex,
          // and published via the mutexed handshake_done flag. They are safe
          // to read only after wait_for_handshake() has returned true on the
          // reading thread (the documented flow); reading them from a second
          // Python thread while another is still blocked in open() would race
          // with the handler's writes.
          .def_property_readonly("is_stopped", &FrbGrouperServer::is_stopped_pub)
          .def_readonly("cuda_device_id", &FrbGrouperServer::cuda_device_id)
          .def_readonly("dtype", &FrbGrouperServer::dtype)
          .def_readonly("nt_in", &FrbGrouperServer::nt_in)
          .def_readonly("total_beams", &FrbGrouperServer::total_beams)
          .def_readonly("beams_per_batch", &FrbGrouperServer::beams_per_batch)
          .def_readonly("nbatches", &FrbGrouperServer::nbatches)
          .def_readonly("num_batch_slots", &FrbGrouperServer::num_batch_slots)
          .def_readonly("initial_chunk", &FrbGrouperServer::initial_chunk)
          .def_readonly("ntrees", &FrbGrouperServer::ntrees)
          .def_readonly("ndm_out", &FrbGrouperServer::ndm_out)
          .def_readonly("nt_out", &FrbGrouperServer::nt_out)
          .def_readonly("dedispersion_config", &FrbGrouperServer::dedispersion_config)
          .def_readonly("dedispersion_plan", &FrbGrouperServer::dedispersion_plan)
          .def_readonly("xengine_metadata", &FrbGrouperServer::xengine_metadata)
          .def_readonly("xengine_metadata_yaml_string", &FrbGrouperServer::xengine_metadata_yaml_string)
          .def_readonly("dedispersion_config_yaml_string", &FrbGrouperServer::dedispersion_config_yaml_string)
          .def_readonly("dedispersion_plan_yaml_string", &FrbGrouperServer::dedispersion_plan_yaml_string)
          .def_readonly("grouper_ip_addr", &FrbGrouperServer::grouper_ip_addr)
          .def_readonly("search_ip_addr", &FrbGrouperServer::search_ip_addr)
          // NOTE: FrbGrouperServer::dedispersion_plan_yaml (YAML::Node) is intentionally
          // NOT wrapped; the injection adds a Python dedispersion_plan_yaml attribute
          // parsed from dedispersion_plan_yaml_string. snrmap_ringbuf is private
          // (reached only via run()).
    ;

    // FileWriter: writes AssembledFrames to disk via SSD and NFS queues.
    // Skipped members: Params, WriteStatus, RpcSubscriber, process_frame,
    // add_subscriber, check_healthy (internal)
    py::class_<FileWriter, std::shared_ptr<FileWriter>>(m, "FileWriter",
        "Writes AssembledFrames to disk via SSD and NFS queues.\n\n"
        "This is a low-level class. A python caller normally constructs one only as\n"
        "part of a \"constructor chain\" leading to an FrbServer, and hands it over\n"
        "rather than calling its methods: the FrbServer drives the writes, which are\n"
        "triggered by WriteFiles / StartStream RPCs.\n\n"
        "Example from run_server.py::\n\n"
        "    file_writer = FileWriter(ssd_dir, nfs_dir,\n"
        "                             num_ssd_threads=ssd_threads_per_server,\n"
        "                             num_nfs_threads=nfs_threads_per_server)\n"
        "    server = FrbServer(dedisp_config, receivers, file_writer, rpc_addr,\n"
        "                       ringbuf_nchunks,\n"
        "                       min_data_mtu=min_data_mtu,\n"
        "                       host_allocator=host_bump,\n"
        "                       gpu_allocator=gpu_alloc,\n"
        "                       cuda_device_id=cuda_device_id,\n"
        "                       shared_host_allocator=True)")
          .def(py::init([](const std::string &ssd_root, const std::string &nfs_root,
                           int num_ssd_threads, int num_nfs_threads,
                           double write_delay_sec, long max_subscriber_backlog) {
               FileWriter::Params params;
               params.ssd_root = ssd_root;
               params.nfs_root = nfs_root;
               params.num_ssd_threads = num_ssd_threads;
               params.num_nfs_threads = num_nfs_threads;
               params.write_delay_sec = write_delay_sec;
               params.max_subscriber_backlog = max_subscriber_backlog;
               return std::make_shared<FileWriter>(params);
          }),
               py::arg("ssd_root"), py::arg("nfs_root"),
               py::arg("num_ssd_threads") = 4, py::arg("num_nfs_threads") = 2,
               py::arg("write_delay_sec") = 0.0,
               py::arg("max_subscriber_backlog") = constants::max_file_subscriber_backlog,
               "Create a FileWriter.\n\n"
               "Args:\n"
               "    ssd_root: Absolute path to local SSD directory\n"
               "    nfs_root: Absolute path to NFS directory\n"
               "    num_ssd_threads: Number of threads for SSD writes (default 4)\n"
               "    num_nfs_threads: Number of threads for NFS copies (default 2)\n"
               "    write_delay_sec: Artificial delay (seconds) applied to every\n"
               "        SSD->NFS copy, to simulate a slow NFS mount (default 0).\n"
               "        Later save_paths for the same frame are hardlinks within\n"
               "        NFS, and are not delayed.\n"
               "    max_subscriber_backlog: Max queued-but-unsent notifications per\n"
               "        SubscribeFiles subscriber; a subscriber that falls this far\n"
               "        behind is stopped with a 'fell behind' error (mainly\n"
               "        overridden by tests)")
          .def("stop", [](FileWriter &self) { self.stop(); },
               "Stop the writer. Safe to call multiple times.")
    ;
    
    // HwtestSender: simulates a correlator sending data over TCP.
    // Skipped members: mutex, cv, is_stopped, is_started, error, workers, endpoints (internal state)
    // Skipped methods: _throw_if_stopped, worker_main, _worker_main, _send_all (private)
    py::class_<HwtestSender, std::shared_ptr<HwtestSender>>(m, "HwtestSender")
        .def(py::init<long, bool, bool, bool>(),
             py::arg("send_bufsize"), py::arg("use_zerocopy"), py::arg("use_mmap"), py::arg("use_hugepages"))

        .def("add_endpoint", &HwtestSender::add_endpoint,
             py::arg("ip_addr"), py::arg("num_tcp_connections"), py::arg("total_gbps"), py::arg("vcpu_list"),
             "Add an endpoint. Must be called before start().")

        .def("start", &HwtestSender::start,
             py::call_guard<py::gil_scoped_release>(),
             "Create worker threads and begin sending data.")

        .def("stop", [](HwtestSender &self) { self.stop(); },
             py::call_guard<py::gil_scoped_release>(),
             "Signal worker threads to stop. Safe to call multiple times.")

        .def("join", &HwtestSender::join,
             py::call_guard<py::gil_scoped_release>(),
             "Block until all worker threads have exited.")

        .def("wait", &HwtestSender::wait,
             py::arg("timeout_ms"),
             py::call_guard<py::gil_scoped_release>(),
             "Wait until all workers have exited, or timeout expires.\n"
             "Returns True if all workers exited, False on timeout.")
    ;

    py::class_<Hwtest, std::shared_ptr<Hwtest>>(m, "Hwtest")
        .def(py::init([](const std::string &server_name, bool use_hugepages) {
                 return Hwtest::create(server_name, use_hugepages);
             }),
             py::arg("server_name"), py::arg("use_hugepages"))

        .def("add_tcp_receiver", &Hwtest::add_tcp_receiver,
             py::arg("ip_addr"), py::arg("num_tcp_connections"), py::arg("recv_bufsize"),
             py::arg("vcpu_list"), py::arg("cpu"), py::arg("inic"))

        .def("add_chime_dedisperser", &Hwtest::add_chime_dedisperser,
             py::arg("device"), py::arg("vcpu_list"), py::arg("cpu"))

        .def("add_memcpy_thread", &Hwtest::add_memcpy_thread,
             py::arg("src_device"), py::arg("dst_device"), py::arg("blocksize"),
             py::arg("use_copy_engine"), py::arg("vcpu_list"), py::arg("cpu"))

        .def("add_ssd_writer", &Hwtest::add_ssd_writer,
             py::arg("root_dir"), py::arg("nbytes_per_file"), py::arg("write_asdf"),
             py::arg("vcpu_list"), py::arg("cpu"), py::arg("issd"))

        .def("add_downsampling_thread", &Hwtest::add_downsampling_thread,
             py::arg("src_bit_depth"), py::arg("src_nelts"), py::arg("vcpu_list"),
             py::arg("cpu"))

         // Called by python code, to control server.
        .def("join", &Hwtest::join,
             py::call_guard<py::gil_scoped_release>())
        .def("show_stats", &Hwtest::show_stats,
             py::call_guard<py::gil_scoped_release>())
        .def("start", &Hwtest::start,
             py::call_guard<py::gil_scoped_release>())
        .def("stop", [](Hwtest &self) { self.stop(); },
             py::call_guard<py::gil_scoped_release>())
    ;
}

}  // namespace pirate

