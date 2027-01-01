// Main pybind11 source file containing the PYBIND11_MODULE definition.
// Main dedispersion bindings (DedispersionConfig, DedispersionPlan, GpuDedisperser,
// ReferenceDedisperser) are defined here. Other bindings are organized into separate
// files by subpackage:
//   - pirate_pybind11_core.cpp: core classes (pirate_frb.core)
//   - pirate_pybind11_varmap.cpp: variance-map C++ ports (pirate_frb.fast_varmap)
//   - pirate_pybind11_kernels.cpp: GPU kernels (pirate_frb.kernels)
//   - pirate_pybind11_casm.cpp: CASM beamformer (pirate_frb.casm)
//   - pirate_pybind11_chime.cpp: CHIME beamformer (pirate_frb.chime)
//   - pirate_pybind11_vibe_coded.cpp: pipelines, and new transforms (pirate_frb.vibe_coded)
//   - pirate_pybind11_chimefrb.cpp: ports of the old CHIME FRB search (pirate_frb.chimefrb)
//   - pirate_pybind11_loose_ends.cpp: prototype functions (pirate_frb.loose_ends)
//   - pirate_pybind11_simpulse.cpp: FRB pulse simulation (pirate_frb.simpulse)
//   - pirate_pybind11_utils.cpp: pirate_frb.utils
//
// For an explanation of PY_ARRAY_UNIQUE_SYMBOL, see comments in ksgpu/src_pybind11/ksgpu_pybind11.cpp.

#define PY_ARRAY_UNIQUE_SYMBOL PyArray_API_pirate
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

// Needed in order to wrap methods with STL arguments (e.g. const vector<int> &vcpu_list).
#include <optional>
#include <sstream>
#include <pybind11/stl.h>

#include <ksgpu/pybind11.hpp>

#include "../include/pirate/constants.hpp"
#include "../include/pirate/CoalescedDdKernel2.hpp"    // GpuDedisperser::cdd2_kernels
#include "../include/pirate/CudaStreamPool.hpp"
#include "../include/pirate/Dedisperser.hpp"
#include "../include/pirate/DedispersionConfig.hpp"
#include "../include/pirate/DedispersionPlan.hpp"
#include "../include/pirate/PeakFindingKernel.hpp"     // ReferenceDedisperser.pf_kernels, GpuDedisperser.pf_weight_layouts

using namespace std;
using namespace ksgpu;
using namespace pirate;
namespace py = pybind11;

// Defined in separate source files.
namespace pirate {
    void register_core_bindings(pybind11::module &m);
    void register_varmap_bindings(pybind11::module &m);
    void register_kernel_bindings(pybind11::module &m);
    void register_casm_bindings(pybind11::module &m);
    void register_chime_bindings(pybind11::module &m);
    void register_vibe_coded_bindings(pybind11::module &m);
    void register_chimefrb_bindings(pybind11::module &m);
    void register_loose_ends_bindings(pybind11::module &m);
    void register_simpulse_bindings(pybind11::module &m);
    void register_utils_bindings(pybind11::module &m);
}


// The two decode methods return their results through reference arguments, which python
// wants as a tuple.
static py::tuple _plan_decode_argmax(const DedispersionPlan &plan, uint argmax_token, long itree,
                                     long idm_coarse, long itime_coarse)
{
    long fmin, fmax, tlo, thi, p;
    plan.decode_argmax(argmax_token, itree, idm_coarse, itime_coarse, fmin, fmax, tlo, thi, p);
    return py::make_tuple(fmin, fmax, tlo, thi, p);
}


// Argument checker for the vectorized ("batch") decode_argmax*() bindings, whose bodies are
// inlined at the binding site below. Batch inputs are 1-d contiguous nonempty host arrays, one
// event per element. (The batch bindings reject empty inputs, so Python callers should
// short-circuit the zero-event case.)

template<typename T>
static void _check_batch_arg(const char *fname, const char *arg_name, const ksgpu::Array<T> &a, long n)
{
    if ((a.ndim != 1) || !a.is_fully_contiguous() || !a.on_host() || (a.size != n)) {
        stringstream ss;
        ss << fname << ": argument '" << arg_name << "' must be a 1-d contiguous host array"
           << " of length " << n << ", got shape " << a.shape_str();
        throw runtime_error(ss.str());
    }
}


static py::tuple _plan_decode_argmax2(const DedispersionPlan &plan, long itree,
                                      long fmin, long fmax, long tlo, long thi, long p)
{
    double freq_lo_MHz, freq_hi_MHz, dm, timestamp_samp, width_samp;
    plan.decode_argmax2(itree, fmin, fmax, tlo, thi, p,
                        freq_lo_MHz, freq_hi_MHz, dm, timestamp_samp, width_samp);
    return py::make_tuple(freq_lo_MHz, freq_hi_MHz, dm, timestamp_samp, width_samp);
}


PYBIND11_MODULE(pirate_pybind11, m)  // extension module gets compiled to pirate_pybind11.so
{
    m.doc() = "pirate: Perimeter Institute RAdio Transient Engine";

    // Note: looks like _import_array() will fail if different numpy versions are
    // found at compile-time versus runtime.

    if (_import_array() < 0) {
        PyErr_Print();
        PyErr_SetString(PyExc_ImportError, "pirate: numpy.core.multiarray failed to import");
        return;
    }

    // Register bindings from other files. simpulse is registered BEFORE core, so that
    // AssembledFrame.randomize's signature (built when core defines it) can name SinglePulse.
    register_simpulse_bindings(m);
    register_core_bindings(m);
    register_varmap_bindings(m);
    register_kernel_bindings(m);
    register_casm_bindings(m);
    register_chime_bindings(m);
    register_vibe_coded_bindings(m);    // before chimefrb, since it has the base classes of the chimefrb transforms
    register_chimefrb_bindings(m);
    register_loose_ends_bindings(m);
    register_utils_bindings(m);

    // pirate::constants, exposed to python as pirate_frb.constants.<name>. Bound as a (never-
    // instantiated) class with read-only static properties, so assignment raises AttributeError.
    // When adding a constant here, also update include/pirate/constants.hpp's reminder.
    py::class_<constants>(m, "constants",
        "Compile-time constants (pirate::constants). Read-only; assignment raises AttributeError.")
        .def_readonly_static("max_tree_rank", &constants::max_tree_rank,
            "Maximum dedispersion tree rank (upper bound on DedispersionConfig.toplevel_tree_rank).")
        .def_readonly_static("max_primary_trees", &constants::max_primary_trees,
            "Maximum number of primary trees.")
        .def_readonly_static("max_pf_width", &constants::max_pf_width,
            "Maximum peak-finding kernel width (PrimaryTree::max_width), in tree time samples.")
        .def_readonly_static("pf_xi3", &constants::pf_xi3,
            "Taper of the 3-block peak-finding profile: [pf_xi3]^w [1]^w [pf_xi3]^w.")
        .def_readonly_static("pf_xi4", &constants::pf_xi4,
            "Taper of the 4-block peak-finding profile: [pf_xi4]^w [1]^2w [pf_xi4]^w.")
        .def_readonly_static("k_dm", &constants::k_dm,
            "Dispersion constant K_DM, in (ms MHz^2) per (pc cm^{-3}): dispersion delay (ms) = "
            "k_dm * DM * (f_lo^{-2} - f_hi^{-2}), with frequencies in MHz.")
        .def_readonly_static("frb_dm0", &constants::frb_dm0,
            "DM-scale offset (pc cm^-3) for the log-uniform DM distribution of simulated FRBs.")
        .def_readonly_static("inactive_file_stream_capacity", &constants::inactive_file_stream_capacity,
            "Number of inactive (expired/cancelled) FileStreams retained by an FrbServer for "
            "ShowStreams history; the oldest are dropped beyond this.")
        .def_readonly_static("assembled_frame_allocator_queue_size", &constants::assembled_frame_allocator_queue_size,
            "Steady-state bound on the AssembledFrameAllocator's pre-init queue "
            "(its worker's throttle, and the memory headroom held ahead of consumption).")
        .def_readonly_static("assembled_frame_allocator_initial_size", &constants::assembled_frame_allocator_initial_size,
            "Number of frame sets the AssembledFrameAllocator's worker pre-allocates at "
            "startup when throw_exception_if_empty=True; doubles as a fail-fast "
            "pool-size check.")
        .def_readonly_static("default_server_max_unprocessed_chunks", &constants::default_server_max_unprocessed_chunks,
            "Default keep-up bound, in time chunks: FrbServer error-stops if "
            "rb_assembled - rb_processed exceeds FrbServer's max_unprocessed_chunks "
            "param, which defaults to this constant. The FakeXEngine pacing lookahead "
            "(pacing_budget_chunks) defaults to this constant minus one.")
        .def_readonly_static("grouper_ping_timeout_ms", &constants::grouper_ping_timeout_ms,
            "Timeout (ms) for FrbGrouperClient.ping(): the early channel-level connectivity "
            "check done before bump allocation, to fail fast if the grouper isn't running.")
        .def_readonly_static("grouper_connect_timeout_ms", &constants::grouper_connect_timeout_ms,
            "Timeout (ms) for the real FrbGrouperClient reconnect (done in GpuExternalGrouper's "
            "send thread, just before the Handshake).")
        .def_readonly_static("sifter_timeout_ms", &constants::sifter_timeout_ms,
            "How long (ms) an FrbSifterClient waits for the sifter: in ping() (the startup check "
            "done by run_server), in send_configuration(), and by default when sending a chunk's "
            "events.")
        .def_readonly_static("default_poll_cadence_ms", &constants::default_poll_cadence_ms,
            "Default cadence (ms) for stop/cancel poll loops, e.g. the timeout passed to "
            "FrbServer.poll_from_python() in run_server.py to keep Ctrl-C responsive. See "
            "include/pirate/constants.hpp for the full list of use sites.")
        .def_readonly_static("default_print_cadence_sec", &constants::default_print_cadence_sec,
            "Default seconds between console/status prints in a report-then-pause loop "
            "(e.g. run_rpc_status, Hwtest). Not a stop-poll cadence. See constants.hpp.")
        .def_readonly_static("default_shutdown_timeout_sec", &constants::default_shutdown_timeout_sec,
            "Default seconds to wait for a graceful shutdown step (thread/process join, "
            "SIGTERM->SIGKILL grace) before escalating. See constants.hpp.")
        .def_readonly_static("grpc_reconnect_backoff_ms", &constants::grpc_reconnect_backoff_ms,
            "Cap (ms) on a gRPC channel's reconnect backoff (initial == max). Used by "
            "FrbGrouperServer channel args and FrbSifterClient. See constants.hpp.")
        .def_readonly_static("grpc_forced_shutdown_deadline_ms", &constants::grpc_forced_shutdown_deadline_ms,
            "Deadline (ms) for grpc::Server::Shutdown() during teardown, to avoid the "
            "deadline-less Shutdown()'s ~seconds internal block. See constants.hpp.")
    ;

    // Main dedispersion classes defined here

    // GrouperConfig (GrouperConfig.hpp): a grouper's type and params, i.e. the 'grouper:' block of
    // a yaml file. Bound before DedispersionConfig, whose 'grouper' member has this type.
    //
    // No class docstring here: it lives in the python injector (pirate_frb/GrouperConfig.py),
    // with the 'params' property it documents (option 2 in notes/docstrings.md). Injections:
    // __init__(type, snr_threshold, params), the 'params' property (a dict of python values,
    // converted to and from '_params', the C++ list of (key, yaml text) pairs), validate(plan)
    // (which calls _cpp_validate()), and __repr__.
    //
    // Skipped: from_yaml() and to_yaml() (YamlFile and YAML::Emitter arguments; from_yaml_file()
    // and to_yaml_string() cover them), get_long() and get_double() (for C++ groupers).
    py::class_<GrouperConfig>(m, "GrouperConfig")
          .def(py::init<>())
          .def_readwrite("type", &GrouperConfig::type)
          .def_readwrite("snr_threshold", &GrouperConfig::snr_threshold)
          .def_readwrite("_params", &GrouperConfig::params)
          .def("empty", &GrouperConfig::empty, "True if this is no grouper (an empty ``type``).")
          .def("is_cpp_type", &GrouperConfig::is_cpp_type,
               "True if ``type`` names a grouper written in C++ (today 'bowtie'), which can run inside\n"
               "FrbServer. Other groupers are python groupers, which run in a grouper process or offline.")
          .def("clone", &GrouperConfig::clone, "Return a copy.")
          .def("_cpp_validate",
               [](const GrouperConfig &self, const std::shared_ptr<DedispersionPlan> &plan) { self.validate(plan.get()); },
               py::arg("plan"))
          .def_static("from_yaml_file", &GrouperConfig::from_yaml_file, py::arg("filename"),
               "Read the ``grouper:`` block of a yaml file: a dedispersion config, or a grouper-only file\n"
               "(e.g. ``configs/grouper/toy.yml``). The rest of the file is ignored. Raises if there is no\n"
               "block, or if it fails the checks that need no plan.")
          .def("to_yaml_string", &GrouperConfig::to_yaml_string,
               "The block as a yaml map (without the ``grouper:`` key): type, snr_threshold, then the\n"
               "params sorted by key, so that equal configs give equal strings.")
    ;

    py::class_<DedispersionConfig>(m, "DedispersionConfig",
        "Configuration for dedispersion processing.\n\n"
        "Specifies frequency channels, time samples, dedispersion tree parameters,\n"
        "primary trees (with peak-finding configuration and early triggers), and GPU settings.\n"
        "Can be loaded from YAML files or constructed programmatically.\n\n"
        "See configs/dedispersion/chord_sb2_et.yml for an example with per-field documentation.\n\n"
        "A config may also name a grouper, with an optional ``grouper:`` block (the ``grouper``\n"
        "member, a GrouperConfig), e.g.::\n\n"
        "    grouper:\n"
        "        type: bowtie\n"
        "        snr_threshold: 9.0\n"
        "        dm_reach: 16\n"
        "        waist_bins: 2\n"
        "        max_events_per_beam: 10\n\n"
        "``validate()`` checks the block without a plan; building a DedispersionPlan checks it\n"
        "again against the plan's trees.\n\n"
        "Example usage::\n\n"
        "    # Load from YAML\n"
        "    config = DedispersionConfig.from_yaml('config.yaml')\n\n"
        "    # Create and configure programmatically\n"
        "    config = DedispersionConfig()\n"
        "    config.zone_nfreq = [16384]\n"
        "    config.zone_nfreq_coarse = [1024]\n"
        "    config.zone_freq_edges = [400.0, 800.0]\n"
        "    config.time_sample_ms = 0.983\n"
        "    config.toplevel_tree_rank = 13")
          .def(py::init<>(),
               "Create an empty DedispersionConfig.\n\n"
               "All fields are initialized to default values and should be set programmatically.")
          .def_static("from_yaml", static_cast<DedispersionConfig (*)(const std::string &)>(&DedispersionConfig::from_yaml),
                      py::arg("filename"),
                      "Load DedispersionConfig from a YAML file.\n\n"
                      "Args:\n"
                      "    filename: Path to YAML configuration file\n\n"
                      "Returns:\n"
                      "    DedispersionConfig object initialized from file")
          .def_static("from_yaml_string", &DedispersionConfig::from_yaml_string,
                      py::arg("yaml_string"),
                      "Load DedispersionConfig from a YAML string: the inverse of\n"
                      "to_yaml_string(). Use this wherever a config travels as a string\n"
                      "rather than a file, e.g. one embedded in another yaml document.")
          .def_static("make_random",
               [](int max_toplevel_rank, int max_early_triggers, int min_primary_trees,
                  bool single_beam, long tspc_multiple, long max_beams_per_gpu,
                  bool gpu_valid, bool verbose, bool force_float32, bool no_host_mega_ringbuf) {
                   DedispersionConfig::RandomArgs args;
                   args.max_toplevel_rank = max_toplevel_rank;
                   args.max_early_triggers = max_early_triggers;
                   args.min_primary_trees = min_primary_trees;
                   args.single_beam = single_beam;
                   args.tspc_multiple = tspc_multiple;
                   args.max_beams_per_gpu = max_beams_per_gpu;
                   args.gpu_valid = gpu_valid;
                   args.verbose = verbose;
                   args.force_float32 = force_float32;
                   args.no_host_mega_ringbuf = no_host_mega_ringbuf;
                   return DedispersionConfig::make_random(args);
               },
               py::arg("max_toplevel_rank") = 10,
               py::arg("max_early_triggers") = 5,
               py::arg("min_primary_trees") = 1,
               py::arg("single_beam") = false,
               py::arg("tspc_multiple") = 1,
               py::arg("max_beams_per_gpu") = 0,
               py::arg("gpu_valid") = true,
               py::arg("verbose") = false,
               py::arg("force_float32") = false,
               py::arg("no_host_mega_ringbuf") = false,
               "Generate a random DedispersionConfig for testing. It has no grouper: draw one once\n"
               "there is a plan, e.g. with GpuBowtieGrouper.make_random_config(plan).\n\n"
               "Args:\n"
               "    max_toplevel_rank: Bounds toplevel_tree_rank (default=10)\n"
               "    max_early_triggers: Max number of early triggers (0 to disable, default=5)\n"
               "    min_primary_trees: Lower bound on len(primary_trees), 1 to 4 (default=1).\n"
               "        Honoured by construction, so a caller that needs more than one\n"
               "        primary tree does not have to redraw. For an EXACT count, ask for it\n"
               "        as a minimum and truncate primary_trees -- validate() only gets\n"
               "        easier to satisfy as trees are dropped.\n"
               "    single_beam: Set beams_per_gpu = beams_per_batch = num_active_batches = 1,\n"
               "        and give the whole budget to time_samples_per_chunk (default=False).\n"
               "        Use this instead of overwriting the beam fields after the draw, which\n"
               "        leaves time_samples_per_chunk systematically small.\n"
               "    tspc_multiple: Draw time_samples_per_chunk as a multiple of this\n"
               "        (default=1, i.e. no constraint).\n"
               "    max_beams_per_gpu: Upper bound on beams_per_gpu (default=0, no bound).\n"
               "        The last two are honoured BY CONSTRUCTION. Ask for them rather than\n"
               "        drawing and retrying: both correlate with num_primary_trees and\n"
               "        dtype, so filtering afterwards reshapes the population under test.\n"
               "    gpu_valid: Generate GPU-valid configuration (default=True)\n"
               "    verbose: Print debug info (default=False)\n"
               "    force_float32: Draw only float32 configs (default=False)\n"
               "    no_host_mega_ringbuf: Leave max_gpu_clag at its default, keeping the\n"
               "        MegaRingbuf pure-GPU (default=False)\n\n"
               "The last two narrow the draw so that the config is usable by the GPU\n"
               "brute-force variance-map sweep (pirate_frb.varmap.brute_force).\n\n"
               "Returns:\n"
               "    Randomly generated DedispersionConfig")
          .def_static("make_placeholder_for_rfi", &DedispersionConfig::make_placeholder_for_rfi,
               py::kw_only(), py::arg("nfreq"), py::arg("nfreq_coarse"), py::arg("freq_min_MHz"), py::arg("freq_max_MHz"),
               py::arg("time_sample_ms"), py::arg("time_samples_per_chunk"), py::arg("nbeams"),
               py::arg("nbatches") = 1, py::arg("num_active_batches") = 1,
               "A config for code that runs RFI removal without a search, e.g. unit tests and timing.\n\n"
               "(A pipeline transform gets the shape of its data from a DedispersionConfig, see\n"
               ":class:`~pirate_frb.vibe_coded.PipelineTransformParams`.) The arguments define the data. Everything\n"
               "else is made up, so that validate() succeeds: float32, and a single tree of rank\n"
               "ceil(log2(nfreq)). Don't search with it.\n\n"
               "Args:\n"
               "    nfreq, nfreq_coarse: Frequency channels, and coarse channels, in one zone. nfreq is\n"
               "        at most 65536, and a multiple of nfreq_coarse.\n"
               "    freq_min_MHz, freq_max_MHz: The edges of the band.\n"
               "    time_sample_ms: Length of a time sample, in milliseconds.\n"
               "    time_samples_per_chunk: A multiple of 32.\n"
               "    nbeams, nbatches: beams_per_batch = nbeams, and beams_per_gpu = nbeams * nbatches.\n"
               "    num_active_batches: At most nbatches.\n\n"
               "Returns:\n"
               "    A valid DedispersionConfig")
          .def_static("make_mini_chord", &DedispersionConfig::make_mini_chord,
               py::arg("dtype"),
               "A fixed, production-shaped config: toplevel_tree_rank=16, four primary\n"
               "trees, 30208 frequency channels, no early triggers or subbands. Modelled\n"
               "on configs/dedispersion/chord_sb0.yml, with the beam counts cut so that\n"
               "the MegaRingbuf fits on one L40S.\n\n"
               "Unlike the files in configs/, this one IS packaged with pirate_frb, so a\n"
               "test that needs a valid production-scale config (rather than a random one)\n"
               "can rely on it.\n\n"
               "Args:\n"
               "    dtype: float32 or float16\n\n"
               "Returns:\n"
               "    DedispersionConfig")
          .def("to_yaml_string", &DedispersionConfig::to_yaml_string,
               py::arg("verbose") = false,
               "Convert configuration to YAML string.\n\n"
               "Args:\n"
               "    verbose: Include explanatory comments (default=False)\n\n"
               "Returns:\n"
               "    YAML string representation")
          .def("validate", &DedispersionConfig::validate,
               "Validate the configuration.\n\n"
               "Checks that all parameters are consistent and within valid ranges.\n"
               "Throws an exception if validation fails.")
          .def("clone", &DedispersionConfig::clone,
               "Return a deep copy of this config (does not mutate the original).\n\n"
               "Useful before overriding fields (e.g. the beam geometry) without\n"
               "affecting the caller's config object.")
          .def("get_nelts_per_segment", &DedispersionConfig::get_nelts_per_segment,
               "Get the number of elements per segment.\n\n"
               "Returns:\n"
               "    Number of elements per segment")
          .def("frequency_to_index", &DedispersionConfig::frequency_to_index, py::arg("f"),
               "Convert frequency to fractional frequency channel index.\n\n"
               "Args:\n"
               "    f: Frequency in MHz\n\n"
               "Returns:\n"
               "    Fractional channel index (0.0 at lowest frequency)")
          .def("index_to_frequency", &DedispersionConfig::index_to_frequency, py::arg("index"),
               "Convert fractional channel index to frequency.\n\n"
               "Args:\n"
               "    index: Fractional channel index\n\n"
               "Returns:\n"
               "    Frequency in MHz")
          .def("delay_to_frequency", &DedispersionConfig::delay_to_frequency, py::arg("delay"),
               "Convert dispersion delay to frequency.\n\n"
               "Delay is scaled so d=0 at f_max and d=2^toplevel_tree_rank at f_min.\n\n"
               "Args:\n"
               "    delay: Dispersion delay in tree units\n\n"
               "Returns:\n"
               "    Frequency in MHz")
          .def("frequency_to_delay", &DedispersionConfig::frequency_to_delay, py::arg("f"),
               "Convert frequency to dispersion delay.\n\n"
               "Delay is scaled so d=0 at f_max and d=2^toplevel_tree_rank at f_min.\n\n"
               "Args:\n"
               "    f: Frequency in MHz\n\n"
               "Returns:\n"
               "    Dispersion delay in tree units")
          .def("dm_per_unit_delay", &DedispersionConfig::dm_per_unit_delay,
               "Get DM corresponding to one time sample delay across the full band.\n\n"
               "Returns:\n"
               "    DM in pc cm^-3 for one time sample delay")
          .def("get_total_nfreq", &DedispersionConfig::get_total_nfreq,
               "Get total number of frequency channels across all zones.\n\n"
               "Returns:\n"
               "    Sum of zone_nfreq")
          .def("test", &DedispersionConfig::test,
               "Test that frequency/delay conversions are self-consistent.\n\n"
               "Samples random values and checks that forward/inverse transforms\n"
               "are correct. Throws an exception if test fails.")
          .def("make_channel_map", &DedispersionConfig::make_channel_map,
               "Create channel map array c_f defining tree-to-frequency mapping.\n\n"
               "For more info, see the pirate tex notes, section \"Tree gridding kernel\".\n\n"
               "Returns:\n"
               "    numpy array of length (2^toplevel_tree_rank + 1) with channel boundaries")
          // dtype: reads return numpy.dtype, writes accept strings/numpy dtypes/None,
          // via ksgpu's type_caster<ksgpu::Dtype> (no wrapper needed on either side).
          .def_readwrite("dtype", &DedispersionConfig::dtype,
               "Data type for dedispersion (e.g. 'float32', 'float16')")
          // Frequency channel configuration
          .def_readwrite("zone_nfreq", &DedispersionConfig::zone_nfreq,
               "Number of frequency channels in each zone (list of length nzones)")
          .def_readwrite("zone_nfreq_coarse", &DedispersionConfig::zone_nfreq_coarse,
               "Number of coarse channels in each zone (list of length nzones): the telescope's\n"
               "channels before upchannelization. Each element must divide the element of zone_nfreq.")
          .def_readwrite("zone_freq_edges", &DedispersionConfig::zone_freq_edges,
               "Frequency edges in MHz (list of length nzones+1, monotone increasing)")
          // Core dedispersion parameters
          .def_readwrite("time_sample_ms", &DedispersionConfig::time_sample_ms,
               "Time sample length in milliseconds")
          .def_readwrite("toplevel_tree_rank", &DedispersionConfig::toplevel_tree_rank,
               "Toplevel tree rank: number of tree channels is 2^toplevel_tree_rank.\n"
               "Individual trees have rank (toplevel_tree_rank - early_trigger_level - (p ? 1 : 0)).")
          .def_readwrite("time_samples_per_chunk", &DedispersionConfig::time_samples_per_chunk,
               "Number of time samples processed per chunk")
          // Frequency sub-band configuration
          .def_readwrite("frequency_subband_counts", &DedispersionConfig::frequency_subband_counts,
               "Frequency subband counts (set to [1] to disable subbanding)")
          // Primary trees (one per DM range searched)
          .def_readwrite("primary_trees", &DedispersionConfig::primary_trees,
               "List of PrimaryTree objects, one per DM range searched (ordered low to high DM).\n"
               "Each primary tree holds its peak-finding configuration and num_early_triggers.")
          .def_property_readonly("num_primary_trees", &DedispersionConfig::num_primary_trees,
               "Number of primary trees (= len(primary_trees))")
          // GPU configuration
          .def_readwrite("beams_per_gpu", &DedispersionConfig::beams_per_gpu,
               "Number of beams processed per GPU")
          .def_readwrite("beams_per_batch", &DedispersionConfig::beams_per_batch,
               "Number of beams per batch")
          .def_readwrite("num_active_batches", &DedispersionConfig::num_active_batches,
               "Number of active batches")
          .def_readwrite("future_write_max_samples", &DedispersionConfig::future_write_max_samples,
               "Max time samples a WriteFiles RPC may extend into the future (0 = no future writes)")
          // The grouper (an empty GrouperConfig = no grouper)
          .def_readwrite("grouper", &DedispersionConfig::grouper,
               "The grouper (a GrouperConfig), from the config's optional ``grouper:`` block. Empty\n"
               "(``grouper.empty()``) if the config has no grouper.")
          .def("has_grouper", &DedispersionConfig::has_grouper,
               "True if the config has a grouper (a ``grouper:`` block).")
          // Testing parameter
          .def_readwrite("max_gpu_clag", &DedispersionConfig::max_gpu_clag,
               "Testing parameter: limit on-GPU ring buffer clag (default=10000)")
    ;

    // DedispersionPlan: construct via shared_ptr
    py::class_<DedispersionPlan, std::shared_ptr<DedispersionPlan>> plan_cls(m, "DedispersionPlan",
        "Everything the dedisperser needs, derived from a DedispersionConfig.\n\n"
        "Most of a plan is low-level GPU data (kernel params, buffer layouts, the ring\n"
        "buffer), which python callers rarely touch. The exception is ``trees``, the\n"
        "per-(primary tree, early trigger) output geometry, and the decoding methods built\n"
        "on it -- and those are available with no GPU, from a \"minimal\" plan::\n\n"
        "    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)\n\n"
        "These two constructor flags default to True, which builds a complete plan and needs\n"
        "a CUDA device; see the constructor docstring for what each one turns off.\n\n"
        "The plan is immutable once constructed and is shared between dedisperser instances.\n\n"
        "Example::\n\n"
        "    config = DedispersionConfig.from_yaml('config.yaml')\n"
        "    plan = DedispersionPlan(config)\n"
        "    print(f'Plan has {plan.ntrees} trees')\n"
        "    for i, tree in enumerate(plan.trees):\n"
        "        print(f'Tree {i}: primary_tree_index={tree.primary_tree_index}, dm_range=[{tree.dm_min:.1f}, {tree.dm_max:.1f}]')");

    plan_cls
          // The C++ constructor takes a DedispersionPlan::Params, but that struct has only
          // three members, so python spells them as keyword arguments instead of wrapping it.
          .def(py::init([](const DedispersionConfig &config, bool mega_ringbuf, bool gpu_kernels,
                           bool input_freq_descending) {
              DedispersionPlan::Params params;
              params.mega_ringbuf = mega_ringbuf;
              params.gpu_kernels = gpu_kernels;
              params.input_freq_descending = input_freq_descending;
              return new DedispersionPlan(config, params);
          }),
               py::arg("config"), py::arg("mega_ringbuf") = true, py::arg("gpu_kernels") = true,
               py::arg("input_freq_descending") = false,
               "Create a DedispersionPlan from a configuration.\n\n"
               "The ``mega_ringbuf`` and ``gpu_kernels`` flags select how much of the plan gets\n"
               "initialized. The default (both True) is a 'complete' plan, which needs a CUDA\n"
               "device. Turning a flag off leaves members uninitialized, in exchange for a plan\n"
               "that is cheaper -- and, with ``mega_ringbuf=False``, constructible with no CUDA\n"
               "device at all.\n\n"
               "Both of these flags False gives a \"minimal\" plan: config-derived scalars, stage1\n"
               "ranks and ``trees`` only. This is how GPU-less code (``pirate_frb.varmap``,\n"
               "the grouper) gets at the dedispersion trees::\n\n"
               "    plan = DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)   # \"minimal\" plan\n\n"
               "Args:\n"
               "    config: DedispersionConfig object (the constructor calls its ``validate()``)\n"
               "    mega_ringbuf: if False, then ``DedispersionPlan.mega_ringbuf`` is None.\n"
               "        (Constructing a MegaRingbuf allocates page-locked host memory, so it\n"
               "        needs a CUDA device; this is the flag that decides whether a plan can\n"
               "        be built without one.)\n"
               "    gpu_kernels: if False, then all gpu kernel params\n"
               "        (``tree_gridding_kernel_params`` ... ``h2h_copy_kernel_params``) are\n"
               "        uninitialized. Leaving it True requires ``mega_ringbuf=True``; the\n"
               "        combination ``mega_ringbuf=False, gpu_kernels=True`` raises.\n"
               "    input_freq_descending: frequency order of the dedisperser's input array. Channel\n"
               "        0 is the lowest frequency if False, or the highest frequency if True.\n"
               "        FOOTGUN: this flag describes the input array only. Everything else which is\n"
               "        indexed by frequency channel is ordered from lowest to highest, whether or\n"
               "        not the flag is set (e.g. the ``freq_variances`` argument to\n"
               "        ``GpuDedisperser.fill_analytic_weights()``).")
          // A copy, since python could modify a reference.
          .def_property_readonly("config", [](const DedispersionPlan &self) { return DedispersionConfig(self.config); },
               "A copy of the DedispersionConfig used to create this plan")
          .def_property_readonly("gpu_kernels", [](const DedispersionPlan &self) { return self.params.gpu_kernels; },
               "The constructor argument: whether the plan has the parameters of the gpu kernels")
          .def_property_readonly("input_freq_descending", [](const DedispersionPlan &self) { return self.params.input_freq_descending; },
               "The constructor argument: whether channel 0 of the dedisperser's input has the highest frequency.\n"
               "Ignored if ``gpu_kernels`` is False")
          .def_readonly("dtype", &DedispersionPlan::dtype,
               "Data type for dedispersion (same as config.dtype)")
          .def_readonly("nfreq", &DedispersionPlan::nfreq,
               "Total number of frequency channels (same as config.get_total_nfreq())")
          .def_readonly("nt_in", &DedispersionPlan::nt_in,
               "Number of input time samples per chunk (same as config.time_samples_per_chunk)")
          .def_readonly("num_primary_trees", &DedispersionPlan::num_primary_trees,
               "Number of primary trees (same as config.num_primary_trees)")
          .def_readonly("beams_per_gpu", &DedispersionPlan::beams_per_gpu,
               "Number of beams processed per GPU (same as config.beams_per_gpu)")
          .def_readonly("beams_per_batch", &DedispersionPlan::beams_per_batch,
               "Number of beams per batch (same as config.beams_per_batch)")
          .def_readonly("num_active_batches", &DedispersionPlan::num_active_batches,
               "Number of active batches (same as config.num_active_batches)")
          .def_readonly("ntrees", &DedispersionPlan::ntrees,
               "Total number of stage2 trees (num_primary_trees + number of early triggers)")
          .def_readonly("nbits", &DedispersionPlan::nbits,
               "Number of bits per element (= 8 * config.dtype.itemsize)")
          .def_readonly("trees", &DedispersionPlan::trees,
               "Vector of DedispersionTree objects representing stage2 output trees.\n"
               "Length is ntrees. Each tree is one (primary tree, early trigger) pair.\n"
               "Ordered by primary tree, then by DECREASING early-trigger level.\n"
               "\n"
               "Note this builds a new list on every attribute access, but its elements are\n"
               "the plan's own trees, not copies (and each keeps the plan alive).")
          .def("dedispersion_tree_index", &DedispersionPlan::dedispersion_tree_index,
               py::arg("primary_tree_index"), py::arg("early_trigger_level"),
               "Returns the 'itree' of the tree with this (primary_tree_index,\n"
               "early_trigger_level) pair, i.e. the inverse of reading those two members of\n"
               "trees[itree]. Throws if either argument is out of range.")
          .def_readonly("stage1_dd_rank", &DedispersionPlan::stage1_dd_rank,
               "Active dedispersion rank of each stage1 tree.\n"
               "Vector of length num_primary_trees. Stage1 trees are internal to dedispersion.")
          .def_readonly("stage1_amb_rank", &DedispersionPlan::stage1_amb_rank,
               "Ambient rank of each stage1 tree (= log2 of the number of coarse frequency channels).\n"
               "Vector of length num_primary_trees.")
          .def_readonly("nelts_per_segment", &DedispersionPlan::nelts_per_segment,
               "Number of elements per GPU memory segment.\n"
               "Currently always constants::bytes_per_gpu_cache_line / sizeof(dtype)")
          .def_readonly("nbytes_per_segment", &DedispersionPlan::nbytes_per_segment,
               "Number of bytes per GPU memory segment.\n"
               "Currently always constants::bytes_per_gpu_cache_line")
          // Low-level kernel parameters. These are for callers that drive the GPU kernels by
          // hand instead of using a GpuDedisperser (e.g. varmap.brute_force._GpuSweep).
          // They encode the ring-buffer lag structure, so pass them through rather than
          // reconstructing them.
          .def_readonly("mega_ringbuf", &DedispersionPlan::mega_ringbuf,
               "The MegaRingbuf: the ring buffer through which stage 1 feeds stage 2.")
          .def_readonly("tree_gridding_kernel_params", &DedispersionPlan::tree_gridding_kernel_params,
               "TreeGriddingKernelParams for the (single) tree gridding kernel.")
          .def_readonly("lds_params", &DedispersionPlan::lds_params,
               "LaggedDownsamplingKernelParams for this plan. Meaningful only when\n"
               "num_primary_trees > 1, though it is filled (and valid) either way.")
          .def_readonly("stage1_dd_buf_params", &DedispersionPlan::stage1_dd_buf_params,
               "DedispersionBufferParams for the stage-1 input buffers: nbuf ==\n"
               "num_primary_trees, with entry ipri the input of primary tree ipri.")
          .def_readonly("stage1_dd_kernel_params", &DedispersionPlan::stage1_dd_kernel_params,
               "List of DedispersionKernelParams, length num_primary_trees (empty in a\n"
               "plan built with gpu_kernels=False).")
          .def_readonly("stage2_dd_kernel_params", &DedispersionPlan::stage2_dd_kernel_params,
               "List of DedispersionKernelParams, length ntrees (empty in a plan built\n"
               "with gpu_kernels=False).")
          .def_readonly("stage2_pf_params", &DedispersionPlan::stage2_pf_params,
               "List of PeakFindingKernelParams, length ntrees (empty in a plan built\n"
               "with gpu_kernels=False).")
          .def("to_yaml_string", &DedispersionPlan::to_yaml_string,
               py::arg("verbose") = false,
               py::arg("zones") = false,
               "Convert plan to YAML string representation.\n\n"
               "Args:\n"
               "    verbose: Include explanatory comments on fields\n"
               "    zones: Include the per-clag mega_ringbuf host/gpu zone breakdown\n\n"
               "Returns:\n"
               "    YAML string representation of the plan")
          .def_static("from_yaml_string", &DedispersionPlan::from_yaml_string,
               py::arg("config"), py::arg("plan_yaml"),
               "Rebuild a producer's plan, for a consumer that may be running a different\n"
               "pirate_frb build.\n\n"
               "Returns a \"minimal\" plan (see the constructor) built from ``config``,\n"
               "cross-checked field by field against the yaml; a disagreement raises, naming\n"
               "the field and both values. Nothing is adopted from the yaml: a plan is a pure\n"
               "function of its config.\n\n"
               "Args:\n"
               "    config: the producer's DedispersionConfig (from the same handshake).\n"
               "    plan_yaml: the producer's ``to_yaml_string()`` output.")
          .def_readonly_static("argmax_token_encoding", &DedispersionPlan::argmax_token_encoding,
               "Version number of the argmax token encoding (the tokens' bit layout and\n"
               "``decode_argmax()``'s reading of it). Files that store tokens record it, and\n"
               "SnrMapFile refuses another value.")
          .def("decode_argmax", &_plan_decode_argmax,
               py::arg("argmax_token"), py::arg("itree"),
               py::arg("idm_coarse"), py::arg("itime_coarse"),
               "Decode an argmax token into the winning trial parameters, i.e. the\n"
               "(subband, peak-finding profile, fine-grained dm, fine-grained arrival time)\n"
               "responsible for the corresponding element of tree ``itree``'s coarse SNR array\n"
               "(``coarse_snr``).\n\n"
               "The token records the Dcore (time granularity) of the peak-finding kernel\n"
               "that wrote it, so the plan alone decodes it.\n\n"
               "Raises on out-of-range indices or a malformed token, including a token with\n"
               "no Dcore field (e.g. an ``argmax_token`` element that no kernel wrote). See\n"
               "DedispersionPlan.hpp for the full spec.\n\n"
               "Args:\n"
               "    argmax_token: uint32 element of tree ``itree``'s ``argmax_token`` array.\n"
               "    itree: tree index, in ``[0, ntrees)``.\n"
               "    idm_coarse: dm index into ``coarse_snr`` / ``argmax_token``, in\n"
               "        ``[0, trees[itree].ndm_out)``.\n"
               "    itime_coarse: time index into ``coarse_snr`` / ``argmax_token``, in\n"
               "        ``[0, trees[itree].nt_out)``.\n\n"
               "Returns:\n"
               "    The tuple ``(fmin, fmax, tlo, thi, p)``, all TOPLEVEL-relative. ``fmin``\n"
               "    and ``fmax`` are tree-freq channels of the toplevel gridding, spanning the\n"
               "    winning frequency subband. ``tlo`` and ``thi`` are full-resolution time\n"
               "    samples with ``t=0`` at the start of the current chunk; they are EXCLUSIVE\n"
               "    trailing edges, and are frequently negative, since dedispersion delays\n"
               "    usually exceed the chunk length (they then refer to earlier chunks). ``p``\n"
               "    is the winning peak-finding profile index.")
          .def("decode_argmax2", &_plan_decode_argmax2,
               py::arg("itree"), py::arg("fmin"), py::arg("fmax"), py::arg("tlo"),
               py::arg("thi"), py::arg("p"),
               "Convert ``decode_argmax()`` output to physical parameters.\n\n"
               "The arguments ``fmin``, ``fmax``, ``tlo``, ``thi``, ``p`` are the tuple\n"
               "returned by ``decode_argmax()`` on the same ``itree``. See\n"
               "DedispersionPlan.hpp for the full spec.\n\n"
               "Returns:\n"
               "    The tuple ``(freq_lo_MHz, freq_hi_MHz, dm, timestamp_samp, width_samp)`` --\n"
               "    the low/high radio frequency of the winning subband, the dispersion measure\n"
               "    in pc/cm^3, the arrival time, and the winning peak-finder width in toplevel\n"
               "    time samples. ``timestamp_samp`` is the estimated arrival time of the pulse\n"
               "    center at the lowest radio frequency, in toplevel samples with ``t=0`` at\n"
               "    the START OF THE CURRENT CHUNK (not at ``fpga_seq=0``); the caller adds the\n"
               "    chunk's absolute FPGA start. It is NOT confined to ``[0, nt_in)`` -- an\n"
               "    early-trigger tree extrapolates to the band bottom, so the time can lie past\n"
               "    the chunk end, and the finite peak-finder kernel width can push an event\n"
               "    detected near the chunk start slightly before it.")
          // Vectorized ("batch") forms of decode_argmax() and decode_argmax2(). Checked against
          // the scalar methods by check_batch_decode() in pirate_frb/tests/test_decode_argmax.py,
          // under both 'test --amax' and 'test --serv', where they also serve as the reference
          // for FrbEventList::from_dedisperser_output() (check_frb_event_list()).
          .def("decode_argmax_batch",
               [](const DedispersionPlan &plan, const Array<uint> &argmax_tokens,
                  const Array<long> &itrees, const Array<long> &idms, const Array<long> &itimes) {
                   const char *fname = "decode_argmax_batch";
                   long n = argmax_tokens.size;

                   if (n <= 0)
                       throw runtime_error("decode_argmax_batch: empty input arrays (callers"
                                           " should short-circuit the zero-event case)");

                   _check_batch_arg(fname, "argmax_tokens", argmax_tokens, n);
                   _check_batch_arg(fname, "itrees", itrees, n);
                   _check_batch_arg(fname, "idms", idms, n);
                   _check_batch_arg(fname, "itimes", itimes, n);

                   Array<long> fmins({n}, af_uhost);
                   Array<long> fmaxs({n}, af_uhost);
                   Array<long> tlos({n}, af_uhost);
                   Array<long> this_({n}, af_uhost);
                   Array<long> ps({n}, af_uhost);

                   // Per-element validation (out-of-range itree, malformed argmax tokens,
                   // out-of-range dm/time indices) all comes from decode_argmax() itself.
                   for (long i = 0; i < n; i++) {
                       plan.decode_argmax(argmax_tokens.data[i], itrees.data[i],
                                          idms.data[i], itimes.data[i],
                                          fmins.data[i], fmaxs.data[i], tlos.data[i],
                                          this_.data[i], ps.data[i]);
                   }

                   return py::make_tuple(fmins, fmaxs, tlos, this_, ps);
               },
               py::arg("argmax_tokens"), py::arg("itrees"), py::arg("idms"), py::arg("itimes"),
               "Vectorized ``decode_argmax()``: decodes many argmax tokens at once.\n\n"
               "Inputs are 1-d nonempty host arrays of equal length, one event per element\n"
               "(argmax_tokens: uint32; itrees/idms/itimes: int64). Returns TOPLEVEL-relative\n"
               "``(fmins, fmaxs, tlos, this, ps)``, each an int64 array; element ``i`` is\n"
               "``decode_argmax(argmax_tokens[i], itrees[i], idms[i], itimes[i])``, and any\n"
               "element that the scalar method would reject raises. Empty arrays are rejected,\n"
               "so callers should short-circuit the zero-event case.")
          .def("decode_argmax2_batch",
               [](const DedispersionPlan &plan, const Array<long> &itrees, const Array<long> &fmins,
                  const Array<long> &fmaxs, const Array<long> &tlos, const Array<long> &this_,
                  const Array<long> &ps) {
                   const char *fname = "decode_argmax2_batch";
                   long n = itrees.size;

                   if (n <= 0)
                       throw runtime_error("decode_argmax2_batch: empty input arrays (callers"
                                           " should short-circuit the zero-event case)");

                   _check_batch_arg(fname, "itrees", itrees, n);
                   _check_batch_arg(fname, "fmins", fmins, n);
                   _check_batch_arg(fname, "fmaxs", fmaxs, n);
                   _check_batch_arg(fname, "tlos", tlos, n);
                   _check_batch_arg(fname, "this", this_, n);
                   _check_batch_arg(fname, "ps", ps, n);

                   Array<double> freqs_lo({n}, af_uhost);
                   Array<double> freqs_hi({n}, af_uhost);
                   Array<double> dms({n}, af_uhost);
                   Array<double> timestamps({n}, af_uhost);
                   Array<double> widths({n}, af_uhost);

                   for (long i = 0; i < n; i++) {
                       plan.decode_argmax2(itrees.data[i],
                                           fmins.data[i], fmaxs.data[i], tlos.data[i],
                                           this_.data[i], ps.data[i],
                                           freqs_lo.data[i], freqs_hi.data[i],
                                           dms.data[i], timestamps.data[i],
                                           widths.data[i]);
                   }

                   return py::make_tuple(freqs_lo, freqs_hi, dms, timestamps, widths);
               },
               py::arg("itrees"), py::arg("fmins"), py::arg("fmaxs"),
               py::arg("tlos"), py::arg("this"), py::arg("ps"),
               "Vectorized ``decode_argmax2()``: converts ``decode_argmax_batch()`` outputs\n"
               "to physical params.\n\n"
               "Returns ``(freqs_lo_MHz, freqs_hi_MHz, dms, timestamps_samp, widths_samp)``,\n"
               "each a float64 array. Timestamps are CHUNK-RELATIVE toplevel sample counts\n"
               "(extrapolated to the full-band lowest frequency); the caller converts to\n"
               "absolute FPGA counts. Empty arrays are rejected.")
          .def("compute_steady_state_it0", &DedispersionPlan::compute_steady_state_it0,
               py::arg("itree"),
               "Time index at which each of tree ``itree``'s DM channels becomes\n"
               "\"steady-state\".\n\n"
               "An element ``(ichunk, ibeam, idm, it)`` of the tree's coarse SNR array is\n"
               "steady-state, i.e. unaffected by the zero-padding before the start of the\n"
               "acquisition, iff ``ichunk*nt_out + it >= result[idm]``. Earlier elements are\n"
               "computed from sums whose footprint extends past the start of the acquisition,\n"
               "so their ``coarse_snr`` values are artificially low -- warmup artifacts, not real\n"
               "triggers.\n\n"
               "Returns:\n"
               "    A 1-d int64 array of shape ``(trees[itree].ndm_out,)``, in host memory.\n"
               "    Needs no CUDA device.")
          .def("n_index_mapping", &DedispersionPlan::n_index_mapping,
               py::arg("iparent"), py::arg("ichild"),
               "Subband index mapping between two trees of this plan: a list of length\n"
               "``trees[ichild].frequency_subbands.N``, whose entry ``n_c`` is the parent\n"
               "subband searching the same toplevel band.\n\n"
               "Bands are matched by toplevel range ``(n_to_toplevel_flo, n_to_toplevel_fhi)``,\n"
               "so trees of different rank are comparable. Raises if the child searches a band\n"
               "the parent does not; the message says so if the arguments look reversed.\n\n"
               "The usual pair is an early-trigger tree and its ``(primary_tree_index, 0)``\n"
               "parent, but equal ``primary_tree_index`` is not required, and the identity\n"
               "case ``(t, t)`` works. Calling both ways round tests set EQUALITY.")
          .def("m_index_mapping", &DedispersionPlan::m_index_mapping,
               py::arg("iparent"), py::arg("ichild"),
               "As ``n_index_mapping()``, but over multiplets: a list of length\n"
               "``trees[ichild].frequency_subbands.M``, whose entry ``m_c`` is the parent\n"
               "multiplet with the same band and the same fine-DM index within it.\n\n"
               "Additionally raises unless matched bands have the same subband level.\n\n"
               "Does NOT check ``nprofiles`` or the coarse-DM count ``2**(tree_rank -\n"
               "pf_rank)``: those are not subband geometry, and a caller building a row map\n"
               "over (dm, multiplet, profile) must check them itself.")
    ;

    // GpuDedisperser. No class docstring here: it lives in the Python injector
    // (pirate_frb/GpuDedisperser.py, option 2 in notes/docstrings.md), which also injects:
    //   - the constructor, which takes ksgpu.CudaStreamWrapper (or None) for the three streams.
    //   - launch(), which takes a cupy stream (default: the current stream), and wraps _launch().
    //
    // The destructor waits for the GPU, so it releases the GIL: other threads can continue, and a
    // python callback that is queued on a stream can run.
    py::class_<GpuDedisperser, std::shared_ptr<GpuDedisperser>>(m, "GpuDedisperser", py::release_gil_before_calling_cpp_dtor())
          .def(py::init([](std::shared_ptr<DedispersionPlan> plan,
                          int cuda_device_id,
                          const CudaStreamWrapper &g2h_stream,
                          const CudaStreamWrapper &dd_h2g_stream,
                          const CudaStreamWrapper &et_h2g_stream,
                          bool unweighted_dd_variance) {
              GpuDedisperser::Params params;
              params.plan = plan;
              params.cuda_device_id = cuda_device_id;
              params.g2h_stream = g2h_stream;
              params.dd_h2g_stream = dd_h2g_stream;
              params.et_h2g_stream = et_h2g_stream;
              params.unweighted_dd_variance = unweighted_dd_variance;
              return GpuDedisperser::create(params);
          }),
          py::arg("plan"),
          py::arg("cuda_device_id"),
          py::arg("g2h_stream") = CudaStreamWrapper(),
          py::arg("dd_h2g_stream") = CudaStreamWrapper(),
          py::arg("et_h2g_stream") = CudaStreamWrapper(),
          py::arg("unweighted_dd_variance") = false)
          .def_readonly("config", &GpuDedisperser::config)
          .def_readonly("plan", &GpuDedisperser::plan)
          .def_readonly("dtype", &GpuDedisperser::dtype)
          .def_readonly("nfreq", &GpuDedisperser::nfreq)
          .def_readonly("nt_in", &GpuDedisperser::nt_in)
          .def_readonly("total_beams", &GpuDedisperser::total_beams)
          .def_readonly("beams_per_batch", &GpuDedisperser::beams_per_batch)
          .def_readonly("nstreams", &GpuDedisperser::nstreams)
          .def_readonly("nbatches", &GpuDedisperser::nbatches)
          .def_readonly("ntrees", &GpuDedisperser::ntrees)
          .def_readonly("trees", &GpuDedisperser::trees)
          .def_readonly("resource_tracker", &GpuDedisperser::resource_tracker,
               "Resource usage per beam batch. Doesn't include the arrays which the caller passes\n"
               "to ``launch()``, see ``input_nbytes``, ``weights_nbytes``, ``snrmap_nbytes`` and\n"
               "``variance_nbytes``.")
          .def_readonly("input_nbytes", &GpuDedisperser::input_nbytes,
               "GPU memory (bytes) of the input array for one beam batch.")
          .def_readonly("weights_nbytes", &GpuDedisperser::weights_nbytes,
               "GPU memory (bytes) of the peak-finding weights for one beam batch.")
          .def_readonly("snrmap_nbytes", &GpuDedisperser::snrmap_nbytes,
               "GPU memory (bytes) of the output arrays (coarse_snr and argmax_token, all trees)\n"
               "for one beam batch.")
          .def_readonly("variance_nbytes", &GpuDedisperser::variance_nbytes,
               "GPU memory (bytes) of the optional output arrays unweighted_dd_variance (all trees)\n"
               "for one beam batch. 0, if the constructor argument ``unweighted_dd_variance`` is False.")
          .def_property_readonly("pf_weight_layouts",
               [](const GpuDedisperser &self) {
                   std::vector<GpuPfWeightLayout> ret;
                   for (const auto &kernel: self.cdd2_kernels)
                       ret.push_back(kernel->pf_weight_layout);
                   return ret;
               },
               "List of GpuPfWeightLayout (length ntrees), the GPU memory layout of the peak-finding\n"
               "weights.")
          .def_readonly("Dcores", &GpuDedisperser::Dcores,
               "Per-tree internal time-downsampling factors of the GPU peak-finding kernels\n"
               "(length ntrees). Compiled into the cdd2 kernels, so they cannot be predicted\n"
               "from the plan. Pass them to ``ReferenceDedisperser(Dcores=)`` to reproduce\n"
               "this dedisperser's outputs (coarse_snr and argmax_token). Decoding an argmax\n"
               "token does not need them: every token records its own Dcore.")
          .def("allocate", &GpuDedisperser::allocate,
               py::arg("gpu_allocator"), py::arg("host_allocator"),
               py::call_guard<py::gil_scoped_release>(),   // GPU/host buffer allocation + worker spawn
               "Allocate the dedisperser's own GPU and host memory. Must be called before ``launch()``.\n\n"
               "Args:\n"
               "    gpu_allocator: BumpAllocator for GPU memory (with flags 'af_gpu | af_zero')\n"
               "    host_allocator: BumpAllocator for host memory (with flags 'af_rhost | af_zero')")
          // Low-level launch (raw stream_ptr). Python callers should use launch(), which is injected
          // in pirate_frb/GpuDedisperser.py. Releases the GIL, since it can block until the GPU has
          // made progress, and until the dedisperser's worker thread has queued its work.
          .def("_launch",
               [](GpuDedisperser &self,
                  const Array<void> &input,
                  const std::vector<Array<void>> &weights,
                  const std::vector<Array<void>> &coarse_snr,
                  const std::vector<Array<uint>> &argmax_token,
                  long ichunk, long ibatch, uintptr_t stream_ptr,
                  const std::vector<Array<float>> &unweighted_dd_variance) {
                   cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                   self.launch(input, weights, coarse_snr, argmax_token, ichunk, ibatch, stream, unweighted_dd_variance);
               },
               py::arg("input"), py::arg("weights"), py::arg("coarse_snr"), py::arg("argmax_token"),
               py::arg("ichunk"), py::arg("ibatch"), py::arg("stream_ptr"), py::arg("unweighted_dd_variance"),
               py::call_guard<py::gil_scoped_release>())
          .def("allocate_weights", &GpuDedisperser::allocate_weights,
               py::arg("gpu_allocator"),
               py::call_guard<py::gil_scoped_release>(),
               "Allocate peak-finding weights for one beam batch, in the memory layout that\n"
               "``launch()`` expects. Can be called before ``allocate()``.\n\n"
               "Returns a list of cupy arrays (length ntrees), to be filled by the caller, e.g. with\n"
               "``fill_analytic_weights()``.\n\n"
               "Args:\n"
               "    gpu_allocator: BumpAllocator for GPU memory")
          .def("fill_analytic_weights", &GpuDedisperser::fill_analytic_weights,
               py::arg("weights"), py::arg("freq_variances"),
               py::call_guard<py::gil_scoped_release>(),   // CPU loops + GPU copies + synchronize
               "Fill the peak-finding weights with NON-random analytic weights, derived from the\n"
               "per-channel noise variances. All beams get identical weights. This is the\n"
               "weighting a real search uses, so peak-finding coarse_snr values come out as SNRs.\n\n"
               "Returns after the weights have been copied to the GPU. Doesn't wait for previous\n"
               "launches which use the same weights: the caller must do this first.\n\n"
               "Args:\n"
               "    weights: list of cupy arrays, from ``allocate_weights()``.\n"
               "    freq_variances: host numpy array, float64, length nfreq (all positive).\n"
               "        Typically XEngineMetadata.get_channel_variances(). Ordered from lowest to\n"
               "        highest frequency, even if the input array is not (i.e. if the plan was\n"
               "        built with ``input_freq_descending=True``).")
          .def("fill_weights", &GpuDedisperser::fill_weights,
               py::arg("weights"), py::arg("itree"), py::arg("host_weights"),
               py::call_guard<py::gil_scoped_release>(),   // heavy CPU permute + blocking H2D copy
               "Fill the peak-finding weights for one tree, from an array on the host. (Slow,\n"
               "intended for tests.)\n\n"
               "Returns after the weights have been copied to the GPU. Doesn't wait for previous\n"
               "launches which use the same weights: the caller must do this first.\n\n"
               "Args:\n"
               "    weights: list of cupy arrays, from ``allocate_weights()``. Only ``weights[itree]``\n"
               "        is modified.\n"
               "    itree: tree index, in [0, ntrees)\n"
               "    host_weights: host numpy array, float32, shape (beams_per_batch, t.ndm_wt,\n"
               "        t.nt_wt, t.frequency_subbands.N, t.nprofiles) with t = plan.trees[itree].")
          .def_static("test_random", &GpuDedisperser::test_random,
               py::call_guard<py::gil_scoped_release>())
          .def_static("test_one", &GpuDedisperser::test_one,
               py::arg("config"),
               py::arg("nchunks"),
               py::arg("host_only") = false,
               py::arg("use_grouper") = false,
               py::call_guard<py::gil_scoped_release>())
          .def("time", &GpuDedisperser::time,
               py::arg("stream_pool"), py::arg("gpu_allocator"), py::arg("cpu_allocator"), py::arg("niterations"),
               py::call_guard<py::gil_scoped_release>(),   // minutes-long benchmark loop
               "Run timing benchmark.\n\n"
               "Must be called after ``allocate()``, and before the first ``launch()``.\n\n"
               "Args:\n"
               "    stream_pool: CudaStreamPool with ``plan.num_active_batches`` compute streams. For\n"
               "        realistic timings, the dedisperser's copy streams should be from this pool.\n"
               "    gpu_allocator: BumpAllocator for GPU memory (for raw data, and all arrays which\n"
               "        are passed to ``launch()``)\n"
               "    cpu_allocator: BumpAllocator for host memory (for raw data)\n"
               "    niterations: Number of timing iterations")
    ;

    // ReferenceDedisperser: CPU reference dedisperser (testing / variance studies).
    // Bound as the abstract base ReferenceDedisperserBase, via a factory py::init that
    // returns a concrete subclass as shared_ptr<Base>; Python sees one type.
    py::class_<ReferenceDedisperserBase, std::shared_ptr<ReferenceDedisperserBase>>(m, "ReferenceDedisperser",
        "CPU reference dedisperser (for testing and variance studies).\n"
        "\n"
        "Constructed directly:\n"
        "    ReferenceDedisperser(plan, sophistication, tree_domain_input=False, Dcores=None)\n"
        "\n"
        "'sophistication' (0, 1, or 2) selects the reference implementation:\n"
        "\n"
        "* 0 -- one-stage dedispersion (instead of two stages); in downsampled trees,\n"
        "  compute twice as many DMs as necessary then drop the bottom half; each\n"
        "  early trigger is a separate tree (disregarding some input channels).\n"
        "* 1 -- the same two-stage tree/lag structure as the plan; lags applied with a\n"
        "  per-tree ReferenceLagbuf (not ring/staging buffers); lags split into\n"
        "  segments + residuals, but not further split into chunks.\n"
        "* 2 -- as close to the GPU implementation as possible.\n"
        "\n"
        "All three produce the same peak-finding output, modulo float roundoff.\n"
        "\n"
        "Dcores (list of int, length ntrees) sets the peak-finders' internal time\n"
        "downsampling, which is the time granularity of their argmax tokens (every\n"
        "token records it). The default is one profile evaluation per output bin at the\n"
        "coarsest level (trees[i].time_downsampling). To reproduce a GpuDedisperser's\n"
        "outputs (coarse_snr and argmax_token), pass its ``Dcores``: the GPU values are\n"
        "compiled into the cdd2 kernels and cannot be predicted from the plan.\n"
        "\n"
        "FOOTGUN: in a tree with K = ``pf_kernels[itree].xdm_rank`` > 0, the fourth byte of each\n"
        "token in ``argmax_token[itree]`` is an extra-DM index mu, and the winning input DM row is\n"
        "(d << K) | mu rather than the output row d. That is how the tokens are made identical\n"
        "to a GpuDedisperser's. K is zero in the main trees of many configs, so\n"
        "code which ignores it can look correct and not be. Use ``plan.decode_argmax()``\n"
        "rather than parsing tokens by hand.\n"
        "\n"
        "``out_sb[itree]`` is free of that footgun and is what variance calculations should\n"
        "use. It is the tree's subband array after dedisperse(), shape ``(beams_per_batch,\n"
        "Dpf, M, t.nt_ds)`` with ``Dpf = 2^(r-R)`` the full coarse-DM count -- the same\n"
        "layout GpuSbDedispersionKernel writes, whatever K is. Pair it with\n"
        "ReferencePfSquare (reshaping the (Dpf, M) pair into its 'ndm' row count) to get a\n"
        "CPU sweep that mirrors the GPU one. It is a view into internal storage, which the\n"
        "next dedisperse() overwrites.\n"
        "\n"
        "If tree_domain_input=True, the tree gridding kernel is skipped: input_array has\n"
        "shape (beams_per_batch, 2^toplevel_tree_rank, nt_in) and is interpreted as an\n"
        "already-gridded toplevel tree-domain array. Used by unit tests that inject probes\n"
        "into specific tree-freq channels (see test_decode_argmax).")
        .def(py::init([](std::shared_ptr<DedispersionPlan> plan, int sophistication,
                         bool tree_domain_input, std::optional<std::vector<long>> Dcores) {
            ReferenceDedisperserBase::Params p;
            p.plan = plan;
            p.sophistication = sophistication;
            p.tree_domain_input = tree_domain_input;
            if (Dcores.has_value())
                p.Dcores = *Dcores;

            // make() -- plan walk plus large host allocations -- runs GIL-free.
            py::gil_scoped_release nogil;
            return ReferenceDedisperserBase::make(p);
        }), py::arg("plan"), py::arg("sophistication"),
            py::arg("tree_domain_input") = false,
            py::arg("Dcores") = py::none())
        // params fields (nested) exposed as read-only properties:
        .def_property_readonly("sophistication",   [](const ReferenceDedisperserBase &d){ return d.params.sophistication; })
        .def_property_readonly("tree_domain_input", [](const ReferenceDedisperserBase &d){ return d.params.tree_domain_input; })
        .def_readonly("Dcores", &ReferenceDedisperserBase::Dcores,
            "Per-tree peak-finder internal time-downsampling factors (length ntrees):\n"
            "the constructor's Dcores argument, or the default described there.")
        // derived convenience members:
        .def_readonly("ntrees",          &ReferenceDedisperserBase::ntrees)
        .def_readonly("nfreq",           &ReferenceDedisperserBase::nfreq)
        .def_readonly("nt_in",           &ReferenceDedisperserBase::nt_in)
        .def_readonly("total_beams",     &ReferenceDedisperserBase::total_beams)
        .def_readonly("beams_per_batch", &ReferenceDedisperserBase::beams_per_batch)
        .def_readonly("nbatches",        &ReferenceDedisperserBase::nbatches)
        .def_readonly("config",          &ReferenceDedisperserBase::config)
        .def_readonly("trees",           &ReferenceDedisperserBase::trees)
        // Input/weights buffers (write into these zero-copy views before dedisperse()):
        .def_readonly("input_array",     &ReferenceDedisperserBase::input_array)
        .def_readonly("wt_arrays",       &ReferenceDedisperserBase::wt_arrays)
        // Per-tree ReferencePeakFindingKernels (e.g. for eval_tokens() in unit tests):
        .def_readonly("pf_kernels",      &ReferenceDedisperserBase::pf_kernels)
        // Filled by dedisperse(), and read after it returns:
        .def_readonly("coarse_snr",      &ReferenceDedisperserBase::coarse_snr)
        .def_readonly("argmax_token",    &ReferenceDedisperserBase::argmax_token)
        .def_readonly("out_sb",          &ReferenceDedisperserBase::out_sb)
        .def("dedisperse",               &ReferenceDedisperserBase::dedisperse,
             py::arg("ichunk"), py::arg("ibatch"),
             py::call_guard<py::gil_scoped_release>(),   // heavy CPU dedispersion + peak-finding
             "Dedisperse one (ichunk, ibatch). Fills coarse_snr/argmax_token and out_sb.")
    ;
}
