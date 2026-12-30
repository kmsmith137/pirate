// Python bindings for the chimefrb port (pirate_frb.chimefrb subpackage). C++ classes
// are defined in include/pirate/chimefrb/*.hpp; see pirate_pybind11.cpp for the main
// module.
//
// The method injections of the transforms and kernels all live in one file,
// pirate_frb/chimefrb/cpp_transforms.py, which applies them and re-exports the classes:
//   - AssembledChunk, GpuClipperBase: none
//   - GpuWiDownsamplingKernel: launch() and launch_masked() convert stream=None to the current
//     cupy stream, and launch_masked() converts out_w=None to an empty array
//   - GpuWrmsKernel: launch() and launch_masked() convert stream=None to the current cupy
//     stream, and let the caller omit the scratch array
//   - GpuTransform: the python side shared by every transform, C++ or python -- launch() (converts
//     stream=None to the current cupy stream), the check_yaml_keys() classmethod, __repr__, and
//     the defaults of three python-side declarations: yaml_context_keys = (), seed = None and
//     prelude_timescale = 0.0 (see cpp_transforms.py). The python side specific to
//     transforms WRITTEN in python (the constructor, the launch_checked() and yaml stubs, the
//     hook the trampoline below calls) is the plain python class GpuPythonTransform, not an
//     injection.
//   - The five "transforms" -- GpuBadChannelMask, GpuIntensityClipper, GpuStdDevClipper,
//     GpuPolynomialDetrender, GpuSplineDetrender -- add to_yaml_dict() / from_yaml_dict()
//     (the yaml form) and from_json_dict() (the old rf_pipelines json form); see
//     pirate_frb/chimefrb/utils.py. GpuBadChannelMask's __init__ also normalizes
//     its range arguments to python floats.
//   - GpuJointDetrender: __init__ checks its arguments, and the yaml pair is added.
//   - GpuNestedBoxClipper: the yaml pair is added, with the class attribute yaml_context_keys =
//     ('dt_sample',).
//   - BonsaiMaskFiller: __init__ converts its arguments, and the yaml pair is added, with the
//     class attribute yaml_context_keys = ('dt_sample', 'seed'): the reader's values that its
//     yaml factory takes (see transform_from_yaml_dict() in pirate_frb/chimefrb/utils.py).
//   - MaskFillingJointDetrender: as BonsaiMaskFiller, and launch_for_test() gets a python form.
//   - CautiousVarianceEstimator: the same, but only with yaml_context_keys = ('dt_sample',).
//   - CautiousDetrender: the same, with yaml_context_keys = ('dt_sample', 'seed', 'dedispersion_config').
//   - AspirationalVarianceEstimator: __init__ converts its arguments, and the yaml pair is added, with
//     yaml_context_keys = ('dt_sample', 'dedispersion_config').
//   - WeightedJointDetrender: __init__ checks its arguments, the yaml pair is added, and launch_for_test() gets a python form.
//   - JointSplineFitSettings: none. The function joint_spline_fit() has a python wrapper, with the docstring, in
//     pirate_frb/chimefrb/JointSplineFit.py.
//   - PipelineContext: poison_for_test() converts stream=None to the current cupy stream.
//
// Three classes are the exception, none of them part of the transform interface -- they are
// the steps that surround a chain rather than links in it -- and each with its injections in
// a file of its own:
//
//   - AssembledChunkReader (pirate_frb/chimefrb/AssembledChunkReader.py): __iter__ (so
//     "for chunk in reader" works), the context-manager pair, and __repr__, plus the class
//     docstring (option 2 in notes/docstrings.md), since the python interface IS the
//     injection.
//   - ChimeDequantizationKernel (pirate_frb/chimefrb/ChimeDequantizationKernel.py), the step
//     BEFORE a chain: launch() converts stream=None to the current cupy stream. Its class
//     docstring is here (option 1), like the other kernels'.
//   - BonsaiMaskFillingKernel (pirate_frb/chimefrb/BonsaiMaskFillingKernel.py), the step AFTER
//     a chain: launch() converts stream=None to the current cupy stream, and V=None, W=None to
//     empty arrays, and the methods make_state() and from_timescales() are added.
//
// The numpy reference for each transform and kernel is a file of its own,
// pirate_frb/chimefrb/Reference<ClassName>.py, and holds no injections.

#define PY_ARRAY_UNIQUE_SYMBOL PyArray_API_pirate
#define NO_IMPORT_ARRAY  // Secondary file: don't call _import_array()
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <array>
#include <optional>
#include <pybind11/stl.h>
#include <ksgpu/pybind11.hpp>

#include "../include/pirate/chimefrb/AspirationalVarianceEstimator.hpp"
#include "../include/pirate/chimefrb/AssembledChunk.hpp"
#include "../include/pirate/chimefrb/AssembledChunkReader.hpp"
#include "../include/pirate/chimefrb/BadChannelMask.hpp"
#include "../include/pirate/chimefrb/BonsaiMaskFiller.hpp"
#include "../include/pirate/chimefrb/BonsaiMaskFillingKernel.hpp"
#include "../include/pirate/chimefrb/CautiousDetrender.hpp"
#include "../include/pirate/chimefrb/CautiousVarianceEstimator.hpp"
#include "../include/pirate/chimefrb/ChimeDequantizationKernel.hpp"
#include "../include/pirate/chimefrb/ClipperAxis.hpp"
#include "../include/pirate/chimefrb/ClipperBase.hpp"
#include "../include/pirate/chimefrb/IntensityClipper.hpp"
#include "../include/pirate/chimefrb/JointDetrender.hpp"
#include "../include/pirate/chimefrb/JointSplineFit.hpp"
#include "../include/pirate/chimefrb/MaskFillingJointDetrender.hpp"
#include "../include/pirate/chimefrb/NestedBoxClipper.hpp"
#include "../include/pirate/chimefrb/PipelineContext.hpp"
#include "../include/pirate/chimefrb/PolynomialDetrender.hpp"
#include "../include/pirate/chimefrb/SplineDetrender.hpp"
#include "../include/pirate/chimefrb/StdDevClipper.hpp"
#include "../include/pirate/chimefrb/SweepWeightKernels.hpp"
#include "../include/pirate/chimefrb/Transform.hpp"
#include "../include/pirate/chimefrb/WeightedJointDetrender.hpp"
#include "../include/pirate/chimefrb/WiDownsamplingKernel.hpp"
#include "../include/pirate/chimefrb/WrmsKernel.hpp"
#include "../include/pirate/SlabAllocator.hpp"

using namespace std;
using namespace ksgpu;
using namespace pirate::chimefrb;
namespace py = pybind11;


// type_caster<ClipperAxis>: python sees the three axis names, C++ sees the enum, with the
// conversion here -- the arrangement ksgpu uses for Dtype (python sees numpy.dtype) and for
// Array<T>. The mapping itself is axis_to_string() / axis_from_string() in ClipperAxis.hpp,
// where C++ callers (the time_selected() printouts) use it too.
//
// load() THROWS on a bad value rather than returning false. A soft failure makes pybind11
// report "incompatible function arguments" followed by every overload's signature, which is
// useless to read after a typo; ksgpu's Array caster made the same choice for the same
// reason. The isinstance check is what makes axis=1 read like axis='freqq' rather than like
// a pybind11 internal cast error.
namespace PYBIND11_NAMESPACE {
namespace detail {

template<>
struct type_caster<pirate::chimefrb::ClipperAxis>
{
    PYBIND11_TYPE_CASTER(pirate::chimefrb::ClipperAxis, const_name("str"));

    bool load(handle src, bool)
    {
        if (!isinstance<str>(src)) {
            std::string t = str(type::handle_of(src).attr("__name__"));
            throw std::runtime_error("chimefrb: expected axis to be the string 'freq', 'time'"
                                     " or 'none', got a " + t);
        }

        value = pirate::chimefrb::axis_from_string(src.cast<std::string>());
        return true;
    }

    static handle cast(pirate::chimefrb::ClipperAxis axis, return_value_policy, handle)
    {
        return str(pirate::chimefrb::axis_to_string(axis)).release();
    }
};

}}  // namespace PYBIND11_NAMESPACE::detail


namespace pirate {


// Guard for the four array attributes, which are empty on a metadata-only chunk. Left as
// plain def_readonly, such an attribute would fail inside the ksgpu caster, whose message
// ("Converting zero-dimensional C++ arrays to python is currently not allowed") names
// neither the attribute nor the flag that explains it.
static void _check_arrays_read(const AssembledChunk &self, const char *name)
{
    if (self.metadata_only)
        throw std::runtime_error("AssembledChunk." + std::string(name) + ": this chunk was read"
                                 " with metadata_only=True, so it has the scalar metadata but"
                                 " none of the arrays. Re-read the file with metadata_only=False"
                                 " (the default) if you need them.");
}


// Helper for the two decode bindings: use the caller's 'out' array if there is one,
// otherwise allocate a fresh (nfreq, nt) float32 array.
static Array<float> _decode_dst(const AssembledChunk &self, optional<Array<float>> &out)
{
    if (out)
        return *out;
    return Array<float> ({self.nfreq(), self.nt()}, af_uhost);
}


// PyGpuTransform: the python side of GpuTransform (a pybind11 "trampoline"). When a
// python class subclasses GpuTransform, pybind11 constructs this class in its place, so
// that the virtual methods launch_checked() and declare_arrays() reach the python subclass.
struct PyGpuTransform : public GpuTransform
{
    using GpuTransform::GpuTransform;

    // Called by GpuTransform::launch() after the argument checks. Hands everything to ONE python method,
    // GpuPythonTransform._dispatch_launch_checked() (pirate_frb/chimefrb/GpuPythonTransform.py),
    // which makes the stream current and calls the subclass's launch_checked(intensity,
    // rfi_mask, ctx). Keeping that handling in python keeps it readable from python. A python class that
    // subclasses GpuTransform directly, rather than GpuPythonTransform, has no such method, and its first
    // launch() is refused here.
    //
    // The arrays reach python as new cupy objects on the caller's memory (the ksgpu caster's
    // DLPack export), so in-place writes in launch_checked() land in the caller's arrays. The context is
    // the caller's python object.
    void launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
                        cudaStream_t stream) const override
    {
        py::gil_scoped_acquire gil;   // launch() is bound with the GIL released

        py::function f = py::get_override(static_cast<const GpuTransform *>(this),
                                          "_dispatch_launch_checked");
        if (!f)
            throw std::runtime_error(class_name + ": a transform written in python must derive from"
                                     " GpuPythonTransform (pirate_frb.chimefrb), not from"
                                     " GpuTransform directly; see GpuPythonTransform.py");

        f(intensity, rfi_mask, py::cast(&ctx, py::return_value_policy::reference), reinterpret_cast<uintptr_t>(stream));
    }

    // Called by the PipelineContext constructor. A python class that declares no arrays doesn't define this
    // method, and then the C++ default is called.
    //
    // The context is passed by reference: with the default policy, python would get a copy of it (or an
    // error, since PipelineContext is noncopyable), and the declarations would be lost. While its constructor
    // runs, the context has no python object yet. So the python method gets a temporary one, which doesn't own
    // the context, and must not be kept.
    void declare_arrays(PipelineContext &ctx) override
    {
        py::gil_scoped_acquire gil;

        py::function f = py::get_override(static_cast<const GpuTransform *>(this), "declare_arrays");
        if (f)
            f(py::cast(&ctx, py::return_value_policy::reference));
        else
            GpuTransform::declare_arrays(ctx);
    }
};


void register_chimefrb_bindings(pybind11::module &m)
{
    py::class_<AssembledChunk, std::shared_ptr<AssembledChunk>>(m, "AssembledChunk",
        "One data file written by the old CHIME FRB search, in the format ch_frb_io calls\n"
        "\"assembled_chunk in msgpack format\".\n"
        "\n"
        "Read one with :meth:`from_msgpack`, then call :meth:`decode_intensity` to get\n"
        "physical units::\n"
        "\n"
        "    chunk = chimefrb.AssembledChunk.from_msgpack('chunk_01060317.msg')\n"
        "    intensity = chunk.decode_intensity(apply_rfimask=False)   # (nfreq, nt) float32\n"
        "\n"
        "Only uncompressed, format-version-2 files are supported; anything else raises.\n"
        "\n"
        "The ``data``, ``scales``, ``offsets`` and ``rfi_mask`` attributes are zero-copy\n"
        "numpy views into one buffer owned by the chunk. They stay valid for as long as the\n"
        "arrays themselves are alive -- no context manager is needed.\n"
        "\n"
        "A chunk read with ``metadata_only=True`` has every scalar attribute but none of the\n"
        "arrays: those four attributes raise, as do :meth:`decode_intensity` and\n"
        ":meth:`decode_weights`. Such a read is ~30x cheaper (four small reads instead of\n"
        "17 MB) and validates the file just as thoroughly, which makes it the cheap way to\n"
        "survey an acquisition. :meth:`from_msgpack` releases the GIL, so a\n"
        "``concurrent.futures.ThreadPoolExecutor`` parallelizes such a scan.")

        .def_static("from_msgpack", &AssembledChunk::from_msgpack,
            py::arg("filename"), py::arg("metadata_only") = false,
            py::arg("allocator") = std::shared_ptr<SlabAllocator>(),
            py::call_guard<py::gil_scoped_release>(),
            "Read and parse one file. Raises if it is truncated, corrupt, compressed, or not\n"
            "msgpack format version 2.\n"
            "\n"
            "With 'metadata_only' True, the array bodies are not read (see the class\n"
            "docstring), and 'allocator' goes unused -- in particular such a read does not fix\n"
            "a fresh SlabAllocator's slab size, so it can be used to choose that size.\n"
            "\n"
            "If 'allocator' is given, the chunk's buffer comes from it. Note a SlabAllocator\n"
            "serves a single slab size, so all files sharing one allocator must have identical\n"
            "parameters. Without one, the buffer is UNPINNED host memory, so a copy of the\n"
            "arrays to the GPU is staged by the CUDA runtime; the simplest way to get pinned\n"
            "memory (and DMA copies) is a dummy-mode allocator, SlabAllocator('af_rhost'),\n"
            "which hands out fresh page-locked memory per file and never blocks.")

        // A docstring even though the meaning is obvious: sphinx autoclass uses ':members:'
        // without ':undoc-members:', so an undocumented property does not appear in the docs.
        .def_readonly("filename", &AssembledChunk::filename,
            "The file this chunk was read from, as passed to from_msgpack().")
        .def_readonly("metadata_only", &AssembledChunk::metadata_only,
            "True if this chunk was read with from_msgpack(metadata_only=True), so it has the\n"
            "scalar metadata but none of the arrays.")

        .def_readonly("version", &AssembledChunk::version, "msgpack format version (always 2).")
        .def_readonly("compression", &AssembledChunk::compression,
            "Compression flag from the file header (always 0; compressed files are rejected).")
        .def_readonly("beam_id", &AssembledChunk::beam_id)
        .def_readonly("binning", &AssembledChunk::binning,
            "Downsampling level in the telescoping ring buffer: 1, 2, 4, ...")
        .def_readonly("nupfreq", &AssembledChunk::nupfreq,
            "Upchannelization factor: fine frequency channels per coarse channel.")
        .def_readonly("nt_per_packet", &AssembledChunk::nt_per_packet,
            "Time samples sharing one (scale, offset) pair.")
        .def_readonly("fpga_counts_per_sample", &AssembledChunk::fpga_counts_per_sample)
        .def_readonly("nt_coarse", &AssembledChunk::nt_coarse)
        .def_readonly("nscales", &AssembledChunk::nscales)
        .def_readonly("ndata", &AssembledChunk::ndata)
        .def_readonly("nrfifreq", &AssembledChunk::nrfifreq,
            "Frequency resolution of the RFI chain, which is coarser than nfreq. Zero if the\n"
            "file carries no RFI mask.")
        .def_readonly("fpga_begin", &AssembledChunk::fpga_begin)
        .def_readonly("fpga_end", &AssembledChunk::fpga_end)
        .def_readonly("frame0_nano", &AssembledChunk::frame0_nano,
            "ctime in nanoseconds of FPGA count zero.")
        .def_readonly("has_rfi_mask", &AssembledChunk::has_rfi_mask)
        .def_readonly("nfreq_coarse", &AssembledChunk::nfreq_coarse,
            "Coarse frequency channels. Not stored in the file: derived as nscales/nt_coarse.")
        .def_readonly("nt_per_chunk", &AssembledChunk::nt_per_chunk,
            "Time samples in the chunk. Not stored in the file: derived as\n"
            "nt_coarse*nt_per_packet.")

        .def_property_readonly("nfreq", &AssembledChunk::nfreq,
            "Fine frequency channels, nfreq_coarse*nupfreq. Channel 0 is the HIGHEST radio\n"
            "frequency (800 MHz), decreasing to 400 MHz. This is the opposite of pirate's\n"
            "convention outside pirate_frb.chimefrb (e.g. in AssembledFrame).")
        .def_property_readonly("nt", &AssembledChunk::nt, "Time samples; same as nt_per_chunk.")

        // The four arrays go through _check_arrays_read() (see its comment), so that a
        // metadata-only chunk raises a message that says so.
        .def_property_readonly("data",
            [](const AssembledChunk &self) {
                _check_arrays_read(self, "data");
                return self.data;
            },
            "Raw uint8 data, shape (nfreq, nt). Most callers want decode_intensity() instead.")
        .def_property_readonly("scales",
            [](const AssembledChunk &self) {
                _check_arrays_read(self, "scales");
                return self.scales;
            },
            "float32 array of shape (nfreq_coarse, nt_coarse).")
        .def_property_readonly("offsets",
            [](const AssembledChunk &self) {
                _check_arrays_read(self, "offsets");
                return self.offsets;
            },
            "float32 array of shape (nfreq_coarse, nt_coarse).")
        // Returns None rather than an empty array when the file carried no mask: ksgpu's
        // type_caster has no numpy representation for a null-pointer Array.
        .def_property_readonly("rfi_mask",
            [](const AssembledChunk &self) -> py::object {
                _check_arrays_read(self, "rfi_mask");
                if (!self.has_rfi_mask || (self.rfi_mask.size == 0))
                    return py::none();
                return py::cast(self.rfi_mask);
            },
            "Bit-packed RFI mask, shape (nrfifreq, nt/8) BYTES, LSB-first within each byte:\n"
            "bit i of byte j is time sample 8*j+i. A SET bit means GOOD data.\n"
            "\n"
            "Note the frequency axis is nrfifreq, NOT nfreq -- the RFI chain ran coarser than\n"
            "the data, so applying this to the data means broadcasting over nfreq/nrfifreq\n"
            "fine channels. None if has_rfi_mask is False.")

        .def("decode_intensity",
            [](const AssembledChunk &self, bool apply_rfimask, optional<Array<float>> out, float scale) {
                Array<float> dst = _decode_dst(self, out);
                self.decode_intensity(dst, apply_rfimask, scale);
                return dst;
            },
            py::arg("apply_rfimask"), py::arg("out") = std::nullopt, py::arg("scale") = 1.0f,
            py::call_guard<py::gil_scoped_release>(),
            "Decode to physical units, (scales*scale)*data + (offsets*scale), as a (nfreq, nt)\n"
            "float32 array.\n"
            "\n"
            "'apply_rfimask' has no default on purpose -- on real data it changes ~46% of\n"
            "samples. When True, samples the RFI mask marks bad are zeroed, and the call\n"
            "raises if the file carried no mask. Pass the SAME value to decode_weights():\n"
            "masking the intensity but not the weights leaves a masked sample looking like a\n"
            "real measurement of zero.\n"
            "\n"
            "'scale' is ch_frb_io's decode(prescale): the CHIME L1 server decoded with\n"
            "intensity_prescale = 1e-4, multiplying the scales and offsets by it (each product\n"
            "rounded to float32) before the one fused multiply-add per sample, and this does\n"
            "the same. With the default of 1 the products are exact.\n"
            "\n"
            "If 'out' is given it is written in place and returned; otherwise a new array is\n"
            "allocated. Requires nt_per_packet == 16.")

        .def("decode_weights",
            [](const AssembledChunk &self, bool apply_rfimask, optional<Array<float>> out) {
                Array<float> dst = _decode_dst(self, out);
                self.decode_weights(dst, apply_rfimask);
                return dst;
            },
            py::arg("apply_rfimask"), py::arg("out") = std::nullopt,
            py::call_guard<py::gil_scoped_release>(),
            "Per-sample weights as a (nfreq, nt) float32 array: 0 where the raw data is 0 or\n"
            "255 (the saturation sentinels), else 1.\n"
            "\n"
            "With apply_rfimask=False this reproduces ch_frb_io's assembled_chunk::decode()\n"
            "exactly, which is what a comparison against the old pipeline needs. See\n"
            "decode_intensity() for the apply_rfimask semantics.")

        .def("time_reversed", &AssembledChunk::time_reversed, py::arg("fpga_begin"),
            py::call_guard<py::gil_scoped_release>(),
            "A new chunk: this one with time reversed, starting at 'fpga_begin'. A way to play\n"
            "data backwards through code that only goes forwards (ChimeOfflineDedisperser's\n"
            "prelude).\n"
            "\n"
            "data and the bit-packed rfi_mask are reversed along time, and so are scales and\n"
            "offsets along theirs (a packet's samples share one scale and offset), so decoding\n"
            "the new chunk gives this one's decoding reversed in time, bit for bit. fpga_begin\n"
            "is the argument, which must be a multiple of fpga_counts_per_sample, and\n"
            "fpga_end - fpga_begin is unchanged. is_time_reversed is flipped, so that reversing\n"
            "twice, with the original fpga_begin, gives back the original. Everything else is\n"
            "copied, including filename, so that an error message names the real file.\n"
            "\n"
            "The new chunk has its own buffer, in unpinned host memory. Raises for a chunk read\n"
            "with metadata_only=True.")
        .def_readonly("is_time_reversed", &AssembledChunk::is_time_reversed,
            "True for a chunk made by time_reversed() (from a chunk that was not itself\n"
            "reversed): its arrays run backwards in time relative to the file.")

        // Names the file and whether its arrays were read -- the chunk's other attributes
        // say nothing about either -- and whether it was reversed, which would otherwise
        // look like the file itself.
        .def("__repr__",
            [](const AssembledChunk &self) {
                return "AssembledChunk('" + self.filename + "', metadata_only="
                       + (self.metadata_only ? "True" : "False")
                       + (self.is_time_reversed ? ", time_reversed=True" : "") + ")";
            })
        ;

    // AssembledChunkReader: no class docstring here -- it lives in the injector,
    // pirate_frb/chimefrb/AssembledChunkReader.py (option 2 in notes/docstrings.md), next
    // to the __iter__ and context-manager methods that are how python callers use this.
    // shared_ptr holder: it is a stoppable class (notes/stoppable_class.md).
    py::class_<AssembledChunkReader, std::shared_ptr<AssembledChunkReader>>(m, "AssembledChunkReader")
        .def(py::init<const std::vector<std::string> &, long, const std::shared_ptr<SlabAllocator> &>(),
            py::arg("filename_list"), py::arg("nthreads") = 4,
            py::arg("allocator") = std::shared_ptr<SlabAllocator>(),
            py::call_guard<py::gil_scoped_release>())

        .def_readonly("filenames", &AssembledChunkReader::filenames)
        .def_readonly("nfiles", &AssembledChunkReader::nfiles)
        .def_readonly("nthreads", &AssembledChunkReader::nthreads)
        .def_readonly("allocator", &AssembledChunkReader::allocator)

        // is_stopped is lock-protected, so it goes through the lock-taking getter rather
        // than def_readonly (notes/stoppable_class.md, "pybind11 bindings").
        .def_property_readonly("is_stopped", &AssembledChunkReader::get_is_stopped)

        // Releases the GIL: this blocks on the worker threads for as long as a file read
        // takes, and must not stall the caller's other python threads meanwhile.
        .def("get_chunk", &AssembledChunkReader::get_chunk,
            py::call_guard<py::gil_scoped_release>(),
            "The next file in ``filenames``, as an :class:`AssembledChunk`. Blocks until it\n"
            "has been read. Returns None at the end of the list, and after a clean stop().\n"
            "\n"
            "Raises whatever from_msgpack() raised on that file, if it failed -- so the files\n"
            "before it are still delivered first, exactly as a serial loop would. The reader\n"
            "is stopped once that happens, and every later call raises the same error.")

        // A no-argument lambda, as everywhere else in the codebase: python has no way to
        // make a std::exception_ptr, so the only stop it can ask for is a clean one.
        .def("stop", [](const AssembledChunkReader &self) { self.stop(); },
            py::call_guard<py::gil_scoped_release>(),
            "Stop the reader, cleanly: get_chunk() returns None from now on, even if chunks\n"
            "have already been read, and the worker threads exit. Also stops 'allocator', if\n"
            "one was given. Idempotent, and safe to call from any thread.")
        ;

    // GpuWiDownsamplingKernel: Python injections in cpp_transforms.py:
    //   - launch, launch_masked: convert stream=None to current cupy stream
    //   - launch_masked: also converts out_w=None to an empty array
    py::class_<GpuWiDownsamplingKernel>(m, "GpuWiDownsamplingKernel",
        "Reduces an (intensity, weights) pair by a factor Df in frequency and Dt in time,\n"
        "using the normalization of the old CHIME FRB search::\n"
        "\n"
        "    out_w = sum of the cell's weights          (SUM, not mean)\n"
        "    out_i = (sum of w*i) / out_w,  or 0 where out_w <= 0\n"
        "\n"
        "At (Df, Dt) = (1, 1), out_i is the input intensity exactly (where out_w > 0), not\n"
        "(w*i)/w, which can differ in the last bit.\n"
        "\n"
        "The 'sum, not mean' is worth flagging: rf_kernels::wi_downsampler (which this\n"
        "ports) sums, while the python helper rf_pipelines.utils.wi_downsample() takes the\n"
        "mean, so the two differ by a factor (Df*Dt).\n"
        "\n"
        "One thing the old kernel does not have: 'transpose' writes the output with\n"
        "frequency as the fastest-varying axis. The clippers want the downsampled data in\n"
        "both layouts, so a caller may run this twice on the same source arrays.\n"
        "\n"
        "The weights are a float32 array in :meth:`launch`, and a bit-packed RFI mask in\n"
        ":meth:`launch_masked`, where a good sample has weight 1 and a masked sample has\n"
        "weight 0. The results are the same, bit for bit.\n"
        "\n"
        "Constructor::\n"
        "\n"
        "    GpuWiDownsamplingKernel(Df, Dt, transpose, warps_per_block=32)\n"
        "\n"
        "(Df, Dt) and the array shapes are runtime, so there is no table of supported\n"
        "configurations; see :meth:`launch` for the divisibility rules.")

        .def(py::init<long, long, bool, long>(),
            py::arg("Df"), py::arg("Dt"), py::arg("transpose"), py::arg("warps_per_block") = 32,
            "Create a GpuWiDownsamplingKernel.\n"
            "\n"
            "Args:\n"
            "    Df: frequency downsampling factor\n"
            "    Dt: time downsampling factor\n"
            "    transpose: if True, output axes are (beam, time, freq)\n"
            "    warps_per_block: performance knob, 4/8/16/32. Must not change the result.\n"
            "        The default is what measures fastest on an L40S; see time_selected().\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on Df < 1, Dt < 1, an unsupported warps_per_block, or\n"
            "        (Df, Dt, transpose) = (1, 1, False), which is the identity.")

        .def_readonly("Df", &GpuWiDownsamplingKernel::Df, "Frequency downsampling factor")
        .def_readonly("Dt", &GpuWiDownsamplingKernel::Dt, "Time downsampling factor")
        .def_readonly("transpose", &GpuWiDownsamplingKernel::transpose,
            "If True, output axes are (beam, time, freq)")
        .def_readonly("warps_per_block", &GpuWiDownsamplingKernel::warps_per_block,
            "Warps sharing one 32-by-32 output tile (4, 8, 16 or 32)")

        .def_static("time_selected", &GpuWiDownsamplingKernel::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks, for the (Df, Dt, transpose) configurations used by the\n"
            "old search's production RFI chain (called via 'python -m pirate_frb time --cfrb')")

        .def("launch",
            [](const GpuWiDownsamplingKernel &self, Array<float> &out_i, Array<float> &out_w,
               const Array<float> &in_i, const Array<float> &in_w, uintptr_t stream_ptr) {
                cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                self.launch(out_i, out_w, in_i, in_w, stream);
            },
            py::arg("out_i"), py::arg("out_w"), py::arg("in_i"), py::arg("in_w"),
            py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>(),   // async launch; body is pure C++
            "GPU kernel launch (async, does not sync stream).\n"
            "\n"
            "All four arrays are cupy float32 arrays, fully contiguous, on GPU, and the\n"
            "outputs must not alias the inputs. With (F_ds, T_ds) = (F/Df, T/Dt):\n"
            "\n"
            "Args:\n"
            "    out_i: shape (B, F_ds, T_ds), or (B, T_ds, F_ds) if transpose.\n"
            "        Downsampled intensity. Fully overwritten.\n"
            "    out_w: same shape as out_i. Downsampled weights. Fully overwritten.\n"
            "    in_i: shape (B, F, T). Intensity. Read only.\n"
            "    in_w: shape (B, F, T). Weights, which must be >= 0. Read only.\n"
            "    stream_ptr: CUDA stream pointer (integer, e.g. from cupy stream.ptr)\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: unless F is divisible by 32*Df and T by 32*Dt (the 32 is the\n"
            "        output tile size, and the kernel has no edge predication).")

        .def("launch_masked",
            [](const GpuWiDownsamplingKernel &self, Array<float> &out_i, Array<float> &out_w,
               const Array<float> &in_i, const Array<uint> &rfi_mask, uintptr_t stream_ptr) {
                cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                self.launch_masked(out_i, out_w, in_i, rfi_mask, stream);
            },
            py::arg("out_i"), py::arg("out_w"), py::arg("in_i"), py::arg("rfi_mask"),
            py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>(),   // async launch; body is pure C++
            "launch(), with a bit-packed RFI mask in place of the weights (async, does not\n"
            "sync stream). Not implemented for transpose=True.\n"
            "\n"
            "Args:\n"
            "    out_i: as in launch().\n"
            "    out_w: shape (B, F_ds, T_ds), float32. The number of good samples in each\n"
            "        cell. Can be an empty array, if not wanted.\n"
            "    in_i: as in launch(), but can be anything, including NaN, where masked.\n"
            "    rfi_mask: shape (B, nfreq_rfi, T/32), uint32, fully contiguous, where nfreq_rfi\n"
            "        divides F. Read only.\n"
            "    stream_ptr: CUDA stream pointer (integer, e.g. from cupy stream.ptr)")
        ;

    // GpuWrmsKernel: Python injections in cpp_transforms.py:
    //   - launch, launch_masked: convert stream=None to current cupy stream, allocate scratch=None
    py::class_<GpuWrmsKernel>(m, "GpuWrmsKernel",
        "The weighted mean and variance of each row of an (R, L) array, refined by\n"
        "iterated sigma clipping. A port of rf_kernels::weighted_mean_rms, and the\n"
        "statistic both chimefrb clippers are built on.\n"
        "\n"
        "Does NOT apply any threshold to the weights -- that is a separate kernel. Its\n"
        "only outputs are, per row, a mean and a variance.\n"
        "\n"
        "The three clipper axes all arrive here as row reductions of a contiguous 2-D\n"
        "array, so this class knows nothing about frequencies, times or axes: the caller\n"
        "views GpuWiDownsamplingKernel's output as (R, L), and the whole-plane case is the same\n"
        "thing with one long row.\n"
        "\n"
        "The weights are a float32 array in :meth:`launch`, and a bit-packed RFI mask in\n"
        ":meth:`launch_masked`, where a good sample has weight 1 and a masked sample has\n"
        "weight 0. The results are the same, bit for bit.\n"
        "\n"
        "Constructor (``L`` is the number of samples per row)::\n"
        "\n"
        "    GpuWrmsKernel(L, niter, iter_sigma, two_pass, threads_per_block=128)\n"
        "\n"
        "Two things are easy to misread: 'niter' counts TOTAL passes, so niter=1 means no\n"
        "refinement at all; and var == 0 is the 'no usable statistic' signal, which a row\n"
        "gets when it has no weight or when its variance falls below the algorithm's\n"
        "float32 epsilon cutoffs. Once a row's variance is zero, every later refinement\n"
        "leaves it zero. The class comment in WrmsKernel.hpp states the full algorithm.")

        .def(py::init<long, long, double, bool, long>(),
            py::arg("L"), py::arg("niter"), py::arg("iter_sigma"), py::arg("two_pass"),
            py::arg("threads_per_block") = 128,
            "Create a GpuWrmsKernel.\n"
            "\n"
            "Args:\n"
            "    L: samples per row. A constructor argument because it decides which of\n"
            "        two kernels runs: a row that fits in shared memory is refined\n"
            "        on-chip, a longer one is re-read from global once per refinement.\n"
            "    niter: TOTAL passes. 1 means no refinement.\n"
            "    iter_sigma: the threshold used BY THE REFINEMENTS, in units of the\n"
            "        current rms. Not the intensity_clipper's final-clip sigma, which is\n"
            "        a different number applied by a different kernel. Ignored at niter=1.\n"
            "    two_pass: use the stabler two-pass first pass.\n"
            "    threads_per_block: performance knob, 128/256/512/1024. Must not change\n"
            "        the result. The default is the smallest value, unlike\n"
            "        GpuWiDownsamplingKernel: see time_selected().\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on L < 1, niter < 1, iter_sigma < 0, or an unsupported\n"
            "        threads_per_block.")

        .def_readonly("L", &GpuWrmsKernel::L, "Samples per row")
        .def_readonly("niter", &GpuWrmsKernel::niter, "TOTAL passes; 1 means no refinement")
        .def_readonly("iter_sigma", &GpuWrmsKernel::iter_sigma,
            "Refinement clipping threshold, in units of the current rms")
        .def_readonly("two_pass", &GpuWrmsKernel::two_pass, "Use the stabler two-pass first pass")
        .def_readonly("threads_per_block", &GpuWrmsKernel::threads_per_block, "128, 256, 512 or 1024")

        .def_property_readonly("is_shared_memory_path", &GpuWrmsKernel::is_shared_memory_path,
            "True if this L uses the shared-memory kernel (the row is staged on-chip and\n"
            "the input is read exactly once), False if it uses the global-memory kernel\n"
            "(the row is re-read once per refinement). A test or a timing run wants to say\n"
            "which path it measured.")

        .def_static("max_shared_L", &GpuWrmsKernel::max_shared_L,
            "The largest L that uses the shared-memory kernel. One source of truth for\n"
            "the threshold, so that a test drawing L either side of it cannot drift from\n"
            "the kernel's own idea of where it is. The same for launch() and launch_masked().")

        .def("scratch_nelts", &GpuWrmsKernel::scratch_nelts, py::arg("R"),
            "Number of float32 scratch elements launch() and launch_masked() need for R\n"
            "rows. Zero on the shared-memory path.")

        .def_static("time_selected", &GpuWrmsKernel::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks, for the configurations the old search's production\n"
            "RFI chain uses (called via 'python -m pirate_frb time --cfrb')")

        .def("launch",
            [](const GpuWrmsKernel &self, Array<float> &mean, Array<float> &var,
               const Array<float> &in_i, const Array<float> &in_w,
               Array<float> &scratch, uintptr_t stream_ptr) {
                cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                self.launch(mean, var, in_i, in_w, scratch, stream);
            },
            py::arg("mean"), py::arg("var"), py::arg("in_i"), py::arg("in_w"),
            py::arg("scratch"), py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>(),   // async launch; body is pure C++
            "GPU kernel launch (async, does not sync stream).\n"
            "\n"
            "All arrays are cupy float32 arrays, fully contiguous, on GPU, and the outputs\n"
            "must not alias the inputs.\n"
            "\n"
            "Args:\n"
            "    mean: shape (R,). Weighted mean of each row. Fully overwritten.\n"
            "    var: shape (R,). Weighted variance, or 0 for a row with no usable\n"
            "        statistic. Fully overwritten, and never negative.\n"
            "    in_i: shape (R, L). Intensity. Read only.\n"
            "    in_w: shape (R, L). Weights, which must be >= 0. Read only.\n"
            "    scratch: shape (scratch_nelts(R),), or empty when that is zero.\n"
            "    stream_ptr: CUDA stream pointer (integer, e.g. from cupy stream.ptr)")

        .def("launch_masked",
            [](const GpuWrmsKernel &self, Array<float> &mean, Array<float> &var,
               const Array<float> &in_i, const Array<uint> &rfi_mask,
               Array<float> &scratch, uintptr_t stream_ptr) {
                cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                self.launch_masked(mean, var, in_i, rfi_mask, scratch, stream);
            },
            py::arg("mean"), py::arg("var"), py::arg("in_i"), py::arg("rfi_mask"),
            py::arg("scratch"), py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>(),   // async launch; body is pure C++
            "launch(), with a bit-packed RFI mask in place of the weights (async, does not\n"
            "sync stream). L must be a multiple of 32.\n"
            "\n"
            "Args:\n"
            "    mean, var, scratch: as in launch().\n"
            "    in_i: as in launch(), but can be anything, including NaN, where masked.\n"
            "    rfi_mask: shape (R, L/32), uint32, fully contiguous. Read only.\n"
            "    stream_ptr: CUDA stream pointer (integer, e.g. from cupy stream.ptr)")
        ;

    // PipelineArray: python only sees T=void. A copy is as good as the original, since it's a description.
    py::class_<PipelineArray<void>>(m, "PipelineArray",
        "The description of one array in a :class:`PipelineContext`. It holds no memory: the array itself\n"
        "is ``ctx[a]``.\n"
        "\n"
        "A transform gets its PipelineArrays from the methods :meth:`GpuTransform.add_scratch`,\n"
        ":meth:`~GpuTransform.add_pstate`, :meth:`~GpuTransform.create_global` and\n"
        ":meth:`~GpuTransform.attach_global`, and keeps them as attributes.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``kind`` (str) -- ``'scratch'``, ``'pstate'`` or ``'global'``.\n"
        "- ``dtype`` (numpy.dtype), ``shape`` (tuple).\n"
        "- ``array_name`` (str), and ``class_name`` (str) -- the transform that declared the array (for a\n"
        "  global, its creator, if known).\n"
        "- ``offset`` (int) -- in bytes, in the context's memory block for this kind.\n")

        .def_property_readonly("kind", [](const PipelineArray<void> &self) { return kind_to_string(self.kind); })
        .def_readonly("dtype", &PipelineArray<void>::dtype)
        .def_property_readonly("shape", [](const PipelineArray<void> &self) { return py::tuple(py::cast(self.shape)); })
        .def_readonly("array_name", &PipelineArray<void>::array_name)
        .def_readonly("class_name", &PipelineArray<void>::class_name)
        .def_readonly("offset", &PipelineArray<void>::offset)
        ;

    // PipelineContext: Python injections in cpp_transforms.py:
    //   - poison_for_test: converts stream=None to the current cupy stream
    //
    // The python name of operator[] is __getitem__. The constructor keeps the GIL, since it calls the
    // declare_arrays() of python transforms.
    py::class_<PipelineContext>(m, "PipelineContext",
        "Owns the GPU arrays of a chain of transforms, except the intensity and the RFI mask (which are\n"
        "arguments of :meth:`GpuTransform.launch`). There are three kinds:\n"
        "\n"
        "- **scratch**: workspace. Private to the transform that declares it. Contains garbage at the start of\n"
        "  a launch, since the transforms of a chain share the memory.\n"
        "- **pstate** (\"persistent state\"): private to the transform that declares it. Zero before the first\n"
        "  launch, and kept from one launch to the next.\n"
        "- **global**: an array with a name, which one transform creates, and later transforms (and the code\n"
        "  that launches the chain) can read. Undefined at the start of a launch. Its creator writes all of it\n"
        "  in every launch, and nobody else modifies it.\n"
        "\n"
        "A global can also be read by a transform that comes *before* its creator, if it asks for the values of\n"
        "the previous launch: ``attach_global(..., previous_launch=True)``. This is for feedback from a late step\n"
        "of the chain to an early step of the next block. Such a global is in the memory of the pstate arrays, so\n"
        "it is zero in the first launch, and keeps its values until its creator runs.\n"
        "\n"
        "Each transform declares its arrays in ``declare_arrays()`` (see :class:`GpuPythonTransform`).\n"
        "\n"
        "Usage::\n"
        "\n"
        "    chain = Pipeline(...)               # or any other GpuTransform\n"
        "    ctx = PipelineContext(chain)        # calls declare_arrays() of all transforms, in order\n"
        "    ctx.allocate()\n"
        "\n"
        "    for (...):                          # blocks of data, in time order\n"
        "        ctx.beam_ids = [...]\n"
        "        ctx.t0 = ...                    # and is_prelude, iblock\n"
        "        chain.launch(intensity, rfi_mask, ctx)\n"
        "        a = ctx.get_global('name')      # valid on the launch stream, until the next launch\n"
        "\n"
        "A transform can only be used in one context, and a context for one stream of blocks: to start again\n"
        "from \"no history\", make a new chain and a new context. One thread at a time may use the context. If\n"
        "a launch raises an exception, then the context can't be used again.\n"
        "\n"
        "``ctx[a]`` is the array that the :class:`PipelineArray` ``a`` describes: a cupy array which is a view of\n"
        "the context's memory.\n"
        "\n"
        "Attributes that are set before each launch, to tell the transforms about the block:\n"
        "\n"
        "- ``t0`` (int) -- absolute index (counted from FPGA count 0) of the time sample ``intensity[:,:,0]``;\n"
        "  -1 (the default) means unknown.\n"
        "- ``beam_ids`` (list of int) -- one per beam; empty (the default) means unknown. Assign a new list:\n"
        "  ``ctx.beam_ids.append(...)`` has no effect, since python gets a copy.\n"
        "- ``is_prelude`` (bool, default False) -- whether the block is part of a prelude: data that a stream\n"
        "  starts with only to let slow transforms settle, before the data that are searched. In a prelude\n"
        "  block, a transform that works on the chain's result (such as the SNR-map weights) does nothing, and\n"
        "  does not write its globals.\n"
        "- ``iblock`` (int) -- blocks since the first one that is not prelude: 0, 1, 2, ...; -1 (the default) in\n"
        "  the prelude, or if unknown.\n"
        "\n"
        "For ``declare_arrays()`` of a container, i.e. a transform that runs others (:class:`GpuContainerBase`):\n"
        "\n"
        "- ``scratch_pos`` (int) -- where the next scratch array starts, in bytes. The elements of a container\n"
        "  run one after another, so they can use the same memory: the container saves the value before the\n"
        "  first element is declared, and sets it again before each of the others.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``cuda_device_id`` (int) -- the chain's.\n"
        "- ``is_allocated`` (bool).\n"
        "- ``scratch_nbytes``, ``pstate_nbytes``, ``global_nbytes`` (int) -- sizes of the memory blocks. They can\n"
        "  be used before :meth:`allocate`.\n")

        .def(py::init<GpuTransform &>(), py::arg("chain"),
            "Calls ``declare_arrays()`` of the chain (a :class:`GpuTransform`). Does not allocate GPU memory.")

        .def("allocate", &PipelineContext::allocate, py::call_guard<py::gil_scoped_release>(),
            "Allocates the GPU memory, and zeroes the pstate arrays. To be called once, with ``cuda_device_id`` as\n"
            "the current device. Synchronizes, so the first launch can be on any stream.")

        .def("__getitem__", [](const PipelineContext &self, const PipelineArray<void> &a) { return self[a]; }, py::arg("a"))
        .def("get_global", &PipelineContext::get_global<void>, py::arg("name"),
            "The global with this name, as a cupy array. Raises an exception if there is none.\n"
            "\n"
            "A global that is created inside an :class:`RfiMaskPipeline` is not visible, unless its creator exports\n"
            "it (:meth:`GpuTransform.create_global`).")
        .def("has_global", &PipelineContext::has_global, py::arg("name"),
            "Whether there is a global with this name. Can be used before :meth:`allocate`.")

        .def("push_globals", &PipelineContext::push_globals,
            "For ``declare_arrays()`` of a container: until :meth:`pop_globals`, transforms have globals of their\n"
            "own. They can't see those that were created before, and what they create can't be seen afterwards\n"
            "(unless it is exported).")
        .def("pop_globals", &PipelineContext::pop_globals, "See :meth:`push_globals`.")

        .def("poison_for_test", [](PipelineContext &self, uintptr_t stream_ptr) {
                self.poison_for_test(reinterpret_cast<cudaStream_t>(stream_ptr));
            },
            py::arg("stream_ptr"), py::call_guard<py::gil_scoped_release>())

        .def_readwrite("t0", &PipelineContext::t0)
        .def_readwrite("beam_ids", &PipelineContext::beam_ids)
        .def_readwrite("is_prelude", &PipelineContext::is_prelude)
        .def_readwrite("iblock", &PipelineContext::iblock)
        .def_readwrite("scratch_pos", &PipelineContext::scratch_pos)
        .def_readonly("cuda_device_id", &PipelineContext::cuda_device_id)
        .def_property_readonly("is_allocated", &PipelineContext::is_allocated)
        .def_property_readonly("scratch_nbytes", &PipelineContext::scratch_nbytes)
        .def_property_readonly("pstate_nbytes", &PipelineContext::pstate_nbytes)
        .def_property_readonly("global_nbytes", &PipelineContext::global_nbytes)
        ;

    // GpuTransform: the base class of every transform. Python injections in
    // pirate_frb/chimefrb/cpp_transforms.py, which also carries the class docstring
    // (option 2 in notes/docstrings.md): launch() with stream=None, the
    // check_yaml_keys() classmethod, and __repr__. The python-only side is GpuPythonTransform
    // (see the trampoline above).
    //
    // The py::arg names of the constructor must stay in step with the C++ argument list:
    // GpuPythonTransform.__init__() passes most of them by keyword, so a stale name on a reordered slot
    // would bind a value to the wrong argument.
    py::class_<GpuTransform, PyGpuTransform>(m, "GpuTransform")
        .def(py::init<const std::string &, long, long, long, long, long>(),
            py::arg("class_name"), py::arg("nbeams"), py::arg("nfreq"), py::arg("nfreq_rfi"),
            py::arg("nt_unpadded"), py::arg("nt_postpadding"),
            "The C++ constructor, called by GpuPythonTransform.__init__() with the python class's\n"
            "name. Not for direct use: a bare GpuTransform has no computation to launch.")

        .def_readonly("nbeams", &GpuTransform::nbeams)
        .def_readonly("nfreq", &GpuTransform::nfreq)
        .def_readonly("nfreq_rfi", &GpuTransform::nfreq_rfi)
        .def_readonly("nt_unpadded", &GpuTransform::nt_unpadded)
        .def_readonly("nt_postpadding", &GpuTransform::nt_postpadding)
        .def_readonly("nt_padded", &GpuTransform::nt_padded)
        .def_readonly("cuda_device_id", &GpuTransform::cuda_device_id)

        .def("launch",
            [](const GpuTransform &self, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
               uintptr_t stream_ptr) {
                self.launch(intensity, rfi_mask, ctx, reinterpret_cast<cudaStream_t>(stream_ptr));
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("ctx"), py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>(),   // async launch; a python subclass re-acquires
            "The raw form of launch(), where stream_ptr is an integer. Python callers use the injected\n"
            "launch(intensity, rfi_mask, ctx, stream=None), which wraps this.")

        // Not called through these bindings for a chain's outermost transform (the PipelineContext constructor
        // is C++), but for the elements of the containers, which are python.
        .def("declare_arrays", &GpuTransform::declare_arrays, py::arg("ctx"),
            "Declares the arrays that the transform needs in ``ctx``, a :class:`PipelineContext`. Called once, by\n"
            "the PipelineContext constructor. By default, a transform declares nothing.")

        .def("add_scratch",
            [](GpuTransform &self, PipelineContext &ctx, const std::string &name, const std::vector<long> &shape, Dtype dtype) {
                return self.add_scratch(ctx, name, dtype, shape);
            },
            py::arg("ctx"), py::arg("name"), py::arg("shape"), py::arg("dtype"),
            "Declares a scratch array (see :class:`PipelineContext`), and returns a :class:`PipelineArray`. To be\n"
            "called from ``declare_arrays()``, like the next three methods.\n"
            "\n"
            "The shape includes the beam axis, and dimensions can be zero. Within one transform, and one kind of\n"
            "array, names must be unique.")
        .def("add_pstate",
            [](GpuTransform &self, PipelineContext &ctx, const std::string &name, const std::vector<long> &shape, Dtype dtype) {
                return self.add_pstate(ctx, name, dtype, shape);
            },
            py::arg("ctx"), py::arg("name"), py::arg("shape"), py::arg("dtype"),
            "Declares a pstate array. See :meth:`add_scratch`.")
        .def("create_global",
            [](GpuTransform &self, PipelineContext &ctx, const std::string &name, const std::vector<long> &shape, Dtype dtype,
               bool do_export) {
                return self.create_global(ctx, name, dtype, shape, do_export);
            },
            py::arg("ctx"), py::arg("name"), py::arg("shape"), py::arg("dtype"), py::kw_only(), py::arg("export") = false,
            "Declares a global that this transform writes. See :meth:`add_scratch`.\n"
            "\n"
            "With ``export=True``, a transform inside an :class:`RfiMaskPipeline` creates the global in the outermost\n"
            "pipeline. So the code that launches the chain can read it, and so can later transforms of the\n"
            "outermost pipeline, but not those inside the RfiMaskPipeline.")
        .def("attach_global",
            [](GpuTransform &self, PipelineContext &ctx, const std::string &name, const optional<std::vector<long>> &shape, Dtype dtype,
               bool previous_launch) {
                return self.attach_global(ctx, name, dtype, shape, previous_launch);
            },
            py::arg("ctx"), py::arg("name"), py::arg("shape") = py::none(), py::arg("dtype") = py::none(), py::kw_only(),
            py::arg("previous_launch") = false,
            "Declares a global that this transform reads. An earlier transform of the same pipeline must have\n"
            "created it, with the same shape and dtype. If they are omitted, then any shape or dtype is accepted\n"
            "(see the ``shape`` and ``dtype`` of the :class:`PipelineArray` that is returned).\n"
            "\n"
            "With ``previous_launch=True``, the transform gets the values that the global had after the previous\n"
            "launch, and zeros in the first launch. Then the creator must be a *later* transform of the same\n"
            "pipeline, and shape and dtype can't be omitted.")
        ;

    // GpuSplineDetrender: Python injections in cpp_transforms.py (the yaml and
    // legacy-json methods; see the top of this file).
    py::class_<GpuSplineDetrender, GpuTransform>(m, "GpuSplineDetrender",
        "A port of rf_kernels::spline_detrender, the frequency-direction detrender of the\n"
        "old CHIME FRB search's RFI chain.\n"
        "\n"
        "Per (beam, time sample), independently: fit a piecewise-cubic spline in frequency\n"
        "-- ``nbins`` equal bins, C^1 at the bin edges, 2*(nbins+1) coefficients -- to the\n"
        "good channels of the intensity by least squares, and subtract it from every channel.\n"
        "The fit is regularized by ``epsilon * (number of good channels) / nbins`` times the\n"
        "integrated squared slope, so a constant baseline is removed exactly and the penalty\n"
        "weakens as more channels are masked. The RFI mask is read but never modified, and can\n"
        "be coarser in frequency than the intensity. A time sample that is masked in every\n"
        "channel is left untouched.\n"
        "\n"
        "Constructor::\n"
        "\n"
        "    GpuSplineDetrender(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, nbins, epsilon)\n"
        "\n"
        "This reproduces the old code's ESTIMATOR, including its bin geometry to the\n"
        "fraction of a channel, but not its arithmetic: the solve is equilibrated, and a\n"
        "masked channel contributes exactly zero even if its intensity is NaN. There\n"
        "is no mask expansion and no conditioning statistic. Validated against\n"
        ":class:`ReferenceSplineDetrender`, a transcription of the old code's own reference.\n"
        "\n"
        "Stateless: nothing is kept from one block to the next.\n"
        "\n"
        "launch() modifies ``intensity`` only; ``rfi_mask`` is read.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nbins``,\n"
        "  ``epsilon`` -- the constructor arguments; ``nt_padded`` -- the arrays' time length.\n"
        "- ``N_phi`` (int) -- number of spline coefficients, 2*(nbins+1).\n"
        "- ``nfrange``, ``channels_per_range``, ``solve_threads`` -- launch geometry, derived\n"
        "  in the constructor; of interest to timing runs only.\n")

        .def(py::init<long, long, long, long, long, long, double>(),
            py::arg("nbeams"), py::arg("nfreq"), py::arg("nfreq_rfi"), py::arg("nt_unpadded"),
            py::arg("nt_postpadding"), py::arg("nbins"), py::arg("epsilon"),
            "Create a GpuSplineDetrender.\n"
            "\n"
            "Args:\n"
            "    nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding: the geometry launch() will\n"
            "        be given (see GpuTransform). All nt_padded samples are detrended alike.\n"
            "    nbins: equal bins; the spline is C^1 across bin edges.\n"
            "    epsilon: regularization strength (the production chain uses 3e-4).\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on a geometry that GpuTransform refuses, nbins < 1, nfreq < nbins,\n"
            "        or epsilon <= 0.")

        .def_readonly("nbins", &GpuSplineDetrender::nbins)
        .def_readonly("epsilon", &GpuSplineDetrender::epsilon)
        .def_readonly("N_phi", &GpuSplineDetrender::N_phi)
        .def_readonly("nfrange", &GpuSplineDetrender::nfrange)
        .def_readonly("channels_per_range", &GpuSplineDetrender::channels_per_range)
        .def_readonly("solve_threads", &GpuSplineDetrender::solve_threads)

        .def("bin_edges", &GpuSplineDetrender::bin_edges,
            "The bin edges as channel indices, length nbins+1, running from 0 to nfreq.")

        .def_static("time_selected", &GpuSplineDetrender::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks at the two shapes the old search's production RFI chain\n"
            "uses this detrender at (called via 'python -m pirate_frb time --cfrb')")

        ;

    const JointSplineFitSettings dflt;
    py::class_<JointSplineFitSettings>(m, "JointSplineFitSettings",
        "The numbers that control the solver of the joint spline fit. Only tests and studies change them.\n"
        "\n"
        "The solver runs conjugate gradients (CG) for every beam. Its \"relative residual\" is the norm of CG's\n"
        "residual, divided by the norm that it had at the start, which is what the time splines alone leave for the\n"
        "frequency splines to explain. All arguments of the constructor are optional and keyword-only.\n"
        "\n"
        "Attributes (can be changed):\n"
        "\n"
        "- ``max_iterations`` (int, default 0) -- the most iterations per beam and fit. 0 means the default of the function\n"
        "  that makes the fit.\n"
        "- ``tolerance`` (float, default 3e-5) -- a beam has converged if its relative residual is at most this.\n"
        "- ``guard`` (float, default 0.03) -- stops CG before it diverges in float32, which happens if there are few\n"
        "  good samples. It is a limit on the curvature along CG's search direction, relative to the preconditioner's.\n"
        "- ``failed_residual`` (float, default 1e-2) -- a fit that did not converge has failed if its relative residual is\n"
        "  above this. A fit with a NaN or an overflow has always failed.\n"
        "- ``drop_time`` (float, default 1e-6), ``drop_freq`` (float, default 3e-6) -- the cutoffs below which a time or a\n"
        "  frequency spline that the good samples hardly constrain is left out of the fit.\n"
        "- ``nothing_to_solve`` (float, default 1e-4) -- CG is skipped if its residual at the start is at most this\n"
        "  fraction of what it would be without the time splines, since these already explain the data.\n"
        "\n"
        "All of them except ``max_iterations`` must be >= 0 and < 1. This is checked when they are used.\n")
        .def(py::init([](long max_iterations, double tolerance, double guard, double failed_residual, double drop_time,
                         double drop_freq, double nothing_to_solve) {
                JointSplineFitSettings s;
                s.max_iterations = max_iterations;
                s.tolerance = tolerance;
                s.guard = guard;
                s.failed_residual = failed_residual;
                s.drop_time = drop_time;
                s.drop_freq = drop_freq;
                s.nothing_to_solve = nothing_to_solve;
                return s;
            }),
            py::kw_only(), py::arg("max_iterations") = dflt.max_iterations, py::arg("tolerance") = dflt.tolerance,
            py::arg("guard") = dflt.guard, py::arg("failed_residual") = dflt.failed_residual,
            py::arg("drop_time") = dflt.drop_time, py::arg("drop_freq") = dflt.drop_freq,
            py::arg("nothing_to_solve") = dflt.nothing_to_solve)
        .def_readwrite("max_iterations", &JointSplineFitSettings::max_iterations)
        .def_readwrite("tolerance", &JointSplineFitSettings::tolerance)
        .def_readwrite("guard", &JointSplineFitSettings::guard)
        .def_readwrite("failed_residual", &JointSplineFitSettings::failed_residual)
        .def_readwrite("drop_time", &JointSplineFitSettings::drop_time)
        .def_readwrite("drop_freq", &JointSplineFitSettings::drop_freq)
        .def_readwrite("nothing_to_solve", &JointSplineFitSettings::nothing_to_solve)
        .def("__repr__", [](const JointSplineFitSettings &s) {
            stringstream ss;
            ss << "JointSplineFitSettings(max_iterations=" << s.max_iterations << ", tolerance=" << s.tolerance << ", guard=" << s.guard
               << ", failed_residual=" << s.failed_residual << ", drop_time=" << s.drop_time << ", drop_freq=" << s.drop_freq
               << ", nothing_to_solve=" << s.nothing_to_solve << ")";
            return ss.str();
        })
        ;

    // The python function pirate_frb.chimefrb.joint_spline_fit() (JointSplineFit.py) calls this, and has the docstring.
    m.def("joint_spline_fit",
        [](Array<float> &residual, const Array<float> &d, const Array<uint> &rfi_mask, long nt_node, long nfreq_intervals,
           const Array<float> &weights, bool sequential, const JointSplineFitSettings &settings, uintptr_t stream_ptr) {
            JointSplineFitInfo info;
            {
                py::gil_scoped_release nogil;
                info = joint_spline_fit(residual, d, rfi_mask, nt_node, nfreq_intervals, weights, sequential, settings,
                                        reinterpret_cast<cudaStream_t>(stream_ptr));
            }
            py::dict ret;
            ret["iterations"] = info.iterations;
            ret["reason"] = info.reason;
            ret["relative_residual"] = info.relative_residual;
            ret["failed"] = info.failed;
            return ret;
        },
        py::arg("residual"), py::arg("d"), py::arg("rfi_mask"), py::arg("nt_node"), py::arg("nfreq_intervals"),
        py::arg("weights"), py::arg("sequential"), py::arg("settings"), py::arg("stream_ptr"));

    // GpuJointDetrender: Python injections in cpp_transforms.py (the constructor's argument
    // checks and maxiter=None, and the yaml methods; see the top of this file).
    py::class_<GpuJointDetrender, GpuTransform>(m, "GpuJointDetrender",
        "Fits and subtracts smooth splines in time and in frequency JOINTLY, per beam: a weighted\n"
        "least-squares projection, with persistent state carrying a lookback from block to block.\n"
        "\n"
        "Per beam, the fit covers a window of ``nt_node + nt_padded`` samples: the ``nt_node``\n"
        "samples before the block (the \"lookback\", kept in pstate arrays from the previous launch),\n"
        "then the whole block, postpadding included. The splines are cubic and C^1: in time, per\n"
        "channel, with a node every ``nt_node`` samples; in frequency, per time sample, with\n"
        "``nfreq_intervals`` equal intervals over the band. Both families are fitted together to\n"
        "the good samples (weight 1 each), and the intensity is replaced by the data minus the fit\n"
        "on all ``nt_padded`` samples, and 0 at masked samples. Splines that the good samples do not\n"
        "constrain (dead channels, masked stretches) are dropped from the fit.\n"
        ":class:`~pirate_frb.chimefrb.ReferenceJointDetrender` states the operator exactly; this\n"
        "class computes it with CUDA kernels, iteratively and in float32 (with float64 where the\n"
        "precision needs it), to a relative residual of 3e-5.\n"
        "\n"
        "The mask is not modified, unless ``mask_if_unconverged`` is true: a beam whose solve FAILED\n"
        "then has its mask cleared for the whole block. A beam whose solve stops above a relative\n"
        "residual of 3e-5 (after 16 iterations, or earlier if they stop making progress) is flagged.\n"
        "That is often harmless: it has failed only if the final relative residual is above 1e-2, or if\n"
        "the solve broke down numerically (NaN, infinities or huge values in the data). Both are\n"
        "counted, whatever ``mask_if_unconverged`` is (``flag_counts``, ``failed_counts``).\n"
        "\n"
        "**Persistent state.** The pstate arrays hold the lookback: a copy of the transform's INPUT\n"
        "intensity and mask at the last ``nt_node`` samples of the block's UNPADDED part, which are\n"
        "the samples just before the next block. So the launches must be\n"
        "consecutive blocks of one stream (a transform cannot check that: unrelated blocks give a\n"
        "meaningless but harmless lookback). At the start of a stream, pstate is zero, which is a fully masked\n"
        "lookback. If the mask is cleared, so is the lookback.\n"
        "\n"
        "**Geometry.** ``nfreq/nfreq_rfi`` is 16 or 1 (the compiled mask tiles) and ``nfreq`` a\n"
        "multiple of 16; ``1 <= nfreq_intervals <= 7`` and ``nfreq >= 16*nfreq_intervals``;\n"
        "``nt_node`` is 32, 64 or a multiple of 128; ``nt_unpadded`` and ``nt_postpadding`` are\n"
        "multiples of ``nt_node``, ``nt_postpadding >= nt_node`` (the fit has data past the end of\n"
        "the block proper); the window has at most 15 time intervals.\n"
        "\n"
        "**Not reproducible bit for bit:** sums over channels use float atomics, so two runs may\n"
        "differ by float32 rounding. Compare results with tolerances.\n"
        "\n"
        "In some of the files in ``configs/chimefrb/``, this class takes the place of two detrenders of the\n"
        "old CHIME chain, GpuPolynomialDetrender followed by GpuSplineDetrender. The yaml form has the three\n"
        "parameters, all required::\n"
        "\n"
        "    class_name: GpuJointDetrender\n"
        "    nt_node: 512\n"
        "    nfreq_intervals: 6\n"
        "    mask_if_unconverged: false\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- see\n"
        "  :class:`GpuTransform`.\n"
        "- ``nt_node``, ``nfreq_intervals``, ``mask_if_unconverged``, ``maxiter`` -- the constructor\n"
        "  arguments; ``nt_window`` (``nt_node + nt_padded``), ``nint_t`` (its time intervals).\n"
        "- ``flag_counts`` -- cupy int64 array (nbeams,): per beam, the launches whose solve did not\n"
        "  converge, cumulative over the object's life (the caller reads and differences it).\n"
        "- ``iteration_counts`` -- the same shape: the solver's iterations, summed over launches.\n"
        "- ``failed_counts`` -- the launches whose solve failed (see above).\n"
        "- ``slow_counts`` -- the launches that did not reach 3e-5 within ``maxiter`` iterations.\n"
        "- ``pa_saved_look``, ``pa_saved_mask`` (:class:`PipelineArray`) -- the pstate arrays: the lookback's\n"
        "  intensity, shape (nbeams, nfreq, nt_node), and its mask words, shape (nbeams, nfreq_rfi, nt_node//32).\n")

        .def(py::init<long, long, long, long, long, long, long, bool, long>(),
            py::arg("nbeams"), py::arg("nfreq"), py::arg("nfreq_rfi"), py::arg("nt_unpadded"),
            py::arg("nt_postpadding"), py::arg("nt_node"), py::arg("nfreq_intervals"),
            py::arg("mask_if_unconverged"), py::kw_only(), py::arg("maxiter") = GpuJointDetrender::max_iterations,
            "Create a GpuJointDetrender (the C++ constructor; the python one in cpp_transforms.py\n"
            "checks the arguments first, and maps maxiter=None to the default).\n"
            "\n"
            "Args:\n"
            "    nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding: the geometry (see GpuTransform),\n"
            "        with the rules of the class docstring.\n"
            "    nt_node: the time node spacing.\n"
            "    nfreq_intervals: equal frequency intervals.\n"
            "    mask_if_unconverged: clear a failed beam's mask for the block.\n"
            "    maxiter (keyword): FOR TESTS, the most iterations per beam and launch, 1 .. 16.\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on a geometry that the class does not accept.")

        .def_readonly("nt_node", &GpuJointDetrender::nt_node)
        .def_readonly("nfreq_intervals", &GpuJointDetrender::nfreq_intervals)
        .def_readonly("mask_if_unconverged", &GpuJointDetrender::mask_if_unconverged)
        .def_readonly("maxiter", &GpuJointDetrender::maxiter)
        .def_readonly("nt_window", &GpuJointDetrender::nt_window)
        .def_readonly("nint_t", &GpuJointDetrender::nint_t)
        .def_readonly("nrow_stride", &GpuJointDetrender::nrow_stride)
        .def_readonly("flag_counts", &GpuJointDetrender::flag_counts)
        .def_readonly("iteration_counts", &GpuJointDetrender::iteration_counts)
        .def_readonly("failed_counts", &GpuJointDetrender::failed_counts)
        .def_readonly("slow_counts", &GpuJointDetrender::slow_counts)
        .def_property_readonly("pa_saved_look", [](const GpuJointDetrender &self) { return PipelineArray<void> (self.pa_saved_look); })
        .def_property_readonly("pa_saved_mask", [](const GpuJointDetrender &self) { return PipelineArray<void> (self.pa_saved_mask); })

        .def("launch_timed",
            [](const GpuJointDetrender &self, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
               uintptr_t stream_ptr) {
                return self.launch_timed(intensity, rfi_mask, ctx, reinterpret_cast<cudaStream_t>(stream_ptr));
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("ctx"), py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>(),
            "For timing runs: launch() with CUDA events between the stages; synchronizes, and returns\n"
            "the stages' durations in milliseconds (names: stage_names()).")

        .def_static("stage_names", &GpuJointDetrender::stage_names)

        .def_static("time_selected", &GpuJointDetrender::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks at two positions of the joint detrender in CHIME's pipelines\n"
            "(called via 'python -m pirate_frb time --cfrb')")
        ;

    m.def("test_joint_fit_output_forms", &JointSplineFit::test_output_forms, py::call_guard<py::gil_scoped_release>(),
        "Randomized unit test of the kernels behind GpuJointDetrender and the other transforms with a joint spline fit\n"
        "(called via 'python -m pirate_frb test --cfrb')");

    // MaskFillingJointDetrender: Python injections in cpp_transforms.py (the constructor's argument
    // checks, the yaml methods, yaml_context_keys and launch_for_test(); see the top of this file).
    py::class_<MaskFillingJointDetrender, GpuTransform>(m, "MaskFillingJointDetrender",
        "Detrends a block and fills its RFI mask, so that the statistics of the output do not depend\n"
        "on the mask. It takes the place of a :class:`GpuJointDetrender` and a\n"
        ":class:`BonsaiMaskFiller`, before the dedisperser.\n"
        "\n"
        "Noise that is put under the mask after detrending has not gone through the detrender, so the\n"
        "variance of a dedispersed sum depends on how much of it is masked. This class combines the\n"
        "two steps so that it does not. Per beam:\n"
        "\n"
        "1. Fit 1: the joint spline fit of :class:`GpuJointDetrender`, on the same window, with weight\n"
        "   1 at good samples. What follows works on its residual.\n"
        "2. The running estimates of :class:`BonsaiMaskFillingKernel`: per channel and 32-sample\n"
        "   segment, a variance V and a weight W (the unmasked fraction).\n"
        "3. Fit 2: a joint fit with inverse-variance weights, to the good samples plus simulated noise\n"
        "   that makes up for the variance the fit removes. Good samples keep the residual of this fit;\n"
        "   masked samples get noise of variance V.\n"
        "4. Fit 3: the time fit, then the frequency fit, with weights W and without the mask. The\n"
        "   output is W times the residual.\n"
        "\n"
        ":class:`~pirate_frb.chimefrb.ReferenceMaskFillingJointDetrender` states the operation exactly.\n"
        "The output carries only the slowly varying weights W, never the mask.\n"
        "\n"
        "**A limit:** the mask leaves no trace as long as fit 2 keeps every spline that fit 1 removed. At a\n"
        "time sample where a frequency spline is right at the solver's cutoff for dropping splines that the\n"
        "good samples barely constrain, fit 1 can keep it and fit 2 drop it, and the variance at that\n"
        "sample is then off. It takes very few good channels in some part of the band; none was found\n"
        "among 2.56 million samples of real CHIME masks.\n"
        "\n"
        "``launch()`` replaces the intensity (on all ``nt_padded`` samples; only the unpadded part is meant\n"
        "to be used). As for :class:`BonsaiMaskFiller`, the estimator's state (V, D, W per channel) is a pstate\n"
        "array, and the globals ``V`` and ``W``, of shape (nbeams, nfreq, nt_padded//32), have the values after\n"
        "each segment of the block. ``W**2 * V`` is the predicted variance of each channel, before the outer\n"
        "fit's own suppression. The first blocks of a stream give 0 until a channel has an estimate, and W ramps\n"
        "up from 0 over ``reweighting_timescale``.\n"
        "\n"
        "**Failed fits.** Fits 1 and 2 are iterative, and can fail as GpuJointDetrender's can. With\n"
        "``mask_if_unconverged`` true, a beam with a failed fit is treated as if the whole block were\n"
        "masked: its output is made of noise (and is still statistically right), its RFI mask is\n"
        "cleared, and the next block gets no lookback from it. With false, failures are only counted,\n"
        "except that a numerical breakdown (NaN, infinities or huge values in the data) always has\n"
        "this effect. The RFI mask is not modified otherwise.\n"
        "\n"
        "**The context's beam_ids and t0 are required**, with BonsaiMaskFiller's rules: the noise is a function of\n"
        "(seed, beam id, channel, absolute time sample), the same one. The beam ids must be consecutive. The\n"
        "other pstate arrays keep the lookback, as in GpuJointDetrender, and V and W there.\n"
        "\n"
        "**Geometry:** the rules of GpuJointDetrender, and ``nt_unpadded`` a multiple of 128. **Not\n"
        "reproducible bit for bit**, like GpuJointDetrender.\n"
        "\n"
        "The times (``dt_sample``, the three timescales, in seconds) are those of BonsaiMaskFiller.\n"
        "``mask_fill_variance_floor``, in (0, 1], is the smallest variance that fit 2 believes, as a\n"
        "fraction of the median over channels: a channel far below the median would otherwise dominate\n"
        "the fit. Below about 0.003, some fits of heavily masked blocks need more than the solver's 16\n"
        "iterations, and are flagged.\n"
        "\n"
        "In a yaml file, as for BonsaiMaskFiller, ``dt_sample`` and the seed come from the reader. Every key is\n"
        "required::\n"
        "\n"
        "    class_name: MaskFillingJointDetrender\n"
        "    nt_node: 512\n"
        "    nfreq_intervals: 6\n"
        "    variance_timescale: 200.0\n"
        "    reweighting_timescale: 400.0\n"
        "    prelude_timescale: 400.0\n"
        "    mask_fill_variance_floor: 0.02\n"
        "    mask_if_unconverged: true\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- see\n"
        "  :class:`GpuTransform`.\n"
        "- ``pa_state`` (:class:`PipelineArray`) -- the pstate array with the estimator's state.\n"
        "- ``dt_sample``, ``nt_node``, ``nfreq_intervals``, ``variance_timescale``,\n"
        "  ``reweighting_timescale``, ``prelude_timescale``, ``mask_fill_variance_floor``,\n"
        "  ``mask_if_unconverged``, ``seed``, ``maxiter`` -- the constructor arguments.\n"
        "- ``var_weight``, ``w_clamp`` -- the estimator's rates (BonsaiMaskFiller has the formulas);\n"
        "  ``nt_window`` (``nt_node + nt_padded``).\n"
        "- ``flag_counts``, ``iteration_counts``, ``failed_counts`` -- cupy int64 arrays (nbeams, 2), a column\n"
        "  each for fits 1 and 2: the launches flagged, the solver's iterations, the launches that failed\n"
        "  (whatever ``mask_if_unconverged`` is), cumulative over the object's life.\n"
        "- ``floored_counts`` -- cupy int64 array (nbeams,): the channels at the variance floor, summed\n"
        "  over launches.\n")

        .def(py::init<long, long, long, long, long, double, long, long, double, double, double, double, bool, uint64_t, long>(),
            py::arg("nbeams"), py::arg("nfreq"), py::arg("nfreq_rfi"), py::arg("nt_unpadded"),
            py::arg("nt_postpadding"), py::arg("dt_sample"), py::arg("nt_node"), py::arg("nfreq_intervals"),
            py::arg("variance_timescale"), py::arg("reweighting_timescale"), py::arg("prelude_timescale"),
            py::arg("mask_fill_variance_floor"), py::arg("mask_if_unconverged"), py::arg("seed"),
            py::kw_only(), py::arg("maxiter") = JointSplineFit::max_iterations,
            "Create a MaskFillingJointDetrender (the C++ constructor; the python one in\n"
            "cpp_transforms.py checks the arguments first, and maps maxiter=None to the default).\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on arguments that the class does not accept (see the class docstring).")

        .def_readonly("dt_sample", &MaskFillingJointDetrender::dt_sample)
        .def_readonly("nt_node", &MaskFillingJointDetrender::nt_node)
        .def_readonly("nfreq_intervals", &MaskFillingJointDetrender::nfreq_intervals)
        .def_readonly("variance_timescale", &MaskFillingJointDetrender::variance_timescale)
        .def_readonly("reweighting_timescale", &MaskFillingJointDetrender::reweighting_timescale)
        .def_readonly("prelude_timescale", &MaskFillingJointDetrender::prelude_timescale)
        .def_readonly("mask_fill_variance_floor", &MaskFillingJointDetrender::mask_fill_variance_floor)
        .def_readonly("mask_if_unconverged", &MaskFillingJointDetrender::mask_if_unconverged)
        .def_readonly("seed", &MaskFillingJointDetrender::seed)
        .def_readonly("maxiter", &MaskFillingJointDetrender::maxiter)
        .def_readonly("var_weight", &MaskFillingJointDetrender::var_weight)
        .def_readonly("w_clamp", &MaskFillingJointDetrender::w_clamp)
        .def_readonly("nt_window", &MaskFillingJointDetrender::nt_window)
        .def_readonly("flag_counts", &MaskFillingJointDetrender::flag_counts)
        .def_readonly("iteration_counts", &MaskFillingJointDetrender::iteration_counts)
        .def_readonly("failed_counts", &MaskFillingJointDetrender::failed_counts)
        .def_readonly("floored_counts", &MaskFillingJointDetrender::floored_counts)
        .def_property_readonly("pa_state", [](const MaskFillingJointDetrender &self) { return PipelineArray<void> (self.pa_state); })

        .def("launch_for_test",
            [](const MaskFillingJointDetrender &self, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
               uintptr_t stream_ptr, const Array<int> &force_fail) {
                cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                MaskFillingJointDetrender::Intermediates x;
                {
                    py::gil_scoped_release release;
                    x = self.launch_for_test(intensity, rfi_mask, ctx, stream, force_fail);
                }
                py::dict ret;
                ret["r"] = x.r;  ret["V"] = x.V;  ret["W"] = x.W;  ret["w2"] = x.w2;  ret["vbar"] = x.vbar;  ret["z"] = x.z;
                return ret;
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("ctx"), py::arg("stream_ptr"), py::arg("force_fail"))

        .def("launch_timed",
            [](const MaskFillingJointDetrender &self, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
               uintptr_t stream_ptr) {
                return self.launch_timed(intensity, rfi_mask, ctx, reinterpret_cast<cudaStream_t>(stream_ptr));
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("ctx"), py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>(),
            "For timing runs: launch() with CUDA events between the stages; synchronizes, and returns\n"
            "the stages' durations in milliseconds (names: stage_names()).")

        .def_static("stage_names", &MaskFillingJointDetrender::stage_names)

        .def_static("time_selected", &MaskFillingJointDetrender::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run a timing benchmark at CHIME's geometry, per stage (called via 'python -m pirate_frb\n"
            "time --cfrb')")
        ;

    // CautiousVarianceEstimator: Python injections in cpp_transforms.py (the constructor's argument
    // checks, the yaml methods, yaml_context_keys and launch_for_test(); see the top of this file).
    py::class_<CautiousVarianceEstimator, GpuTransform>(m, "CautiousVarianceEstimator",
        "Estimates the noise variance V of every channel, every 32 samples, for a later transform that\n"
        "detrends the data. ``launch()`` creates the global ``V``. It doesn't change the intensity or the\n"
        "RFI mask. It is usually an element of a pipeline file, and constructed by\n"
        ":class:`ChimePipelineConfig`.\n"
        "\n"
        "Per beam:\n"
        "\n"
        "1. The joint spline fit of :class:`GpuJointDetrender`, on the same window (the last block's\n"
        "   last ``nt_node`` samples, then the padded block). It removes the baseline.\n"
        "2. The mean square of the residual over the good samples, for every channel and 32 samples of\n"
        "   the unpadded block, times ``variance_correction``.\n"
        "3. Bonsai's running mean of these, V (:class:`BonsaiMaskFillingKernel` has the formulas). A\n"
        "   channel keeps its V while it is masked. V = 0 means that there is no estimate yet.\n"
        "\n"
        ":class:`~pirate_frb.chimefrb.ReferenceCautiousVarianceEstimator` states the operation exactly.\n"
        "(:class:`ChimeVarianceEstimator` is something else: it is about the variance of the\n"
        "dedisperser's output.)\n"
        "\n"
        "**The global** ``V`` has shape (nbeams, nfreq, nt_padded//32), float32. Element [b,f,s] is the value\n"
        "after samples 32*s to 32*s+31 of the block, and the last value of the unpadded part is repeated\n"
        "in the postpadding. :class:`BonsaiMaskFiller`, :class:`MaskFillingJointDetrender` and\n"
        ":class:`AspirationalVarianceEstimator` create a global with the same name, so a chain can have only\n"
        "one of the four.\n"
        "\n"
        "**variance_correction.** The fit removes a little noise together with the baseline, so the mean\n"
        "square of the residual is smaller than the variance of the noise. This factor makes up for it. It\n"
        "depends on the fit: for ``nt_node`` 512 and 6 frequency intervals, 1.0044 is right on average for\n"
        "CHIME data. It also depends a little on the mask, and on how much the noise differs between\n"
        "channels: in single beams it was between 1.0038 and 1.0058.\n"
        "\n"
        "**Failed fits.** If the fit fails as GpuJointDetrender's can (no convergence, or NaN or infinity\n"
        "in the good data), then the whole block counts as masked: V keeps its last value, and the next\n"
        "block gets no lookback. The RFI mask is not changed, so a later transform must have its own way to\n"
        "detect bad data.\n"
        "\n"
        "**Geometry:** the rules of GpuJointDetrender. **Not reproducible bit for bit**, like\n"
        "GpuJointDetrender.\n"
        "\n"
        "The times (``dt_sample``, ``variance_timescale``, ``prelude_timescale``, in seconds) are those of\n"
        ":class:`BonsaiMaskFiller`. In particular, V averages over a time that is much shorter than\n"
        "``variance_timescale``: 3.4 seconds for 200.\n"
        "\n"
        "In a yaml file, ``dt_sample`` comes from the reader. Every key is required::\n"
        "\n"
        "    class_name: CautiousVarianceEstimator\n"
        "    nt_node: 512\n"
        "    nfreq_intervals: 6\n"
        "    variance_timescale: 200.0\n"
        "    variance_correction: 1.0044\n"
        "    prelude_timescale: 60.0\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- see\n"
        "  :class:`GpuTransform`.\n"
        "- ``dt_sample``, ``nt_node``, ``nfreq_intervals``, ``variance_timescale``,\n"
        "  ``variance_correction``, ``prelude_timescale``, ``maxiter`` -- the constructor arguments.\n"
        "- ``var_weight`` -- the running mean's rate per 32 samples (BonsaiMaskFiller has the formula);\n"
        "  ``nt_window`` (``nt_node + nt_padded``).\n"
        "- ``pa_state`` (:class:`PipelineArray`) -- the pstate array (nbeams, 2, nfreq) with the running\n"
        "  mean's state: V at the end of the block, and its denominator D.\n"
        "- ``flag_counts``, ``iteration_counts``, ``failed_counts`` -- cupy int64 arrays (nbeams,): the\n"
        "  launches whose fit was flagged, the solver's iterations, the launches whose fit failed (see\n"
        "  GpuJointDetrender), cumulative over the object's life.\n")

        .def(py::init<long, long, long, long, long, double, long, long, double, double, double, long>(),
            py::arg("nbeams"), py::arg("nfreq"), py::arg("nfreq_rfi"), py::arg("nt_unpadded"),
            py::arg("nt_postpadding"), py::arg("dt_sample"), py::arg("nt_node"), py::arg("nfreq_intervals"),
            py::arg("variance_timescale"), py::arg("variance_correction"), py::arg("prelude_timescale"),
            py::kw_only(), py::arg("maxiter") = JointSplineFit::max_iterations,
            "Create a CautiousVarianceEstimator (the C++ constructor; the python one in\n"
            "cpp_transforms.py checks the arguments first, and maps maxiter=None to the default).\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on arguments that the class does not accept (see the class docstring).")

        .def_readonly("dt_sample", &CautiousVarianceEstimator::dt_sample)
        .def_readonly("nt_node", &CautiousVarianceEstimator::nt_node)
        .def_readonly("nfreq_intervals", &CautiousVarianceEstimator::nfreq_intervals)
        .def_readonly("variance_timescale", &CautiousVarianceEstimator::variance_timescale)
        .def_readonly("variance_correction", &CautiousVarianceEstimator::variance_correction)
        .def_readonly("prelude_timescale", &CautiousVarianceEstimator::prelude_timescale)
        .def_readonly("maxiter", &CautiousVarianceEstimator::maxiter)
        .def_readonly("var_weight", &CautiousVarianceEstimator::var_weight)
        .def_readonly("nt_window", &CautiousVarianceEstimator::nt_window)
        .def_readonly("flag_counts", &CautiousVarianceEstimator::flag_counts)
        .def_readonly("iteration_counts", &CautiousVarianceEstimator::iteration_counts)
        .def_readonly("failed_counts", &CautiousVarianceEstimator::failed_counts)
        .def_property_readonly("pa_state", [](const CautiousVarianceEstimator &self) { return PipelineArray<void> (self.pa_state); })

        .def("launch_for_test",
            [](const CautiousVarianceEstimator &self, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
               uintptr_t stream_ptr, const Array<int> &force_fail) {
                return self.launch_for_test(intensity, rfi_mask, ctx, reinterpret_cast<cudaStream_t>(stream_ptr), force_fail);
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("ctx"), py::arg("stream_ptr"), py::arg("force_fail"),
            py::call_guard<py::gil_scoped_release>())

        .def("launch_timed",
            [](const CautiousVarianceEstimator &self, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
               uintptr_t stream_ptr) {
                return self.launch_timed(intensity, rfi_mask, ctx, reinterpret_cast<cudaStream_t>(stream_ptr));
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("ctx"), py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>(),
            "For timing runs: launch() with CUDA events between the stages; synchronizes, and returns\n"
            "the stages' durations in milliseconds (names: stage_names()).")

        .def_static("stage_names", &CautiousVarianceEstimator::stage_names)
        ;

    // CautiousDetrender: Python injections in cpp_transforms.py (the constructor's argument checks, the yaml
    // methods, yaml_context_keys and launch_for_test(); see the top of this file).
    py::class_<CautiousDetrender, GpuTransform>(m, "CautiousDetrender",
        "Turns raw intensity into data for the dedisperser: subtracts the baseline, fills the RFI mask\n"
        "with simulated noise, and scales every channel to a noise variance ``N_out`` that changes slowly in\n"
        "time. ``launch()`` replaces the intensity, reads the global ``V`` (the noise variance of every\n"
        "channel, for example from :class:`CautiousVarianceEstimator`), and creates the global ``N_out``.\n"
        "It is usually an element of a pipeline file, and constructed by :class:`ChimePipelineConfig`.\n"
        "\n"
        "The last step is a detrender with equal weights in all channels, and without the mask. So it is the\n"
        "same linear operation in every block, and the variance of the dedispersed data can be predicted\n"
        "from ``N_out`` alone.\n"
        "\n"
        "Per beam, on the window of :class:`GpuJointDetrender` (the last block's last ``nt_node`` samples,\n"
        "then the padded block):\n"
        "\n"
        "1. A joint spline fit to the raw data, with weight 1/Nhat at good samples. Here Nhat is V, or\n"
        "   ``mask_fill_variance_floor`` times the median of V over channels, if that is larger. Good\n"
        "   samples get the data minus the fit, masked samples get noise of variance V. (As in\n"
        "   :class:`MaskFillingJointDetrender`, simulated noise makes up for the variance that the fit\n"
        "   removes.)\n"
        "2. ``N_out`` is computed, and every channel is multiplied by sqrt(``N_out``/Nhat).\n"
        "3. The time fit, then the frequency fit, with weight 1 at every sample.\n"
        "\n"
        ":class:`~pirate_frb.chimefrb.ReferenceCautiousDetrender` states the operation exactly.\n"
        "\n"
        "**The choice of N_out.** Let g be the good fraction of 32 samples. Then ``N_out`` is the running\n"
        "average of g, times the running average of g/Nhat, times ``(nu/nu_mid)**(2*spectral_index)``. The\n"
        "averages have the time constant ``n_out_timescale``, nu is the frequency of the channel, and nu_mid\n"
        "the geometric mean of the band's edges. If a fraction f of the data is good all the time, this is\n"
        "f**2/V, the variance after weighting with f/V. A channel that gets masked fades out, and one that\n"
        "comes back fades in. ``N_out`` can fall by at most a factor exp(-2t/``n_out_timescale``) in a time t.\n"
        "\n"
        "**The global** ``N_out`` has shape (nbeams, nfreq, nt_padded//32), float32, like ``V``. It is the\n"
        "variance of the noise before step 3. In a channel whose V is below the floor, the variance is\n"
        "different: usually smaller, and at most 2 ``N_out``. In the postpadding, the last value of the\n"
        "unpadded part is repeated. Its unit is 1/intensity**2, and that of the output 1/intensity.\n"
        "\n"
        "**No estimate yet.** Where V = 0, g counts as 0, and the scaled data are 0. So at the start of a\n"
        "stream the output is 0, and it rises over ``n_out_timescale``.\n"
        "\n"
        "**Failed fits.** If the first fit fails as GpuJointDetrender's can (no convergence, or NaN or\n"
        "infinity in the good data), then the beam's block is treated as if it were fully masked: the\n"
        "output is made of noise, the RFI mask is cleared, and the next block gets no lookback. The RFI mask\n"
        "is not modified otherwise. The last fit does not iterate, and can't fail.\n"
        "\n"
        "**The context's beam_ids and t0 are required**, with the rules of :class:`MaskFillingJointDetrender`. The\n"
        "noise is the same function of (seed, beam id, channel, absolute time sample).\n"
        "\n"
        "**Geometry:** the rules of GpuJointDetrender, and ``nt_unpadded`` a multiple of 128. **Not\n"
        "reproducible bit for bit**, like GpuJointDetrender.\n"
        "\n"
        "In a yaml file, ``dt_sample``, the seed and the band come from the reader (the band from the\n"
        "dedispersion config, which must have a single frequency zone). Every key is required::\n"
        "\n"
        "    class_name: CautiousDetrender\n"
        "    nt_node: 512\n"
        "    nfreq_intervals: 6\n"
        "    n_out_timescale: 8.0\n"
        "    mask_fill_variance_floor: 0.02\n"
        "    spectral_index: 0.0\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- see\n"
        "  :class:`GpuTransform`.\n"
        "- ``dt_sample``, ``nt_node``, ``nfreq_intervals``, ``n_out_timescale``, ``mask_fill_variance_floor``,\n"
        "  ``spectral_index``, ``freq_range``, ``seed``, ``maxiter`` -- the constructor arguments.\n"
        "- ``kappa`` -- the rate of the running averages per 32 samples,\n"
        "  ``1 - exp(-32*dt_sample/n_out_timescale)``; ``nt_window`` (``nt_node + nt_padded``).\n"
        "- ``pa_averages`` (:class:`PipelineArray`) -- the pstate array (nbeams, 2, nfreq) with the running\n"
        "  averages of g and g/Nhat.\n"
        "- ``flag_counts``, ``iteration_counts``, ``failed_counts`` -- cupy int64 arrays (nbeams,): the\n"
        "  launches whose first fit was flagged, the solver's iterations, the launches whose fit failed (see\n"
        "  GpuJointDetrender), cumulative over the object's life.\n"
        "- ``floored_counts`` -- cupy int64 array (nbeams,): the channels whose V is below the floor at the end\n"
        "  of the block, summed over launches.\n")

        .def(py::init<long, long, long, long, long, double, long, long, double, double, double, std::pair<double,double>, uint64_t, long>(),
            py::arg("nbeams"), py::arg("nfreq"), py::arg("nfreq_rfi"), py::arg("nt_unpadded"),
            py::arg("nt_postpadding"), py::arg("dt_sample"), py::arg("nt_node"), py::arg("nfreq_intervals"),
            py::arg("n_out_timescale"), py::arg("mask_fill_variance_floor"), py::arg("spectral_index"),
            py::arg("freq_range"), py::arg("seed"),
            py::kw_only(), py::arg("maxiter") = JointSplineFit::max_iterations,
            "Create a CautiousDetrender (the C++ constructor; the python one in\n"
            "cpp_transforms.py checks the arguments first, and maps maxiter=None to the default).\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on arguments that the class does not accept (see the class docstring).")

        .def_readonly("dt_sample", &CautiousDetrender::dt_sample)
        .def_readonly("nt_node", &CautiousDetrender::nt_node)
        .def_readonly("nfreq_intervals", &CautiousDetrender::nfreq_intervals)
        .def_readonly("n_out_timescale", &CautiousDetrender::n_out_timescale)
        .def_readonly("mask_fill_variance_floor", &CautiousDetrender::mask_fill_variance_floor)
        .def_readonly("spectral_index", &CautiousDetrender::spectral_index)
        .def_readonly("freq_range", &CautiousDetrender::freq_range)
        .def_readonly("seed", &CautiousDetrender::seed)
        .def_readonly("maxiter", &CautiousDetrender::maxiter)
        .def_readonly("kappa", &CautiousDetrender::kappa)
        .def_readonly("nt_window", &CautiousDetrender::nt_window)
        .def_readonly("flag_counts", &CautiousDetrender::flag_counts)
        .def_readonly("iteration_counts", &CautiousDetrender::iteration_counts)
        .def_readonly("failed_counts", &CautiousDetrender::failed_counts)
        .def_readonly("floored_counts", &CautiousDetrender::floored_counts)
        .def_property_readonly("pa_averages", [](const CautiousDetrender &self) { return PipelineArray<void> (self.pa_averages); })

        .def("launch_for_test",
            [](const CautiousDetrender &self, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
               uintptr_t stream_ptr, const Array<int> &force_fail) {
                cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                CautiousDetrender::Intermediates x;
                {
                    py::gil_scoped_release release;
                    x = self.launch_for_test(intensity, rfi_mask, ctx, stream, force_fail);
                }
                py::dict ret;
                ret["vbar"] = x.vbar;  ret["w2"] = x.w2;  ret["scale"] = x.scale;  ret["scaled"] = x.scaled;
                return ret;
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("ctx"), py::arg("stream_ptr"), py::arg("force_fail"))

        .def("launch_timed",
            [](const CautiousDetrender &self, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
               uintptr_t stream_ptr) {
                return self.launch_timed(intensity, rfi_mask, ctx, reinterpret_cast<cudaStream_t>(stream_ptr));
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("ctx"), py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>(),
            "For timing runs: launch() with CUDA events between the stages; synchronizes, and returns\n"
            "the stages' durations in milliseconds (names: stage_names()).")

        .def_static("stage_names", &CautiousDetrender::stage_names)
        ;

    // AspirationalVarianceEstimator: Python injections in cpp_transforms.py (the constructor's argument
    // conversion, the yaml methods and yaml_context_keys; see the top of this file).
    py::class_<AspirationalVarianceEstimator, GpuTransform>(m, "AspirationalVarianceEstimator",
        "Estimates the noise variance V of every channel, every 32 samples, from the raw data, and decides\n"
        "how much weight W every channel gets in the search. ``launch()`` creates the globals ``V`` and ``W``, for\n"
        "later transforms that detrend and dedisperse the data. It doesn't change the intensity or the RFI\n"
        "mask. It is usually an element of a pipeline file, and constructed by :class:`ChimePipelineConfig`.\n"
        "\n"
        "The noise can change quickly, for example if a bright source drifts through the beam, or if RFI comes\n"
        "and goes. So V at one moment only depends on the data within 0.8 seconds of it (if ``max_drift`` is 0.5),\n"
        "and there is no running average. Where V is missing, or not reliable, W is 0, which means that the data\n"
        "are not used.\n"
        "\n"
        "Below, a *vbin* is one channel and 32 samples. Per beam:\n"
        "\n"
        "1. The scatter of the good samples in each vbin around their own mean. (So there is no need to\n"
        "   detrend first: the baseline changes little within 32 samples.)\n"
        "2. V is the value of a straight line in time, fitted to these numbers in the same channel. The line covers\n"
        "   ``0.4/max_drift`` seconds on each side of the vbin. V is never below the lowest value that is\n"
        "   possible if the noise changes by at most a fraction ``max_drift`` per second.\n"
        "3. ``W = (f/f_mid)^alpha / V``, where f is the frequency of the channel, and ``f_mid`` the geometric mean\n"
        "   of the band's edges. This is the best weight for a burst with intensity proportional to\n"
        "   ``f^alpha``.\n"
        "\n"
        "**Zero-weighting.** A vbin has W = 0 in these cases:\n"
        "\n"
        "- It has less than two good samples, or a good sample is NaN or infinite, or there is no usable V (then\n"
        "  V = 0 too).\n"
        "- The relative error of V, which follows from the number of good samples near the vbin, is ``max_sigma``\n"
        "  or more (then V = 0 too).\n"
        "- V is too low for a channel that receives the sky: less than ``min_V_local`` times the median of V\n"
        "  over the channels within 12.5 MHz, or less than ``min_V_band`` times the median over the band. Here V\n"
        "  keeps its value, but no transform should use it: look at W.\n"
        "\n"
        ":class:`~pirate_frb.chimefrb.ReferenceAspirationalVarianceEstimator` states the operation exactly.\n"
        "\n"
        "**The globals** ``V`` and ``W`` have shape (nbeams, nfreq, (nt_lookback + nt_padded)//32), float32. They start\n"
        "``nt_lookback`` samples BEFORE the block, unlike the ``V`` of other transforms: a detrender that also uses\n"
        "the data before the block needs weights there. Element [b,f,i] is for the samples\n"
        "``32*i - nt_lookback`` to ``32*i - nt_lookback + 31`` of the block. W doesn't contain the RFI mask: a masked\n"
        "sample can have W > 0. :class:`BonsaiMaskFiller`, :class:`MaskFillingJointDetrender` and\n"
        ":class:`CautiousVarianceEstimator` also create a global ``V``, so a chain can have only one of the four.\n"
        "\n"
        "**Start of a stream.** Before the first block, V = W = 0. The first vbins of the first block are\n"
        "already used, although their lines have data on one side only.\n"
        "\n"
        "**Geometry:** ``nfreq`` is a multiple of 64 and ``nt_lookback`` a multiple of 32. The block must be long\n"
        "enough: ``nt_lookback/32 + line_halfwidth <= nt_unpadded/32``. A range of 25 MHz can have at most 1024\n"
        "channels (CHIME's 16384 channels are just wide enough).\n"
        "\n"
        "In a yaml file, the length of a time sample and the band come from the reader (from the pipeline's\n"
        "dedispersion file, which must have a single frequency zone). Every key is required::\n"
        "\n"
        "    class_name: AspirationalVarianceEstimator\n"
        "    nt_lookback: 512         # V and W start this many samples before the block\n"
        "    max_drift: 0.5           # fastest change of the noise by a source, as a fraction per second\n"
        "    max_sigma: 0.15          # W = 0 if the relative error of V is this large\n"
        "    min_V_local: 0.1         # W = 0 if V is less than this times the median within 12.5 MHz\n"
        "    min_V_band: 0.0003       # the same, for the median over the band\n"
        "    alpha: -1.0              # spectrum of the bursts to look for: f^alpha\n"
        "    prelude_timescale: 60.0  # seconds until the chain has settled\n"
        "\n"
        "``nt_lookback`` must be what the detrender needs. ``prelude_timescale`` is not used by the transform,\n"
        "and V itself settles in the first block. It tells the driver how long the transforms before this one\n"
        "need (see :class:`GpuTransform`).\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- see\n"
        "  :class:`GpuTransform`.\n"
        "- ``dt_sample``, ``nt_lookback``, ``max_drift``, ``max_sigma``, ``min_V_local``, ``min_V_band``, ``alpha``,\n"
        "  ``prelude_timescale``, ``freq_range`` -- the constructor arguments.\n"
        "- ``line_halfwidth`` (int) -- the line at vbin i is fitted to the vbins from ``i - line_halfwidth`` to\n"
        "  ``i + line_halfwidth``. 25 for CHIME.\n"
        "- ``nfreq_local`` (int) -- the number of channels in a local median. 1024 for CHIME.\n"
        "- ``pa_local_median``, ``pa_band_median`` (:class:`PipelineArray`) -- the medians, scratch arrays of shape\n"
        "  (nbeams, nfreq/64, nt) and (nbeams, 1, nt), where nt is the time length of V. For tests.\n")

        .def(py::init<long, long, long, long, long, double, long, double, double, double, double, double, double,
                      std::pair<double,double>>(),
            py::arg("nbeams"), py::arg("nfreq"), py::arg("nfreq_rfi"), py::arg("nt_unpadded"), py::arg("nt_postpadding"),
            py::arg("dt_sample"), py::arg("nt_lookback"), py::arg("max_drift"), py::arg("max_sigma"), py::arg("min_V_local"),
            py::arg("min_V_band"), py::arg("alpha"), py::arg("prelude_timescale"), py::arg("freq_range"),
            "Create an AspirationalVarianceEstimator (the C++ constructor; the python one is in\n"
            "cpp_transforms.py).\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on arguments that the class does not accept (see the class docstring).")

        .def_readonly("dt_sample", &AspirationalVarianceEstimator::dt_sample)
        .def_readonly("nt_lookback", &AspirationalVarianceEstimator::nt_lookback)
        .def_readonly("max_drift", &AspirationalVarianceEstimator::max_drift)
        .def_readonly("max_sigma", &AspirationalVarianceEstimator::max_sigma)
        .def_readonly("min_V_local", &AspirationalVarianceEstimator::min_V_local)
        .def_readonly("min_V_band", &AspirationalVarianceEstimator::min_V_band)
        .def_readonly("alpha", &AspirationalVarianceEstimator::alpha)
        .def_readonly("prelude_timescale", &AspirationalVarianceEstimator::prelude_timescale)
        .def_readonly("freq_range", &AspirationalVarianceEstimator::freq_range)
        .def_readonly("line_halfwidth", &AspirationalVarianceEstimator::line_halfwidth)
        .def_readonly("nfreq_local", &AspirationalVarianceEstimator::nfreq_local)
        .def_property_readonly("pa_local_median", [](const AspirationalVarianceEstimator &self) { return PipelineArray<void> (self.pa_local_median); })
        .def_property_readonly("pa_band_median", [](const AspirationalVarianceEstimator &self) { return PipelineArray<void> (self.pa_band_median); })

        .def_static("time_selected", &AspirationalVarianceEstimator::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run a timing benchmark at CHIME's geometry (called via 'python -m pirate_frb time --cfrb')")
        ;

    // WeightedJointDetrender: Python injections in cpp_transforms.py (the constructor's argument checks, the yaml
    // methods and launch_for_test(); see the top of this file).
    py::class_<WeightedJointDetrender, GpuTransform>(m, "WeightedJointDetrender",
        "Subtracts a smooth baseline from the raw data, and multiplies the result by a weight W, so that the output\n"
        "can be dedispersed. ``launch()`` replaces the intensity, and reads the global ``W``, which an earlier transform\n"
        "has created, for example :class:`AspirationalVarianceEstimator`. It is usually an element of a pipeline file,\n"
        "and constructed by :class:`ChimePipelineConfig`.\n"
        "\n"
        "W has one value for every channel and 32 samples. It says how much these data count in the search, and it can\n"
        "be anything: this class knows nothing about noise variances. W is used twice. In the fit of the baseline,\n"
        "every good sample counts with weight W. And the residual is multiplied by W::\n"
        "\n"
        "    output = W * (data - fit)        at good samples with W > 0\n"
        "    output = 0                       at masked samples, and where W = 0\n"
        "\n"
        "The baseline is a sum of splines in time, one for each channel, and splines in frequency, one for each time\n"
        "sample, which are fitted together. They are those of :class:`GpuJointDetrender`, on the same window: the\n"
        "``nt_node`` samples before the block, then the block with its postpadding.\n"
        "\n"
        "**Why one W for both.** Then the output is orthogonal to every frequency spline, at every time sample and\n"
        "for any W. In particular, its sum over all channels is 0. If the residual were multiplied by other weights than\n"
        "those of the fit, then a part of the baseline would be left in this sum.\n"
        "\n"
        ":class:`~pirate_frb.chimefrb.ReferenceWeightedJointDetrender` states the operation exactly. This class computes\n"
        "it with CUDA kernels, iteratively and mostly in float32, to a relative residual of 3e-5.\n"
        "\n"
        "**The global** ``W`` has shape (nbeams, nfreq, (nt_node + nt_padded)//32), float32, finite and >= 0. It starts\n"
        "``nt_node`` samples BEFORE the block, since the fit needs weights there: element [b,f,i] is for the samples\n"
        "``32*i - nt_node`` to ``32*i - nt_node + 31`` of the block. If W has another length, then the pipeline can't be\n"
        "built. (:class:`AspirationalVarianceEstimator` makes the right one if its ``nt_lookback`` is ``nt_node``.) W doesn't\n"
        "need to contain the RFI mask. A sample with W = 0 counts as masked, and can be NaN.\n"
        "\n"
        "**Few good channels.** The fit is less exact at times when only a small part of the band is good, or if many\n"
        "channels have long gaps. In the hardest cases that we have tested, the error in a sum over a part of the band was\n"
        "up to a quarter of the noise of this sum, and in the sum over all channels up to about 5% of it. (In ordinary\n"
        "data, both are below 1%.)\n"
        "\n"
        "**Failed fits.** A fit whose relative residual stays above 3e-5 (after 64 iterations, or earlier if they stop\n"
        "making progress) is flagged. That is often harmless. It has failed only if the residual is above 1e-2, or if\n"
        "the data are NaN, infinite or huge at a good sample. Then the output is 0 in the whole block, so nothing is\n"
        "found there, and nothing false. Later transforms are not told. ``failed_counts`` counts these blocks.\n"
        "\n"
        "The RFI mask is never modified, also if the fit has failed.\n"
        "\n"
        "**Persistent state.** The raw data and the mask of the last ``nt_node`` samples of the block, without the\n"
        "postpadding. So launches must be consecutive blocks of one stream. At the start of a stream, the samples\n"
        "before the block count as masked. (Their weights are not kept: they come with the global W of the next block.)\n"
        "\n"
        "**Geometry:** the rules of :class:`GpuJointDetrender`. **Not reproducible bit for bit**, like\n"
        "GpuJointDetrender: compare results with tolerances.\n"
        "\n"
        "In a yaml file, both keys are required::\n"
        "\n"
        "    class_name: WeightedJointDetrender\n"
        "    nt_node: 512               # samples between the nodes of the splines in time\n"
        "    nfreq_intervals: 6         # intervals of the splines in frequency\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- see\n"
        "  :class:`GpuTransform`.\n"
        "- ``nt_node``, ``nfreq_intervals``, ``maxiter`` -- the constructor arguments; ``nt_window`` (``nt_node + nt_padded``).\n"
        "- ``flag_counts``, ``iteration_counts``, ``failed_counts``, ``slow_counts`` -- cupy int64 arrays (nbeams,): the launches\n"
        "  whose fit was flagged, the iterations, the launches whose fit failed, and those that did not converge within\n"
        "  ``maxiter`` iterations. Cumulative over the object's life (the caller reads and differences them).\n"
        "- ``pa_saved_intensity``, ``pa_saved_mask`` (:class:`PipelineArray`) -- the pstate arrays: intensity, shape (nbeams,\n"
        "  nfreq, nt_node), and mask words, shape (nbeams, nfreq_rfi, nt_node//32).\n")

        .def(py::init<long, long, long, long, long, long, long, long>(),
            py::arg("nbeams"), py::arg("nfreq"), py::arg("nfreq_rfi"), py::arg("nt_unpadded"), py::arg("nt_postpadding"),
            py::arg("nt_node"), py::arg("nfreq_intervals"), py::kw_only(), py::arg("maxiter") = WeightedJointDetrender::max_iterations,
            "Create a WeightedJointDetrender (the C++ constructor; the python one in cpp_transforms.py checks the\n"
            "arguments first, and maps maxiter=None to the default).\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on arguments that the class does not accept (see the class docstring).")

        .def_readonly("nt_node", &WeightedJointDetrender::nt_node)
        .def_readonly("nfreq_intervals", &WeightedJointDetrender::nfreq_intervals)
        .def_readonly("maxiter", &WeightedJointDetrender::maxiter)
        .def_readonly("nt_window", &WeightedJointDetrender::nt_window)
        .def_readonly("flag_counts", &WeightedJointDetrender::flag_counts)
        .def_readonly("iteration_counts", &WeightedJointDetrender::iteration_counts)
        .def_readonly("failed_counts", &WeightedJointDetrender::failed_counts)
        .def_readonly("slow_counts", &WeightedJointDetrender::slow_counts)
        .def_property_readonly("pa_saved_intensity", [](const WeightedJointDetrender &self) { return PipelineArray<void> (self.pa_saved_intensity); })
        .def_property_readonly("pa_saved_mask", [](const WeightedJointDetrender &self) { return PipelineArray<void> (self.pa_saved_mask); })

        .def("launch_for_test",
            [](const WeightedJointDetrender &self, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
               uintptr_t stream_ptr, const Array<int> &force_fail) {
                self.launch_for_test(intensity, rfi_mask, ctx, reinterpret_cast<cudaStream_t>(stream_ptr), force_fail);
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("ctx"), py::arg("stream_ptr"), py::arg("force_fail"),
            py::call_guard<py::gil_scoped_release>())

        .def("launch_timed",
            [](const WeightedJointDetrender &self, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
               uintptr_t stream_ptr) {
                return self.launch_timed(intensity, rfi_mask, ctx, reinterpret_cast<cudaStream_t>(stream_ptr));
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("ctx"), py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>(),
            "For timing runs: launch() with CUDA events between the stages; synchronizes, and returns\n"
            "the stages' durations in milliseconds (names: stage_names()).")

        .def_static("stage_names", &WeightedJointDetrender::stage_names)
        ;

    // BonsaiMaskFiller: Python injections in cpp_transforms.py (the constructor's argument
    // conversion, the yaml methods and yaml_context_keys; see the top of this file).
    py::class_<BonsaiMaskFiller, GpuTransform>(m, "BonsaiMaskFiller",
        "Bonsai's mask filler as a transform, the last one before the dedisperser's: on each beam,\n"
        "masked samples are replaced by noise of the channel's running variance, and every sample\n"
        "is multiplied by the channel's running weight, IN PLACE, by\n"
        ":class:`BonsaiMaskFillingKernel` (whose docstring has the algorithm).\n"
        "\n"
        "**The variance estimates.** The kernel's state is kept from block to block, in a pstate array of\n"
        "shape (nbeams, 3, nfreq). Its rows are ``V``, a running variance per channel; ``D``, its denominator\n"
        "(0 means \"no estimate yet\", where ``V`` is meaningless); and ``W``, a running weight in [0, 1].\n"
        "\n"
        "The transform creates two globals (see :class:`PipelineContext`), ``V`` and ``W``, float32, of shape\n"
        "(nbeams, nfreq, nt_padded//32): the running variance and weight, updated every 32 samples. Element\n"
        "``[b,f,s]`` is the value after samples ``32*s`` to ``32*s + 31`` of the block, which is the one that these\n"
        "samples were filled and multiplied with. In the postpadding, the last value of the unpadded part is\n"
        "repeated. ``W**2 * V`` is the predicted variance of the output.\n"
        "\n"
        "**Only the unpadded part is filled:** the running estimates must see every sample once,\n"
        "in time order, and the postpadding is the start of the next block, which fills it then.\n"
        "The postpadding and the RFI mask are left untouched. The filler should be the last\n"
        "transform that changes the intensity or the mask (this is not enforced): a sample that a\n"
        "later transform masks is not filled, and after a later change to the intensity, ``W**2 * V`` is\n"
        "no longer the predicted variance of the chain's output.\n"
        "\n"
        "**The context's beam_ids and t0 are required** (``launch()`` refuses unknown ones): the noise is a\n"
        "function of (seed, beam id, channel, absolute time sample). ``t0`` must be a multiple of 128.\n"
        "\n"
        "The parameters are bonsai's timescales, in seconds. With ``dt_sample`` the length of a\n"
        "time sample, the kernel's rates are (as in\n"
        ":meth:`BonsaiMaskFillingKernel.from_timescales`)::\n"
        "\n"
        "    var_weight = 32 dt_sample / (variance_timescale**(2/3) * dt_sample**(1/3))\n"
        "    w_clamp = 32 dt_sample / reweighting_timescale\n"
        "\n"
        "``prelude_timescale`` is not used by the filler itself: it is the time a driver that starts\n"
        "from zeroed estimates runs the chain before using its output, so that W, which ramps up\n"
        "by at most 1 per ``reweighting_timescale``, can settle. It is normally equal to\n"
        "``reweighting_timescale``; 0 means no prelude. A driver reads it from the chain's\n"
        ":attr:`GpuTransform.prelude_timescale`. A real-time driver ignores it.\n"
        "\n"
        "In a yaml file, ``dt_sample`` and the seed are not keys of the element. The reader supplies them:\n"
        "``dt_sample`` is a property of the data, and the seed is the root key ``seed`` of a pipeline file\n"
        "(:class:`ChimePipelineConfig`)::\n"
        "\n"
        "    class_name: BonsaiMaskFiller\n"
        "    variance_timescale: 200.0\n"
        "    reweighting_timescale: 400.0\n"
        "    prelude_timescale: 400.0\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- see\n"
        "  :class:`GpuTransform`.\n"
        "- ``pa_state`` (:class:`PipelineArray`) -- the pstate array.\n"
        "- ``dt_sample``, ``variance_timescale``, ``reweighting_timescale``, ``prelude_timescale``\n"
        "  (float, seconds), ``seed`` (int, 64 bits) -- the constructor arguments.\n"
        "- ``var_weight``, ``w_clamp`` (float) -- the kernel's rates, from the formulas above.\n")

        .def(py::init<long, long, long, long, long, double, double, double, double, uint64_t>(),
            py::arg("nbeams"), py::arg("nfreq"), py::arg("nfreq_rfi"), py::arg("nt_unpadded"),
            py::arg("nt_postpadding"), py::arg("dt_sample"), py::arg("variance_timescale"),
            py::arg("reweighting_timescale"), py::arg("prelude_timescale"), py::arg("seed"),
            "Create a BonsaiMaskFiller (the C++ constructor; the python one in cpp_transforms.py\n"
            "converts the arguments first).\n"
            "\n"
            "Args:\n"
            "    nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding: the geometry (see GpuTransform);\n"
            "        nt_unpadded must be a multiple of 128.\n"
            "    dt_sample: the length of a time sample, in seconds.\n"
            "    variance_timescale, reweighting_timescale, prelude_timescale: in seconds (see the\n"
            "        class docstring).\n"
            "    seed: selects the fill noise (64 bits).\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on a geometry that GpuTransform refuses, nt_unpadded not a multiple of\n"
            "        128, a timescale or dt_sample that is not positive and finite (prelude_timescale\n"
            "        may be 0), or a var_weight outside (0, 0.2).")

        .def_readonly("dt_sample", &BonsaiMaskFiller::dt_sample)
        .def_readonly("variance_timescale", &BonsaiMaskFiller::variance_timescale)
        .def_readonly("reweighting_timescale", &BonsaiMaskFiller::reweighting_timescale)
        .def_readonly("prelude_timescale", &BonsaiMaskFiller::prelude_timescale)
        .def_readonly("seed", &BonsaiMaskFiller::seed)
        .def_readonly("var_weight", &BonsaiMaskFiller::var_weight)
        .def_readonly("w_clamp", &BonsaiMaskFiller::w_clamp)
        .def_property_readonly("pa_state", [](const BonsaiMaskFiller &self) { return PipelineArray<void> (self.pa_state); })
        ;

    // GpuPolynomialDetrender: Python injections in cpp_transforms.py (the yaml and
    // legacy-json methods; see the top of this file).
    py::class_<GpuPolynomialDetrender, GpuTransform>(m, "GpuPolynomialDetrender",
        "A port of rf_pipelines::polynomial_detrender along the time axis, the only axis\n"
        "the old CHIME FRB search's production RFI chain ran it on.\n"
        "\n"
        "Per (beam, channel, chunk of ``nt_chunk`` samples), independently: fit a polynomial\n"
        "of degree ``polydeg`` in time to the good samples of the intensity by least squares\n"
        "(Legendre basis, no regularization), and subtract it at every sample of the chunk.\n"
        "Before the solve, a CONDITIONING GATE decides whether the row is fit at all: the normal\n"
        "matrix is Cholesky-factored pivot by pivot, and the row passes only if at every\n"
        "pivot the Schur complement exceeds ``epsilon`` times the diagonal entry. A row that\n"
        "fails is masked for the whole chunk, and its intensity is left untouched -- the\n"
        "transform's only effect on the mask, and not a corner case: at the production\n"
        "setting (degree 4, epsilon 0.01, 1024-sample chunks) a channel whose good samples\n"
        "form one contiguous run shorter than about half the chunk is erased for that chunk.\n"
        "The gate depends on the mask alone, so it is evaluated once per channel of the mask,\n"
        "and channels of the intensity that share a mask channel pass or fail together.\n"
        "\n"
        "Constructor::\n"
        "\n"
        "    GpuPolynomialDetrender(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding,\n"
        "                           polydeg, epsilon, nt_chunk, warps_per_block=16)\n"
        "\n"
        "This reproduces the old code's ESTIMATOR and gate DECISION, not its arithmetic:\n"
        "the solve is rescaled to unit diagonal first, and a row within float32 roundoff\n"
        "of the threshold may be decided either way. A NaN intensity at a masked\n"
        "sample contributes exactly zero (the old code let it poison the row). Validated\n"
        "against :class:`ReferencePolynomialDetrender`, a transcription of the old kernel,\n"
        "which also implements the old code's 'freq' variant.\n"
        "\n"
        "Stateless: nothing is kept from one block to the next.\n"
        "\n"
        "launch() modifies both arrays: ``intensity`` on rows that pass the gate, ``rfi_mask``\n"
        "on rows that fail it.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``polydeg``,\n"
        "  ``epsilon``, ``nt_chunk``, ``warps_per_block`` -- the constructor arguments;\n"
        "  ``nt_padded`` -- the arrays' time length.\n")

        .def(py::init<long, long, long, long, long, long, double, long, long>(),
            py::arg("nbeams"), py::arg("nfreq"), py::arg("nfreq_rfi"), py::arg("nt_unpadded"),
            py::arg("nt_postpadding"), py::arg("polydeg"), py::arg("epsilon"), py::arg("nt_chunk"),
            py::arg("warps_per_block") = 16,
            "Create a GpuPolynomialDetrender.\n"
            "\n"
            "Args:\n"
            "    nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding: the geometry launch() will\n"
            "        be given (see GpuTransform); nt_padded a multiple of nt_chunk (one fit per\n"
            "        beam, channel and chunk, over all nt_padded samples).\n"
            "    polydeg: degree of the fit, 0..8 (the production chain uses 4).\n"
            "    epsilon: gate threshold, > 0 (the production chain uses 0.01).\n"
            "    nt_chunk: samples per independent fit; a positive multiple of 64 (the\n"
            "        production chain uses 1024, one assembled chunk).\n"
            "    warps_per_block: 4, 8 or 16. A performance knob; does not change the result.\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on an argument outside those ranges, or a geometry that GpuTransform\n"
            "        refuses.")

        .def_readonly("polydeg", &GpuPolynomialDetrender::polydeg)
        .def_readonly("epsilon", &GpuPolynomialDetrender::epsilon)
        .def_readonly("nt_chunk", &GpuPolynomialDetrender::nt_chunk)
        .def_readonly("warps_per_block", &GpuPolynomialDetrender::warps_per_block)

        .def_static("time_selected", &GpuPolynomialDetrender::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks at the production configuration, at the two channel\n"
            "counts the old chain uses (called via 'python -m pirate_frb time --cfrb')")

        ;

    // GpuClipperBase: bound without a constructor. It exists so that the attributes the
    // clippers share (axis, statistic parameters, derived geometry) are bound, and
    // documented, once; the clippers are bound as its subclasses.
    py::class_<GpuClipperBase, GpuTransform>(m, "GpuClipperBase",
        "What the chimefrb clippers have in common, on top of GpuTransform: axis,\n"
        "(Df, Dt), the per-row mean and variance of the good samples (downsample, transpose if\n"
        "axis == FREQ, then GpuWrmsKernel), and the scratch arrays. Not constructible on its own:\n"
        "GpuIntensityClipper and GpuStdDevClipper derive from it.\n"
        "\n"
        "A clipper's RFI mask has the frequency resolution of the intensity: ``nfreq_rfi`` is\n"
        "always ``nfreq``, and is not a constructor argument.\n"
        "\n"
        "CHUNKING: a clipper's chunk is the whole block it is given -- its statistics cover all\n"
        "nt_padded samples, the postpadding included -- so there is no ``nt_chunk`` parameter.\n"
        "The old code's several chunks per block (nt_padded = N*nt_chunk) is implemented by the\n"
        "numpy references, not here.")

        .def_readonly("axis", &GpuClipperBase::axis,
            "Which axis is reduced: 'freq', 'time' or 'none'")
        .def_readonly("Df", &GpuClipperBase::Df, "Frequency downsampling factor")
        .def_readonly("Dt", &GpuClipperBase::Dt, "Time downsampling factor")
        .def_readonly("niter", &GpuClipperBase::niter,
            "TOTAL passes of the statistic; 1 means no refinement (always 1 for\n"
            "GpuStdDevClipper)")
        .def_readonly("iter_sigma", &GpuClipperBase::iter_sigma,
            "The statistic's REFINEMENT threshold, in rms units; ignored at niter=1")
        .def_readonly("two_pass", &GpuClipperBase::two_pass,
            "Use the stabler two-pass first pass of the statistic")

        .def_readonly("F_ds", &GpuClipperBase::F_ds, "nfreq // Df")
        .def_readonly("T_ds", &GpuClipperBase::T_ds, "nt_padded // Dt")
        .def_readonly("wrms_L", &GpuClipperBase::wrms_L,
            "Samples per statistic row. Exposed so that a test can rebuild the statistic\n"
            "from GpuWiDownsamplingKernel and GpuWrmsKernel exactly, which is how the\n"
            "clippers are checked: the statistic comes from the GPU, and what follows it\n"
            "from numpy.")
        .def_readonly("wrms_R", &GpuClipperBase::wrms_R,
            "Statistic rows: nbeams*F_ds (TIME), nbeams*T_ds (FREQ), or nbeams (NONE)")
        ;

    // GpuIntensityClipper: Python injections in cpp_transforms.py (the yaml and
    // legacy-json methods; see the top of this file).
    py::class_<GpuIntensityClipper, GpuClipperBase>(m, "GpuIntensityClipper",
        "Masks samples that sit more than 'sigma' standard deviations from the mean of the\n"
        "good samples. A port of rf_kernels::intensity_clipper, the old CHIME FRB\n"
        "search's principal RFI flagger (48 of its production chain's 120 nodes).\n"
        "\n"
        "Three steps, of which only the last is new code: downsample by (Df, Dt), compute\n"
        "the mean and variance of the good samples over ``axis`` (GpuWrmsKernel), then mask\n"
        "every downsampled cell with ``|I_ds - mean| >= sigma*sqrt(var)``, i.e. all Df*Dt\n"
        "full-resolution samples of the cell.\n"
        "\n"
        "Constructor (``axis`` is 'freq', 'time' or 'none')::\n"
        "\n"
        "    GpuIntensityClipper(nbeams, nfreq, nt_unpadded, nt_postpadding, axis, sigma,\n"
        "                        Df, Dt, niter, iter_sigma, two_pass, warps_per_block=16)\n"
        "\n"
        "Three things are worth knowing before calling it:\n"
        "\n"
        "``sigma`` and ``iter_sigma`` are DIFFERENT NUMBERS. sigma is the final clip;\n"
        "iter_sigma is used inside the statistic's refinements. In the production chain\n"
        "they are 5 and 3 in the downsampled clippers, and both 5 in the others.\n"
        "\n"
        "A row whose variance was rejected (var == 0) gets a threshold of zero, and the\n"
        "strict '<' in the survivor test then masks EVERY sample in the row. That is\n"
        "intentional in the original: no usable statistic means no usable data.\n"
        "\n"
        "CHUNKING: the old code applies this transform to one 'nt_chunk' block of the\n"
        "stream at a time, and the result does depend on where those boundaries fall. Here the\n"
        "chunk is the whole block, all nt_padded samples (the old chain's clippers all have\n"
        "nt_chunk = 4096, the block length it runs at). Processing several chunks in one call is\n"
        "not implemented; ReferenceIntensityClipper does implement it, so the semantics are\n"
        "pinned down and tested.\n"
        "\n"
        "launch() modifies ``rfi_mask`` only; ``intensity`` is read.")

        .def(py::init<long, long, long, long, ClipperAxis, double, long, long, long, double, bool, long>(),
            py::arg("nbeams"), py::arg("nfreq"), py::arg("nt_unpadded"), py::arg("nt_postpadding"),
            py::arg("axis"), py::arg("sigma"), py::arg("Df"), py::arg("Dt"), py::arg("niter"),
            py::arg("iter_sigma"), py::arg("two_pass"), py::arg("warps_per_block") = 16,
            "Create a GpuIntensityClipper.\n"
            "\n"
            "Args:\n"
            "    nbeams, nfreq, nt_unpadded, nt_postpadding: the geometry launch() will be given\n"
            "        (see GpuTransform), fixed at construction. The mask has nfreq channels too.\n"
            "        The statistics cover all nt_padded samples (see CHUNKING above).\n"
            "    axis: 'freq', 'time' or 'none' -- which axis the statistic reduces along.\n"
            "    sigma: the FINAL clip threshold, in units of the row's rms.\n"
            "    Df, Dt: downsampling factors for frequency and time.\n"
            "    niter: TOTAL passes of the statistic. 1 means no refinement.\n"
            "    iter_sigma: the threshold used BY THE REFINEMENTS, in the same units.\n"
            "        Ignored at niter=1. Unlike rf_kernels::intensity_clipper, 0 has no\n"
            "        special meaning here (there it means 'use sigma').\n"
            "    two_pass: use the stabler two-pass first pass of the statistic.\n"
            "    warps_per_block: performance knob, 4/8/16/32, for the final clip kernel.\n"
            "        Must not change the result. See time_selected().\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: unless nfreq is divisible by 32*Df and nt_padded by 32*Dt; also\n"
            "        on a geometry that GpuTransform refuses, Df < 1,\n"
            "        Dt < 1, niter < 1, sigma < 0, iter_sigma < 0, or an unsupported\n"
            "        warps_per_block.")

        // The shared attributes are bound on GpuClipperBase and GpuTransform.
        .def_readonly("sigma", &GpuIntensityClipper::sigma,
            "FINAL clip threshold, in units of the row's rms (not iter_sigma)")
        .def_readonly("warps_per_block", &GpuIntensityClipper::warps_per_block,
            "Performance knob for the final clip kernel (4, 8, 16 or 32)")

        .def_static("time_selected", &GpuIntensityClipper::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks, for the four configurations the old search's\n"
            "production RFI chain uses (called via 'python -m pirate_frb time --cfrb')")

        ;

    // GpuStdDevClipper: Python injections in cpp_transforms.py (the yaml and
    // legacy-json methods; see the top of this file).
    py::class_<GpuStdDevClipper, GpuClipperBase>(m, "GpuStdDevClipper",
        "Masks whole channels (axis 'time') or whole time samples (axis 'freq') whose variance\n"
        "is an outlier among its peers. A port of rf_kernels::std_dev_clipper, the most\n"
        "numerous transform in the old CHIME FRB search's RFI chain (60 of its 120 nodes).\n"
        "Where GpuIntensityClipper catches samples that are too bright, this catches rows\n"
        "whose NOISE LEVEL is wrong.\n"
        "\n"
        "Per row, the variance of the good samples (GpuWrmsKernel at niter=1 -- variances, not\n"
        "standard deviations, despite the name). Per beam, the mean vbar and standard deviation\n"
        "s of the nonzero variances (s divides by n, not n-1), computed before anything is\n"
        "clipped; every row with ``|v - vbar| >= sigma*s`` is then masked entirely.\n"
        "\n"
        "Constructor (``axis`` is 'freq' or 'time')::\n"
        "\n"
        "    GpuStdDevClipper(nbeams, nfreq, nt_unpadded, nt_postpadding, axis, sigma,\n"
        "                     Df, Dt, two_pass, warps_per_block=16)\n"
        "\n"
        "Two things are worth knowing before calling it:\n"
        "\n"
        "If at most ONE row of a beam has a usable variance, the whole beam's chunk is\n"
        "masked -- including, when exactly one channel has data, that channel. This is the\n"
        "old code's behaviour, reproduced deliberately.\n"
        "\n"
        "If every usable variance in a beam is exactly equal, the outcome is decided by\n"
        "float32 roundoff (exact arithmetic clips every row; a rounded mean usually clips\n"
        "none), and this class and the old code round differently. Real data cannot produce\n"
        "it; it is documented rather than fixed.\n"
        "\n"
        "Axis 'none' is not supported, as in the old code. Like every GpuClipperBase, its\n"
        "statistics cover the whole block, all nt_padded samples.\n"
        "\n"
        "launch() modifies ``rfi_mask`` only; ``intensity`` is read.")

        .def(py::init<long, long, long, long, ClipperAxis, double, long, long, bool, long>(),
            py::arg("nbeams"), py::arg("nfreq"), py::arg("nt_unpadded"), py::arg("nt_postpadding"),
            py::arg("axis"), py::arg("sigma"), py::arg("Df"), py::arg("Dt"), py::arg("two_pass"),
            py::arg("warps_per_block") = 16,
            "Create a GpuStdDevClipper.\n"
            "\n"
            "Args:\n"
            "    nbeams, nfreq, nt_unpadded, nt_postpadding: the geometry launch() will be given\n"
            "        (see GpuTransform), fixed at construction. The mask has nfreq channels too.\n"
            "        The statistics cover all nt_padded samples.\n"
            "    axis: 'time' or 'freq' ('none' is not supported; see above).\n"
            "    sigma: the clip threshold, in units of the standard deviation OF THE\n"
            "        VARIANCES. Nothing can be clipped if sigma >= sqrt(n-1), for n usable\n"
            "        rows in a beam.\n"
            "    Df, Dt: downsampling factors for frequency and time.\n"
            "    two_pass: use the stabler two-pass form of the per-row variance.\n"
            "    warps_per_block: performance knob, 4/8/16/32, for the kernel that masks the\n"
            "        rows. Must not change the result. See time_selected().\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on axis NONE; unless nfreq is divisible by 32*Df and nt_padded by\n"
            "        32*Dt; and on a geometry that GpuTransform refuses,\n"
            "        Df < 1, Dt < 1, sigma < 0, or an unsupported warps_per_block.")

        // The shared attributes are bound on GpuClipperBase and GpuTransform.
        .def_readonly("sigma", &GpuStdDevClipper::sigma,
            "Clip threshold, in units of the standard deviation of the variances")
        .def_readonly("warps_per_block", &GpuStdDevClipper::warps_per_block,
            "Performance knob for the kernel that masks the rows (4, 8, 16 or 32)")

        .def_static("time_selected", &GpuStdDevClipper::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks, for the two configurations the old search's production\n"
            "RFI chain uses (called via 'python -m pirate_frb time --cfrb')")

        ;

    // GpuNestedBoxClipper: Python injections in cpp_transforms.py (the yaml methods, and
    // yaml_context_keys; see the top of this file).
    py::class_<GpuNestedBoxClipper, GpuTransform>(m, "GpuNestedBoxClipper",
        "Masks boxes in the (frequency, time) plane that contain RFI too weak to be seen in single\n"
        "samples, such as digital TV. Not a port: the old CHIME FRB search has no counterpart.\n"
        "\n"
        "Constructor (``outer``, ``inner``, ``lags`` and ``memory`` are pairs; the last two can be None)::\n"
        "\n"
        "    GpuNestedBoxClipper(nbeams, nfreq, nt_unpadded, nt_postpadding, outer, inner,\n"
        "                        sigma, lags, memory, dt_sample=None)\n"
        "\n"
        "**What it does.** Each channel is divided by its rms. The plane is divided into *outer*\n"
        "boxes, which overlap by half along both axes, and each outer box into *inner* boxes. The\n"
        "significance of an outer box is computed from the sums of the samples in its inner boxes. For\n"
        "independent noise it has mean 0 and variance 1, whatever the RFI mask. The box is masked if it is\n"
        "above ``sigma``. There are two kinds of significance:\n"
        "\n"
        "- Without ``lags``: the excess of the mean square of the inner boxes. It sees any RFI that is\n"
        "  coherent within an inner box, and also an increase of the noise.\n"
        "- With ``lags = (first, last)``: the products of inner boxes in the same channels, separated in\n"
        "  time by ``first`` to ``last`` inner boxes. It sees RFI that is coherent for at least that long.\n"
        "  A pulse of at most ``(first - 1) * inner[1] + 1`` samples contributes nothing.\n"
        "\n"
        "**Memory.** With ``memory = (timescale, fraction)``, a box is only masked in a part of the band\n"
        "where boxes have been flagged repeatedly: the fraction of flagged samples, averaged over\n"
        "about ``timescale`` seconds, must be above ``fraction``. (The average is kept for each half outer\n"
        "box in frequency, and includes the present block.) This spares isolated bright pulses. But a\n"
        "pulsar with frequent bright pulses can switch on the masking by itself.\n"
        "\n"
        "The numpy class :class:`ReferenceNestedBoxClipper` has the exact definition.\n"
        "\n"
        "**The intensity must be detrended,** since no mean is subtracted. As for the other clippers, the\n"
        "RFI mask has one channel per channel of the intensity, so in a CHIME chain it goes inside an\n"
        ":class:`RfiMaskPipeline`. The statistics cover the whole block, all ``nt_padded`` samples, and\n"
        "boxes don't extend into the previous block. The time samples after the last box that fits into\n"
        "the block are not masked: this only happens in the postpadding, if it is not a multiple of\n"
        "``outer[1]/2``.\n"
        "\n"
        "launch() modifies ``rfi_mask`` only; ``intensity`` is read.\n"
        "\n"
        "In a yaml file, all keys are required, and ``lags`` and ``memory`` can be null. If ``memory`` is\n"
        "not null, then the reader needs ``dt_sample``, the length of a time sample::\n"
        "\n"
        "    class_name: GpuNestedBoxClipper\n"
        "    outer: [16, 16]             # channels, time samples\n"
        "    inner: [16, 1]\n"
        "    sigma: 4.5\n"
        "    lags: null                  # or [first, last]\n"
        "    memory: [60.0, 0.003]       # seconds, fraction; or null\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``outer``, ``inner``, ``sigma``, ``lags``, ``memory``, ``dt_sample`` -- the constructor\n"
        "  arguments (None if not given).\n"
        "- ``pa_average`` (:class:`PipelineArray`) -- with ``memory``, the pstate array with the running average,\n"
        "  one number per beam and half outer box in frequency.\n")

        .def(py::init<long, long, long, long, const std::array<long,2> &, const std::array<long,2> &, double,
                      const std::optional<std::array<long,2>> &, const std::optional<std::array<double,2>> &,
                      const std::optional<double> &>(),
            py::arg("nbeams"), py::arg("nfreq"), py::arg("nt_unpadded"), py::arg("nt_postpadding"),
            py::arg("outer"), py::arg("inner"), py::arg("sigma"), py::arg("lags"), py::arg("memory"),
            py::arg("dt_sample") = py::none(),
            "Create a GpuNestedBoxClipper.\n"
            "\n"
            "Args:\n"
            "    nbeams, nfreq, nt_unpadded, nt_postpadding: the geometry launch() will be given\n"
            "        (see GpuTransform), fixed at construction. The mask has nfreq channels too.\n"
            "    outer: size of an outer box, (channels, time samples). Two powers of two, at least 2.\n"
            "        nfreq must be a multiple of outer[0], and nt_unpadded of outer[1].\n"
            "    inner: size of an inner box. Two powers of two, at most outer.\n"
            "    sigma: threshold on the significance, > 0.\n"
            "    lags: None, or (first, last) in inner boxes, with 1 <= first <= last < outer[1]/inner[1].\n"
            "    memory: None, or (timescale, fraction): the timescale in seconds, > 0, and the fraction\n"
            "        in [0, 1).\n"
            "    dt_sample: the length of a time sample in seconds. Needed for the memory only.\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: if an argument breaks these rules, or those of GpuTransform.")

        .def_readonly("outer", &GpuNestedBoxClipper::outer)
        .def_readonly("inner", &GpuNestedBoxClipper::inner)
        .def_readonly("sigma", &GpuNestedBoxClipper::sigma)
        .def_readonly("lags", &GpuNestedBoxClipper::lags)
        .def_readonly("memory", &GpuNestedBoxClipper::memory)
        .def_readonly("dt_sample", &GpuNestedBoxClipper::dt_sample)
        .def_property_readonly("pa_average", [](const GpuNestedBoxClipper &self) { return PipelineArray<void> (self.pa_average); })

        .def_static("time_selected", &GpuNestedBoxClipper::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks, for the four settings in configs/chimefrb/rfi_21_03_07_nested_box.yml\n"
            "(called via 'python -m pirate_frb time --cfrb')")

        ;

    // GpuBadChannelMask: Python injections in cpp_transforms.py (the yaml and legacy-json
    // methods; see the top of this file). Its __init__ also normalizes 'mask_ranges' and
    // 'freq_range' to python floats.
    py::class_<GpuBadChannelMask, GpuTransform>(m, "GpuBadChannelMask",
        "Masks whole frequency channels. A port of rf_pipelines::badchannel_mask, which the old\n"
        "CHIME FRB search used at the start of its RFI chain to remove channels known in\n"
        "advance to be bad.\n"
        "\n"
        "As in the old transform, the channels are given as a list of (lo, hi) frequency ranges\n"
        "in MHz, together with the band ``freq_range`` that the channels span, channel 0 at the\n"
        "top. The constructor converts them to a per-channel ``keep`` array with the old code's\n"
        "arithmetic, including its quirks; ``badchannel_keep()`` is the python transcription of\n"
        "that arithmetic, and its docstring states the rule.\n"
        "\n"
        "The channels are those of the RFI mask (``nfreq_rfi`` of them), not of the intensity.\n"
        "If the mask is coarser, then a mask channel that is only partly inside a range is\n"
        "masked in full. The kernel writes only the masked channels, so its cost is proportional\n"
        "to their number.\n"
        "\n"
        "launch() modifies ``rfi_mask`` only; ``intensity`` is checked and never touched.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``,\n"
        "  ``mask_ranges``, ``freq_range``, ``warps_per_block`` -- the constructor arguments;\n"
        "  ``nt_padded`` -- the arrays' time length.\n"
        "- ``nmasked`` (int) -- number of masked channels of the RFI mask.\n"
        "- ``keep`` (cupy uint8 array, shape (nfreq_rfi,)) -- 1 = keep, 0 = mask.\n")

        .def(py::init<long, long, long, long, long, const std::vector<std::pair<double,double>> &,
                      std::pair<double,double>, long>(),
            py::arg("nbeams"), py::arg("nfreq"), py::arg("nfreq_rfi"), py::arg("nt_unpadded"),
            py::arg("nt_postpadding"), py::arg("mask_ranges"), py::arg("freq_range"),
            py::arg("warps_per_block") = 4,
            py::call_guard<py::gil_scoped_release>(),   // copies 'keep' to the GPU; pure C++
            "Create a GpuBadChannelMask.\n"
            "\n"
            "Args:\n"
            "    nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding: the geometry launch() will\n"
            "        be given (see GpuTransform). The channels are masked over all nt_padded\n"
            "        samples.\n"
            "    mask_ranges: sequence of (lo, hi) pairs in MHz, each with lo < hi, in any\n"
            "        order; overlaps are fine.\n"
            "    freq_range: (lo, hi) of the band in MHz; (400, 800) for CHIME.\n"
            "    warps_per_block: performance knob, 4, 8, 16 or 32; must not change the\n"
            "        result. See time_selected().\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on a geometry that GpuTransform refuses; a range with lo >= hi, or\n"
            "        one lying entirely outside the band or strictly covering it (to mask every\n"
            "        channel, pass the band itself); freq_range with lo >= hi; or an\n"
            "        unsupported warps_per_block.")

        .def_readonly("mask_ranges", &GpuBadChannelMask::mask_ranges)
        .def_readonly("freq_range", &GpuBadChannelMask::freq_range)
        .def_readonly("warps_per_block", &GpuBadChannelMask::warps_per_block)
        .def_readonly("nmasked", &GpuBadChannelMask::nmasked)
        .def_readonly("keep", &GpuBadChannelMask::keep)

        .def_static("time_selected", &GpuBadChannelMask::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks at the production array size, for masks from one channel to\n"
            "all of them (called via 'python -m pirate_frb time --cfrb')")

        ;

    // ChimeDequantizationKernel: Python injections in ChimeDequantizationKernel.py:
    //   - launch: converts stream=None to the current cupy stream
    py::class_<ChimeDequantizationKernel>(m, "ChimeDequantizationKernel",
        "Turns one AssembledChunk's raw arrays into the (intensity, rfi_mask) pair the ported\n"
        "RFI chain runs on, on the GPU::\n"
        "\n"
        "    intensity[f,t] = (scales[ifc,itc] * scale) * data[f,t] + (offsets[ifc,itc] * scale)\n"
        "\n"
        "where ``ifc = f/nupfreq`` and ``itc = t/16``. ``scale`` is the CHIME L1 server's\n"
        "``intensity_prescale`` (1e-4 in production), applied as its decode applied it: the two\n"
        "products are rounded to float32 first, then one fused multiply-add. With scale = 1 the\n"
        "products are exact.\n"
        "\n"
        "The RFI mask has one bit per (coarse channel, time sample), in the format of\n"
        ":func:`~pirate_frb.chimefrb.utils.pack_rfi_mask`. A sample is masked if the data are 0 or\n"
        "255 (the values that mean \"missing\") in ANY fine channel of the coarse channel. The\n"
        "intensity does not depend on this: every sample gets its decoded value.\n"
        "\n"
        "This is the GPU version of :meth:`AssembledChunk.decode_intensity` with\n"
        "``apply_rfimask=False``, and agrees with it BIT FOR BIT. The RFI mask that a data file\n"
        "carries is not used; a caller who wants it can AND it with the output mask, since the\n"
        "two have the same layout when the file's ``nrfifreq`` equals ``nfreq_coarse`` (as in\n"
        "every file we have). Note the class name:\n"
        "``pirate_frb.kernels.GpuDequantizationKernel`` is a different operation on a different\n"
        "data format.\n"
        "\n"
        "Constructor::\n"
        "\n"
        "    ChimeDequantizationKernel(nfreq, nt, nfreq_coarse, nt_coarse, warps_per_block=32)\n"
        "\n"
        "The kernel does NOT copy anything to the GPU -- its inputs are cupy arrays, and\n"
        "getting a chunk there is the caller's job.")

        .def(py::init<long, long, long, long, long>(),
            py::arg("nfreq"), py::arg("nt"), py::arg("nfreq_coarse"), py::arg("nt_coarse"),
            py::arg("warps_per_block") = 32,
            "Create a ChimeDequantizationKernel.\n"
            "\n"
            "Args:\n"
            "    nfreq: fine frequency channels\n"
            "    nt: time samples, which must equal 16*nt_coarse, and be a multiple of 32\n"
            "    nfreq_coarse: coarse channels, one (scale, offset) row and one mask channel\n"
            "        each; must divide nfreq\n"
            "    nt_coarse: (scale, offset) columns\n"
            "    warps_per_block: performance knob, 4/8/16/32. Must not change the result.\n"
            "        See time_selected().\n"
            "\n"
            "The nt == 16*nt_coarse rule is nt_per_packet == 16, which this kernel requires\n"
            "and every file we have satisfies (AssembledChunk's parser accepts any value;\n"
            "only the kernels are specialized).\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on non-positive geometry, nfreq_coarse not dividing nfreq,\n"
            "        nt != 16*nt_coarse, nt not a multiple of 32, or an unsupported warps_per_block.")

        .def_readonly("nfreq", &ChimeDequantizationKernel::nfreq, "Fine frequency channels")
        .def_readonly("nt", &ChimeDequantizationKernel::nt, "Time samples, == 16*nt_coarse")
        .def_readonly("nfreq_coarse", &ChimeDequantizationKernel::nfreq_coarse,
            "Coarse channels: one (scale, offset) row and one mask channel each")
        .def_readonly("nt_coarse", &ChimeDequantizationKernel::nt_coarse,
            "(scale, offset) columns, == nt/16")
        .def_readonly("nupfreq", &ChimeDequantizationKernel::nupfreq,
            "Fine channels per coarse channel, == nfreq/nfreq_coarse")
        .def_readonly("warps_per_block", &ChimeDequantizationKernel::warps_per_block,
            "Performance knob for the kernel (4, 8, 16 or 32)")

        .def_static("time_selected", &ChimeDequantizationKernel::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks at the production CHIME geometry (called via\n"
            "'python -m pirate_frb time --cfrb')")

        .def("launch",
            [](const ChimeDequantizationKernel &self, Array<float> &intensity, Array<uint> &rfi_mask,
               const Array<float> &scales, const Array<float> &offsets, const Array<uint8_t> &data,
               float scale, uintptr_t stream_ptr) {
                cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                self.launch(intensity, rfi_mask, scales, offsets, data, scale, stream);
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("scales"), py::arg("offsets"),
            py::arg("data"), py::arg("scale"), py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>(),   // async launch; body is pure C++
            "GPU kernel launch (async, does not sync stream). The injected launch() in\n"
            "ChimeDequantizationKernel.py documents the arguments, and replaces 'stream_ptr' by\n"
            "'stream'.")
        ;

    // BonsaiMaskFillingKernel: Python injections in BonsaiMaskFillingKernel.py:
    //   - launch: converts stream=None to the current cupy stream, and V=None, W=None to empty arrays
    //   - make_state: allocates a zeroed state array
    //   - from_timescales: classmethod, computes the parameters from bonsai's timescales
    py::class_<BonsaiMaskFillingKernel>(m, "BonsaiMaskFillingKernel",
        "Bonsai's mask filler, the last step before tree gridding: turns an (intensity, rfi_mask)\n"
        "pair into the one array that is dedispersed, on the GPU. In a chain, the transform\n"
        ":class:`BonsaiMaskFiller` runs it in place. A port of\n"
        "``rf_kernels::online_mask_filler``, in the form bonsai uses it.\n"
        "\n"
        "For each frequency channel independently, it estimates the variance of the unmasked\n"
        "data, replaces masked samples by noise of that variance, and multiplies by a slowly\n"
        "varying weight.\n"
        "\n"
        "Constructor (or :meth:`from_timescales`)::\n"
        "\n"
        "    BonsaiMaskFillingKernel(nfreq, nfreq_rfi, nt, var_weight, w_clamp, seed, warps_per_block=32)\n"
        "\n"
        "Time is processed in order, in blocks of 32 samples. Each channel has a state, with\n"
        "three numbers: V (running variance), D (the denominator of the running variance), and\n"
        "W (running weight), all zero at the start of a stream. For a block with intensities\n"
        "``I[t]``::\n"
        "\n"
        "    wbar = (number of good samples) / 32\n"
        "    a = (1 - var_weight) * D\n"
        "    b = var_weight * wbar\n"
        "\n"
        "    V <- (a*V + b*v) / (a+b),  where v = (mean of I[t]^2 over the good samples)  [unless b=0]\n"
        "    D <- a+b\n"
        "    W <- wbar, but changing by at most w_clamp\n"
        "\n"
        "    out[t] = W * I[t]              at a good sample\n"
        "           = W * sqrt(3V) * u[t]   at a masked sample, with u[t] uniform on (-1,1)\n"
        "\n"
        "Notes:\n"
        "\n"
        "- The kernel itself is stateless: the caller owns the state array, see\n"
        "  :meth:`make_state`.\n"
        "- The RFI mask can be coarser in frequency than the intensity (``nfreq_rfi`` channels).\n"
        "  The state and the random numbers are per channel of the intensity.\n"
        "- The mean of the intensity is assumed to be zero, which is what the detrenders at the\n"
        "  end of the chain are for.\n"
        "- The intensity of a masked sample has no effect, and may be NaN or inf. A NaN or inf at\n"
        "  a good sample propagates into V, and stays.\n"
        "- Random numbers are a function of (seed, beam_id, channel, absolute time sample). So\n"
        "  the output is reproducible, and does not depend on how the data are split into\n"
        "  launches.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nfreq``, ``nfreq_rfi`` (int) -- frequency channels of the intensity and of the mask.\n"
        "- ``nt`` (int) -- time samples per launch, a multiple of 128.\n"
        "- ``var_weight``, ``w_clamp`` (float) -- see formulas above.\n"
        "- ``seed`` (int) -- 64 bits, selects random numbers.\n"
        "- ``warps_per_block`` (int) -- performance knob (4, 8, 16 or 32).")

        .def(py::init<long, long, long, double, double, uint64_t, long>(),
            py::arg("nfreq"), py::arg("nfreq_rfi"), py::arg("nt"), py::arg("var_weight"), py::arg("w_clamp"),
            py::arg("seed"), py::arg("warps_per_block") = 32,
            "Create a BonsaiMaskFillingKernel. See also :meth:`from_timescales`.\n"
            "\n"
            "Args:\n"
            "    nfreq: frequency channels of the intensity\n"
            "    nfreq_rfi: frequency channels of the RFI mask, a divisor of nfreq\n"
            "    nt: time samples per launch, which must be a multiple of 128\n"
            "    var_weight: see the formulas in the class docstring. Must be > 0 and < 0.2.\n"
            "    w_clamp: see the formulas in the class docstring. Must be > 0.\n"
            "    seed: selects random numbers (64 bits)\n"
            "    warps_per_block: performance knob, 4/8/16/32. Does not change the result.\n"
            "        See time_selected().\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: if an argument is invalid.")

        .def_readonly("nfreq", &BonsaiMaskFillingKernel::nfreq)
        .def_readonly("nfreq_rfi", &BonsaiMaskFillingKernel::nfreq_rfi)
        .def_readonly("nt", &BonsaiMaskFillingKernel::nt)
        .def_readonly("var_weight", &BonsaiMaskFillingKernel::var_weight)
        .def_readonly("w_clamp", &BonsaiMaskFillingKernel::w_clamp)
        .def_readonly("seed", &BonsaiMaskFillingKernel::seed)
        .def_readonly("warps_per_block", &BonsaiMaskFillingKernel::warps_per_block)

        .def_static("time_selected", &BonsaiMaskFillingKernel::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks at the production CHIME geometry (called via\n"
            "'python -m pirate_frb time --cfrb')")

        .def("launch",
            [](const BonsaiMaskFillingKernel &self, Array<float> &out, Array<float> &state,
               const Array<float> &intensity, const Array<uint> &rfi_mask, long beam_id, long t0,
               uintptr_t stream_ptr, const Array<float> &V, const Array<float> &W) {
                cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
                self.launch(out, state, intensity, rfi_mask, beam_id, t0, stream, V, W);
            },
            py::arg("out"), py::arg("state"), py::arg("intensity"), py::arg("rfi_mask"),
            py::arg("beam_id"), py::arg("t0"), py::arg("stream_ptr"), py::arg("V"), py::arg("W"),
            py::call_guard<py::gil_scoped_release>(),   // async launch; body is pure C++
            "GPU kernel launch (async, does not sync stream). The injected launch() in\n"
            "BonsaiMaskFillingKernel.py documents the arguments, and replaces 'stream_ptr' by\n"
            "'stream'.")
        ;

    // The two kernels of the python transform AspirationalSnrmapWeights (pirate_frb/chimefrb/AspirationalSnrmapWeights.py), the
    // only user. Not re-exported by the python package.
    m.def("launch_sweep_sums",
        [](Array<float> &sums, const Array<float> &ring, long nt_step, long ring_pos, long nring_new, long tout0, long dtout,
           long delay0, long ddelay, long ngroups, long nsegments, const Array<int> &n_to_flo, const Array<int> &n_to_fhi,
           uintptr_t stream_ptr) {
            cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
            launch_sweep_sums(sums, ring, nt_step, ring_pos, nring_new, tout0, dtout, delay0, ddelay, ngroups, nsegments,
                              n_to_flo, n_to_fhi, stream);
        },
        py::arg("sums"), py::arg("ring"), py::kw_only(), py::arg("nt_step"), py::arg("ring_pos"), py::arg("nring_new"),
        py::arg("tout0"), py::arg("dtout"), py::arg("delay0"), py::arg("ddelay"), py::arg("ngroups"), py::arg("nsegments"),
        py::arg("n_to_flo"), py::arg("n_to_fhi"), py::arg("stream_ptr"),
        py::call_guard<py::gil_scoped_release>(),
        "Adds up a ring buffer of noise variances along the dispersion sweeps of one tree (async, does not sync\n"
        "stream). See include/pirate/chimefrb/SweepWeightKernels.hpp.");

    m.def("launch_sweep_weights",
        [](Array<float> &weights, const Array<float> &sums, const Array<float> &factors, const Array<float> &flat_variance,
           const Array<float> &loss, const Array<int> &first_cell, long icell, long ntout_step, double min_neff,
           uintptr_t stream_ptr) {
            cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
            launch_sweep_weights(weights, sums, factors, flat_variance, loss, first_cell, icell, ntout_step, min_neff, stream);
        },
        py::arg("weights"), py::arg("sums"), py::arg("factors"), py::arg("flat_variance"), py::arg("loss"), py::arg("first_cell"),
        py::kw_only(), py::arg("icell"), py::arg("ntout_step"), py::arg("min_neff"), py::arg("stream_ptr"),
        py::call_guard<py::gil_scoped_release>(),
        "Peak-finding weights of one tree, from the output of launch_sweep_sums() (async, does not sync stream).\n"
        "See include/pirate/chimefrb/SweepWeightKernels.hpp.");
}


}  // namespace pirate
