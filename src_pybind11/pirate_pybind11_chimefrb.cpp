// Python bindings for the chimefrb port (pirate_frb.chimefrb subpackage). C++ classes
// are defined in include/pirate/chimefrb/*.hpp; see pirate_pybind11.cpp for the main
// module.
//
// Most classes get a few more methods in python ("injections", see notes/pybind11.md): launch() with a default stream, the yaml
// methods of the transforms, conversions of arguments. For the transforms, and most kernels, they are in
// pirate_frb/vibe_coded/cpp_transforms.py. Three classes that are not transforms have a file of their own in pirate_frb/chimefrb/:
// MsgpackReader, ChimeDequantizationKernel and BonsaiMaskFillingKernel. The function joint_spline_fit() has a python wrapper, in
// JointSplineFit.py.
//
// Class docstrings are here (option 1 in notes/docstrings.md), except for those of PipelineTransform and MsgpackReader, which
// are in python (option 2).
//
// The numpy reference of a transform or kernel is in pirate_frb/chimefrb/Reference<ClassName>.py.

#define PY_ARRAY_UNIQUE_SYMBOL PyArray_API_pirate
#define NO_IMPORT_ARRAY  // Secondary file: don't call _import_array()
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <array>
#include <optional>
#include <pybind11/stl.h>
#include <ksgpu/pybind11.hpp>

#include "../include/pirate/vibe_coded/AspirationalVarianceEstimator.hpp"
#include "../include/pirate/chimefrb/BadChannelMask.hpp"
#include "../include/pirate/chimefrb/BonsaiMaskFiller.hpp"
#include "../include/pirate/chimefrb/BonsaiMaskFillingKernel.hpp"
#include "../include/pirate/vibe_coded/CautiousDetrender.hpp"
#include "../include/pirate/chimefrb/CautiousVarianceEstimator.hpp"
#include "../include/pirate/chimefrb/ChimeDequantizationKernel.hpp"
#include "../include/pirate/chimefrb/ClipperAxis.hpp"
#include "../include/pirate/chimefrb/ClipperBase.hpp"
#include "../include/pirate/chimefrb/IntensityClipper.hpp"
#include "../include/pirate/vibe_coded/JointDetrender.hpp"
#include "../include/pirate/vibe_coded/JointFitTransform.hpp"
#include "../include/pirate/vibe_coded/JointSplineFit.hpp"
#include "../include/pirate/chimefrb/MaskFillingJointDetrender.hpp"
#include "../include/pirate/chimefrb/MsgpackFile.hpp"
#include "../include/pirate/chimefrb/MsgpackReader.hpp"
#include "../include/pirate/vibe_coded/NestedBoxClipper.hpp"
#include "../include/pirate/vibe_coded/PipelineContext.hpp"
#include "../include/pirate/chimefrb/PolynomialDetrender.hpp"
#include "../include/pirate/chimefrb/SplineDetrender.hpp"
#include "../include/pirate/chimefrb/StdDevClipper.hpp"
#include "../include/pirate/vibe_coded/SweepWeightKernels.hpp"
#include "../include/pirate/vibe_coded/PipelineTransform.hpp"
#include "../include/pirate/vibe_coded/WiDownsamplingKernel.hpp"
#include "../include/pirate/vibe_coded/WrmsKernel.hpp"
#include "../include/pirate/DedispersionConfig.hpp"
#include "../include/pirate/DedispersionPlan.hpp"
#include "../include/pirate/SlabAllocator.hpp"

using namespace std;
using namespace ksgpu;
using namespace pirate::chimefrb;
using namespace pirate::vibe_coded;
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


// Guard for the four array attributes, which are empty after a metadata-only read. Left as
// plain def_readonly, such an attribute would fail inside the ksgpu caster, whose message
// ("Converting zero-dimensional C++ arrays to python is currently not allowed") names
// neither the attribute nor the flag that explains it.
static void _check_arrays_read(const MsgpackFile &self, const char *name)
{
    if (self.metadata_only)
        throw std::runtime_error("MsgpackFile." + std::string(name) + ": this file was read"
                                 " with metadata_only=True, so it has the scalar metadata but"
                                 " none of the arrays. Re-read the file with metadata_only=False"
                                 " (the default) if you need them.");
}


// Helper for the two decode bindings: use the caller's 'out' array if there is one,
// otherwise allocate a fresh (nfreq, nt) float32 array.
static Array<float> _decode_dst(const MsgpackFile &self, optional<Array<float>> &out)
{
    if (out)
        return *out;
    return Array<float> ({self.nfreq(), self.nt()}, af_uhost);
}


// For .def_property_readonly(): the getter of a member of a transform which is only known after PipelineTransform::initialize(), and
// has a meaningless value before. The getter throws an exception then.
template<typename C, typename T>
static auto _late(const std::string &name, T C::*member)
{
    return [name, member](const C &self) -> T {
        if (!self.dedispersion_plan)
            throw std::runtime_error(self.class_name + "." + name + " is only known after the transform has been initialized, by constructing"
                                     " a PipelineContext from it (or from the chain that contains it)");
        return self.*member;
    };
}


// PyPipelineTransform: the python side of PipelineTransform (a pybind11 "trampoline"). When a
// python class subclasses PipelineTransform, pybind11 constructs this class in its place, so
// that the virtual methods launch_checked() and initialize_checked() reach the python subclass.
struct PyPipelineTransform : public PipelineTransform
{
    using PipelineTransform::PipelineTransform;

    // Called by PipelineTransform::launch() after the argument checks. Hands everything to ONE python method,
    // PythonTransform._dispatch_launch_checked() (pirate_frb/vibe_coded/PythonTransform.py),
    // which makes the stream current and calls the subclass's launch_checked(intensity,
    // rfi_mask, ctx). Keeping that handling in python keeps it readable from python. A python class that
    // subclasses PipelineTransform directly, rather than PythonTransform, has no such method, and its first
    // launch() is refused here.
    //
    // The arrays reach python as new cupy objects on the caller's memory (the ksgpu caster's
    // DLPack export), so in-place writes in launch_checked() land in the caller's arrays. The context is
    // the caller's python object.
    void launch_checked(Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
                        cudaStream_t stream) const override
    {
        py::gil_scoped_acquire gil;   // launch() is bound with the GIL released

        py::function f = py::get_override(static_cast<const PipelineTransform *>(this),
                                          "_dispatch_launch_checked");
        if (!f)
            throw std::runtime_error(class_name + ": a transform written in python must derive from"
                                     " PythonTransform (pirate_frb.chimefrb), not from"
                                     " PipelineTransform directly; see PythonTransform.py");

        f(intensity, rfi_mask, py::cast(&ctx, py::return_value_policy::reference), reinterpret_cast<uintptr_t>(stream));
    }

    // Called by PipelineTransform::initialize(). A python class that needs nothing from this stage doesn't define this
    // method, and then the C++ default is called.
    //
    // The context is passed by reference: with the default policy, python would get a copy of it (or an
    // error, since PipelineContext is noncopyable), and the declarations would be lost. While its constructor
    // runs, the context has no python object yet. So the python method gets a temporary one, which doesn't own
    // the context, and must not be kept.
    void initialize_checked(PipelineContext &ctx) override
    {
        py::gil_scoped_acquire gil;

        py::function f = py::get_override(static_cast<const PipelineTransform *>(this), "initialize_checked");
        if (f)
            f(py::cast(&ctx, py::return_value_policy::reference));
        else
            PipelineTransform::initialize_checked(ctx);
    }
};


void register_chimefrb_bindings(pybind11::module &m)
{
    py::class_<MsgpackFile, std::shared_ptr<MsgpackFile>>(m, "MsgpackFile",
        "One data file written by the old CHIME FRB search, in the format ch_frb_io calls\n"
        "\"assembled_chunk in msgpack format\".\n"
        "\n"
        "Read one with :meth:`read`, then call :meth:`decode_intensity` to get\n"
        "physical units::\n"
        "\n"
        "    file = chimefrb.MsgpackFile.read('chunk_01060317.msg')\n"
        "    intensity = file.decode_intensity(apply_rfimask=False)   # (nfreq, nt) float32\n"
        "\n"
        "Only uncompressed, format-version-2 files are supported; anything else raises.\n"
        "\n"
        "The ``data``, ``scales``, ``offsets`` and ``rfi_mask`` attributes are zero-copy\n"
        "numpy views into one buffer owned by the MsgpackFile. They stay valid for as long as the\n"
        "arrays themselves are alive -- no context manager is needed.\n"
        "\n"
        "A file read with ``metadata_only=True`` has every scalar attribute but none of the\n"
        "arrays: those four attributes raise, as do :meth:`decode_intensity` and\n"
        ":meth:`decode_weights`. Such a read is ~30x cheaper (four small reads instead of\n"
        "17 MB) and validates the file just as thoroughly, which makes it the cheap way to\n"
        "survey an acquisition. :meth:`read` releases the GIL, so a\n"
        "``concurrent.futures.ThreadPoolExecutor`` parallelizes such a scan.")

        .def_static("read", &MsgpackFile::read,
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
            "If 'allocator' is given, the MsgpackFile's buffer comes from it. Note a SlabAllocator\n"
            "serves a single slab size, so all files sharing one allocator must have identical\n"
            "parameters. Without one, the buffer is UNPINNED host memory, so a copy of the\n"
            "arrays to the GPU is staged by the CUDA runtime; the simplest way to get pinned\n"
            "memory (and DMA copies) is a dummy-mode allocator, SlabAllocator('af_rhost'),\n"
            "which hands out fresh page-locked memory per file and never blocks.")

        // A docstring even though the meaning is obvious: sphinx autoclass uses ':members:'
        // without ':undoc-members:', so an undocumented property does not appear in the docs.
        .def_readonly("filename", &MsgpackFile::filename,
            "The name of the file, as passed to read().")
        .def_readonly("metadata_only", &MsgpackFile::metadata_only,
            "True if this file was read with read(metadata_only=True), so it has the\n"
            "scalar metadata but none of the arrays.")

        .def_readonly("version", &MsgpackFile::version, "msgpack format version (always 2).")
        .def_readonly("compression", &MsgpackFile::compression,
            "Compression flag from the file header (always 0; compressed files are rejected).")
        .def_readonly("beam_id", &MsgpackFile::beam_id)
        .def_readonly("binning", &MsgpackFile::binning,
            "Downsampling level in the telescoping ring buffer: 1, 2, 4, ...")
        .def_readonly("nupfreq", &MsgpackFile::nupfreq,
            "Upchannelization factor: fine frequency channels per coarse channel.")
        .def_readonly("nt_per_packet", &MsgpackFile::nt_per_packet,
            "Time samples sharing one (scale, offset) pair.")
        .def_readonly("fpga_counts_per_sample", &MsgpackFile::fpga_counts_per_sample)
        .def_readonly("nt_coarse", &MsgpackFile::nt_coarse)
        .def_readonly("nscales", &MsgpackFile::nscales)
        .def_readonly("ndata", &MsgpackFile::ndata)
        .def_readonly("nrfifreq", &MsgpackFile::nrfifreq,
            "Frequency resolution of the RFI chain, which is coarser than nfreq. Zero if the\n"
            "file carries no RFI mask.")
        .def_readonly("fpga_begin", &MsgpackFile::fpga_begin)
        .def_readonly("fpga_end", &MsgpackFile::fpga_end)
        .def_readonly("frame0_nano", &MsgpackFile::frame0_nano,
            "ctime in nanoseconds of FPGA count zero.")
        .def_readonly("has_rfi_mask", &MsgpackFile::has_rfi_mask)
        .def_readonly("nfreq_coarse", &MsgpackFile::nfreq_coarse,
            "Coarse frequency channels. Not stored in the file: derived as nscales/nt_coarse.")
        .def_readonly("nt_per_file", &MsgpackFile::nt_per_file,
            "Time samples per file. This number is not stored in the file: it is derived as\n"
            "nt_coarse*nt_per_packet.")

        .def_property_readonly("nfreq", &MsgpackFile::nfreq,
            "Fine frequency channels, nfreq_coarse*nupfreq. Channel 0 is the HIGHEST radio\n"
            "frequency (800 MHz), decreasing to 400 MHz. This is the opposite of pirate's\n"
            "convention outside pirate_frb.chimefrb (e.g. in AssembledFrame).")
        .def_property_readonly("nt", &MsgpackFile::nt, "Time samples; same as nt_per_file.")

        // The four arrays go through _check_arrays_read() (see its comment), so that a
        // metadata-only MsgpackFile raises a message that says so.
        .def_property_readonly("data",
            [](const MsgpackFile &self) {
                _check_arrays_read(self, "data");
                return self.data;
            },
            "Raw uint8 data, shape (nfreq, nt). Most callers want decode_intensity() instead.")
        .def_property_readonly("scales",
            [](const MsgpackFile &self) {
                _check_arrays_read(self, "scales");
                return self.scales;
            },
            "float32 array of shape (nfreq_coarse, nt_coarse).")
        .def_property_readonly("offsets",
            [](const MsgpackFile &self) {
                _check_arrays_read(self, "offsets");
                return self.offsets;
            },
            "float32 array of shape (nfreq_coarse, nt_coarse).")
        // Returns None rather than an empty array when the file carried no mask: ksgpu's
        // type_caster has no numpy representation for a null-pointer Array.
        .def_property_readonly("rfi_mask",
            [](const MsgpackFile &self) -> py::object {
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
            [](const MsgpackFile &self, bool apply_rfimask, optional<Array<float>> out, float scale) {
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
            [](const MsgpackFile &self, bool apply_rfimask, optional<Array<float>> out) {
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

        .def("time_reversed", &MsgpackFile::time_reversed, py::arg("fpga_begin"),
            py::call_guard<py::gil_scoped_release>(),
            "A new MsgpackFile: this one with time reversed, starting at 'fpga_begin'. A way to play\n"
            "data backwards through code that only goes forwards (ChimeOfflineDedisperser's\n"
            "prelude).\n"
            "\n"
            "data and the bit-packed rfi_mask are reversed along time, and so are scales and\n"
            "offsets along theirs (a packet's samples share one scale and offset), so decoding\n"
            "the new object gives this one's decoding reversed in time, bit for bit. fpga_begin\n"
            "is the argument, which must be a multiple of fpga_counts_per_sample, and\n"
            "fpga_end - fpga_begin is unchanged. is_time_reversed is flipped, so that reversing\n"
            "twice, with the original fpga_begin, gives back the original. Everything else is\n"
            "copied, including filename, so that an error message names the real file.\n"
            "\n"
            "The new object has its own buffer, in unpinned host memory. Raises if this one was\n"
            "read with metadata_only=True.")
        .def_readonly("is_time_reversed", &MsgpackFile::is_time_reversed,
            "True for an object made by time_reversed() (from one that was not itself\n"
            "reversed): its arrays run backwards in time relative to the file.")

        // Names the file and whether its arrays were read -- the other attributes
        // say nothing about either -- and whether it was reversed, which would otherwise
        // look like the file itself.
        .def("__repr__",
            [](const MsgpackFile &self) {
                return "MsgpackFile('" + self.filename + "', metadata_only="
                       + (self.metadata_only ? "True" : "False")
                       + (self.is_time_reversed ? ", time_reversed=True" : "") + ")";
            })
        ;

    // MsgpackReader: no class docstring here -- it lives in the injector,
    // pirate_frb/chimefrb/MsgpackReader.py (option 2 in notes/docstrings.md), next
    // to the __iter__ and context-manager methods that are how python callers use this.
    // shared_ptr holder: it is a stoppable class (notes/stoppable_class.md).
    py::class_<MsgpackReader, std::shared_ptr<MsgpackReader>>(m, "MsgpackReader")
        .def(py::init<const std::vector<std::string> &, long, const std::shared_ptr<SlabAllocator> &>(),
            py::arg("filename_list"), py::arg("nthreads") = 4,
            py::arg("allocator") = std::shared_ptr<SlabAllocator>(),
            py::call_guard<py::gil_scoped_release>())

        .def_readonly("filenames", &MsgpackReader::filenames)
        .def_readonly("nfiles", &MsgpackReader::nfiles)
        .def_readonly("nthreads", &MsgpackReader::nthreads)
        .def_readonly("allocator", &MsgpackReader::allocator)

        // is_stopped is lock-protected, so it goes through the lock-taking getter rather
        // than def_readonly (notes/stoppable_class.md, "pybind11 bindings").
        .def_property_readonly("is_stopped", &MsgpackReader::get_is_stopped)

        // Releases the GIL: this blocks on the worker threads for as long as a file read
        // takes, and must not stall the caller's other python threads meanwhile.
        .def("get_file", &MsgpackReader::get_file,
            py::call_guard<py::gil_scoped_release>(),
            "The next file in ``filenames``, as a :class:`MsgpackFile`. Blocks until it\n"
            "has been read. Returns None at the end of the list, and after a clean stop().\n"
            "\n"
            "Raises whatever MsgpackFile.read() raised on that file, if it failed -- so the files\n"
            "before it are still delivered first, exactly as a serial loop would. The reader\n"
            "is stopped once that happens, and every later call raises the same error.")

        // A no-argument lambda, as everywhere else in the codebase: python has no way to
        // make a std::exception_ptr, so the only stop it can ask for is a clean one.
        .def("stop", [](const MsgpackReader &self) { self.stop(); },
            py::call_guard<py::gil_scoped_release>(),
            "Stop the reader, cleanly: get_file() returns None from now on, even if files\n"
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
            "    rfi_mask: shape (B, nfreq_coarse, T/32), uint32, fully contiguous, where nfreq_coarse\n"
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
        "is ``ctx[a]``, and has shape ``(nbeams, *a.shape_per_beam)``.\n"
        "\n"
        "A transform gets its PipelineArrays from the methods :meth:`PipelineTransform.create_array` and\n"
        ":meth:`PipelineTransform.attach_global`, and keeps them as attributes.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``is_global``, ``persistent`` (bool) -- see :class:`PipelineContext`.\n"
        "- ``dtype`` (numpy.dtype), ``shape_per_beam`` (tuple).\n"
        "- ``array_name`` (str), and ``class_name`` (str) -- the transform that created the array (or attached it, if\n"
        "  the creator is not known yet).\n"
        "- ``offset`` (int) -- in bytes, in the context's memory block for this kind of array.\n")

        .def_readonly("is_global", &PipelineArray<void>::is_global)
        .def_readonly("persistent", &PipelineArray<void>::persistent)
        .def_readonly("dtype", &PipelineArray<void>::dtype)
        .def_property_readonly("shape_per_beam", [](const PipelineArray<void> &self) { return py::tuple(py::cast(self.shape_per_beam)); })
        .def_readonly("array_name", &PipelineArray<void>::array_name)
        .def_readonly("class_name", &PipelineArray<void>::class_name)
        .def_readonly("offset", &PipelineArray<void>::offset)
        ;

    // PipelineContext: Python injections in cpp_transforms.py:
    //   - poison_for_test: converts stream=None to the current cupy stream
    //
    // The python name of operator[] is __getitem__. The constructor keeps the GIL, since it calls the
    // initialize_checked() of python transforms. The destructor waits for the GPU, so it releases the GIL: other threads can
    // continue, and a python callback that is queued on a stream can run.
    py::class_<PipelineContext>(m, "PipelineContext", py::release_gil_before_calling_cpp_dtor(),
        "Owns the GPU arrays of a chain of transforms, except the intensity and the RFI mask (which are\n"
        "arguments of :meth:`PipelineTransform.launch`). Each transform declares its arrays in ``initialize_checked()``\n"
        "(see :class:`PythonTransform`). Every array has a beam axis, and two independent properties, which the transform\n"
        "that creates it chooses (:meth:`PipelineTransform.create_array`):\n"
        "\n"
        "- ``is_global``: if False, then the array is private, i.e. only the transform that creates it can use it. If\n"
        "  True, then other transforms can attach it by its name (:meth:`PipelineTransform.attach_global`), and the\n"
        "  code that launches the chain can read it (:meth:`get_global`).\n"
        "- ``persistent``: if False, then the contents are undefined at the start of a launch. If True, then the array\n"
        "  is zero before the first chunk, and keeps its contents from one chunk to the next.\n"
        "\n"
        "A transform has no state of its own: what it remembers of earlier chunks is in persistent arrays.\n"
        "(:class:`PipelineTransform` has the two exceptions.)\n"
        "\n"
        "The four combinations:\n"
        "\n"
        "- private, not persistent: **scratch**, i.e. workspace. The transforms of a chain run one after another, and\n"
        "  share this memory.\n"
        "- private, persistent: **pstate**, for \"persistent state\".\n"
        "- global, not persistent: this is how a transform passes an array to later transforms. Its creator writes all\n"
        "  of it in every launch, and nobody else modifies it.\n"
        "- global, persistent: for feedback from a late step of the chain to an early step of the next chunk. Any\n"
        "  transform can attach it, before or after its creator, and read and write it. A reader sees what was written\n"
        "  last: if the writer is a later transform, then that was in the previous chunk.\n"
        "\n"
        "**Chunks and batches.** A *chunk* is the pipeline's unit of time: ``nt_unpadded`` new samples, which is\n"
        "``time_samples_per_chunk`` of the dedispersion config. The arrays also have the postpadding, which is not a part\n"
        "of the chunk (see :class:`PipelineTransform`).\n"
        "\n"
        "One chain processes all beams of a GPU, in batches. Each launch is for one chunk and one batch. These numbers\n"
        "are from the dedispersion config:\n"
        "\n"
        "- B = ``beams_per_batch``: beams in one launch, the length of the beam axis.\n"
        "- nbatches = ``beams_per_gpu / beams_per_batch``: launches per chunk.\n"
        "- S = ``num_active_batches``: how many batches can be in progress on the GPU at the same time.\n"
        "\n"
        "Launch n (n = 0, 1, 2, ...) is for chunk ``n // nbatches`` and batch ``n % nbatches``.\n"
        "\n"
        "The context keeps the batches apart. It has one copy of each persistent array for each batch, and S copies of all\n"
        "others. Launch n uses copy ``n % S``, its *slot*. During the launch, ``ctx[...]`` is the right copy, so a transform\n"
        "doesn't have to know about the batches.\n"
        "\n"
        "Usage::\n"
        "\n"
        "    chain = Pipeline(...)               # or any other PipelineTransform\n"
        "    ctx = PipelineContext(chain, plan)  # initializes all transforms, in order\n"
        "    ctx.allocate()\n"
        "\n"
        "    # The caller's arrays: one copy per slot. (With one batch, or one stream for all batches, one copy is enough.)\n"
        "    intensity = cp.empty((S, B, nfreq, nt_padded), dtype=cp.float32)\n"
        "    rfi_mask = cp.empty((S, B, nfreq_coarse, nt_padded // 32), dtype=cp.uint32)\n"
        "    streams = [cp.cuda.Stream() for _ in range(S)]\n"
        "\n"
        "    for n in range(nchunks * nbatches):\n"
        "        i = n % S\n"
        "        with streams[i]:\n"
        "            (ctx.ichunk, ctx.ibatch) = divmod(n, nbatches)\n"
        "            (ctx.beam_ids, ctx.t0) = ...        # the beams of this batch, and the time of the chunk\n"
        "            ...                                 # fill intensity[i] and rfi_mask[i]\n"
        "            chain.launch(intensity[i], rfi_mask[i], ctx)\n"
        "            a = ctx.get_global('name')          # this batch's results, valid until launch n+S\n"
        "\n"
        "The :class:`~pirate_frb.DedispersionPlan` ``plan`` also says what the data look like, see :class:`PipelineTransform`.\n"
        "\n"
        "**Rules for the launches.** If one is broken, then :meth:`PipelineTransform.launch` raises an exception:\n"
        "\n"
        "- The order is ``(ichunk, ibatch)`` = (0,0), (0,1), ..., (0,nbatches-1), (1,0), ... No batch is skipped or repeated.\n"
        "- Launch n is on the same CUDA stream as launch n-S. The usual choices are S streams in rotation, or one stream\n"
        "  for everything.\n"
        "- The beams of a batch don't change, and two batches have different beams. (This is checked if ``beam_ids`` is known.)\n"
        "- A transform can only be used in one context, and a context for one stream of chunks: to start again\n"
        "  from \"no history\", make a new chain and a new context.\n"
        "\n"
        "If ``launch()`` refuses a launch, since its arguments or the attributes of the context are wrong, then nothing has\n"
        "happened, and you can correct the mistake and launch again. But after an exception in the computation (i.e. in the\n"
        "``launch_checked()`` of a transform), the context can't be used any more. This includes the case that a transform needs\n"
        "``beam_ids`` or ``t0``, and they are unknown.\n"
        "\n"
        "**Reading the results.** ``ctx[a]`` is the array that the :class:`PipelineArray` ``a`` describes: a cupy array which\n"
        "is a view of the context's memory. After launch n, this and :meth:`get_global` return the arrays of this launch.\n"
        "(Before the first launch, they return the arrays of slot 0 and batch 0, e.g. to look at the shapes.) You can keep\n"
        "them, and read them on the stream of the launch, at any time before launch n+S. By the second rule above, this\n"
        "needs no synchronization. If you read them on another stream, then two waits are needed: that stream must wait for\n"
        "the launch, and the launch stream must wait for the reader, before launch n+S.\n"
        "\n"
        "There is one restriction. If nbatches is not a multiple of S, then the next launch for the same batch can be on\n"
        "another stream. Then it isn't safe to read persistent arrays, and ``ctx[a]`` and :meth:`get_global` raise an\n"
        "exception for them, except during a launch.\n"
        "\n"
        "**Your arrays.** ``launch()`` returns before the GPU has used ``intensity`` and ``rfi_mask``, and doesn't keep them alive.\n"
        "So wait for the GPU before you drop them, or cupy can give their memory to another array.\n"
        "\n"
        "One thread at a time may use the context.\n"
        "\n"
        "Attributes that are set before each launch, to tell the transforms about the chunk and the batch:\n"
        "\n"
        "- ``t0`` (int) -- absolute index (counted from FPGA count 0) of the time sample ``intensity[:,:,0]``;\n"
        "  -1 (the default) means unknown.\n"
        "- ``beam_ids`` (list of int) -- one per beam; empty (the default) means unknown. Assign a new list:\n"
        "  ``ctx.beam_ids.append(...)`` has no effect, since python gets a copy.\n"
        "- ``ichunk`` (int) -- number of the chunk, counted from the start of the stream: 0 (the default), 1, 2, ...\n"
        "- ``ibatch`` (int) -- number of the batch, from 0 (the default) to nbatches-1. These two must always be right.\n"
        "\n"
        "For ``initialize_checked()`` of a container, i.e. a transform that runs others (:class:`PipelineContainerBase`):\n"
        "\n"
        "- ``scratch_pos`` (int) -- where the next scratch array starts, in bytes. The elements of a container\n"
        "  run one after another, so they can use the same memory: the container saves the value before the\n"
        "  first element is initialized, and sets it again before each of the others.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``cuda_device_id`` (int) -- the CUDA device that was current at construction. The chain runs there.\n"
        "- ``is_allocated`` (bool).\n"
        "- ``scratch_nbytes``, ``persistent_nbytes``, ``global_nbytes`` (int) -- sizes of the memory blocks for ONE batch. The\n"
        "  second one has all persistent arrays, and the last one the globals that aren't persistent. :meth:`allocate` allocates\n"
        "  S, nbatches and S copies. The sizes can be used before.\n")

        // keep_alive<1,2>: the python object of the context keeps the chain. So the chain, which also has GPU memory, is destroyed after the
        // context's destructor has waited for the GPU.
        .def(py::init<PipelineTransform &, const std::shared_ptr<DedispersionPlan> &>(), py::arg("chain"), py::arg("plan").none(false),
            py::keep_alive<1, 2>(),
            "Initializes the chain (a :class:`PipelineTransform`) with a :class:`~pirate_frb.DedispersionPlan`, see\n"
            ":meth:`PipelineTransform.initialize`. The chain runs on the CUDA device that is current now. The context's own memory is\n"
            "not allocated yet.")

        .def("allocate", &PipelineContext::allocate, py::call_guard<py::gil_scoped_release>(),
            "Allocates the GPU memory, and zeroes the persistent arrays. To be called once, with ``cuda_device_id`` as\n"
            "the current device. Waits for everything that is queued on the device, including what the transforms have uploaded in\n"
            "their initialization. So the first launch can be on any stream.")

        .def("__getitem__", [](const PipelineContext &self, const PipelineArray<void> &a) { return self[a]; }, py::arg("a"))
        .def("get_global", &PipelineContext::get_global<void>, py::arg("name"),
            "The global with this name, as a cupy array. Raises an exception if there is none.\n"
            "\n"
            "A global that is created inside an :class:`RfiMaskPipeline` is not visible, unless its creator exports\n"
            "it (:meth:`PipelineTransform.create_array`).")
        .def("has_global", &PipelineContext::has_global, py::arg("name"),
            "Whether there is a global with this name. Can be used before :meth:`allocate`.")

        .def("push_globals", &PipelineContext::push_globals,
            "For ``initialize_checked()`` of a container: until :meth:`pop_globals`, transforms have globals of their\n"
            "own. They can't see those that were created before, and what they create can't be seen afterwards\n"
            "(unless it is exported).")
        .def("pop_globals", &PipelineContext::pop_globals, "See :meth:`push_globals`.")

        .def("poison_for_test", [](PipelineContext &self, uintptr_t stream_ptr) {
                self.poison_for_test(reinterpret_cast<cudaStream_t>(stream_ptr));
            },
            py::arg("stream_ptr"), py::call_guard<py::gil_scoped_release>())

        .def_readwrite("t0", &PipelineContext::t0)
        .def_readwrite("beam_ids", &PipelineContext::beam_ids)
        .def_readwrite("ichunk", &PipelineContext::ichunk)
        .def_readwrite("ibatch", &PipelineContext::ibatch)
        .def_readwrite("scratch_pos", &PipelineContext::scratch_pos)
        .def_readonly("cuda_device_id", &PipelineContext::cuda_device_id)
        .def_property_readonly("is_allocated", &PipelineContext::is_allocated)
        .def_property_readonly("scratch_nbytes", &PipelineContext::scratch_nbytes)
        .def_property_readonly("persistent_nbytes", &PipelineContext::persistent_nbytes)
        .def_property_readonly("global_nbytes", &PipelineContext::global_nbytes)
        ;

    // PipelineTransform::Params: Python injections in cpp_transforms.py:
    //   - replace, __repr__
    //
    // Read-only, so that nobody can change the parameters of an existing transform.
    py::class_<PipelineTransform::Params>(m, "PipelineTransformParams",
        "The parameters that the transforms of a chain have in common, as far as they are known before the data. It is\n"
        "the first constructor argument of every transform (:class:`PipelineTransform`).\n"
        "\n"
        "For example, the transform that computes the weights of the search must know the splines of the detrender.\n"
        "If each had its own parameters, then a mismatch would give wrong weights. A parameter that only one\n"
        "transform needs is an ordinary constructor argument.\n"
        "\n"
        "Usually constructed by :meth:`Pipeline.read_yaml_file`, from the root of a pipeline file. By hand (all\n"
        "arguments are keyword-only)::\n"
        "\n"
        "    params = PipelineTransformParams(nt_unpadded=4096, nt_postpadding=1024, detrender_nt_node=512,\n"
        "                                     detrender_nfreq_intervals=6, seed=137)\n"
        "\n"
        "All transforms of a chain get the same parameters. What is known later (the number of beams, the frequency channels, the\n"
        "length of a time sample, the dedispersion plan) is an argument of :meth:`PipelineTransform.initialize`.\n"
        "\n"
        "**Required parameters:**\n"
        "\n"
        "- ``nt_unpadded``, ``nt_postpadding`` (int) -- time samples of a chunk, and samples after it that the chain also\n"
        "  sees (the postpadding). Multiples of 32. The second one can be 0.\n"
        "\n"
        "**Optional parameters.** A transform that needs one of them raises an exception in its constructor if it is\n"
        "missing:\n"
        "\n"
        "- ``detrender_nt_node``, ``detrender_nfreq_intervals`` (int) -- the splines that the chain's joint detrenders fit\n"
        "  (see :class:`JointFitTransform`): the time samples between the nodes of the splines in time, and the number of\n"
        "  intervals of the splines in frequency. Either both are given, or neither. 0 means \"not given\".\n"
        "- ``seed`` (int, 64 bits) -- selects the random numbers that replace masked samples. 0 means \"not given\".\n"
        "\n"
        "The attributes have the same names, and are read-only. :meth:`replace` makes a modified copy.\n")

        .def(py::init([](long nt_unpadded, long nt_postpadding, long detrender_nt_node, long detrender_nfreq_intervals, uint64_t seed) {
                PipelineTransform::Params p;
                p.nt_unpadded = nt_unpadded;
                p.nt_postpadding = nt_postpadding;
                p.detrender_nt_node = detrender_nt_node;
                p.detrender_nfreq_intervals = detrender_nfreq_intervals;
                p.seed = seed;
                return p;
            }),
            py::kw_only(), py::arg("nt_unpadded"), py::arg("nt_postpadding"),
            py::arg("detrender_nt_node") = 0, py::arg("detrender_nfreq_intervals") = 0, py::arg("seed") = 0,
            "See the class docstring. The values are checked later, by the constructors of the transforms.")

        .def_readonly("nt_unpadded", &PipelineTransform::Params::nt_unpadded)
        .def_readonly("nt_postpadding", &PipelineTransform::Params::nt_postpadding)
        .def_readonly("detrender_nt_node", &PipelineTransform::Params::detrender_nt_node)
        .def_readonly("detrender_nfreq_intervals", &PipelineTransform::Params::detrender_nfreq_intervals)
        .def_readonly("seed", &PipelineTransform::Params::seed)

        .def("get_seed", &PipelineTransform::Params::get_seed, py::arg("class_name"),
            "The seed. Raises RuntimeError if there is none.")
        .def("require_detrender", &PipelineTransform::Params::require_detrender, py::arg("class_name"),
            "Raises RuntimeError if the two ``detrender_*`` parameters are not given.")
        ;

    // PipelineTransform: the base class of every transform. Python injections in
    // pirate_frb/vibe_coded/cpp_transforms.py, which also carries the class docstring
    // (option 2 in notes/docstrings.md): launch() with stream=None, the
    // check_yaml_keys() classmethod, and __repr__. The python-only side is PythonTransform
    // (see the trampoline above).
    //
    py::class_<PipelineTransform, PyPipelineTransform>(m, "PipelineTransform")
        .def(py::init<const std::string &, const PipelineTransform::Params &>(), py::arg("class_name"), py::arg("params"),
            "The C++ constructor, called by PythonTransform.__init__() with the python class's\n"
            "name. Not for direct use: a bare PipelineTransform has no computation to launch.")

        .def_readonly("params", &PipelineTransform::params)
        .def_readonly("nt_unpadded", &PipelineTransform::nt_unpadded)
        .def_readonly("nt_postpadding", &PipelineTransform::nt_postpadding)
        .def_readonly("nt_padded", &PipelineTransform::nt_padded)

        .def_property_readonly("is_initialized", &PipelineTransform::is_initialized)

        // Known after initialize().
        .def_property_readonly("dedispersion_plan", _late("dedispersion_plan", &PipelineTransform::dedispersion_plan))
        .def_property_readonly("nbeams", _late("nbeams", &PipelineTransform::nbeams))
        .def_property_readonly("nbatches", _late("nbatches", &PipelineTransform::nbatches))
        .def_property_readonly("num_active_batches", _late("num_active_batches", &PipelineTransform::num_active_batches))
        .def_property_readonly("nfreq", _late("nfreq", &PipelineTransform::nfreq))
        .def_property_readonly("nfreq_coarse", _late("nfreq_coarse", &PipelineTransform::nfreq_coarse))
        .def_property_readonly("dt_sample", _late("dt_sample", &PipelineTransform::dt_sample))
        .def_property_readonly("freq_range", _late("freq_range", &PipelineTransform::freq_range))
        .def_property_readonly("cuda_device_id", _late("cuda_device_id", &PipelineTransform::cuda_device_id))

        // Not read-only, since python transforms set them.
        .def_readwrite("uses_dedispersion_weights", &PipelineTransform::uses_dedispersion_weights)
        .def_readwrite("uses_dedispersion_kernels", &PipelineTransform::uses_dedispersion_kernels)
        .def_property("prelude_timescale", _late("prelude_timescale", &PipelineTransform::prelude_timescale),
            [](PipelineTransform &self, double x) { self.prelude_timescale = x; })

        .def("launch",
            [](const PipelineTransform &self, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx,
               uintptr_t stream_ptr) {
                self.launch(intensity, rfi_mask, ctx, reinterpret_cast<cudaStream_t>(stream_ptr));
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("ctx"), py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>(),   // async launch; a python subclass re-acquires
            "The raw form of launch(), where stream_ptr is an integer. Python callers use the injected\n"
            "launch(intensity, rfi_mask, ctx, stream=None), which wraps this.")

        // Not called through these bindings for a chain's outermost transform (the PipelineContext constructor
        // is C++), but for the elements of the containers, which are python. It keeps the GIL, since it calls the
        // initialize_checked() of python transforms.
        .def("initialize", &PipelineTransform::initialize, py::arg("plan").none(false), py::arg("ctx"),
            "The second stage of the initialization, see the class docstring. To be called once: by the constructor of\n"
            ":class:`PipelineContext` for the outermost transform of a chain, and by ``initialize_checked()`` of a container for its\n"
            "elements.\n"
            "\n"
            "Checks the :class:`~pirate_frb.DedispersionPlan` ``plan``, sets the attributes that depend on it (``nbeams``, ``nfreq``, ...), then calls\n"
            ":meth:`initialize_checked`. Raises RuntimeError if there is no plan, if its config breaks one of the rules in the\n"
            "class docstring, if the plan doesn't have what ``uses_dedispersion_kernels`` says, or if the transform was\n"
            "initialized before. After an exception, the transform can't be used any more.")

        .def("initialize_checked", &PipelineTransform::initialize_checked, py::arg("ctx"),
            "The transform's own part of :meth:`initialize`, which calls it: computes what depends on the data, and declares the\n"
            "arrays that the transform needs in ``ctx``, a :class:`PipelineContext`. By default, it does nothing.")

        .def("require_full_resolution_mask", &PipelineTransform::require_full_resolution_mask,
            "For ``initialize_checked()``: raises RuntimeError if ``nfreq != nfreq_coarse``.")
        .def("require_single_batch", &PipelineTransform::require_single_batch,
            "For ``initialize_checked()`` of a transform that can't keep several batches of beams apart, e.g. since it has state outside\n"
            "of the :class:`PipelineContext`: raises RuntimeError if ``nbatches > 1``.")

        // The two flags are keyword-only in python, so that one can see in the call what they are.
        .def("create_array",
            [](PipelineTransform &self, PipelineContext &ctx, const std::string &name, const std::vector<long> &shape_per_beam, Dtype dtype,
               bool is_global, bool persistent, bool do_export) {
                return self.create_array(ctx, name, shape_per_beam, dtype, is_global, persistent, do_export);
            },
            py::arg("ctx"), py::arg("name"), py::arg("shape_per_beam"), py::arg("dtype"), py::kw_only(), py::arg("is_global"),
            py::arg("persistent"), py::arg("export") = false,
            "Declares an array of this transform, and returns a :class:`PipelineArray`. To be called from\n"
            "``initialize_checked()``, like :meth:`attach_global`. For example::\n"
            "\n"
            "    self.pa_avg = self.create_array(ctx, 'avg', (self.nfreq,), 'float32', is_global=False, persistent=True)\n"
            "\n"
            "- ``name``: must be unique among the private arrays of the transform (if ``is_global``: among the globals of the\n"
            "  pipeline).\n"
            "- ``shape_per_beam``: the shape without the beam axis. So ``ctx[a]`` has shape ``(nbeams, *shape_per_beam)``. An\n"
            "  empty tuple means one number per beam. Dimensions can be zero.\n"
            "- ``is_global``: whether other transforms can attach the array by its name, and the code that launches the chain can\n"
            "  read it.\n"
            "- ``persistent``: whether the array keeps its contents from one chunk to the next, and is zero before the first\n"
            "  chunk. See :class:`PipelineContext` for the four combinations of the two flags.\n"
            "- ``export``: only for a global. If True, then a transform inside an :class:`RfiMaskPipeline` creates the global in the\n"
            "  outermost pipeline. So the code that launches the chain can read it, and so can later transforms of the\n"
            "  outermost pipeline, but not those inside the RfiMaskPipeline.\n")
        .def("attach_global",
            [](PipelineTransform &self, PipelineContext &ctx, const std::string &name, const optional<std::vector<long>> &shape_per_beam,
               Dtype dtype, bool persistent) {
                return self.attach_global(ctx, name, shape_per_beam, dtype, persistent);
            },
            py::arg("ctx"), py::arg("name"), py::arg("shape_per_beam") = py::none(), py::arg("dtype") = py::none(), py::kw_only(),
            py::arg("persistent") = false,
            "Gives this transform access to a global that another transform of the same pipeline creates. Returns a\n"
            ":class:`PipelineArray`. All arguments must agree with those of the creator's :meth:`create_array`. This includes\n"
            "``persistent``, so that it is visible in both transforms.\n"
            "\n"
            "With ``persistent=False``, the creator must be an *earlier* transform, and this transform can only read the array. If the shape\n"
            "or the dtype is omitted, then any is accepted (see ``shape_per_beam`` and ``dtype`` of the PipelineArray that is\n"
            "returned).\n"
            "\n"
            "With ``persistent=True``, the creator can be an earlier or a later transform, and this transform can read and write the\n"
            "array. The shape and the dtype can't be omitted.")
        ;

    // GpuSplineDetrender: Python injections in cpp_transforms.py (the yaml
    // methods; see the top of this file).
    py::class_<GpuSplineDetrender, PipelineTransform>(m, "GpuSplineDetrender",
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
        "    GpuSplineDetrender(params, nbins, epsilon)\n"
        "\n"
        "This reproduces the old code's ESTIMATOR, including its bin geometry to the\n"
        "fraction of a channel, but not its arithmetic: the solve is equilibrated, and a\n"
        "masked channel contributes exactly zero even if its intensity is NaN. There\n"
        "is no mask expansion and no conditioning statistic. Validated against\n"
        ":class:`ReferenceSplineDetrender`, a transcription of the old code's own reference.\n"
        "\n"
        "Stateless: nothing is kept from one chunk to the next.\n"
        "\n"
        "launch() modifies ``intensity`` only; ``rfi_mask`` is read.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- see\n"
        "  :class:`PipelineTransform`.\n"
        "- ``nbins``, ``epsilon`` -- the constructor arguments.\n"
        "- ``N_phi`` (int) -- number of spline coefficients, 2*(nbins+1).\n"
        "- ``nfrange``, ``channels_per_range``, ``solve_threads`` -- launch geometry, known after the initialization;\n"
        "  of interest to timing runs only.\n")

        .def(py::init<const PipelineTransform::Params &, long, double>(),
            py::arg("params"), py::arg("nbins"), py::arg("epsilon"),
            "Create a GpuSplineDetrender.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`PipelineTransformParams`. All nt_padded samples are detrended alike.\n"
            "    nbins: equal bins; the spline is C^1 across bin edges.\n"
            "    epsilon: regularization strength (the production chain uses 3e-4).\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on a geometry that PipelineTransform refuses, nbins < 1, or epsilon <= 0. The initialization\n"
            "        raises it if nfreq < nbins.")

        .def_readonly("nbins", &GpuSplineDetrender::nbins)
        .def_readonly("epsilon", &GpuSplineDetrender::epsilon)
        .def_readonly("N_phi", &GpuSplineDetrender::N_phi)
        .def_property_readonly("nfrange", _late("nfrange", &GpuSplineDetrender::nfrange))
        .def_property_readonly("channels_per_range", _late("channels_per_range", &GpuSplineDetrender::channels_per_range))
        .def_property_readonly("solve_threads", _late("solve_threads", &GpuSplineDetrender::solve_threads))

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

    // The python function pirate_frb.vibe_coded.joint_spline_fit() (JointSplineFit.py) calls this, and has the docstring.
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

    // JointFitTransform: Python injections in cpp_transforms.py (the yaml methods, launch_timed() and launch_for_test()).
    py::class_<JointFitTransform, PipelineTransform>(m, "JointFitTransform",
        "Base class of the transforms that fit splines in time and in frequency together. It has what they share: the\n"
        "splines, the data before the chunk, the counters, and simulated noise. It can't be constructed on its own.\n"
        "\n"
        "**The fit.** The splines are cubic, with a continuous slope: in time, one for every channel, with a node every\n"
        "``nt_node`` samples; in frequency, one for every time sample, with ``nfreq_intervals`` equal intervals over the band. It is\n"
        "a least-squares fit to the good samples, with weights that the subclass chooses. A sample is *good* if the RFI mask keeps\n"
        "it, and its weight is not 0. Splines that the good samples hardly constrain (dead channels, long gaps) are left out. The fit\n"
        "is solved iteratively, and mostly in float32, so it is not exact. :func:`joint_spline_fit` makes the same fit for any array.\n"
        "The theory is in ``notes/tex_sections/detrending_joint_spline_fit.tex``.\n"
        "\n"
        "**The window** of the fit is the ``nt_node`` samples before the chunk (the \"lookback\"), then the chunk and its\n"
        "postpadding. The lookback is the raw input of the previous chunk, which is kept in pstate. So launches must be\n"
        "consecutive chunks of one stream (this can't be checked). At the start of a stream, the lookback counts as masked.\n"
        "\n"
        "**Failed fits.** A fit that the solver stops before it has converged is *flagged*. That is often harmless. It has *failed*\n"
        "if it is still far from the solution (``failed_residual`` in :class:`JointSplineFitSettings`), or if there is a NaN or an\n"
        "overflow. Then the chunk and its postpadding count as masked in this beam, and the next chunk gets no lookback. What the\n"
        "output is depends on the subclass. If the transform changes the intensity, then it also clears the RFI mask, so that later\n"
        "transforms know about it. (Nothing else changes the RFI mask.)\n"
        "\n"
        "**Simulated noise.** Some subclasses use random numbers. They have a ``seed``, and then ``launch()`` needs\n"
        "``ctx.beam_ids`` and ``ctx.t0``, a multiple of 128. There can be at most 64 beams. The noise is a function of (seed, beam id,\n"
        "channel, absolute time sample), the same one as in :class:`BonsaiMaskFiller`.\n"
        "\n"
        "**Geometry.** ``nfreq/nfreq_coarse`` is 16 or 1, and ``nfreq`` a multiple of 16. ``nfreq_intervals`` is 1 to 7, and at most\n"
        "``nfreq/16``. ``nt_node`` is 32, 64 or a multiple of 128. ``nt_unpadded`` and ``nt_postpadding`` are multiples of ``nt_node``,\n"
        "``nt_postpadding`` is at least ``nt_node``, and the window is at most ``15*nt_node`` samples long. With a seed,\n"
        "``nt_unpadded`` is also a multiple of 128.\n"
        "\n"
        "**Not reproducible bit for bit:** the fit adds floats in random order. Results can only be compared with tolerances.\n"
        "\n"
        "**Arguments of the constructors.** The first argument of every subclass is ``params`` (:class:`PipelineTransformParams`). It must\n"
        "have the splines: ``nt_node`` is ``params.detrender_nt_node``, and ``nfreq_intervals`` is ``params.detrender_nfreq_intervals``.\n"
        "So all transforms of a chain fit the same splines. The optional keyword ``settings`` (:class:`JointSplineFitSettings`) is for\n"
        "tests and studies, and not in the yaml form. The solver makes at most 16 iterations, unless the settings or the subclass say\n"
        "something else. A wrong argument is a RuntimeError, or a TypeError if it has the wrong type. The rules for ``nfreq`` are checked\n"
        "by the initialization.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nt_node``, ``nfreq_intervals`` (int) -- the splines, from ``params``; ``nt_window`` (int) -- the length of the window.\n"
        "- ``seed`` (int or None) -- of the simulated noise, from ``params``. None if the transform uses no noise.\n"
        "- ``settings`` (:class:`JointSplineFitSettings`) -- a copy. Its ``max_iterations`` is the limit in use, never 0.\n"
        "- ``pa_saved_look``, ``pa_saved_mask`` (:class:`PipelineArray`) -- the lookback in pstate: intensity, shape\n"
        "  (nbeams, nfreq, nt_node), and RFI mask, shape (nbeams, nfreq_coarse, nt_node//32).\n"
        "- ``pa_flag_counts``, ``pa_iteration_counts``, ``pa_failed_counts``, ``pa_limit_counts`` (:class:`PipelineArray`) -- counters in\n"
        "  pstate, shape (nbeams, number of joint fits per launch), int64: the fits that were flagged, the solver's iterations, the\n"
        "  fits that have failed, and those that reached the iteration limit. They are summed over all launches. For one chunk, take\n"
        "  the difference of ``ctx[t.pa_flag_counts]`` after and before the launch.\n")

        .def_readonly("nt_node", &JointFitTransform::nt_node)
        .def_readonly("nfreq_intervals", &JointFitTransform::nfreq_intervals)
        .def_readonly("nt_window", &JointFitTransform::nt_window)
        .def_readonly("seed", &JointFitTransform::seed)
        .def_property_readonly("settings", [](const JointFitTransform &self) { return JointSplineFitSettings(self.settings); })
        .def_property_readonly("pa_saved_look", [](const JointFitTransform &self) { return PipelineArray<void> (self.pa_saved_look); })
        .def_property_readonly("pa_saved_mask", [](const JointFitTransform &self) { return PipelineArray<void> (self.pa_saved_mask); })
        .def_property_readonly("pa_flag_counts", [](const JointFitTransform &self) { return PipelineArray<void> (self.pa_flag_counts); })
        .def_property_readonly("pa_iteration_counts", [](const JointFitTransform &self) { return PipelineArray<void> (self.pa_iteration_counts); })
        .def_property_readonly("pa_failed_counts", [](const JointFitTransform &self) { return PipelineArray<void> (self.pa_failed_counts); })
        .def_property_readonly("pa_limit_counts", [](const JointFitTransform &self) { return PipelineArray<void> (self.pa_limit_counts); })

        .def("launch_for_test",
            [](const JointFitTransform &self, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, uintptr_t stream_ptr,
               const Array<int> &force_fail) {
                return self.launch_for_test(intensity, rfi_mask, ctx, reinterpret_cast<cudaStream_t>(stream_ptr), force_fail);
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("ctx"), py::arg("stream_ptr"), py::arg("force_fail"),
            py::call_guard<py::gil_scoped_release>())

        .def("launch_timed",
            [](const JointFitTransform &self, Array<float> &intensity, Array<uint> &rfi_mask, PipelineContext &ctx, uintptr_t stream_ptr) {
                return self.launch_timed(intensity, rfi_mask, ctx, reinterpret_cast<cudaStream_t>(stream_ptr));
            },
            py::arg("intensity"), py::arg("rfi_mask"), py::arg("ctx"), py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>())
        ;

    // The subclasses of JointFitTransform. Python injections in cpp_transforms.py: only the names of the yaml keys.

    py::class_<JointDetrender, JointFitTransform>(m, "JointDetrender",
        "Subtracts a smooth baseline, a sum of splines in time and in frequency that are fitted together. It can use weights W.\n"
        ":class:`JointFitTransform` describes the fit, the state that it needs, and failed fits. It is usually an element of a\n"
        "pipeline file, and constructed by :class:`Pipeline`.\n"
        "\n"
        "**Without weights,** all good samples count the same in the fit. The output is the data minus the fit at good samples, and\n"
        "0 at the others. The noise under the mask can then be filled in by another transform.\n"
        "\n"
        "**With weights,** the output can be dedispersed as it is. W has one value for every channel and 32 samples. It says how\n"
        "much these data count in the search, and it can be anything: this class knows nothing about noise variances. W is used\n"
        "twice. In the fit, every good sample counts with weight W. And the residual is multiplied by W::\n"
        "\n"
        "    output = W * (data - fit)        at good samples with W > 0\n"
        "    output = 0                       at masked samples, and where W = 0\n"
        "\n"
        "**Why one W for both.** Then the output is orthogonal to every frequency spline, at every time sample and\n"
        "for any W. In particular, its sum over all channels is 0 (up to the accuracy of the fit). If the residual were multiplied\n"
        "by other weights than those of the fit, then a part of the baseline would be left in this sum.\n"
        "\n"
        ":class:`~pirate_frb.vibe_coded.ReferenceJointDetrender` defines the operation.\n"
        "\n"
        "**The global with the weights** comes from an earlier transform, for example :class:`AspirationalVarianceEstimator`. The\n"
        "argument ``weights`` is its name, or None. It has shape (nbeams, nfreq, (nt_node + nt_padded)//32), float32, finite and\n"
        ">= 0. It starts ``nt_node`` samples BEFORE the chunk, since the fit needs weights there: element [b,f,i] is for the samples\n"
        "``32*i - nt_node`` to ``32*i - nt_node + 31`` of the intensity. If it has another length, then the pipeline can't be\n"
        "built. W doesn't need to contain the RFI mask. A sample with W = 0 counts as masked, and can be NaN.\n"
        "\n"
        "**Few good channels.** The fit is less exact at times when only a small part of the band is good, or if many\n"
        "channels have long gaps. In our most difficult real data, the error is up to 2% of the noise in the sum over all channels.\n"
        "``notes/tex_sections/detrending_numerical_pitfalls.tex`` says what can go wrong, and ``pirate_frb cfrb fit_cases`` shows\n"
        "examples. With weights, the default iteration limit is 64, not 16.\n"
        "\n"
        "**Failed fits.** The output is 0.\n"
        "\n"
        "In a yaml file, the key is required::\n"
        "\n"
        "    class_name: JointDetrender\n"
        "    weights: W                 # the global with the weights. null = no weights\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- those of :class:`JointFitTransform`.\n"
        "- ``weights`` (str or None) -- the constructor argument.\n")

        .def(py::init<const PipelineTransform::Params &, const std::optional<std::string> &, const JointSplineFitSettings &>(),
            py::arg("params"), py::arg("weights") = py::none(), py::kw_only(), py::arg("settings") = dflt)

        .def_readonly("weights", &JointDetrender::weights)
        ;

    m.def("test_fit_window", &FitWindow::test, py::call_guard<py::gil_scoped_release>(),
        "Randomized unit test of the C++ class FitWindow, which makes the fits of every JointFitTransform\n"
        "(called via 'python -m pirate_frb test --cfrb')");

    py::class_<MaskFillingJointDetrender, JointFitTransform>(m, "MaskFillingJointDetrender",
        "Detrends the data and fills the RFI mask with noise, so that the statistics of the output do not depend on the mask.\n"
        "It takes the place of a detrender and a :class:`BonsaiMaskFiller`, before the dedisperser. It is usually an element of a\n"
        "pipeline file, and constructed by :class:`Pipeline`. :class:`JointFitTransform` describes the spline fits, the\n"
        "state that they need, and failed fits.\n"
        "\n"
        "**Why one transform for both.** Noise that is put under the mask after detrending has not gone through the detrender. So the\n"
        "variance of a dedispersed sum then depends on how much of it is masked. Here it does not. Per beam:\n"
        "\n"
        "1. Fit 1: a joint spline fit, with weight 1 at good samples. The next steps work on its residual.\n"
        "2. The running estimates of :class:`BonsaiMaskFillingKernel`, for every channel and 32 samples: a variance V, and a\n"
        "   weight W, which slowly follows the fraction of good samples.\n"
        "3. Fit 2: a joint fit with weight 1/Nhat at good samples. Here Nhat is V, or ``mask_fill_variance_floor`` times the median\n"
        "   of V over channels, if that is larger. Simulated noise is added to the data of this fit, but not to its\n"
        "   residual. It makes up for the variance that the fit removes. Good samples get the residual, masked samples get\n"
        "   noise of variance V.\n"
        "4. Fit 3: the time fit, then the frequency fit, with weights W and without the mask. The output is W times the residual.\n"
        "\n"
        ":class:`~pirate_frb.chimefrb.ReferenceMaskFillingJointDetrender` defines the operation. The output carries only the\n"
        "slowly varying weights W, never the mask.\n"
        "\n"
        "**The globals** ``V`` and ``W`` are as in :class:`BonsaiMaskFiller`: shape (nbeams, nfreq, nt_padded//32), with the values\n"
        "after each 32 samples of the intensity. ``W**2 * V`` is the predicted variance of each channel, without what fit 3 removes.\n"
        "\n"
        "**Start of a stream.** The output is 0 until a channel has an estimate, and W rises from 0 over ``reweighting_timescale``.\n"
        "\n"
        "**Failed fits.** Fits 1 and 2 can fail. Then the output is made of noise. It still has the right statistics, and W still\n"
        "varies slowly.\n"
        "\n"
        "**A limit.** The mask leaves no trace as long as fit 2 keeps every spline that fit 1 has removed. At a time sample\n"
        "where a frequency spline is right at the solver's cutoff for splines that the good samples hardly constrain, fit 1 can\n"
        "keep it and fit 2 drop it. The variance at that sample is then off. This takes very few good channels in some part\n"
        "of the band. Among 2.56 million samples of real CHIME masks, there was no such case.\n"
        "\n"
        "**Arguments.** The two timescales (in seconds) are those of BonsaiMaskFiller. The floor\n"
        "``mask_fill_variance_floor``, in (0, 1], keeps a channel with very little noise from dominating fit 2. Below\n"
        "about 0.003, some fits of heavily masked chunks need more than 16 iterations, and are flagged.\n"
        "\n"
        "The constructor argument ``params`` must have the splines and the seed. In a yaml file, every key is required::\n"
        "\n"
        "    class_name: MaskFillingJointDetrender\n"
        "    variance_timescale: 200.0\n"
        "    reweighting_timescale: 400.0\n"
        "    mask_fill_variance_floor: 0.02\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- those of :class:`JointFitTransform`. The counters have a column each for fits 1 and 2.\n"
        "- ``variance_timescale``, ``reweighting_timescale``, ``mask_fill_variance_floor`` -- the constructor arguments.\n"
        "- ``var_weight``, ``w_clamp`` -- the rates of step 2 (BonsaiMaskFiller has the formulas), known after the initialization.\n"
        "- ``pa_state`` (:class:`PipelineArray`) -- the pstate array (nbeams, 3, nfreq) with the state of step 2: V, its\n"
        "  denominator D, and W.\n"
        "- ``pa_floored_counts`` (:class:`PipelineArray`) -- a counter in pstate, shape (nbeams,), int64: the channels whose V is below\n"
        "  the floor at the end of the chunk, summed over all launches.\n")

        .def(py::init<const PipelineTransform::Params &, double, double, double, const JointSplineFitSettings &>(),
            py::arg("params"), py::arg("variance_timescale"), py::arg("reweighting_timescale"),
            py::arg("mask_fill_variance_floor"), py::kw_only(), py::arg("settings") = dflt)

        .def_readonly("variance_timescale", &MaskFillingJointDetrender::variance_timescale)
        .def_readonly("reweighting_timescale", &MaskFillingJointDetrender::reweighting_timescale)
        .def_readonly("mask_fill_variance_floor", &MaskFillingJointDetrender::mask_fill_variance_floor)
        .def_property_readonly("var_weight", _late("var_weight", &MaskFillingJointDetrender::var_weight))
        .def_property_readonly("w_clamp", _late("w_clamp", &MaskFillingJointDetrender::w_clamp))
        .def_property_readonly("pa_state", [](const MaskFillingJointDetrender &self) { return PipelineArray<void> (self.pa_state); })
        .def_property_readonly("pa_floored_counts", [](const MaskFillingJointDetrender &self) { return PipelineArray<void> (self.pa_floored_counts); })
        ;

    py::class_<CautiousVarianceEstimator, JointFitTransform>(m, "CautiousVarianceEstimator",
        "Estimates the noise variance V of every channel, every 32 samples, for a later transform that detrends the data.\n"
        "It creates the global ``V``, and doesn't change the intensity or the RFI mask. It is usually an element of a pipeline\n"
        "file, and constructed by :class:`Pipeline`. :class:`JointFitTransform` describes the spline fit, and the state\n"
        "that it needs. (:class:`ChimeVarianceEstimator` is something else: it is about the variance of the dedisperser's output.)\n"
        "\n"
        "Per beam:\n"
        "\n"
        "1. A joint spline fit, with weight 1 at good samples. It removes the baseline, which is much larger than the noise.\n"
        "2. The mean square of the residual over the good samples, for every channel and 32 samples of the chunk,\n"
        "   times ``variance_correction``.\n"
        "3. Bonsai's running mean of these, V (:class:`BonsaiMaskFillingKernel` has the formulas). A channel keeps its V\n"
        "   while it is masked. V = 0 means that there is no estimate yet.\n"
        "\n"
        ":class:`~pirate_frb.chimefrb.ReferenceCautiousVarianceEstimator` defines the operation.\n"
        "\n"
        "**The global** ``V`` has shape (nbeams, nfreq, nt_padded//32), float32. Element [b,f,s] is the value after samples 32*s to\n"
        "32*s+31 of the intensity, and the last value of the chunk is repeated in the postpadding. Other transforms\n"
        "also create a global ``V`` (the mask fillers, :class:`AspirationalVarianceEstimator`), so a chain can have only one of them.\n"
        "\n"
        "**variance_correction.** The fit removes a little noise together with the baseline, so the mean square of the residual is\n"
        "smaller than the variance of the noise. This factor makes up for it. It depends on the fit: for ``nt_node`` 512 and 6\n"
        "frequency intervals, 1.0044 is right on average for CHIME data. It also depends a little on the mask, and on how much\n"
        "the noise differs between channels: in single beams it was between 1.0038 and 1.0058.\n"
        "\n"
        "**Failed fits.** V keeps its last value. The RFI mask is not changed, so a later transform must have its own way to\n"
        "detect bad data.\n"
        "\n"
        "``variance_timescale`` (in seconds) is that of :class:`BonsaiMaskFiller`. V averages over a time that is much shorter:\n"
        "for CHIME, 3.4 seconds if it is 200. This is also the transform's ``prelude_timescale``.\n"
        "\n"
        "The constructor argument ``params`` must have the splines. In a yaml file, every key is required::\n"
        "\n"
        "    class_name: CautiousVarianceEstimator\n"
        "    variance_timescale: 200.0\n"
        "    variance_correction: 1.0044\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- those of :class:`JointFitTransform`.\n"
        "- ``variance_timescale``, ``variance_correction`` -- the constructor arguments.\n"
        "- ``var_weight`` -- the running mean's rate per 32 samples (BonsaiMaskFiller has the formula), known after the initialization.\n"
        "- ``pa_state`` (:class:`PipelineArray`) -- the pstate array (nbeams, 2, nfreq) with the running mean's state: V at the\n"
        "  end of the chunk, and its denominator D.\n")

        .def(py::init<const PipelineTransform::Params &, double, double, const JointSplineFitSettings &>(),
            py::arg("params"), py::arg("variance_timescale"), py::arg("variance_correction"),
            py::kw_only(), py::arg("settings") = dflt)

        .def_readonly("variance_timescale", &CautiousVarianceEstimator::variance_timescale)
        .def_readonly("variance_correction", &CautiousVarianceEstimator::variance_correction)
        .def_property_readonly("var_weight", _late("var_weight", &CautiousVarianceEstimator::var_weight))
        .def_property_readonly("pa_state", [](const CautiousVarianceEstimator &self) { return PipelineArray<void> (self.pa_state); })
        ;

    py::class_<CautiousDetrender, JointFitTransform>(m, "CautiousDetrender",
        "Turns raw intensity into data for the dedisperser: subtracts the baseline, fills the RFI mask with simulated noise, and\n"
        "scales every channel to a noise variance ``N_out`` that changes slowly in time. It reads the global ``V`` (the noise\n"
        "variance of every channel, for example from :class:`CautiousVarianceEstimator`), and creates the global ``N_out``.\n"
        "It is usually an element of a pipeline file, and constructed by :class:`Pipeline`.\n"
        ":class:`JointFitTransform` describes the spline fits, the state that they need, and failed fits.\n"
        "\n"
        "The last step is a detrender with equal weights in all channels, and without the mask. So it is the same linear\n"
        "operation in every chunk, and the variance of the dedispersed data can be predicted from ``N_out`` alone.\n"
        "\n"
        "Per beam:\n"
        "\n"
        "1. A joint spline fit to the raw data, with weight 1/Nhat at good samples. Here Nhat is V, or\n"
        "   ``mask_fill_variance_floor`` times the median of V over channels, if that is larger. Good samples get the data minus\n"
        "   the fit, masked samples get noise of variance V. (As in :class:`MaskFillingJointDetrender`, simulated noise makes up\n"
        "   for the variance that the fit removes.)\n"
        "2. ``N_out`` is computed, and every channel is multiplied by sqrt(``N_out``/Nhat).\n"
        "3. The time fit, then the frequency fit, with weight 1 at every sample, also in dead channels.\n"
        "\n"
        ":class:`~pirate_frb.vibe_coded.ReferenceCautiousDetrender` defines the operation.\n"
        "\n"
        "**The choice of N_out.** Let g be the good fraction of 32 samples. Then ``N_out`` is the running average of g, times the\n"
        "running average of g/Nhat, times ``(nu/nu_mid)**(2*spectral_index)``. The averages have the time constant\n"
        "``n_out_timescale``, nu is the frequency of the channel, and nu_mid the geometric mean of the band's edges. If a\n"
        "fraction f of the data is good all the time, this is f**2/V (for a spectral index of 0), the variance after weighting with\n"
        "f/V. A channel that gets masked fades out, and one that comes back fades in. ``N_out`` can fall by at most a factor\n"
        "exp(-2t/``n_out_timescale``) in a time t.\n"
        "\n"
        "**The global** ``N_out`` has shape (nbeams, nfreq, nt_padded//32), float32, like ``V``. It is the variance of the noise\n"
        "before step 3. In a channel whose V is below the floor, the variance is different: usually smaller, and at most\n"
        "2 ``N_out``. In the postpadding, the last value of the chunk is repeated. Its unit is 1/intensity**2, and that of\n"
        "the output 1/intensity.\n"
        "\n"
        "**No estimate yet.** Where V = 0, g counts as 0, and the data are multiplied by 0. So at the start of a stream the\n"
        "output is 0, and it rises over ``n_out_timescale``.\n"
        "\n"
        "**Failed fits.** Only the first fit can fail. Then the output is made of noise, and g is 0.\n"
        "\n"
        "The constructor argument ``params`` must have the splines and the seed. In a yaml file, every key is required::\n"
        "\n"
        "    class_name: CautiousDetrender\n"
        "    n_out_timescale: 8.0\n"
        "    mask_fill_variance_floor: 0.02\n"
        "    spectral_index: 0.0\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- those of :class:`JointFitTransform`. The counters are about the first fit.\n"
        "- ``n_out_timescale``, ``mask_fill_variance_floor``, ``spectral_index`` -- the constructor arguments.\n"
        "- ``kappa`` -- the rate of the running averages per 32 samples, ``1 - exp(-32*dt_sample/n_out_timescale)``, known\n"
        "  after the initialization.\n"
        "- ``pa_averages`` (:class:`PipelineArray`) -- the pstate array (nbeams, 2, nfreq) with the running averages of g and g/Nhat.\n"
        "- ``pa_floored_counts`` (:class:`PipelineArray`) -- a counter in pstate, shape (nbeams,), int64: the channels whose V is below\n"
        "  the floor at the end of the chunk, summed over all launches.\n")

        .def(py::init<const PipelineTransform::Params &, double, double, double, const JointSplineFitSettings &>(),
            py::arg("params"), py::arg("n_out_timescale"), py::arg("mask_fill_variance_floor"), py::arg("spectral_index"),
            py::kw_only(), py::arg("settings") = dflt)

        .def_readonly("n_out_timescale", &CautiousDetrender::n_out_timescale)
        .def_readonly("mask_fill_variance_floor", &CautiousDetrender::mask_fill_variance_floor)
        .def_readonly("spectral_index", &CautiousDetrender::spectral_index)
        .def_property_readonly("kappa", _late("kappa", &CautiousDetrender::kappa))
        .def_property_readonly("pa_averages", [](const CautiousDetrender &self) { return PipelineArray<void> (self.pa_averages); })
        .def_property_readonly("pa_floored_counts", [](const CautiousDetrender &self) { return PipelineArray<void> (self.pa_floored_counts); })
        ;

    // AspirationalVarianceEstimator: Python injections in cpp_transforms.py (the yaml methods;
    // see the top of this file).
    py::class_<AspirationalVarianceEstimator, PipelineTransform>(m, "AspirationalVarianceEstimator",
        "Estimates the noise variance V of every channel, every 32 samples, from the raw data, and decides\n"
        "how much weight W every channel gets in the search. ``launch()`` creates the globals ``V`` and ``W``, for\n"
        "later transforms that detrend and dedisperse the data. It doesn't change the intensity or the RFI\n"
        "mask. It is usually an element of a pipeline file, and constructed by :class:`Pipeline`.\n"
        "\n"
        "The noise can change quickly, for example if a bright source drifts through the beam, or if RFI comes\n"
        "and goes. So V at one moment only depends on the data within 0.8 seconds of it (if ``max_drift`` is 0.5),\n"
        "and there is no running average. Where V is missing, or not reliable, W is 0, which means that the data\n"
        "are not used.\n"
        "\n"
        "Below, a *vbin* is 32 samples in time. Per beam:\n"
        "\n"
        "1. The scatter of the good samples around their own mean, for every channel and vbin. (So there is no\n"
        "   need to detrend first: the baseline changes little within 32 samples.)\n"
        "2. V is the value of a straight line in time, fitted to these numbers in the same channel. The line covers\n"
        "   ``0.4/max_drift`` seconds on each side of the vbin. V is never below the lowest value that is\n"
        "   possible if the noise changes by at most a fraction ``max_drift`` per second.\n"
        "3. ``W = (f/f_mid)^alpha / V``, where f is the frequency of the channel, and ``f_mid`` the geometric mean\n"
        "   of the band's edges. This is the best weight for a burst with intensity proportional to\n"
        "   ``f^alpha``.\n"
        "\n"
        "**Zero-weighting.** A vbin of a channel has W = 0 in these cases:\n"
        "\n"
        "- It has less than two good samples, or a good sample is NaN or infinite, or there is no usable V (then\n"
        "  V = 0 too).\n"
        "- The relative error of V, which follows from the number of good samples near the vbin, is ``max_sigma``\n"
        "  or more (then V = 0 too).\n"
        "- V is too low for a channel that receives the sky: less than ``min_V_local`` times the median of V\n"
        "  over the channels within 12.5 MHz, or less than ``min_V_band`` times the median over the band. Here V\n"
        "  keeps its value, but no transform should use it: look at W.\n"
        "\n"
        ":class:`~pirate_frb.vibe_coded.ReferenceAspirationalVarianceEstimator` states the operation exactly.\n"
        "\n"
        "**The globals** ``V`` and ``W`` have shape (nbeams, nfreq, (nt_lookback + nt_padded)//32), float32. They start\n"
        "``nt_lookback`` samples BEFORE the chunk, unlike the ``V`` of other transforms: a detrender that also uses\n"
        "the data before the chunk needs weights there. Element [b,f,i] is for the samples\n"
        "``32*i - nt_lookback`` to ``32*i - nt_lookback + 31`` of the intensity. W doesn't contain the RFI mask: a masked\n"
        "sample can have W > 0. Other transforms also create a global ``V`` (the mask fillers,\n"
        ":class:`CautiousVarianceEstimator`), so a chain can have only one of them.\n"
        "\n"
        "**Start of a stream.** Before the first chunk, V = W = 0. The first vbins of the first chunk are\n"
        "already used, although their lines have data on one side only.\n"
        "\n"
        "**Geometry:** ``nfreq`` is a multiple of 64 and ``nt_lookback`` a multiple of 32. The chunk must be long\n"
        "enough: ``nt_lookback/32 + line_halfwidth <= nt_unpadded/32``. A range of 25 MHz can have at most 1024\n"
        "channels (CHIME's 16384 channels are just wide enough).\n"
        "\n"
        "``nt_lookback`` is ``params.detrender_nt_node``, which is what the\n"
        "detrender needs, or 0 if the chain has no joint detrender. In a yaml file, every key is required::\n"
        "\n"
        "    class_name: AspirationalVarianceEstimator\n"
        "    max_drift: 0.5           # fastest change of the noise by a source, as a fraction per second\n"
        "    max_sigma: 0.15          # W = 0 if the relative error of V is this large\n"
        "    min_V_local: 0.1         # W = 0 if V is less than this times the median within 12.5 MHz\n"
        "    min_V_band: 0.0003       # the same, for the median over the band\n"
        "    alpha: -1.0              # spectrum of the bursts to look for: f^alpha\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- see\n"
        "  :class:`PipelineTransform`.\n"
        "- ``nt_lookback`` -- ``params.detrender_nt_node``.\n"
        "- ``max_drift``, ``max_sigma``, ``min_V_local``, ``min_V_band``, ``alpha`` -- the constructor arguments.\n"
        "- ``line_halfwidth`` (int) -- the line at vbin i is fitted to the vbins from ``i - line_halfwidth`` to\n"
        "  ``i + line_halfwidth``. Known after the initialization. 25 for CHIME.\n"
        "- ``nfreq_local`` (int) -- the number of channels in a local median, known after the initialization. 1024 for CHIME.\n"
        "- ``pa_local_median``, ``pa_band_median`` (:class:`PipelineArray`) -- the medians, scratch arrays of shape\n"
        "  (nbeams, nfreq/64, nt) and (nbeams, 1, nt), where nt is the time length of V. For tests.\n")

        .def(py::init<const PipelineTransform::Params &, double, double, double, double, double>(),
            py::arg("params"), py::arg("max_drift"), py::arg("max_sigma"), py::arg("min_V_local"),
            py::arg("min_V_band"), py::arg("alpha"),
            "Create an AspirationalVarianceEstimator.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`PipelineTransformParams`. It must have the splines if the chain has a joint\n"
            "        detrender.\n"
            "    max_drift: the fastest change of the noise that a source in the beam can make, as a fraction\n"
            "        per second.\n"
            "    max_sigma: V is not used if its relative error is this large or larger.\n"
            "    min_V_local, min_V_band: in [0, 1). V is not used if it is less than this times its median over\n"
            "        the channels within 12.5 MHz, or over the band. 0 means no test.\n"
            "    alpha: the spectrum of the bursts to look for: intensity proportional to f^alpha.\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on arguments that the class does not accept (see the class docstring).")

        .def_readonly("nt_lookback", &AspirationalVarianceEstimator::nt_lookback)
        .def_readonly("max_drift", &AspirationalVarianceEstimator::max_drift)
        .def_readonly("max_sigma", &AspirationalVarianceEstimator::max_sigma)
        .def_readonly("min_V_local", &AspirationalVarianceEstimator::min_V_local)
        .def_readonly("min_V_band", &AspirationalVarianceEstimator::min_V_band)
        .def_readonly("alpha", &AspirationalVarianceEstimator::alpha)
        .def_property_readonly("line_halfwidth", _late("line_halfwidth", &AspirationalVarianceEstimator::line_halfwidth))
        .def_property_readonly("nfreq_local", _late("nfreq_local", &AspirationalVarianceEstimator::nfreq_local))
        .def_property_readonly("pa_local_median", [](const AspirationalVarianceEstimator &self) { return PipelineArray<void> (self.pa_local_median); })
        .def_property_readonly("pa_band_median", [](const AspirationalVarianceEstimator &self) { return PipelineArray<void> (self.pa_band_median); })

        .def_static("time_selected", &AspirationalVarianceEstimator::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run a timing benchmark at CHIME's geometry (called via 'python -m pirate_frb time --cfrb')")
        ;

    // BonsaiMaskFiller: Python injections in cpp_transforms.py (the yaml methods;
    // see the top of this file).
    py::class_<BonsaiMaskFiller, PipelineTransform>(m, "BonsaiMaskFiller",
        "Bonsai's mask filler as a transform, the last one before the dedisperser's: on each beam,\n"
        "masked samples are replaced by noise of the channel's running variance, and every sample\n"
        "is multiplied by the channel's running weight, IN PLACE, by\n"
        ":class:`BonsaiMaskFillingKernel` (whose docstring has the algorithm).\n"
        "\n"
        "**The variance estimates.** The kernel's state is kept from chunk to chunk, in a pstate array of\n"
        "shape (nbeams, 3, nfreq). Its rows are ``V``, a running variance per channel; ``D``, its denominator\n"
        "(0 means \"no estimate yet\", where ``V`` is meaningless); and ``W``, a running weight in [0, 1].\n"
        "\n"
        "The transform creates two globals (see :class:`PipelineContext`), ``V`` and ``W``, float32, of shape\n"
        "(nbeams, nfreq, nt_padded//32): the running variance and weight, updated every 32 samples. Element\n"
        "``[b,f,s]`` is the value after samples ``32*s`` to ``32*s + 31`` of the intensity, which is the one that these\n"
        "samples were filled and multiplied with. In the postpadding, the last value of the chunk is\n"
        "repeated. ``W**2 * V`` is the predicted variance of the output.\n"
        "\n"
        "**Only the chunk is filled,** not its postpadding: the running estimates must see every sample once,\n"
        "in time order, and the postpadding is the start of the next chunk, which fills it then.\n"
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
        "The filler's ``prelude_timescale`` (see :class:`PipelineTransform`) is ``reweighting_timescale``, since W changes by at\n"
        "most 1 in this time.\n"
        "\n"
        "The constructor argument ``params`` must have the seed. In a yaml\n"
        "file, every key is required::\n"
        "\n"
        "    class_name: BonsaiMaskFiller\n"
        "    variance_timescale: 200.0\n"
        "    reweighting_timescale: 400.0\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- see\n"
        "  :class:`PipelineTransform`.\n"
        "- ``pa_state`` (:class:`PipelineArray`) -- the pstate array.\n"
        "- ``seed`` (int, 64 bits) -- from ``params``.\n"
        "- ``variance_timescale``, ``reweighting_timescale`` (float, seconds) -- the constructor arguments.\n"
        "- ``var_weight``, ``w_clamp`` (float) -- the kernel's rates, from the formulas above. Known after the initialization.\n")

        .def(py::init<const PipelineTransform::Params &, double, double>(),
            py::arg("params"), py::arg("variance_timescale"), py::arg("reweighting_timescale"),
            "Create a BonsaiMaskFiller.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`PipelineTransformParams`. It must have the seed, and nt_unpadded\n"
            "        must be a multiple of 128.\n"
            "    variance_timescale, reweighting_timescale: in seconds (see the class docstring).\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on parameters that PipelineTransform refuses or that are missing, nt_unpadded not a\n"
            "        multiple of 128, or a timescale that is not positive and finite. The initialization raises it if\n"
            "        var_weight is outside (0, 0.2).")

        .def_readonly("variance_timescale", &BonsaiMaskFiller::variance_timescale)
        .def_readonly("reweighting_timescale", &BonsaiMaskFiller::reweighting_timescale)
        .def_readonly("seed", &BonsaiMaskFiller::seed)
        .def_property_readonly("var_weight", _late("var_weight", &BonsaiMaskFiller::var_weight))
        .def_property_readonly("w_clamp", _late("w_clamp", &BonsaiMaskFiller::w_clamp))
        .def_property_readonly("pa_state", [](const BonsaiMaskFiller &self) { return PipelineArray<void> (self.pa_state); })
        ;

    // GpuPolynomialDetrender: Python injections in cpp_transforms.py (the yaml
    // methods; see the top of this file).
    py::class_<GpuPolynomialDetrender, PipelineTransform>(m, "GpuPolynomialDetrender",
        "A port of rf_pipelines::polynomial_detrender along the time axis, the only axis\n"
        "the old CHIME FRB search's production RFI chain ran it on.\n"
        "\n"
        "Per (beam, channel, window of ``nt_window`` samples), independently: fit a polynomial\n"
        "of degree ``polydeg`` in time to the good samples of the intensity by least squares\n"
        "(Legendre basis, no regularization), and subtract it at every sample of the window.\n"
        "Before the solve, a CONDITIONING GATE decides whether the row is fit at all: the normal\n"
        "matrix is Cholesky-factored pivot by pivot, and the row passes only if at every\n"
        "pivot the Schur complement exceeds ``epsilon`` times the diagonal entry. A row that\n"
        "fails is masked for the whole window, and its intensity is left untouched -- the\n"
        "transform's only effect on the mask, and not a corner case: at the production\n"
        "setting (degree 4, epsilon 0.01, 1024-sample windows) a channel whose good samples\n"
        "form one contiguous run shorter than about half the window is erased for that window.\n"
        "The gate depends on the mask alone, so it is evaluated once per channel of the mask,\n"
        "and channels of the intensity that share a mask channel pass or fail together.\n"
        "\n"
        "Constructor::\n"
        "\n"
        "    GpuPolynomialDetrender(params, polydeg, epsilon, nt_window, warps_per_block=16)\n"
        "\n"
        "This reproduces the old code's ESTIMATOR and gate DECISION, not its arithmetic:\n"
        "the solve is rescaled to unit diagonal first, and a row within float32 roundoff\n"
        "of the threshold may be decided either way. A NaN intensity at a masked\n"
        "sample contributes exactly zero (the old code let it poison the row). Validated\n"
        "against :class:`ReferencePolynomialDetrender`, a transcription of the old kernel,\n"
        "which also implements the old code's 'freq' variant.\n"
        "\n"
        "Stateless: nothing is kept from one chunk to the next.\n"
        "\n"
        "launch() modifies both arrays: ``intensity`` on rows that pass the gate, ``rfi_mask``\n"
        "on rows that fail it.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- see\n"
        "  :class:`PipelineTransform`.\n"
        "- ``polydeg``, ``epsilon``, ``nt_window``, ``warps_per_block`` -- the constructor arguments.\n")

        .def(py::init<const PipelineTransform::Params &, long, double, long, long>(),
            py::arg("params"), py::arg("polydeg"), py::arg("epsilon"), py::arg("nt_window"),
            py::arg("warps_per_block") = 16,
            "Create a GpuPolynomialDetrender.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`PipelineTransformParams`. nt_padded must be a multiple of nt_window (one fit per\n"
            "        beam, channel and window, over all nt_padded samples).\n"
            "    polydeg: degree of the fit, 0..8 (the production chain uses 4).\n"
            "    epsilon: gate threshold, > 0 (the production chain uses 0.01).\n"
            "    nt_window: samples per independent fit; a positive multiple of 64 (the\n"
            "        production chain uses 1024, one data file).\n"
            "    warps_per_block: 4, 8 or 16. A performance knob; does not change the result.\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on an argument outside those ranges, or a geometry that PipelineTransform\n"
            "        refuses.")

        .def_readonly("polydeg", &GpuPolynomialDetrender::polydeg)
        .def_readonly("epsilon", &GpuPolynomialDetrender::epsilon)
        .def_readonly("nt_window", &GpuPolynomialDetrender::nt_window)
        .def_readonly("warps_per_block", &GpuPolynomialDetrender::warps_per_block)

        .def_static("time_selected", &GpuPolynomialDetrender::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks at the production configuration, at the two channel\n"
            "counts the old chain uses (called via 'python -m pirate_frb time --cfrb')")

        ;

    // GpuClipperBase: bound without a constructor. It exists so that the attributes the
    // clippers share (axis, statistic parameters, derived geometry) are bound, and
    // documented, once; the clippers are bound as its subclasses.
    py::class_<GpuClipperBase, PipelineTransform>(m, "GpuClipperBase",
        "What the chimefrb clippers have in common, on top of PipelineTransform: axis,\n"
        "(Df, Dt), the per-row mean and variance of the good samples (downsample, transpose if\n"
        "axis == FREQ, then GpuWrmsKernel), and the scratch arrays. Not constructible on its own:\n"
        "GpuIntensityClipper and GpuStdDevClipper derive from it.\n"
        "\n"
        "A clipper's RFI mask has the frequency resolution of the intensity: the initialization raises an\n"
        "exception unless ``nfreq_coarse == nfreq``.\n"
        "\n"
        "THE WINDOW: a clipper's window is the whole array that it is given, the chunk and its postpadding\n"
        "(its statistics cover all nt_padded samples), so there is no ``nt_window`` parameter.\n"
        "The old code's several windows per array (nt_padded = N*nt_window) is implemented by the\n"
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

        .def_property_readonly("F_ds", _late("F_ds", &GpuClipperBase::F_ds), "nfreq // Df")
        .def_readonly("T_ds", &GpuClipperBase::T_ds, "nt_padded // Dt")
        .def_property_readonly("wrms_L", _late("wrms_L", &GpuClipperBase::wrms_L),
            "Samples per statistic row. Exposed so that a test can rebuild the statistic\n"
            "from GpuWiDownsamplingKernel and GpuWrmsKernel exactly, which is how the\n"
            "clippers are checked: the statistic comes from the GPU, and what follows it\n"
            "from numpy.")
        .def_property_readonly("wrms_R", _late("wrms_R", &GpuClipperBase::wrms_R),
            "Statistic rows: nbeams*F_ds (TIME), nbeams*T_ds (FREQ), or nbeams (NONE)")
        ;

    // GpuIntensityClipper: Python injections in cpp_transforms.py (the yaml
    // methods; see the top of this file).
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
        "    GpuIntensityClipper(params, axis, sigma, Df, Dt, niter, iter_sigma, two_pass, warps_per_block=16)\n"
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
        "THE WINDOW: the old code applies this transform to one window of 'nt_chunk' samples of\n"
        "the stream at a time, and the result does depend on where the boundaries fall. Here the\n"
        "window is the whole array, all nt_padded samples (the old chain's clippers all have\n"
        "nt_chunk = 4096, the chunk length it runs at). Processing several windows in one call is\n"
        "not implemented; ReferenceIntensityClipper does implement it, so the semantics are\n"
        "pinned down and tested.\n"
        "\n"
        "launch() modifies ``rfi_mask`` only; ``intensity`` is read.")

        .def(py::init<const PipelineTransform::Params &, ClipperAxis, double, long, long, long, double, bool, long>(),
            py::arg("params"), py::arg("axis"), py::arg("sigma"), py::arg("Df"), py::arg("Dt"), py::arg("niter"),
            py::arg("iter_sigma"), py::arg("two_pass"), py::arg("warps_per_block") = 16,
            "Create a GpuIntensityClipper.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`PipelineTransformParams`. The mask must have nfreq channels too (nfreq_coarse = nfreq).\n"
            "        The statistics cover all nt_padded samples (see THE WINDOW above).\n"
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
            "        on a geometry that PipelineTransform refuses, Df < 1,\n"
            "        Dt < 1, niter < 1, sigma < 0, iter_sigma < 0, or an unsupported\n"
            "        warps_per_block.")

        // The shared attributes are bound on GpuClipperBase and PipelineTransform.
        .def_readonly("sigma", &GpuIntensityClipper::sigma,
            "FINAL clip threshold, in units of the row's rms (not iter_sigma)")
        .def_readonly("warps_per_block", &GpuIntensityClipper::warps_per_block,
            "Performance knob for the final clip kernel (4, 8, 16 or 32)")

        .def_static("time_selected", &GpuIntensityClipper::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks, for the four configurations the old search's\n"
            "production RFI chain uses (called via 'python -m pirate_frb time --cfrb')")

        ;

    // GpuStdDevClipper: Python injections in cpp_transforms.py (the yaml
    // methods; see the top of this file).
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
        "    GpuStdDevClipper(params, axis, sigma, Df, Dt, two_pass, warps_per_block=16)\n"
        "\n"
        "Two things are worth knowing before calling it:\n"
        "\n"
        "If at most ONE row of a beam has a usable variance, the beam's whole window is\n"
        "masked -- including, when exactly one channel has data, that channel. This is the\n"
        "old code's behaviour, reproduced deliberately.\n"
        "\n"
        "If every usable variance in a beam is exactly equal, the outcome is decided by\n"
        "float32 roundoff (exact arithmetic clips every row; a rounded mean usually clips\n"
        "none), and this class and the old code round differently. Real data cannot produce\n"
        "it; it is documented rather than fixed.\n"
        "\n"
        "Axis 'none' is not supported, as in the old code. Like every GpuClipperBase, its\n"
        "statistics cover the whole array, all nt_padded samples.\n"
        "\n"
        "launch() modifies ``rfi_mask`` only; ``intensity`` is read.")

        .def(py::init<const PipelineTransform::Params &, ClipperAxis, double, long, long, bool, long>(),
            py::arg("params"), py::arg("axis"), py::arg("sigma"), py::arg("Df"), py::arg("Dt"), py::arg("two_pass"),
            py::arg("warps_per_block") = 16,
            "Create a GpuStdDevClipper.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`PipelineTransformParams`. The mask must have nfreq channels too (nfreq_coarse = nfreq).\n"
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
            "        32*Dt; and on a geometry that PipelineTransform refuses,\n"
            "        Df < 1, Dt < 1, sigma < 0, or an unsupported warps_per_block.")

        // The shared attributes are bound on GpuClipperBase and PipelineTransform.
        .def_readonly("sigma", &GpuStdDevClipper::sigma,
            "Clip threshold, in units of the standard deviation of the variances")
        .def_readonly("warps_per_block", &GpuStdDevClipper::warps_per_block,
            "Performance knob for the kernel that masks the rows (4, 8, 16 or 32)")

        .def_static("time_selected", &GpuStdDevClipper::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks, for the two configurations the old search's production\n"
            "RFI chain uses (called via 'python -m pirate_frb time --cfrb')")

        ;

    // GpuNestedBoxClipper: Python injections in cpp_transforms.py (the yaml methods;
    // see the top of this file).
    py::class_<GpuNestedBoxClipper, PipelineTransform>(m, "GpuNestedBoxClipper",
        "Masks boxes in the (frequency, time) plane that contain RFI too weak to be seen in single\n"
        "samples, such as digital TV. Not a port: the old CHIME FRB search has no counterpart.\n"
        "\n"
        "Constructor (``outer``, ``inner``, ``lags`` and ``memory`` are pairs; the last two can be None)::\n"
        "\n"
        "    GpuNestedBoxClipper(params, outer, inner, sigma, lags, memory)\n"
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
        "box in frequency, and includes the present chunk. ``timescale`` is also the transform's\n"
        "``prelude_timescale``, see :class:`PipelineTransform`.) This spares isolated bright pulses. But a\n"
        "pulsar with frequent bright pulses can switch on the masking by itself.\n"
        "\n"
        "The numpy class :class:`ReferenceNestedBoxClipper` has the exact definition.\n"
        "\n"
        "**The intensity must be detrended,** since no mean is subtracted. As for the other clippers, the\n"
        "RFI mask has one channel per channel of the intensity, so in a CHIME chain it goes inside an\n"
        ":class:`RfiMaskPipeline`. The statistics cover the whole array, all ``nt_padded`` samples, and\n"
        "boxes don't extend into the previous chunk. The time samples after the last box that fits into\n"
        "the array are not masked: this only happens in the postpadding, if it is not a multiple of\n"
        "``outer[1]/2``.\n"
        "\n"
        "launch() modifies ``rfi_mask`` only; ``intensity`` is read.\n"
        "\n"
        "In a yaml file, all keys are required, and ``lags`` and ``memory`` can be null::\n"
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
        "- ``outer``, ``inner``, ``sigma``, ``lags``, ``memory`` -- the constructor arguments.\n"
        "- ``pa_average`` (:class:`PipelineArray`) -- with ``memory``, the pstate array with the running average,\n"
        "  one number per beam and half outer box in frequency.\n")

        .def(py::init<const PipelineTransform::Params &, const std::array<long,2> &, const std::array<long,2> &, double,
                      const std::optional<std::array<long,2>> &, const std::optional<std::array<double,2>> &>(),
            py::arg("params"), py::arg("outer"), py::arg("inner"), py::arg("sigma"), py::arg("lags"), py::arg("memory"),
            "Create a GpuNestedBoxClipper.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`PipelineTransformParams`. The mask must have nfreq channels too (nfreq_coarse = nfreq).\n"
            "    outer: size of an outer box, (channels, time samples). Two powers of two, at least 2.\n"
            "        nfreq must be a multiple of outer[0], and nt_unpadded of outer[1].\n"
            "    inner: size of an inner box. Two powers of two, at most outer.\n"
            "    sigma: threshold on the significance, > 0.\n"
            "    lags: None, or (first, last) in inner boxes, with 1 <= first <= last < outer[1]/inner[1].\n"
            "    memory: None, or (timescale, fraction): the timescale in seconds, > 0, and the fraction\n"
            "        in [0, 1).\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: if an argument breaks these rules, or those of PipelineTransform.")

        .def_readonly("outer", &GpuNestedBoxClipper::outer)
        .def_readonly("inner", &GpuNestedBoxClipper::inner)
        .def_readonly("sigma", &GpuNestedBoxClipper::sigma)
        .def_readonly("lags", &GpuNestedBoxClipper::lags)
        .def_readonly("memory", &GpuNestedBoxClipper::memory)
        .def_property_readonly("pa_average", [](const GpuNestedBoxClipper &self) { return PipelineArray<void> (self.pa_average); })

        .def_static("time_selected", &GpuNestedBoxClipper::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks, for the four settings in configs/chimefrb/rfi_21_03_07_nested_box.yml\n"
            "(called via 'python -m pirate_frb time --cfrb')")

        ;

    // GpuBadChannelMask: Python injections in cpp_transforms.py (the yaml
    // methods; see the top of this file). Its __init__ also normalizes 'mask_ranges' to python floats.
    py::class_<GpuBadChannelMask, PipelineTransform>(m, "GpuBadChannelMask",
        "Masks whole frequency channels. A port of rf_pipelines::badchannel_mask, which the old\n"
        "CHIME FRB search used at the start of its RFI chain to remove channels known in\n"
        "advance to be bad.\n"
        "\n"
        "As in the old transform, the channels are given as a list of (lo, hi) frequency ranges\n"
        "in MHz. The band is that of the dedispersion config, with channel 0 at the top. Ranges are\n"
        "clipped to it, and a range outside the band does nothing. So one list of ranges can be used\n"
        "with different bands. The initialization converts the ranges to a per-channel ``keep`` array.\n"
        "``badchannel_keep()`` is the python version of this conversion, and its docstring states the\n"
        "rule, and where it differs from the old code.\n"
        "\n"
        "The channels are those of the RFI mask (``nfreq_coarse`` of them), not of the intensity.\n"
        "If the mask is coarser, then a mask channel that is only partly inside a range is\n"
        "masked in full. The kernel writes only the masked channels, so its cost is proportional\n"
        "to their number.\n"
        "\n"
        "launch() modifies ``rfi_mask`` only; ``intensity`` is checked and never touched.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- see\n"
        "  :class:`PipelineTransform`.\n"
        "- ``mask_ranges``, ``warps_per_block`` -- the constructor arguments.\n"
        "- ``nmasked`` (int) -- number of masked channels of the RFI mask. Known after the initialization.\n"
        "- ``keep`` (cupy uint8 array, shape (nfreq_coarse,)) -- 1 = keep, 0 = mask. Known after the initialization.\n")

        .def(py::init<const PipelineTransform::Params &, const std::vector<std::pair<double,double>> &, long>(),
            py::arg("params"), py::arg("mask_ranges"), py::arg("warps_per_block") = 4,
            "Create a GpuBadChannelMask.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`PipelineTransformParams`. The channels are masked over all nt_padded samples.\n"
            "    mask_ranges: sequence of (lo, hi) pairs in MHz, each with lo < hi, in any\n"
            "        order; overlaps are fine.\n"
            "    warps_per_block: performance knob, 4, 8, 16 or 32; must not change the\n"
            "        result. See time_selected().\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on params that PipelineTransform refuses, a range with lo >= hi, or an\n"
            "        unsupported warps_per_block.")

        .def_readonly("mask_ranges", &GpuBadChannelMask::mask_ranges)
        .def_readonly("warps_per_block", &GpuBadChannelMask::warps_per_block)
        .def_property_readonly("nmasked", _late("nmasked", &GpuBadChannelMask::nmasked))
        .def_property_readonly("keep", _late("keep", &GpuBadChannelMask::keep))

        .def_static("time_selected", &GpuBadChannelMask::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks at the production array size, for masks from one channel to\n"
            "all of them (called via 'python -m pirate_frb time --cfrb')")

        ;

    // ChimeDequantizationKernel: Python injections in ChimeDequantizationKernel.py:
    //   - launch: converts stream=None to the current cupy stream
    py::class_<ChimeDequantizationKernel>(m, "ChimeDequantizationKernel",
        "Turns one MsgpackFile's raw arrays into the (intensity, rfi_mask) pair the ported\n"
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
        ":func:`~pirate_frb.vibe_coded.utils.pack_rfi_mask`. A sample is masked if the data are 0 or\n"
        "255 (the values that mean \"missing\") in ANY fine channel of the coarse channel. The\n"
        "intensity does not depend on this: every sample gets its decoded value.\n"
        "\n"
        "This is the GPU version of :meth:`MsgpackFile.decode_intensity` with\n"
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
        "getting a file's arrays there is the caller's job.")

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
            "and every file we have satisfies (MsgpackFile's parser accepts any value;\n"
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
        "    BonsaiMaskFillingKernel(nfreq, nfreq_coarse, nt, var_weight, w_clamp, seed, warps_per_block=32)\n"
        "\n"
        "Time is processed in order, in *vbins* of 32 samples. Each channel has a state, with\n"
        "three numbers: V (running variance), D (the denominator of the running variance), and\n"
        "W (running weight), all zero at the start of a stream. For a vbin with intensities\n"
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
        "- The RFI mask can be coarser in frequency than the intensity (``nfreq_coarse`` channels).\n"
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
        "- ``nfreq``, ``nfreq_coarse`` (int) -- frequency channels of the intensity and of the mask.\n"
        "- ``nt`` (int) -- time samples per launch, a multiple of 128.\n"
        "- ``var_weight``, ``w_clamp`` (float) -- see formulas above.\n"
        "- ``seed`` (int) -- 64 bits, selects random numbers.\n"
        "- ``warps_per_block`` (int) -- performance knob (4, 8, 16 or 32).")

        .def(py::init<long, long, long, double, double, uint64_t, long>(),
            py::arg("nfreq"), py::arg("nfreq_coarse"), py::arg("nt"), py::arg("var_weight"), py::arg("w_clamp"),
            py::arg("seed"), py::arg("warps_per_block") = 32,
            "Create a BonsaiMaskFillingKernel. See also :meth:`from_timescales`.\n"
            "\n"
            "Args:\n"
            "    nfreq: frequency channels of the intensity\n"
            "    nfreq_coarse: frequency channels of the RFI mask, a divisor of nfreq\n"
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
        .def_readonly("nfreq_coarse", &BonsaiMaskFillingKernel::nfreq_coarse)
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

    // The two kernels of the python transform AspirationalSnrmapWeights (pirate_frb/vibe_coded/AspirationalSnrmapWeights.py), the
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
        "stream). See include/pirate/vibe_coded/SweepWeightKernels.hpp.");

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
        "See include/pirate/vibe_coded/SweepWeightKernels.hpp.");
}


}  // namespace pirate
