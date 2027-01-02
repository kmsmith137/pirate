// Python bindings for pirate_frb.chimefrb: the ports of the old CHIME FRB search, and the transforms that run its variance
// estimator. The C++ classes are defined in include/pirate/chimefrb/*.hpp; see pirate_pybind11.cpp for the main
// module. Their base classes are bound in pirate_pybind11_vibe_coded.cpp, which must be registered first.
//
// Most classes get a few more methods in python ("injections", see notes/pybind11.md): launch() with a default stream, the yaml
// methods of the transforms, conversions of arguments. For the transforms, they are in
// pirate_frb/chimefrb/cpp_transforms.py. Four classes that are not transforms have a file of their own in pirate_frb/chimefrb/:
// MsgpackReader, ChimeDequantizationKernel, BonsaiMaskFillingKernel and GpuWiDownsamplingKernel.
//
// Class docstrings are here (option 1 in notes/docstrings.md), except for that of MsgpackReader, which is in python (option 2).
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

#include "../include/pirate/chimefrb/BadChannelMask.hpp"
#include "../include/pirate/chimefrb/BonsaiMaskFiller.hpp"
#include "../include/pirate/chimefrb/BonsaiMaskFillingKernel.hpp"
#include "../include/pirate/chimefrb/ChimeDequantizationKernel.hpp"
#include "../include/pirate/chimefrb/ClipperAxis.hpp"
#include "../include/pirate/chimefrb/ClipperBase.hpp"
#include "../include/pirate/chimefrb/IntensityClipper.hpp"
#include "../include/pirate/chimefrb/MaskFillingJointDetrender.hpp"
#include "../include/pirate/chimefrb/MsgpackFile.hpp"
#include "../include/pirate/chimefrb/MsgpackReader.hpp"
#include "../include/pirate/chimefrb/PolynomialDetrender.hpp"
#include "../include/pirate/chimefrb/SplineDetrender.hpp"
#include "../include/pirate/chimefrb/StdDevClipper.hpp"
#include "../include/pirate/chimefrb/WiDownsamplingKernel.hpp"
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
// has a meaningless value before. The getter throws an exception then. (pirate_pybind11_vibe_coded.cpp has a copy.)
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
            "usual convention (e.g. in AssembledFrame).")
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
        "  :class:`~pirate_frb.vibe_coded.PipelineTransform`.\n"
        "- ``nbins``, ``epsilon`` -- the constructor arguments.\n"
        "- ``N_phi`` (int) -- number of spline coefficients, 2*(nbins+1).\n"
        "- ``nfrange``, ``channels_per_range``, ``solve_threads`` -- launch geometry, known after the initialization;\n"
        "  of interest to timing runs only.\n")

        .def(py::init<const PipelineTransform::Params &, long, double>(),
            py::arg("params"), py::arg("nbins"), py::arg("epsilon"),
            "Create a GpuSplineDetrender.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`~pirate_frb.vibe_coded.PipelineTransformParams`. All nt_padded samples are detrended alike.\n"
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

    // Two subclasses of JointFitTransform. Python injections in cpp_transforms.py: only the names of the yaml keys.

    const JointSplineFitSettings dflt;
    py::class_<MaskFillingJointDetrender, JointFitTransform>(m, "MaskFillingJointDetrender",
        "Detrends the data and fills the RFI mask with noise, so that the statistics of the output do not depend on the mask.\n"
        "It takes the place of a detrender and a :class:`BonsaiMaskFiller`, before the dedisperser. It is usually an element of a\n"
        "pipeline file, and constructed by :class:`~pirate_frb.vibe_coded.Pipeline`. :class:`~pirate_frb.vibe_coded.JointFitTransform` describes the spline fits, the\n"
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
        "- those of :class:`~pirate_frb.vibe_coded.JointFitTransform`. The counters have a column each for fits 1 and 2.\n"
        "- ``variance_timescale``, ``reweighting_timescale``, ``mask_fill_variance_floor`` -- the constructor arguments.\n"
        "- ``var_weight``, ``w_clamp`` -- the rates of step 2 (BonsaiMaskFiller has the formulas), known after the initialization.\n"
        "- ``pa_state`` (:class:`~pirate_frb.vibe_coded.PipelineArray`) -- the pstate array (nbeams, 3, nfreq) with the state of step 2: V, its\n"
        "  denominator D, and W.\n"
        "- ``pa_floored_counts`` (:class:`~pirate_frb.vibe_coded.PipelineArray`) -- a counter in pstate, shape (nbeams,), int64: the channels whose V is below\n"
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
        "The transform creates two globals (see :class:`~pirate_frb.vibe_coded.PipelineContext`), ``V`` and ``W``, float32, of shape\n"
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
        "The noise is a function of (seed, beam id, channel, absolute time sample). The ``initial_t0`` of the\n"
        ":class:`~pirate_frb.vibe_coded.PipelineContext` must be a multiple of 128.\n"
        "\n"
        "The parameters are bonsai's timescales, in seconds. With ``dt_sample`` the length of a\n"
        "time sample, the kernel's rates are (as in\n"
        ":meth:`BonsaiMaskFillingKernel.from_timescales`)::\n"
        "\n"
        "    var_weight = 32 dt_sample / (variance_timescale**(2/3) * dt_sample**(1/3))\n"
        "    w_clamp = 32 dt_sample / reweighting_timescale\n"
        "\n"
        "The filler's ``prelude_timescale`` (see :class:`~pirate_frb.vibe_coded.PipelineTransform`) is ``reweighting_timescale``, since W changes by at\n"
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
        "  :class:`~pirate_frb.vibe_coded.PipelineTransform`.\n"
        "- ``pa_state`` (:class:`~pirate_frb.vibe_coded.PipelineArray`) -- the pstate array.\n"
        "- ``seed`` (int, 64 bits) -- from ``params``.\n"
        "- ``variance_timescale``, ``reweighting_timescale`` (float, seconds) -- the constructor arguments.\n"
        "- ``var_weight``, ``w_clamp`` (float) -- the kernel's rates, from the formulas above. Known after the initialization.\n")

        .def(py::init<const PipelineTransform::Params &, double, double>(),
            py::arg("params"), py::arg("variance_timescale"), py::arg("reweighting_timescale"),
            "Create a BonsaiMaskFiller.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`~pirate_frb.vibe_coded.PipelineTransformParams`. It must have the seed, and nt_unpadded\n"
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
        "  :class:`~pirate_frb.vibe_coded.PipelineTransform`.\n"
        "- ``polydeg``, ``epsilon``, ``nt_window``, ``warps_per_block`` -- the constructor arguments.\n")

        .def(py::init<const PipelineTransform::Params &, long, double, long, long>(),
            py::arg("params"), py::arg("polydeg"), py::arg("epsilon"), py::arg("nt_window"),
            py::arg("warps_per_block") = 16,
            "Create a GpuPolynomialDetrender.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`~pirate_frb.vibe_coded.PipelineTransformParams`. nt_padded must be a multiple of nt_window (one fit per\n"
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

    // GpuWiDownsamplingKernel: Python injections in GpuWiDownsamplingKernel.py:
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
            "    params: a :class:`~pirate_frb.vibe_coded.PipelineTransformParams`. The mask must have nfreq channels too (nfreq_coarse = nfreq).\n"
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
            "    params: a :class:`~pirate_frb.vibe_coded.PipelineTransformParams`. The mask must have nfreq channels too (nfreq_coarse = nfreq).\n"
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
        "  :class:`~pirate_frb.vibe_coded.PipelineTransform`.\n"
        "- ``mask_ranges``, ``warps_per_block`` -- the constructor arguments.\n"
        "- ``nmasked`` (int) -- number of masked channels of the RFI mask. Known after the initialization.\n"
        "- ``keep`` (cupy uint8 array, shape (nfreq_coarse,)) -- 1 = keep, 0 = mask. Known after the initialization.\n")

        .def(py::init<const PipelineTransform::Params &, const std::vector<std::pair<double,double>> &, long>(),
            py::arg("params"), py::arg("mask_ranges"), py::arg("warps_per_block") = 4,
            "Create a GpuBadChannelMask.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`~pirate_frb.vibe_coded.PipelineTransformParams`. The channels are masked over all nt_padded samples.\n"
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
}


}  // namespace pirate
