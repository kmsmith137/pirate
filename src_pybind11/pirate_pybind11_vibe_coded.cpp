// Python bindings for pirate_frb.vibe_coded: pipelines, the transforms that are not ports of old CHIME code, and two ported
// kernels that they use. The C++ classes are defined in include/pirate/vibe_coded/*.hpp; see pirate_pybind11.cpp for the main module.
//
// Most classes get a few more methods in python ("injections", see notes/pybind11.md): launch() with a default stream, the yaml
// methods of the transforms, conversions of arguments. They are in pirate_frb/vibe_coded/cpp_transforms.py. The function
// joint_spline_fit() has a python wrapper, in JointSplineFit.py.
//
// Class docstrings are here (option 1 in notes/docstrings.md), except for those of PipelineTransform and Pipeline, which are in python (option 2).
//
// The numpy reference of a transform or kernel is in pirate_frb/vibe_coded/Reference<ClassName>.py.

#define PY_ARRAY_UNIQUE_SYMBOL PyArray_API_pirate
#define NO_IMPORT_ARRAY  // Secondary file: don't call _import_array()
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <array>
#include <optional>
#include <pybind11/stl.h>
#include <ksgpu/pybind11.hpp>

#include "../include/pirate/vibe_coded/CautiousDetrender.hpp"
#include "../include/pirate/vibe_coded/IntensityVarianceEstimator.hpp"
#include "../include/pirate/vibe_coded/JointDetrender.hpp"
#include "../include/pirate/vibe_coded/JointFitTransform.hpp"
#include "../include/pirate/vibe_coded/JointSplineFit.hpp"
#include "../include/pirate/vibe_coded/NestedBoxClipper.hpp"
#include "../include/pirate/vibe_coded/Pipeline.hpp"
#include "../include/pirate/vibe_coded/PipelineArray.hpp"
#include "../include/pirate/vibe_coded/PipelineContext.hpp"
#include "../include/pirate/vibe_coded/SweepWeightKernels.hpp"
#include "../include/pirate/vibe_coded/PipelineTransform.hpp"
#include "../include/pirate/vibe_coded/RfiMaskPipeline.hpp"
#include "../include/pirate/vibe_coded/WiDownsamplingKernel.hpp"
#include "../include/pirate/vibe_coded/WrmsKernel.hpp"
#include "../include/pirate/BumpAllocator.hpp"
#include "../include/pirate/DedispersionConfig.hpp"
#include "../include/pirate/DedispersionPlan.hpp"

using namespace std;
using namespace ksgpu;
using namespace pirate::vibe_coded;
namespace py = pybind11;


namespace pirate {


// For .def_property_readonly(): the getter of a member of a transform which is only known after PipelineTransform::initialize(), and
// has a meaningless value before. The getter throws an exception then. (pirate_pybind11_chimefrb.cpp has a copy.)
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


// A shared_ptr to a transform that comes from python, for C++ code that keeps it. Needs the GIL.
//
// It owns a reference to the PYTHON object, which owns the C++ object. This is necessary if the class of the transform is a python class, since its
// methods and attributes are in the python object. If C++ only kept the C++ object, then python would destroy its half as soon
// as the caller drops its last reference, and launch_inner() would be lost.
//
// Python's garbage collector can't see this reference. So if the transform has a reference to the owner of the shared_ptr, then the
// two are never freed.
static std::shared_ptr<PipelineTransform> _keep_python_transform(py::handle h)
{
    PipelineTransform *p = h.cast<PipelineTransform *> ();
    PyObject *obj = h.inc_ref().ptr();

    return std::shared_ptr<PipelineTransform> (p, [obj](PipelineTransform *) {
        py::gil_scoped_acquire gil;      // the last copy can be destroyed in any thread
        Py_DECREF(obj);
    });
}


// For the constructors of Pipeline and RfiMaskPipeline: the C++ form of a list of transforms. 'class_name' is for messages.
static std::vector<std::shared_ptr<PipelineTransform>> _transforms_from_python(const py::iterable &transforms, const std::string &class_name)
{
    std::vector<std::shared_ptr<PipelineTransform>> ret;
    for (py::handle h: transforms) {
        if (!py::isinstance<PipelineTransform>(h))
            throw py::type_error(class_name + ": transforms[" + std::to_string(ret.size()) + "] (" + Py_TYPE(h.ptr())->tp_name + ") is not a transform: it does"
                                 " not subclass PipelineTransform; see pirate_frb.vibe_coded.utils for what a transform is");
        ret.push_back(_keep_python_transform(h));
    }
    return ret;
}


// The inverse, for the attribute 'transforms': a tuple of the same python objects. 'self' is the container.
static py::tuple _transforms_to_python(const std::vector<std::shared_ptr<PipelineTransform>> &transforms, const py::object &self)
{
    py::tuple ret(transforms.size());
    for (size_t i = 0; i < transforms.size(); i++)
        ret[i] = py::cast(transforms[i].get(), py::return_value_policy::reference_internal, self);
    return ret;
}


// PyPipelineTransform: the python side of PipelineTransform (a pybind11 "trampoline"). When a
// python class subclasses PipelineTransform, pybind11 constructs this class in its place, so
// that the virtual methods launch_inner(), initialize_inner() and allocate_inner() reach the python subclass.
struct PyPipelineTransform : public PipelineTransform
{
    using PipelineTransform::PipelineTransform;

    // Called by PipelineTransform::launch() after the argument checks. Hands everything to ONE python method,
    // PythonTransform._dispatch_launch_inner() (pirate_frb/vibe_coded/PythonTransform.py),
    // which makes the stream current and calls the subclass's launch_inner(ctx). Keeping that handling in python keeps it readable from
    // python. A python class that
    // subclasses PipelineTransform directly, rather than PythonTransform, has no such method, and its first
    // launch() is refused here. The context is the caller's python object.
    void launch_inner(PipelineContext &ctx, cudaStream_t stream) const override
    {
        py::gil_scoped_acquire gil;   // launch() is bound with the GIL released

        py::function f = py::get_override(static_cast<const PipelineTransform *>(this),
                                          "_dispatch_launch_inner");
        if (!f)
            throw std::runtime_error(class_name + ": a transform written in python must derive from"
                                     " PythonTransform (pirate_frb.vibe_coded), not from"
                                     " PipelineTransform directly; see PythonTransform.py");

        f(py::cast(&ctx, py::return_value_policy::reference), reinterpret_cast<uintptr_t>(stream));
    }

    // Called by PipelineTransform::initialize(). A python class that needs nothing from this stage doesn't define this
    // method, and then the C++ default is called.
    //
    // The context is passed by reference: with the default policy, python would get a copy of it (or an
    // error, since PipelineContext is noncopyable), and the declarations would be lost. While its constructor
    // runs, the context has no python object yet. So the python method gets a temporary one, which doesn't own
    // the context, and must not be kept.
    void initialize_inner(PipelineContext &ctx) override
    {
        py::gil_scoped_acquire gil;

        py::function f = py::get_override(static_cast<const PipelineTransform *>(this), "initialize_inner");
        if (f)
            f(py::cast(&ctx, py::return_value_policy::reference));
        else
            PipelineTransform::initialize_inner(ctx);
    }

    // Called by PipelineTransform::allocate(). As above: most python classes don't define this method, and the allocators are passed
    // by reference (they are noncopyable).
    void allocate_inner(BumpAllocator &gpu_allocator, BumpAllocator &host_allocator) override
    {
        py::gil_scoped_acquire gil;    // PipelineContext::allocate() is bound with the GIL released

        py::function f = py::get_override(static_cast<const PipelineTransform *>(this), "allocate_inner");
        if (f)
            f(py::cast(&gpu_allocator, py::return_value_policy::reference), py::cast(&host_allocator, py::return_value_policy::reference));
        else
            PipelineTransform::allocate_inner(gpu_allocator, host_allocator);
    }
};


void register_vibe_coded_bindings(pybind11::module &m)
{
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
            "old search's production RFI chain (called via 'python -m pirate_frb time --vibe')")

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
        "statistic that :class:`~pirate_frb.chimefrb.GpuIntensityClipper` and :class:`~pirate_frb.chimefrb.GpuStdDevClipper` are built on.\n"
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
            "RFI chain uses (called via 'python -m pirate_frb time --vibe')")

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
    //   - batch: a context manager, for begin_batch() and end_batch()
    //
    // The python name of operator[] is __getitem__. The constructor keeps the GIL, since it calls the
    // initialize_inner() of python transforms. The destructor waits for the GPU, so it releases the GIL: other threads can
    // continue, and a python callback that is queued on a stream can run.
    py::class_<PipelineContext>(m, "PipelineContext", py::release_gil_before_calling_cpp_dtor(),
        "Owns the GPU arrays of a chain of transforms.\n"
        "\n"
        "Two of them always exist: the intensity and the RFI mask, ``ctx.intensity`` and ``ctx.rfi_mask``. The *driver* (the code that runs the\n"
        "chain) fills them for each batch of beams, and every transform can modify them in place. :class:`PipelineTransform` describes them.\n"
        "\n"
        "All others are created by the transforms: each one declares its arrays in ``initialize_inner()``\n"
        "(see :class:`PythonTransform`). Every array has a beam axis, and two independent properties, which the transform\n"
        "that creates it chooses (:meth:`PipelineTransform.create_array`):\n"
        "\n"
        "- ``is_global``: if False, then the array is private, i.e. only the transform that creates it can use it. If\n"
        "  True, then other transforms can attach it by its name (:meth:`PipelineTransform.attach_global`), and the\n"
        "  driver can read it (:meth:`get_global`). The transforms inside an :class:`RfiMaskPipeline` can't create or attach\n"
        "  globals, since they work at another frequency resolution.\n"
        "- ``persistent``: if False, then the contents are undefined at the start of a batch. If True, then the array\n"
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
        "  of it in every batch, and nobody else modifies it.\n"
        "- global, persistent: for feedback from a late step of the chain to an early step of the next chunk. Any\n"
        "  transform can attach it, before or after its creator, and read and write it. A reader sees what was written\n"
        "  last: if the writer is a later transform, then that was in the previous chunk.\n"
        "\n"
        "**Chunks and batches.** A *chunk* is the pipeline's unit of time: ``nt_unpadded`` new samples, which is\n"
        "``time_samples_per_chunk`` of the dedispersion config. The arrays also have the postpadding, which is not a part\n"
        "of the chunk (see :class:`PipelineTransform`).\n"
        "\n"
        "One chain processes all beams of a GPU, in batches. These numbers are from the dedispersion config:\n"
        "\n"
        "- B = ``beams_per_batch``: beams in one batch, the length of the beam axis.\n"
        "- nbatches = ``beams_per_gpu / beams_per_batch``: batches per chunk.\n"
        "- S = ``num_active_batches``: how many batches can be in progress on the GPU at the same time.\n"
        "\n"
        "So batch number n = 0, 1, 2, ..., counted over all chunks, is batch ``n % nbatches`` of chunk ``n // nbatches``.\n"
        "\n"
        "The context keeps the batches apart. It has one copy of each persistent array for each batch, and S copies of all\n"
        "others, including the intensity and the RFI mask. Batch number n uses copy ``n % S``, its *slot*. Inside a batch, ``ctx[...]`` is the right copy, so a transform\n"
        "doesn't have to know about the batches.\n"
        "\n"
        "The driver::\n"
        "\n"
        "    chain = Pipeline(...)               # or any other PipelineTransform\n"
        "    ctx = PipelineContext(chain, plan, beam_ids, initial_t0)     # initializes all transforms, in order\n"
        "    ctx.allocate(gpu_allocator, host_allocator)                  # ctx.resource_tracker says how much memory this needs\n"
        "\n"
        "    streams = [cp.cuda.Stream() for _ in range(S)]\n"
        "\n"
        "    for ichunk in range(nchunks):\n"
        "        for ibatch in range(nbatches):\n"
        "            stream = streams[(ichunk * nbatches + ibatch) % S]\n"
        "            with ctx.batch(ichunk, ibatch, stream):      # also makes the stream current\n"
        "                ...                                      # fill ctx.intensity and ctx.rfi_mask\n"
        "                chain.launch(ctx)\n"
        "                a = ctx.get_global('name')               # this batch's results\n"
        "                ...                                      # use them\n"
        "\n"
        "The :class:`~pirate_frb.DedispersionPlan` ``plan`` also says what the data look like, see :class:`PipelineTransform`.\n"
        "\n"
        "**Rules for the batches.** If one is broken, then :meth:`batch` raises an exception:\n"
        "\n"
        "- The order is ``(ichunk, ibatch)`` = (0,0), (0,1), ..., (0,nbatches-1), (1,0), ... No batch is skipped or repeated.\n"
        "- Batch number n is on the same CUDA stream as batch number n-S. The usual choices are S streams in rotation, or one\n"
        "  stream for everything.\n"
        "- A transform can only be used in one context, and a context for one stream of chunks: to start again\n"
        "  from \"no history\", make a new chain and a new context.\n"
        "\n"
        "**Using the arrays.** ``ctx[a]`` is the array that the :class:`PipelineArray` ``a`` describes: a cupy array which\n"
        "is a view of the context's memory. This, :meth:`get_global`, ``ctx.intensity`` and ``ctx.rfi_mask`` only work inside a batch. An array that you got there can be\n"
        "used on the stream of the batch:\n"
        "\n"
        "- if it is persistent, until the end of the batch;\n"
        "- if it is not, also later, until batch number n+S begins.\n"
        "\n"
        "This needs no synchronization. If another stream uses the array, then two waits are needed: that stream must wait for the\n"
        "stream of the batch, and the stream of the batch must wait for the other one, before the batch ends (persistent), or before\n"
        "batch number n+S begins (otherwise).\n"
        "\n"
        "**Errors.** If :meth:`batch` or ``launch()`` refuses its arguments, then nothing has happened, and you can correct the mistake\n"
        "and try again. (If ``launch()`` does, then this must be in the same batch.) After any other exception inside a batch, e.g. in the\n"
        "``launch_inner()`` of a transform, the context can't be used any more, since the persistent arrays may be half updated.\n"
        "\n"
        "One thread at a time may use the context.\n"
        "\n"
        "For a container, i.e. a transform that runs others: :meth:`push_scope` and :meth:`pop_scope`.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``intensity``, ``rfi_mask`` (cupy.ndarray) -- the arrays that the current transform works on, inside a batch: shapes\n"
        "  (nbeams, nfreq, nt_padded), float32, and (nbeams, nfreq_coarse, nt_padded//32), uint32. For the driver, these are the chain's. Inside\n"
        "  an :class:`RfiMaskPipeline`, the intensity is another array.\n"
        "- ``ichunk``, ``ibatch`` (int), ``t0`` (int), ``beam_ids`` (list of int, length B) -- describe the current batch: the number of the chunk,\n"
        "  counted from the start of the stream, and of the batch; the absolute index (counted from FPGA count 0) of the time sample\n"
        "  ``intensity[:,:,0]``; and the ids of the beams.\n"
        "- ``initial_t0``, ``beam_ids_per_gpu`` -- the constructor's arguments.\n"
        "- ``cuda_device_id`` (int) -- the CUDA device that was current at construction. The chain runs there.\n"
        "- ``is_allocated`` (bool).\n"
        "- ``resource_tracker`` (ResourceTracker) -- what :meth:`allocate` will allocate, e.g. ``resource_tracker.get_gmem_footprint()``: the\n"
        "  arrays of the context, and the memory of the transforms (see :meth:`PipelineTransform.allocate_inner`). A copy. GPU memory that doesn't\n"
        "  come from the allocators is not counted: the tables that transforms upload in their initialization, and the memory pool of cupy, which\n"
        "  transforms in python use for temporary arrays. In our CHIME pipelines, this is up to 1.5 GB. So a pool must leave some of the GPU free.\n"
        "  The bandwidths are incomplete, since most transforms don't report any.\n"
        "- ``input_nbytes``, ``scratch_nbytes``, ``persistent_nbytes``, ``global_nbytes`` (int) -- sizes of the memory blocks for ONE batch: the\n"
        "  intensity and the RFI mask; the scratch arrays; all persistent arrays; and the globals that aren't persistent. :meth:`allocate` allocates\n"
        "  nbatches copies of the persistent arrays, and S of the others. The sizes can be used before.\n")

        // keep_alive<1,2>: the python object of the context keeps the chain. So the chain, which also has GPU memory, is destroyed after the
        // context's destructor has waited for the GPU.
        .def(py::init<PipelineTransform &, const std::shared_ptr<DedispersionPlan> &, const std::vector<long> &, long>(),
            py::arg("chain"), py::arg("plan").none(false), py::arg("beam_ids"), py::arg("initial_t0"),
            py::keep_alive<1, 2>(),
            "Initializes the chain (a :class:`PipelineTransform`) with a :class:`~pirate_frb.DedispersionPlan`, see\n"
            ":meth:`PipelineTransform.initialize`. The chain runs on the CUDA device that is current now. Nothing large is allocated\n"
            "yet.\n"
            "\n"
            "``beam_ids`` has one id for each of the ``beams_per_gpu`` beams, all different, in [0, 2**32), and in any order. The first\n"
            "``beams_per_batch`` are batch 0, and so on. ``initial_t0`` is the absolute index (counted from FPGA count 0) of the first\n"
            "time sample of chunk 0. Then chunk k starts at ``t0 = initial_t0 + k * nt_unpadded``.")

        .def("allocate", &PipelineContext::allocate, py::arg("gpu_allocator"), py::arg("host_allocator"), py::call_guard<py::gil_scoped_release>(),
            "Allocates the memory of the context and of its transforms. To be called once, with ``cuda_device_id`` as the current device.\n"
            "\n"
            "The arguments are two :class:`~pirate_frb.core.BumpAllocator`. Without a pool::\n"
            "\n"
            "    ctx.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost | af_zero', -1))\n"
            "\n"
            "A pool needs the same flags, and the capacities that ``resource_tracker`` says. The memory of ``gpu_allocator`` must be on this device. Other threads can use the host allocator at the\n"
            "same time, but not the GPU allocator.\n"
            "\n"
            "Waits for everything that is queued on the device, including what the transforms have uploaded in\n"
            "their initialization. So the first batch can be on any stream. After an exception, the context can't be used any more, unless\n"
            "it was about the device or the flags.")

        .def("__getitem__", [](const PipelineContext &self, const PipelineArray<void> &a) { return self[a]; }, py::arg("a"))
        .def("get_global", &PipelineContext::get_global<void>, py::arg("name"),
            "The global with this name, as a cupy array, for the driver. Raises an exception if there is none, or outside of a batch.")
        .def("get_tree_arrays", &PipelineContext::get_tree_arrays<void>, py::arg("name"),
            "Same, for globals with one array per dedispersion tree: a list with ``name_0``, ``name_1``, ... For example,\n"
            "``ctx.get_tree_arrays('coarse_snr')``, see :meth:`PipelineTransform.create_tree_arrays`.")
        .def("has_global", &PipelineContext::has_global, py::arg("name"),
            "Whether there is a global with this name. Can be used at any time.")
        .def("find_global", &PipelineContext::find_global, py::arg("name"),
            "The description of the global with this name, a :class:`PipelineArray` with its shape and dtype. Can be used at any time. Raises\n"
            "an exception if there is none.")

        .def("push_scope", [](PipelineContext &self, const PipelineArray<void> &intensity) { self.push_scope(intensity); }, py::arg("intensity"),
            "For a container: until :meth:`pop_scope`, the transforms work on another intensity. This is a :class:`PipelineArray`, usually a scratch\n"
            "array of the container, with ``shape_per_beam`` = (number of channels, nt_padded). To be called twice, with the same array:\n"
            "\n"
            "- In ``initialize_inner()``, before the elements are initialized. They can't create or attach globals.\n"
            "- In ``launch_inner()``, before the elements are launched.")
        .def("pop_scope", &PipelineContext::pop_scope, "See :meth:`push_scope`.")

        .def_property_readonly("intensity", &PipelineContext::intensity)
        .def_property_readonly("rfi_mask", &PipelineContext::rfi_mask)

        // For the python method batch().
        .def("_begin_batch", [](PipelineContext &self, long ichunk, long ibatch, uintptr_t stream_ptr) {
                self.begin_batch(ichunk, ibatch, reinterpret_cast<cudaStream_t>(stream_ptr));
            },
            py::arg("ichunk"), py::arg("ibatch"), py::arg("stream_ptr"), py::call_guard<py::gil_scoped_release>())
        .def("_end_batch", &PipelineContext::end_batch, py::call_guard<py::gil_scoped_release>())

        .def("poison_for_test", &PipelineContext::poison_for_test, py::call_guard<py::gil_scoped_release>(),
            "For tests, at the beginning of a batch: fills all arrays that aren't persistent, including the intensity and the RFI mask, with bytes 0xff, i.e. NaN for floating-point\n"
            "arrays, to detect a transform that reads what it hasn't written. Only fills the copies of this batch.")

        .def_readonly("beam_ids_per_gpu", &PipelineContext::beam_ids_per_gpu)
        .def_readonly("initial_t0", &PipelineContext::initial_t0)
        .def_readonly("t0", &PipelineContext::t0)
        .def_readonly("beam_ids", &PipelineContext::beam_ids)
        .def_readonly("ichunk", &PipelineContext::ichunk)
        .def_readonly("ibatch", &PipelineContext::ibatch)
        .def_readonly("cuda_device_id", &PipelineContext::cuda_device_id)
        .def_property_readonly("resource_tracker", [](const PipelineContext &self) { return self.resource_tracker; })    // a copy
        .def_property_readonly("is_allocated", &PipelineContext::is_allocated)
        .def_property_readonly("input_nbytes", &PipelineContext::input_nbytes)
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
        .def_readwrite("prelude_timescale", &PipelineTransform::prelude_timescale)
        .def_readwrite("resource_tracker", &PipelineTransform::resource_tracker)

        .def("launch",
            [](const PipelineTransform &self, PipelineContext &ctx, uintptr_t stream_ptr) {
                self.launch(ctx, reinterpret_cast<cudaStream_t>(stream_ptr));
            },
            py::arg("ctx"), py::arg("stream_ptr"),
            py::call_guard<py::gil_scoped_release>(),   // async launch; a python subclass re-acquires
            "The raw form of launch(), where stream_ptr is an integer. Python callers use the injected\n"
            "launch(ctx), which wraps this.")

        // For a container that is written in python. (The constructor of PipelineContext, and the two pipeline classes, are C++, and don't use
        // these bindings.) It keeps the GIL, since it calls the initialize_inner() of python transforms.
        .def("initialize", &PipelineTransform::initialize, py::arg("plan").none(false), py::arg("ctx"),
            "The second stage of the initialization, see the class docstring. To be called once: by the constructor of\n"
            ":class:`PipelineContext` for the outermost transform of a chain, and by ``initialize_inner()`` of a container for its\n"
            "elements.\n"
            "\n"
            "Checks the :class:`~pirate_frb.DedispersionPlan` ``plan``, sets the attributes that depend on it (``nbeams``, ``nfreq``, ...), then calls\n"
            ":meth:`initialize_inner`. Raises RuntimeError if there is no plan, if its config breaks one of the rules in the\n"
            "class docstring, if the plan doesn't have what ``uses_dedispersion_kernels`` says, or if the transform was\n"
            "initialized before. After an exception, the transform can't be used any more.")

        .def("initialize_inner", &PipelineTransform::initialize_inner, py::arg("ctx"),
            "The transform's own part of :meth:`initialize`, which calls it: computes what depends on the data, and declares the\n"
            "arrays that the transform needs in ``ctx``, a :class:`PipelineContext`. By default, it does nothing.")

        .def("allocate_inner", &PipelineTransform::allocate_inner, py::arg("gpu_allocator"), py::arg("host_allocator"),
            "For a transform with memory that is not in the :class:`PipelineContext`, e.g. a :class:`~pirate_frb.GpuDedisperser`.\n"
            ":meth:`PipelineContext.allocate` calls it, once for every transform of the chain. (So a container doesn't call it for its\n"
            "elements.) By default, it does nothing.\n"
            "\n"
            "The arguments are two :class:`~pirate_frb.core.BumpAllocator`. Their memory is zeroed (on the GPU, asynchronously), and the host\n"
            "memory is registered with CUDA. Must allocate what ``resource_tracker`` says, which :meth:`initialize_inner` sets. For example::\n"
            "\n"
            "    def initialize_inner(self, ctx):\n"
            "        self.dd = GpuDedisperser(self.dedispersion_plan, self.cuda_device_id, shared_host_allocator=True)\n"
            "        self.resource_tracker += self.dd.resource_tracker\n"
            "\n"
            "    def allocate_inner(self, gpu_allocator, host_allocator):\n"
            "        self.dd.allocate(gpu_allocator, host_allocator)\n")

        // The two flags are keyword-only in python, so that one can see in the call what they are.
        .def("create_array",
            [](PipelineTransform &self, PipelineContext &ctx, const std::string &name, const std::vector<long> &shape_per_beam, Dtype dtype,
               bool is_global, bool persistent) {
                return self.create_array(ctx, name, shape_per_beam, dtype, is_global, persistent);
            },
            py::arg("ctx"), py::arg("name"), py::arg("shape_per_beam"), py::arg("dtype"), py::kw_only(), py::arg("is_global"),
            py::arg("persistent"),
            "Declares an array of this transform, and returns a :class:`PipelineArray`. To be called from\n"
            "``initialize_inner()``, like :meth:`attach_global`. For example::\n"
            "\n"
            "    self.pa_avg = self.create_array(ctx, 'avg', (self.nfreq,), 'float32', is_global=False, persistent=True)\n"
            "\n"
            "- ``name``: must be unique among the private arrays of the transform (if ``is_global``: among all\n"
            "  globals).\n"
            "- ``shape_per_beam``: the shape without the beam axis. So ``ctx[a]`` has shape ``(nbeams, *shape_per_beam)``. An\n"
            "  empty tuple means one number per beam. Dimensions can be zero.\n"
            "- ``is_global``: whether other transforms can attach the array by its name, and the code that launches the chain can\n"
            "  read it. Not allowed inside an :class:`RfiMaskPipeline`.\n"
            "- ``persistent``: whether the array keeps its contents from one chunk to the next, and is zero before the first\n"
            "  chunk. See :class:`PipelineContext` for the four combinations of the two flags.\n")
        .def("attach_global",
            [](PipelineTransform &self, PipelineContext &ctx, const std::string &name, const optional<std::vector<long>> &shape_per_beam,
               Dtype dtype, bool persistent) {
                return self.attach_global(ctx, name, shape_per_beam, dtype, persistent);
            },
            py::arg("ctx"), py::arg("name"), py::arg("shape_per_beam") = py::none(), py::arg("dtype") = py::none(), py::kw_only(),
            py::arg("persistent") = false,
            "Gives this transform access to a global that another transform creates. Not allowed inside an :class:`RfiMaskPipeline`. Returns a\n"
            ":class:`PipelineArray`. All arguments must agree with those of the creator's :meth:`create_array`. This includes\n"
            "``persistent``, so that it is visible in both transforms.\n"
            "\n"
            "With ``persistent=False``, the creator must be an *earlier* transform, and this transform can only read the array. If the shape\n"
            "or the dtype is omitted, then any is accepted (see ``shape_per_beam`` and ``dtype`` of the PipelineArray that is\n"
            "returned).\n"
            "\n"
            "With ``persistent=True``, the creator can be an earlier or a later transform, and this transform can read and write the\n"
            "array. The shape and the dtype can't be omitted.")

        .def("create_tree_arrays", &PipelineTransform::create_tree_arrays<void>, py::arg("ctx"), py::arg("name"),
            "A shortcut for the globals that the transforms of a search have in common. Each of these names stands for one global\n"
            "per dedispersion tree, e.g. ``snrmap_weights_0``, ``snrmap_weights_1``, ... Returns a list of :class:`PipelineArray`, one for each\n"
            "tree ``t`` of ``dedispersion_plan.trees``.\n"
            "\n"
            "- ``'snrmap_weights'``: shape per beam ``(t.ndm_wt, t.nt_wt, N, P)`` (``t.wt_shape()`` without the beam axis), float32, not persistent.\n"
            "- ``'coarse_snr'``: ``(t.ndm_out, t.nt_out)``, the dtype of the dedispersion plan, not persistent.\n"
            "- ``'argmax_token'``: ``(t.ndm_out, t.nt_out)``, uint32, not persistent.\n"
            "- ``'unweighted_dd_variance'``: same shape as ``'snrmap_weights'``, float32, PERSISTENT, so that a transform that computes weights\n"
            "  can read it in the next chunk. This needs a lot of memory if there are many beams, since the context has a copy of\n"
            "  persistent arrays for every batch.\n"
            "\n"
            "To be called from ``initialize_inner()``. Raises RuntimeError if the name is another one, or if the transform doesn't have the\n"
            "flag ``uses_dedispersion_weights``. (Then the plan could be a placeholder.)")
        .def("attach_tree_arrays", &PipelineTransform::attach_tree_arrays<void>, py::arg("ctx"), py::arg("name"),
            "Same, for a transform that uses these globals, see :meth:`attach_global`. The creator of ``'unweighted_dd_variance'`` can be a later\n"
            "transform. That of the others must be an earlier one.")
        ;

    const JointSplineFitSettings dflt;
    // Pipeline: Python injections in pirate_frb/vibe_coded/Pipeline.py, which also has the class docstring (option 2 in
    // notes/docstrings.md): the yaml methods, clone() and __repr__.
    py::class_<Pipeline, PipelineTransform>(m, "Pipeline")
        .def(py::init([](const py::iterable &transforms) {
                return std::make_unique<Pipeline> (_transforms_from_python(transforms, "Pipeline"));
            }),
            py::arg("transforms"),
            "Create a Pipeline.\n"
            "\n"
            "Args:\n"
            "    transforms: one or more transforms (:class:`PipelineTransform` subclasses), all with the same\n"
            "        :class:`PipelineTransformParams`, and not initialized. E.g. ``Pipeline(p.transforms[:3])`` is the\n"
            "        beginning of the pipeline ``p``. An optional parameter can be missing in some of the transforms.\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: if there is no transform, or if the parameters disagree.\n"
            "    TypeError: if an element is not a transform.")

        .def_property_readonly("transforms",
            [](const py::object &self) { return _transforms_to_python(self.cast<const Pipeline &>().transforms, self); })

        .def("make_plan", &Pipeline::make_plan, py::arg("dedispersion_config"), py::kw_only(), py::arg("input_freq_descending"),
            py::call_guard<py::gil_scoped_release>(),
            "Makes a dedispersion plan that this pipeline can be initialized with.\n"
            "\n"
            "This takes a second if a transform runs dedispersion kernels, as :class:`ChimeDedisperser` does, and no time otherwise.\n"
            "A plan can be used for several pipelines, and does not have to come from this method: any complete plan is fine.\n"
            "\n"
            "Args:\n"
            "    dedispersion_config: a DedispersionConfig with a single frequency zone, and ``time_samples_per_chunk = nt_unpadded``.\n"
            "        It also has the number of beams and batches.\n"
            "    input_freq_descending: whether the first frequency channel of the data is the highest, as in CHIME's. (The\n"
            "        transforms only support True.)\n"
            "\n"
            "Returns:\n"
            "    A :class:`~pirate_frb.DedispersionPlan`.")
        ;

    // RfiMaskPipeline: Python injections in cpp_transforms.py: the yaml methods and __repr__.
    //
    // Skipped: the member 'pipeline', since python has its transforms in the attribute 'transforms'.
    py::class_<RfiMaskPipeline, PipelineTransform>(m, "RfiMaskPipeline",
        "An ordered list of transforms, run at the frequency resolution of the RFI mask.\n"
        "\n"
        "They run on a downsampled copy of the intensity and on the pipeline's mask.\n"
        "\n"
        "A port of rf_pipelines::wi_sub_pipeline. The old CHIME FRB search ran most of its RFI\n"
        "chain this way: at 1024 channels instead of 16384, so that 108 clippers cost a sixteenth\n"
        "of what they would at full resolution. One launch does two things:\n"
        "\n"
        "1. Downsample the intensity from ``nfreq`` to ``nfreq_coarse`` channels, into a scratch array, with\n"
        "   :class:`GpuWiDownsamplingKernel`: each downsampled sample is the mean of the good\n"
        "   samples of its ``nfreq/nfreq_coarse`` channels, or 0 if there are none. The time axis is\n"
        "   not downsampled.\n"
        "2. Run the transforms, in order, on the downsampled intensity, which is then their ``ctx.intensity``, and the SAME mask as outside, which\n"
        "   has ``nfreq_coarse`` channels already. So whatever they mask is masked for the transforms after the RfiMaskPipeline, too.\n"
        "\n"
        "Two consequences worth knowing: ``launch()`` never modifies the full-resolution INTENSITY,\n"
        "and whatever the transforms do to the downsampled intensity is discarded.\n"
        "The transforms' geometry is (nbeams, nfreq_coarse, nfreq_coarse, nt_unpadded, nt_postpadding), so\n"
        "they are initialized with a dedispersion config that has ``zone_nfreq = zone_nfreq_coarse``. The\n"
        "pipeline's own is (nbeams, nfreq, nfreq_coarse, nt_unpadded, nt_postpadding). The downsampled\n"
        "intensity covers all ``nt_padded`` samples.\n"
        "\n"
        "Since the transforms work at another frequency resolution, they can't create or attach globals (see\n"
        ":class:`PipelineContext`). So a transform that does, such as a variance estimator, or the :class:`RfiMaskExtractor`, must come after the\n"
        "RfiMaskPipeline, not inside.\n"
        "\n"
        "An RfiMaskPipeline is itself a transform, so it is normally\n"
        "one element of a :class:`Pipeline`.\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``transforms`` (tuple) -- the transforms, in launch order, at the inner geometry.\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` --\n"
        "  the FULL-RESOLUTION geometry.\n")
        .def(py::init([](const py::iterable &transforms) {
                return std::make_unique<RfiMaskPipeline> (_transforms_from_python(transforms, "RfiMaskPipeline"));
            }),
            py::arg("transforms"),
            "Create an RfiMaskPipeline.\n"
            "\n"
            "Args:\n"
            "    transforms: one or more transforms, all with the same :class:`PipelineTransformParams`. The initialization tells them\n"
            "        that the intensity has one channel per channel of the mask.\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: if the parameters disagree, or if a transform has ``uses_dedispersion_weights=True``: the search needs the\n"
            "        data at full resolution. The initialization raises it if ``nfreq == nfreq_coarse``, or if ``nfreq_coarse`` is\n"
            "        not a multiple of 32.\n"
            "    TypeError: if an element is not a transform.")

        .def_property_readonly("transforms",
            [](const py::object &self) { return _transforms_to_python(self.cast<const RfiMaskPipeline &>().pipeline->transforms, self); })
        ;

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
        "**Simulated noise.** Some subclasses use random numbers. They have a ``seed``, and then ``nt_unpadded`` and the\n"
        "context's ``initial_t0`` must be multiples of 128. There can be at most 64 beams. The noise is a function of (seed, beam id,\n"
        "channel, absolute time sample), the same one as in :class:`~pirate_frb.chimefrb.BonsaiMaskFiller`.\n"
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
            [](const JointFitTransform &self, PipelineContext &ctx, uintptr_t stream_ptr,
               const Array<int> &force_fail) {
                return self.launch_for_test(ctx, reinterpret_cast<cudaStream_t>(stream_ptr), force_fail);
            },
            py::arg("ctx"), py::arg("stream_ptr"), py::arg("force_fail"),
            py::call_guard<py::gil_scoped_release>())

        .def("launch_timed",
            [](const JointFitTransform &self, PipelineContext &ctx, uintptr_t stream_ptr) {
                return self.launch_timed(ctx, reinterpret_cast<cudaStream_t>(stream_ptr));
            },
            py::arg("ctx"), py::arg("stream_ptr"),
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
        "**The global with the weights** comes from an earlier transform, for example :class:`AspirationalDataWeights`. The\n"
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
        "(called via 'python -m pirate_frb test --vibe')");

    py::class_<CautiousDetrender, JointFitTransform>(m, "CautiousDetrender",
        "Turns raw intensity into data for the dedisperser: subtracts the baseline, fills the RFI mask with simulated noise, and\n"
        "scales every channel to a noise variance ``N_out`` that changes slowly in time. It reads the global ``V`` (the noise\n"
        "variance of every channel, from :class:`IntensityVarianceEstimator`), and creates the global ``N_out``.\n"
        "It is usually an element of a pipeline file, and constructed by :class:`Pipeline`.\n"
        ":class:`JointFitTransform` describes the spline fits, the state that they need, and failed fits.\n"
        "\n"
        "The last step is a detrender with equal weights in all channels, and without the mask. So it is the same linear\n"
        "operation in every chunk, and the variance of the dedispersed data can be predicted from ``N_out`` alone.\n"
        "\n"
        "Per beam:\n"
        "\n"
        "1. A joint spline fit to the raw data, with weight 1/Nhat at good samples. Here Nhat is V, or\n"
        "   ``mask_fill_variance_floor`` times a typical V, if that is larger. Good samples get the data minus\n"
        "   the fit, masked samples get noise of variance V. (As in :class:`~pirate_frb.chimefrb.MaskFillingJointDetrender`, simulated noise makes up\n"
        "   for the variance that the fit removes.)\n"
        "2. ``N_out`` is computed, and every channel is multiplied by sqrt(``N_out``/Nhat).\n"
        "3. The time fit, then the frequency fit, with weight 1 at every sample, also in dead channels.\n"
        "\n"
        ":class:`~pirate_frb.vibe_coded.ReferenceCautiousDetrender` defines the operation.\n"
        "\n"
        "**V = 0 means: don't use these 32 samples** (they are masked, or the channel is dead, or there are too few good samples\n"
        "for an estimate). Then all of them count as masked, and they are filled with noise of variance ``N_out``. So a channel that is\n"
        "dead, or that has died, fades out. The typical V is the median over channels of the last V > 0 in the chunk. If V = 0 in the\n"
        "whole chunk, then there is none, and everything counts as masked.\n"
        "\n"
        "**The choice of N_out.** Let g be the good fraction of 32 samples, or 0 if V = 0. Then ``N_out`` is the running average of g, times the\n"
        "running average of g/Nhat, times ``(nu/nu_mid)**(2*spectral_index)``. The averages have the time constant\n"
        "``n_out_timescale``, nu is the frequency of the channel, and nu_mid the geometric mean of the band's edges. If a\n"
        "fraction f of the data is good all the time, this is f**2/V (for a spectral index of 0), the variance after weighting with\n"
        "f/V. A channel that gets masked fades out, and one that comes back fades in. ``N_out`` can fall by at most a factor\n"
        "exp(-2t/``n_out_timescale``) in a time t.\n"
        "\n"
        "**The globals** are float32, with one value for every channel and 32 samples. ``V`` has shape (nbeams, nfreq, (nt_node + nt_padded)//32):\n"
        "it starts ``nt_node`` samples before the chunk. (This part is not used, since these samples must be treated as in\n"
        "the chunk before.) ``N_out`` has shape (nbeams, nfreq, nt_padded//32), and starts with the chunk. It is the variance of the noise\n"
        "before step 3. In a channel whose V is below the floor, the variance is different: usually smaller, and at most\n"
        "2 ``N_out``. In the postpadding, the last value of the chunk is repeated. Its unit is 1/intensity**2, and that of\n"
        "the output 1/intensity.\n"
        "\n"
        "**The start of a stream.** ``N_out`` starts from 0, and rises over ``n_out_timescale``.\n"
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
        "- ``pa_floored_counts`` (:class:`PipelineArray`) -- a counter in pstate, shape (nbeams,), int64: the channels whose last V > 0 in\n"
        "  the chunk is below the floor, summed over all launches.\n")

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

    // IntensityVarianceEstimator: Python injections in cpp_transforms.py (the yaml methods;
    // see the top of this file).
    py::class_<IntensityVarianceEstimator, PipelineTransform>(m, "IntensityVarianceEstimator",
        "Estimates the noise variance V of every channel, every 32 samples, from the raw data, and decides which data are\n"
        "good enough for the search. ``launch()`` creates the global ``V``, for later transforms that detrend and dedisperse\n"
        "the data. It doesn't change the intensity or the RFI mask. It is usually an element of a pipeline file, and constructed\n"
        "by :class:`Pipeline`.\n"
        "\n"
        "The noise can change quickly, for example if a bright source drifts through the beam, or if RFI comes\n"
        "and goes. So V at one moment only depends on the data within 0.8 seconds of it (if ``max_drift`` is 0.5),\n"
        "and there is no running average.\n"
        "\n"
        "Below, a *vbin* is 32 samples in time. Per beam:\n"
        "\n"
        "1. The scatter of the good samples around their own mean, for every channel and vbin. (So there is no\n"
        "   need to detrend first: the baseline changes little within 32 samples.)\n"
        "2. V is the value of a straight line in time, fitted to these numbers in the same channel. The line covers\n"
        "   ``0.4/max_drift`` seconds on each side of the vbin. V is never below the lowest value that is\n"
        "   possible if the noise changes by at most a fraction ``max_drift`` per second.\n"
        "3. V is set to 0 in dead channels.\n"
        "\n"
        "**V = 0 means: don't use this vbin.** A later transform should treat it like a masked one. These are the cases:\n"
        "\n"
        "- The vbin has less than two good samples, or a good sample is NaN or infinite. So V = 0 in every vbin that is masked.\n"
        "- The relative error of V, which follows from the number of good samples near the vbin, is ``max_sigma``\n"
        "  or more.\n"
        "- V is too low for a channel that receives the sky: less than ``min_V_local`` times the median of V\n"
        "  over the channels within 12.5 MHz, or less than ``min_V_band`` times the median over the band.\n"
        "\n"
        ":class:`~pirate_frb.vibe_coded.ReferenceIntensityVarianceEstimator` states the operation exactly.\n"
        "\n"
        "**The global** ``V`` has shape (nbeams, nfreq, (nt_lookback + nt_padded)//32), float32. It starts\n"
        "``nt_lookback`` samples BEFORE the chunk, unlike the ``V`` of other transforms: a detrender that also uses\n"
        "the data before the chunk needs its variance. Element [b,f,i] is for the samples\n"
        "``32*i - nt_lookback`` to ``32*i - nt_lookback + 31`` of the intensity. V doesn't contain the whole RFI mask: a masked\n"
        "sample has V > 0 if others in its vbin are good. The mask fillers also create a global ``V``, so a chain can have only\n"
        "one of these transforms.\n"
        "\n"
        "**Start of a stream.** Before the first chunk, V = 0. The first vbins of the first chunk are\n"
        "already used, although their lines have data on one side only.\n"
        "\n"
        "**Geometry:** ``nfreq`` is a multiple of 64 and ``nt_lookback`` a multiple of 32. The chunk must be long\n"
        "enough: ``nt_lookback/32 + line_halfwidth <= nt_unpadded/32``. A range of 25 MHz can have at most 1024\n"
        "channels (CHIME's 16384 channels are just wide enough).\n"
        "\n"
        "``nt_lookback`` is ``params.detrender_nt_node``, which is what the\n"
        "detrender needs, or 0 if the chain has no joint detrender. In a yaml file, every key is required::\n"
        "\n"
        "    class_name: IntensityVarianceEstimator\n"
        "    max_drift: 0.5           # fastest change of the noise by a source, as a fraction per second\n"
        "    max_sigma: 0.15          # V = 0 if its relative error is this large\n"
        "    min_V_local: 0.1         # V = 0 if it is less than this times the median within 12.5 MHz\n"
        "    min_V_band: 0.0003       # the same, for the median over the band\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``nbeams``, ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- see\n"
        "  :class:`PipelineTransform`.\n"
        "- ``nt_lookback`` -- ``params.detrender_nt_node``.\n"
        "- ``max_drift``, ``max_sigma``, ``min_V_local``, ``min_V_band`` -- the constructor arguments.\n"
        "- ``line_halfwidth`` (int) -- the line at vbin i is fitted to the vbins from ``i - line_halfwidth`` to\n"
        "  ``i + line_halfwidth``. Known after the initialization. 25 for CHIME.\n"
        "- ``nfreq_local`` (int) -- the number of channels in a local median, known after the initialization. 1024 for CHIME.\n"
        "- ``pa_line_V`` (:class:`PipelineArray`) -- V before step 3, a scratch array with the shape of V. For tests.\n"
        "- ``pa_local_median``, ``pa_band_median`` (:class:`PipelineArray`) -- the medians in step 3, scratch arrays of shape\n"
        "  (nbeams, nfreq/64, nt) and (nbeams, 1, nt), where nt is the time length of V. For tests.\n")

        .def(py::init<const PipelineTransform::Params &, double, double, double, double>(),
            py::arg("params"), py::arg("max_drift"), py::arg("max_sigma"), py::arg("min_V_local"), py::arg("min_V_band"),
            "Create an IntensityVarianceEstimator.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`PipelineTransformParams`. It must have the splines if the chain has a joint\n"
            "        detrender.\n"
            "    max_drift: the fastest change of the noise that a source in the beam can make, as a fraction\n"
            "        per second.\n"
            "    max_sigma: V = 0 if its relative error is this large or larger.\n"
            "    min_V_local, min_V_band: in [0, 1). V = 0 if it is less than this times its median over\n"
            "        the channels within 12.5 MHz, or over the band. 0 means no test.\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: on arguments that the class does not accept (see the class docstring).")

        .def_readonly("nt_lookback", &IntensityVarianceEstimator::nt_lookback)
        .def_readonly("max_drift", &IntensityVarianceEstimator::max_drift)
        .def_readonly("max_sigma", &IntensityVarianceEstimator::max_sigma)
        .def_readonly("min_V_local", &IntensityVarianceEstimator::min_V_local)
        .def_readonly("min_V_band", &IntensityVarianceEstimator::min_V_band)
        .def_property_readonly("line_halfwidth", _late("line_halfwidth", &IntensityVarianceEstimator::line_halfwidth))
        .def_property_readonly("nfreq_local", _late("nfreq_local", &IntensityVarianceEstimator::nfreq_local))
        .def_property_readonly("pa_line_V", [](const IntensityVarianceEstimator &self) { return PipelineArray<void> (self.pa_line_V); })
        .def_property_readonly("pa_local_median", [](const IntensityVarianceEstimator &self) { return PipelineArray<void> (self.pa_local_median); })
        .def_property_readonly("pa_band_median", [](const IntensityVarianceEstimator &self) { return PipelineArray<void> (self.pa_band_median); })

        .def_static("time_selected", &IntensityVarianceEstimator::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run a timing benchmark at CHIME's geometry (called via 'python -m pirate_frb time --vibe')")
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
            "(called via 'python -m pirate_frb time --vibe')")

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
