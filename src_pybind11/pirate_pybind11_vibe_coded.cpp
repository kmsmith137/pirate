// Python bindings for pirate_frb.vibe_coded: the transforms that are not ports of old CHIME code, and a ported
// kernel that they use. The C++ classes are defined in include/pirate/vibe_coded/*.hpp; see pirate_pybind11.cpp for the main module. The
// base class of the transforms is bound in pirate_pybind11_pipeline.cpp, which must be registered first.
//
// Most classes get a few more methods in python ("injections", see notes/pybind11.md): launch() with a default stream, the yaml
// methods of the transforms, conversions of arguments. They are in pirate_frb/vibe_coded/cpp_transforms.py. The function
// joint_spline_fit() has a python wrapper, in JointSplineFit.py.
//
// Class docstrings are here (option 1 in notes/docstrings.md).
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
#include "../include/pirate/vibe_coded/SweepWeightKernels.hpp"
#include "../include/pirate/vibe_coded/WrmsKernel.hpp"
#include "../include/pirate/PipelineTransform.hpp"
#include "../include/pirate/DedispersionConfig.hpp"
#include "../include/pirate/DedispersionPlan.hpp"
#include "pipeline_bindings.hpp"     // _late()

using namespace std;
using namespace ksgpu;
using namespace pirate::vibe_coded;
namespace py = pybind11;


namespace pirate {


void register_vibe_coded_bindings(pybind11::module &m)
{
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
        "**Arguments of the constructors.** The first argument of every subclass is ``params`` (:class:`~pirate_frb.pipeline.PipelineTransformParams`). It must\n"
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
        "- ``pa_saved_look``, ``pa_saved_mask`` (:class:`~pirate_frb.pipeline.PipelineArray`) -- the lookback in pstate: intensity, shape\n"
        "  (nbeams, nfreq, nt_node), and RFI mask, shape (nbeams, nfreq_coarse, nt_node//32).\n"
        "- ``pa_flag_counts``, ``pa_iteration_counts``, ``pa_failed_counts``, ``pa_limit_counts`` (:class:`~pirate_frb.pipeline.PipelineArray`) -- counters in\n"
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
        "pipeline file, and constructed by :class:`~pirate_frb.pipeline.Pipeline`.\n"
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
        "It is usually an element of a pipeline file, and constructed by :class:`~pirate_frb.pipeline.Pipeline`.\n"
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
        "- ``pa_averages`` (:class:`~pirate_frb.pipeline.PipelineArray`) -- the pstate array (nbeams, 2, nfreq) with the running averages of g and g/Nhat.\n"
        "- ``pa_floored_counts`` (:class:`~pirate_frb.pipeline.PipelineArray`) -- a counter in pstate, shape (nbeams,), int64: the channels whose last V > 0 in\n"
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
        "by :class:`~pirate_frb.pipeline.Pipeline`.\n"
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
        "  :class:`~pirate_frb.pipeline.PipelineTransform`.\n"
        "- ``nt_lookback`` -- ``params.detrender_nt_node``.\n"
        "- ``max_drift``, ``max_sigma``, ``min_V_local``, ``min_V_band`` -- the constructor arguments.\n"
        "- ``line_halfwidth`` (int) -- the line at vbin i is fitted to the vbins from ``i - line_halfwidth`` to\n"
        "  ``i + line_halfwidth``. Known after the initialization. 25 for CHIME.\n"
        "- ``nfreq_local`` (int) -- the number of channels in a local median, known after the initialization. 1024 for CHIME.\n"
        "- ``pa_line_V`` (:class:`~pirate_frb.pipeline.PipelineArray`) -- V before step 3, a scratch array with the shape of V. For tests.\n"
        "- ``pa_local_median``, ``pa_band_median`` (:class:`~pirate_frb.pipeline.PipelineArray`) -- the medians in step 3, scratch arrays of shape\n"
        "  (nbeams, nfreq/64, nt) and (nbeams, 1, nt), where nt is the time length of V. For tests.\n")

        .def(py::init<const PipelineTransform::Params &, double, double, double, double>(),
            py::arg("params"), py::arg("max_drift"), py::arg("max_sigma"), py::arg("min_V_local"), py::arg("min_V_band"),
            "Create an IntensityVarianceEstimator.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`~pirate_frb.pipeline.PipelineTransformParams`. It must have the splines if the chain has a joint\n"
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
        "``prelude_timescale``, see :class:`~pirate_frb.pipeline.PipelineTransform`.) This spares isolated bright pulses. But a\n"
        "pulsar with frequent bright pulses can switch on the masking by itself.\n"
        "\n"
        "The numpy class :class:`ReferenceNestedBoxClipper` has the exact definition.\n"
        "\n"
        "**The intensity must be detrended,** since no mean is subtracted. As for the other clippers, the\n"
        "RFI mask has one channel per channel of the intensity, so in a CHIME chain it goes inside an\n"
        ":class:`~pirate_frb.pipeline.RfiMaskPipeline`. The statistics cover the whole array, all ``nt_padded`` samples, and\n"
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
        "- ``pa_average`` (:class:`~pirate_frb.pipeline.PipelineArray`) -- with ``memory``, the pstate array with the running average,\n"
        "  one number per beam and half outer box in frequency.\n")

        .def(py::init<const PipelineTransform::Params &, const std::array<long,2> &, const std::array<long,2> &, double,
                      const std::optional<std::array<long,2>> &, const std::optional<std::array<double,2>> &>(),
            py::arg("params"), py::arg("outer"), py::arg("inner"), py::arg("sigma"), py::arg("lags"), py::arg("memory"),
            "Create a GpuNestedBoxClipper.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`~pirate_frb.pipeline.PipelineTransformParams`. The mask must have nfreq channels too (nfreq_coarse = nfreq).\n"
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
