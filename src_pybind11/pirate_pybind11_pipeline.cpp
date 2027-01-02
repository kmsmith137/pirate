// Python bindings for pirate_frb.pipeline: the classes that run a pipeline, and the base class of all transforms. The C++ classes are defined
// in include/pirate/{Pipeline,PipelineArray,PipelineContext,PipelineTransform,RfiMaskPipeline}.hpp; see pirate_pybind11.cpp for the main module.
//
// Most classes get a few more methods in python ("injections", see notes/pybind11.md): launch() with a default stream, the yaml methods.
// They are in pirate_frb/pipeline/, in a file with the name of the class.
//
// Class docstrings are here (option 1 in notes/docstrings.md), except for those of PipelineTransform and Pipeline, which are in python (option 2).

#define PY_ARRAY_UNIQUE_SYMBOL PyArray_API_pirate
#define NO_IMPORT_ARRAY  // Secondary file: don't call _import_array()
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <optional>
#include <pybind11/stl.h>
#include <ksgpu/pybind11.hpp>

#include "../include/pirate/BumpAllocator.hpp"
#include "../include/pirate/DedispersionConfig.hpp"
#include "../include/pirate/CudaStreamPool.hpp"
#include "../include/pirate/Dedisperser.hpp"
#include "../include/pirate/DedispersionPlan.hpp"
#include "../include/pirate/Pipeline.hpp"
#include "../include/pirate/PipelineArray.hpp"
#include "../include/pirate/PipelineContext.hpp"
#include "../include/pirate/PipelineDedisperser.hpp"
#include "../include/pirate/PipelineTransform.hpp"
#include "../include/pirate/RfiMaskPipeline.hpp"
#include "pipeline_bindings.hpp"     // _late()

using namespace std;
using namespace ksgpu;
namespace py = pybind11;


namespace pirate {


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
                                 " not subclass PipelineTransform; see pirate_frb.pipeline.utils for what a transform is");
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
    // PythonTransform._dispatch_launch_inner() (pirate_frb/pipeline/PythonTransform.py),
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
                                     " PythonTransform (pirate_frb.pipeline), not from"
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


void register_pipeline_bindings(pybind11::module &m)
{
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

    // PipelineContext: Python injections in PipelineContext.py:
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
        "**Streams.** All streams belong to the driver, and the context only uses them. Each batch runs on the stream that the driver passes to\n"
        ":meth:`batch`. If the chain has a dedisperser, then it copies data between GPU and host on other streams. These are the copy streams of a\n"
        ":class:`~pirate_frb.core.CudaStreamPool`, which the driver passes to the constructor. Only the pool's copy streams are used, and not its\n"
        "compute streams. But the driver can use these for the batches, and ``high_priority_h2g_stream`` to upload its data. For example, if ``raw`` is a list of S\n"
        "arrays on the GPU::\n"
        "\n"
        "    pool = CudaStreamPool(num_compute_streams=S)\n"
        "    ctx = PipelineContext(chain, plan, beam_ids, initial_t0, pool_for_copy_streams=pool)\n"
        "    ctx.allocate(gpu_allocator, host_allocator)\n"
        "\n"
        "    (h2g, streams, done) = (pool.high_priority_h2g_stream, pool.compute_streams, [None] * S)\n"
        "\n"
        "    for n in range(nchunks * nbatches):\n"
        "        (i, stream) = (n % S, streams[n % S])\n"
        "        if done[i] is not None:\n"
        "            h2g.wait_event(done[i])                  # batch number n-S has finished reading raw[i]\n"
        "        raw[i].set(host_data[n], stream=h2g)         # host_data[n] must not change until the copy is done\n"
        "        stream.wait_event(h2g.record())              # the batch waits for the upload\n"
        "\n"
        "        with ctx.batch(*divmod(n, nbatches), stream):\n"
        "            ...                                      # compute ctx.intensity and ctx.rfi_mask from raw[i]\n"
        "            done[i] = stream.record()\n"
        "            chain.launch(ctx)\n"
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
        "- ``pool_for_copy_streams`` (:class:`~pirate_frb.core.CudaStreamPool` or None) -- the constructor's argument. For a transform that copies data\n"
        "  between GPU and host on streams of its own. If it is None, then such a transform must raise an exception in its ``initialize_inner()``, and not\n"
        "  fall back on another stream: the results would be correct, but it could be slow for no visible reason. The pool's compute streams are not for transforms.\n"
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
        .def(py::init<PipelineTransform &, const std::shared_ptr<DedispersionPlan> &, const std::vector<long> &, long, const std::shared_ptr<CudaStreamPool> &>(),
            py::arg("chain"), py::arg("plan").none(false), py::arg("beam_ids"), py::arg("initial_t0"), py::kw_only(), py::arg("pool_for_copy_streams") = py::none(),
            py::keep_alive<1, 2>(),
            "Initializes the chain (a :class:`PipelineTransform`) with a :class:`~pirate_frb.DedispersionPlan`, see\n"
            ":meth:`PipelineTransform.initialize`. The chain runs on the CUDA device that is current now. Nothing large is allocated\n"
            "yet.\n"
            "\n"
            "``beam_ids`` has one id for each of the ``beams_per_gpu`` beams, all different, in [0, 2**32), and in any order. The first\n"
            "``beams_per_batch`` are batch 0, and so on. ``initial_t0`` is the absolute index (counted from FPGA count 0) of the first\n"
            "time sample of chunk 0. Then chunk k starts at ``t0 = initial_t0 + k * nt_unpadded``.\n"
            "\n"
            "``pool_for_copy_streams`` is a :class:`~pirate_frb.core.CudaStreamPool`, see \"Streams\" in the class docstring. It is required if the chain\n"
            "has a dedisperser. Most other chains don't need it. Its compute streams are not used.")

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
        .def_readonly("pool_for_copy_streams", &PipelineContext::pool_for_copy_streams)
        .def_property_readonly("resource_tracker", [](const PipelineContext &self) { return self.resource_tracker; })    // a copy
        .def_property_readonly("is_allocated", &PipelineContext::is_allocated)
        .def_property_readonly("input_nbytes", &PipelineContext::input_nbytes)
        .def_property_readonly("scratch_nbytes", &PipelineContext::scratch_nbytes)
        .def_property_readonly("persistent_nbytes", &PipelineContext::persistent_nbytes)
        .def_property_readonly("global_nbytes", &PipelineContext::global_nbytes)
        ;

    // PipelineTransform::Params: Python injections in PipelineTransform.py:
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
        "  (see :class:`~pirate_frb.vibe_coded.JointFitTransform`): the time samples between the nodes of the splines in time, and the number of\n"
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
    // pirate_frb/pipeline/PipelineTransform.py, which also carries the class docstring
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
            "        pool = ctx.pool_for_copy_streams        # here, this must not be None\n"
            "        self.dd = GpuDedisperser(self.dedispersion_plan, self.cuda_device_id, g2h_stream=pool.g2h_stream,\n"
            "                                 dd_h2g_stream=pool.low_priority_h2g_stream, et_h2g_stream=pool.high_priority_h2g_stream,\n"
            "                                 shared_host_allocator=True)\n"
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

    // Pipeline: Python injections in pirate_frb/pipeline/Pipeline.py, which also has the class docstring (option 2 in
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
        ;

    // RfiMaskPipeline: Python injections in RfiMaskPipeline.py: the yaml methods and __repr__.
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
        "1. Downsample the intensity from ``nfreq`` to ``nfreq_coarse`` channels, into a scratch\n"
        "   array: each downsampled sample is the mean of the good\n"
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
            "        data at full resolution. The initialization raises it if ``nfreq == nfreq_coarse``.\n"
            "    TypeError: if an element is not a transform.")

        .def_property_readonly("transforms",
            [](const py::object &self) { return _transforms_to_python(self.cast<const RfiMaskPipeline &>().pipeline->transforms, self); })

        .def_static("time_selected", &RfiMaskPipeline::time_selected,
            py::call_guard<py::gil_scoped_release>(),
            "Run timing benchmarks of the downsampling (called via 'python -m pirate_frb time --pipe')")
        ;

    // PipelineDedisperser: Python injections in PipelineDedisperser.py: the yaml methods.
    //
    // The destructor waits for the GPU and for the dedisperser's worker thread, so it releases the GIL, like the one of GpuDedisperser.
    py::class_<PipelineDedisperser, PipelineTransform>(m, "PipelineDedisperser", py::release_gil_before_calling_cpp_dtor(),
        "The dedisperser, as the last transform of a chain. It uses peak-finding weights from an earlier transform.\n"
        "\n"
        "A thin wrapper around :class:`~pirate_frb.GpuDedisperser`, which does all the computation. It reads the chunk, but not its postpadding, and\n"
        "changes neither the intensity nor the RFI mask. It doesn't look at the mask: an earlier transform must have replaced the masked samples, by\n"
        "noise (a mask filler) or by 0 (e.g. :class:`~pirate_frb.vibe_coded.JointDetrender`). As everywhere in a chain, frequency channel 0 has the HIGHEST\n"
        "frequency.\n"
        "\n"
        "**It needs streams** for copies between GPU and host: pass a :class:`~pirate_frb.core.CudaStreamPool` to the constructor of the\n"
        ":class:`PipelineContext` (``pool_for_copy_streams``).\n"
        "\n"
        "**Globals** (see :class:`PipelineContext`), where ``i`` is the tree. The shapes are attributes of the tree, ``plan.trees[i]``, with ``N`` frequency\n"
        "subbands and ``P`` peak-finding profiles:\n"
        "\n"
        "- Reads ``snrmap_weights_{i}``, shape (nbeams, ndm_wt, nt_wt, N, P), float32: the chunk's peak-finding weights. They must be finite and\n"
        "  nonnegative, which is not checked.\n"
        "- Creates ``coarse_snr_{i}``, shape (nbeams, ndm_out, nt_out), float32: the SNR map, i.e. the weighted peak-finder output, maximized over each\n"
        "  coarse cell's trials.\n"
        "- Creates ``argmax_token_{i}``, shape (nbeams, ndm_out, nt_out), uint32: which trial that was; see ``plan.decode_argmax()``.\n"
        "- Creates ``unweighted_dd_variance_{i}``, shape (nbeams, ndm_wt, nt_wt, N, P), float32, persistent, if the constructor's\n"
        "  ``unweighted_dd_variance`` is True: the measured variance of the peak finder's output BEFORE weights are applied, with one element for\n"
        "  each weight. See below.\n"
        "\n"
        "**unweighted_dd_variance_{i}.** The peak finder convolves the dedispersed data with each profile, multiplies the result x by a weight, and\n"
        "takes the maximum. Each element of this global is the mean of x^2 over everything that is multiplied by the same weight. So for noise, weight^2\n"
        "times variance should be 1. An earlier transform can read it in the next chunk, and compute the next weights from it (e.g.\n"
        ":class:`~pirate_frb.chimefrb.BonsaiSnrmapWeights`). The driver can use it to check the weights (e.g. :class:`~pirate_frb.chimefrb.ChimeRunWriter`).\n"
        "\n"
        "- The mean is over ALL time samples, but the peak finder evaluates a wide profile only at every 2nd, 4th or 8th sample. For noise, the\n"
        "  expected value is the same.\n"
        "- One time cell of the weights must have a multiple of 32 time samples of the tree. That is, all ``wt_time_downsampling`` in the\n"
        "  dedispersion config must be at least 32. Otherwise the initialization raises an exception.\n"
        "- At CHIME's size, it makes the dedisperser 2 to 3 times slower, and costs 1 to 3 GB of GPU memory. (A table with the numbers for our\n"
        "  dedispersion files is in notes/vibe_coded.md.)\n"
        "- It is persistent, so there is one copy for each batch of beams. With many beams, this is a lot of memory (up to 36 MB per beam at CHIME's\n"
        "  size). Then it's best to leave it out, if no transform reads it.\n"
        "\n"
        "**The dedispersion plan** must have the kernels, for data with the highest frequency first: ``DedispersionPlan(config,\n"
        "input_freq_descending=True)``. The config must be float32, the dtype of the intensity.\n"
        "\n"
        "**Memory.** 5 to 8 GB on the GPU for one beam at CHIME's size, nearly all of it in the ``GpuDedisperser``. This memory does not belong to the\n"
        "context, and is freed with this transform. But :meth:`PipelineContext.allocate` allocates it, from the same allocators as the arrays of the\n"
        "context. If ``max_gpu_clag`` in the config is small, then a part of the ring buffer is in host memory.\n"
        "\n"
        "**Batches of beams.** The ``GpuDedisperser`` keeps the batches apart, and orders all accesses to its own memory. Its rules for the order and\n"
        "the streams of the launches are those of :class:`PipelineContext`.\n"
        "\n"
        "In a yaml file::\n"
        "\n"
        "    {class_name: PipelineDedisperser, unweighted_dd_variance: true}\n"
        "\n"
        "Attributes (read-only):\n"
        "\n"
        "- ``unweighted_dd_variance`` (bool) -- the constructor's argument.\n"
        "- ``dd`` -- the :class:`~pirate_frb.GpuDedisperser`, or None before the initialization.\n")
        // noconvert(): otherwise, any object would be accepted as a bool.
        .def(py::init<const PipelineTransform::Params &, bool>(), py::arg("params"), py::kw_only(), py::arg("unweighted_dd_variance").noconvert(),
            "Create a PipelineDedisperser. The initialization makes the GpuDedisperser.\n"
            "\n"
            "Args:\n"
            "    params: a :class:`PipelineTransformParams`.\n"
            "    unweighted_dd_variance (bool): whether to compute and create the globals ``unweighted_dd_variance_{i}``.\n"
            "\n"
            "Raises:\n"
            "    RuntimeError: by the initialization, if the context has no ``pool_for_copy_streams``, if the plan has no kernels, if the config\n"
            "        is not float32, if the weights have too few time samples per cell for ``unweighted_dd_variance``, or if a kernel is not\n"
            "        compiled (the kernel registry's message).")

        .def_readonly("unweighted_dd_variance", &PipelineDedisperser::unweighted_dd_variance)
        .def_readonly("dd", &PipelineDedisperser::dd)
        ;
}


}  // namespace pirate
