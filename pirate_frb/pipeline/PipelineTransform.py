"""The python side of PipelineTransform, the base class of every transform, C++ or python, and of PipelineTransformParams.

The two classes are C++ (include/pirate/PipelineTransform.hpp), bound in src_pybind11/pirate_pybind11_pipeline.cpp. This file adds python
methods, with ksgpu.inject_methods. All transforms inherit them. A transform written in python has another base class in between:
PythonTransform.
"""

import ksgpu

from ..pirate_pybind11 import PipelineTransform, PipelineTransformParams


@ksgpu.inject_methods(PipelineTransformParams)
class PipelineTransformParamsInjections:
    # No class docstring here: PipelineTransformParams' docstring lives in the pybind11 binding (option 1 in
    # notes/docstrings.md).

    # All parameters: the names of the constructor's arguments, and of the attributes.
    names = ('nt_unpadded', 'nt_postpadding', 'detrender_nt_node', 'detrender_nfreq_intervals', 'seed')

    def replace(self, **kwargs):
        """A copy with other values for the given parameters, e.g. ``params.replace(seed=5)``."""
        return PipelineTransformParams(**{**{k: getattr(self, k) for k in self.names}, **kwargs})

    def __repr__(self):
        given = [f'{k}={getattr(self, k)}' for k in self.names if (k == 'nt_postpadding') or getattr(self, k)]
        return f'PipelineTransformParams({", ".join(given)})'


@ksgpu.inject_methods(PipelineTransform)
class PipelineTransformInjections:
    """Base class of every transform, which is anything that a pipeline can run.

    The pipelines are :class:`Pipeline` and :class:`RfiMaskPipeline`.

    A transform processes one chunk of data after another: an intensity array of shape
    (nbeams, nfreq, nt_padded) and its RFI mask, in place, on the GPU, through :meth:`launch`,
    which makes some checks and then runs the transform's computation. Which of the
    two arrays a transform modifies is stated in its class docstring.

    **A transform is initialized in two stages.** The reason is that a real-time server reads its yaml files when it starts, but learns the
    shape of the data much later.

    1. The **constructor** knows what is in the yaml file: the transform's own parameters, and ``params``. It checks everything that can be
       checked with these, so that a bad file is refused immediately. It doesn't use the GPU.
    2. :meth:`initialize` also knows the data and the search (a :class:`~pirate_frb.DedispersionPlan`): the number of beams, the
       frequency channels, the length of a time sample. It is called by the constructor of :class:`PipelineContext`.

    **The dedispersion plan** is the plan for a dedispersion config, which defines the data that the transform receives, and the search.

    - If there is no search, use the config from
      :meth:`DedispersionConfig.make_placeholder_for_rfi() <pirate_frb.DedispersionConfig.make_placeholder_for_rfi>`.
    - Most transforms only need a "minimal" plan, ``DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)``.
      One that runs dedispersion kernels (:class:`~pirate_frb.pipeline.PipelineDedisperser`) needs ``DedispersionPlan(config,
      input_freq_descending=True)``, which takes a second to construct. The attribute ``uses_dedispersion_kernels`` says which.

    Rules for the dedispersion config:

    - There is one frequency zone.
    - ``time_samples_per_chunk == nt_unpadded``.

    The transforms inside an :class:`RfiMaskPipeline` get another plan than the others, whose config has
    ``zone_nfreq = zone_nfreq_coarse``.

    **A chunk** is the pipeline's unit of time, as in the rest of pirate: ``nt_unpadded`` new samples, which is
    ``time_samples_per_chunk`` of the dedispersion config (4096 samples, about 4 seconds, in our CHIME pipelines).

    The arrays are longer. Their time axis has two parts: the chunk, then ``nt_postpadding`` samples of the data that
    follow it (the "postpadding", which is not a part of the chunk), so ``nt_padded = nt_unpadded + nt_postpadding``.
    The chain sees the postpadding as context. A driver that runs a chain on a stream of chunks keeps the chain's output
    for the chunk only, and the postpadding comes again at the start of the next chunk. Most transforms treat all
    ``nt_padded`` samples alike. With ``nt_postpadding = 0`` the two lengths are the same.

    The two arrays belong to a :class:`PipelineContext`, ``ctx``, like all others: workspace (scratch), state that is
    kept from one chunk to the next (pstate), and named arrays that one transform passes to later ones
    (globals). A transform declares the arrays that it needs in :meth:`initialize_inner`, with the methods
    :meth:`create_array` and :meth:`attach_global`. So a transform belongs to the one context that is constructed from its chain.

    The context also says which chunk and which beams it is: ``ctx.beam_ids``, and ``ctx.t0``, the absolute index
    (counted from FPGA count 0) of the time sample ``intensity[..., 0]``, the first of the chunk.
    (Postpadding sample j is then ``t0 + nt_unpadded + j``, the index the next chunk gives it.)
    And ``ctx.ichunk`` counts the chunks 0, 1, 2, ..., from the start of the stream, and ``ctx.ibatch`` the batches of a chunk.

    **Batches.** One transform processes all beams of a GPU, in batches: each launch is for one chunk and one batch, and the chunk is
    repeated for every batch. A batch can start on another CUDA stream, before the GPU has finished the batch before. The context
    keeps the batches apart, and orders them where necessary (see :class:`PipelineContext`). So most transforms can ignore
    that there are batches, if they follow three rules:

    1. All state is in the context. What a transform remembers from one chunk to the next is in persistent arrays, and its
       attributes are constants after the initialization.
    2. Shapes are per beam, when an array is declared.
    3. ``launch_inner()`` doesn't wait for the GPU. (The result would be right, but all batches would have to wait.)

    A transform that can't follow them must refuse ``nbatches > 1`` in its ``initialize_inner()``. For example, the algorithm of
    :class:`~pirate_frb.chimefrb.BonsaiSnrmapWeights` runs on the CPU, and its state is there. :class:`~pirate_frb.pipeline.PipelineDedisperser` has state outside
    of the context, too, but this is in a :class:`~pirate_frb.GpuDedisperser`, which keeps the batches apart itself.

    The RFI mask has one bit per (beam, mask channel, time sample), and a set bit means good
    data (:func:`~pirate_frb.pipeline.utils.pack_rfi_mask` has the format). It has ``nfreq_coarse``
    channels, a divisor of ``nfreq``, and each mask channel covers ``nfreq/nfreq_coarse``
    consecutive channels of the intensity. The intensity at a masked sample can be anything,
    NaN included.

    The class is C++ (``include/pirate/PipelineTransform.hpp``), and so are most transforms. To write one in python,
    subclass :class:`PythonTransform`, not this class; its docstring is the how-to.

    Attributes (read-only):

    - ``params`` (:class:`PipelineTransformParams`) -- the first argument of every transform's constructor. It has the
      parameters that the transforms of a chain have in common.
    - ``nt_unpadded``, ``nt_postpadding`` -- the time samples of a chunk, and those after it, from ``params``: a positive
      multiple of 32, and a multiple of 32 (0 allowed).
    - ``nt_padded`` -- ``nt_unpadded + nt_postpadding``, the arrays' time length.
    - ``is_initialized`` (bool) -- whether the second stage is done.

    These are only known after the initialization, and raise RuntimeError before:

    - ``dedispersion_plan`` -- the :class:`~pirate_frb.DedispersionPlan`. The next seven attributes are from its config.
    - ``nbeams``, ``nfreq``, ``nfreq_coarse`` -- the other dimensions of the two arrays. ``nbeams`` is the number of beams in one launch
      (``beams_per_batch``), and ``nfreq`` is a multiple of ``nfreq_coarse``.
    - ``nbatches`` -- launches per chunk (``beams_per_gpu / beams_per_batch``).
    - ``num_active_batches`` -- how many batches can be in progress on the GPU at the same time.
    - ``dt_sample`` (float) -- the length of a time sample, in seconds.
    - ``freq_range`` (tuple) -- the (lowest, highest) frequency of the band, in MHz. Channel 0 has the HIGHEST frequency.
    - ``cuda_device_id`` -- the CUDA device that was current at the initialization. The transform's
      GPU memory is there, so ``launch()`` must run with that device current (the current
      device is per thread, and a new thread starts on device 0).

    Three attributes are set by the transform itself, in its constructor:

    - ``uses_dedispersion_weights`` (bool) -- True if the transform computes or uses the weights of the search. So the dedispersion config
      must be the one of the search, and not a placeholder. False by default; a container has the logical "or" of its elements.
    - ``uses_dedispersion_kernels`` (bool) -- True if the transform runs dedispersion kernels. So the dedispersion plan must have
      a ring buffer and the parameters of the kernels, for data with the highest frequency first. Then ``uses_dedispersion_weights`` must be True too. False by
      default; a container has the logical "or" of its elements.
    - ``prelude_timescale`` (float, seconds) -- how long the transform needs to settle if it starts with all persistent arrays zero,
      e.g. the time constant of its slowest running average. 0 (the default) if it settles within a chunk. A
      container has the maximum of its elements'. :class:`~pirate_frb.chimefrb.ChimeOfflineDedisperser` runs the chain for twice this time
      before it uses the output (the "prelude"). A real-time driver ignores it.

    And one is set in its :meth:`initialize_inner`:

    - ``resource_tracker`` (ResourceTracker) -- the memory that :meth:`allocate_inner` will allocate. Empty for most transforms. It doesn't count
      the arrays that the transform declares in the context, the tables that it uploads in :meth:`initialize_inner`, or, in a container, the memory of the elements.

    """

    # Save reference to C++ method
    _cpp_launch = PipelineTransform.launch

    def launch(self, ctx):
        """Runs the transform on the current batch of ``ctx``, on the current cupy stream (async; does not sync the stream).

        The driver calls this for the chain, and a container for its elements. Makes some checks, then runs the transform's
        ``launch_inner()``, which works in place on two arrays of the context. It can modify both, or one, or none: its class docstring says which.

        - ``ctx.intensity`` has shape (nbeams, nfreq, nt_padded), float32, C-contiguous, and starts at a multiple of 128 bytes. It can be anything,
          including NaN, where masked.
        - ``ctx.rfi_mask`` has shape (nbeams, nfreq_coarse, nt_padded//32), uint32, C-contiguous
          (:func:`~pirate_frb.pipeline.utils.pack_rfi_mask` has the format).

        Parameters
        ----------
        ctx : PipelineContext
            The context that was constructed from this transform, or from the chain that contains it. Launch inside ``with ctx.batch(...):``,
            which makes the right stream current.

        Raises
        ------
        RuntimeError
            If the transform has not been initialized, or with another context; if the current CUDA device is not ``cuda_device_id``; if no batch is
            in progress, or the current stream is not the one of the batch; or if ``ctx.intensity`` is not the array that the
            transform was initialized for (see :meth:`PipelineContext.push_scope`).
        """
        import cupy as cp

        self._cpp_launch(ctx, cp.cuda.get_current_stream().ptr)

    @classmethod
    def check_yaml_keys(cls, d, keys):
        """Check the class name and the keys of a yaml dict, as every ``from_yaml_dict`` does first.

        The check: ``d`` is a dict whose ``class_name`` is this class's name, and whose other keys
        are exactly ``keys`` -- a missing key and an unexpected key are both errors, with a message
        naming them."""
        name = cls.__name__

        if not isinstance(d, dict):
            raise ValueError(f"{name}.from_yaml_dict: expected a dict, got {type(d).__name__}")
        if d.get('class_name') != name:
            raise ValueError(f"{name}.from_yaml_dict: expected class_name {name!r},"
                             f" got {d.get('class_name')!r}")

        got = set(d) - {'class_name'}
        want = set(keys)
        if got != want:
            parts = []
            if want - got:
                parts.append(f"missing key(s) {sorted(want - got)}")
            if got - want:
                parts.append(f"unexpected key(s) {sorted(got - want)}")
            # The root keys of a pipeline file, met where they do not belong: say where they do.
            root = (got - want) & {'nt_unpadded', 'nt_postpadding', 'detrender_nt_node', 'detrender_nfreq_intervals', 'seed'}
            if root:
                parts.append(f"({sorted(root)} belong at the root of a pipeline file, see pipeline.Pipeline)")
            if (got - want) & {'nt_node', 'nfreq_intervals', 'nt_lookback'}:
                parts.append("(the splines of the detrender are given once, by the keys 'detrender_nt_node' and"
                             " 'detrender_nfreq_intervals' at the root of a pipeline file, see pipeline.Pipeline)")
            if 'prelude_timescale' in (got - want):
                parts.append("(delete the line with 'prelude_timescale': every transform computes it from its other parameters)")
            raise ValueError(f"{name}.from_yaml_dict: " + ", ".join(parts))

    def __repr__(self):
        return f'{type(self).__name__}({self._repr_geometry()})'

    def _repr_geometry(self):
        s = f'nt_unpadded={self.nt_unpadded}, nt_postpadding={self.nt_postpadding}'
        if not self.is_initialized:
            return s + ', not initialized'
        return f'nbeams={self.nbeams}, nfreq={self.nfreq}, nfreq_coarse={self.nfreq_coarse}, ' + s
