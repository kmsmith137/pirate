"""PythonTransform: the base class of every transform written in python.

This is the file to read before writing one. See the class docstring; ExamplePythonTransform.py is a
complete example.

Its own base class, PipelineTransform, is C++ (bound with pybind11): it owns the array
geometry and the checked launch(), and its python-side methods are in cpp_transforms.py.
This class is plain python. Everything a python transform inherits that is specific to
being written in python -- the constructor, the methods a subclass defines, and the hook
the C++ side calls -- is in this file.
"""

from .cpp_transforms import PipelineTransform


class PythonTransform(PipelineTransform):
    """Base class of a transform written in python.

    A transform processes one chunk of data after another, in place, on the GPU: an intensity array of
    shape (nbeams, nfreq, nt_padded), and its RFI mask. It is anything a :class:`Pipeline` or
    :class:`RfiMaskPipeline` can run. The arrays' time axis has the ``nt_unpadded`` samples of the chunk, followed by
    ``nt_postpadding`` samples of the data after it, which the chain sees as context (see
    :class:`PipelineTransform`). To write one::

        class MyTransform(PythonTransform):
            def __init__(self, params, tau):
                super().__init__(params)
                self.tau = float(tau)

            def initialize_inner(self, ctx):      # self.nbeams, self.nfreq, self.dt_sample, ... are known here
                self.decay = math.exp(-self.nt_unpadded * self.dt_sample / self.tau)
                # Shapes are per beam here.
                self.pa_avg = self.create_array(ctx, 'avg', (self.nfreq,), 'float32', is_global=False, persistent=True)
                self.pa_V = self.create_array(ctx, 'V', (self.nfreq,), 'float32', is_global=True, persistent=False)

            def launch_inner(self, ctx):
                (intensity, rfi_mask) = (ctx.intensity, ctx.rfi_mask)
                (avg, V) = (ctx[self.pa_avg], ctx[self.pa_V])       # shape (nbeams, nfreq)
                ...   # cupy code, in place on 'intensity', 'rfi_mask', 'avg' and 'V'

            def to_yaml_dict(self):
                return {'class_name': 'MyTransform', 'tau': self.tau}

            @classmethod
            def from_yaml_dict(cls, d, params):
                cls.check_yaml_keys(d, ['tau'])
                return cls(params, tau=d['tau'])

    :class:`ExamplePythonTransform` is a complete example, without arrays of its own, in fifty lines.

    **Parameters.** The first constructor argument of every transform, ``params``, is a :class:`PipelineTransformParams`. It has
    what the transforms of a chain have in common: the length of a chunk, the splines
    of the detrender, and the random seed. It is afterwards available as ``self.params``. The splines and the seed can be missing, i.e. zero. So the constructor of a transform that needs them raises an
    exception if ``params.detrender_nt_node == 0`` or ``params.seed == 0``. Its other parameters are its own constructor arguments, and
    the keys of its yaml form.

    **Two stages.** The constructor only knows what is in the yaml file. It should check everything that can be checked with this, so
    that a bad file is refused immediately, and shouldn't use the GPU. The number of beams, the channels, the length of a time sample and the
    dedispersion plan (``self.dedispersion_plan``) are known in the second stage, ``initialize_inner(ctx)``. A transform that
    doesn't need it doesn't define it. See :class:`PipelineTransform`.

    - ``initialize_inner()`` is called once, when the context is constructed. **Don't keep its argument
      ``ctx``:** it is a temporary object. (In ``launch_inner()``, ``ctx`` is the caller's context.)

    **Slow transforms.** A transform with a running average that takes longer than a chunk to settle sets ``self.prelude_timescale``
    (seconds, see :class:`PipelineTransform`) in its constructor.

    **Search transforms.** A transform that computes the weights of the search sets ``self.uses_dedispersion_weights = True`` in its
    constructor. One that runs dedispersion kernels also sets ``self.uses_dedispersion_kernels = True``. See :class:`PipelineTransform`.

    **Arrays.** Besides ``ctx.intensity`` and ``ctx.rfi_mask``, a transform can create arrays in a
    :class:`PipelineContext`, which describes the kinds: scratch, pstate and globals. The transform declares them
    in ``initialize_inner()``, with the methods :meth:`~PipelineTransform.create_array` and
    :meth:`~PipelineTransform.attach_global`. Each returns a :class:`PipelineArray`, and ``ctx[...]`` turns it into a cupy
    array at launch time.

    - Shapes are per beam in the declaration, and ``ctx[...]`` has the beam axis: shape ``(nbeams, *shape_per_beam)``.
    - A transform that needs an earlier chunk's values of a global keeps a copy in a pstate array. If the
      global is created by a later transform of the chain, then it must be persistent (``persistent=True`` in both
      transforms).
    - cupy's memory pool makes temporary arrays cheap, so scratch arrays are only worth it if they are
      large, or if there are many.

    **Memory of its own.** A transform that has large memory outside of the context, e.g. a :class:`~pirate_frb.GpuDedisperser`, also defines
    :meth:`~PipelineTransform.allocate_inner`. Small tables can be uploaded in ``initialize_inner()``.

    **All state is in the context.** After the initialization, the attributes of a transform are constants. What it remembers from
    one chunk to the next must be in persistent arrays. To find the position in a ring buffer, use ``ctx.ichunk``, and don't count
    the launches: there is one for each batch of beams, and ``ctx[...]`` is the memory of this batch. (If there is a reason to keep state elsewhere,
    then ``initialize_inner()`` must raise an exception if ``self.nbatches > 1``.)

    **What launch_inner() may assume, and must respect:**

    - ``ctx.intensity`` is a cupy float32 array of shape (nbeams, nfreq, nt_padded), and ``ctx.rfi_mask``
      a cupy uint32 array of shape (nbeams, nfreq_coarse, nt_padded//32), one bit per sample, a set
      bit meaning good data. Both are C-contiguous, and to be modified IN PLACE (either, both, or
      neither). ``unpack_rfi_mask(rfi_mask, nfreq)``
      (:func:`~pirate_frb.vibe_coded.utils.unpack_rfi_mask`) turns the mask into a bool array of
      the intensity's shape, and ``rfi_mask &= pack_rfi_mask(keep)`` masks the samples where
      ``keep`` is False, with ``keep`` at the mask's resolution, (nbeams, nfreq_coarse, nt_padded).
      Two footguns: a NaN intensity at a masked sample must not poison its row -- select with
      ``cp.where(good, intensity, 0)``, never multiply -- and a row with no good samples must not
      divide by zero.
    - All arrays of the context are VIEWS (new python objects on the same memory), so
      write through them -- ``rfi_mask &= ...`` with ``rfi_mask = ctx.rfi_mask``, for example -- and never rebind them.
    - ``ctx.beam_ids`` is a list with one id per beam, and ``ctx.t0`` the absolute index of the chunk's
      first time sample. ``ctx.ichunk`` counts the chunks 0, 1, 2, ..., from the start of the stream, and ``ctx.ibatch``
      the batches of a chunk. See :class:`PipelineContext`.
    - It runs with the pipeline's CUDA stream made current, so cupy puts its kernels on that
      stream, in order with everything else in the chain. Do not synchronize: other batches, on other
      streams, would have to wait.
    - ``launch()`` has made its checks before. A failed check raises ``RuntimeError`` with a message that
      starts with your class's name.

    The yaml methods are the subclass's own, so that what a file contains is visible in the
    subclass rather than assembled by machinery elsewhere. ``class_name`` is the class's
    python name. To make the class known to the yaml reader, use a decorator::

        from pirate_frb.vibe_coded.utils import register_transform

        @register_transform
        class MyTransform(PythonTransform):

    (:meth:`Pipeline.clone` needs this, too.) If the class is in a file of its own, give it on the command line: ``pirate_frb cfrb run_acq
    my_pipeline.yml --module my_transform.py ...``.

    ``pirate_frb.vibe_coded.utils`` states the whole interface.

    **Don't keep a reference to the pipeline** (or to the context) in a transform. The pipeline is C++, and python's garbage collector can't
    see that it has references to its transforms. So neither would ever be freed, including the GPU memory.

    Three things to know about the class hierarchy. A pipeline accepts any
    :class:`PipelineTransform`, C++ or python, so the ``isinstance`` checks in the package test
    that class, not this one. Subclassing one of the C++ transforms in python works for
    python methods (a different ``to_yaml_dict``, say), but a ``launch_inner()``, ``initialize_inner()`` or ``allocate_inner()`` defined
    there is NOT called: those classes' computation is C++, and ``launch()`` runs the C++ one.
    And a subclass that forgets ``super().__init__()`` gets pybind11's ``TypeError:
    ...PipelineTransform.__init__() must be called when overriding __init__``, which names the
    C++ base rather than this class.

    Attributes (read-only):

    - ``params`` (:class:`PipelineTransformParams`) -- the constructor's argument.
    - ``nt_unpadded``, ``nt_postpadding`` -- the time samples of a chunk, and those after it, from ``params``; ``nt_padded`` -- the
      arrays' time length, ``nt_unpadded + nt_postpadding``.
    - From the second stage on: ``nbeams`` (beams in one launch), ``nbatches``, ``num_active_batches``, ``nfreq``, ``nfreq_coarse``, ``dt_sample``,
      ``freq_range``, ``dedispersion_plan`` and ``cuda_device_id``, on which ``launch()`` must run (see :class:`PipelineTransform`).
    """

    def __init__(self, params):
        """Create the base of a transform. A subclass's ``__init__`` calls this first.

        Parameters
        ----------
        params : PipelineTransformParams
            The transform will work on an intensity of shape (nbeams, nfreq,
            nt_padded), and an RFI mask of shape (nbeams, nfreq_coarse, nt_padded//32), where ``nt_padded =
            nt_unpadded + nt_postpadding`` is from these parameters. The docstring of :class:`PipelineTransformParams` has the rules.

        Raises
        ------
        RuntimeError
            On parameters that break those rules.
        """
        # The C++ base class also takes the class name, which prefixes its messages.
        super().__init__(type(self).__name__, params)

    def launch_inner(self, ctx):
        """The computation, defined by the subclass.

        Called by :meth:`launch` after the arguments have been validated, with the pipeline's stream made
        current. See the class docstring for the contract."""
        raise NotImplementedError(f'{type(self).__name__} must define launch_inner(); see PythonTransform')

    def _dispatch_launch_inner(self, ctx, stream_ptr):
        # Called from C++ -- PipelineTransform::launch(), through the pybind11 trampoline in
        # src_pybind11/pirate_pybind11_vibe_coded.cpp -- after its checks.
        # Making the stream current is what lets cupy code in launch_inner() run in order with
        # the rest of the chain.
        import cupy as cp

        with cp.cuda.ExternalStream(stream_ptr):
            self.launch_inner(ctx)

    def to_yaml_dict(self):
        """The transform's yaml form: ``{'class_name': <python class name>, **parameters}``.

        Defined by the subclass (see the class docstring)."""
        raise NotImplementedError(f'{type(self).__name__} must define to_yaml_dict(); see PythonTransform')

    @classmethod
    def from_yaml_dict(cls, d, params):
        """The inverse of :meth:`to_yaml_dict`, with the given :class:`PipelineTransformParams`.

        Defined by the subclass (see the class docstring)."""
        raise NotImplementedError(f'{cls.__name__} must define from_yaml_dict(); see PythonTransform')
