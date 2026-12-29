"""GpuPythonTransform: the base class of every chimefrb transform written in python, and the
file to read before writing one. See the class docstring; ExamplePythonTransform.py is a
complete example.

Its own base class, GpuTransform, is C++ (bound with pybind11): it owns the array
geometry and the checked launch(), and its python-side methods are in cpp_transforms.py.
This class is plain python. Everything a python transform inherits that is specific to
being written in python -- the constructor, the methods a subclass defines, and the hook
the C++ side calls -- is in this file.
"""

from .cpp_transforms import GpuTransform


class GpuPythonTransform(GpuTransform):
    """Base class of a chimefrb transform written in python.

    A transform processes one (nbeams, nfreq, nt_padded) block of intensity and its RFI mask, in
    place, on the GPU, and is anything a :class:`Pipeline` or :class:`RfiMaskPipeline` can run.
    The block's time axis is ``nt_unpadded`` samples followed by ``nt_postpadding`` samples of
    the data after them, which the chain sees as context (see :class:`GpuTransform`). To write one::

        class MyTransform(GpuPythonTransform):
            def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, tau):
                super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
                self.tau = float(tau)

            def declare_arrays(self, ctx):      # not needed for a transform without arrays
                self.pa_avg = self.add_pstate(ctx, 'avg', (self.nbeams, self.nfreq), 'float32')
                self.pa_V = self.create_global(ctx, 'V', (self.nbeams, self.nfreq), 'float32')

            def launch_checked(self, intensity, rfi_mask, ctx):
                (avg, V) = (ctx[self.pa_avg], ctx[self.pa_V])
                ...   # cupy code, in place on 'intensity', 'rfi_mask', 'avg' and 'V'

            def to_yaml_dict(self):
                return {'class_name': 'MyTransform', 'tau': self.tau}

            @classmethod
            def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
                cls.check_yaml_keys(d, ['tau'])
                return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, tau=d['tau'])

    :class:`ExamplePythonTransform` is a complete example, without arrays of its own, in fifty lines.

    **Arrays.** Besides the intensity and the RFI mask, all arrays belong to a
    :class:`PipelineContext`, which describes the three kinds: scratch, pstate and globals. The
    transform declares them in ``declare_arrays()``, with the methods
    :meth:`~GpuTransform.add_scratch`, :meth:`~GpuTransform.add_pstate`,
    :meth:`~GpuTransform.create_global` and :meth:`~GpuTransform.attach_global`. Each returns a
    :class:`PipelineArray`, and ``ctx[...]`` turns it into a cupy array at launch time.

    - ``declare_arrays()`` is called once, when the context is constructed. **Don't keep its argument
      ``ctx``:** it is a temporary object. (In ``launch_checked()``, ``ctx`` is the caller's context.)
    - A transform that needs an earlier block's values of a global keeps a copy in a pstate array. If the
      global is created by a later transform of the chain, then attach it with ``previous_launch=True``.
    - cupy's memory pool makes temporary arrays cheap, so scratch arrays are only worth it if they are
      large, or if there are many.
    - A transform is only used in one context. So it can also keep state in python attributes.

    **What launch_checked() may assume, and must respect:**

    - ``intensity`` is a cupy float32 array of shape (nbeams, nfreq, nt_padded), and ``rfi_mask``
      a cupy uint32 array of shape (nbeams, nfreq_rfi, nt_padded//32), one bit per sample, a set
      bit meaning good data. Both are C-contiguous, and to be modified IN PLACE (either, both, or
      neither). ``unpack_rfi_mask(rfi_mask, nfreq)``
      (:func:`~pirate_frb.chimefrb.utils.unpack_rfi_mask`) turns the mask into a bool array of
      the intensity's shape, and ``rfi_mask &= pack_rfi_mask(keep)`` masks the samples where
      ``keep`` is False, with ``keep`` at the mask's resolution, (nbeams, nfreq_rfi, nt_padded).
      Two footguns: a NaN intensity at a masked sample must not poison its row -- select with
      ``cp.where(good, intensity, 0)``, never multiply -- and a row with no good samples must not
      divide by zero.
    - The arrays, ``ctx[...]`` included, are VIEWS (new python objects on the same memory), so
      write through them -- ``rfi_mask &= ...``, ``intensity += c`` -- and never rebind them.
    - ``ctx.beam_ids`` is a list with one id per beam, or empty if the caller doesn't know them, and
      ``ctx.t0`` the absolute index of the block's first time sample, or -1. A transform that needs
      them must refuse unknown ones. See :class:`PipelineContext` for ``ctx.is_prelude`` and
      ``ctx.iblock``.
    - It runs with the pipeline's CUDA stream made current, so cupy puts its kernels on that
      stream, in order with everything else in the chain. Do not synchronize.
    - The arguments have been checked. A failed check raises ``RuntimeError`` with a message that
      starts with your class's name.

    The yaml methods are the subclass's own, so that what a file contains is visible in the
    subclass rather than assembled by machinery elsewhere. ``class_name`` is the class's
    python name. When a file is read, a class that is not part of ``pirate_frb.chimefrb`` must
    be handed to the reader::

        Pipeline.read_yaml_file(path, nbeams=1, nfreq=16384, nfreq_rfi=1024, dt_sample=0.00098304,
                                classes=[MyTransform])

    (The time geometry, ``nt_unpadded`` and ``nt_postpadding``, is read from the root of the
    file, and the arguments of those names override it; ``dt_sample``, the length of a time
    sample in seconds, is needed if the chain has a mask filler.) A transform
    whose factory needs a value that its yaml dict does not hold -- the length of a time sample
    ``dt_sample``, the chain's random ``seed``, which a file stores at its root, or the
    ``dedispersion_config`` (a DedispersionConfig) -- names it in the
    class attribute ``yaml_context_keys`` and takes it as a keyword argument of
    ``from_yaml_dict()``, which must refuse None (the reader passes None when it was not given
    the value), with a message that says where the value comes from; one that draws random
    numbers also returns its seed from a ``seed`` property (see :class:`GpuTransform` and
    ``pirate_frb.chimefrb.utils``).

    There is no ``from_json_dict`` unless the transform has a legacy counterpart, which only
    :class:`RfiMaskExtractor` (the old ``mask_counter``) does. ``pirate_frb.chimefrb.utils``
    states the whole interface.

    Three things to know about the class hierarchy. A pipeline accepts any
    :class:`GpuTransform`, C++ or python, so the ``isinstance`` checks in the package test
    that class, not this one. Subclassing one of the C++ transforms in python works for
    python methods (a different ``to_yaml_dict``, say), but a ``launch_checked()`` defined
    there is NOT called: those classes' computation is C++, and ``launch()`` runs the C++ one.
    And a subclass that forgets ``super().__init__()`` gets pybind11's ``TypeError:
    ...GpuTransform.__init__() must be called when overriding __init__``, which names the
    C++ base rather than this class.

    Attributes (read-only):

    - ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding`` -- the geometry,
      from the constructor; ``nt_padded`` -- the arrays' time length, ``nt_unpadded + nt_postpadding``.
    - ``cuda_device_id`` -- the CUDA device current at construction, on which ``launch()``
      must run (see :class:`GpuTransform`).
    """

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """Create the base of a transform. A subclass's ``__init__`` calls this first.

        Parameters
        ----------
        nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding : int
            The geometry ``launch()`` will be given: the intensity has shape (nbeams, nfreq,
            nt_padded), and the RFI mask (nbeams, nfreq_rfi, nt_padded//32), where ``nt_padded =
            nt_unpadded + nt_postpadding``. ``nbeams``, ``nfreq`` and ``nfreq_rfi`` are >= 1,
            ``nfreq`` is a multiple of ``nfreq_rfi``, ``nt_unpadded`` a positive multiple of 32,
            and ``nt_postpadding`` a multiple of 32 (0 allowed). There is no default for
            ``nt_postpadding``.

        Raises
        ------
        RuntimeError
            On a geometry that breaks those rules.
        """
        # The C++ base class also takes the class name, which prefixes its messages. Everything
        # after nfreq_rfi goes by keyword: four adjacent integers are easy to swap.
        super().__init__(type(self).__name__, nbeams, nfreq, nfreq_rfi, nt_unpadded=nt_unpadded,
                         nt_postpadding=nt_postpadding)

    def launch_checked(self, intensity, rfi_mask, ctx):
        """The computation, defined by the subclass. Called by :meth:`launch` after the
        arguments have been validated, with the pipeline's stream made current. See the class
        docstring for the contract."""
        raise NotImplementedError(f'{type(self).__name__} must define launch_checked(); see GpuPythonTransform')

    def _dispatch_launch_checked(self, intensity, rfi_mask, ctx, stream_ptr):
        # Called from C++ -- GpuTransform::launch(), through the pybind11 trampoline in
        # src_pybind11/pirate_pybind11_chimefrb.cpp -- after the arguments have been checked.
        # Making the stream current is what lets cupy code in launch_checked() run in order with
        # the rest of the chain.
        import cupy as cp

        with cp.cuda.ExternalStream(stream_ptr):
            self.launch_checked(intensity, rfi_mask, ctx)

    def to_yaml_dict(self):
        """The transform's yaml form: ``{'class_name': <python class name>, **parameters}``.
        Defined by the subclass (see the class docstring)."""
        raise NotImplementedError(f'{type(self).__name__} must define to_yaml_dict(); see GpuPythonTransform')

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry. Defined by the subclass
        (see the class docstring)."""
        raise NotImplementedError(f'{cls.__name__} must define from_yaml_dict(); see GpuPythonTransform')
