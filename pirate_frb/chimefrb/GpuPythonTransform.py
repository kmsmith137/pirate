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
    the data after them, which the chain sees as context (see :class:`GpuTransform`). Nine
    transforms are C++, on :class:`GpuTransform` directly: the five ported RFI transforms
    (GpuBadChannelMask, GpuIntensityClipper, GpuStdDevClipper, GpuPolynomialDetrender,
    GpuSplineDetrender), :class:`GpuNestedBoxClipper`, :class:`GpuJointDetrender`,
    :class:`BonsaiMaskFiller` and :class:`MaskFillingJointDetrender`; the two pipeline classes, :class:`ExamplePythonTransform`, and anything you write in python
    are subclasses of this class. To write one::

        class MyTransform(GpuPythonTransform):
            def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, sigma=3.0):
                # scratch_nelts=... if you need scratch
                super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
                self.sigma = float(sigma)

            def launch_checked(self, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0):
                ...   # cupy code, in place on 'intensity' and 'rfi_mask'

            def to_yaml_dict(self):
                return {'class_name': 'MyTransform', 'sigma': self.sigma}

            @classmethod
            def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
                cls.check_yaml_keys(d, ['sigma'])
                return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, sigma=d['sigma'])

    :class:`ExamplePythonTransform` is this, complete, in fifty lines. This class is plain
    python, and this file is all of it. What it inherits from GpuTransform is python too
    (``launch()``, ``check_yaml_keys()`` and ``__repr__``, in
    ``pirate_frb/chimefrb/cpp_transforms.py``), except the argument checking that
    ``launch()`` does before calling your ``launch_checked()``, which is C++; what it checks is
    listed under :meth:`launch_checked`, and a failed check raises ``RuntimeError`` with a
    message that starts with your class's name.

    What ``launch_checked()`` may assume, and must respect:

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
    - The arrays are VIEWS of the caller's arrays (new python objects on the same memory), so
      write through them -- ``rfi_mask &= ...``, ``intensity += c`` -- and never rebind them.
    - ``launch_checked()`` is called with ``intensity`` and ``rfi_mask`` by position and
      everything else BY KEYWORD, so its parameters must have exactly the names ``bonsai_varest``,
      ``pstate``, ``scratch``, ``beam_id`` and ``t0`` (in any order). A misnamed one is a
      TypeError at the first launch.
    - ``bonsai_varest`` is the caller's (nbeams, 3, nfreq) float32 cupy array of variance estimates
      (see :class:`GpuTransform`) if the transform was constructed with
      ``uses_variance_estimates=True``, and an empty array otherwise. It is the WHOLE array,
      shared with every other transform of the chain that uses it; read or update it in place.
    - ``pstate`` is a 1-d cupy float32 array of exactly ``pstate_nelts`` elements: the
      transform's persistent state, which it reads and updates in place, and which is all
      zeros at the start of a stream of blocks ("no history"). The caller passes the same array
      to every launch of one stream, in order, so what a launch writes there is what the next
      launch reads. A transform with state between blocks passes its ``pstate_nelts`` to this
      constructor (by keyword); everything else leaves it at 0 and gets an empty array. Since
      the state lives in the caller's array, not in the transform, one instance can still run
      several streams, each with its own ``pstate``.
    - ``scratch`` is a 1-d cupy float32 array of exactly ``scratch_nelts`` elements, garbage
      on entry and on exit. Most transforms should leave ``scratch_nelts`` at 0 and ignore it:
      cupy's memory pool makes ordinary temporaries cheap. The mechanism exists for a
      transform that calls a raw kernel needing a workspace, or that must not allocate; such
      a transform passes its ``scratch_nelts`` to this constructor (by keyword) and carves
      what it needs out of the array it is handed.
    - ``beam_id`` and ``t0`` are python ints: the id of the block's beam 0 and the absolute
      index of its first time sample (see :class:`GpuTransform`), each -1 when the caller did
      not give it. A transform that needs them must refuse -1.
    - It runs with the pipeline's CUDA stream made current, so cupy puts its kernels on that
      stream, in order with everything else in the chain. Do not synchronize.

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
    ``dt_sample``, or the chain's random seed, which a file stores at its root -- names it in the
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
    that class, not this one. Subclassing one of the five C++ transforms in python works for
    python methods (a different ``to_yaml_dict``, say), but a ``launch_checked()`` defined
    there is NOT called: those classes' computation is C++, and ``launch()`` runs the C++ one.
    And a subclass that forgets ``super().__init__()`` gets pybind11's ``TypeError:
    ...GpuTransform.__init__() must be called when overriding __init__``, which names the
    C++ base rather than this class.

    Attributes (read-only):

    - ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding`` -- the geometry,
      from the constructor; ``nt_padded`` -- their sum, the arrays' time length.
    - ``scratch_nelts`` -- float32 scratch elements ``launch()`` needs, from the constructor.
    - ``pstate_nelts`` -- float32 elements of persistent state ``launch()`` needs, from the
      constructor.
    - ``uses_variance_estimates`` (bool) -- whether ``launch()`` needs ``bonsai_varest``, from the
      constructor.
    - ``cuda_device_id`` -- the CUDA device current at construction, on which ``launch()``
      must run (see :class:`GpuTransform`).
    """

    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, *, scratch_nelts=0, pstate_nelts=0,
                 uses_variance_estimates=False):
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
        scratch_nelts : int, optional, keyword-only
            Float32 scratch elements ``launch_checked()`` needs; 0 for most transforms.
        pstate_nelts : int, optional, keyword-only
            Float32 elements of persistent state ``launch_checked()`` needs (see the class
            docstring); 0 for a transform with no state between blocks.
        uses_variance_estimates : bool, optional, keyword-only
            True if ``launch_checked()`` reads or writes the variance estimates ``bonsai_varest`` (see
            :class:`GpuTransform`); every launch must then be given them.

        Raises
        ------
        RuntimeError
            On a geometry that breaks those rules, or a negative ``scratch_nelts`` or
            ``pstate_nelts``.
        """
        # The C++ base class also takes the class name, which prefixes its messages. Everything
        # after nfreq_rfi goes by keyword: four adjacent integers are easy to swap.
        super().__init__(type(self).__name__, nbeams, nfreq, nfreq_rfi, nt_unpadded=nt_unpadded,
                         nt_postpadding=nt_postpadding, scratch_nelts=scratch_nelts, pstate_nelts=pstate_nelts,
                         uses_variance_estimates=bool(uses_variance_estimates))

    def launch_checked(self, intensity, rfi_mask, bonsai_varest, pstate, scratch, beam_id, t0):
        """The computation, defined by the subclass. Called by :meth:`launch` after the
        arguments have been validated, with the pipeline's stream made current, ``pstate`` cut
        to exactly ``pstate_nelts`` elements and ``scratch`` to exactly ``scratch_nelts``, and
        everything after ``rfi_mask`` passed by keyword. See the class docstring for the
        contract."""
        raise NotImplementedError(f'{type(self).__name__} must define launch_checked(); see GpuPythonTransform')

    def _dispatch_launch_checked(self, intensity, rfi_mask, *, bonsai_varest, pstate, scratch, beam_id, t0, stream_ptr):
        # Called from C++ -- GpuTransform::launch(), through the pybind11 trampoline in
        # src_pybind11/pirate_pybind11_chimefrb.cpp -- after the arguments have been checked,
        # with everything after rfi_mask by keyword (bonsai_varest, pstate and scratch are all float32
        # arrays, so a positional swap would pass every type check). 'bonsai_varest' is None when
        # uses_variance_estimates is false, 'pstate' when pstate_nelts is 0, and 'scratch' when
        # scratch_nelts is 0. Making the stream current is what lets cupy code in
        # launch_checked() run in order with the rest of the chain.
        import cupy as cp

        empty = lambda a: cp.empty(0, dtype=cp.float32) if (a is None) else a
        with cp.cuda.ExternalStream(stream_ptr):
            self.launch_checked(intensity, rfi_mask, bonsai_varest=empty(bonsai_varest), pstate=empty(pstate),
                                scratch=empty(scratch), beam_id=int(beam_id), t0=int(t0))

    def to_yaml_dict(self):
        """The transform's yaml form: ``{'class_name': <python class name>, **parameters}``.
        Defined by the subclass (see the class docstring)."""
        raise NotImplementedError(f'{type(self).__name__} must define to_yaml_dict(); see GpuPythonTransform')

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        """The inverse of :meth:`to_yaml_dict`, at the given geometry. Defined by the subclass
        (see the class docstring)."""
        raise NotImplementedError(f'{cls.__name__} must define from_yaml_dict(); see GpuPythonTransform')
