"""GpuContainerBase: the base class of every chimefrb transform that runs OTHER transforms.

Pipeline and RfiMaskPipeline are the two in this package; a user may write another. See
the class docstring for what a subclass supplies and what it inherits.
"""

from .GpuPythonTransform import GpuPythonTransform
from .cpp_transforms import GpuTransform
from .utils import (chain_from_yaml_file_dict, chain_yaml_file_dict, legacy_chain_from_json, pipeline_yaml_header,
                    read_json, read_yaml, transform_from_json_dict, transform_from_yaml_dict, write_yaml)


class GpuContainerBase(GpuPythonTransform):
    """Base class of a transform that runs other transforms.

    A container is a transform whose work is done by a list of other transforms: it holds
    them in ``self.transforms``, and its ``launch_checked()`` runs them, possibly with
    something of its own around them. :class:`Pipeline` runs them in order on the caller's
    block; :class:`RfiMaskPipeline` runs them on a copy of the intensity downsampled to the
    resolution of the mask, and on the caller's mask. A container is itself a transform, so
    containers nest.

    A subclass supplies its ``__init__`` (which calls :meth:`check_transforms` first, then
    ``super().__init__()``, then sets ``self.transforms``), its ``declare_arrays()`` and
    ``launch_checked()``, and its yaml and legacy-json methods.
    This class supplies the pieces those share: the validation, the yaml list of elements, the two
    element-building helpers, the three file methods, and the container's ``seed`` and
    ``prelude_timescale`` (see :class:`GpuTransform`), which it derives from its elements': their common
    seed, and the largest prelude.

    DECLARE_ARRAYS() of a container declares the container's own arrays, and then calls
    ``declare_arrays()`` of the elements, in launch order. The elements run one after another, so they
    can use the same scratch memory (see :class:`PipelineContext`)::

        def declare_arrays(self, ctx):
            # The container's own arrays, if any. Declared before 'pos' is taken, so that the
            # elements' scratch arrays come after its own.
            self.pa_x = self.add_scratch(ctx, 'x', ...)

            pos = ctx.scratch_pos
            for t in self.transforms:
                ctx.scratch_pos = pos
                t.declare_arrays(ctx)

    With ``ctx.push_globals()`` before the elements and ``ctx.pop_globals()`` after them, the elements have
    globals of their own, as in an RfiMaskPipeline. Without, they share the globals of the pipeline that
    the container is in.

    WHY THIS CLASS IS A SEPARATE ONE, and not just shared code. A container's
    ``from_yaml_dict()`` takes an argument that a leaf transform's does not -- ``classes`` --
    because a container has to pass it down when it builds its elements.
    ``chimefrb.utils.transform_from_yaml_dict()`` decides whether to supply that argument by
    testing ``issubclass(cls, GpuContainerBase)``, so a container written outside this package
    is recognized exactly as the two here are. Deriving from :class:`GpuPythonTransform` and
    merely LOOKING like a container is not enough: the argument would be dropped, and the
    container's own elements would then fail to resolve.

    The same test decides who gets the READER CONTEXT (``dt_sample`` and the seed, see
    ``chimefrb.utils``): a container gets all of it, as keyword arguments, and passes it on to
    :meth:`transforms_from_yaml_list` with ``classes``, whatever its elements need.

    So a container's yaml factory signature is::

        from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, classes=None, **context)

    which is the one way it differs from the signatures in :class:`GpuPythonTransform`'s
    docstring. It is not declared here (there is nothing useful a base could do in it), just
    required. A container that does not pass ``**context`` on leaves an element that needs it
    (a mask filler) to raise, saying what it was not given.

    Attributes (read-only):

    - ``transforms`` (tuple) -- the elements, in launch order, at whatever geometry the
      container runs them. Set by the subclass's ``__init__``.
    - ``nbeams``, ``nfreq``, ``nfreq_rfi``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- as for
      any transform.
    - ``seed`` -- the common ``seed`` of the elements that have one (at any depth), or None if
      none has; ``ValueError`` if they disagree, since a chain file stores one seed.
    - ``prelude_timescale`` -- the largest ``prelude_timescale`` of the elements.
    """

    # ---------------------------------------------------------------------------------
    #
    # Construction. A subclass calls this BEFORE super().__init__(), since what it returns is
    # what the constructor needs.

    @classmethod
    def check_transforms(cls, transforms):
        """Validate a sequence of transforms that are to share one block: each is a
        :class:`GpuTransform` (which guarantees the geometry attributes and the checked
        ``launch()``), all have the same geometry, and all were built on the current CUDA
        device, which is the one the container is built on. The time geometry is compared in
        full, ``nt_unpadded`` and ``nt_postpadding``, not only their sum: transforms that see
        the same arrays but disagree on which samples are the postpadding are refused. Returns
        ``(tuple_of_transforms, (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding))``.

        Raises
        ------
        ValueError
            If the sequence is empty, the geometries disagree, or a transform was built on
            another device.
        TypeError
            If an element is not a transform.
        """

        who = cls.__name__
        transforms = tuple(transforms)
        if len(transforms) == 0:
            raise ValueError(f'{who}: expected at least one transform')

        import cupy as cp
        device = cp.cuda.Device().id

        geometry = None
        for (i, t) in enumerate(transforms):
            what = f'{who}: transforms[{i}] ({type(t).__name__})'
            if not isinstance(t, GpuTransform):
                raise TypeError(f"{what} is not a transform: it does not subclass GpuTransform; see"
                                f" pirate_frb.chimefrb.utils for what a transform is")

            g = (t.nbeams, t.nfreq, t.nfreq_rfi, t.nt_unpadded, t.nt_postpadding)
            if geometry is None:
                geometry = g
            elif g != geometry:
                raise ValueError(f'{what} has geometry (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)'
                                 f' = {g}, but transforms[0] has {geometry}; every transform in a pipeline'
                                 f' processes the same block')

            # A container launches its elements on its own device, the current one now.
            if t.cuda_device_id != device:
                raise ValueError(f'{what} was built on CUDA device {t.cuda_device_id}, but the container'
                                 f' is being built on device {device}; build both on one device')

        return (transforms, geometry)

    # ---------------------------------------------------------------------------------
    #
    # Properties of the container that are derived from its elements

    @property
    def seed(self):
        """The common ``seed`` of the elements that have one, at any depth, or None if none has
        (see :class:`GpuTransform`). Raises ``ValueError`` if they disagree: a chain file stores
        one seed, at its root."""
        seeds = {t.seed for t in self.transforms if t.seed is not None}
        if len(seeds) > 1:
            raise ValueError(f'{type(self).__name__}.seed: its transforms have different seeds {sorted(seeds)},'
                             f' and a chain has one seed (the root key of its file)')
        return seeds.pop() if seeds else None

    @property
    def prelude_timescale(self):
        """The largest ``prelude_timescale`` of the elements, at any depth (see
        :class:`GpuTransform`): the chain has settled when its slowest element has."""
        return max(float(t.prelude_timescale) for t in self.transforms)

    def get_mask_extractor(self):
        """The unique :class:`RfiMaskExtractor` among this container's elements, at any depth,
        or None; raises ``ValueError`` if there is more than one (see
        :meth:`GpuTransform.get_mask_extractor`)."""
        found = [e for e in (t.get_mask_extractor() for t in self.transforms) if e is not None]
        if len(found) > 1:
            raise ValueError(f'{type(self).__name__}.get_mask_extractor(): this container holds'
                             f' {len(found)} RfiMaskExtractors, and a chain with more than one'
                             f' extraction point has no single mask')
        return found[0] if found else None

    # ---------------------------------------------------------------------------------
    #
    # The yaml and legacy-json forms of the element list

    def transforms_yaml_list(self):
        """The ``transforms`` value of a container's yaml form: each element's own
        ``to_yaml_dict()``."""
        return [t.to_yaml_dict() for t in self.transforms]

    @classmethod
    def transforms_from_yaml_list(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, classes,
                                  **context):
        """The inverse: the transforms that ``d['transforms']`` describes, built at the
        given geometry -- which is the geometry the container RUNS them at, so a container
        that downsamples passes the inner one. ``classes`` and the reader context
        (``**context``: ``dt_sample`` and ``seed``, see the class docstring) are passed down,
        so that a transform of the caller's own is found, and a transform that needs the
        context gets it, at any depth."""

        if not (isinstance(d['transforms'], list) and (len(d['transforms']) > 0)):
            raise ValueError(f"{cls.__name__}.from_yaml_dict: 'transforms' must be a non-empty list")
        return [transform_from_yaml_dict(e, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, classes, **context)
                for e in d['transforms']]

    @classmethod
    def transforms_from_json_elements(cls, elements, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, what):
        """The transforms that a list of legacy rf_pipelines elements describes, built at the
        given geometry. Elements with no pirate counterpart that do not modify the data are
        skipped (``chimefrb.utils.transform_from_json_dict`` returns None and prints a note);
        ``what`` is the legacy key they came from, named in the message if that leaves
        nothing at all."""

        transforms = [transform_from_json_dict(e, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
                      for e in elements]
        transforms = [t for t in transforms if t is not None]
        if len(transforms) == 0:
            raise ValueError(f"{cls.__name__}.from_json_dict: the legacy {what!r} has no element"
                             f" with a pirate counterpart")
        return transforms

    # ---------------------------------------------------------------------------------
    #
    # Files

    @classmethod
    def read_yaml_file(cls, filename, *, nbeams, nfreq, nfreq_rfi, nt_unpadded=None, nt_postpadding=None,
                       dt_sample=None, seed=None, classes=None):
        """Read a yaml file written by :meth:`write_yaml_file`, building the container for
        the given data geometry.

        Parameters
        ----------
        filename : str
        nbeams, nfreq, nfreq_rfi : int
            The geometry the container will be launched on (see :class:`GpuTransform`), which
            for a container that downsamples is the FULL-RESOLUTION one. The file does not
            record these: the same file serves any channel count its transforms accept.
        nt_unpadded, nt_postpadding : int or None, optional
            The time geometry. The file records it, as the root keys ``nt_unpadded`` and
            ``nt_postpadding`` (the latter 0 if absent); an argument that is not None overrides
            the file's value. ``nt_unpadded`` must come from one of the two.
        dt_sample : float or None, optional
            The length of a time sample, in seconds: required if the chain contains a
            transform that needs it (a mask filler), and unused otherwise.
        seed : int or None, optional
            The chain's random seed, overriding the file's root key ``seed``. A chain with a
            transform that draws random numbers needs one, from the file or this argument;
            a chain without one refuses both.
        classes : sequence of type or None, optional
            Transform classes of your own that the file may name (matched by class name);
            anything in ``pirate_frb.chimefrb`` is found without this. See
            ``pirate_frb.chimefrb.utils``.

        Raises
        ------
        ValueError
            If the file has no ``nt_unpadded`` and none is given, a root key is not an
            integer, or a nested container carries one; on a seed for a chain that draws no
            random numbers, or none for one that does; on ``dt_sample=None`` for a chain that
            needs it; and whatever else the transforms' factories raise. See
            ``chimefrb.utils.chain_from_yaml_file_dict``, which this calls.
        """
        return chain_from_yaml_file_dict(read_yaml(filename), nbeams, nfreq, nfreq_rfi, nt_unpadded=nt_unpadded,
                                         nt_postpadding=nt_postpadding, dt_sample=dt_sample, seed=seed,
                                         classes=classes, root_class=cls, where=str(filename))

    @classmethod
    def read_json_file(cls, filename, *, nbeams, nfreq, nfreq_rfi, nt_unpadded=None, nt_postpadding=None):
        """Read a legacy rf_pipelines json file (one written by the old ``jsonize()``) whose
        top-level element is this class's, building it for the given data geometry. Elements
        with no pirate counterpart that do not modify the data are skipped, with a note on
        stderr, and the chain's last ``mask_counter`` becomes an :class:`RfiMaskExtractor`;
        see ``chimefrb.utils.legacy_chain_from_json``, which also says which chains cannot be
        read, and where the block length comes from when ``nt_unpadded`` is None (the
        clippers' common ``nt_chunk``; ``nt_postpadding`` None means 0)."""
        chain = legacy_chain_from_json(read_json(filename), nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
        if not isinstance(chain, cls):
            raise ValueError(f'{cls.__name__}.read_json_file: the top-level element of {filename!r}'
                             f' is a {type(chain).__name__}, not a {cls.__name__}')
        return chain

    def write_yaml_file(self, filename):
        """Write :meth:`to_yaml_dict` to a yaml file, with this container's ``nt_unpadded`` and
        ``nt_postpadding`` as root keys, and its ``seed`` if it has one
        (``chimefrb.utils.chain_yaml_file_dict``), after a comment saying how to read it
        (``chimefrb.utils.pipeline_yaml_header``)."""
        header = pipeline_yaml_header(type(self).__name__)
        write_yaml(filename, chain_yaml_file_dict(self), header=header)
