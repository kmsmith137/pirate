"""PipelineContainerBase: the base class of every chimefrb transform that runs OTHER transforms.

Pipeline and RfiMaskPipeline are the two in this package; a user may write another. See
the class docstring for what a subclass supplies and what it inherits.
"""

from .PythonTransform import PythonTransform
from .cpp_transforms import PipelineTransform, PipelineTransformParams
from .utils import transform_from_yaml_dict


class PipelineContainerBase(PythonTransform):
    """Base class of a transform that runs other transforms.

    A container is a transform whose work is done by a list of other transforms: it holds
    them in ``self.transforms``, and its ``launch_checked()`` runs them, possibly with
    something of its own around them. :class:`Pipeline` runs them in order on the caller's
    arrays; :class:`RfiMaskPipeline` runs them on a copy of the intensity downsampled to the
    resolution of the mask, and on the caller's mask. A container is itself a transform, so
    containers nest.

    A subclass supplies its ``__init__`` (which calls :meth:`check_transforms` first, then
    ``super().__init__(params, transforms)``), its ``initialize_checked()`` and
    ``launch_checked()``, and its yaml methods.
    This class supplies the pieces those share: the validation, the attributes that follow from the elements, and the yaml list of elements.

    INITIALIZE_CHECKED() of a container declares the container's own arrays, if any, and then calls
    :meth:`initialize_transforms`, which initializes the elements::

        def initialize_checked(self, ctx):
            # The container's own arrays come first, so that the elements' scratch arrays come after them.
            self.pa_x = self.create_array(ctx, 'x', ...)
            self.initialize_transforms(self.dedispersion_plan, ctx)

    With ``ctx.push_globals()`` before the elements and ``ctx.pop_globals()`` after them, the elements have
    globals of their own, as in an RfiMaskPipeline. Without, they share the globals of the pipeline that
    the container is in.

    WHY THIS CLASS IS A SEPARATE ONE, and not just shared code. A container's
    ``from_yaml_dict()`` takes an argument that a leaf transform's does not -- ``classes`` --
    because a container has to pass it down when it builds its elements.
    ``chimefrb.utils.transform_from_yaml_dict()`` decides whether to supply that argument by
    testing ``issubclass(cls, PipelineContainerBase)``, so a container written outside this package
    is recognized exactly as the two here are. Deriving from :class:`PythonTransform` and
    merely LOOKING like a container is not enough: the argument would be dropped, and the
    container's own elements would then fail to resolve.

    So a container's yaml factory signature is::

        from_yaml_dict(cls, d, params, classes=None)

    which is the one way it differs from the signatures in :class:`PythonTransform`'s
    docstring. It is not declared here (there is nothing useful a base could do in it), just
    required. (A :class:`Pipeline` has no argument ``params``, since it is always the root of a yaml file, which has these parameters.)

    Attributes (read-only):

    - ``transforms`` (tuple) -- the elements, in launch order, at whatever geometry the
      container runs them.
    - ``nbeams``, ``nfreq``, ``nfreq_coarse``, ``nt_unpadded``, ``nt_postpadding``, ``nt_padded`` -- as for
      any transform.
    - ``params`` -- those of the elements.
    - ``uses_dedispersion_weights``, ``uses_dedispersion_kernels`` -- True if it is for one of the elements.
    - ``prelude_timescale`` -- the largest ``prelude_timescale`` of the elements (at any depth, since that is what a container among them has).
      As for any transform, it is known after the initialization.
    """

    # ---------------------------------------------------------------------------------
    #
    # Construction. A subclass calls this BEFORE super().__init__(), since what it returns is
    # what the constructor needs.

    @classmethod
    def check_transforms(cls, transforms):
        """Validate a sequence of transforms that are to run on the same arrays.

        The rules: each is a :class:`PipelineTransform` (which guarantees the geometry attributes and
        the checked ``launch()``), and all have the same :class:`PipelineTransformParams`. An optional parameter
        can be missing in some of the transforms. Returns ``(tuple_of_transforms, params)``,
        where a parameter is only missing if it is missing in all of them.

        Raises
        ------
        ValueError
            If the sequence is empty, or the parameters disagree.
        TypeError
            If an element is not a transform.
        """

        who = cls.__name__
        transforms = tuple(transforms)
        if len(transforms) == 0:
            raise ValueError(f'{who}: expected at least one transform')

        required = ('nt_unpadded', 'nt_postpadding')
        params = {}                                    # name -> value, for the parameters that are given
        for (i, t) in enumerate(transforms):
            what = f'{who}: transforms[{i}] ({type(t).__name__})'
            if not isinstance(t, PipelineTransform):
                raise TypeError(f"{what} is not a transform: it does not subclass PipelineTransform; see"
                                f" pirate_frb.chimefrb.utils for what a transform is")

            for k in PipelineTransformParams.names:
                v = getattr(t.params, k)
                if (k not in required) and not v:
                    continue           # an optional parameter that is missing
                if params.setdefault(k, v) != v:
                    raise ValueError(f'{what} has the parameter {k}={v}, but an earlier transform has {params[k]}; all transforms'
                                     f' of a pipeline have the same PipelineTransformParams')

        return (transforms, PipelineTransformParams(**params))

    def __init__(self, params, transforms):
        """Called by the ``__init__`` of a subclass, after :meth:`check_transforms`.

        Parameters
        ----------
        params : PipelineTransformParams
            As returned by :meth:`check_transforms`.
        transforms : tuple of PipelineTransform
            As returned by :meth:`check_transforms`.
        """
        super().__init__(params)
        self.transforms = transforms
        self.uses_dedispersion_weights = any(t.uses_dedispersion_weights for t in transforms)
        self.uses_dedispersion_kernels = any(t.uses_dedispersion_kernels for t in transforms)

    def initialize_transforms(self, plan, ctx):
        """For ``initialize_checked()`` of a subclass: initializes the elements, in launch order.

        They get the dedispersion plan ``plan``, which is the container's own, unless it changes the data. The elements run one after
        another, so they all use the same scratch memory. Also sets ``prelude_timescale``."""

        pos = ctx.scratch_pos
        for t in self.transforms:
            ctx.scratch_pos = pos
            t.initialize(plan, ctx)
        self.prelude_timescale = max(t.prelude_timescale for t in self.transforms)

    # ---------------------------------------------------------------------------------
    #
    # The yaml form of the element list

    def transforms_yaml_list(self):
        """The ``transforms`` value of a container's yaml form: each element's ``to_yaml_dict()``."""
        return [t.to_yaml_dict() for t in self.transforms]

    @classmethod
    def transforms_from_yaml_list(cls, d, params, classes):
        """The inverse of :meth:`transforms_yaml_list`: builds the transforms in ``d['transforms']``.

        They are built with the given ``params``. ``classes`` is passed down, so that a transform of the
        caller's own is found at any depth. If one can't be built, then the message of the exception starts with its position and its class,
        e.g. ``transforms[12] (GpuStdDevClipper): ...``"""

        if not (isinstance(d['transforms'], list) and (len(d['transforms']) > 0)):
            raise ValueError(f"{cls.__name__}.from_yaml_dict: 'transforms' must be a non-empty list")

        out = []
        for (i, e) in enumerate(d['transforms']):
            try:
                out.append(transform_from_yaml_dict(e, params, classes))
            except (ValueError, RuntimeError, TypeError) as exc:
                name = e.get('class_name') if isinstance(e, dict) else None
                name = '' if ((name is None) or str(exc).startswith(str(name))) else f' ({name})'
                exc_type = next(t for t in (ValueError, RuntimeError, TypeError) if isinstance(exc, t))
                raise exc_type(f'transforms[{i}]{name}: {exc}') from exc
        return out
