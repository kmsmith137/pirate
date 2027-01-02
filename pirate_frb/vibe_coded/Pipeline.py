"""Pipeline: a list of transforms and the parameters that they have in common, usually read from a yaml file.

A transform that runs other transforms is called a container. A Pipeline runs them on its own arrays. The other
container in this package is RfiMaskPipeline, which is normally an element of a Pipeline, and has a Pipeline inside.

The pipeline files that we use are in configs/chimefrb/, and the README.md there says how they fit together. The tests are
test_pipeline.py and, for the files, chimefrb/test_pipeline_files.py and chimefrb/test_real_pipelines.py.
"""

from ..pirate_pybind11 import DedispersionPlan
from .PythonTransform import PythonTransform
from .cpp_transforms import PipelineTransform, PipelineTransformParams
from .utils import (_checked_int, _checked_seed, check_registered, read_transform_yaml, register_transform, transforms_from_yaml_list,
                    write_yaml)


def _check_transforms(transforms):
    """The checks of the constructor of a Pipeline. Returns the parameters that the transforms have in common.

    An optional parameter can be missing in some of the transforms. In the return value, it is only missing if it is missing in all of them."""

    if len(transforms) == 0:
        raise ValueError('Pipeline: expected at least one transform')

    required = ('nt_unpadded', 'nt_postpadding')
    params = {}                                    # name -> value, for the parameters that are given
    for (i, t) in enumerate(transforms):
        what = f'Pipeline: transforms[{i}] ({type(t).__name__})'
        if not isinstance(t, PipelineTransform):
            raise TypeError(f"{what} is not a transform: it does not subclass PipelineTransform; see"
                            f" pirate_frb.vibe_coded.utils for what a transform is")

        for k in PipelineTransformParams.names:
            v = getattr(t.params, k)
            if (k not in required) and not v:
                continue           # an optional parameter that is missing
            if params.setdefault(k, v) != v:
                raise ValueError(f'{what} has the parameter {k}={v}, but an earlier transform has {params[k]}; all transforms'
                                 f' of a pipeline have the same PipelineTransformParams')

    return PipelineTransformParams(**params)


@register_transform
class Pipeline(PythonTransform):
    """An ordered list of transforms, run one after another on the same chunk of data.

    Each transform sees the output of the one before it. The pipeline can be anything from RFI removal to a whole search. Usage::

        pipeline = Pipeline.read_yaml_file('configs/chimefrb/pipeline_fake_bonsai.yml')
        config = DedispersionConfig.from_yaml('configs/chimefrb/dedisperser_nosb.yml')
        plan = pipeline.make_plan(config, input_freq_descending=True)
        ctx = PipelineContext(pipeline, plan, beam_ids, initial_t0)
        ctx.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost | af_zero', -1))
        for (ichunk, (intensity, rfi_mask)) in enumerate(chunks):
            with ctx.batch(ichunk, 0):
                (ctx.intensity[...], ctx.rfi_mask[...]) = (intensity, rfi_mask)
                pipeline.launch(ctx)

    (``BumpAllocator`` is in ``pirate_frb.core``.) This is for one batch of beams. :class:`PipelineContext` shows the loop for several.

    The first line needs neither the GPU nor the dedispersion config, and finds nearly all mistakes in the file. The rest is only
    known when the pipeline is initialized, by :class:`PipelineContext` (see "two stages" in :class:`PipelineTransform`).

    **The pipeline file** has the list of transforms, and the parameters that they have in common::

        class_name: Pipeline

        nt_unpadded: 4096              # samples per chunk: the time_samples_per_chunk of the dedispersion config
        nt_postpadding: 1024           # samples after the chunk that the transforms also see
        detrender_nt_node: 512         # needed if there is a joint detrender: samples between the nodes of its splines in time
        detrender_nfreq_intervals: 6   # intervals of its splines in frequency
        seed: 137                      # needed if a transform draws random numbers. Not 0

        transforms:
        - include: my_rfi_file.yml     # relative to this file's directory
        - {class_name: MaskFillingJointDetrender, variance_timescale: 200.0, ...}
        - {class_name: BonsaiSnrmapWeights, nfreq_bins: 16, nbins: 8}
        - {class_name: ChimeDedisperser, unweighted_dd_variance: true}

    ``include`` stands for the contents of another file, which has one transform (``class_name`` etc. at the root). The dedispersion
    config is not in the file. It belongs to the data, like the number of beams.

    A pipeline can only be used for one stream of data, and by one PipelineContext. Use :meth:`clone` to get another one. In a yaml file, a
    Pipeline is always at the root, never in a list of transforms.

    One ``launch()`` processes exactly one chunk of one batch of beams, in an array of shape (nbeams, nfreq, nt_padded) that also has the samples after the
    chunk (see :class:`PipelineTransform`). Assembling these arrays from a stream of data is the caller's job. For CHIME's data files,
    :class:`~pirate_frb.chimefrb.ChimePipelineRunner` does it. All transforms use the same scratch memory (see :class:`PipelineContext`),
    and each sees the globals that those before it have created.

    Attributes (read-only):

    - ``transforms`` (tuple) -- the transforms, in launch order.
    - ``params`` (PipelineTransformParams) -- the parameters that they have in common.
    - ``uses_dedispersion_weights``, ``uses_dedispersion_kernels`` -- True if it is for one of the transforms.
    - ``prelude_timescale`` -- the largest one of the transforms.
    - ``nbeams``, ``nfreq`` etc. -- as for any transform.

    A Pipeline can be an element of another one, although not in a yaml file. Its transforms then see the same arrays and globals as
    if they were elements of the outer pipeline.
    """

    def __init__(self, transforms):
        """Create a Pipeline.

        Parameters
        ----------
        transforms : sequence
            One or more transforms (:class:`PipelineTransform` subclasses), all with the same
            :class:`PipelineTransformParams`, and not initialized. E.g. ``Pipeline(p.transforms[:3])`` is the beginning of the
            pipeline ``p``.
        """
        transforms = tuple(transforms)
        super().__init__(_check_transforms(transforms))
        self.transforms = transforms
        self.uses_dedispersion_weights = any(t.uses_dedispersion_weights for t in transforms)
        self.uses_dedispersion_kernels = any(t.uses_dedispersion_kernels for t in transforms)
        self.prelude_timescale = max(t.prelude_timescale for t in transforms)

    def initialize_inner(self, ctx):
        for t in self.transforms:
            t.initialize(self.dedispersion_plan, ctx)

    def launch_inner(self, ctx):
        for t in self.transforms:
            t.launch(ctx)

    def clone(self):
        """A new Pipeline with the same transforms and parameters. It is not initialized, even if this one is.

        This goes through the yaml form, so all transforms must have the decorator :func:`~pirate_frb.vibe_coded.utils.register_transform`.
        Raises ValueError if one of them doesn't."""
        check_registered(self)
        return self.from_yaml_dict(self.to_yaml_dict())

    def make_plan(self, dedispersion_config, *, input_freq_descending):
        """Makes a dedispersion plan that this pipeline can be initialized with.

        This takes a second if a transform runs dedispersion kernels, as :class:`ChimeDedisperser` does, and no time otherwise.
        A plan can be used for several pipelines, and does not have to come from this method: any complete plan is fine.

        Parameters
        ----------
        dedispersion_config : DedispersionConfig
            With a single frequency zone, and ``time_samples_per_chunk = nt_unpadded``. It also has the number of beams and batches.
        input_freq_descending : bool
            Whether the first frequency channel of the data is the highest, as in CHIME's. (The transforms only support True.)

        Returns
        -------
        DedispersionPlan

        """
        kernels = self.uses_dedispersion_kernels
        return DedispersionPlan(dedispersion_config, mega_ringbuf=kernels, gpu_kernels=kernels, input_freq_descending=input_freq_descending)

    # ---------------------------------------------------------------------------------
    #
    # The yaml form

    @classmethod
    def read_yaml_file(cls, filename, *, seed=None):
        """Reads a pipeline file, in the format of the class docstring.

        The file can also name transforms of your own, see :func:`~pirate_frb.vibe_coded.utils.register_transform`.

        Parameters
        ----------
        filename : str
        seed : int or None, optional
            Replaces the seed in the file.

        Returns
        -------
        Pipeline

        Raises
        ------
        ValueError, RuntimeError, TypeError
            If something is wrong with the file, or a file that it includes. If ``seed`` is given, and the file has no seed (a pipeline
            without random numbers has none). The message starts with the filename.
        OSError
            If a file can't be read.
        """
        d = read_transform_yaml(filename)
        try:
            if seed is not None:
                if 'seed' not in d:
                    raise ValueError("a seed was given, but the file has none (a pipeline without random numbers has none)")
                d['seed'] = _checked_seed(seed, 'the seed')
            return cls.from_yaml_dict(d)
        except (ValueError, RuntimeError, TypeError) as e:
            exc = next(t for t in (ValueError, RuntimeError, TypeError) if isinstance(e, t))
            raise exc(f'{filename}: {e}') from e

    def write_yaml_file(self, filename):
        """Writes :meth:`to_yaml_dict` to a yaml file, which :meth:`read_yaml_file` can read."""
        write_yaml(filename, self.to_yaml_dict(), header='# A pipeline file, see pirate_frb.vibe_coded.Pipeline.\n\n')

    def to_yaml_dict(self):
        """The contents of a pipeline file, as a dict. It has all transforms, without any ``include``."""
        p = self.params
        d = {'class_name': 'Pipeline', 'nt_unpadded': p.nt_unpadded, 'nt_postpadding': p.nt_postpadding}
        d.update({k: getattr(p, k) for k in self._optional_keys if getattr(p, k)})
        return {**d, 'transforms': [t.to_yaml_dict() for t in self.transforms]}

    # Keys at the root of the file, and members of PipelineTransformParams, where 0 means that they are not given.
    _optional_keys = ('detrender_nt_node', 'detrender_nfreq_intervals', 'seed')

    @classmethod
    def from_yaml_dict(cls, d):
        """The inverse of :meth:`to_yaml_dict`. See :meth:`read_yaml_file` for what is raised.

        Unlike this method of the other transforms, it doesn't have an argument ``params``, since these are in the dict."""

        name = d.get('class_name') if isinstance(d, dict) else None
        if name != 'Pipeline':
            raise ValueError(f"expected a pipeline, which has 'class_name: Pipeline' at the root, got class_name {name!r}")

        required = {'class_name', 'nt_unpadded', 'nt_postpadding', 'transforms'}
        (missing, unexpected) = (sorted(required - set(d)), sorted(str(k) for k in set(d) - required - set(cls._optional_keys)))
        if missing or unexpected:
            raise ValueError(f'wrong keys at the root of the pipeline: missing {missing}, unexpected {unexpected}')
        if ('detrender_nt_node' in d) != ('detrender_nfreq_intervals' in d):
            raise ValueError("'detrender_nt_node' and 'detrender_nfreq_intervals' must be given together (or neither)")

        params = {k: _checked_int(d[k], k, minval) for (k, minval) in [('nt_unpadded', 1), ('nt_postpadding', 0)]}
        params.update({k: _checked_int(d[k], k, 1) for k in ('detrender_nt_node', 'detrender_nfreq_intervals') if k in d})
        if 'seed' in d:
            params['seed'] = _checked_seed(d['seed'], 'seed')
        return cls(transforms_from_yaml_list('Pipeline', d['transforms'], PipelineTransformParams(**params)))

    def __repr__(self):
        return f'Pipeline({self._repr_geometry()}, {len(self.transforms)} transform(s))'
