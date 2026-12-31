"""Pipeline: a list of transforms and the parameters that they have in common, usually read from a yaml file.

A transform that runs other transforms is a container (PipelineContainerBase). A Pipeline runs them on its own block of data. The other
container in this package is RfiMaskPipeline, which is normally an element of a Pipeline.

The pipeline files that we use are in configs/chimefrb/, and the README.md there says how they fit together. The tests are
test_pipeline.py and test_pipeline_files.py.
"""

from ..pirate_pybind11 import DedispersionPlan
from .PipelineContainerBase import PipelineContainerBase
from .cpp_transforms import PipelineTransformParams
from .utils import _checked_int, _checked_seed, check_json_keys, read_transform_yaml, write_yaml


class Pipeline(PipelineContainerBase):
    """An ordered list of transforms, run one after another on the same block of data.

    Each transform sees the output of the one before it. The pipeline can be anything from RFI removal to a whole search. Usage::

        pipeline = Pipeline.read_yaml_file('configs/chimefrb/pipeline_fake_bonsai.yml')
        config = DedispersionConfig.from_yaml('configs/chimefrb/dedisperser_nosb.yml')
        plan = pipeline.make_plan(config, input_freq_descending=True)
        ctx = PipelineContext(pipeline, plan)
        ctx.allocate()
        pipeline.launch(intensity, rfi_mask, ctx)              # for each block

    The first line needs neither the GPU nor the dedispersion config, and finds nearly all mistakes in the file. The rest is only
    known when the pipeline is initialized, by :class:`PipelineContext` (see "two stages" in :class:`PipelineTransform`).

    **The pipeline file** has the list of transforms, and the parameters that they have in common::

        class_name: Pipeline

        nt_unpadded: 4096              # samples per block: the time_samples_per_chunk of the dedispersion config
        nt_postpadding: 1024           # samples after the block that the transforms also see
        detrender_nt_node: 512         # needed if there is a joint detrender: samples between the nodes of its splines in time
        detrender_nfreq_intervals: 6   # intervals of its splines in frequency
        seed: 137                      # needed if a transform draws random numbers. Not 0

        transforms:
        - include: my_rfi_file.yml     # relative to this file's directory
        - {class_name: MaskFillingJointDetrender, variance_timescale: 200.0, ...}
        - {class_name: BonsaiSnrmapWeights, nfreq_bins: 16, nbins: 8}
        - {class_name: ChimeDedisperser, output_variance: true, normalized_mean_square: false}

    ``include`` stands for the contents of another file, which has one transform (``class_name`` etc. at the root). The dedispersion
    config is not in the file. It belongs to the data, like the number of beams.

    A pipeline can only be used for one stream of data, and by one PipelineContext. Use :meth:`clone` to get another one. In a yaml file, a
    Pipeline is always at the root, never in a list of transforms.

    One ``launch()`` processes exactly one (nbeams, nfreq, nt_padded) block. Assembling the blocks from a stream of data is the caller's
    job. For CHIME's data files, :class:`ChimePipelineRunner` does it. All transforms use the same scratch memory (see
    :class:`PipelineContext`), and each sees the globals that those before it have created.

    Attributes (read-only):

    - ``transforms`` (tuple) -- the transforms, in launch order.
    - ``params`` (PipelineTransformParams) -- the parameters that they have in common.
    - ``uses_dedispersion_weights``, ``uses_dedispersion_kernels``, ``prelude_timescale``, ``nfreq`` etc. -- as for any transform.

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
        (transforms, params) = self.check_transforms(transforms)
        super().__init__(params, transforms)

    def initialize_checked(self, ctx):
        self.initialize_transforms(self.dedispersion_plan, ctx)

    def launch_checked(self, intensity, rfi_mask, ctx):
        # The pipeline's stream is current (PipelineTransform.launch() made it so), which each
        # transform's launch() defaults to.
        for t in self.transforms:
            t.launch(intensity, rfi_mask, ctx)

    def clone(self):
        """A new Pipeline with the same transforms and parameters. It is not initialized, even if this one is."""

        def classes(t):
            yield type(t)
            for x in getattr(t, 'transforms', ()):
                yield from classes(x)

        return self.from_yaml_dict(self.to_yaml_dict(), classes=list(classes(self)))

    def make_plan(self, dedispersion_config, *, input_freq_descending):
        """Makes a dedispersion plan that this pipeline can be initialized with.

        This takes a second if a transform runs dedispersion kernels, as :class:`ChimeDedisperser` does, and no time otherwise.
        A plan can be used for several pipelines, and does not have to come from this method: any complete plan is fine.

        Parameters
        ----------
        dedispersion_config : DedispersionConfig
            With a single frequency zone, ``time_samples_per_chunk = nt_unpadded``, and ``beams_per_gpu = beams_per_batch``.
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
    # The yaml and legacy-json forms

    @classmethod
    def read_yaml_file(cls, filename, *, classes=None, seed=None):
        """Reads a pipeline file, in the format of the class docstring.

        Parameters
        ----------
        filename : str
        classes : sequence of type or None, optional
            Transform classes that are not in ``pirate_frb.chimefrb``, and that the file names (e.g. from
            :func:`~pirate_frb.chimefrb.utils.load_module_classes`).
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
            return cls.from_yaml_dict(d, classes=classes)
        except (ValueError, RuntimeError, TypeError) as e:
            exc = next(t for t in (ValueError, RuntimeError, TypeError) if isinstance(e, t))
            raise exc(f'{filename}: {e}') from e

    def write_yaml_file(self, filename):
        """Writes :meth:`to_yaml_dict` to a yaml file, which :meth:`read_yaml_file` can read."""
        write_yaml(filename, self.to_yaml_dict(), header='# A pipeline file, see pirate_frb.chimefrb.Pipeline.\n\n')

    def to_yaml_dict(self):
        """The contents of a pipeline file, as a dict. It has all transforms, without any ``include``."""
        p = self.params
        d = {'class_name': 'Pipeline', 'nt_unpadded': p.nt_unpadded, 'nt_postpadding': p.nt_postpadding}
        d.update({k: getattr(p, k) for k in self._optional_keys if getattr(p, k)})
        return {**d, 'transforms': self.transforms_yaml_list()}

    # Keys at the root of the file, and members of PipelineTransformParams, where 0 means that they are not given.
    _optional_keys = ('detrender_nt_node', 'detrender_nfreq_intervals', 'seed')

    @classmethod
    def from_yaml_dict(cls, d, *, classes=None):
        """The inverse of :meth:`to_yaml_dict`. See :meth:`read_yaml_file` for ``classes``, and what is raised.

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
        return cls(cls.transforms_from_yaml_list(d, PipelineTransformParams(**params), classes))

    @classmethod
    def from_json_dict(cls, d, params):
        """From a legacy rf_pipelines ``pipeline`` element. (Its class was rf_pipelines::pipeline.)

        The element's ``name`` is ignored. Elements in it with no pirate counterpart that do not
        modify the data are skipped with a printed note (see ``chimefrb.utils``)."""
        check_json_keys(d, 'pipeline', ['elements'])
        return cls(cls.transforms_from_json_elements(d['elements'], params, 'pipeline'))

    def __repr__(self):
        return f'Pipeline({self._repr_geometry()}, {len(self.transforms)} transform(s))'
