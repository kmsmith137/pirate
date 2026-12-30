"""ChimePipelineConfig: the description of a CHIME pipeline as three yaml files, and the chain that it describes.

configs/chimefrb/ has the files, and its README.md says how they fit together. The test is
test_chime_pipeline_config.py.
"""

import os
import re

import yaml

from .Pipeline import Pipeline
from .utils import _checked_seed, transform_from_yaml_dict


def _parse(text, where):
    """The dict in a yaml text. 'where' (the filename, say) starts the messages."""
    if not isinstance(text, str):
        raise TypeError(f'{where}: expected the text of a yaml file (a string), got {type(text).__name__}')
    try:
        d = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError(f'{where}: not valid yaml: {e}') from e
    if not isinstance(d, dict):
        raise ValueError(f'{where}: expected a yaml mapping at the root, got {type(d).__name__}')
    return d


def _parse_pipeline(text, where):
    """:func:`_parse` for a pipeline file, plus the checks that don't need the other two files."""

    d = _parse(text, where)
    if d.get('class_name') != 'ChimePipeline':
        raise ValueError(f"{where}: expected a pipeline file, whose root has 'class_name: ChimePipeline', got class_name"
                         f" {d.get('class_name')!r}. (An RfiMaskPipeline is an rfi file: a pipeline file refers to it in"
                         f" 'default_files', or it is given with --rfi.) See configs/chimefrb/README.md")

    required = {'class_name', 'default_files', 'nt_unpadded', 'nt_postpadding', 'transforms'}
    (missing, unexpected) = (sorted(required - set(d)), sorted(str(k) for k in set(d) - required - {'seed'}))
    if missing or unexpected:
        raise ValueError(f'{where}: wrong keys at the root of the pipeline file: missing {missing}, unexpected {unexpected}')

    for k in ('nt_unpadded', 'nt_postpadding'):
        if isinstance(d[k], bool) or not isinstance(d[k], int):
            raise ValueError(f'{where}: {k} must be an integer, got {d[k]!r}')
    if 'seed' in d:
        d['seed'] = _checked_seed(d['seed'], f'{where}: seed')

    if not (isinstance(d['transforms'], list) and (len(d['transforms']) > 0)):
        raise ValueError(f"{where}: 'transforms' must be a non-empty list")
    from_rfi_file = [t for t in d['transforms'] if _is_from_rfi_file(t)]
    if len(from_rfi_file) > 1:
        raise ValueError(f"{where}: only one RfiMaskPipeline can be without 'transforms' (they are then in the rfi file), got {len(from_rfi_file)}")
    if any(set(t) != {'class_name'} for t in from_rfi_file):
        raise ValueError(f"{where}: an RfiMaskPipeline without 'transforms' (they are then in the rfi file) can't have other keys, got"
                         f" {from_rfi_file[0]}")
    if _has_nested_rfi_file(d['transforms']):
        raise ValueError(f"{where}: an RfiMaskPipeline without 'transforms' (they are then in the rfi file) must be an element of the"
                         f" pipeline file's own list of transforms, not of a transform inside it")

    roles = {'dedispersion'} | ({'rfi'} if from_rfi_file else set())
    files = d['default_files']
    if not isinstance(files, dict) or (set(files) != roles):
        raise ValueError(f"{where}: 'default_files' must list the files that the pipeline uses, {sorted(roles)} (the rfi file if"
                         f" and only if there is an RfiMaskPipeline without 'transforms'), each with a filename or null, got {files!r}")
    for (role, f) in files.items():
        if not ((f is None) or (isinstance(f, str) and f)):
            raise ValueError(f'{where}: default_files.{role} must be a filename or null, got {f!r}')
    return d


def _is_from_rfi_file(t):
    """Whether an element of a pipeline file's 'transforms' is an RfiMaskPipeline whose own transforms are in the rfi file."""
    return isinstance(t, dict) and (t.get('class_name') == 'RfiMaskPipeline') and ('transforms' not in t)


def _has_nested_rfi_file(transforms):
    """Whether _is_from_rfi_file() is true for an element of some transform in the list, at any depth."""
    for t in transforms:
        elements = t.get('transforms') if isinstance(t, dict) else None
        if isinstance(elements, list):
            if any(_is_from_rfi_file(e) for e in elements) or _has_nested_rfi_file(elements):
                return True
    return False


def _check_splines(transforms, where):
    """The transforms that depend on the detrender's splines must have the same 'nt_node' and 'nfreq_intervals'.

    These are the detrenders themselves, and the transforms that predict what is left of the noise after them. Nothing else would notice a
    difference: the peak finder's weights would be wrong. A detrender inside the RfiMaskPipeline has nothing to do with the others."""
    splines = [(t.get('class_name'), t['nt_node'], t['nfreq_intervals']) for t in transforms
               if isinstance(t, dict) and ('nt_node' in t) and ('nfreq_intervals' in t)]
    if any(s[1:] != splines[0][1:] for s in splines):
        raise ValueError(f"{where}: all transforms must have the same nt_node and nfreq_intervals, got "
                         + ', '.join(f'{name}: {h}, {n}' for (name, h, n) in splines))


class ChimePipelineConfig:
    """A CHIME pipeline: the texts of the yaml files that describe it, exactly as read. Usage::

        config = ChimePipelineConfig.from_files('configs/chimefrb/pipeline_fake_bonsai.yml',
                                                dedispersion='configs/chimefrb/dedisperser_nosb.yml')
        chain = config.build_chain()

    There are three files:

    - The **pipeline file** has the list of transforms, the block length, and the random seed::

          class_name: ChimePipeline

          default_files:                 # relative to this file's directory
            rfi: my_rfi_file.yml         # has the transforms of the RfiMaskPipeline below
            dedispersion: null           # no default: it must be given

          nt_unpadded: 4096
          nt_postpadding: 1024
          seed: 0                        # only if a transform draws random numbers

          transforms:
          - class_name: RfiMaskPipeline  # without 'transforms': they are in the rfi file
          - {class_name: MaskFillingJointDetrender, nt_node: 512, ...}
          - {class_name: BonsaiSnrmapWeights, nfreq_bins: 16, nbins: 8}
          - {class_name: ChimeDedisperser, output_variance: true, normalized_mean_square: false}

    - The **rfi file** is an :class:`RfiMaskPipeline` (``class_name`` and ``transforms``, no other keys). It takes the
      place of the RfiMaskPipeline without ``transforms`` in the pipeline file. If there is none, then the pipeline has
      no rfi file. (An RfiMaskPipeline can also have its ``transforms`` in the pipeline file.)
    - The **dedispersion file** is a :class:`~pirate_frb.DedispersionConfig`. The number of frequency channels and the
      length of a time sample come from it, and its ``time_samples_per_chunk`` must be ``nt_unpadded``.

    ``default_files`` lists the other files that the pipeline uses, each with a filename or null.

    All transforms in the pipeline file that have the parameters ``nt_node`` and ``nfreq_intervals`` (the splines of a joint fit) must
    agree on them.

    Attributes (read-only):

    - ``pipeline_yaml``, ``rfi_yaml``, ``dedispersion_yaml`` (str) -- the texts. ``rfi_yaml`` is None if the pipeline has
      no rfi file.
    - ``nt_unpadded``, ``nt_postpadding`` (int) -- samples per block, and samples after it that the chain also sees.
    - ``seed`` (int or None) -- of the transforms' random numbers.
    - ``dedispersion_config`` (DedispersionConfig) -- the dedispersion file, parsed.
    - ``dt_sample`` (float) -- the length of a time sample in seconds.
    - ``filenames`` (dict) -- where the texts came from, with the keys ``pipeline``, ``rfi`` and ``dedispersion``. A
      value is None if there is no such file, or if the name is not known. For messages and labels only.
    """

    def __init__(self, pipeline_yaml, rfi_yaml, dedispersion_yaml, filenames=None):
        """Parses the texts, and checks everything that can be checked without building the chain.

        Parameters
        ----------
        pipeline_yaml, dedispersion_yaml : str
            The texts of the pipeline file and the dedispersion file.
        rfi_yaml : str or None
            The text of the rfi file. None if and only if the pipeline uses none (see the class docstring).
        filenames : dict or None, optional
            See the class docstring. Missing keys mean "not known".

        Raises
        ------
        ValueError
            With a message that starts with the filename (or with "pipeline file" etc., if it is not known).
        """
        from ..pirate_pybind11 import DedispersionConfig

        filenames = dict(filenames or {})
        if not (set(filenames) <= {'pipeline', 'rfi', 'dedispersion'}):
            raise ValueError(f"ChimePipelineConfig: expected filenames to have the keys 'pipeline', 'rfi' and 'dedispersion', got {sorted(filenames)}")
        self.filenames = {role: filenames.get(role) for role in ('pipeline', 'rfi', 'dedispersion')}
        where = lambda role: str(self.filenames[role] or f'{role} file')

        d = _parse_pipeline(pipeline_yaml, where('pipeline'))
        uses_rfi = ('rfi' in d['default_files'])
        if uses_rfi != (rfi_yaml is not None):
            raise ValueError(f"{where('pipeline')}: the pipeline " + ("uses an rfi file, and none was given" if uses_rfi else
                             "doesn't use an rfi file, but one was given"))

        if uses_rfi:
            rfi = _parse(rfi_yaml, where('rfi'))
            if (rfi.get('class_name') != 'RfiMaskPipeline') or (set(rfi) != {'class_name', 'transforms'}):
                raise ValueError(f"{where('rfi')}: expected an rfi file, with 'class_name: RfiMaskPipeline' and 'transforms' at the root and"
                                 f" nothing else, got class_name {rfi.get('class_name')!r} and the keys {sorted(str(k) for k in rfi)}."
                                 f" See configs/chimefrb/README.md")

        _parse(dedispersion_yaml, where('dedispersion'))       # clearer messages for a text that isn't a yaml mapping
        try:
            dd = DedispersionConfig.from_yaml_string(dedispersion_yaml)
        except RuntimeError as e:
            raise ValueError(f"{where('dedispersion')}: {e}") from e
        if d['nt_unpadded'] != int(dd.time_samples_per_chunk):
            raise ValueError(f"{where('pipeline')} has nt_unpadded={d['nt_unpadded']}, but {where('dedispersion')} has"
                             f' time_samples_per_chunk={int(dd.time_samples_per_chunk)}: the two must be equal')

        self.pipeline_yaml = pipeline_yaml
        self.rfi_yaml = rfi_yaml
        self.dedispersion_yaml = dedispersion_yaml
        self.nt_unpadded = d['nt_unpadded']
        self.nt_postpadding = d['nt_postpadding']
        self.seed = d.get('seed')
        self.dedispersion_config = dd
        self.dt_sample = float(dd.time_sample_ms) * 1e-3
        # The yaml form of each transform, with the contents of the rfi file.
        self._transforms = [(rfi if _is_from_rfi_file(t) else t) for t in d['transforms']]
        _check_splines(d['transforms'], where('pipeline'))

    @staticmethod
    def from_files(pipeline, rfi=None, dedispersion=None, seed=None):
        """Reads the files.

        Parameters
        ----------
        pipeline : str
            The pipeline file.
        rfi, dedispersion : str or None, optional
            The other two files. None means the pipeline file's default (in ``default_files``, relative to the
            pipeline file's directory).
        seed : int or None, optional
            Replaces the seed in the text of the pipeline file. So ``pipeline_yaml`` is then not exactly the file, but
            it still describes the pipeline.

        Returns
        -------
        ChimePipelineConfig

        Raises
        ------
        ValueError
            If a file is needed that is neither given nor has a default; if an rfi file is given, and the pipeline
            uses none; if a seed is given, and the pipeline file has none; and as the constructor.
        OSError
            If a file can't be read.
        """
        pipeline = str(pipeline)
        with open(pipeline) as f:
            text = f.read()
        defaults = _parse_pipeline(text, pipeline)['default_files']

        if (rfi is not None) and ('rfi' not in defaults):
            raise ValueError(f"{pipeline}: the pipeline doesn't use an rfi file, but one was given: {rfi}")

        (texts, filenames) = ({}, {'pipeline': pipeline})
        for (role, given) in (('rfi', rfi), ('dedispersion', dedispersion)):
            if role not in defaults:
                continue
            if given is not None:
                filenames[role] = str(given)
            elif defaults[role] is not None:
                filenames[role] = os.path.join(os.path.dirname(pipeline), defaults[role])
            else:
                raise ValueError(f'{pipeline}: there is no default {role} file, so one must be given (--{role})')
            with open(filenames[role]) as f:
                texts[role] = f.read()

        if seed is not None:
            text = _replace_seed(text, _checked_seed(seed, 'the seed'), pipeline)
        return ChimePipelineConfig(text, texts.get('rfi'), texts['dedispersion'], filenames)

    def build_chain(self, nbeams=1, nfreq_rfi=1024, classes=(), ntransforms=None):
        """Builds a new chain, on the current CUDA device.

        (A chain can only be used for one stream of data, so every stream needs its own.)

        Parameters
        ----------
        nbeams : int, optional
            Some transforms, such as :class:`ChimeDedisperser`, only accept 1.
        nfreq_rfi : int, optional
            Channels of the RFI mask: the number of coarse channels in the data. The default is CHIME's.
        classes : sequence of type, optional
            Transform classes that are not in ``pirate_frb.chimefrb``, and that the yaml files name (e.g. from
            :func:`~pirate_frb.chimefrb.utils.load_module_classes`).
        ntransforms : int or None, optional
            Only build the first ``ntransforms`` transforms of the pipeline file's list. For timing and tests.

        Returns
        -------
        Pipeline

        """
        transforms = self._transforms
        if ntransforms is not None:
            if not (1 <= ntransforms <= len(transforms)):
                raise ValueError(f'ChimePipelineConfig.build_chain(): the pipeline has {len(transforms)} transforms, so ntransforms={ntransforms}'
                                 f' is out of range')
            transforms = transforms[:ntransforms]

        geometry = (nbeams, int(self.dedispersion_config.get_total_nfreq()), nfreq_rfi, self.nt_unpadded, self.nt_postpadding)
        context = dict(dt_sample=self.dt_sample, seed=self.seed, dedispersion_config=self.dedispersion_config)
        chain = Pipeline([transform_from_yaml_dict(t, *geometry, classes, **context) for t in transforms])

        # A transform that needs the seed refuses to be built without it. This is the opposite case.
        if (ntransforms is None) and (self.seed is not None) and (chain.seed is None):
            raise ValueError(f"{self.filenames['pipeline'] or 'pipeline file'}: there is a seed ({self.seed}), but no transform of the pipeline"
                             f' draws random numbers. Remove it')
        return chain

    def __repr__(self):
        names = [os.path.basename(f) for f in self.filenames.values() if f is not None]
        return f'ChimePipelineConfig({", ".join(names)})'


def _replace_seed(text, seed, where):
    """The text of a pipeline file, with another number in the line 'seed: N'.

    Everything else in the text is kept, including a comment behind the number."""
    (new, n) = re.subn(r'^(seed:[ \t]+)[^\s#]+', rf'\g<1>{seed}', text, flags=re.MULTILINE)
    if n != 1:
        raise ValueError(f"{where}: can't replace the seed, since the file has no line 'seed: N' at the root (a pipeline without random"
                         f' numbers has none)')
    (d0, d1) = (yaml.safe_load(text), yaml.safe_load(new))
    if (d1.pop('seed') != seed) or (d0.pop('seed', None) is None) or (d0 != d1):
        raise RuntimeError(f'{where}: replacing the seed in the text has changed something else')
    return new
