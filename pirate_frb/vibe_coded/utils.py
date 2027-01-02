"""The interface that every transform follows, and the helpers behind it.

The helpers: turning a yaml ``class_name`` into a class, and the yaml file functions. Also :func:`pack_rfi_mask` and
:func:`unpack_rfi_mask`, for the bit-packed RFI mask.

WHAT A TRANSFORM IS. A subclass of :class:`PipelineTransform`, which is anything a
:class:`Pipeline` or :class:`RfiMaskPipeline` can run. Most are C++. A transform written in python subclasses
:class:`PythonTransform`, which is plain python on top of it -- ``ExamplePythonTransform`` (the
worked example) and anything a user writes. ``PythonTransform``'s docstring says how. A transform that RUNS other
transforms is called a container, and has them in its attribute ``transforms``. The two pipeline
classes are containers. (The ``from_yaml_dict()`` of a Pipeline takes no ``params``.) Every
transform has::

    params                   PipelineTransformParams: the parameters that the transforms of a
                             chain have in common, the first argument of the constructor
    nt_unpadded,             ints: the time samples of a chunk, then the samples after it
      nt_postpadding         that the chain also sees ("postpadding"; may be 0) (from params)
    nt_padded                int: nt_unpadded + nt_postpadding, the arrays' time length
    uses_dedispersion_weights,  bools: whether the transform needs the dedispersion config
      uses_dedispersion_kernels  of the search, and a complete dedispersion plan; False for most
    prelude_timescale        float: seconds until the transform has settled, if its persistent arrays
                             start from zero; 0.0 for most
    nbeams, nfreq            ints: the beams and channels of the data it processes
    nfreq_coarse             int: the channels of its RFI mask, a divisor of nfreq
    dt_sample, freq_range    floats: seconds per time sample; (lowest, highest) frequency in MHz

    initialize(plan, ctx)                                  inherited from PipelineTransform
    initialize_inner(ctx)                                computes what depends on the data, and declares the arrays that it needs
    launch(ctx)                                            inherited from PipelineTransform
    to_yaml_dict()                                         -> dict
    from_yaml_dict(d, params)                              classmethod -> instance

TWO STAGES. The constructor (or ``from_yaml_dict()``) only knows what is in the yaml file. ``initialize()`` is called by the constructor of
:class:`PipelineContext`, with a dedispersion plan, and ``nbeams`` and the attributes below it are only known after that. The
docstring of :class:`PipelineTransform` has more.

Most transforms treat all ``nt_padded`` samples alike; :class:`RfiMaskExtractor` copies the mask of the chunk only,
without the postpadding.

A clipper's mask has the resolution of the intensity, so its initialization raises an exception unless
``nfreq == nfreq_coarse``.

ARRAYS. All arrays belong to a :class:`PipelineContext`, ``ctx``. ``ctx.intensity`` and ``ctx.rfi_mask`` always exist. The docstring of the context describes the
others: scratch, pstate and globals. A
transform declares them in ``initialize_inner()``, which the context's constructor calls, with
the methods ``create_array()`` and ``attach_global()`` of :class:`PipelineTransform`. So a transform belongs to one context, and a context to one stream of chunks, for all
beams of a GPU. A new stream (other beams, or data after a gap) needs a new chain and a new context.

THE launch() CONTRACT. ``launch(ctx)`` is PipelineTransform's. It makes some checks, and
raises RuntimeError, naming the transform, if one fails. Then it runs the transform's
``launch_inner(ctx)``.

- ``ctx.intensity`` is a cupy float32 array of shape (nbeams, nfreq, nt_padded), C-contiguous. It
  can be anything, including NaN, at a masked sample.
- ``ctx.rfi_mask`` is a cupy uint32 array of shape (nbeams, nfreq_coarse, nt_padded//32), C-contiguous, in
  the format of :func:`pack_rfi_mask`: one bit per (beam, mask channel, time sample), and a set
  bit means good data. Each mask channel covers ``nfreq/nfreq_coarse`` consecutive channels of the
  intensity. Either array, or both, may be modified in place; which one is the transform's
  business, stated in its docstring.
- ``ctx.beam_ids`` has one id per beam in [0, 2**32), and ``ctx.t0`` is the absolute index of
  the time sample ``ctx.intensity[..., 0]``. ``ctx.ichunk`` and ``ctx.ibatch`` are the numbers of the chunk and the batch.

The code that launches a chain (the "driver") does this inside ``with ctx.batch(ichunk, ibatch, stream):``, which makes the stream current. The launch is
asynchronous on this stream. :class:`PipelineContext` has the rules for the order and the streams of the batches.

SERIALIZATION.

- ``to_yaml_dict()`` returns a plain dict of python scalars and lists that
  ``yaml.safe_dump`` accepts: a ``class_name`` key holding the transform's PYTHON class
  name (``GpuBadChannelMask``, ``Pipeline``, ...), then its semantic parameters. It never
  writes what is in its ``params``, which is supplied when reading (the exception is a :class:`Pipeline`: these are the
  keys at the root of its file), and never writes performance knobs, so a file is not tied
  to a GPU.
- ``from_yaml_dict(d, params)`` checks that
  ``d['class_name']`` is the class's
  own name and that the other keys are EXACTLY the expected ones (a misspelled key must not
  silently become a default), then constructs. The ``check_yaml_keys()`` classmethod of
  PipelineTransform does both checks.
- FILES. A pipeline file has the dict of a :class:`Pipeline`, whose ``read_yaml_file()`` reads it. It can include other
  files, each of which has the dict of one transform (:func:`read_transform_yaml`). An "rfi file" is one with an
  :class:`RfiMaskPipeline`; ``pirate_frb cfrb json2yaml`` makes one from a json file of the old search
  (see ``chimefrb/pipeline_yaml_from_legacy_json.py``).

HOW A class_name BECOMES A CLASS. Every transform that a yaml file can name has the decorator :func:`register_transform`. This is also
how a transform you wrote yourself gets found. It can be in a notebook, or in a file that you import
(the command line has an argument for such a file, see :func:`import_transform_file`).
"""

import importlib
import operator
import os
import sys

import numpy as np
import yaml

from ..pirate_pybind11 import PipelineTransform


# The CHIME band, in MHz.
CHIME_FREQ_RANGE = (400.0, 800.0)


def channel_frequencies(dedispersion_config):
    """The center of each frequency channel of CHIME's data, in MHz.

    CHIME's data have the highest frequency first. (A DedispersionConfig counts channels from the lowest frequency.)

    Parameters
    ----------
    dedispersion_config : DedispersionConfig
        Only its frequency zones are used. There can be more than one.

    Returns
    -------
    numpy.ndarray
        Float64, shape (nfreq,), decreasing.
    """
    zone_nfreq = np.asarray(dedispersion_config.zone_nfreq, dtype=np.int64)
    edges = np.asarray(dedispersion_config.zone_freq_edges, dtype=np.float64)
    if (len(zone_nfreq) == 0) or (len(edges) != len(zone_nfreq) + 1):
        raise ValueError(f'channel_frequencies: the dedispersion config has zone_nfreq={list(zone_nfreq)} and'
                         f' zone_freq_edges={list(edges)}')
    first = np.concatenate([[0], np.cumsum(zone_nfreq)])          # first channel of each zone, counted from the lowest frequency
    return np.interp(np.arange(first[-1]) + 0.5, first, edges)[::-1].copy()


def make_placeholder_plan(nbeams, nfreq, nfreq_coarse, nt_unpadded, *, nbatches=1, num_active_batches=1, freq_range=CHIME_FREQ_RANGE,
                          time_sample_ms=None):
    """A dedispersion plan for a chain that is used without a search (see :func:`check_no_search`).

    It says what the data look like. Its trees are made up, see
    :meth:`DedispersionConfig.make_placeholder_for_rfi() <pirate_frb.DedispersionConfig.make_placeholder_for_rfi>`.
    ``nbeams`` is the number of beams in a batch. ``freq_range`` is in MHz, and ``time_sample_ms=None`` means CHIME's sample length."""

    from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
    config = DedispersionConfig.make_placeholder_for_rfi(
        nfreq=nfreq, nfreq_coarse=nfreq_coarse, freq_min_MHz=freq_range[0], freq_max_MHz=freq_range[1],
        time_sample_ms=(CHIME_TIME_SAMPLE_MS if (time_sample_ms is None) else time_sample_ms),
        time_samples_per_chunk=nt_unpadded, nbeams=nbeams, nbatches=nbatches, num_active_batches=num_active_batches)
    return DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)


def check_no_search(chain, where):
    """Raises ValueError if a chain needs the dedispersion config of a search. For code that runs a chain with :func:`make_placeholder_plan`.

    ``where`` is for the message, e.g. the name of the chain's file."""
    if chain.uses_dedispersion_weights or chain.uses_dedispersion_kernels:
        raise ValueError(f'{where}: the chain has a transform that is a part of the search, but is used without a dedispersion config. Expected RFI'
                         f' removal only')


def get_search_config(transform):
    """The dedispersion config for one beam, for ``initialize_inner()`` of a transform that computes the weights of the search.

    These transforms take one beam per batch, so this raises an exception if there are more. The result is a copy of the config, with one
    beam and one batch: the tables of the weights don't depend on the number of batches."""
    if transform.nbeams != 1:
        raise ValueError(f'{type(transform).__name__}: expected a dedispersion config with one beam per batch, got beams_per_batch={transform.nbeams}')
    config = transform.dedispersion_plan.config        # (this is a copy)
    config.beams_per_gpu = config.num_active_batches = 1
    return config


def source_configs_dir():
    """The directory ``configs/chimefrb/`` in pirate's source tree.

    It holds the committed pipelines. ``configs/`` is not packaged, so the directory exists only in an
    editable install (as in a development workspace); a caller that may run elsewhere checks."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        'configs', 'chimefrb')


# -------------------------------------------------------------------------------------------------
#
# The bit-packed RFI mask. The format is stated in include/pirate/vibe_coded/rfi_mask.hpp.


def _array_module(x, name):
    """cupy if ``x`` is a cupy array, numpy if it is a numpy array, else an exception."""
    cp = sys.modules.get('cupy')       # a cupy array cannot exist unless cupy was imported
    if (cp is not None) and isinstance(x, cp.ndarray):
        return cp
    if isinstance(x, np.ndarray):
        return np
    raise TypeError(f'expected {name} to be a numpy or cupy array, got {type(x).__name__}')


def pack_rfi_mask(good):
    """Pack a boolean array (True = good data) into an RFI mask.

    The RFI mask is the array that a kernel takes as ``rfi_mask``. The inverse is
    :func:`unpack_rfi_mask`.

    The mask has one bit per time sample, and a set bit means good data. Time sample ``t`` is
    bit ``t % 32`` (least significant first) of word ``t // 32``.

    Parameters
    ----------
    good : numpy.ndarray or cupy.ndarray
        Bool array of shape (nbeams, nfreq_coarse, nt), where nt (``nt_padded`` for a transform's
        mask) is a multiple of 32. Any other number of leading axes is also allowed.

    Returns
    -------
    numpy.ndarray or cupy.ndarray
        The same kind of array as ``good``: uint32, C-contiguous, shape
        (nbeams, nfreq_coarse, nt//32).
    """

    xp = _array_module(good, 'good')

    if good.dtype != bool:
        raise TypeError(f'pack_rfi_mask: expected a bool array, got dtype {good.dtype}')
    if (good.ndim < 1) or (good.shape[-1] % 32):
        raise ValueError(f'pack_rfi_mask: expected the last axis (time) to have a multiple of 32'
                         f' samples, got shape {good.shape}')

    # Packing the flattened array is the same as packing each row, since a row is a whole
    # number of bytes. (cupy.packbits() has no 'axis' argument.)
    packed = xp.packbits(good.ravel(), bitorder='little')
    return packed.view(np.uint32).reshape(good.shape[:-1] + (good.shape[-1] // 32,))


def unpack_rfi_mask(rfi_mask, nfreq=None):
    """Unpack an RFI mask into a boolean array (True = good data).

    The inverse of :func:`pack_rfi_mask`, which describes the format.

    Parameters
    ----------
    rfi_mask : numpy.ndarray or cupy.ndarray
        Uint32 array of shape (nbeams, nfreq_coarse, nt//32). Any other number of leading axes
        is also allowed.
    nfreq : int or None, optional
        If given, a multiple of nfreq_coarse: the number of frequency channels of an intensity
        array that the mask describes. Each mask channel is then repeated nfreq/nfreq_coarse
        times, so that the result has the shape of the intensity.

    Returns
    -------
    numpy.ndarray or cupy.ndarray
        The same kind of array as ``rfi_mask``: a new bool array of shape
        (nbeams, nfreq_coarse, nt), or (nbeams, nfreq, nt) if ``nfreq`` is given.
    """

    xp = _array_module(rfi_mask, 'rfi_mask')

    if rfi_mask.dtype != np.uint32:
        raise TypeError(f'unpack_rfi_mask: expected a uint32 array, got dtype {rfi_mask.dtype}')
    if rfi_mask.ndim < 1:
        raise ValueError('unpack_rfi_mask: expected an array with at least one axis')

    bits = xp.unpackbits(rfi_mask.ravel().view(np.uint8), bitorder='little')
    good = bits.astype(bool).reshape(rfi_mask.shape[:-1] + (32 * rfi_mask.shape[-1],))

    if nfreq is None:
        return good

    if (rfi_mask.ndim < 2) or (rfi_mask.shape[-2] < 1) or (nfreq < 1) or (nfreq % rfi_mask.shape[-2]):
        raise ValueError(f'unpack_rfi_mask: expected nfreq to be a multiple of the number of mask'
                         f' channels, got nfreq={nfreq} and rfi_mask.shape={rfi_mask.shape}')

    return xp.repeat(good, nfreq // rfi_mask.shape[-2], axis=-2)


# -------------------------------------------------------------------------------------------------
#
# Class resolution


# Classes that older yaml files name, and what to write instead.
REPLACED_CLASSES = {
    'GpuJointDetrender': "Write 'class_name: JointDetrender', and add the key 'weights: null'. If there is a key 'mask_if_unconverged',"
                         " delete it.",
    'WeightedJointDetrender': "Write 'class_name: JointDetrender', and add the key 'weights: W'.",
    'AspirationalVarianceEstimator': "Write 'class_name: IntensityVarianceEstimator', without the key 'alpha'. After it, add a transform with"
                                     " 'class_name: AspirationalDataWeights', and the key 'spectral_index', whose value is that of 'alpha'.",
    'CautiousVarianceEstimator': "Write 'class_name: IntensityVarianceEstimator' with its keys, as in configs/chimefrb/pipeline_cautious.yml.",
}


# The transforms that a yaml file can name: {class name: class}. See register_transform().
_registered_transforms = {}


def register_transform(cls):
    """Class decorator for a transform: a yaml file can then name it, as ``class_name: <name of the class>``.

    For a python transform, and for a C++ transform whose python methods are injected (``inject_methods`` returns the C++ class)::

        @register_transform
        class MyTransform(PythonTransform):

        @register_transform
        @ksgpu.inject_methods(JointDetrender)
        class JointDetrenderInjections:

    A subclass of a registered class is not registered by itself. Base classes like :class:`PythonTransform` are not registered.

    Raises
    ------
    TypeError
        If ``cls`` is not a subclass of :class:`PipelineTransform`.
    ValueError
        If a different class of the same name is registered. (If the same class is defined again, e.g. by running a cell of a
        notebook twice, then the new one replaces the old one.)
    """
    if not (isinstance(cls, type) and issubclass(cls, PipelineTransform)):
        raise TypeError(f'register_transform: expected a subclass of PipelineTransform, got {cls!r}')
    (name, old) = (cls.__name__, _registered_transforms.get(cls.__name__))
    if (old is not None) and ((old.__module__, old.__qualname__) != (cls.__module__, cls.__qualname__)):
        raise ValueError(f'register_transform: there are two transforms with the name {name!r}, in {old.__module__} and {cls.__module__}')
    _registered_transforms[name] = cls
    return cls


def check_registered(transform):
    """Raises ValueError unless the class of ``transform``, and of every transform inside it, is the registered class of its name.

    Otherwise a yaml file with this name gives another class, or none."""
    cls = type(transform)
    if _registered_transforms.get(cls.__name__) is not cls:
        raise ValueError(f"the class of the transform {cls.__name__} in {cls.__module__} is not registered: please use the decorator @register_transform."
                         " (If the class was defined again after the transform was constructed, then construct it again.)")
    for t in getattr(transform, 'transforms', ()):
        check_registered(t)


def resolve_class(class_name):
    """The transform class named ``class_name``, as written by ``to_yaml_dict()``. See :func:`register_transform`.

    Raises
    ------
    ValueError
        If no class of that name is registered. For a class that older yaml files name, the message says what to write instead.
    """

    if not isinstance(class_name, str):
        raise ValueError(f"expected 'class_name' to be a string, got {class_name!r}")
    if class_name in REPLACED_CLASSES:
        raise ValueError(f"the transform class {class_name!r} no longer exists: please change the yaml file. {REPLACED_CLASSES[class_name]}")
    if class_name not in _registered_transforms:
        raise ValueError(f"unknown transform class_name {class_name!r}. (A transform of your own needs the decorator @register_transform,"
                         " and the file that defines it must be imported.)")
    return _registered_transforms[class_name]


def import_transform_file(filename):
    """Imports a python file with transforms of your own, so that a yaml file can name them.

    They must have the decorator :func:`register_transform`. The file is imported as a normal module: its directory is added to
    ``sys.path``, so it can import other files from there.

    Parameters
    ----------
    filename : str
        A python file, ``NAME.py``.

    Raises
    ------
    ValueError
        If there is another module with the same name (e.g. a file called ``numpy.py``), or if the file has no transform class
        with the decorator.
    OSError
        If there is no such file.
    """
    path = os.path.abspath(filename)
    (directory, basename) = os.path.split(path)
    (name, ext) = os.path.splitext(basename)
    if (ext != '.py') or ('.' in name):
        raise ValueError(f'import_transform_file: expected a python file NAME.py, without other dots in the name, got {filename!r}')
    if not os.path.isfile(path):
        raise FileNotFoundError(f'import_transform_file: no such file: {path}')

    if directory not in sys.path:
        sys.path.insert(0, directory)
    importlib.invalidate_caches()        # without this, a file that was written a moment ago may not be found
    module = importlib.import_module(name)
    found = getattr(module, '__file__', None)
    if (found is None) or not os.path.samefile(found, path):
        raise ValueError(f'import_transform_file: importing {name!r} gives another module ({found}), not {path}. Rename the file')

    # The file may also have got its transforms from another file, but pirate's own don't count.
    registered = list(_registered_transforms.values())
    if not any(any(c is r for r in registered) and (c.__module__.split('.')[0] != 'pirate_frb') for c in vars(module).values()):
        raise ValueError(f'import_transform_file: {path} has no transform class with the decorator @register_transform')


def transform_from_yaml_dict(d, params):
    """Build the transform that the yaml dict ``d`` describes, with the given :class:`PipelineTransformParams`.

    Dispatches on ``d['class_name']`` (see :func:`resolve_class`). A :class:`Pipeline` is refused, since it has its own parameters, and
    is not part of another pipeline.
    """

    from .Pipeline import Pipeline      # here, not at module level: import cycle

    if isinstance(d, dict) and ('include' in d):
        raise ValueError(f"got {d!r}: an 'include' only works in a yaml file, see vibe_coded.utils.read_transform_yaml()")
    if not isinstance(d, dict) or ('class_name' not in d):
        raise ValueError(f"expected a dict with a 'class_name' key describing a transform, got {d!r}")

    cls = resolve_class(d['class_name'])
    if issubclass(cls, Pipeline):
        raise ValueError("a Pipeline can only be at the root of a yaml file. Put its transforms in this list instead")
    return cls.from_yaml_dict(d, params)


def transforms_from_yaml_list(class_name, transforms, params):
    """Builds the transforms of a container, for its ``from_yaml_dict()``.

    If one can't be built, then the message of the exception starts with its position and its class, e.g.
    ``transforms[12] (GpuStdDevClipper): ...``

    Parameters
    ----------
    class_name : str
        The container's, for messages.
    transforms : list
        The value of ``transforms`` in the container's yaml form: a non-empty list, with the dict of one transform in each element.
    params : PipelineTransformParams
        For all transforms.

    Returns
    -------
    list of PipelineTransform
    """
    if not (isinstance(transforms, list) and (len(transforms) > 0)):
        raise ValueError(f"{class_name}.from_yaml_dict: 'transforms' must be a non-empty list")

    out = []
    for (i, e) in enumerate(transforms):
        try:
            out.append(transform_from_yaml_dict(e, params))
        except (ValueError, RuntimeError, TypeError) as exc:
            name = e.get('class_name') if isinstance(e, dict) else None
            name = '' if ((name is None) or str(exc).startswith(str(name))) else f' ({name})'
            exc_type = next(t for t in (ValueError, RuntimeError, TypeError) if isinstance(exc, t))
            raise exc_type(f'transforms[{i}]{name}: {exc}') from exc
    return out


# CHIME's sample length: 384 FPGA counts of 2.56 us (bonsai's dt_sample). In milliseconds, as in a DedispersionConfig, and in seconds, as
# in PipelineTransform.dt_sample.
CHIME_TIME_SAMPLE_MS = 0.98304
CHIME_DT_SAMPLE = 1.0e-3 * CHIME_TIME_SAMPLE_MS


# -------------------------------------------------------------------------------------------------
#
# yaml files. Plain functions on plain dicts.


def _checked_int(x, what, minval):
    """The python int 'x' from a yaml file, after checking that it is one, and at least 'minval'. 'what' starts the message."""
    if isinstance(x, bool) or not isinstance(x, int) or (x < minval):
        raise ValueError(f'{what} must be an integer >= {minval}, got {x!r}')
    return x


def _checked_seed(seed, what):
    """The seed as a python int, after checking that it is an integer in [1, 2**64).

    The seed is from a pipeline file or an argument ('what' says which, for the message). Zero is refused, since it means
    "no seed" in PipelineTransformParams."""
    try:
        s = operator.index(seed)    # a python or numpy integer, not a float
    except TypeError:
        s = None
    if isinstance(seed, bool) or (s is None) or not (0 <= s < 2**64):
        raise ValueError(f'{what} must be an integer in [1, 2**64), got {seed!r}')
    if s == 0:
        raise ValueError(f'{what} must not be 0, which means "no seed". Choose another number, e.g. 137')
    return int(s)


# Line width that _YamlDumper wraps a transform's parameters at. A soft target: pyyaml
# breaks at the last comma that fits, so a line can overshoot it a little (to 105 columns
# on the old search's production chain, whose longest transform would be 136 on one line).
YAML_WIDTH = 100

# Columns per level of nesting. Note pyyaml pads the '-' of a block sequence entry out to
# the full indent, so a nested transform in block style starts '-   class_name:'.
YAML_INDENT = 4


class _YamlDumper(yaml.SafeDumper):
    """yaml.SafeDumper, but with lists and mappings of scalars written inline.

    A list of scalars is written inline (``freq_range: [400.0, 800.0]``, one ``[lo, hi]`` per mask
    range), and so is a mapping whose values are scalars or lists of scalars, which is how a
    transform's parameters end up on one line

        - {class_name: GpuStdDevClipper, axis: freq, sigma: 3.0, Df: 1, Dt: 1, two_pass: true}

    rather than nine. Anything that holds something deeper -- the two pipeline classes, and
    GpuBadChannelMask with its list of mask ranges -- stays in block style, so the structure of
    a chain is still one element per line."""


def _is_scalar(x):
    return isinstance(x, (int, float, str, bool)) or (x is None)


def _is_scalar_list(x):
    return isinstance(x, list) and (len(x) > 0) and all(_is_scalar(y) for y in x)


def _represent_list(dumper, data):
    return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=_is_scalar_list(data))


def _represent_dict(dumper, data):
    flow = (len(data) > 0) and all(_is_scalar(v) or _is_scalar_list(v) for v in data.values())
    return dumper.represent_mapping('tag:yaml.org,2002:map', data, flow_style=flow)


_YamlDumper.add_representer(list, _represent_list)
_YamlDumper.add_representer(dict, _represent_dict)


def yaml_string(data, header=None, width=None):
    """The plain dict ``data`` (e.g. a ``to_yaml_dict()``) as yaml text.

    Keys are in their natural order, and each transform's parameters inline (:class:`_YamlDumper`).
    The text is preceded by ``header`` (a string of ``#`` comment lines, ending in a newline) if one is given.

    ``width`` is the wrap column, defaulting to :data:`YAML_WIDTH`. Note that pyyaml ignores
    a width of 4 or less (it falls back to 80), so callers that expose this should refuse a
    small one rather than pass it through."""
    s = yaml.dump(data, Dumper=_YamlDumper, sort_keys=False, indent=YAML_INDENT,
                  width=(YAML_WIDTH if (width is None) else width))
    return (header + s) if (header is not None) else s


def write_yaml(filename, data, header=None):
    """Write :func:`yaml_string` of ``data`` to a file."""
    with open(filename, 'w') as f:
        f.write(yaml_string(data, header))


def read_yaml(filename):
    """The dict in a yaml file (``yaml.safe_load``)."""
    with open(filename) as f:
        return yaml.safe_load(f)


def read_transform_yaml(filename):
    """The dict in a yaml file that describes a transform, such as a pipeline file, with the contents of the files that it includes.

    In a list ``transforms``, at any depth, an element can be ``{include: FILENAME}``, without other keys. It is replaced by the dict in that
    file, which has one transform (``class_name`` etc. at the root). The filename is relative to the directory of the file with the include. The
    included file can include others.

    Raises
    ------
    ValueError
        If a file is not valid yaml, or has no ``class_name`` at the root, or includes itself, or if an include is not as described above. The
        message starts with the name of the file.
    OSError
        If a file can't be read.
    """

    def read(filename, including):
        path = os.path.realpath(filename)
        if path in including:
            raise ValueError(f'{filename}: the file includes itself, directly or through another file')
        try:
            d = read_yaml(filename)
        except yaml.YAMLError as e:
            raise ValueError(f'{filename}: not valid yaml: {e}') from e
        if not isinstance(d, dict) or ('class_name' not in d):
            raise ValueError(f"{filename}: expected a yaml file that describes a pipeline or a transform, with 'class_name' at the root")
        return expand(d, filename, including + [path])

    def expand(d, filename, including):
        transforms = d.get('transforms')
        if not isinstance(transforms, list):
            return d
        out = []
        for t in transforms:
            if isinstance(t, dict) and ('include' in t):
                if (len(t) != 1) or not isinstance(t['include'], str) or not t['include']:
                    raise ValueError(f"{filename}: expected 'include: FILENAME', without other keys, got {t!r}")
                included = os.path.join(os.path.dirname(filename), t['include'])
                if not os.path.isfile(included):
                    raise FileNotFoundError(f"{filename}: no such file: {included} ('include: {t['include']}')")
                t = read(included, including)
            elif isinstance(t, dict):
                t = expand(t, filename, including)
            out.append(t)
        return {**d, 'transforms': out}

    return read(str(filename), [])
