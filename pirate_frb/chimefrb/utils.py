"""The interface every chimefrb transform follows, and the helpers behind it.

The helpers: turning a yaml or legacy-json ``class_name`` into a class, the axis strings, and the
yaml/json file functions. Also :func:`pack_rfi_mask` and :func:`unpack_rfi_mask`, for the bit-packed
RFI mask.

WHAT A TRANSFORM IS. A subclass of :class:`PipelineTransform`, which is anything a
:class:`Pipeline` or :class:`RfiMaskPipeline` can run. Most are C++. A transform written in python subclasses
:class:`PythonTransform`, which is plain python on top of it -- ``ExamplePythonTransform`` (the
worked example) and anything a user writes. ``PythonTransform``'s docstring says how. A transform that RUNS other
transforms subclasses :class:`PipelineContainerBase` one level further down: the two pipeline
classes are those, and their ``from_yaml_dict`` take the extra argument ``classes``. (A Pipeline takes no ``params``.) Every
transform has::

    params                   PipelineTransformParams: the parameters that the transforms of a
                             chain have in common, the first argument of the constructor
    nt_unpadded,             ints: the block's time samples, then the samples after them
      nt_postpadding         that the chain also sees ("postpadding"; may be 0) (from params)
    nt_padded                int: nt_unpadded + nt_postpadding, the arrays' time length
    uses_dedispersion_weights,  bools: whether the transform needs the dedispersion config
      uses_dedispersion_kernels  of the search, and a complete dedispersion plan; False for most
    prelude_timescale        float: seconds until the transform has settled, if its pstate arrays
                             start from zero; 0.0 for most
    nbeams, nfreq            ints: the beams and channels of the block it processes
    nfreq_coarse             int: the channels of its RFI mask, a divisor of nfreq
    dt_sample, freq_range    floats: seconds per time sample; (lowest, highest) frequency in MHz

    initialize(plan, ctx)                                  inherited from PipelineTransform
    initialize_checked(ctx)                                computes what depends on the data, and declares the arrays that it needs
    launch(intensity, rfi_mask, ctx, stream=None)          inherited from PipelineTransform
    to_yaml_dict()                                         -> dict
    from_yaml_dict(d, params)                              classmethod -> instance

and, for the transforms with a legacy form only -- the five ported RFI transforms, the two
pipelines, and :class:`RfiMaskExtractor`, which is the old ``mask_counter`` in its
mask-saving role::

    from_json_dict(d, params)                              classmethod -> instance

TWO STAGES. The constructor (or ``from_yaml_dict()``) only knows what is in the yaml file. ``initialize()`` is called by the constructor of
:class:`PipelineContext`, with a dedispersion plan, and ``prelude_timescale`` and the attributes below it are only known after that. The
docstring of :class:`PipelineTransform` has more.

Most transforms treat all ``nt_padded`` samples alike; :class:`RfiMaskExtractor` copies the unpadded part only.

A clipper's mask has the resolution of the intensity, so its initialization raises an exception unless
``nfreq == nfreq_coarse``.

ARRAYS. The intensity and the RFI mask are arguments of ``launch()``. All other arrays belong to a
:class:`PipelineContext`, whose docstring describes the three kinds: scratch, pstate and globals. A
transform declares its arrays in ``initialize_checked()``, which the context's constructor calls, with
the methods ``add_scratch()``, ``add_pstate()``, ``create_global()`` and ``attach_global()`` of
:class:`PipelineTransform`. So a transform belongs to one context, and a context to one stream of blocks. A new
stream (another beam, or data after a gap) needs a new chain and a new context.

THE launch() CONTRACT. ``launch()`` is PipelineTransform's; it checks everything below and
raises RuntimeError, naming the transform, on a violation, before running the transform's
``launch_checked()``.

- ``intensity`` is a cupy float32 array of shape (nbeams, nfreq, nt_padded), C-contiguous. It
  can be anything, including NaN, at a masked sample.
- ``rfi_mask`` is a cupy uint32 array of shape (nbeams, nfreq_coarse, nt_padded//32), C-contiguous, in
  the format of :func:`pack_rfi_mask`: one bit per (beam, mask channel, time sample), and a set
  bit means good data. Each mask channel covers ``nfreq/nfreq_coarse`` consecutive channels of the
  intensity. Either array, or both, may be modified in place; which one is the transform's
  business, stated in its docstring. The two arrays must not overlap.
- ``ctx`` is the context that was constructed from the chain, and allocated. The caller sets
  ``ctx.beam_ids``, one id per beam in [0, 2**32), and ``ctx.t0``, the absolute index of
  the time sample ``intensity[..., 0]``, before each launch. The defaults, an empty list and -1, mean
  "unknown", which a transform that needs them refuses.
- ``stream`` is a cupy stream, or None for the current cupy stream. The launch is asynchronous
  on that stream; nothing synchronizes.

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
  :class:`RfiMaskPipeline`; ``pirate_frb cfrb json2yaml`` makes one from a legacy json file.
- ``from_json_dict`` reads one element of the old rf_pipelines json, whose ``class_name`` is
  the legacy name (``badchannel_mask``, ``intensity_clipper``, ...). A WHOLE legacy file goes
  through :func:`legacy_chain_from_json`, not ``from_json_dict`` directly, because of the
  ``mask_counter`` rule and the block length described there.

HOW A class_name BECOMES A CLASS. :func:`resolve_class` looks the name up first among the
``classes`` the caller passed in (matched by ``__name__``; this is how a transform you wrote
yourself, in a notebook or in your own module, gets found: :func:`load_module_classes`), then as an attribute of the
``pirate_frb.chimefrb`` package. For the legacy json, a fixed table maps the old names to
class names first.
"""

import copy
import importlib
import json
import operator
import os
import sys

import numpy as np
import yaml

from ..utils import atomic_print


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


def make_placeholder_plan(nbeams, nfreq, nfreq_coarse, nt_unpadded, *, freq_range=CHIME_FREQ_RANGE, time_sample_ms=None):
    """A dedispersion plan for a chain that is used without a search (see :func:`check_no_search`).

    It says what the data look like. Its trees are made up, see
    :meth:`DedispersionConfig.make_placeholder_for_rfi() <pirate_frb.DedispersionConfig.make_placeholder_for_rfi>`.
    ``freq_range`` is in MHz, and ``time_sample_ms=None`` means CHIME's sample length."""

    from ..pirate_pybind11 import DedispersionConfig, DedispersionPlan
    config = DedispersionConfig.make_placeholder_for_rfi(
        nfreq=nfreq, nfreq_coarse=nfreq_coarse, freq_min_MHz=freq_range[0], freq_max_MHz=freq_range[1],
        time_sample_ms=(CHIME_TIME_SAMPLE_MS if (time_sample_ms is None) else time_sample_ms),
        time_samples_per_chunk=nt_unpadded, nbeams=nbeams)
    return DedispersionPlan(config, mega_ringbuf=False, gpu_kernels=False)


def check_no_search(chain, where):
    """Raises ValueError if a chain needs the dedispersion config of a search. For code that runs a chain with :func:`make_placeholder_plan`.

    ``where`` is for the message, e.g. the name of the chain's file."""
    if chain.uses_dedispersion_weights or chain.uses_dedispersion_kernels:
        raise ValueError(f'{where}: the chain has a transform that is a part of the search, but is used without a dedispersion config. Expected RFI'
                         f' removal only')


def get_search_config(transform):
    """The dedispersion config, for ``initialize_checked()`` of the dedisperser or of a transform that computes its weights.

    These transforms take one beam only. Raises an exception if there are more."""
    if transform.nbeams != 1:
        raise ValueError(f'{type(transform).__name__}: expected a dedispersion config with one beam, got {transform.nbeams}')
    return transform.dedispersion_plan.config


def source_configs_dir():
    """The directory ``configs/chimefrb/`` in pirate's source tree.

    It holds the committed pipelines. ``configs/`` is not packaged, so the directory exists only in an
    editable install (as in a development workspace); a caller that may run elsewhere checks."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        'configs', 'chimefrb')


# -------------------------------------------------------------------------------------------------
#
# The bit-packed RFI mask. The format is stated in include/pirate/chimefrb/rfi_mask.hpp.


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
}


def resolve_class(class_name, classes=None):
    """The transform class named ``class_name``.

    See the section "how a class_name becomes a class" in the module docstring.

    Parameters
    ----------
    class_name : str
        A python class name, as written by ``to_yaml_dict()``.
    classes : sequence of type or None, optional
        The caller's own transform classes, searched first, by ``__name__``.

    Raises
    ------
    ValueError
        If nothing of that name is found, or what is found is not a PipelineTransform subclass. For a class that older yaml files name,
        the message says what to write instead.
    """

    if not isinstance(class_name, str):
        raise ValueError(f"expected 'class_name' to be a string, got {class_name!r}")

    for cls in (classes or ()):
        if getattr(cls, '__name__', None) == class_name:
            return _checked_transform_class(cls, class_name)

    if class_name in REPLACED_CLASSES:
        raise ValueError(f"the transform class {class_name!r} no longer exists: please change the yaml file. {REPLACED_CLASSES[class_name]}")

    import pirate_frb.chimefrb as pkg
    cls = getattr(pkg, class_name, None)
    if cls is None:
        extra = f", nor among the {len(classes)} class(es) passed in classes=[...]" if classes else \
            ". A transform of your own must be passed to the reader in classes=[...]"
        raise ValueError(f"unknown transform class_name {class_name!r}: not found in"
                         f" pirate_frb.chimefrb{extra}")
    return _checked_transform_class(cls, class_name)


def load_module_classes(filename):
    """The transform classes in a python file of your own, for the ``classes`` argument of the readers.

    The file is imported as a normal module: its directory is added to ``sys.path``, so it can import other files from
    there. Classes that it has imported from ``pirate_frb`` are left out.

    Parameters
    ----------
    filename : str
        A python file, ``NAME.py``.

    Returns
    -------
    list of type

    Raises
    ------
    ValueError
        If there is another module with the same name (e.g. a file called ``numpy.py``), or if the file has no transform
        class.
    OSError
        If there is no such file.
    """
    from .cpp_transforms import PipelineTransform   # here, not at module level: import cycle

    path = os.path.abspath(filename)
    (directory, basename) = os.path.split(path)
    (name, ext) = os.path.splitext(basename)
    if (ext != '.py') or ('.' in name):
        raise ValueError(f'load_module_classes: expected a python file NAME.py, without other dots in the name, got {filename!r}')
    if not os.path.isfile(path):
        raise FileNotFoundError(f'load_module_classes: no such file: {path}')

    if directory not in sys.path:
        sys.path.insert(0, directory)
    module = importlib.import_module(name)
    found = getattr(module, '__file__', None)
    if (found is None) or not os.path.samefile(found, path):
        raise ValueError(f'load_module_classes: importing {name!r} gives another module ({found}), not {path}. Rename the file')

    ret = [c for c in vars(module).values() if isinstance(c, type) and issubclass(c, PipelineTransform)
           and (c.__module__.split('.')[0] != 'pirate_frb')]
    if not ret:
        raise ValueError(f'load_module_classes: {path} defines no transform class (a subclass of PythonTransform)')
    return ret


def _checked_transform_class(cls, class_name):
    from .cpp_transforms import PipelineTransform   # here, not at module level: import cycle
    if not (isinstance(cls, type) and issubclass(cls, PipelineTransform)):
        raise ValueError(f"{class_name!r} is not a transform class (it does not subclass PipelineTransform)")
    return cls


def transform_from_yaml_dict(d, params, classes=None):
    """Build the transform that the yaml dict ``d`` describes, with the given :class:`PipelineTransformParams`.

    Dispatches on ``d['class_name']`` (see :func:`resolve_class`). The argument ``classes`` is only passed on to a
    CONTAINER -- a transform that runs other transforms, i.e. a :class:`PipelineContainerBase` -- which needs it in order
    to resolve its own elements, at any depth. So the factory of any other transform has the plain signature (d, params).

    A :class:`Pipeline` is refused, since it has its own parameters, and is not part of another pipeline.
    """

    # Here, not at module level: import cycle.
    from .Pipeline import Pipeline
    from .PipelineContainerBase import PipelineContainerBase

    if isinstance(d, dict) and ('include' in d):
        raise ValueError(f"got {d!r}: an 'include' only works in a yaml file, see chimefrb.utils.read_transform_yaml()")
    if not isinstance(d, dict) or ('class_name' not in d):
        raise ValueError(f"expected a dict with a 'class_name' key describing a transform, got {d!r}")

    cls = resolve_class(d['class_name'], classes)
    if issubclass(cls, Pipeline):
        raise ValueError("a Pipeline can only be at the root of a yaml file. Put its transforms in this list instead")
    if issubclass(cls, PipelineContainerBase):
        return cls.from_yaml_dict(d, params, classes=classes)
    return cls.from_yaml_dict(d, params)


# -------------------------------------------------------------------------------------------------
#
# Legacy json


# Legacy rf_pipelines class_name -> python class name, for everything that has a port. Closed
# set: a new transform has no legacy form. 'mask_counter' is special: only the one that
# legacy_chain_from_json() has marked as the extraction point becomes an RfiMaskExtractor,
# and the others are skipped (see transform_from_json_dict()).
LEGACY_JSON_CLASS_NAMES = {
    'pipeline': 'Pipeline',
    'wi_sub_pipeline': 'RfiMaskPipeline',
    'badchannel_mask': 'GpuBadChannelMask',
    'std_dev_clipper': 'GpuStdDevClipper',
    'intensity_clipper': 'GpuIntensityClipper',
    'polynomial_detrender': 'GpuPolynomialDetrender',
    'spline_detrender': 'GpuSplineDetrender',
    'mask_counter': 'RfiMaskExtractor',
}

# The key legacy_chain_from_json() adds to the one 'mask_counter' element that is the chain's
# extraction point. No old file carries it.
LEGACY_EXTRACT_KEY = 'pirate_extract'

# Legacy classes with no port that DO NOT CHANGE THE DATA -- writers and consumers that read
# the stream without touching it. transform_from_json_dict() skips these, with a printed
# note. Anything else unported raises, so that a transform that does change the data
# (mask_expander, chime_16k_derippler, noise_filler, ...) is refused rather than silently
# dropped.
IGNORED_JSON_CLASSES = frozenset([
    'chime_slow_pulsar_writer', 'chime_file_writer',
    'chime_assembled_chunk_file_writer', 'chime_packetizer', 'bonsai_dedisperser',
    'plotter_transform',
])


def transform_from_json_dict(d, params):
    """Build the transform that one element of a legacy rf_pipelines json describes.

    It is built with the given :class:`PipelineTransformParams`. Returns None if the element is one of
    :data:`IGNORED_JSON_CLASSES`, or a ``mask_counter`` that is not the marked extraction point.

    A whole file should go through :func:`legacy_chain_from_json`, which does the marking;
    called on an unmarked tree, this skips every ``mask_counter``.
    """

    if not isinstance(d, dict) or ('class_name' not in d):
        raise ValueError(f"expected a legacy json element with a 'class_name' key, got {d!r}")

    name = d['class_name']
    if (name == 'mask_counter') and not d.get(LEGACY_EXTRACT_KEY, False):
        atomic_print(f"transform_from_json_dict: skipping a 'mask_counter' element (where="
                     f"{d.get('where')!r}): in the old code it only fed monitoring statistics."
                     f" The LAST mask_counter of a chain is its extraction point and becomes an"
                     f" RfiMaskExtractor (see legacy_chain_from_json)", fd=2)
        return None
    if name in IGNORED_JSON_CLASSES:
        # To stderr, so that a converter writing yaml to stdout stays clean.
        atomic_print(f"transform_from_json_dict: skipping a '{name}' element (no pirate counterpart,"
                     f" and it does not modify the data)", fd=2)
        return None
    if name not in LEGACY_JSON_CLASS_NAMES:
        raise ValueError(f"legacy json class_name {name!r} has no pirate counterpart and is not"
                         f" known to leave the data unchanged; ported names: "
                         f"{sorted(LEGACY_JSON_CLASS_NAMES)}, skipped names: {sorted(IGNORED_JSON_CLASSES)}")

    cls = resolve_class(LEGACY_JSON_CLASS_NAMES[name])
    return cls.from_json_dict(d, params)


def _legacy_leaves(d):
    """The leaf elements of a legacy json tree, in document order.

    A 'pipeline' yields its elements' leaves, a 'wi_sub_pipeline' its sub-pipeline's, anything
    else itself."""

    name = d.get('class_name') if isinstance(d, dict) else None
    if name == 'pipeline':
        for e in d.get('elements', []):
            yield from _legacy_leaves(e)
    elif name == 'wi_sub_pipeline':
        yield from _legacy_leaves(d.get('sub_pipeline', {}))
    else:
        yield d


def _legacy_sub_pipelines(d):
    """All 'wi_sub_pipeline' elements of a legacy json tree, in document order. (They are not nested.)"""
    name = d.get('class_name') if isinstance(d, dict) else None
    if name == 'pipeline':
        for e in d.get('elements', []):
            yield from _legacy_sub_pipelines(e)
    elif name == 'wi_sub_pipeline':
        yield d


def legacy_clipper_nt_chunk(d):
    """The ``nt_chunk`` that the clippers of a legacy json tree agree on, or None.

    The clippers are ``intensity_clipper`` and ``std_dev_clipper``. The ones with 0 (which meant
    "the whole block") are ignored; None if every clipper has 0, or there is none. Raises
    ValueError if two clippers disagree: in pirate a clipper's chunk is the block, so such a chain
    has no single block length."""
    values = {}
    for e in _legacy_leaves(d):
        if isinstance(e, dict) and (e.get('class_name') in ('intensity_clipper', 'std_dev_clipper')):
            n = int(e.get('nt_chunk', 0))
            if n != 0:
                values.setdefault(n, e['class_name'])
    if len(values) > 1:
        raise ValueError(f'the legacy clippers disagree on nt_chunk ({sorted(values)}); pirate runs every'
                         f' clipper on the whole block, so they must all have the same nt_chunk (or 0)')
    return next(iter(values)) if values else None


def legacy_chain_from_json(d, nfreq, nfreq_coarse, nt_unpadded=None, nt_postpadding=None):
    """Build the transform that a WHOLE legacy rf_pipelines json describes, for data with the given numbers of channels.

    This is the entry point for a legacy file: ``d`` is from :func:`read_json`.

    THE BLOCK LENGTH. A legacy chain has no geometry of its own, but its clippers carry an
    ``nt_chunk``, and a pirate clipper's chunk is the whole block. So the clippers must agree
    on it (:func:`legacy_clipper_nt_chunk`; 0 is a wildcard), and ``nt_unpadded=None`` means
    that common value -- which is then required: a chain whose clippers all have 0, or that
    has none, needs ``nt_unpadded`` given. A given ``nt_unpadded`` must equal it.
    ``nt_postpadding=None`` means 0: the old code had no postpadding.

    THE LAST ``mask_counter`` IS THE EXTRACTION POINT. The old CHIME L1 server saved the RFI
    mask at the last ``mask_counter`` of its chain, in document order, and used the others
    for monitoring statistics only. So this marks the last one (a private key on a COPY of
    the tree; the caller's dict is untouched), which :func:`transform_from_json_dict` then
    turns into an :class:`RfiMaskExtractor`, and skips the rest with a note.

    The L1 server also refused a chain in which a clipper followed that mask_counter. Pirate
    runs such a chain -- the mask is whatever the extractor sees -- but prints a note on
    stderr, since the mask then differs from what the old server would have saved.

    Since every transform modifies one mask, at ``nfreq_coarse`` channels, some legacy chains
    cannot be read: a ``wi_sub_pipeline`` must downsample ``nfreq`` to ``nfreq_coarse`` channels,
    with no downsampling in time and ``w_cutoff = 0``. Such a chain is
    refused with a message that says which element is the problem. And a clipper must run at ``nfreq_coarse``
    channels, i.e. inside a ``wi_sub_pipeline`` unless ``nfreq == nfreq_coarse``. This is only noticed when the chain is initialized.

    Returns the top-level transform (not initialized), or None if the top-level element has no pirate
    counterpart (a lone writer, say).
    """

    d = copy.deepcopy(d)
    leaves = list(_legacy_leaves(d))
    counters = [i for (i, e) in enumerate(leaves) if e.get('class_name') == 'mask_counter']

    if counters:
        last = counters[-1]
        leaves[last][LEGACY_EXTRACT_KEY] = True

        clippers_after = [e['class_name'] for e in leaves[last+1:]
                          if 'clipper' in str(e.get('class_name', ''))]
        if clippers_after:
            atomic_print(f"legacy_chain_from_json: {len(clippers_after)} clipper(s) follow the last"
                         f" mask_counter ({clippers_after}). The old L1 server refused such a"
                         f" chain; pirate takes the mask at the RfiMaskExtractor, before them",
                         fd=2)

    common = legacy_clipper_nt_chunk(d)
    if nt_unpadded is None:
        if common is None:
            raise ValueError('legacy_chain_from_json: the chain has no clipper with a nonzero nt_chunk,'
                             ' so the block length must be given (nt_unpadded=..., or --nt-unpadded)')
        nt_unpadded = common
    elif (common is not None) and (common != nt_unpadded):
        raise ValueError(f'legacy_chain_from_json: the clippers have nt_chunk={common}, but'
                         f' nt_unpadded={nt_unpadded} was given; a clipper\'s chunk is the block, so'
                         f' the two must agree')
    if nt_postpadding is None:
        nt_postpadding = 0

    from .RfiMaskPipeline import RfiMaskPipeline        # here, not at module level: import cycle
    from .cpp_transforms import PipelineTransformParams
    for e in _legacy_sub_pipelines(d):
        RfiMaskPipeline.check_json_channels(e, nfreq, nfreq_coarse)

    chain = transform_from_json_dict(d, PipelineTransformParams(nt_unpadded=nt_unpadded, nt_postpadding=nt_postpadding))
    check_no_search(chain, 'legacy_chain_from_json')
    return chain


# CHIME's sample length: 384 FPGA counts of 2.56 us (bonsai's dt_sample). In milliseconds, as in a DedispersionConfig, and in seconds, as
# in PipelineTransform.dt_sample.
CHIME_TIME_SAMPLE_MS = 0.98304
CHIME_DT_SAMPLE = 1.0e-3 * CHIME_TIME_SAMPLE_MS


def check_json_keys(d, class_name, required):
    """Check the ``class_name`` of a legacy json element, and that it has every key in ``required``.

    Extra keys are allowed: old files sometimes carry more."""

    if d.get('class_name') != class_name:
        raise ValueError(f"expected legacy class_name {class_name!r}, got {d.get('class_name')!r}")
    missing = [k for k in required if k not in d]
    if missing:
        raise ValueError(f"legacy json for {class_name!r} is missing key(s) {missing}")


# -------------------------------------------------------------------------------------------------
#
# Axis strings (yaml and legacy json)


# The one place the OLD spelling of an axis survives. Everywhere else -- a constructor
# argument, a yaml file, a C++ printout -- an axis is 'freq', 'time' or 'none'.
_AXIS_FROM_JSON = {'AXIS_FREQ': 'freq', 'AXIS_TIME': 'time', 'AXIS_NONE': 'none'}


def axis_from_json(s):
    """The axis name, from the legacy json spellings 'AXIS_FREQ', 'AXIS_TIME', 'AXIS_NONE'."""
    if s not in _AXIS_FROM_JSON:
        raise ValueError(f"expected a legacy axis string, one of {sorted(_AXIS_FROM_JSON)}, got {s!r}")
    return _AXIS_FROM_JSON[s]


# -------------------------------------------------------------------------------------------------
#
# yaml / json files. Plain functions on plain dicts.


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


def read_json(filename):
    """The dict in a json file, e.g. a legacy rf_pipelines config."""
    with open(filename) as f:
        return json.load(f)
