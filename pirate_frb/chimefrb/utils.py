"""The interface every chimefrb transform follows, and the helpers behind it: turning a yaml
or legacy-json ``class_name`` into a class, the axis strings, and the yaml/json file functions.
Also :func:`pack_rfi_mask` and :func:`unpack_rfi_mask`, for the bit-packed RFI mask.

WHAT A TRANSFORM IS. A subclass of :class:`GpuTransform`, which is anything a
:class:`Pipeline` or :class:`RfiMaskPipeline` can run. Nine are C++, on that class directly:
the five ported RFI transforms (GpuBadChannelMask, GpuIntensityClipper, GpuStdDevClipper,
GpuPolynomialDetrender, GpuSplineDetrender), GpuNestedBoxClipper, GpuJointDetrender,
BonsaiMaskFiller and MaskFillingJointDetrender. A transform written in python subclasses :class:`GpuPythonTransform`, which
is plain python on top of it -- ``ExamplePythonTransform`` (the worked example) and anything a
user writes. ``GpuPythonTransform``'s docstring says how. A transform that RUNS other
transforms subclasses :class:`GpuContainerBase` one level further down: the two pipeline
classes are those, and its ``from_yaml_dict`` takes the extra ``classes`` argument and the
reader context that the dispatcher below forwards to a container (see SERIALIZATION). Every
transform has::

    nbeams, nfreq            ints: the beams and channels of the block it processes,
                             fixed at construction
    nt_unpadded,             ints: the block's time samples, then the samples after them
      nt_postpadding         that the chain also sees ("postpadding"; may be 0), fixed at
                             construction
    nt_padded                int: nt_unpadded + nt_postpadding, the arrays' time length
    nfreq_rfi                int: the channels of its RFI mask, a divisor of nfreq
    scratch_nelts            int: float32 scratch elements launch() needs; may be 0
    pstate_nelts             int: float32 elements of persistent state launch() needs;
                             0 for a transform with no state between blocks
    uses_variance_estimates  bool: whether launch() needs the variance estimates bonsai_varest
    yaml_context_keys        tuple of str (class attribute): the reader context its
                             from_yaml_dict() takes; () for most (see SERIALIZATION)
    seed                     int or None: the seed of its random numbers; None for most
    prelude_timescale        float: seconds a driver runs a cold chain before using its
                             output; 0.0 for most

    launch(intensity, rfi_mask, *, scratch, bonsai_varest=None, pstate=None, beam_id=None, t0=None,
           stream=None)                                    inherited from GpuTransform
    to_yaml_dict()                                         -> dict
    from_yaml_dict(d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
                                                           classmethod -> instance

and, for the transforms with a legacy form only -- the five C++ transforms, the two
pipelines, and :class:`RfiMaskExtractor`, which is the old ``mask_counter`` in its
mask-saving role::

    from_json_dict(d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
                                                           classmethod -> instance

Every constructor and factory takes the geometry in that order, (nbeams, nfreq, nfreq_rfi,
nt_unpadded, nt_postpadding), and none has a default for ``nt_postpadding``. Most transforms
treat all ``nt_padded`` samples alike; :class:`RfiMaskExtractor` copies the unpadded part only.

A clipper's mask has the resolution of the intensity, so its constructor takes no
``nfreq_rfi``, and its factories raise unless ``nfreq == nfreq_rfi``.

THE launch() CONTRACT. ``launch()`` is GpuTransform's; it checks everything below and
raises RuntimeError, naming the transform, on a violation, before running the transform's
``launch_checked()``. Everything after ``rfi_mask`` is KEYWORD-ONLY (a positional call raises
TypeError): three of the arguments are float32 arrays and two are integers, so a positional
call could swap them unnoticed.

- ``intensity`` is a cupy float32 array of shape (nbeams, nfreq, nt_padded), C-contiguous. It
  can be anything, including NaN, at a masked sample.
- ``rfi_mask`` is a cupy uint32 array of shape (nbeams, nfreq_rfi, nt_padded//32), C-contiguous, in
  the format of :func:`pack_rfi_mask`: one bit per (beam, mask channel, time sample), and a set
  bit means good data. Each mask channel covers ``nfreq/nfreq_rfi`` consecutive channels of the
  intensity. Either array, or both, may be modified in place; which one is the transform's
  business, stated in its docstring.
- ``scratch`` is a REQUIRED keyword argument: a 1-d C-contiguous cupy float32 array with
  at least ``scratch_nelts`` elements (any array, even an empty one, when scratch_nelts is
  0), or the literal ``None``, which allocates one. There is deliberately no default, so
  that a caller who wants the allocation says ``scratch=None`` and can see it in the call.
  Contents on entry are ignored and on exit are garbage; a transform uses a prefix of it.
  One call processes exactly one block. The caller is responsible for passing a
  128-byte-aligned array, which is not checked (a cupy allocation always is): the sub-arrays a
  transform carves out are aligned relative to the base, so a misaligned base misaligns all of
  them.
- ``pstate`` is the transform's PERSISTENT STATE, what it keeps from one block to the next: a
  1-d C-contiguous cupy float32 array with at least ``pstate_nelts`` elements, read and updated
  in place, with the alignment rule of ``scratch``. The caller owns it: one array per stream of
  blocks (one beam's consecutive blocks, say), zeroed at the start of the stream (all zeros
  means "no history"), and passed to every launch of that stream, in order. None is allowed
  only when ``pstate_nelts`` is 0, and is never a fresh array: a stateful transform given None
  raises. A container holds its elements' state in slices of its own ``pstate``
  (:class:`GpuContainerBase`).
- ``bonsai_varest`` holds the per-beam VARIANCE ESTIMATES (:class:`GpuTransform` has their contract):
  a C-contiguous cupy float32 array of shape (nbeams, 3, nfreq), read and/or updated in place,
  which the caller owns like ``pstate``. It is required, and never None, if the transform's
  ``uses_variance_estimates`` is set, and must be None (or empty) otherwise. A container passes
  it WHOLE to each element that uses it, rather than slicing it.
- ``beam_id`` is the id of the block's beam 0, in [0, 2**32), and ``t0`` the absolute index of
  the time sample ``intensity[..., 0]``, >= 0; None (the default) means unknown, which
  ``launch_checked()`` sees as -1, and which a transform that needs them refuses.
- No two of the five arrays may overlap.
- ``stream`` is a cupy stream, or None for the current cupy stream. The launch is asynchronous
  on that stream; nothing synchronizes.

SERIALIZATION.

- ``to_yaml_dict()`` returns a plain dict of python scalars and lists that
  ``yaml.safe_dump`` accepts: a ``class_name`` key holding the transform's PYTHON class
  name (``GpuBadChannelMask``, ``Pipeline``, ...), then its semantic parameters. It never
  writes the geometry (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding: properties of
  the data, supplied when reading) and never writes performance knobs, so a file is not tied
  to a GPU.
- ``from_yaml_dict(d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)`` checks that
  ``d['class_name']`` is the class's
  own name and that the other keys are EXACTLY the expected ones (a misspelled key must not
  silently become a default), then constructs. The ``check_yaml_keys()`` classmethod of
  GpuTransform does both checks.
- A chain FILE (``write_yaml_file()``, ``pirate_frb cfrb json2yaml``) is the root transform's
  dict with more keys after ``class_name``: ``nt_unpadded`` and ``nt_postpadding``, the time
  geometry the chain is meant to run at, and ``seed``, the chain's random seed, present if and
  only if a transform of the chain draws random numbers (:func:`chain_yaml_file_dict`). Only
  the root of a file carries them, and only the file readers (``read_yaml_file()``,
  ``pirate_frb cfrb joint_chain``, ``mask_filling_chain`` and ``time_pipeline``, through
  :func:`chain_from_yaml_file_dict`) take them off; arguments of the same names override them.
  A ``from_yaml_dict()`` never sees them, so a nested container that carries them, or a root
  dict handed to ``from_yaml_dict()`` directly, is refused. ``pirate_frb cfrb joint_chain``
  derives a chain file from another, with its detrender pairs replaced by GpuJointDetrender
  (:func:`joint_chain_file_dict`), and ``pirate_frb cfrb mask_filling_chain`` one from that, with
  its last detrender and mask filler replaced by MaskFillingJointDetrender
  (:func:`mask_filling_chain_file_dict`). ``pirate_frb cfrb insert_transforms`` derives one with
  extra transforms (:func:`insert_transforms_file_dict`).
- THE READER CONTEXT. A few values that a transform's factory may need are not in its yaml
  dict: ``dt_sample``, the length of a time sample in seconds, a property of the data (like
  the geometry) that the reader is given; and the seed, which the file stores once, at its
  root. A leaf's factory takes the ones named in its class's ``yaml_context_keys`` as keyword
  arguments, e.g. ``from_yaml_dict(d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding,
  *, dt_sample=None, seed=None)`` for the two mask fillers (:class:`BonsaiMaskFiller`,
  :class:`MaskFillingJointDetrender`), and only ``dt_sample`` for :class:`GpuNestedBoxClipper`; a
  container's factory takes the whole context and passes it on (:func:`transform_from_yaml_dict`, which hands each
  factory what it takes).
- ``from_json_dict`` reads one element of the old rf_pipelines json, whose ``class_name`` is
  the legacy name (``badchannel_mask``, ``intensity_clipper``, ...). A WHOLE legacy file goes
  through :func:`legacy_chain_from_json`, not ``from_json_dict`` directly, because of the
  ``mask_counter`` rule and the block length described there.

HOW A class_name BECOMES A CLASS. :func:`resolve_class` looks the name up first among the
``classes`` the caller passed in (matched by ``__name__``; this is how a transform you wrote
yourself, in your own module or in a notebook, gets found), then as an attribute of the
``pirate_frb.chimefrb`` package. For the legacy json, a fixed table maps the old names to
class names first.
"""

import copy
import json
import operator
import os
import sys

import numpy as np
import yaml

from ..utils import atomic_print


# The CHIME band, which the legacy json never recorded: rf_pipelines' badchannel_mask read
# it from the stream at bind time. GpuBadChannelMask.from_json_dict() assumes it.
CHIME_FREQ_RANGE = (400.0, 800.0)


# float32 elements per 128-byte GPU cache line (constants::bytes_per_gpu_cache_line in C++).
SCRATCH_ALIGN = 32


def source_configs_dir():
    """``configs/chimefrb/`` in pirate's source tree: the committed RFI chains and CHIME
    dedispersion configs. ``configs/`` is not packaged, so the directory exists only in an
    editable install (as in a development workspace); a caller that may run elsewhere checks."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        'configs', 'chimefrb')


def padded_scratch_nelts(nelts):
    """How many float32 elements a scratch sub-array of ``nelts`` OCCUPIES, once padded to a
    128-byte boundary.

    A transform that carves several sub-arrays out of one scratch array concatenates them
    back-to-back, and each one should start on a cache line, which is what a coalesced GPU
    load wants. Pad every piece with this, both when laying the array out and when adding up
    ``scratch_nelts``, so the two cannot drift apart. The C++ twin is
    ``padded_scratch_nelts()`` in include/pirate/chimefrb/Transform.hpp."""
    return ((nelts + SCRATCH_ALIGN - 1) // SCRATCH_ALIGN) * SCRATCH_ALIGN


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
    """Pack a boolean array (True = good data) into an RFI mask, the array that a kernel takes
    as ``rfi_mask``. The inverse is :func:`unpack_rfi_mask`.

    The mask has one bit per time sample, and a set bit means good data. Time sample ``t`` is
    bit ``t % 32`` (least significant first) of word ``t // 32``.

    Parameters
    ----------
    good : numpy.ndarray or cupy.ndarray
        Bool array of shape (nbeams, nfreq_rfi, nt), where nt (``nt_padded`` for a transform's
        mask) is a multiple of 32. Any other number of leading axes is also allowed.

    Returns
    -------
    numpy.ndarray or cupy.ndarray
        The same kind of array as ``good``: uint32, C-contiguous, shape
        (nbeams, nfreq_rfi, nt//32).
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
    """Unpack an RFI mask into a boolean array (True = good data). The inverse of
    :func:`pack_rfi_mask`, which describes the format.

    Parameters
    ----------
    rfi_mask : numpy.ndarray or cupy.ndarray
        Uint32 array of shape (nbeams, nfreq_rfi, nt//32). Any other number of leading axes
        is also allowed.
    nfreq : int or None, optional
        If given, a multiple of nfreq_rfi: the number of frequency channels of an intensity
        array that the mask describes. Each mask channel is then repeated nfreq/nfreq_rfi
        times, so that the result has the shape of the intensity.

    Returns
    -------
    numpy.ndarray or cupy.ndarray
        The same kind of array as ``rfi_mask``: a new bool array of shape
        (nbeams, nfreq_rfi, nt), or (nbeams, nfreq, nt) if ``nfreq`` is given.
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


def resolve_class(class_name, classes=None):
    """The transform class named ``class_name`` (section "how a class_name becomes a class"
    in the module docstring).

    Parameters
    ----------
    class_name : str
        A python class name, as written by ``to_yaml_dict()``.
    classes : sequence of type or None, optional
        The caller's own transform classes, searched first, by ``__name__``.

    Raises
    ------
    ValueError
        If nothing of that name is found, or what is found is not a GpuTransform subclass.
    """

    if not isinstance(class_name, str):
        raise ValueError(f"expected 'class_name' to be a string, got {class_name!r}")

    for cls in (classes or ()):
        if getattr(cls, '__name__', None) == class_name:
            return _checked_transform_class(cls, class_name)

    import pirate_frb.chimefrb as pkg
    cls = getattr(pkg, class_name, None)
    if cls is None:
        extra = f", nor among the {len(classes)} class(es) passed in classes=[...]" if classes else \
            ". A transform of your own must be passed to the reader in classes=[...]"
        raise ValueError(f"unknown transform class_name {class_name!r}: not found in"
                         f" pirate_frb.chimefrb{extra}")
    return _checked_transform_class(cls, class_name)


def _checked_transform_class(cls, class_name):
    from .cpp_transforms import GpuTransform   # here, not at module level: import cycle
    if not (isinstance(cls, type) and issubclass(cls, GpuTransform)):
        raise ValueError(f"{class_name!r} is not a transform class (it does not subclass GpuTransform)")
    return cls


# The READER CONTEXT: values that the reader of a chain file is given (or that the file stores
# at its root, like the seed), and that some transforms' yaml factories need. A transform names
# the ones it takes in its class attribute yaml_context_keys (see GpuTransform).
YAML_CONTEXT_KEYS = ('dt_sample', 'seed')


def transform_from_yaml_dict(d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, classes=None, *,
                             dt_sample=None, seed=None):
    """Build the transform that the yaml dict ``d`` describes, at the given geometry.

    Dispatches on ``d['class_name']`` (see :func:`resolve_class`). Two kinds of argument go
    only to the factories that take them, so that a leaf transform's factory keeps the plain
    signature (d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):

    - ``classes`` goes only to a CONTAINER -- a transform that runs other transforms, i.e. a
      :class:`GpuContainerBase` -- which needs it in order to resolve its own elements, at
      any depth.
    - The reader context, ``dt_sample`` (the length of a time sample, in seconds) and ``seed``
      (the chain's random seed), keyword-only, goes WHOLE to a container, which passes it on
      to its elements, and to a leaf only as the keywords named in its class's
      ``yaml_context_keys``: none, for most transforms. None means "not given"; a factory that
      needs a value refuses None.
    """

    from .GpuContainerBase import GpuContainerBase     # here, not at module level: import cycle

    if not isinstance(d, dict) or ('class_name' not in d):
        raise ValueError(f"expected a dict with a 'class_name' key describing a transform, got {d!r}")

    context = {'dt_sample': dt_sample, 'seed': seed}
    cls = resolve_class(d['class_name'], classes)
    if issubclass(cls, GpuContainerBase):
        return cls.from_yaml_dict(d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, classes=classes,
                                  **context)

    keys = tuple(cls.yaml_context_keys)
    unknown = [k for k in keys if k not in context]
    if unknown:
        raise ValueError(f'{cls.__name__}.yaml_context_keys names {unknown}, which the chain reader does not'
                         f' provide: the reader context is {YAML_CONTEXT_KEYS}')
    return cls.from_yaml_dict(d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding,
                              **{k: context[k] for k in keys})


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


def transform_from_json_dict(d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
    """Build the transform that one element of a legacy rf_pipelines json describes, at the
    given geometry -- or return None if the element is one of :data:`IGNORED_JSON_CLASSES`,
    or a ``mask_counter`` that is not the marked extraction point.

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
    return cls.from_json_dict(d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)


def _legacy_leaves(d):
    """The leaf elements of a legacy json tree, in document order: a 'pipeline' yields its
    elements' leaves, a 'wi_sub_pipeline' its sub-pipeline's, anything else itself."""

    name = d.get('class_name') if isinstance(d, dict) else None
    if name == 'pipeline':
        for e in d.get('elements', []):
            yield from _legacy_leaves(e)
    elif name == 'wi_sub_pipeline':
        yield from _legacy_leaves(d.get('sub_pipeline', {}))
    else:
        yield d


def legacy_clipper_nt_chunk(d):
    """The ``nt_chunk`` that the clippers (``intensity_clipper``, ``std_dev_clipper``) of a
    legacy json tree agree on, ignoring the ones with 0 (which meant "the whole block"); None if
    every clipper has 0, or there is none. Raises ValueError if two clippers disagree: in
    pirate a clipper's chunk is the block, so such a chain has no single block length."""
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


def legacy_chain_from_json(d, nbeams, nfreq, nfreq_rfi, nt_unpadded=None, nt_postpadding=None):
    """Build the transform that a WHOLE legacy rf_pipelines json describes, at the given
    geometry: the entry point for a legacy file (``Pipeline.read_json_file`` and
    ``pirate_frb cfrb json2yaml`` both come here).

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

    Since every transform modifies one mask, at ``nfreq_rfi`` channels, some legacy chains
    cannot be read: a ``wi_sub_pipeline`` must downsample ``nfreq`` to ``nfreq_rfi`` channels,
    with no downsampling in time and ``w_cutoff = 0``, and a clipper must run at ``nfreq_rfi``
    channels, i.e. inside a ``wi_sub_pipeline`` unless ``nfreq == nfreq_rfi``. Such a chain is
    refused with a message that says which element is the problem.

    Returns the top-level transform, or None if the top-level element has no pirate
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

    chain = transform_from_json_dict(d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)

    if counters and (chain is not None) and (chain.get_mask_extractor() is None):
        raise RuntimeError('legacy_chain_from_json: internal error: the marked mask_counter did'
                           ' not become an RfiMaskExtractor')
    return chain


# CHIME's sample length in seconds, 384 FPGA counts of 2.56 us (bonsai's dt_sample). The default
# --dt-sample of 'pirate_frb cfrb json2yaml', 'joint_chain' and 'mask_filling_chain', which build a
# chain only to validate it.
CHIME_DT_SAMPLE = 0.00098304

# The mask filler of CHIME's production bonsai config (bonsai_production_fixed_coarse_graining_
# hybrid_0.8_0.015.txt; see notes/chimefrb.tex, "The mask filler"), as BonsaiMaskFiller's yaml
# keys, in seconds. A legacy json chain does not describe the filler: in the old code it was a
# step of bonsai's, after the chain. The prelude is as long as the reweighting timescale, which
# is how long the filler's weights take to settle.
BONSAI_MASK_FILLER_TIMESCALES = {'variance_timescale': 200.0, 'reweighting_timescale': 400.0,
                                 'prelude_timescale': 400.0}


def append_bonsai_mask_filler(chain, dt_sample, seed=0):
    """A new :class:`Pipeline`: ``chain``'s transforms (or ``chain`` itself, if it is not a
    Pipeline) followed by a :class:`BonsaiMaskFiller` at the chain's geometry, with CHIME's
    production timescales (``BONSAI_MASK_FILLER_TIMESCALES``), ``dt_sample`` (seconds) and
    ``seed``. This is what ``pirate_frb cfrb json2yaml`` writes, since a legacy json chain has
    no mask filler. The new Pipeline shares the chain's transforms (it does not copy them)."""
    from . import BonsaiMaskFiller, Pipeline

    geometry = (chain.nbeams, chain.nfreq, chain.nfreq_rfi, chain.nt_unpadded, chain.nt_postpadding)
    t = BONSAI_MASK_FILLER_TIMESCALES
    filler = BonsaiMaskFiller(*geometry, dt_sample, t['variance_timescale'], t['reweighting_timescale'],
                              t['prelude_timescale'], seed)
    elements = list(chain.transforms) if isinstance(chain, Pipeline) else [chain]
    return Pipeline(elements + [filler])


def check_json_keys(d, class_name, required):
    """Check that a legacy json element has the expected ``class_name`` and carries every
    key in ``required`` (extra keys are allowed: old files sometimes carry more)."""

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
# yaml / json files. Plain functions on plain dicts; Pipeline.write_yaml_file() and friends
# are thin wrappers around these.


def pipeline_yaml_header(class_name, from_json=False):
    """The comment that Pipeline/RfiMaskPipeline.write_yaml_file() and 'pirate_frb cfrb
    json2yaml' put at the top of a file: what the format is, and the line of python that
    reads the file back.

    ``class_name`` must be the file's top-level ``class_name`` ('Pipeline' or
    'RfiMaskPipeline'), since that is the class whose ``read_yaml_file()`` accepts the
    file -- ``GpuTransform.check_yaml_keys()`` rejects a file whose top-level class is a
    different one, so a header naming the wrong class would send the reader into that
    error. ``from_json`` adds a line saying the chain was converted from the legacy
    rf_pipelines json format.

    The result is ``#`` comment lines ending in a blank line, ready to be the ``header`` of
    :func:`yaml_string` or :func:`write_yaml`."""

    lines = ['This is the "pirate" yaml format for a CHIMEFRB transform chain.']

    if from_json:
        lines += ['It was converted from the "rf_pipelines" json format,'
                  " using 'pirate_frb cfrb json2yaml'."]

    lines += ['To read it:',
              f'  pipeline = pirate_frb.chimefrb.{class_name}.read_yaml_file'
              '(filename, nbeams=..., nfreq=..., nfreq_rfi=..., dt_sample=...)',
              '(dt_sample, the length of a time sample in seconds, is needed if the chain has a mask filler)']

    return ''.join(f'# {line}\n' for line in lines) + '\n'


# The keys that the root of a chain FILE carries besides the root transform's own (the module
# docstring, SERIALIZATION), in this order: the time geometry the chain is meant to run at, and
# the chain's random seed (only in a chain with a transform that draws random numbers).
YAML_ROOT_KEYS = ('nt_unpadded', 'nt_postpadding', 'seed')


def chain_yaml_file_dict(chain):
    """What a chain FILE holds: ``chain.to_yaml_dict()`` with the root keys inserted after
    ``class_name``: ``nt_unpadded`` and ``nt_postpadding`` (the chain's own), and ``seed``, the
    chain's ``seed``, if it is not None (see :class:`GpuTransform`)."""
    d = chain.to_yaml_dict()
    root = {'class_name': d['class_name'], 'nt_unpadded': int(chain.nt_unpadded),
            'nt_postpadding': int(chain.nt_postpadding)}
    if chain.seed is not None:
        root['seed'] = int(chain.seed)
    root.update((k, v) for (k, v) in d.items() if k != 'class_name')
    return root


def _checked_seed(seed, what):
    """The seed, from a file's root key or a reader's argument ('what' says which, for the
    message): an integer in [0, 2**64), as BonsaiMaskFillingKernel takes it."""
    try:
        s = operator.index(seed)    # a python or numpy integer, not a float
    except TypeError:
        s = None
    if isinstance(seed, bool) or (s is None) or not (0 <= s < 2**64):
        raise ValueError(f'{what} must be an integer in [0, 2**64), got {seed!r}')
    return int(s)


def yaml_root_geometry(d, nt_unpadded=None, nt_postpadding=None, seed=None, where='yaml file'):
    """The inverse of :func:`chain_yaml_file_dict`, for the readers of a chain file: returns
    ``(d2, nt_unpadded, nt_postpadding, seed)``, where ``d2`` is a copy of the root dict ``d``
    without the root keys, ready for the root transform's ``from_yaml_dict()``. Most readers
    call :func:`chain_from_yaml_file_dict`, which calls this.

    An argument that is not None overrides the file's value. ``nt_unpadded`` is required, from
    the file or the argument; ``nt_postpadding`` defaults to 0, and ``seed`` to None (no seed).
    ``where`` (the file name, say) starts the messages. Raises ValueError if ``d`` is not a dict,
    a root key or the ``seed`` argument is not an integer (the seed in [0, 2**64)), or
    ``nt_unpadded`` is in neither place. The other values are checked when the transforms are
    built (:class:`GpuTransform`)."""

    if not isinstance(d, dict):
        raise ValueError(f'{where}: expected a yaml mapping at the root, got {type(d).__name__}')

    d = dict(d)
    found = {}
    for k in YAML_ROOT_KEYS:
        if k in d:
            v = d.pop(k)
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f'{where}: the root key {k!r} must be an integer, got {v!r}')
            found[k] = v

    if nt_unpadded is None:
        nt_unpadded = found.get('nt_unpadded')
        if nt_unpadded is None:
            raise ValueError(f"{where}: no 'nt_unpadded' at the root of the file, and none given (the"
                             f" nt_unpadded= argument, or --nt-unpadded): the block length the chain runs"
                             f" at must come from one of the two")
    if nt_postpadding is None:
        nt_postpadding = found.get('nt_postpadding', 0)
    if seed is not None:
        seed = _checked_seed(seed, f'{where}: the seed= argument')
    elif 'seed' in found:
        seed = _checked_seed(found['seed'], f"{where}: the root key 'seed'")

    return (d, int(nt_unpadded), int(nt_postpadding), seed)


def chain_from_yaml_file_dict(d, nbeams, nfreq, nfreq_rfi, *, nt_unpadded=None, nt_postpadding=None,
                              dt_sample=None, seed=None, classes=None, root_class=None, where='yaml file'):
    """Build the chain that a chain FILE describes, from the file's dict (``read_yaml()`` of
    the file, root keys included). Every reader of a chain file calls this (``read_yaml_file()``,
    ``pirate_frb cfrb joint_chain`` and ``time_pipeline``), so that the file's root keys and the
    reader's arguments meet in one place:

    - The root keys are taken off by :func:`yaml_root_geometry`: an argument that is not None
      (``nt_unpadded``, ``nt_postpadding``, ``seed``) overrides the file's value.
    - The chain is built at the geometry (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
      with ``classes`` and the reader context (``dt_sample``, and the seed): by
      ``root_class.from_yaml_dict()`` if ``root_class`` (a :class:`GpuContainerBase` subclass)
      is given, which refuses a file whose root is another class, else by
      :func:`transform_from_yaml_dict`.
    - The seed is refused if no transform of the chain draws random numbers (``chain.seed`` is
      None), whether it came from the file or the argument: it would be lost when the chain is
      written back. A chain with such a transform and no seed is refused by that transform's
      factory, as is a chain that needs ``dt_sample`` and is not given it.

    ``where`` (the file name, say) starts the messages. Raises ValueError on these refusals,
    and on whatever :func:`yaml_root_geometry` and the transforms' factories raise.
    """

    seed_from = "the seed= argument" if (seed is not None) else "the file's root key 'seed'"
    (d2, nt_unpadded, nt_postpadding, seed) = yaml_root_geometry(d, nt_unpadded, nt_postpadding, seed, where=where)
    geometry = (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)

    if root_class is not None:
        chain = root_class.from_yaml_dict(d2, *geometry, classes=classes, dt_sample=dt_sample, seed=seed)
    else:
        chain = transform_from_yaml_dict(d2, *geometry, classes, dt_sample=dt_sample, seed=seed)

    if (seed is not None) and (chain.seed is None):
        raise ValueError(f'{where}: got seed {seed} from {seed_from}, but no transform of the chain draws'
                         f' random numbers (the chain\'s seed is None), so the seed would be lost when the chain'
                         f' is written back. Remove it')
    return chain


# The pair of detrenders that joint_chain_file_dict() replaces, as (class_name, axis): the old
# chain's time detrender immediately followed by its frequency detrender, which is how both
# detrender positions of rfi_21_03_07.yml look.
JOINT_CHAIN_PAIR = (('GpuPolynomialDetrender', 'time'), ('GpuSplineDetrender', 'freq'))


def joint_chain_file_dict(d, nt_postpadding, nt_node, nfreq_intervals, mask_if_unconverged):
    """A chain file's dict with its detrenders replaced by :class:`GpuJointDetrender`: the
    conversion that ``pirate_frb cfrb joint_chain`` writes out (``configs/chimefrb/rfi_21_03_07b.yml``
    is made from ``rfi_21_03_07.yml`` this way).

    ``d`` is the dict of a chain FILE, root keys included (``read_yaml()`` of the file). The
    result is a new dict holding the same chain, except that

    - every ADJACENT pair of a ``GpuPolynomialDetrender`` with ``axis: time`` followed by a
      ``GpuSplineDetrender`` with ``axis: freq``, in any ``transforms`` list at any depth, is
      replaced by one ``GpuJointDetrender`` with the given ``nt_node``, ``nfreq_intervals`` and
      ``mask_if_unconverged``. The pair's own parameters are dropped: matching the joint
      detrender to them is the caller's business;
    - the root key ``nt_postpadding`` is set to the argument (GpuJointDetrender needs a
      postpadding of at least ``nt_node``).

    Raises ValueError, naming the element, if a polynomial or spline detrender is not part of such
    a pair (alone, with another axis, or in the other order), so that a chain is never half
    converted; and if the chain has no pair at all. ``d`` is not modified, and nothing is built
    here: the caller builds the result to validate it, which is where GpuJointDetrender's
    geometry rules are checked.
    """

    if not isinstance(d, dict):
        raise ValueError(f'joint_chain_file_dict: expected the dict of a chain file, got {type(d).__name__}')

    detrenders = [name for (name, _) in JOINT_CHAIN_PAIR]
    joint = {'class_name': 'GpuJointDetrender', 'nt_node': nt_node, 'nfreq_intervals': nfreq_intervals,
             'mask_if_unconverged': mask_if_unconverged}
    npairs = 0

    def class_and_axis(t):
        return (t.get('class_name'), t.get('axis')) if isinstance(t, dict) else (None, None)

    def refuse(where, t):
        (name, axis) = class_and_axis(t)
        raise ValueError(f'joint_chain_file_dict: {where} is a {name} with axis {axis!r} that is not part of an'
                         f' adjacent pair ({JOINT_CHAIN_PAIR[0][0]} with axis {JOINT_CHAIN_PAIR[0][1]!r}, then'
                         f' {JOINT_CHAIN_PAIR[1][0]} with axis {JOINT_CHAIN_PAIR[1][1]!r}): only such pairs are'
                         f' replaced, and converting the rest would leave the chain half converted')

    def convert(node, where):
        # A leaf (no 'transforms' list) is copied as it is; a container gets its list converted.
        nonlocal npairs
        if not (isinstance(node, dict) and isinstance(node.get('transforms'), list)):
            return copy.deepcopy(node)

        (ts, out, i) = (node['transforms'], [], 0)
        while i < len(ts):
            here = f'{where}transforms[{i}]'
            if class_and_axis(ts[i])[0] in detrenders:
                nxt = ts[i+1] if (i + 1 < len(ts)) else None
                if (class_and_axis(ts[i]), class_and_axis(nxt)) != JOINT_CHAIN_PAIR:
                    refuse(here, ts[i])
                out.append(dict(joint))
                npairs += 1
                i += 2
            else:
                out.append(convert(ts[i], f'{here}.'))
                i += 1

        return {k: (out if (k == 'transforms') else copy.deepcopy(v)) for (k, v) in node.items()}

    if class_and_axis(d)[0] in detrenders:
        refuse('the root', d)
    out = convert(d, '')
    if npairs == 0:
        raise ValueError(f'joint_chain_file_dict: the chain has no adjacent ({JOINT_CHAIN_PAIR[0][0]},'
                         f' {JOINT_CHAIN_PAIR[1][0]}) pair to replace')

    # The root keys in their usual order (chain_yaml_file_dict): class_name, nt_unpadded, nt_postpadding,
    # then the others (seed).
    root = {k: out[k] for k in ('class_name', 'nt_unpadded') if k in out}
    root['nt_postpadding'] = nt_postpadding
    root.update((k, v) for (k, v) in out.items() if k not in root)
    return root


def mask_filling_chain_file_dict(d, mask_fill_variance_floor, mask_if_unconverged):
    """A chain file's dict with its last two elements, a :class:`GpuJointDetrender` and a
    :class:`BonsaiMaskFiller`, replaced by one :class:`MaskFillingJointDetrender`: the conversion that
    ``pirate_frb cfrb mask_filling_chain`` writes out (``configs/chimefrb/rfi_21_03_07c.yml`` is made from
    ``rfi_21_03_07b.yml`` this way).

    ``d`` is the dict of a chain FILE, root keys included. The new element has the detrender's splines
    (``nt_node``, ``nfreq_intervals``), the filler's three timescales, and the two arguments. The
    detrender's own ``mask_if_unconverged`` is dropped. Everything else is copied, a GpuJointDetrender
    inside an RfiMaskPipeline included.

    Raises ValueError if the root is not a Pipeline that ends in these two elements, in this order, each
    with exactly its yaml keys. ``d`` is not modified, and nothing is built here: the caller builds
    the result to validate it."""
    from .cpp_transforms import BONSAI_MASK_FILLER_YAML_KEYS, JOINT_DETRENDER_YAML_KEYS

    def fail(msg):
        raise ValueError(f'mask_filling_chain_file_dict: {msg}')

    if not isinstance(d, dict):
        fail(f'expected the dict of a chain file, got {type(d).__name__}')
    ts = d.get('transforms')
    if (d.get('class_name') != 'Pipeline') or not isinstance(ts, list):
        fail(f"expected a chain file whose root is a Pipeline, got class_name {d.get('class_name')!r}")
    names = [(t.get('class_name') if isinstance(t, dict) else None) for t in ts[-2:]]
    if names != ['GpuJointDetrender', 'BonsaiMaskFiller']:
        fail(f'expected the last two elements of the chain to be a GpuJointDetrender and a BonsaiMaskFiller, got {names}')
    for (t, keys) in zip(ts[-2:], (JOINT_DETRENDER_YAML_KEYS, BONSAI_MASK_FILLER_YAML_KEYS)):
        if set(t) != {'class_name', *keys}:
            fail(f"expected the {t['class_name']} to have the keys {sorted(keys)}, got {sorted(set(t) - {'class_name'})}")

    (joint, filler) = ts[-2:]
    new = {'class_name': 'MaskFillingJointDetrender', 'nt_node': joint['nt_node'], 'nfreq_intervals': joint['nfreq_intervals'],
           **{k: filler[k] for k in BONSAI_MASK_FILLER_YAML_KEYS},
           'mask_fill_variance_floor': mask_fill_variance_floor, 'mask_if_unconverged': mask_if_unconverged}
    out = copy.deepcopy(d)
    out['transforms'][-2:] = [new]
    return out


def insert_transforms_file_dict(d, before, new):
    """A chain file's dict with the transforms ``new`` (a list of yaml dicts) inserted just before the element
    whose ``class_name`` is ``before``, in the same container: the conversion that ``pirate_frb cfrb
    insert_transforms`` writes out (``configs/chimefrb/rfi_21_03_07d.yml`` is made from
    ``rfi_21_03_07c.yml`` this way).

    ``d`` is the dict of a chain FILE, root keys included. The element can be at any depth, and there must be
    exactly one. Raises ValueError otherwise, and if an entry of ``new`` is not a dict with a
    ``class_name``. ``d`` and ``new`` are not modified, and nothing is built here: the caller builds the
    result to validate it."""

    def fail(msg):
        raise ValueError(f'insert_transforms_file_dict: {msg}')

    if not isinstance(d, dict):
        fail(f'expected the dict of a chain file, got {type(d).__name__}')
    if not new:
        fail('expected at least one transform to insert')
    for t in new:
        if not (isinstance(t, dict) and isinstance(t.get('class_name'), str)):
            fail(f"expected each transform to be a dict with a 'class_name', got {t!r}")

    out = copy.deepcopy(d)
    places = []       # (list of transforms, index)

    def visit(node):
        ts = node.get('transforms') if isinstance(node, dict) else None
        for (i, t) in enumerate(ts if isinstance(ts, list) else []):
            if isinstance(t, dict) and (t.get('class_name') == before):
                places.append((ts, i))
            visit(t)

    visit(out)
    if len(places) != 1:
        fail(f'expected exactly one {before} in the chain, found {len(places)}')

    (ts, i) = places[0]
    ts[i:i] = copy.deepcopy(new)
    return out


# Line width that _YamlDumper wraps a transform's parameters at. A soft target: pyyaml
# breaks at the last comma that fits, so a line can overshoot it a little (to 105 columns
# on the old search's production chain, whose longest transform would be 136 on one line).
YAML_WIDTH = 100

# Columns per level of nesting. Note pyyaml pads the '-' of a block sequence entry out to
# the full indent, so a nested transform in block style starts '-   class_name:'.
YAML_INDENT = 4


class _YamlDumper(yaml.SafeDumper):
    """yaml.SafeDumper, except that a list of scalars is written inline (``freq_range: [400.0,
    800.0]``, one ``[lo, hi]`` per mask range), and so is a mapping whose values are scalars or
    lists of scalars, which is how a transform's parameters end up on one line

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
    """``data`` (a plain dict, e.g. a ``to_yaml_dict()``) as yaml text, keys in their natural
    order and each transform's parameters inline (:class:`_YamlDumper`), preceded by
    ``header`` (a string of ``#`` comment lines, ending in a newline -- see
    :func:`pipeline_yaml_header`) if one is given.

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


def read_json(filename):
    """The dict in a json file, e.g. a legacy rf_pipelines config."""
    with open(filename) as f:
        return json.load(f)
