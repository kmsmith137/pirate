"""Building any grouper from its config (a GrouperConfig, the 'grouper:' block).

- make_grouper() builds the grouper.
- register_grouper_class() adds a python grouper class at runtime.
- select_grouper() and grouper_description() are the commands' rule for which grouper runs."""

import re

from .kernels import GpuBowtieGrouper, PythonGrouper
from .ToyGrouper import ToyGrouper
from .two_stage_grouper import TwoStageGrouper


# Every grouper type, and its class. Each class takes the same constructor arguments,
#
#   (plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None, grouper_config=None,
#    **options)
#
# where grouper_config=None means the plan's (plan.config.grouper), and 'options' are runtime
# options rather than config params (e.g. the toy's delay). Each class also has
# validate_config(grouper_config, plan=None), which checks a block of its type (a static method
# in C++, a classmethod in python). To add a python grouper, write such a class (a
# PythonGrouper subclass), and add it here; or, for a class outside pirate_frb, register it at
# runtime with register_grouper_class(). Lookups read this dict when they are called, so a
# registration takes effect at once.
GROUPER_CLASSES = {
    'bowtie': GpuBowtieGrouper,
    'toy': ToyGrouper,
    'two_stage': TwoStageGrouper,
}


def grouper_class(grouper_type):
    """The class of a grouper type (see GROUPER_CLASSES).

    Raises ValueError, listing the known types, if the type is unknown (or empty: no grouper)."""

    cls = GROUPER_CLASSES.get(grouper_type)
    if cls is None:
        what = f'unknown grouper type {grouper_type!r}' if grouper_type else 'no grouper (empty type)'
        raise ValueError(f"{what}; the known types are {', '.join(sorted(GROUPER_CLASSES))}")
    return cls


def register_grouper_class(grouper_type, cls):
    """Register a python grouper class under a grouper type, for this process.

    Afterwards a ``grouper:`` block of type ``grouper_type`` selects ``cls``:
    ``make_grouper()`` builds it, and ``GrouperConfig.validate()`` checks the block with its
    ``validate_config()``, as for pirate's own groupers. This is for a grouper that lives outside
    pirate_frb, e.g. in a script; pirate's own groupers are listed in ``GROUPER_CLASSES``
    (pirate_frb/make_grouper.py) instead.

    The registration lasts for the calling process only. The CLI commands (e.g. ``pirate_frb
    run grouper`` or ``run offline_grouper``) start their own processes, and don't see it.

    Parameters
    ----------
    grouper_type : str
        The block's ``type``: an identifier (letters, digits and underscores, not starting with
        a digit).
    cls : type
        A PythonGrouper subclass that follows every grouper class's conventions (see the
        PythonGrouper docstring): the common constructor arguments, and a classmethod
        ``validate_config(grouper_config, plan=None)``.

    Registering the same class again under the same type does nothing. Raises ValueError if
    ``grouper_type`` is not an identifier or already names another class (including pirate's
    own types, e.g. 'bowtie'), and TypeError if ``cls`` is not a PythonGrouper subclass with a
    ``validate_config()``.
    """

    if not (isinstance(grouper_type, str) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', grouper_type)):
        raise ValueError(f'register_grouper_class(): the grouper type must be an identifier, got {grouper_type!r}')
    if not (isinstance(cls, type) and issubclass(cls, PythonGrouper)):
        raise TypeError(f'register_grouper_class({grouper_type!r}): expected a PythonGrouper subclass, got {cls!r}')
    if not callable(getattr(cls, 'validate_config', None)):
        raise TypeError(f'register_grouper_class({grouper_type!r}): {cls.__name__} has no validate_config()'
                        f' classmethod')

    old = GROUPER_CLASSES.get(grouper_type)
    if old is cls:
        return
    if old is not None:
        raise ValueError(f'register_grouper_class(): grouper type {grouper_type!r} already names {old.__name__}')

    GROUPER_CLASSES[grouper_type] = cls


def make_grouper(grouper_config, plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None, **options):
    """Build the grouper that a GrouperConfig names.

    Checks the config against the plan (``GrouperConfig.validate(plan)``), then calls the
    grouper class's constructor (see ``GROUPER_CLASSES``) with the same arguments. A python
    grouper runs on the current CUDA device, which must be ``cuda_device_id``.

    Parameters
    ----------
    grouper_config : GrouperConfig
        The grouper's type and params, e.g. ``plan.config.grouper``, or
        ``GrouperConfig.from_yaml_file('configs/grouper/toy.yml')``.
    plan, cuda_device_id, initial_chunk, xmd, sifter_client
        As in the GpuGrouperBase subclasses (e.g. ``GpuBowtieGrouper``).
    options
        Runtime options of the grouper class, which are not config params (e.g. ToyGrouper's
        ``delay`` and ``histogram``). A class that doesn't take an option
        raises.

    Returns
    -------
    GpuGrouperBase
        The grouper, not yet allocated (call ``allocate()``).
    """

    cls = grouper_class(grouper_config.type)
    grouper_config.validate(plan)

    if options and (cls is GpuBowtieGrouper):
        raise ValueError(f"make_grouper(): the bowtie grouper takes no options, got {', '.join(sorted(options))}")

    return cls(plan, cuda_device_id, initial_chunk, xmd, sifter_client, grouper_config, **options)


def select_grouper(default_gc, default_source, grouper_config=None, snr_threshold=None, *, who, hint=None):
    """The grouper that a command runs, given its options and the default grouper.

    This is the rule that 'run grouper', 'run offline_grouper' and 'run offline_dedisperser'
    share.

    The grouper is ``grouper_config`` (e.g. from the file given with -c) if not None, else
    ``default_gc`` (the 'grouper:' block of the dedispersion config of the data, or of the
    producer). If ``snr_threshold`` is not None, it replaces the grouper's threshold. The result
    is checked without a plan (``GrouperConfig.validate()``).

    Parameters
    ----------
    default_gc : GrouperConfig
        The default grouper; empty if there is none.
    default_source : str
        Where the default comes from, for the error message (e.g. "the snrmap files' config").
    grouper_config : GrouperConfig or None
        The grouper that replaces the default, if not None.
    snr_threshold : float or None
        If not None, replaces the grouper's threshold.
    who : str
        The command, which the error message names.
    hint : str or None
        Appended to the error message, e.g. 'or run without one with -G'.

    Returns
    -------
    GrouperConfig
        A new GrouperConfig. Raises ValueError if there is no grouper (no ``grouper_config``,
        and an empty ``default_gc``), or if the grouper fails its checks.
    """

    gc = default_gc if (grouper_config is None) else grouper_config
    if gc.empty():
        more = f', {hint}' if hint else ''
        raise ValueError(f"{who}: {default_source} has no grouper ('grouper:' block). Name one with -c YAML: any"
                         f" yaml file with a 'grouper:' block, e.g. configs/grouper/bowtie.yml{more}")

    gc = gc.clone()
    if snr_threshold is not None:
        gc.snr_threshold = float(snr_threshold)
    gc.validate()
    return gc


def grouper_description(gc, source, threshold_flagged):
    """Describes a grouper, for a command's header line.

    Gives its type and every param, and where each came from ('source', e.g. 'the files'; the
    threshold came from --snr-threshold instead if 'threshold_flagged')."""

    items = [f'snr_threshold {gc.snr_threshold}' + (' (from --snr-threshold)' if threshold_flagged else '')]
    items += [f'{k} {v}' for (k, v) in gc.params.items()]
    where = f'from {source}, except snr_threshold' if threshold_flagged else f'from {source}'
    return f"type {gc.type}, {', '.join(items)} ({where})"
