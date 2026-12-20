"""make_grouper(): builds any grouper from its config (a GrouperConfig, the 'grouper:' block).
register_grouper_class(): adds a python grouper class at runtime."""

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
# options rather than config params (e.g. the toy's print_chunks). Each class also has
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
    """The class of a grouper type (see GROUPER_CLASSES). Raises ValueError, listing the known
    types, if the type is unknown (or empty: no grouper)."""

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
        ``print_chunks``, ``delay`` and ``histogram``). A class that doesn't take an option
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
