"""make_grouper(): builds any grouper from its config (a GrouperConfig, the 'grouper:' block)."""

from .kernels import GpuBowtieGrouper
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
# PythonGrouper subclass), and add it here.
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
