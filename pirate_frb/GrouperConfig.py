"""GrouperConfig method injections (+ re-export of the pybind11 class)."""

import numpy as np

import ksgpu
from .pirate_pybind11 import GrouperConfig


@ksgpu.inject_methods(GrouperConfig)
class GrouperConfigInjections:
    """A grouper's type and params: the ``grouper:`` block of a yaml file.

    (C++: include/pirate/GrouperConfig.hpp.) For example::

        grouper:
            type: bowtie
            snr_threshold: 9.0
            dm_reach: 16
            waist_bins: 2
            max_events_per_beam: 10

    The block can live in a dedispersion config (``DedispersionConfig.grouper``), or alone in a
    "grouper-only" file: any yaml file with a top-level ``grouper:`` key will do, and the rest of
    the file is ignored (``GrouperConfig.from_yaml_file()``).

    Every grouper has a ``type`` and an ``snr_threshold`` (finite and > 0). The other keys are
    the grouper's own params, which each grouper class checks (e.g.
    ``GpuBowtieGrouper.validate_config()``).

    Constructor::

        GrouperConfig(type='', snr_threshold=0.0, params=None)

    An empty ``type`` means no grouper.

    Attributes (read-write):

    - ``type`` (str) -- the grouper's type, e.g. 'bowtie'.
    - ``snr_threshold`` (float) -- every grouper's S/N threshold.
    - ``params`` (dict) -- the other keys, as python scalars (bool, int, float or str). Reading
      it returns a new dict, so assign the whole dict to change it.

    The params are kept in C++ as yaml text, so that the params of a python grouper round-trip
    unchanged through C++ (snrmap files, the grouper handshake). Footgun: C++ and python can
    parse the same text differently. yaml-cpp drops quoting (a quoted '16' in a file reads as
    the integer 16), and PyYAML reads an exponent without a dot (e.g. ``1e3``) as a string.
    Each grouper's checks reject a param of the wrong type, so a mismatch is an error, not a
    silent change.
    """

    _cpp_init = GrouperConfig.__init__

    def __init__(self, type='', snr_threshold=0.0, params=None):
        self._cpp_init()
        self.type = type
        self.snr_threshold = snr_threshold
        self.params = params if (params is not None) else {}

    @property
    def params(self):
        import yaml
        return {k: yaml.safe_load(v) for (k, v) in self._params}

    @params.setter
    def params(self, d):
        self._params = [(str(k), _param_text(k, v)) for (k, v) in dict(d).items()]

    def validate(self, plan=None):
        """Check the block. Raises on any failure.

        The generic checks (``type`` is an identifier, ``snr_threshold`` is finite and > 0,
        the keys are distinct), then the grouper class's own checks: its
        ``validate_config(self, plan)``, for any type in ``make_grouper.GROUPER_CLASSES``. An
        unknown type raises, listing the known ones. If ``plan`` is None, only the checks that
        need no plan. An empty config (no grouper) passes.

        (C++ callers, e.g. ``DedispersionConfig.validate()``, reach only the C++ groupers'
        checks. Python drivers call this method before any GPU work, so that python groupers'
        configs are checked too.)
        """
        # The generic checks, and the C++ groupers' validate_config().
        self._cpp_validate(plan)

        if self.empty() or self.is_cpp_type():
            return

        from .make_grouper import grouper_class
        grouper_class(self.type).validate_config(self, plan)

    def __repr__(self):
        return f'GrouperConfig({self.type!r}, {self.snr_threshold!r}, {self.params!r})'


def _param_text(key, value):
    # A python scalar, as the yaml text that C++ keeps (see the class docstring).
    import yaml

    if isinstance(value, np.generic):
        value = value.item()
    if not isinstance(value, (bool, int, float, str)):
        raise TypeError(f'GrouperConfig: param {key!r} must be a bool, int, float or str, got {type(value).__name__}')
    if isinstance(value, str) and ('\n' in value):
        raise ValueError(f'GrouperConfig: param {key!r} must be a one-line string, got {value!r}')

    # A scalar dumps as 'TEXT\n' or 'TEXT\n...\n'. PyYAML quotes a string that would read back
    # as another type (e.g. '16').
    return yaml.safe_dump(value, width=float('inf')).split('\n')[0]
