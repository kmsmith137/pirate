"""Converts an RFI chain of the old CHIME search, in the json format of rf_pipelines, to a pipeline of ours.

This is the only file that knows the old format. The command 'pirate_frb cfrb json2yaml' uses it.
"""

from ..utils import atomic_print


# Elements with no counterpart that don't change the data: they are skipped, with a message. Any other unknown element is an error, since
# it may change the data (mask_expander, chime_16k_derippler, noise_filler, ...).
_SKIPPED_CLASSES = ('chime_slow_pulsar_writer', 'chime_file_writer', 'chime_assembled_chunk_file_writer', 'chime_packetizer',
                    'bonsai_dedisperser', 'plotter_transform')

_AXES = {'AXIS_FREQ': 'freq', 'AXIS_TIME': 'time', 'AXIS_NONE': 'none'}


def pipeline_yaml_from_legacy_json(j, nfreq, nfreq_coarse, nt_unpadded=None, nt_postpadding=0):
    """Converts a legacy rf_pipelines json chain to the yaml dict of a :class:`~pirate_frb.vibe_coded.Pipeline`.

    The dict is what :meth:`Pipeline.to_yaml_dict <pirate_frb.vibe_coded.Pipeline.to_yaml_dict>` returns, and
    :meth:`Pipeline.from_yaml_dict <pirate_frb.vibe_coded.Pipeline.from_yaml_dict>` accepts. This function only translates. It
    doesn't check that the parameters make sense, or that the pipeline can run: a :class:`~pirate_frb.vibe_coded.Pipeline` does, when it is
    constructed and initialized. For example, a clipper outside of a ``wi_sub_pipeline`` is only refused when the pipeline is initialized.

    - A ``pipeline`` inside another one makes no difference. Its elements become part of the list.
    - A ``wi_sub_pipeline`` becomes an :class:`~pirate_frb.vibe_coded.RfiMaskPipeline`. It must downsample from ``nfreq`` to
      ``nfreq_coarse`` channels, and not in
      time, and have ``w_cutoff = 0``, since an :class:`~pirate_frb.vibe_coded.RfiMaskPipeline` can't do anything else.
    - The LAST ``mask_counter`` becomes an :class:`~pirate_frb.vibe_coded.RfiMaskExtractor`, since the old real-time search saved the RFI
      mask there. The others are skipped. They were only used for monitoring. If the last one is inside a ``wi_sub_pipeline``, as in all
      files of the old search, then the extractor comes directly after the :class:`~pirate_frb.vibe_coded.RfiMaskPipeline`, since it must be an
      element of the toplevel pipeline. This doesn't change the extracted mask, since nothing may come after the ``mask_counter`` in the
      ``wi_sub_pipeline``, except elements that are skipped. Otherwise the chain is refused.
    - Elements that don't change the data, such as ``chime_slow_pulsar_writer``, are skipped. Other unknown ones are refused.

    A message on stderr says what is skipped.

    Parameters
    ----------
    j : dict
        The contents of the json file. Not modified.
    nfreq, nfreq_coarse : int
        The number of channels of the data, and of the RFI mask.
    nt_unpadded : int or None, optional
        The chunk length. The old clippers have one (``nt_chunk``, where 0 means "any"), and ours always work on the whole chunk (and
        its postpadding). So all clippers must have the same one, which is the default, and the only value that is allowed. If all
        have 0, then ``nt_unpadded`` is required.
    nt_postpadding : int, optional
        The old search had no postpadding.

    Returns
    -------
    dict

    Raises
    ------
    ValueError
        If the chain can't be converted.
    """

    leaves = list(_leaves(j))
    nt_unpadded = _get_nt_unpadded(leaves, nt_unpadded)

    # The position of the last mask_counter, if there is one, and the clippers after it.
    counters = [i for (i, e) in enumerate(leaves) if e['class_name'] == 'mask_counter']
    last_counter = leaves[counters[-1]] if counters else None
    clippers_after = [e['class_name'] for e in leaves[counters[-1]:] if ('clipper' in e['class_name'])] if counters else []
    if clippers_after:
        _message(f'{len(clippers_after)} clipper(s) come after the last mask_counter ({clippers_after}). The old real-time search refused such'
                 f' a chain. Here, the extracted RFI mask is the one before these clippers')

    def convert_list(e):
        """The yaml dicts of the elements that 'e' stands for."""
        out = [y for x in _elements(e) for y in convert(x)]
        if not out:
            raise ValueError(f"no element of this {e['class_name']!r} has a counterpart in pirate")
        return out

    def convert(e):
        """The yaml dicts that one element becomes: none if it is skipped, and up to two for a wi_sub_pipeline."""
        if e['class_name'] == 'wi_sub_pipeline':
            _check_sub_pipeline(e, nfreq, nfreq_coarse)
            transforms = convert_list(e['sub_pipeline'])
            names = [x['class_name'] for x in transforms]
            extractor = []
            if 'RfiMaskExtractor' in names:
                after = names[names.index('RfiMaskExtractor')+1:]
                if after:
                    raise ValueError(f'this wi_sub_pipeline cannot be converted: these elements come after the last mask_counter of the chain, and can change'
                                     f' the mask: {after}. In pirate, the RFI mask is taken after the whole RfiMaskPipeline')
                extractor = [transforms.pop()]
            # (If there is nothing but the mask_counter, then no RfiMaskPipeline is needed.)
            return ([{'class_name': 'RfiMaskPipeline', 'transforms': transforms}] if transforms else []) + extractor

        d = convert_leaf(e)
        return [] if (d is None) else [d]

    def convert_leaf(e):
        """The yaml dict of an element that doesn't contain others, or None if it is skipped. The types are those of to_yaml_dict()."""
        name = e['class_name']

        if name in _SKIPPED_CLASSES:
            _message(f"skipping a '{name}', which has no counterpart, and doesn't change the data")
            return None

        if name == 'mask_counter':
            if e is last_counter:
                return {'class_name': 'RfiMaskExtractor'}
            _message(f"skipping a 'mask_counter' (where={e.get('where')!r}), which was only used for monitoring. (Only the last one becomes"
                     f" an RfiMaskExtractor)")
            return None

        if name == 'badchannel_mask':
            _check_keys(e, ['mask_ranges', 'mask_path'])
            if e['mask_path']:
                raise ValueError(f"badchannel_mask: mask_path={e['mask_path']!r} (a file with more ranges) is not supported")
            return {'class_name': 'GpuBadChannelMask', 'mask_ranges': [[float(lo), float(hi)] for (lo, hi) in e['mask_ranges']]}

        if name == 'intensity_clipper':
            _check_keys(e, ['axis', 'sigma', 'niter', 'iter_sigma', 'Df', 'Dt', 'two_pass', 'nt_chunk'])
            return {'class_name': 'GpuIntensityClipper', 'axis': _axis(e), 'sigma': float(e['sigma']), 'niter': _int(e, 'niter'),
                    'iter_sigma': float(e['iter_sigma'] or e['sigma']),       # in the old code, 0 means 'sigma'
                    'Df': _int(e, 'Df'), 'Dt': _int(e, 'Dt'), 'two_pass': bool(e['two_pass'])}

        if name == 'std_dev_clipper':
            _check_keys(e, ['axis', 'sigma', 'Df', 'Dt', 'two_pass', 'nt_chunk'])
            return {'class_name': 'GpuStdDevClipper', 'axis': _axis(e), 'sigma': float(e['sigma']),
                    'Df': _int(e, 'Df'), 'Dt': _int(e, 'Dt'), 'two_pass': bool(e['two_pass'])}

        if name == 'polynomial_detrender':
            _check_keys(e, ['axis', 'polydeg', 'epsilon', 'nt_chunk'])
            return {'class_name': 'GpuPolynomialDetrender', 'polydeg': _int(e, 'polydeg'), 'epsilon': float(e['epsilon']),
                    'nt_window': _int(e, 'nt_chunk') or (nt_unpadded + nt_postpadding),     # 0 means all samples that the detrender sees
                    'axis': _axis(e)}

        if name == 'spline_detrender':
            # The old nt_chunk has no effect on the result, since the fit is per time sample.
            _check_keys(e, ['axis', 'nbins', 'epsilon', 'nt_chunk'])
            return {'class_name': 'GpuSplineDetrender', 'nbins': _int(e, 'nbins'), 'epsilon': float(e['epsilon']), 'axis': _axis(e)}

        raise ValueError(f'{name!r} has no counterpart in pirate, and may change the data')

    return {'class_name': 'Pipeline', 'nt_unpadded': nt_unpadded, 'nt_postpadding': nt_postpadding, 'transforms': convert_list(j)}


# -------------------------------------------------------------------------------------------------
#
# Helpers


def _message(s):
    # To stderr, since json2yaml writes yaml to stdout.
    atomic_print(f'pipeline_yaml_from_legacy_json: {s}', fd=2)


def _elements(e):
    """Generates the elements that 'e' stands for: 'e' itself, or if it is a 'pipeline', its elements (at any depth)."""
    if not isinstance(e, dict) or not isinstance(e.get('class_name'), str):
        raise ValueError(f"expected a legacy json element, which is a dict with a 'class_name', got {e!r}")
    if e['class_name'] == 'pipeline':
        _check_keys(e, ['elements'])
        for x in e['elements']:
            yield from _elements(x)
    else:
        yield e


def _leaves(e):
    """Generates all elements that don't contain others, in the order in which they run."""
    for x in _elements(e):
        if x['class_name'] == 'wi_sub_pipeline':
            _check_keys(x, ['sub_pipeline'])
            yield from _leaves(x['sub_pipeline'])
        else:
            yield x


def _get_nt_unpadded(leaves, nt_unpadded):
    """The chunk length, see the docstring of pipeline_yaml_from_legacy_json()."""
    clippers = [e for e in leaves if e['class_name'] in ('intensity_clipper', 'std_dev_clipper')]
    values = sorted({_int(e, 'nt_chunk') for e in clippers if ('nt_chunk' in e)} - {0})

    if len(values) > 1:
        raise ValueError(f'the clippers disagree on nt_chunk ({values}). In pirate, every clipper works on the whole chunk, so they must all have the'
                         f' same nt_chunk (or 0)')
    if (not values) and (nt_unpadded is None):
        raise ValueError('no clipper has a nonzero nt_chunk, so the chunk length must be given (nt_unpadded=..., or --nt-unpadded)')
    if values and (nt_unpadded not in (None, values[0])):
        raise ValueError(f'the clippers have nt_chunk={values[0]}, but nt_unpadded={nt_unpadded} was given. In pirate, every clipper works on'
                         f' the whole chunk, so the two must agree')
    return values[0] if values else nt_unpadded


def _check_sub_pipeline(e, nfreq, nfreq_coarse):
    """Raises an exception unless a 'wi_sub_pipeline' does what an RfiMaskPipeline does.

    The downsampling factors are Df and Dt, or are given by nfreq_out (channels) and nds_out (time resolution), or both. 0 means "not given"."""

    _check_keys(e, ['sub_pipeline', 'w_cutoff', 'nfreq_out', 'nds_out', 'Df', 'Dt'])
    (Df, Dt, nfreq_out, nds_out) = (_int(e, k) for k in ('Df', 'Dt', 'nfreq_out', 'nds_out'))

    if (Df == 0) and (nfreq_out == 0):
        raise ValueError('wi_sub_pipeline: either nfreq_out or Df must be given')
    if (Dt == 0) and (nds_out == 0):
        raise ValueError('wi_sub_pipeline: either nds_out or Dt must be given')

    if (Df and (Df * nfreq_coarse != nfreq)) or (nfreq_out and (nfreq_out != nfreq_coarse)):
        raise ValueError(f'this wi_sub_pipeline cannot be converted: it has (Df, nfreq_out) = ({Df}, {nfreq_out}), where 0 means "not given". An'
                         f' RfiMaskPipeline runs its transforms at the resolution of the RFI mask, which would be Df={nfreq}/{nfreq_coarse},'
                         f' nfreq_out={nfreq_coarse}')

    # The data are not downsampled in time before the wi_sub_pipeline, so nds_out is the same as Dt.
    if (Dt not in (0, 1)) or (nds_out not in (0, 1)):
        raise ValueError(f'this wi_sub_pipeline cannot be converted: it downsamples in time, by (Dt, nds_out) = ({Dt}, {nds_out}). An'
                         f' RfiMaskPipeline runs its transforms at full time resolution')

    if float(e['w_cutoff']) != 0.0:
        raise ValueError(f"this wi_sub_pipeline cannot be converted: it has w_cutoff={e['w_cutoff']}. An RfiMaskPipeline has no cutoff, which"
                         f" is the same as w_cutoff=0 (a sample of the RFI mask is either good or masked)")


def _check_keys(e, required):
    """Raises an exception if a key is missing. More keys are fine, since some old files have them."""
    missing = [k for k in required if k not in e]
    if missing:
        raise ValueError(f"legacy json element {e['class_name']!r}: missing key(s) {missing}")


def _int(e, key):
    """An integer parameter, which is never negative. Some old files write it as a floating-point number, e.g. 4.0."""
    x = e[key]
    if isinstance(x, bool) or not isinstance(x, (int, float)) or (int(x) != x) or (x < 0):
        raise ValueError(f"legacy json element {e['class_name']!r}: {key} must be an integer >= 0, got {x!r}")
    return int(x)


def _axis(e):
    if e['axis'] not in _AXES:
        raise ValueError(f"legacy json element {e['class_name']!r}: axis must be one of {sorted(_AXES)}, got {e['axis']!r}")
    return _AXES[e['axis']]
