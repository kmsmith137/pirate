"""Tests for pipeline_yaml_from_legacy_json(), and for the command 'pirate_frb cfrb json2yaml'.

Dispatched from ``python -m pirate_frb test --cfrb``.

Every iteration draws random legacy json chains, together with the yaml dict that each one should give (_random_chain()). On iteration 0 also:

  - the chain of the old search, from misc/chimefrb/configs/, gives configs/chimefrb/rfi_21_03_07_original.yml, apart from the comments;
  - the chains that must be refused, each identified by its message;
  - what json2yaml adds: it writes the only RfiMaskPipeline of the chain, and refuses a chain that can't run. This needs a GPU.
"""

import contextlib
import copy
import io
import json
import os
import tempfile
from unittest import mock

import yaml

from ..pipeline import Pipeline
from . import pipeline_yaml_from_legacy_json as pyflj        # the module
from .pipeline_yaml_from_legacy_json import pipeline_yaml_from_legacy_json
from ..tests.pipeline_testutils import default_rng as _default_rng, expect_raise
from ..vibe_coded.utils import source_configs_dir


def _choose(rng, x):
    return x[int(rng.integers(len(x)))]


def _random_leaf(rng, nt_unpadded, nt_postpadding):
    """Returns (legacy json element, yaml dict). The yaml dict is None if the element is skipped."""

    kind = int(rng.integers(7))
    (axis, sigma, two_pass) = (_choose(rng, ['freq', 'time']), float(rng.uniform(1, 10)), bool(rng.integers(2)))
    (Df, Dt) = (2 ** int(rng.integers(0, 4)), 2 ** int(rng.integers(0, 5)))
    number = lambda n: _choose(rng, [n, float(n)])       # old files have some integers as floating-point numbers
    old_axis = lambda a: 'AXIS_' + a.upper()

    if kind == 0:
        ranges = [[float(lo), float(lo + w)] for (lo, w) in zip(rng.uniform(400, 790, size=3), rng.uniform(0.1, 9, size=3))]
        ranges = ranges[:int(rng.integers(1, 4))]
        return ({'class_name': 'badchannel_mask', 'mask_ranges': ranges, 'mask_path': ''},
                {'class_name': 'GpuBadChannelMask', 'mask_ranges': ranges})
    elif kind == 1:
        nt_chunk = _choose(rng, [0, nt_unpadded])
        return ({'class_name': 'std_dev_clipper', 'Df': Df, 'Dt': Dt, 'sigma': sigma, 'two_pass': two_pass, 'axis': old_axis(axis), 'nt_chunk': nt_chunk},
                {'class_name': 'GpuStdDevClipper', 'axis': axis, 'sigma': sigma, 'Df': Df, 'Dt': Dt, 'two_pass': two_pass})
    elif kind == 2:
        axis = _choose(rng, ['freq', 'time', 'none'])
        (nt_chunk, niter, iter_sigma) = (_choose(rng, [0, nt_unpadded]), int(rng.integers(1, 10)), _choose(rng, [0, 3, 4.5]))
        return ({'class_name': 'intensity_clipper', 'niter': niter, 'Df': Df, 'Dt': Dt, 'iter_sigma': iter_sigma, 'sigma': sigma,
                 'two_pass': two_pass, 'axis': old_axis(axis), 'nt_chunk': nt_chunk},
                {'class_name': 'GpuIntensityClipper', 'axis': axis, 'sigma': sigma, 'niter': niter,
                 'iter_sigma': (float(iter_sigma) if iter_sigma else sigma), 'Df': Df, 'Dt': Dt, 'two_pass': two_pass})
    elif kind == 3:
        (nt_chunk, polydeg) = (_choose(rng, [0, 512]), int(rng.integers(0, 7)))
        return ({'class_name': 'polynomial_detrender', 'epsilon': 0.01, 'polydeg': number(polydeg), 'nt_chunk': nt_chunk, 'axis': 'AXIS_TIME'},
                {'class_name': 'GpuPolynomialDetrender', 'polydeg': polydeg, 'epsilon': 0.01,
                 'nt_window': (nt_chunk if nt_chunk else (nt_unpadded + nt_postpadding)), 'axis': 'time'})
    elif kind == 4:
        nbins = int(rng.integers(1, 8))
        return ({'class_name': 'spline_detrender', 'epsilon': 0.0003, 'nt_chunk': _choose(rng, [0, 1024]), 'nbins': nbins, 'axis': 'AXIS_FREQ'},
                {'class_name': 'GpuSplineDetrender', 'nbins': nbins, 'epsilon': 0.0003, 'axis': 'freq'})
    elif kind == 5:
        return ({'class_name': 'chime_slow_pulsar_writer', 'nt_chunk': 1024, 'name': 'slow'}, None)
    else:
        return ({'class_name': 'mask_counter', 'nt_chunk': 1024, 'where': 'somewhere'}, None)


def _random_chain(rng):
    """Returns (legacy json, dict of arguments of pipeline_yaml_from_legacy_json(), yaml dict that is expected).

    The yaml dict is None if the chain must be refused, because something comes after the last mask_counter in its wi_sub_pipeline. 'pirate_frb dev
    coverage --cfrb' reports how often this happens."""

    nfreq_coarse = 2 ** int(rng.integers(5, 11))
    Df = 2 ** int(rng.integers(1, 5))
    (nt_unpadded, nt_postpadding) = (1024 * int(rng.integers(1, 5)), 1024 * int(rng.integers(0, 2)))

    counters = []       # for every mask_counter, in the order of the chain: the list of yaml dicts that it is in, and how many are before it
    clippers = []       # the json elements

    def random_list(n):
        """A list of json elements, and the list of the yaml dicts. At least one element is not skipped."""
        (js, ys) = ([], [])
        while (len(js) < n) or not ys:
            (j, y) = _random_leaf(rng, nt_unpadded, nt_postpadding)
            js.append(j)
            if y is not None:
                ys.append(y)
            if j['class_name'] == 'mask_counter':
                counters.append((ys, len(ys)))
            if 'clipper' in j['class_name']:
                clippers.append(j)
        return (js, ys)

    def random_nesting(js):
        """A legacy 'pipeline' with these elements, some of which are in a 'pipeline' of their own."""
        if (len(js) >= 2) and (rng.uniform() < 0.5):
            (a, b) = sorted(int(x) for x in rng.integers(0, len(js) + 1, size=2))
            js = [*js[:a], {'class_name': 'pipeline', 'name': 'inner', 'elements': js[a:b]}, *js[b:]]
        return {'class_name': 'pipeline', 'name': 'p', 'elements': js}

    # A few leaves, then 0-2 sub-pipelines. Each has a mask_counter at its end, or after it, or neither. (There can be others, at random places.)
    (js, ys) = random_list(int(rng.integers(0, 3)))
    for _ in range(int(rng.integers(0, 3))):
        (sub_js, sub_ys) = random_list(int(rng.integers(1, 6)))
        where = _choose(rng, ['end', 'after', None])
        if where == 'end':
            sub_js.append({'class_name': 'mask_counter', 'nt_chunk': 1024, 'where': 'end'})
            counters.append((sub_ys, len(sub_ys)))
        sub = sub_js[0] if (len(sub_js) == 1) else random_nesting(sub_js)
        spelling_f = _choose(rng, [{'Df': Df, 'nfreq_out': 0}, {'Df': 0, 'nfreq_out': nfreq_coarse}, {'Df': Df, 'nfreq_out': nfreq_coarse}])
        spelling_t = _choose(rng, [{'Dt': 1, 'nds_out': 0}, {'Dt': 0, 'nds_out': 1}, {'Dt': 1, 'nds_out': 1}])
        js.append({'class_name': 'wi_sub_pipeline', 'sub_pipeline': sub, 'w_cutoff': 0, **spelling_f, **spelling_t})
        ys.append({'class_name': 'RfiMaskPipeline', 'transforms': sub_ys})
        if where == 'after':
            j = {'class_name': 'mask_counter', 'nt_chunk': 1024, 'where': 'after'}
            js.append(j)
            counters.append((ys, len(ys)))

    # The last mask_counter becomes the extractor. In a sub-pipeline, it must be at the end, and the extractor comes after the sub-pipeline.
    refused = False
    if counters:
        (l, i) = counters[-1]
        if l is not ys:
            refused = (i < len(l))
            (l, i) = (ys, 1 + next(k for (k, y) in enumerate(ys) if (y.get('transforms') is l)))
        l.insert(i, {'class_name': 'RfiMaskExtractor'})

    # The chunk length can be omitted if a clipper has it.
    args = {'nfreq': Df * nfreq_coarse, 'nfreq_coarse': nfreq_coarse, 'nt_unpadded': nt_unpadded}
    if any(j['nt_chunk'] for j in clippers) and rng.integers(2):
        del args['nt_unpadded']
    if nt_postpadding or rng.integers(2):
        args['nt_postpadding'] = nt_postpadding

    want = {'class_name': 'Pipeline', 'nt_unpadded': nt_unpadded, 'nt_postpadding': nt_postpadding, 'transforms': ys}
    return (random_nesting(js), args, None if refused else want)


def last_counter_in_sub_pipeline(j):
    """Whether the last mask_counter of a legacy json chain is in a wi_sub_pipeline. (For 'pirate_frb dev coverage'.)"""
    found = [False]
    def walk(e, in_sub):
        if e['class_name'] == 'mask_counter':
            found.append(in_sub)
        for x in e.get('elements', []):
            walk(x, in_sub)
        if 'sub_pipeline' in e:
            walk(e['sub_pipeline'], True)
    walk(j, False)
    return found[-1]


# -------------------------------------------------------------------------------------------------
#
# Iteration 0


def _std_dev_clipper(**kwds):
    return {'class_name': 'std_dev_clipper', 'Df': 1, 'Dt': 1, 'sigma': 3, 'two_pass': True, 'axis': 'AXIS_TIME', 'nt_chunk': 1024, **kwds}


def _polynomial_detrender(**kwds):
    return {'class_name': 'polynomial_detrender', 'epsilon': 0.01, 'polydeg': 4, 'nt_chunk': 1024, 'axis': 'AXIS_TIME', **kwds}


def _sub_pipeline(*elements, **kwds):
    return {'class_name': 'wi_sub_pipeline', 'sub_pipeline': _pipeline(*elements), 'Df': 0, 'Dt': 0, 'nfreq_out': 128, 'nds_out': 1, 'w_cutoff': 0,
            **kwds}


def _pipeline(*elements):
    return {'class_name': 'pipeline', 'name': 'p', 'elements': list(elements)}


def _check_refused():
    clipper = _std_dev_clipper()

    def refused(j, match, nt_unpadded=None):
        expect_raise(ValueError, pipeline_yaml_from_legacy_json, j, 512, 128, nt_unpadded, match=match)

    refused(_sub_pipeline(clipper, nds_out=2), 'downsamples in time')
    refused(_sub_pipeline(clipper, Dt=2, nds_out=0), 'downsamples in time')
    refused(_sub_pipeline(clipper, w_cutoff=1.5), 'w_cutoff=1.5')
    refused(_sub_pipeline(clipper, nfreq_out=256), 'resolution of the RFI mask')
    refused(_sub_pipeline(clipper, Df=2), 'resolution of the RFI mask')          # disagrees with nfreq_out
    refused(_sub_pipeline(clipper, nfreq_out=0), 'either nfreq_out or Df')
    refused(_sub_pipeline(clipper, nds_out=0), 'either nds_out or Dt')
    refused(_sub_pipeline(clipper, Df=-4), '>= 0')

    refused(_pipeline(clipper, _std_dev_clipper(nt_chunk=2048)), 'disagree')
    refused(_pipeline(_std_dev_clipper(nt_chunk=0)), 'must be given')
    refused(_pipeline(clipper), 'nt_unpadded=2048', nt_unpadded=2048)

    refused(_pipeline(clipper, {'class_name': 'mask_expander'}), 'mask_expander')
    refused(_pipeline(clipper, {'class_name': 'badchannel_mask', 'mask_ranges': [], 'mask_path': 'x.txt'}), 'mask_path')
    refused(_pipeline(clipper, _polynomial_detrender(polydeg=4.5)), 'polydeg')
    refused(_pipeline(_std_dev_clipper(axis='time')), 'AXIS_TIME')
    refused(_pipeline(clipper, {'class_name': 'spline_detrender'}), "missing key(s) ['axis'")
    refused(_pipeline(clipper, 'x'), 'expected a legacy json element')
    refused(_pipeline(clipper, _sub_pipeline({'class_name': 'plotter_transform'})), 'no element')
    refused(_pipeline(), 'no element', nt_unpadded=1024)

    # A wi_sub_pipeline with nothing but the mask_counter.
    d = pipeline_yaml_from_legacy_json(_pipeline(_sub_pipeline({'class_name': 'mask_counter'}), _polynomial_detrender()), 512, 128, 1024)
    assert [t['class_name'] for t in d['transforms']] == ['RfiMaskExtractor', 'GpuPolynomialDetrender'], d

    # A parameter that only the transform refuses.
    d = pipeline_yaml_from_legacy_json(_pipeline(_polynomial_detrender(axis='AXIS_FREQ')), 512, 128, 1024)
    expect_raise(ValueError, Pipeline.from_yaml_dict, d, match='transforms[0]: GpuPolynomialDetrender')


def _json2yaml(filename, *args):
    """Runs the command, through the parser of the command line. Returns what it writes to stdout."""
    from ..__main__ import get_parser
    args = get_parser().parse_args(['cfrb', 'json2yaml', filename, *args])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        args.func(args)
    return buf.getvalue()


def _check_json2yaml():
    def convert(*elements):
        with tempfile.TemporaryDirectory() as tmp:
            filename = os.path.join(tmp, 'chain.json')
            with open(filename, 'w') as f:
                json.dump(_pipeline(*elements), f)
            return _json2yaml(filename, '--nfreq', '512', '--nfreq-coarse', '128')

    (clipper, sub, detrender) = (_std_dev_clipper(), _sub_pipeline(_std_dev_clipper()), _polynomial_detrender())
    text = convert(_sub_pipeline(_std_dev_clipper(), {'class_name': 'mask_counter'}), detrender)         # the extractor is left out, like the detrender
    first_line = text.splitlines()[0]
    assert first_line.startswith('# Created with: pirate_frb cfrb json2yaml ') and (' --nt-unpadded 1024 ' in first_line), first_line
    assert yaml.safe_load(text) == pipeline_yaml_from_legacy_json(sub, 512, 128)['transforms'][0]

    for (elements, match) in [((sub, sub), 'exactly one RfiMaskPipeline'),
                              ((clipper, detrender), 'Put it inside an RfiMaskPipeline'),      # a clipper at full resolution
                              ((sub, _polynomial_detrender(nt_chunk=768)), 'nt_window')]:      # not a divisor of the chunk length
        expect_raise(SystemExit, convert, *elements, match=match)


def _check_production_chain():
    """The files are in the source tree, which a non-editable install does not have. Then this checks nothing."""

    yaml_file = os.path.join(source_configs_dir(), 'rfi_21_03_07_original.yml')
    json_file = os.path.join(source_configs_dir(), '..', '..', 'misc', 'chimefrb', 'configs',
                             '21-03-07-low-latency-uniform-badchannel-mask-noplot.json')
    if not (os.path.exists(yaml_file) and os.path.exists(json_file)):
        return

    without_comments = lambda text: [line for line in text.splitlines() if line and not line.startswith('#')]
    with open(yaml_file) as f:
        want = without_comments(f.read())
    assert without_comments(_json2yaml(json_file, '-w', '130')) == want, f'json2yaml does not give {yaml_file}'


# -------------------------------------------------------------------------------------------------


def test_pipeline_yaml_from_legacy_json(iteration=0, rng=None):
    """Randomized test of :func:`pipeline_yaml_from_legacy_json`, see the docstring of this file."""

    rng = _default_rng(rng)

    for _ in range(10):
        (j, args, want) = _random_chain(rng)
        saved = copy.deepcopy(j)
        with mock.patch.object(pyflj, '_message'):       # there would be a line on stderr for every skipped element
            if want is None:
                expect_raise(ValueError, pipeline_yaml_from_legacy_json, j, **args, match='come after the last mask_counter')
                continue
            d = pipeline_yaml_from_legacy_json(j, **args)
        assert d == want, f'\njson: {saved}\narguments: {args}\ngot: {d}\nexpected: {want}'
        assert j == saved, 'pipeline_yaml_from_legacy_json() has changed its argument'

        # The yaml form is exactly the one that the transforms write: the same keys, in the same order, and the same types.
        assert repr(Pipeline.from_yaml_dict(d).to_yaml_dict()) == repr(d), f'{d}'

    if iteration == 0:
        _check_refused()
        _check_json2yaml()
        _check_production_chain()
