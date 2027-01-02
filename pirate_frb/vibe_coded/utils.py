"""Helpers for the transforms and programs of pirate_frb.vibe_coded and pirate_frb.chimefrb: numbers that describe CHIME's data, and
the dedispersion plans and configs of a chain.

What every transform needs is in pirate_frb/pipeline/utils.py.
"""

import os

import numpy as np


# The CHIME band, in MHz.
CHIME_FREQ_RANGE = (400.0, 800.0)

# CHIME's sample length: 384 FPGA counts of 2.56 us (bonsai's dt_sample). In milliseconds, as in a DedispersionConfig, and in seconds, as
# in PipelineTransform.dt_sample.
CHIME_TIME_SAMPLE_MS = 0.98304
CHIME_DT_SAMPLE = 1.0e-3 * CHIME_TIME_SAMPLE_MS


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
