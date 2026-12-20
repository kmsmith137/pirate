"""ToyGrouper: the toy grouper, a PythonGrouper with no real peak-finding.

Note that a streamlined version of ToyGrouper._process_batch() is cut-and-pasted into the
sphinx docs (in notes/grouper_interface.md), so changes made here should be reflected there.
Deliberate exception: the mirror captures "essentials" only, so optional features (the delay,
the histogram) are NOT mirrored, and changes to them don't need to be
reflected in the sphinx docs.
"""

import time

import numpy as np

from .kernels import PythonGrouper


class ToyGrouper(PythonGrouper):
    """The toy grouper: a PythonGrouper with no real peak-finding, and no classification. It is
    the worked example in notes/grouper_interface.md.

    For each chunk and beam, it makes at most one event, at the beam's best candidate over all
    trees, DMs and times. A cell is a candidate if its S/N is finite and ``>= snr_threshold``
    (compared in float32), and its argmax token was written by a peak-finder (nonzero Dcore
    field): the bowtie grouper's rule. Its config is a GrouperConfig of type 'toy', whose only
    param is ``snr_threshold`` (e.g. configs/grouper/toy.yml). The best candidate has the largest S/N; ties go to the
    lowest tree, then to the first cell in (DM, time) order. Each beam's ``coarse_snr_max`` is
    its largest finite positive S/N in the chunk (0 if none), whatever the threshold.

    The toy decides each chunk as it arrives, so ``flush_nchunks`` is 0.

    Constructor::

        ToyGrouper(plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None,
                   grouper_config=None, *, delay=0.0, histogram=False)

    The positional arguments are PythonGrouper's (``xmd`` is required), and
    ``grouper_config=None`` means the plan's (``plan.config.grouper``). The keyword-only
    arguments are runtime options, not config params:

    - ``delay`` (float) -- seconds to sleep after each chunk's last batch: an artificial
      slowdown, for testing how the producer behaves when the grouper lags.
    - ``histogram`` (bool) -- if True, accumulate S/N histograms of the steady-state coarse_snr
      values (a GpuGrouperHistogram), which ``write_histogram()`` writes.

    Attributes (read-only): those of PythonGrouper, plus ``snr_threshold`` (from the config) and
    ``delay``. (Per-chunk printing is GpuGrouperBase's ``print_chunks``, as for any grouper.)
    """

    def __init__(self, plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None, grouper_config=None, *,
                 delay=0.0, histogram=False):

        # The last positional argument is flush_nchunks: 0, since the toy decides each chunk as it
        # arrives.
        super().__init__(plan, cuda_device_id, initial_chunk, xmd, sifter_client, 0, grouper_config=grouper_config)
        self.validate_config(self.grouper_config, plan)

        if not (delay >= 0):
            raise ValueError(f'ToyGrouper: delay must be >= 0, got {delay}')

        self.snr_threshold = float(self.grouper_config.snr_threshold)
        self.delay = float(delay)

        if histogram:
            from .utils import GpuGrouperHistogram
            self._histogram = GpuGrouperHistogram()
        else:
            self._histogram = None

    @classmethod
    def validate_config(cls, grouper_config, plan=None):
        """Check a GrouperConfig of type 'toy': its only param is ``snr_threshold``, finite and
        > 0. Raises ValueError. ``plan`` adds no checks."""

        gc = grouper_config
        if gc.type != 'toy':
            raise ValueError(f"ToyGrouper: expected a grouper config of type 'toy', got {gc.type!r}")
        if gc.params:
            raise ValueError(f"ToyGrouper: unexpected key(s) {', '.join(gc.params)} in the grouper config"
                             f" (a toy's keys are type and snr_threshold)")
        if not (np.isfinite(gc.snr_threshold) and (gc.snr_threshold > 0)):
            raise ValueError(f'ToyGrouper: snr_threshold must be finite and > 0, got {gc.snr_threshold}')

    def _process_batch(self, batch):
        # The hook: see the PythonGrouper docstring. Everything runs on the GPU, on the current
        # cupy stream, except the events' conversion in create_events().
        import cupy as cp

        bpb = self.beams_per_batch
        tau = cp.float32(self.snr_threshold)
        ib = cp.arange(bpb)

        # Per-beam accumulators, over trees: the best candidate's S/N (-inf if none yet), tree,
        # DM row, time column and argmax token; and coarse_snr_max.
        best_snr = cp.full(bpb, -cp.inf, dtype=cp.float32)
        best_tree = cp.zeros(bpb, dtype=cp.int64)
        best_idm = cp.zeros(bpb, dtype=cp.int64)
        best_itime = cp.zeros(bpb, dtype=cp.int64)
        best_token = cp.zeros(bpb, dtype=cp.uint32)
        coarse_snr_max = cp.zeros(bpb, dtype=cp.float32)

        for itree, (snr, token) in enumerate(zip(batch.coarse_snr, batch.argmax_token)):
            # 'snr' and 'token' have shape (beams_per_batch, ndm_out, nt_out).
            nt = snr.shape[2]
            s = snr.reshape(bpb, -1).astype(cp.float32)
            t = token.reshape(bpb, -1)
            finite = cp.isfinite(s)

            coarse_snr_max = cp.maximum(coarse_snr_max, cp.where(finite & (s > 0), s, 0).max(axis=1))

            # Each beam's best candidate in this tree (argmax: the first cell, if tied), and
            # whether it beats the earlier trees' (strictly, so the lowest tree wins ties).
            # A beam with no candidate gets -inf, which never wins.
            x = cp.where(finite & (s >= tau) & (((t >> 13) & 7) != 0), s, -cp.inf)
            i = x.argmax(axis=1)
            v = x[ib, i]
            upd = v > best_snr

            best_snr = cp.where(upd, v, best_snr)
            best_tree = cp.where(upd, itree, best_tree)
            best_idm = cp.where(upd, i // nt, best_idm)
            best_itime = cp.where(upd, i % nt, best_itime)
            best_token = cp.where(upd, t[ib, i], best_token)

            if self._histogram is not None:
                # Steady-state values only (see GpuGrouperHistogram.add_tree()).
                full_steady = batch.ichunk_zero_based >= self.full_steady_ichunk
                mask = None if full_steady else self.steady_state_mask(itree, batch.ichunk_zero_based)
                self._histogram.add_tree(snr, itree, full_steady, mask=mask)

        # One event per beam that has a candidate. create_events() decodes the argmax tokens,
        # and converts the indices to physical units (DM, arrival time, width, subband).
        b = cp.nonzero(best_snr > -cp.inf)[0]
        events = self.create_events(batch.ichunk_zero_based, best_tree[b], batch.ibeam + b, best_idm[b],
                                    best_itime[b], best_snr[b], best_token[b])

        # The delay comes after the chunk's last batch.
        if (self.delay > 0) and (batch.ibeam + self.beams_per_batch >= self.total_beams):
            time.sleep(self.delay)

        return events, coarse_snr_max

    def write_histogram(self, stem):
        """Write the histograms (see the 'histogram' constructor argument) to '<stem>.pkl', then
        analyze them and plot them to '<stem>.pdf'. The pickle is written first, so that it
        survives an error in the analysis. 'stem' must not contain a '.' (it is a filename stem,
        not a filename). Call once, at the end."""

        if self._histogram is None:
            raise RuntimeError('ToyGrouper.write_histogram(): the grouper was constructed with histogram=False')
        if '.' in stem:
            raise ValueError(f"ToyGrouper.write_histogram(): {stem!r} contains a '.' -- expected a filename stem,"
                             f" not a filename (the '.pkl' and '.pdf' suffixes are appended)")

        h = self._histogram.finalize()
        h.write(stem + '.pkl')
        h.analyze()
        h.plot(stem + '.pdf')
