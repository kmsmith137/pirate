"""TreeGeometry: what one tree of a run searches, and how its coarse triggers are laid out.

Both are in the terms that the two run readers (ChimeRunReader, BonsaiRunReader) share."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TreeGeometry:
    """One tree of a run, described the same way for pirate's runs and the old pipeline's.

    The ``tree_geometry(itree)`` of the two run readers (:class:`ChimeRunReader` for pirate's runs,
    :class:`BonsaiRunReader` for the old pipeline's) returns it. Everything that compares runs of
    either code works from this and the readers' common accessors, never from a code's own
    parameters.

    The coarse triggers of a tree form an array ``(nchunks, ndm, nt_per_chunk)``:

    - Coarse DM cell ``idm`` covers the DMs from ``dm_min + idm * dm_cell`` to
      ``dm_min + (idm + 1) * dm_cell``. The code reports a trigger at the cell's centre.
    - Coarse time cell ``it`` of chunk ``c`` has the global index ``T = c * nt_per_chunk + it``.
      The code reports it as a pulse arriving at the BOTTOM of the band ``(T - lag + 1/2) *
      nt_cell`` samples after the run's first sample.

    A tree searches ``S x P`` trials: S "spectral trials" (the weights' second-last axis), which
    are pirate's frequency subbands and bonsai's spectral-index trials, times P profiles (the
    weights' last axis), each with an effective width.

    Attributes (read-only):

    - ``dm_min``, ``dm_max`` (float) -- the DM range of the coarse cells.
    - ``ndm`` (int) -- the number of coarse DM cells; ``dm_cell`` (a property) is their width.
    - ``nt_cell`` (int) -- samples per coarse time cell.
    - ``nt_per_chunk`` (int) -- coarse time cells per chunk.
    - ``lag`` (float) -- the reporting lag in coarse time cells: 0 for pirate, bonsai's
      ``trigger_lag_dt`` for bonsai. A whole number in every bonsai config we know of
      (``run_helpers.Grid`` refuses a run where it is not).
    - ``widths`` (tuple of float) -- the effective width of each profile, in samples.
    - ``bands`` (tuple of (float, float)) -- each spectral trial's band, ``(freq_lo,
      freq_hi)`` in MHz. Bonsai's spectral-index trials all have the full band.
    - ``spectral_index`` (tuple) -- for each spectral trial, bonsai's spectral-index trial
      number, or None for pirate, which has no spectral-index trials.
    """

    dm_min: float
    dm_max: float
    ndm: int
    nt_cell: int
    nt_per_chunk: int
    lag: float
    widths: tuple
    bands: tuple
    spectral_index: tuple

    @property
    def dm_cell(self):
        return (self.dm_max - self.dm_min) / self.ndm

    @property
    def nprofiles(self):
        return len(self.widths)

    @property
    def nspectral(self):
        return len(self.bands)
