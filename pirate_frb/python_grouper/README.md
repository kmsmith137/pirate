# Matteo Trudu's Python grouper (reference only)

This directory holds the GPU grouper that Matteo Trudu wrote in Python and CuPy, from
pull request kmsmith137/pirate#6. The grouper finds peaks in the dedisperser's S/N maps,
decodes their argmax tokens, groups the peaks into events, and writes the events to a
catalog (offline) or sends them to the sifter (online). Alongside it are a multi-pulse
simulator (`make_simulated_acq.py`) and a live demo (`Observation.py`,
`DedispersionServer.py`, `LivePipeline.py`). The module guide is
`misc/python_grouper/grouper_modules.md`.

The code is kept as a reference for a future grouper. Nothing imports it, it is not in
the Makefile's `PYFILES` (so not in wheels or sdists), and no test runs it.

It now runs in pirate as `TwoStageGrouper`: see `pirate_frb/two_stage_grouper/`.

It does not run against current pirate:

- **Token layout:** each argmax token now records the Dcore of the kernel that wrote it,
  in bits 13-15 (see `include/pirate/PeakFindingKernel.hpp`). This code expects an 8-bit
  profile field in bits 8-15, so `_token_validity()` in `BowtiePeakfinding.py` marks every
  token invalid, and the grouper finds nothing without raising an error. The code also
  reads Dcores from `FrbGrouper.dcores`, which no longer exists. (`FrbGrouper` itself is now
  called `FrbGrouperServer`.)
- **Grouper interface:** `OnlineGrouper.py` reads batches with `FrbGrouper.get_output()`,
  which no longer exists. A grouper process now runs a `PythonGrouper` subclass (see
  `pirate_frb/kernels/PythonGrouper.py`) through `FrbGrouperServer.run()`.
- **Decoder:** `GpuArgmaxDecoder.py` is a CuPy copy of `DedispersionPlan::decode_argmax()`
  and `decode_argmax2()` as they were at the time of the PR. The C++ has changed since
  (the DM slope, and the widths of the tapered profiles), and the copy has not.
- **Imports:** the files were moved here from `pirate_frb/`, one directory down, without
  edits. Their relative imports of pirate's own modules (`from .core import ...`,
  `from .utils import ...`, `from .rpc import ...`) no longer resolve.
- **Missing pieces:** the PR's edits to existing pirate files are not included, for
  example `AssembledFrame::randomize_many()`, which the simulator uses.

The files are byte-identical to the PR's final commit, at new paths. Five of them
(`OfflineCandidateGrouper.py`, `OfflineGrouperConfig.py`, `FrbOfflineGrouper.py`,
`SharedGrouper.py`, `Peakfinders.py`) only forward old module names to new ones. The
tests are in `pirate_frb/tests/python_grouper/`, and the examples in
`misc/python_grouper/`.
