# Tests for Matteo Trudu's Python grouper (reference only)

The tests and test data that Matteo Trudu wrote for the grouper in
`pirate_frb/python_grouper/` (see the README there), from pull request
kmsmith137/pirate#6. They are kept as a reference for a future grouper, as a record of
the cases the PR checked: streaming across chunks, timeouts, DM boundaries between
primary trees, and one saved injection (`data/clustering_trial_000317.json`).

They are not run: `pirate_frb/tests/__init__.py` does not import them, so
`python -m pirate_frb test` never reaches them. They would fail if run:

- the code they test does not run against current pirate (see the README in
  `pirate_frb/python_grouper/`);
- their imports (`from ..Clustering import ...`) assume that the code is in `pirate_frb/`
  and the tests are in `pirate_frb/tests/`;
- `test_gpu_argmax_decoder.py` passes a Dcore to `DedispersionPlan.decode_argmax()`,
  which no longer takes one, because each token now records its own Dcore.

`data/` holds copies of configs as they were at the time of the PR (`toy.yml`,
`chord_sb2_et.yml`, `xengine_metadata.yml` with `seq_per_frb_time_sample: 195`, and the
8-beam recipe `chord_8beams.yml`), plus the decoded peaks from one injected FRB.

The files are byte-identical to the PR's final commit, at new paths.
