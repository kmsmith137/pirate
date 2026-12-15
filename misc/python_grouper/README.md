# Examples and docs for Matteo Trudu's Python grouper (reference only)

The examples, module guide and configuration template that Matteo Trudu wrote for the
grouper in `pirate_frb/python_grouper/` (see the README there), from pull request
kmsmith137/pirate#6. They are kept as a reference, to show how the code was run. They
are byte-identical to the PR's final commit, at new paths:

    examples/             was examples/, at the top of the repo
    grouper_modules.md    was notes/grouper_modules.md
    grouper_example.yml   was configs/grouper/example.yml

They do not work against current pirate:

- the code does not run (see the README in `pirate_frb/python_grouper/`);
- the commands they use (`pirate_frb live ...`, `pirate_frb run offline_grouper`, and
  the `--save` flag of `pirate_frb run offline_dedisperser`) came from the PR's edits to
  existing pirate files, which are not included;
- their relative paths, such as `../../configs/xengine_metadata.yml`, no longer point
  to the right place, and some point to files that were left out.

Left out, but still visible in PR #6 on GitHub: the PR's edits to existing pirate files,
its notebooks, `AIclassifier/` (a notebook and data), the memo `docs/Pirate-Grouper.pdf`,
and the validation logs in `docs/grouper_clustering_audit/`.
