# Building and running the old CHIME pipeline

Spot checks compare pirate against the CHIME FRB search that preceded it -- the 11
repos in `~/ch/extern` (see `notes/chimefrb.md`).  This file is about BUILDING that old
pipeline, which is what a spot check runs against; the checks themselves live in
`spot_checks/` and are documented in `spot_checks/README.md`.

## Layout

    build_oldpipe.sh    builds ~/ch/extern/* into ./oldpipe/prefix
    01-reproduce-rfimask.py
                        reruns an acquisition's RFI chain on its saved data and compares
                        the mask with the one saved in real time -- see below
    02-run-oldpipe.py   runs the whole real-time search (RFI chain and bonsai) offline,
                        on saved data -- see below
    oldpipe_runner/     its C++ runner (pirate_frb.chimefrb.BonsaiRunReader reads the output)
    patches/            source fixes, applied to the working copy only
    configs/            old rf_pipelines configs, kept as inputs (not part of the build)
    spot_checks/        the spot checks, their runner and their harness -- see its README
    oldpipe/            the build, plus the spot checks' compiled drivers -- gitignored

A run of either code (02's, or pirate's 'pirate_frb cfrb run_acq') is reported on by
'pirate_frb cfrb show_run', and two are compared by 'pirate_frb cfrb compare_runs'; both are
part of pirate -- see "One run" and "Comparing two runs" below.

`~/ch/extern` holds pristine reference clones and is never modified.  `build_oldpipe.sh`
rsyncs each repo into `oldpipe/src/`, applies the patches, and builds there, so a working
copy can always be thrown away and rebuilt.

`oldpipe/` sits inside this directory, so each worktree gets its own -- agents working in
parallel in different worktrees cannot trip over each other's build.  It is about 100 MB
and takes a minute to make, and `.gitignore` covers it.

## Prerequisites

A conda env named `chimefrb`, holding python 2.7 and the old C/C++ libraries.  The
sandbox cannot create it -- `/home/kmsmith/miniforge3` is mounted read-only and the
conda channels are not on the egress allowlist -- so it is created on the host:

    conda create -n chimefrb --override-channels -c conda-forge \
      python=2.7 numpy 'cython<3' \
      'hdf5=1.10' h5py \
      fftw jsoncpp zeromq cppzmq 'msgpack-c<4' libpng yaml-cpp libcurl lz4-c \
      pkg-config \
      matplotlib pillow pyyaml pyzmq msgpack-python

Set `CHIMEFRB_ENV` if it lives somewhere other than
`/home/kmsmith/miniforge3/envs/chimefrb`.

The `hdf5=1.10` pin matters in both directions.  conda-forge's hdf5 1.8 builds predate
its move to the C++11 string ABI -- they export `std::basic_string` where jsoncpp and
yaml-cpp export `std::__cxx11::basic_string`, and no binary here can link both.  And
`sp_hdf5` only reaches a 1.10+ C++ API via its patch below.  Taking hdf5 from the system
instead is not a way out: that copy is new-ABI, but it needs the system libcurl, which
shares the env's `libcurl.so.4` SONAME while carrying a different symbol-version node
(`CURL_OPENSSL_4`), so the two collide at link and load time.

Compilers come from the system (gcc 13), not the env: the env deliberately ships no
compiler, so only `python` and `cython` are taken from it.

## Which branch each extern repo must be on

The old code's `master` branches do not form a working set: the slow-pulsar work lives
on side branches, and `rf_pipelines` will not compile against `bonsai` or `ch_frb_io`
on `master`.  The combination that builds:

    simd_helpers    master
    sp_hdf5         kms_1_10         cb7fa99  2020-01-17
    rf_kernels      master
    simpulse        master
    spshuff         apr_slow_pulsar  a1094ab  2022-12-01
    pyclops         master
    bonsai          dstn-sps         6c5b283  2020-11-11
    ch_frb_io       kms_chord        210d57c  (dstn-master + 4 fixes)
    rf_pipelines    dstn-master      8a483b3  2026-03-23
    ch_frb_rfi      master
    ch_frb_l1       dstn-master      0306859  2026-06-19

Each of these is a local maximum: no other branch in the same repo strictly contains
it.  Four of them are NOT the obvious choice, so the reasons:

`ch_frb_io` on `kms_chord`, which is `dstn-master` plus the four fixes described
under Patches below.  `rf_pipelines` and `ch_frb_l1` on `dstn-master` rather than
`kms_sps`.
`dstn-master` strictly contains `kms_sps` in all three (their merge base IS the
`kms_sps` tip, and `dstn-master` merged it forward), and adds 7, 23 and 53 commits of
maintenance running into 2026.  `kms_sps` is a 2022 snapshot of the same line.

`bonsai` on `dstn-sps` because `ch_frb_l1`'s `l1-rpc.cpp` calls
`bonsai::dedisperser::get_weights_and_variances()`, which exists on only two branches,
both at commit 6c5b283 (`dstn-sps` and `apr_slow_pulsar`).

`sp_hdf5` on `kms_1_10` because `master`'s C++ wrappers only compile against HDF5 1.8
(see the `hdf5=1.10` discussion above).  `kms_1_10` makes them version-conditional --
`_attr_holder` / `_group_holder` typedefs switching on `H5_VERS_MINOR` -- so both 1.8
and 1.10 work.  Do NOT use `kms_1_12`, which is a superset but assumes the 1.12
five-argument `H5Oget_info_by_name()` and fails against the env's 1.10.5.

`spshuff` has NO `spshuff.hpp` on `master`, so master cannot work.  Four branches carry
a byte-identical copy of it (sha256 4738986...) -- `apr_slow_pulsar`, `ci-actions`,
`setup-cxx-args`, `fix-downsampling` -- and the encoding constants (`edges5`,
`dequant5`, `codes`, `lens`) match on every branch that has the header, so the choice
does not affect the on-wire format.  Since that header is the only thing this build
consumes, the branches are interchangeable here.

Where they are not interchangeable is spshuff's own python package, which we do not
use (it is py3-only, and this env is python 2.7).  `apr_slow_pulsar` moved the pybind
`encode()` entry point off `quantize_naive5_reference()` onto the faster
`quantize_naive5()`, and added downsampling to `spshuff/l1_io.py`; `ci-actions` instead
carries three 2022-03-03 commits that were the version running at site.  Neither
contains the other.  If a spot test ever drives spshuff through python rather than
through the header, that difference has to be pinned down.

Note `ch_frb_io.hpp` hard-codes `version = 5` with a comment saying it must agree with
spshuff.

## Building

    misc/chimefrb/build_oldpipe.sh              # all repos, in dependency order
    misc/chimefrb/build_oldpipe.sh bonsai       # or just one

Takes about a minute from scratch.  Then:

    . misc/chimefrb/oldpipe/env.sh
    oldpython -c 'import rf_pipelines'

`oldpipe/BUILD_MANIFEST.txt` records the extern revisions, compiler and flags that
produced a build; `oldpipe/log/<repo>.log` has the output.  `oldpipe/driver_flags.json`
carries the compiler flags a spot-test driver needs.

The build is pinned to `-march=haswell`, not `-march=native`.  Golden files have to
reproduce on a machine other than the one that made them, and CHIME ran on Haswell-era
Xeons anyway.  Combined with `-ffast-math`, expect agreement with pirate at the 1e-5
level for float32, not bit-for-bit -- assert an explicit tolerance.

## Patches

Each file in `patches/` is applied to one repo by name (`<repo>-NN-<topic>.patch`).

  bonsai-01-cstdint             add <cstdint>  -- older libstdc++ pulled this in
  ch_frb_l1-01-cassert          add <cassert>     transitively; gcc 13 does not

Both are one-line additions of a header.  Anything larger should become a commit on
the repo's own branch instead, the way the four `ch_frb_io` fixes did -- a
write_msgpack_file() buffer overflow, a bad offset in test_packet_offsets(), a
bitshuffle fallback that could not detect a missing plugin, and a test that violated
downsample()'s own precondition -- all now on `kms_chord`.

Add a patch only when the alternative is worse.  A spot test wants the old code's
numerics unchanged, so a patch that alters anything but a build error needs saying so
out loud, in the test's manifest.

## Known issue: rf_kernels test-intensity-clipper fails intermittently

`test-intensity-clipper` fails about 2 runs in 25.  A captured failure:

    assertion 'w_fast[i] <= w_ref2[i]' failed (test-intensity-clipper.cpp:442)
    test_intensity_clipper(nfreq=848, nt_chunk=1792, istride=2874, wstride=2321,
                           axis=AXIS_NONE, Df=16, Dt=16, niter=1, sigma=1.04236,
                           iter_sigma=1.65865, two_pass=1)
        failed at ifreq=0, it=480
        at (ifreq,it) = (0,480): i_in=0.914107, w_fast=0.96884, w_ref1=0, w_ref2=0

Both reference implementations mask the sample (weight 0) and the fast AVX2 kernel
keeps it at weight 0.969, so this is a real disagreement between the fast and
reference clippers, not a tolerance that is slightly too tight.  Root cause not
investigated; it predates anything here and is unrelated to the CHORD work.

What makes it awkward is that the test seeds from OS entropy and does not print the
seed:

    std::random_device rd;
    std::mt19937 rng(rd());

so an individual failure cannot be replayed.  Every rf_kernels and bonsai test seeds
this way.

For spot tests the lesson is procedural: do not treat a single green run of the old
code as authoritative, and re-run before believing a disagreement.

## Optional: bitshuffle

One thing is not built, because it is not in these repos: the bitshuffle HDF5 filter
plugin (`kiyo-masui/bitshuffle`, filter id 32008).  `ch_frb_io` loads it dynamically at
runtime through `$HDF5_PLUGIN_PATH` -- the vendored `ch_frb_io/bitshuffle/` is only the
core codec it uses for msgpack, not the HDF5 filter.

Without it, `ch_frb_io test-intensity-hdf5-file` aborts with `required filter 32008 is
not registered`, and bitshuffle-compressed intensity files can be neither read nor
written.  CHIME pathfinder acquisition data is generally bitshuffle-compressed, so a
spot test that wants to read real acquisition data will need it; nothing else does.
Everything else HDF5 works -- `bonsai-mkweight` writes a `bonsai_config.hdf5`, bonsai
writes trigger files, and h5py reads both, all against the same libhdf5 1.10.5.

To add it, clone `kiyo-masui/bitshuffle` into `~/ch/extern` and build its `--h5plugin`
target, then set `HDF5_PLUGIN_PATH`.

## Reproducing a saved RFI mask

The L1 server saved, in every `chunk_NNNNNNNN.msg` file of a callback acquisition, the RFI
mask it computed from that file's data in real time, at the 1K resolution of the RFI
chain's sub-pipeline.  `01-reproduce-rfimask.py` runs the same chain on the same raw data,
with the build above, and reports how well the two masks agree:

    misc/chimefrb/01-reproduce-rfimask.py <acqdir> <rfi_chain.json>

    # e.g. /scratch/tweiss_rfi/frb_B0037+56_down3_2026-05-22-09-26/beam_3146
    #      misc/chimefrb/configs/21-03-07-low-latency-uniform-badchannel-mask-noplot.json

It needs no pirate code, and runs under the old python 2.7: invoked from python 3 it
re-executes itself there, saying so.  It prints the percentage of samples in each of the
four (saved, new) x (masked, unmasked) combinations, and exits 0 only if the masks are
identical.  `-p/--prescale` applies the L1 server's `intensity_prescale` (1e-4 in
production; the default here is 1, and the report reminds you).  `--help` has the rest.

The files at either end that do not complete a 4096-sample RFI chunk are dropped, because
the L1 server aligned those chunks to ifile % 4 == 0 (ifile is the number in the filename), and
the file sequence must have no gaps.  Everything in the json after the sub-pipeline is skipped:
it cannot affect the mask, and the slow-pulsar writers in it cannot run offline anyway.

On beam_3146 of the acquisition above (1196 files), the masks reproduce exactly with
`-p 1e-4`.  With the default prescale of 1 they agree except for a few hundred scattered
samples in two files, out of 1.25e9: threshold decisions that the different rounding of
the rescaled arithmetic flips.  That acquisition is the clean case.  On the 12 beams of
B0458+46 (9360 files), even with `-p 1e-4`, 48 files differ, by 55838 samples (5.7 per
million): the same kind of threshold decisions, mostly whole time samples across about 530
coarse channels.

The GPU counterpart, running pirate's ported chain instead of the old code, is
`pirate_frb cfrb reproduce_rfimask <acqdir> configs/chimefrb/pipeline_fake_bonsai_original.yml`, with the
same file rules and the same report.  (It only runs the RFI removal of the pipeline.)  If the pipeline has postpadding, each chunk
is run with the data after it as context, so the last chunk, which has none, is not processed:
its files are listed, and not compared.

## Running the old pipeline offline

`02-run-oldpipe.py` runs the whole real-time search on saved data, as the L1 server ran it
for one beam (`dedispersion_thread_context::_thread_main()` in `ch_frb_l1/ch-frb-l1.cpp`),
and saves what comparisons with pirate need:

    msgpack files -> decode, x prescale -> RFI chain (1K sub-pipeline, 16K detrenders)
                  -> bonsai (mask filler, five trees, running estimator, trigger mask)

    misc/chimefrb/02-run-oldpipe.py <acqdir> ... --outdir DIR [-j 4] [--max-chunks N]

    # e.g. all twelve beams of an acquisition, four at a time:
    #   misc/chimefrb/02-run-oldpipe.py /scratch/tweiss_rfi/frb_B0458+46_2026-07-08-10-56/beam_* \
    #       --outdir /scratch/oldpipe_runs/frb_B0458+46_2026-07-08-10-56

Each acqdir is one beam, run in its own process, in `DIR/<acqdir name>`.  The work is done
by `oldpipe_runner/runner.cpp`, which the script compiles against the build above; `--help`
has the rest.

**What runs.**  The defaults are what `ch_frb_l1/ch-frb-l1-dispatch.sh` ran on site: the
21-03-07 RFI json, `intensity_prescale` 1e-4 (`l1_production_8beam.yaml`), and the bonsai
config `bonsai_production_fixed_coarse_graining_hybrid_0.8_0.015`.  Bonsai reads the
`bonsai-mkweight` output for that config, which is cached in `oldpipe/bonsai_configs/` and
made when missing (10 minutes, one core).  It runs with L1's settings (`fill_rfi_mask`, and
no on-the-fly transfer matrices), but synchronously, which changes only the threading.
The differences from L1:

- The prescale multiplies the decoded intensity, where L1 multiplied the scales and offsets
  before decoding: a float32 rounding difference.  `01-reproduce-rfimask.py`, which decodes
  the same way, still reproduces L1's masks bit for bit on B0037+56, but not on B0458+46
  (see "Reproducing a saved RFI mask").
- The two `chime_slow_pulsar_writer`s in the json are left out.  They need L1's real-time
  state, and they only read the data.
- `configs/bonsai_production_...txt` has a line that the production copy in
  `ch_frb_rfi/bonsai_configs/` does not: `nbits=32 #TW`.  Without it, bonsai keeps its trees
  in float16 on a machine with F16C, as CHIME's nodes were, so L1 most likely ran float16
  trees, and this runs float32.  To run the production copy, give it as `--bonsai-config`
  (after moving the cached `.hdf5` of the same name aside).

**Files.**  The largest valid subacquisition (`pirate_frb.chimefrb.acquisition.check_acq()`),
trimmed to whole 4096-sample chunks aligned like L1's (ifile % 4 == 0, where ifile is the
number in the filename).  The rule is `pirate_frb.chimefrb.acquisition.select_files()`, which
`pirate_frb cfrb run_acq` uses too, so the two run on exactly the same chunks (pirate with
postpadding searches all of them but the last: see the next section).  The manifest lists the
files used, and the files dropped and why.

**Outputs**, for each 4096-sample chunk c of bonsai:

    manifest.json        what was run (files, configs, the old build, with sha256), the time
                         reference, bonsai's per-tree trigger parameters, the global maximum
                         trigger (bonsai::global_max_tracker), wall time and peak memory, and
                         the percentage of trigger cells that bonsai's trigger mask zeroes
                         after the burn-in (BonsaiRunReader.trigger_mask_percentage())
    triggers_tree<i>.npy (nchunks, ndm_coarse, nsm, nbeta, nt_coarse_per_chunk) float32:
                         bonsai's coarse triggers for each chunk, after the trigger mask
    weights_tree<i>.npy  (nchunks, tree_size/64, nbeta, npf) float32: bonsai's trigger
                         weights after each chunk, at fine DM 64k + 32
    filler.npy           (nchunks, 2, nfreq) float32: the mask filler's running weight and
                         variance per channel after each chunk, highest frequency first
    rfimask.npy          (nfiles, 1024, 128) uint8: the RFI chain's mask for each file, as the
                         L1 server packed it into the files (taken after the 1K sub-pipeline's
                         last mask_counter), so it compares byte for byte with a file's
                         rfi_mask; 100 MB per beam.  Not in runs made before 2026-12-07

The triggers are in `.npy` files rather than bonsai's own HDF5 trigger file because h5py is
only an optional package of pirate.  `pirate_frb.chimefrb.BonsaiRunReader` reads a run directory, with
the arrays memory-mapped.

**Time.**  Sample 0 of a run is the first sample of the first file, at FPGA count `fpga0` in
the manifest's `time_reference`; a sample is 384 FPGA counts of 2.56 us, 0.98304 ms.  The
coarse trigger at time index j of chunk c, in tree i, is a pulse arriving at 400 MHz at

    t = t0 + (c * nt_coarse_per_chunk[i] + j + 1/2) * COARSE_TRIGGER_DT[i] - trigger_lag_dt[i]

seconds after FPGA count 0, with t0 = fpga0 * 2.56 us (bonsai.hpp, above
`coarse_trigger_set`, and `bonsai::global_max_tracker`).  `BonsaiRunReader.trigger_time()` computes it.  Add
`frame0_nano / 1e9` for a unix time.

**Costs**, on cf05 with four runs at a time: 2.0-2.2 s of wall time per chunk of 4.03 s,
and 11.8 GB of peak memory per run.  A 13-minute beam (195 chunks) takes 7
minutes and writes 3.8 GB of triggers.

**Startup.**  Bonsai starts cold, so its triggers are zero for the first minutes of a run:
on Gaussian noise with nothing masked, from 95 s in tree 0 to 510-525 s in the highest DM bins
of trees 3 and 4; on B0458+46, `show_run` gives its startup per DM bin (see "One run").

**Not deterministic.**  The mask filler fills masked samples with random numbers from a
generator seeded by `std::random_device` (`rf_kernels::online_mask_filler`), so two runs of
the same beam differ.  The filler's own running weight and variance
depend only on the unmasked data, and come out identical.  On beam 2121 of B0458+46, after
startup, the coarse triggers of two runs differ by 10-13% rms of the triggers, bonsai's
weights by up to 1.2%, and the global maximum by 0.03% (12.042 and 12.039, from two pulses
of the pulsar 2 periods apart).  That is the floor for any comparison with the old code.

## Pirate's whole search of saved data

`pirate_frb cfrb run_acq` searches one or more beams with pirate
(`ChimeOfflineDedisperser`), into one run directory per beam that `ChimeRunReader` reads.  What it does is described
by a pipeline file.  The three pipelines `configs/chimefrb/pipeline_fake_bonsai*.yml` (see the README there) consist of the RFI removal, a mask filler,
bonsai's running estimator (`BonsaiSnrmapWeights`, with its trigger mask), and `PipelineDedisperser`.  (The cautious and the
aspirational pipeline, in the same directory, compute the weights in other ways, and are not discussed here.)

    python -m pirate_frb cfrb run_acq <pipeline_yml> <acqdir> ... --outdir DIR --dedispersion YML
            [--seed N] [--no-prelude] [--max-chunks N] [--no-rfimask] [-g GPU] [-v]

    # e.g. all twelve beams of B0458+46, without and with subbands, and without the prelude, with the pipeline
    # that is closest to the old one:
    #   python -m pirate_frb cfrb run_acq configs/chimefrb/pipeline_fake_bonsai_original.yml \
    #       /scratch/tweiss_rfi/frb_B0458+46_2026-07-08-10-56/beam_* --dedispersion configs/chimefrb/dedisperser_nosb.yml \
    #       --outdir /scratch/pirate_runs/frb_B0458+46_2026-07-08-10-56/running/nosb
    #   ... --dedispersion configs/chimefrb/dedisperser_sb.yml --outdir .../running/sb
    #   ... --no-prelude --outdir .../running_noprelude/nosb

The files are chosen as `02-run-oldpipe.py` chooses them (`acquisition.select_files()`), so
pirate's chunk k is the old pipeline's chunk k.  The prescale is 1e-4.  Before the data, the pipeline is fed
a time-reversed prelude (the data's first min(T, 2 x prelude_timescale), played backwards: 800 s
for the pipelines in `configs/chimefrb/` with a mask filler, whose prelude_timescale is 400 s), so that the filler's slow
weights have settled when the data start. The prelude is dedispersed like the data, but its results are not
written. So the data are searched from the first chunk on. `--no-prelude` starts the whole search from zero at
the first data chunk, as bonsai did.  With postpadding (`nt_postpadding` in the pipeline file, 0 in
`pipeline_fake_bonsai_original.yml` and 1024 in the other `pipeline_*.yml`), the transforms see each chunk followed by the samples after
it, so the last chunk, which has none, is not searched: the run has one chunk fewer than the old
pipeline's, its `files.txt` and `rfimask.npy` cover the searched chunks, and the manifest lists
the last chunk's files (`inputs.files_without_postpadding`).  The manifest also has the pipeline and the dedispersion config, as yaml.  The run
directory keeps
`coarse_snr` unmasked, with the argmax tokens, in `snrmap.asdf` (pirate's snrmap file,
`notes/snrmap_format.md`), and adds the trigger mask and the estimator's state per chunk
(`ChimeRunReader.coarse_snr()` applies the mask), and the manifest the percentage of trigger
cells the mask zeroes after the burn-in (`ChimeRunReader.trigger_mask_percentage()`, also
printed in the summary line).  Every run also saves the mask of the RFI removal for each data file,
`rfimask.npy`, bit-packed as in the files and as in the old pipeline's `rfimask.npy`, so the two
codes' masks compare byte for byte (`ChimeRunReader.rfimask()`; 100 MB per beam; `--no-rfimask`
leaves it out; runs made before 2026-12-13 do not have it).  The class docstrings have the
details.  A beam takes about 22 s without subbands and 27 s with them (8 s of it the prelude),
and 7 GB of GPU memory (8 GB with subbands), and writes 1.36 GB (1.44 GB with subbands), almost
all of it triggers.

**Regenerating runs.** `ChimeRunReader` refuses a run directory written in another format, as
recorded in the manifest's `format_version`, or with per-tree files of the wrong shape. Such
runs have to be regenerated.

Each beam's `manifest['inputs']['command']` records the command that made it. If it has `--config` and a chain file `rfi_21_03_*.yml`, the
run is from before 2026-12-29, when a pipeline was described by one file. Then "Older names" in `configs/chimefrb/README.md` says
which files to use now. Two parts of the command should not be reused as they stand:

- **`command[0]`** is the path of the `__main__.py` that ran, which may be another checkout.
  Run `python -m pirate_frb` followed by `command[1:]`, from this repository.
- **`--outdir`** is where the run was first WRITTEN, which is not necessarily where it is now.
  Runs are usually regenerated into a temporary root, compared with the old ones, and then
  moved into place, and the move does not edit the manifests. So a run's recorded `--outdir` is
  usually that temporary root, not the directory the run is in now. Replace the recorded
  `--outdir` value as a whole. Substituting the directory where the run lives now
  would silently match nothing, and the command would write to the old temporary root.

## One run: `pirate_frb cfrb show_run`

`pirate_frb cfrb show_run RUNSET` reports on one run of either code, or on a directory of runs,
one per beam (totals first, then a line per beam): what the run is, its cost, the front end (the
percentage of mask samples masked, and for pirate the chunks where the RFI chain's mask differs
from the one saved in the files), the startup per DM bin (and pirate's running estimator's), the
variance of the SNR (pirate), the trigger mask, events per hour of live data, each beam's global
maximum, and optionally a pulsar's pulses.  A section a code does not record says so.  It is the
one-run counterpart of `compare_runs` (next section), and what both report has one definition.
`--help` defines every statistic; the code is `pirate_frb/chimefrb/show_run.py`.

    R=/scratch/pirate_runs/frb_B0458+46_2026-07-08-10-56
    S="python -m pirate_frb cfrb show_run -j 12"

    $S $R/running/nosb --pulsar 42.2 0.638565     # pirate without subbands, and the pulsar
    $S $R/running/sb -v                           # with subbands; -v: percentiles, largest events
    $S $R/running_noprelude/nosb                  # without the prelude
    $S /scratch/oldpipe_runs/frb_B0458+46_2026-07-08-10-56_masks     # the old pipeline

A report takes 3-8 s for 12 pirate beams, and about 20 s for 12 of the old pipeline's, whose
triggers it reads in full.

**Results** on B0458+46 (2026-12-14; the runs of the previous section, made on 2026-12-13, and
the old pipeline's `_masks` runs). In these runs, the prelude was not dedispersed: it only settled the
mask filler, and the dedisperser and the running estimator started with the data. So each DM has a
startup, also in the runs with the prelude:

- The front end: about half the mask samples are masked (median 48.5% per chunk over the 12
  beams, at most 73%), the same in both codes.  Pirate's masks differ from the saved ones in 42
  of 2340 prelude chunks and 43 data chunks, 38 of them mirror images of each other (decisions
  near a threshold).
- The variance of the SNR (the median per tree, DM bin, subband and profile) is 0.99-1.00 above
  DM 414 without subbands (0.98-1.00 with half-bands).  Below it, the wide profiles reach 1.05 at
  DM 0-207 and 1.03 at 207-414 (1.06 and 1.05 with half-bands).
- Startup: each DM bin's first estimate comes 4 chunks after its first prediction, 24-52 s in
  tree 0 to 165-278 s in tree 3; without the prelude 260-300 s and 440-590 s (medians over
  beams).  On the grid, pirate is fully live (every trial) from 32-56 s up to DM 1656, and from
  185-282 s above DM 6625.  Bonsai has some trial live from 87-121 s up to DM 1656 and 443-487
  s above DM 6625, and every trial from 431-604 s.
- The trigger mask (each code's own measure, mean over beams): without subbands 0.00% with the
  prelude and 0.62% without; with half-bands 0.79% (up to 4.1% in the three beams with the
  strongest RFI events, 0123, 1123 and 2123) and 1.45%; bonsai 0.88% (cells where either
  spectral-index trial is masked; 1.28% per trial).  Without the prelude, pirate's mask also
  removes most of the strongest event (349-354 s): the mask filler's weights are still rising,
  and together with the event they move the predicted variance past the 20% threshold.
- Events (connected grid cells of 6.47 DM x 126 ms at or above the threshold) per hour of live
  data, at 7, 8.5 and 10: without subbands 608, 221 and 137 (1258, 458 and 284 events), with
  half-bands 861, 287 and 122, bonsai 205, 65 and 18 (277, 88 and 24).  Almost all are below DM
  1656, in the broadband RFI events.
- The strongest event, undispersed, reaches SNR 33 in beam 2123 (without subbands, in pirate's
  widest profile, 47 ms), against 11.5 in bonsai: dedispersion turns it into a long pulse, and
  bonsai's trees for widths above 8 ms are still starting up then.
- The pulsar is the global maximum of beams 2121 (SNR 17.58 at 67 s, before bonsai's startup)
  and 3121 (18.41), with the prelude; without it, its brightest pulses come before the startup
  ends, and it is not.  Pirate finds 63 and 38 pulses there (bonsai 17 and 17), and its winning
  DM is 0.35 and 0.22 below the catalogue's 42.2 (bonsai's 0.55).
- The running estimator takes 2.9 ms per chunk without subbands (4.4 ms with).
- B0037+56 (beam 3146, 20 minutes): no trigger mask with the prelude; 179, 132 and 82 events at
  7, 8.5 and 10 without subbands, 248, 116 and 103 with half-bands, bonsai 80, 29 and 9; the
  global maximum is SNR 16.3 (23.0 with half-bands; bonsai 15.6).

## Comparing two runs: `pirate_frb cfrb compare_runs`

`pirate_frb cfrb compare_runs A B` compares two searches of the same data, beam by beam, and
prints one fixed report. Each side is pirate's (`pirate_frb cfrb run_acq`) or the old
pipeline's (`02-run-oldpipe.py`), and any pair works: the old pipeline against pirate, pirate
against pirate (another config, other flags, another seed), the old pipeline against itself. The
report covers the front end (the two RFI chains' masks, the mask filler's state and the variance
record), when each run starts searching at each DM, the triggers cell by cell and event by event
(with a cause for every event that only one run has), the peak finder's weights, the trigger
mask, and optionally a pulsar's pulses. Differences are information, not failures: the exit
status is 1 only if the two runs cannot be compared (not of the same files, or trees that do not
fit a common grid). A run whose files are the first files of the other's (pirate with
postpadding against the old pipeline, or against pirate without) is compared over the chunks
both have, and the report says how many were left out. Two pirate runs of the same config,
flags, seed and files are identical (apart from the snrmap file's provenance), if the pipeline has
no joint spline fit; the report then says IDENTICAL and stops, which makes the command a regression
check too.
`--help` defines every statistic; the code is `pirate_frb/chimefrb/compare_runs.py`.

    R=/scratch/pirate_runs/frb_B0458+46_2026-07-08-10-56
    O=/scratch/oldpipe_runs/frb_B0458+46_2026-07-08-10-56     # stage 6's runs; ${O}_masks is stage 8's
    F="--floor $O ${O}_masks --floor $R/running/sb $R/running_seed1/sb"
    C="python -m pirate_frb cfrb compare_runs -j 12"

    $C $R/running/sb ${O}_masks $F                   # pirate against the old pipeline
    $C $R/running/nosb ${O}_masks $F                 # the same without subbands
    $C $R/running/sb ${O}_masks $F --pulsar 42.2 0.638565 --beams beam_2121 beam_3121
    $C $R/running_noprelude/nosb ${O}_masks          # the front end, both starting cold
    $C $R/running/nosb $R/running_noprelude/nosb     # what the prelude changes
    $C $O ${O}_masks --floor $O ${O}_masks           # the floors, directly
    $C $R/running/sb $R/running_seed1/sb
    $C $R/running/sb/beam_2121 $R/identity_rerun/sb/beam_2121    # identity

Each run's live triggers are first reduced to a common grid, here of 6.47 DM x 128 samples (126
ms): the largest coarse DM cell and time cell of any tree of either run, into which every coarse
cell of both nests. An event is a connected group of grid cells at or above a threshold (7, 8.5
and 10 by default), and events of the two runs match if they come within 2 cells. Two runs of one
code differ, because the mask filler fills masked samples with random numbers (an unseeded
generator in the old code, a seed in pirate's); `--floor` names pairs of such runs, whose 95th
percentiles of the SNR difference of events (each event of either run against the other's
maximum nearby, per threshold; not only matched events, since on quiet data most events near the
threshold are unmatched) and of the weights' ratio over its running median (per band) are the
floors that two of the causes use. A comparison with the old pipeline takes about 75 s for the 12
beams with two floor pairs, an identity check 3 s per beam.

**The runs**: pirate's runs of "Pirate's whole search of saved data"; `$R/running_seed1/sb`
(subbands, the mask filler's seed 1), for the floor; `$R/identity_rerun/sb/beam_2121`, a second
run of beam 2121 of `running/sb`, for the identity check; and one beam of a second acquisition,
B0037+56 (beam 3146, 299 chunks, 20 minutes): the old pipeline twice,
`/scratch/oldpipe_runs/frb_B0037+56_down3_2026-05-22-09-26{,_rerun}`, and pirate's
`running/{nosb,sb}`, `running_noprelude/{nosb,sb}` and `running_seed1/sb` under
`/scratch/pirate_runs/frb_B0037+56_down3_2026-05-22-09-26`.

**Results** (2026-12-14; pirate with running weights against stage 8's old runs; `sb`, the
subband config, is the reference, as its half-bands are pirate's counterpart of bonsai's
spectral-index trials; `nosb` beside it). As in the previous section, the prelude was not
dedispersed in these runs:

- Identity: the second run of beam 2121 is IDENTICAL to the first. Every pirate run made again
  on 2026-12-13 is byte-identical to the earlier one in every file they share (it adds
  `rfimask.npy`).
- The front end (`running_noprelude/nosb`, so that both fillers start cold):
  - The two chains' RFI masks differ in 31 of the 2340 chunks, 1 to 4 per beam, on decisions
    near a threshold: a few whole time samples across 510-570 coarse channels (a clipper along
    frequency), one 16-sample cell of one coarse channel, or single samples. Neither chain
    reproduces every mask the L1 server saved in the files: pirate's misses it in 43 chunks, the
    old one's (`01-reproduce-rfimask.py`) in 28, 20 of them the same way. Where the prescale is
    applied (inside the decode, as pirate and the L1 server did, or after it, as 02 does) changes
    the masks in only 2 of the 2340 chunks.
  - The filler agrees where the masks agree: W bit for bit, and V to 2e-6 (median; 99th
    percentile 4.8e-6), in all channels whose mask has not differed. One exception: in beam
    3119, before chunk 113, W differs in 448 of the 31 million (chunk, channel), downstream of
    60 differing mask samples at chunk 85, which the spline detrender (a fit across frequency)
    carries to other channels. In a channel whose mask has differed, from then on, V differs by up
    to 14% (of the larger of the two) and the difference falls by about 3x per chunk; W differs by
    up to 0.02, and recovers slowly, since it moves by at most 7.9e-5 per 32 samples. The variance
    record, a mean over 1024 channels, differs by at most 0.22%.
  - The chain's own output was also checked (2026-12-05) on chunks of the old chain's output
    dumped to disk (chunks 0 and 5 of beam 0121, 0, 97 and 194 of beam 2121): the weights
    identical, nothing non-finite, the intensity within 1.3e-5 of the data's level (1.1e-4 of the
    channel's rms), 0.05 of the detrender spot checks' tolerances.
- The prelude (`running/nosb` against `running_noprelude/nosb`): the RFI masks are identical
  (the production chain keeps no state between chunks, and has no postpadding). The filler's W
  is never bit-identical (one run starts warm, the other cold), and V agrees to 5e-4 after 6 to
  20 chunks (83 in beam 1123).
- The floors, on B0458+46. Two runs of one code differ by 5-9% rms in the grid cells (old
  pipeline; pirate 6-10%), correlation 0.79-0.88, and match only 74-88% of their events: an
  event near the threshold in one run is often just below it in the other. The 95th percentile
  of the SNR difference of matched events is 1.1-1.6 for the old pipeline and 2.1-2.4 for pirate
  (most events are in the strong RFI bursts); of the weights' normalized ratio, 0.16% for the old
  pipeline, and 0.39% for pirate's full band (0.44-0.53% for its half-bands). The mask filler's
  state is identical in the two runs of every beam, in both codes, and so are pirate's RFI masks
  (the old pipeline's first runs predate its rfimask.npy).
- The two codes search the same widths at every DM (pirate's profiles have the shapes and widths
  of bonsai's five trees' profiles together, up to 48 samples effective, 47 ms), but pirate
  searches all of them from the start, while bonsai's trees for wide pulses start only after
  430-600 s on these acquisitions. Most differences follow from that. Where both codes have every
  trial live (for bonsai, its widest tree has started), the grid cells agree to a median ratio of
  1.01-1.02 (`sb`; 0.94-0.96 without subbands, where bonsai's two spectral-index trials give it
  more trials per cell), rms 8-14%, correlation 0.58-0.67 (0.67-0.75 without subbands; floors
  0.79-0.88).
- Events on B0458+46 (12 beams, 2.6 h), at thresholds 7, 8.5 (CHIME's production threshold) and
  10. Without subbands, pirate finds 261 of bonsai's 277 events at 7, 85 of 88 at 8.5 and all 24
  at 10; the rest are within the floor ("near threshold"). Pirate has 4-12 times as many (1258,
  458, 284), mostly before bonsai's tree for their width is running ("startup": 651, 406, 259),
  in the broadband RFI events at 110-140 s and 340-390 s. Where both codes have every trial live,
  pirate has 90, 14 and 7 events; all but 5 are matched or within the floor, and the matched ones
  are 1.04 times bonsai's maximum nearby (median, at 7; 16-84% 0.97-1.20, and bonsai's matched
  events are 0.89 of pirate's, 0.81-1.00). The 5 are in the 470-480 s event, won by pirate's
  widest profile at 1.4-1.6 times bonsai's maximum nearby (from its tree 4 in most), with or
  without the prelude; their weights' ratio is within the floor (none is "normalization"). One is
  above 10 (12.4 against 9.0 and 9.1 in the two old runs, beam 2123, DM 139). They are the tail of
  a broad spread, not a separate effect: event by event, the two codes' values scatter by about
  15% (their trials differ). Bonsai's spectral-index trials cannot explain it: these events are
  from the run without subbands, where pirate has only the full band, and for any spectrum
  bonsai's two trials lose at most 7% against a flat sum. With subbands, pirate's trigger mask
  removes some of bonsai's events in the three beams with the strongest burst (153, 63 and 17 at
  the three thresholds, "trigger mask"), and pirate's half-bands win 53, 28 and 10 events that
  bonsai does not find ("band"); 11 and 5 more, at 7 and 8.5, have pirate's weights for the
  winning width high against bonsai's beyond the floor ("normalization"). With subbands nothing
  is unexplained.
- The pulsar, B0458+46 (beams 2121 and 3121): the codes find the same 34 pulses where both are
  searching, at 1.12 times bonsai's SNR without subbands and 1.19 with them (medians; the floors
  1.00 with 2.5% scatter). Early in the run only bonsai's narrow trees are running, which do not
  search the widths that win in pirate (6-24 ms): none of the 34 is "width-aware", and beam
  2121's ratio is higher (1.20 without subbands, 1.22 with). Pirate's winning DM is 0.22-0.35
  below the catalogue's 42.2 (median per beam), bonsai's 0.55 (its coarse cell's centre). In beam
  2121, pirate finds 35 pulses (38 with subbands) before bonsai has any trial live at that DM
  (89 s), the brightest at SNR 17.6.
- Startup, per DM (some trial live at the DM): without the prelude, pirate starts later than
  bonsai by 177-183 s at the DMs of its tree 0 and 89-99 s in tree 1, and at about the same time
  above DM 3313 (-12 to +54 s); with the prelude, earlier by 52-64 s, 153-171 s, 266-290 s and
  205-266 s. Bonsai has a first trial live at 87-121 s up to DM 1656 and at 443-487 s above DM
  6625, and every trial (its widest tree) from 431-604 s. A run's start is its first live chunk:
  for pirate, unmasked with nonzero weights in force (`ChimeRunReader.live()`), one chunk after
  the trigger mask clears.
- Weights, chunk by chunk (without subbands): the ratio of pirate's to bonsai's, over its 85-s
  running median, scatters by 0.6-2.7% rms per DM range and width (95th percentile 1.4-5.1%,
  against 0.16% and 0.39% for two runs of one code) after both have started.
- The trigger mask: each code's own percentage is in the previous section. On the common grid
  (each trial counted from its own first live chunk), bonsai masks 1.00%, 0.13%, 0.06% and
  0.14% of its (tree, row, trial, chunk) in the four DM ranges, pirate with subbands 1.01%,
  0.88%, 0.64% and 0.41%, and pirate without subbands nothing with the prelude, 0.94%, 1.17%,
  0.02% and 0.04% without it.
- B0037+56: pirate finds 79 of bonsai's 80 events at 7, and all of them at 8.5 and 10; none of
  pirate's events comes where both codes have every trial live. The pulsar is not detected in beam
  3146 by either code: within 2 DM of 92.5, each has a handful of maxima above 6 in 20 minutes
  (11 and 9), and only one coincides. Startup as on B0458+46.

## Spot checks

See `spot_checks/README.md`.  They run against the `oldpipe/` this file tells you how
to build.
