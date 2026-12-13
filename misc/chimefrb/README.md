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
                        on saved data or on noise -- see below
    03-compare-frontend.py
                        runs pirate's front end (RFI chain and mask filler) on the files of
                        02's runs, and compares it with the old one -- see below
    04-check-offline.py checks on pirate's whole search of saved data ('pirate_frb cfrb
                        offline_dedisperser'), against noise and against 02's runs -- see below
    05-compare-oldpipe.py
                        compares two runs of either code, cell by cell, event by event, pulse
                        by pulse, startup and weights: pirate against 02's runs, and the floors
                        -- see below
    oldpipe_runner/     its C++ runner, a reader for its output, and checks on the output
    patches/            source fixes, applied to the working copy only
    configs/            old rf_pipelines configs, kept as inputs (not part of the build)
    spot_checks/        the spot checks, their runner and their harness -- see its README
    oldpipe/            the build, plus the spot checks' compiled drivers -- gitignored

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
the L1 server aligned those chunks to ichunk % 4 == 0, and the file sequence must have no
gaps.  Everything in the json after the sub-pipeline is skipped: it cannot affect the mask,
and the slow-pulsar writers in it cannot run offline anyway.

On beam_3146 of the acquisition above (1196 files), the masks reproduce exactly with
`-p 1e-4`.  With the default prescale of 1 they agree except for a few hundred scattered
samples in two files, out of 1.25e9: threshold decisions that the different rounding of
the rescaled arithmetic flips.  That acquisition is the clean case.  On the 12 beams of
B0458+46 (9360 files), even with `-p 1e-4`, 48 files differ, by 55838 samples (5.7 per
million): the same kind of threshold decisions, mostly whole time samples across about 530
coarse channels.

The GPU counterpart, running pirate's ported chain instead of the old code, is
`pirate_frb cfrb reproduce_rfimask`, with the same file rules and the same report.

## Running the old pipeline offline

`02-run-oldpipe.py` runs the whole real-time search on saved data, as the L1 server ran it
for one beam (`dedispersion_thread_context::_thread_main()` in `ch_frb_l1/ch-frb-l1.cpp`),
and saves what comparisons with pirate need:

    msgpack files -> decode, x prescale -> RFI chain (1K sub-pipeline, 16K detrenders)
                  -> bonsai (mask filler, five trees, running estimator, trigger mask)

    misc/chimefrb/02-run-oldpipe.py <acqdir> ... --outdir DIR [-j 4]
            [--max-chunks N] [--dump-chunks K1,K2,...]
    misc/chimefrb/02-run-oldpipe.py --noise SECONDS --outdir DIR

    # e.g. all twelve beams of an acquisition, four at a time:
    #   misc/chimefrb/02-run-oldpipe.py /scratch/tweiss_rfi/frb_B0458+46_2026-07-08-10-56/beam_* \
    #       --outdir /scratch/oldpipe_runs/frb_B0458+46_2026-07-08-10-56

Each acqdir is one beam, run in its own process, in `DIR/<acqdir name>`.  `--noise` feeds
Gaussian noise (rms 1, nothing masked) straight into bonsai instead, into `DIR/noise`.  The
work is done by `oldpipe_runner/runner.cpp`, which the script compiles against the build
above; `--help` has the rest.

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
trimmed to whole 4096-sample chunks aligned like L1's (ichunk % 4 == 0).  The rule is
`pirate_frb.chimefrb.acquisition.select_files()`, which `pirate_frb cfrb offline_dedisperser`
uses too, so the two run on exactly the same chunks.  The manifest lists the files used, and
the files dropped and why.

**Outputs**, for each 4096-sample chunk c of bonsai:

    manifest.json        what was run (files, configs, the old build, with sha256), the time
                         reference, bonsai's per-tree trigger parameters, the global maximum
                         trigger (bonsai::global_max_tracker), wall time and peak memory, and
                         the percentage of trigger cells that bonsai's trigger mask zeroes
                         after the burn-in (read_run.trigger_mask_percentage())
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
    raw_c<k>.npy         (2, nfreq, 4096) float32: intensity and weights of chunk k after the
    input_c<k>.npy       prescale, and at bonsai's input; only with --dump-chunks (512 MB each)

The triggers are in `.npy` files rather than bonsai's own HDF5 trigger file because pirate's
python has no h5py.  `oldpipe_runner/read_run.py` reads a run directory (`OldpipeRun`), with
the arrays memory-mapped.

**Time.**  Sample 0 of a run is the first sample of the first file, at FPGA count `fpga0` in
the manifest's `time_reference`; a sample is 384 FPGA counts of 2.56 us, 0.98304 ms.  The
coarse trigger at time index j of chunk c, in tree i, is a pulse arriving at 400 MHz at

    t = t0 + (c * nt_coarse_per_chunk[i] + j + 1/2) * COARSE_TRIGGER_DT[i] - trigger_lag_dt[i]

seconds after FPGA count 0, with t0 = fpga0 * 2.56 us (bonsai.hpp, above
`coarse_trigger_set`, and `bonsai::global_max_tracker`).  `read_run.py` computes it.  Add
`frame0_nano / 1e9` for a unix time.

**Costs**, on cf05 with four runs at a time: 2.0-2.2 s of wall time per chunk of 4.03 s
(noise: 1.4 s), and 11.8 GB of peak memory per run.  A 13-minute beam (195 chunks) takes 7
minutes and writes 3.8 GB of triggers.

**Startup.**  Bonsai starts cold, so its triggers are zero for the first minutes of a run:
on noise, from 95 s in tree 0 to 510-525 s in the highest DM bins of trees 3 and 4.
`oldpipe_runner/check_run.py startup` makes the table.

**Not deterministic.**  The mask filler fills masked samples with random numbers from a
generator seeded by `std::random_device` (`rf_kernels::online_mask_filler`), so two runs of
the same beam differ; so do two noise runs.  The filler's own running weight and variance
depend only on the unmasked data, and come out identical.  On beam 2121 of B0458+46, after
startup, the coarse triggers of two runs differ by 10-13% rms of the triggers, bonsai's
weights by up to 1.2%, and the global maximum by 0.03% (12.042 and 12.039, from two pulses
of the pulsar 2 periods apart).  That is the floor for any comparison with the old code.

`oldpipe_runner/check_run.py` checks a run against pirate's decoding and the saved masks
(`frontend`, on a run with `--dump-chunks`), tabulates the startup (`startup`), checks that
B0458+46's global maximum is at the pulsar's DM (`pulsar`), and measures the spread between
two runs (`spread`).

## Comparing pirate's front end with the old pipeline

`03-compare-frontend.py` runs pirate's front end -- `ChimePreDedisperser` with a
`GpuMaskFillingKernel`: decode, RFI chain, mask filler -- on exactly the files of
`02-run-oldpipe.py` run directories, and compares it with what the old pipeline did with them:

    misc/chimefrb/03-compare-frontend.py <rundir> ... [--prescale-after-decode] [-v]

    # e.g. all twelve beams of the run above:
    #   misc/chimefrb/03-compare-frontend.py /scratch/oldpipe_runs/frb_B0458+46_2026-07-08-10-56/beam_*

It runs under pirate's python 3 and reads only the run directories, not `oldpipe/`.  The chain
is built from the run's RFI json and the filler from its bonsai config, both checked against the
manifest's sha256, and pirate's block k is bonsai's chunk k.  For each run it compares every
file's RFI mask with the saved one; the filler's state after every block with `filler.npy` (W
exactly, V to 5e-4 relative) and the variance record entry computed from it; and, for chunks
dumped with `--dump-chunks`, the chain's final output with bonsai's input.  The script's
docstring gives each tolerance and its reason.  About 5 s per 13-minute beam with the files in
the page cache, plus 4 s per dumped chunk.  Exit status 0 if everything agrees.

**Results** on B0458+46 (2026-12-05): the twelve beams above (195 chunks each), and dumps of
chunks 0 and 5 of beam 0121 and chunks 0, 97 and 194 of beam 2121.

- The chain's output agrees.  In all five dumped chunks the weights are identical, nothing is
  non-finite, and the intensity differs by at most 1.3e-5 of the data's level (1.1e-4 of the
  channel's rms), 0.05 of the detrender spot checks' tolerances.
- The RFI masks differ in a few chunks, near a threshold.  Neither code reproduces every saved
  mask: pirate misses it in 43 of the 2340 chunks, and the old code (`01-reproduce-rfimask.py`)
  in 28, 20 of them the same way.  So the two chains disagree in 31 chunks, 1 to 4 per beam: a
  few whole time samples across 510-570 coarse channels (a clipper along frequency), one
  16-sample cell of one coarse channel, or single samples.  Where the prescale is applied changes the
  masks in only 2 of the 2340 chunks (`--prescale-after-decode`).
- The filler agrees where the masks agree: W bit for bit, and V typically to 1e-6 (beam 2121,
  all chunks and channels: median 1.4e-6, 99th percentile 1.8e-5).  Every difference in W, and
  every V difference above 5e-4, in every beam, is in a run of chunks that starts at one of the
  31 chunks where the masks disagree.  There V differs by up to 17% in the channels concerned,
  and the difference falls by about 3x per chunk (it stays in a channel that is masked from
  then on, whose V the filler keeps).  W differs by up to 0.02, and recovers slowly, since it
  moves by at most 7.9e-5 per 32 samples.  The variance record, a mean over 1024 channels,
  differs by more than 5e-4 only after a disagreement, by up to 0.22%.
- The script judges V in the channels whose mask never differed from the saved one.  These
  agree to 8.4e-5 or better over the whole run in 8 beams.  In the other 4 they too differ
  after a disagreement: one of the old chain's own, which the script cannot see, or through
  channels that share a time sample (the spline detrender fits across frequency).

## Pirate's whole search of saved data

`pirate_frb cfrb offline_dedisperser` searches one or more beams with pirate
(`ChimeOfflineDedisperser`): decode, the RFI chain and the mask filler (`ChimePreDedisperser`),
then `ChimeDedisperser` with static peak-finding weights, or with `--weights running` bonsai's
running estimator (`ChimeRunningWeights`, updated every block, with its trigger mask), into one
run directory per beam that `ChimeOfflineRun` reads:

    python -m pirate_frb cfrb offline_dedisperser <acqdir> ... --outdir DIR [--config YML]
            [--rfi YML] [--seed N] [--weights static|running] [--no-prelude] [--max-blocks N]
            [--no-rfimask] [-g GPU] [-v]

    # e.g. all twelve beams of B0458+46, without and with subbands:
    #   python -m pirate_frb cfrb offline_dedisperser /scratch/tweiss_rfi/frb_B0458+46_2026-07-08-10-56/beam_* \
    #       --outdir /scratch/pirate_runs/frb_B0458+46_2026-07-08-10-56/nosb
    #   ... --config configs/chimefrb/dedisperser_sb.yml --outdir .../sb
    #   ... --weights running --outdir .../running/nosb
    #   ... --weights running --no-prelude --outdir .../running_noprelude/nosb

The files are chosen as `02-run-oldpipe.py` chooses them (`acquisition.select_files()`), so
pirate's block k is the old pipeline's chunk k.  The defaults are `dedisperser_nosb.yml`, the
production RFI chain (`rfi_21_03_07.yml`), the prescale 1e-4, and bonsai's production mask
filler.  Before the data, the front end is fed a time-reversed prelude (the data's first
min(T, 800 s), played backwards), so that the filler's slow weights have settled when the
data start; from the filler's state during the prelude come each channel's noise variance and
the static weights.  Running weights use the prelude too, by default; `--no-prelude` (running
weights only) starts the whole search from zero at the first data block, as bonsai did.  With
running weights the run directory keeps `out_max` unmasked and adds the trigger mask and the
estimator's state per block (`ChimeOfflineRun.out_max()` applies the mask), and the manifest
the percentage of trigger cells the mask zeroes after the burn-in
(`ChimeOfflineRun.trigger_mask_percentage()`, also printed in the summary line).  Every run
also saves the RFI chain's mask of each data file, `rfimask.npy`, bit-packed as in the files and
as in the old pipeline's `rfimask.npy`, so the two chains' masks compare byte for byte
(`ChimeOfflineRun.rfimask()`; 100 MB per beam; `--no-rfimask` leaves it out; runs made before
2026-12-13 do not have it).  The class docstrings have the details.  A beam takes about 17 s
(7 s of prelude, 8-9 s of data: about 90x faster than real time) and 7 GB of GPU memory (8 GB
with subbands), and writes 1.35 GB, almost all of it triggers.

`04-check-offline.py` checks such runs (`--help` and its docstring have the details):

    misc/chimefrb/04-check-offline.py noise RUNDIR --outdir DIR [--weights running]   # noise reference
    misc/chimefrb/04-check-offline.py modes RUNDIR ... --static STATICDIR   # running vs static
    misc/chimefrb/04-check-offline.py prelude RUNDIR ... [--oldpipe OLDDIR]   # masks, W_f
    misc/chimefrb/04-check-offline.py norm RUNDIR ... [--full]      # the variance of the SNR
    misc/chimefrb/04-check-offline.py hist RUNDIR ... --noise NOISEDIR --oldpipe OLDDIR
    misc/chimefrb/04-check-offline.py pulsar RUNDIR ... --oldpipe OLDDIR
    misc/chimefrb/04-check-offline.py startup RUNDIR ... [--oldpipe OLDDIR]   # running weights
    misc/chimefrb/04-check-offline.py cost RUNDIR ...

`norm`, `hist`, `pulsar`, `startup` and `cost` take runs of several modes at once (e.g.
`$R/nosb/beam_* $R/running/nosb/beam_*`) and put the modes side by side.

**Results** on B0458+46 (2026-12-07; the twelve beams, both configs; the old pipeline's runs in
`/scratch/oldpipe_runs/frb_B0458+46_2026-07-08-10-56_masks`):

- The prelude: its masks differ from the (reversed) saved ones in 42 of 2340 blocks, the data's
  in 43, 38 of them mirror images of each other (threshold decisions; the old chain's own
  masks, now in the runs' `rfimask.npy`, differ from the saved ones in 28 blocks, 20 of them
  blocks where pirate's do too); the filler's W_f at the junction matches W_f at the end of the data to 0.02 in 90%
  of the live channels.
- On noise with a run's sigma_f^2 and weights, the variance of the SNR is the exact expected
  fraction (0.998 to 1.000) to within its statistical error in every weight element.
- On the real data, the variance of the SNR is about 1 for the narrowest profile, and falls
  with the profile's width, to about 0.78 for the widest at every DM (0.61 below DM 200).
- The pulsar is the global maximum in beams 2121 (SNR 17.2, DM 41.75, at 67 s, before bonsai's
  startup) and 3121 (16.8, DM 41.96, at 232 s, the pulse that is bonsai's maximum too).  In
  most other beams the global maximum is the broadband event at 345-357 s, at SNR 8-30 (bonsai:
  7-13). The event is wide after dedispersion, and bonsai's trees for wide pulses are still
  starting up then (see the results with running weights below).

**Results with running weights** (the same beams and configs, `--weights running`, with and
without the prelude; `/scratch/pirate_runs/frb_B0458+46_2026-07-08-10-56/{running,running_noprelude}`):

- A running and a static run of the same beam, both with the prelude, have identical front ends,
  and their `nmsq` differ exactly by the squared ratio of their weights, to float32 rounding
  (`modes`, all 24 pairs).
- The variance of the SNR is 0.99-1.01 at every DM and profile (1.04 for the wide profiles below
  DM 414), where the static weights gave 0.78 for the widest profile.
- Startup: each DM bin gets its first weights 4 blocks after its first prediction, 24-52 s in
  tree 0 to 165-278 s in tree 3; without the prelude, 260-300 s and 440-590 s (bonsai: 93-125 s
  and 511-592 s).
- With the prelude, the trigger mask masks only the startup without subbands; with half-bands,
  also up to 4% of the rows in the beams with the strongest events. Without the prelude it also
  masks most of the strongest event (349-354 s): the mask filler's weights are still rising, and
  together with the event they move the predicted variance past the 20% threshold.
- The trigger mask after the burn-in (`manifest['trigger_mask_percentage']` of both codes' runs;
  each DM row counted from its first live trigger on), as a percentage of coarse trigger cells
  over the 12 beams: without subbands 0.00 with the prelude and 0.73 without; with half-bands
  0.79 and 1.52; bonsai 0.89 (cells where either spectral-index trial is masked; 1.29 per
  trial). From 500 s on (`trigger_mask_percentage(tmin=500)`), when every tree of both codes is
  running and the RFI events are over, at most 0.03 in any of them.
- Tree-0 triggers above 6 per hour in the 10 beams without the pulsar: without subbands 163000,
  against 116000 with static weights (outside 340-390 s, 12600 against 4100); with half-bands
  165000 against 293000 (52700 against 24800). The running weights of the wide profiles are
  larger than the static ones, which explains the rise without subbands.
- The strongest event reaches SNR 33 in beam 2123, against 11.5 in bonsai. It is undispersed, so
  dedispersion turns it into a long pulse, best matched by pirate's widest profiles (31-47 ms);
  bonsai's trees for widths above 8 ms are still starting up then. Limited to the widths of
  bonsai's tree 0, pirate gives 12.5. Bonsai's trigger counts are not comparable with pirate's
  (see `04-check-offline.py hist`).
- The pulsar is the global maximum in beams 2121 (SNR 17.58, at 67 s) and 3121 (18.41), with the
  prelude. Without it, its brightest pulses come before the startup ends, and it is not.
- A running run takes 18 s per beam without subbands (22 s with), of which the estimator 2.6 ms
  per block (3.3 ms).

## Comparing pirate with the old pipeline

`05-compare-oldpipe.py` compares two sets of runs of the same files, beam by beam: pirate's
(`pirate_frb cfrb offline_dedisperser`) against the old pipeline's (`02-run-oldpipe.py`), or two
runs of one code, which measures the floor (both codes fill masked samples with random numbers).
Each run's coarse triggers are first reduced to a common grid of 6.47 DM x 126 ms cells, into
which every coarse cell of either code nests. The script's docstring defines every statistic;
`--help` prints it.

    S=misc/chimefrb/05-compare-oldpipe.py
    R=/scratch/pirate_runs/frb_B0458+46_2026-07-08-10-56
    O=/scratch/oldpipe_runs/frb_B0458+46_2026-07-08-10-56     # stage 6's run; ${O}_masks is stage 8's
    F="--floor $O ${O}_masks --floor $R/running/sb $R/running_seed1/sb"

    $S grid $R/running/sb $R/running_seed1/sb ... $O ${O}_masks --cache $R/compare   # in parallel
    $S selfcheck $R/running/sb ... --cache $R/compare
    $S floor $O ${O}_masks --cache $R/compare
    $S floor $R/running/sb $R/running_seed1/sb --label ${O}_masks --cache $R/compare
    $S cells $R/running/sb ${O}_masks --cache $R/compare
    $S events $R/running/sb ${O}_masks $F --cache $R/compare --csv DIR
    $S pulsar $R/running/sb ${O}_masks --dm 42.2 --period 0.638565 --beams beam_2121 beam_3121 $F
    $S startup $R/running_noprelude/nosb ${O}_masks
    $S weights $R/running/nosb ${O}_masks --windows 110-140 340-390 470-480 $F

The grids are cached under `--cache` (100 MB per run; 8 GB for the 84 runs of B0458+46 below),
and built in 2-5 s per run. The comparison code is kept out of `pirate_frb`.

**The runs**: pirate's runs of the previous section, plus `$R/running_seed1/sb` (running weights
with the prelude, subbands, the mask filler's seed 1), for the floor; and one beam of a second
acquisition, B0037+56 (beam 3146, 299 blocks, 20 minutes): the old pipeline twice,
`/scratch/oldpipe_runs/frb_B0037+56_down3_2026-05-22-09-26{,_rerun}`, and pirate's
`running/{nosb,sb}`, `running_noprelude/{nosb,sb}` and `running_seed1/sb` under
`/scratch/pirate_runs/frb_B0037+56_down3_2026-05-22-09-26`.

**Results** (2026-12-13; pirate with running weights and the prelude against stage 8's old
runs; `sb`, the subband config, is the reference, as its half-bands are pirate's counterpart of
bonsai's spectral-index trials; `nosb` beside it):

- Self-checks pass on all 91 runs: each grid keeps its run's largest trigger, a run compared with
  itself matches every event, and the masked fractions reproduce the manifests'.
- The floors, on B0458+46. Two runs of one code differ by 5-9% rms in the grid cells (old
  pipeline; pirate 6-10%), and match only 74-88% of their events: an event near the threshold in one run is often
  just below it in the other. The 95th percentile of the SNR difference of matched events is 1.1-1.6
  for the old pipeline and 2.1-2.4 for pirate (most events are in the strong RFI bursts), and of
  the weights' normalized ratio (`weights`) 0.16% and 0.39%. The mask filler's state is identical
  in the two runs of every beam, in both codes.
- The two codes search the same widths at every DM (pirate's profiles have the shapes and widths of
  bonsai's five trees' profiles together, up to 48 samples effective, 47 ms), but pirate searches
  all of them from the start, while bonsai's trees for wide pulses start up only after 380-500 s
  on these acquisitions. Most differences follow from that. Where all of bonsai's trees are running,
  the grid cells agree to a median ratio of 1.01-1.02 (`sb`; 0.94-0.96 without subbands, where
  bonsai's two spectral-index trials give it more trials per cell), rms 8-15%, correlation
  0.58-0.75 (floors: 0.78-0.88).
- Events on B0458+46 (12 beams, 2.6 h), at thresholds 7, 8.5 (CHIME's production threshold) and
  10. Without subbands, pirate finds 261 of bonsai's 277 events at 7, 85 of 88 at 8.5 and all 24
  at 10; the rest are within the floor. Pirate has 4-12 times as many (1258, 458, 284), mostly
  before bonsai's tree for their width is running, in the broadband RFI events at 110-140 s and
  340-390 s. Where bonsai is fully running, pirate has 90, 14 and 7 events; all but 5 are matched
  or within the floor, and the matched ones are 1.04 times bonsai's value (median, at 7). The 5
  are in the 470-480 s event, won by pirate's widest profile at 1.4-1.6 times bonsai's maximum
  nearby (from its tree 4 in most), with or without the prelude, while the weights agree to 1-3%; one is above 10 (12.4 against
  9.0 and 9.1 in the two old runs, beam 2123, DM 139).  They are the tail of a broad spread, not a
  separate effect: event by event, the two codes' values scatter by about 15% (their trials
  differ), and the events above 7 where bonsai is fully running reach 1.55 times bonsai's value
  in pirate's events and 1.38 times pirate's in bonsai's.  Bonsai's spectral-index trials cannot
  explain it: these events are from the run without subbands, where pirate has only the full
  band, and for any spectrum bonsai's two trials lose at most 7% against a flat sum. With subbands, pirate's trigger mask
  removes some of bonsai's events in the three beams with the strongest burst (153, 63 and 17
  at the three thresholds): it masks 13% of tree-0 cells at 340-390 s, bonsai 1.8%. Pirate's
  half-bands win 52, 28 and 10 events bonsai does not find. With subbands nothing is unexplained.
- The pulsar, B0458+46 (beams 2121 and 3121): the codes find the same 34 pulses where both are
  running, at 1.12 times bonsai's SNR without subbands and 1.19 with them (medians; the floors
  1.00 with 2.5% scatter). Early in the run only bonsai's tree 0 is running, which does not
  search the widths that win in pirate (6-24 ms), and beam 2121's ratio is higher (1.20). The
  winning DM cell agrees in 27 of 34 pulses, the time cell within one in 32. Pirate's decoded
  DM is 0.22-0.35 below the catalogue's 42.2. In beam 2121, pirate finds 43 pulses before
  bonsai's startup (97 s), the brightest at SNR 17.6.
- Startup, per DM (`startup`): without the prelude, pirate starts later than bonsai by 173-181 s
  in its tree 0 and 83-97 s in tree 1, and at about the same time in trees 2 and 3 (-16 to +30
  s); with the prelude, earlier by 56-69 s, 157-179 s, 274-302 s and 230-276 s.
- Weights, chunk by chunk (`weights`, without subbands): the ratio of pirate's to bonsai's,
  over its 85-s running median, scatters by 0.5-3% rms (95th percentile 1.1-6.3%, against 0.16%
  and 0.39% for two runs of one code) after both have started; up to 8% rms at 110-140 s and 12%
  at 340-390 s, in the RFI bursts.
- B0037+56: the pulsar is not detected in beam 3146 by either code (no periodicity near 1.118 s
  at DM 92.5). Pirate finds 79 of bonsai's 80 events at 7, and all of them at 8.5 and 10; pirate's
  other events all come before bonsai is fully running. Startup as on B0458+46.

## Spot checks

See `spot_checks/README.md`.  They run against the `oldpipe/` this file tells you how
to build.
