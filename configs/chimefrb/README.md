# configs/chimefrb/

The CHIME pipelines: searches of saved CHIME data with pirate's code (`pirate_frb.chimefrb`, which has the ports of the
old search, and `pirate_frb.vibe_coded`, which has the other transforms; both are built on `pirate_frb.pipeline`). All files here are written and
edited by hand. Nothing generates them. This page says what each file is, how it was made, and what to do when something
changes.

Contents: how the files fit together; the files, one by one; what must be changed together; what to run after a change;
older names.

## How the files fit together

A pipeline is a list of steps ("transforms") that process the data on the GPU, one chunk of 4 seconds after another. Three
yaml files describe it:

| kind | what it has | files |
|---|---|---|
| **pipeline file** | the list of transforms, the length of a chunk, the splines of the detrender, the random seed | `pipeline_*.yml` |
| **rfi file** | the RFI removal: a long list of clippers, kept in a file of its own | `rfi_*.yml` |
| **dedispersion file** | the dedisperser's configuration: trees, frequency subbands, sample length | `dedisperser_*.yml` |

The pipeline file includes the rfi file: in its list of transforms, `include: rfi_21_03_07_nested_box.yml` stands for the contents of that
file, an `RfiMaskPipeline`. The filename is relative to the pipeline file. (This works for any transform.) The next entry, `RfiMaskExtractor`, copies the
RFI mask at this point, for `run_acq`, which saves it in `rfimask.npy`, and for `reproduce_rfimask`. The pipeline file doesn't mention
the dedispersion file, which is given on the command line. The transforms that need it get it automatically.

```
pipeline file                          rfi file
  include                <-----------    RfiMaskPipeline: bad channels, clippers, ...
  RfiMaskExtractor
  variance estimation, detrender
  weights                <-----------  dedispersion file (--dedispersion)
  PipelineDedisperser    <-----------
```

A **chunk** is the pipeline's unit of time: `nt_unpadded` new samples, which must be the same number as `time_samples_per_chunk` in the
dedispersion file (4096 samples, or 4 data files). The transforms also see the `nt_postpadding` samples after the chunk, as
context. This "postpadding" is not a part of the chunk: it comes again at the start of the next one.

To search a directory of data files:

```
pirate_frb cfrb run_acq configs/chimefrb/pipeline_fake_bonsai.yml ACQDIR --outdir OUTDIR \
    --dedispersion configs/chimefrb/dedisperser_nosb.yml
```

- To use another rfi file, make a copy of the pipeline file, and change the line with `include`.
- `--seed N` overrides the seed. (`pipeline_aspirational.yml` has none, since it draws no random numbers.)
- The pipeline, with all its transforms, and the dedispersion config are stored in the results (`manifest.json` and `snrmap.asdf`), so a run
  always says what it was made with. (`inputs.pipeline_yaml` in the manifest, written to a file, is a pipeline file.)

Each transform is a python or C++ class, and `class_name` is its name. The other keys of an entry are the parameters. All of
them are required, and unknown ones are refused. What they mean is in the docstring of the class, e.g.
`python -c "import pirate_frb.vibe_coded as v; help(v.GpuNestedBoxClipper)"`. The rules for the pipeline file itself are in the
docstring of `Pipeline`.

**Which one should I use?** There are three kinds of pipelines. They differ in how they find the weights that turn the dedispersed data
into signal-to-noise ratios:

- **fake-bonsai** measures the variance of the output, in the last few chunks. ("Bonsai" is the CHIME search code of 2018, and this is its
  method.) Use `pipeline_fake_bonsai.yml`, with `dedisperser_nosb.yml` (no frequency subbands) or `dedisperser_sb.yml` (with subbands).
  The two others of this kind are for comparisons.
- **cautious** predicts it from the noise of the channels, which it brings to values of its own choice. It also works with
  `dedisperser_sb2_et_wt64.yml`, which has more subbands, and early triggers. It is newer, and was tested on less data (see below).
- **aspirational** also predicts it, but doesn't change the noise of the channels. Each channel is weighted by the inverse of its noise
  variance, and masked samples are not filled with noise. Use it with `dedisperser_sb2_et_wt16.yml`. It is the newest.

| pipeline file | detrending and mask filling | included rfi file |
|---|---|---|
| `pipeline_fake_bonsai.yml` | one transform, `MaskFillingJointDetrender` | `rfi_21_03_07_nested_box.yml` |
| `pipeline_fake_bonsai_joint_detrender.yml` | `JointDetrender`, then `BonsaiMaskFiller` | `rfi_21_03_07_nested_box.yml` |
| `pipeline_fake_bonsai_original.yml` | as in the old CHIME search | `rfi_21_03_07_original.yml` |
| `pipeline_cautious.yml` | `IntensityVarianceEstimator`, then `CautiousDetrender` | `rfi_21_03_07_nested_box.yml` |
| `pipeline_aspirational.yml` | `IntensityVarianceEstimator`, `AspirationalDataWeights`, then `JointDetrender` with weights. No mask filling | `rfi_21_03_07_nested_box.yml` |

## The files, one by one

### `rfi_21_03_07_original.yml`

**What it is.** The RFI removal that the CHIME search ran on 2021-03-07: a list of bad channels, 6 rounds of 9 clippers, two
detrenders, and 6 more rounds of 9 clippers.

**When to use it.** To reproduce the RFI masks that CHIME saved in its data files (`pirate_frb cfrb reproduce_rfimask ACQDIR
configs/chimefrb/pipeline_fake_bonsai_original.yml`), or for a search as close as possible to the old one.

**How to create it.** It is a conversion of the json file that the old search used. The command needs a GPU, to check that the result
can run:

```
pirate_frb cfrb json2yaml -w 130 \
    misc/chimefrb/configs/21-03-07-low-latency-uniform-badchannel-mask-noplot.json > new_file.yml
```

Then write a comment at the top that says what the file is, and keep the first line, which has the command. Don't edit
anything else: if this file changes, it is no longer the original. The test below checks this: it does the conversion again, and
compares the two, without the comments.

The command prints messages to the terminal, which are expected. It skips some parts of the json file, which don't change the
data (`chime_slow_pulsar_writer`, and every `mask_counter` except the last one, which becomes the `RfiMaskExtractor`). And it leaves out
the `RfiMaskExtractor` and the two detrenders after the RFI removal, since they belong in a pipeline file: they are in
`pipeline_fake_bonsai_original.yml`.

The rules of the conversion are in `pirate_frb/chimefrb/pipeline_yaml_from_legacy_json.py`, which is the only code that knows the old
format. It can convert other json files of the old search too, if they have the same kinds of transforms.

### `rfi_21_03_07_nested_box.yml`

**What it is.** The same bad channels and the same 108 clippers, with another detrender between them, and four more clippers at
the end. These find RFI that is too weak for single samples, such as digital TV. `notes/vibe_coded.md` (search for `GpuNestedBoxClipper`)
says how they were tested, and what they cost: some bright pulses, and most of the signal of the pulsar B0329+54.

**When to use it.** By default. It needs a pipeline with a postpadding of at least 512 samples, which in practice means
`nt_postpadding: 1024` (see "What must be changed together").

**How to create it.** Start from a copy of `rfi_21_03_07_original.yml`.

1. In the middle of the list, between the clippers with `two_pass: true` and those with `two_pass: false`, there are two
   detrenders: a `GpuPolynomialDetrender`, followed by a `GpuSplineDetrender`. Replace the two lines by this one:

   ```
   - {class_name: JointDetrender, weights: null}
   ```

   It fits smooth splines in time and in frequency together, where the two old detrenders work one after the other. The splines are
   not in this file. They are given at the root of the pipeline file, for all detrenders of the pipeline, and are
   chosen to remove nearly the same signals as the old ones:

   - `detrender_nt_node: 512`, the distance between the nodes of the splines in time, in samples. A slow variation in time is then
     suppressed by half (in power) at the same frequency as by the old polynomials (degree 4, on 1024 samples), within 1%.
   - `detrender_nfreq_intervals: 6`: the splines in frequency are those of the old spline detrender (`nbins: 6`).

   The parameter in the file:

   - `weights: null`: all good samples count the same.

2. At the end of the list, add four lines, in this order:

   ```
   - {class_name: GpuNestedBoxClipper, outer: [16, 16], inner: [16, 1], sigma: 4.5, lags: null, memory: [60.0, 0.003]}
   - {class_name: GpuNestedBoxClipper, outer: [64, 64], inner: [64, 4], sigma: 4.5, lags: null, memory: [60.0, 0.003]}
   - {class_name: GpuNestedBoxClipper, outer: [16, 1024], inner: [4, 64], sigma: 7.0, lags: null, memory: null}
   - {class_name: GpuNestedBoxClipper, outer: [16, 1024], inner: [4, 4], sigma: 4.5, lags: [3, 12], memory: null}
   ```

   Each one masks boxes of `outer` channels and samples, if the sums over the `inner` boxes don't look like independent noise. Here,
   a channel is one of the 1024 channels of the RFI mask.

   - The first two have small boxes, for broadband RFI, and for short bursts that come back. With `memory`, a box is only masked if RFI
     was found repeatedly in this part of the band, over about 60 seconds. This spares single bright pulses.
   - The other two have boxes of 1 second. The third has a high threshold, and also sees an increase of the noise. The fourth has a
     lower threshold, and `lags`, so that a pulse of up to 9 samples contributes nothing.
   - The settings were chosen on 6.8 hours of data (one beam), and tested on 8.4 others. The boxes with `memory` go first, since that is how
     they were tested.

3. Write a new comment at the top.

### `pipeline_fake_bonsai.yml`

**What it is.** The newest of the fake-bonsai pipelines.

**How to create it.** The format is easiest to see in the file. The numbers come from the following places.

| entry | parameter | where the value comes from |
|---|---|---|
| root | `nt_unpadded: 4096` | the chunk of the old search: its clippers work on 4096 samples |
| | `nt_postpadding: 1024` | see "What must be changed together" |
| | `detrender_nt_node: 512`, `detrender_nfreq_intervals: 6` | the splines of the `MaskFillingJointDetrender` and of the `JointDetrender` in the rfi file. See `rfi_21_03_07_nested_box.yml` for the reasons |
| | `seed: 137` | arbitrary, but not 0. It selects the noise that replaces masked samples |
| `MaskFillingJointDetrender` | `variance_timescale: 200.0`, `reweighting_timescale: 400.0` | bonsai's production config (`bonsai_production_fixed_coarse_graining_hybrid_0.8_0.015.txt` in `misc/chimefrb/configs/`), in seconds |
| | `mask_fill_variance_floor: 0.02` | keeps a nearly dead channel from dominating a fit. Below about 0.003, some fits don't converge |
| `BonsaiSnrmapWeights` | `nfreq_bins: 16`, `nbins: 8` | bonsai's defaults, which the production config uses |
| `PipelineDedisperser` | `unweighted_dd_variance: true` | required by `BonsaiSnrmapWeights` |

With `unweighted_dd_variance: true`, the dedisperser also measures the variance of its output, before the weights are applied. All our
pipelines do this, for two reasons. `BonsaiSnrmapWeights` computes the weights from it. And in every pipeline, `run_acq` uses it to check the
weights: `nmsq_tree<i>.npy` in the run directory is the measured variance divided by the one that the weights were made for, so it is 1 if
the weights are right. It costs time and GPU memory. `notes/vibe_coded.md` says how much (search for `unweighted_dd_variance: true`).

A trap: `variance_timescale` is not an averaging time of 200 seconds. Bonsai converts it, with the sample length dt, to
200^(2/3) * dt^(1/3) = 3.4 seconds, and so does pirate.

### `pipeline_fake_bonsai_joint_detrender.yml`

**What it is.** The same, with detrending and mask filling in two separate steps. The noise that replaces masked samples is then not
detrended, so the variance of the output depends a little on how much is masked.

**When to use it.** To see what `MaskFillingJointDetrender` changes.

**How to create it.** Start from `pipeline_fake_bonsai.yml`, and replace the `MaskFillingJointDetrender` by two transforms: a
`JointDetrender` with the parameters of the one in the rfi file, and a `BonsaiMaskFiller` with the two timescales. The parameter
`mask_fill_variance_floor` of `MaskFillingJointDetrender` has no counterpart.

### `pipeline_fake_bonsai_original.yml`

**What it is.** The pipeline that is closest to the old search. It is also the only one that gives exactly the same results
when it is run twice: the joint detrenders add up numbers in an order that varies.

**When to use it.** To compare pirate with the old search, or to check that a change of the code doesn't change the results.

**How to create it.** Start from `pipeline_fake_bonsai_joint_detrender.yml`.

1. The default rfi file is `rfi_21_03_07_original.yml`.
2. `nt_postpadding: 0`, since the old search had none.
3. Replace the `JointDetrender` by the two detrenders that `json2yaml` prints as "left out" (see above), besides the `RfiMaskExtractor`: a `GpuPolynomialDetrender`,
   then a `GpuSplineDetrender`.

The old json file has no mask filler and no weights, since these were steps of bonsai.

### `pipeline_cautious.yml`

**What it is.** A pipeline whose weights are predicted, not measured. The theory is in `notes/tex_sections/introduction.tex`,
`notes/tex_sections/variance_estimation.tex` and `notes/tex_sections/cautious_variance_map.tex`. After the RFI removal:

1. `IntensityVarianceEstimator` estimates the noise variance V of every channel from the data within 0.8 seconds, so that V can follow a
   sudden change. V = 0 means that the data should not be used: they are masked, or V can't be trusted, or the channel is dead.
2. `CautiousDetrender` subtracts a smooth baseline, fills masked samples and dead channels with noise, and scales every channel to a
   variance `N_out` that changes slowly in time, over about 8 seconds. Then it detrends once more, with equal weights in all channels.
3. `CautiousSnrmapWeights` computes the variance of each dedispersed output from `N_out`. This is possible since the last detrender is always
   the same linear operation.

So the weights don't depend on the output. They are right from the first complete dispersion sweep on, and they follow changes of the noise
within a second.

**When to use it.** With 16 subbands and early triggers, or to compare with fake-bonsai. In the run directory, `nmsq_tree<i>.npy` says
whether the weights are right: it is the measured variance divided by the predicted one. `pirate_frb cfrb show_run` prints its averages.
In 12 beams with 13 to 17 minutes of data each, and 16 subbands, the averages per DM range are within about 1% of 1 above DM 50. At DM 26 to 53, the
prediction is 2 to 3% too high, and at DM 13 to 26 about 5%, which costs a little sensitivity.

**What to know about it.** (1) In one beam with pulses of the pulsar B0458+46, the SNR is the same as with `pipeline_fake_bonsai.yml`, within 1% (median).
But the rms of the noise differs a little between the two pipelines. If the SNRs are divided by it, the cautious one is 2 to 3% lower. This is the only comparison of bursts with fake-bonsai so far. (2) A channel with a low gain looks like a channel with little noise, and gets a large weight, although
it contributes little signal. If its noise variance is less than 1/10 of its neighbors', then it counts as dead. Above this, the weight is only limited by
`mask_fill_variance_floor`. (3) V follows the noise within about 0.8 seconds. RFI that the clippers don't find, and that is shorter,
is not completely in V. Then the weights are too large for a moment. (4) A very bright burst is noise, too: it raises V, and lowers its own weight.
In simulations with a width of 1 ms, 96% of the SNR are left at SNR 1000, and 77% at 3000. (If the burst only fills 100 MHz, 90% and 56%.) There is no loss up to
SNR 100.

**How to create it.** Start from `pipeline_fake_bonsai.yml`, and replace the transforms after the RFI removal. The numbers come from the
following places.

| entry | parameter | where the value comes from |
|---|---|---|
| root | everything | as in `pipeline_fake_bonsai.yml` |
| `IntensityVarianceEstimator` | `max_drift: 0.5` | a very bright source (10^4 K), in a null of the telescope's beam, changes the noise by at most this fraction per second |
| | `max_sigma: 0.15` | a compromise between data that are not used and errors of V |
| | `min_V_local: 0.1`, `min_V_band: 0.0003` | our choice. A channel with much less noise than its neighbors is dead. Healthy channels are not affected |
| `CautiousDetrender` | `n_out_timescale: 8.0` | our choice. `N_out` then falls by at most 22% in a second, however fast the mask changes |
| | `mask_fill_variance_floor: 0.02` | as in `pipeline_fake_bonsai.yml`. Limits `N_out` to 50 times the typical value, in channels with little noise. Without it, a block of dead channels that is wider than 12.5 MHz would get a large weight |
| | `spectral_index: -1.0` | our choice, in favor of bursts that are brighter at low frequencies. 0 is no assumption about the spectrum |
| `CautiousSnrmapWeights` | `guard: true` | raises the predicted variance if few channels have most of the noise, since the approximation could then be too low |
| | `dm_min: 13.0` | at lower DMs, the prediction is inaccurate, and most of what is found is RFI |
| | `channel_correlation` | measured in one beam. A property of CHIME's channelizer: neighboring coarse channels overlap |
| `PipelineDedisperser` | `unweighted_dd_variance: true` | only for the check in the run directory. `false` saves time and GPU memory |

### `pipeline_aspirational.yml`

**What it is.** A pipeline that gives every channel the weight 1/(noise variance), at every moment, and predicts the peak finder's weights
from the same variances. After the RFI removal:

1. `IntensityVarianceEstimator` estimates the noise variance V of every channel, as in the cautious pipeline.
2. `AspirationalDataWeights` computes the weight W = 1/V, times a power of the frequency. Where V = 0, W is 0.
3. `JointDetrender` subtracts a smooth baseline, fitted with the weights W, and multiplies by W (`weights: W`). Masked samples become 0.
4. `AspirationalSnrmapWeights` adds up the noise along each dispersion sweep, and takes into account how much of it the detrender has removed.

Before the dedisperser, only two things are remembered for more than about a second: the noise along the dispersion sweep (up to 4.4
minutes), and what two clippers in the rfi file have flagged (about a minute). There are no random numbers.

**When to use it.** With its default files. As in the cautious pipeline, `nmsq_tree<i>.npy` in the run directory says whether the weights are
right (1 = yes). In 3 beams with 12 to 17 minutes of data each, the averages per DM range are 0 to 2.5% below 1 above DM 52, and 1 to 3% at
DM 26 to 52. At DM 0 to 26, they are 6 to 8% below 1: the predicted noise is too high there, which costs a little sensitivity.
In tests with artificial masks, which removed half of the data in gaps of up to a few seconds and in many channels at once, the measured rms was
9 to 39% below the predicted one.

**How to create it.** Start from `pipeline_cautious.yml`, and replace the two transforms before the dedisperser
by three others. The numbers come from the following places.

| entry | parameter | where the value comes from |
|---|---|---|
| root | everything | as in `pipeline_fake_bonsai.yml`, but no `seed` |
| `IntensityVarianceEstimator` | everything | as in `pipeline_cautious.yml` |
| `AspirationalDataWeights` | `spectral_index: -1.0` | our choice, as in the cautious pipeline |
| `AspirationalSnrmapWeights` | `min_neff: 0.1` | our choice. If the noise of an output comes from very few channels, then it is not searched |
| | `channel_correlation` | as in `pipeline_cautious.yml` |
| | `typical_noise` | a file in `pirate_frb/vibe_coded/data/`. Its array `description` says how it was made |
| `PipelineDedisperser` | `unweighted_dd_variance: true` | as in `pipeline_cautious.yml` |

### `dedisperser_nosb.yml` and `dedisperser_sb.yml`

**What they are.** Dedispersion configs, in the format of `configs/dedispersion/`, with the trees of
`configs/dedispersion/chime.yml`. `nosb` has no frequency subbands. `sb` has three overlapping half-bands plus the full band.

**How to create them.** From `configs/dedispersion/chime.yml`. Every field that differs has a comment that says why. The two files only
differ in `frequency_subband_counts`.

### `dedisperser_sb2_et_wt64.yml`

**What it is.** A dedispersion config with 16 frequency subbands, which overlap and have different widths, and with early
triggers: the trees and subbands of `configs/dedispersion/chime_sb2_et.yml`. An early trigger is an additional tree that only
uses the upper part of the band, so that a pulse with a high DM is found before it reaches the lowest frequencies. There are 10
trees instead of 4, and the dedisperser needs 8.4 GB of GPU memory instead of 6 to 8.

**When to use it.** With `pipeline_cautious.yml`. The `pipeline_fake_bonsai*.yml` don't work with this file, since `BonsaiSnrmapWeights`
can't handle early triggers, and says so.

**How to create it.** From `configs/dedispersion/chime_sb2_et.yml`. Every field that differs has a comment that says why. The name
says how fine the grid of the peak finder's weights is: `wt64` means one weight per 64 trial DMs. In time, there is one weight per 512
input samples, in every tree. (A finer grid needs another file, not another value here.)

### `dedisperser_sb2_et_wt16.yml`

**What it is.** The same, with one weight per 16 trial DMs. At low DM, the noise that a detrender removes changes quickly with DM.

**When to use it.** With `pipeline_aspirational.yml`, whose default it is. It doesn't work with the other pipelines: `CautiousSnrmapWeights`
needs one weight per 64 trial DMs, and says so.

**How to create it.** From `dedisperser_sb2_et_wt64.yml`: change `wt_dm_downsampling` in all four lines.

## The prelude

At the start of a run, some transforms need time to settle. So `run_acq` first plays the beginning of the data backwards, for twice the time that the
slowest transform needs. The results of this "prelude" are not written. But it is dedispersed like the data, so that a pulse at high DM can be
found in the first minutes. (Its dispersion sweep can reach back to before the data.) Its length is not a parameter in the files, since every transform computes its own
time from its other parameters (`PipelineTransform.prelude_timescale`). The slowest transforms are:

- In the three fake-bonsai pipelines, the one that fills the mask: its weights take the time `reweighting_timescale`, 400 seconds, to settle.
- In the other two, two clippers in `rfi_21_03_07_nested_box.yml`, with `memory: [60.0, 0.003]`: 60 seconds.

`run_acq --no-prelude` starts without it.

## What must be changed together

- **The bad channels and the 108 clippers** are the same in both rfi files, and the test below checks that they are the same in all
  files `rfi_21_03_07_*.yml`. The date in the name says that these are CHIME's settings of that day. For other settings, e.g. those of today's
  telescope, make a new file with another name.
- **`nt_postpadding`** must be a multiple of the 1024 samples in a data file, and at most `nt_unpadded`. With a joint detrender, in the
  pipeline file OR in the rfi file, it must also be a multiple of `detrender_nt_node`, and not 0.
- **`nt_unpadded`** must be `time_samples_per_chunk` of the dedispersion file (this is checked). Each clipper works on one chunk (and its
  postpadding), so another value changes the RFI removal.
- **`unweighted_dd_variance`** must be true if there is a `BonsaiSnrmapWeights` (this is checked). And if it is true, then
  `wt_time_downsampling` in the dedispersion file must be at least 32 for all trees (also checked).
- **`nbins`** of `BonsaiSnrmapWeights` is limited by `wt_dm_downsampling` in the dedispersion file: each DM bin of each tree must hold at least
  one cell of the peak finder's weights (this is checked).
- **`detrender_nt_node` and `detrender_nfreq_intervals`** are given once, at the root of the pipeline file, and all transforms get them,
  also the detrender in the rfi file. So another value changes the RFI removal too.
- **`channel_correlation`** and the parameters of `IntensityVarianceEstimator` are the same in `pipeline_cautious.yml` and `pipeline_aspirational.yml`.
- **The three fake-bonsai pipelines** repeat the timescales, `nfreq_bins`, `nbins` and the splines' parameters. A change is normally meant for all
  three.
- **If a transform depends on a parameter of another one,** then it should be a key at the root of the pipeline file, like the splines and the
  seed, so that the two can't disagree. (This needs a new member of `PipelineTransform::Params`, see `notes/pipeline.md`.)
- **The sample length and the numbers of channels** are only in the dedispersion file (`time_sample_ms`, `zone_nfreq`, `zone_nfreq_coarse`).
  The RFI mask has one channel per coarse channel, so `zone_nfreq_coarse` must be the number of coarse channels in the data files (this is checked).
- **The GPU memory** of the three fake-bonsai pipelines is in `_CHAIN_NBYTES` in `pirate_frb/chimefrb/test_real_pipelines.py`. If a pipeline needs more
  after a change, and this is intended, change the numbers there. A new pipeline file can have an entry too, if it also ends in
  `BonsaiSnrmapWeights` and `PipelineDedisperser`. It doesn't need one.
- **A new dedispersion file, or new trees,** can need GPU kernels that are not compiled yet. The error message says which, and
  `makefile_helper.py` has the list. `pirate_frb/vibe_coded/test_chime_dedispersion_configs.py` has a copy of the four files.

If a transform gets a new parameter, all files with this transform need it. The test below names them. If the transform is from the old
search, then `pipeline_yaml_from_legacy_json.py` needs it too.

## What to run after a change

```
OMP_NUM_THREADS=8 pirate_frb test --cfrb -n 1         # about a minute, needs a GPU
```

This builds every pipeline here with every dedispersion file. Some combinations must be refused: `BonsaiSnrmapWeights` with early triggers,
`CautiousSnrmapWeights` with `dedisperser_sb2_et_wt16.yml`, and `AspirationalSnrmapWeights` with the two files without early triggers. The test also reads every rfi file, for chunks of 4096 samples and a postpadding of 1024. New
files are included without further changes. The test finds wrong or missing parameters, and what the list above says is checked. It
doesn't search any data. For that:

```
pirate_frb cfrb time_pipeline PIPELINE_YML --dedispersion DEDISPERSION_YML      # speed, on random data
pirate_frb cfrb run_acq ...                                                     # see above
pirate_frb cfrb show_run OUTDIR                                                 # looks at the results
pirate_frb cfrb compare_runs OUTDIR_1 OUTDIR_2                                  # e.g. before and after the change
```

## Older names

Notes and run directories from 2026 use the names 07, 07b, 07c and 07d. In terms of the files here:

| name | pipeline file | rfi file |
|---|---|---|
| 07 | `pipeline_fake_bonsai_original.yml` | `rfi_21_03_07_original.yml` |
| 07b | `pipeline_fake_bonsai_joint_detrender.yml` | `rfi_21_03_07_nested_box.yml` without the four `GpuNestedBoxClipper`s |
| 07c | `pipeline_fake_bonsai.yml` | `rfi_21_03_07_nested_box.yml` without the four `GpuNestedBoxClipper`s |
| 07d | `pipeline_fake_bonsai.yml` | `rfi_21_03_07_nested_box.yml` |

To get 07b or 07c, copy `rfi_21_03_07_nested_box.yml` and the pipeline file to files of your own, delete the four lines in the first, and include it in
the second.
