# The vibe_coded subpackage

`vibe_coded` is exploratory code for searching data with pipelines: new transforms. Most of it was written with an LLM, and not reviewed
line by line. [notes/pipeline.md](pipeline.md) is about the pipelines themselves, and the interface that every transform follows. Read it first.
[notes/chimefrb.md](chimefrb.md) is about the ports of the old CHIME search, and the programs that search CHIME's saved data.

**Which subpackage may use which.** `chimefrb` may use `vibe_coded`, and both may use the rest of pirate ("core"), which includes the subpackage
`pipeline`. Never the other way: `vibe_coded`
doesn't use `chimefrb`, and core uses neither. Three files are exceptions, since they connect everything:
`pirate_frb/__main__.py` (the command line), `pirate_frb/tests/coverage.py` (statistics of the random tests), and `pirate_frb/__init__.py`.

A yaml file can still name transforms of both subpackages, and the pipelines in `configs/chimefrb/` do. The reader finds a class by its
name, among those with the decorator `@register_transform`.

**Where the files are.** The C++ code is in namespace `pirate::vibe_coded`.

```
  include/pirate/vibe_coded/*.hpp
  src_lib/vibe_coded/*.cu
  src_pybind11/pirate_pybind11_vibe_coded.cpp
  pirate_frb/vibe_coded/*.py
```

One port is here too, since other code in this subpackage uses it: the kernel `GpuWrmsKernel`.

**Tests.** `pirate_frb test --vibe`. After a change, also run `pirate_frb test --cfrb`, since `chimefrb` is built on this subpackage.

## The globals of our pipelines

The globals of the pipelines in `configs/chimefrb/` (`i` is the tree). `ChimeRunWriter` writes the run directory:

| global | shape | created by | read by |
|---|---|---|---|
| `extracted_rfi_mask` | (1, nfreq_coarse, nt_unpadded/32) | `RfiMaskExtractor` | `chimefrb.get_file_masks()` |
| `V`, `W` | (1, nfreq, nt_padded/32) | the mask filler | `BonsaiSnrmapWeights`, `ChimeRunWriter` |
| `V` (cautious) | (1, nfreq, (nt_lookback + nt_padded)/32) | `IntensityVarianceEstimator` | `CautiousDetrender`, `ChimeRunWriter` |
| `N_out` (cautious) | (1, nfreq, nt_padded/32) | `CautiousDetrender` | `CautiousSnrmapWeights`, `ChimeRunWriter` |
| `V` (aspirational) | (1, nfreq, (nt_lookback + nt_padded)/32) | `IntensityVarianceEstimator` | `AspirationalDataWeights`, `AspirationalSnrmapWeights` |
| `W` (aspirational) | (1, nfreq, (nt_lookback + nt_padded)/32) | `AspirationalDataWeights` | `JointDetrender`, `AspirationalSnrmapWeights` |
| `snrmap_weights_{i}` | (1, ndm_wt, nt_wt, N, P) | `BonsaiSnrmapWeights`, `CautiousSnrmapWeights` or `AspirationalSnrmapWeights` | `ChimeDedisperser`, `ChimeRunWriter` |
| `trigger_mask_{i}` | (1, ndm_out) | `BonsaiSnrmapWeights` | `ChimeRunWriter` |
| `coarse_snr_{i}`, `argmax_token_{i}` | (1, ndm_out, nt_out) | `ChimeDedisperser` | `ChimeRunWriter` |
| `unweighted_dd_variance_{i}` (persistent) | (1, ndm_wt, nt_wt, N, P) | `ChimeDedisperser`, if asked | `BonsaiSnrmapWeights`, in the next chunk; `ChimeRunWriter` |

For four of them, `create_tree_arrays()` and `attach_tree_arrays()` know the shape, the dtype and the persistence for all trees: `snrmap_weights`, `coarse_snr`, `argmax_token` and
`unweighted_dd_variance`. A driver gets the arrays of all trees from `ctx.get_tree_arrays(name)`.

## RFI removal

### GpuNestedBoxClipper

`GpuNestedBoxClipper` (`include/pirate/vibe_coded/NestedBoxClipper.hpp`) is a clipper that is not
a port. The ported clippers look at single samples (possibly downsampled), or at the variance of
whole channels and time samples. Digital TV is too weak for that, but it fills a few MHz for a
second or more, and is coherent over tens of milliseconds, so the dedisperser adds it up. The
new clipper divides the (frequency, time) plane into overlapping "outer" boxes, each outer box
into "inner" boxes, and asks whether the sums of the inner boxes look like independent noise.
The significance has mean 0 and variance 1 for such noise, whatever the mask, so there is one
threshold, `sigma`, and nothing in it depends on the detrender or the dedisperser. But the data
must be detrended, so it goes after a detrender. Two options protect short pulses. With `lags`,
the significance comes from products of inner boxes at different times. A pulse that is too
short to be in two such boxes contributes nothing (the class docstring has the limit: it is a
bit less than the smallest lag). With `memory`, a box is masked only in a part of the band where
boxes have been flagged repeatedly, over about a minute. The numpy reference
`ReferenceNestedBoxClipper` defines the operation.

The rfi file [`configs/chimefrb/rfi_21_03_07_nested_box.yml`](../configs/chimefrb/rfi_21_03_07_nested_box.yml) has four of them, at its end. Two have small outer boxes and a memory, for broadband RFI and short bursts
that come back. The other two have outer boxes of 1 second: one without lags at a high
threshold, which also sees an increase of the noise, and one with lags of 12 to 48 samples at a
lower threshold, to which pulses of up to 9 samples contribute nothing. The settings were chosen
on 6.8 beam-hours of CHIME data, and then tested on 8.4 others, from the same two days
(2026-05-22 and 2026-07-08). There, the search has 54 events above 7 sigma (52 are expected from
noise) and none above 8. (This was measured with a python prototype of the clipper, whose masks
are the same, and with predicted peak-finding weights, not with bonsai's running estimator.) The four
boxes mask 2.5% of the data that are good after the rest of the chain.

Known costs: of bright simulated pulses in the first data set, 1 of 168 with a width of 1-3 ms
is lost, and 12 of 177 with 10-40 ms. And a very bright pulsar can switch on the memory by
itself: B0329+54 loses 72% of its signal-to-noise (median over pulses), four fainter pulsars at
most 5%. Things that matter if the chain is changed: without the overlap of the outer boxes,
several times more events are left; the boxes also work right after the chain's detrender, but
they mask more there; and before any detrender, an earlier version of the boxes masked 38% of
the data.

## Transforms with a joint spline fit

`JointFitTransform` is the base class of all
transforms that fit splines in time and in frequency together. One of them is `JointDetrender`, which just subtracts the
fit. `CautiousDetrender` is described below, and `MaskFillingJointDetrender` in
[notes/chimefrb.md](chimefrb.md). The docstring of the base class describes the fit, the rules for its arguments, and what a driver must know: the launches
must be consecutive chunks, and results are not reproducible bit for bit. If a fit fails, then the chunk and its postpadding
count as masked in this beam. A transform that changes the intensity then clears the RFI mask, too. But the saved RFI mask only
shows a failure in the RFI removal, since `RfiMaskExtractor` comes before the other transforms. The transform counts such fits, in the
pstate arrays `pa_failed_counts` and `pa_flag_counts`, and `ChimeRunReader.fits()` says in which chunks of a run they were.
A C++ transform makes its fits with the helper class `FitWindow` (`include/pirate/vibe_coded/JointSplineFit.hpp`), which also has the
rule for failed fits. The numpy version of all this is in `pirate_frb/vibe_coded/ReferenceJointSplineFit.py`. To try the fit on any
array, use `joint_spline_fit()`. `pirate_frb cfrb fit_cases` shows its errors, for RFI masks that cause numerical problems.

## The dedisperser

The dedisperser is `ChimeDedisperser` (`pirate_frb/vibe_coded/ChimeDedisperser.py`,
python), the last transform of a chain. It is a thin wrapper around `GpuDedisperser`, the dedisperser of the real-time
server. What the wrapper does:

  - It makes the `GpuDedisperser` when the context is constructed, and allocates its memory in `ctx.allocate()` (see "Memory" in [notes/pipeline.md](pipeline.md)). This memory (5 to 8 GB at CHIME's size) belongs to the
    transform, and is not a part of the context.
  - It passes the chunk to `GpuDedisperser.launch()`, without the postpadding, in place (`GpuTreeGriddingKernel` takes a frequency stride).
    The input is highest frequency first, as the mask filler writes it. Neither the intensity nor the mask is changed.
  - It takes the peak-finding weights from the globals `snrmap_weights_{i}`, and doesn't care which transform has created them: another
    way to compute weights is another transform.
  - The outputs are the globals `coarse_snr_{i}` and `argmax_token_{i}`, and optionally the variance of the output (see "The variance of the output" below).

The config must be float32, like the pipeline's intensity. A part of the ring buffer can be on the host (a small `max_gpu_clag`), but one
beam doesn't need this, so the files `configs/chimefrb/dedisperser_*.yml` keep all of it on the GPU. With several batches of beams, the `GpuDedisperser` has one
ring buffer for all of them, and orders the access to its own memory. Its rules for the order and the streams of the launches are the same as the chain's, and it gets the same
launches. So the wrapper only has to pass on the numbers of the chunk and the batch. The test, in `test --vibe` and by hand at CHIME size, runs the wrapper in a chain, with
postpadding, several batches and streams, and weights that change from launch to launch, and compares it with a `GpuDedisperser` that is called directly. The outputs agree bit for
bit. `GpuDedisperser` has its own test against `ReferenceDedisperser` (`test --dd`).

### The variance of the output

With `unweighted_dd_variance: true`, `ChimeDedisperser` also creates the globals
`unweighted_dd_variance_{i}`. They have the shape of the weights, and each element belongs to one weight. It is the mean of
x^2 over all trials that are multiplied by this weight, where x is the peak finder's output before it is
multiplied. For noise, x has mean zero, so this is its variance. All our pipelines measure it, for two reasons:

  - `BonsaiSnrmapWeights` computes the weights of the next chunk from it. (The other transforms that compute weights don't need it.)
  - `ChimeRunWriter` checks the weights with it, whichever transform has computed them. It multiplies each element by the square of
    its weight, and averages over the times in the chunk at which the weight is not 0. The result is the variance of the
    signal-to-noise ratio, which is 1 if the weights are right. It is stored in the run directory, as `nmsq_tree<i>.npy` ("normalized mean
    square").

The mean is over all time samples, although the peak finder evaluates a wide profile only at every 2nd, 4th or 8th sample. For noise,
this makes no difference on average. There is one restriction: `GpuPfSquare` works on blocks of 32 samples, so a weight must cover at
least 32 time samples of its tree. This number is `wt_time_downsampling` in the dedispersion config. If it is smaller, then the
initialization raises an exception.

`GpuDedisperser` computes the SNR maps with `CoalescedDdKernel2` in any case, so they don't depend on this option. For the variance, it runs
three more kernels for each tree: `GpuSbDedispersionKernel` (writes the dedispersed array), `GpuPfSquare`, and `GpuPfSquareAverager` (averages over the
rows that share a weight). (A test compares the result with its definition, in plain numpy.)

The cost of the dedisperser without and with this output, per chunk of 4096 samples (4.03 s of data), on an L40S:

| dedispersion file | without | with |
|---|---|---|
| `dedisperser_nosb.yml` | 7.4 ms, 5.3 GB | 13.8 ms, 6.3 GB |
| `dedisperser_sb.yml` | 8.2 ms, 5.3 GB | 22.2 ms, 7.5 GB |
| `dedisperser_sb2_et_wt64.yml` | 10.6 ms, 5.4 GB | 31.7 ms, 8.4 GB |
| `dedisperser_sb2_et_wt16.yml` | 10.7 ms, 5.4 GB | 31.9 ms, 8.5 GB |

## Weights that are predicted from the noise

In the fake-bonsai pipelines, the peak finder's weights come from `BonsaiSnrmapWeights`, a port (see [notes/chimefrb.md](chimefrb.md)). The transforms in this
section compute them in another way. They predict the variance of the dedispersed output from the noise of the channels, with a
variance map that includes the detrender in front of the dedisperser. (`pirate_frb.varmap` has the variance map without a detrender.)

### The cautious pipeline

The pipeline [`configs/chimefrb/pipeline_cautious.yml`](../configs/chimefrb/pipeline_cautious.yml) has no mask filler and
no `BonsaiSnrmapWeights`. In place of them, it has three transforms that are not
ports. The theory is in `notes/tex_sections/introduction.tex`, `notes/tex_sections/variance_estimation.tex` and
`notes/tex_sections/cautious_variance_map.tex`.

  - `IntensityVarianceEstimator` (C++) estimates the noise variance V of every channel, every 32 samples, from the raw data
    within 0.8 s. V = 0 means "don't use these data": they are masked, or V is not reliable, or the channel is dead. It leaves the
    intensity and the mask alone. The global `V` starts `nt_lookback` = `detrender_nt_node` = 512 samples BEFORE the chunk, since a detrender's fit
    does. (A detrender that expects another start refuses it.)
  - `CautiousDetrender` (C++) starts again from the raw intensity. A joint fit removes the baseline, masked samples are
    filled with noise, and every channel is scaled to a variance `N_out` that we choose, and that changes over
    about 8 s. Data with V = 0 are treated as masked, so a dead channel fades out. At last, it detrends with equal weights in all channels. This step is the
    same linear operation in every chunk. So the variance of every dedispersed output is a fixed function of the global `N_out`.
  - `CautiousSnrmapWeights` (python, one beam per batch) evaluates this function, with `pirate_frb.vibe_coded.DetrendedVarianceMap`. A pulse can
    take 4 minutes to cross the band, and each channel must contribute the `N_out` of the time when the pulse was there. So
    the transform keeps the last 4.4 minutes of `N_out`, as sums over 256 groups of channels, in steps of 512 samples. The
    weights change from step to step, i.e. 8 times per chunk.

What differs from the fake-bonsai pipelines, for a driver: the weights don't depend on the output of the chunk before, so
nothing has to be finished after the last chunk. There is no trigger mask. Where a weight can't be trusted (at
the start of a run, below DM 13, in a subband with little noise), it is 0, and so is the SNR. Early triggers are
allowed. If the detrender's fit fails, then it treats the chunk and its postpadding as fully masked, and clears the RFI mask.

### The aspirational pipeline

The pipeline [`configs/chimefrb/pipeline_aspirational.yml`](../configs/chimefrb/pipeline_aspirational.yml) also predicts the
weights, but it doesn't bring the channels to a variance of its own choice. Each channel is weighted by the inverse of its noise
variance, which may jump from one moment to the next, and masked samples are 0. It has four transforms that are not
ports, the first one shared with the cautious pipeline. The theory is in `notes/tex_sections/introduction.tex`, `notes/tex_sections/variance_estimation.tex` and
`notes/tex_sections/aspirational_snrmap_weights.tex`.

  - `IntensityVarianceEstimator` (C++) estimates the noise variance V, as in the cautious pipeline.
  - `AspirationalDataWeights` (python) computes the weight W, which is 1/V times a power of the frequency, or 0 where V = 0. The global `W`
    starts before the chunk, like `V`.
  - `JointDetrender` (C++), with weights, subtracts a joint spline fit, in which every good sample counts with weight W, and
    multiplies the result by W. It works for any weights, and knows nothing about variances.
  - `AspirationalSnrmapWeights` (python, one beam per batch) predicts the variance of every dedispersed output from the RFI mask, `V` and
    `W`. It adds up the noise along the dispersion sweep, from sums over 256 groups of channels that it keeps for the last 40 s (in
    steps of 32 samples, for the first tree) and 4.4 minutes (128 samples, for the others). Then it multiplies by the share of the noise
    that survives the detrender (`pirate_frb.vibe_coded.DetrenderLossTable`), which depends on W. In the first tree, this share is
    computed in every chunk. It reads the noise of an ordinary beam from a file in
    `pirate_frb/vibe_coded/data/`. `DetrenderLossTable` is approximate, and small corrections make it exact for that beam.

For a driver, it is like the cautious pipeline: nothing has to be finished after the last chunk, there is no trigger mask, early
triggers are allowed, and where a weight can't be trusted, it is 0. Two things are different. If the fit
fails, then the output is 0, also in the postpadding, and the RFI mask is cleared, so that the weights know about it. And no transform draws
random numbers, so the pipeline file has no seed.
