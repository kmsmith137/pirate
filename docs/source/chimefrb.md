# Chimefrb

Pieces of the old CHIME FRB search, ported to pirate, and the programs that search CHIME's saved data: a reader for the data files;
GPU ports of the transforms in the old production RFI chain and of
its mask filler; its running normalization (bonsai's variance estimator) around pirate's
dedisperser; the driver that searches saved data with a pipeline (`pirate_frb cfrb run_acq`); and
readers for the run directories of pirate and of the old pipeline, which
`pirate_frb cfrb show_run` reports on and `pirate_frb cfrb compare_runs` compares. See [notes/chimefrb](notes/chimefrb.md) for the
porting rules that this code follows, and for how it is spot-checked against the original code.

The code is in two subpackages. What is described above is in [`pirate_frb.chimefrb`](classes/chimefrb/index.md). It is built on
[`pirate_frb.vibe_coded`](classes/vibe_coded/index.md), which has the pipelines themselves, and the transforms that are not ports. This page
describes the classes of both, since a search uses both. The pipelines are
described by yaml files in `configs/chimefrb/`, whose [README](configs/chimefrb/README.md) says what each file is.

The classes are grouped by where they sit in the search, in the order the data flows through
them: data files &rarr; pipeline driver &rarr; RFI removal and mask filling &rarr; dedisperser, with its normalization &rarr; run
directory &rarr; analysis. A class indented under another is a subclass of it or a helper it uses
inside, as its description says. (For alphabetical lists, see the two subpackages in the
[Python class reference](python_class_reference.md).)

% A new class goes in its category here, and in alphabetical order in the toctree of its subpackage:
% classes/chimefrb/index.md or classes/vibe_coded/index.md.

## Input data files

```{list-table}
:widths: 36 64
:width: 100%
:class: class-tables

* - [`MsgpackFile`](classes/chimefrb/MsgpackFile.md)
  - One CHIME data file ("assembled_chunk" in msgpack format): 1024 time samples x 16K channels of quantized intensity, plus the RFI mask computed on site. Decodes on the CPU.
* - [`MsgpackReader`](classes/chimefrb/MsgpackReader.md)
  - Reads a list of data files with a thread pool, and hands back MsgpackFiles in filename order.
```

## Running a pipeline (GPU)

A pipeline is a chain of transforms: RFI removal, detrending and mask filling, the peak finder's weights, and dedispersion. It is launched on one chunk of data after another. A chunk is the pipeline's unit of time, as in the rest of pirate: `nt_unpadded` new samples, which is `time_samples_per_chunk` of the dedispersion config (4096 samples, or 4 data files, in our pipelines).

```{list-table}
:widths: 36 64
:width: 100%
:class: class-tables

* - [`ChimePipelineRunner`](classes/chimefrb/ChimePipelineRunner.md)
  - Runs a chain of transforms on a stream of files: decodes them, assembles them into chunks, and launches the chain on each. The results are the chain's globals, and optionally one RFI mask per file. The chain can be a whole search (`ChimeOfflineDedisperser`), or RFI removal alone (`pirate_frb cfrb reproduce_rfimask`).
* - &emsp;&#8627;&nbsp;[`ChimeDequantizationKernel`](classes/chimefrb/ChimeDequantizationKernel.md)
  - *Helper.* Decodes a data file into the intensity (times the prescale) and the RFI mask that the RFI chain runs on. A coarse channel is masked where any of its fine channels is missing.
```

## RFI removal and mask filling (GPU transforms)

Each transform works in place on an intensity array of shape `(nbeams, nfreq, nt_padded)`, and its RFI mask: one bit per (beam, mask channel, time sample), at `nfreq_coarse` channels, which can be fewer than `nfreq` (1024 for CHIME, one per coarse channel). The arrays' `nt_padded = nt_unpadded + nt_postpadding` samples are the chunk followed by its postpadding, the data after it that the chain sees as context (0 samples in the production chain). The postpadding is not a part of the chunk: it comes again at the start of the next one. The two arrays belong to a `PipelineContext`, like all others: workspace, state that a transform keeps from one chunk to the next, and named arrays ("globals") that one transform passes to later ones. Each transform declares the arrays that it needs. The context also tells the transforms the chunk's beam ids and `t0`, the absolute index of its first time sample. After the RFI removal, the data are detrended for the last time, and the result is what is dedispersed. The [README](configs/chimefrb/README.md) says which transforms do this in our pipelines. The last two transforms of a search, the peak finder's weights and `ChimeDedisperser`, are in the next two sections. `pirate_frb cfrb json2yaml` converts the RFI removal of an old rf_pipelines json config to yaml. To write your own transform, see {ref}`writing-transform`.

A class that is a port of old code says so. The others are new. The numpy reference of a transform or kernel, if it has one, is the class `Reference<name>`, which shows exactly what is computed.

```{list-table}
:widths: 36 64
:width: 100%
:class: class-tables

* - [`PipelineContext`](classes/vibe_coded/PipelineContext.md)
  - Owns the GPU arrays of a chain: the intensity and the RFI mask, and what the transforms declare, i.e. workspace, state that is kept from chunk to chunk, and named arrays that one transform passes to later ones.
* - [`PipelineTransform`](classes/vibe_coded/PipelineTransform.md)
  - Base class of every transform: the methods that declare arrays, a checked `launch()`, and reading/writing its yaml form.
* - &emsp;&#8627;&nbsp;[`PipelineTransformParams`](classes/vibe_coded/PipelineTransformParams.md)
  - *Helper.* The parameters that the transforms of a chain have in common: the length of a chunk, the splines of the detrender, and the random seed. The first constructor argument of every transform.
* - &emsp;&#8627;&nbsp;[`GpuBadChannelMask`](classes/chimefrb/GpuBadChannelMask.md)
  - *Subclass.* Masks a fixed list of bad frequency ranges, in whole channels of the mask. Ranges outside the band are ignored. Port of `rf_pipelines::badchannel_mask`.
* - &emsp;&#8627;&nbsp;[`GpuPolynomialDetrender`](classes/chimefrb/GpuPolynomialDetrender.md)
  - *Subclass.* Fits and subtracts a low-order polynomial in time, per channel and window of `nt_window` samples; masks poorly conditioned rows. Port of `rf_pipelines::polynomial_detrender`.
* - &emsp;&#8627;&nbsp;[`GpuSplineDetrender`](classes/chimefrb/GpuSplineDetrender.md)
  - *Subclass.* Fits and subtracts a regularized cubic spline in frequency, per time sample. Port of `rf_kernels::spline_detrender`.
* - &emsp;&#8627;&nbsp;[`BonsaiMaskFiller`](classes/chimefrb/BonsaiMaskFiller.md)
  - *Subclass.* Bonsai's mask filler: in place on the chunk (not its postpadding), fills masked samples with noise of the running variance *V*<sub>*f*</sub> and applies the running weight *W*<sub>*f*</sub>, giving *x*<sub>*ft*</sub>. Creates the globals `V` and `W`. Port of `rf_kernels::online_mask_filler`, in the form bonsai uses it.
* - &emsp;&emsp;&#8627;&nbsp;[`BonsaiMaskFillingKernel`](classes/chimefrb/BonsaiMaskFillingKernel.md)
  - *Helper.* The kernel the filler runs on each beam, with the algorithm in its docstring.
* - &emsp;&#8627;&nbsp;[`JointFitTransform`](classes/vibe_coded/JointFitTransform.md)
  - *Subclass.* Base class of the transforms listed under it, which all fit cubic splines in time and in frequency together. It has what they share: the splines, the data before the chunk, what happens after a failed fit, and the counters.
* - &emsp;&emsp;&#8627;&nbsp;[`JointDetrender`](classes/vibe_coded/JointDetrender.md)
  - *Subclass.* Subtracts the fit. Masked samples become 0. It can use weights, for example the global `W` of `AspirationalDataWeights`: then every good sample counts with weight `W` in the fit, and the result is multiplied by `W`.
* - &emsp;&emsp;&#8627;&nbsp;[`MaskFillingJointDetrender`](classes/chimefrb/MaskFillingJointDetrender.md)
  - *Subclass.* The other mask filler, in place of a detrender and a `BonsaiMaskFiller`: detrends and fills the mask together (three spline fits, with `BonsaiMaskFiller`'s running variance and weight), so that the variance of the output, also after dedispersion, does not depend on the mask.
* - &emsp;&emsp;&#8627;&nbsp;[`CautiousVarianceEstimator`](classes/chimefrb/CautiousVarianceEstimator.md)
  - *Subclass.* Estimates the noise variance of every channel, every 32 samples, for a later transform that detrends the data: a joint spline fit to remove the baseline, then bonsai's running variance. Creates the global `V`, and changes neither the intensity nor the mask.
* - &emsp;&emsp;&#8627;&nbsp;[`CautiousDetrender`](classes/vibe_coded/CautiousDetrender.md)
  - *Subclass.* A detrender that comes after `IntensityVarianceEstimator`: subtracts a joint spline fit from the raw data, fills the mask (and dead channels) with noise, scales every channel to a noise variance `N_out` that changes slowly in time, and detrends again with equal weights in all channels. This last step does not depend on the data or the mask, so the variance of the dedispersed output follows from `N_out`, which is a global.
* - &emsp;&#8627;&nbsp;[`IntensityVarianceEstimator`](classes/vibe_coded/IntensityVarianceEstimator.md)
  - *Subclass.* Estimates the noise variance of every channel, every 32 samples, from the raw data within 0.8 seconds, so that it can follow fast changes. Creates the global `V`, which is 0 where the data should not be used: masked samples, dead channels, or too few good samples for an estimate. Changes neither the intensity nor the mask.
* - &emsp;&#8627;&nbsp;[`GpuClipperBase`](classes/chimefrb/GpuClipperBase.md)
  - *Subclass.* What the two ported clippers share: the axis they clip along, optional downsampling first, and the per-row weighted statistic.
* - &emsp;&emsp;&#8627;&nbsp;[`GpuIntensityClipper`](classes/chimefrb/GpuIntensityClipper.md)
  - *Subclass.* Masks samples more than sigma standard deviations from a weighted mean; the chain's principal flagger. Port of `rf_kernels::intensity_clipper`.
* - &emsp;&emsp;&#8627;&nbsp;[`GpuStdDevClipper`](classes/chimefrb/GpuStdDevClipper.md)
  - *Subclass.* Masks whole channels or time samples whose variance is an outlier. Port of `rf_kernels::std_dev_clipper`.
* - &emsp;&emsp;&#8627;&nbsp;[`GpuWrmsKernel`](classes/vibe_coded/GpuWrmsKernel.md)
  - *Helper.* Weighted mean and variance of each row, refined by iterated sigma clipping: the statistic both clippers use. Port of `rf_kernels::weighted_mean_rms`.
* - &emsp;&emsp;&#8627;&nbsp;[`GpuWiDownsamplingKernel`](classes/vibe_coded/GpuWiDownsamplingKernel.md)
  - *Helper.* Downsamples the intensity by (Df, Dt), weighted by float32 weights or by an RFI mask, and sums the weights. Port of `rf_kernels::wi_downsampler`. (Also used by `RfiMaskPipeline`.)
* - &emsp;&#8627;&nbsp;[`GpuNestedBoxClipper`](classes/vibe_coded/GpuNestedBoxClipper.md)
  - *Subclass.* Masks boxes in the (frequency, time) plane with RFI too weak to be seen in single samples, such as digital TV: compares the sums of the smaller boxes inside each box with independent noise.
* - &emsp;&#8627;&nbsp;[`PythonTransform`](classes/vibe_coded/PythonTransform.md)
  - *Subclass.* Base class of a transform written in python (cupy): define `launch_checked()` and the yaml methods.
* - &emsp;&emsp;&#8627;&nbsp;[`ExamplePythonTransform`](classes/vibe_coded/ExamplePythonTransform.md)
  - *Subclass.* A worked example in fifty lines: a 3-sigma clip per channel.
* - &emsp;&emsp;&#8627;&nbsp;[`RfiMaskExtractor`](classes/vibe_coded/RfiMaskExtractor.md)
  - *Subclass.* Placed in a chain to mark where the RFI mask is taken (the old mask_counter); copies the mask at that point to the global `extracted_rfi_mask`.
* - &emsp;&emsp;&#8627;&nbsp;[`AspirationalDataWeights`](classes/vibe_coded/AspirationalDataWeights.md)
  - *Subclass.* Computes the global `W`, the weight of every channel in the search, from the global `V` of `IntensityVarianceEstimator`: 1/`V` times a power of the frequency, or 0 where `V` is 0.
* - &emsp;&emsp;&#8627;&nbsp;[`PipelineContainerBase`](classes/vibe_coded/PipelineContainerBase.md)
  - *Subclass.* Base class of a transform that runs other transforms.
* - &emsp;&emsp;&emsp;&#8627;&nbsp;[`Pipeline`](classes/vibe_coded/Pipeline.md)
  - *Subclass.* Runs a list of transforms in order; the whole search is one. Constructed from a yaml file, which has the list, and the parameters that the transforms have in common.
* - &emsp;&emsp;&emsp;&#8627;&nbsp;[`RfiMaskPipeline`](classes/vibe_coded/RfiMaskPipeline.md)
  - *Subclass.* Runs a list of transforms at the resolution of the RFI mask: on a copy of the intensity downsampled to `nfreq_coarse` channels, and on the same mask. Port of `rf_pipelines::wi_sub_pipeline`.
* - [`joint_spline_fit()`](classes/vibe_coded/joint_spline_fit.md)
  - *Function, not a transform.* The spline fit of `JointDetrender`, with optional weights, for any array and without a pipeline. It says how well the solver has converged, and the solver's settings can be changed. For tests and studies. The page also has the masks for which the fit has numerical problems (`pirate_frb cfrb fit_cases`).
```

## Dedisperser (GPU)

```{list-table}
:widths: 36 64
:width: 100%
:class: class-tables

* - [`ChimeDedisperser`](classes/vibe_coded/ChimeDedisperser.md)
  - A transform (subclass of `PythonTransform`), the last one of a chain. Runs pirate's `GpuDedisperser`: *x*<sub>*ft*</sub> -> dedispersed trees -> peak finding with the weights &omega;<sub>*dsp*</sub> that an earlier transform has created. If asked, also the variance of the output before weighting, from which `BonsaiSnrmapWeights` computes the weights, and `ChimeRunWriter` a check of them.
```

## Normalization (once per chunk)

The weights &omega;<sub>*dsp*</sub> that make the peak finder's output a signal-to-noise ratio. There are three ways to compute them. Bonsai's running variance estimator, ported to python on the host, measures the variance of the output. `CautiousSnrmapWeights` and `AspirationalSnrmapWeights` predict it from the noise of the input, each for its own detrender.

```{list-table}
:widths: 36 64
:width: 100%
:class: class-tables

* - [`BonsaiSnrmapWeights`](classes/chimefrb/BonsaiSnrmapWeights.md)
  - A transform (subclass of `PythonTransform`), between the mask filler and the dedisperser. From the mask filler's `V` and `W`, and the variance that was measured in the dedisperser's output of the previous chunk: the weights &omega;<sub>*dsp*</sub> and the trigger mask of the chunk. Holds the pieces below.
* - [`ReferenceBonsaiSnrmapWeights`](classes/chimefrb/ReferenceBonsaiSnrmapWeights.md)
  - The same outside of a chain, in bonsai's order: once per chunk, after it is dedispersed. Used only by tests.
* - &emsp;&#8627;&nbsp;[`ChimeTreeAdapter`](classes/chimefrb/ChimeTreeAdapter.md)
  - *Helper.* The conventions that map pirate's trees onto the estimator: its arguments per tree, and its weights and trigger mask in the dedisperser's layout.
* - &emsp;&#8627;&nbsp;[`ChimeVarianceRingbuf`](classes/chimefrb/ChimeVarianceRingbuf.md)
  - *Helper.* The variance record, one per beam: the mask filler's variance in a few frequency bins per chunk, evaluated along dispersion sweeps.
* - &emsp;&#8627;&nbsp;[`ChimeTransferMatrix`](classes/chimefrb/ChimeTransferMatrix.md)
  - *Helper.* Per tree, the matrix T from the variance record to the predicted mean square per DM bin, and the measured mean square m in the same bins.
* - &emsp;&#8627;&nbsp;[`ChimeVarianceEstimator`](classes/chimefrb/ChimeVarianceEstimator.md)
  - *Helper, one per tree.* Bonsai's estimator: bin weights &Omega; from predicted and measured variance, interpolated to &omega;; and the trigger mask.
* - [`CautiousSnrmapWeights`](classes/vibe_coded/CautiousSnrmapWeights.md)
  - A transform (subclass of `PythonTransform`), before the dedisperser. Computes the weights from the global `N_out`, the noise variance of every channel of the dedisperser's input, which an earlier transform has chosen. It needs no feedback from the output. (`pirate_frb.vibe_coded.DetrendedVarianceMap` does most of the work.)
* - [`AspirationalSnrmapWeights`](classes/vibe_coded/AspirationalSnrmapWeights.md)
  - A transform (subclass of `PythonTransform`), before the dedisperser. Computes the weights from the RFI mask and the globals `V` and `W`, for data that were detrended with the weights `W`: it adds up the noise along each dispersion sweep, and takes into account how much of it the detrender has removed. It needs no feedback from the output. (`pirate_frb.vibe_coded.DetrenderLossTable` computes the part that the detrender removes.)
```

## Running the whole search on saved data

```{list-table}
:widths: 36 64
:width: 100%
:class: class-tables

* - [`ChimeOfflineDedisperser`](classes/chimefrb/ChimeOfflineDedisperser.md)
  - Runs a `Pipeline` on saved data, one beam after another, with a `ChimePipelineRunner` (`pirate_frb cfrb run_acq`). Writes a run directory per beam. The data are preceded by a time-reversed prelude, whose length the chain's `prelude_timescale` sets.
* - &emsp;&#8627;&nbsp;[`ChimeRunWriter`](classes/chimefrb/ChimeRunWriter.md)
  - *Helper.* Writes the run directory's per-chunk arrays: the triggers, a check of the peak finder's weights, the trigger mask, and the diagnostics of `BonsaiSnrmapWeights`, if the pipeline has one.
```

## Reading and comparing runs

```{list-table}
:widths: 36 64
:width: 100%
:class: class-tables

* - [`ChimeRunReader`](classes/chimefrb/ChimeRunReader.md)
  - Reads a pirate run directory: triggers, weights, nmsq, trigger mask, estimator state, filler state, RFI masks; and the accessors shared with `BonsaiRunReader`.
* - [`BonsaiRunReader`](classes/chimefrb/BonsaiRunReader.md)
  - Reads an old-pipeline run directory (`misc/chimefrb/02-run-oldpipe.py`) through the same shared accessors. Used with `ChimeRunReader` by `pirate_frb cfrb show_run` and `compare_runs`.
* - &emsp;&#8627;&nbsp;[`TreeGeometry`](classes/chimefrb/TreeGeometry.md)
  - *Helper of both readers.* One tree of a run in shared terms: its coarse trigger cells, their reporting lag, and its trials' widths and bands.
```

```{toctree}
:hidden:
:maxdepth: 1

writing_a_transform
```
