# chimefrb

Pieces of the old CHIME FRB search, ported to pirate: a reader for its data files, so that old
data can be processed with pirate; GPU ports of the transforms in its production RFI chain and of
its mask filler; its running normalization (bonsai's variance estimator) around pirate's
dedisperser; the pipelines that search saved data with all of these (`pirate_frb cfrb run_acq`), and the driver that runs them; and
readers for the run directories of pirate and of the old pipeline, which
`pirate_frb cfrb show_run` reports on and `pirate_frb cfrb compare_runs` compares. See [notes/chimefrb](../../notes/chimefrb.md) for the
porting rules this subpackage follows, and for how it is spot-checked against the original code. The pipelines are
described by yaml files in `configs/chimefrb/`, whose [README](../../configs/chimefrb/README.md) says what each file is.

The classes are grouped by where they sit in the search, in the order the data flows through
them: data files &rarr; pipeline driver &rarr; RFI removal and mask filling &rarr; dedisperser, with its normalization &rarr; run
directory &rarr; analysis. A class indented under another is a subclass of it or a helper it uses
inside, as its description says. (The sidebar lists them alphabetically. Keep a new class in its
category here, and in alphabetical order in the toctree at the end of this file.)

## Input data files

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`AssembledChunk`](AssembledChunk.md)
  - One CHIME data file ("assembled_chunk" in msgpack format): 1024 time samples x 16K channels of quantized intensity, plus the RFI mask computed on site. Decodes on the CPU.
* - [`AssembledChunkReader`](AssembledChunkReader.md)
  - Reads a list of data files with a thread pool, and hands back AssembledChunks in filename order.
```

## Running a pipeline (GPU)

A pipeline is a chain of transforms: RFI removal, detrending and mask filling, the peak finder's weights, and dedispersion. It is launched on one block of data after another.

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`ChimePipeline`](ChimePipeline.md)
  - Runs a chain of transforms on a stream of chunks: decodes them, assembles them into blocks, and launches the chain on each. The results are the chain's globals, and optionally one RFI mask per chunk. The chain can be a whole search (`ChimeOfflineDedisperser`), or RFI removal alone (`pirate_frb cfrb reproduce_rfimask`).
* - &emsp;&#8627;&nbsp;[`ChimeDequantizationKernel`](ChimeDequantizationKernel.md)
  - *Helper.* Decodes one block of data files into the intensity (times the prescale) and the RFI mask that the RFI chain runs on. A coarse channel is masked where any of its fine channels is missing.
* - [`ChimePipelineConfig`](ChimePipelineConfig.md)
  - A pipeline as described by three yaml files (pipeline, RFI removal, dedispersion). Reads them, and builds the chain.
```

## RFI removal and mask filling (GPU transforms)

Each transform works in place on a block of intensity, of shape `(nbeams, nfreq, nt_padded)`, and its RFI mask: one bit per (beam, mask channel, time sample), at `nfreq_coarse` channels, which can be fewer than `nfreq` (1024 for CHIME, one per coarse channel). The block's `nt_padded = nt_unpadded + nt_postpadding` samples are the block proper followed by its postpadding, the data after it that the chain sees as context (0 samples in the production chain). All other arrays belong to a `PipelineContext`: workspace, state that a transform keeps from one block to the next, and named arrays ("globals") that one transform passes to later ones. Each transform declares the arrays that it needs. The context also tells the transforms the block's beam ids and `t0`, the absolute index of its first time sample. After the RFI removal, the data are detrended for the last time, and the result is what is dedispersed. The [README](../../configs/chimefrb/README.md) says which transforms do this in our pipelines. The last two transforms of a search, the peak finder's weights and `ChimeDedisperser`, are in the next two sections. `pirate_frb cfrb json2yaml` converts the RFI removal of an old rf_pipelines json config to yaml. To write your own transform, see {ref}`below <chimefrb-writing-transform>`.

A class that is a port of old code says so. The others are new. The numpy reference of a transform or kernel, if it has one, is the class `Reference<name>`, which shows exactly what is computed.

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`PipelineContext`](PipelineContext.md)
  - Owns the GPU arrays that the transforms of a chain declare: workspace, state that is kept from block to block, and named arrays that one transform passes to later ones.
* - [`GpuTransform`](GpuTransform.md)
  - Base class of every transform: the methods that declare arrays, a checked `launch()`, and reading/writing its yaml form.
* - &emsp;&#8627;&nbsp;[`GpuTransformParams`](GpuTransformParams.md)
  - *Helper.* The parameters that the transforms of a chain have in common: the dedispersion plan, whose config defines the data (beams, channels, length of a time sample, band), the length of a block, the splines of the detrender, and the random seed. The first constructor argument of every transform.
* - &emsp;&#8627;&nbsp;[`GpuBadChannelMask`](GpuBadChannelMask.md)
  - *Subclass.* Masks a fixed list of bad frequency ranges, in whole channels of the mask. Ranges outside the band are ignored. Port of `rf_pipelines::badchannel_mask`.
* - &emsp;&#8627;&nbsp;[`GpuPolynomialDetrender`](GpuPolynomialDetrender.md)
  - *Subclass.* Fits and subtracts a low-order polynomial in time, per channel and chunk; masks poorly conditioned rows. Port of `rf_pipelines::polynomial_detrender`.
* - &emsp;&#8627;&nbsp;[`GpuSplineDetrender`](GpuSplineDetrender.md)
  - *Subclass.* Fits and subtracts a regularized cubic spline in frequency, per time sample. Port of `rf_kernels::spline_detrender`.
* - &emsp;&#8627;&nbsp;[`BonsaiMaskFiller`](BonsaiMaskFiller.md)
  - *Subclass.* Bonsai's mask filler: in place on the block's unpadded part, fills masked samples with noise of the running variance *V*<sub>*f*</sub> and applies the running weight *W*<sub>*f*</sub>, giving *x*<sub>*ft*</sub>. Creates the globals `V` and `W`. Port of `rf_kernels::online_mask_filler`, in the form bonsai uses it.
* - &emsp;&emsp;&#8627;&nbsp;[`BonsaiMaskFillingKernel`](BonsaiMaskFillingKernel.md)
  - *Helper.* The kernel the filler runs on each beam, with the algorithm in its docstring.
* - &emsp;&#8627;&nbsp;[`JointFitTransform`](JointFitTransform.md)
  - *Subclass.* Base class of the transforms listed under it, which all fit cubic splines in time and in frequency together. It has what they share: the splines, the data before the block, what happens after a failed fit, and the counters.
* - &emsp;&emsp;&#8627;&nbsp;[`JointDetrender`](JointDetrender.md)
  - *Subclass.* Subtracts the fit. Masked samples become 0. It can use weights, for example the global `W` of `AspirationalVarianceEstimator`: then every good sample counts with weight `W` in the fit, and the result is multiplied by `W`.
* - &emsp;&emsp;&#8627;&nbsp;[`MaskFillingJointDetrender`](MaskFillingJointDetrender.md)
  - *Subclass.* The other mask filler, in place of a detrender and a `BonsaiMaskFiller`: detrends and fills the mask together (three spline fits, with `BonsaiMaskFiller`'s running variance and weight), so that the variance of the output, also after dedispersion, does not depend on the mask.
* - &emsp;&emsp;&#8627;&nbsp;[`CautiousVarianceEstimator`](CautiousVarianceEstimator.md)
  - *Subclass.* Estimates the noise variance of every channel, every 32 samples, for a later transform that detrends the data: a joint spline fit to remove the baseline, then bonsai's running variance. Creates the global `V`, and changes neither the intensity nor the mask.
* - &emsp;&emsp;&#8627;&nbsp;[`CautiousDetrender`](CautiousDetrender.md)
  - *Subclass.* A detrender that comes after `CautiousVarianceEstimator`: subtracts a joint spline fit from the raw data, fills the mask with noise, scales every channel to a noise variance `N_out` that changes slowly in time, and detrends again with equal weights in all channels. This last step does not depend on the data or the mask, so the variance of the dedispersed output follows from `N_out`, which is a global.
* - &emsp;&#8627;&nbsp;[`AspirationalVarianceEstimator`](AspirationalVarianceEstimator.md)
  - *Subclass.* Estimates the noise variance of every channel, every 32 samples, from the raw data within 0.8 seconds, so that it can follow fast changes. Creates the globals `V` and `W`, where the weight `W` is 1/`V` times a power of the frequency, or 0 where `V` is not reliable. Changes neither the intensity nor the mask.
* - &emsp;&#8627;&nbsp;[`GpuClipperBase`](GpuClipperBase.md)
  - *Subclass.* What the two ported clippers share: the axis they clip along, optional downsampling first, and the per-row weighted statistic.
* - &emsp;&emsp;&#8627;&nbsp;[`GpuIntensityClipper`](GpuIntensityClipper.md)
  - *Subclass.* Masks samples more than sigma standard deviations from a weighted mean; the chain's principal flagger. Port of `rf_kernels::intensity_clipper`.
* - &emsp;&emsp;&#8627;&nbsp;[`GpuStdDevClipper`](GpuStdDevClipper.md)
  - *Subclass.* Masks whole channels or time samples whose variance is an outlier. Port of `rf_kernels::std_dev_clipper`.
* - &emsp;&emsp;&#8627;&nbsp;[`GpuWrmsKernel`](GpuWrmsKernel.md)
  - *Helper.* Weighted mean and variance of each row, refined by iterated sigma clipping: the statistic both clippers use. Port of `rf_kernels::weighted_mean_rms`.
* - &emsp;&emsp;&#8627;&nbsp;[`GpuWiDownsamplingKernel`](GpuWiDownsamplingKernel.md)
  - *Helper.* Downsamples the intensity by (Df, Dt), weighted by float32 weights or by an RFI mask, and sums the weights. Port of `rf_kernels::wi_downsampler`. (Also used by `RfiMaskPipeline`.)
* - &emsp;&#8627;&nbsp;[`GpuNestedBoxClipper`](GpuNestedBoxClipper.md)
  - *Subclass.* Masks boxes in the (frequency, time) plane with RFI too weak to be seen in single samples, such as digital TV: compares the sums of the smaller boxes inside each box with independent noise.
* - &emsp;&#8627;&nbsp;[`GpuPythonTransform`](GpuPythonTransform.md)
  - *Subclass.* Base class of a transform written in python (cupy): define `launch_checked()` and the yaml methods.
* - &emsp;&emsp;&#8627;&nbsp;[`ExamplePythonTransform`](ExamplePythonTransform.md)
  - *Subclass.* A worked example in fifty lines: a 3-sigma clip per channel.
* - &emsp;&emsp;&#8627;&nbsp;[`RfiMaskExtractor`](RfiMaskExtractor.md)
  - *Subclass.* Placed in a chain to mark where the RFI mask is taken (the old mask_counter); copies the mask at that point to the global `extracted_rfi_mask`.
* - &emsp;&emsp;&#8627;&nbsp;[`GpuContainerBase`](GpuContainerBase.md)
  - *Subclass.* Base class of a transform that runs other transforms.
* - &emsp;&emsp;&emsp;&#8627;&nbsp;[`Pipeline`](Pipeline.md)
  - *Subclass.* Runs a list of transforms in order; the whole search is one. Reads the old rf_pipelines json configs. Port of `rf_pipelines::pipeline`.
* - &emsp;&emsp;&emsp;&#8627;&nbsp;[`RfiMaskPipeline`](RfiMaskPipeline.md)
  - *Subclass.* Runs a list of transforms at the resolution of the RFI mask: on a copy of the intensity downsampled to `nfreq_coarse` channels, and on the caller's mask. Port of `rf_pipelines::wi_sub_pipeline`.
* - [`joint_spline_fit()`](joint_spline_fit.md)
  - *Function, not a transform.* The spline fit of `JointDetrender`, with optional weights, for any array and without a pipeline. It says how well the solver has converged, and the solver's settings can be changed. For tests and studies. The page also has the masks for which the fit has numerical problems (`pirate_frb cfrb fit_cases`).
```

## Dedisperser (GPU)

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`ChimeDedisperser`](ChimeDedisperser.md)
  - A transform (subclass of `GpuPythonTransform`), the last one of a chain. One beam through pirate's GPU kernels: *x*<sub>*ft*</sub> -> dedispersed trees -> peak finding with the weights &omega;<sub>*dsp*</sub> that an earlier transform has created. Also the variance of the output before weighting, which the normalization reads.
```

## Normalization (once per block)

The weights &omega;<sub>*dsp*</sub> that make the peak finder's output a signal-to-noise ratio. There are three ways to compute them. Bonsai's running variance estimator, ported to python on the host, measures the variance of the output. `CautiousSnrmapWeights` and `AspirationalSnrmapWeights` predict it from the noise of the input, each for its own detrender.

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`BonsaiSnrmapWeights`](BonsaiSnrmapWeights.md)
  - A transform (subclass of `GpuPythonTransform`), between the mask filler and the dedisperser. From the mask filler's `V` and `W`, and the variance that was measured in the dedisperser's output of the previous block: the weights &omega;<sub>*dsp*</sub> and the trigger mask of the block. Holds the pieces below.
* - [`ReferenceBonsaiSnrmapWeights`](ReferenceBonsaiSnrmapWeights.md)
  - The same outside of a chain, in bonsai's order: once per chunk, after it is dedispersed. Used only by tests.
* - &emsp;&#8627;&nbsp;[`ChimeTreeAdapter`](ChimeTreeAdapter.md)
  - *Helper.* The conventions that map pirate's trees onto the estimator: its arguments per tree, and its weights and trigger mask in the dedisperser's layout.
* - &emsp;&#8627;&nbsp;[`ChimeVarianceRingbuf`](ChimeVarianceRingbuf.md)
  - *Helper.* The variance record, one per beam: the mask filler's variance in a few frequency bins per chunk, evaluated along dispersion sweeps.
* - &emsp;&#8627;&nbsp;[`ChimeTransferMatrix`](ChimeTransferMatrix.md)
  - *Helper.* Per tree, the matrix T from the variance record to the predicted mean square per DM bin, and the measured mean square m in the same bins.
* - &emsp;&#8627;&nbsp;[`ChimeVarianceEstimator`](ChimeVarianceEstimator.md)
  - *Helper, one per tree.* Bonsai's estimator: bin weights &Omega; from predicted and measured variance, interpolated to &omega;; and the trigger mask.
* - [`CautiousSnrmapWeights`](CautiousSnrmapWeights.md)
  - A transform (subclass of `GpuPythonTransform`), before the dedisperser. Computes the weights from the global `N_out`, the noise variance of every channel of the dedisperser's input, which an earlier transform has chosen. It needs no feedback from the output. (`pirate_frb.varmap.DetrendedVarianceMap` does most of the work.)
* - [`AspirationalSnrmapWeights`](AspirationalSnrmapWeights.md)
  - A transform (subclass of `GpuPythonTransform`), before the dedisperser. Computes the weights from the RFI mask and the globals `V` and `W`, for data that were detrended with the weights `W`: it adds up the noise along each dispersion sweep, and takes into account how much of it the detrender has removed. It needs no feedback from the output. (`pirate_frb.varmap.DetrenderLossTable` computes the part that the detrender removes.)
```

## Running the whole search on saved data

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`ChimeOfflineDedisperser`](ChimeOfflineDedisperser.md)
  - Runs a pipeline (a `ChimePipelineConfig`) on saved data, one beam after another, with a `ChimePipeline` (`pirate_frb cfrb run_acq`). Writes a run directory per beam. The data are preceded by a time-reversed prelude, whose length the chain's `prelude_timescale` sets.
* - &emsp;&#8627;&nbsp;[`ChimeRunWriter`](ChimeRunWriter.md)
  - *Helper.* Writes the run directory's per-chunk arrays: the triggers, the trigger mask, and the diagnostics of `BonsaiSnrmapWeights`, if the pipeline has one.
```

## Reading and comparing runs

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`ChimeRunReader`](ChimeRunReader.md)
  - Reads a pirate run directory: triggers, weights, nmsq, trigger mask, estimator state, filler state, RFI masks; and the accessors shared with `BonsaiRunReader`.
* - [`BonsaiRunReader`](BonsaiRunReader.md)
  - Reads an old-pipeline run directory (`misc/chimefrb/02-run-oldpipe.py`) through the same shared accessors. Used with `ChimeRunReader` by `pirate_frb cfrb show_run` and `compare_runs`.
* - &emsp;&#8627;&nbsp;[`TreeGeometry`](TreeGeometry.md)
  - *Helper of both readers.* One tree of a run in shared terms: its coarse trigger cells, their reporting lag, and its trials' widths and bands.
```

(chimefrb-writing-transform)=
## Writing your own transform

Every transform is a subclass of `GpuTransform` (the module docstring of
`pirate_frb.chimefrb.utils` states the whole interface): it processes one
`(nbeams, nfreq, nt_padded)` block of intensity, and its RFI mask at `nfreq_coarse` channels, through
`launch(intensity, rfi_mask, ctx, stream=None)`, which the base class supplies and which
checks its arguments before running the transform's `launch_checked()`, and it reads and
writes a yaml form through `to_yaml_dict()` / `from_yaml_dict()`. The block is `nt_unpadded`
samples followed by `nt_postpadding` samples of the data after it (`nt_padded` in all), and a
transform normally treats them all alike. Most of the transforms above
are C++. To write one in python, subclass `GpuPythonTransform`: a constructor that calls
`super().__init__(params)`, a
`initialize_checked(ctx)` if it needs to know the shape of the data, or arrays of its own, a
`launch_checked(intensity, rfi_mask, ctx)` that does the work in
cupy, in place, and a `to_yaml_dict()` / `from_yaml_dict()` pair:

```python
# my_transforms.py
import cupy as cp
import numpy as np
from pirate_frb.chimefrb import GpuPythonTransform
from pirate_frb.chimefrb.utils import unpack_rfi_mask

class ChannelNormalizer(GpuPythonTransform):
    """Divides each channel by its rms, estimated with an averaging time of 'tau' seconds."""

    def __init__(self, params, tau):
        super().__init__(params)                                             # params: see below
        self.tau = float(tau)
        self.prelude_timescale = self.tau                                    # how long it takes to settle, see below

    def initialize_checked(self, ctx):
        # Unlike the constructor, this method knows the data: self.nbeams, self.nfreq, self.dt_sample, ...
        block_seconds = self.nt_unpadded * self.dt_sample
        self.decay = float(np.exp(-block_seconds / self.tau))                # from one block to the next

        shape = (self.nbeams, self.nfreq)
        self.pa_sum_x2 = self.add_pstate(ctx, 'sum_x2', shape, 'float32')    # zero before the first block
        self.pa_sum_n = self.add_pstate(ctx, 'sum_n', shape, 'float32')
        self.pa_var = self.create_global(ctx, 'channel_var', shape, 'float32')

    def launch_checked(self, intensity, rfi_mask, ctx):
        # Without the postpadding, which comes again in the next block.
        T = self.nt_unpadded
        good = unpack_rfi_mask(rfi_mask, self.nfreq)[:, :, :T]
        x = cp.where(good, intensity[:, :, :T], 0)                           # masked samples can be NaN
        n = good.sum(axis=2)
        mean = x.sum(axis=2) / cp.maximum(n, 1)
        x = cp.where(good, x - mean[:, :, None], 0)

        # Running sums of x^2, and of the number of good samples.
        (sum_x2, sum_n, var) = (ctx[self.pa_sum_x2], ctx[self.pa_sum_n], ctx[self.pa_var])
        sum_x2[...] = self.decay * sum_x2 + (x**2).sum(axis=2)
        sum_n[...] = self.decay * sum_n + n
        var[...] = sum_x2 / cp.maximum(sum_n, 1)
        intensity *= cp.where(var > 0, 1 / cp.sqrt(var), 0)[:, :, None]      # in place

    def to_yaml_dict(self):
        return {'class_name': 'ChannelNormalizer', 'tau': self.tau}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['tau'])
        return cls(params, tau=d['tau'])
```

To search data with it, write a pipeline file. This one is `configs/chimefrb/pipeline_fake_bonsai.yml` with one more transform (`$PIRATE`
stands for the path of the source tree, which must be written out):

```yaml
# my_pipeline.yml
class_name: ChimePipeline

default_files:
  rfi: $PIRATE/configs/chimefrb/rfi_21_03_07_nested_box.yml
  dedispersion: $PIRATE/configs/chimefrb/dedisperser_nosb.yml

nt_unpadded: 4096
nt_postpadding: 1024
detrender_nt_node: 512
detrender_nfreq_intervals: 6
seed: 137

transforms:
- class_name: RfiMaskPipeline       # its transforms are in default_files.rfi
- {class_name: ChannelNormalizer, tau: 60.0}
- class_name: MaskFillingJointDetrender
  variance_timescale: 200.0
  reweighting_timescale: 400.0
  mask_fill_variance_floor: 0.02
- {class_name: BonsaiSnrmapWeights, nfreq_bins: 16, nbins: 8}
- {class_name: ChimeDedisperser, output_variance: true, normalized_mean_square: false}
```

Then give both files to `run_acq` (or to `time_pipeline`, to see how fast it is). Nothing in pirate has to be changed:

```
pirate_frb cfrb run_acq my_pipeline.yml ACQDIR --module my_transforms.py --outdir OUTDIR
```

`--max-blocks 20 --no-prelude` makes a first test short. The other parts of the search can be replaced in the same way. For example,
a transform that computes the peak finder's weights in a new way takes the place of `BonsaiSnrmapWeights`, and creates the globals
`snrmap_weights_{i}`, which `ChimeDedisperser` reads. The run directory then has no diagnostics of `BonsaiSnrmapWeights` (see
`ChimeRunReader`). The table of globals in [notes/chimefrb](../../notes/chimefrb.md) says who creates and who reads what.

The three kinds of arrays are described in the `PipelineContext` docstring. A transform declares scratch arrays
with `add_scratch()`; arrays that keep their contents from block to block with `add_pstate()`; an array for
later transforms with `create_global()`; and an array that an earlier transform has created with
`attach_global()`. Two flags are for special cases:

- `create_global(..., export=True)`: a transform inside an `RfiMaskPipeline` creates the global in the outermost
  pipeline. The caller and later transforms outside can then read it. (Otherwise the elements of an
  `RfiMaskPipeline` have globals of their own.)
- `attach_global(..., previous_launch=True)`: the transform reads a global that a *later* transform creates, and gets the
  values of the previous launch, or zeros in the first launch.

To run a chain by hand, construct its context, and allocate it. (`ChimePipeline` does this for a stream of chunks.) The context
needs a dedispersion plan, which also says what the data look like. `ChimePipelineConfig` makes both from yaml files:

```python
config = ChimePipelineConfig.from_files('my_pipeline.yml')
chain = config.build_chain(classes=[ChannelNormalizer])
ctx = PipelineContext(chain, config.build_plan(chain))
ctx.allocate()
for (intensity, rfi_mask, t0) in blocks:       # in time order
    (ctx.beam_ids, ctx.t0) = ([beam_id], t0)
    chain.launch(intensity, rfi_mask, ctx)
    var = ctx.get_global('channel_var')        # valid until the next launch
```

The mask is a cupy uint32 array of shape `(nbeams, nfreq_coarse, nt_padded//32)`, one bit per sample,
a set bit meaning good data. `unpack_rfi_mask(rfi_mask, nfreq)` (in `pirate_frb.chimefrb.utils`)
turns it into a bool array of the intensity's shape, and `rfi_mask &= pack_rfi_mask(keep)` masks
the samples where `keep` is False, with `keep` at the mask's resolution,
`(nbeams, nfreq_coarse, nt_padded)`. The intensity at a masked sample can be NaN, so select it out
(`cp.where(good, intensity, 0)`) rather than multiply it by zero.

`ExamplePythonTransform` is a complete example in fifty lines, and the `GpuPythonTransform`
docstring states the contract (`launch_checked()` gets checked cupy arrays, views of the
caller's, with the pipeline's stream current). `GpuPythonTransform` is plain python, in
`pirate_frb/chimefrb/GpuPythonTransform.py`. Its base class is C++, and checks the arguments of
`launch()`: a failed check raises `RuntimeError` with a message starting with your class's name
(`ChannelNormalizer.launch(): expected 'rfi_mask' of shape (1, 64, 2), got (1, 64, 1)`).
Forgetting `super().__init__()` is a `TypeError` at construction; forgetting
`launch_checked()` is a `NotImplementedError` at the first launch. In python, a class defined outside
`pirate_frb.chimefrb` is handed to the yaml readers as `classes=[ChannelNormalizer]`.

The first constructor argument of every transform, `params`, is a `GpuTransformParams`: what the transforms of a chain have in
common. The reader makes it from the keys at the root of the pipeline file. It has the length of a block, the splines of the detrenders and the random seed.
The last two are optional, so a transform that needs them must check: `params.require_detrender('ChannelNormalizer')`
and `params.get_seed('ChannelNormalizer')` raise an exception with a clear message.

A transform is initialized in two stages. The constructor only knows what is in the pipeline file. It should check everything that can be checked with this, so that
a mistake in the file is found immediately, and it shouldn't use the GPU. What depends on the data belongs in `initialize_checked(ctx)`, which is called when the context is constructed: there, the numbers of
beams and channels (`self.nbeams`, `self.nfreq`, `self.nfreq_coarse`), the length of a time sample in seconds (`self.dt_sample`), the band (`self.freq_range`)
and the dedispersion plan (`self.dedispersion_plan`) are known. In the constructor, these attributes raise an exception.

If a transform has a slow running average, then it sets `self.prelude_timescale` to the time that the average needs to settle,
in seconds. Before it searches the data, `run_acq` runs the chain for twice the longest of these times.

If a transform computes the weights of the search (the globals `snrmap_weights_{i}`), then its constructor sets
`self.uses_dedispersion_weights = True`. A dedisperser of your own also sets `self.uses_dedispersion_kernels = True`, if it runs pirate's
dedispersion kernels. These flags protect the transform from being used with a dedispersion plan that is only good for RFI removal.

A transform that RUNS other transforms subclasses `GpuContainerBase` instead, one level
further down. That is how the yaml reader knows to pass `classes` on
to it, so that the elements it holds are resolved too.

```{toctree}
:hidden:
:maxdepth: 1

AspirationalSnrmapWeights
AspirationalVarianceEstimator
AssembledChunk
AssembledChunkReader
BonsaiMaskFiller
BonsaiMaskFillingKernel
BonsaiRunReader
BonsaiSnrmapWeights
CautiousDetrender
CautiousSnrmapWeights
CautiousVarianceEstimator
ChimeDedisperser
ChimeDequantizationKernel
ChimeOfflineDedisperser
ChimePipeline
ChimePipelineConfig
ChimeRunReader
ChimeRunWriter
ChimeTransferMatrix
ChimeTreeAdapter
ChimeVarianceEstimator
ChimeVarianceRingbuf
ExamplePythonTransform
GpuBadChannelMask
GpuClipperBase
GpuContainerBase
GpuIntensityClipper
GpuNestedBoxClipper
GpuPolynomialDetrender
GpuPythonTransform
GpuSplineDetrender
GpuStdDevClipper
GpuTransform
GpuTransformParams
GpuWiDownsamplingKernel
GpuWrmsKernel
JointDetrender
JointFitTransform
joint_spline_fit
MaskFillingJointDetrender
Pipeline
PipelineContext
ReferenceBonsaiSnrmapWeights
RfiMaskExtractor
RfiMaskPipeline
TreeGeometry
```
