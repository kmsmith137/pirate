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

* - [`MsgpackFile`](MsgpackFile.md)
  - One CHIME data file ("assembled_chunk" in msgpack format): 1024 time samples x 16K channels of quantized intensity, plus the RFI mask computed on site. Decodes on the CPU.
* - [`MsgpackReader`](MsgpackReader.md)
  - Reads a list of data files with a thread pool, and hands back MsgpackFiles in filename order.
```

## Running a pipeline (GPU)

A pipeline is a chain of transforms: RFI removal, detrending and mask filling, the peak finder's weights, and dedispersion. It is launched on one chunk of data after another. A chunk is the pipeline's unit of time, as in the rest of pirate: `nt_unpadded` new samples, which is `time_samples_per_chunk` of the dedispersion config (4096 samples, or 4 data files, in our pipelines).

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`ChimePipelineRunner`](ChimePipelineRunner.md)
  - Runs a chain of transforms on a stream of files: decodes them, assembles them into chunks, and launches the chain on each. The results are the chain's globals, and optionally one RFI mask per file. The chain can be a whole search (`ChimeOfflineDedisperser`), or RFI removal alone (`pirate_frb cfrb reproduce_rfimask`).
* - &emsp;&#8627;&nbsp;[`ChimeDequantizationKernel`](ChimeDequantizationKernel.md)
  - *Helper.* Decodes a data file into the intensity (times the prescale) and the RFI mask that the RFI chain runs on. A coarse channel is masked where any of its fine channels is missing.
```

## RFI removal and mask filling (GPU transforms)

Each transform works in place on an intensity array of shape `(nbeams, nfreq, nt_padded)`, and its RFI mask: one bit per (beam, mask channel, time sample), at `nfreq_coarse` channels, which can be fewer than `nfreq` (1024 for CHIME, one per coarse channel). The arrays' `nt_padded = nt_unpadded + nt_postpadding` samples are the chunk followed by its postpadding, the data after it that the chain sees as context (0 samples in the production chain). The postpadding is not a part of the chunk: it comes again at the start of the next one. All other arrays belong to a `PipelineContext`: workspace, state that a transform keeps from one chunk to the next, and named arrays ("globals") that one transform passes to later ones. Each transform declares the arrays that it needs. The context also tells the transforms the chunk's beam ids and `t0`, the absolute index of its first time sample. After the RFI removal, the data are detrended for the last time, and the result is what is dedispersed. The [README](../../configs/chimefrb/README.md) says which transforms do this in our pipelines. The last two transforms of a search, the peak finder's weights and `ChimeDedisperser`, are in the next two sections. `pirate_frb cfrb json2yaml` converts the RFI removal of an old rf_pipelines json config to yaml. To write your own transform, see {ref}`below <chimefrb-writing-transform>`.

A class that is a port of old code says so. The others are new. The numpy reference of a transform or kernel, if it has one, is the class `Reference<name>`, which shows exactly what is computed.

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`PipelineContext`](PipelineContext.md)
  - Owns the GPU arrays that the transforms of a chain declare: workspace, state that is kept from chunk to chunk, and named arrays that one transform passes to later ones.
* - [`PipelineTransform`](PipelineTransform.md)
  - Base class of every transform: the methods that declare arrays, a checked `launch()`, and reading/writing its yaml form.
* - &emsp;&#8627;&nbsp;[`PipelineTransformParams`](PipelineTransformParams.md)
  - *Helper.* The parameters that the transforms of a chain have in common: the length of a chunk, the splines of the detrender, and the random seed. The first constructor argument of every transform.
* - &emsp;&#8627;&nbsp;[`GpuBadChannelMask`](GpuBadChannelMask.md)
  - *Subclass.* Masks a fixed list of bad frequency ranges, in whole channels of the mask. Ranges outside the band are ignored. Port of `rf_pipelines::badchannel_mask`.
* - &emsp;&#8627;&nbsp;[`GpuPolynomialDetrender`](GpuPolynomialDetrender.md)
  - *Subclass.* Fits and subtracts a low-order polynomial in time, per channel and window of `nt_window` samples; masks poorly conditioned rows. Port of `rf_pipelines::polynomial_detrender`.
* - &emsp;&#8627;&nbsp;[`GpuSplineDetrender`](GpuSplineDetrender.md)
  - *Subclass.* Fits and subtracts a regularized cubic spline in frequency, per time sample. Port of `rf_kernels::spline_detrender`.
* - &emsp;&#8627;&nbsp;[`BonsaiMaskFiller`](BonsaiMaskFiller.md)
  - *Subclass.* Bonsai's mask filler: in place on the chunk (not its postpadding), fills masked samples with noise of the running variance *V*<sub>*f*</sub> and applies the running weight *W*<sub>*f*</sub>, giving *x*<sub>*ft*</sub>. Creates the globals `V` and `W`. Port of `rf_kernels::online_mask_filler`, in the form bonsai uses it.
* - &emsp;&emsp;&#8627;&nbsp;[`BonsaiMaskFillingKernel`](BonsaiMaskFillingKernel.md)
  - *Helper.* The kernel the filler runs on each beam, with the algorithm in its docstring.
* - &emsp;&#8627;&nbsp;[`JointFitTransform`](JointFitTransform.md)
  - *Subclass.* Base class of the transforms listed under it, which all fit cubic splines in time and in frequency together. It has what they share: the splines, the data before the chunk, what happens after a failed fit, and the counters.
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
* - &emsp;&#8627;&nbsp;[`PythonTransform`](PythonTransform.md)
  - *Subclass.* Base class of a transform written in python (cupy): define `launch_checked()` and the yaml methods.
* - &emsp;&emsp;&#8627;&nbsp;[`ExamplePythonTransform`](ExamplePythonTransform.md)
  - *Subclass.* A worked example in fifty lines: a 3-sigma clip per channel.
* - &emsp;&emsp;&#8627;&nbsp;[`RfiMaskExtractor`](RfiMaskExtractor.md)
  - *Subclass.* Placed in a chain to mark where the RFI mask is taken (the old mask_counter); copies the mask at that point to the global `extracted_rfi_mask`.
* - &emsp;&emsp;&#8627;&nbsp;[`PipelineContainerBase`](PipelineContainerBase.md)
  - *Subclass.* Base class of a transform that runs other transforms.
* - &emsp;&emsp;&emsp;&#8627;&nbsp;[`Pipeline`](Pipeline.md)
  - *Subclass.* Runs a list of transforms in order; the whole search is one. Constructed from a yaml file, which has the list, and the parameters that the transforms have in common.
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
  - A transform (subclass of `PythonTransform`), the last one of a chain. Runs pirate's `GpuDedisperser`: *x*<sub>*ft*</sub> -> dedispersed trees -> peak finding with the weights &omega;<sub>*dsp*</sub> that an earlier transform has created. If asked, also the variance of the output before weighting, from which `BonsaiSnrmapWeights` computes the weights, and `ChimeRunWriter` a check of them.
```

## Normalization (once per chunk)

The weights &omega;<sub>*dsp*</sub> that make the peak finder's output a signal-to-noise ratio. There are three ways to compute them. Bonsai's running variance estimator, ported to python on the host, measures the variance of the output. `CautiousSnrmapWeights` and `AspirationalSnrmapWeights` predict it from the noise of the input, each for its own detrender.

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`BonsaiSnrmapWeights`](BonsaiSnrmapWeights.md)
  - A transform (subclass of `PythonTransform`), between the mask filler and the dedisperser. From the mask filler's `V` and `W`, and the variance that was measured in the dedisperser's output of the previous chunk: the weights &omega;<sub>*dsp*</sub> and the trigger mask of the chunk. Holds the pieces below.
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
  - A transform (subclass of `PythonTransform`), before the dedisperser. Computes the weights from the global `N_out`, the noise variance of every channel of the dedisperser's input, which an earlier transform has chosen. It needs no feedback from the output. (`pirate_frb.varmap.DetrendedVarianceMap` does most of the work.)
* - [`AspirationalSnrmapWeights`](AspirationalSnrmapWeights.md)
  - A transform (subclass of `PythonTransform`), before the dedisperser. Computes the weights from the RFI mask and the globals `V` and `W`, for data that were detrended with the weights `W`: it adds up the noise along each dispersion sweep, and takes into account how much of it the detrender has removed. It needs no feedback from the output. (`pirate_frb.varmap.DetrenderLossTable` computes the part that the detrender removes.)
```

## Running the whole search on saved data

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`ChimeOfflineDedisperser`](ChimeOfflineDedisperser.md)
  - Runs a `Pipeline` on saved data, one beam after another, with a `ChimePipelineRunner` (`pirate_frb cfrb run_acq`). Writes a run directory per beam. The data are preceded by a time-reversed prelude, whose length the chain's `prelude_timescale` sets.
* - &emsp;&#8627;&nbsp;[`ChimeRunWriter`](ChimeRunWriter.md)
  - *Helper.* Writes the run directory's per-chunk arrays: the triggers, a check of the peak finder's weights, the trigger mask, and the diagnostics of `BonsaiSnrmapWeights`, if the pipeline has one.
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

Every transform is a subclass of `PipelineTransform` (the module docstring of
`pirate_frb.chimefrb.utils` states the whole interface): it processes one chunk of data after another (an intensity array of shape
`(nbeams, nfreq, nt_padded)`, and its RFI mask at `nfreq_coarse` channels), through
`launch(intensity, rfi_mask, ctx, stream=None)`, which the base class supplies and which
checks its arguments before running the transform's `launch_checked()`, and it reads and
writes a yaml form through `to_yaml_dict()` / `from_yaml_dict()`. The arrays have the `nt_unpadded`
samples of the chunk, followed by `nt_postpadding` samples of the data after it (`nt_padded` in all), and a
transform normally treats them all alike. Most of the transforms above
are C++. To write one in python, subclass `PythonTransform`: a constructor that calls
`super().__init__(params)`, a
`initialize_checked(ctx)` if it needs to know the shape of the data, or arrays of its own, a
`launch_checked(intensity, rfi_mask, ctx)` that does the work in
cupy, in place, and a `to_yaml_dict()` / `from_yaml_dict()` pair:

```python
# my_transforms.py
import cupy as cp
import numpy as np
from pirate_frb.chimefrb import PythonTransform
from pirate_frb.chimefrb.utils import register_transform, unpack_rfi_mask

@register_transform                                                          # a yaml file can name it
class ChannelNormalizer(PythonTransform):
    """Divides each channel by its rms, estimated with an averaging time of 'tau' seconds."""

    def __init__(self, params, tau):
        super().__init__(params)                                             # params: see below
        self.tau = float(tau)
        self.prelude_timescale = self.tau                                    # how long it takes to settle, see below

    def initialize_checked(self, ctx):
        # Unlike the constructor, this method knows the data: self.nbeams, self.nfreq, self.dt_sample, ...
        chunk_seconds = self.nt_unpadded * self.dt_sample
        self.decay = float(np.exp(-chunk_seconds / self.tau))                # from one chunk to the next

        # The arrays that this transform needs: two that are kept from chunk to chunk, and one for later transforms.
        shape = (self.nfreq,)                                                # per beam. The arrays have shape (nbeams, nfreq)
        self.pa_sum_x2 = self.create_array(ctx, 'sum_x2', shape, 'float32', is_global=False, persistent=True)
        self.pa_sum_n = self.create_array(ctx, 'sum_n', shape, 'float32', is_global=False, persistent=True)
        self.pa_var = self.create_array(ctx, 'channel_var', shape, 'float32', is_global=True, persistent=False)

    def launch_checked(self, intensity, rfi_mask, ctx):
        # Without the postpadding, which comes again in the next chunk.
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
class_name: Pipeline

nt_unpadded: 4096
nt_postpadding: 1024
detrender_nt_node: 512
detrender_nfreq_intervals: 6
seed: 137

transforms:
- include: $PIRATE/configs/chimefrb/rfi_21_03_07_nested_box.yml
- {class_name: ChannelNormalizer, tau: 60.0}
- class_name: MaskFillingJointDetrender
  variance_timescale: 200.0
  reweighting_timescale: 400.0
  mask_fill_variance_floor: 0.02
- {class_name: BonsaiSnrmapWeights, nfreq_bins: 16, nbins: 8}
- {class_name: ChimeDedisperser, unweighted_dd_variance: true}
```

Then give both files to `run_acq` (or to `time_pipeline`, to see how fast it is). Nothing in pirate has to be changed:

```
pirate_frb cfrb run_acq my_pipeline.yml ACQDIR --module my_transforms.py --outdir OUTDIR \
    --dedispersion $PIRATE/configs/chimefrb/dedisperser_nosb.yml
```

`--max-chunks 20 --no-prelude` makes a first test short. The other parts of the search can be replaced in the same way. For example,
a transform that computes the peak finder's weights in a new way takes the place of `BonsaiSnrmapWeights`, and creates the globals
`snrmap_weights_{i}`, which `ChimeDedisperser` reads. The run directory then has no diagnostics of `BonsaiSnrmapWeights`, but
its files `nmsq_tree<i>.npy` still say whether the weights are right (see `ChimeRunReader`). The table of globals in
[notes/chimefrb](../../notes/chimefrb.md) says who creates and who reads what.

A transform declares its arrays with `create_array()`, whose two flags say what kind of array it is. (The `PipelineContext`
docstring has more.) Shapes are per beam.

| | `persistent=False` | `persistent=True` |
|---|---|---|
| `is_global=False` | workspace ("scratch"), undefined at the start of a launch | keeps its contents from chunk to chunk ("pstate"), and is zero before the first one |
| `is_global=True` | for later transforms, and for the caller | the same, but kept from chunk to chunk, so an earlier transform can use it too |

What a transform remembers from one chunk to the next must be in persistent arrays, not in python attributes. Then the transform also works if
there are several batches of beams: one chain processes all of them, and the context keeps their arrays apart. (If you have a reason to keep state
elsewhere, call `self.require_single_batch()` in `initialize_checked()`.)

`attach_global()` gives a transform access to a global that another transform creates. Two special cases:

- `create_array(..., is_global=True, export=True)`: a transform inside an `RfiMaskPipeline` creates the global in the outermost
  pipeline. The caller and later transforms outside can then read it. (Otherwise the elements of an
  `RfiMaskPipeline` have globals of their own.)
- `attach_global(..., persistent=True)`: for a global that was created with `persistent=True`. Its creator can be a *later* transform. Then
  the transform sees the values of the previous chunk, or zeros in the first chunk.

To run a chain by hand, construct its context, and allocate it. (`ChimePipelineRunner` does this for a stream of files.) The context
needs a dedispersion plan, which also says what the data look like:

```python
chain = Pipeline.read_yaml_file('my_pipeline.yml')
config = DedispersionConfig.from_yaml('dedisperser_nosb.yml')
ctx = PipelineContext(chain, chain.make_plan(config, input_freq_descending=True))
ctx.allocate()
# In time order, and ichunk = 0, 1, 2, ... The arrays have nt_padded samples: a chunk and its postpadding.
for (ichunk, (intensity, rfi_mask, t0)) in enumerate(chunks):
    (ctx.beam_ids, ctx.t0, ctx.ichunk) = ([beam_id], t0, ichunk)
    chain.launch(intensity, rfi_mask, ctx)
    var = ctx.get_global('channel_var')        # valid until the next launch
```

This is for one batch of beams. With several, each chunk is launched once for each batch: see the docstring of `PipelineContext`.

The mask is a cupy uint32 array of shape `(nbeams, nfreq_coarse, nt_padded//32)`, one bit per sample,
a set bit meaning good data. `unpack_rfi_mask(rfi_mask, nfreq)` (in `pirate_frb.chimefrb.utils`)
turns it into a bool array of the intensity's shape, and `rfi_mask &= pack_rfi_mask(keep)` masks
the samples where `keep` is False, with `keep` at the mask's resolution,
`(nbeams, nfreq_coarse, nt_padded)`. The intensity at a masked sample can be NaN, so select it out
(`cp.where(good, intensity, 0)`) rather than multiply it by zero.

`ExamplePythonTransform` is a complete example in fifty lines, and the `PythonTransform`
docstring states the contract (`launch_checked()` gets checked cupy arrays, views of the
caller's, with the pipeline's stream current). `PythonTransform` is plain python, in
`pirate_frb/chimefrb/PythonTransform.py`. Its base class is C++, and checks the arguments of
`launch()`: a failed check raises `RuntimeError` with a message starting with your class's name
(`ChannelNormalizer.launch(): expected 'rfi_mask' of shape (1, 64, 2), got (1, 64, 1)`).
Forgetting `super().__init__()` is a `TypeError` at construction; forgetting
`launch_checked()` is a `NotImplementedError` at the first launch. Forgetting
`@register_transform` is a `ValueError` when the pipeline file is read, or the pipeline is cloned.

The first constructor argument of every transform, `params`, is a `PipelineTransformParams`: what the transforms of a chain have in
common. The reader makes it from the keys at the root of the pipeline file. It has the length of a chunk, the splines of the detrenders and the random seed.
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

A transform that RUNS other transforms subclasses `PipelineContainerBase` instead, one level
further down. That is how the yaml reader knows to pass `classes` on
to it, so that the elements it holds are resolved too.

```{toctree}
:hidden:
:maxdepth: 1

AspirationalSnrmapWeights
AspirationalVarianceEstimator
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
ChimePipelineRunner
ChimeRunReader
ChimeRunWriter
ChimeTransferMatrix
ChimeTreeAdapter
ChimeVarianceEstimator
ChimeVarianceRingbuf
ExamplePythonTransform
GpuBadChannelMask
GpuClipperBase
GpuIntensityClipper
GpuNestedBoxClipper
GpuPolynomialDetrender
GpuSplineDetrender
GpuStdDevClipper
GpuWiDownsamplingKernel
GpuWrmsKernel
JointDetrender
JointFitTransform
joint_spline_fit
MaskFillingJointDetrender
MsgpackFile
MsgpackReader
Pipeline
PipelineContainerBase
PipelineContext
PipelineTransform
PipelineTransformParams
PythonTransform
ReferenceBonsaiSnrmapWeights
RfiMaskExtractor
RfiMaskPipeline
TreeGeometry
```
