# chimefrb

Pieces of the old CHIME FRB search, ported to pirate: a reader for its data files, so that old
data can be processed with pirate; GPU ports of the transforms in its production RFI chain and of
its mask filler; its running normalization (bonsai's variance estimator) around pirate's
dedisperser; a driver that runs the whole search on saved data (`pirate_frb cfrb run_acq`); and
readers for the run directories of pirate and of the old pipeline, which
`pirate_frb cfrb show_run` reports on and `pirate_frb cfrb compare_runs` compares. See [notes/chimefrb](../../notes/chimefrb.md) for the
porting rules this subpackage follows, and for how it is spot-checked against the original code.

The classes are grouped by where they sit in the search, in the order the data flows through
them: data files &rarr; pre-dedisperser &rarr; dedisperser &rarr; normalization &rarr; run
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

## Pre-dedisperser (GPU)

Data files &rarr; (intensity, RFI mask) &rarr; RFI chain, ending in the mask filler &rarr; *x*<sub>*ft*</sub>, the array that is dedispersed.

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`ChimePipeline`](ChimePipeline.md)
  - Drives a stream of chunks through decode and the RFI chain; hands back one RFI mask per chunk, and, with a chain that ends in the mask filler, the dedisperser's input *x*<sub>*ft*</sub> (a view of the chain's block). Also used alone by `pirate_frb cfrb reproduce_rfimask`.
* - &emsp;&#8627;&nbsp;[`ChimePipelineConfig`](ChimePipelineConfig.md)
  - *Helper.* A pipeline described by three yaml files (pipeline, RFI removal, dedispersion). Builds its chain.
* - &emsp;&#8627;&nbsp;[`ChimeDequantizationKernel`](ChimeDequantizationKernel.md)
  - *Helper.* Decodes one block of data files into the intensity (times the prescale) and the RFI mask that the RFI chain runs on. A coarse channel is masked where any of its fine channels is missing.
```

## RFI chain (GPU transforms)

Each transform works in place on a block of intensity, of shape `(nbeams, nfreq, nt_padded)`, and its RFI mask: one bit per (beam, mask channel, time sample), at `nfreq_rfi` channels, which can be fewer than `nfreq` (1024 for CHIME, one per coarse channel). The block's `nt_padded = nt_unpadded + nt_postpadding` samples are the block proper followed by its postpadding, the data after it that the chain sees as context (0 samples in the production chain). All other arrays belong to a `PipelineContext`: workspace, state that a transform keeps from one block to the next, and named arrays ("globals") that one transform passes to later ones. Each transform declares the arrays that it needs. The context also tells the transforms the block's beam ids and `t0`, the absolute index of its first time sample. The last element of a chain file is normally a mask filler, `BonsaiMaskFiller` or `MaskFillingJointDetrender`, whose output is what is dedispersed, and which creates the globals `V` and `W`, its running variance and weight per channel, every 32 samples. For a search, `ChimeOfflineDedisperser` appends a `BonsaiSnrmapWeights` (see "Normalization" below). `Pipeline` and `RfiMaskPipeline` read the old rf_pipelines json configs (`Pipeline.read_json_file`), and `pirate_frb cfrb json2yaml` converts one to yaml and appends the mask filler; the yaml's root records `nt_unpadded`, `nt_postpadding` and, for a chain with a mask filler, the random `seed`. Reading a chain with a mask filler takes the length of a time sample, `dt_sample` (in seconds), as an argument. To write your own transform, see {ref}`below <chimefrb-writing-transform>`.

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`PipelineContext`](PipelineContext.md)
  - Owns the GPU arrays that the transforms of a chain declare: workspace, state that is kept from block to block, and named arrays that one transform passes to later ones.
* - [`GpuTransform`](GpuTransform.md)
  - Base class of every transform: the block geometry (nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding), the methods that declare arrays, a checked `launch()`, and reading/writing its yaml form.
* - &emsp;&#8627;&nbsp;[`GpuBadChannelMask`](GpuBadChannelMask.md)
  - *Subclass.* Masks a fixed list of bad frequency ranges, in whole channels of the mask. Port of `rf_pipelines::badchannel_mask`.
* - &emsp;&#8627;&nbsp;[`GpuPolynomialDetrender`](GpuPolynomialDetrender.md)
  - *Subclass.* Fits and subtracts a low-order polynomial in time, per channel and chunk; masks poorly conditioned rows. Port of `rf_pipelines::polynomial_detrender`.
* - &emsp;&#8627;&nbsp;[`GpuSplineDetrender`](GpuSplineDetrender.md)
  - *Subclass.* Fits and subtracts a regularized cubic spline in frequency, per time sample. Port of `rf_kernels::spline_detrender`.
* - &emsp;&#8627;&nbsp;[`GpuJointDetrender`](GpuJointDetrender.md)
  - *Subclass.* Fits and subtracts cubic splines in time and in frequency jointly (a weighted least-squares projection, CUDA kernels), with a lookback from the previous block in its persistent state. Not part of the old code; its numpy reference is `ReferenceJointDetrender`.
* - &emsp;&#8627;&nbsp;[`BonsaiMaskFiller`](BonsaiMaskFiller.md)
  - *Subclass.* The mask filler, normally the chain's last element: in place on the block's unpadded part, fills masked samples with noise of the running variance *V*<sub>*f*</sub> and applies the running weight *W*<sub>*f*</sub>, giving *x*<sub>*ft*</sub>. Creates the globals `V` and `W`. Port of `rf_kernels::online_mask_filler`, in the form bonsai uses it.
* - &emsp;&emsp;&#8627;&nbsp;[`BonsaiMaskFillingKernel`](BonsaiMaskFillingKernel.md)
  - *Helper.* The kernel the filler runs on each beam, with the algorithm in its docstring.
* - &emsp;&#8627;&nbsp;[`MaskFillingJointDetrender`](MaskFillingJointDetrender.md)
  - *Subclass.* The other mask filler, in place of a `GpuJointDetrender` and a `BonsaiMaskFiller`: detrends and fills the mask together (three spline fits, with `BonsaiMaskFiller`'s running variance and weight), so that the variance of the output, also after dedispersion, does not depend on the mask. Not part of the old code; its numpy reference is `ReferenceMaskFillingJointDetrender`.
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
  - *Subclass.* Masks boxes in the (frequency, time) plane with RFI too weak to be seen in single samples, such as digital TV: compares the sums of the smaller boxes inside each box with independent noise. Not part of the old code; its numpy reference is `ReferenceNestedBoxClipper`.
* - &emsp;&#8627;&nbsp;[`GpuPythonTransform`](GpuPythonTransform.md)
  - *Subclass.* Base class of a transform written in python (cupy): define `launch_checked()` and the yaml methods.
* - &emsp;&emsp;&#8627;&nbsp;[`ExamplePythonTransform`](ExamplePythonTransform.md)
  - *Subclass.* A worked example in fifty lines: a 3-sigma clip per channel.
* - &emsp;&emsp;&#8627;&nbsp;[`RfiMaskExtractor`](RfiMaskExtractor.md)
  - *Subclass.* Placed in a chain to mark where the RFI mask is taken (the old mask_counter); copies the mask at that point to the global `extracted_rfi_mask`.
* - &emsp;&emsp;&#8627;&nbsp;[`GpuContainerBase`](GpuContainerBase.md)
  - *Subclass.* Base class of a transform that runs other transforms.
* - &emsp;&emsp;&emsp;&#8627;&nbsp;[`Pipeline`](Pipeline.md)
  - *Subclass.* Runs a list of transforms in order; the whole RFI chain is one. Reads the old rf_pipelines json configs. Port of `rf_pipelines::pipeline`.
* - &emsp;&emsp;&emsp;&#8627;&nbsp;[`RfiMaskPipeline`](RfiMaskPipeline.md)
  - *Subclass.* Runs a list of transforms at the resolution of the RFI mask: on a copy of the intensity downsampled to `nfreq_rfi` channels, and on the caller's mask. Port of `rf_pipelines::wi_sub_pipeline`.
```

## Dedisperser (GPU)

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`ChimeDedisperser`](ChimeDedisperser.md)
  - One beam through pirate's GPU kernels: *x*<sub>*ft*</sub> -> dedispersed trees -> peak finding with the caller's weights &&omega;;<sub>*dsp*</sub>. Also the sum of squares (acc) that normalization reads.
```

## Normalization (CPU, once per block)

Bonsai's running variance estimator, ported to python on the host: it chooses the weights &omega;<sub>*dsp*</sub> that make the peak finder's output a signal-to-noise ratio.

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`BonsaiSnrmapWeights`](BonsaiSnrmapWeights.md)
  - A transform (subclass of `GpuPythonTransform`), the last one of a chain. From the mask filler's `V` and `W`, and the variance that was measured in the dedisperser's output of the previous block: the weights &omega;<sub>*dsp*</sub> and the trigger mask of the block. Holds the pieces below.
* - [`ChimeRunningWeights`](ChimeRunningWeights.md)
  - The same outside of a chain, in bonsai's order: once per chunk, after it is dedispersed. Used only by tests, as a reference.
* - &emsp;&#8627;&nbsp;[`ChimeTreeAdapter`](ChimeTreeAdapter.md)
  - *Helper.* The conventions that map pirate's trees onto the estimator: its arguments per tree, and its weights and trigger mask in the dedisperser's layout.
* - &emsp;&#8627;&nbsp;[`ChimeVarianceRingbuf`](ChimeVarianceRingbuf.md)
  - *Helper.* The variance record, one per beam: the mask filler's variance in a few frequency bins per chunk, evaluated along dispersion sweeps.
* - &emsp;&#8627;&nbsp;[`ChimeTransferMatrix`](ChimeTransferMatrix.md)
  - *Helper.* Per tree, the matrix T from the variance record to the predicted mean square per DM bin, and the measured binned mean square m from acc.
* - &emsp;&#8627;&nbsp;[`ChimeVarianceEstimator`](ChimeVarianceEstimator.md)
  - *Helper, one per tree.* Bonsai's estimator: bin weights &Omega; from predicted and measured variance, interpolated to &omega;; and the trigger mask.
```

## Running the whole search on saved data

```{list-table}
:widths: 36 64
:width: 100%
:class: chimefrb-classes

* - [`ChimeOfflineDedisperser`](ChimeOfflineDedisperser.md)
  - One beam of saved data end to end (`pirate_frb cfrb run_acq`): `ChimePipeline`, with a chain that ends in the mask filler, followed by `BonsaiSnrmapWeights`, and `ChimeDedisperser`, into a run directory. The data are preceded by a time-reversed prelude, whose length the chain's `prelude_timescale` sets.
* - &emsp;&#8627;&nbsp;[`ChimeRunWriter`](ChimeRunWriter.md)
  - *Helper.* Writes the run directory's per-chunk arrays (triggers, weights, trigger mask, estimator state).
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
`(nbeams, nfreq, nt_padded)` block of intensity, and its RFI mask at `nfreq_rfi` channels, through
`launch(intensity, rfi_mask, ctx, stream=None)`, which the base class supplies and which
checks its arguments before running the transform's `launch_checked()`, and it reads and
writes a yaml form through `to_yaml_dict()` / `from_yaml_dict()`. The block is `nt_unpadded`
samples followed by `nt_postpadding` samples of the data after it (`nt_padded` in all), and a
transform normally treats them all alike. The ported transforms, `GpuNestedBoxClipper`, `GpuJointDetrender`,
`BonsaiMaskFiller` and `MaskFillingJointDetrender` are C++. To write one in python, subclass `GpuPythonTransform`: a constructor that calls
`super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)`, a
`declare_arrays(ctx)` if it needs arrays of its own, a
`launch_checked(intensity, rfi_mask, ctx)` that does the work in
cupy, in place, and a `to_yaml_dict()` / `from_yaml_dict()` pair:

```python
class MyTransform(GpuPythonTransform):
    def __init__(self, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, tau):
        super().__init__(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding)
        self.tau = float(tau)

    def declare_arrays(self, ctx):
        self.pa_avg = self.add_pstate(ctx, 'avg', (self.nbeams, self.nfreq), 'float32')
        self.pa_V = self.create_global(ctx, 'V', (self.nbeams, self.nfreq), 'float32')

    def launch_checked(self, intensity, rfi_mask, ctx):
        (avg, V) = (ctx[self.pa_avg], ctx[self.pa_V])
        ...   # cupy code, in place; the pipeline's stream is current

    def to_yaml_dict(self):
        return {'class_name': 'MyTransform', 'tau': self.tau}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding):
        cls.check_yaml_keys(d, ['tau'])
        return cls(nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding, tau=d['tau'])
```

The three kinds of arrays are described in the `PipelineContext` docstring. A transform declares scratch arrays
with `add_scratch()`; arrays that keep their contents from block to block with `add_pstate()`; an array for
later transforms with `create_global()`; and an array that an earlier transform has created with
`attach_global()`. Two flags are for special cases:

- `create_global(..., export=True)`: a transform inside an `RfiMaskPipeline` creates the global in the outermost
  pipeline. The caller and later transforms outside can then read it. (Otherwise the elements of an
  `RfiMaskPipeline` have globals of their own.)
- `attach_global(..., previous_launch=True)`: the transform reads a global that a *later* transform creates, and gets the
  values of the previous launch, or zeros in the first launch. The creator can also be the caller, with
  `ctx.create_global()`.

To run a chain, construct its context, and allocate it:

```python
ctx = PipelineContext(chain)
ctx.allocate()
for (intensity, rfi_mask, t0) in blocks:       # in time order
    (ctx.beam_ids, ctx.t0) = ([beam_id], t0)
    chain.launch(intensity, rfi_mask, ctx)
    V = ctx.get_global('V')                    # valid until the next launch
```

The mask is a cupy uint32 array of shape `(nbeams, nfreq_rfi, nt_padded//32)`, one bit per sample,
a set bit meaning good data. `unpack_rfi_mask(rfi_mask, nfreq)` (in `pirate_frb.chimefrb.utils`)
turns it into a bool array of the intensity's shape, and `rfi_mask &= pack_rfi_mask(keep)` masks
the samples where `keep` is False, with `keep` at the mask's resolution,
`(nbeams, nfreq_rfi, nt_padded)`. The intensity at a masked sample can be NaN, so select it out
(`cp.where(good, intensity, 0)`) rather than multiply it by zero.

`ExamplePythonTransform` is a complete example in fifty lines, and the `GpuPythonTransform`
docstring states the contract (`launch_checked()` gets checked cupy arrays, views of the
caller's, with the pipeline's stream current). `GpuPythonTransform` is plain python, in
`pirate_frb/chimefrb/GpuPythonTransform.py`. Its base class is C++, and checks the arguments of
`launch()`: a failed check raises `RuntimeError` with a message starting with your class's name
(`MyTransform.launch(): expected 'rfi_mask' of shape (1, 64, 2), got (1, 64, 1)`).
Forgetting `super().__init__()` is a `TypeError` at construction; forgetting
`launch_checked()` is a `NotImplementedError` at the first launch. A class defined outside
`pirate_frb.chimefrb` is handed to the yaml reader as `classes=[MyTransform]`. A factory that
needs a value that its yaml dict does not hold (the length of a time sample `dt_sample`, or the
chain's random seed, which a chain file stores at its root) names it in the class attribute
`yaml_context_keys`, and the reader passes it by keyword, as it does for `BonsaiMaskFiller`.

A transform that RUNS other transforms subclasses `GpuContainerBase` instead, one level
further down. That is how the yaml reader knows to pass `classes`, and the reader context, on
to it, so that the elements it holds are resolved and built too.

```{toctree}
:hidden:
:maxdepth: 1

AssembledChunk
AssembledChunkReader
BonsaiMaskFiller
BonsaiMaskFillingKernel
BonsaiRunReader
BonsaiSnrmapWeights
ChimeDedisperser
ChimeDequantizationKernel
ChimeOfflineDedisperser
ChimePipeline
ChimePipelineConfig
ChimeRunningWeights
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
GpuJointDetrender
GpuNestedBoxClipper
GpuPolynomialDetrender
GpuPythonTransform
GpuSplineDetrender
GpuStdDevClipper
GpuTransform
GpuWiDownsamplingKernel
GpuWrmsKernel
MaskFillingJointDetrender
Pipeline
PipelineContext
RfiMaskExtractor
RfiMaskPipeline
TreeGeometry
```
