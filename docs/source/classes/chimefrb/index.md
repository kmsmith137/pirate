# chimefrb

Pieces of the old CHIME FRB search, ported to pirate: a reader for its data files, so that
old data can be processed with pirate, GPU ports of the transforms in its production
RFI chain, and the two containers that chain them. See
[notes/chimefrb](../../notes/chimefrb.md) for the porting rules this subpackage follows,
and for how it is spot-checked against the original code.

Every transform is a subclass of `GpuTransform` (the module docstring of
`pirate_frb.chimefrb.utils` states the whole interface): it processes one
`(nbeams, nfreq, ntime)` block through `launch(intensity, weights, scratch, stream=None)`,
which the base class supplies and which checks its arguments before running the
transform's `launch_checked()`, and it reads and writes a yaml form through
`to_yaml_dict()` / `from_yaml_dict()`. The five ported transforms are C++; a transform
written in python subclasses `GpuPythonTransform`, a plain python class on top of the
base. `Pipeline` runs a list of transforms in order; `RfiMaskPipeline` runs a list on a
downsampled copy of the data and feeds the mask back. Both read the old rf_pipelines json
configs (`Pipeline.read_json_file`), and `pirate_frb cfrb json2yaml` converts one to yaml.
`RfiMaskExtractor` marks the point in a chain where the RFI mask is taken, and packs it;
`ChimePreDedisperser` drives a whole stream of chunks through a chain and hands back one
mask per chunk, which is how `pirate_frb cfrb reproduce_rfimask` compares pirate's masks
with the ones the telescope saved. After dedispersion, `ChimeVarianceRingbuf` and
`ChimeVarianceEstimator` port bonsai's running variance estimator, which normalizes each
tree's output, to python on the host, and `ChimeTransferMatrix` supplies the estimator's
transfer matrix for pirate's trees, and the mean square it predicts. `ChimeDedisperser` is
the dedisperser in between: one beam through pirate's kernels, with peak-finding weights set
by the caller, and the sum of squares that the estimator reads. `ChimeTreeAdapter` connects
the two: the estimator's arguments for each of pirate's trees, and its weights and trigger
mask in the dedisperser's layout. `ChimeRunningWeights` holds one beam's estimator state, and
gives the weights for the next chunk and the trigger mask of this one, once per chunk.
`ChimeOfflineDedisperser` runs the whole search on one beam of saved data, from files to a run
directory of triggers (`pirate_frb cfrb run_acq`), with running weights from
`ChimeRunningWeights`; `ChimeRunWriter` writes the run directory's per-chunk arrays, and
`ChimeRunReader` reads it. `BonsaiRunReader` reads the old pipeline's run directories
(`misc/chimefrb/02-run-oldpipe.py`), with the accessors `ChimeRunReader` has too, in the same
terms (`TreeGeometry` describes one tree in them), which is what lets `pirate_frb cfrb
compare_runs` compare two runs of either code.

**Writing your own transform.** Subclass `GpuPythonTransform`: a constructor that calls
`super().__init__(nbeams, nfreq, ntime)`, a `launch_checked(intensity, weights, scratch)`
that does the work in cupy, in place, and a `to_yaml_dict()` / `from_yaml_dict()` pair:

```python
class MyTransform(GpuPythonTransform):
    def __init__(self, nbeams, nfreq, ntime, sigma=3.0):
        super().__init__(nbeams, nfreq, ntime)
        self.sigma = float(sigma)

    def launch_checked(self, intensity, weights, scratch):
        ...   # cupy code, in place; the pipeline's stream is current

    def to_yaml_dict(self):
        return {'class_name': 'MyTransform', 'sigma': self.sigma}

    @classmethod
    def from_yaml_dict(cls, d, nbeams, nfreq, ntime):
        cls.check_yaml_keys(d, ['sigma'])
        return cls(nbeams, nfreq, ntime, sigma=d['sigma'])
```

`ExamplePythonTransform` is a complete example in forty lines, and the `GpuPythonTransform`
docstring states the contract (`launch_checked()` gets checked cupy arrays, views of the
caller's, with the pipeline's stream current). `GpuPythonTransform` is plain python, in
`pirate_frb/chimefrb/GpuPythonTransform.py`; what it inherits from the C++ base is python
too (`launch()`, in `cpp_transforms.py`) except the argument checking, and a failed check
raises `RuntimeError` with a message starting with your class's name
(`MyTransform.launch(): expected 'weights' of shape (1, 64, 64), got (1, 64, 32)`).
Forgetting `super().__init__()` is a `TypeError` at construction; forgetting
`launch_checked()` is a `NotImplementedError` at the first launch. A class defined outside
`pirate_frb.chimefrb` is handed to the yaml reader as `classes=[MyTransform]`.

A transform that RUNS other transforms subclasses `GpuContainerBase` instead, one level
further down. That is how the yaml reader knows to pass `classes` on to it, so that the
elements it holds are resolved too.

The table and the sidebar below are ALPHABETICAL -- keep a new class in order rather than
next to its relatives. The subpackage is large enough that finding a name beats reading a
grouping, and the paragraphs above are where the relationships are explained.

| Class | Description |
|---|---|
| [`AssembledChunk`](AssembledChunk.md) | One "assembled_chunk in msgpack format" data file, and its decode methods |
| [`AssembledChunkReader`](AssembledChunkReader.md) | Reads a list of those files with a thread pool, and hands them back in filename order |
| [`BonsaiRunReader`](BonsaiRunReader.md) | Reads a run directory of the old pipeline run offline (`misc/chimefrb/02-run-oldpipe.py`): bonsai's triggers, weights and mask filler, and the RFI chain's masks, with the accessors it shares with `ChimeRunReader` |
| [`ChimeDedisperser`](ChimeDedisperser.md) | Dedisperses one beam with pirate's kernels and peak-finds with the caller's weights; also the sum of squares the variance estimator needs |
| [`ChimeDequantizationKernel`](ChimeDequantizationKernel.md) | Turns one chunk's raw arrays into the (intensity, weights) pair a chain runs on, on the GPU |
| [`ChimeOfflineDedisperser`](ChimeOfflineDedisperser.md) | Searches one beam of saved data: the front end (after a time-reversed prelude that settles the mask filler), the dedisperser and running weights, into a run directory |
| [`ChimePreDedisperser`](ChimePreDedisperser.md) | Runs a chain on a stream of chunks and hands back one RFI mask per chunk: the driver around everything else here |
| [`ChimeRunningWeights`](ChimeRunningWeights.md) | Bonsai's running estimator for one beam of the dedisperser, once per chunk: the weights for the next chunk and the trigger mask of this one (host only) |
| [`ChimeRunReader`](ChimeRunReader.md) | Reads a run directory of `ChimeOfflineDedisperser`: the triggers, weights and variance of the SNR per chunk, with DM and time, and with running weights the trigger mask and the estimator's state; also the accessors it shares with `BonsaiRunReader` |
| [`ChimeRunWriter`](ChimeRunWriter.md) | Writes the per-chunk arrays of a run directory, one chunk of a `ChimeDedisperser` at a time |
| [`ChimeTransferMatrix`](ChimeTransferMatrix.md) | The variance estimator's transfer matrix T for each of pirate's trees, and the binned mean square of a tree's output that T predicts |
| [`ChimeTreeAdapter`](ChimeTreeAdapter.md) | The conventions that connect the variance estimator to pirate's trees: its arguments per tree, and its weights and trigger mask in the dedisperser's layout (host only) |
| [`ChimeVarianceEstimator`](ChimeVarianceEstimator.md) | Bonsai's running variance estimator, for one tree: the bin weights that normalize the dedisperser's output, their interpolation to DMs, and the trigger mask (host only) |
| [`ChimeVarianceRingbuf`](ChimeVarianceRingbuf.md) | The variance record, one per beam: the mask filler's predicted variance in a few frequency bins, kept per chunk and evaluated along dispersion sweeps (host only) |
| [`ExamplePythonTransform`](ExamplePythonTransform.md) | A worked example of a cupy transform: a 3-sigma clip per channel |
| [`GpuBadChannelMask`](GpuBadChannelMask.md) | Zeroes the weights of whole frequency channels (a port of `rf_pipelines::badchannel_mask`) |
| [`GpuClipperBase`](GpuClipperBase.md) | What the chimefrb RFI clippers share on top of `GpuTransform`: axis, downsampling, the per-row statistic |
| [`GpuContainerBase`](GpuContainerBase.md) | Base class of a transform that RUNS other transforms: what `Pipeline` and `RfiMaskPipeline` share |
| [`GpuIntensityClipper`](GpuIntensityClipper.md) | Zeroes the weights of samples more than `sigma` standard deviations from a weighted mean; the chain's principal flagger (a port of `rf_kernels::intensity_clipper`) |
| [`GpuMaskFillingKernel`](GpuMaskFillingKernel.md) | Fills masked samples with noise and applies a slowly varying weight, turning a chain's (intensity, weights) pair into the one array that is dedispersed (a port of `rf_kernels::online_mask_filler`) |
| [`GpuPolynomialDetrender`](GpuPolynomialDetrender.md) | Fits and subtracts a polynomial in time per channel and chunk, zeroing the weights of poorly conditioned rows (a port of `rf_pipelines::polynomial_detrender`) |
| [`GpuPythonTransform`](GpuPythonTransform.md) | Base class of a transform written in python: what to define, and the contract `launch_checked()` gets |
| [`GpuSplineDetrender`](GpuSplineDetrender.md) | Fits and subtracts a regularized cubic spline in frequency, per time sample (a port of `rf_kernels::spline_detrender`) |
| [`GpuStdDevClipper`](GpuStdDevClipper.md) | Zeroes channels or time samples whose variance is an outlier (a port of `rf_kernels::std_dev_clipper`) |
| [`GpuTransform`](GpuTransform.md) | Base class of every transform, C++ or python: the geometry and the checked `launch()` |
| [`GpuWiDownsamplingKernel`](GpuWiDownsamplingKernel.md) | Reduces an (intensity, weights) pair by `(Df, Dt)`, summing the weights rather than averaging them (a port of `rf_kernels::wi_downsampler`) |
| [`GpuWrmsKernel`](GpuWrmsKernel.md) | The weighted mean and variance of each row, refined by iterated sigma clipping; the statistic both clippers are built on (a port of `rf_kernels::weighted_mean_rms`) |
| [`GpuWtUpsamplingKernel`](GpuWtUpsamplingKernel.md) | Zeroes the full-resolution weights under masked low-resolution cells (a port of `rf_kernels::weight_upsampler`) |
| [`Pipeline`](Pipeline.md) | Runs a list of transforms in order on one block (a port of `rf_pipelines::pipeline`) |
| [`RfiMaskExtractor`](RfiMaskExtractor.md) | The transform whose position in a chain defines the RFI mask, and which packs it (the old `mask_counter` in its mask-saving role) |
| [`RfiMaskPackingKernel`](RfiMaskPackingKernel.md) | Packs the weights a chain leaves behind into a data file's bit-packed RFI mask, on the GPU |
| [`RfiMaskPipeline`](RfiMaskPipeline.md) | Runs a list of transforms on a downsampled copy and feeds the mask back (a port of `rf_pipelines::wi_sub_pipeline`) |
| [`TreeGeometry`](TreeGeometry.md) | One tree of a run, in the terms both run readers share: its coarse trigger cells, their reporting lag, and its trials' widths and bands |

```{toctree}
:hidden:
:maxdepth: 1

AssembledChunk
AssembledChunkReader
BonsaiRunReader
ChimeDedisperser
ChimeDequantizationKernel
ChimeOfflineDedisperser
ChimePreDedisperser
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
GpuMaskFillingKernel
GpuPolynomialDetrender
GpuPythonTransform
GpuSplineDetrender
GpuStdDevClipper
GpuTransform
GpuWiDownsamplingKernel
GpuWrmsKernel
GpuWtUpsamplingKernel
Pipeline
RfiMaskExtractor
RfiMaskPackingKernel
RfiMaskPipeline
TreeGeometry
```
