# vibe_coded

Exploratory code for searching data with pipelines: the pipelines themselves (`Pipeline`, `PipelineContext`, `PipelineTransform`), and the
transforms that are not ports of the old CHIME search. Most of it was written with an LLM, and not reviewed line by line.

The ports, and the programs that search CHIME's saved data, are in [chimefrb](../chimefrb/index.md), which is built on this subpackage. That page describes
the classes of both subpackages, in the order in which the data flow through a search. This subpackage doesn't use `chimefrb`, and the rest of pirate uses
neither.

(Keep a new class in its category on the chimefrb page, and in alphabetical order in the toctree at the end of this file.)

(writing-transform)=
## Writing your own transform

Every transform is a subclass of `PipelineTransform` (the module docstring of
`pirate_frb.vibe_coded.utils` states the whole interface): it processes one chunk of data after another (an intensity array of shape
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
from pirate_frb.vibe_coded import PythonTransform
from pirate_frb.vibe_coded.utils import register_transform, unpack_rfi_mask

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
[notes/vibe_coded](../../notes/vibe_coded.md) says who creates and who reads what.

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
a set bit meaning good data. `unpack_rfi_mask(rfi_mask, nfreq)` (in `pirate_frb.vibe_coded.utils`)
turns it into a bool array of the intensity's shape, and `rfi_mask &= pack_rfi_mask(keep)` masks
the samples where `keep` is False, with `keep` at the mask's resolution,
`(nbeams, nfreq_coarse, nt_padded)`. The intensity at a masked sample can be NaN, so select it out
(`cp.where(good, intensity, 0)`) rather than multiply it by zero.

`ExamplePythonTransform` is a complete example in fifty lines, and the `PythonTransform`
docstring states the contract (`launch_checked()` gets checked cupy arrays, views of the
caller's, with the pipeline's stream current). `PythonTransform` is plain python, in
`pirate_frb/vibe_coded/PythonTransform.py`. Its base class is C++, and checks the arguments of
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
further down. It supplies what containers share.

```{toctree}
:hidden:
:maxdepth: 1

AspirationalSnrmapWeights
AspirationalVarianceEstimator
CautiousDetrender
CautiousSnrmapWeights
ChimeDedisperser
ExamplePythonTransform
GpuNestedBoxClipper
GpuWiDownsamplingKernel
GpuWrmsKernel
joint_spline_fit
JointDetrender
JointFitTransform
Pipeline
PipelineContainerBase
PipelineContext
PipelineTransform
PipelineTransformParams
PythonTransform
RfiMaskExtractor
RfiMaskPipeline
```
