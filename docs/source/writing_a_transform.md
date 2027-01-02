(writing-transform)=
# Writing your own transform

Every transform is a subclass of `PipelineTransform` (the module docstring of
`pirate_frb.pipeline.utils` states the whole interface): it processes one chunk of data after another (an intensity array of shape
`(nbeams, nfreq, nt_padded)`, and its RFI mask at `nfreq_coarse` channels), through
`launch(ctx)`, which the base class supplies and which
makes some checks before running the transform's `launch_inner()`, and it reads and
writes a yaml form through `to_yaml_dict()` / `from_yaml_dict()`. The arrays have the `nt_unpadded`
samples of the chunk, followed by `nt_postpadding` samples of the data after it (`nt_padded` in all), and a
transform normally treats them all alike. Most of our transforms
are C++. To write one in python, subclass `PythonTransform`: a constructor that calls
`super().__init__(params)`, a
`initialize_inner(ctx)` if it needs to know the shape of the data, or arrays of its own, a
`launch_inner(ctx)` that does the work in
cupy, in place, and a `to_yaml_dict()` / `from_yaml_dict()` pair:

```python
# my_transforms.py
import cupy as cp
import numpy as np
from pirate_frb.pipeline import PythonTransform
from pirate_frb.pipeline.utils import register_transform, unpack_rfi_mask

@register_transform                                                          # a yaml file can name it
class ChannelNormalizer(PythonTransform):
    """Divides each channel by its rms, estimated with an averaging time of 'tau' seconds."""

    def __init__(self, params, tau):
        super().__init__(params)                                             # params: see below
        self.tau = float(tau)
        self.prelude_timescale = self.tau                                    # how long it takes to settle, see below

    def initialize_inner(self, ctx):
        # Unlike the constructor, this method knows the data: self.nbeams, self.nfreq, self.dt_sample, ...
        chunk_seconds = self.nt_unpadded * self.dt_sample
        self.decay = float(np.exp(-chunk_seconds / self.tau))                # from one chunk to the next

        # The arrays that this transform needs: two that are kept from chunk to chunk, and one for later transforms.
        shape = (self.nfreq,)                                                # per beam. The arrays have shape (nbeams, nfreq)
        self.pa_sum_x2 = self.create_array(ctx, 'sum_x2', shape, 'float32', is_global=False, persistent=True)
        self.pa_sum_n = self.create_array(ctx, 'sum_n', shape, 'float32', is_global=False, persistent=True)
        self.pa_var = self.create_array(ctx, 'channel_var', shape, 'float32', is_global=True, persistent=False)

    def launch_inner(self, ctx):
        (intensity, rfi_mask) = (ctx.intensity, ctx.rfi_mask)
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
- class_name: RfiMaskExtractor
- {class_name: ChannelNormalizer, tau: 60.0}
- class_name: MaskFillingJointDetrender
  variance_timescale: 200.0
  reweighting_timescale: 400.0
  mask_fill_variance_floor: 0.02
- {class_name: BonsaiSnrmapWeights, nfreq_bins: 16, nbins: 8}
- {class_name: PipelineDedisperser, unweighted_dd_variance: true}
```

Then give both files to `run_acq` (or to `time_pipeline`, to see how fast it is). Nothing in pirate has to be changed:

```
pirate_frb cfrb run_acq my_pipeline.yml ACQDIR --module my_transforms.py --outdir OUTDIR \
    --dedispersion $PIRATE/configs/chimefrb/dedisperser_nosb.yml
```

`--max-chunks 20 --no-prelude` makes a first test short. The other parts of the search can be replaced in the same way. For example,
a transform that computes the peak finder's weights in a new way takes the place of `BonsaiSnrmapWeights`, and creates the globals
`snrmap_weights_{i}`, which `PipelineDedisperser` reads. The run directory then has no diagnostics of `BonsaiSnrmapWeights`, but
its files `nmsq_tree<i>.npy` still say whether the weights are right (see `ChimeRunReader`). The table of globals in
[notes/vibe_coded](notes/vibe_coded.md) says who creates and who reads what.

A transform declares its arrays with `create_array()`, whose two flags say what kind of array it is. (The `PipelineContext`
docstring has more.) Shapes are per beam.

| | `persistent=False` | `persistent=True` |
|---|---|---|
| `is_global=False` | workspace ("scratch"), undefined at the start of a batch | keeps its contents from chunk to chunk ("pstate"), and is zero before the first one |
| `is_global=True` | for later transforms, and for the driver (the code that runs the chain) | the same, but kept from chunk to chunk, so an earlier transform can use it too |

What a transform remembers from one chunk to the next must be in persistent arrays, not in python attributes. Then the transform also works if
there are several batches of beams: one chain processes all of them, and the context keeps their arrays apart. (If you have a reason to keep state
elsewhere, then `initialize_inner()` must raise an exception if `self.nbatches > 1`.)

`attach_global()` gives a transform access to a global that another transform creates. For the weights and the results of
the search, which have one array per dedispersion tree, `create_tree_arrays(ctx, 'snrmap_weights')` and `attach_tree_arrays()` know the shapes. Two things to know about globals:

- Inside an `RfiMaskPipeline`, a transform can't create or attach globals, since it works at another frequency resolution.
  A transform that needs them goes after the `RfiMaskPipeline`.
- `attach_global(..., persistent=True)`: for a global that was created with `persistent=True`. Its creator can be a *later* transform. Then
  the transform sees the values of the previous chunk, or zeros in the first chunk.

To run a chain by hand, construct its context, and allocate it. (`ChimePipelineRunner` does this for a stream of files.) The context
needs a dedispersion plan, which also says what the data look like:

```python
from pirate_frb import DedispersionConfig, DedispersionPlan
from pirate_frb.core import BumpAllocator, CudaStreamPool
from pirate_frb.pipeline import Pipeline, PipelineContext

chain = Pipeline.read_yaml_file('my_pipeline.yml')
config = DedispersionConfig.from_yaml('dedisperser_nosb.yml')
plan = DedispersionPlan(config, input_freq_descending=True)
pool = CudaStreamPool(num_compute_streams=1)      # only needed if there is a dedisperser, for its copies between GPU and host
ctx = PipelineContext(chain, plan, [beam_id], initial_t0, pool_for_copy_streams=pool)
ctx.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost | af_zero', -1))
# In time order, and ichunk = 0, 1, 2, ... The arrays have nt_padded samples: a chunk and its postpadding.
for (ichunk, (intensity, rfi_mask)) in enumerate(chunks):
    with ctx.batch(ichunk, 0):
        (ctx.intensity[...], ctx.rfi_mask[...]) = (intensity, rfi_mask)
        chain.launch(ctx)
        var = ctx.get_global('channel_var')
```

This is for one batch of beams. With several, the chain is launched once for each chunk and batch: see the docstring of `PipelineContext`.

The mask is a cupy uint32 array of shape `(nbeams, nfreq_coarse, nt_padded//32)`, one bit per sample,
a set bit meaning good data. `unpack_rfi_mask(rfi_mask, nfreq)` (in `pirate_frb.pipeline.utils`)
turns it into a bool array of the intensity's shape, and `rfi_mask &= pack_rfi_mask(keep)` masks
the samples where `keep` is False, with `keep` at the mask's resolution,
`(nbeams, nfreq_coarse, nt_padded)`. The intensity at a masked sample can be NaN, so select it out
(`cp.where(good, intensity, 0)`) rather than multiply it by zero.

`ExamplePythonTransform` is a complete example in fifty lines, and the `PythonTransform`
docstring states the contract (`ctx.intensity` and `ctx.rfi_mask` are cupy arrays, to be modified in place, and the pipeline's stream is current). `PythonTransform` is plain python, in
`pirate_frb/pipeline/PythonTransform.py`. Its base class is C++.
Forgetting `super().__init__()` is a `TypeError` at construction; forgetting
`launch_inner()` is a `NotImplementedError` at the first launch. Forgetting
`@register_transform` is a `ValueError` when the pipeline file is read, or the pipeline is cloned.

The first constructor argument of every transform, `params`, is a `PipelineTransformParams`: what the transforms of a chain have in
common. The reader makes it from the keys at the root of the pipeline file. It has the length of a chunk, the splines of the detrenders and the random seed.
The last two are optional, and zero if they are missing. So the constructor of a transform that needs them must raise an
exception if `params.detrender_nt_node == 0` or `params.seed == 0`.

A transform is initialized in two stages. The constructor only knows what is in the pipeline file. It should check everything that can be checked with this, so that
a mistake in the file is found immediately, and it shouldn't use the GPU. What depends on the data belongs in `initialize_inner(ctx)`, which is called when the context is constructed: there, the numbers of
beams and channels (`self.nbeams`, `self.nfreq`, `self.nfreq_coarse`), the length of a time sample in seconds (`self.dt_sample`), the band (`self.freq_range`)
and the dedispersion plan (`self.dedispersion_plan`) are known. In the constructor, these attributes raise an exception.

If a transform has a slow running average, then its constructor sets `self.prelude_timescale` to the time that the average needs to settle,
in seconds. Before it searches the data, `run_acq` runs the chain for twice the longest of these times.

If a transform computes the weights of the search (the globals `snrmap_weights_{i}`), then its constructor sets
`self.uses_dedispersion_weights = True`. A dedisperser of your own also sets `self.uses_dedispersion_kernels = True`, if it runs pirate's
dedispersion kernels. These flags protect the transform from being used with a dedispersion plan that is only good for RFI removal.

Large GPU memory should be arrays of the context, and then there is nothing more to do. If this isn't possible, e.g. for a dedisperser of your own, then the transform
allocates it in the method `allocate_inner()`, from the allocators that it gets, and not in `initialize_inner()`. The docstring of
`PipelineTransform.allocate_inner()` has an example.

## A transform that runs other transforms

Such a "container" is also a `PythonTransform`. It has a `Pipeline` inside, which checks the transforms and runs them one after another. This one runs them on a copy
of the intensity, multiplied by a constant:

```python
@register_transform
class RunScaled(PythonTransform):
    def __init__(self, transforms, factor):
        pipeline = Pipeline(transforms)
        super().__init__(pipeline.params)            # the parameters that the transforms have in common
        self.pipeline = pipeline
        self.transforms = pipeline.transforms        # Pipeline.clone() needs this
        self.factor = float(factor)

        # A driver looks at these three.
        self.uses_dedispersion_weights = pipeline.uses_dedispersion_weights
        self.uses_dedispersion_kernels = pipeline.uses_dedispersion_kernels
        self.prelude_timescale = pipeline.prelude_timescale

    def initialize_inner(self, ctx):
        # The container's own arrays come first.
        self.pa_copy = self.create_array(ctx, 'copy', (self.nfreq, self.nt_padded), 'float32', is_global=False, persistent=False)
        ctx.push_scope(self.pa_copy)                 # from here on, ctx.intensity is the copy
        self.pipeline.initialize(self.dedispersion_plan, ctx)
        ctx.pop_scope()

    def launch_inner(self, ctx):
        ctx[self.pa_copy][...] = self.factor * ctx.intensity
        ctx.push_scope(self.pa_copy)
        self.pipeline.launch(ctx)
        ctx.pop_scope()

    def to_yaml_dict(self):
        return {'class_name': 'RunScaled', 'factor': self.factor, 'transforms': [t.to_yaml_dict() for t in self.transforms]}

    @classmethod
    def from_yaml_dict(cls, d, params):
        cls.check_yaml_keys(d, ['factor', 'transforms'])
        return cls(transforms_from_yaml_list('RunScaled', d['transforms'], params), d['factor'])
```

(`register_transform` and `transforms_from_yaml_list` are in `pirate_frb.pipeline.utils`.) Don't forget to copy the two flags and `prelude_timescale` from
the `Pipeline`: this can't be checked, and a driver would get wrong information. For example, `run_acq` would begin the search before the transforms have settled.

Between `push_scope()` and `pop_scope()`, the transforms can't create or attach globals. A container that runs its transforms on the same intensity as its own
doesn't need the two calls, and then there is no such restriction.
