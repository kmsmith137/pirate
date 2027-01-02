# The vibe_coded subpackage

`vibe_coded` is exploratory code for searching data with pipelines: the pipelines themselves, and new transforms. Most of it was written
with an LLM, and not reviewed line by line. [notes/chimefrb.md](chimefrb.md) is about the ports of the old CHIME search, and the programs that search CHIME's
saved data.

**Which subpackage may use which.** `chimefrb` may use `vibe_coded`, and both may use the rest of pirate. Never the other way: `vibe_coded`
doesn't use `chimefrb`, and the rest of pirate uses neither. Three files are exceptions, since they connect everything:
`pirate_frb/__main__.py` (the command line), `pirate_frb/tests/coverage.py` (statistics of the random tests), and `pirate_frb/__init__.py`.

A yaml file can still name transforms of both subpackages, and the pipelines in `configs/chimefrb/` do. The reader finds a class by its
name, among those with the decorator `@register_transform`.

**Where the files are.** The C++ code is in namespace `pirate::vibe_coded`.

```
  include/pirate/vibe_coded/*.hpp
  src_lib/vibe_coded/*.{cpp,cu}
  src_pybind11/pirate_pybind11_vibe_coded.cpp
  pirate_frb/vibe_coded/*.py
```

Some ports are here too, since other code in this subpackage uses them, or since every pipeline needs them: the kernels
`GpuWiDownsamplingKernel` and `GpuWrmsKernel`, and the transforms `RfiMaskPipeline` and `RfiMaskExtractor`.

**Tests.** `pirate_frb test --vibe`. After a change, also run `pirate_frb test --cfrb`, since `chimefrb` is built on this subpackage.

## The transform interface

### What a transform is

Every step of a pipeline is a "transform", a subclass of the C++ class `PipelineTransform`
(`include/pirate/vibe_coded/PipelineTransform.hpp`). There are ports of the old RFI transforms and of bonsai's mask filler (in `chimefrb`), and new
transforms. `docs/source/chimefrb.md` lists them all, and says what each one does. Two of them run other
transforms: `Pipeline`, which is constructed from a yaml file, and `RfiMaskPipeline` (a port of `rf_pipelines::wi_sub_pipeline`). Both are
C++, except for their yaml methods. The base class owns the geometry
members `nbeams`, `nfreq`, `nfreq_coarse`, `nt_unpadded`, `nt_postpadding`, `nt_padded` (see
"The intensity and the RFI mask" and "Chunks and postpadding" below), the member `params`
(see "Common parameters" below), and the non-virtual `launch(ctx, stream)`, which makes some
checks and calls the virtual `launch_inner()` -- overridden in
C++ by the C++ transforms, and in python by the others, and by anything a user writes (a pybind11
trampoline in `src_pybind11/pirate_pybind11_vibe_coded.cpp` carries the call into python). Two more
virtual methods follow the same pattern: `initialize_inner()` (see "Two stages" below), and `allocate_inner()` (see "Memory" below). The python side
shared by every transform is injected in `pirate_frb/vibe_coded/cpp_transforms.py`:
`launch(ctx)`, on the current cupy stream; the `check_yaml_keys()` classmethod; and `__repr__`. A transform with a slow
running average sets the member `prelude_timescale`
(the time that the average needs to settle, see "Searching saved data" in [notes/chimefrb.md](chimefrb.md)). A transform written in python subclasses
`PythonTransform` (`pirate_frb/vibe_coded/PythonTransform.py`), a plain python class on
top of the base that holds the constructor, the `launch_inner()` and yaml stubs a
subclass replaces, the hook the trampoline calls, and the docstring a python author reads.
One that RUNS other transforms (a "container") has a `Pipeline` inside, which checks them and runs them one after another. `RfiMaskPipeline`
is an example, and `docs/source/writing_a_transform.md` has another one in python. A transform that a yaml file can name has the decorator
`@register_transform`, which is in `pirate_frb/vibe_coded/utils.py`. That file
states the whole interface. A newly
ported transform should follow it (constructor: `params` first, then the semantic
parameters in the old code's order, then performance knobs; the class name passed to the
base is what prefixes its error messages).

### Common parameters

What the transforms of a chain have in common is in one struct, `PipelineTransform::Params` (python:
`PipelineTransformParams`), the first constructor argument of every transform. It has `nt_unpadded` and `nt_postpadding`
(below), and two optional parts: the splines that the joint detrenders fit (`detrender_nt_node`, `detrender_nfreq_intervals`), and the
random `seed`. A
parameter belongs there if it would be a bug for two transforms to disagree about it. For example, the transform that predicts the
variance of the output must know the detrender's splines, and with other ones its weights would be wrong. Everything else is an
ordinary constructor argument. If the RFI removal has a joint detrender too, then it has the same splines. A transform that needs an optional part refuses to be constructed without it. A container refuses
transforms with different params.

### Two stages

A transform is initialized in two stages, since a real-time server reads its yaml files when it starts, but learns the number of
beams, the frequency channels and the length of a time sample much later.

  1. The *constructor* knows the transform's own parameters and `Params`, i.e. what is in the pipeline file. It checks everything that can be checked with
     these, so that a bad file is refused immediately. It doesn't use the GPU.
  2. `initialize(plan, ctx)` also gets a dedispersion plan. The constructor of `PipelineContext(chain, plan, beam_ids, initial_t0)` calls it for the chain, and a container calls it
     for its elements. It checks the plan, sets the members that depend on it (`nbeams`, `nfreq`, `nfreq_coarse`, `dt_sample`, `freq_range`), and calls the
     virtual `initialize_inner(ctx)`, where the transform computes its tables and declares its arrays. Before this stage, these members can't be used. (In
     C++ they are zero. In python they raise an exception.)

What only the second stage can find: a number of channels that a transform can't work with, a time constant that is too short for the time samples, a data file for another band, or a global
that no transform creates.

### The dedispersion plan

**The dedispersion config defines the data.** (It is a member of the plan.) It describes the data that the
transform receives: an `RfiMaskPipeline` initializes its transforms with another plan, where `zone_nfreq = zone_nfreq_coarse`. `PipelineTransform::initialize()` checks
two rules. The config has one frequency zone. And its `time_samples_per_chunk` is `nt_unpadded`. The config also has the number of beams, and how they are divided into
batches (see "Batches of beams" below).
For RFI removal without a search, `DedispersionConfig::make_placeholder_for_rfi()` makes a config whose trees are made up.

**What a transform needs from the plan** is in two flags, members of `PipelineTransform` that its constructor sets. The transforms that compute the weights
of the search have `uses_dedispersion_weights`: they need the real config, and not a placeholder. `ChimeDedisperser` also has `uses_dedispersion_kernels`: it
needs a complete plan, with the ring buffer and the kernels' parameters, and with `input_freq_descending=true`. All others work with a
minimal plan, which takes no time to construct (a complete one takes a second). A container has the logical "or" of its elements' flags. They are known before the
plan is made, so `Pipeline.make_plan(dedispersion_config)` makes a complete one only if the chain needs it. `PipelineTransform::initialize()` compares the flags with the plan.
It can't recognize a placeholder, so code that makes one (`utils.make_placeholder_plan()`), such as `reproduce_rfimask`, must check that the chain
has neither flag (`utils.check_no_search()`). An `RfiMaskPipeline` refuses transforms with these flags, since they need the data at full resolution.

### Yaml files

A *pipeline file* has the list of transforms, and at its root what is in `Params`: the chunk length `nt_unpadded`
and `nt_postpadding` (see "Chunks and postpadding" below), the splines of the detrender, and the random `seed`. `Pipeline.read_yaml_file()` reads it. In the list, `include: FILENAME` stands
for the contents of another file, which has one transform (`utils.read_transform_yaml()`). We use this for the *rfi files*, which have an `RfiMaskPipeline` with
more than 100 transforms. The dedispersion config is a separate file, which the pipeline file doesn't mention: the first stage of the initialization needs the pipeline file only, and the
second stage the dedispersion plan. `configs/chimefrb/README.md` says what the files in `configs/chimefrb/` are, and how to make and change them.
The commands are `pirate_frb cfrb run_acq`, which searches
saved data with a pipeline; `time_pipeline`, which times one on random data; and `reproduce_rfimask`, which only runs the RFI removal of a pipeline,
and compares its masks with the saved ones.

The yaml form of a transform doesn't have what is in its `params`. Its factory gets them as an argument,
`from_yaml_dict(d, params)`. The exception is `Pipeline.from_yaml_dict(d)`, since these parameters are at the root of its file. So a `Pipeline` can't be an element of a list in
a yaml file. A seed of 0 means "no seed", and is not allowed in a file.

A pipeline can only be used for one stream of data, since its transforms keep state. `Pipeline.clone()` makes a new one, by way of the yaml form.

### The intensity and the RFI mask

A transform runs on two arrays: the float32 intensity, of shape (nbeams, nfreq, nt_padded), and
the RFI mask, bit-packed with one bit per (beam, mask channel, time sample), a set bit meaning
good data, as a uint32 array of shape (nbeams, nfreq_coarse, nt_padded/32) (`nt_padded` is the
arrays' length; see "Chunks and postpadding" below). `include/pirate/vibe_coded/rfi_mask.hpp` states the format, and
`pack_rfi_mask()` / `unpack_rfi_mask()` in `pirate_frb/vibe_coded/utils.py` convert it to and
from a bool array. The mask can be coarser in frequency than the intensity:
each of its `nfreq_coarse` channels covers `nfreq/nfreq_coarse` consecutive channels of the intensity.
These are the telescope's channels before upchannelization, `zone_nfreq_coarse` in the dedispersion file.
(The transforms need a config with one frequency zone. For CHORD, the number of channels per coarse channel differs between
zones, and the transforms can't do that yet.)
For CHIME, `nfreq_coarse` is 1024 everywhere, one mask channel per coarse channel, so everything
pirate masks -- missing data at the decode, the bad channels, and every decision of the chain --
is masked in whole coarse channels. The old code carries float32 weights at 16384 channels
instead, but on CHIME's data that makes no difference: in the files we have, the 16 fine channels
of a coarse channel are always masked together, and the old chain ran its clippers and its
bad-channel mask at 1024 channels too (`notes/chimefrb.tex`, the "Pirate notes" of sections
2-5). The clippers need the mask at the resolution of the intensity (`nfreq == nfreq_coarse`), as
in the old chain, where they all ran at 1024 channels; otherwise their
initialization raises an exception.

### Chunks and postpadding

A *chunk* is the pipeline's unit of time, as in the rest of pirate: `nt_unpadded` new
samples, which is `time_samples_per_chunk` of the dedispersion file (4096 samples, or 4 data files, in our
pipelines). A chain is launched once per chunk (for each batch of beams, see "Batches of beams" below). The arrays are longer. Their time axis has two parts: the chunk, followed by
`nt_postpadding` samples of the data after it (the "postpadding", which may be 0), so
`nt_padded = nt_unpadded + nt_postpadding`. The postpadding is not a part of the chunk. A driver gives each chunk its
postpadding as context, and keeps only the chain's output for the chunk; the postpadding samples come
round again at the start of the next chunk. So the arrays of consecutive chunks overlap by the postpadding. Most
transforms treat all `nt_padded` samples alike: the clippers' statistics cover all of them (a clipper has no
`nt_window` parameter: its window is the whole array that it is given, the chunk and its postpadding).
`RfiMaskExtractor` copies the mask of the chunk only.

### The arrays of a PipelineContext

All arrays of a chain belong to a `PipelineContext`
(`include/pirate/vibe_coded/PipelineContext.hpp`, whose class comment has the details). Two of them always exist: `ctx.intensity` and `ctx.rfi_mask`. The
driver (the code that runs the chain) fills them, and every transform can modify them in place.

A transform declares the other arrays that it needs in `initialize_inner(ctx)`, and gets a `PipelineArray` for each.
(An exception is the memory of the `GpuDedisperser` inside `ChimeDedisperser`, see "The dedisperser" below.)
At launch time, `ctx[...]` turns a `PipelineArray` into an array. In the declaration, the shape is per beam. The array has the
beam axis, so its shape is `(nbeams, *shape_per_beam)`.

`create_array(ctx, name, shape_per_beam, dtype, is_global, persistent)` declares a new array. It has two flags:

  - `is_global=False`: the array is private to the transform. `is_global=True`: a *global*. Other transforms can use it, if they
    declare it with `attach_global()` and its name, and so can the driver (`ctx.get_global()`).
  - `persistent=False`: the contents are undefined at the start of a batch. `persistent=True`: the array is zero before the first
    chunk, and keeps its contents from chunk to chunk.

A private array is called *scratch* if it isn't persistent. This is workspace: the transforms of a chain use the same
memory, one after another. It is called *pstate* ("persistent state") if it is. The ported RFI transforms have none. Others
keep their input at the end of the chunk (a "lookback", which their next fit needs), or running averages.

A global that isn't persistent is written by its creator in every batch, and read by later transforms, and by the
driver. A persistent global is for feedback to an earlier transform: this one also attaches it, with
`persistent=True`, and sees what the creator has written in the previous chunk. The elements of an `RfiMaskPipeline` can't
create or attach globals, since they work at another frequency resolution.

**All state is in the context.** What a transform remembers from one chunk to the next is in persistent arrays, and the number of
the chunk is `ctx.ichunk` (next paragraph). Everything else in a transform is constant after the initialization. There are two exceptions:
`BonsaiSnrmapWeights`, whose algorithm runs on the CPU, and `ChimeDedisperser`, whose `GpuDedisperser` has memory of its own.

The context is constructed from the chain and a dedispersion plan: its constructor initializes every transform, in
the order of the chain, and `ctx.allocate(gpu_allocator, host_allocator)` then allocates the memory. In between, `ctx.resource_tracker` says how much this will be. So a transform belongs to one
context, and a context to one stream of chunks, which are launched in order, by one thread at a time. To
start again from "no history", e.g. for other beams, make a new chain and a new context. The context also
tells the transforms which chunk and which beams it is: `ctx.beam_ids`, and `ctx.t0`, the absolute index (counted from FPGA
count 0) of the time sample `intensity[..., 0]`, the first of the chunk. They follow from the
constructor's arguments `beam_ids` (one for each beam of the GPU) and `initial_t0` (the time of the first sample of chunk 0). And `ctx.ichunk` counts the chunks 0, 1, 2, ..., from the start of the
stream, and `ctx.ibatch` is the number of the batch.

### Batches of beams

One chain with one context processes all beams of a GPU, in batches, in the same way as `GpuDedisperser`. With
B = `beams_per_batch`, nbatches = `beams_per_gpu / beams_per_batch` and S = `num_active_batches` from the dedispersion config, batch number n = 0, 1, 2, ...
is batch `n % nbatches` of chunk `n // nbatches`. Everything that is done with the arrays of a batch comes between `ctx.begin_batch(ichunk, ibatch, stream)` and
`ctx.end_batch()`, or in python, inside `with ctx.batch(ichunk, ibatch, stream):`, which also makes the stream current.

Up to S batches can be in progress on the GPU at the same time. `PipelineContext` keeps them apart:

  - It has one copy of every persistent array for each batch, and S copies ("slots") of all others. Batch number n uses slot `n % S`. Inside the batch, `ctx[...]` is
    the right copy. So a transform doesn't see that there are batches, if all its state is in the context. One that has state elsewhere must
    throw an exception in its `initialize_inner()` if `nbatches > 1`.
  - Batch number n must be on the same CUDA stream as batch number n-S. The driver uses S streams in rotation, or one stream for everything. Then batch number n can't overwrite a slot
    before batch number n-S has finished, and the driver can use the arrays of a batch on its stream until batch number n+S begins. No other synchronization is needed for the slots.
  - Persistent arrays are protected by an event: batch number n waits for batch number n-nbatches, the last one with the same beams. So the driver can only use them
    until the batch ends.

`begin_batch()` throws an exception if a batch is skipped or repeated, or if it is on the wrong stream. Then nothing has happened, and the driver can correct its mistake. But
after an exception inside a batch, e.g. in the `launch_inner()` of a
transform, the context can't be used any more. The tests are `pirate_frb/vibe_coded/test_pipeline_context.py`, with toy transforms, slow kernels and random streams, and
`pirate_frb/chimefrb/test_pipeline_batches.py`, with the real ones.

In C++, the stream is an argument of `launch()` and `launch_inner()`. In python, it is the current cupy stream: `launch()` of a transform takes it from there, and the trampoline
of a transform in python makes it current. So C++ and python transforms can be mixed in any way, and the driver can be in either language. `launch()` throws an exception if the stream is not the
one of the batch.

### Memory

The context allocates its arrays in `ctx.allocate(gpu_allocator, host_allocator)`, from two `BumpAllocator`s. Nearly all transforms only have arrays in the context. The exception is
`ChimeDedisperser`, whose `GpuDedisperser` has more memory than everything else (5 to 8 GB at CHIME's size). Such a transform

  - sets its member `resource_tracker` in `initialize_inner()`: what it will allocate;
  - overrides the virtual `allocate_inner(gpu_allocator, host_allocator)`. The non-virtual `allocate()` calls it, and checks that it has allocated what the tracker says.

`PipelineContext` keeps a list of all transforms that were initialized, including those inside a container. So its constructor can add up the trackers, in `ctx.resource_tracker`, and `ctx.allocate()` calls
`allocate()` of each transform. Containers have nothing to do here, and don't count the memory of their elements.

Not counted are the tables that transforms upload in `initialize_inner()`, with `Array::to_gpu()` or cupy, and cupy's memory pool, which has the temporary arrays of
the transforms in python. Together, this is up to 1.5 GB (`pipeline_aspirational.yml`, after the initialization), so a pool must leave some of the GPU free. The largest tables are those of `AspirationalSnrmapWeights`, 0.7 GB, most of it
one table of `DetrenderLossTable`. They don't depend on the number of beams.

### The GPU of a chain

A chain keeps GPU memory from its construction, so it
runs on the device it was built on: every transform records it (`cuda_device_id`),
`PipelineTransform::launch()` raises if another device is current, and a container refuses elements
built on another device. (CUDA's current device is per thread, and a new thread
starts on device 0, so a producer thread must select it.)

### The globals of our pipelines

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

### RfiMaskPipeline

`RfiMaskPipeline` is how a chain runs at 1024 channels. A launch downsamples the intensity
from `nfreq` to `nfreq_coarse` channels with `GpuWiDownsamplingKernel` (each sample becomes the
mean of the good samples behind it), and runs the pipeline's transforms on that copy and on the
same mask as outside, which they modify in place. For this, it calls `ctx.push_scope()` before and `ctx.pop_scope()` after the elements, when they are initialized, and again
when they are launched. In between, `ctx.intensity` is the copy. `launch()` of each element checks that it is the same array as in the initialization, so a container that forgets this is noticed. So there is nothing to upsample afterwards, and the
class has none of the old `wi_sub_pipeline`'s parameters: it always downsamples to the mask's
resolution, never in time, and has no weight cutoff. `cfrb json2yaml` refuses an old chain with a
`wi_sub_pipeline` that does anything else, or with a clipper outside one (unless `nfreq ==
nfreq_coarse`); the production chain is not affected.

### RfiMaskExtractor

Where in a chain the mask is taken is itself a transform, `RfiMaskExtractor`
(`pirate_frb/vibe_coded/RfiMaskExtractor.py`, python): it changes nothing, and copies the mask
it sees (that of the chunk, without the postpadding) to the global `extracted_rfi_mask`. It is an element of the toplevel pipeline, normally directly after
the `RfiMaskPipeline`. A pipeline has at most one. The driver decides whether to use the mask: it can ask `ctx.has_global('extracted_rfi_mask')` as soon as the context is
constructed, and gets the mask of each batch from `ctx.get_global()`. The copy on the GPU is always made, but it is small: the mask has 1/512 of the size of the intensity, for CHIME.

The transform is the old `mask_counter` in
its mask-saving role -- the CHIME L1 server saved the mask at the LAST mask_counter of its
chain and used the others for statistics, so `chimefrb.pipeline_yaml_from_legacy_json()` turns that one into an extractor and skips the rest. In the old files, it is at the end of the
`wi_sub_pipeline`, and the extractor comes after the `RfiMaskPipeline`, which is the same point.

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

  - It makes the `GpuDedisperser` when the context is constructed, and allocates its memory in `ctx.allocate()` (see "Memory" above). This memory (5 to 8 GB at CHIME's size) belongs to the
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
