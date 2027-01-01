# The old chimefrb code

`pirate` is a new real-time FRB search, under development for the CHORD radio telescope,
that will supersede the "chimefrb" search code that we wrote a few years ago.

The chimefrb code is a collection of 11 repos, that are not in the pirate repo, but should
be available here (paths are relative to `pirate`):

```
  ../../extern/bonsai            -> dedispersion transform [dstn-sps]
  ../../extern/ch_frb_io         -> file and networking IO code [kms_chord]
  ../../extern/ch_frb_l1         -> top-level FRB search server for CHIME [dstn-master]
  ../../extern/ch_frb_rfi        -> helper functions for constructing RFI transform chains
  ../../extern/pyclops           -> python linkage (low-budget homegrown pybind11)
  ../../extern/rf_kernels        -> x86 compute kernels (not gpu kernels)
  ../../extern/rf_pipelines      -> high-level framework for organizing RFI flagging, plotting, etc. [dstn-master]
  ../../extern/simd_helpers      -> x86 inline helpers
  ../../extern/simpulse          -> python2 simulation code (vendored into `pirate` with modifications)
  ../../extern/sp_hdf5           -> higher-level interface for libhdf5 [kms_1_10]
  ../../extern/spshuff           -> supports a compressed format [apr_slow_pulsar]
```

## CHIMEFRB "porting" tasks

Some tasks will be "chimefrb-porting" tasks: "porting" some of the old code's functionality into pirate.
As a concrete example, our first chimefrb-porting task was writing a `pirate::chimefrb::MsgpackFile` class
which can read data files (in "msgpack" format) that were created using the old chimefrb code, so that we can
process old data files with pirate.

Our main use case is comparing chimefrb code to its equivalent (or moral equivalent) in the new code.
This has a lot of short-term value for development, but we may not want to keep it long-term.
For this reason, I'd like to avoid "polluting" the pirate design with refactoring that only makes
sense in order to accommodate chimefrb code.

Therefore, when doing chimefrb-porting tasks (e.g. the msgpack reader task mentioned above), please use the following rules:

  - Put new C++ code in namespace `pirate::chimefrb`, and in the following files:
    ```
      pirate/include/pirate/chimefrb/*.hpp
      pirate/src_lib/chimefrb/*.{cpp,cu}
      pirate/src_pybind11/pirate_pybind11_chimefrb.cpp
    ```

  - Put new python code in a subpackage `pirate_frb.chimefrb`, and import C++ code into this subpackage somewhere.

  - Avoid modifying existing pirate code in order to accommodate chimefrb code.

  - Adhere to `pirate` code conventions, not chimefrb style conventions. Feel free to change details of the chimefrb
    code if it facilitates porting. For example, the chimefrb C++/python bindings were written using a homegrown library
    `pyclops`. When porting, it would make more sense to write pybind11 bindings instead (since pirate uses pybind11),
    rather than "port" pyclops into `pirate::chimefrb`. Preserving chimefrb code verbatim is NOT a goal -- feel free
    to make modifications if it facilitates porting, but don't modify the chimefrb code unnecessarily.
    In some cases, this may be a judgement call, so please ask/discuss if helpful.

  - We only intend to port a subset of the chimefrb functionality into pirate, so please keep it minimal, and "port"
    only chimefrb functionality which is needed to accomplish the task. In some cases, this may be a judgement call,
    so please ask/discuss if helpful.

  - In chimefrb, we often ended up with "reference" code which is either written in python or unoptimized c++,
    "production" avx2 code, and a unit test which verifies equivalence. In pirate, we often have something similar,
    but the details are different. For the reference code, either python or unoptimized C++ is possible, but python
    is usually preferred. For the "production" code, we might want a cuda kernel, an avx512 kernel,
    or just well-optimized non-simd C++ code, depending on context and how timings work out.
    Let me know if it isn't clear from context which of these possibilities you should be writing.

It will usually be obvious whether a task is a "chimefrb-porting" task or not (and I'll try to remember to indicate
explicitly), but if you're unsure, just ask.

## The transform interface

Every step of a pipeline is a "transform", a subclass of the C++ class `PipelineTransform`
(`include/pirate/vibe_coded/PipelineTransform.hpp`). There are ports of the old RFI transforms and of bonsai's mask filler, and new
transforms. `docs/source/classes/chimefrb/index.md` lists them all, and says what each one does. Two of them run other
transforms: `Pipeline`, which is constructed from a yaml file, and `RfiMaskPipeline` (a port of `rf_pipelines::wi_sub_pipeline`), which are
python. The base class owns the geometry
members `nbeams`, `nfreq`, `nfreq_coarse`, `nt_unpadded`, `nt_postpadding`, `nt_padded` (the next
paragraphs), the member `params` (below), and the non-virtual `launch(intensity, rfi_mask, ctx, stream)`, which checks its
arguments and calls the virtual `launch_checked()` -- overridden in
C++ by the C++ transforms, and in python by the others, and by anything a user writes (a pybind11
trampoline in `src_pybind11/pirate_pybind11_chimefrb.cpp` carries the call into python). The second
virtual method is `initialize_checked()` (see "Two stages" below), which the non-virtual `initialize()` calls. The python side
shared by every transform is injected in `pirate_frb/vibe_coded/cpp_transforms.py`:
`launch(intensity, rfi_mask, ctx, stream=None)`; the `check_yaml_keys()` classmethod; and `__repr__`. A transform with a slow
running average sets the member `prelude_timescale` (below). A transform written in python subclasses
`PythonTransform` (`pirate_frb/vibe_coded/PythonTransform.py`), a plain python class on
top of the base that holds the constructor, the `launch_checked()` and yaml stubs a
subclass replaces, the hook the trampoline calls, and the docstring a python author reads.
One that RUNS other transforms subclasses `PipelineContainerBase` one level further down (the
two pipeline classes are those): it supplies what they share. A transform that a yaml file can name has the decorator
`@register_transform`, which is in `pirate_frb/vibe_coded/utils.py`. That file
states the whole interface. A newly
ported transform should follow it (constructor: `params` first, then the semantic
parameters in the old code's order, then performance knobs; the class name passed to the
base is what prefixes its error messages). The transforms know nothing about the json format of
the old search. `pirate_frb cfrb json2yaml` converts the RFI removal of an old json chain to yaml, with
`pipeline_yaml_from_legacy_json()`, whose file has everything about the old format.

**Common parameters.** What the transforms of a chain have in common is in one struct, `PipelineTransform::Params` (python:
`PipelineTransformParams`), the first constructor argument of every transform. It has `nt_unpadded` and `nt_postpadding`
(below), and two optional parts: the splines that the joint detrenders fit (`detrender_nt_node`, `detrender_nfreq_intervals`), and the
random `seed`. A
parameter belongs there if it would be a bug for two transforms to disagree about it. For example, the transform that predicts the
variance of the output must know the detrender's splines, and with other ones its weights would be wrong. Everything else is an
ordinary constructor argument. If the RFI removal has a joint detrender too, then it has the same splines. A transform that needs an optional part refuses to be constructed without it. A container refuses
transforms with different params.

**Two stages.** A transform is initialized in two stages, since a real-time server reads its yaml files when it starts, but learns the number of
beams, the frequency channels and the length of a time sample much later.

  1. The *constructor* knows the transform's own parameters and `Params`, i.e. what is in the pipeline file. It checks everything that can be checked with
     these, so that a bad file is refused immediately. It doesn't use the GPU.
  2. `initialize(plan, ctx)` also gets a dedispersion plan. The constructor of `PipelineContext(chain, plan)` calls it for the chain, and a container calls it
     for its elements. It checks the plan, sets the members that depend on it (`nbeams`, `nfreq`, `nfreq_coarse`, `dt_sample`, `freq_range`), and calls the
     virtual `initialize_checked(ctx)`, where the transform computes its tables and declares its arrays. Before this stage, these members can't be used. (In
     C++ they are zero. In python they raise an exception.)

What only the second stage can find: a number of channels that a transform can't work with, a time constant that is too short for the time samples, a data file for another band, or a global
that no transform creates.

**The dedispersion config defines the data.** (It is a member of the plan.) It describes the data that the
transform receives: an `RfiMaskPipeline` initializes its transforms with another plan, where `zone_nfreq = zone_nfreq_coarse`. `PipelineTransform::initialize()` checks
two rules. The config has one frequency zone. And its `time_samples_per_chunk` is `nt_unpadded`. The config also has the number of beams, and how they are divided into
batches (see "batches of beams" below).
For RFI removal without a search, `DedispersionConfig::make_placeholder_for_rfi()` makes a config whose trees are made up.

**What a transform needs from the plan** is in two flags, members of `PipelineTransform` that its constructor sets. The transforms that compute the weights
of the search have `uses_dedispersion_weights`: they need the real config, and not a placeholder. `ChimeDedisperser` also has `uses_dedispersion_kernels`: it
needs a complete plan, with the ring buffer and the kernels' parameters, and with `input_freq_descending=true`. All others work with a
minimal plan, which takes no time to construct (a complete one takes a second). A container has the logical "or" of its elements' flags. They are known before the
plan is made, so `Pipeline.make_plan(dedispersion_config)` makes a complete one only if the chain needs it. `PipelineTransform::initialize()` compares the flags with the plan.
It can't recognize a placeholder, so code that makes one (`utils.make_placeholder_plan()`), such as `reproduce_rfimask`, must check that the chain
has neither flag (`utils.check_no_search()`). An `RfiMaskPipeline` refuses transforms with these flags, since they need the data at full resolution.

**Files.** A *pipeline file* has the list of transforms, and at its root what is in `Params`: the chunk length `nt_unpadded`
and `nt_postpadding` (below), the splines of the detrender, and the random `seed`. `Pipeline.read_yaml_file()` reads it. In the list, `include: FILENAME` stands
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

A transform runs on two arrays: the float32 intensity, of shape (nbeams, nfreq, nt_padded), and
the RFI mask, bit-packed with one bit per (beam, mask channel, time sample), a set bit meaning
good data, as a uint32 array of shape (nbeams, nfreq_coarse, nt_padded/32) (`nt_padded` is the
arrays' length; see below). `include/pirate/vibe_coded/rfi_mask.hpp` states the format, and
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

**Chunks and postpadding.** A *chunk* is the pipeline's unit of time, as in the rest of pirate: `nt_unpadded` new
samples, which is `time_samples_per_chunk` of the dedispersion file (4096 samples, or 4 data files, in our
pipelines). A chain is launched once per chunk (for each batch of beams, see below). The arrays are longer. Their time axis has two parts: the chunk, followed by
`nt_postpadding` samples of the data after it (the "postpadding", which may be 0), so
`nt_padded = nt_unpadded + nt_postpadding`. The postpadding is not a part of the chunk. A driver gives each chunk its
postpadding as context, and keeps only the chain's output for the chunk; the postpadding samples come
round again at the start of the next chunk. So the arrays of consecutive chunks overlap by the postpadding. Most
transforms treat all `nt_padded` samples alike: the clippers' statistics cover all of them (a clipper has no
`nt_window` parameter: its window is the whole array that it is given, the chunk and its postpadding).
`RfiMaskExtractor` copies the mask of the chunk only.

**Arrays.** All arrays of a chain, except the intensity and the RFI mask, belong to a `PipelineContext`
(`include/pirate/vibe_coded/PipelineContext.hpp`, whose class comment has the details). A
transform declares the arrays that it needs in `initialize_checked(ctx)`, and gets a `PipelineArray` for each.
(An exception is the memory of the `GpuDedisperser` inside `ChimeDedisperser`, see below.)
At launch time, `ctx[...]` turns a `PipelineArray` into an array. In the declaration, the shape is per beam. The array has the
beam axis, so its shape is `(nbeams, *shape_per_beam)`.

`create_array(ctx, name, shape_per_beam, dtype, is_global, persistent)` declares a new array. It has two flags:

  - `is_global=False`: the array is private to the transform. `is_global=True`: a *global*. Other transforms can use it, if they
    declare it with `attach_global()` and its name, and so can the driver (`ctx.get_global()`).
  - `persistent=False`: the contents are undefined at the start of a launch. `persistent=True`: the array is zero before the first
    chunk, and keeps its contents from chunk to chunk.

A private array is called *scratch* if it isn't persistent. This is workspace: the transforms of a chain use the same
memory, one after another. It is called *pstate* ("persistent state") if it is. The ported RFI transforms have none. Others
keep their input at the end of the chunk (a "lookback", which their next fit needs), or running averages.

A global that isn't persistent is written by its creator in every launch, and read by later transforms, and by the
driver. A persistent global is for feedback to an earlier transform: this one also attaches it, with
`persistent=True`, and sees what the creator has written in the previous chunk. The elements of an `RfiMaskPipeline` work at another
frequency resolution, so they have globals of their own. With `export=True`, such an element creates a global of the
outermost pipeline instead.

**All state is in the context.** What a transform remembers from one chunk to the next is in persistent arrays, and the number of
the chunk is `ctx.ichunk` (below). Everything else in a transform is constant after the initialization. There are two exceptions:
`BonsaiSnrmapWeights`, whose algorithm runs on the CPU, and `ChimeDedisperser`, whose `GpuDedisperser` has memory of its own.

The context is constructed from the chain and a dedispersion plan: its constructor initializes every transform, in
the order of the chain, and `ctx.allocate()` then allocates the memory. So a transform belongs to one
context, and a context to one stream of chunks, which are launched in order, by one thread at a time. To
start again from "no history", e.g. for other beams, make a new chain and a new context. The context also
tells the transforms which chunk and which beams it is: `ctx.beam_ids`, and `ctx.t0`, the absolute index (counted from FPGA
count 0) of the time sample `intensity[..., 0]`, the first of the chunk. The driver sets
them before each launch; either may be unknown, and a transform that needs them then raises an
exception. The driver also sets `ctx.ichunk`, which counts the chunks 0, 1, 2, ..., from the start of the
stream, and `ctx.ibatch`, the number of the batch. These are not optional.

**Batches of beams.** One chain with one context processes all beams of a GPU, in batches, in the same way as `GpuDedisperser`. With
B = `beams_per_batch`, nbatches = `beams_per_gpu / beams_per_batch` and S = `num_active_batches` from the dedispersion config, launch n = 0, 1, 2, ...
is for chunk `n // nbatches` and batch `n % nbatches`. Up to S batches can be in progress on the GPU at the same time. `PipelineContext` keeps them apart:

  - It has one copy of every persistent array for each batch, and S copies ("slots") of all others. Launch n uses slot `n % S`. During the launch, `ctx[...]` is
    the right copy. So a transform doesn't see that there are batches, if all its state is in the context. One that has state elsewhere calls
    `require_single_batch()` in its `initialize_checked()`.
  - Launch n must be on the same CUDA stream as launch n-S. The driver uses S streams in rotation, or one stream for everything. Then launch n can't overwrite a slot
    before launch n-S has finished, and the driver can read the globals of a launch on its stream until launch n+S. No other synchronization is needed for the slots.
  - Persistent arrays are protected by an event: launch n waits for launch n-nbatches, the last one for the same batch. (If nbatches is a multiple
    of S, then it was on the same stream anyway. If not, then the driver can't read persistent arrays, see `PipelineContext`.)

`launch()` of the chain raises an exception if a batch is skipped or repeated, if the launch is on the wrong stream, or if `ctx.beam_ids` are not the
beams of this batch. Then nothing has happened, and the driver can correct its mistake. But after an exception in the computation (in the `launch_checked()` of a
transform), the context can't be used any more. (This includes the case that a transform needs `ctx.beam_ids` or `ctx.t0`, and they are unknown.) The tests are `test_pipeline_context.py`, with toy transforms, slow kernels and random streams, and
`test_pipeline_batches.py`, with the real ones.

The globals of the pipelines in `configs/chimefrb/` (`i` is the tree). `ChimeRunWriter` writes the run directory:

| global | shape | created by | read by |
|---|---|---|---|
| `extracted_rfi_mask` | (1, nfreq_coarse, nt_unpadded/32) | `RfiMaskExtractor` (exported) | `ChimePipelineRunner.get_rfimask()` |
| `V`, `W` | (1, nfreq, nt_padded/32) | the mask filler | `BonsaiSnrmapWeights`, `ChimeRunWriter` |
| `V` (cautious) | (1, nfreq, nt_padded/32) | `CautiousVarianceEstimator` | `CautiousDetrender`, `ChimeRunWriter` |
| `N_out` (cautious) | (1, nfreq, nt_padded/32) | `CautiousDetrender` | `CautiousSnrmapWeights`, `ChimeRunWriter` |
| `V` (aspirational) | (1, nfreq, (nt_lookback + nt_padded)/32) | `AspirationalVarianceEstimator` | `AspirationalSnrmapWeights` |
| `W` (aspirational) | (1, nfreq, (nt_lookback + nt_padded)/32) | `AspirationalVarianceEstimator` | `JointDetrender`, `AspirationalSnrmapWeights` |
| `snrmap_weights_{i}` | (1, ndm_wt, nt_wt, N, P) | `BonsaiSnrmapWeights`, `CautiousSnrmapWeights` or `AspirationalSnrmapWeights` | `ChimeDedisperser`, `ChimeRunWriter` |
| `trigger_mask_{i}` | (1, ndm_out) | `BonsaiSnrmapWeights` | `ChimeRunWriter` |
| `coarse_snr_{i}`, `argmax_token_{i}` | (1, ndm_out, nt_out) | `ChimeDedisperser` | `ChimeRunWriter` |
| `unweighted_dd_variance_{i}` (persistent) | (1, ndm_wt, nt_wt, N, P) | `ChimeDedisperser`, if asked | `BonsaiSnrmapWeights`, in the next chunk; `ChimeRunWriter` |

`RfiMaskPipeline` is how a chain runs at 1024 channels. A launch downsamples the intensity
from `nfreq` to `nfreq_coarse` channels with `GpuWiDownsamplingKernel` (each sample becomes the
mean of the good samples behind it), and runs the pipeline's transforms on that copy and on the
caller's mask, which they modify in place. So there is nothing to upsample afterwards, and the
class has none of the old `wi_sub_pipeline`'s parameters: it always downsamples to the mask's
resolution, never in time, and has no weight cutoff. `cfrb json2yaml` refuses an old chain with a
`wi_sub_pipeline` that does anything else, or with a clipper outside one (unless `nfreq ==
nfreq_coarse`); the production chain is not affected.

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

Feeding a chain from real data means reading a lot of `.msg` files, so `MsgpackReader`
(`include/pirate/chimefrb/MsgpackReader.hpp`) does it with a thread pool while keeping
serial semantics: files come back in filename order, and a file that fails to read raises at
the point in the sequence where a serial loop would have raised, not before. It is a
thread-backed class, so [notes/thread_backed_class.md](thread_backed_class.md) applies -- with one documented departure,
that a worker's read error waits in its file's slot instead of stopping the reader on the spot.

Getting a file from there into the chain is `ChimeDequantizationKernel`
(`include/pirate/chimefrb/ChimeDequantizationKernel.hpp`), the GPU version of
`MsgpackFile`'s two decode methods: it turns the raw (scales, offsets, data) into the
intensity and the RFI mask a transform runs on, writing into a column window of a
longer array, so that several files can fill the time axis of a chunk and its postpadding. The mask has one channel
per coarse channel, and a coarse channel is masked at a time sample if ANY of its fine channels
is missing there (raw value 0 or 255), while every intensity keeps its decoded value. The
intensity agrees with the CPU decode bit for bit, and the mask with the CPU decode's weights
reduced by that rule, which is what its unit test asserts. The kernel ignores the mask saved in
the file, which the CPU decode can still apply (`apply_rfimask`); since the layouts agree, a
caller who wants it can AND it into the decoded mask.

A chain's RFI mask has the bytes of the mask that a data file carries
(`include/pirate/vibe_coded/rfi_mask.hpp` states the format), so nothing has to pack it after the
chain. The format is the one that `rf_kernels::mask_counter_data` wrote: the code that
`rf_pipelines::mask_counter_transform` pointed straight at a live `assembled_chunk`, so it
packed every mask in every file we read. The spot check `rfi_mask_bitorder` compares
`pack_rfi_mask()` (`pirate_frb/vibe_coded/utils.py`) with it. We do NOT port that kernel's other
output, the per-frequency and total counts of unmasked samples: their consumers were CHIME L1
infrastructure (the mask_measurements ring buffer, the web viewer) that pirate has no
counterpart for.

The dedisperser doesn't look at the mask, so an earlier transform must replace the masked samples. In the fake-bonsai
pipelines, this is a mask filler: `BonsaiMaskFiller`, which is bonsai's, or `MaskFillingJointDetrender`, which is not a
port. (The two other kinds of pipelines are described further below.) This paragraph and the next describe
`BonsaiMaskFiller`, and the one after them the other. What the rest of this note says of "the mask
filler" (its state, seed and timescales, and what a driver does with them) holds for both.

`BonsaiMaskFiller` (`include/pirate/chimefrb/BonsaiMaskFiller.hpp`) is a C++ transform that runs
`BonsaiMaskFillingKernel` (`include/pirate/chimefrb/BonsaiMaskFillingKernel.hpp`), the port of
`rf_kernels::online_mask_filler` in the form bonsai uses it. It turns the chain's intensity and
RFI mask into the one array that is dedispersed, in place: masked samples are replaced by noise,
with a running estimate of the channel's variance, and every sample is multiplied by a slowly
varying weight. It reads the mask at the chain's resolution (a fine channel is masked where its
coarse channel is), and keeps its state per fine channel, in a pstate array of shape (nbeams, 3, nfreq):
V_f, a running variance; D_f, its denominator (0 means "no estimate yet"); and W_f, a running weight in
[0,1]. All three are updated every 32 samples. The filler creates the globals `V` and `W`, of shape (nbeams,
nfreq, nt_padded/32), with the values after each 32 samples (the ones that these samples were filled and
multiplied with); in the postpadding, the last value is repeated. W^2 V is the predicted variance of the
chain's output, from which `BonsaiSnrmapWeights` computes the variance record (below). The filler runs on the
chunk only, and leaves the postpadding and the RFI mask untouched: its running estimates
must see every sample once, in time order, and the postpadding is the start of the next chunk,
which fills it then. So it should be the last transform that changes the intensity or the mask
(this is not enforced): a sample that a later transform masks is not filled, and a later change
to the intensity changes its variance. Its random numbers are a function of (seed, beam
id, channel, absolute sample index), and nothing else, so that they do not depend on where a run
starts, or on how it is split into launches; so it refuses a launch whose beam ids or `t0` are
unknown, or whose `t0` is not a multiple of 128. A driver gets the beam id from
`MsgpackFile.beam_id`, and the time from `fpga_begin / fpga_counts_per_sample`.

In a pipeline file, the filler's element holds bonsai's two timescales, `variance_timescale` and
`reweighting_timescale` (200 and 400 s in CHIME's production config). The second one is also its `prelude_timescale`,
the time a driver that starts from zeroed estimates should run the chain before using its output
(see `ChimeOfflineDedisperser` below; a
real-time driver ignores it). The seed is in its `params`, and it refuses
to be built without one. A driver asks the whole chain for the prelude, never
the filler: `chain.prelude_timescale` is the largest of the elements', and known after the context was constructed. The old
scalar code (`scalar_mask_fill_in_place()`) is not equivalent to the old AVX2 code, which is the
one that ran in production, and the one we ported. The filler does not compute bonsai's record
of the weighted variance (the record part of `bonsai::online_mask_filler`): it is a function of
V and W at the end of the chunk, and `BonsaiSnrmapWeights` computes it on the host, with
`variance_record()` (next paragraph). The output has the frequency order of the
input, highest first, so whatever consumes it needs to set
`DedispersionPlan::Params::input_freq_descending`. On real data (`pirate_frb cfrb compare_runs`,
12 beams of B0458+46 against bonsai run offline), the state agrees with bonsai's wherever the two
RFI chains made the same masking decisions: W bit for bit, V typically to 2e-6. The two chains
disagree in about 1% of 4096-sample chunks, on decisions near a clipper's threshold, and V then
differs by up to 14% (of the larger of the two) for a few chunks in the channels concerned; see
`misc/chimefrb/README.md`.

`MaskFillingJointDetrender` (`include/pirate/chimefrb/MaskFillingJointDetrender.hpp`) takes the place
of the last detrender and `BonsaiMaskFiller` together, in [`configs/chimefrb/pipeline_fake_bonsai.yml`](../configs/chimefrb/pipeline_fake_bonsai.yml). In the
other two fake-bonsai pipelines the detrender runs first and noise is then put under the mask. That noise has not gone
through the detrender, so the variance of a dedispersed sum depends on how much of it is masked. The
new class combines the two steps, in three spline fits, so that the mask leaves no trace in the variance. The class
docstring describes the fits, and a known limit. `notes/tex_sections/detrending_implementation.tex`
has the theory, and the test of the numpy reference `ReferenceMaskFillingJointDetrender` checks it by computing covariances exactly.

**Transforms with a joint spline fit.** `MaskFillingJointDetrender` is a subclass of `JointFitTransform`, the base class of all
transforms that fit splines in time and in frequency together. (Another one is `JointDetrender`, which just subtracts the
fit.) The docstring of the base class describes the fit, the rules for its arguments, and what a driver must know: the launches
must be consecutive chunks, and results are not reproducible bit for bit. If a fit fails, then the chunk and its postpadding
count as masked in this beam. A transform that changes the intensity then clears the RFI mask, too. But the saved RFI mask only
shows a failure in the RFI removal, since `RfiMaskExtractor` comes before the other transforms. The transform counts such fits, in the
pstate arrays `pa_failed_counts` and `pa_flag_counts`, and `ChimeRunReader.fits()` says in which chunks of a run they were.
A C++ transform makes its fits with the helper class `FitWindow` (`JointSplineFit.hpp`), which also has the
rule for failed fits. The numpy version of all this is in `pirate_frb/vibe_coded/ReferenceJointSplineFit.py`. To try the fit on any
array, use `joint_spline_fit()`. `pirate_frb cfrb fit_cases` shows its errors, for RFI masks that cause numerical problems.

After dedispersion, bonsai normalizes each tree's output with a running estimate of its variance
(`notes/chimefrb.tex`, sections 8 and 9), and that is ported as two host-only python classes.
`ChimeVarianceRingbuf` (`pirate_frb/chimefrb/ChimeVarianceRingbuf.py`, one per beam) is the
variance record: once per chunk the caller pushes the mean of W^2 V over each frequency bin,
computed from the mask filler's V and W by `variance_record()`, and the record is then
evaluated along dispersion sweeps. `ChimeVarianceEstimator` (`ChimeVarianceEstimator.py`, one per
tree) turns the measured mean square of the unnormalized peak-finder output, per DM bin, into the
bin weights Omega once per tree iteration: it predicts the variance from the record and a
transfer matrix T, and takes the median of sqrt(prediction / measurement) over the recent
iterations in which the prediction was stable. An iteration can be done in two parts: `predict()`, which needs
the record only, and `finish()`, once the measurement is there. It also interpolates Omega to arbitrary DM
positions, and computes the trigger mask. Everything is float64, and T, the tree's timing, the
spectator and profile axes (bonsai's spectral indices and profiles) and bonsai's tuning
parameters are constructor arguments, so that nothing CHIME-specific is built in. One argument
has no bonsai counterpart: `dm_offset` (0 in bonsai, whose trees all start at DM 0) makes DM
index d a sweep of `dm_offset + d` tree samples, which pirate's downsampled trees need. Two
departures from bonsai are deliberate: the trigger mask follows the intended rule rather than
bonsai's stride bug (the tex note, section 9; `trigger_mask()` takes flags of the caller's,
which is how the spot checks reproduce the bug when comparing), and the classes apply nothing:
the caller multiplies by the weights and zeroes the masked triggers. One footgun: in
`eval_sweep()`, `ns_f` is the time at which the sweep reaches the BOTTOM of the band, whatever
bonsai's comments say. Four spot checks compare the classes with bonsai: `variance_record`,
`estimator_steps` (one helper at a time), `trigger_mask`, and `running_estimator` (the whole
loop).

The estimator's two inputs from the dedisperser side come from `ChimeTransferMatrix`
(`pirate_frb/chimefrb/ChimeTransferMatrix.py`, host-side python): the transfer matrix T of
every tree of a `DedispersionConfig`, and `binned_mean_square()`, which averages the measured variance of a tree's
output (the global `unweighted_dd_variance_{i}`, see `ChimeDedisperser` below) over time and over DM bins. The
result is the binned mean square m that T predicts. Both use one binning, implemented once: frequency bins in the record's order (highest frequency first,
which is the opposite of pirate's), DM bins over each tree's own fine DM index, and subbands in
place of bonsai's spectral indices. A subband below the top level has coarser DM resolution,
so each of its rows covers several fine DMs; T and m are means over the rows of a (DM bin,
subband) cell (the class docstring has the details). A DM bin consists of whole
weight cells (the DM cells of the peak finder's weights, 64 fine DMs at CHIME's size): a weight cell
goes into the bin that holds its center, with all its rows, and into none if its center is below
`nclip`. So in tree 0, the lowest 64 fine DMs are left out, where bonsai leaves out 32. Every DM
bin must hold at least one weight cell, or the constructor raises. T is computed from
`nfreq_bins` calls to `fast_varmap.compute_detrender_free_varfine()`, one or two seconds at
CHIME's size, and is exact with no detrender. Pirate's T is not bonsai's, even for the same
tree: pirate's tree multiplies each merge by 1/sqrt(2), and its profiles peak at 1, so its
variances are bonsai's divided by 2^r * (1, 1, 9, 4) for a tree with 2^r channels and the four
ab4 profiles. The `transfer_matrix` spot check measures exactly that, on one tree with no
spectral-index trials or subbands, and with DM bins whose edges are at edges of weight cells. It
finds the per-DM variance and T otherwise equal to float32 roundoff -- so the two trees round
every channel's delay the same way. (Bonsai sums T in float32, 18000 terms per element or more,
which costs it 2e-4, so T agrees only to that level; the per-DM variance, a sum over the channels
alone, agrees to 2e-6.) Subbands, the frequency
order and m's normalization are beyond the spot check, and are covered by a noise test in
`test --cfrb`: Gaussian noise with a different variance in each frequency bin, through
`_GpuPipeline`, gives E[m] = T V, and a subband that sees only zero-variance bins gives m = 0
exactly. Pirate's downsampled trees keep only the upper half of their DM range, so their DM
index d is not a sweep of d tree samples, and their lowest DMs are not special; the per-tree
`nclip` and the estimator's `dm_offset` handle that, and `ChimeTreeAdapter` (below) sets both.

The dedisperser is `ChimeDedisperser` (`pirate_frb/vibe_coded/ChimeDedisperser.py`,
python), the last transform of a chain. It is a thin wrapper around `GpuDedisperser`, the dedisperser of the real-time
server. What the wrapper does:

  - It makes and allocates the `GpuDedisperser` when the context is constructed. This memory (5 to 8 GB at CHIME's size) belongs to the
    transform, and is not a part of the context.
  - It passes the chunk to `GpuDedisperser.launch()`, without the postpadding, in place (`GpuTreeGriddingKernel` takes a frequency stride).
    The input is highest frequency first, as the mask filler writes it. Neither the intensity nor the mask is changed.
  - It takes the peak-finding weights from the globals `snrmap_weights_{i}`, and doesn't care which transform has created them: another
    way to compute weights is another transform. The weights are copied into the kernel's strided layout with cupy, on the launch stream
    (`expand_pf_weights()`; `GpuPfWeightLayout.to_gpu()`, a synchronous host loop, is only the test's reference).
  - The outputs are the globals `coarse_snr_{i}` and `argmax_token_{i}`, and optionally the variance of the output (below).

The config must be float32, like the pipeline's intensity. A part of the ring buffer can be on the host (a small `max_gpu_clag`), but one
beam doesn't need this, so the files `configs/chimefrb/dedisperser_*.yml` keep all of it on the GPU. With several batches of beams, the `GpuDedisperser` has one
ring buffer for all of them, and orders the access to its own memory. Its rules for the order and the streams of the launches are the same as the chain's, and it gets the same
launches. So the wrapper only has to pass on the numbers of the chunk and the batch. The test, in `test --cfrb` and by hand at CHIME size, runs the wrapper in a chain, with
postpadding, several batches and streams, and weights that change from launch to launch, and compares it with a `GpuDedisperser` that is called directly. The outputs agree bit for
bit. `GpuDedisperser` has its own test against `ReferenceDedisperser` (`test --dd`).

**The variance of the output.** With `unweighted_dd_variance: true`, `ChimeDedisperser` also creates the globals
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

What connects the estimator to the dedisperser is `ChimeTreeAdapter`
(`pirate_frb/chimefrb/ChimeTreeAdapter.py`, host-side python). The estimator keeps bonsai's
conventions, and the adapter maps each of pirate's trees onto them. From a `DedispersionConfig`
it gives each tree's estimator arguments, the record's band, chunk and `max_delay`, and the
per-tree `nclip` for `ChimeTransferMatrix`; and it maps an estimator's results back onto its
tree, as weights with the shape of the global `snrmap_weights_{i}`, and as the rows of this chunk's `coarse_snr` to zero.
It builds nothing itself, and rejects configs with early triggers or several frequency zones.
The conventions:

  - One estimator iteration is one chunk, so `nt_iter` is the tree's samples per chunk.
  - Pirate's tree output at tree sample T is a pulse that reaches the BOTTOM of the band at T,
    with no latency (bonsai's lags by `nt_ftree_pad`). Its profiles are causal, reaching back
    up to 2 Wmax - 1 samples, so `t_pad` = 4 Wmax, the padding that
    `DedispersionPlan::compute_steady_state_it0()` uses: a DM bin then gets its first prediction
    in the chunk in which its `coarse_snr` rows become steady. At CHIME's size that is after 2 to
    9 chunks (8 to 36 s) in tree 0, and 37 to 65 chunks (149 to 262 s) in tree 3; the first
    weights come at least 4 chunks later.
  - A downsampled tree searches the upper half of a tree one rank larger, so its DM index d is
    a delay of ndm + d tree samples (`dm_offset` = ndm), and it has nothing to clip (`nclip`
    = 0, against 32 in tree 0).
  - A weight cell (64 DM indices at CHIME's size) gets the estimator's weight, interpolated between the DM bins at
    its centre, and 0 if any of its DM indices would get 0, which is bonsai's zero rule. A
    negative weight, which bonsai's extrapolation below the first bin's centre can give when
    the first bin's weight is under a third of the second's, becomes 0: the peak finder needs
    weights >= 0. Converged on constant noise at CHIME's size, these weights are within 0.5%
    of the exact analytic ones (`fill_host_weights()`'s, from each cell's largest variance) in
    98% of the cells, and at most 2.3% low; with half-bands, within 0.7%, and at most 4.4% low.
  - A `coarse_snr` row is masked if any (subband, profile) of any DM bin its DM indices
    interpolate from has weight 0: `coarse_snr` is a max over subbands and profiles. As in bonsai,
    the mask from a chunk's update applies to that chunk's own triggers. It can be computed before the chunk is
    dedispersed, since the weight is 0 where the predictions were not stable for long enough, and
    otherwise only where the measured variance is exactly 0.

The test in `test --cfrb` pushes a one-hot through `ReferenceDedisperser` in the tree domain,
which is where the time reference, the offset and the downsampling phase were confirmed, and
checks the startup against `compute_steady_state_it0()`. The `pulse_localization` spot check
puts the same 16 pulses through bonsai and through pirate (on its reference dedisperser, with
the adapter's weights from converged estimators), on two trees that both codes can build: the
argmax DM cells agree, the time cells agree up to the profiles' anchoring (bonsai anchors a
profile at its leading edge, pirate at its trailing edge), and the largest SNRs agree to 0.4%,
inside the bound that pirate's coarser weights set.

The per-chunk loop over these pieces is the transform `BonsaiSnrmapWeights`
(`pirate_frb/chimefrb/BonsaiSnrmapWeights.py`, python, one batch with one beam), between the mask filler and the dedisperser. It builds the
adapter, the transfer matrix, the record and one estimator per tree, with bonsai's tuning. The launch for chunk k
runs before chunk k is dedispersed, and does two things. First it finishes chunk k-1: it reads the measured
variance of that chunk's output (the globals `unweighted_dd_variance_{i}` of the previous chunk), reduces it to m, and gets Omega from the comparison with the
prediction, which gives the weights for chunk k. Then it pushes chunk k's entry of the record, and predicts
the variance of chunk k's output, which gives the trigger mask of chunk k. The results are the globals
`snrmap_weights_{i}` and `trigger_mask_{i}`. The weights of the first chunk are zero. Omega, m and vhat of a chunk are
thus known one launch later; after the last launch, a driver that stores them calls `finish_chunk()`. Unlike
other transforms, this one waits for the GPU, and works on the CPU, for a few milliseconds per chunk. Its history of earlier chunks is there
too, in numpy arrays.

`ReferenceBonsaiSnrmapWeights` (`pirate_frb/chimefrb/ReferenceBonsaiSnrmapWeights.py`, host-side python, one per beam) is the
same loop outside of a chain, in bonsai's order: `update(vbar, unweighted_dd_variance)`, after a chunk is dedispersed, does the whole
iteration, and leaves `weights[itree]` for the next chunk, and `mask_rows[itree]`, the rows of this chunk's `coarse_snr` to
zero. Only a test uses it: that of `ChimeOfflineDedisperser` compares a run with the same pieces run by hand, this one in place of
`BonsaiSnrmapWeights`. The two give the same numbers, except that `ReferenceBonsaiSnrmapWeights` also masks a row where
m is exactly 0.
The weights depend on m, so all averages that lead to m are plain sums on the GPU. (With the atomic adds of
`cupyx.scatter_add`, the result would have different bits on every call.) So a run's weights are reproducible bit for bit, if its
pipeline has no joint spline fit. `test --cfrb` checks `BonsaiSnrmapWeights` against
the four pieces run by hand, and on Gaussian noise, followed by `ChimeDedisperser`. On noise at
CHIME's size with a real beam's channel variances sigma_f^2 (measured once, by hand), the
converged Omega is the exact E[m]^(-1/2) to better than 1% and scatters by 0.04-0.9% (no subbands; up to
1.1% with half-bands) from chunk to chunk, nmsq agrees with its expectation, and each DM bin
gets its first weights exactly 4 chunks after its first prediction. The prediction T vbar there
differs from E[m] by up to 0.4% (3% for a half-band), since the record averages sigma_f^2 over
frequency bins in which half the channels are masked; a converged Omega does not see that, as
it tends to E[m]^(-1/2) whatever the (constant) record.

**The cautious pipeline.** The pipeline [`configs/chimefrb/pipeline_cautious.yml`](../configs/chimefrb/pipeline_cautious.yml) has none of the pieces of the last few
paragraphs, except `ChimeDedisperser`. In place of a mask filler and `BonsaiSnrmapWeights`, it has three transforms that are not
ports. The theory is in `notes/tex_sections/introduction.tex` and
`notes/tex_sections/cautious_variance_map.tex`.

  - `CautiousVarianceEstimator` (C++) estimates the noise variance of every channel: a joint spline fit removes the baseline,
    and bonsai's running mean averages the squares of what is left, over 3.4 s of good samples. It leaves the
    intensity and the mask alone.
  - `CautiousDetrender` (C++) starts again from the raw intensity. A second joint fit removes the baseline, masked samples are
    filled with noise of variance V, and every channel is scaled to a variance `N_out` that we choose, and that changes over
    about 8 s. At last, it detrends with equal weights in all channels. This step is the same linear operation in every
    chunk. So the variance of every dedispersed output is a fixed function of the global `N_out`.
  - `CautiousSnrmapWeights` (python, one beam per batch) evaluates this function, with `pirate_frb.vibe_coded.DetrendedVarianceMap`. A pulse can
    take 4 minutes to cross the band, and each channel must contribute the `N_out` of the time when the pulse was there. So
    the transform keeps the last 4.4 minutes of `N_out`, as sums over 256 groups of channels, in steps of 512 samples. The
    weights change from step to step, i.e. 8 times per chunk.

What differs from the fake-bonsai pipelines, for a driver: the weights don't depend on the output of the chunk before, so
nothing has to be finished after the last chunk. There is no trigger mask. Where a weight can't be trusted (at
the start of a run, below DM 13, in a subband with little noise), it is 0, and so is the SNR. Early triggers are
allowed. The two fits can fail independently: then the estimator keeps its V (and doesn't touch the RFI mask), or the detrender
treats the chunk and its postpadding as fully masked, and clears the RFI mask.

**The aspirational pipeline.** The pipeline [`configs/chimefrb/pipeline_aspirational.yml`](../configs/chimefrb/pipeline_aspirational.yml) also predicts the
weights, but it doesn't bring the channels to a variance of its own choice. Each channel is weighted by the inverse of its noise
variance, which may jump from one moment to the next, and masked samples are 0. Again, there are three transforms that are not
ports. The theory is in `notes/tex_sections/introduction.tex` and `notes/tex_sections/aspirational_snrmap_weights.tex`.

  - `AspirationalVarianceEstimator` (C++) estimates the noise variance V of every channel, every 32 samples, from the raw data
    within 0.8 s. It creates the globals `V` and `W`. The weight W is 1/V times a power of the frequency, or 0 where V is not
    reliable or the channel is dead. It leaves the intensity and the mask alone.
  - `JointDetrender` (C++), with weights, subtracts a joint spline fit, in which every good sample counts with weight W, and
    multiplies the result by W. It works for any weights, and knows nothing about variances.
  - `AspirationalSnrmapWeights` (python, one beam per batch) predicts the variance of every dedispersed output from the RFI mask, `V` and
    `W`. It adds up the noise along the dispersion sweep, from sums over 256 groups of channels that it keeps for the last 40 s (in
    steps of 32 samples, for the first tree) and 4.4 minutes (128 samples, for the others). Then it multiplies by the share of the noise
    that survives the detrender (`pirate_frb.vibe_coded.DetrenderLossTable`), which depends on W. In the first tree, this share is
    computed in every chunk. It reads the noise of an ordinary beam from a file in
    `pirate_frb/vibe_coded/data/`. `DetrenderLossTable` is approximate, and small corrections make it exact for that beam.

For a driver, it is like the cautious pipeline: nothing has to be finished after the last chunk, there is no trigger mask, early
triggers are allowed, and where a weight can't be trusted, it is 0. Three things are different. The globals `V` and `W` start `nt_lookback` = `detrender_nt_node` = 512
samples BEFORE the chunk, since the detrender's fit does. (A detrender that expects another start refuses them.) If the fit
fails, then the output is 0, also in the postpadding, and the RFI mask is cleared, so that the weights know about it. And no transform draws
random numbers, so the pipeline file has no seed.

Where in a chain the mask is taken is itself a transform, `RfiMaskExtractor`
(`pirate_frb/vibe_coded/RfiMaskExtractor.py`, python): it changes nothing, and copies the mask
it sees (that of the chunk, without the postpadding) to the global `extracted_rfi_mask`. The global is exported, since the
extractor is normally inside the `RfiMaskPipeline`. A chain can have several extractors, with different names
(the parameter `array_name`). The transform is the old `mask_counter` in
its mask-saving role -- the CHIME L1 server saved the mask at the LAST mask_counter of its
chain and used the others for statistics, so `cfrb json2yaml` turns that one into an extractor and skips the rest.

`ChimePipelineRunner` (`pirate_frb/chimefrb/ChimePipelineRunner.py`, python) runs a chain on a stream of files: it decodes them, assembles
them into chunks, and launches the chain on each chunk, on one CUDA stream. The results are the chain's globals, which a driver
reads with `pipe.ctx.get_global()`. The class doesn't know what the chain computes. The chain can be RFI removal alone, or
a whole search. The chain's `nfreq_coarse` must be that of the files, which is checked. Points that matter
to a driver (the class docstring has the details):

  - *Chunks.* With postpadding, the arrays of consecutive chunks overlap: those of chunk k have the files of chunk k,
    followed by the files after them. So the chain runs on chunk k only when chunk k+1's first
    files have arrived, and the last chunk of a stream, which never gets its postpadding, is
    dropped (`finish()`; N whole chunks give the results of N-1). The postpadding must be a whole
    number of files, and at most one chunk.
  - *Context.* The class constructs the chain's context, so a second stream of files needs a new chain and a new
    `ChimePipelineRunner`. It tells the chain the files' beam id, the chunk's `t0` (from its first file, which must therefore start at a
    whole sample), and the number of the chunk.
  - *Validity.* `put_file()` returns True when it has launched a chunk. The chunk's results are then valid on the class's stream until
    the next `put_file()`. The stream is the constructor's argument, by default the cupy stream that is current when the class is
    built. So a driver that does everything inside one `with stream:` (or all on the default stream) is correct
    without further thought.
  - *RFI masks.* `get_rfimask()` returns the extracted mask of one file: a range of columns of the chunk's mask, which, seen as
    bytes, is what a data file stores as its `rfi_mask`. A driver with one thread puts files until `put_file()` returns True, then
    takes all masks of that chunk. Without an extractor in the chain there are none.

`pirate_frb cfrb reproduce_rfimask` runs the transforms of a pipeline file up to the one with the `RfiMaskExtractor` over an acquisition, and compares
against the saved masks (of the processed files: with postpadding, it lists the last chunk's
files as not compared). `pirate_frb cfrb compare_runs` compares the front end of a search with the old pipeline's on real data,
from the masks and the filler's state that the two codes' run directories save (see the mask
filler paragraph above).

A chain keeps GPU memory from its construction, so it
runs on the device it was built on: every transform records it (`cuda_device_id`),
`PipelineTransform::launch()` raises if another device is current, a container refuses elements
built on another device, and `ChimePipelineRunner` runs on the chain's device. (CUDA's current device is per thread, and a new thread
starts on device 0, so a producer thread must select it.)

`ChimeOfflineDedisperser` (`pirate_frb/chimefrb/ChimeOfflineDedisperser.py`, `pirate_frb cfrb run_acq`) runs a pipeline on saved
data, one beam after another. It is constructed from a `Pipeline` and a `DedispersionConfig`. For each beam, `run(files, rundir)` makes a clone of the pipeline, feeds the
files to it with a `ChimePipelineRunner`, and writes a run directory (`ChimeRunWriter`), which `ChimeRunReader` reads. It is pirate's
counterpart of `02-run-oldpipe.py`, and both choose
their files with `acquisition.select_files()`, so chunk k of one is chunk k of the other. The chain must create the globals
`coarse_snr_{i}` and `argmax_token_{i}`. Everything else is optional.

With postpadding, the last of the N selected chunks has no data after it, so N-1
chunks are searched: the run directory's `files.txt`, `rfimask.npy` and `nchunks` cover those,
the manifest records `nt_postpadding` and the unprocessed files
(`inputs.files_without_postpadding`), and `compare_runs` compares such a run with a run of the
same files without postpadding over the chunks both have.

The mask filler starts
from zero, and its weight W_f takes up to 400 s to settle, during which the predicted variance
grows and the estimator's stability test fails. So before the data, the chain is fed a
PRELUDE: the data's first min(T, 2 tau), in whole chunks, where tau is the chain's
`prelude_timescale` (400 s with a mask filler; in the cautious and the aspirational pipeline 60 s, which is the memory of
two of the clippers; 0 means no prelude; data shorter than tau are refused), played backwards (the files in reverse
order, each reversed by `MsgpackFile.time_reversed()`), with timestamps that end where the
data begin, flowing straight into the data (with postpadding, the last prelude chunk's
postpadding is the data's first files). The filler's rules work the same in either direction,
and so does the production RFI removal, `rfi_21_03_07_original.yml` (no state between chunks, no
postpadding, aligned windows). So the data start with the filler in its steady state. (A chain
with postpadding or pstate sees its context on the other side of a chunk in the prelude, so its
decisions there are not those it makes on the same data played forwards.) The prelude's length comes from all N selected
chunks, so runs of the same files with and without postpadding play the same files backwards.

For the transforms, the prelude is data like any other, and its first chunk is `ctx.ichunk` = 0. Only `ChimeOfflineDedisperser`
knows about it, and doesn't write its results. So the prelude is dedispersed, too, and the data are searched from the first
sample on at every DM whose dispersion sweep is shorter than the prelude. In the pipelines with a mask filler, the prelude
takes 800 s (if there are enough data), so this is every DM, and the running estimator has started, too. In the other
pipelines, the prelude takes 119 s, and the longest sweep 259 s, so at the highest DMs the search starts up to 140 s after the
data. (A sweep that starts in the prelude finds real noise and real RFI there, but no bursts, since the mirror image of a burst
is dispersed the wrong way round.)

`prelude=False` (`--no-prelude`) starts the whole search from zero at the first data chunk, as
bonsai did, and has no minimum length.

The run directory holds, per data chunk, the triggers
(pirate's coarse SNR arrays, `coarse_snr`, unmasked) and argmax tokens, in `snrmap.asdf` (pirate's snrmap
file, see [`notes/snrmap_format.md`](snrmap_format.md)), the trigger mask, if the chain has one (`ChimeRunReader.coarse_snr()` and `global_max()` apply it by
default), and the RFI mask of every data file (`rfimask.npy`, unless `save_rfimask=False`). The manifest has the texts of the three yaml
files, and per chunk the number of mask samples that differ from the saved masks (in the prelude, both reversed). If the
dedisperser measures the variance of its output, there is also `nmsq`, the check of the weights that is described above (computed by
`normalized_mean_square()` in `ChimeDedisperser.py`). If the
chain has a `BonsaiSnrmapWeights`, there are also its diagnostics: the weights, Omega, m and vhat, the filler's V and W, and the variance record. If it has a
`CautiousSnrmapWeights`, whose weights change within a chunk, there are other files: V and
`N_out` at the end of each chunk, and the sums over groups of channels from which the weights are computed. The weights themselves are not
stored. With an `AspirationalSnrmapWeights`, there are no other files. The manifest lists the chunks in which a spline fit failed or did not converge. `show_run` and `compare_runs` work on every run, and
say what they can't report for lack of data.

On the 12 beams of B0458+46, the running weights normalize the output (the
variance of the SNR is 0.99-1.01 at every DM and profile, where exact weights from a per-channel
variance, the rule of `fill_analytic_weights()`, give 0.78 for the widest profile, since they
ignore the detrenders), the pulsar remains the global maximum of beams 2121 and 3121, and
all DMs are searched from the first chunk on (without the prelude, they start after 260-590 s,
against bonsai's 93-592 s). The strongest broadband RFI event
(349-354 s, undispersed) reaches SNR 33 with the prelude, against 11.5 in bonsai. That is a
difference in widths, not in normalization: dedispersion turns an undispersed burst into a long
pulse, best matched by pirate's widest profiles (31-47 ms), and bonsai's trees for widths above
8 ms have not started yet at that time (its run starts cold); limited to the widths of bonsai's
tree 0, pirate gives 12.5. Without the prelude, pirate's trigger mask removes most of that
event: the mask filler's weights are still rising then, and together with the burst they move
the predicted variance by more than the 20% stability threshold. (These numbers are from the pipeline
`pipeline_fake_bonsai_original.yml`.) The class
docstrings have the details; `pirate_frb cfrb show_run` reports on a run, and `compare_runs`
compares two (below).

Surveying files is a different job from reading them, and `MsgpackFile.read(filename,
metadata_only=True)` is the cheap way to do it: it parses every scalar and stops before the
array bodies, ~30x faster than a full read and validating the file just as thoroughly. The
arrays raise if touched. Use it to ask what a directory contains (beams, FPGA ranges) or
whether its files have the uniform parameters that sharing one `SlabAllocator` requires.

That is what `pirate_frb cfrb check_acq <acqdir>` does
(`pirate_frb/chimefrb/acquisition.py`), and it is worth running before pointing anything at a
directory of `chunk_NNNNNNNN.msg` files. AN ACQDIR IS NOT NECESSARILY ONE ACQUISITION: some of
ours have gaps in the file indices, and some change `beam_id` partway through
(`/scratch/tweiss_rfi/incoherent_2026-05-22` is 3018 files of beam 1000 followed by 10752 of
beam 0). Anything that treats a whole acqdir as one stream -- a `MsgpackReader` over
the sorted file list, a `SlabAllocator` sized from the first file -- is wrong on those.
check_acq splits the directory into its largest valid subacquisitions, where valid means
consecutive file indices and one value each of (beam_id, nupfreq, nt_per_packet,
fpga_counts_per_sample, nrfifreq), and names the reason for every break. Its `-s/--split`
flag then MOVES the files, putting each subacquisition in a sibling directory
`<acqdir>_sub1`, `_sub2`, ...; files belonging to no subacquisition (unreadable ones, and
anything not named `chunk_NNNNNNNN.msg`) stay behind in the original.

## Appendix A: building the chimefrb code

The 11 repos above do not build out of the box on a modern system, and their `master`
branches do not form a working set. All of that is handled by:

```
misc/chimefrb/build_oldpipe.sh          # all 11 repos, in dependency order
misc/chimefrb/build_oldpipe.sh bonsai   # or just one
```

This takes about a minute from scratch. It never touches `../../extern`: each repo is
rsynced into `misc/chimefrb/oldpipe/src/`, patched there if needed, and installed into
`misc/chimefrb/oldpipe/prefix`. The whole `oldpipe/` directory is gitignored and
per-worktree, so it is always safe to delete and rebuild, and agents working in
parallel worktrees cannot collide.

To use the result:

```
. misc/chimefrb/oldpipe/env.sh
oldpython -c 'import rf_pipelines'    # 'oldpython' is the python 2.7 in the conda env
```

The build needs a conda env named `chimefrb`, which SHOULD ALREADY EXIST. It supplies
python 2.7 and the old C/C++ libraries (the sandbox cannot create it: miniforge3 is
mounted read-only and the conda channels are not on the egress allowlist). It was
created with:

```
conda create -n chimefrb --override-channels -c conda-forge \
  python=2.7 numpy 'cython<3' \
  'hdf5=1.10' h5py \
  fftw jsoncpp zeromq cppzmq 'msgpack-c<4' libpng yaml-cpp libcurl lz4-c \
  pkg-config \
  matplotlib pillow pyyaml pyzmq msgpack-python
```

If the build fails, `misc/chimefrb/README.md` has the details: which branch each repo
must be on and why, what the local patches are for, and the two known test failures.
Read it before changing anything -- several of the constraints look arbitrary and are
not (the `hdf5=1.10` pin in particular is load-bearing in both directions).

## Appendix B: spot checks against the chimefrb code

A "spot check" runs one piece of the old code and compares it against its pirate
equivalent. These are one-off correctness checks used during development, not part of
the pirate test suite. They live in `misc/chimefrb/spot_checks/`, beside the build script
that produces the `oldpipe/` they run against (Appendix A).

```
misc/chimefrb/spot_checks/run_spot_tests.py             # all
misc/chimefrb/spot_checks/run_spot_tests.py -l          # list them
misc/chimefrb/spot_checks/run_spot_tests.py <name>      # just one
```

They are deliberately NOT dispatched from `pirate_frb/__main__.py`, and should not be:
they need `oldpipe/` built, which `python -m pirate_frb test` must never require.

### How one is put together

Each spot check is a directory under `misc/chimefrb/spot_checks/` holding exactly two
files:

```
<name>/driver.cpp    the OLD side
<name>/test.py       the NEW side, and the comparison
```

The driver is a standalone program with one job:

```
driver <in_1.npy> ... <in_m.npy> <out_1.npy> ... <out_n.npy> [key=value ...]
```

Most drivers read one array and write one (`m = n = 1`). The driver knows its own `m` and
`n`, and one with more than one array on either side parses its command line with
`npy::cmdline(argc, argv, m, n)`, which throws if a test passes the wrong number of
arrays. Arrays that share a shape and travel together, like an (intensity, weights) pair,
are stacked into one array along a leading length-2 axis; arrays of different shapes, or
that are different things, are passed separately.

It links only chimefrb libraries, prints nothing on success, and signals failure by
exit status. It knows nothing about pirate, about what it is being compared against, or
about what counts as agreement. `test.py` owns all of that: it generates the input, runs
the pirate side, and decides the tolerance.

`.npy` is the exchange format because numpy reads and writes it for free on the pirate
side, and `misc/chimefrb/spot_checks/npy.hpp` handles it on the chimefrb side.
`misc/chimefrb/spot_checks/harness.py` supplies `run_driver()`, which compiles the driver
on demand and moves the arrays across (one array or a list, each way), and
`Test.check_allclose()`, which reports the disagreement it actually measured rather than
just pass/fail.

Read `misc/chimefrb/spot_checks/dispersion_delay/` before writing a new one. It is short
on purpose, and it is a real comparison: bonsai and pirate use dispersion constants that
differ by 4.8e-7, so it is an example of a spot check where exact agreement is the wrong
expectation.

### Adding a new spot check

1. Make a directory `misc/chimefrb/spot_checks/<name>/` and copy the two files from
   `dispersion_delay/` as a starting point.
2. In `driver.cpp`, include `"../npy.hpp"` plus whatever chimefrb headers you need,
   read the input arrays, compute, write the output arrays. Do not print on success.
3. In `test.py`, generate the input, call `harness.run_driver()`, compute the pirate
   answer, and compare with `Test.check_allclose()`.
4. Run it. `run_spot_tests.py` picks it up automatically; `test.py` also runs directly,
   which is easier when debugging.

Three rules worth following:

  - NOTHING BINARY GETS COMMITTED. Generate the input from a seed written down in
    `test.py`, and let the driver regenerate its output every run. Compiled drivers and
    scratch arrays go under `oldpipe/spot_tests/<name>/`, which is gitignored and is
    discarded whenever the old pipeline is rebuilt (correct, since a driver links
    against it).

  - STATE AN EXPLICIT TOLERANCE, AND SAY WHY IN THE SAME PLACE. These are rarely
    arbitrary. In `dispersion_delay` the tolerance IS a fact about the two codes, not a
    fudge factor. A tolerance with no stated reason cannot be reviewed later.

  - KEEP THE INPUT SMALL. Nothing is cached between runs, so a large array costs
    runtime every time and usually buys no extra coverage.

One caution when interpreting a result: the chimefrb unit tests seed their RNGs from OS
entropy and do not print the seed, and at least one of them (`rf_kernels
test-intensity-clipper`) fails a few percent of the time. A single green run of the old
code is weaker evidence than it looks. Re-run before believing a disagreement.

### The whole search, offline

The whole old search can be run offline, as a reference for end-to-end comparisons.
`misc/chimefrb/02-run-oldpipe.py` runs the RFI chain and bonsai on one beam of saved data the
way the L1 server ran them, and saves, after every 4096-sample chunk, bonsai's coarse triggers,
its trigger weights and the mask filler's state, and the RFI chain's mask for every file.
`BonsaiRunReader` (`pirate_frb/chimefrb/BonsaiRunReader.py`) reads a run. The files are chosen
by `acquisition.select_files()` (pirate's `check_acq()` and the L1 server's 4-file alignment),
as `ChimeOfflineDedisperser` chooses them, so the two run on exactly the same chunks. See
"Running the old pipeline offline" in `misc/chimefrb/README.md`.

`pirate_frb cfrb show_run RUNSET` (`pirate_frb/chimefrb/show_run.py`) reports on one run of
either code (or one per beam): cost, the front end's masks, startup per DM bin and the running
estimator's, the variance of the SNR (pirate; for all three kinds of weights), the trigger mask, events per hour of live data on
the run's grid, and optionally a pulsar's pulses. It shares its building blocks
(`pirate_frb/chimefrb/run_helpers.py`: the grid, liveness, startup, events, pulses) with
`compare_runs`, so the two report the same quantities the same way.

`pirate_frb cfrb compare_runs A B` (`pirate_frb/chimefrb/compare_runs.py`) compares two run
directories of either code, beam by beam: pirate against the old pipeline, pirate against
pirate, or the old pipeline against itself. Everything goes through the accessors that
`ChimeRunReader` and `BonsaiRunReader` share (`TreeGeometry` describes a tree in their common
terms), so nothing in it depends on which code made a run, or on its config. It compares the
front end (the RFI masks, the filler's state and the variance record), the startup per DM, the
triggers on a common grid (the coarsest DM and time cells of any tree, 6.47 DM x 126 ms for
CHIME, into which every coarse cell of both nests), their events (connected cells above a
threshold), matched between the runs, with a cause for every unmatched one (near the threshold,
the other run still starting up at that width, its trigger mask, normalization, the RFI chains,
a band the other does not search), the two estimators' weights chunk by chunk, the trigger mask,
and optionally a pulsar's pulses. Two runs of one code differ, because the mask filler fills
masked samples with random numbers (an unseeded generator in the old code, a seed in pirate's),
and such pairs give the floors (`--floor`); two pirate runs of the same config, flags and seed
are identical (apart from the snrmap file's provenance) if the pipeline has no joint spline fit, which the report says first. A run
whose files are the first files of the other's (a pirate run with postpadding against one
without, which has one chunk more) is compared over the chunks both have, and the report says
how many were left out. The width
of a pulse is the thing to keep in mind when reading the results: the two codes search the same
set of widths, but pirate searches them all in each tree, while bonsai splits them among trees
that start minutes apart, so early in a run pirate finds wide events that bonsai cannot yet see.
See "Comparing two runs" in `misc/chimefrb/README.md` for the results.
