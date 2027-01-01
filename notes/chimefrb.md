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

This note is about what we have ported from it (subpackage `pirate_frb.chimefrb`), and about the programs that search CHIME's saved data.
[notes/vibe_coded.md](vibe_coded.md) has the interface of the transforms, and the transforms that are not ports.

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
    The base classes of the transforms (`PipelineTransform`, `PipelineContext`) are in namespace `pirate::vibe_coded`, and in directories
    `vibe_coded` instead of `chimefrb`. Code in chimefrb may use vibe_coded and the rest of pirate, but neither of these may use chimefrb.

  - Put new python code in a subpackage `pirate_frb.chimefrb`, and import C++ code into this subpackage somewhere
    (`pirate_frb/chimefrb/cpp_transforms.py` for a transform). The python base classes (`PythonTransform`, `PipelineContainerBase`) are in `pirate_frb.vibe_coded`.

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

## The ported transforms

There are ports of the old RFI transforms and of bonsai's mask filler. `docs/source/chimefrb.md` lists all
transforms, ported or new, and says what each one does.
A newly ported transform should follow the interface in [notes/vibe_coded.md](vibe_coded.md)
(constructor: `params` first, then the semantic
parameters in the old code's order, then performance knobs; the class name passed to the
base is what prefixes its error messages). The transforms know nothing about the json format of
the old search. `pirate_frb cfrb json2yaml` converts the RFI removal of an old json chain to yaml, with
`pipeline_yaml_from_legacy_json()`, whose file has everything about the old format.

The port of `rf_pipelines::wi_sub_pipeline` is `RfiMaskPipeline`, and the port of `rf_pipelines::mask_counter_transform`, in its
mask-saving role, is `RfiMaskExtractor`. Both are in `pirate_frb.vibe_coded`, and described in [notes/vibe_coded.md](vibe_coded.md). Two ported kernels are
there too, since code in that subpackage uses them: `GpuWiDownsamplingKernel` and `GpuWrmsKernel`.

## The data files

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

## Mask fillers

The dedisperser doesn't look at the mask, so an earlier transform must replace the masked samples. In the fake-bonsai
pipelines, this is a mask filler: `BonsaiMaskFiller`, which is bonsai's, or `MaskFillingJointDetrender`, which is not a
port. (The two other kinds of pipelines, cautious and aspirational, are described in [notes/vibe_coded.md](vibe_coded.md).) This paragraph and the next describe
`BonsaiMaskFiller`, and the one after them the other. What this note and [notes/vibe_coded.md](vibe_coded.md) say of "the mask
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
chain's output, from which `BonsaiSnrmapWeights` computes the variance record (see "Bonsai's normalization" below). The filler runs on the
chunk only, and leaves the postpadding and the RFI mask untouched: its running estimates
must see every sample once, in time order, and the postpadding is the start of the next chunk,
which fills it then. So it should be the last transform that changes the intensity or the mask
(this is not enforced): a sample that a later transform masks is not filled, and a later change
to the intensity changes its variance. Its random numbers are a function of (seed, beam
id, channel, absolute sample index), and nothing else, so that they do not depend on where a run
starts, or on how it is split into launches; so the first
sample of the stream must be a multiple of 128. A driver gets the beam id from
`MsgpackFile.beam_id`, and the time from `fpga_begin / fpga_counts_per_sample`.

In a pipeline file, the filler's element holds bonsai's two timescales, `variance_timescale` and
`reweighting_timescale` (200 and 400 s in CHIME's production config). The second one is also its `prelude_timescale`,
the time a driver that starts from zeroed estimates should run the chain before using its output
(see `ChimeOfflineDedisperser` below; a
real-time driver ignores it). The seed is in its `params`, and it refuses
to be built without one. A driver asks the whole chain for the prelude, never
the filler: `chain.prelude_timescale` is the largest of the elements'. The old
scalar code (`scalar_mask_fill_in_place()`) is not equivalent to the old AVX2 code, which is the
one that ran in production, and the one we ported. The filler does not compute bonsai's record
of the weighted variance (the record part of `bonsai::online_mask_filler`): it is a function of
V and W at the end of the chunk, and `BonsaiSnrmapWeights` computes it on the host, with
`variance_record()` (see "Bonsai's normalization" below). The output has the frequency order of the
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
It is a subclass of `JointFitTransform`, so what [notes/vibe_coded.md](vibe_coded.md) says about transforms with a joint spline fit holds for it.

## CautiousVarianceEstimator

`CautiousVarianceEstimator` (`include/pirate/chimefrb/CautiousVarianceEstimator.hpp`) is a C++ transform that is not a port, but runs
bonsai's variance estimator. It estimates the noise variance of every channel: a joint spline fit removes the baseline,
and bonsai's running mean averages the squares of what is left, over 3.4 s of good samples. It leaves the
intensity and the mask alone. If its fit fails, then it keeps its V, and doesn't touch the RFI mask. It is
used in the cautious pipeline, which [notes/vibe_coded.md](vibe_coded.md) describes, and is a subclass of `JointFitTransform`, too.

## Bonsai's normalization of the dedispersed output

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
output (the global `unweighted_dd_variance_{i}`, see "The dedisperser" in [notes/vibe_coded.md](vibe_coded.md)) over time and over DM bins. The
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
`nclip` and the estimator's `dm_offset` handle that, and `ChimeTreeAdapter` (next paragraph) sets both.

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
    of the exact analytic ones (`compute_detrender_free_weights()`, from each cell's largest variance) in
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

## Running a pipeline on data files

`ChimePipelineRunner` (`pirate_frb/chimefrb/ChimePipelineRunner.py`, python) runs a chain on a stream of files: it decodes them, assembles
them into chunks, and launches the chain on each chunk, on one CUDA stream. For every chunk, it then calls a function that the caller has passed to
the constructor, `process_chunk(ichunk, ctx)`. This function uses the results, which are the chain's globals (`ctx.get_global()`). The class doesn't know what the chain computes. The chain can be RFI removal alone, or
a whole search. The chain's `nfreq_coarse` must be that of the files, which is checked. Points that matter
to a driver (the class docstring has the details):

  - *Chunks.* With postpadding, the arrays of consecutive chunks overlap: those of chunk k have the files of chunk k,
    followed by the files after them. So the chain runs on chunk k only when chunk k+1's first
    files have arrived, and the last chunk of a stream, which never gets its postpadding, is
    dropped (`finish()`; N whole chunks give the results of N-1). The postpadding must be a whole
    number of files. The raw files stay on the GPU until they are not needed any more, and each chunk is decoded from them when it is launched. (The chain modifies its
    input in place, so the postpadding is decoded again for the next chunk.)
  - *Context.* The class constructs the chain's context, so a second stream of files needs a new chain and a new
    `ChimePipelineRunner`. The beam id of the files and the time of the first one are arguments of
    the constructor, and are compared with the first file (which must start at a whole sample).
  - *Validity.* `process_chunk()` runs inside the chunk's `with ctx.batch(...)`, and the class's stream is current there. The results can only be used there, and on
    this stream (or copied). The stream is the constructor's argument, by default the cupy stream that is current when the class is
    built.
  - *RFI masks.* `get_rfimask()` returns the extracted mask of one file: a range of columns of the chunk's mask, which, seen as
    bytes, is what a data file stores as its `rfi_mask`. With one thread, `process_chunk()`
    takes all masks of its chunk. Without an extractor in the chain there are none.
  - *Device.* The class runs on the chain's device (see "The GPU of a chain" in [notes/vibe_coded.md](vibe_coded.md)).

`pirate_frb cfrb reproduce_rfimask` runs the transforms of a pipeline file up to the one with the `RfiMaskExtractor` over an acquisition, and compares
against the saved masks (of the processed files: with postpadding, it lists the last chunk's
files as not compared). `pirate_frb cfrb compare_runs` compares the front end of a search with the old pipeline's on real data,
from the masks and the filler's state that the two codes' run directories save (see
"Mask fillers" above).

## Searching saved data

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
dedisperser measures the variance of its output, there is also `nmsq`, the check of the weights that is described in [notes/vibe_coded.md](vibe_coded.md) (computed by
`normalized_mean_square()` in `pirate_frb/vibe_coded/ChimeDedisperser.py`). If the
chain has a `BonsaiSnrmapWeights`, there are also its diagnostics: the weights, Omega, m and vhat, the filler's V and W, and the variance record. If it has a
`CautiousSnrmapWeights`, whose weights change within a chunk, there are other files: V and
`N_out` at the end of each chunk, and the sums over groups of channels from which the weights are computed. The weights themselves are not
stored. With an `AspirationalSnrmapWeights`, there are no other files. The manifest lists the chunks in which a spline fit failed or did not converge. `show_run` and `compare_runs` work on every run, and
say what they can't report for lack of data.

On the 12 beams of B0458+46, the running weights normalize the output (the
variance of the SNR is 0.99-1.01 at every DM and profile, where exact weights from a per-channel
variance, the rule of `compute_detrender_free_weights()`, give 0.78 for the widest profile, since they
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
compares two (Appendix B).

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
