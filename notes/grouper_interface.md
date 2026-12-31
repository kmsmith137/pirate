# Writing a grouper

The next step after the FRB search (`pirate`) is the "grouper".
The grouper receives "SNR maps" from `pirate`.
(For each time chunk, the SNR map consists of a pair of 2-d arrays in the
dm/time plane, for each dedispersion "tree" and for each beam: a coarse SNR
array `coarse_snr`, and an argmax token array `argmax_token`. See below.)

The purpose of the grouper is to identify peaks in the dm/time plane,
run a classifier on each peak, and send a top-k list of peaks ("events")
to the "sifter". The sifter is a process that runs on a central node,
that receives events from groupers on all search nodes.

Every grouper is named and configured by one yaml block, a `GrouperConfig`:
```yaml
grouper:
    type: toy           # or bowtie, ...
    snr_threshold: 9.0  # every grouper has one
                        # ... then the grouper's own params
```
The block lives in a dedispersion config (optional), or alone in a "grouper-only" file
(e.g. [`configs/grouper/toy.yml`](../configs/grouper/toy.yml)). There are two kinds of grouper:

 - The bowtie grouper (`GpuBowtieGrouper`, type `bowtie`), in C++/CUDA. By default, it runs
   inside `pirate` (the search server).

 - Python groupers, which subclass `PythonGrouper` and implement one hook,
   `_process_batch(batch)`, usually with `cupy`. A python grouper runs in a separate grouper
   process (`pirate_frb run grouper`), or offline on saved SNR maps
   (`pirate_frb run offline_grouper`) or after offline dedispersion
   (`pirate_frb run offline_dedisperser`), but not inside `pirate`. There are two:

    - The toy grouper (`ToyGrouper`, type `toy`): one event per beam per chunk, at its best
      cell. It is the example below.
    - Matteo Trudu's two-stage grouper (`TwoStageGrouper`, type `two_stage`, e.g.
      [`configs/grouper/two_stage.yml`](../configs/grouper/two_stage.yml)): bowtie peak
      finding, then clustering of the peaks of all trees into events. It reports each chunk's
      events one chunk late. Its code is in `pirate_frb/two_stage_grouper/`: lightly edited
      copies of his modules (originals in `pirate_frb/python_grouper/`), and an adapter.

We run one grouper per GPU, i.e. two groupers per search node.
A grouper process exchanges data arrays with `pirate` via a shared
GPU memory ring buffer. This avoids the overhead of copying data
between GPU and CPU. It exchanges **metadata** with `pirate`
via `grpc` over the loopback network (`127.0.0.1`).
For performance reasons, the grouper should leave arrays on the GPU
if possible, and process them with `cupy`.

 - `PythonGrouper`: the base class of a python grouper. Its docstring is the reference
   for the hook.
 - `ToyGrouper`: the toy grouper.
 - `TwoStageGrouper`: Matteo Trudu's two-stage grouper.
 - `GrouperConfig`: a grouper's type and params (the `grouper:` block), and
   `make_grouper()`, which builds any grouper from its block.
 - `GpuGrouperBase`: the interface that every grouper implements (`process_batch()`,
   `flush()`, `get_events()`).
 - `FrbGrouperServer`: for managing communication with pirate, in a grouper process.
 - `FrbSifterClient`: for managing communication with the sifter.
 - `FrbEventList`: a list of events in physical units, sent to the sifter.
 - `FrbSnrMap`: one time chunk's SNR map, for one batch of beams.
 - Protocol for pirate-grouper communication: [`grpc/frb_grouper.proto`](../grpc/frb_grouper.proto).
 - Protocol for grouper-sifter communication: [`grpc/frb_sifter.proto`](../grpc/frb_sifter.proto).

## Example code

From `pirate_frb/ToyGrouper.py` (slightly streamlined; the optional `delay` and
`histogram` features are deliberately omitted here):
```py
class ToyGrouper(PythonGrouper):
    # The toy grouper does minimal thresholding (no real peak-finding or classification):
    # for each time chunk it emits one event per beam, at the beam's best candidate over
    # all trees, DMs and times, so a chunk produces between 0 and nbeams events. A cell is
    # a candidate if its S/N is finite and >= snr_threshold: the bowtie grouper's rule.

    def __init__(self, plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None,
                 grouper_config=None):
        # grouper_config=None means the plan's (plan.config.grouper). PythonGrouper's
        # constructor checks it with validate_config() (below). The toy decides each chunk as it
        # arrives, so flush_nchunks stays 0 (a grouper that holds events back sets it here).
        super().__init__(plan, cuda_device_id, initial_chunk, xmd, sifter_client, grouper_config)
        self.snr_threshold = float(self.grouper_config.snr_threshold)

    @classmethod
    def validate_config(cls, grouper_config, plan=None):
        # Checks a block of type 'toy' (its only param is snr_threshold), raising ValueError if
        # anything is wrong. Called by PythonGrouper's constructor, and by GrouperConfig.validate().
        gc = grouper_config
        if gc.type != 'toy':
            raise ValueError(f"ToyGrouper: expected a grouper config of type 'toy', got {gc.type!r}")
        if gc.params:
            raise ValueError(f"ToyGrouper: unexpected key(s) {', '.join(gc.params)}")
        if not (np.isfinite(gc.snr_threshold) and (gc.snr_threshold > 0)):
            raise ValueError(f'ToyGrouper: snr_threshold must be finite and > 0, got {gc.snr_threshold}')

    def _process_batch(self, batch):
        # Called once per batch: one time chunk, for 'beams_per_batch' beams. For each
        # dedispersion tree, batch.coarse_snr[itree] and batch.argmax_token[itree] are cupy
        # arrays of shape (beams_per_batch, ndm_out, nt_out), valid only during this call.
        # GPU work runs on the current cupy stream (the caller's).

        bpb = self.beams_per_batch
        tau = cp.float32(self.snr_threshold)
        ib = cp.arange(bpb)

        # Per-beam accumulators, over trees: the best candidate's S/N (-inf if none yet), tree,
        # DM row, time column and argmax token; and coarse_snr_max (each beam's largest S/N,
        # which the sifter receives). All GPU-resident.
        best_snr = cp.full(bpb, -cp.inf, dtype=cp.float32)
        best_tree = cp.zeros(bpb, dtype=cp.int64)
        best_idm = cp.zeros(bpb, dtype=cp.int64)
        best_itime = cp.zeros(bpb, dtype=cp.int64)
        best_token = cp.zeros(bpb, dtype=cp.uint32)
        coarse_snr_max = cp.zeros(bpb, dtype=cp.float32)

        # Loop over dedispersion trees. Done entirely on GPU; no gpu<->host copies in sight!
        for itree, (snr, token) in enumerate(zip(batch.coarse_snr, batch.argmax_token)):
            nt = snr.shape[2]
            s = snr.reshape(bpb, -1).astype(cp.float32)
            t = token.reshape(bpb, -1)
            finite = cp.isfinite(s)

            coarse_snr_max = cp.maximum(coarse_snr_max, cp.where(finite & (s > 0), s, 0).max(axis=1))

            # Each beam's best candidate in this tree (argmax: the first cell, if tied), and
            # whether it beats the earlier trees' (strictly, so the lowest tree wins ties).
            # A beam with no candidate gets -inf, which never wins.
            x = cp.where(finite & (s >= tau), s, -cp.inf)
            i = x.argmax(axis=1)
            v = x[ib, i]
            upd = v > best_snr

            best_snr = cp.where(upd, v, best_snr)
            best_tree = cp.where(upd, itree, best_tree)
            best_idm = cp.where(upd, i // nt, best_idm)
            best_itime = cp.where(upd, i % nt, best_itime)
            best_token = cp.where(upd, t[ib, i], best_token)

        # Now we have one event per beam that has a candidate (0 <= nevents <= bpb). Events are
        # identified by (snr, itree, ibeam, idm, itime, argmax token) on the GPU. We copy this
        # data from the GPU to the CPU, and convert to "physical" quantities (DM,
        # fpga_timestamp, width, frequency subband) by decoding the argmax tokens. The math is
        # explained in notes/tex_sections/dedispersion_theory.tex, and is implemented in a helper method
        # self.create_events(), which returns an FrbEventList.
        b = cp.nonzero(best_snr > -cp.inf)[0]
        events = self.create_events(batch.ichunk_zero_based, best_tree[b], batch.ibeam + b,
                                    best_idm[b], best_itime[b], best_snr[b], best_token[b])

        # Return the batch's events, and each beam's coarse_snr_max (or None). PythonGrouper
        # sets the list's coverage (this chunk, these beams), and hands it to the sifter
        # client.
        return events, coarse_snr_max
```

To run it:

 - In a grouper process, fed by a search started with `-x` (see [`notes/quick_start.md`](quick_start.md)):
   ```
   pirate_frb run grouper -c configs/grouper/toy.yml -s 127.0.0.1:7500 127.0.0.1:7000
   pirate_frb run server -x configs/frb_server/toy.yml configs/dedispersion/toy.yml
   ```
   Without `-c`, `run grouper` runs the search's grouper (the `grouper:` block of the
   dedispersion config that `run server -x` was started with), whatever its type. It prints one
   line per chunk (see "Chunk lines" below).

 - Offline, on an acquisition directory: `pirate_frb run offline_dedisperser ACQDIR CONFIG`
   dedisperses each beam and runs CONFIG's grouper on it (`-c configs/grouper/toy.yml` runs
   another one).

 - Offline, on SNR maps saved by `pirate_frb run offline_dedisperser --snrmap-dir` or by a
   CHIME run: `pirate_frb run offline_grouper -c configs/grouper/toy.yml PATH`. Without `-c`,
   it runs the grouper that the files' config names.

   Both offline commands print the grouper's chunk lines, one per beam and chunk, and with
   `-e FILE.asdf` save the events in a file, which `pirate_frb show events` prints and
   `FrbEventList.from_asdf()` reads. (The file is a flat list: it doesn't say which chunk
   reported each event.)

 - From python, on your own arrays: construct the grouper, call `process_batch()` once per
   batch (an `FrbSnrMap`, e.g. from `FrbSnrMap.from_arrays()`), and read each call's event
   list with `get_events()` (see the `GpuGrouperBase` docstring).

**Chunk lines.** With `print_chunks` set (`grouper.print_chunks = True`, before the first
`process_batch()`), any grouper prints one line per chunk, after the chunk's last batch:
```
beam 100  chunk 46  coarse_snr_max  31.20  events 1  best: snr 31.20  dm 1310.4  width 3.99 ms  band 400.0-800.0 MHz
```
That is: the chunk (absolute), the largest `coarse_snr_max` over the beams, the event count,
and the strongest event (with its beam id, for a grouper with several beams, whose lines start
with `beamset <b>`). The events of chunk C's line can come from earlier chunks (e.g. the
bowtie's are a few columns late). `run grouper` and the offline commands turn it on. With
`print_events` also set (`-v` in the offline commands), each chunk's line is followed by one line
per event. The exact format is in "Chunk lines" in `include/pirate/GpuGrouperBase.hpp`.

`pirate_frb run grouper`, `pirate_frb run offline_grouper` and `pirate_frb run offline_dedisperser`
run any registered grouper type, selected by its config. To add a python grouper:

 - Write a `PythonGrouper` subclass whose constructor takes the arguments that every grouper
   takes, `(plan, cuda_device_id, initial_chunk=0, xmd=None, sifter_client=None,
   grouper_config=None)` (plus keyword-only runtime options, if any), and with a classmethod
   `validate_config(grouper_config, plan=None)` that checks a block of its type, as the toy
   does above.

 - Add its type to `GROUPER_CLASSES` in `pirate_frb/make_grouper.py`. Then a `grouper:` block
   of that type selects it, in a dedispersion config (for `run server -x` and `run grouper`)
   or in a grouper-only file (`-c`), and `GrouperConfig.validate()` checks its blocks.

 - Or, for a class that lives outside pirate_frb (e.g. in a script), register it at runtime
   with `register_grouper_class(type, cls)`. Then `make_grouper()` and
   `GrouperConfig.validate()` know its type in that process, but the CLI commands, which run in
   their own processes, don't.

## The hook

The `PythonGrouper` docstring has the full contract. In short:

 - Return exactly one tuple `(events, coarse_snr_max)` per call. `events` is an
   `FrbEventList` without coverage (`FrbEventList()` for no events), and `coarse_snr_max`
   is None or a float array of length `beams_per_batch`.

 - `PythonGrouper` then sets the list's coverage (the call's absolute chunk, and the batch's
   beams), waits for the GPU work that the hook queued, and hands the list to the sifter
   client (or to `get_events()`). Only then does `process_batch()` return, and the batch's
   memory go back to `pirate`.

 - A grouper that reports an event only after it has seen later data (e.g. the next chunk)
   sets `self.flush_nchunks` in its constructor, so that `flush()` reports the rest at the end
   of an offline stream.
   A grouper process is never flushed: the protocol has no end-of-stream message.

 - An exception in the hook stops the grouper (and the grouper process).

## FrbSifterClient

 - `send_configuration()` is called once, and blocks until the sifter replies. It raises
   if the sifter is unreachable, or rejects the configuration. (`run grouper` calls it.)

 - `send_events(events)` hands off the events of one time chunk for a range of beams, and
   doesn't block. The chunk and beam range are the list's "coverage": the list is the
   complete list of events of that chunk for those beams, so an empty list means "no
   events". `PythonGrouper` calls it once per batch, with the batch's beams. The client
   merges a chunk's beam ranges, and when they cover all beams, a worker thread sends the
   chunk's message to the sifter. (Chunks must be handed off in increasing order, one at a
   time.)

 - The client copies the events it is given, so the caller may reuse its arrays at once.

 - If the sifter goes away, the worker's rpc fails after a deadline (5 seconds by default),
   and the next `send_events()` raises. If no data arrives, there is no next call, so
   `FrbServer.poll_from_python()` and `FrbGrouperServer.run()` also call `check()`, which raises
   the same error. (With `drop_on_failure=True`, the message is
   dropped and counted instead.)

## Running a grouper process

A grouper process is a few lines around `FrbGrouperServer` (see `run_grouper()` in
`pirate_frb/run_grouper.py`):
```py
with FrbSifterClient(sifter_addr) as sifter, \
     FrbGrouperServer(grouper_addr, restore_cuda_device=False) as fg:

    # The grouper is built from the metadata that pirate sent. Its config is pirate's
    # (the 'grouper:' block of its dedispersion config), or e.g.
    # GrouperConfig.from_yaml_file('configs/grouper/toy.yml').
    grouper = make_grouper(fg.dedispersion_config.grouper, fg.dedispersion_plan,
                           fg.cuda_device_id, fg.initial_chunk, fg.xengine_metadata, sifter)

    # Allocate its memory (BumpAllocator is in pirate_frb.core; capacity -1 is its "dummy" mode,
    # which allocates each array separately).
    grouper.allocate(BumpAllocator('af_gpu | af_zero', -1), BumpAllocator('af_rhost', -1))

    # Send the ConfigMessage to the sifter (this is only done once).
    sifter.send_configuration(fg.xengine_metadata, fg.nt_in,
                              pirate_yaml = fg.dedispersion_config_yaml_string,
                              dedispersion_plan_yaml = fg.dedispersion_plan_yaml_string,
                              grouper_yaml = grouper.grouper_config.to_yaml_string(),
                              search_ip_addr = fg.search_ip_addr)

    # Feeds every batch to the grouper, until pirate disconnects.
    n = fg.run(grouper)
```

When the `FrbGrouperServer` context manager is entered, a lot happens under the hood:

 - The grouper starts a grpc service, and blocks until `pirate` connects.
   Note that the grouper is the grpc server, and `pirate` is the client.

 - The grouper receives metadata (three yaml objects, see below) from `pirate`, and a cuda
   `device_id`. It *changes the current cupy device* to that GPU, and sets the CPU affinity
   of the python caller to the GPU's CPUs. So the grouper code must not touch the GPU
   before entering the context manager. (Whether the device change is undone on exit is
   controlled by the required `restore_cuda_device` constructor arg; False is recommended in
   a grouper process. See the `FrbGrouperServer` docstring.)

 - Based on received metadata (yaml files + a `cudaIpcMemHandle_t`), the grouper
   configures a GPU memory ring buffer which will be shared with `pirate`.

 - The grouper spawns background threads for sending/receiving short rpcs with
   `pirate`, which synchronize access to the shared ring buffer. (When pirate produces new
   data, it sends a message to the grouper, and vice versa when the grouper is finished
   consuming data.) For GIL reasons, these are C++ threads, not python threads.

`FrbGrouperServer.run(grouper)` then feeds the producer's batches to the grouper, one at a time,
and returns when `pirate` disconnects. Ctrl-C interrupts it.

**The first run on a node.** A python grouper that compiles CUDA kernels on first use (the
two-stage grouper does, through CuPy) is slow on its first chunk: about 26 s for the two-stage
grouper on the toy config (see the `TwoStageGrouper` docstring). Meanwhile the search can't
hand it more batches.
 - **With the default fake X-engine,** which waits for the search, that only delays the start.
 - **With a real-time sender** (a real X-engine, or `run fake_xengine -P`), the backlog exceeds
   the search's keep-up bound, and `run server` stops with an error.

CuPy keeps the compiled kernels on disk, but some of them depend on the dedispersion config and
the grouper's params. So before such a run, run the same grouper once on the same config. Either
run it offline, on a snrmap file written with that config (`pirate_frb run offline_grouper -c
GROUPER_YAML FILE`), or run it live once with the default fake X-engine. Later runs of that
config and grouper start in about 0.1 s.

The grouper receives three metadata objects from `pirate`:

 1. `xengine_metadata_yaml` -- the X-engine metadata
    ([example](../configs/xengine_metadata.yml)).

 2. `dedispersion_config_yaml` -- same format as on-disk dedispersion configs
    ([example](../configs/dedispersion/chord_sb2_et.yml)).

 3. `dedispersion_plan_yaml` -- more detailed dedispersion metadata, including array shapes
    ([example](../configs/example_dedispersion_plan.yml)).

Note: a `dedispersion_config` file is specified on the `pirate` command line
when `pirate` is started, and passed through to the grouper mostly unmodified
(item 2 above). However, the following members may be modified, if the real-time
values in the X-engine are different from the "static" values in the config file:
`zone_nfreq`, `zone_nfreq_coarse`, `zone_freq_edges`, `time_sample_ms`, `beams_per_gpu`.

## SNR maps in `_process_batch()`

The hook sees SNR maps in the following order:

 - Outer loop over time "chunks"

 - Inner loop over beam "batches": one `_process_batch()` call per batch, with an
   `FrbSnrMap`. (`batch.ichunk_zero_based`, `batch.ichunk_fpga_based` and `batch.ibeam`
   say which chunk and beams it holds.)

 - For each dedispersion tree, the coarse SNR array (and its argmax token array) has shape
   `(beams_per_batch, ndm_out, nt_out)`, i.e. a 2-d array in the dm-time plane, with a short
   beam spectator axis.

Here are some details that are not obvious from the example code:

 - Each batch must be fully processed by the grouper, before moving on to the
   next batch. This is because the SNR map's arrays are only valid during the
   `_process_batch()` call.

   If you must process multiple batches together (e.g. to look at the previous chunk), or
   save a previous batch, then you'll need to copy data. (Don't save a reference to the
   original array, it will be overwritten as soon as the call returns!)

   This is not a fundamental limitation -- it's just the easiest interface to implement.
   If it creates problems then let me know, and we can figure out an alternative.

 - Each tree searches a different DM range, and can have different levels of
   coarse-graining in the DM and time axes. These details are partially "hidden"
   by `PythonGrouper.create_events()`, which converts `(tree_index, dm_index, time_index)`
   tuples to DMs and arrival times.

   However, when implementing peak-finding logic in a new grouper, you should
   consider how it might be affected by having different coarse-graining in
   different trees.

   For trees with early triggers, there is an extra complication.
   There are two notions of arrival time: pulse arrival time at the trigger
   frequency, and pulse arrival time at the lower edge of the full band.
   We send the latter arrival time (lower edge of full band)
   to the sifter, even though this arrival time will often be in the future!
   (This detail is "hidden" in `PythonGrouper.create_events()`, whose argmax token
   decoding extrapolates each event's arrival time to the lowest full-band
   frequency. Event timestamps can also precede the chunk window: high-DM
   events reference input samples from earlier chunks, and finite peak-finder
   kernel widths can shift an event detected near the chunk start to slightly
   before it.)

   Another thing that happens in pirate (but not its predecessor bonsai):
   for some trees, only the upper half of the DM range is passed to the grouper,
   i.e.\ the lower edge of the dm-axis doesn't correspond to dm=0.
   (This happens for downsampled trees, since the lower half of the dm-range
   has been searched by a previous primary tree. You can test for this by either
   checking `primary_tree_index > 0` or `dm_min > 0` in the per-tree metadata.)
   This may affect details of your peak-finding logic.

   For a lot more info on these details, see the pirate tex notes,
   section "Dedispersion output arrays".

 - The dedisperser passes `argmax_token` arrays to the grouper, to indicate which
   fine-grained (dm, time, frequency subband, peak-finding width) is responsible
   for each element of the coarse SNR array (`coarse_snr`). Each `argmax_token`
   element is a uint32 "argmax token" in an encoding that's convenient for the GPU
   kernel.

   `PythonGrouper.create_events()` decodes these tokens (with
   `FrbEventList.from_dedisperser_output()`, which calls the `decode_argmax()` and
   `decode_argmax2()` methods of the grouper's `plan`), so the per-event
   `dms`, `fpga_timestamps`, `widths_ms`, and frequency subbands
   (`subband_freqs_{lo,hi}_MHz`) are the fine-grained "winning" trial parameters, not
   coarse-pixel centers. The grouper's job is to gather each
   selected peak's token on the GPU (during the `_process_batch()` call, while the arrays
   are valid -- see the example code above) and pass it to `create_events()` via the
   `argmax_token` argument.

   In a grouper process, the grouper's plan is the `DedispersionPlan` that `FrbGrouperServer`
   rebuilds at handshake time from the two yamls, via
   `DedispersionPlan::from_yaml_string()`. That function builds the plan from
   `dedispersion_config_yaml` and then cross-checks every field of
   `dedispersion_plan_yaml` against it, which catches the case where the two
   yamls describe different instruments.

   Nothing is adopted from `dedispersion_plan_yaml`: a plan is a pure function of
   its config, so the rebuilt plan is authoritative and the yaml is only checked
   against it.

   The rebuilt plan alone decodes the tokens, even in a grouper built from a
   different `pirate` revision. The one decode input that is not a property of the
   plan -- the `Dcore` of the peak-finding kernel that wrote a token, which sets the
   time granularity of its fine arrival time -- is recorded in each token.

The `FrbGrouperServer` and `PythonGrouper` classes aren't well-optimized at all.
On the toy config, a grouper process running the toy grouper keeps up with the search at
about 10 times real time (a few milliseconds per batch).
If this becomes a problem in the future, then here are some optimization ideas (just want to
write these down somewhere so I don't forget):

 - The biggest open risk is that cupy will not be fast enough for efficient peak-finding.
   If this turns out to be an issue, then a custom cuda kernel or two might help.
   It may also help to use a larger batch size, or to pipeline `FrbGrouperServer.run()`, which
   processes one batch at a time (see above).

 - Currently, the pirate-grouper intercommunication synchronizes cuda streams
   with host grpc threads on both sides. It would be more efficient to serialize and
   exchange cuda events, to directly "couple" pirate's cuda streams to cupy's streams).

 - (Done.) Grouper-sifter intercommunication doesn't block the grouper:
   `FrbSifterClient.send_events()` queues the chunk's message, and a C++ worker thread
   sends it. (`send_configuration()` is synchronous, but it is sent only once.)
