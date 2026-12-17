# Writing a grouper

The next step after the FRB search (`pirate`) is the "grouper".
The grouper is a python program which receives "SNR maps" from `pirate`.
(For each time chunk, the SNR map consists of a pair of 2-d arrays in the
dm/time plane, for each dedispersion "tree" and for each beam: a coarse SNR
array `coarse_snr`, and an argmax token array `argmax_token`. See below.)

The purpose of the grouper is to identify peaks in the dm/time plane,
run a classifier on each peak, and send a top-k list of peaks ("events")
to the "sifter". The sifter is a process that runs on a central node,
that receives events from groupers on all search nodes.

We run one grouper per GPU, i.e. two groupers per search node.
The grouper exchanges data arrays with `pirate` via a shared
GPU memory ring buffer. This avoids the overhead of copying data
between GPU and CPU. The grouper exchanges **metadata** with `pirate`
via `grpc` over the loopback network (`127.0.0.1`).
For performance reasons, the grouper should leave arrays on the GPU
if possible, and process them with `cupy`.

 - `FrbGrouper`: for managing communication with pirate.
 - `FrbSifterClient`: for managing communication with the sifter.
 - `FrbEventList`: a list of events in physical units, sent to the sifter.
 - `FrbSnrMap`: one time chunk's SNR map, for one batch of beams.
 - Protocol for pirate-grouper communication: [`grpc/frb_grouper.proto`](../grpc/frb_grouper.proto).
 - Protocol for grouper-sifter communication: [`grpc/frb_sifter.proto`](../grpc/frb_sifter.proto).

## Example code

From `pirate_frb/run_toy_grouper.py` (slightly streamlined; optional features
such as `--histogram` are deliberately omitted here):
```py
# The toy grouper does minimal thresholding (no real peak-finding or classification):
# for each time chunk it emits one event per beam whose peak SNR (over the tree/dm/time
# it searched) exceeds snr_threshold, so a chunk produces between 0 and nbeams events.

# The FrbGrouper context manager blocks until 'pirate' connects and sends metadata.
# WARNING: don't touch the gpu (e.g. by allocating memory with cupy) until you enter
# the context manager. See 'FrbGrouper context manager' below.

# Create and enter context managers for the sifter client and grouper.
sifter_cm = FrbSifterClient(sifter_addr)
grouper_cm = FrbGrouper(grouper_addr, restore_cuda_device=False)

with sifter_cm as sifter, grouper_cm as grouper:
    # Send the ConfigMessage to the sifter (this is only done once).
    sifter.send_configuration(
        grouper.xengine_metadata,
        grouper.nt_in,
        pirate_yaml = grouper.dedispersion_config_yaml_string,
        dedispersion_plan_yaml = grouper.dedispersion_plan_yaml_string,
        grouper_yaml = {'toy_grouper': True},  # placeholder for future expansion
        search_ip_addr = grouper.search_ip_addr)

    beam_set_id = grouper.xengine_metadata.beamset
    nbeams_tot = grouper.total_beams
    nbatches = grouper.nbatches
    beams_per_batch = nbeams_tot // nbatches
    fpga_per_chunk = grouper.nt_in * grouper.xengine_metadata.seq_per_frb_time_sample
    snr_threshold = 10                          # emit one event per beam above this SNR

    # The grouper receives SNR maps as an outer loop over time chunks, followed by an
    # inner loop over beam batches. For each dedispersion tree, an SNR map holds a coarse
    # SNR array and an argmax token array, both of shape (beams_per_batch, ndm_out, nt_out).

    for ichunk in itertools.count():  # outer loop over time chunks
        # Per-beam accumulators over (tree, dm, time): the peak SNR, its argmax, and the
        # winning argmax token. All GPU-resident, updated entirely on the GPU below.
        per_beam_max   = cp.full((nbeams_tot,), -cp.inf, dtype=cp.float32)  # peak snr
        per_beam_tree  = cp.full((nbeams_tot,), -1, dtype=cp.int64)         # argmax(tree index)
        per_beam_idm   = cp.full((nbeams_tot,), -1, dtype=cp.int64)         # argmax(dm index)
        per_beam_itime = cp.full((nbeams_tot,), -1, dtype=cp.int64)         # argmax(time index)
        per_beam_argmax_token = cp.zeros((nbeams_tot,), dtype=cp.uint32)    # argmax token at the argmax

        for ibatch in range(nbatches):          # inner loop over beam batches
            beam0 = ibatch * beams_per_batch    # global index of this batch's first beam

            # Inside the inner context manager, you can use the 'snrmap' object
            # (of type FrbSnrMap) to get the (coarse_snr, argmax_token) arrays.
            #
            # WARNING: these arrays are only valid inside the context manager!
            # (They are "raw" pointers to GPU memory, which will be reused
            # when the context manager exits, even if you keep references.)

            with grouper.get_output(ichunk, ibatch) as snrmap:
                # Loop over dedispersion trees.
                # 'tree_coarse_snr' has shape (beams_per_batch, ndm_out, nt_out).
                for itree, tree_coarse_snr in enumerate(snrmap.coarse_snr):
                    # Per-beam max SNR + its (dm, time) argmax for this batch's beams.
                    # Done entirely on GPU; no gpu<->host copies in sight!
                    bpb, ndm, nt = tree_coarse_snr.shape
                    flat = tree_coarse_snr.reshape(bpb, ndm * nt)
                    beam_max = flat.max(axis=1)
                    beam_arg = flat.argmax(axis=1)
                    beam_idm, beam_itime = beam_arg // nt, beam_arg % nt

                    # Winning argmax token, gathered at the same argmax position.
                    # (Must happen here, inside the context manager, while argmax_token
                    # is valid -- create_events() decodes the tokens later.)
                    flat_argmax_token = snrmap.argmax_token[itree].reshape(bpb, ndm * nt)
                    beam_argmax_token = flat_argmax_token[cp.arange(bpb), beam_arg]

                    sl = slice(beam0, beam0 + bpb)
                    upd = beam_max > per_beam_max[sl]
                    per_beam_max[sl]   = cp.where(upd, beam_max,   per_beam_max[sl])
                    per_beam_tree[sl]  = cp.where(upd, itree,      per_beam_tree[sl])
                    per_beam_idm[sl]   = cp.where(upd, beam_idm,   per_beam_idm[sl])
                    per_beam_itime[sl] = cp.where(upd, beam_itime, per_beam_itime[sl])
                    per_beam_argmax_token[sl] = cp.where(upd, beam_argmax_token, per_beam_argmax_token[sl])

        # Now we have one event per beam whose peak SNR exceeds threshold (0 <= nevents <= nbeams).
        # Events are identified by (snr, itree, ibeam, idm, itime, argmax token) on the GPU. We copy
        # this data from the GPU to the CPU, and convert to "physical" quantities (DM, fpga_timestamp,
        # width, frequency subband) by decoding the argmax tokens. The math is explained in
        # notes/dedispersion.tex, and is implemented in a helper method
        # grouper.create_events(), which returns an FrbEventList.

        ibeam = cp.nonzero(per_beam_max > snr_threshold)[0]   # global indices of above-threshold beams
        events = grouper.create_events(ichunk, per_beam_tree[ibeam], ibeam,
                                       per_beam_idm[ibeam], per_beam_itime[ibeam],
                                       per_beam_max[ibeam], per_beam_argmax_token[ibeam])

        # The chunk's FPGA window. (ichunk is zero-based, and initial_chunk is the absolute
        # index of the producer's first chunk.)
        fpga_start = (ichunk + grouper.initial_chunk) * fpga_per_chunk
        coarse_snr_max = float(per_beam_max.max())

        atomic_print(f'toy_grouper: beamset={beam_set_id}, ichunk={ichunk}, '
                     f'fpga=[{fpga_start}:{fpga_start + fpga_per_chunk}], '
                     f'coarse_snr_max={coarse_snr_max:.4g}, nevents={len(events)}')

        # Hand off the chunk's events for all beams at once (even if nevents==0), with
        # the absolute chunk index. The client sends the FrbEventsMessage from a worker
        # thread, so this call doesn't block.
        beam_coarse_snr_max = cp.asnumpy(per_beam_max).astype(np.float64)
        events.set_coverage(ichunk + grouper.initial_chunk, 0, nbeams_tot, beam_coarse_snr_max)
        sifter.send_events(events)
```

## FrbSifterClient

 - `send_configuration()` is called once, and blocks until the sifter replies. It raises
   if the sifter is unreachable, or rejects the configuration.

 - `send_events(events)` hands off the events of one time chunk for a range of beams, and
   doesn't block. The chunk and beam range are the list's "coverage", which the caller sets
   first with `events.set_coverage(ichunk, ibeam_start, ibeam_end, coarse_snr_max)`: the
   list is then the complete list of events of chunk `ichunk` for the beam indices
   `[ibeam_start, ibeam_end)`, so an empty list means "no events". Here `ichunk` is the
   absolute chunk index (`ichunk + grouper.initial_chunk` in the example above), and
   `coarse_snr_max` is None, or a float64 numpy array with one value per beam of the range
   (the beam's largest coarse SNR in the chunk).
   The example hands off all beams at once, but a grouper that finds events batch by batch
   can hand off each batch's events when the batch is done. The client merges a chunk's beam
   ranges, and when they cover all beams, a worker thread sends the chunk's message to the
   sifter. (Chunks must be handed off in increasing order, one at a time.)

 - The client copies the events it is given, so the caller may reuse its arrays at once.

 - If the sifter goes away, the worker's rpc fails after a deadline (1 second by default),
   and the next `send_events()` raises. (With `drop_on_failure=True`, the message is
   dropped and counted instead.)
  
## FrbGrouper context manager

When the `FrbGrouper` context manager is entered, a lot happens under the hood:

 - The grouper starts a grpc service, and blocks until `pirate` connects.
   Note that the grouper is the grpc server, and `pirate` is the client.
   
 - The grouper receives metadata (three yaml objects, see below) from `pirate`.

 - The grouper learns which GPU it is running on (by receiving a cuda `device_id`),
   and *changes the current cupy device* to the appropriate GPU. Within the
   `FrbGrouper` context manager, cupy functions will use the correct GPU.

   Whether this device change is un-done on exit is controlled by the (required)
   `restore_cuda_device` constructor arg. True switches back to the caller's device
   on exit -- "cleaner", but a hidden footgun: the switch-back can allocate GPU
   memory on the caller's device, leading to confusing out-of-memory errors on
   shutdown paths. In contexts such as a dedicated grouper process, where the intent
   is to use one gpu throughout, False is recommended (as in the example above).

   *Important consequence:* the grouper code must not touch the GPU outside
   (either before or after) the `FrbGrouper` context manager. Otherwise, you
   may use the wrong GPU (which will lead to either a crash, or a slowdown if
   data is copied between GPUs).

   (Similarly, the `FrbGrouper` context manager sets the CPU affinity of the
   python caller, to whichever CPU is appropriate.)

 - Based on received metadata (yaml files + a `cudaIpcMemHandle_t`), the grouper
   configures a GPU memory ring buffer which will be shared with `pirate`.

 - The grouper spawns background threads for sending/receiving short rpcs with
   `pirate`. These short rpcs are used to synchronize access to the shared ring
   buffer in GPU memory. (When pirate produces new data, it sends a message
   to the grouper, and vice versa when the grouper is finished consuming data.)
   For GIL reasons, these are C++ threads, not python threads.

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
`zone_nfreq`, `zone_freq_edges`, `time_sample_ms`, `beams_per_gpu`.

## SNR maps and the get_output() context manager

SNR maps are processed in the following loop structure
(see example code above):

 - Outer loop over time "chunks"
 
 - Middle loop over beam "batches". Call `FrbGrouper.get_output()` once per
   iteration of the middle loop, to get an `FrbSnrMap`
   object.
   
 - Inner loop over dedispersion trees. For each tree, the coarse SNR array (and its
   argmax token array) has shape `(beams_per_batch, ndm_out, nt_out)`, i.e. a 2-d array
   in the dm-time plane, with a short beam spectator axis.

Here are some details that are not obvious from the example code:

 - Each batch must be fully processed by the grouper, before moving on to the
   next batch. This is because the SNR map's arrays are only valid inside the
   `get_output()` context manager.

   If you must process multiple batches in parallel, or save a previous batch,
   then you'll need to copy data. (Don't save a reference to the original array,
   it will be overwritten as soon as you exit the context manager!)

   This is not a fundamental limitation -- it's just the easiest interface to implement.
   If it creates problems then let me know, and we can figure out an alternative.
 
 - Each tree searches a different DM range, and can have different levels of
   coarse-graining in the DM and time axes. These details are partially "hidden"
   by `FrbGrouper.create_events()`, which converts `(tree_index, dm_index, time_index)`
   tuples to DMs and arrival times.

   However, when implementing peak-finding logic in a new grouper, you should
   consider how it might be affected by having different coarse-graining in
   different trees.

   For trees with early triggers, there is an extra complication.
   There are two notions of arrival time: pulse arrival time at the trigger
   frequency, and pulse arrival time at the lower edge of the full band.
   We send the latter arrival time (lower edge of full band)
   to the sifter, even though this arrival time will often be in the future!
   (This detail is "hidden" in `FrbGrouper.create_events()`, whose argmax token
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

   For a lot more info on these details, see the dedispersion tex notes.

 - The dedisperser passes `argmax_token` arrays to the grouper, to indicate which
   fine-grained (dm, time, frequency subband, peak-finding width) is responsible
   for each element of the coarse SNR array (`coarse_snr`). Each `argmax_token`
   element is a uint32 "argmax token" in an encoding that's convenient for the GPU
   kernel.

   `FrbGrouper.create_events()` decodes these tokens (with
   `FrbEventList.from_dedisperser_output()`, which calls the `decode_argmax()` and
   `decode_argmax2()` methods of the grouper's `dedispersion_plan`), so the per-event
   `dms`, `fpga_timestamps`, `widths_ms`, and frequency subbands
   (`subband_freqs_{lo,hi}_MHz`) are the fine-grained "winning" trial parameters, not
   coarse-pixel centers. The grouper's job is to gather each
   selected peak's token on the GPU (inside the `get_output()` context
   manager, while the arrays are valid -- see the example code above) and pass
   it to `create_events()` via the `argmax_token` argument.

   Decoding goes through a `DedispersionPlan` that the grouper rebuilds at
   handshake time from the two yamls, via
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

The `FrbGrouper` and `FrbSifterClient` classes aren't well-optimized at all.
However, I find empirically that the "toy" grouper does not slow down a CHORD-scale search.
If this changes in the future, then here are some optimization ideas (just want to write
these down somewhere so I don't forget):

 - The biggest open risk is that cupy will not be fast enough for efficient peak-finding.
   If this turns out to be an issue, then a custom cuda kernel or two might help.
   It may also help to use a larger batch size, or to switch to an interface which
   allows processing multiple batches in parallel (see above).
 
 - Currently, the pirate-grouper intercommunication synchronizes cuda streams
   with host grpc threads on both sides. It would be more efficient to serialize and
   exchange cuda events, to directly "couple" pirate's cuda streams to cupy's streams).

 - (Done.) Grouper-sifter intercommunication doesn't block the grouper:
   `FrbSifterClient.send_events()` queues the chunk's message, and a C++ worker thread
   sends it. (`send_configuration()` is synchronous, but it is sent only once.)
