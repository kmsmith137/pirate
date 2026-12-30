# Quick start

## Run unit tests

```
# Run all unit tests 5 times (default is 100!)
# See 'pirate_frb test --help' for many more flags.
pirate_frb test -n 5
```

## Running a toy search

The "toy" search is a subscale example which starts quickly, runs over the loopback network on
a single node, and uses a small fraction of a single GPU.
To run the full sequence (fake X-engine) -> (FRB search, including the grouper) -> (sifter),
run the following commands in separate terminal windows.
```
# Window 1: start the sifter (waits for search to connect)
pirate_frb run toy_sifter 127.0.0.1:7500

# Window 2: start the search (waits for fake X-engine to connect)
pirate_frb run server configs/frb_server/toy.yml configs/dedispersion/toy.yml

# Window 3: start the fake X-engine.
# Data will start streaming through all 3 processes.
# The -f flag randomly simulates FRBs.
# The -g GAP_SEC flag puts a time gap between simulated FRBs.
# The -s SIFTER_ADDR flag sends an event to the sifter for each simulated FRB.
pirate_frb run fake_xengine -f -g 30 -s 127.0.0.1:7500 127.0.0.1:6000

# Optional: in window 4, send RPC "status" requests to the server.
# This will monitor connections, files written, and ring buffer state.
pirate_frb rpc status 127.0.0.1:6000

# Optional: in window 5, send RPC "start_stream" requests to the server.
# Here, we dump beam_id=10 for 1000 seconds. (The wallclock time will be smaller,
# since the toy server runs faster than real time.) Filenames will be printed in
# the 'rpc status' process (window 4) as they are written, and will look like:
#   ~/pirate_toy/toy_stream_{date}_{time}/frame_b{beam}_t{chunk}.asdf
pirate_frb rpc start_stream -b 10 -d 1000 -s toy_stream 127.0.0.1:6000

# Optional: in window 6, send RPC "show_streams" requests to the server.
# This will show the status of current streams, and the last 5 inactive streams.
# Note: there is also a command 'pirate_frb rpc cancel_stream'.
pirate_frb rpc show_streams 127.0.0.1:6000

# Optional: in window 7, send RPC "write_files" requests to the server, for randomly
# chosen beams/times. Filenames will be printed in the 'rpc status' process (window 4)
# as they are written, and will look like:
#   ~/pirate_toy/rand_write_{date}_{time}/frame_b{beam}_t{chunk}.asdf
pirate_frb rpc rand_write 127.0.0.1:6000
```
By default, the search runs its grouper in-process, and sends the grouper's events to the
sifter at `sifter_ip_addr` in the server config. The grouper is the one named by the
`grouper:` block of the dedispersion config (in [`configs/dedispersion/toy.yml`](../configs/dedispersion/toy.yml), the "bowtie"
grouper). Only a C++ grouper (the bowtie) can run in-process.
To run the grouper as a separate process (`pirate_frb run grouper`), start it before the server
and add `-x` to `run server`. A grouper process runs any grouper: by default the dedispersion
config's, or with `-c` the one in another yaml file (e.g. `configs/grouper/*.yml`). With `-G`
there is no grouper. For example, the two commands below replace window 2 above, with the toy
grouper (without `-c`, the grouper process runs the bowtie):
```
pirate_frb run grouper -c configs/grouper/toy.yml -s 127.0.0.1:7500 127.0.0.1:7000
pirate_frb run server -x configs/frb_server/toy.yml configs/dedispersion/toy.yml
```

In this example, we simulated FRBs and sent two event streams to the sifter.
One event stream is sent by the search code (via its grouper) and represents the outcome of the search.
The other event stream is sent by the fake x-engine and represents the "truth": the list of simulated
FRBs with parameters (DMs, arrival times, etc.)
These event streams are distinguished by the `from_simulator` flag
(see [frb_sifter.proto](../grpc/frb_sifter.proto) or the sifter terminal output).

Note that you don't need to run this entire sequence every time!
The programs above have command-line args to "short-circuit" the downstream programs.
(For example, `pirate_frb run server --no-grouper` or `pirate_frb run grouper --no-sifter`.)

To end a run, Ctrl-C the last process (in this case, the toy sifter).
Errors will cascade backwards, and all processes will stop (with error messages).
If you Ctrl-C the server instead, it stops cleanly. Its sifter client usually prints one
"abandoning chunk N" warning, which is expected: the stop usually lands in the middle of a chunk.

## Running a production search (cf00/cf05)

The "production" search uses an entire node (cf05), with full CHORD parameters,
and many beams. We use a different node (cf00) as the fake X-engine, and send data
over the real network (not the loopback network). In this example, we run the
sifter on cf05, but it could be run on cf00 (or a third node), by changing
`sifter_ip_addr` in the server config. Note that there are two servers (one per
GPU), each of which runs its own grouper, and independently connects to the sifter.
```
# Window 1 (cf05): start the sifter (waits for search to connect)
pirate_frb run toy_sifter 10.222.3.5:7500

# Window 2 (cf05): start the search (waits for fake X-engine to connect)
pirate_frb run server configs/frb_server/cf05_production.yml configs/dedispersion/chord_sb2_et.yml

# NOTE: you'll need to wait ~60 seconds before starting the fake x-engine,
# while the production-scale server initializes. When it's ready, you'll see:
# "All 2 server(s) started. Press Ctrl-C to stop.".

# Window 3 (MUST BE ON CF00): start the fake X-engine.
# Data will start streaming through all 3 processes.
# The -f flag randomly simulates FRBs.
# The -s SIFTER_ADDR flag sends an event to the sifter for each simulated FRB.
pirate_frb run fake_xengine -f -s 10.222.3.5:7500 10.222.3.5:6000 10.222.3.5:6001

# Optional: window 4 (either cf00 or cf05): send RPC "status" requests to the server.
# This will monitor connections, files written, and ring buffer state.
pirate_frb rpc status 10.222.3.5:6000 10.222.3.5:6001

# Optional: in window 5, send RPC "start_stream" requests to the server.
# Here, we dump beam_id=100 for 1000 seconds. Filenames will be printed in
# the 'rpc status' process (window 4) as they are written, and will look like:
#   /mnt/cs00/data/{user}/prod_stream_{date}_{time}/frame_b{beam}_t{chunk}.asdf
pirate_frb rpc start_stream -b 100 -d 1000 -s prod_stream 10.222.3.5:6000 10.222.3.5:6001

# Optional: in window 6, send RPC "show_streams" requests to the server.
# This will show the status of current streams, and the last 5 inactive streams.
# Note: there is also a command 'pirate_frb rpc cancel_stream'.
pirate_frb rpc show_streams 10.222.3.5:6000 10.222.3.5:6001

# Optional: in window 7, send RPC "write_files" requests to the server, for randomly
# chosen beams/times. Filenames will be printed in the 'rpc status' process (window 4)
# as they are written, and will look like:
#   /mnt/cs00/data/{user}/rand_write_{date}_{time}/frame_b{beam}_t{chunk}.asdf
pirate_frb rpc rand_write 10.222.3.5:6000 10.222.3.5:6001
```
See above for more info on the simulated FRB event streams, on running the grouper as a
separate process (`-x`), or on "short-circuiting" the sequence of programs.

## Running an offline dedisperser

I started hacking together an offline dedisperser.
Here are some example runs, based on `start_stream` acquisitions from the sections above
(which included simulated FRBs):
```
# Toy acquisition (note: your acqdir will be different)
pirate_frb run offline_dedisperser \
   ~/pirate_toy/toy_stream_26_07_07_123508 \
   configs/dedispersion/toy.yml

# "Production" acquisition (note: your acqdir will be different)
pirate_frb run offline_dedisperser \
    /mnt/cs00/data/kmsmith/prod_stream_26_07_07_155938 \
    configs/dedispersion/chord_sb2.yml
```
The offline dedisperser runs the config's grouper (the bowtie, in these configs) on each
beam, and prints the grouper's chunk lines, one per beam and time-chunk (see "Chunk lines" in
[`notes/grouper_interface.md`](grouper_interface.md)). Add `-v` for one line per event, `-e events.asdf` to save the
events in a file (which `pirate_frb show events` prints), and `-c` [`configs/grouper/toy.yml`](../configs/grouper/toy.yml) to run
another grouper. With `-G` (no grouper), it just prints the max snr in each time-chunk of
data, and each injected pulse shows up in multiple time-chunks.
Additionally, there may be boundary effects near the beginning of the acquisition.

The offline dedisperser should be a useful starting point for further development, and a
way of establishing interfaces (`class Acquisition`, `class OfflineDedisperser`).
Eventually, we'd like the entire real-time pipeline to be runnable in
an offline mode (for visualization, debugging, or developing RFI-flagging
logic).
