# ch_test helper scripts

Helpers for the `/ch-test` full test sweep (rebuild, ksgpu + pirate unit
tests, toy + production quickstart searches, offline dedispersion). The
command itself lives in the ch_top repo, at `.claude/skills/ch-test/SKILL.md`;
these scripts are the parts of it that are pure mechanics.

The intended user is an AGENT running `/ch-test`, not a human -- though
they are all runnable by hand, and `check-logs.py` / `check-truth.py` are
useful on their own whenever you have pipeline logs to look at.

## Why these exist

A sweep takes ~1.5 hours, of which most is waiting. The agent's time went
instead into two things that recur identically on every run:

- **Harness plumbing.** Background processes do not survive across an
  agent's tool calls, so the pipeline needs a supervisor; and bash starts
  async (`&`) jobs with SIGINT set to `SIG_IGN`, which CPython inherits, so
  `kill -INT` on a backgrounded pirate process is silently a no-op and the
  shutdown cascade never fires. Rediscovering that costs a wasted pipeline
  run. `launch-pipeline.sh` encodes both.
- **Deterministic analysis.** Correlating injected FRBs against
  dedisperser output, checking counter monotonicity, scanning for errors --
  all described in prose in the command file, all reimplemented from
  scratch each run.

What is deliberately NOT here: judgment. Whether a failure is a bug in the
code or in the test procedure, whether an SNR is plausible, when to stop and
ask -- that stays in `SKILL.md` and with the agent. These scripts print
numbers; the agent decides what they mean. Do not wrap them in a single
`run-everything.sh`: a sweep that nobody looks at is a rubber stamp.

## The scripts

| Script | What it does |
|--------|--------------|
| `run-unit-tests.py` | All of `pirate_frb test`, split into parallel processes over the GPUs, with a pass/fail line per process. Limits each process's numpy threads, without which the split is slower than one process. |
| `launch-pipeline.sh` | Launch a pipeline downstream-first, gating each start on the previous process's readiness marker; handles the SIGINT and background-survival problems above. |
| `check-cascade.sh` | SIGINT one process, verify the shutdown cascades to all of them, report exit AND cascade-message timings (the latter is what the cascade should be judged by) and confirm hugepages/GPU came back. |
| `check-stuck-sifter.sh` | Start a pipeline, freeze the sifter and kill the fake X-engine, and verify that every other process exits with an error, although no more data arrives. |
| `check-logs.py` | The "looks reasonable" checks: per-chunk progress, both sifter event streams, the grouper's baseline/spikes and chunk continuity (from the sifter log, so for any grouper mode), ring-buffer counter monotonicity, error localization. |
| `check-truth.py` | Every injected FRB on the streamed beam should produce a spike in the output of `run offline_dedisperser -G` (no grouper). Handles dispersion sweep windows and acquisition-warmup allowances. |
| `check-events.py` | The events of an offline grouper: every injected FRB has an event with its DM and arrival time, a replay with `run offline_grouper` gives exactly the same events, and (toy, default mode) so did the live search. |
| `preflight-prod.py` | Before a production run: mountpoints, ssd/nfs writability, hugepage budget, GPU idleness, rpc address resolution, proxy exemption, MTU. |
| `make-loopback-config.py` | Copy the production server config and rewrite `data_ip_addrs` to loopback with unique ports (keeps the test's traffic off the node's real data network), and with `--nfs-dir` send the acquired files to a local disk instead of cs00. |
| `inventory.sh` | The acquisition inventory table for the final report, with rows classified as this-sweep vs pre-existing. |

Every script prints `--help`, and returns nonzero on failure.

## Usage

Run everything from the `pirate/` directory (config paths are relative), and
keep all output in an untracked location -- the session scratch dir, `/tmp`,
or `plans/`.

Toy search:

```sh
S=/tmp/sweep                       # scratch; anything untracked
mkdir -p $S/logs && touch $S/sweep-start

cat > $S/toy.plan <<'EOF'
sifter     | waiting for grouper(s) to connect | 1 | 30 | pirate_frb run toy_sifter 127.0.0.1:7500
server     | server(s) started                 | 1 | 90 | pirate_frb run server configs/frb_server/toy.yml configs/dedispersion/toy.yml
xengine    | FakeXEngine(s) running            | 1 | 30 | pirate_frb run fake_xengine -f -g 30 -s 127.0.0.1:7500 127.0.0.1:6000
rpc_status | Running get_status                | 1 | 30 | pirate_frb rpc status 127.0.0.1:6000
EOF

misc/ch_test/launch-pipeline.sh $S/toy.plan $S/logs &      # blocks; run in background
# poll $S/logs/supervisor.log for "ALL READY" (or "STARTUP FAILED")

# ... stream, rand_write, cancel (see SKILL.md) ...

misc/ch_test/check-cascade.sh $S/logs sifter
misc/ch_test/check-logs.py --logdir $S/logs --cascade --acqdir toy_stream_...
pirate_frb run offline_dedisperser -G ~/pirate_toy/toy_stream_... configs/dedispersion/toy.yml > $S/dedisp.log
misc/ch_test/check-truth.py --xengine-log $S/logs/xengine.log --dedisp-log $S/dedisp.log \
                            --beam 10 --freq-lo 400 --freq-hi 800

# With a grouper, saving its events and the S/N maps; then replay the S/N maps.
pirate_frb run offline_dedisperser -e $S/dedisp.asdf --snrmap-dir $S/snrmaps ~/pirate_toy/toy_stream_... configs/dedispersion/toy.yml
pirate_frb run offline_grouper -e $S/replay.asdf $S/snrmaps
misc/ch_test/check-events.py --beam 10 --event-file $S/dedisp.asdf --snrmap-dir $S/snrmaps \
                             --replay-event-file $S/replay.asdf \
                             --xengine-log $S/logs/xengine.log --sifter-log $S/logs/sifter.log
```

The grouper runs inside the server. For a separate grouper process, add this line before
the server's, and `-x` to `run server`:

```
grouper    | waiting for FrbServer to connect  | 1 | 30 | pirate_frb run grouper -c configs/grouper/toy.yml -s 127.0.0.1:7500 127.0.0.1:7000
```

Production, additionally:

```sh
PROD=/scratch/ch_test_$(date +%F)      # acquired files go here, not to cs00
misc/ch_test/make-loopback-config.py --nfs-dir $PROD configs/frb_server/cf05_production.yml $S/cf05_loopback.yml
misc/ch_test/preflight-prod.py $S/cf05_loopback.yml   # STOP if this fails
# ... plan file uses $S/cf05_loopback.yml, a ~300 s server timeout, and this
#     node's own 10.222.3.x sifter and rpc addrs (the address preflight-prod.py
#     resolves them to) ...
# Offline: with a grouper, then the replay, as for the toy. No --sifter-log: the
# offline config (chord_sb2) is not the live one (chord_sb2_et).
misc/ch_test/check-events.py --beam 100 --event-file ... --snrmap-dir ... --replay-event-file ... --xengine-log ...
```

At the end:

```sh
misc/ch_test/inventory.sh --since $S/sweep-start ~/pirate_toy $PROD
```

The `--freq-lo` / `--freq-hi` arguments of `check-truth.py` are the first and last
entries of `zone_freq_edges` in the dedispersion config used for the OFFLINE pass
(`check-events.py` reads them from the snrmap files).

## Staleness: the contract these scripts must keep

`SKILL.md` deliberately tells the agent NOT to trust memorized command
lines, and to re-derive commands, ports and readiness markers from
`notes/quick_start.md` and the source, because they change. Scripts cut
against that: they hardcode log formats, and a format change makes them go
stale silently.

Two rules keep that honest, and both are load-bearing:

1. **Command lines stay outside the scripts.** `launch-pipeline.sh` takes a
   plan file supplying the commands and readiness markers. Nothing in this
   directory hardcodes a pirate command line, port, or config path.

2. **No vacuous passes.** Every parser fails loudly when it parses nothing.
   `check-truth.py` with zero injections parsed, or zero dedisperser chunks,
   is an ERROR with a message naming the likely cause -- never a cheerful
   `0/0 matched, PASS`. Same for `check-logs.py`: a log that exists but
   yields no parseable lines is a FAIL, not a skip. If you add a check, add
   its guard too.

   A parse failure is not the only way to pass vacuously. A check can also
   parse fine and still have too little DATA to say anything -- the grouper
   baseline in `check-logs.py` needs chunks where no beam detected anything,
   and a production run leaves almost none (2 of 2122, against thousands in
   a toy run). That reports `skip`, a third outcome meaning "this check
   could not run here", which is neither the `ok` the sample size does not
   justify nor a `warn` about a run that is behaving exactly as expected.
   Reach for `skip` only when the shortage is structural and you can say why
   -- an unexpectedly empty population is a `warn`.

**If you change a log or print format in pirate, update the parser here in
the same commit.** That is why these live in the pirate repo rather than
next to the command file: the formats and the code that parse them version
together. The formats currently parsed:

| Producer | Format |
|----------|--------|
| `FrbServer.cpp` | `FrbServer: beamset=B, ichunk=N, fpga=[a:b], ...` |
| `GpuGrouperBase.cpp` (`run grouper`) | `beamset B  chunk C  coarse_snr_max X  events N[  best: ...]` (X may be `none`) |
| `run_toy_sifter.py` | `toy_sifter [FROM_SIMULATOR ]beamset=B fpga=[a:b] coarse_snr_max=X` + indented event lines |
| `run_fake_xengine.py` | `injected FRB: beam_id=B, dm=D, fpga_timestamp=T, ..., snr=S`, and the startup `time_samples_per_chunk` / `seq_per_frb_time_sample` lines |
| `run_rpc_status.py` | `[addr] connections=N, rb=[...]` and `[addr] FILE received` |
| `run_server.py` | `grouper = TYPE (in-process)` in the startup lines |
| `__main__.py` (`pirate_frb test`) | the `test_flags = [...]` list in `test()`, and `Iteration N/M` lines |
| `FrbEventList.cpp` | event files (`.asdf`), read with `FrbEventList.from_asdf()` |
| `SnrMapFile.py` | snrmap files (`.asdf`), read with `SnrMapFile` |
| `run_offline_dedisperser.py` (with `-G`) | `beam B  chunk T  snr_max S` and the `nt_in=..., time_sample_ms=...` header |
