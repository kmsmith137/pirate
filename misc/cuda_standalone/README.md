# Standalone CUDA tests

Small programs which check how CUDA behaves on a given machine, for behavior
that pirate relies on (or might). Each one is a single `.cu` file which needs
only the CUDA toolkit, not pirate or its dependencies, so you can copy one file
to a new machine and run it.

If the machine's driver is older than the toolkit you compiled with, the program
may fail to start; compile on the machine itself. `CUDA_VISIBLE_DEVICES` picks
the GPU.

## pinned_host_memory.cu

```
nvcc -O2 -std=c++17 -o pinned_host_memory pinned_host_memory.cu
./pinned_host_memory [SIZE_IN_GiB]     # default 1
```

Checks two things:

- CUDA pinned memory (`cudaHostAlloc()`, and `mmap()` + `cudaHostRegister()`) is
  not limited by the memlock ulimit.
- A kernel can write to pinned host memory through the host pointer
  (GpuBowtieGrouper does this).

The program lowers its own memlock limit to 64 KiB; no `ulimit` command is needed.

Interpreting the output:

- The last line is `PASSED` or `FAILED` (the exit status is 0 or 1).
- The control, a plain `mlock()`, is **expected to fail**. If instead you see a
  `WARNING` that it succeeded, the limit is not being enforced (e.g. you are
  root), and the run says nothing about memlock.
- A `FAIL` at `cudaHostAlloc` or `cudaHostRegister` means pinned memory is
  limited on this machine.
- A `FAIL` about the device pointer, or during the kernel write, means kernels
  cannot write host memory directly, and pirate's bowtie grouper won't work.
- The GB/s figures are for contiguous 4-byte stores. They are a rough guide only.

Pinned memory limits may only show up for large registrations, so also run with a
size close to what pirate will pin on that machine.

## copy_stream_priority.cu

```
nvcc -O2 -std=c++17 -o copy_stream_priority copy_stream_priority.cu
./copy_stream_priority
```

Checks whether a small `cudaMemcpyAsync()` on a high-priority stream can jump
ahead of large copies which are already queued on normal-priority streams. Takes
a few seconds. Best run on an idle GPU.

Each output line queues 128 copies of 16 MiB (2 GiB), then times one small copy.
`done first` is the number of large copies which had finished when the small copy
did.

**The main question: does priority matter?** For each direction and size, compare
each `small on HIGH priority` line with the `small on normal priority` line above
it.

- Similar `done first` and time in both: priority does nothing for copies.
- HIGH priority finishes much earlier (fewer `done first`): priority works on
  this machine.

**Secondary: what does a small copy wait for?**

| `done first` | Meaning |
|---|---|
| 128/128 | The small copy waited behind everything queued before it |
| 32/128, `per stream: 32 0 0 0` | It waited behind one of the 4 bulk streams only |
| 0 to a few | It did not wait |

The `control` lines queue the large copies in the opposite direction. PCIe is
full duplex, so these should show a short time and few or no copies done first.
If they don't, the two directions are interfering, and the other lines are hard
to interpret.

Only the `idle` line, and lines where the small copy did not wait, measure its
own latency. Timings on a busy GPU are noisy; rerun if a result looks odd.

## Results so far

NVIDIA L40S, CUDA 13.5 (2026-12-30, GPU busy with other jobs):

- `pinned_host_memory`: PASSED.
- `copy_stream_priority`: priority made no difference in any case. With one bulk
  stream the small copy waited for all 128 copies; with 4 bulk streams, usually
  for 32. A 4 KiB host-to-GPU copy did not wait at all.
