# Grouper injection study

## Purpose

A reference comparison of pirate's groupers on simulated bursts: simulated bursts go through
pirate's GPU dedisperser, and each grouper turns the resulting S/N maps into events, which are
scored for duplicate events, misses, false events and the resolution of close pairs. It
compares the GPU bowtie grouper (pirate's default) with Matteo Trudu's two-stage grouper, and
it is the home of the CPU reference implementation of the "adaptive" footprint rules, in case
we write GPU versions of them later.

This is the kept version of a December 2026 study that chose the bowtie's footprint,
`fixed(16,2)`; it reproduces that study's tables (see the last section).

**Files:**
- `common.py`: the configs, the streams' burst schedules and seeds, and `ROWS`, the groupers that
  the study compares (one line per row);
- `inject.py`: simulates and dedisperses one stream on the GPU, and saves its cells (the S/N map
  cells above a save threshold, with their argmax tokens);
- `footprint_grouper.py`: FootprintGrouper, the CPU footprint rules;
- `run_groupers.py`: replays the cells through every row, and saves each row's events (event
  files: `pirate_frb.write_event_lists()`);
- `score.py`: scores the events against the injected bursts, and writes `tables.md`.

## The groupers

**The bowtie** (`GpuBowtieGrouper`, `include/pirate/GpuBowtieGrouper.hpp`), on the GPU. A
candidate is a cell with S/N >= the threshold $\tau$ and a token written by a peak-finder
(nonzero Dcore field). It is an event if it beats (higher S/N, then earlier, then lower DM)
every candidate in a "bowtie" around it: `dm_reach` DM rows on either side, and a band of
`waist_bins` time columns around the diagonal, in units of the cell's own tree. At a DM seam
between two trees, cells are compared on the coarser tree's grid. Each chunk reports at most
`max_events_per_beam` events per beam (the best ones). The rows `fixed(R,W)` are `dm_reach` R,
`waist_bins` W, and `max_events_per_beam` 32, the maximum.

**The two-stage grouper** (`TwoStageGrouper`, `pirate_frb/two_stage_grouper/`), Matteo Trudu's,
on the GPU (CuPy). Stage 1 finds peaks in each tree separately, with a small bowtie (`dm_reach`
8, `waist_bins` 1). Stage 2 clusters the peaks of all trees into events: DM within 1.5 DM steps,
and arrival time within the residual-dispersion range padded by 1.5 time steps. An event
reports its loudest peak, one chunk late. The row `two_stage` is
`configs/grouper/two_stage.yml` with `timeout_ms: 0` (no deadline on the clustering).

**The footprint rules** (`FootprintGrouper`, `footprint_grouper.py`), on the CPU. These are the
December 2026 study's rules, which give each cell its own footprint, from its token's width and
subband. Notation (times in ms):

- **The cell size** of a tree: $h = T_{\mathrm{ds}} \cdot 2^\gamma \cdot dt$ (the tree's time
  downsampling, its primary tree index, and the sample time).
- **The cell's position:** time $t = (\mathrm{gcol} + 1/2)\,h$ (gcol is the global time column)
  and delay $y = \kappa_e \cdot \mathrm{DM}_{\mathrm{cell}}$, where $\mathrm{DM}_{\mathrm{cell}}$
  is the DM at the centre of the cell's row, and $\kappa_e = h / \Delta\mathrm{DM}$ (ms of delay
  per DM unit) is the same for every tree of early-trigger group $e$.
- **From the cell's argmax token:** the width $w$, the subband fraction
  $\phi = (f_{\max} + 1 - f_{\min}) / 2^{r_{\mathrm{top}} - e}$ (the subband as a fraction of the
  group's band), and $u = w/\phi$.
- **Group constants:** $w_{\max}(e)$ (the widest profile, 48 samples or 47.9 ms in every tree),
  $u_{\max}(e) = w_{\max}(e) / \phi_{\min}(e)$, and $\phi_{\min}(e)$ (the narrowest subband: 1/16,
  1/8, 1/4 and 1/2 of the group's band for $e$ = 0 to 3).

The bowtie $F(R, W)$ is the set of offsets with $|\delta y| \le R$ and
$\min(0,\delta y) - W \le \delta t \le \max(0,\delta y) + W$. Two candidates $A$, $B$ of the same
early-trigger group are neighbours when $B - A \in F(R_A, W_A) \cup F(R_B, W_B)$, tested between
cell centres in $(y, t)$, so the trees of a group need no seam rule. An event is a candidate that
beats every candidate neighbour (higher S/N, then earlier $t$, then smaller $y$, then lower
tree). Each rule gives a cell $X$ its own reach and waist ($S_X$ is its S/N):

| rule | $R_X$ | $W_X$ |
|---|---|---|
| fixed | $\rho\, h_X$ | $\omega\, h_X$ |
| adaptive | $\rho\, u_X + h_X$ | $\omega\, w_X + h_X$ |
| adaptive_floor | $\max(\rho\, u_X + h_X,\ 8 h_X)$ | $\omega\, w_X + h_X$ |
| uniform | $\rho\, u_{\max}(e) + h_X$ | $\omega\, w_{\max}(e) + h_X$ |
| width_only | $\rho\, w_X / \phi_{\min}(e) + h_X$ | $\omega\, w_X + h_X$ |
| snr_scaled | $\min(\rho\, u_X \max(S_X/\tau, 1),\ \mathrm{cap}) + h_X$ | $\omega\, w_X + h_X$ |

A row `rule(rho,omega)` has those params (`adaptive_floor` and `uniform` have $\rho$ = 1.5,
$\omega$ = 2; `snr_scaled` has a cap of 3 s). FootprintGrouper decides each chunk a few chunks
late (the largest $R + W$ that any cell can have, rounded up to whole chunks), against every
candidate that could be a neighbour, so its events are exactly those of the rule applied to the
whole stream at once.

**Which rows run where.** Every row is built by `pirate_frb.make_grouper()` from a `grouper:`
block. The GPU rows are pirate's groupers, unchanged. The adaptive family has no GPU
implementation, so FootprintGrouper runs it on the CPU (a PythonGrouper that copies each chunk
to the host); `footprint_grouper.py` registers its type, `footprint`, with
`pirate_frb.register_grouper_class()`. FootprintGrouper's `fixed` rule is the CPU twin of the GPU bowtie, except at DM
seams; it is not a row, but the consistency check below uses it. The 13 rows are the `ROWS`
table in `common.py`.

## Headline ($\tau$ = 8)

**Columns** (each over the 572 eligible (burst, tree group) units; see "Scoring" below):
- **near dup:** the % of bursts with 2 or more events within +-2.5 s and +-40 DM of the burst;
- **any extra:** the same, also counting the far fragments of the burst's dispersion track;
- **Euclidean:** "any extra", with the bursts reweighted to a Euclidean brightness distribution;
- **max events:** the most events (near and far) from one burst;
- **missed:** among bursts with in-band S/N at least $\tau$ + 2;
- **pairs:** the fraction of close pairs resolved, broadband / narrowband;
- **lag:** the largest time reach $R + W$ in the full-band group, in s (two_stage: its one-chunk
  look-ahead).

False events were zero for every grouper, at both thresholds.

| rule | near dup | any extra | any extra (Euclidean) | max events, one burst | missed | pairs bb / nb | lag (s) |
|---|---|---|---|---|---|---|---|
| fixed(8,1) | 10.8% | 29.7% | 14.7% | 105 | 1.7% | 0.90 / 0.85 | 1.15 |
| **fixed(16,2)**, pirate's default | **1.7%** | **21.3%** | **9.8%** | **39** | **1.7%** | **0.90 / 0.85** | **2.30** |
| fixed(32,3) | 0.2% | 13.6% | 5.5% | 20 | 1.7% | 0.78 / 0.75 | 4.47 |
| adaptive(1,2) | 2.1% | 19.6% | 7.9% | 22 | 1.7% | 1.00 / 0.82 | 1.12 |
| adaptive(1.5,2) | 1.0% | 16.1% | 6.2% | 15 | 1.9% | 1.00 / 0.80 | 1.50 |
| adaptive(2,2) | 0.3% | 13.5% | 5.1% | 11 | 1.9% | 1.00 / 0.72 | 1.88 |
| adaptive(3,2) | 0.2% | 10.0% | 3.8% | 8 | 2.1% | 1.00 / 0.68 | 2.65 |
| adaptive_floor | 0.9% | 15.9% | 6.0% | 15 | 1.9% | 0.90 / 0.80 | 1.50 |
| uniform | 0.2% | 12.8% | 4.8% | 13 | 1.9% | 0.70 / 0.62 | 1.50 |
| width_only(1,2) | 0.2% | 15.9% | 6.1% | 16 | 1.7% | 0.95 / 0.72 | 1.12 |
| width_only(1.5,2) | 0.2% | 12.8% | 4.8% | 13 | 1.9% | 0.95 / 0.68 | 1.50 |
| snr_scaled(1.5,2,cap3s) | 0.3% | 15.0% | 5.4% | 13 | 2.1% | 1.00 / 0.70 | 3.35 |
| **two_stage** (Matteo's) | **17.7%** | **33.6%** | **17.6%** | **133** | **1.7%** | **0.93 / 0.85** | **2.04** |

**Findings.**
- **The bowtie against the two-stage grouper.** On the same bursts, `fixed(16,2)` has near
  duplicates on 1.7% of bursts, and the two-stage grouper on 17.7%. Any extra event: 21.3%
  against 33.6% (9.8% against 17.6% Euclidean); the most events from one burst: 39 against 133.
  They miss the same bursts (1.7%) and resolve pairs about equally.
- **The two-stage grouper has more duplicates than `fixed(8,1)`** (17.7% against 10.8%), whose
  bowtie is the same size as its stage 1. Its duplicates are worst on the corner bursts and at
  the tree 0 / tree 2 seam: 45% of each (table below).
- **The footprint rules:** `width_only(1.5,2)` and `uniform` leave near duplicates on 0.2% of
  bursts, with a 1.5 s lag; `width_only(1.5,2)` resolves more pairs (0.95 / 0.68 against
  0.70 / 0.62). The adaptive rules leave near duplicates on narrowband bursts.
- **The GPU bowtie's event cap** (32 per beam per chunk) was reached once: `fixed(8,1)`, stream
  A, $\tau$ = 8, which lost 14 far events of one bright narrowband burst.

**$\tau$ = 10.** Every rate is lower; the ranking is unchanged.

| rule | near dup | any extra | any extra (Euclidean) | max events, one burst | missed | pairs bb / nb |
|---|---|---|---|---|---|---|
| fixed(8,1) | 6.8% | 19.9% | 10.8% | 80 | 1.4% | 0.90 / 0.85 |
| fixed(16,2) | 0.9% | 12.8% | 5.3% | 31 | 1.4% | 0.90 / 0.82 |
| fixed(32,3) | 0.2% | 8.0% | 2.7% | 16 | 1.4% | 0.78 / 0.68 |
| adaptive(1.5,2) | 0.5% | 8.6% | 2.9% | 9 | 1.6% | 1.00 / 0.72 |
| uniform | 0.0% | 6.8% | 2.0% | 9 | 1.6% | 0.70 / 0.62 |
| width_only(1.5,2) | 0.0% | 6.8% | 2.0% | 9 | 1.6% | 0.95 / 0.68 |
| two_stage | 13.5% | 24.0% | 13.3% | 101 | 1.4% | 0.93 / 0.85 |

`score.py` writes every row at both thresholds, with more columns, to `tables.md`.

## By burst class ($\tau$ = 8, near window)

Each cell is events per burst / % of bursts with near duplicates. "Corner" means 20-30 ms pulses
at 949-1500 MHz; "seam" means DM within 20 of the tree 0 / tree 2 boundary (1478.5); "bright"
means S/N > 50. Narrow and wide split at 5 ms (the width and the 400 MHz scattering time, added
in quadrature).

| rule | broadband narrow (124) | broadband wide (173) | narrowband narrow (88) | narrowband wide (122) | corner (65) | bright (185) | seam (101) |
|---|---|---|---|---|---|---|---|
| fixed(8,1) | 1.02 / 2 | 1.14 / 10 | 0.97 / 5 | 1.18 / 11 | 1.58 / 38 | 1.16 / 13 | 1.14 / 15 |
| fixed(16,2) | 1.00 / 0 | 1.01 / 1 | 0.93 / 1 | 1.02 / 3 | 1.06 / 6 | 1.01 / 1 | 0.97 / 0 |
| adaptive(1.5,2) | 1.00 / 0 | 0.99 / 0 | 0.93 / 1 | 1.02 / 4 | 1.00 / 0 | 1.01 / 1 | 0.99 / 2 |
| uniform | 1.00 / 0 | 0.99 / 0 | 0.92 / 0 | 0.98 / 1 | 1.00 / 0 | 1.01 / 1 | 0.97 / 0 |
| width_only(1.5,2) | 1.00 / 0 | 0.99 / 0 | 0.92 / 0 | 0.98 / 1 | 1.00 / 0 | 1.01 / 1 | 0.97 / 0 |
| two_stage | 1.16 / 6 | 1.47 / 15 | 1.05 / 11 | 1.39 / 23 | 1.82 / 45 | 1.56 / 22 | 2.05 / 45 |

## How the tests were run

**The streams** (`common.py`: `make_schedule()`), one beam each:

| stream | what | chunks | cells (S/N >= tau_save) |
|---|---|---|---|
| smoke | 20 bursts, DM < 1400 | 88 | 91,901 |
| A, B | 200 bursts each | 560 each | 598,611 and 675,259 |
| noise1, noise2 | noise only: 260 warm-up chunks, then one hour | 2021 each | 129,977 and 132,051 |
| pairs | 80 pairs of S/N-20 bursts in tree 0 | 349 | 75,179 |

- **The bursts of A and B:** one every 5 s (+-0.5 s). DM uniform on 50-2900, except 30 per stream
  placed at the tree 0 / tree 2 seam (1461-1501). S/N log-uniform on 10-100, and width (a
  Gaussian sigma) log-uniform on 0.5-30 ms. 50% broadband, 40% narrowband (1/16 to 1/2 of the
  band in $\nu^{-2}$, log-uniform, at a random position), 10% "corner" (20-30 ms wide, at
  949-1500 MHz). 25% are scattered, with a scattering time at 400 MHz log-uniform on 10-50 ms.
- **The pairs:** every combination of broadband (sigma 1 ms) or narrowband (1/8 of the band,
  394-442 MHz, sigma 10 ms), DM separation 1, 3, 10 or 30, and time separation 0.05, 0.2, 0.5,
  1 or 2 s, twice, at DM 150-1330. A pair is resolved if each burst gets an event of group
  $e$ = 0, assigning each event to the nearer burst in (t300, $\kappa_0$ DM), within the near
  window.
- **The pipeline** (`inject.py`): each chunk is Gaussian noise plus the bursts
  (`simpulse.SinglePulse`, `AssembledFrame.randomize()`), dedispersed by `OfflineDedisperser`
  with `configs/dedispersion/chord_sb2_et.yml` (28,160 channels at 300-1500 MHz, float16,
  2048-sample chunks, 10 trees in 4 early-trigger groups; its grouper block is ignored) and
  `configs/xengine_metadata.yml` with 195 FPGA counts per sample (0.9984 ms samples, so a chunk
  is 2.045 s).

**The replay is exact.** `inject.py` saves the cells with S/N >= tau_save (7; 5.5 in the noise
streams), and `run_groupers.py` rebuilds each chunk's maps from them, with S/N 0 and token 0
elsewhere. That is exact for every grouper here at $\tau \ge 7$: each grouper's events depend
only on the cells at or above its threshold, and token 0 (Dcore 0) is never a candidate.

**Scoring** (`score.py`):
- **Units:** a unit is a (burst, tree group) pair, for groups $e$ = 0 and 1, whose group covers
  the burst's DM. It is eligible if the injected S/N inside the group's band is at least 10
  (572 units at $\tau$ = 8); it can be missed if that S/N is at least $\tau$ + 2.
- **Attribution:** each event goes to the burst whose dispersion track crosses the event's
  decoded track (inside their common band) with the largest predicted S/N. It is "near" if that
  burst is within +-2.5 s (arrival time at 300 MHz) and +-40 DM, else "far" (a fragment of the
  burst's ray tail). An event of a group that doesn't cover its burst's DM counts as a far
  event of the burst's $e$ = 0 unit.
- **The quantities:** near dup = % of eligible units with at least 2 near events; any extra =
  % with at least 2 events, near or far; Euclidean = the same with each unit weighted by
  $S^{-1.5}$ (the log-uniform S/N distribution becomes $dN/dS \propto S^{-2.5}$); missed = % of
  the units that can be missed with no near event.
- **Event values** come from each event's FrbEventList fields: the arrival time (FPGA timestamp
  times 5.12 us), DM, width, subband and tree.
- **False events:** events in the noise streams after the 260-chunk warm-up (by arrival time),
  per beam-hour (2 beam-hours).

**The GPU bowtie's event cap** is `max_events_per_beam: 32`, the maximum. `run_groupers.py`
records the events that it dropped (`GpuBowtieGrouper.get_num_events_dropped()`, as
`events_dropped` in each event file's metadata, and a table in `tables.md`): 14, all in one call
(above).

**two_stage** runs with `timeout_ms: 0`, so that a loaded machine can't change its events (with
a deadline, a slow clustering step discards its chunk's events).

**Commands** (in this directory, with pirate's python; `DIR` is the data directory). Each step
runs one process per stream, all on GPU 0:

```
DIR=~/ch/scratch/grouper_injections_v2
for s in smoke A B noise1 noise2 pairs; do python inject.py $s $DIR -g 0 & done; wait
for s in smoke A B noise1 noise2 pairs; do python run_groupers.py $DIR --streams $s -g 0 & done; wait
python score.py $DIR
```

**Run times** (2026-12-20, on cf05, one L40S): injection 4.3 min wall (the noise streams take
4.3 min each, A and B 1.8 min); the groupers 5.2 min wall (5.2 min for each noise stream);
scoring 6 s. Per call (median, $\tau$ = 8): the GPU bowtie 0.2-0.3 ms, two_stage 16 ms (its
CuPy kernels compile on first use: tens of seconds with an empty cache), FootprintGrouper
6.5-7 ms, mostly the copy of the chunk to the host.

**Versions and seeds:** pirate branch `kms`: the cells were injected at `1aa5e8e3`, and the
groupers were last run and scored at the commit after `2a94a9ec` (identical events to the
`1aa5e8e3` run); ksgpu `5c81be2`, python 3.13, numpy
2.5, cupy 14.1, scipy 1.16. The burst schedules are seeded (`SCHEDULE_SEEDS` in `common.py`,
the December 2026 study's seeds, so the bursts are the same), and so is the noise
(`NOISE_SEEDS`, through `ksgpu.seed_default_rng()`): two runs of `inject.py` give identical
cells.

## Caveats

- **Gaussian noise gives no false events.** No noise cell reached 8 in two beam-hours, so the
  false-event column is 0 for every grouper. Ranking groupers on false events needs RFI-like
  input.
- **Only DM < 2900 was injected,** so the trees above DM 2957 (trees 3 to 9) are untested,
  including all of the early-trigger groups $e$ = 2 and 3. The pairs are only in tree 0, at
  S/N 20.
- **Widths are Gaussian sigmas** (`SinglePulse.intrinsic_width`), so the widest bursts (FWHM up
  to 71 ms) exceed the widest profile (48 ms).
- **Seams:** the footprint rules compare cells of different trees at their centres, while the
  GPU bowtie compares them on the coarser tree's grid. The two differ by up to a quarter of a
  coarse cell; on the December 2026 cells, that changed 3 events in all.
- **Float tolerances:** the footprint rules' bowtie test is in floating point, with a 1e-3 ms
  tolerance; a GPU version should test in integer cell units.
- **No steady-state mask,** as in pirate's groupers. The only cells saved before their tree
  was steady (in the noise streams' warm-up) have S/N below 6.6, so this changes nothing at
  $\tau \ge 8$.
- **No burst is narrower than the narrowest subband** (1/16 of the band in $\nu^{-2}$), so the
  case where a burst's plateau is longer than the width-based reach is untested.
- **The narrowest subband depends on frequency** within a group (in group 0: 1/16 above 514 MHz,
  1/8 at 375-514 MHz, 1/4 below 375 MHz). A narrowband burst at low frequency can only win in a
  subband wider than itself, so $u = w/\phi$ underestimates its plateau. This is why the plain
  adaptive rule leaves near duplicates on narrowband bursts, and why `width_only` uses the
  group's $\phi_{\min}$ instead.

## Consistency with the December 2026 study

The study's saved cells (S/N >= 7, from its unseeded noise) were replayed through this code.
FootprintGrouper's events equal the study's `find_events()` exactly, for every rule, stream and
threshold, and `score.py` reproduces the study's headline and by-class tables digit for digit,
for every CPU rule and for the two-stage grouper (the study's run with pirate's argmax
decoder). The GPU bowtie matches the study's CPU `fixed` rules except at tree seams (3 events)
and in one chunk where `fixed(8,1)` hit its 32-event cap (19 far events of one bright narrowband
burst, the same burst as in the fresh run), which moves one number: its events per burst (all)
at $\tau$ = 8 is 3.99 instead of 4.02. The fresh run's rates differ from the study's by the
scatter of a new noise draw (at most 1.5 sigma, e.g. 18.9% against 21.3% any extra for
`fixed(16,2)`).
