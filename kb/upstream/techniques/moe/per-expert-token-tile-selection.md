---
id: per-expert-token-tile-selection
name: Per-expert token-tile width selection in grouped MoE
category: moe
secondary_categories:
  - gemm-gemv
  - prefill-batching
summary: Choose the token-tile width of a grouped MoE GEMM per expert or per token-count range from
  the routed row counts (an N64 cohort for experts with 1-64 rows, TN192 for mid-size prefill, a
  TN128 remainder launch for large experts' leftovers, wide tiles for hot experts at decode) so
  padding drops without paying small tiles' lower efficiency or repeating weight traversals.
hardware:
  - H200 (sm_90a)
hardware_features:
  - wgmma tile N = 64 / 128 / 192 / 256
  - CUTLASS mixed-input grouped GEMM
  - concurrent grouped launches on separate streams
model_features:
  - MoE with skewed per-expert token counts
  - "Muse Spark: top-8 routing, EP8 (32 local experts)"
models:
  - Muse Spark challenge model (prefill_layer and decode_layer boards)
  - Muse Spark Open 816B-A42B NVFP4
bottleneck: compute
related:
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - size-dispatched-moe-paths
  - token-count-bucketed-expert-kernels
  - moe-last-wave-tail-splitting
  - hot-expert-grid-split
  - heaviest-first-atomic-moe-work-queue
  - swap-ab-mma-sync-tiny-token-tiles
  - stream-k-weight-streaming-moe
  - interleaved-paired-ab-order-swap
projects:
  - project: muse-kernel
    status: superseded
    date: 2026-10-24
    result: Prefill board 1.3948 -> 1.4054 (v14 -> v15)
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "v43 vs v42: turn-4 sliding 1795.7 -> 1780.4 us, full 3370.8 -> 3321.0 us; scored 1.6291x"
  - project: muse-kernel
    status: default
    date: 2026-10-26
    result: "v46 vs v43: turn-4 sliding 1772.8 -> 1729.6 us, full 3317.7 -> 3276.1 us; scored 1.6735x
      (231.49 ms), prefill best"
  - project: muse-kernel
    status: default
    date: 2026-11-01
    result: "Present in the decode base at bs128/256; emeraldant's reference: bs256 265 vs 273 us"
  - project: muse-kernel
    status: planned
    date: ""
    result: unmeasured
lineage:
  origin: Prefill cohort, TN192 and remainder launch are original to the project's Muse teams (Codex
    team for the N64 cohort; Dev D for v43 and v46). The hot-expert wide-tile switch at decode
    matches emeraldant's post on the guild forum (t/18). RaMP (arXiv 2604.26039, Apr 2026) is the
    published version of choosing tile configs from the routing histogram with a fitted time model.
  credit:
    - the project's Muse Codex team (prefill-cohort-v1)
    - Dev D (v43, v46)
    - emeraldant (competition forum)
    - RaMP authors
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2604.26039
---

## What it does

A grouped MoE GEMM tiles each expert's routed rows into token tiles of a fixed width N (64, 128, 192 or 256). Each
expert's row count is rounded up to a multiple of N, and the extra rows are padding: tensor-core work that produces
nothing. With skewed routing, per-expert counts range from 1 to thousands, so a single N is wrong for most experts. A
wide tile pads small experts heavily; a narrow tile has a lower per-tile rate on large experts and, if applied to
everything, traverses each large expert's weights more times.

The technique picks N from the actual routed counts: per expert (cohorts), per token-count range (turn-dependent
N), or per expert with a second launch for remainders.

## How it works

### Measure the tile-rate table first

`exp/sub_tnrate.py` measures grouped W4 GEMM throughput at equal work per tile (7 experts x 768 rows) on H200:

| Token tile | W13 (gate/up) TF/s | W2 (down) TF/s |
|---|---|---|
| TN64 | 546 | 525 |
| TN128 | 777 | 733 |
| TN192 | 821 | 802 |
| TN256 | 794 | 717 |

TN192 has the best rate here, and TN64 runs at about 0.66 of it. Any width choice trades this rate against padding
and against wave quantization (how many full waves of CTAs the tile count gives on 132 SMs).

### N64 cohort for small experts (prefill-cohort-v1)

At T = 753 prefill tokens, 24 real routing histograms showed 20.59-29.55% padded tensor work with an M128 weight x
N128 token x K64 tile (4.37-5.83% at 16K). The cohort split runs two grouped launches with two `fill_groups` and
count predicates: experts with 1-64 routed rows use an N64 token tile, all other experts keep native 128/256 width.
Each cohort has independent metadata and workspaces, and every weight is traversed exactly once. A uniform N64 retry
lost 22% because it repeated large experts' weight traversals. The compiled N64 variant used more shared memory than
N128 (211,968 vs 208,896 bytes) and the same one CTA per SM, so the gain is padding only, not occupancy.

### Turn-dependent width (v43)

For the prefill board's turn 4 (1024 < T <= 4096), TN256 padded 3,847 rows to 4,608 (19.8%); across router seeds
Dev D's notes put TN256 padding at 4,608-5,120 rows, about 23%. v43 uses TN192 in that
range: less padding and the best per-tile rate. Turn 1 (smaller T) keeps TN128.

### Remainder launch (v46)

After each large expert's full 192-row tiles, the leftover 1-128 rows get one 128-row tile in a second grouped launch
on its own stream. `plan_pad2` builds the region-B layout for those remainder tiles; `mk_v46.py` adds the remainder
W13 and W2 launches. TN64 remainders were priced at only about -11 us (0.66 of the TN192 rate), so TN128 was used.

### Hot experts on wide tiles at decode

At decode batch 128-256 a few experts receive many tokens. The decode base switches the token-tile width per job
(`NTT` width switch around L5598 of the alygg77-derived decode file), so heavily routed experts use wide N tiles while
light ones stay narrow.

### RaMP: choose from the routing histogram with a time model

RaMP (arXiv [2604.26039](<https://arxiv.org/abs/2604.26039>)) fits per-config kernel time as `T = a + b*g/SM + c*g + d*log(g+1)`, where g is the number of
tiles, a is fixed CTA startup (pipeline fill, mbarrier and TMA descriptor setup), b*g/SM is the wave cost and c*g is
per-CTA HBM weight traffic. It selects among 134-268 FP8 fused-MoE tile configs per model (CuTe DSL, one H200) from
the routing skew, measured as `beta = H(counts) / ln E`, rather than from batch size alone. Example from the paper:
with E = 16 and S = 16, a fixed bm = 16 wastes 60% of tiles on padding at beta = 0.2; bm = 4 cuts it to 20%.

## Why it fits the hardware and the model

wgmma supports N from 8 to 256 in steps of 8, so a Hopper grouped GEMM can be compiled for several widths and chosen
at run time. The padding problem comes from the model: top-8 routing over many experts at moderate token counts
gives many experts with a few dozen rows and a few with hundreds. At long prefill (16K tokens) every expert is large
and padding falls to about 5%, so the selection matters most in the 500-4,000 token range and at decode batches of
128-256.

## Results

| Variant | Conditions | Result |
|---|---|---|
| N64 cohort (v15, [revision omitted]) | H200 prefill board, official | 1.3948 -> 1.4054 |
| Uniform N64 | same | lost 22% (repeated weight traversals) |
| CUTLASS per-expert tail tiles (v28a) | turn 4, paired vs v26 | flat: the second launch's partial wave ate the ~6% padding cut; killed |
| TN256 at turn 1 (v35) | | 0.951, killed |
| TN192 at turn 4 (v43) | vs v42 | turn-4 sliding 1795.7 -> 1780.4 us (1.0208), full 3370.8 -> 3321.0 (1.0140); swapped repeat confirmed; scored 1.6291x |
| TN192 at turn 1 (v44a) | vs v43 | sliding 0.973, full 0.979: killed, 128 stays |
| TN64 at turn 1 | | 0.919, killed |
| QuACK tile_M 64 / 256 at turn 1 | | 0.968 / 0.974 |
| TN128 remainder launch (v46) | vs v43 | turn-4 sliding 1772.8 -> 1729.6 us (1.0228), full 3317.7 -> 3276.1 (1.0137); swapped repeat -43 us both; scored 1.6735x (231.49 ms); holds on held-out router seed 4242 |
| Turn-1 large-expert x-ray (v43, ncu, fast-prefill-2d96b4947f8e), Oct 26 | representative seed, large experts with 449 / 207 / 123 / 95 / 87 rows | 961 real rows become 1,152 at 128-row tiles (x1.20); W13 118.5 us = 576 tiles on 132 SMs (4.36 waves, wave factor x1.15), W2 71.2 us = 288 tiles (2.18 waves, x1.37); inner loop x1.12-1.15 with the tensor pipe ~88% busy; the three factors multiplied reproduce the measured times. Recoverable: W2's last wave (~18 us), padding (~35 us), SwiGLU kernel (19 us); split-K on W2 about breaks even, no single token-tile width cuts the padding for this routing |
| Hot experts on wide tiles (emeraldant) | decode bs256 | 265 vs 273 us (their number) |
| RaMP | paper, H200 FP8 | 1.22x kernel speedup over static (batch-size-only) dispatch, 1.41x over DeepGEMM, 1.13x over FlashInfer CUTLASS (paper); unmeasured by us |

## Tradeoffs and pitfalls

- **Never repeat weight traversals.** Splitting an expert's rows across narrower tiles means its weights stream once
  per tile column. The uniform N64 loss (22%) is this effect; cohorts and remainder tiles avoid it by keeping each
  weight traversed once.
- **A second launch has its own partial wave.** v28a's per-expert tail tiles were flat because the remainder launch
  added a partial wave that cancelled the padding saved. v46 worked by putting the remainder launch on its own stream
  so it overlaps the main launch.
- **Smaller tiles do not buy occupancy here.** The N64 build used more shared memory than N128 and stayed at one CTA
  per SM.
- **The best width depends on T.** TN192 gained at turn 4 and lost at turn 1; each token range needs its own
  measurement.
- **Width rounding is not an instruction-cache fix.** A later decode experiment that bucketed widths to shrink code
  lost 2-6% at M128/M256 (`muse_moe_w4a16-traps.md` line 6).
- **Do not trust one router seed.** v46 was re-checked on a held-out router seed before it was kept.
- mma.sync segments for 8-token jobs at decode were closed as a trap (trap 8 in the technique-gap notes).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [RaMP: Runtime-Aware Megakernel Polymorphism for Mixture-of-Experts](<https://arxiv.org/abs/2604.26039>)

## Related techniques

- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<./grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Size-dispatched MoE paths: tiny experts streamed, large experts grouped](<./size-dispatched-moe-paths.md>)
- [Token-count-bucketed expert kernel specializations](<./token-count-bucketed-expert-kernels.md>)
- [Last-wave tail splitting for MoE work items](<./moe-last-wave-tail-splitting.md>)
- [Hot-expert grid.z split for skewed prefill](<./hot-expert-grid-split.md>)
- [Heaviest-first atomic MoE work queue](<./heaviest-first-atomic-moe-work-queue.md>)
- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<../gemm-gemv/swap-ab-mma-sync-tiny-token-tiles.md>)
- [Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges](<./stream-k-weight-streaming-moe.md>)
- [Interleaved paired A/B with order swap and drift reporting](<../methodology/interleaved-paired-ab-order-swap.md>)

<!-- END GENERATED REFERENCES -->
