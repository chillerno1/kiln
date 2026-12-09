---
id: achievable-rate-reference-microbenchmarks
name: Achievable-rate reference microbenchmarks for the exact access pattern
category: methodology
secondary_categories:
  - low-level-gpu
summary: Before tuning a kernel, measure the best rate the hardware actually delivers for that
  kernel's exact access pattern (random 128 B rows, a TMA bulk ring at the real transfer size,
  persistent vs single-wave streams, vector reductions into L2, the best dense GEMM config at the
  same shape) and judge the kernel against that ceiling instead of the spec-sheet peak.
hardware:
  - H200 (sm_90a)
hardware_features:
  - HBM3e
  - cp.async.cg
  - TMA cp.async.bulk ring
  - red.global.add.v4.f32
  - wgmma (HGMMA)
  - Nsight Compute SpeedOfLight
model_features:
  - page-size-1 paged KV gather
  - MoE W4A16 expert streaming
  - skinny BF16 projections
models:
  - Muse Spark Open 816B-A42B NVFP4 (Open Kernel Challenge boards)
bottleneck: memory bandwidth
related:
  - hardware-fixed-cost-constant-tables
  - fixed-cost-decomposition-streaming-kernel
  - speed-of-light-ceiling-audit
  - timing-only-skeleton-bound-experiments
  - tma-copy-granularity-cost
  - judge-faithful-timing-replica
  - roofline-bytes-per-token-decode-model
  - tensor-core-mma-microbenchmarks
  - price-moe-floor-from-timed-routing-bytes
projects:
  - project: muse-kernel
    status: default
    date: 2026-10-23
    result: random 128 B rows 3.69 TB/s vs 3.84 sequential; TMA bulk ring 4.11-4.32 TB/s at 128-256 MB,
      which exposed 10-15% room at MoE bs1-32 that an LDG-based floor hid
lineage:
  origin: original to this project (Muse kernel team mechanics passes, Oct 23-26 2026); the 66-69%
    page-size-1 efficiency figure for comparison is FlashInfer's published number
  credit:
    - the project's Muse kernel team (Dev 1, Dev 3, Dev 4, Dev 6, Dev D)
    - FlashInfer (comparison figure)
  confidence: high
  source_urls: []
---

## What it does

"Our kernel runs at 73% of 4.8 TB/s" says nothing about whether it can get faster. The question that matters is how
fast the best possible code runs for the same pattern of reads and writes on the same GPU. The Muse kernel team
answered that with small, purpose-built microbenchmarks that reproduce a kernel's access pattern with no math, then
used the result as the floor. Several times this killed a planned rewrite (the kernel was already at the ceiling) and
once it showed the opposite (the old floor came from a weak read kernel and hid 10-15% of room).

## How it works

The rule is to copy the pattern exactly, not approximately: the same row size, the same randomness, the same chunk
size and ring depth, the same CTA count and grid shape, the same transfer size, and the same timing method as the
judge.

**Random-row gather (page-size-1 KV).** `bw gather` reads 256 MB of R-byte rows at random indices over a 2 GB pool and
compares against the same rows in order; all (row, 16 B segment) pairs are spread over all threads with 4 loads in
flight each. A second version (`micro/gather.cu`, `work/modal_ncu/gather.cu`, `template<SK, S, T>`) streams
page-table-indexed 128 B K/V rows from 32 pools of 80,000 rows with S-stage `cp.async.cg` 16 B copies per CTA, and
reads DRAM throughput under `ncu --section SpeedOfLight` on a rented Modal H200 (`ncu_test.py`, image
`nvidia/cuda:12.9.1-devel`). The attention team also ran its real pipeline with math compiled out, which is the same
idea at full-kernel scale.

**Bulk read floor at the real size.** A floor must use the best available read method. A 1D bulk TMA ring on 132
persistent CTAs (16 KB x 8 or 32 KB x 6 stages) is that method on H200, and it must be timed at the transfer size
the kernel actually moves, because a single kernel carries a fixed intercept of a few microseconds. On the judge's
scale (one read kernel per CUDA graph, replayed after the judge's 256 MB read flush and a 300 us gate, with the
`2*one - two` launch subtraction) the fit is `t = 2.6 us + S / 4.6 TB/s` for S >= 32 MB; below that, use the measured
curve (8 MB costs ~3.5 us, not 2.6 + 1.8).

**Exact TMA pattern of one kernel.** `dev/tma_pattern.cu` reproduces the MoE GEMM1 per-CTA TMA pattern (chunk sizes,
ring depth, CTA-to-address mapping, consumer count) with no compute, then varies contiguous vs grid-stride, cluster
launch and data content. That separates "the stream is slow" from "the kernel's structure is slow".

**Wave shape.** A stream where 128 CTAs each read one tile and all start and end together tops out at 3.2-3.3 TB/s at
any ring depth; a persistent grid-stride stream reaches ~4.6 TB/s. The ramp at kernel start and the simultaneous
tail cost the single-wave design.

**Reductions into L2.** `dev/red_bench.py` has 264 CTAs issue `red.global.add.v4.f32` into L2-resident route rows at
widths W64-W512, to price split-I partial-sum fusion before building it.

**Best dense GEMM at the same shape.** Before writing a new W4 kernel to recover "per-tile loss", `sub_pp_probe.py`
times dense BF16 configs at the same padded shape (M 8192, K 4096, N 4864, CUDA graphs). If the grouped W4 GEMM
already beats every dense config, the loss is the hardware's achievable rate, not a kernel defect.

## Why it fits the hardware and the model

H200's sustained HBM read is 4.46-4.50 TB/s, not the 4.8 TB/s spec, and how close a kernel gets depends on row size
(64 B bursts), bytes in flight per SM, whether CTAs are persistent, and whether the copy engine is TMA or LDG. Decode
kernels for this model moved 1-70 MB per call, which is the range where fixed costs and ramp matter most. The
model's page-size-1 KV cache makes the random-row ceiling the relevant roof for attention, and its MoE experts are
streamed as a few MB per expert, which makes the bulk-ring-at-real-size floor the relevant one.

## Results

| Probe | Measured | What it decided |
|---|---|---|
| Random rows, 64 / 128 / 256 / 288 / 576 B | 2.37 / 3.69 / 3.88 / 3.44 / 3.85 TB/s; sequential 3.73 / 3.84 / 3.89 / 3.99 / 4.01 | random rows >= 128 B cost almost nothing over sequential; 288 B rows lose 14% from 64 B burst straddling (5 bursts fetched for 4.5) |
| Attention pipeline, math compiled out | 158 us = 4.15 TB/s on 576 B rows (86% of peak) vs 186.8 us with math (73.5%) | Little's law: 64 KB in flight per SM already reaches the ceiling, so deeper prefetch or rings cannot help; full-layer decode reaches 3.9-4.1 TB/s |
| TMA bulk ring vs LDG floor | 4.11-4.32 TB/s at 128-256 MB; LDG floor 5-8% lower | MoE bs1-32 floors re-based; 10-15% room the old curve hid; bf16 router "headroom" turned out to be the small-transfer intercept artifact |
| MoE GEMM1 exact TMA pattern | 37.7 MB in 9.9-10.1 us (3.7-3.8 TB/s), flat across every knob; 75.5 MB in 18.0 us (4.2 TB/s) | the "per-SM wall" was mostly a write-flush artifact plus start-up cost; v17 bs1 GEMM1 really ends at 14.0 us |
| Single-wave vs persistent stream | 3.2-3.3 TB/s vs ~4.6 TB/s; at 64 MB the persistent design is ~1.4 us faster | motivated the continuous-stream MoE skeleton and persistent grid-stride designs |
| `red.global.add.v4.f32`, bs32 50 routes | W128 26.2 MB 13.0 us; W256 13.1 MB 9.2 us; W512 6.6 MB 7.2 us (incl. ~4 us graph overhead), ~2-3 TB/s effective | W >= 256 keeps reductions at ~2.5% of a bs32 call |
| Dense BF16 at M 8192 K 4096 N 4864 | QuACK coop 128x256 434.9 us (750 TF/s); coop cluster 2 429.0; ping-pong 128x128 522.1; pp 128x192 450.0; pp 128x192 cluster 2 417.7 (781 TF/s); torch.mm 432.2 | grouped W4 W13 at 412.5 us already beats every dense config; ping-pong rewrite killed (<8% possible); ncu shows W13 tensor-pipe bound (WARPGROUP.DEPBAR on its own 64x256x16 HGMMA) |
| Serving decode dense projections, loads-only arm (2D-TMA weight streaming, no math, launch included), Nov 14 | 3.10 TB/s on the 37.7 MB qkv weight (bar 3.8), 3.32 on o-proj, 2.78-2.80 on the 8.4 MB pooler/unpooler (bar 3.2); cuBLAS already 2.6-2.7 TB/s on qkv/o-proj (35.4 / 36.0 us per layer at 16/32 rows) | Dev A's dense-projection rewrite killed for good: the 4.35 TB/s seen in a long expert loop is not reachable in a 3-12 us call, where launch, ramp and tail take the rest; best Triton saved 0.3 us at 16 rows and nothing at 32 |

The Modal ncu probe exists because the RunPod H200 box refused hardware counters (`ERR_NVGPUCTRPERM`); its main
lasting value was proving that ncu profiling permission worked on rented Modal H200s, which later x-ray runs used.

The wave-shape probe answered a concrete MoE question: GEMM1 at bs1 streamed at only ~2.5 TB/s (41% of DRAM peak),
with 8 stages per CTA of 36 KB each taking 2.8-5.9 us to issue before the ring was full (~28 GB/s per SM). Deeper
rings, rotated chunk order and K-major interleave were all neutral, and Dev 6's single-wave vs persistent microbench
explained why.

## Tradeoffs and pitfalls

- **A floor is only as good as the kernel that measured it** (supervisor LESSONS 53). The MoE cold-read curve came
  from an LDG kernel and sat 5-8% below a TMA bulk ring. Re-base every claim when a better read method appears.
- **Measure at the actual size below ~16 MB.** Linear scaling from large transfers understates small-transfer cost,
  because each kernel carries a ~5 us intercept (event-timed) or ~2.6 us (judge scale).
- **Name the timing scale.** h200-facts.md keeps several: steady-state, event-timed (`3.3 us + S / 4.36 TB/s`),
  judge scale, and the team harnesses' "judge-like" (judge scale + ~1.3 us). Mixing them gives false headroom.
- **Copy the judge's flush.** A 256 MB write flush instead of the judge's read flush added 0.5-6.3 us per call and made
  a -1 us change look like a win; the "per-SM wall" above was partly this.
- **Use numbers from the target GPU.** Extrapolating 5090 numbers to a 3090 gave a wrong prediction (gemv_q8r's
  sm_86 SASS was 1.56x larger than on sm_120).
- **Kernel style moves the intercept.** The fitted fixed cost differs by ~1.5 us at 64 MB between stream designs, so a
  floor must say which design it assumes.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Measured hardware fixed-cost constant tables (launch, graph node, latency, bandwidth)](<./hardware-fixed-cost-constant-tables.md>)
- [Fixed-cost decomposition model of bandwidth-bound kernels](<./fixed-cost-decomposition-streaming-kernel.md>)
- [Independent ceiling audit against the judge's speed of light](<./speed-of-light-ceiling-audit.md>)
- [Timing-only skeleton builds that compile out work to bound gains](<./timing-only-skeleton-bound-experiments.md>)
- [Bulk/TMA copy granularity: small copies and row-granular gathers are expensive](<../low-level-gpu/tma-copy-granularity-cost.md>)
- [Judge-faithful timing: read-only L2 flush, 2*one - two subtraction, back-to-back replays](<./judge-faithful-timing-replica.md>)
- [Bytes-per-token roofline model of decode speed](<./roofline-bytes-per-token-decode-model.md>)
- [mma.sync and wgmma throughput/latency microbenchmarks](<./tensor-core-mma-microbenchmarks.md>)
- [Price MoE byte floors from the timed routing's actual streamed bytes](<./price-moe-floor-from-timed-routing-bytes.md>)

<!-- END GENERATED REFERENCES -->
