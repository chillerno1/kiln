---
id: graph-safe-custom-w4a16-expert-kernel
name: Graph-safe custom W4A16 expert kernel in the serving stack
category: moe
secondary_categories:
  - gemm-gemv
  - quant-weights
  - serving-system
summary: Replace SGLang's Marlin MoE path on Hopper with a hand-written W4A16 (NVFP4 weights, BF16
  activations, FP32 accumulate) wgmma expert kernel ported from the kernel-challenge track, with the
  expert banks repacked in place at load and the routes packed on the GPU into fixed-size buffers so
  the whole path captures in CUDA graphs.
hardware:
  - H200 SXM (sm_90a)
  - 8x NVLink node
hardware_features:
  - wgmma (Hopper warpgroup MMA)
  - TMA bulk copies
  - 96-register wgmma limit
  - CUDA graphs
model_features:
  - NVFP4 routed experts (E2M1 + E4M3 per-16 scale + FP32 tensor scale)
  - MoE top-8 of 256
  - EP8, 32 local experts per rank
  - SwiGLU experts
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: memory bandwidth
related:
  - grouped-nvfp4-w4a16-prefill-moe-gemm
  - marlin-moe-tuning
  - small-m-w4a16-cta-stage-schedules
  - decode-once-rs-wgmma-expert-weights
  - size-dispatched-moe-paths
  - token-count-bucketed-expert-kernels
  - device-side-counting-sort-route-grouping
  - graph-capturable-device-side-params
  - match-reference-rounding-points
  - ptxas-wgmma-serialization-avoidance
  - nvfp4-expert-scale-handling
  - library-fused-moe-kernel-baselines
  - stock-serving-bottleneck-profile
projects:
  - project: muse-serving
    status: default
    date: 2026-11-12
    result: "Layer 1, EP rank 0, under CUDA graphs, Marlin -> W4A16: T=8 0.097 -> 0.068 ms, T=256 0.789
      -> 0.236 ms, T=16384 7.014 -> 4.077 ms; single-layer bench T=1 50.5 -> 31.3 us; part of
      stack-bh, 1.009x -> 1.626x official (8x H200)"
lineage:
  origin: The kernel is the Muse kernel-track moe_w4a16 kernel (hj/research/rewrite/kept-src) built by
    the project's team on bases influenced by vjeux's public okc-2026 kernels; the serving port
    (in-place repack, graph-safe route packing, lossless epilogue) is original to the Muse serving
    team.
  credit:
    - Muse serving team (Dev B, port)
    - Muse kernel team (kernel track)
    - vjeux (Christopher Chedeau), okc-2026, Apache-2.0 notices kept
  confidence: high
  source_urls:
    - https://github.com/vjeux/okc-2026
---

## What it does

In the Muse Spark serving challenge (SGLang on 8x H200, EP8, NVFP4 experts), the routed MoE was 55% of the forward
pass at 1 user and about 75% at 16 and 32 users, and under stock SGLang it ran 2.9-4.3x above its byte floor. Stock
uses Marlin on Hopper. Marlin works in 64-row blocks and re-streams and re-dequantizes each expert's weights once per
block, reaching about 224 TF/s against the 800-989 TF/s the tensor cores offer.

The kernel-challenge track had already produced a faster W4A16 expert kernel for the same weights. This technique
is the work needed to put such a kernel into a production server without breaking its rules: the weights must be
repacked without a second resident copy, the routes must be packed on the device so CUDA graph capture still works,
and the numerics must match stock exactly enough that serving output does not change.

## How it works

**Kernel.** A W4A16 wgmma kernel: NVFP4 weights decoded in registers, BF16 activations, FP32 accumulation. It runs
576 threads at the 96-register wgmma limit and serves 64 rows per pass over an expert's weights. Dev B ported it
from the kernel track (`hj/research/rewrite/kept-src`).

**Bank repack in place at load.** The weights are repacked in `process_weights_after_loading`, not in
`srt/model_loader` (which the challenge rules forbid touching), and the native bank is freed, because a second copy
of the experts would break the +2 GB memory cap. Per layer per rank the packed gate/up bank is 576 MiB and the down
bank 288 MiB (864 MiB, the same size as stock's). Codes are laid out as `[4 warps][32 lanes][16 B]` per 64-column
quarter of a 256-column stage, with the paired scales next to them, so each warp's loads land as its fragment.

**Graph-safe route packing.** Two small kernels (x1/x2) pack the routes densely by local expert on the GPU into
fixed-size buffers. Nothing about the launch depends on host-side counts, so each CUDA graph batch size captures one
fixed path.

**Lossless epilogue.** To keep serving output identical to stock, the epilogue repeats Marlin's two BF16 roundings
(accumulator -> BF16, then multiply by the BF16 scale), computes SiLU as `x / (1 + expf(-x))` lowered exactly as
stock lowers it (six `.ftz` instructions in inline PTX; the IEEE form differs), and builds without fast-math. The
team checked the SiLU lowering bit-equal to stock on 16,777,216 input pairs.

**Dispatch.** A default-on path wired at `_marlin_expert_outputs` (`muse_spark_fp4_moe.py`) selects the kernel on
H200 for the shapes it covers and keeps Marlin for other GPUs and shapes. Above 3,072 expected local routes a
separate grouped large-M kernel takes over (see the related prefill MoE GEMM page).

## Why it fits the hardware and the model

At decode and verify sizes each EP rank sees few tokens per expert, so the MoE is bound by streaming the NVFP4
weights. Marlin's per-64-row re-stream multiplies the bytes; a kernel that reads each expert's weights once per
pass and decodes E2M1 in registers moves the time toward the byte floor. Hopper's wgmma with a 96-register budget
per thread at 576 threads lets one CTA hold enough rows in flight to cover the stream. The in-place repack matters
because the server sizes its KV pool from free memory after load: any extra copy or fragmentation reduces how many
requests fit, which is what the 16- and 32-user scores depend on.

## Results

Layer 1, EP rank 0, under CUDA graphs, stock Marlin against the W4A16 port:

| Tokens | Marlin | W4A16 port |
|---|---|---|
| 8 | 0.097 ms | 0.068 ms |
| 64 | 0.503 ms | 0.234 ms |
| 256 | 0.789 ms | 0.236 ms |
| 4,096 | 1.753 ms | 1.097 ms |
| 16,384 balanced | 7.014 ms | 4.077 ms |
| 16,384 skewed | 51.27 ms | 29.74 ms |

Single-layer MoE bench on 1x H200 (real weights, layer 1, EP rank 0 of 8), median us for stock Marlin / Marlin with
the row-tile fix / the W4A16 port: T=1 50.5 / 50.5 / 31.3, T=8 115 / 115 / 75, T=32 295 / 286 / 179, T=64 405 / 303 /
189, T=128 628 / 377 / 228, T=256 817 / 406 / 243. Relative L2 against Marlin is about 2e-4 and peak memory is equal.
Both variants stay within 0.004 absolute of stock.

On the 8x H200 judge, the first screen of the patch alone (devb-w4a16 at 16/32 users) read 1.352x / 1.311x, but that
screen was confounded (see pitfalls). As part of the stack-bh build, which also coalesced HiCache copies, the
official score went from 1.009x (Marlin tile build) to 1.626x on 2026-11-12. Later builds (next2, 2.527x) kept the
grouped W4A16 experts.

**Fixed cost of the decode slot kernel (`moe_wgs`), Nov 14.** Dev A's decode ranking had put the slot kernel at about
14 us per call of cost that is not weight streaming (about 0.84 ms per cycle). Dev B instrumented a copy with
per-CTA `globaltimer` stamps at each phase and timed 1-16 active experts on one H200. Per-call time is about 6.6 us
per active expert (weight streaming) on top of a fixed ~15 us: launch and counter reset ~1.5 us, PDL wait 0.25,
routing 1.25-1.5, prefix 0.25, the cross-CTA input gather 3.75 (flat from 1 to 16 routes, so a latency chain of
dependent loads, stores and a release), gate/up fill and drain 5.4 and the down-phase switch 2.65. Three fixes that
kept outputs bit-equal (14 of 14 cases) all made it slower, so they were killed:

| active experts | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| stack-cleaned (us) | 24.8 | 30.2 | 43.9 | 70.4 | 122.8 |
| weight stream started before the gather + producer split off barrier 2 + counter reset folded into the last CTA | 25.9 | 33.2 | 46.6 | 73.0 | 126.1 |
| first two fixes, no L2 prefetch | 26.5 | 31.1 | 44.7 | 71.1 | 123.4 |

The early weight reads queued in front of the gather's small latency-bound row loads (gather 3.75 -> 4.75-7.75 us),
and gate/up shrank only 0.25-0.5 us because it waits for rows published by other CTAs, not for weights. A follow-up
kill test where each CTA gathered its own input rows (no cross-CTA publish) started gate/up later at every expert
count (6 -> 8.5-63 us) and slowed calls 2-58 us: at decode sizes almost every CTA works on the same one or two
experts, so the gathered bytes grew 9-130x (0.13 -> 17.3 MB at 1 expert) and their writes queued in L2. Dev B
concluded no cheap fix is left in the slot kernel's ~15 us fixed cost.

## Tradeoffs and pitfalls

- **Allocator fragmentation ate 13 GB of KV.** Repacking freed the native 512 MiB bank and then allocated the 288 MiB
  down bank out of PyTorch's cached segment; the 224 MiB remainder could never go back to the driver, and SGLang sizes
  the KV pool from driver free memory. 60 layers x 224 MiB = 13.1 GiB (observed 13.00 GB: 82.85 vs 69.85 GB of weights
  per GPU). The fix was a `torch.cuda.empty_cache()` after each native bank is freed (three lines in
  `muse_spark_w4a16.py`), reproduced with `bench/frag.py`.
- **Invalid early screens.** `git worktree add` left out the image's untracked Rust `.so` files, so early candidates ran
  the Python TreeCore radix cache against stock's Rust core. The first 1.31-1.43x screens were invalid.
- **Silent fallback.** A test rig with tiny-model FP8 scales outside the grouped kernel's domain silently served
  Marlin. Every new path should print a one-shot log line when it is taken.
- **Device asserts serialize wgmma.** Builds need `-DNDEBUG`; never-taken assert paths made ptxas serialize wgmma
  (warning C7510).
- **Exactness costs speed.** One rounding and fast-math would be about 2-3% faster (relative L2 rises from 2e-4 to
  2.4e-3), rejected under the lossless rule.
- **Starting the weight stream earlier is not free in a latency-bound kernel.** In `moe_wgs` the weight TMA burst
  (about 29 MB with the L2 prefetch) delayed the gather's small dependent row loads by more than it saved; check what
  the first compute phase actually waits for (here: rows published by other CTAs) before moving loads earlier.
- **Named barrier 2 was reached from three code sites** (weight producer, route warp, compute warps) with the aligned
  `bar.sync`; synccheck reported 4,224 errors until all three became non-aligned `barrier.sync` (see
  non-aligned-barrier-for-multi-site-named-barriers).
- **Patch budget and layout loss.** The kernel is about 75-80 KB of the 400 KB patch cap. Repacking in place drops
  Marlin's layout for that layer, so Marlin cannot be used as a fallback for the same layer afterwards.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [vjeux/okc-2026](<https://github.com/vjeux/okc-2026>)

## Related techniques

- [Grouped NVFP4 W4A16 mixed-input GEMM for prefill MoE](<./grouped-nvfp4-w4a16-prefill-moe-gemm.md>)
- [Marlin MoE block-size and residency tuning](<./marlin-moe-tuning.md>)
- [Small-M W4A16 schedules: CTAs per SM, stage counts, stream-K off (Humming)](<../gemm-gemv/small-m-w4a16-cta-stage-schedules.md>)
- [Decode-once register-sourced wgmma for expert weights](<./decode-once-rs-wgmma-expert-weights.md>)
- [Size-dispatched MoE paths: tiny experts streamed, large experts grouped](<./size-dispatched-moe-paths.md>)
- [Token-count-bucketed expert kernel specializations](<./token-count-bucketed-expert-kernels.md>)
- [Device-side counting-sort route grouping](<./device-side-counting-sort-route-grouping.md>)
- [Graph-capturable kernels: device-side params, fixed grids, no host sync](<../launch-fusion/graph-capturable-device-side-params.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<../low-level-gpu/ptxas-wgmma-serialization-avoidance.md>)
- [NVFP4 expert scale application tricks](<../quant-weights/nvfp4-expert-scale-handling.md>)
- [Library fused-MoE kernels as a W4A16 baseline](<./library-fused-moe-kernel-baselines.md>)
- [Code-traced and measured profile of stock SGLang serving to seed patch trials](<../methodology/stock-serving-bottleneck-profile.md>)

<!-- END GENERATED REFERENCES -->
