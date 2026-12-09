---
id: small-m-w4a16-cta-stage-schedules
name: "Small-M W4A16 schedules: CTAs per SM, stage counts, stream-K off (Humming)"
category: gemm-gemv
secondary_categories:
  - moe
  - quant-weights
summary: For weight-only 4-bit GEMMs at tiny M (decode, or MoE experts with a few rows each), short
  reductions cannot amortize a producer warpgroup or stream-K fix-ups, so vLLM's Humming picks plain
  mma.sync M8 tiles at 2-4 CTAs per SM with several stages and stream-K off; a related rule from
  Gaurav Jain is to run two CTAs per SM with shallower rings so one keeps HBM busy while the other
  waits. the project's Muse team studied these as references for its own MoE kernel; nothing was
  shipped.
hardware:
  - H200 (sm_90a)
  - H100 (sm_90)
  - B300 (sm_100, blog data point)
hardware_features:
  - mma.sync m16n8k16
  - wgmma
  - TMA
  - warp specialization
  - CTAs per SM (occupancy)
  - multi-stage shared-memory rings
model_features:
  - MoE experts with ~2 rows each at batch 128
  - dense M <= 16 decode
  - MXFP4 / NVFP4 / INT4 weights with BF16 or FP8 activations
models:
  - Muse Spark Open 816B-A42B NVFP4 (Muse Spark challenge model)
  - DeepSeek-V4.1-Flash and Kimi-K3 (Humming's own benchmarks)
bottleneck: memory bandwidth
related:
  - swap-ab-mma-sync-tiny-token-tiles
  - mixed-input-rs-wgmma-mainloop
  - stream-k-and-tile-stealing
  - stream-k-weight-streaming-moe
  - cp-async-weight-staging-bytes-in-flight
  - early-smem-stage-release
  - prequantized-fp8-w4a16-marlin-serving
  - marlin-w4a8-int8-activation
  - split-k-cost-model-large-m
  - wgmma-rs-vs-ss-small-n
  - cuda-core-route-gemv-small-t-moe
projects:
  - project: muse-kernel
    status: planned
    date: 2026-11-01
    result: Reference only. Humming BF16-activation ~3.1 TB/s vs FP8-activation 3.8-4.1 TB/s on
      identical weights (H200); our MoE at T=256 ~2.9 TB/s, at the public level. The two-CTA lead
      was never tested on our shapes.
  - project: muse-serving
    status: experimental
    date: 2026-11-18
    result: "Held (parked): Humming 0.1.12's epilogue multiplies the tensor scale before the BF16 cast
      (1 + 2^-8 times 1.5 gives 1.5078125 instead of 1.5) and its JIT fast-math flushes subnormals,
      so it breaks Muse's output contract without an adapter; keeping both layouts would cost 50.625
      GiB per rank."
lineage:
  origin: "Humming, vLLM project's mixed-input GEMM library (originally published as
    inclusionAI/humming): PRs #156, #167 and #175 (open at the time), merged #57 (SM90 H100/H200
    indexed A16 MoE scheduling) and #58 (SM90 small-M FP4 schedules), and its tune/sm90.py schedule
    selector. The two-CTA, shallower-ring rule is from Gaurav Jain's (gauravjain14, former d-Matrix
    kernels lead) blog post on grouped GEMM for imbalanced experts on Blackwell."
  credit:
    - vllm-project Humming authors
    - inclusionAI
    - Gaurav Jain (gauravjain14)
    - the project's Muse team (research subagents, Astra)
  confidence: high
  source_urls:
    - https://gauravjain.bearblog.dev/grouped-gemm-imbalanced-experts-blackwell/
    - https://github.com/inclusionAI/humming
    - https://github.com/vllm-project/humming
    - https://github.com/vllm-project/humming/pull/137
    - https://github.com/vllm-project/humming/pull/156
    - https://github.com/vllm-project/humming/pull/167
    - https://github.com/vllm-project/humming/pull/175
    - https://github.com/vllm-project/humming/pull/57
    - https://github.com/vllm-project/humming/pull/58
    - https://github.com/vllm-project/humming/releases/tag/v0.1.12
    - https://vllm-project.github.io/2026/10/19/humming.html
    - https://vllm.ai/blog/2026-10-21-humming
---

## What it does

A weight-only 4-bit GEMM (W4A16: 4-bit weights, BF16 activations) at small M is a weight stream: each CTA reads
weight tiles, dequantizes them and multiplies by a handful of token rows. Throughput depends on how many weight
bytes are in flight per SM, and the usual large-GEMM tools (one big warp-specialized CTA per SM with a producer
warpgroup, stream-K for load balance) cost more than they save when the reduction is short. Humming's schedule
policy encodes the small-M answer: small mma.sync tiles, several CTAs resident per SM, enough stages, and no
stream-K.

## How it works

Humming's SM90 selector (`humming/tune/sm90.py` lines ~197-213 and `select_sm90_small_m_schedule`), as read by
the Muse research subagents:

| Case | Schedule |
|---|---|
| dense M <= 16 | plain `mma.sync` (MmaType.MMA), not wgmma |
| short K, W4A16 | MMA with block (8 or 16, 128, 64) |
| K <= 768 | 4 CTAs per SM (PR [#156](<https://github.com/vllm-project/humming/pull/156>)) |
| BF16 activations, small M (PR [#175](<https://github.com/vllm-project/humming/pull/175>)) | `mma.sync` M8 x N128 x K128 at 4 CTAs/SM, or M8 x N256 at 2 CTAs/SM when N >= 2K; stream-K off |
| FP8 activations, small M (PR [#175](<https://github.com/vllm-project/humming/pull/175>)) | wgmma M8 x N256, TMA, warp-specialized, 2 CTAs/SM |
| MoE, 8-row expert tiles | MMA with mma_k = 64 at 4 CTAs/SM; MMA for expert tiles of <= 32 rows |
| 1 CTA/SM case | mma.sync with 6 stages, no stream-K |
| stream-K tail rule | stream-K off when the grid already fills the device: one wave at >= 72% of SMs at 1 CTA/SM, or waves at >= 84% fill at 2 CTAs/SM (six stages instead); a small leftover partial wave is merged into the previous wave and stream-K'd |

Operand order matters at these sizes. wgmma swaps M and N so weights are the A operand; with `mma.sync` at M = 8
the weights are also A (the m16 side) and tokens fill N = 8. Humming also folds the FP4 exponent offset into the
8-bit group scale for BF16 (`arith/exp_offset.cuh`), so no per-weight fix-up multiply is needed.

The reason given in PR [#156](<https://github.com/vllm-project/humming/pull/156>): one CTA per SM at short K has too few loads in flight. More resident CTAs, each with
its own ring, multiply the outstanding loads per SM without needing a producer warpgroup. At M = 32 the balance
shifts and wgmma at 2 CTAs/SM beats MMA at 1.

Gaurav Jain's grouped-GEMM post gives a related rule: two CTAs per SM, each with a 2-stage ring, instead of one CTA
with a 3-stage ring, so that when one CTA waits on a late input the other keeps HBM busy (440 vs 393 TFLOP/s on a
B300 in his measurements).

## Why it fits the hardware and the model

On H200, one SM can pull 111-207 GB/s from HBM with a simple loader (alygg77's measurements), and the device needs
all 132 SMs streaming to approach 4.6 TB/s. With M = 8-16 rows the math per weight byte is tiny, so the only thing
that matters is keeping enough bytes in flight. Small M also means short per-tile reductions, so a stream-K fix-up
(1.5-4 us tails measured on H200) is pure overhead. MoE at decode makes every expert a small-M problem: Humming's
own benchmark at batch 128 is about 2 rows per expert.

The lead mattered to the Muse team because its own large-T NVFP4 MoE kernel (`wgs_seg`: persistent, one 576-thread
CTA per SM with a 3-slot weight ring and 4 consumer warpgroups) stalls its only weight ring when a phase-B
activation arrives late. A second resident CTA is the textbook fix for that kind of stall.

## Results

None of this was built into the project's kernels. The measured facts the team used:

| Source | Measurement |
|---|---|
| Humming PR [#175](<https://github.com/vllm-project/humming/pull/175>), H200, batch 128, ~2 rows/expert | DSV4.1F W13 1.541 ms with BF16 activations vs 1.173 ms with FP8; Kimi-K3 W13 3.383 vs 2.581 ms; new BF16 policy 1.118-1.164x over the old one |
| derived by our team from those times | BF16-activation ~3.1 TB/s vs FP8-activation ~3.8-4.1 TB/s effective weight bandwidth on identical weights |
| Humming PR [#156](<https://github.com/vllm-project/humming/pull/156>) | 4 CTAs/SM for K <= 768: M1 1.04-1.77x on H100 |
| Humming PR [#156](<https://github.com/vllm-project/humming/pull/156>) / [#167](<https://github.com/vllm-project/humming/pull/167>), H200 dense INT4 g128 N16384 x K8192 | 24.0 us at M=1, 26.9 us at M=16 (~2.9-3.0 and ~2.6 TB/s) |
| Humming PR [#137](<https://github.com/vllm-project/humming/pull/137>) | early per-stage release 1.01-1.04x (SM120/121 only); flat 64-row x 16-B weight tiles on H200 1.06x at M=1, 1.05x at M=16, 1.00x at M=256 |
| Gaurav Jain blog, B300 | two CTAs with 2-stage rings 440 TFLOP/s vs one CTA with 3 stages 393 TFLOP/s |
| our `wgs_seg` MoE, H200 | ~2.9 TB/s at T=256 (of ~4.3), 18.7 us over its byte floor at T=16 |

The team's conclusion: no public W4A16 MoE kernel on Hopper streams faster than ours, and the BF16 decode plus
MMA path itself looks like the ceiling, since the same library gets 3.8-4.1 TB/s once activations are FP8.

The serving team's attempt to use Humming directly (Astra, 2026-11-18) was held. Humming 0.1.12 admits Muse's
format on SM90 (BF16 activations, E2M1 weights, one E4M3 scale per 16 K values), but its epilogue multiplies the
FP32 accumulator by the tensor scale before casting to BF16, while the reference rounds first. For a normalized
accumulator of 1 + 2^-8 and scale 1.5 that is 1.5078125 instead of 1.5. Its JIT also enables fast math, which
flushes FP32 subnormals that the reference keeps (for example 2^-127). Holding both Humming's and the existing layout
would cost 50.625 GiB per rank over 60 layers against about 1.6 GB of headroom.
The same Astra notes also held a separate idea, publishing the unpooler output by multicast. Astra also found that when
Humming's default SM90 heuristic lets Stream-K split an output across CTAs, the writer can sum already-converted 16-bit
slices, another break from the reference rounding.

## Tradeoffs and pitfalls

- More CTAs per SM means fewer registers and less shared memory per CTA; Humming's 4-CTA configs only work with
  small tiles and short K.
- Stream-K off is right only for short reductions. At large M (Humming's M = 256 cases) or long K the policy flips.
- Library epilogues may round in a different order from your reference. Check the scale-then-cast order and the
  fast-math (flush-to-zero) flags before swapping a kernel in under a strict output contract.
- A library's Stream-K writer may add partial outputs after the 16-bit cast; force unsplit GEMMs if the reference
  rounds once at the end.
- BF16 activations cost real bandwidth in Humming's own numbers; if the accuracy budget allows FP8 activations,
  that is the bigger lever.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Grouped GEMM for Imbalanced Experts on Blackwell: A WIP Worklog](<https://gauravjain.bearblog.dev/grouped-gemm-imbalanced-experts-blackwell/>)
- [vllm-project/humming](<https://github.com/vllm-project/humming>) — [Citation 1](<https://github.com/inclusionAI/humming>), [Citation 2](<https://github.com/vllm-project/humming>), [Citation 3](<https://github.com/vllm-project/humming/releases/tag/v0.1.12>)
- [perf(cuda): release MMA stages earlier and flatten native weight tiles](<https://github.com/vllm-project/humming/pull/137>)
- [perf(tune): tune SM90 short-K W4A16 indexed MoE](<https://github.com/vllm-project/humming/pull/156>)
- [perf(tune): stream whole tiles for SM90 dense W4A16 decode grids that fill the device](<https://github.com/vllm-project/humming/pull/167>)
- [perf(tune): tune SM90 grouped FP4 small-M schedules](<https://github.com/vllm-project/humming/pull/175>)
- [Tune SM90 H100/H200 indexed A16 MoE scheduling](<https://github.com/vllm-project/humming/pull/57>)
- [Tune SM90 small-M FP4 schedules](<https://github.com/vllm-project/humming/pull/58>)
- [Announcing Humming: Fast, Flexible Kernels for Quantized Inference](<https://vllm-project.github.io/2026/10/19/humming.html>)
- [Announcing Humming: Fast, Flexible Kernels for Quantized Inference](<https://vllm.ai/blog/2026-10-21-humming>)

## Related techniques

- [Swap-AB mma.sync tiles for tiny token counts (weights on M, tokens on N=8)](<./swap-ab-mma-sync-tiny-token-tiles.md>)
- [Mixed-input RS-wgmma mainloop: decode low-bit weights into register A fragments under the in-flight wgmma](<./mixed-input-rs-wgmma-mainloop.md>)
- [Stream-K and tile-stealing load balancing for GEMM/GEMV tails](<./stream-k-and-tile-stealing.md>)
- [Stream-K weight-streaming MoE (WGS) with cost-balanced stage ranges](<../moe/stream-k-weight-streaming-moe.md>)
- [cp.async double-buffered weight staging to raise bytes in flight (Little's law)](<./cp-async-weight-staging-bytes-in-flight.md>)
- [Release a pipeline smem stage after its last shared read; separate scale ring](<./early-smem-stage-release.md>)
- [Serving FP8 / W4A16 checkpoints with Marlin kernels on 48 GB cards](<../serving-system/prequantized-fp8-w4a16-marlin-serving.md>)
- [Marlin W4A8 int4-weight x int8-activation GEMM with negative-scale fix](<./marlin-w4a8-int8-activation.md>)
- [Split-K cost rules: FP32 partial writes priced by per-SM L2 write bandwidth](<./split-k-cost-model-large-m.md>)
- [wgmma register-A (RS) vs shared-A (SS) rate at small N](<../low-level-gpu/wgmma-rs-vs-ss-small-n.md>)
- [CUDA-core route-wise GEMVs for tiny-T 4-bit MoE (FlashInfer Frost)](<../moe/cuda-core-route-gemv-small-t-moe.md>)

<!-- END GENERATED REFERENCES -->
