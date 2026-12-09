---
id: flashmla-seesaw-schedule
name: "FlashMLA seesaw schedule: two warpgroups alternate KV blocks, each owning half of O"
category: attention-kernels
secondary_categories:
  - low-level-gpu
summary: "DeepSeek's FlashMLA Hopper decode kernel cannot afford FA3 ping-pong because one 64 x 512
  MLA output tile takes 32K registers, so it splits O's columns between two warpgroups that
  alternate KV blocks: each computes S for its block, they swap P and row-max scales through shared
  memory, and each runs PV for both blocks on its half of V, so one's softmax overlaps the other's
  wgmma; K blocks arrive as 9 TMA copies with EVICT_FIRST. Studied as a reference for Muse verify
  attention, not built."
hardware:
  - H800 (published FlashMLA numbers)
  - H100
  - H200 (sm_90a)
hardware_features:
  - wgmma
  - named barriers
  - TMA with EVICT_FIRST cache hint
  - PDL between split-KV and combine kernels
  - setmaxnreg
  - st.async into peer CTA shared memory
model_features:
  - MLA latent KV (576-wide K, 512-wide V/O)
  - decode with many query heads per latent KV
models:
  - DeepSeek-V3-class MLA models (FlashMLA's target)
  - Muse Spark Open 816B-A42B (where it was evaluated)
bottleneck: compute
related:
  - fa3-intra-warpgroup-pipelining-pingpong
  - two-warpgroups-per-kv-head-alternate-stages
  - warp-specialized-attention-producer
  - setmaxnreg-producer-consumer-register-split
  - ptxas-wgmma-serialization-avoidance
  - latent-sparse-attention-clustered-buckets
  - fp8-v-transpose-for-pv-wgmma
  - tma-copy-granularity-cost
projects:
  - project: muse-kernel
    status: planned
    date: 2026-10-23
    result: "Not built. Published FlashMLA numbers: 660 TFLOPS vs 580 for the previous version on H800;
      dense MLA decode up to 3,000 GB/s on H800. The Muse verify loop was priced as issue-bound, and
      the related two-warpgroup and ping-pong variants were killed."
  - project: muse-kernel
    status: rejected
    date: 2026-10-23
    result: "CPU-only: the local register-A and peer shared-memory P operands and two N32 output halves
      were proven to carry the same FP8 bytes; the static review rejected the net-saving forecast,
      so no kernel was built."
lineage:
  origin: "FlashMLA (DeepSeek, MIT license): csrc/kernels/sm90/decode/dense/splitkv_mla.cuh and the
    2025-04-22 'new kernel deep dive' doc."
  credit:
    - DeepSeek (FlashMLA)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2407.08608
    - https://github.com/deepseek-ai/FlashMLA
    - https://github.com/flashinfer-ai/flashinfer/pull/5619
    - https://raw.githubusercontent.com/deepseek-ai/FlashMLA/main/docs/20250422-new-kernel-deep-dive.md
---

## What it does

FA3's ping-pong (see [fa3-intra-warpgroup-pipelining-pingpong](<./fa3-intra-warpgroup-pipelining-pingpong.md>)) gives each of two consumer warpgroups its own query
tile and full O accumulator, and alternates them so one's softmax overlaps the other's GEMMs. MLA decode has a
512-wide value/output dimension: one 64 x 512 FP32 O tile is 32K registers, so two warpgroups cannot each hold a
full O. FlashMLA's "seesaw" schedule keeps the overlap but splits O instead of duplicating it.

## How it works

From `csrc/kernels/sm90/decode/dense/splitkv_mla.cuh` as read by the Muse research thread:

- 256 threads, 2 warpgroups, no producer warpgroup. Each warpgroup issues its own TMA loads
  (`launch_kv_tiles_copy_tma`).
- WG0 owns O columns 0-255 and WG1 owns columns 256-511.
- Each iteration covers two KV blocks. WG0 computes P0 = Q K0^T, WG1 computes P1 = Q K1^T.
- They exchange row-max scales (`sScale0/1`) and probabilities (`sP0/sP1`) through shared memory with named
  barriers (`sScale0Ready`, `sP0Ready`, ...).
- Each warpgroup then issues PV for both blocks against its half of V (`wg1_subroutine`, lines 854-944).

Each warpgroup holds half of O and one S, and its softmax runs while the other warpgroup's QK or PV wgmma is on
the tensor cores.

From the FlashMLA deep-dive doc: each 64 x 576 K block is split into 9 TMA copies and a GEMM starts as each one
lands; TMA loads use the `EVICT_FIRST` cache hint ("improves L2 hit rate" per their experiments, no number given);
and PDL chains the split-KV and combine kernels.

A comment at lines 940-943 explains a compiler trap: `warpgroup_wait<0>()` must sit outside the `if` that
selects the warpgroup's role. Inside it, nvcc inserts `WARPGROUP.ARRIVE/DEPBAR` and serializes every WGMMA (the
same failure as ptxas warning C7510 in the team's lessons file).

## Why it fits the hardware and the model

The schedule is shaped by MLA: a wide shared latent (K 576, V 512) and many query heads per latent, so O is huge
per row and K/V bytes are shared by all heads. Splitting O by columns halves register pressure per warpgroup while
both warpgroups still read the same K block. For GQA models with head dim 64-256, O fits in one warpgroup and
FA3's ping-pong or intra-warpgroup overlap is the simpler choice. Muse verify attention (head dim 64, q_len 8,
issue-bound across warps) had little hidden tensor time for either trick to recover.

## Results

No Muse kernel was built (the Codex FP8 proof below is CPU only). The published and literature numbers the team recorded:

| source | conditions | result |
|---|---|---|
| FlashMLA deep dive | H800, new vs previous kernel | 660 vs 580 TFLOPS, about 80% of throttled peak; memory-bound cases ~2% slower |
| FlashMLA dense decode | H800, page block 64 by TMA | up to 3,000 GB/s (~90% of 3.35 TB/s) |
| FlashMLA FP8 sparse decode | H800, dequant split between two CTAs via st.async into peer smem | 250 -> 410 TFLOPS |
| FA3 ping-pong (paper section 3.1) | H100, FP16 forward, head dim 128, seqlen 8K | 570 -> 620-640 TFLOPS |
| FA3 ablation | H100, FP16, non-causal, batch 4, seqlen 8448, 16 heads, head dim 128 | 661 full; 582 without GEMM-softmax pipelining; 570 without warp specialization |
| CUTLASS register split | ping-pong and cooperative | 40/232 producer/consumer, or 24/240 under heavy pressure |
| FA3 backward (code read) | dQ accumulation | `cp.reduce.async.bulk ... add.f32`, one bulk reduce per MMA warpgroup; no isolated gain published |
| public H100 BF16 GEMM worklog | 4096^3, cuBLAS ~716 | 240/24 register split +21 TFLOPS, 2-CTA cluster multicast +27, final 764 |

**Codex FP8 seesaw proof (2026-10-23, CPU only).** the project's Codex Muse team carried the seesaw as far as a coordinate
proof for an FP8 verify kernel: each warpgroup keeps its own 64-query P in registers (RS operand) and publishes it to
the peer warpgroup as a shared-memory SS operand, and the two warpgroups each produce one N32 half of O64. The proof
(`prove.py`, no CUDA) simulated the existing native V transpose symbolically across all 4,096 V bytes and showed that
P must be published in the permuted key order the register packing already uses,
`pi(k) = 16*floor(k/16) + 2*floor((k%16)/4) + (k%2) + 8*floor((k%4)/2)`, with output features permuted by
`sigma(n) = 16*floor(n/16) + 2*(n%8) + (floor(n/8)%2)`; a natural-key P array, or a changed pitch without the
matching swizzle, would pair the wrong keys with V. A separate static review then rejected the schedule's
performance forecast: the budget showed no measured or bounded interval of removable serialization large enough to
pay for the added P publication and barriers. The layout anchors were PTX sections 9.7.16.5.15/16 and 9.7.17.5.1.1.3
(Figures 155-156) and CUTLASS's `ALayout_64x32` in `mma_traits_sm90_gmma.hpp`.

## Tradeoffs and pitfalls

- P and the row-max scales go through shared memory every block pair, which costs shared bandwidth and two
  named-barrier handoffs per iteration; it pays only when the alternative is spilling O.
- Keep `warpgroup_wait` outside role-selecting branches, or nvcc serializes the WGMMAs.
- The Muse report's earlier 940-instruction decode profile was stale: it was taken with an FMA-polynomial exp2,
  while master used `ex2.approx.f16x2`. No Hopper kernel the team read uses a polynomial exp; that is FA4's
  Blackwell trick.
- Muse sliding layers already ran at 8.7 us against published 12-20 us; their 10-13% `no_instruction` stalls and
  `imc_miss` pointed at cold-L2 instruction fetch, not scheduling.
- The same report found FlashInfer PR 5619's permutations cover only 16-row tiles at head dim 128/256 (page size
  1 at 66-69% of bandwidth), and XQA's swap-AB FP8 decode (64 keys on M, 8 heads on N, 34 registers) as the other
  decode alternative, which would remove the FP8 -> FP16 conversions that were 15% of the Muse q_len 1 kernel's
  instructions (gain bounded to about 10% of d16/d32 full, since decode full was already near the gather ceiling); see fp8-k-direct-to-mma-fragments and fp8-wgmma-attention-sm90.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](<https://arxiv.org/abs/2407.08608>)
- [deepseek-ai/FlashMLA](<https://github.com/deepseek-ai/flashmla>) — [Citation 1](<https://github.com/deepseek-ai/FlashMLA>), [Citation 2](<https://raw.githubusercontent.com/deepseek-ai/FlashMLA/main/docs/20250422-new-kernel-deep-dive.md>)
- [perf(attention): run FP8 KV decode tiles in FP16 without lane shuffles](<https://github.com/flashinfer-ai/flashinfer/pull/5619>)

## Related techniques

- [FA3 intra-warpgroup pipelining and warpgroup ping-pong](<./fa3-intra-warpgroup-pipelining-pingpong.md>)
- [Two warpgroups per KV head on alternate key stages (two dependency chains)](<./two-warpgroups-per-kv-head-alternate-stages.md>)
- [Warp-specialized producer/consumer attention (copy warps feed MMA warpgroups)](<../low-level-gpu/warp-specialized-attention-producer.md>)
- [setmaxnreg register rebalancing between producer and consumer warpgroups](<../low-level-gpu/setmaxnreg-producer-consumer-register-split.md>)
- [Avoiding ptxas wgmma serialization (C751x warnings) and Hopper codegen traps](<../low-level-gpu/ptxas-wgmma-serialization-avoidance.md>)
- [Latent Sparse Attention with clustered buckets in a learned index space](<./latent-sparse-attention-clustered-buckets.md>)
- [FP8 V transpose for the PV wgmma](<./fp8-v-transpose-for-pv-wgmma.md>)
- [Bulk/TMA copy granularity: small copies and row-granular gathers are expensive](<../low-level-gpu/tma-copy-granularity-cost.md>)

<!-- END GENERATED REFERENCES -->
