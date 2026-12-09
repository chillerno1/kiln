---
id: pad-aware-moe-reduce-under-ep
name: Pad-aware MoE reduce under expert parallelism
category: moe
secondary_categories:
  - multi-gpu
  - launch-fusion
summary: Under expert parallelism, stop zeroing the full MoE output buffer and skip padding and
  non-local route slots in the final weighted sum, because with EP8 only about 1/8 of the T x top-k
  slots belong to the local rank.
hardware:
  - H200 SXM (sm_90a), 8x NVLink node
hardware_features: []
model_features:
  - MoE top-8 routing
  - "expert parallelism (EP8: about 1/8 of route slots local)"
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter (Muse Spark challenge model)
bottleneck: memory bandwidth
related:
  - fused-moe-combine-finalize
  - last-arriver-fused-moe-finalize
  - deepep-low-latency-dispatch-combine
  - per-step-expert-replica-assignment
  - deepgemm-masked-grouped-gemm-topk-slots
projects:
  - project: muse-serving
    status: experimental
    date: 2026-10-23
    result: "Listed as a lead, not built: became moot once the W4A16 packing computed only local routes"
lineage:
  origin: "vLLM PR #48385"
  credit:
    - vLLM project (vllm-project)
    - "author(s) of vLLM PR #48385"
  confidence: medium
  source_urls:
    - https://github.com/vllm-project/vllm/pull/48385
---

## What it does

In an expert-parallel MoE layer each rank computes only the experts it owns, but the combine step is often written
for the whole routing table: zero a `[T, H]` output, then for each token sum `weight * expert_out` over all `T x top_k`
route slots, with non-local and padding slots contributing zeros. Under EP8 about 7 of every 8 slots are non-local,
so most of the zeroing and the reduce traffic is wasted. The pad-aware reduce skips the zero-fill and visits only the
slots that are local and real.

## How it works

The description in our sources is short (vLLM PR [#48385](<https://github.com/vllm-project/vllm/pull/48385>) as summarized in the Muse serving plan), so this is the
mechanism at the level the sources support (steps 1 and 3 are the reading needed for correctness, not quoted
from the PR):

1. Do not pre-zero the output. Instead, the reduce writes every output row exactly once, with an explicit zero for a
   token that has no local routes.
2. When summing a token's routes, skip slots whose expert is not on this rank and slots that are padding in the
   grouped-GEMM layout (rows added to round an expert's token count up to the tile size).
3. The cross-rank all-reduce or combine then adds the per-rank partials as before.

The Muse serving plan marked the candidate check on SGLang's Muse path: its GEMM2 writes a `[T*8, 4096]` output (one
row per route slot), then `fused_post_expert_norm_weighted_sum` reads it with `slot_expert_ids` (eager below 32
tokens). The question was what that kernel writes and reads for non-local slots.

## Why it fits the hardware and the model

The saving is memory traffic in a bandwidth-bound epilogue. It is largest when the fraction of local slots is small
(high EP degree) and the per-step token count is moderate, so the reduce is a visible share of the step. At high
concurrency the GEMMs dominate and the reduce matters less, which matches vLLM's flat results at c=64 and c=256.

## Results

| Source | Conditions | Result |
|---|---|---|
| vLLM PR [#48385](<https://github.com/vllm-project/vllm/pull/48385>) (as quoted in PLAN.md) | 8x H200, EP8, concurrency 16 | TPOT 25.06 -> 19.61 ms (+29% tok/s) |
| same | concurrency 64 and 256 | flat |
| Muse serving | | not built; the W4A16 packing path already computed only local routes, so there was nothing to skip |

## Tradeoffs and pitfalls

- Skipping the zero-fill is only correct if every output row is written by the reduce; a token with no local routes
  must still get an explicit zero (or the all-reduce must not read stale data).
- The benefit disappears when the expert kernel already packs only local routes, as the Muse SGLang W4A16 path did.
- The 29% figure is vLLM's at one concurrency point; it was not reproduced on our side.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [add pad-aware reduce path](<https://github.com/vllm-project/vllm/pull/48385>)

## Related techniques

- [Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)](<./fused-moe-combine-finalize.md>)
- [Last-arriver fused MoE finalize](<./last-arriver-fused-moe-finalize.md>)
- [DeepEP low-latency dispatch/combine mechanics (completion tags, hook-based two-phase receive)](<./deepep-low-latency-dispatch-combine.md>)
- [Per-step expert replica and token-split assignment](<./per-step-expert-replica-assignment.md>)
- [Masked grouped-GEMM scheduler with per-(token, top-k) output slots](<./deepgemm-masked-grouped-gemm-topk-slots.md>)

<!-- END GENERATED REFERENCES -->
