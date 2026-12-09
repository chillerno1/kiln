---
id: fused-allreduce-residual-rmsnorm
name: Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)
category: launch-fusion
secondary_categories:
  - multi-gpu
  - moe
  - numerics
summary: One kernel per tensor-parallel layer boundary does a one-shot (or two-shot) push all-reduce
  over NVLink with Lamport-style arrival flags, adds the residual, runs RMSNorm on the reduced row
  in registers and optionally quantizes it or also folds in the MoE finalize (top-k gather, expert
  scale, shared-expert add), replacing three to five launches; on our 8x H200 Muse serving stack the
  AR+norm form lost and the MoE-finalize + AR form ('far') won 0.19 ms per 1-user cycle after a
  correctness fix.
hardware:
  - 8x H200 SXM (sm_90a) NVLink
  - 8x B200 / GB300 (sm_100 / sm_107)
  - 8x H100
hardware_features:
  - NVLink P2P stores
  - multimem / NVLS multicast
  - Lamport flags (-0 sentinel)
  - programmatic dependent launch
  - CUDA graphs
model_features:
  - tensor-parallel decoder layers ending in an all-reduce
  - residual stream + RMSNorm at each boundary
  - MoE finalize with top-k weights and a shared expert
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
  - DeepSeek-R1 (TRT-LLM blog numbers)
bottleneck: latency/launch
related:
  - flag-in-data-small-allreduce-ll-lamport
  - nvls-multimem-collectives
  - custom-allreduce-size-threshold-tuning
  - allreduce-read-result-in-workspace
  - fused-moe-combine-finalize
  - last-arriver-fused-moe-finalize
  - fused-residual-add-rmsnorm
  - producer-epilogue-activation-quant
  - async-pdl-race-bug-classes
  - pdl-trigger-wait-placement
  - match-reference-rounding-points
  - audit-stock-sglang-levers
projects:
  - project: muse-serving
    status: default
    date: 2026-11-15
    result: "far at 1 user: -0.19 ms of a 12.5 ms cycle (1.5% of wall, ~+0.23% geomean); far2 kept at
      the 16-token cutoff (+0.28% / -0.71% cycle at 16 / 32 users). Separate AR + RMSNorm fusion:
      2.16-2.26 us slower at 16 rows and 5.92-6.01 us slower at 32, killed after equality checks"
  - project: muse-serving
    status: planned
    date: unknown
    result: decode-levers survey estimated 0.25-0.6 ms per 1-user cycle (~124 decode all-reduce calls
      per verify cycle); the in-house AR + norm build later lost (row above)
  - project: muse-kernel
    status: planned
    date: unknown
    result: reference study only; on a single-GPU board the all-reduce is the identity, so only the
      finalize + residual + norm epilogue carries over
lineage:
  origin: "NVIDIA TensorRT-LLM's oneshot Lamport all-reduce fusion kernels
    (allreduce_fusion_kernel_oneshot_lamport, moefinalize_allreduce_fusion_kernel_oneshot_lamport),
    ported into FlashInfer as trtllm_allreduce_fusion and used by SGLang and vLLM; TokenWeave
    (Microsoft, arXiv 2505.11329) measured the AR+RMSNorm fusion on H100; SGLang PRs #46137, #46724,
    #47174 and #49365 built the CustomAllReduceV2 push-plane versions and the Muse MoE-finalize
    variant. The Hopper enablement of far and its BF16-layer fix are ours."
  credit:
    - NVIDIA TensorRT-LLM
    - FlashInfer
    - SGLang contributors
    - TokenWeave authors (Microsoft)
    - vLLM
    - the project's Muse serving team (Dev B, comms lane)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2505.11329
    - https://docs.vllm.ai/en/latest/design/fusions/
    - https://github.com/NVIDIA/TensorRT-LLM
    - https://github.com/NVIDIA/TensorRT-LLM/pull/21283
    - https://github.com/microsoft/tokenweave
    - https://github.com/sgl-project/sglang/pull/46137
    - https://github.com/sgl-project/sglang/pull/46724
    - https://github.com/sgl-project/sglang/pull/47174
    - https://github.com/sgl-project/sglang/pull/48948
    - https://github.com/sgl-project/sglang/pull/49365
---

## What it does

In tensor-parallel decode, every layer boundary is a chain of small steps: the all-reduce of the attention or MoE
output across GPUs, the residual add, RMSNorm, and often an activation quant for the next GEMM. At decode sizes
(8-32 rows) each is a few microseconds of launch and synchronization, and the all-reduce itself is latency, not
bandwidth. The fused kernel does all of it in one launch: each rank pushes its rows to its peers, waits for its
peers' rows by polling flags embedded in the data, sums them in a fixed rank order in FP32, adds the residual,
normalizes the reduced row while it is still in registers, and writes the normalized (optionally quantized) output
and the new residual.

A second variant moves the MoE finalize into the same kernel: gather each token's top-k expert outputs, multiply by
the routing weights, add the shared-expert output, then all-reduce, residual, norm and quant. That removes the
separate finalize kernel as well as the all-reduce.

## How it works

**One-shot push with Lamport flags.** Each rank writes its BF16 rows directly into a buffer on every peer (NVLink
P2P stores, or one multicast store at TP8 with multimem). The buffer is pre-filled with a sentinel (-0.0 in BF16, per the
FlashInfer read; the writer has to make sure it never stores a real -0.0, for example by canonicalizing it to
+0.0) and readers spin until every slot has been overwritten, so the data is its own arrival flag and there is no
separate barrier. Each rank then reads all peers' rows and sums
locally. FlashInfer's `trtllm_allreduce_fusion` uses one-shot up to 128 tokens; SGLang PR [#47174](<https://github.com/sgl-project/sglang/pull/47174>) uses one-shot
while tokens x world <= 128 and two-shot (reduce-scatter + all-gather) above, with multicast at TP8.

**Fixed-order FP32 accumulation.** With `fp32_acc` (SGLang defaults it to True, `flashinfer_comm_fusion.py:859`),
the peer sum is done in FP32 in a fixed rank order and rounded to BF16 once, which makes the result deterministic
and identical across ranks. It is lossless relative to a stock path only if stock also rounds the all-reduce output
to BF16 before the residual add.

**Norm in registers.** After the sum, the thread block owns full rows, so the RMSNorm reduction runs in-block
(FP32), the residual add uses the reduced value, and the normalized row is written once. TRT-LLM adds an FP8 or
FP4 quantized output with its scales.

**PDL placement.** TRT-LLM's fusion kernels wait at entry (`griddepcontrol.wait`) and trigger dependents
immediately after that wait. SGLang's far kernel triggers `launch_dependents` before its reduction, clears and
controller flips, which is safe only while every successor that touches the push plane waits first (today the
successor is cuBLAS).

**Buffer reuse across calls.** Slots must be cleared back to the sentinel for the next call. Older SGLang trees
used per-block phase counters that every plane user had to flip; PR [#49365](<https://github.com/sgl-project/sglang/pull/49365>) replaced them with a single u64 epoch.
Reading the epoch before the PDL wait can see a predecessor mid-flip, so far reads it after `griddepcontrol_wait`.

## Why it fits the hardware and the model

On an NVLink node a small all-reduce is dominated by synchronization and launch, so making the data its own flag
and merging the epilogue math removes most of the cost. The fusion pays where the boundary is on the critical path
and the reduced row is small enough for one block (decode rows of hidden size). At larger token counts the
one-shot window is exceeded (Muse at TP8: 16 tokens = 128 KB is the cutoff for far; a 4-user verify step is ~32
tokens, 256 KB, so far does not fuse there), and the gain disappears.

On our H200 stack the separate AR + RMSNorm fusion lost because the team's existing one-shot all-reduce and norm were
already tight; the MoE-finalize version won because it removed a whole extra kernel.

## Results

| variant | conditions | result |
|---|---|---|
| far (MoE finalize + AR), ours on Hopper | 8x H200 TP8, Muse Spark Open NVFP4 + DFlash2, 1 user, <= 16 tokens | -0.19 ms per 12.5 ms cycle (1.5% of wall, ~+0.23% geomean); kept after the far2 fix |
| far2 at higher load | same, 16 / 32 users | cycle +0.28% / -0.71%; kept at the existing cutoff. Widening the fusion to 24 / 32 rows saved medians of 2.60 / 1.56 us with overlapping ranges, killed |
| far removed from shrink8 (ablation) | 1 user, LOW cycle | removing far raised the cycle 0.261 ms; removal killed |
| AR + RMSNorm fusion, comms lane | 8x H200, 16 / 32 rows | 2.16-2.26 us slower at 16 rows, 5.92-6.01 us slower at 32; killed after eight-rank equality and graph checks |
| Dev A item C (AR + norm-residual, one CTA per row), Nov 13 | 4x H200 TP4, 1-32 rows | bit-exact to stock in all 192 cases (rows 1-32, both boundary flavours, graph replay); but fused 8.3-8.6 us at 1-8 rows against unfused 5.9-7.2 us, 9.2 vs 8.5 us at 16, 12.0 vs 10.9 us at 32. Rebuilt with each row split over a cluster of 8/4/2 CTAs: faster only for small batches (up to 1.6 us per layer at 8 rows, 0.26 us at 16), slower at 20-32 rows, about 0.02 ms per cycle at the served 16/32-row verify sizes |
| Dev A item C at TP8 (script job carrying its own kernel) | 8x H200 TP8 | faster only at 1-4 rows; 10.60 -> 12.46 us at 16 rows, 12.31 -> 18.36 us at 32; 318 of 320 equality cases exact (two single-element misses); fusing the norm saves only ~0.5 us per boundary, so a two-shot version could gain at most ~0.5% of a cycle; closed |
| SGLang [#47174](<https://github.com/sgl-project/sglang/pull/47174>) (external) | Blackwell TP8, 32 tokens | 9.8 -> 8.4 us per boundary, ~1.0-1.2% end to end at 1-4 users; bitwise equal to stock push AR + norm; never measured on Hopper |
| TRT-LLM (external, blog) | 8x B200, DeepSeek-R1 min-latency | oneshot AR + RMSNorm fusion 164 -> 168 TPS/user (+2.4%) |
| TokenWeave (external) | 8x H100 | up to 40% lower latency than separate AR + RMSNorm using 2-8 SMs; vLLM docs claim 5-20% end to end |

Other decode collective micro-fusions from the same lane also missed their bars: a compact greedy exchange saved
13.56 us median but had a 74.27 us worst one-row sample against the old 19.35 us minimum (killed for spread),
guarded symmetric collectives (SYMK v3) failed cuMem and ring rules (killed), the later symmetric cuMem decode
collectives (SYMK-2 S1) passed correctness but moved forward graphs from 0.78% faster to 16.99% slower (serving
hold), and packing shard maxima plus ids in one transport buffer gave +0.2% (rejected).

A neighbouring upstream fusion from the same survey, SGLang PR [#48948](<https://github.com/sgl-project/sglang/pull/48948>), replaced the five-kernel DFlash verify commit
(7.6 us GPU, 333 us host) with one kernel doing integer copies only (1.8 us GPU, 114 us host), for a verify step
0.3-0.8% shorter on GB300 (https://github.com/sgl-project/sglang/pull/48948).

## Tradeoffs and pitfalls

- **Every expert path must actually do the reduction.** SGLang's far hands the TP all-reduce workspace to the
  expert layer and then skips the layer's own all-reduce (`_reduce_and_unpool(already_reduced=True)`). On H200 the
  real checkpoint's BF16 expert layers (0 and 61) took a Triton branch (TRT-LLM BF16 MoE is SM10x-only) that ignored
  the workspace, so on every fused step those layers carried only this rank's 1/8 of the MoE output. The model
  degraded rather than broke and fell into `<|eot|>` loops at 1 user only. Dev B's 12-line fix gives each expert
  class a `fuses_finalize_ar` property and hands off the reduction only when it is true; add an init-time assert
  that no layer gets a workspace otherwise. Stock's NVFP4 Marlin branch had the same gap.
- **Isolated tests miss it.** The rig model and the kernel mix test had no BF16 layers. Test with every layer type,
  with the other push-plane users present (pooler all-gather, gemm_ag, all_gather_norm_residual), with both buffer
  halves (the mix test always ran AR then far, so far always landed on the same half), and with several graphs of
  different token counts replayed in random order with eager calls between.
- **Stale Lamport data reads as arrived.** TRT-LLM [#21283](<https://github.com/NVIDIA/TensorRT-LLM/pull/21283>): a clear-size mismatch across dtypes on a shared workspace
  left stale words, which later read as already-arrived data (silent wrong output, run-to-run acceptance changes).
  Tripwire: every N steps check from the host that all push slots are back to the sentinel, as [#46724](<https://github.com/sgl-project/sglang/pull/46724>)'s harness
  does.
- **Proxy aliasing.** Storing through the multicast address and polling or clearing through the unicast address
  are different proxies under the PTX memory model (sections 8.2.2, 8.6; CoWR litmus 8.10.6); kernel boundaries make
  it safe in practice, but a hardened kernel puts `fence.proxy.alias` after the poll loop and before the first
  multimem push.
- **Early PDL trigger** is safe only while every successor waits before touching the plane.
- Upstream validated far only on Blackwell (SM107, GB300); enabling it on a new architecture needs your own
  end-to-end output gate, not just kernel equality.
- The size cutoff matters: past the one-shot window the fused path either falls back or needs a two-shot design.
- **One CTA per row starves the push.** Dev A's first item C kernel had one CTA push each row's 64 KB (128 KB at
  TP8) to the peers from a single SM, so it sat at ~8.3 us from 1 to 8 rows regardless of data size. Splitting the
  row over a cluster (8/4/2 CTAs, combined in stock's rank order to stay bit-identical) fixed small rows, but the
  one-shot push still loses above ~16 rows because every rank's full rows go to every peer; stock switches to two-shot
  above 8 rows at TP8 for the same reason.
- **Price at the served row counts.** The verify step runs 16 rows at 1 user and 32 at 4 users, where item C saved
  about 0.02 ms per cycle, so Dev C's model rise from 2.356 to 2.41 did not hold.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [TokenWeave: Efficient Compute-Communication Overlap for Distributed LLM Inference](<https://arxiv.org/abs/2505.11329>)
- [Fusion torch.compile passes - vLLM](<https://docs.vllm.ai/en/latest/design/fusions/>)
- [NVIDIA/TensorRT-LLM](<https://github.com/NVIDIA/TensorRT-LLM>)
- [\[https://nvbugs/7015107\]\[fix\] Keep the Lamport all-reduce clear size in bytes](<https://github.com/NVIDIA/TensorRT-LLM/pull/21283>)
- [microsoft/tokenweave](<https://github.com/microsoft/tokenweave>)
- [\[Feat\] layer-boundary: Fuse TP all-reduce, residual add and RMSNorm on the push plane](<https://github.com/sgl-project/sglang/pull/46137>)
- [\[Perf\] \[NVIDIA\] muse-spark-open: Fuse MoE finalize with the 2shot_push all-reduce](<https://github.com/sgl-project/sglang/pull/46724>)
- [\[Perf\] \[NVIDIA\] muse-spark-open: Fuse all-reduce + Norm](<https://github.com/sgl-project/sglang/pull/47174>)
- [\[Perf\] dflash: Side-stream context projection and a one-kernel verify commit](<https://github.com/sgl-project/sglang/pull/48948>)
- [\[Refactor\] custom-ar-v2: Single-word push epoch and consume-style pull semaphores](<https://github.com/sgl-project/sglang/pull/49365>)

## Related techniques

- [Flag-in-data small all-reduce (NCCL LL words, Lamport one-shot sentinel, barrier-free)](<../multi-gpu/flag-in-data-small-allreduce-ll-lamport.md>)
- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<../multi-gpu/nvls-multimem-collectives.md>)
- [Custom all-reduce algorithm table tuned by message size (one-shot push, two-shot pull, multicast two-shot)](<../multi-gpu/custom-allreduce-size-threshold-tuning.md>)
- [Read-once all-reduce: consume the result in place from the custom all-reduce workspace](<../multi-gpu/allreduce-read-result-in-workspace.md>)
- [Fused MoE combine / finalize (expert sum + norm + residual, last-arriver)](<../moe/fused-moe-combine-finalize.md>)
- [Last-arriver fused MoE finalize](<../moe/last-arriver-fused-moe-finalize.md>)
- [Fused residual add + RMSNorm](<./fused-residual-add-rmsnorm.md>)
- [Producer kernels emit the next GEMV's quantized activations](<./producer-epilogue-activation-quant.md>)
- [Async/PDL race bug classes that pass weak judges](<../low-level-gpu/async-pdl-race-bug-classes.md>)
- [PDL trigger and wait placement rules](<./pdl-trigger-wait-placement.md>)
- [Matching the reference engine's rounding points (SGLang/FA3/Marlin)](<../numerics/match-reference-rounding-points.md>)
- [Audit stock and upstream SGLang levers before patching (scheduler flags, upstream PRs)](<../methodology/audit-stock-sglang-levers.md>)

<!-- END GENERATED REFERENCES -->
