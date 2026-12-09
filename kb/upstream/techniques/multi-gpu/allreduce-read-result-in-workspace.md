---
id: allreduce-read-result-in-workspace
name: "Read-once all-reduce: consume the result in place from the custom all-reduce workspace"
category: multi-gpu
secondary_categories:
  - launch-fusion
summary: After SGLang's multicast two-shot custom all-reduce, skip the copy from the pull workspace
  to a fresh tensor and hand the consumer a view of the workspace, which is safe when the consumer
  reads it before this group's next pull all-reduce barrier.
hardware:
  - 8x H200 SXM (sm_90a) NVLink/NVSwitch node
hardware_features:
  - NVLink multicast st.multimem (NVLS)
  - custom all-reduce pull workspace
  - all-ranks barrier at kernel end
  - stream ordering
model_features:
  - o_proj all-reduce followed by a fused post-attention norm that writes new tensors
  - MoE output all-reduce followed by the post-expert projection
models:
  - Muse Spark Open 816B-A42B NVFP4 + DFlash2 drafter
bottleneck: latency/launch
related:
  - nvls-multimem-collectives
  - custom-allreduce-size-threshold-tuning
  - fused-allreduce-residual-rmsnorm
  - flag-in-data-small-allreduce-ll-lamport
  - symmetric-memory-epoch-flag-barriers
  - gemm-epilogue-writes-into-peer-comm-buffers
projects:
  - project: muse-serving
    status: default
    date: 2026-11-14
    result: Local cycle p50 -0.59% / -1.54% / -1.41% / -1.19% at 1 / 4 / 16 / 32 users vs speed3 (Lium
      8x H200), bit-identical, peak 131.20 vs 131.23 GB; kept through next5f to next5l (official
      2.679x)
lineage:
  origin: Original to the Muse serving team (Dev D, assigned by the Supervisor). The notes cite no
    outside source; the reasoning is a lifetime argument about SGLang's own custom all-reduce v2
    workspace.
  credit:
    - Dev D (Muse serving)
    - Muse Supervisor (assignment)
    - SGLang custom all-reduce v2 authors (the kernel it modifies)
  confidence: medium
  source_urls: []
---

## What it does

SGLang's custom all-reduce v2 multicast two-shot kernel reduces into a per-rank "pull" workspace and then the host
code copies that workspace into a newly allocated output tensor. During Muse Spark decode on 8x H200, that copy-out
cost 6.4 us (MoE all-reduce) plus 8.6 us (o_proj all-reduce) per layer at 32 users, 0.93 ms of a 29.3 ms decode
cycle. Read-once all-reduce returns a view of the workspace instead, so the consumer reads the reduced values where
they already are.

## How it works

The multicast two-shot kernel writes the reduced result with `st.multimem` into every rank's pull workspace and ends
on an all-ranks barrier. Two facts make a view safe:

1. No peer writes this rank's pull workspace again until this rank itself reaches the opening barrier of the group's
   next pull all-reduce.
2. This rank's own next copy-in to the workspace is stream-ordered after the consumer kernel.

So any consumer that finishes reading before the next pull all-reduce on the same group can read the workspace
directly. The pull workspace is used only by pull all-reduces; the gemm-allgather, the Muse all-gather and the fused
MoE finalize use the separate push workspace, so they do not interfere.

The change is 79 lines across 6 files:

- `custom_all_reduce.cuh`: a `keep_in_workspace` flag that skips the copy-out, multicast two-shot path only.
- `all_reduce.py` passes the flag through.
- `CustomAllReduceV2.custom_all_reduce_read_once` keeps its local pull workspace and returns the workspace view on the
  multicast path, otherwise falls back to the normal `custom_all_reduce`.
- `GroupCoordinator.all_reduce_read_once`: same dispatch as `all_reduce` up to the custom-AR branch, then the
  read-once call.
- `RowParallelLinear` gets `reduce_results_read_once`. The Muse o_proj sets it, because its consumer (the fused
  post-attention norm boundary) writes new tensors and does not hold the view. The MoE all-reduce reads once when the
  post-expert projection follows.

## Why it fits the hardware and the model

The trick only exists because NVLS multicast writes the final sum into every rank's workspace in one pass, leaving a
complete result in local memory. It pays at large decode batches, where the copied tensor is big enough that the
copy kernel shows up: the bound was -3.2% of the 32-user cycle (0.93 of 29.3 ms), -3.3% at 16 users (5.5 + 6.5 us
per layer, 0.74 of 22.8 ms), about -1.5% at 4 users (0.23 ms), and nothing at 1 user, where the small sizes use the
one-shot push algorithm and no multicast.

It needs a consumer that reads the result once and immediately. A tensor kept across the next all-reduce (a
residual saved for later, for example) would be overwritten.

## Results

- TP4 equality test on Lium (`tests/parallel/test_ar_read_once.py`, 1 passed in 44 s): the read-once result is
  bit-equal to `custom_all_reduce`, is the workspace view, and two read-once all-reduces in a row each match. World 4's
  graph table had to be widened to the multicast range for the test, because its stock table has no multicast range.
- 8x H200 (Lium) against the speed3 stack: cycle p50 -0.59% / -1.54% / -1.41% / -1.19% at 1 / 4 / 16 / 32 users,
  peak memory 131.20 vs 131.23 GB, bit-identical outputs, lifetime and agreement checks passed.
- Kept in next5f and every later build through next5l, which scored 2.679x stock officially on Nov 15.

## Tradeoffs and pitfalls

- The safety argument is about one group's pull workspace. If anything else ever writes that workspace between the
  all-reduce and the consumer (a second all-reduce on the same group, a new user of the pull buffer), the view becomes
  a race. Add the read-once call only at sites whose consumer is the very next reader.
- Build 2, skipping the copy-in too (o_proj writing its output straight into the workspace through `RowParallelLinear`'s
  `output_tensor`), was parked. That path goes through `UnquantizedLinearMethod.apply_into`, whose kernel choice
  differs from `apply`'s: `_bf16_gemm_dispatch_impl` has a Hopper GEMV branch that `apply_into` lacks and replaces with
  `torch.mm`, so outputs would no longer be bit-identical at every size. It was worth about 0.32 ms per 32-user cycle
  (3.2 + 2.0 us per layer).
- Test tables matter: a TP4 A/B on a world size whose graph table never selects multicast proves only that nothing
  broke, not the speedup.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [NVLink SHARP (NVLS) multimem collectives and fused NVLS epilogues](<./nvls-multimem-collectives.md>)
- [Custom all-reduce algorithm table tuned by message size (one-shot push, two-shot pull, multicast two-shot)](<./custom-allreduce-size-threshold-tuning.md>)
- [Fused one-shot all-reduce + residual + RMSNorm (+ quant, + MoE finalize)](<../launch-fusion/fused-allreduce-residual-rmsnorm.md>)
- [Flag-in-data small all-reduce (NCCL LL words, Lamport one-shot sentinel, barrier-free)](<./flag-in-data-small-allreduce-ll-lamport.md>)
- [Coarsened symmetric-memory barriers with per-peer staging slots and epoch-numbered flags](<./symmetric-memory-epoch-flag-barriers.md>)
- [GEMM epilogue stores straight into peer or all-reduce buffers](<./gemm-epilogue-writes-into-peer-comm-buffers.md>)

<!-- END GENERATED REFERENCES -->
