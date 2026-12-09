---
id: sparse-indexer-reuse-across-draft-steps
name: Reuse sparse-attention indexer selections across MTP draft steps
category: attention-kernels
secondary_categories:
  - speculative
summary: "When an MTP head drafts several tokens in a row, compute the sparse-attention indexer's
  top-k block selection once at the first draft step and reuse it for the following steps instead of
  re-scoring every pooled key block each iteration; vLLM's Qwen4 recipe turns this on
  (index_share_for_mtp_iteration: true), and q4x recorded it as a plan, unbuilt and unmeasured."
hardware:
  - any CUDA GPU
hardware_features: []
model_features:
  - QSA sparse attention indexer (top-512 of 4-token pooled key blocks)
  - MTP head drafting multiple steps
models:
  - Qwen4-35B-A3B
bottleneck: latency/launch
related:
  - sparse-indexer-tensor-core-scoring
  - sparse-indexer-topk-selection
  - qwen-sparse-attention-qsa
  - sparse-attention-tensor-core-prefill
  - cuda-graph-draft-loop
  - cooperative-single-launch-draft-steps
projects:
  - project: q4x
    status: planned
    date: 2026-12-03
    result: unmeasured
lineage:
  origin: "vLLM's Qwen4-35B-A3B recipe, which enables index_share_for_mtp_iteration: true in the model
    config. Not original to the project's projects."
  credit:
    - vLLM project
  confidence: high
  source_urls:
    - https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.md
---

## What it does

Qwen4's QSA layers pick, for each query, the top 512 pooled key blocks (4 tokens each) with a small 4-head MQA
indexer, then run attention only over those blocks. With MTP drafting several tokens per step, the draft positions
are consecutive and share almost all of their context, so their block selections overlap heavily. Index sharing
reuses the selection computed at the first draft iteration for the later iterations, skipping their indexer
scoring and top-k.

## How it works

As described in vLLM's recipe, the model config flag `index_share_for_mtp_iteration: true` makes the MTP draft loop
keep the sparse indexer's top-k block list from its first iteration and pass it to the attention of subsequent
iterations. The q4x notes record only the flag and its purpose; neither the vLLM implementation details nor a q4x
design were written down.

A re-implementation would look like this (not built or verified in our projects): on draft step 1, run the
indexer score and top-k for the draft position and store the selected block ids; on steps 2..d, skip the indexer and
attend over the stored blocks plus the window, which still contains the newly drafted tokens. The verify pass on
the target model runs its own indexer, so drafted-token quality is the only thing at stake.

## Why it fits the hardware and the model

The indexer scans every pooled key block, so its cost grows with context while sparse attention itself is fixed at
512 blocks. At long context the per-step indexer is a large share of a draft step: Volta measured the
DeepSeek-style CUDA-core indexer at 99 of a 294 ms prefill step at 40K context, and qfnx cut its own indexer from
0.65 to 0.07 ms only by moving it to tensor cores. Each skipped indexer pass in the draft loop saves one full scan.
Draft positions differ by one token, which changes at most the newest block, so the selection is a good
approximation. It would matter less at short context, where the indexer is cheap or the layer runs dense.

## Results

None. q4x recorded the idea in its blueprint on 2026-12-03 next to its MTP depth plan (native MTP greedy acceptance
from Unsloth and vLLM: ~89% at depth 1, ~68% at depth 2, the MTP optimum, ~48-51% at depth 3) and has not built it. q4x's native MTP runs
the Qwen4 layer-40 full-attention MoE drafter; whether that layer uses the QSA indexer in q4x is not recorded.

## Tradeoffs and pitfalls

- The reused selection is stale by up to d-1 tokens. Any acceptance loss shows up only in tokens per step, so
  measure acceptance with and without sharing at the target draft depth before keeping it.
- Only the draft path may share. The target verify must compute its own selection, or outputs change.
- At depth 1 there is nothing to share; the saving scales with draft depth, and the research notes (from Unsloth
  and vLLM, not measured in q4x) put the MTP optimum at depth 2, so the saving there is one indexer pass per step.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Qwen/Qwen4-35B-A3B — vLLM serving recipe](<https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B.md>)

## Related techniques

- [Sparse-attention indexer scoring on tensor cores](<./sparse-indexer-tensor-core-scoring.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [CUDA-graph the draft model / MTP draft loop](<../speculative/cuda-graph-draft-loop.md>)
- [Single cooperative launch for all draft steps with atomic cross-SM argmax](<../launch-fusion/cooperative-single-launch-draft-steps.md>)

<!-- END GENERATED REFERENCES -->
