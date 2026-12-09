---
id: deltanet-spec-kernel-bounds-fix
name: Bounds checks in GDN speculative-decode kernels (vendored vLLM fix)
category: linear-attention-ssm
secondary_categories:
  - serving-system
  - speculative
summary: Mask the per-request state-index lookups that GDN and causal-conv speculative-decode
  kernels derive from the previous step's accepted-token count, so a zero, stale or oversized count
  falls into the invalid-state path instead of dereferencing a garbage state index and faulting the
  GPU.
hardware:
  - RTX 3090 (sm_86, 250 W cap)
  - any CUDA GPU
hardware_features: []
model_features:
  - Gated DeltaNet linear attention with per-draft-token recurrent state slots
  - short causal conv1d state
  - MTP speculative decoding
models:
  - Qwen3.8-27B (W4A16 AutoRound)
bottleneck: other
related:
  - snapshot-recurrent-state-rollback
  - replay-ssm-verify-rollback
  - speculative-state-in-prefix-cache
  - hybrid-kv-group-sizing-vllm
projects:
  - project: other:hyperqwen
    status: default
    date: 2026-11-05
    result: Removes the illegal memory access HyperQwen hit with several concurrent MTP requests on one
      RTX 3090; no speed effect claimed
lineage:
  origin: "vLLM PR #50021 (open upstream at the time of the backport), vendored into syv-ai's
    HyperQwen patch set against vLLM 0.33.0"
  credit:
    - "vLLM contributors (PR #50021)"
    - syv-ai (HyperQwen)
  confidence: high
  source_urls:
    - https://github.com/syv-ai/HyperQwen
    - https://github.com/vllm-project/vllm/pull/50021
---

## What it does

In vLLM's speculative decoding for hybrid models, each request keeps one recurrent-state slot (and one conv-state
window) per verified position, so that after verification the next step can start from the state at the last
accepted token. The kernels find that starting state with an index derived from the *previous* step's
`num_accepted_tokens`: `i_t = num_accepted_tokens - 1` selects a column of the request's row in
`ssm_state_indices`, and the value found there is used as a state index into the state pool.

Nothing bounded `i_t`. A zero accepted count gives `i_t = -1`, a read before the request's row (and before the
tensor for request 0). A stale or too-large count reads past the row. The existing guard only rejects state
indices `<= 0` (the null block), so a garbage *positive* int32 read out of bounds flows into
`h0 + state_idx * stride` and is dereferenced, which faults the SM. HyperQwen saw this as an illegal memory access
when several MTP requests ran concurrently. vLLM PR [#50021](<https://github.com/vllm-project/vllm/pull/50021>) adds the bounds checks; HyperQwen vendors it as
`patches/vllm-pr50021-gdn-spec-bounds.patch`.

## How it works

The patch touches four Triton kernels:

| File | Check added |
|---|---|
| `model_executor/layers/mamba/ops/causal_conv1d.py` | `num_accepted` must satisfy `1 <= num_accepted <= max_seqlen`, where `max_seqlen` is the launch-wide `max_query_len` (the spec-decode state row width, draft tokens + 1). Otherwise the kernel stores zeros to the request's conv outputs and returns. |
| `model_executor/layers/mamba/ops/mamba_ssm.py` | `init_token_idx < stride_state_indices_batch` (the row stride, elements per batch row); an invalid index writes zeros and returns before the pointer is advanced by `init_token_idx`. |
| `third_party/flash_linear_attention/ops/fused_recurrent.py` | The `ssm_state_indices` load is masked with `(i_t >= 0) & (i_t < stride_indices_seq)` and `other=0`, so an out-of-row read becomes the null block and takes the existing invalid-state path, which now also writes zeros instead of leaving the output uninitialized. |
| `third_party/flash_linear_attention/ops/fused_sigmoid_gating.py` | Same masked load as `fused_recurrent.py`; the invalid path also returns before the later `final_state_idx` load. |

The general rule: any index the kernel reads out of a host-built table using a count from a previous step must be
masked to the table's row before use, and the invalid branch must write defined outputs.

## Why it fits the hardware and the model

This is a correctness fix, not a speed trick. It matters for any hybrid (GDN or Mamba) model served with
speculative decoding where the number of verified tokens can change between steps: dynamic draft length,
grammar-trimmed drafts, or async scheduling. Attention-only models do not keep per-position recurrent state and do
not have this lookup.

## Results

No speed change is claimed. HyperQwen's docs list it under "tuned flags that are easy to get wrong": the patch
removed the illegal memory access with several concurrent MTP requests on Qwen3.8-27B (W4A16 AutoRound) on an RTX
3090.

## Tradeoffs and pitfalls

- **Which bound.** The conv bound must be the state row width (the launch's `max_query_len`), not the request's
  own query length. `num_accepted` is the previous step's count, which can exceed this step's query length. An
  earlier snapshot of the fix compared against the query length: a step that verified fewer tokens than the previous
  step accepted (which happens when a tool-call grammar trims drafts and async scheduling is off) got a zeroed conv
  output on every GDN layer for that step. HyperQwen tracked that as its issue #320 and moved to the PR head
  `ace8eb7d6`. That bug fails silently: no crash, just wrong outputs for one step.
- **Which stride.** In `mamba_ssm.py` the bound is `stride(0)` of the `[batch, T]` index tensor (elements per row,
  equal to T when contiguous). `stride(1)` is 1 there and would reject every accepted count above 1.
- **Zero output is a fallback, not a recovery.** The guard turns a crash into zeros for that request's step. It is
  correct only for truly invalid entries (padding rows, the null block). If a valid request ever lands there, the
  model quietly degrades, so log or assert on it in a custom engine.
- The patch header says it retires when the vLLM pin carries [#50021](<https://github.com/vllm-project/vllm/pull/50021>).
- Lesson for hand-written engines (q4x, qfnx, q38x use ReplaySSM or snapshot rollback with an `n_keep` count):
  validate `n_keep` against `[1, T]` before indexing per-token snapshots or replay rows.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)
- [\[Bugfix\] Bound accepted-token state lookups in GDN/KDA spec decode](<https://github.com/vllm-project/vllm/pull/50021>)

## Related techniques

- [Snapshot-based recurrent/conv state rollback after rejected drafts](<./snapshot-recurrent-state-rollback.md>)
- [ReplaySSM: read-only recurrent state during verify, replay accepted tokens](<./replay-ssm-verify-rollback.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<../kv-cache/speculative-state-in-prefix-cache.md>)
- [Hybrid-model KV group sizing that does not pad target layers to the drafter's bucket](<../kv-cache/hybrid-kv-group-sizing-vllm.md>)

<!-- END GENERATED REFERENCES -->
