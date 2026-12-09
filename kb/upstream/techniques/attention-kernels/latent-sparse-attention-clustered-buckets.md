---
id: latent-sparse-attention-clustered-buckets
name: Latent Sparse Attention with clustered buckets in a learned index space
category: attention-kernels
secondary_categories:
  - kv-cache
  - model-specific
summary: "Each query attends to a fixed budget of keys whatever the context: 4 sinks, the last 512
  keys, and the keys of the 1,024 buckets whose centroid best matches the query's index query in a
  learned 64-dim space (Ward clustering of distilled key projections); exact below 4,612 tokens, a
  prefill win only past ~100k tokens on a 24 GB card."
hardware:
  - RTX 3090 (sm_86, 250 W cap)
hardware_features:
  - Triton kernels
  - radix-select top-k
  - FULL CUDA graph capture of decode
model_features:
  - 16 full-attention layers (of 64) in Qwen3.8-27B
  - GQA 6 query heads per group
  - 4 KV heads
  - 192 position-free + 64 rotated dims per head
  - int8 per-token-head KV cache
models:
  - Qwen3.8-27B (W4A16 AutoRound)
bottleneck: compute
related:
  - qwen-sparse-attention-qsa
  - sparse-indexer-topk-selection
  - sparse-indexer-tensor-core-scoring
  - sparse-attention-tensor-core-prefill
  - paged-int8-kv-attention-vllm-plugin
  - int8-per-token-head-kv-cache
  - split-kv-flash-decoding
projects:
  - project: other:hyperqwen
    status: opt-in
    date: 2026-11-03
    result: "RTX 3090 @250 W, vLLM 0.32.0, one cold request per point: TTFT at 136,667 tokens 196.4 ->
      170.6 s (-13%), at 31,331 tokens 30.7 -> 36.4 s (+19% slower); decode within noise (88.0 vs
      85.2 tok/s at 137k); RULER-style retrieval equal to dense"
lineage:
  origin: Latent Sparse Attention (Kubicek et al., Prefrontal-AI), the paper's D-LSA (Flat) design and
    its distilled Qwen3.8-27B map; upstream ships it as an SGLang plugin. HyperQwen (syv-ai) ported
    it to vLLM. Not original to the project's projects.
  credit:
    - Kubicek et al. (Prefrontal-AI)
    - syv-ai (HyperQwen)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2610.42147
    - https://github.com/Prefrontal-AI/latent-sparse-attention
    - https://github.com/syv-ai/HyperQwen
---

## What it does

Dense attention reads every key, so prefill cost grows quadratically with context and decode cost linearly. LSA
reads a fixed budget per query:

- the first 4 keys (attention sinks) and the last 512 keys (a local window);
- up to 4,096 more: the keys of the 1,024 buckets whose centroid scores best against the query's index query.

Buckets are formed by clustering keys in a learned 64-dim index space. Attention itself is unchanged (same q, k, v,
scale and softmax), only over the selected keys. Below 4 + 512 + 4,096 = 4,612 tokens of context the budget covers
everything and the result is exact.

## How it works

**Index space.** A distilled map per layer, `W_K` of shape `[768, 64]`, projects each key into 64 dims; the 768
inputs are the four KV heads' 192 position-free dims (past the 64 rotated dims) side by side. Index keys are unit
normalized. A query's index query is the sum of its group's six query heads, projected through `W_Q`.

**Buckets.** Every closed block of 512 keys is pooled in fours (128 pooled points) and merged by Ward clustering
into 64 buckets of about 8 keys each, at most 16. Defaults are the paper's Qwen3.8-27B `lsa_flat` configuration:
`top_k` 4096, `top_p` 1024 buckets, window 512, sink 4, pools of 4, buckets of 8 capped at 16, index dim 64.

**Read path.** Bucket scores (Triton), an exact top-1,024 by radix select (ties to the lower bucket, matching the
reference's stable sort), expansion of the picked buckets straight to physical KV slots best bucket first, and a
FlashAttention-style online-softmax kernel over the slot list, split-KV for decode. INT8 per-token scales fold into
the logit and the probability, which is exact. Decode is capturable in a FULL CUDA graph (static shapes, no host
sync); prefill runs eager.

**vLLM integration (HyperQwen).** The plugin registers as `--attention-backend CUSTOM` only with `LSA=1` and
extends the existing int8 backend (pthfa) when present, else vLLM's Triton backend, so the cache layout, KV writer
and dense reads are unchanged. Index keys are written beside the KV cache in `do_kv_cache_update`, in a table paged
by the same slot ids; bucket j of the block at position b lives in row `slot(b + 8j) / 8`, so the allocator, prefix
caching and preemption carry the index with the KV pages for free. A prefill chunk buckets the blocks it closes
before its own queries select. A block closed by decode tokens, which may be rejected drafts, is bucketed by the next
step's metadata builder once they are accepted; until then the query's dense tail reaches down to the last bucketed
boundary, so nothing goes unread (the read is a superset of the paper's for at most one step). The MTP drafter's
attention layer is not in the map and stays dense.

## Why it fits the hardware and the model

Qwen3.8-27B has only 16 full-attention layers (the rest are Gated DeltaNet), so LSA can only speed up that part.
On a 24 GB card the contexts that fit (up to ~150k) are far below the 1M-10M tokens where the paper measures its
speedups (on H200). Prefill wins from ~100k because the dense prefill is quadratic and LSA reads ~4,612 keys per
query; below that, the gather-per-query read is slower than the dense kernel. Decode does not move because the step
is dominated by the int4 GEMMs either way.

## Results

RTX 3090 at 250 W, vLLM 0.32.0, `SPEC=mtp CTX=long`, dense = shipped `PTH_FA=1` arm at GPU_UTIL 0.93, LSA = same
int8 cache with `LSA=1` at 0.91, one cold request per point, 512 greedy tokens, 2026-11-03:

| Context | TTFT dense | TTFT LSA | Decode dense | Decode LSA |
|---|---|---|---|---|
| 31,331 | 30.7 s | 36.4 s | 105.6 tok/s | 101.0 tok/s |
| 62,779 | 70.3 s | 75.4 s | 88.0 | 106.8 |
| 98,722 | 126.1 s | 121.2 s | 92.0 | 92.8 |
| 136,667 | 196.4 s | 170.6 s (-13%) | 88.0 | 85.2 |

At 137k the 16 layers' dense verify read costs ~10 ms of a 30 ms step and LSA's read ~2.8 ms (graph replay per
layer: index query 16 us, scores 14, top-p 33, expansion 6, attention 86 us), but over 1,500 tokens both arms ran
~91 tok/s. The 63k decode row is mostly MTP acceptance differing with the generated text. Accuracy matched dense on
everything measured: RULER-style multi-key retrieval (8 keys, `tests/ruler_mk.py`) 8/8 at 47-56k and 6/6 at
96-109k for both arms on identical questions, and the passcode needle at 100k at 10/50/90% depth.

Verification (`tests/check_core.py`, GPU): Ward partitions bit-identical to the upstream CPU reference, selection
identical to `lsa.core.reference.read` for every query, the top-p kernel equal to a stable sort, the sparse read
within 1.2e-3 of the upstream `topk_attention` on BF16 and INT8 caches, and equal to dense causal attention when
the budget covers the context.

## Tradeoffs and pitfalls

- Index tables take ~7% of the KV pool (2.4 KB per token over 16 layers against 33 KB of int8 KV), so `GPU_UTIL`
  drops by 0.02 with `LSA=1`.
- Slower below ~100k tokens (+19% TTFT at 31k): only turn it on for long prompts.
- The map is per checkpoint: Qwen3.8-27B only; another model needs its own distilled map (upstream `lsa distill`).
- Restricted to `SPEC=mtp CTX=long`, single GPU (no TP or DCP split of the KV heads), int8_per_token_head or BF16
  KV; refused with `PTH_FA=1`, `FA2_FP8KV=1` or a KV offload tier.
- Speculation interacts with clustering: never bucket a block that contains unaccepted draft tokens; read the
  un-bucketed tail densely.
- Only the flat design is ported; D-LSA Tree and N-LSA are not.
- Without the boot log line `LSA armed: D-LSA flat on pth_flash_attn ...` the server silently runs dense attention.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [Latent Sparse Attention: Towards Subquadratic Ultra-Long Context Attention](<https://arxiv.org/abs/2610.42147>)
- [Prefrontal-AI/latent-sparse-attention](<https://github.com/Prefrontal-AI/latent-sparse-attention>)
- [syv-ai/HyperQwen](<https://github.com/syv-ai/HyperQwen>)

## Related techniques

- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Sparse-attention indexer scoring on tensor cores](<./sparse-indexer-tensor-core-scoring.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [Paged INT8 per-token-head KV attention read directly as a vLLM custom backend](<./paged-int8-kv-attention-vllm-plugin.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<../kv-cache/int8-per-token-head-kv-cache.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)

<!-- END GENERATED REFERENCES -->
