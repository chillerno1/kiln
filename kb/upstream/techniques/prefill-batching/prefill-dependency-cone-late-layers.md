---
id: prefill-dependency-cone-late-layers
name: "Prefill dependency cone: run late layers only on positions still attended to"
category: prefill-batching
secondary_categories:
  - model-specific
  - attention-kernels
summary: When late layers only attend through a short sliding window plus compressed rows written by
  earlier layers, prefill runs the early layers on every prompt token but each late layer only on
  the tail of positions that the last token and future decode steps can still reach; for
  DeepSeek-V4.1-Flash, dsx runs layers 21-39 only on the last (40-1-L) x 128 tokens, about halving
  layer work on long prompts.
hardware:
  - RTX 3090 (sm_86)
  - i7-12700K + 128 GB DDR4-3200
  - MI325X (gfx942)
  - 8x V100-SXM2-32GB (planned)
hardware_features: []
model_features:
  - candidate_source_layer 20 selects compressed candidates for later layers
  - 128-token sliding window in decoder layers plus top-512 compressed rows via indexer
  - 40 layers split as 'encoder' 0-20 and 'decoder' 21-39 (dsx naming)
  - only early layers write compressed KV
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: compute
related:
  - looped-recurrent-depth-inference
  - layer-major-whole-prompt-moe-prefill
  - large-prefill-chunk-size
  - prefill-consumed-rows-only-output
  - sparse-indexer-topk-selection
  - engram-prefill-chunk-dedup-and-prefetch
  - prefill-expert-streaming-staging-buffers
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: not isolated; part of the set that took 8K prefill 478 -> 508 tok/s (2x RTX 3090);
      final-chunk plan bug fixed in 9be924f
  - project: volta
    status: planned
    date: 2026-10-21
    result: design estimate ~16 GFLOP/token, ~10-20K tok/s prefill across 8 V100s; unmeasured
lineage:
  origin: Derived in dsx from the attention structure in DeepSeek's reference model.py (design the
    tested revision, 'encoder-only prefill'). DeepSeek's DeepInfer and vLLM's DeepSeek-V4.1
    decoder_replay_layers.py implement a 'bounded replay' version that runs layers 20-39 on roughly
    the last 140 prompt tokens.
  credit:
    - dsx (project contributors engine sessions)
    - DeepSeek (DeepInfer)
    - vLLM project
  confidence: high
  source_urls:
    - https://github.com/deepseek-ai/DeepInfer
    - https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v41/decoder_replay_layers.py
---

## What it does

Prefill normally runs every layer on every prompt token. In DeepSeek-V4.1-Flash, that is wasted for the second half
of the model. Layers 0-20 (dsx calls them the encoder) write the compressed KV and indexer caches that every later
token reads. Layers 21-39 (the decoder) attend only through a 128-token sliding window plus up to 512 compressed rows
chosen by the indexer among candidates picked at layer 20. Their outputs at early prompt positions are never read by
anything after the prompt. So prefill runs layers 0-20 on all tokens and each decoder layer only on the tail of
positions that the final token and later decode windows can still reach, the dependency cone.

## How it works

The cone size follows from the window. For the final token to be right at decoder layer 39, layer 39 needs its
window: the last 128 positions' outputs from layer 38. For each of those, layer 38 needs its own window, one window
further back, and so on. Decoder visit `v` (layer `L`) therefore needs the last `(n_visits - v) x W` positions, with
`W = 128`. In dsx's `prefill_layers`:

```rust
let rows_at = |vi, li| if li <= c.cand_layer || all_logits { tn } else { tn.min((nv - vi) * w) };
for vi in 0..nv {
    let (li, pass) = self.visit(vi);
    let enc = li <= c.cand_layer;           // layers 0..=20 see every token
    if !enc && !last { break; }             // earlier chunks skip the decoder half
    let n = rows_at(vi, li);
    let r0 = tn - n;                        // run this layer on rows r0..tn only
    ...
}
```

At layer 21 that is 19 x 128 = 2,432 tokens, shrinking by 128 per layer. Rules that make it work:

- Only the final chunk of a prompt runs decoder layers at all; earlier chunks stop after layer 20.
- The chunk planner makes the final chunk hold the whole cone (2,432 tokens) or the whole prompt, so the cone never
  straddles a chunk boundary.
- Evaluation that needs logits at every position (`all_logits`) disables the cone.
- With the looped adapter, core layers are visited once per pass; the extra visits enlarge the cone (chunk at least
  3,968 tokens at 2 passes against 2,432 stock), and `gpumodel.rs` warns when `--chunk` is smaller.

DeepInfer and vLLM's `decoder_replay_layers.py` use a smaller tail, running layers 20-39 on roughly the last 140
prompt tokens on the grounds that the decoder layers' long-range KV comes from layer 20's input. The dsx review
called that an approximation of the exact set. We did not resolve which reading of the model is right; if the
decoder layers' window KV really is produced once at layer 20, the 140-token tail is exact and dsx's cone is
conservative.

## Why it fits the hardware and the model

It is purely a model property: it needs late layers whose receptive field over the prompt is bounded (sliding window)
and whose long-range state is written by earlier layers. Most dense transformers do not qualify. On dsx's
offloaded-MoE box it removes compute and, more importantly, expert streaming for half the layers on all but the
last chunk. On compute-bound prefill (Volta's V100 plan) it roughly halves FLOPs per token.

## Results

| Project | Result | Conditions |
|---|---|---|
| dsx | not measured alone; dsx prefill was 300-508 tok/s across that period; in the change set "decoder layers only on tokens later positions can attend to; tensor-core attention; experts streamed through 4 staging buffers; other GPUs compute their own experts": 8K prefill 478 -> 508 tok/s | 2x RTX 3090 + i7-12700K, docs/techniques.md |
| Volta | planned only: ~16 GFLOP per token with bounded replay; ~10-20K tok/s prefill at ~50 TFLOPS effective per card | 8x V100, design estimate |

## Tradeoffs and pitfalls

- The final chunk must cover the whole cone. Before 9be924f the planner made 1-token chunks once a prompt was past
  `total - cone`; the fix makes the final chunk take any remainder shorter than the cone.
- Anything that needs hidden states or logits at earlier positions (perplexity eval, prompt logprobs, speculative
  drafter taps over the prompt) must turn the cone off or widen it.
- Changes to the layer schedule (the loop adapter) change the cone; recompute it from the visit list instead of
  hard-coding 2,432.
- It is exact only as far as the attention masks are understood; see the open question above about the 140-token
  version.
- Volta listed it but never built it; its engine prefills through the full multi-token step.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepInfer](<https://github.com/deepseek-ai/DeepInfer>)
- [vllm-project/vllm](<https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v41/decoder_replay_layers.py>)

## Related techniques

- [Looped recurrent-depth inference (repeat a middle layer block T times)](<../model-specific/looped-recurrent-depth-inference.md>)
- [Layer-major whole-prompt MoE prefill](<./layer-major-whole-prompt-moe-prefill.md>)
- [Larger prefill chunks to amortize per-chunk costs](<./large-prefill-chunk-size.md>)
- [Compute final layer and LM head only for consumed prefill rows](<./prefill-consumed-rows-only-output.md>)
- [GPU top-k selection for the sparse-attention indexer](<../attention-kernels/sparse-indexer-topk-selection.md>)
- [Engram prefill: per-chunk row dedup and chunk-start prefetch](<../model-specific/engram-prefill-chunk-dedup-and-prefetch.md>)
- [Prefill expert streaming from host RAM through rotating VRAM staging buffers](<./prefill-expert-streaming-staging-buffers.md>)

<!-- END GENERATED REFERENCES -->
