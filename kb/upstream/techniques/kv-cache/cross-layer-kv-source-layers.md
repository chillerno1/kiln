---
id: cross-layer-kv-source-layers
name: Store compressed KV only at the model's KV-source layers
category: kv-cache
secondary_categories:
  - model-specific
summary: DeepSeek V4.1 shares compressed KV across layers, so only the few layers the checkpoint
  lists as KV sources produce and store compressed rows and every later layer reads them; caching
  only those layers cut volta's per-token KV to 3.2 KB per session in bf16 and ~0.9 KB with exact
  FP4 packing.
hardware:
  - V100-SXM2-32GB (sm_70)
  - 8x V100
hardware_features: []
model_features:
  - cross-layer shared compressed KV (kv_source_layer_ids)
  - separate indexer source layers (index_source_layer_ids)
  - 128-token sliding window
  - 2:1 / 4:1 KV compressor
  - sparse indexer top-k over compressed rows
models:
  - DeepSeek-V4.1-Flash-1017
bottleneck: VRAM capacity
related:
  - model-native-fp4-compressed-kv-storage
  - reference-engine-numerics-and-byte-accounting
  - sparse-indexer-topk-selection
  - multi-token-step-kv-window-ring-sizing
  - compressed-window-kv-speculative-rewind
projects:
  - project: volta
    status: default
    date: 2026-10-21
    result: 3.2 KB per token per session in bf16; ~0.9 KB with packed FP4 rows (0.12 GB at 128K, 0.23 GB
      at 256K per session), KL 0.1287 vs 0.1273
lineage:
  origin: "DeepSeek V4.1 architecture: the official inference/model.py and config declare which layers
    produce the shared compressed KV. Allocating cache only for those layers is the straightforward
    consequence, implemented in volta."
  credit:
    - DeepSeek (model architecture)
    - project contributors (volta sessions)
  confidence: high
  source_urls:
    - https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py
---

## What it does

DeepSeek V4.1 Flash compresses attention KV (pooling rows 2:1 or 4:1 through a learned compressor) and also shares
that compressed KV between layers: a few layers produce it, and the layers after each producer attend over the
producer's rows instead of computing their own. The checkpoint config names the producers
(`kv_source_layer_ids`) and, separately, the layers that run the sparse indexer (`index_source_layer_ids`).
An engine that allocates a compressed cache for every compressed layer wastes most of it. volta allocates
compressed KV only for source layers, plus the per-session sliding-window state every layer needs.

## How it works

At load, volta's `core/src/model.rs` reads both id lists from the config. When building layers
(`engine/src/volta.rs` around line 1295) each layer gets `is_src = kv_sources.contains(layer_id)` and a capacity
`cap = max_ctx / ratio`. Only source layers own a compressed-KV buffer of `cap` rows; non-source compressed layers
hold a reference to their producer's buffer. In the forward pass (`volta.rs` ~1927) a layer computes
`(is_src, is_idx)`: a source layer runs the compressor and appends rows, an index-source layer also produces
indexer keys, and a pure reader skips both and runs attention over window + selected compressed rows. Reader
layers that are indexer sources but not KV sources run their indexer query work on the side stream while the main
stream does the q/kv projections.

The research subagent's description of the layer map (from model.py, not re-verified here): layers 0-1 and the
draft layers use the window only; layers 2-19 use 2:1 pooled KV produced at layers 2, 8 and 14 and reused by the
layers after each; layers 20-39 use per-token compressed KV produced once at layer 20; the indexer runs at layers
2, 8, 14, 20, 24, 28, 32 and 36, with 24-36 scoring inside layer 20's top-2,048 blocks. The engine also keeps
about 2.8 MB of per-session window state.

The volta design notes put it as: "Only 4 layers store compressed KV (the other compressed layers read theirs), so
a token costs 3.2 KB per session in bf16." volta then stored those rows exactly as the reference rounds them
(FP4 with an E4M3 scale per 16; indexer keys FP4 with an E8M0 scale per 32), which brought it to ~0.9 KB per token.

## Why it fits the hardware and the model

volta ran 8 sessions, one per V100-32GB, with 128K-256K contexts. On a 32 GB card next to sharded weights, KV for
every compressed layer would limit context or sessions. The trick has no cost at all when the model was trained
with shared KV: reader layers never had their own compressed rows. It does not apply to models without
cross-layer sharing; treating ordinary layers this way would be an approximation (cross-layer KV reuse), not an
exact layout.

## Results

| Project | Conditions | Result |
|---|---|---|
| volta (`[revision omitted]` and the 2026-10-22 long-context work) | DeepSeek-V4.1-Flash, 8x V100-SXM2-32GB | 3.2 KB per token per session in bf16 for the 4 source layers |
| volta | same, with exact packed FP4 rows (`vstore_fp4_rows`) | ~0.9 KB per token: 0.12 GB at 128K and 0.23 GB at 256K per session; KL 0.1287 vs 0.1273 unpacked |
| volta (DESIGN.md memory budget table) | native FP4 layout, 4 attention groups | 890 B per token of compressed KV; ~3.5 GB per GPU holds ~16M tokens |
| volta | 8 sessions, one per GPU, code, drafts on | 64K prompts: 2,490 tok/s total prefill, 71 tok/s decode per session |

Attention cost per decoded token does not grow with context (window + top-512 compressed rows), but the indexer
scans every compressed key: at 40K context it took 99 ms of a 294 ms prefill step until volta moved it to tensor
cores (`vindexer_mma`, 5.7x faster).

## Tradeoffs and pitfalls

- KV source ids and indexer source ids are different lists. Allocating indexer keys only at KV sources (or the
  reverse) silently breaks the layers that index without producing KV.
- Window state is still per layer and per session; the saving is only on the compressed rows.
- The packed-FP4 step is exact only because the reference itself rounds those rows to FP4; a model whose
  reference keeps compressed KV in bf16 would lose accuracy from the same packing.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [deepseek-ai/DeepSeek-V4.1-Flash-1017](<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py>)

## Related techniques

- [Exact packed FP4 storage of model-native compressed KV rows and indexer keys](<./model-native-fp4-compressed-kv-storage.md>)
- [Study the model vendor's reference engine for exact numerics, KV formats and per-token byte/FLOP accounting](<../methodology/reference-engine-numerics-and-byte-accounting.md>)
- [GPU top-k selection for the sparse-attention indexer](<../attention-kernels/sparse-indexer-topk-selection.md>)
- [Window ring with spare rows and whole-group compressor state for multi-token steps](<./multi-token-step-kv-window-ring-sizing.md>)
- [In-place rewind of windowed/compressed attention state after verify](<./compressed-window-kv-speculative-rewind.md>)

<!-- END GENERATED REFERENCES -->
