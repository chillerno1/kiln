---
id: slot-slab-batched-decode
name: Slot-slab batched decode through the prompt path's many-token kernels
category: prefill-batching
secondary_categories:
  - kv-cache
  - serving-system
summary: Decode one token from each of up to 256 independent sequences per step by running the batch
  through the prompt path's many-token kernels unchanged and giving only the position- and
  state-dependent kernels batch variants, which read a per-token position and slot and index
  per-slot state slabs at a fixed stride.
hardware:
  - MI325X (gfx942)
hardware_features:
  - HIP graphs
  - wave64 block reductions
model_features:
  - 128-token sliding-window KV ring per layer
  - compressed KV and indexer keys on a few KV-source layers
  - ratio-2 compressor state
  - sparse indexer top-k
  - MoE top-6 of 384
models:
  - DeepSeek-V4.1-Flash-1017 (dsx-mxfp4 export)
bottleneck: memory bandwidth
related:
  - flat-token-budget-continuous-batching
  - slots-vs-context-capacity-trade
  - model-native-fp4-compressed-kv-storage
  - cross-layer-kv-source-layers
  - multi-token-step-kv-window-ring-sizing
  - unique-expert-dedup-token-grouping
  - cuda-graph-per-decode-step-shape
  - cuda-graph-lifetime-safety-rules
  - prefill-cadence-vs-decode-latency
projects:
  - project: dsx
    status: default
    date: 2026-10-23
    result: "one MI325X: 8 sessions at 256K 15.6 ms per step (64 tok/s each, 2.3x the byte floor); 64
      sessions at 256K 52.3 ms (1,223 tok/s total); 128 sessions at 228K 76.4 ms (1,676 tok/s
      total); single session 8.66-8.95 ms"
lineage:
  origin: Original to dsx-amd (Codex and Claude sessions for the project team on MI325X rentals,
    2026-10-23); the runner goal was 'a Volta / pocket-engine style batched inference runner', so
    the continuous-batching shape comes from the project's Volta and pocket-engine work rather than
    an outside source.
  credit:
    - the project team
    - dsx-amd agent sessions
  confidence: high
  source_urls: []
---

## What it does

A single-sequence engine already has kernels that process many tokens at once: the prompt (prefill) path runs norms,
hyper-connection mixes, dense GEMMs, routing and grouped experts over a chunk of T tokens. A batched decode step is
also T tokens, one from each of T sessions, so most of those kernels can take the batch unchanged. What the prompt
kernels get wrong is anything that assumes one sequence: positions `p0 + t`, one sliding-window ring, one compressed
cache, one compressor state. dsx-amd keeps the prompt kernels and writes batch variants only for those, which made a
continuous-batching runner on one MI325X a matter of a scheduler, memory planning and a dozen kernels instead of a
second forward pass.

## How it works

**Per-slot state in slabs.** A batch has `slots` sessions ("slots") and a context per slot. Every state buffer is a
slab of per-slot regions at a fixed stride:

- per layer, a window ring `[S][SRING][HD]` in bf16;
- per KV-source layer, the compressed KV rows `[S][rows][CROW_B]` and the indexer keys `[S][rows][IROW_B]` as packed
  FP4 (rows = ctx / ratio + 1), and the ratio-2 compressor state `[S][2][2][HD]` in f32.

`Batch::state_bytes` gives the device bytes of that state up front, so the planner can trade slots against context
against resident experts before allocating.

**Two small per-token tables.** Each step uploads `bpos[t]` (token t's position in its own sequence) and `bslot[t]`
(its slot). The batch kernels in `batch.h` read them:

- `rope_b` applies RoPE at each token's own position.
- `kv_b` normalizes, ropes and FP8-rounds the token's window KV row and writes it into its slot's ring at
  `pos % SRING` first, so attention can read the window straight from the ring, including the new row.
- `comp_b` runs the compressor and indexer-key projection for one token of its own sequence per block, taking the
  previous position's latent from the slot's compressor state and writing packed FP4 rows into the slot's caches.
- `iscore_b`, `itopk_b`, `icand_b` score, select and expand indexer candidates per token over that token's slot, with
  `n = (pos + 1) / ratio` rows visible.
- `attn_b` (one block per token) or the split variants `attn_bs` / `attn_bs_fine` (block per token and split, partials
  merged with the sink by `attn_merge_b`) attend over the slot's ring rows and its compressed rows; `attn_out_b` or the
  fused `attn_merge_out_b` applies the inverse RoPE at each token's position and the FP8 rounding for `wo_a`.
- `argmax_b` picks each row's greedy token (ties to the lowest index); sampled rows use the GPU sampler or the host.

Everything else (dense products, router, shared expert, grouped routed experts, which dedup experts across the batch's
(token, pick) pairs, up to 2,048 per step) is the prompt path's code with T = batch size.

**Filling a slot.** Prompts use the ordinary single-sequence prompt path. `load_slot` then copies the resulting state
into a slot: window rows move from the lane ring (row = pos % WIN) to the slot ring (row = pos % SRING) with
`ring_remap`, and the bf16 compressed and indexer rows are repacked to FP4 by `pack_fp4_rows`, which searches for an
exact scale per group (see [model-native-fp4-compressed-kv-storage](<../kv-cache/model-native-fp4-compressed-kv-storage.md>)). Prompt chunks are mixed into decode steps by the
scheduler, with prefix reuse.

**Graphs.** Batched steps are captured as HIP graphs keyed by (batch bucket, context bucket). The indexer grid is
sized for a 16K-position bucket, and graph inputs live in pinned buffers. Drafts are padded to multiples of 8.

## Why it fits the hardware and the model

On one MI325X (256 GB HBM, ~5 TB/s practical) a DeepSeek-V4.1 decode step is a weight stream: at B = 1 about 10 GB per
token, and as B grows the union of experts touched per layer approaches all 384 (about 377 at B = 256), so a step
reads nearly the whole expert set once and amortizes it over every session. Batching is where the card's bandwidth
pays. The model's attention state is small per session: only the few KV-source layers grow with context, and their rows
are FP4 by construction, so a 256K slot costs about 0.058 GB of attention reads per step against about 0.19 GB per token
for the single-session bf16 lane caches. That is what lets dozens of 256K slots share one card.

## Results

Measured on one MI325X during the October 2026 rentals (amd/RUNNER.md "Gap to floor"; floor = bytes at 5 TB/s):

| Mode | Measured | Byte floor | Gap |
|---|---|---|---|
| 1 session, 4K | 8.66 ms (115.5 tok/s) | 2.3 ms | 3.8x |
| 1 session, 256K | 8.95 ms (111.8 tok/s) | 2.4 ms | 3.7x |
| 8 sessions, 256K, plain | 15.6 ms (64 tok/s each) | 6.9 ms | 2.3x |
| 8 sessions, 256K, prompt-lookup speculation (agentic rewrite) | 92 tok/s each | | |
| 64 sessions, 256K | 52.3 ms (1,223 tok/s total) | 30.5 ms | 1.7x |
| 128 sessions, 228K | 76.4 ms (1,676 tok/s total) | 41 ms | 1.9x |

The 128-session run used 1,595 2-bit experts to fit, and the 64- and 128-session numbers predate later kernel work.
The 8-session demo shared a ~258K-token prefix of source files; 12 sessions gave 74.3 tok/s each (891 total) with
speculation against 56.8 plain. At B = 8 and 4K the step was 22.1 ms, with dense products 4.75 ms at about 1.7 TB/s
and roughly 600 small-kernel launches costing about 5.3 ms, which set the follow-up work (see
predict-confirm-kill-lever-budget and dead-end-map-of-killed-levers).

## Tradeoffs and pitfalls

- **Captured graphs hold buffer pointers.** `new_batch` drops every captured batch-step graph, because a new batch
  frees and reallocates buffers and the allocator may hand the same addresses to different tensors.
- **Repacking can expose off-by-one state.** `load_slot` once packed `pos / ratio + 1` rows, one past what prefill
  writes; the exact-scale FP4 repack refused the garbage rows ("144 groups without an exact FP4 scale") and every
  batch sweep in that rental failed until it was fixed. A lossy repack would have hidden the bug.
- **Batch size crosses kernel thresholds.** Eight sampled sessions once fell to about 23 tok/s each when the batch
  crossed the BF16 BLAS threshold and draft acceptance was low; verify-row budgets (`DSXA_VERIFY_ROWS=31`) keep steps
  under a slow 32-row boundary.
- **Prefill chunks stall every slot.** A prompt chunk runs between decode steps, so agent serving used 256-token
  chunks (`DSXR_CHUNK=256`) rather than 2,048 (see [prefill-cadence-vs-decode-latency](<./prefill-cadence-vs-decode-latency.md>)).
- **Graph buckets cost memory and time.** Every (batch, context) bucket is a separate capture; changing runtime tuning
  controls invalidates them.

<!-- BEGIN GENERATED REFERENCES -->

## Related techniques

- [Flat token-budget continuous batching step](<./flat-token-budget-continuous-batching.md>)
- [Slots x context share spare GPU memory, validated by long-context retrieval](<../kv-cache/slots-vs-context-capacity-trade.md>)
- [Exact packed FP4 storage of model-native compressed KV rows and indexer keys](<../kv-cache/model-native-fp4-compressed-kv-storage.md>)
- [Store compressed KV only at the model's KV-source layers](<../kv-cache/cross-layer-kv-source-layers.md>)
- [Window ring with spare rows and whole-group compressor state for multi-token steps](<../kv-cache/multi-token-step-kv-window-ring-sizing.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<../moe/unique-expert-dedup-token-grouping.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [CUDA graph capture and lifetime safety rules](<../launch-fusion/cuda-graph-lifetime-safety-rules.md>)
- [Prefill chunk cadence as a decode-latency vs prefill-rate knob](<./prefill-cadence-vs-decode-latency.md>)

<!-- END GENERATED REFERENCES -->
