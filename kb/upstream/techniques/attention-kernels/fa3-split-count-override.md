---
id: fa3-split-count-override
name: Overriding FA3's split count through scheduler metadata for short extends over long prefixes
category: attention-kernels
secondary_categories:
  - prefill-batching
  - speculative
summary: When a short query chunk (760-2,048 tokens) attends to a long cached prefix with only 2 KV
  heads per GPU, FlashAttention-3's persistent scheduler on 132 SMs gets a tile count just above 132
  and runs at 59% utilization; picking the KV split count s that minimizes ceil(tiles*s/132)/s and
  writing it into the tensor from get_scheduler_metadata cut one full-attention layer call from 816
  to 527 us on an H200.
hardware:
  - H200 SXM (sm_90a)
  - 8x NVLink node
  - GH200 (FlashInfer reference)
hardware_features:
  - FA3 VarlenDynamicPersistentTileScheduler with one persistent CTA per SM (132)
  - FP8 E4M3 wgmma attention
  - PackGQA
model_features:
  - GQA 8 query heads per KV head with 2 KV heads per tensor-parallel rank
  - FP8 KV cache
  - long cached prefixes (75-86K) on later conversation turns
  - DFlash2 speculative verify
models:
  - Muse Spark Open 816B-A42B NVFP4 with DFlash2 drafter (Muse serving challenge)
bottleneck: other
related:
  - split-kv-split-count-policy
  - split-kv-flash-decoding
  - contiguous-kv-gather-before-fa3
  - custom-paged-verify-attention-dflash
  - shape-based-attention-launch-planner
  - dynamic-chunk-claiming-attention
  - fp8-wgmma-attention-sm90
projects:
  - project: muse-serving
    status: default
    date: 2026-11-13
    result: "One H200, one rank's share (16 query heads, 2 KV heads, FP8 KV, causal, 77K prefix): 936
      tokens 816.0 -> 526.9 us with 5 splits; capped at 4 splits 807-818 -> 559-565 us at 864-1,024
      tokens and 1,621 -> 1,092 us at 2,048. Priced 0.04 / 0.15 / 0.62 / 1.24 s per load
      (0.25-0.76%). Kept."
lineage:
  origin: "The kernel and its split heuristic are FlashAttention-3 (Tri Dao and co-authors) as
    vendored in SGLang's sgl-attn fork. The diagnosis (tile imbalance, not idle SMs) and the
    override through scheduler metadata are original to the Muse serving team's Dev B (2026-11-13),
    from FA3 source and kernel traces. FlashInfer PR #5620 (open) is a related split-KV path for
    SM90."
  credit:
    - Tri Dao and FlashAttention-3 authors
    - SGLang (sgl-project sgl-attn)
    - Muse serving team Dev B
    - Muse serving Supervisor (split-count ruling)
    - FlashInfer contributors (PR 5620)
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2407.08608
    - https://github.com/flashinfer-ai/flashinfer/pull/5620
    - https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/flash_api.cpp#L667-L805
    - https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/tile_size.h#L46-L52
---

## What it does

In the Muse serving challenge, later conversation turns run an "extend" prefill of a few hundred to two thousand
new tokens over a 75-86K cached prefix. Each GPU holds 2 KV heads (8 query heads each) of the full-attention
layers. FA3 splits the work into (query block, KV head, KV split) tiles and runs them on 132 persistent CTAs. With
so few heads the tile count lands just above 132 for common token counts, and the layer takes two tile-times when
the average CTA has 1.18 tiles of work. Overriding FA3's KV split count so the tile count divides evenly across
132 CTAs removes most of that waste.

## How it works

**Diagnosis.** The trace showed `FlashAttnFwdSm90` with `VarlenDynamicPersistentTileScheduler`, kBlockM 192,
kBlockN 160, FP8 KV, PackGQA, grid 132 CTAs x 512 threads, followed by a 7 us split-combine kernel (grid 936, one
CTA per query row). At 936 new tokens:

- PackGQA packs 8 query heads per KV head: 936 x 8 = 7,488 rows, ceil(7,488 / 192) = 39 query blocks, x 2 KV heads
  = 78 tiles per split.
- FA3's heuristic (from its prepare kernel, roughly ceil(n_blocks / ceil(total_blocks x 1.1 x kv_heads / SMs)))
  picks 2 splits for a 77K prefix.
- 156 tiles on 132 CTAs: 24 CTAs run two tiles, the rest one. Utilization 1.18 / 2 = 59%, which matched the
  observed 396 TFLOP/s (396 / 0.59 = 670, in line with cuBLAS's 710-748 on the same part).

The same arithmetic explained the token dependence in a 32-user trace: at 760-786 tokens there are 64-66 tiles
per split, so 2 splits give 128-132 tiles, an almost exact fit, and those steps spent 8.3-9.3 ms in FA3 against
12.0-13.9 ms at 863-959 tokens (1.5x the time for 1.2x the tokens).

**Fix.** Choose s minimizing ceil(tiles x s / 132) / s. At 936 tokens s = 5 gives 390 tiles, 3 per CTA. The
measured time followed the model within 3-6% (936 tokens: s = 5 predicts 0.60 of the 2-split time, measured 0.65;
s = 3: 0.67 / 0.69; s = 8: 0.625 / 0.69; s = 4: 0.75 / 0.78).

**Injection.** FA3's `num_splits` argument only caps its own choice: 1 gave 817 us at every size, and 2 or more
changed nothing. The count can be raised by calling `get_scheduler_metadata`, taking the returned tensor, and
overwriting entry 0 (the split count of batch entry 0; layout found by observation as four arrays of
round_up(batch, 4) ints), then passing that metadata to the attention call.

**Numerics and rules.** 5 splits vs the default 2 differed by max abs 2.9e-4 on outputs up to 0.007 (random
inputs); stock's own 1-vs-2 split difference on the same input was 2.8e-4, and stock already picks 4, 3 or 2
splits depending on token count. The organizer ruled different split counts acceptable; the Supervisor narrowed
the shipped version to split counts stock itself picks (1-4), hence the cap at 4. A guard check confirmed the
metadata is built only at batch size 1, and 194 multi-sequence graph replays ran clean.

## Why it fits the hardware and the model

The imbalance comes from three things together: a persistent scheduler with exactly one CTA per SM (132 on H200),
very few KV heads per GPU after tensor parallelism (2), and a query chunk short enough that tiles per split are in
the tens. First-turn 16K chunks have 683 query blocks x 2 = 1,366 tiles per split, where imbalance is at most a
few percent, so the fix does nothing there. Any engine running FA3 or a similar persistent attention kernel with
few heads per GPU and short extends over long prefixes (speculative verify, multi-turn chat) has the same
quantization problem.

## Results

One H200, one rank's share (16 query heads, 2 KV heads, FP8 KV, causal, 77K prefix), us per full-context call:

| new tokens | tiles per split | default (splits) | best override |
|---:|---:|---:|---|
| 384 | 32 | 240.7 (4) | none better |
| 512 | 44 | 303.2 (3) | none better |
| 760 | 64 | 433.6 (2) | none better (128 tiles fit 132 CTAs) |
| 864 | 72 | 814.1 (2) | 521.7 with 5 |
| 936 | 78 | 816.0 (2) | 526.9 with 5 (3: 566, 8: 561, 4: 632) |
| 960 | 80 | 816.5 (2) | 561.7 with 8 (3: 565, 5: 672) |
| 1,024 | 86 | 816.6 (2) | 562.2 with 3 |

Shipped with the cap at 4: 807-818 -> 559-565 us at 864-1,024 tokens and 1,621 -> 1,092 us at 2,048 tokens. In
serving terms a full layer at 863-959 tokens went from 757 us to about 490 us (16 full layers per step), about 4.3
ms per affected step; in the 32-user window 9 of 12 steps were in the slow range, for about 3.2 ms per average
step and 0.04 / 0.15 / 0.62 / 1.24 s per load (0.25% / 0.5% / 0.75% / 0.76%).

Follow-up FA3 scheduling changes, all killed:

| attempt | result |
|---|---|
| straddle splitting across the sliding-window boundary | reached its 20% target in 0 of 3 shapes |
| split override for multi-request batches | rel-L2 0.029 vs stock's maximum spread 0.02308: killed on numerics |
| eight-way slotted split for sliding layers | 7.37 -> 9.81 us per layer and exceeded the numerical bound |
| FA3 page-path optimization | dense/page ratios 0.947 / 0.941 against a 0.70 bar; missed the split bar |
| request-local full attention | passed 10 shape/context checks; no plan cleared the 5% whole-layer bar |

FlashInfer PR [#5620](<https://github.com/flashinfer-ai/flashinfer/pull/5620>) (open, not adopted) reports split-KV on SM90 for short query chunks over long prefixes with
few heads per GPU: on GH200 with 8/1 heads, 128 queries over 8K keys 118 -> 32 us and 1,536 queries over 32K keys
443 -> 355 us. The Muse research note judged it a fit for DFlash verify attention (0.82 ms per cycle); unmeasured
here.

## Tradeoffs and pitfalls

- A static `num_splits` only caps FA3's split choice; it cannot raise it. You need the scheduler-metadata path.
- The metadata tensor layout is undocumented and was found by observation; pin the FA3 build and re-check after
  upgrades.
- The override changes results within the range stock's own split choice does, but it is not bit-identical to
  stock for the same pass. Get the rule-holder's ruling if bit-exactness matters, and cap to counts stock uses.
- How the extend pass's token count reaches FA3 inside a captured prefill graph (static per graph or through
  cu_seqlens) decides whether the split count can be chosen per pass from Python; check this before building.
- Multi-request batches change the tile picture and the numerics; the multi-request variant failed the rel-L2
  bound.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](<https://arxiv.org/abs/2407.08608>)
- [perf(attention): split the KV range in SM90 FA3 batch prefill when SMs would sit idle](<https://github.com/flashinfer-ai/flashinfer/pull/5620>)
- [sgl-project/sgl-flash-attn](<https://github.com/sgl-project/sgl-flash-attn>) — [Citation 1](<https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/flash_api.cpp#L667-L805>), [Citation 2](<https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/tile_size.h#L46-L52>)

## Related techniques

- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Gather page-size-1 KV into a contiguous buffer before non-paged FA3](<./contiguous-kv-gather-before-fa3.md>)
- [Custom paged verify attention replacing stock FA3 for DFlash block verify](<./custom-paged-verify-attention-dflash.md>)
- [Host launch planner that picks attention mode and splits from shape](<./shape-based-attention-launch-planner.md>)
- [Dynamic key-chunk claiming from an atomic counter in attention](<./dynamic-chunk-claiming-attention.md>)
- [FP8 attention on Hopper via wgmma (QGMMA), not emulated FP8 mma.sync](<./fp8-wgmma-attention-sm90.md>)

<!-- END GENERATED REFERENCES -->
