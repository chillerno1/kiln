---
id: int8-gqa-decode-attention
name: INT8 QK and PV GQA decode attention
category: attention-kernels
secondary_categories:
  - numerics
  - kv-cache
summary: In a GQA decode kernel where up to 28 query rows (7 heads x 4 query positions) share one KV
  head, quantize Q, the decoded K, the softmax probabilities and V to INT8 with per-row scales and
  run QK and PV on INT8 WMMA in a 24 KiB shared-memory footprint; 1.7-2.7x faster attention and
  27-82% more full-model decode tok/s at 4K-64K for +0.23% PPL.
hardware:
  - RTX 5090 (sm_120)
hardware_features:
  - INT8 WMMA m16n16k16 (int32 accumulate)
  - shared memory 24 KiB per CTA
model_features:
  - GQA 7 query heads per KV head (56 q / 8 KV, head_dim 128)
  - 3-bit Hadamard + Lloyd-Max KV cache with a BF16 recent ring
  - verify/lookup rows (up to 4 query positions)
models:
  - Nanbeige4.3-33B (dense Llama-style GQA)
bottleneck: compute
related:
  - gqa-packed-decode-attention
  - int8-qk-sageattention-prefill
  - split-kv-flash-decoding
  - split-kv-split-count-policy
  - hadamard-lloyd-max-3bit-kv-codec
  - cuda-graph-per-decode-step-shape
  - gqa-shared-flash-prefill-mma-sync
projects:
  - project: dsx
    status: default
    date: 2026-10-26
    result: "opt-in at b1deca1, local default at eb15cf1. RTX 5090, EXL3 2.5 bpw, greedy decode of 128
      tokens: 36.84 -> 46.82 tok/s at 4K, 24.96 -> 35.67 at 32K, 14.85 -> 27.08 at 64K; isolated
      attention 0.167 -> 0.096 ms at 4K, 3.365 -> 1.249 ms at 262K; PPL 12.7023 -> 12.7321 (+0.23%),
      mean KL 0.00208, top-1 98.44%"
lineage:
  origin: "Original to the dsx Nanbeige branch: written by a Codex agent for the project team in the
    agent-retry-20261026 session (the tested revision opt-in, eb15cf1 made it the local default).
    The INT8-QK idea is SageAttention's; INT8 P and V with per-row probability scales differ from
    SageAttention, which keeps PV in FP16 (v1) or FP8 (v2)."
  credit:
    - Codex agent for the project team (dsx Nanbeige branch)
    - SageAttention authors (Tsinghua THU-ML) for INT8 attention generally
  confidence: high
  source_urls:
    - https://arxiv.org/abs/2411.10958
    - https://github.com/thu-ml/sageattention
---

## What it does

On the Nanbeige4.3-33B branch of dsx, decode attention over a populated long context became the largest cost:
output speed fell from 36.84 tok/s at 4K to 14.85 at 64K, and one decode row at 262K took 3.37 ms of attention.
The default decode kernel (`nb_attn_q3_gqa`, see [gqa-packed-decode-attention](<./gqa-packed-decode-attention.md>)) already shares each decoded KV tile
across the 7 query heads of its group and up to 4 query positions, using BF16 WMMA for QK and a hi/lo BF16 split of
P for PV. The INT8 variant `nb_attn_q3_gqa_i8pv` keeps that mapping and switches both products to INT8 tensor cores.

## How it works

Geometry: grid (8 KV heads, splits, ceil(t/4)), 256 threads (8 warps), 24 KiB of dynamic shared memory (the BF16
kernel uses 48 KiB). Rows = up to 4 query positions x 7 heads = 28 rows, padded to 32 (two 16-row WMMA fragments).
Key tiles are 64 positions, partitions 512 tokens, with partials merged by `nb_attn_merge`.

1. **Q to INT8.** Each warp takes rows; per row, the absolute max over 128 dims gives `scale = max/127`, codes are
   `round(q/scale)` clamped to [-127, 127], stored in shared memory with a 144-byte row stride.
2. **K to INT8 without going through float for old rows.** Positions older than the recent ring are 3-bit
   Lloyd-Max codes with one BF16 scale per row (50 bytes per row). The kernel maps each 3-bit code straight to an
   INT8 value and sets the row's INT8 scale to `bf16_scale * 2.1519457 / 127` (a constant tied to the 3-bit
   codebook's centroid range). Recent positions (BF16 ring of 2,592 rows) are quantized per row by absmax.
3. **QK.** INT8 WMMA m16n16k16 with INT32 accumulators; each warp owns one (16-row, 16-key) output fragment. Scores
   are rescaled as `S * q_scale[row] * k_scale[key] * 1/sqrt(128)` in FP32 and causally masked per row
   (row r is query position r/7).
4. **Softmax and P to INT8.** Online softmax in FP32 per row. Each probability is first multiplied by its key's V
   scale (`x *= v_scale[key]`), then each row of P is quantized to INT8 with its own scale `p_scale[row]`.
5. **PV.** V codes go to INT8 the same way K did; INT8 WMMA produces an INT32 partial per tile, which is converted
   and folded into the FP32 running output as `O = O * old_rescale + partial * p_scale[row]`.
6. **Graph safety.** CUDA graph cache keys include the attention algorithm, so a captured graph cannot silently
   replay the other kernel when the flag changes.

Folding V's per-key scale into P before quantizing P means one INT8 V tile and one scale per output row, which is
what makes PV possible on integer tensor cores with per-key V scales.

## Why it fits the hardware and the model

With 3-bit KV, the kernel is not limited by KV bytes but by dequantization and MMA issue for 28-32 rows per KV
tile. INT8 MMA runs at a higher rate than BF16 MMA, the 3-bit codes map to INT8 integers directly, and the BF16
kernel's hi/lo P split costs two PV MMAs per fragment, which the INT8 path replaces with one. The smaller
footprint (24 vs 48 KiB) also raises occupancy. The speedup grows with context (1.74x at 4K to 2.69x at 262K)
because the per-tile work dominates more as the fixed costs shrink in proportion.

## Results

Isolated attention, one query row, 512-token partitions, split merge included, 8 warmups, 7 samples of 4 launches,
medians:

| Populated position | BF16 GQA (ms) | INT8 GQA (ms) | Speedup |
|---|---|---|---|
| 4,096 | 0.16734 | 0.09622 | 1.74x |
| 32,768 | 0.34708 | 0.20107 | 1.73x |
| 65,536 | 0.62255 | 0.31002 | 2.01x |
| 131,072 | 1.74741 | 0.75234 | 2.32x |
| 262,135 | 3.36527 | 1.24938 | 2.69x |

Full model, same pinned binary, EXL3 2.5 bpw weights, Q3 KV, batch 4,096, capacity 262,144, greedy, prompt lookup
off, 128 output tokens, WikiText continuation (the 64K prompt repeats the 32K sequence twice):

| Input tokens | BF16 output tok/s | INT8 output tok/s | Gain |
|---|---|---|---|
| 4,096 | 36.84 | 46.82 | +27.1% |
| 32,768 | 24.96 | 35.67 | +42.9% |
| 65,536 | 14.85 | 27.08 | +82.3% |

Quality: f64 audits at positions 4,096 and 4,097 with 1/4/8/9/65/512 rows passed; worst relative RMS error 1.81%
(INT8) vs 0.17% (BF16), max absolute error 0.0159 vs 0.0020. Teacher-forced scoring of 128 targets after 3,968
prefix tokens: PPL 12.70232835 -> 12.73208187 (+0.234%), mean KL(BF16 || INT8) 0.00208, max KL 0.0232, top-1
agreement 98.44%. With the 4.0 bpw decoder PPL went 11.1146 -> 11.1642 (+0.45%). Prefill is unaffected (the flag
changes decode only): cold prefill 2,052 -> 1,937 tok/s at 4K, 905 -> 916 at 32K, 552 -> 533 at 64K, single runs.

## Tradeoffs and pitfalls

- About 10x the attention approximation error of the BF16 kernel (1.81% vs 0.17% relative RMS). Short-context PPL
  barely moves, but long-context retrieval and task quality were not measured at the time it became the local
  default.
- Greedy sequences diverge from the BF16 path (at output positions 23, 12 and 13 in the three runs), so later
  content differs; compare with KL and PPL, not token equality.
- Isolated speedups do not equal full-model gains (2.01x isolated at 64K became +82% end to end).
- The benchmark used synthetic random packed KV, constant queries, unlocked clocks and sequential old/new order;
  the full-model runs are single sequential runs, not confidence intervals.
- A quality-preserving alternative was left open: adaptive partition sizes (128 tokens at short context, 256 at
  intermediate, 512 at long, as the isolated data favoured), which needs partition-specific graph keys.
- Without algorithm-specific graph keys, captured CUDA graphs would replay the wrong kernel after a flag change.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization](<https://arxiv.org/abs/2411.10958>)
- [thu-ml/SageAttention](<https://github.com/thu-ml/sageattention>)

## Related techniques

- [GQA row packing in decode/verify attention so each KV row is read once](<./gqa-packed-decode-attention.md>)
- [SageAttention-style INT8 QK prefill attention](<./int8-qk-sageattention-prefill.md>)
- [Split-KV (flash-decoding) decode attention](<./split-kv-flash-decoding.md>)
- [Split count and rows-per-block sizing for split-KV attention](<./split-kv-split-count-policy.md>)
- [3-bit KV codec: signed Hadamard rotation + Lloyd-Max centroids with BF16 recent-token ring](<../kv-cache/hadamard-lloyd-max-3bit-kv-codec.md>)
- [CUDA/HIP graph capture of the whole decode step, one graph per step shape](<../launch-fusion/cuda-graph-per-decode-step-shape.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)

<!-- END GENERATED REFERENCES -->
