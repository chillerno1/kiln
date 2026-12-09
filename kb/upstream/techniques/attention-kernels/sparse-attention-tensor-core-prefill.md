---
id: sparse-attention-tensor-core-prefill
name: Tensor-core prefill attention over indexer-selected sparse KV rows
category: attention-kernels
secondary_categories:
  - gemm-gemv
  - model-specific
summary: For models whose attention reads only a sliding window plus rows chosen by a lightning
  indexer, prefill attention gathers each query's selected rows into swizzled shared memory with
  cp.async and runs QK^T and PV on mma.sync with an online softmax (optionally fusing the output
  gate and dropping the split-KV partials), instead of a scalar or decode-split-KV kernel; dsx cut a
  4K DeepSeek V4.1 prefill chunk from 0.53 to 0.15 s, q4x cut Qwen4 sparse prefill from 182.0 to
  110.8 ms, and qfnx from 6.46 to 3.08 ms at T = 4096.
hardware:
  - RTX 3090 (sm_86)
  - RTX 5090 (sm_120)
  - 2x RTX 3090 (GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4, no P2P)
hardware_features:
  - mma.sync m16n8k16 (bf16 / fp16, FP32 accumulate)
  - ldmatrix
  - cp.async double buffering
  - XOR-swizzled shared memory
  - HMMA.16816.F32 half rate on GeForce
model_features:
  - "MQA sparse attention: 128-token window + top-512 compressed rows chosen by a lightning indexer
    (DeepSeek V4.1, head dim 512, 64 heads)"
  - "QSA sparse attention: indexer top-512 of 4-token blocks, 16 Q / 2 KV heads, head dim 256,
    sigmoid output gate (Qwen4)"
  - QSA with 12 Q heads per KV head (Qwen3.8-Flash-Next)
models:
  - DeepSeek-V4.1-Flash-1017
  - Qwen4-35B-A3B
  - Qwen3.8-Flash-Next
bottleneck: compute
related:
  - qwen-sparse-attention-qsa
  - sparse-indexer-tensor-core-scoring
  - sparse-indexer-topk-selection
  - volta-mqa-sparse-attention-hmma
  - gqa-shared-flash-prefill-mma-sync
  - attention-output-gate-fused-epilogue
  - geforce-fp32-accumulate-tensor-unlock
  - exact-fp32-router-bf16-hi-lo-split
  - query-in-registers-mma-fragments
projects:
  - project: dsx
    status: default
    date: 2026-10-17
    result: "RTX 5090, T = 4096, 640 rows per token, 64 heads: scalar sparse_attn 22.2 ms -> tc 4.15 ms
      (82.7 TFLOP/s), fast 2.60 ms; on the test machine (3090) 0.53 -> 0.15 s per 4K prefill chunk"
  - project: q4x
    status: default
    date: 2026-12-04
    result: "RTX 3090, 4K prefill: sparse 182.0 -> 110.8 ms, zero part_o; dense causal
      qsa_attn_prefill_mma 151 -> 36 ms"
  - project: qfnx
    status: default
    date: 2026-12-08
    result: sparse T = 4096 6.46 -> 3.08 ms; QSA dense part 5.25 -> 1.80 us/token at pos 7680, T = 512;
      RTX 5090 sparse at the L2 gather limit ~2.2 TB/s
lineage:
  origin: "Tiling and online softmax are FlashAttention's (Dao et al.). The dsx kernel (gathered-row
    tiles, bf16 hi/lo split to match the scalar kernel) was built in the project's dsx sessions on
    2026-10-17. The q4x sparse kernel's design (one CTA per token and KV head, all query heads of
    the KV head in one tile, fused sigmoid gate, no partials, hi/lo Q split, unioned K/V shared
    memory) follows Niko1221's Strata (qsa_prompt_attn_batch_gated); the bm = 64 tensor-core QSA
    prefill follows sfumato-ai's seppia PR #24. qfnx's prefetch-ahead sparse gather follows
    persano's Dangerous-Strata the tested revision."
  credit:
    - Tri Dao et al. (FlashAttention)
    - project contributors (dsx sessions)
    - Niko1221 / @coldniko (Strata)
    - sfumato-ai (seppia)
    - persano (Dangerous-Strata)
    - project contributors (q4x, qfnx)
  confidence: medium
  source_urls:
    - https://arxiv.org/abs/2205.14135
    - https://github.com/Niko1221/Strata
    - https://github.com/persano/Dangerous-Strata
    - https://github.com/sfumato-ai/seppia
---

## What it does

DeepSeek V4.1 and the Qwen4 / Qwen3.8-Flash-Next family use sparse attention: each query attends to a short
sliding window plus a fixed number of rows (512 compressed rows or 512 four-token blocks) picked by a small indexer.
Attention cost per token is then constant in context length, but the key set differs per query, so a standard
dense flash kernel does not apply. Before this technique, the projects ran prefill attention either as a scalar
CUDA-core kernel (dsx) or by falling back to the decode split-KV kernel plus a reduction (q4x above 2,048 tokens).

The tensor-core sparse prefill kernel gathers each query's selected rows tile by tile into shared memory and runs
QK^T and PV as ordinary mma.sync tiles with an online softmax. It is FlashAttention with an indirection in the
K/V load.

## How it works

**dsx `sparse_attn_tc` (DeepSeek V4.1, MQA, head dim 512).** Grid (T, H/32), block 256 threads, one block per
(token, group of 32 heads). The 32 heads share the token's rows, so in MQA the gathered rows are both K and V
(`S = Q.R^T`, `O += P.R`).

1. Pack the token's valid row indices (window + top-k) first, skipping -1 entries, so invalid slots cost nothing.
2. Stream tiles of 32 gathered rows with 16-byte `cp.async`, double-buffered, chunks XOR-swizzled by row so
   `ldmatrix` is conflict-free (~90 KB dynamic shared memory at 640 rows).
3. S phase: warp w covers head half (w & 1) x a 128-dim slice (w >> 1) of the 512-dim product, with partial sums
   reduced through shared memory. Q's slice stays in registers per warp.
4. Softmax with the attention sink: 8 threads per head, online max and sum.
5. PV phase: warp w owns a 64-dim output slice for all 32 heads (64 FP32 accumulators).

The default kernel splits q and p into bf16 high and low parts and runs two mma per product, so outputs match the
CUDA-core `sparse_attn` to output rounding. `sparse_attn_tc_fast` rounds once to bf16: 1.6x faster but up to 25%
relative error on peaky softmax rows. `tests/gpu_attn.rs` checks both against `sparse_attn` and an f64 reference.

**q4x `qsa_attn_sparse_prefill_mma` (Qwen4 QSA, head dim 256, 16 Q / 2 KV heads).** Grid (T, 2), one CTA per
(query token, KV head), up to 4,096 CTAs on 82 SMs. The CTA handles all 8 query heads that share the KV head, so
NVFP4, INT8 or FP16 K and V are dequantized once per row for all of them. It walks only the indexer-selected blocks,
fuses the final normalization and the Q-sigmoid output gate into `attn_out[T, 16, 256]`, and writes no
`qsa_part_o / part_m / part_l`, which also removes the `qsa_attn_reduce_gate` launch and 124 MB of partial buffers at
C = 2,048. The dense causal path `qsa_attn_prefill_mma` (bm = 64 query tiles) handles ranges below the sparse
threshold. Strata's version of the sparse kernel, which the q4x agent studied, packs all G query heads of a KV head
into one M = 16 tile, processes CH = 32 selected tokens per iteration, splits Q into hi + lo FP16 halves for
FP32-grade precision, unions the K and V shared buffers (37.9 -> 29.2 KB for 2x occupancy) and fuses norm + RoPE.

**qfnx v3 (`qsa_attn_prefill_v3s_*` / `v3d_*`).** Block 128 = 4 warps; warp w owns head dims 64w .. 64w+63 of QK^T
(partial scores reduced through shared memory) and of O. Q fragments are read straight from global memory into
registers. Sparse kernels: one CTA per (indexer-selected token, KV head) with all 12 heads in one 16-row tile,
32-key tiles (4 barriers per 32 keys instead of per 16), next tile's cache rows prefetched into registers. Dense
kernels: one CTA per 4 consecutive positions x KV head, so 4 tokens x 12 heads = 48 rows share every K/V tile with
no padding rows. Every row's keys are tiled from its first key independent of grouping, so a token's output does not
depend on how the prompt was chunked. The softmax is spread over all 128 threads and the shared-memory layout has no
bank conflicts. The int8 sparse path (`kv q8`) loads raw int8 rows three tiles ahead and stages each token's
selection list in shared memory once, removing the old load-index-then-row pattern on every tile; it converts
int8 -> f16 exactly and applies per-key scales to the scores. In the same change the indexer scores up to 1,024
tokens per pass instead of 64 (0.65 -> 0.07 ms), at up to 16 MiB of scratch per QSA layer set.

## Why it fits the hardware and the model

Per query the work is a dense (heads x ~640 rows x head dim) product, large enough for tensor cores, and in MQA or
GQA many heads share each gathered row, which gives the reuse an mma tile needs. Grouping all query heads of one KV
head into the M dimension is what makes the tile full: 32 heads in dsx, 8 in q4x, 12 in qfnx (padded to 16). The
gather defeats TMA (no gather TMA before sm_100) but suits `cp.async` with per-row addresses.

dsx's kernel uses FP32-accumulate HMMA (`HMMA.16816.F32.BF16`), which GeForce Ampere and Blackwell run at half the
FP16-accumulate rate; it is one of the kernels the gpu-unlock work targets.

## Results

| project | conditions | before -> after |
|---|---|---|
| dsx | RTX 5090, T = 4096, 640 rows per token, 64 heads | scalar 22.2 ms -> tc 4.15 ms (5.3x, 82.7 TFLOP/s); fast 2.60 ms |
| dsx | the test machine box (RTX 3090), 4K prefill chunk | 0.53 -> 0.15 s per chunk |
| q4x | RTX 3090, 4K prefill, sparse (>2,048) | 182.0 -> 110.8 ms (1.64x) |
| q4x | RTX 3090, dense causal QSA prefill | 151 -> 36 ms (4.2x); needle at 11.5K exact at ~3,400 tok/s prefill |
| qfnx | T = 4096 sparse | 6.46 -> 3.08 ms; indexer 0.65 -> 0.07 ms |
| qfnx | dense QSA part, pos 7680, T = 512 | 5.25 -> 1.80 us/token |
| qfnx | RTX 5090 sparse | at the L2 gather limit, ~2.2 TB/s |

## Tradeoffs and pitfalls

- Rounding Q and P once to bf16 is 1.6x faster but gave up to 25% relative error on peaky softmax rows in dsx. The
  hi/lo split (two mma per product) restores agreement with the FP32 scalar kernel; Strata uses the same split for
  FP16 Q.
- Compact the index list first: -1 (unused) slots otherwise cost full tiles.
- Fusing the gate and normalization into the sparse kernel removes the partial buffers and a launch, but only when
  one CTA covers a token's entire key list; that is what limits these kernels to the sparse regime, where the list
  is bounded (window + 512).
- Shared memory per CTA decides occupancy: Strata halved its footprint by unioning K and V buffers, and dsx's 90 KB
  at 640 rows allows one block per SM on a 3090.
- Make the tiling independent of prompt chunking (qfnx) or prefill results change with chunk size and exactness
  checks against decode fail.
- FP32 accumulation runs at half rate on GeForce tensor cores; budget for it or apply the unlock.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](<https://arxiv.org/abs/2205.14135>)
- [Niko1221/Strata](<https://github.com/Niko1221/Strata>)
- [persano/Dangerous-Strata](<https://github.com/persano/Dangerous-Strata>)
- [sfumato-ai/seppia](<https://github.com/sfumato-ai/seppia>)

## Related techniques

- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [Sparse-attention indexer scoring on tensor cores](<./sparse-indexer-tensor-core-scoring.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [MQA sparse attention as a GEMM on Volta m8n8k4 tensor cores (vattn_mma, then vattn2)](<./volta-mqa-sparse-attention-hmma.md>)
- [FlashAttention-2-style mma.sync prompt attention sharing K/V tiles across the GQA group](<./gqa-shared-flash-prefill-mma-sync.md>)
- [Gated attention: sigmoid(gate) * O fused into every attention kernel's epilogue](<./attention-output-gate-fused-epilogue.md>)
- [gpu-unlock: lift GeForce Ampere half-rate FP32-accumulate tensor MMA](<../hardware-os/geforce-fp32-accumulate-tensor-unlock.md>)
- [Hi/lo BF16 split for exact FP32 router and score GEMMs on tensor cores](<../gemm-gemv/exact-fp32-router-bf16-hi-lo-split.md>)
- [Keep the attention query resident in registers as MMA fragments](<./query-in-registers-mma-fragments.md>)

<!-- END GENERATED REFERENCES -->
